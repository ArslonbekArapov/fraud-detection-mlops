"""Train, compare and select fraud detection models.

Steps:
1. Load and validate data, then split it by time (train / validation / test).
2. Train every candidate model on the training set.
3. Score on validation, pick a decision threshold (max F1) on validation.
4. Log params, metrics and the model to MLflow.
5. Choose the best candidate by validation PR-AUC.
6. Evaluate the chosen model ONCE on the untouched test set.
7. Save a model bundle (pipeline + threshold + metadata) for the API.

Usage:
    python -m fraud_detection.train                 # all candidates, full data
    python -m fraud_detection.train --models xgboost_weighted --no-mlflow
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import __version__
from fraud_detection.config import (
    DATA_FILE,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_FILE,
    RANDOM_STATE,
    RAW_FEATURES,
    REPORTS_DIR,
    TARGET,
)
from fraud_detection.data import load_dataset, time_split
from fraud_detection.evaluate import best_f1_threshold, evaluate
from fraud_detection.models import build_candidates

logger = logging.getLogger(__name__)


def _flat_params(pipeline, prefix: str = "model") -> dict[str, object]:
    """Pick the hyper-parameters of the final estimator, MLflow-friendly."""
    est = pipeline.named_steps[prefix]
    return {
        f"{k}": v for k, v in est.get_params().items() if isinstance(v, (int, float, str, bool))
    }


def _untrusted_types(pipeline) -> list[str]:
    """List the classes skops would refuse to load (our own + XGBoost)."""
    import skops.io

    return skops.io.get_untrusted_types(data=skops.io.dumps(pipeline))


def train(
    df: pd.DataFrame,
    model_names: list[str] | None = None,
    use_mlflow: bool = True,
    model_path: Path = MODEL_FILE,
    reports_dir: Path | None = REPORTS_DIR,
) -> dict:
    splits = time_split(df)
    X_tr, y_tr = splits.train[RAW_FEATURES], splits.train[TARGET].to_numpy()
    X_va, y_va = splits.val[RAW_FEATURES], splits.val[TARGET].to_numpy()
    X_te, y_te = splits.test[RAW_FEATURES], splits.test[TARGET].to_numpy()
    for name, y in (("train", y_tr), ("val", y_va), ("test", y_te)):
        if y.sum() == 0:
            raise ValueError(f"The {name} split has no fraud cases; cannot train/evaluate.")
        logger.info("%-5s rows=%d frauds=%d (%.3f%%)", name, len(y), y.sum(), 100 * y.mean())

    neg_pos_ratio = float((y_tr == 0).sum() / max(y_tr.sum(), 1))
    candidates = build_candidates(neg_pos_ratio)
    names = model_names or list(candidates)
    unknown = set(names) - set(candidates)
    if unknown:
        raise ValueError(f"Unknown models {sorted(unknown)}. Choose from {sorted(candidates)}")

    mlflow = None
    if use_mlflow:
        import mlflow  # imported lazily so serving does not need MLflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)

    results: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    for name in names:
        logger.info("Training %s ...", name)
        pipe = candidates[name]()
        run_ctx = mlflow.start_run(run_name=name) if mlflow else nullcontext()
        with run_ctx:
            start = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            train_seconds = time.perf_counter() - start
            val_scores = pipe.predict_proba(X_va)[:, 1]
            threshold = best_f1_threshold(y_va, val_scores)
            val_metrics = evaluate(y_va, val_scores, threshold, X_va["Amount"].to_numpy())
            val_metrics["train_seconds"] = train_seconds
            if mlflow:
                mlflow.log_params({"candidate": name, **_flat_params(pipe)})
                mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})
                mlflow.set_tags({"stage": "candidate", "package_version": __version__})
        results[name] = val_metrics
        fitted[name] = pipe
        logger.info(
            "%s: val PR-AUC=%.4f F1=%.4f (thr=%.3f) in %.1fs",
            name,
            val_metrics["pr_auc"],
            val_metrics["f1"],
            threshold,
            train_seconds,
        )

    best_name = max(results, key=lambda n: results[n]["pr_auc"])
    best = fitted[best_name]
    threshold = results[best_name]["threshold"]
    test_scores = best.predict_proba(X_te)[:, 1]
    test_metrics = evaluate(y_te, test_scores, threshold, X_te["Amount"].to_numpy())
    logger.info("Selected %s. Test metrics: %s", best_name, json.dumps(test_metrics, indent=2))

    bundle = {
        "pipeline": best,
        "threshold": threshold,
        "model_name": best_name,
        "features": RAW_FEATURES,
        "version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_metrics": test_metrics,
    }
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    logger.info("Saved model bundle to %s", model_path)

    summary = {
        "selected_model": best_name,
        "selection_metric": "validation PR-AUC",
        "split": "chronological 60/20/20 by Time",
        "rows": {"train": len(y_tr), "val": len(y_va), "test": len(y_te)},
        "frauds": {"train": int(y_tr.sum()), "val": int(y_va.sum()), "test": int(y_te.sum())},
        "validation": results,
        "test": test_metrics,
    }

    if reports_dir is not None:
        reports_dir = Path(reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
        try:
            from fraud_detection.plots import save_all_plots

            save_all_plots(
                best, X_te, y_te, test_scores, threshold, results, reports_dir / "figures"
            )
        except ImportError:
            logger.warning("matplotlib not installed, skipping plots")

    if mlflow:
        with mlflow.start_run(run_name=f"final-{best_name}"):
            mlflow.set_tags({"stage": "final", "selected_model": best_name})
            mlflow.log_param("threshold", threshold)
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            if reports_dir is not None:
                mlflow.log_artifacts(str(reports_dir), artifact_path="reports")
            mlflow.log_artifact(str(model_path), artifact_path="bundle")
            mlflow.sklearn.log_model(
                best,
                name="model",
                input_example=X_te.head(3),
                registered_model_name="fraud-detector",
                # MLflow 3 stores sklearn models with skops, which refuses unknown
                # classes. We trust our own pipeline's classes explicitly.
                skops_trusted_types=_untrusted_types(best),
            )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--models", nargs="+", default=None, help="subset of candidates to train")
    parser.add_argument("--sample-frac", type=float, default=None, help="quick runs on a sample")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--model-path", type=Path, default=MODEL_FILE)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    np.random.seed(RANDOM_STATE)
    df = load_dataset(args.data)
    if args.sample_frac:
        df = df.sample(frac=args.sample_frac, random_state=RANDOM_STATE)
    train(df, args.models, use_mlflow=not args.no_mlflow, model_path=args.model_path)


if __name__ == "__main__":
    main()
