"""Evaluation figures saved to reports/figures (used in the README)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (servers, CI, Docker)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay  # noqa: E402


def save_all_plots(pipeline, X_test, y_test, scores, threshold, val_results, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, scores, ax=ax, name="selected model")
    ax.axhline(y_test.mean(), ls="--", c="grey", label=f"random ({y_test.mean():.4f})")
    ax.set_title("Precision-recall curve (test set)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curve.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        (scores >= threshold).astype(int),
        display_labels=["legit", "fraud"],
        ax=ax,
        colorbar=False,
        cmap="Blues",
    )
    ax.set_title(f"Confusion matrix (test, threshold={threshold:.2f})")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    names = list(val_results)
    pr = [val_results[n]["pr_auc"] for n in names]
    order = np.argsort(pr)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh([names[i] for i in order], [pr[i] for i in order], color="#4C72B0")
    for y, i in enumerate(order):
        ax.text(pr[i] + 0.005, y, f"{pr[i]:.3f}", va="center")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Validation PR-AUC")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", dpi=120)
    plt.close(fig)

    model = pipeline.named_steps["model"]
    importances = getattr(model, "feature_importances_", None)
    if importances is None and hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    if importances is not None:
        feats = pipeline.named_steps["features"].get_feature_names_out()
        top = np.argsort(importances)[-15:]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(feats[top], importances[top], color="#55A868")
        ax.set_title("Top 15 feature importances")
        fig.tight_layout()
        fig.savefig(out_dir / "feature_importance.png", dpi=120)
        plt.close(fig)
