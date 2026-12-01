import joblib
import pytest

from fraud_detection.train import train


def test_train_saves_bundle(tmp_path, synthetic_df):
    path = tmp_path / "m.joblib"
    summary = train(
        synthetic_df,
        ["logreg_balanced"],
        use_mlflow=False,
        model_path=path,
        reports_dir=tmp_path / "reports",
    )
    bundle = joblib.load(path)
    assert bundle["model_name"] == "logreg_balanced"
    assert 0 < bundle["threshold"] <= 1
    assert (tmp_path / "reports" / "metrics.json").exists()
    assert (tmp_path / "reports" / "figures" / "pr_curve.png").exists()
    # Synthetic fraud is easy to detect; a working pipeline must find it.
    assert summary["test"]["pr_auc"] > 0.8


def test_selects_best_by_validation_pr_auc(tmp_path, synthetic_df):
    summary = train(
        synthetic_df,
        ["logreg_balanced", "xgboost"],
        use_mlflow=False,
        model_path=tmp_path / "m.joblib",
        reports_dir=None,
    )
    val = summary["validation"]
    assert summary["selected_model"] == max(val, key=lambda n: val[n]["pr_auc"])


def test_unknown_model_name(tmp_path, synthetic_df):
    with pytest.raises(ValueError, match="Unknown models"):
        train(
            synthetic_df,
            ["not_a_model"],
            use_mlflow=False,
            model_path=tmp_path / "m.joblib",
            reports_dir=None,
        )


def test_no_fraud_in_split_raises(tmp_path, synthetic_df):
    df = synthetic_df.copy()
    df["Class"] = 0
    with pytest.raises(ValueError, match="no fraud"):
        train(
            df,
            ["logreg_balanced"],
            use_mlflow=False,
            model_path=tmp_path / "m.joblib",
            reports_dir=None,
        )


def test_mlflow_logging(tmp_path, synthetic_df, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setattr("fraud_detection.train.MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tmp_path)  # keep artifacts inside the temp dir
    train(
        synthetic_df,
        ["logreg_balanced"],
        use_mlflow=True,
        model_path=tmp_path / "m.joblib",
        reports_dir=tmp_path / "reports",
    )
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["fraud-detection"])
    assert set(runs["tags.mlflow.runName"]) == {"logreg_balanced", "final-logreg_balanced"}
    assert "metrics.test_pr_auc" in runs.columns
