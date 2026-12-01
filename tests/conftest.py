"""Shared fixtures. Tests use small synthetic data so they run in seconds
and do not need the 150 MB real dataset (important for CI)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import PCA_FEATURES, RAW_FEATURES, TARGET


def make_synthetic(n: int = 6000, fraud_rate: float = 0.02, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    df = pd.DataFrame(rng.normal(size=(n, len(PCA_FEATURES))), columns=PCA_FEATURES)
    # Make fraud learnable: shift a few components, like V14/V17 in the real data.
    df.loc[y == 1, ["V14", "V17", "V12"]] -= 3.0
    df["Time"] = np.sort(rng.uniform(0, 172_800, n))
    df["Amount"] = rng.exponential(80, n).round(2)
    df[TARGET] = y
    return df[[*RAW_FEATURES, TARGET]]


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory, synthetic_df):
    from fraud_detection.train import train

    path = tmp_path_factory.mktemp("models") / "model.joblib"
    train(
        synthetic_df,
        ["logreg_balanced", "xgboost"],
        use_mlflow=False,
        model_path=path,
        reports_dir=None,
    )
    return path


@pytest.fixture
def sample_transaction(synthetic_df) -> dict[str, float]:
    return {k: float(v) for k, v in synthetic_df[RAW_FEATURES].iloc[0].items()}
