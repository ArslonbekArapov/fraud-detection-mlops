"""Feature engineering as a scikit-learn transformer.

Putting feature code inside the model pipeline guarantees that training and
serving use exactly the same transformations (no "training/serving skew").
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from fraud_detection.config import PCA_FEATURES

ENGINEERED_FEATURES = [*PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"]


class FraudFeatures(BaseEstimator, TransformerMixin):
    """Turn raw transaction columns into model features.

    - ``Amount`` is heavily skewed, so we use ``log1p(Amount)``.
    - ``Time`` is seconds since the first transaction in the dataset. The raw
      value does not generalise to new days, so we keep only the hour of day,
      encoded on a circle (sin/cos) so that 23:00 and 00:00 are close.
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803 - sklearn naming
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        out = X[PCA_FEATURES].astype(float).copy()
        out["log_amount"] = np.log1p(X["Amount"].astype(float).clip(lower=0))
        hour = (X["Time"].astype(float) // 3600) % 24
        out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_FEATURES)
