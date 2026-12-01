"""Candidate models, each a full scikit-learn pipeline.

Every candidate handles class imbalance in a different way so we can compare
them fairly in MLflow:

- ``logreg_balanced``: linear baseline, ``class_weight="balanced"``
- ``logreg_smote``: linear model trained on SMOTE-oversampled data
- ``random_forest``: bagged trees, ``class_weight="balanced_subsample"``
- ``xgboost``: gradient boosted trees, no imbalance handling
- ``xgboost_weighted``: gradient boosted trees with ``scale_pos_weight``
"""

from __future__ import annotations

from collections.abc import Callable

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud_detection.config import RANDOM_STATE
from fraud_detection.features import FraudFeatures


def _xgb(scale_pos_weight: float = 1.0) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_candidates(neg_pos_ratio: float) -> dict[str, Callable[[], object]]:
    """Return factories so each run gets a fresh, unfitted pipeline."""
    return {
        "logreg_balanced": lambda: Pipeline(
            [
                ("features", FraudFeatures()),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
            ]
        ),
        "logreg_smote": lambda: ImbPipeline(
            [
                ("features", FraudFeatures()),
                ("scale", StandardScaler()),
                # SMOTE only runs during fit(); at predict time it is skipped.
                ("smote", SMOTE(sampling_strategy=0.1, random_state=RANDOM_STATE)),
                ("model", LogisticRegression(max_iter=2000)),
            ]
        ),
        "random_forest": lambda: Pipeline(
            [
                ("features", FraudFeatures()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "xgboost": lambda: Pipeline([("features", FraudFeatures()), ("model", _xgb(1.0))]),
        # The full neg/pos ratio (~580) tends to over-shoot, its square root is a
        # common, gentler choice. Both are logged so you can compare.
        "xgboost_weighted": lambda: Pipeline(
            [("features", FraudFeatures()), ("model", _xgb(neg_pos_ratio**0.5))]
        ),
    }
