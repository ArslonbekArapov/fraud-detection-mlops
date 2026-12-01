"""Load a trained model bundle and score transactions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fraud_detection.config import MODEL_FILE, RAW_FEATURES
from fraud_detection.data import validate


class ModelNotFoundError(FileNotFoundError):
    pass


@dataclass
class Prediction:
    fraud_probability: float
    is_fraud: bool


class FraudModel:
    """Thin wrapper around the saved bundle used by the API and the CLI."""

    def __init__(self, bundle: dict[str, Any]):
        required = {"pipeline", "threshold", "model_name", "version"}
        missing = required - set(bundle)
        if missing:
            raise ValueError(f"Model bundle is missing keys: {sorted(missing)}")
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.model_name = bundle["model_name"]
        self.version = bundle["version"]
        self.trained_at = bundle.get("trained_at")
        self.test_metrics = bundle.get("test_metrics", {})

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> FraudModel:
        path = Path(path)
        if not path.exists():
            raise ModelNotFoundError(f"No model at {path}. Train one with `make train`.")
        return cls(joblib.load(path))

    def predict(self, records: list[dict[str, float]] | pd.DataFrame) -> list[Prediction]:
        df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        df = validate(df, require_target=False)[RAW_FEATURES]
        probs = self.pipeline.predict_proba(df)[:, 1]
        return [Prediction(float(p), bool(p >= self.threshold)) for p in probs]
