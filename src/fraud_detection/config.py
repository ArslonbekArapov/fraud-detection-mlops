"""Central configuration: paths, column names and constants.

Keeping these in one place means the training code, the API and the tests
all agree on the same feature list and file locations.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.getenv("FRAUD_DATA_DIR", PROJECT_ROOT / "data"))
MODELS_DIR = Path(os.getenv("FRAUD_MODELS_DIR", PROJECT_ROOT / "models"))
REPORTS_DIR = Path(os.getenv("FRAUD_REPORTS_DIR", PROJECT_ROOT / "reports"))

DATA_FILE = DATA_DIR / "creditcard.csv"
MODEL_FILE = Path(os.getenv("FRAUD_MODEL_PATH", MODELS_DIR / "fraud_model.joblib"))

# Public copy of the ULB "Credit Card Fraud Detection" dataset (284,807 rows).
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DATA_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

TARGET = "Class"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *PCA_FEATURES, "Amount"]

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
MLFLOW_EXPERIMENT = "fraud-detection"

RANDOM_STATE = 42
