"""Download, validate and split the credit card fraud dataset."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fraud_detection.config import DATA_FILE, DATA_SHA256, DATA_URL, RAW_FEATURES, TARGET

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when a dataframe does not match the expected schema."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(dest: Path = DATA_FILE, url: str = DATA_URL, force: bool = False) -> Path:
    """Download the CSV once and verify its checksum so results are reproducible."""
    dest = Path(dest)
    if dest.exists() and not force:
        logger.info("Dataset already present at %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    logger.info("Downloading dataset from %s", url)
    try:
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed, trusted URL
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download dataset from {url}: {exc}") from exc
    checksum = _sha256(tmp)
    if checksum != DATA_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch: expected {DATA_SHA256}, got {checksum}")
    tmp.replace(dest)
    logger.info("Saved dataset to %s", dest)
    return dest


def validate(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Check columns, types, missing values and label values."""
    required = RAW_FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    if df.empty:
        raise DataValidationError("Dataframe is empty")
    numeric = df[required].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad = numeric.columns[numeric.isna().any()].tolist()
        raise DataValidationError(f"Missing or non-numeric values in: {bad}")
    if (numeric["Amount"] < 0).any():
        raise DataValidationError("Amount must be non-negative")
    if require_target and not set(numeric[TARGET].unique()) <= {0, 1}:
        raise DataValidationError("Target must only contain 0 and 1")
    return numeric


def load_dataset(path: Path = DATA_FILE) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `make data` (python -m fraud_detection.data)."
        )
    df = validate(pd.read_csv(path))
    df[TARGET] = df[TARGET].astype(int)
    return df


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2) -> Splits:
    """Split by transaction time instead of randomly.

    In production a model is always trained on the past and used on the future,
    so a chronological split gives a more honest estimate than a random one.
    """
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("Fractions must be in (0, 1) and sum to less than 1")
    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return Splits(ordered.iloc[:i_train], ordered.iloc[i_train:i_val], ordered.iloc[i_val:])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    download_dataset()
