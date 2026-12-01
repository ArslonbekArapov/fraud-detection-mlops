"""Metrics for highly imbalanced classification.

Accuracy is useless here: predicting "not fraud" for everything is 99.8%
accurate. We focus on precision, recall and the area under the
precision-recall curve (PR-AUC, also called average precision).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return the probability threshold that maximises F1 on the given data.

    Call this on the validation set only, never on the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # precision/recall have one more element than thresholds
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def recall_at_precision(y_true: np.ndarray, scores: np.ndarray, min_precision: float) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ok = recall[precision >= min_precision]
    return float(ok.max()) if ok.size else 0.0


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    amounts: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute ranking metrics, threshold metrics and simple business metrics."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, float] = {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall_at_90_precision": recall_at_precision(y_true, scores, 0.90),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "false_alarms_per_10k": float(fp / len(y_true) * 10_000),
    }
    if amounts is not None:
        amounts = np.asarray(amounts, dtype=float)
        fraud_amount = amounts[y_true == 1].sum()
        caught = amounts[(y_true == 1) & (y_pred == 1)].sum()
        metrics["fraud_amount_total"] = float(fraud_amount)
        metrics["fraud_amount_caught"] = float(caught)
        metrics["fraud_amount_caught_pct"] = float(caught / fraud_amount) if fraud_amount else 0.0
    return metrics
