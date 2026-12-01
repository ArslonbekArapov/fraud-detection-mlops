import numpy as np

from fraud_detection.evaluate import best_f1_threshold, evaluate, recall_at_precision


def test_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    thr = best_f1_threshold(y, s)
    m = evaluate(y, s, thr, amounts=np.array([1, 1, 1, 10, 20]))
    assert m["f1"] == 1.0 and m["pr_auc"] == 1.0
    assert m["fp"] == 0 and m["fn"] == 0
    assert m["fraud_amount_caught_pct"] == 1.0


def test_confusion_counts_at_threshold():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.6, 0.7, 0.2, 0.4])
    m = evaluate(y, s, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_recall_at_precision():
    y = np.array([1, 1, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    assert recall_at_precision(y, s, 0.9) == 2 / 3
