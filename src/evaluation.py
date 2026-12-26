"""Metrics recorded for every run.

Classes are integer codes in the order GALAXY, QSO, STAR. Most metrics follow
from the confusion matrix, so it is counted once and they are derived from it;
a grid of this size computes them close to a million times.

Usage:
    metrics = evaluate(y_true, scores, probabilities=True)
"""

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from check_dr18_export import CLASSES

N_CLASSES = len(CLASSES)


def confusion_counts(y_true, y_pred):
    """Confusion matrix of counts: rows are true classes, columns predicted ones."""
    pairs = N_CLASSES * np.asarray(y_true, dtype="int64") + np.asarray(y_pred, dtype="int64")
    return np.bincount(pairs, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def _number(value):
    """Plain float for JSON; None where a metric is undefined."""
    return float(value) if np.isfinite(value) else None


def _per_class(values):
    return {name: _number(value) for name, value in zip(CLASSES, values)}


def metrics_from_confusion(counts):
    """Every metric that only needs the predicted classes.

    Recall and F1 are undefined for a class with no objects, and so are the
    macro averages. A class that is never predicted has a precision of 0.
    """
    counts = np.asarray(counts, dtype="float64")
    correct, support, predicted = np.diag(counts), counts.sum(axis=1), counts.sum(axis=0)
    total = counts.sum()
    present = support > 0

    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(present, correct / support, np.nan)
        precision = np.where(predicted > 0, correct / predicted, 0.0)
        f1 = np.where(present, 2 * correct / (support + predicted), np.nan)
        by_true_class = counts / support[:, None]

    def weighted(values):
        return np.sum(values[present] * support[present]) / total

    # Matthews correlation coefficient for more than two classes
    covariance = correct.sum() * total - np.sum(support * predicted)
    spread = np.sqrt((total ** 2 - np.sum(predicted ** 2)) * (total ** 2 - np.sum(support ** 2)))

    return {
        "n_objects": int(total),
        "accuracy": _number(correct.sum() / total),
        "balanced_accuracy": _number(recall[present].mean()),
        "macro_precision": _number(precision.mean() if present.all() else np.nan),
        "macro_recall": _number(recall.mean()),
        "macro_f1": _number(f1.mean()),
        "weighted_precision": _number(weighted(precision)),
        "weighted_recall": _number(weighted(recall)),
        "weighted_f1": _number(weighted(f1)),
        "mcc": _number(covariance / spread) if spread > 0 else 0.0,
        "precision": _per_class(precision),
        "recall": _per_class(recall),
        "f1": _per_class(f1),
        "support": {name: int(n) for name, n in zip(CLASSES, support)},
        "confusion": counts.astype(int).tolist(),
        "confusion_normalized": [[_number(v) for v in row] for row in by_true_class],
    }


def evaluate(y_true, scores, probabilities):
    """All metrics for one set of objects, from one score per class and object.

    The predicted class is the one with the highest score. Log loss needs
    probabilities, so it is None for a model that only gives decision scores.
    """
    y_true = np.asarray(y_true)
    metrics = metrics_from_confusion(confusion_counts(y_true, scores.argmax(axis=1)))

    # One class against the other two, which needs objects on both sides
    auc = [roc_auc_score(y_true == k, scores[:, k]) if 0 < np.sum(y_true == k) < len(y_true)
           else np.nan for k in range(N_CLASSES)]
    metrics["roc_auc"] = _per_class(auc)
    metrics["macro_roc_auc"] = _number(np.mean(auc))
    metrics["log_loss"] = (
        _number(log_loss(y_true, scores, labels=range(N_CLASSES))) if probabilities else None)
    return metrics
