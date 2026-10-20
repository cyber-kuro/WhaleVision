"""Binary classification metrics for WhaleVision.

The positive class is a whale by default:
    1 = whale
    0 = non-whale

These utilities intentionally avoid hiding the underlying confusion-matrix
counts so the team can understand exactly how precision, recall, and F1 are
computed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class BinaryClassificationMetrics:
    """Container for binary classification counts and derived metrics."""

    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    f1: float


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    """Return numerator / denominator, or 0.0 when denominator is zero."""
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def confusion_counts(
    y_true: Sequence[int] | Iterable[int],
    y_pred: Sequence[int] | Iterable[int],
    positive_label: int = 1,
) -> tuple[int, int, int, int]:
    """Return TP, FP, FN, TN for binary labels.

    Parameters
    ----------
    y_true:
        Ground-truth labels.
    y_pred:
        Predicted labels.
    positive_label:
        Label treated as the positive class. WhaleVision uses 1 for whale.

    Raises
    ------
    ValueError
        If y_true and y_pred do not have the same length.
    """
    truth = list(y_true)
    pred = list(y_pred)

    if len(truth) != len(pred):
        raise ValueError(
            f"y_true and y_pred must have the same length; "
            f"got {len(truth)} and {len(pred)}."
        )

    tp = fp = fn = tn = 0

    for actual, predicted in zip(truth, pred):
        actual_positive = actual == positive_label
        predicted_positive = predicted == positive_label

        if actual_positive and predicted_positive:
            tp += 1
        elif not actual_positive and predicted_positive:
            fp += 1
        elif actual_positive and not predicted_positive:
            fn += 1
        else:
            tn += 1

    return tp, fp, fn, tn


def binary_classification_metrics(
    y_true: Sequence[int] | Iterable[int],
    y_pred: Sequence[int] | Iterable[int],
    positive_label: int = 1,
) -> BinaryClassificationMetrics:
    """Compute TP, FP, FN, TN, precision, recall, and F1.

    Precision answers:
        Of the candidates predicted as whales, how many were actually whales?

    Recall answers:
        Of all actual whales in the evaluated set, how many did we find?

    F1 is the harmonic mean of precision and recall.
    """
    tp, fp, fn, tn = confusion_counts(
        y_true=y_true,
        y_pred=y_pred,
        positive_label=positive_label,
    )

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2.0 * precision * recall, precision + recall)

    return BinaryClassificationMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        precision=precision,
        recall=recall,
        f1=f1,
    )
