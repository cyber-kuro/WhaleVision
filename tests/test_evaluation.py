"""Sanity tests for WhaleVision evaluation metrics."""

import pytest

from src.evaluation.metrics import (
    binary_classification_metrics,
    confusion_counts,
)


def test_confusion_counts_hand_calculated_example() -> None:
    # Four actual whales and four actual non-whales.
    # Predictions produce:
    # TP = 3, FP = 2, FN = 1, TN = 2
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 1, 0, 0]

    assert confusion_counts(y_true, y_pred) == (3, 2, 1, 2)


def test_metrics_hand_calculated_example() -> None:
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 1, 1, 0, 0]

    result = binary_classification_metrics(y_true, y_pred)

    # Precision = 3 / (3 + 2) = 0.60
    # Recall    = 3 / (3 + 1) = 0.75
    # F1        = 2 * 0.60 * 0.75 / (0.60 + 0.75) = 2/3
    assert result.true_positives == 3
    assert result.false_positives == 2
    assert result.false_negatives == 1
    assert result.true_negatives == 2
    assert result.precision == pytest.approx(0.60)
    assert result.recall == pytest.approx(0.75)
    assert result.f1 == pytest.approx(2 / 3)


def test_zero_positive_predictions_is_safe() -> None:
    y_true = [1, 0, 1, 0]
    y_pred = [0, 0, 0, 0]

    result = binary_classification_metrics(y_true, y_pred)

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_mismatched_lengths_raise_value_error() -> None:
    with pytest.raises(ValueError):
        confusion_counts([1, 0], [1])
