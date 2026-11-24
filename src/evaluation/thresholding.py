"""Probability-threshold analysis for WhaleVision.

Threshold selection must be performed on validation data only. The selected
threshold should then be frozen before final test-set evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.metrics import binary_classification_metrics


def apply_threshold(
    whale_probabilities: Sequence[float],
    threshold: float,
) -> list[int]:
    """Convert whale probabilities into 0/1 predictions."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    return [1 if float(probability) >= threshold else 0 for probability in whale_probabilities]


def sweep_thresholds(
    y_true: Sequence[int],
    whale_probabilities: Sequence[float],
    thresholds: Iterable[float] | None = None,
) -> list[dict[str, float | int]]:
    """Evaluate classification metrics across probability thresholds."""
    if len(y_true) != len(whale_probabilities):
        raise ValueError("y_true and whale_probabilities must have the same length.")

    if len(y_true) == 0:
        raise ValueError("At least one example is required.")

    if thresholds is None:
        thresholds = [value / 100 for value in range(5, 100, 5)]

    rows: list[dict[str, float | int]] = []

    for threshold in thresholds:
        threshold = float(threshold)

        predictions = apply_threshold(
            whale_probabilities=whale_probabilities,
            threshold=threshold,
        )
        metrics = binary_classification_metrics(y_true, predictions)

        rows.append(
            {
                "threshold": threshold,
                "tp": metrics.true_positives,
                "fp": metrics.false_positives,
                "fn": metrics.false_negatives,
                "tn": metrics.true_negatives,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "predicted_positive": metrics.true_positives + metrics.false_positives,
            }
        )

    return rows


def select_threshold_for_min_recall(
    sweep_rows: Sequence[dict[str, float | int]],
    min_recall: float = 0.90,
) -> dict[str, float | int]:
    """Select the best validation threshold while protecting recall.

    Policy:
    1. keep only thresholds with recall >= min_recall;
    2. maximize precision;
    3. break precision ties with higher F1;
    4. break remaining ties with the higher threshold.

    Raises ValueError if no evaluated threshold satisfies the recall target.
    """
    if not 0.0 <= min_recall <= 1.0:
        raise ValueError("min_recall must be between 0 and 1.")

    eligible = [
        row
        for row in sweep_rows
        if float(row["recall"]) >= min_recall
    ]

    if not eligible:
        raise ValueError(
            f"No evaluated threshold satisfies minimum recall {min_recall:.3f}."
        )

    return max(
        eligible,
        key=lambda row: (
            float(row["precision"]),
            float(row["f1"]),
            float(row["threshold"]),
        ),
    )


def plot_threshold_metrics(
    sweep_rows: Sequence[dict[str, float | int]],
    output_path: str | Path,
) -> Path:
    """Plot precision, recall, and F1 against the decision threshold."""
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty.")

    thresholds = [float(row["threshold"]) for row in sweep_rows]
    precision = [float(row["precision"]) for row in sweep_rows]
    recall = [float(row["recall"]) for row in sweep_rows]
    f1 = [float(row["f1"]) for row in sweep_rows]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    ax.plot(thresholds, precision, marker="o", label="Precision")
    ax.plot(thresholds, recall, marker="o", label="Recall")
    ax.plot(thresholds, f1, marker="o", label="F1")
    ax.set_xlabel("Whale probability threshold")
    ax.set_ylabel("Metric value")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Validation Metrics vs Decision Threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def plot_precision_recall_curve(
    sweep_rows: Sequence[dict[str, float | int]],
    output_path: str | Path,
) -> Path:
    """Plot precision versus recall for the evaluated thresholds."""
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty.")

    recall = [float(row["recall"]) for row in sweep_rows]
    precision = [float(row["precision"]) for row in sweep_rows]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    ax.plot(recall, precision, marker="o")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Validation Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path
