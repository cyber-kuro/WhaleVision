"""Reporting and plotting helpers for WhaleVision experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.metrics import binary_classification_metrics


def confusion_matrix_2x2(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> np.ndarray:
    """Return [[TN, FP], [FN, TP]] for binary labels 0/1."""
    metrics = binary_classification_metrics(y_true, y_pred)
    return np.array(
        [
            [metrics.true_negatives, metrics.false_positives],
            [metrics.false_negatives, metrics.true_positives],
        ],
        dtype=int,
    )


def metrics_summary(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> dict[str, float | int]:
    """Return a serializable metric summary."""
    metrics = binary_classification_metrics(y_true, y_pred)

    return {
        "tp": metrics.true_positives,
        "fp": metrics.false_positives,
        "fn": metrics.false_negatives,
        "tn": metrics.true_negatives,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
    }


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    output_path: str | Path,
) -> Path:
    """Save a simple two-class confusion-matrix figure."""
    matrix = confusion_matrix_2x2(y_true, y_pred)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    image = ax.imshow(matrix)
    fig.colorbar(image, ax=ax)

    ax.set_xticks([0, 1], labels=["Non-whale", "Whale"])
    ax.set_yticks([0, 1], labels=["Non-whale", "Whale"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("WhaleVision Confusion Matrix")

    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def plot_training_history(
    history: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot train/validation loss from fit() history."""
    if not history:
        raise ValueError("history must contain at least one epoch.")

    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train"]["loss"]) for row in history]
    val_loss = [float(row["val"]["loss"]) for row in history]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    ax.plot(epochs, train_loss, marker="o", label="Train loss")
    ax.plot(epochs, val_loss, marker="o", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("WhaleVision Training History")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def plot_metric_history(
    history: Sequence[dict[str, Any]],
    output_path: str | Path,
    metric: str = "f1",
) -> Path:
    """Plot one train/validation metric from fit() history."""
    if not history:
        raise ValueError("history must contain at least one epoch.")

    epochs = [int(row["epoch"]) for row in history]

    try:
        train_values = [float(row["train"][metric]) for row in history]
        val_values = [float(row["val"][metric]) for row in history]
    except KeyError as exc:
        raise KeyError(f"Metric '{metric}' is not present in history.") from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots()
    ax.plot(epochs, train_values, marker="o", label=f"Train {metric}")
    ax.plot(epochs, val_values, marker="o", label=f"Validation {metric}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"WhaleVision {metric.upper()} History")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path
