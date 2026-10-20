"""Evaluation metrics, plots, comparisons, and error-analysis utilities.

Primary owner: Dev 1 — Project Manager + Deep Learning & Evaluation Engineer.
"""

from .metrics import (
    BinaryClassificationMetrics,
    binary_classification_metrics,
    confusion_counts,
)

__all__ = [
    "BinaryClassificationMetrics",
    "binary_classification_metrics",
    "confusion_counts",
]
