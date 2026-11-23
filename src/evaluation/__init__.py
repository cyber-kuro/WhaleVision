"""Evaluation metrics, plots, predictions, comparisons, and error-analysis utilities.

Primary owner: Dev 1 — Project Manager + Deep Learning & Evaluation Engineer.
"""

from .combined import compare_candidate_filtering
from .inference import collect_predictions, save_predictions_csv
from .metrics import (
    BinaryClassificationMetrics,
    binary_classification_metrics,
    confusion_counts,
)
from .reporting import (
    confusion_matrix_2x2,
    metrics_summary,
    plot_confusion_matrix,
    plot_metric_history,
    plot_training_history,
)

__all__ = [
    "compare_candidate_filtering",
    "BinaryClassificationMetrics",
    "binary_classification_metrics",
    "confusion_counts",
    "collect_predictions",
    "save_predictions_csv",
    "confusion_matrix_2x2",
    "metrics_summary",
    "plot_confusion_matrix",
    "plot_metric_history",
    "plot_training_history",
]
