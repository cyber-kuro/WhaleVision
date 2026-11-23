"""Comparison helpers for anomaly-only candidates vs classifier filtering.

Important:
    These functions compare performance *within the candidate set*.

If the anomaly detector never proposed a real whale, the classifier cannot
recover it. Full end-to-end whale recall therefore requires an additional
scene-level comparison against all annotated whales.
"""

from __future__ import annotations

from typing import Mapping, Sequence


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def compare_candidate_filtering(
    prediction_rows: Sequence[Mapping[str, object]],
) -> dict[str, int | float]:
    """Compare anomaly-only workload with classifier-filtered workload.

    Each row represents one anomaly candidate and must contain:
    - label: 0 non-whale / 1 whale
    - predicted_class: 0 non-whale / 1 whale

    Before classification, every anomaly candidate is assumed to require
    review. After classification, only predicted_class == 1 is retained.
    """
    if not prediction_rows:
        raise ValueError("prediction_rows must contain at least one candidate.")

    total_candidates = len(prediction_rows)

    whale_candidates = sum(int(row["label"]) == 1 for row in prediction_rows)
    non_whale_candidates = total_candidates - whale_candidates

    retained_rows = [
        row for row in prediction_rows if int(row["predicted_class"]) == 1
    ]
    retained_candidates = len(retained_rows)

    whales_retained = sum(int(row["label"]) == 1 for row in retained_rows)
    false_positives_after = sum(int(row["label"]) == 0 for row in retained_rows)

    false_positives_before = non_whale_candidates
    false_positives_removed = false_positives_before - false_positives_after

    return {
        "candidates_before": total_candidates,
        "candidates_after": retained_candidates,
        "candidate_reduction": total_candidates - retained_candidates,
        "candidate_reduction_fraction": _safe_divide(
            total_candidates - retained_candidates,
            total_candidates,
        ),
        "whale_candidates_before": whale_candidates,
        "whales_retained_after": whales_retained,
        "candidate_level_whale_recall_after": _safe_divide(
            whales_retained,
            whale_candidates,
        ),
        "false_positives_before": false_positives_before,
        "false_positives_after": false_positives_after,
        "false_positives_removed": false_positives_removed,
        "false_positive_reduction_fraction": _safe_divide(
            false_positives_removed,
            false_positives_before,
        ),
    }
