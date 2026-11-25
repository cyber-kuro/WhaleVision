"""Anomaly map and thresholding (Robinson et al., 2025, section 3.3)."""

from __future__ import annotations

import numpy as np


def aggregate_channels(deviation: np.ndarray) -> np.ndarray:
    """Sum absolute deviations over channels: [C, H, W] -> [H, W]."""
    if deviation.ndim != 3:
        raise ValueError(f"Expected [C, H, W], got shape {deviation.shape}.")
    return np.abs(deviation).sum(axis=0)


def threshold_mask(
    anomaly_map: np.ndarray,
    threshold: float | None = None,
    quantile: float | None = None,
) -> tuple[np.ndarray, float]:
    """Return (mask, cutoff) using a fixed threshold or a quantile in (0, 1).

    Pixels strictly above the cutoff are kept, so a flat map gives no candidates.
    """
    if (threshold is None) == (quantile is None):
        raise ValueError("Give exactly one of threshold or quantile.")
    if quantile is not None:
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must be between 0 and 1.")
        threshold = float(np.quantile(anomaly_map, quantile))
    return anomaly_map > threshold, float(threshold)
