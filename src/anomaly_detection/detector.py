"""Full candidate generator: image in, contract records out."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .anomaly_map import aggregate_channels, threshold_mask
from .candidates import extract_candidates
from .local_standardization import EPSILON, standardize


@dataclass(frozen=True)
class DetectorConfig:
    """All settings needed to reproduce a run.

    Set threshold to use a fixed cutoff; quantile is then ignored. min_area_px
    depends on resolution: the paper's 1.5 m^2 is about 17 px at 0.3 m/px and
    6 px at 0.5 m/px. The window should be clearly larger than a whale, because
    a whale that fills its window raises its own variance and hides itself.
    """

    kernel_size: int = 51
    quantile: float = 0.9999
    threshold: float | None = None
    min_area_px: int = 1
    epsilon: float = EPSILON


@dataclass(frozen=True)
class DetectionResult:
    """Detector output plus what is needed to explain it."""

    candidates: list[dict[str, Any]]
    anomaly_map: np.ndarray
    mask: np.ndarray
    cutoff: float
    seconds: float
    config: dict[str, Any]


def detect_candidates(
    image: Any, scene_id: str, config: DetectorConfig | None = None
) -> DetectionResult:
    """Run standardization, aggregation, thresholding, and region extraction."""
    config = config or DetectorConfig()
    start = time.perf_counter()
    deviation = standardize(image, config.kernel_size, config.epsilon)
    anomaly_map = aggregate_channels(deviation)
    if config.threshold is not None:
        mask, cutoff = threshold_mask(anomaly_map, threshold=config.threshold)
    else:
        mask, cutoff = threshold_mask(anomaly_map, quantile=config.quantile)
    candidates = extract_candidates(mask, anomaly_map, scene_id, config.min_area_px)
    return DetectionResult(
        candidates=candidates,
        anomaly_map=anomaly_map,
        mask=mask,
        cutoff=cutoff,
        seconds=time.perf_counter() - start,
        config=asdict(config),
    )
