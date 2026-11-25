"""Statistical anomaly-detection components inspired by the reference paper.

Primary owner: Dev 2 — Computer Vision & Anomaly Detection Engineer.
"""

from .anomaly_map import aggregate_channels, threshold_mask
from .candidates import CANDIDATE_FIELDS, extract_candidates, read_candidates, save_candidates
from .detector import DetectionResult, DetectorConfig, detect_candidates
from .local_standardization import local_mean_variance, standardize
from .visualization import save_overlay

__all__ = [
    "CANDIDATE_FIELDS",
    "DetectionResult",
    "DetectorConfig",
    "aggregate_channels",
    "detect_candidates",
    "extract_candidates",
    "local_mean_variance",
    "read_candidates",
    "save_candidates",
    "save_overlay",
    "standardize",
    "threshold_mask",
]
