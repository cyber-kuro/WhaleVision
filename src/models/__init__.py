"""Deep-learning model definitions and training components.

Primary owner: Dev 1 — Project Manager + Deep Learning & Evaluation Engineer.
"""

from .baseline_cnn import BaselineCNN, predict_whale
from .training import (
    EpochResult,
    fit,
    set_seed,
    train_one_epoch,
    validate_one_epoch,
)
from .transfer import build_resnet18

__all__ = [
    "BaselineCNN",
    "predict_whale",
    "EpochResult",
    "fit",
    "set_seed",
    "train_one_epoch",
    "validate_one_epoch",
    "build_resnet18",
]
