"""Data loading, preprocessing, annotation handling, and candidate-crop utilities.

Primary owner: Dev 3 — Data & Preprocessing Engineer.
"""

from .candidates import label_candidates, read_records, validate_candidates, write_records
from .crops import extract_crop, to_model_input
from .dataset import CandidateCropDataset, make_dataloaders
from .io import load_image, load_yolo_boxes
from .splits import assign_splits, find_leakage, group_images

__all__ = [
    "CandidateCropDataset",
    "assign_splits",
    "extract_crop",
    "find_leakage",
    "group_images",
    "label_candidates",
    "load_image",
    "load_yolo_boxes",
    "make_dataloaders",
    "read_records",
    "to_model_input",
    "validate_candidates",
    "write_records",
]
