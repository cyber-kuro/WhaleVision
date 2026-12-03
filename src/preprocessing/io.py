"""Image and annotation loaders.

Images are returned as float32 arrays shaped [3, H, W] scaled to [0, 1].
Pixel coordinates follow the contract: x = column, y = row, origin upper-left.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Box:
    """Bounding box in pixels; (x_px, y_px) is the box center."""

    x_px: float
    y_px: float
    width: float
    height: float

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return (left, top, right, bottom)."""
        return (
            self.x_px - self.width / 2,
            self.y_px - self.height / 2,
            self.x_px + self.width / 2,
            self.y_px + self.height / 2,
        )


def to_chw_float(array: np.ndarray) -> np.ndarray:
    """Convert a grayscale or HWC uint8/uint16 image to [3, H, W] in [0, 1]."""
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"Expected HxW or HxWxC (C>=3), got {array.shape}.")
    if array.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Expected uint8 or uint16 pixels, got {array.dtype}.")

    scale = np.iinfo(array.dtype).max
    return (array[:, :, :3].astype(np.float32) / scale).transpose(2, 0, 1)


def load_image(path: str | Path) -> np.ndarray:
    """Load an image file as float32 [3, H, W] in [0, 1]."""
    with Image.open(path) as image:
        if image.mode in ("P", "1", "LA", "CMYK"):
            image = image.convert("RGB")
        return to_chw_float(np.asarray(image))


def load_yolo_boxes(path: str | Path, width: int, height: int) -> list[Box]:
    """Load 'class cx cy w h' rows (normalized 0-1) as pixel boxes."""
    boxes: list[Box] = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path}:{number}: expected 5 values, got {len(parts)}.")
        cx, cy, w, h = (float(value) for value in parts[1:])
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, w, h)):
            raise ValueError(f"{path}:{number}: values must be in [0, 1].")
        boxes.append(Box(cx * width, cy * height, w * width, h * height))
    return boxes
