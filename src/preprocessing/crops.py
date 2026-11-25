"""Crop extraction around candidate coordinates."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

MODEL_SIZE = 224
BorderMode = Literal["shift", "reflect"]


def window_start(center: float, size: int, limit: int) -> int:
    """Return the start of a size-long window kept fully inside [0, limit)."""
    return int(min(max(round(center - size / 2), 0), limit - size))


def extract_crop(
    image: np.ndarray,
    x_px: float,
    y_px: float,
    size: int,
    border: BorderMode = "shift",
) -> np.ndarray:
    """Cut a [C, size, size] crop centered on (x_px, y_px).

    border="shift" moves the window inside the image, so no pixels are invented.
    It is the default because padding would appear mainly around whales near an
    edge and the classifier could learn the padding instead of the whale.
    border="reflect" keeps the point centered and mirrors missing pixels.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected [C, H, W], got {image.shape}.")
    _, height, width = image.shape
    if not (0 <= x_px < width and 0 <= y_px < height):
        raise ValueError(f"Point ({x_px}, {y_px}) is outside a {width}x{height} image.")
    if size < 1:
        raise ValueError("size must be at least 1.")

    if border == "shift":
        if size > min(height, width):
            raise ValueError(f"Crop size {size} exceeds image {width}x{height}.")
        left = window_start(x_px, size, width)
        top = window_start(y_px, size, height)
        return image[:, top : top + size, left : left + size].copy()

    if border == "reflect":
        left = round(x_px - size / 2)
        top = round(y_px - size / 2)
        columns = np.pad(np.arange(width), size, mode="reflect")[
            left + size : left + 2 * size
        ]
        rows = np.pad(np.arange(height), size, mode="reflect")[
            top + size : top + 2 * size
        ]
        return image[:, rows][:, :, columns].copy()

    raise ValueError(f"Unsupported border mode: {border}")


def to_model_input(crop: np.ndarray, output_size: int = MODEL_SIZE) -> Tensor:
    """Resize a [3, h, w] crop to the float32 [3, 224, 224] model contract."""
    if crop.ndim != 3 or crop.shape[0] != 3:
        raise ValueError(f"Expected [3, h, w], got {crop.shape}.")
    tensor = torch.from_numpy(np.ascontiguousarray(crop)).float().unsqueeze(0)
    tensor = F.interpolate(
        tensor, size=(output_size, output_size), mode="bilinear", align_corners=False
    )
    return tensor.squeeze(0)
