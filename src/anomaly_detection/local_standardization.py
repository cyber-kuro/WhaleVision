"""Rolling-window local standardization (Robinson et al., 2025, section 3.2.2).

Images are [C, H, W]. Edges are handled by repeating the border pixels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

EPSILON = 1e-8


def as_image(image: Any) -> np.ndarray:
    """Return a finite [C, H, W] float64 array from an array or CPU tensor."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError(f"Expected [C, H, W], got shape {array.shape}.")
    if array.size == 0:
        raise ValueError("Image is empty.")
    if not np.isfinite(array).all():
        raise ValueError("Image contains NaN or infinite values.")
    return array


def local_mean_variance(image: Any, kernel_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and variance of the k x k window around every pixel.

    Each channel's global mean is subtracted first. Variance is E[X^2] - E[X]^2,
    and over calm water both terms are large and nearly equal, so subtracting
    them directly loses precision.
    """
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer of at least 3.")
    array = as_image(image)
    offset = array.mean(axis=(1, 2), keepdims=True)
    centered = array - offset
    window = (1, kernel_size, kernel_size)
    mean = uniform_filter(centered, size=window, mode="nearest")
    squares = uniform_filter(centered**2, size=window, mode="nearest")
    return mean + offset, np.maximum(squares - mean**2, 0.0)


def standardize(image: Any, kernel_size: int = 51, epsilon: float = EPSILON) -> np.ndarray:
    """Return (X - local mean) / sqrt(local variance + epsilon), same shape as X."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    array = as_image(image)
    mean, variance = local_mean_variance(array, kernel_size)
    return (array - mean) / np.sqrt(variance + epsilon)
