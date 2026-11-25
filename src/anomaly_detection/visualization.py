"""Check figures for detector output."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def save_overlay(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    candidates: Sequence[Mapping[str, Any]],
    path: str | Path,
    radius: float = 30.0,
) -> Path:
    """Save the image, its anomaly map, and circled candidates side by side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.clip(np.asarray(image)[:3].transpose(1, 2, 0), 0, 1)
    figure, axes = plt.subplots(1, 3, figsize=(15, 5.3))
    axes[0].imshow(rgb)
    axes[0].set_title("Image")
    axes[1].imshow(anomaly_map, cmap="magma", vmax=np.quantile(anomaly_map, 0.999))
    axes[1].set_title("Anomaly map")
    axes[2].imshow(rgb)
    axes[2].set_title(f"{len(candidates)} candidates")
    for row in candidates:
        axes[2].add_patch(
            Circle((row["x_px"], row["y_px"]), radius, fill=False, ec="orange", lw=1.5)
        )
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path
