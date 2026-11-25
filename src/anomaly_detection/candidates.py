"""Connected-component candidates in the frozen contract format."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from scipy import ndimage

CANDIDATE_FIELDS = (
    "scene_id",
    "candidate_id",
    "x_px",
    "y_px",
    "anomaly_score",
    "component_area_px",
)


def extract_candidates(
    mask: np.ndarray,
    anomaly_map: np.ndarray,
    scene_id: str,
    min_area_px: int = 1,
) -> list[dict[str, Any]]:
    """Turn a mask into one record per 8-connected region.

    x_px / y_px are the region centroid (column / row). anomaly_score is the mean
    anomaly value in the region. IDs are numbered top to bottom, then left to
    right, after area filtering, so equal inputs give equal IDs.
    """
    if mask.ndim != 2 or mask.shape != anomaly_map.shape:
        raise ValueError("mask and anomaly_map must be 2-D with the same shape.")
    if min_area_px < 1:
        raise ValueError("min_area_px must be at least 1.")
    if not scene_id:
        raise ValueError("scene_id is required.")

    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return []
    index = np.arange(1, count + 1)
    areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    centers = np.asarray(ndimage.center_of_mass(mask, labels, index))
    scores = np.asarray(ndimage.mean(anomaly_map, labels, index))

    kept = sorted(
        (float(centers[i][0]), float(centers[i][1]), i)
        for i in range(count)
        if areas[i] >= min_area_px
    )
    return [
        {
            "scene_id": scene_id,
            "candidate_id": f"{scene_id}_c{number:05d}",
            "x_px": x,
            "y_px": y,
            "anomaly_score": float(scores[i]),
            "component_area_px": int(areas[i]),
        }
        for number, (y, x, i) in enumerate(kept)
    ]


def save_candidates(rows: Iterable[Mapping[str, Any]], path: str | Path) -> Path:
    """Write candidates to CSV. An empty set still writes the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_candidates(path: str | Path) -> list[dict[str, Any]]:
    """Read candidates written by save_candidates."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    for row in rows:
        for field in ("x_px", "y_px", "anomaly_score"):
            row[field] = float(row[field])
        row["component_area_px"] = int(row["component_area_px"])
    return rows
