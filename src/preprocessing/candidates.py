"""Candidate-record validation, storage, and ground-truth labeling."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .io import Box

REQUIRED_FIELDS = (
    "scene_id",
    "candidate_id",
    "x_px",
    "y_px",
    "anomaly_score",
    "component_area_px",
)


def as_rows(candidates: Any) -> list[dict[str, Any]]:
    """Accept a pandas DataFrame or an iterable of mappings."""
    if hasattr(candidates, "to_dict") and hasattr(candidates, "columns"):
        return candidates.to_dict("records")
    return [dict(row) for row in candidates]


def validate_candidates(candidates: Any) -> list[dict[str, Any]]:
    """Check Dev 2 records against the frozen contract and return them as rows."""
    rows = as_rows(candidates)
    seen: set[str] = set()
    for index, row in enumerate(rows):
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(f"Candidate {index} is missing fields: {missing}")
        candidate_id = str(row["candidate_id"])
        if candidate_id in seen:
            raise ValueError(f"Duplicate candidate_id {candidate_id!r}.")
        seen.add(candidate_id)
    return rows


def label_candidates(
    candidates: Any,
    boxes_by_scene: Mapping[str, Sequence[Box]],
    max_distance_px: float,
) -> list[dict[str, Any]]:
    """Label candidates 1 when within max_distance_px of a whale box center.

    Scenes must be listed in boxes_by_scene, even with no whales: an unannotated
    scene is not the same as a scene known to contain none.
    """
    if max_distance_px <= 0:
        raise ValueError("max_distance_px must be positive.")
    labeled = []
    for row in validate_candidates(candidates):
        scene = str(row["scene_id"])
        if scene not in boxes_by_scene:
            raise KeyError(f"Scene {scene!r} has no annotation entry.")
        distances = [
            math.hypot(float(row["x_px"]) - box.x_px, float(row["y_px"]) - box.y_px)
            for box in boxes_by_scene[scene]
        ]
        nearest = min(distances, default=math.inf)
        label = int(nearest <= max_distance_px)
        labeled.append(
            {
                **row,
                "label": label,
                "matching_distance": "" if math.isinf(nearest) else round(nearest, 3),
                "source_annotation_id": (
                    f"{scene}:{distances.index(nearest)}" if label else ""
                ),
            }
        )
    return labeled


def write_records(rows: Iterable[Mapping[str, Any]], path: str | Path) -> Path:
    """Write records to CSV."""
    rows = list(rows)
    if not rows:
        raise ValueError("No records to write.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read records written by write_records, restoring numeric fields."""
    numeric = {"x_px": float, "y_px": float, "label": int, "crop_size": int}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    for row in rows:
        for field, cast in numeric.items():
            if row.get(field) not in (None, ""):
                row[field] = cast(row[field])
    return rows
