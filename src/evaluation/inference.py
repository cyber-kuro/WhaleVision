"""Inference helpers for WhaleVision classifiers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn


def _extract_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    """Extract images, labels, candidate IDs, and scene IDs from a batch."""
    if isinstance(batch, dict):
        images = batch["image"]
        labels = batch["label"]
        batch_size = int(labels.shape[0])

        candidate_ids = batch.get(
            "candidate_id",
            [f"candidate-{i}" for i in range(batch_size)],
        )
        scene_ids = batch.get(
            "scene_id",
            ["unknown-scene" for _ in range(batch_size)],
        )

        candidate_ids = [str(value) for value in candidate_ids]
        scene_ids = [str(value) for value in scene_ids]

        return images, labels, candidate_ids, scene_ids

    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        images, labels = batch[0], batch[1]
        batch_size = int(labels.shape[0])
        return (
            images,
            labels,
            [f"candidate-{i}" for i in range(batch_size)],
            ["unknown-scene" for _ in range(batch_size)],
        )

    raise TypeError("Unsupported batch format.")


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    data_loader: Iterable[Any],
    device: torch.device | str = "cpu",
    whale_threshold: float = 0.50,
) -> list[dict[str, object]]:
    """Collect labels, thresholded predicted classes, and whale probabilities."""
    if not 0.0 <= whale_threshold <= 1.0:
        raise ValueError("whale_threshold must be between 0 and 1.")
    model.eval()
    model.to(device)

    rows: list[dict[str, object]] = []

    for batch in data_loader:
        images, labels, candidate_ids, scene_ids = _extract_batch(batch)
        images = images.to(device)
        labels = labels.to(device=device, dtype=torch.long)

        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        whale_probabilities = probabilities[:, 1]
        predictions = (whale_probabilities >= whale_threshold).to(dtype=torch.long)

        for index in range(labels.shape[0]):
            rows.append(
                {
                    "scene_id": scene_ids[index],
                    "candidate_id": candidate_ids[index],
                    "label": int(labels[index].item()),
                    "predicted_class": int(predictions[index].item()),
                    "whale_probability": float(whale_probabilities[index].item()),
                }
            )

    return rows


def save_predictions_csv(
    rows: list[dict[str, object]],
    output_path: str | Path,
) -> Path:
    """Save prediction rows as CSV and return the created path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "scene_id",
        "candidate_id",
        "label",
        "predicted_class",
        "whale_probability",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_path
