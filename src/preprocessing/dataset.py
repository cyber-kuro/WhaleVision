"""PyTorch Dataset and DataLoaders that satisfy the Dev 3 -> Dev 1 contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .candidates import read_records
from .crops import extract_crop, to_model_input
from .io import load_image


# Rounded mean within-crop standard deviation of the training crops.
PIXEL_SCALE = 0.015


def normalize_crop(image: Tensor, scale: float = PIXEL_SCALE) -> Tensor:
    """Subtract each channel's median (the water color) and divide by a constant.

    Water color varies far more between scenes than whales vary from the water,
    so raw [0, 1] pixels hide the signal. The scale is fixed, not per crop, so
    the contrast difference between whales and plain water is kept.
    """
    median = image.flatten(1).median(dim=1).values
    return (image - median[:, None, None]) / scale


def augment(image: Tensor) -> Tensor:
    """Random flips, quarter turns, and mild brightness. Training only."""
    if torch.rand(1).item() < 0.5:
        image = image.flip(2)
    if torch.rand(1).item() < 0.5:
        image = image.flip(1)
    image = torch.rot90(image, int(torch.randint(0, 4, (1,)).item()), dims=(1, 2))
    gain = 0.9 + 0.2 * torch.rand(1).item()
    return (image * gain).clamp(0.0, 1.0)


class CandidateCropDataset(Dataset):
    """Crop candidates from source images on the fly.

    Each row needs: scene_id, candidate_id, x_px, y_px, label, crop_size and
    source_image (path relative to image_root).
    """

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        image_root: str | Path,
        training: bool = False,
        normalize: bool = True,
    ) -> None:
        for row in rows:
            if row["label"] not in (0, 1):
                raise ValueError(f"label must be 0 or 1, got {row['label']!r}.")
        self.rows = list(rows)
        self.image_root = Path(image_root)
        self.training = training
        self.normalize = normalize
        self._cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        name = str(row["source_image"])
        if name not in self._cache:
            self._cache[name] = load_image(self.image_root / name)
        crop = extract_crop(
            self._cache[name], row["x_px"], row["y_px"], int(row["crop_size"])
        )
        image = to_model_input(crop)
        if self.training:
            image = augment(image)
        if self.normalize:
            image = normalize_crop(image)
        return {
            "image": image,
            "label": int(row["label"]),
            "candidate_id": str(row["candidate_id"]),
            "scene_id": str(row["scene_id"]),
        }


def make_dataloaders(
    manifest_path: str | Path,
    image_root: str | Path,
    batch_size: int = 16,
    seed: int = 42,
    normalize: bool = True,
) -> dict[str, DataLoader]:
    """Build train/val/test loaders from the split stored in the manifest."""
    rows = read_records(manifest_path)
    loaders = {}
    for split in ("train", "val", "test"):
        selected = [row for row in rows if row["split"] == split]
        if not selected:
            raise ValueError(f"Manifest has no rows for split {split!r}.")
        training = split == "train"
        loaders[split] = DataLoader(
            CandidateCropDataset(
                selected, image_root, training=training, normalize=normalize
            ),
            batch_size=batch_size,
            shuffle=training,
            generator=torch.Generator().manual_seed(seed) if training else None,
        )
    return loaders
