"""Leakage-aware grouping and train/val/test assignment."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.signal import fftconvolve

from .io import Box


def max_similarity(template: np.ndarray, image: np.ndarray) -> float:
    """Return the peak normalized cross-correlation of a template in an image."""
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise ValueError("Template must fit inside the image.")
    centered = template - template.mean()
    norm = np.sqrt((centered**2).sum())
    if norm < 1e-6:
        return 0.0
    ones = np.ones_like(template)
    total = fftconvolve(image, ones, mode="valid")
    squares = fftconvolve(image**2, ones, mode="valid")
    local = np.sqrt(np.maximum(squares - total**2 / template.size, 1e-8))
    return float((fftconvolve(image, centered[::-1, ::-1], mode="valid") / (norm * local)).max())


def _patch(gray: np.ndarray, box: Box, minimum: int = 16) -> np.ndarray:
    height, width = gray.shape
    half_w, half_h = max(box.width, minimum) / 2, max(box.height, minimum) / 2
    return gray[
        max(int(box.y_px - half_h), 0) : min(int(box.y_px + half_h), height),
        max(int(box.x_px - half_w), 0) : min(int(box.x_px + half_w), width),
    ]


def find_duplicate_pairs(
    images: Mapping[str, np.ndarray],
    boxes: Mapping[str, Sequence[Box]],
    threshold: float = 0.9,
) -> list[tuple[str, str, float]]:
    """Find image pairs in which the same whale pixels appear (any offset)."""
    # Scale to 0-255 so the variance floor is negligible for real imagery.
    gray = {key: image.mean(axis=0).astype(np.float64) * 255 for key, image in images.items()}
    pairs: dict[tuple[str, str], float] = {}
    for key in images:
        for box in boxes.get(key, ()):
            patch = _patch(gray[key], box)
            for other in images:
                if other == key:
                    continue
                score = max_similarity(patch, gray[other])
                if score >= threshold:
                    pair = (min(key, other), max(key, other))
                    pairs[pair] = max(score, pairs.get(pair, 0.0))
    return [(a, b, score) for (a, b), score in sorted(pairs.items())]


def group_images(
    images: Mapping[str, np.ndarray],
    boxes: Mapping[str, Sequence[Box]],
    color_tolerance: float = 2.0,
    duplicate_threshold: float = 0.9,
) -> dict[str, int]:
    """Group images likely to come from the same scene.

    Images join when they share whale pixels, or when their median background
    color differs by at most color_tolerance (0-255 units) in every channel.
    Groups are inferred; they are not satellite scene IDs.
    """
    keys = sorted(images)
    parent = {key: key for key in keys}

    def root(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a: str, b: str) -> None:
        low, high = sorted((root(a), root(b)))
        parent[high] = low

    color = {key: np.median(images[key].reshape(3, -1), axis=1) * 255 for key in keys}
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if np.abs(color[a] - color[b]).max() <= color_tolerance + 1e-4:
                join(a, b)
    for a, b, _ in find_duplicate_pairs(images, boxes, duplicate_threshold):
        join(a, b)

    numbers = {r: n for n, r in enumerate(sorted({root(key) for key in keys}))}
    return {key: numbers[root(key)] for key in keys}


def assign_splits(
    groups: Mapping[str, int],
    weights: Mapping[str, int],
    fractions: Mapping[str, float] | None = None,
    seed: int = 42,
) -> dict[str, str]:
    """Assign whole groups to splits, largest first, to match the fractions."""
    fractions = dict(fractions or {"train": 0.6, "val": 0.2, "test": 0.2})
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1.")
    size: dict[int, int] = defaultdict(int)
    for key, group in groups.items():
        size[group] += weights[key]

    order = sorted(size)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda group: -size[group])
    total = sum(size.values())
    filled = {name: 0 for name in fractions}
    chosen: dict[int, str] = {}
    for group in order:
        name = max(fractions, key=lambda s: fractions[s] * total - filled[s])
        chosen[group] = name
        filled[name] += size[group]
    return {key: chosen[group] for key, group in groups.items()}


def find_leakage(
    rows: Sequence[Mapping[str, Any]],
    duplicate_pairs: Sequence[tuple[str, str, float]] = (),
) -> list[str]:
    """Return a description of every split violation; empty means none found."""
    problems = []
    for field in ("scene_id", "source_image", "candidate_id"):
        splits: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            splits[str(row[field])].add(str(row["split"]))
        problems += [
            f"{field} {value} is in {sorted(names)}"
            for value, names in sorted(splits.items())
            if len(names) > 1
        ]
    by_image = {str(row["source_image"]): str(row["split"]) for row in rows}
    problems += [
        f"same whale in {a} and {b}"
        for a, b, _ in duplicate_pairs
        if a in by_image and b in by_image and by_image[a] != by_image[b]
    ]
    return problems
