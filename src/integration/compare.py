"""Detector alone vs detector + CNN, with grouped cross-validation.

Usage: python -m src.integration.compare
The rules are fixed in docs/COMPARISON_PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.anomaly_detection import DetectorConfig, aggregate_channels, detect_candidates, standardize
from src.anomaly_detection.candidates import extract_candidates
from src.evaluation.inference import collect_predictions
from src.evaluation.thresholding import select_threshold_for_min_recall, sweep_thresholds
from src.models.baseline_cnn import BaselineCNN
from src.models.training import fit, set_seed
from src.preprocessing import CandidateCropDataset, assign_splits, group_images, label_candidates
from src.preprocessing.build_dataset import load_sources, sample_background
from src.preprocessing.download import RAW_DIR
from src.preprocessing.io import Box

KERNELS = (31, 51, 81)
QUANTILES = (0.98, 0.99, 0.995, 0.998, 0.999)
MIN_AREAS = (4, 9)
MATCH_PX = 24.0
CROP = 64
MIN_RECALL = 0.90
TRAIN_RECALL = 0.95
FOLDS = 5
SEEDS = (42, 0, 1)


def stem(name: str) -> str:
    """Return a stable scene identifier for a source image path."""
    return name.removesuffix(".tif").replace("/", "_")


def whales_found(
    candidates: Sequence[Mapping[str, Any]], boxes: Mapping[str, Sequence[Box]]
) -> int:
    """Count whale boxes that have at least one candidate within MATCH_PX."""
    by_scene: dict[str, list[tuple[float, float]]] = {}
    for row in candidates:
        by_scene.setdefault(row["scene_id"], []).append((row["x_px"], row["y_px"]))
    return sum(
        any(
            math.hypot(x - box.x_px, y - box.y_px) <= MATCH_PX
            for x, y in by_scene.get(stem(name), ())
        )
        for name, found in boxes.items()
        for box in found
    )


def choose_detector(
    images: Mapping[str, np.ndarray],
    boxes: Mapping[str, Sequence[Box]],
    names: Sequence[str],
) -> tuple[DetectorConfig, dict[str, float]]:
    """Pick detector settings on the training images only."""
    total = sum(len(boxes[name]) for name in names)
    subset = {name: boxes[name] for name in names}
    options = []
    for kernel in KERNELS:
        maps = {name: aggregate_channels(standardize(images[name], kernel)) for name in names}
        pooled = np.concatenate([values.ravel() for values in maps.values()])
        for quantile, area in itertools.product(QUANTILES, MIN_AREAS):
            cutoff = float(np.quantile(pooled, quantile))
            rows = [
                row
                for name in names
                for row in extract_candidates(maps[name] > cutoff, maps[name], stem(name), area)
            ]
            recall = whales_found(rows, subset) / total
            config = DetectorConfig(kernel_size=kernel, threshold=cutoff, min_area_px=area)
            options.append((recall, len(rows), config, quantile))
    eligible = [option for option in options if option[0] >= TRAIN_RECALL]
    if eligible:
        best = min(eligible, key=lambda option: (option[1], -option[0]))
    else:
        best = max(options, key=lambda option: (option[0], -option[1]))
    return best[2], {"train_recall": best[0], "train_candidates": best[1], "quantile": best[3]}


def labeled_candidates(
    images: Mapping[str, np.ndarray],
    boxes: Mapping[str, Sequence[Box]],
    names: Sequence[str],
    config: DetectorConfig,
) -> list[dict[str, Any]]:
    """Run the detector and attach labels plus what the cropper needs."""
    rows: list[dict[str, Any]] = []
    for name in names:
        rows += [
            {**row, "source_image": name, "crop_size": CROP}
            for row in detect_candidates(images[name], stem(name), config).candidates
        ]
    return label_candidates(rows, {stem(name): boxes[name] for name in names}, MATCH_PX)


def annotation_rows(
    images: Mapping[str, np.ndarray],
    boxes: Mapping[str, Sequence[Box]],
    names: Sequence[str],
    seed: int,
) -> list[dict[str, Any]]:
    """Whale and background crops for training."""
    import random

    rows = []
    for name in names:
        shape = images[name].shape[1:]
        background = sample_background(
            shape, boxes[name], CROP, 2, random.Random(f"{seed}:{name}")
        )
        points = [(box.x_px, box.y_px, 1, f"w{i}") for i, box in enumerate(boxes[name])]
        points += [(x, y, 0, f"b{i}") for i, (x, y) in enumerate(background)]
        rows += [
            {
                "scene_id": stem(name),
                "candidate_id": f"{stem(name)}_{suffix}",
                "x_px": x,
                "y_px": y,
                "label": label,
                "source_image": name,
                "crop_size": CROP,
            }
            for x, y, label, suffix in points
        ]
    return rows


def score_cutoff(labels: Sequence[int], scores: Sequence[float], min_recall: float) -> float:
    """Highest-precision score cutoff that keeps at least min_recall of whales."""
    total = sum(labels)
    if total == 0:
        raise ValueError("No whale candidates to choose a cutoff from.")
    best: tuple[float, float] | None = None
    for cutoff in sorted(set(scores)):
        kept = [label for label, score in zip(labels, scores) if score >= cutoff]
        if sum(kept) / total >= min_recall:
            option = (sum(kept) / len(kept), cutoff)
            best = max(best, option) if best else option
    assert best is not None  # the lowest cutoff keeps everything
    return best[1]


def summarize(
    kept: Sequence[Mapping[str, Any]], boxes: Mapping[str, Sequence[Box]]
) -> dict[str, int]:
    """Whales found and false alarms for a set of kept candidates."""
    return {
        "whales": sum(len(found) for found in boxes.values()),
        "whales_found": whales_found(kept, boxes),
        "false_alarms": sum(row["label"] == 0 for row in kept),
        "kept": len(kept),
    }


def train_and_predict(
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    test: Sequence[Mapping[str, Any]],
    root: Path,
    seed: int,
    epochs: int,
    checkpoint: Path,
) -> tuple[float, dict[str, float], dict[str, Any]]:
    """Train, choose the threshold on validation, and return test probabilities."""
    set_seed(seed)
    model = BaselineCNN()
    loader = DataLoader(
        CandidateCropDataset(train, root, training=True),
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(CandidateCropDataset(val, root), batch_size=16)
    fit(
        model=model,
        train_loader=loader,
        val_loader=val_loader,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        criterion=nn.CrossEntropyLoss(),
        epochs=epochs,
        checkpoint_path=checkpoint,
        device="cpu",
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model_state_dict"])
    val_rows = collect_predictions(model, val_loader)
    chosen = select_threshold_for_min_recall(
        sweep_thresholds(
            [row["label"] for row in val_rows], [row["whale_probability"] for row in val_rows]
        ),
        MIN_RECALL,
    )
    test_rows = collect_predictions(
        model, DataLoader(CandidateCropDataset(test, root), batch_size=16)
    )
    probabilities = {row["candidate_id"]: row["whale_probability"] for row in test_rows}
    return float(chosen["threshold"]), probabilities, chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--output", type=Path, default=Path("data/processed/comparison"))
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    images, boxes, _ = load_sources(args.root)
    groups = group_images(images, boxes)
    folds = assign_splits(
        groups,
        {name: len(boxes[name]) for name in images},
        {str(i): 1 / FOLDS for i in range(FOLDS)},
        seed=42,
    )
    results: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        test_names = sorted(n for n in images if folds[n] == str(fold))
        val_names = sorted(n for n in images if folds[n] == str((fold + 1) % FOLDS))
        train_names = sorted(set(images) - set(test_names) - set(val_names))
        config, chosen = choose_detector(images, boxes, train_names)
        train, val, test = (
            labeled_candidates(images, boxes, names, config)
            for names in (train_names, val_names, test_names)
        )
        test_boxes = {name: boxes[name] for name in test_names}
        cutoff = score_cutoff(
            [r["label"] for r in val], [r["anomaly_score"] for r in val], MIN_RECALL
        )
        record: dict[str, Any] = {
            "fold": fold,
            "images": len(test_names),
            "detector": {**config.__dict__, **chosen},
            "train_candidates": [sum(r["label"] == v for r in train) for v in (1, 0)],
            "detector_alone": summarize(test, test_boxes),
            "score_filter": {
                "cutoff": cutoff,
                **summarize([r for r in test if r["anomaly_score"] >= cutoff], test_boxes),
            },
            "cnn": {},
        }
        rows = annotation_rows(images, boxes, train_names, 42) + train
        for seed in SEEDS:
            threshold, probability, validation = train_and_predict(
                rows, val, test, args.root, seed, args.epochs,
                args.output / f"fold{fold}_seed{seed}.pt",
            )
            kept = [r for r in test if probability[r["candidate_id"]] >= threshold]
            record["cnn"][str(seed)] = {
                "threshold": threshold,
                "val_recall": validation["recall"],
                "val_precision": validation["precision"],
                **summarize(kept, test_boxes),
            }
        results.append(record)
        print(json.dumps(record), flush=True)

    def pooled(pick) -> dict[str, int]:
        parts = [pick(record) for record in results]
        return {k: sum(p[k] for p in parts) for k in ("whales", "whales_found", "false_alarms")}

    summary = {
        "detector_alone": pooled(lambda r: r["detector_alone"]),
        "score_filter": pooled(lambda r: r["score_filter"]),
        **{f"cnn_seed_{s}": pooled(lambda r, s=s: r["cnn"][str(s)]) for s in SEEDS},
    }
    (args.output / "results.json").write_text(
        json.dumps({"summary": summary, "folds": results}, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
