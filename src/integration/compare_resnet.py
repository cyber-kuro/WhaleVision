"""Experiment 2: pretrained ResNet-18 on the Experiment 1 folds and candidates.

Usage:
    python -m src.integration.compare_resnet --check     # no training
    python -m src.integration.compare_resnet             # pretrained (primary)
    python -m src.integration.compare_resnet --scratch   # secondary arm

Finished runs are saved one by one, so a disconnected session can be resumed.
The rules are fixed in docs/RESNET18_PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.inference import collect_predictions
from src.evaluation.thresholding import select_threshold_for_min_recall, sweep_thresholds
from src.integration.compare import (
    FOLDS,
    MIN_RECALL,
    SEEDS,
    annotation_rows,
    choose_detector,
    labeled_candidates,
    score_cutoff,
    summarize,
)
from src.models.training import fit, set_seed
from src.models.transfer import build_resnet18
from src.preprocessing import CandidateCropDataset, assign_splits, group_images
from src.preprocessing.build_dataset import load_sources
from src.preprocessing.download import RAW_DIR

EXPECTED = {
    "detector_alone": {"whales": 242, "whales_found": 233, "false_alarms": 53},
    "score_filter": {"whales": 242, "whales_found": 224, "false_alarms": 40},
}


def pool(parts: Sequence[Mapping[str, int]]) -> dict[str, int]:
    """Add up whales, whales found, and false alarms."""
    return {
        key: sum(part[key] for part in parts)
        for key in ("whales", "whales_found", "false_alarms")
    }


def prepare(root: Path, groups: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Rebuild the Experiment 1 folds, detectors, and candidates.

    groups replaces the inferred image groups, e.g. a stricter grouping.
    """
    images, boxes, _ = load_sources(root)
    folds = assign_splits(
        groups if groups is not None else group_images(images, boxes),
        {name: len(boxes[name]) for name in images},
        {str(i): 1 / FOLDS for i in range(FOLDS)},
        seed=42,
    )
    prepared = []
    for fold in range(FOLDS):
        test_names = sorted(n for n in images if folds[n] == str(fold))
        val_names = sorted(n for n in images if folds[n] == str((fold + 1) % FOLDS))
        train_names = sorted(set(images) - set(test_names) - set(val_names))
        config, _ = choose_detector(images, boxes, train_names)
        train, val, test = (
            labeled_candidates(images, boxes, names, config)
            for names in (train_names, val_names, test_names)
        )
        cutoff = score_cutoff(
            [r["label"] for r in val], [r["anomaly_score"] for r in val], MIN_RECALL
        )
        test_boxes = {name: boxes[name] for name in test_names}
        prepared.append(
            {
                "fold": fold,
                "config": config,
                "train": annotation_rows(images, boxes, train_names, 42) + train,
                "val": val,
                "test": test,
                "test_boxes": test_boxes,
                "detector_alone": summarize(test, test_boxes),
                "score_filter": summarize(
                    [r for r in test if r["anomaly_score"] >= cutoff], test_boxes
                ),
            }
        )
    return prepared


def pick_threshold(labels: Sequence[int], probabilities: Sequence[float]) -> float:
    """Apply the 0.90 recall rule; keep everything if no threshold qualifies."""
    try:
        chosen = select_threshold_for_min_recall(
            sweep_thresholds(labels, probabilities), MIN_RECALL
        )
    except ValueError:
        return 0.0
    return float(chosen["threshold"])


def run_one(
    data: Mapping[str, Any],
    root: Path,
    seed: int,
    epochs: int,
    pretrained: bool,
    device: str,
    checkpoint: Path,
) -> dict[str, Any]:
    """Train one ResNet-18 and score it on its test fold."""
    start = time.perf_counter()
    set_seed(seed)
    model = build_resnet18(pretrained=pretrained).to(device)
    train_loader = DataLoader(
        CandidateCropDataset(data["train"], root, training=True),
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(CandidateCropDataset(data["val"], root), batch_size=16)
    test_loader = DataLoader(CandidateCropDataset(data["test"], root), batch_size=16)
    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-4),
        criterion=nn.CrossEntropyLoss(),
        epochs=epochs,
        checkpoint_path=checkpoint,
        device=device,
    )
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model_state_dict"])
    val_rows = collect_predictions(model, val_loader, device=device)
    threshold = pick_threshold(
        [r["label"] for r in val_rows], [r["whale_probability"] for r in val_rows]
    )
    probability = {
        r["candidate_id"]: r["whale_probability"]
        for r in collect_predictions(model, test_loader, device=device)
    }
    checkpoint.unlink()  # about 45 MB each
    kept = [r for r in data["test"] if probability[r["candidate_id"]] >= threshold]
    return {
        "fold": data["fold"],
        "seed": seed,
        "pretrained": pretrained,
        "epochs": epochs,
        "device": device,
        "torch": torch.__version__,
        "threshold": threshold,
        "seconds": round(time.perf_counter() - start, 1),
        "test_scores": probability,
        **summarize(kept, data["test_boxes"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--output", type=Path, default=Path("data/processed/comparison_resnet"))
    parser.add_argument("--scratch", action="store_true", help="no pretrained weights")
    parser.add_argument("--check", action="store_true", help="verify candidates only")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        actual = pool([data[name] for data in prepared])
        print(name, actual)
        if actual != expected:
            raise SystemExit(f"{name} differs from Experiment 1: expected {expected}")
    print("Candidates match Experiment 1. Device:", device)
    if args.check:
        return

    arm = "scratch" if args.scratch else "pretrained"
    output = args.output / arm
    output.mkdir(parents=True, exist_ok=True)
    for data in prepared:
        for seed in SEEDS:
            path = output / f"fold{data['fold']}_seed{seed}.json"
            if path.exists():
                continue
            result = run_one(
                data, args.root, seed, 15, not args.scratch, device, output / "current.pt"
            )
            path.write_text(json.dumps(result, indent=2))
            result.pop("test_scores")
            print(json.dumps(result), flush=True)

    runs = [json.loads(path.read_text()) for path in sorted(output.glob("fold*_seed*.json"))]
    summary = {
        "arm": arm,
        "baselines": EXPECTED,
        **{f"seed_{s}": pool([r for r in runs if r["seed"] == s]) for s in SEEDS},
        "group_1_whales_found": {
            str(r["seed"]): r["whales_found"] for r in runs if r["fold"] == 0
        },
    }
    summary["helps"] = all(
        summary[f"seed_{s}"]["whales_found"] >= 224 and summary[f"seed_{s}"]["false_alarms"] < 40
        for s in SEEDS
    )
    (output / "summary.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
