"""Integration Gate A: real Dev 3 DataLoaders through the Dev 1 experiment runner.

Usage: python -m src.preprocessing.gate_a [--raw-pixels]

Also scores a one-number contrast rule, chosen on training data, as a sanity
baseline. Run once per frozen configuration; do not tune on the test metrics.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.evaluation.metrics import binary_classification_metrics
from src.experiments.runner import run_experiment

from .candidates import read_records
from .dataset import CandidateCropDataset, make_dataloaders
from .download import RAW_DIR


def contrast_rule(manifest: Path, root: Path) -> dict[str, object]:
    """Threshold mean channel standard deviation; pick the cutoff by train F1."""
    rows = read_records(manifest)
    scores: dict[str, list[float]] = {}
    labels: dict[str, list[int]] = {}
    for split in ("train", "test"):
        data = CandidateCropDataset(
            [row for row in rows if row["split"] == split], root, normalize=False
        )
        items = [data[index] for index in range(len(data))]
        scores[split] = [item["image"].std(dim=(1, 2)).mean().item() for item in items]
        labels[split] = [item["label"] for item in items]

    def score(split: str, cutoff: float):
        predicted = [int(value >= cutoff) for value in scores[split]]
        return binary_classification_metrics(labels[split], predicted)

    cutoff = max(sorted(set(scores["train"])), key=lambda value: score("train", value).f1)
    return {"cutoff": cutoff, **asdict(score("test", cutoff))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/gate_a"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-pixels", action="store_true")
    args = parser.parse_args()

    loaders = make_dataloaders(
        args.manifest, args.root, seed=args.seed, normalize=not args.raw_pixels
    )
    result = run_experiment(
        loaders["train"],
        loaders["val"],
        loaders["test"],
        args.output / ("raw" if args.raw_pixels else "normalized"),
        model_name="baseline_cnn",
        epochs=args.epochs,
        learning_rate=1e-3,
        seed=args.seed,
        extra_config={"normalize": not args.raw_pixels, "batch_size": 16},
    )
    print("cnn", json.dumps(result["metrics"]))
    print("contrast_rule", json.dumps(contrast_rule(args.manifest, args.root)))


if __name__ == "__main__":
    main()
