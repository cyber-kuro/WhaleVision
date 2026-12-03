"""Score the hard-negative patches with fine-tuned ResNet-18 models.

Usage: python -m src.integration.stress_test
The rules are fixed in docs/STRESS_TEST_PROTOCOL.md.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.anomaly_detection import detect_candidates
from src.evaluation.inference import collect_predictions
from src.integration.compare import CROP, summarize
from src.integration.compare_resnet import EXPECTED, pick_threshold, pool, prepare
from src.models.training import fit, set_seed
from src.models.transfer import build_resnet18
from src.preprocessing import CandidateCropDataset
from src.preprocessing.download import RAW_DIR
from src.preprocessing.io import load_image

SEED = 42
CATEGORIES = ("boat", "whitecap", "calm")


def load_patches(csv_path, folder):
    """Read the patch list and check that every patch is a 128x128 color image."""
    with open(csv_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["label"] not in CATEGORIES:
            raise ValueError(f"Unknown category {row['label']!r}.")
        shape = load_image(folder / row["file_name"]).shape
        if shape != (3, 128, 128):
            raise ValueError(f"{row['file_name']} has shape {shape}.")
    return rows


def patch_row(name, candidate_id, x, y):
    return {
        "scene_id": name, "candidate_id": candidate_id, "x_px": x, "y_px": y,
        "label": 0, "source_image": name, "crop_size": CROP,
    }


def scores(model, rows, root, device):
    """Return the whale probability of every row, by candidate_id."""
    if not rows:
        return {}
    loader = DataLoader(CandidateCropDataset(rows, root), batch_size=16)
    return {
        r["candidate_id"]: r["whale_probability"]
        for r in collect_predictions(model, loader, device=device)
    }


def train(data, root, device, epochs=15, pretrained=True, seed=SEED):
    """Train one arm 1 model. Returns the model and its validation threshold."""
    set_seed(seed)
    model = build_resnet18(pretrained=pretrained).to(device)
    train_loader = DataLoader(
        CandidateCropDataset(data["train"], root, training=True),
        batch_size=16,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(CandidateCropDataset(data["val"], root), batch_size=16)
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "best.pt"
        fit(
            model, train_loader, val_loader, torch.optim.Adam(model.parameters(), lr=1e-4),
            nn.CrossEntropyLoss(), epochs, checkpoint, device,
        )
        model.load_state_dict(torch.load(checkpoint, map_location=device)["model_state_dict"])
    val = collect_predictions(model, val_loader, device=device)
    return model, pick_threshold(
        [r["label"] for r in val], [r["whale_probability"] for r in val]
    )


def score_patches(model, threshold, config, patches, folder, device):
    """Score each patch's center crop and the detector's candidates in it."""
    center = scores(
        model, [patch_row(p["file_name"], p["file_name"], 64.0, 64.0) for p in patches],
        folder, device,
    )
    found = {
        p["file_name"]: detect_candidates(
            load_image(folder / p["file_name"]), p["file_name"], config
        ).candidates
        for p in patches
    }
    candidate_scores = scores(
        model,
        [patch_row(n, c["candidate_id"], c["x_px"], c["y_px"]) for n, cs in found.items() for c in cs],
        folder, device,
    )
    return [
        {
            "file_name": p["file_name"],
            "category": p["label"],
            "center_score": center[p["file_name"]],
            "center_whale": center[p["file_name"]] >= threshold,
            "candidates": [
                {**{k: c[k] for k in ("x_px", "y_px")}, "score": candidate_scores[c["candidate_id"]]}
                for c in found[p["file_name"]]
            ],
            "kept": sum(candidate_scores[c["candidate_id"]] >= threshold for c in found[p["file_name"]]),
        }
        for p in patches
    ]


def count(rows):
    """Count flagged patches per category."""
    result = {}
    for category in CATEGORIES:
        group = [r for r in rows if r["category"] == category]
        result[category] = {
            "patches": len(group),
            "center_called_whale": sum(r["center_whale"] for r in group),
            "detector_flagged": sum(bool(r["candidates"]) for r in group),
            "pipeline_called_whale": sum(r["kept"] > 0 for r in group),
        }
    return result


def draw(runs, folder, path):
    """Save a picture of every patch with how many models called it a whale."""
    patches = sorted(runs[0]["patches"], key=lambda r: CATEGORIES.index(r["category"]))
    columns = 9
    rows = -(-len(patches) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(17, 2.3 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, patch in zip(axes.flat, patches):
        name = patch["file_name"]
        same = [r for run in runs for r in run["patches"] if r["file_name"] == name]
        center = sum(r["center_whale"] for r in same)
        pipeline = sum(r["kept"] > 0 for r in same)
        image = load_image(folder / name)
        low, high = np.percentile(image, 0.5), np.percentile(image, 99.8)
        axis.imshow(np.clip((image - low) / max(high - low, 1e-6), 0, 1).transpose(1, 2, 0))
        axis.add_patch(plt.Rectangle((32, 32), 64, 64, fill=False, ec="yellow", lw=1))
        axis.set_title(
            f"{patch['category']}\nbox {center}/{len(runs)}, pipeline {pipeline}/{len(runs)}",
            fontsize=8,
            color="red" if center or pipeline else "green",
        )
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)


def read_result(path):
    """Return a finished result, or None if it is missing or cut off."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--csv", type=Path, default=Path("data/hard_negatives.csv"))
    parser.add_argument("--patches", type=Path, default=Path("data/processed/hard_negatives"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/comparison_resnet"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = args.output / "stress_test"
    output.mkdir(parents=True, exist_ok=True)

    patches = load_patches(args.csv, args.patches)
    print(len(patches), "patches loaded", flush=True)
    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        if pool([data[name] for data in prepared]) != expected:
            raise SystemExit(f"{name} differs from Experiment 1")
    print("Candidates match Experiment 1. Device:", device, flush=True)

    runs = []
    for data in prepared:
        fold = data["fold"]
        path = output / f"fold{fold}_seed{SEED}.json"
        weights = output / f"resnet18_fold{fold}_seed{SEED}.pt"
        result = read_result(path)
        if result is None:
            model, threshold = train(data, args.root, device)
            test = scores(model, data["test"], args.root, device)
            kept = [r for r in data["test"] if test[r["candidate_id"]] >= threshold]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "threshold": threshold,
                    "detector": data["config"].__dict__,
                },
                weights,
            )
            rows = score_patches(model, threshold, data["config"], patches, args.patches, device)
            result = {
                "fold": fold, "seed": SEED, "threshold": threshold,
                "own_test_fold": summarize(kept, data["test_boxes"]),
                "counts": count(rows), "patches": rows,
            }
            path.write_text(json.dumps(result, indent=2))
        runs.append(result)
        own = result["own_test_fold"]
        print(f"model {fold}: own whales {own['whales_found']}/{own['whales']}, "
              f"threshold {result['threshold']}", flush=True)
        for category, c in result["counts"].items():
            print(f"   {category}: {c['center_called_whale']}/{c['patches']} called whale | "
                  f"detector flagged {c['detector_flagged']}, kept {c['pipeline_called_whale']}",
                  flush=True)

    summary = {
        category: {
            key: [run["counts"][category][key] for run in runs]
            for key in ("center_called_whale", "detector_flagged", "pipeline_called_whale")
        }
        | {"patches": runs[0]["counts"][category]["patches"]}
        for category in CATEGORIES
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    draw(runs, args.patches, output / "stress_test.png")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
