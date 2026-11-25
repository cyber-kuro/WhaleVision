"""Which detector false alarms does the fine-tuned ResNet-18 remove?

Retrains arm 1 with the same settings, saves every test score, and groups the
false alarms by how much of a marked whale box is inside the crop.

Usage: python -m src.integration.diagnose
Exploratory; see docs/RESNET18_PROTOCOL.md.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.integration.compare import SEEDS
from src.integration.compare_resnet import EXPECTED, pool, prepare, run_one
from src.preprocessing.crops import extract_crop, window_start
from src.preprocessing.download import RAW_DIR
from src.preprocessing.io import load_image

GROUPS = ("no whale box", "under half", "at least half")


def whale_share(row, boxes, height, width):
    """Largest fraction of any whale box that lies inside the candidate's crop."""
    size = row["crop_size"]
    left = window_start(row["x_px"], size, width)
    top = window_start(row["y_px"], size, height)
    best = 0.0
    for box in boxes:
        x0, y0, x1, y1 = box.bounds
        w = max(0.0, min(left + size, x1) - max(left, x0))
        h = max(0.0, min(top + size, y1) - max(top, y0))
        best = max(best, w * h / ((x1 - x0) * (y1 - y0)))
    return best


def group_name(share):
    """Return the diagnosis group for a whale-box share."""
    if share == 0:
        return GROUPS[0]
    return GROUPS[1] if share < 0.5 else GROUPS[2]


def false_alarm_table(prepared, runs, root):
    """One row per detector false alarm, with the seeds that kept it."""
    table = []
    for data in prepared:
        fold_runs = [r for r in runs if r["fold"] == data["fold"]]
        for row in data["test"]:
            if row["label"] == 1:
                continue
            name = row["source_image"]
            _, height, width = load_image(root / name).shape
            share = whale_share(row, data["test_boxes"][name], height, width)
            scores = {r["seed"]: r["test_scores"][row["candidate_id"]] for r in fold_runs}
            table.append(
                {
                    "candidate_id": row["candidate_id"],
                    "source_image": name,
                    "x_px": row["x_px"],
                    "y_px": row["y_px"],
                    "crop_size": row["crop_size"],
                    "fold": data["fold"],
                    "whale_share": round(share, 3),
                    "group": group_name(share),
                    "scores": scores,
                    "kept_by": [
                        r["seed"] for r in fold_runs if scores[r["seed"]] >= r["threshold"]
                    ],
                }
            )
    return table


def summarize_groups(table, seeds):
    """Count false alarms and removals per group and seed."""
    result = {}
    for group in GROUPS:
        rows = [row for row in table if row["group"] == group]
        result[group] = {
            "false_alarms": len(rows),
            **{
                f"removed_seed_{seed}": sum(seed not in row["kept_by"] for row in rows)
                for seed in seeds
            },
        }
    return result


def draw(table, root, path):
    """Save a picture of every false alarm, sorted by group."""
    order = sorted(table, key=lambda row: (GROUPS.index(row["group"]), row["whale_share"]))
    columns = 8
    rows = -(-len(order) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(16, 2.4 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, row in zip(axes.flat, order):
        crop = extract_crop(
            load_image(root / row["source_image"]), row["x_px"], row["y_px"], row["crop_size"]
        )
        low, high = np.percentile(crop, 1), np.percentile(crop, 99.7)
        axis.imshow(np.clip((crop - low) / max(high - low, 1e-6), 0, 1).transpose(1, 2, 0))
        kept = len(row["kept_by"])
        axis.set_title(
            f"whale box {row['whale_share']:.0%}\nkept {kept} of {len(row['scores'])} runs",
            fontsize=8,
            color="red" if kept else "green",
        )
    figure.tight_layout()
    figure.savefig(path, dpi=80)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--output", type=Path, default=Path("data/processed/comparison_resnet"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = args.output / "diagnosis"
    output.mkdir(parents=True, exist_ok=True)

    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        if pool([data[name] for data in prepared]) != expected:
            raise SystemExit(f"{name} differs from Experiment 1")
    print("Candidates match Experiment 1. Device:", device, flush=True)

    runs = []
    for data in prepared:
        for seed in SEEDS:
            path = output / f"fold{data['fold']}_seed{seed}.json"
            if not path.exists():
                result = run_one(data, args.root, seed, 15, True, device, output / "current.pt")
                path.write_text(json.dumps(result, indent=2))
            run = json.loads(path.read_text())
            runs.append(run)
            print(f"fold {run['fold']} seed {seed}: {run['whales_found']}/{run['whales']} whales, "
                  f"{run['false_alarms']} false alarms", flush=True)

    table = false_alarm_table(prepared, runs, args.root)
    summary = {
        "totals": {f"seed_{s}": pool([r for r in runs if r["seed"] == s]) for s in SEEDS},
        "groups": summarize_groups(table, SEEDS),
    }
    (output / "summary.json").write_text(
        json.dumps({"summary": summary, "false_alarms": table}, indent=2)
    )
    draw(table, args.root, output / "false_alarms.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
