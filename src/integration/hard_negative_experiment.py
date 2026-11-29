"""Experiment 3: train with boats and sea surface as extra non-whales.

Usage: python -m src.integration.hard_negative_experiment
The rules are fixed in docs/HARD_NEGATIVE_PROTOCOL.md.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import uniform_filter

from src.integration.compare import CROP, annotation_rows, summarize
from src.integration.compare_resnet import EXPECTED, pool, prepare
from src.integration.stress_test import read_result, scores, train
from src.preprocessing.build_dataset import load_sources
from src.models.transfer import build_resnet18
from src.preprocessing.crops import extract_crop, window_start
from src.preprocessing.download import RAW_DIR
from src.preprocessing.io import Box

ARMS = ("A", "B", "C", "D")
CATEGORIES = ("boat", "sea", "plain")


def make_row(path, name, label):
    """Row for the center crop of a 128x128 patch. Absolute paths ignore image_root."""
    return {
        "scene_id": name, "candidate_id": name, "x_px": 64.0, "y_px": 64.0,
        "label": label, "source_image": str(Path(path).resolve()), "crop_size": CROP,
    }


def load_extras(folder):
    """Return {split: {category: rows}} from the patch manifest."""
    result = {s: {c: [] for c in CATEGORIES} for s in ("train", "val", "test")}
    with open(folder / "manifest.csv", newline="") as handle:
        for item in csv.DictReader(handle):
            result[item["split"]][item["category"]].append(
                make_row(folder / item["file"], item["file"], 0)
            )
    return result


def transplant(image, box, water):
    """Add a whale's difference from its water to a 128x128 uint8 water patch."""
    _, height, width = image.shape
    left = window_start(box.x_px, CROP, width)
    top = window_start(box.y_px, CROP, height)
    crop = image[:, top : top + CROP, left : left + CROP] * 255.0
    residual = crop - np.median(crop.reshape(3, -1), axis=1)[:, None, None]
    ys, xs = np.mgrid[top : top + CROP, left : left + CROP]
    radius = np.hypot(
        (xs - box.x_px) / max(box.width / 2, 6), (ys - box.y_px) / max(box.height / 2, 6)
    )
    alpha = np.clip((1.7 - radius) / 0.5, 0.0, 1.0)  # 1 inside the box, 0 well outside
    result = water.astype(np.float64).transpose(2, 0, 1)
    x0, y0 = left + 64 - round(box.x_px), top + 64 - round(box.y_px)
    for row in range(CROP):
        for column in range(CROP):
            y, x = y0 + row, x0 + column
            if 0 <= y < 128 and 0 <= x < 128:
                result[:, y, x] += alpha[row, column] * residual[:, row, column]
    return np.clip(result, 0, 255).round().astype(np.uint8).transpose(1, 2, 0)


def transplanted_rows(images, boxes, names, water_rows, folder, seed):
    """Place every whale in names on a random water patch and return label-1 rows."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for name in names:
        for i, box in enumerate(boxes[name]):
            water = np.asarray(Image.open(rng.choice(water_rows)["source_image"]).convert("RGB"))
            path = folder / f"{name.removesuffix('.tif').replace('/', '_')}_{i}.png"
            Image.fromarray(transplant(images[name], box, water)).save(path)
            rows.append(make_row(path, f"{folder.name}_{path.stem}", 1))
    return rows


def keep_object(patch):
    """Fade out pixels that do not stand out from the patch's own water texture."""
    median = np.median(patch.reshape(3, -1), axis=1)[:, None, None]
    residual = patch - median
    strength = uniform_filter(np.abs(residual).mean(axis=0), 3)
    center = np.zeros(strength.shape, dtype=bool)
    center[40:88, 40:88] = True
    typical = np.median(strength[~center]) + 1e-6
    weight = uniform_filter(np.clip((strength / typical - 2.0) / 1.5, 0.0, 1.0), 3)
    return median + residual * weight


def pasted_negatives(images, boxes, names, negatives, folder, seed):
    """Put boats and sea objects on the whale dataset's own water and return label-0 rows."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    backgrounds = [r for r in annotation_rows(images, boxes, names, seed) if r["label"] == 0]
    rows = []
    for i, negative in enumerate(negatives):
        spot = rng.choice(backgrounds)
        water = extract_crop(images[spot["source_image"]], spot["x_px"], spot["y_px"], CROP)
        water = np.pad(water, ((0, 0), (32, 32), (32, 32)), mode="reflect")
        water = (water * 255).round().astype(np.uint8).transpose(1, 2, 0)
        patch = np.asarray(Image.open(negative["source_image"]).convert("RGB"))
        patch = patch.transpose(2, 0, 1) / 255.0
        path = folder / f"{i}.png"
        Image.fromarray(transplant(keep_object(patch), Box(64, 64, 32, 32), water)).save(path)
        rows.append(make_row(path, f"{folder.name}_{i}", 0))
    return rows


def names_in(rows):
    return sorted({r["source_image"] for r in rows})


def flagged(model, rows, threshold, device):
    result = scores(model, rows, Path("."), device)
    return result, sum(p >= threshold for p in result.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--extras", type=Path, default=Path("data/processed/extra_negatives"))
    parser.add_argument("--sugam", type=Path, default=Path("data/processed/hard_negatives"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--work", type=Path, default=Path("data/processed/transplanted_whales"))
    parser.add_argument("--seed", type=int, default=42, help="training seed")
    parser.add_argument("--arms", default="".join(ARMS), help="arms to train, e.g. C")
    parser.add_argument("--groups", type=Path, help="JSON image -> group, replacing the inferred groups")
    args = parser.parse_args()
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    folder = "hard_negative_experiment" + ("" if args.seed == 42 else f"_seed{args.seed}")
    folder += "_strict" if args.groups else ""
    output = args.output / folder
    output.mkdir(parents=True, exist_ok=True)
    extras = load_extras(args.extras)
    sugam = [make_row(p, f"sugam_{p.stem}", 0) for p in sorted(args.sugam.glob("*.png"))]
    images, boxes, _ = load_sources(args.root)
    groups = json.loads(args.groups.read_text()) if args.groups else None
    prepared = prepare(args.root, groups)
    if groups is None:
        for name, expected in EXPECTED.items():
            if pool([data[name] for data in prepared]) != expected:
                raise SystemExit(f"{name} differs from Experiment 1")
        print("Candidates match Experiment 1. Device:", device, flush=True)
    else:
        print(len(set(groups.values())), "groups from", args.groups, "| detector alone:",
              pool([d["detector_alone"] for d in prepared]), "| device:", device, flush=True)

    runs = []
    for data in prepared:
        fold = data["fold"]
        test_names = sorted(data["test_boxes"])
        train_names = [n for n in names_in(data["train"])]
        val_names = sorted(set(images) - set(train_names) - set(test_names))
        whales = {
            split: transplanted_rows(
                images, boxes, names, extras[split]["plain"],
                args.work / f"fold{fold}_{split}", 42,
            )
            for split, names in (("train", train_names), ("val", val_names), ("test", test_names))
        }
        pasted = {}
        for split, names, sea_count in (
            ("train", train_names, 150), ("val", val_names, 40), ("test", test_names, 100)
        ):
            sea = random.Random(42).sample(extras[split]["sea"], sea_count)
            pasted[split] = pasted_negatives(
                images, boxes, names, extras[split]["boat"] + sea,
                args.work / f"pasted_fold{fold}_{split}", 42,
            )
        more = {s: [r for c in CATEGORIES for r in extras[s][c]] for s in ("train", "val")}
        sets = {
            "A": (data["train"], data["val"]),
            "B": (data["train"] + more["train"] + sugam, data["val"] + more["val"]),
        }
        sets["C"] = (sets["B"][0] + whales["train"], sets["B"][1] + whales["val"])
        sets["D"] = (sets["C"][0] + pasted["train"], sets["C"][1] + pasted["val"])
        for arm in args.arms:
            weights = output / f"resnet18_arm{arm}_fold{fold}.pt"
            path = output / f"arm{arm}_fold{fold}.json"
            result = read_result(path)
            if result is None:
                train_rows, val_rows = sets[arm]
                model, threshold = train(
                    {"train": train_rows, "val": val_rows}, args.root, device, seed=args.seed
                )
                test = scores(model, data["test"], args.root, device)
                kept = [r for r in data["test"] if test[r["candidate_id"]] >= threshold]
                result = {
                    "arm": arm, "fold": fold, "seed": args.seed, "device": device, "threshold": threshold,
                    "train_rows": len(train_rows), "val_rows": len(val_rows),
                    "zenodo": summarize(kept, data["test_boxes"]), "zenodo_scores": test,
                }
                for category in CATEGORIES:
                    rows = extras["test"][category]
                    result[f"{category}_scores"], count = flagged(model, rows, threshold, device)
                    result[category] = [count, len(rows)]
                result["transplanted_scores"], count = flagged(
                    model, whales["test"], threshold, device
                )
                result["transplanted"] = [count, len(whales["test"])]
                torch.save(
                    {"model_state_dict": model.state_dict(), "threshold": threshold,
                     "detector": data["config"].__dict__},
                    weights,
                )
                path.write_text(json.dumps(result))
            if "pasted" not in result:
                model = build_resnet18()
                model.load_state_dict(
                    torch.load(weights, map_location="cpu")["model_state_dict"]
                )
                model.to(device)
                result["pasted_scores"], count = flagged(
                    model, pasted["test"], result["threshold"], device
                )
                result["pasted"] = [count, len(pasted["test"])]
                path.write_text(json.dumps(result))
            runs.append(result)
            z = result["zenodo"]
            print(f"fold {fold} arm {arm}: whales {z['whales_found']}/{z['whales']}, false alarms "
                  f"{z['false_alarms']} | boat {result['boat']} sea {result['sea']} plain "
                  f"{result['plain']} pasted non-whales {result['pasted']} "
                  f"transplanted whales {result['transplanted']}", flush=True)

    summary = {}
    for arm in args.arms:
        mine = [r for r in runs if r["arm"] == arm]
        summary[arm] = {
            **pool([r["zenodo"] for r in mine]),
            **{
                key: [sum(r[key][0] for r in mine), sum(r[key][1] for r in mine)]
                for key in (*CATEGORIES, "pasted", "transplanted")
            },
            "boats_per_fold": [r["boat"][0] for r in mine],
        }
    base = summary.get("A")
    for arm in [a for a in args.arms if a != "A" and base]:
        s = summary[arm]
        s["helps"] = (
            s["boat"][0] < base["boat"][0] and s["sea"][0] < base["sea"][0]
            and sum(x <= y for x, y in zip(s["boats_per_fold"], base["boats_per_fold"])) >= 4
            and s["whales_found"] >= 224
            and s["transplanted"][0] / s["transplanted"][1]
            >= base["transplanted"][0] / base["transplanted"][1] - 0.05
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
