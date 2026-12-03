"""Score saved Experiment 3 models on lake whitecaps and a pasting control.

Usage: python -m src.integration.robustness_test --models <folder with the .pt files>
The rules are fixed in docs/ROBUSTNESS_PROTOCOL.md.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.anomaly_detection import DetectorConfig, detect_candidates
from src.integration.compare import CROP, annotation_rows
from src.integration.compare_resnet import EXPECTED, pool, prepare
from src.integration.hard_negative_experiment import (
    ARMS, keep_object, load_extras, make_row, transplant,
)
from src.integration.stress_test import read_result, scores
from src.models.transfer import build_resnet18
from src.preprocessing.build_dataset import load_sources
from src.preprocessing.crops import extract_crop
from src.preprocessing.download import RAW_DIR
from src.preprocessing.io import Box, load_image

MAX_PER_AREA = 100


def load_areas(folder):
    """Return the area list with site, label and path."""
    with open(folder / "areas.csv", newline="") as handle:
        return [
            {**row, "path": folder / f"{row['area']}.png"} for row in csv.DictReader(handle)
        ]


def detect_in_area(image, path, area, config):
    """Return how many spots were flagged and rows for the strongest ones."""
    found = detect_candidates(image, area, config).candidates
    strongest = sorted(found, key=lambda c: -c["anomaly_score"])[:MAX_PER_AREA]
    rows = [
        {
            **make_row(path, f"{area}_{i}", 0),
            "scene_id": area, "x_px": c["x_px"], "y_px": c["y_px"],
        }
        for i, c in enumerate(strongest)
    ]
    return len(found), rows


def zenodo_water(images, boxes, names, seed):
    """Background spots on the test fold's own images."""
    return [r for r in annotation_rows(images, boxes, names, seed) if r["label"] == 0]


def water_patch(images, spot):
    """64 px water crop reflected to a 128x128 uint8 patch."""
    crop = extract_crop(images[spot["source_image"]], spot["x_px"], spot["y_px"], CROP)
    crop = np.pad(crop, ((0, 0), (32, 32), (32, 32)), mode="reflect")
    return (crop * 255).round().astype(np.uint8).transpose(1, 2, 0)


def control_rows(images, boxes, names, extras, folder):
    """Rows for whales and non-whales, pasted and not pasted."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    spots = zenodo_water(images, boxes, names, 42)
    result = {"whale": [], "whale_pasted": [], "other": [], "other_pasted": []}
    for name in names:
        for i, box in enumerate(boxes[name]):
            stem = f"{name.removesuffix('.tif').replace('/', '_')}_{i}"
            result["whale"].append(
                {**make_row(name, stem, 1), "x_px": box.x_px, "y_px": box.y_px,
                 "source_image": name}
            )
            path = folder / f"whale_{stem}.png"
            Image.fromarray(
                transplant(images[name], box, water_patch(images, rng.choice(spots)))
            ).save(path)
            result["whale_pasted"].append(make_row(path, path.stem, 1))
    sea = random.Random(42).sample(extras["test"]["sea"], min(100, len(extras["test"]["sea"])))
    water = extras["test"]["plain"]
    for i, negative in enumerate(extras["test"]["boat"] + sea):
        result["other"].append(negative)
        patch = np.asarray(Image.open(negative["source_image"]).convert("RGB"))
        background = np.asarray(Image.open(rng.choice(water)["source_image"]).convert("RGB"))
        pasted = transplant(
            keep_object(patch.transpose(2, 0, 1) / 255.0), Box(64, 64, 32, 32), background
        )
        path = folder / f"other_{i}.png"
        Image.fromarray(pasted).save(path)
        result["other_pasted"].append(make_row(path, path.stem, 0))
    return result


def share(values):
    """Percentage of [count, total]."""
    return round(100 * values[0] / values[1], 1) if values[1] else None




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--areas", type=Path, default=Path("data/processed/robustness"))
    parser.add_argument("--extras", type=Path, default=Path("data/processed/extra_negatives"))
    parser.add_argument("--work", type=Path, default=Path("data/processed/control_images"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output = args.output / "robustness_test"
    output.mkdir(parents=True, exist_ok=True)
    missing = [
        f"resnet18_arm{a}_fold{f}.pt" for a in ARMS for f in range(5)
        if not (args.models / f"resnet18_arm{a}_fold{f}.pt").exists()
    ]
    if missing:
        raise SystemExit(f"Missing models in {args.models}: {missing}")
    areas = load_areas(args.areas)
    loaded = {a["area"]: load_image(a["path"]) for a in areas}
    print(len(areas), "water areas loaded", flush=True)
    extras = load_extras(args.extras)
    images, boxes, _ = load_sources(args.root)
    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        if pool([data[name] for data in prepared]) != expected:
            raise SystemExit(f"{name} differs from Experiment 1")
    print("Candidates match Experiment 1. Device:", device, flush=True)

    runs = []
    for data in prepared:
        fold = data["fold"]
        control = control_rows(
            images, boxes, sorted(data["test_boxes"]), extras, args.work / f"fold{fold}"
        )
        detected = {}  # the same detector settings serve every arm of a fold
        for arm in ARMS:
            path = output / f"arm{arm}_fold{fold}.json"
            result = read_result(path)
            if result is None:
                saved = torch.load(
                    args.models / f"resnet18_arm{arm}_fold{fold}.pt", map_location="cpu"
                )
                model = build_resnet18()
                model.load_state_dict(saved["model_state_dict"])
                model.to(device)
                threshold = saved["threshold"]
                config = DetectorConfig(**saved["detector"])
                water = []
                for area in areas:
                    key = (area["area"], config)
                    if key not in detected:
                        detected[key] = detect_in_area(
                            loaded[area["area"]], area["path"], area["area"], config
                        )
                    flagged, rows = detected[key]
                    kept = sum(
                        p >= threshold for p in scores(model, rows, args.root, device).values()
                    )
                    water.append(
                        {"area": area["area"], "site": area["site"], "label": area["label"],
                         "flagged": flagged, "scored": len(rows), "kept": kept}
                    )
                called = {
                    key: [
                        sum(
                            p >= threshold
                            for p in scores(model, rows, args.root, device).values()
                        ),
                        len(rows),
                    ]
                    for key, rows in control.items()
                }
                result = {
                    "arm": arm, "fold": fold, "threshold": threshold, "device": device,
                    "areas": water, "control": called,
                }
                path.write_text(json.dumps(result))
            runs.append(result)
            lake = [w for w in result["areas"] if w["site"] == "Great Slave"
                    and w["label"] == "whitecaps"]
            print(
                f"fold {fold} arm {arm}: Great Slave whitecaps kept "
                f"{sum(w['kept'] for w in lake)}/{sum(w['scored'] for w in lake)} | whales "
                f"{result['control']['whale']} pasted {result['control']['whale_pasted']} | "
                f"non-whales {result['control']['other']} pasted "
                f"{result['control']['other_pasted']}",
                flush=True,
            )

    summary = {}
    groups = sorted({(w["site"], w["label"]) for r in runs for w in r["areas"]})
    for arm in ARMS:
        mine = [r for r in runs if r["arm"] == arm]
        summary[arm] = {"water": {}, "control_percent": {}}
        for site, label in groups:
            rows = [w for r in mine for w in r["areas"] if (w["site"], w["label"]) == (site, label)]
            summary[arm]["water"][f"{site} / {label}"] = {
                "areas": len({w["area"] for w in rows}),
                "flagged": sum(w["flagged"] for w in rows),
                "scored": sum(w["scored"] for w in rows),
                "kept": sum(w["kept"] for w in rows),
                "kept_percent": share(
                    [sum(w["kept"] for w in rows), sum(w["scored"] for w in rows)]
                ),
            }
        for key in mine[0]["control"]:
            summary[arm]["control_percent"][key] = share(
                [sum(r["control"][key][0] for r in mine), sum(r["control"][key][1] for r in mine)]
            )
        summary[arm]["whitecap_kept_percent_per_fold"] = [
            share([
                sum(w["kept"] for w in r["areas"]
                    if (w["site"], w["label"]) == ("Great Slave", "whitecaps")),
                sum(w["scored"] for w in r["areas"]
                    if (w["site"], w["label"]) == ("Great Slave", "whitecaps")),
            ])
            for r in mine
        ]
    for arm in ARMS:
        c = summary[arm]["control_percent"]
        summary[arm]["not_pasting_dependent"] = (
            abs(c["whale_pasted"] - c["whale"]) <= 10 and abs(c["other_pasted"] - c["other"]) <= 5
        )
    a, c = (summary[x]["whitecap_kept_percent_per_fold"] for x in "AC")
    summary["C_reduces_whitecap_false_alarms"] = sum(
        y is not None and x is not None and y < x for x, y in zip(a, c)
    ) >= 4
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
