"""Score every lake candidate, and test whales pasted onto lake water.

Usage: python -m src.integration.lake_full_test --models <Experiment 3 folder>
The rules are fixed in docs/LAKE_FULL_TEST_PROTOCOL.md.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.anomaly_detection import detect_candidates
from src.integration.compare import CROP, annotation_rows
from src.integration.compare_resnet import EXPECTED, pool, prepare
from src.integration.hard_negative_experiment import make_row, transplant
from src.integration.robustness_test import share, water_patch
from src.integration.stress_test import read_result, scores
from src.integration.whitecap_experiment import load_areas, load_model
from src.preprocessing.build_dataset import load_sources
from src.preprocessing.download import RAW_DIR
from src.preprocessing.io import load_image

LAKES = ("Great Slave", "Okanagan")
STRONGEST = 100


def all_candidates(image, path, area, config):
    """Every detector candidate in an area, strongest first, as scoring rows."""
    found = sorted(
        detect_candidates(image, area, config).candidates, key=lambda c: -c["anomaly_score"]
    )
    return [
        {**make_row(path, f"{area}_{i}", 0), "scene_id": area,
         "x_px": c["x_px"], "y_px": c["y_px"]}
        for i, c in enumerate(found)
    ]


def lake_water_patches(areas, images, candidates, folder, count, seed):
    """128x128 lake windows whose centre crop holds no candidate, saved as PNG files."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    lake = [a for a in areas if a["site"] in LAKES]
    paths = []
    for attempt in range(count * 50):
        if len(paths) == count:
            break
        area = rng.choice(lake)
        image = images[area["area"]]
        _, height, width = image.shape
        x, y = rng.randrange(64, width - 64), rng.randrange(64, height - 64)
        near = any(
            abs(c["x_px"] - x) < CROP / 2 and abs(c["y_px"] - y) < CROP / 2
            for c in candidates[area["area"]]
        )
        if near:
            continue
        patch = (image[:, y - 64:y + 64, x - 64:x + 64] * 255).round().astype(np.uint8)
        path = folder / f"lake_{len(paths)}.png"
        Image.fromarray(patch.transpose(1, 2, 0)).save(path)
        paths.append(path)
    return paths


def pasted_whales(images, boxes, names, waters, folder, seed):
    """Paste each whale once onto a random water patch from waters (uint8 HxWx3)."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for name in names:
        for i, box in enumerate(boxes[name]):
            path = folder / f"{name.removesuffix('.tif').replace('/', '_')}_{i}.png"
            Image.fromarray(transplant(images[name], box, rng.choice(waters))).save(path)
            rows.append(make_row(path, path.stem, 1))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--areas-csv", type=Path, default=Path("data/processed/rough_areas.csv"))
    parser.add_argument("--labels", type=Path, default=Path("data/processed/area_labels_claude.csv"))
    parser.add_argument("--areas", type=Path, default=Path("data/processed/areas"))
    parser.add_argument("--work", type=Path, default=Path("data/processed/lake_full_work"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output = args.output / "lake_full_test"
    output.mkdir(parents=True, exist_ok=True)
    areas = [a for a in load_areas(args.areas_csv, args.labels, args.areas) if a["role"] == "test"]
    images = {a["area"]: load_image(a["path"]) for a in areas}
    print(len(areas), "test areas:", sorted({a["site"] for a in areas}), flush=True)
    real_images, boxes, _ = load_sources(args.root)
    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        if pool([data[name] for data in prepared]) != expected:
            raise SystemExit(f"{name} differs from Experiment 1")
    print("Candidates match Experiment 1. Device:", device, flush=True)

    runs = []
    for data in prepared:
        fold = data["fold"]
        path = output / f"fold{fold}.json"
        result = read_result(path)
        if result is None:
            model, threshold, config = load_model(
                args.models / f"resnet18_armC_fold{fold}.pt", device
            )
            per_area, found = [], {}
            for area in areas:
                rows = all_candidates(images[area["area"]], area["path"], area["area"], config)
                found[area["area"]] = rows
                kept = [p >= threshold for p in scores(model, rows, args.root, device).values()]
                per_area.append({
                    "area": area["area"], "site": area["site"], "label": area["label"],
                    "flagged": len(rows), "kept": int(sum(kept)),
                    "flagged_top": min(len(rows), STRONGEST), "kept_top": int(sum(kept[:STRONGEST])),
                })
            names = sorted(data["test_boxes"])
            lake = [
                np.asarray(Image.open(p).convert("RGB"))
                for p in lake_water_patches(
                    areas, images, found, args.work / f"lakewater_fold{fold}", 200, 42
                )
            ]
            spots = [r for r in annotation_rows(real_images, boxes, names, 42) if r["label"] == 0]
            zenodo = [water_patch(real_images, s) for s in spots]
            called = {}
            for key, waters in (("whales_on_lake", lake), ("whales_on_zenodo", zenodo)):
                rows = pasted_whales(
                    real_images, boxes, names, waters, args.work / f"{key}_fold{fold}", 42
                )
                values = scores(model, rows, args.root, device).values()
                called[key] = [int(sum(p >= threshold for p in values)), len(rows)]
            result = {"fold": fold, "threshold": threshold, "lake_patches": len(lake),
                      "areas": per_area, "called": called}
            path.write_text(json.dumps(result))
        runs.append(result)
        gs = [a for a in result["areas"] if a["site"] == "Great Slave" and a["label"] == "whitecaps"]
        print(
            f"fold {fold}: Great Slave whitecaps kept {sum(a['kept'] for a in gs)}/"
            f"{sum(a['flagged'] for a in gs)} (strongest 100s: {sum(a['kept_top'] for a in gs)}/"
            f"{sum(a['flagged_top'] for a in gs)}) | whales on lake water "
            f"{result['called']['whales_on_lake']} on Zenodo water "
            f"{result['called']['whales_on_zenodo']}", flush=True,
        )

    sites = {}
    for site, label in sorted({(a["site"], a["label"]) for r in runs for a in r["areas"]}):
        rows = [a for r in runs for a in r["areas"] if (a["site"], a["label"]) == (site, label)]
        flagged, kept = sum(a["flagged"] for a in rows), sum(a["kept"] for a in rows)
        sites[f"{site} / {label}"] = {
            "flagged": flagged, "kept": kept, "kept_percent": share([kept, flagged]),
            "strongest_100s": [sum(a["kept_top"] for a in rows), sum(a["flagged_top"] for a in rows)],
        }
    called = {
        key: [sum(r["called"][key][0] for r in runs), sum(r["called"][key][1] for r in runs)]
        for key in ("whales_on_lake", "whales_on_zenodo")
    }
    lake, zen = share(called["whales_on_lake"]), share(called["whales_on_zenodo"])
    summary = {
        "sites": sites, "called": called,
        "whales_on_lake_percent": lake, "whales_on_zenodo_percent": zen,
        "not_just_unfamiliar_water": abs(lake - zen) <= 10,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
