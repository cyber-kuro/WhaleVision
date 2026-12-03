"""Compare the paper and WhaleVision detectors on identical whale-pasted Maxar windows.

Needs the authors' package: pip install git+https://github.com/microsoft/whales.git@10a6d5c
Usage: python -m src.integration.ms_whale_check --models <Experiment 3 folder>
The rules are fixed in docs/MS_WHALE_CHECK_PROTOCOL.md.
"""

import argparse
import csv
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from src.anomaly_detection import aggregate_channels, threshold_mask
from src.anomaly_detection.candidates import extract_candidates
from src.anomaly_detection.local_standardization import standardize

from src.integration.compare_resnet import EXPECTED, pool, prepare
from src.integration.hard_negative_experiment import make_row, transplant
from src.integration.ms_detector_test import (
    DETECTOR_ARGS, GPU_ARGS, fetch_window, points_to_pixels,
)
from src.integration.robustness_test import share
from src.integration.stress_test import read_result, scores
from src.integration.whitecap_experiment import load_model
from src.preprocessing.download import RAW_DIR

SEED = 42
EDGE = 128  # minimum distance from the window edge, px
APART = 256  # minimum distance between pasted whales, px
CLEAR = 128  # minimum distance from a spot the detector flagged in the original window, px
MATCH = 8  # a flagged point matches a whale if within half its longer side plus this, px
NEAR = 64  # unmatched points this close to a whale are not counted as false alarms, px
TILE = 512  # overlapping tiles bound memory on 4096 x 4096 windows


def deal(whales, windows, seed=SEED):
    """Shuffle the whales and deal them round-robin over the windows."""
    order = list(whales)
    random.Random(seed).shuffle(order)
    return {w: order[i::len(windows)] for i, w in enumerate(windows)}


def place(count, size, avoid, rng):
    """Up to count positions at least EDGE from the border, APART apart and CLEAR of avoid."""
    spots = []
    for _ in range(count * 500):
        if len(spots) == count:
            break
        x, y = rng.randrange(EDGE, size - EDGE), rng.randrange(EDGE, size - EDGE)
        if all(np.hypot(x - a, y - b) >= APART for a, b in spots) and all(
            np.hypot(x - a, y - b) >= CLEAR for a, b in avoid
        ):
            spots.append((x, y))
    return spots


def match(points, whales):
    """Split detector points into, per whale, the matching points, plus false alarms.

    whales: list of (x, y, longer_side). Returns (matched index lists per whale, false alarm points).
    """
    matched, false_alarms = [[] for _ in whales], []
    for i, (px, py) in enumerate(points):
        distances = [np.hypot(px - x, py - y) for x, y, _ in whales]
        hits = [j for j, (d, w) in enumerate(zip(distances, whales)) if d <= w[2] / 2 + MATCH]
        if hits:
            matched[min(hits, key=lambda j: distances[j])].append(i)
        elif not any(d < NEAR for d in distances):
            false_alarms.append((px, py))
    return matched, false_alarms


def paste_into(pixels, image, box, x, y):
    """Paste a whale centred at (x, y) into an HxWx3 uint8 window, in place."""
    patch = pixels[y - 64:y + 64, x - 64:x + 64]
    pixels[y - 64:y + 64, x - 64:x + 64] = transplant(image, box, patch)


def detect(tif, geojson):
    """Run their detector and return its points in pixels, or None if it failed."""
    run = subprocess.run(
        ["generate-interesting-points", "--input_fn", str(tif), "--output_fn", str(geojson),
         *DETECTOR_ARGS, *(GPU_ARGS if torch.cuda.is_available() else [])],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    if run.returncode != 0 or not geojson.exists():
        print(f"{tif.name}: their detector failed (code {run.returncode}). {run.stderr[-300:]}",
              flush=True)
        return None
    return [(x, y) for x, y, _ in points_to_pixels(geojson, tif)]


def detect_ours(pixels, scene_id, config, tile=TILE):
    """Run our detector with tiled local statistics and one global configured cutoff."""
    height, width = pixels.shape[:2]
    anomaly_map = np.empty((height, width), dtype=np.float32)
    halo = config.kernel_size // 2
    chw = pixels.transpose(2, 0, 1)
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            bottom, right = min(top + tile, height), min(left + tile, width)
            y0, x0 = max(0, top - halo), max(0, left - halo)
            y1, x1 = min(height, bottom + halo), min(width, right + halo)
            deviation = standardize(chw[:, y0:y1, x0:x1], config.kernel_size, config.epsilon)
            local_map = aggregate_channels(deviation)
            anomaly_map[top:bottom, left:right] = local_map[
                top - y0:bottom - y0, left - x0:right - x0
            ]
    if config.threshold is None:
        mask, _ = threshold_mask(anomaly_map, quantile=config.quantile)
    else:
        mask, _ = threshold_mask(anomaly_map, threshold=config.threshold)
    return extract_candidates(mask, anomaly_map, scene_id, config.min_area_px)


def evaluate_detector(points, whales, image_path, name, models, device, score_folds=None):
    """Match detector points to whales and score candidates with the held-out fold models."""
    matched, false_alarms = match(
        [(float(row["x_px"]), float(row["y_px"])) for row in points],
        [(w["x"], w["y"], w["longer_side"]) for w in whales],
    )
    fa_rows = [{**make_row(image_path, f"{name}_fa{k}", 0), "scene_id": name,
                "x_px": float(x), "y_px": float(y)} for k, (x, y) in enumerate(false_alarms)]
    fa_kept = []
    folds_to_score = range(len(models)) if score_folds is None else score_folds
    for fold, (model, threshold) in enumerate(models):
        if fold not in folds_to_score:
            fa_kept.append(0)
            continue
        values = scores(model, fa_rows, Path("."), device) if fa_rows else {}
        fa_kept.append(int(sum(p >= threshold for p in values.values())))
    whale_results = []
    for whale, hits in zip(whales, matched):
        model, threshold = models[whale["fold"]]
        rows = [{**make_row(image_path, f"{name}_w{whale['box']}_{k}", 1), "scene_id": name,
                 "x_px": float(points[k]["x_px"]), "y_px": float(points[k]["y_px"])} for k in hits]
        values = scores(model, rows, Path("."), device) if rows else {}
        whale_results.append({"flagged": bool(hits), "kept": bool(any(
            values[row["candidate_id"]] >= threshold for row in rows
        ))})
    return {"whales": whale_results, "flagged_points": len(points),
            "false_alarms": len(false_alarms), "false_alarms_kept_per_model": fa_kept}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RAW_DIR / "Sythentic_SRW_Data")
    parser.add_argument("--windows", type=Path, default=Path("data/processed/ms_windows_clean.csv"))
    parser.add_argument("--work", type=Path, default=Path("data/processed/ms_detector_work"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    import rasterio

    os.environ.update(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3", AWS_NO_SIGN_REQUEST="YES"
    )
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output = args.output / "ms_whale_detector_comparison"
    output.mkdir(parents=True, exist_ok=True)
    pasted_dir = args.work / "pasted"
    pasted_dir.mkdir(parents=True, exist_ok=True)
    with open(args.windows, newline="") as handle:
        windows = list(csv.DictReader(handle))

    prepared = prepare(args.root)
    for name, expected in EXPECTED.items():
        if pool([data[name] for data in prepared]) != expected:
            raise SystemExit(f"{name} differs from Experiment 1")
    from src.preprocessing.build_dataset import load_sources
    images, _, _ = load_sources(args.root)
    whales = [  # (fold, image name, box index, box): each whale goes to the model that never saw it
        (data["fold"], name, i, box)
        for data in prepared for name, found in sorted(data["test_boxes"].items())
        for i, box in enumerate(found)
    ]
    loaded_models = [load_model(args.models / f"resnet18_armC_fold{f}.pt", device) for f in range(5)]
    configs = [item[2] for item in loaded_models]
    models = [item[:2] for item in loaded_models]
    print(len(windows), "windows,", len(whales), "whales; device:", device, flush=True)
    dealt = deal(range(len(whales)), [w["window"] for w in windows])

    results = []
    for window in windows:
        name = window["window"]
        path = output / f"{name}.json"
        result = read_result(path)
        if result is None:
            tif, png = fetch_window(window, args.work)
            geojson = args.work / f"{name}.geojson"  # kept from the first test when present
            original = (
                [(x, y) for x, y, _ in points_to_pixels(geojson, tif)] if geojson.exists()
                else detect(tif, geojson)
            )
            if original is None:
                continue
            pixels = np.array(Image.open(png).convert("RGB"))
            rng = random.Random(f"{SEED}-{name}")
            spots = place(len(dealt[name]), pixels.shape[0], original, rng)
            pasted = []
            for index, (x, y) in zip(dealt[name], spots):
                fold, image_name, i, box = whales[index]
                paste_into(pixels, images[image_name], box, x, y)
                pasted.append({"fold": fold, "image": image_name, "box": i, "x": x, "y": y,
                               "longer_side": max(box.width, box.height)})
            out_png, out_tif = pasted_dir / f"{name}.png", pasted_dir / f"{name}.tif"
            Image.fromarray(pixels).save(out_png)
            with rasterio.open(tif) as source:
                profile = source.profile.copy()
            with rasterio.open(out_tif, "w", **profile) as out:
                out.write(pixels.transpose(2, 0, 1))
            paper_points = detect(out_tif, pasted_dir / f"{name}.geojson")
            if paper_points is None:
                continue
            paper = evaluate_detector(
                [{"x_px": x, "y_px": y} for x, y in paper_points], pasted,
                out_png, f"{name}_paper", models, device,
            )
            ours_by_fold = {}
            for fold, fold_config in enumerate(configs):
                ours_candidates = detect_ours(pixels, name, fold_config)
                ours_by_fold[str(fold)] = evaluate_detector(
                    [{"x_px": row["x_px"], "y_px": row["y_px"]} for row in ours_candidates],
                    pasted, out_png, f"{name}_ours_fold{fold}", models, device,
                    score_folds=[fold],
                )
            direct_by_fold = {}
            for i, whale in enumerate(pasted):
                whale["paper_flagged"] = paper["whales"][i]["flagged"]
                whale["paper_kept"] = paper["whales"][i]["kept"]
                fold_ours = ours_by_fold[str(whale["fold"])]
                whale["ours_flagged"] = fold_ours["whales"][i]["flagged"]
                whale["ours_kept"] = fold_ours["whales"][i]["kept"]
                direct = {**make_row(out_png, f"{name}_direct_{i}", 1), "scene_id": name,
                          "x_px": float(whale["x"]), "y_px": float(whale["y"])}
                direct_by_fold.setdefault(whale["fold"], []).append((i, direct))
            for fold, entries in direct_by_fold.items():
                model, threshold = models[fold]
                values = scores(model, [row for _, row in entries], Path("."), device)
                for i, row in entries:
                    pasted[i]["recognized_directly"] = bool(values[row["candidate_id"]] >= threshold)
            result = {"window": name, "site": window["site"], "whales": pasted,
                      "original_paper_flagged": len(original), "paper": paper,
                      "ours_by_fold": ours_by_fold,
                      "detector_configs_by_fold": [cfg.__dict__ for cfg in configs]}
            path.write_text(json.dumps(result))
        results.append(result)
        ws = result["whales"]
        print(f"{name} {result['site'][:24]:24}: whales {len(ws)} | paper flagged/kept "
              f"{sum(w['paper_flagged'] for w in ws)}/{sum(w['paper_kept'] for w in ws)} | ours flagged/kept "
              f"{sum(w['ours_flagged'] for w in ws)}/{sum(w['ours_kept'] for w in ws)} | direct "
              f"{sum(w['recognized_directly'] for w in ws)} | false alarms paper/ours mean "
              f"{result['paper']['false_alarms']}/"
              f"{sum(v['false_alarms'] for v in result['ours_by_fold'].values()) / len(configs):.1f}", flush=True)

    summary = {}
    for site in sorted({r["site"] for r in results}) + ["all"]:
        group = [r for r in results if site in ("all", r["site"])]
        ws = [w for r in group for w in r["whales"]]
        direct = sum(w["recognized_directly"] for w in ws)
        detector_summary = {}
        for detector in ("paper", "ours"):
            flagged = sum(w[f"{detector}_flagged"] for w in ws)
            kept = sum(w[f"{detector}_kept"] for w in ws)
            if detector == "paper":
                fa = sum(r[detector]["false_alarms"] for r in group)
                fa_kept = [sum(r[detector]["false_alarms_kept_per_model"][m] for r in group) for m in range(5)]
                fa_by_fold = None
            else:
                fa_by_fold = {
                    str(f): sum(r["ours_by_fold"][str(f)]["false_alarms"] for r in group)
                    for f in range(5)
                }
                fa = sum(fa_by_fold.values()) / 5
                fa_kept = [sum(
                    r["ours_by_fold"][str(m)]["false_alarms_kept_per_model"][m] for r in group
                ) for m in range(5)]
            detector_summary[detector] = {
                "whales_flagged": flagged, "whales_kept_after_filter": kept,
                "detector_recall_percent": share([flagged, len(ws)]) if ws else None,
                "end_to_end_recall_percent": share([kept, len(ws)]) if ws else None,
                "model_keeps_of_flagged_percent": share([kept, flagged]) if flagged else None,
                "false_alarms": fa, "false_alarms_kept_per_model": fa_kept,
                **({"false_alarms_by_fold_config": fa_by_fold} if fa_by_fold is not None else {}),
            }
        summary[site] = {"windows": len(group), "whales_pasted": len(ws),
                         "recognized_directly": direct, "detectors": detector_summary}
    summary["per_fold"] = {
        str(f): {
            detector: [sum(w[f"{detector}_kept"] for r in results for w in r["whales"] if w["fold"] == f),
                       sum(w[f"{detector}_flagged"] for r in results for w in r["whales"] if w["fold"] == f),
                       sum(1 for r in results for w in r["whales"] if w["fold"] == f)]
            for detector in ("paper", "ours")
        }
        for f in range(5)
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
