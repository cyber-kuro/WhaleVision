"""Run the original "Where are the Whales" detector on Maxar windows and filter its spots.

Needs the authors' package: pip install git+https://github.com/microsoft/whales.git@10a6d5c
Usage: python -m src.integration.ms_detector_test --models <Experiment 3 folder>
The rules are fixed in docs/MS_DETECTOR_TEST_PROTOCOL.md.
"""

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.integration.hard_negative_experiment import make_row
from src.integration.robustness_test import share
from src.integration.stress_test import read_result, scores
from src.integration.whitecap_experiment import load_model

DETECTOR_ARGS = [
    "--method", "rolling_window", "--rolling_window_size", "51",
    "--area_threshold", "1.5", "--auto_difference_threshold", "--overwrite",
]
GPU_ARGS = ["--gpu", "0"]  # their tool needs a GPU index when CUDA is available


def fetch_window(row, folder):
    """Save a window as a georeferenced GeoTIFF (for their detector) and a PNG (for scoring)."""
    import rasterio
    from rasterio.windows import Window

    tif, png = folder / f"{row['window']}.tif", folder / f"{row['window']}.png"
    if tif.exists() and png.exists():
        return tif, png
    window = Window(int(row["col"]), int(row["row"]), int(row["size"]), int(row["size"]))
    with rasterio.open(f"/vsicurl/{row['url']}") as source:
        pixels = source.read([1, 2, 3], window=window)
        profile = source.profile.copy()
        profile.update(
            driver="GTiff", count=3, width=window.width, height=window.height,
            transform=source.window_transform(window), compress="deflate",
        )
        for key in ("blockxsize", "blockysize", "tiled", "photometric", "interleave"):
            profile.pop(key, None)
    with rasterio.open(tif, "w", **profile) as out:
        out.write(pixels)
    Image.fromarray(np.ascontiguousarray(pixels.transpose(1, 2, 0))).save(png)
    return tif, png


def points_to_pixels(geojson_path, tif_path):
    """Map their output points (map coordinates) to pixel columns and rows."""
    import rasterio

    features = json.loads(Path(geojson_path).read_text()).get("features", [])
    with rasterio.open(tif_path) as source:
        inverse, width, height = ~source.transform, source.width, source.height
    spots = []
    for feature in features:
        x, y = feature["geometry"]["coordinates"][:2]
        column, row = inverse * (x, y)
        if 0 <= column < width and 0 <= row < height:
            spots.append((float(column), float(row), feature["properties"].get("deviation")))
    return spots


def rows_for(spots, png, window):
    """Scoring rows for each spot's 64 px crop."""
    return [
        {**make_row(png, f"{window}_{i}", 0), "scene_id": window, "x_px": x, "y_px": y}
        for i, (x, y, _) in enumerate(spots)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--windows", type=Path, default=Path("data/processed/ms_windows_clean.csv"))
    parser.add_argument("--work", type=Path, default=Path("data/processed/ms_detector_work"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    os.environ.update(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3", AWS_NO_SIGN_REQUEST="YES"
    )
    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    output = args.output / "ms_detector_test"
    output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    with open(args.windows, newline="") as handle:
        windows = list(csv.DictReader(handle))
    models = [load_model(args.models / f"resnet18_armC_fold{f}.pt", device)[:2] for f in range(5)]
    print(len(windows), "windows; device:", device, flush=True)

    results = []
    for window in windows:
        path = output / f"{window['window']}.json"
        result = read_result(path)
        if result is None:
            tif, png = fetch_window(window, args.work)
            geojson = args.work / f"{window['window']}.geojson"
            run = subprocess.run(
                ["generate-interesting-points", "--input_fn", str(tif), "--output_fn", str(geojson),
                 *DETECTOR_ARGS, *(GPU_ARGS if torch.cuda.is_available() else [])],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            )
            if run.returncode != 0 or not geojson.exists():
                print(f"{window['window']}: their detector failed (code {run.returncode}); skipped. "
                      f"{run.stderr[-300:]}", flush=True)
                continue
            spots = points_to_pixels(geojson, tif)
            rows = rows_for(spots, png, window["window"])
            kept = []
            for model, threshold in models:
                values = scores(model, rows, Path("."), device).values() if rows else []
                kept.append(int(sum(p >= threshold for p in values)))
            result = {"window": window["window"], "site": window["site"],
                      "acquisition": window["cat"], "flagged": len(spots), "kept_per_model": kept}
            path.write_text(json.dumps(result))
        results.append(result)
        print(f"{result['window']} {result['site'][:24]:24}: their detector flagged "
              f"{result['flagged']:5} | kept by our 5 models {result['kept_per_model']}", flush=True)

    summary = {}
    for site in sorted({r["site"] for r in results}) + ["all"]:
        group = [r for r in results if site in ("all", r["site"])]
        flagged = sum(r["flagged"] for r in group)
        kept = [sum(r["kept_per_model"][m] for r in group) for m in range(5)]
        summary[site] = {
            "windows": len(group), "flagged": flagged, "kept_per_model": kept,
            "removed_percent_per_model": [
                round(100 - share([k, flagged]), 1) if flagged else None for k in kept
            ],
            "removed_percent_pooled": round(100 - share([sum(kept), 5 * flagged]), 1)
            if flagged else None,
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
