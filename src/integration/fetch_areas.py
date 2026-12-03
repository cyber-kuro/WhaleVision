"""Fetch 1024x1024 water areas listed in a CSV from Maxar Open Data.

Usage: python -m src.integration.fetch_areas   (needs: pip install rasterio)
"""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def read_window(url, column, row, size):
    """Read a square RGB window from a public cloud-optimized GeoTIFF."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(f"/vsicurl/{url}") as source:
        return source.read([1, 2, 3], window=Window(column, row, size, size)).transpose(1, 2, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/processed/rough_areas.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/areas"))
    args = parser.parse_args()
    os.environ.update(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="3", AWS_NO_SIGN_REQUEST="YES"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.csv, newline="") as handle:
        rows = list(csv.DictReader(handle))

    def fetch(row):
        path = args.output / f"{row['area']}.png"
        if path.exists():
            return
        pixels = read_window(row["url"], int(row["col"]), int(row["row"]), int(row["size"]))
        if pixels.shape != (1024, 1024, 3) or (pixels.sum(axis=2) == 0).mean() > 0.01:
            raise ValueError(f"{row['area']} has unexpected pixels {pixels.shape}")
        Image.fromarray(np.ascontiguousarray(pixels)).save(path)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, rows))
    print(len(list(args.output.glob("*.png"))), "areas ready in", args.output)


if __name__ == "__main__":
    main()
