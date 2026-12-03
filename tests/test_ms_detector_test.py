"""Checks for the original-detector test; the authors' package is not needed."""

import json

import numpy as np
import pytest

from src.integration.ms_detector_test import points_to_pixels, rows_for

rasterio = pytest.importorskip("rasterio")


def test_points_map_to_pixels_and_rows(tmp_path):
    from rasterio.transform import from_origin

    tif = tmp_path / "w.tif"
    transform = from_origin(1000.0, 2000.0, 0.5, 0.5)  # 0.5 m pixels
    with rasterio.open(tif, "w", driver="GTiff", width=100, height=80, count=3, dtype="uint8",
                       crs="EPSG:32617", transform=transform) as out:
        out.write(np.zeros((3, 80, 100), dtype=np.uint8))
    geojson = tmp_path / "p.geojson"
    geojson.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"geometry": {"type": "Point", "coordinates": [1010.0, 1990.0]}, "properties": {"deviation": 40}},
        {"geometry": {"type": "Point", "coordinates": [5000.0, 1990.0]}, "properties": {"deviation": 9}},
    ]}))
    spots = points_to_pixels(geojson, tif)
    assert spots == [(20.0, 20.0, 40)]  # the point outside the window is dropped
    rows = rows_for(spots, tmp_path / "w.png", "w")
    assert rows[0]["x_px"] == 20.0 and rows[0]["label"] == 0 and rows[0]["crop_size"] == 64
