"""Full lake test checks on generated images; nothing is trained."""

import numpy as np
from PIL import Image

from src.anomaly_detection import DetectorConfig
from src.integration.lake_full_test import all_candidates, lake_water_patches, pasted_whales
from src.preprocessing.io import Box


def test_all_candidates_has_no_limit(tmp_path):
    pixels = np.full((3, 600, 600), 0.2) + np.random.default_rng(0).normal(0, 0.002, (3, 600, 600))
    for i in range(12):
        for j in range(12):
            pixels[:, 30 + 45 * i : 34 + 45 * i, 30 + 45 * j : 34 + 45 * j] = 0.9
    config = DetectorConfig(kernel_size=51, threshold=15.0, min_area_px=4)
    rows = all_candidates(pixels, tmp_path / "a.png", "a", config)
    assert len(rows) > 100


def test_lake_patches_avoid_candidates_and_whales_paste(tmp_path):
    image = np.full((3, 300, 300), 0.3)
    areas = [{"area": "a", "site": "Great Slave"}, {"area": "b", "site": "Ian"}]
    candidates = {"a": [{"x_px": 150.0, "y_px": 150.0}], "b": []}
    paths = lake_water_patches(
        areas, {"a": image, "b": image}, candidates, tmp_path / "w", 5, 0
    )
    assert len(paths) == 5
    assert all(np.asarray(Image.open(p)).shape == (128, 128, 3) for p in paths)
    whales = {"x.tif": np.random.default_rng(1).random((3, 128, 128))}
    rows = pasted_whales(
        whales, {"x.tif": [Box(60, 60, 20, 20)]}, ["x.tif"],
        [np.asarray(Image.open(paths[0]))], tmp_path / "p", 0,
    )
    assert [r["label"] for r in rows] == [1]
