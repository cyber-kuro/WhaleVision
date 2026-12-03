"""Robustness-test checks on generated images; no models are trained."""

import numpy as np
from PIL import Image

from src.anomaly_detection import DetectorConfig
from src.integration.hard_negative_experiment import make_row
from src.integration.robustness_test import MAX_PER_AREA, control_rows, detect_in_area, load_areas
from src.preprocessing import CandidateCropDataset
from src.preprocessing.io import Box


def test_detect_in_area_keeps_only_the_strongest(tmp_path):
    pixels = np.full((3, 600, 600), 0.2) + np.random.default_rng(0).normal(0, 0.002, (3, 600, 600))
    for i in range(12):
        for j in range(12):
            pixels[:, 30 + 45 * i : 34 + 45 * i, 30 + 45 * j : 34 + 45 * j] = 0.9
    config = DetectorConfig(kernel_size=51, threshold=15.0, min_area_px=4)
    flagged, rows = detect_in_area(pixels, tmp_path / "a.png", "a", config)
    assert flagged > MAX_PER_AREA and len(rows) == MAX_PER_AREA


def test_control_has_equal_pasted_and_unpasted_rows(tmp_path):
    for name in ("boat", "sea", "plain"):
        Image.fromarray(np.full((128, 128, 3), 70, dtype=np.uint8)).save(tmp_path / f"{name}.png")
    extras = {
        "test": {
            c: [make_row(tmp_path / f"{c}.png", c, 0)] for c in ("boat", "sea", "plain")
        }
    }
    images = {"a/x.tif": np.random.default_rng(1).random((3, 128, 128)) * 0.2 + 0.2}
    boxes = {"a/x.tif": [Box(15, 15, 14, 14)]}
    Image.fromarray((images["a/x.tif"].transpose(1, 2, 0) * 255).astype(np.uint8)).save(
        tmp_path / "x.tif"
    )
    rows = control_rows(images, boxes, ["a/x.tif"], extras, tmp_path / "out")
    assert len(rows["whale"]) == len(rows["whale_pasted"]) == 1
    assert len(rows["other"]) == len(rows["other_pasted"]) == 2
    assert CandidateCropDataset(rows["other_pasted"], tmp_path)[0]["image"].shape == (3, 224, 224)


def test_areas_load(tmp_path):
    (tmp_path / "areas.csv").write_text("area,site,label\na1,Great Slave,whitecaps\n")
    assert load_areas(tmp_path)[0]["path"] == tmp_path / "a1.png"
