"""Experiment 2 checks on tiny generated images; no weights are downloaded."""

import numpy as np
from PIL import Image

from src.integration.compare_resnet import pick_threshold, pool, run_one
from src.preprocessing.io import Box


def test_pool_adds_counts():
    part = {"whales": 2, "whales_found": 1, "false_alarms": 3, "kept": 4}
    assert pool([part, part]) == {"whales": 4, "whales_found": 2, "false_alarms": 6}


def test_threshold_falls_back_to_keeping_everything():
    assert pick_threshold([1, 1, 0], [0.01, 0.02, 0.01]) == 0.0
    assert pick_threshold([1, 1, 0], [0.9, 0.8, 0.1]) == 0.8


def test_one_run_finishes_and_removes_its_checkpoint(tmp_path):
    rows = []
    for i in range(6):
        pixels = np.random.default_rng(i).integers(60, 90, (128, 128, 3), dtype=np.uint8)
        if i % 2:
            pixels[56:72, 56:72] = 220
        Image.fromarray(pixels).save(tmp_path / f"{i}.tif")
        rows.append(
            {
                "scene_id": str(i), "candidate_id": f"{i}_c0", "x_px": 64.0, "y_px": 64.0,
                "label": i % 2, "source_image": f"{i}.tif", "crop_size": 64,
            }
        )
    boxes = {f"{i}.tif": [Box(64, 64, 16, 16)] for i in (1, 3, 5)}
    data = {"fold": 0, "train": rows, "val": rows, "test": rows, "test_boxes": boxes}
    checkpoint = tmp_path / "current.pt"
    result = run_one(data, tmp_path, 0, 1, False, "cpu", checkpoint)
    assert not checkpoint.exists()
    assert result["whales"] == 3 and 0 <= result["whales_found"] <= 3
    assert result["kept"] >= result["false_alarms"]
