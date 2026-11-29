"""Stress-test checks on generated images; no weights are downloaded."""

import numpy as np
import pytest
from PIL import Image

from src.anomaly_detection import DetectorConfig
from src.integration.stress_test import (
    count, draw, load_patches, read_result, score_patches, train,
)


def save(folder, name, spot, size=128):
    pixels = np.random.default_rng(len(name)).integers(60, 70, (size, size, 3), dtype=np.uint8)
    if spot:
        pixels[60:68, 60:68] = 230
    Image.fromarray(pixels).save(folder / name)


def test_patches_are_checked(tmp_path):
    save(tmp_path, "a.png", True)
    listing = tmp_path / "list.csv"
    listing.write_text("file_name,label\na.png,boat\n")
    assert load_patches(listing, tmp_path)[0]["label"] == "boat"
    listing.write_text("file_name,label\na.png,whale\n")
    with pytest.raises(ValueError):
        load_patches(listing, tmp_path)
    save(tmp_path, "small.png", False, 64)
    listing.write_text("file_name,label\nsmall.png,calm\n")
    with pytest.raises(ValueError):
        load_patches(listing, tmp_path)


def test_train_score_count_and_draw(tmp_path):
    for i in range(4):
        save(tmp_path, f"{i}.tif", i % 2)
    rows = [
        {
            "scene_id": str(i), "candidate_id": f"c{i}", "x_px": 64.0, "y_px": 64.0,
            "label": i % 2, "source_image": f"{i}.tif", "crop_size": 64,
        }
        for i in range(4)
    ]
    model, threshold = train({"train": rows, "val": rows}, tmp_path, "cpu", 1, False)
    save(tmp_path, "boat.png", True)
    save(tmp_path, "calm.png", False)
    patches = [
        {"file_name": "boat.png", "label": "boat"}, {"file_name": "calm.png", "label": "calm"},
    ]
    config = DetectorConfig(kernel_size=51, threshold=15.0, min_area_px=4)
    low = score_patches(model, 0.0, config, patches, tmp_path, "cpu")
    high = score_patches(model, 1.1, config, patches, tmp_path, "cpu")
    assert len(low[0]["candidates"]) >= 1 and low[1]["candidates"] == []
    assert count(low)["boat"] == {
        "patches": 1, "center_called_whale": 1, "detector_flagged": 1, "pipeline_called_whale": 1,
    }
    assert count(low)["calm"]["pipeline_called_whale"] == 0
    assert count(high)["boat"]["center_called_whale"] == 0
    draw([{"patches": low}, {"patches": high}], tmp_path, tmp_path / "out.png")
    assert (tmp_path / "out.png").stat().st_size > 0


def test_cut_off_results_are_ignored(tmp_path):
    path = tmp_path / "x.json"
    assert read_result(path) is None
    path.write_text('{"fold":')
    assert read_result(path) is None
    path.write_text('{"fold": 1}')
    assert read_result(path) == {"fold": 1}
