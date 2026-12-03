"""Experiment 3 checks on generated images; nothing is trained."""

import numpy as np
from PIL import Image

from src.integration.hard_negative_experiment import (
    keep_object, load_extras, make_row, pasted_negatives, transplant, transplanted_rows,
)
from src.preprocessing import CandidateCropDataset
from src.preprocessing.io import Box


def test_transplant_moves_the_whale_to_the_center_and_keeps_far_water():
    image = np.full((3, 128, 128), 0.3)
    image[:, 18:22, 98:104] = 0.8  # near the top right corner
    water = np.full((128, 128, 3), 50, dtype=np.uint8)
    result = transplant(image, Box(101, 20, 12, 8), water)
    assert result.shape == (128, 128, 3)
    assert abs(int(result[63, 63, 0]) - (50 + 127)) <= 2
    assert (result[:40] == 50).all() and (result[90:] == 50).all()


def test_rows_load_through_the_dataset(tmp_path):
    (tmp_path / "plain").mkdir()
    Image.fromarray(np.full((128, 128, 3), 60, dtype=np.uint8)).save(tmp_path / "plain/w.png")
    (tmp_path / "manifest.csv").write_text("file,category,split\nplain/w.png,plain,train\n")
    extras = load_extras(tmp_path)
    assert len(extras["train"]["plain"]) == 1 and extras["test"]["boat"] == []
    images = {"a/x.tif": np.random.default_rng(0).random((3, 128, 128))}
    boxes = {"a/x.tif": [Box(60, 60, 20, 20), Box(20, 100, 10, 30)]}
    rows = transplanted_rows(
        images, boxes, ["a/x.tif"], extras["train"]["plain"], tmp_path / "out", 0
    )
    assert [r["label"] for r in rows] == [1, 1]
    sample = CandidateCropDataset(rows + extras["train"]["plain"], tmp_path / "elsewhere")
    assert sample[0]["image"].shape == (3, 224, 224) and sample[2]["label"] == 0


def test_pasted_negatives_keep_the_object_and_use_the_whale_water(tmp_path):
    patch = np.full((128, 128, 3), 90, dtype=np.uint8)
    patch[60:68, 60:68] = 220
    Image.fromarray(patch).save(tmp_path / "boat.png")
    images = {"a/x.tif": np.full((3, 128, 128), 0.2)}
    boxes = {"a/x.tif": [Box(100, 100, 20, 20)]}
    rows = pasted_negatives(
        images, boxes, ["a/x.tif"], [make_row(tmp_path / "boat.png", "boat", 0)],
        tmp_path / "out", 42,
    )
    assert [r["label"] for r in rows] == [0]
    result = np.asarray(Image.open(rows[0]["source_image"]))
    assert result[64, 64, 0] == 51 + 130 and result[64, 110, 0] == 51


def test_keep_object_removes_texture_but_not_the_object():
    patch = 0.3 + np.random.default_rng(0).normal(0, 0.03, (3, 128, 128))
    patch[:, 58:70, 58:70] = 0.9
    result = keep_object(patch)
    assert result[:, 60:68, 60:68].min() > 0.85
    assert result[:, :50, :50].std() < 0.01
