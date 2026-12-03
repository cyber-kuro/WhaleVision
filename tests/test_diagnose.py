"""Diagnosis checks on generated images; nothing is trained."""

import numpy as np
from PIL import Image

from src.integration.diagnose import draw, false_alarm_table, summarize_groups, whale_share
from src.preprocessing.io import Box


def candidate(name, x, y, label=0):
    return {
        "candidate_id": f"{name}_{x}", "source_image": name, "x_px": x, "y_px": y,
        "label": label, "crop_size": 64,
    }


def test_whale_share_uses_the_shifted_crop():
    boxes = [Box(96, 64, 20, 20)]
    assert whale_share(candidate("a", 64, 64), boxes, 128, 128) == 0.5  # crop ends at x=96
    assert whale_share(candidate("a", 10, 64), boxes, 128, 128) == 0.0  # crop is x 0-64
    assert whale_share(candidate("a", 125, 64), boxes, 128, 128) == 1.0  # shifted to x 64-128


def test_table_counts_and_picture(tmp_path):
    pixels = np.random.default_rng(0).integers(60, 90, (128, 128, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "a.tif")
    rows = [candidate("a.tif", x, 64) for x in (10, 60, 64)]
    rows.append(candidate("a.tif", 96, 64, 1))
    prepared = [{"fold": 0, "test": rows, "test_boxes": {"a.tif": [Box(96, 64, 20, 20)]}}]
    scores = {r["candidate_id"]: s for r, s in zip(rows, (0.1, 0.5, 0.9, 1.0))}
    runs = [
        {"fold": 0, "seed": 42, "threshold": 0.5, "test_scores": scores},
        {"fold": 0, "seed": 0, "threshold": 0.95, "test_scores": scores},
    ]
    table = false_alarm_table(prepared, runs, tmp_path)
    assert [row["group"] for row in table] == ["no whale box", "under half", "at least half"]
    assert [row["kept_by"] for row in table] == [[], [42], [42]]
    groups = summarize_groups(table, (42, 0))
    assert groups["no whale box"] == {
        "false_alarms": 1, "removed_seed_42": 1, "removed_seed_0": 1,
    }
    assert groups["at least half"]["removed_seed_42"] == 0
    draw(table, tmp_path, tmp_path / "out.png")
    assert (tmp_path / "out.png").stat().st_size > 0
