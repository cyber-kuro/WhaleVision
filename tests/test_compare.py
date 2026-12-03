"""Checks for the comparison's counting and selection rules."""

import numpy as np
import pytest

from src.integration.compare import choose_detector, score_cutoff, stem, summarize, whales_found
from src.preprocessing.io import Box


def row(scene, x, y, label=0):
    return {"scene_id": scene, "x_px": x, "y_px": y, "label": label}


def test_each_whale_counts_once_and_misses_count():
    boxes = {"d/a.tif": [Box(20, 20, 10, 10), Box(100, 100, 10, 10)], "d/b.tif": [Box(5, 5, 4, 4)]}
    rows = [row("d_a", 22, 20, 1), row("d_a", 18, 21, 1), row("d_a", 60, 60)]
    assert stem("d/a.tif") == "d_a"
    assert whales_found(rows, boxes) == 1
    assert summarize(rows, boxes) == {
        "whales": 3, "whales_found": 1, "false_alarms": 1, "kept": 3,
    }


def test_matching_distance_is_inclusive_and_scene_specific():
    boxes = {"a.tif": [Box(0, 0, 4, 4)]}
    assert whales_found([row("a", 24, 0)], boxes) == 1
    assert whales_found([row("a", 24.1, 0)], boxes) == 0
    assert whales_found([row("b", 0, 0)], boxes) == 0


def test_score_cutoff_keeps_required_recall():
    labels, scores = [1, 1, 0, 0], [9.0, 5.0, 7.0, 1.0]
    assert score_cutoff(labels, scores, 1.0) == 5.0
    assert score_cutoff(labels, scores, 0.5) == 9.0
    with pytest.raises(ValueError):
        score_cutoff([0], [1.0], 0.9)


def test_detector_choice_finds_obvious_objects():
    images, boxes = {}, {}
    for i in range(3):
        image = np.random.default_rng(i).normal(0.3, 0.01, (3, 128, 128))
        image[:, 60:66, 60:66] += 0.2
        images[f"{i}.tif"], boxes[f"{i}.tif"] = image, [Box(63, 63, 10, 10)]
    config, info = choose_detector(images, boxes, sorted(images))
    assert info["train_recall"] == 1.0 and info["train_candidates"] == 3
    assert config.threshold is not None
