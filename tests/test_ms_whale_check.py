"""Checks for the whale check on Maxar windows; the authors' package is not needed."""

import random

import numpy as np

from src.integration.ms_whale_check import APART, CLEAR, EDGE, deal, match, paste_into, place
from src.preprocessing.io import Box


def test_deal_covers_every_whale_once():
    dealt = deal(range(242), [f"w{i}" for i in range(28)])
    flat = sorted(i for part in dealt.values() for i in part)
    assert flat == list(range(242))
    assert {len(p) for p in dealt.values()} <= {8, 9}


def test_place_keeps_distances():
    avoid = [(1000, 1000)]
    spots = place(9, 4096, avoid, random.Random(0))
    assert len(spots) == 9
    for i, (x, y) in enumerate(spots):
        assert EDGE <= x < 4096 - EDGE and EDGE <= y < 4096 - EDGE
        assert np.hypot(x - 1000, y - 1000) >= CLEAR
        for a, b in spots[i + 1:]:
            assert np.hypot(x - a, y - b) >= APART


def test_match_splits_whales_and_false_alarms():
    whales = [(500, 500, 20), (1500, 1500, 30)]
    points = [(505, 502), (1500, 1520), (530, 500), (3000, 3000)]
    matched, false_alarms = match(points, whales)
    assert matched == [[0], [1]]  # (1500, 1520) is within 30 / 2 + 8 px
    assert false_alarms == [(3000, 3000)]  # (530, 500) is near a whale, so not counted


def test_paste_changes_only_the_whale_area():
    image = np.full((3, 200, 200), 0.5)
    image[:, 95:105, 90:110] = 0.9  # bright whale on flat water
    window = np.full((1024, 1024, 3), 100, dtype=np.uint8)
    paste_into(window, image, Box(100, 100, 20, 10), 600, 400)
    changed = np.argwhere(np.any(window != 100, axis=2))
    assert changed.size
    assert abs(changed[:, 0].mean() - 400) < 3 and abs(changed[:, 1].mean() - 600) < 3
