"""Dev 2 tests on small synthetic arrays; no imagery is needed."""

import numpy as np
import pytest
import torch

from src.anomaly_detection.anomaly_map import aggregate_channels, threshold_mask
from src.anomaly_detection.candidates import (
    CANDIDATE_FIELDS,
    extract_candidates,
    read_candidates,
    save_candidates,
)
from src.anomaly_detection.detector import DetectorConfig, detect_candidates
from src.anomaly_detection.local_standardization import local_mean_variance, standardize
from src.anomaly_detection.toy_demo import WHALES, make_scene, score
from src.anomaly_detection.visualization import save_overlay


def water(seed=0, size=200):
    rng = np.random.default_rng(seed)
    return np.array([0.1, 0.25, 0.35])[:, None, None] + rng.normal(0, 0.01, (3, size, size))


# ---- #4 local standardization ----


def test_local_mean_and_variance_match_hand_calculation():
    image = np.arange(1, 10, dtype=float).reshape(1, 3, 3)
    mean, variance = local_mean_variance(image, 3)
    # Center window is 1..9: mean 5, variance 60/9.
    assert mean[0, 1, 1] == pytest.approx(5.0)
    assert variance[0, 1, 1] == pytest.approx(60 / 9)
    # Corner window repeats the border: 1,1,2,1,1,2,4,4,5 -> mean 21/9.
    assert mean[0, 0, 0] == pytest.approx(21 / 9)
    assert variance[0, 0, 0] == pytest.approx(69 / 9 - (21 / 9) ** 2)


def test_standardize_matches_hand_calculation():
    image = np.zeros((1, 3, 3))
    image[0, 1, 1] = 9.0
    # Center: mean 1, variance 81/9 - 1 = 8.
    assert standardize(image, 3)[0, 1, 1] == pytest.approx(8 / np.sqrt(8))


def test_rolling_statistics_match_brute_force():
    image = water(1, 24)
    mean, variance = local_mean_variance(image, 7)
    padded = np.pad(image, ((0, 0), (3, 3), (3, 3)), mode="edge")
    for row, column in [(0, 0), (12, 5), (23, 23)]:
        window = padded[:, row : row + 7, column : column + 7]
        assert np.allclose(mean[:, row, column], window.mean(axis=(1, 2)))
        assert np.allclose(variance[:, row, column], window.var(axis=(1, 2)))


def test_shape_is_kept_and_tensors_are_accepted():
    image = torch.rand(3, 30, 40)
    assert standardize(image, 5).shape == (3, 30, 40)


def test_constant_image_is_stable():
    result = standardize(np.full((3, 40, 40), 0.3), 11)
    assert np.isfinite(result).all() and np.abs(result).max() < 1e-6


def test_large_offset_does_not_change_the_result():
    image = water(2, 60)
    assert np.allclose(standardize(image, 11), standardize(image + 1000.0, 11), atol=1e-4)


@pytest.mark.parametrize("kernel", [0, 1, 4])
def test_bad_kernels_are_rejected(kernel):
    with pytest.raises(ValueError):
        standardize(np.zeros((3, 10, 10)), kernel)


def test_bad_images_are_rejected():
    with pytest.raises(ValueError):
        standardize(np.zeros((10, 10)), 3)
    with pytest.raises(ValueError):
        standardize(np.full((3, 10, 10), np.nan), 3)


# ---- #5 anomaly map and threshold ----


def test_channels_are_summed_as_absolute_values():
    deviation = np.array([1.0, -2.0, 3.0]).reshape(3, 1, 1)
    assert aggregate_channels(deviation).tolist() == [[6.0]]


def test_fixed_threshold_is_strict():
    mask, cutoff = threshold_mask(np.array([[1.0, 2.0, 3.0]]), threshold=2.0)
    assert mask.tolist() == [[False, False, True]] and cutoff == 2.0


def test_quantile_threshold_on_known_values():
    mask, cutoff = threshold_mask(np.arange(101.0).reshape(1, -1), quantile=0.95)
    assert cutoff == pytest.approx(95.0) and mask.sum() == 5


def test_flat_map_gives_empty_mask():
    assert not threshold_mask(np.ones((5, 5)), quantile=0.99)[0].any()


@pytest.mark.parametrize(
    "options", [{}, {"threshold": 1.0, "quantile": 0.9}, {"quantile": 99.99}]
)
def test_bad_threshold_options_are_rejected(options):
    with pytest.raises(ValueError):
        threshold_mask(np.ones((2, 2)), **options)


# ---- #6 candidates ----


def test_empty_mask_gives_no_candidates(tmp_path):
    rows = extract_candidates(np.zeros((5, 5), bool), np.zeros((5, 5)), "s")
    assert rows == []
    assert read_candidates(save_candidates(rows, tmp_path / "c.csv")) == []


def test_candidate_values_match_hand_calculation():
    mask = np.zeros((6, 8), bool)
    values = np.zeros((6, 8))
    mask[2, 4:7] = True
    values[2, 4:7] = (2.0, 4.0, 6.0)
    (row,) = extract_candidates(mask, values, "scene1")
    assert tuple(row) == CANDIDATE_FIELDS
    assert row == {
        "scene_id": "scene1",
        "candidate_id": "scene1_c00000",
        "x_px": 5.0,
        "y_px": 2.0,
        "anomaly_score": 4.0,
        "component_area_px": 3,
    }


def test_diagonal_pixels_join_and_separate_regions_do_not():
    mask = np.zeros((6, 6), bool)
    mask[0, 0] = mask[1, 1] = mask[4, 4] = True
    rows = extract_candidates(mask, np.ones((6, 6)), "s")
    assert [row["component_area_px"] for row in rows] == [2, 1]


def test_small_regions_are_removed():
    mask = np.zeros((6, 6), bool)
    mask[0, 0] = True
    mask[3:5, 3:5] = True
    (row,) = extract_candidates(mask, np.ones((6, 6)), "s", min_area_px=4)
    assert row["component_area_px"] == 4 and row["candidate_id"] == "s_c00000"


def test_candidates_round_trip(tmp_path):
    mask = np.eye(4, dtype=bool)
    rows = extract_candidates(mask, np.ones((4, 4)), "s")
    assert read_candidates(save_candidates(rows, tmp_path / "a" / "c.csv")) == rows


# ---- full detector ----


def test_bright_object_is_found_at_the_right_place():
    image = water()
    image[:, 120:124, 60:66] += 0.3  # rows 120-123, columns 60-65
    result = detect_candidates(image, "s1", DetectorConfig(threshold=15.0, min_area_px=10))
    (row,) = result.candidates
    assert row["x_px"] == pytest.approx(62.5) and row["y_px"] == pytest.approx(121.5)
    assert row["component_area_px"] == 24 and row["scene_id"] == "s1"
    assert result.seconds > 0 and result.config["kernel_size"] == 51


def test_dark_objects_are_found_too():
    image = water()
    image[:, 50:54, 50:54] -= 0.2
    result = detect_candidates(image, "s", DetectorConfig(threshold=15.0, min_area_px=8))
    assert len(result.candidates) == 1 and result.cutoff == 15.0


def test_results_are_repeatable_and_blank_images_are_empty():
    image = water(3)
    config = DetectorConfig(quantile=0.999)
    first = detect_candidates(image, "s", config).candidates
    assert first and first == detect_candidates(image, "s", config).candidates
    assert detect_candidates(np.full((3, 60, 60), 0.2), "s").candidates == []


def test_object_that_fills_its_window_hides_itself():
    image = water(size=300)
    image[:, 140:180, 130:170] += 0.2
    small = standardize(image, 21)[:, 160, 150]
    large = standardize(image, 151)[:, 160, 150]
    assert np.abs(large).min() > 2 * np.abs(small).max()


def test_toy_scene_is_repeatable_and_scored_by_distance():
    scene = make_scene(3, seed=1)
    assert scene.shape == (3, 900, 900) and np.array_equal(scene, make_scene(3, seed=1))
    y, x, _ = WHALES[0]
    rows = [{"x_px": x + 5, "y_px": y}, {"x_px": 5, "y_px": 5}]
    assert score(rows) == {"whales_found": 1, "unmatched_candidates": 1}


def test_overlay_is_written(tmp_path):
    result = detect_candidates(water(), "s", DetectorConfig(quantile=0.999))
    path = save_overlay(water(), result.anomaly_map, result.candidates, tmp_path / "o.png")
    assert path.stat().st_size > 0
