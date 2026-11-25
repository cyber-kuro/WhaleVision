"""Dev 3 tests. They use generated fixtures only, so no download is needed."""

import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from src.experiments.runner import run_experiment
from src.preprocessing.build_dataset import build_rows, load_sources, sample_background
from src.preprocessing.candidates import (
    label_candidates,
    read_records,
    validate_candidates,
    write_records,
)
from src.preprocessing.crops import extract_crop, to_model_input, window_start
from src.preprocessing.dataset import CandidateCropDataset, make_dataloaders, normalize_crop
from src.preprocessing.download import extract
from src.preprocessing.io import Box, load_image, load_yolo_boxes, to_chw_float
from src.preprocessing.splits import (
    assign_splits,
    find_duplicate_pairs,
    find_leakage,
    group_images,
)


def candidate(**changes):
    row = {
        "scene_id": "s1",
        "candidate_id": "c1",
        "x_px": 10.0,
        "y_px": 20.0,
        "anomaly_score": 5.0,
        "component_area_px": 12,
    }
    return {**row, **changes}


def noisy_image(seed, base, size=128):
    rng = np.random.default_rng(seed)
    image = np.full((3, size, size), base, dtype=np.float32)
    return np.clip(image + rng.normal(0, 0.02, image.shape).astype(np.float32), 0, 1)


@pytest.fixture
def source_root(tmp_path):
    """Ten images, each with a distinct color and one bright whale blob."""
    folder = tmp_path / "raw" / "obj_train_data" / "real"
    folder.mkdir(parents=True)
    for index in range(10):
        pixels = (noisy_image(index, 0.1 + 0.05 * index) * 255).astype(np.uint8)
        pixels[:, 20:36, 20:40] = np.random.default_rng(100 + index).integers(
            0, 255, (3, 16, 20)
        )
        Image.fromarray(pixels.transpose(1, 2, 0)).save(folder / f"whale{index:04d}.tif")
        (folder / f"whale{index:04d}.txt").write_text("0 0.234375 0.21875 0.15625 0.125\n")
    return tmp_path / "raw"


def test_load_image_scales_and_orders_channels(tmp_path):
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[1, 2] = (255, 0, 51)
    Image.fromarray(pixels).save(tmp_path / "a.tif")
    image = load_image(tmp_path / "a.tif")
    assert image.shape == (3, 4, 6) and image.dtype == np.float32
    assert image[:, 1, 2].tolist() == pytest.approx([1.0, 0.0, 0.2])


def test_to_chw_float_handles_uint16_gray_and_extra_bands():
    assert to_chw_float(np.full((2, 2), 65535, np.uint16)).max() == 1.0
    assert to_chw_float(np.zeros((2, 2, 4), np.uint8)).shape == (3, 2, 2)
    with pytest.raises(ValueError):
        to_chw_float(np.zeros((2, 2, 3), np.float32))


def test_yolo_boxes_convert_to_pixels(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("0 0.5 0.25 0.2 0.1\n\n")
    assert load_yolo_boxes(path, 100, 200) == [Box(50.0, 50.0, 20.0, 20.0)]
    assert Box(50, 50, 20, 20).bounds == (40, 40, 60, 60)


@pytest.mark.parametrize("text", ["0 0.5 0.5 0.1", "0 1.5 0.5 0.1 0.1"])
def test_bad_yolo_rows_are_rejected(tmp_path, text):
    path = tmp_path / "a.txt"
    path.write_text(text)
    with pytest.raises(ValueError):
        load_yolo_boxes(path, 100, 100)


def test_crop_uses_x_as_column_and_y_as_row():
    image = np.zeros((3, 20, 30), np.float32)
    image[:, 5, 12] = 1.0
    crop = extract_crop(image, x_px=12, y_px=5, size=4)
    assert crop.shape == (3, 4, 4) and crop[0, 2, 2] == 1.0


@pytest.mark.parametrize("border", ["shift", "reflect"])
@pytest.mark.parametrize("point", [(0, 0), (29, 0), (0, 19), (29, 19), (15, 10)])
def test_border_crops_keep_their_size(border, point):
    image = np.random.default_rng(0).random((3, 20, 30)).astype(np.float32)
    assert extract_crop(image, *point, size=12, border=border).shape == (3, 12, 12)


def test_shift_crop_contains_the_point_and_only_real_pixels():
    image = np.arange(400, dtype=np.float32).reshape(1, 20, 20)
    crop = extract_crop(image, 19, 0, size=8)
    assert np.array_equal(crop, image[:, 0:8, 12:20])
    assert window_start(19, 8, 20) == 12


def test_crop_rejects_outside_points_and_oversized_windows():
    image = np.zeros((3, 10, 10), np.float32)
    with pytest.raises(ValueError):
        extract_crop(image, 10, 0, 4)
    with pytest.raises(ValueError):
        extract_crop(image, 5, 5, 11)


def test_model_input_matches_contract():
    tensor = to_model_input(np.random.default_rng(0).random((3, 64, 64)))
    assert tensor.shape == (3, 224, 224) and tensor.dtype == torch.float32
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0


def test_candidate_validation():
    assert len(validate_candidates([candidate(), candidate(candidate_id="c2")])) == 2
    assert validate_candidates([]) == []
    with pytest.raises(ValueError, match="anomaly_score"):
        row = candidate()
        del row["anomaly_score"]
        validate_candidates([row])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_candidates([candidate(), candidate()])


def test_candidate_ids_must_be_unique_across_scenes():
    with pytest.raises(ValueError, match="Duplicate"):
        validate_candidates([candidate(), candidate(scene_id="s2")])


def test_candidates_are_labeled_by_distance():
    rows = [candidate(), candidate(candidate_id="c2", x_px=90.0)]
    labeled = label_candidates(rows, {"s1": [Box(13, 24, 8, 8)]}, max_distance_px=5)
    assert [row["label"] for row in labeled] == [1, 0]
    assert labeled[0]["matching_distance"] == 5.0
    assert labeled[0]["source_annotation_id"] == "s1:0"


def test_labeling_separates_empty_scenes_from_unannotated_ones():
    assert label_candidates([candidate()], {"s1": []}, 5)[0]["label"] == 0
    with pytest.raises(KeyError):
        label_candidates([candidate()], {}, 5)


def test_records_round_trip(tmp_path):
    rows = [candidate(label=1, crop_size=64)]
    loaded = read_records(write_records(rows, tmp_path / "m" / "a.csv"))
    assert loaded[0]["x_px"] == 10.0 and loaded[0]["label"] == 1
    assert loaded[0]["crop_size"] == 64 and loaded[0]["scene_id"] == "s1"


def test_shifted_copy_of_a_whale_is_detected():
    whale = np.random.default_rng(5).random((3, 20, 20)).astype(np.float32)
    images = {name: noisy_image(i, 0.3) for i, name in enumerate("abc")}
    images["a"][:, 10:30, 10:30] = whale
    images["b"][:, 70:90, 50:70] = whale
    boxes = {"a": [Box(20, 20, 20, 20)], "b": [Box(60, 80, 20, 20)]}
    assert [pair[:2] for pair in find_duplicate_pairs(images, boxes)] == [("a", "b")]


def test_grouping_joins_similar_water_only():
    images = {"a": noisy_image(1, 0.3), "b": noisy_image(2, 0.3), "c": noisy_image(3, 0.6)}
    groups = group_images(images, {})
    assert groups["a"] == groups["b"] != groups["c"]


def test_splits_keep_groups_whole_and_are_repeatable():
    groups = {f"i{n}": n // 3 for n in range(60)}
    weights = {key: 1 for key in groups}
    first = assign_splits(groups, weights, seed=1)
    assert first == assign_splits(groups, weights, seed=1)
    assert set(first.values()) == {"train", "val", "test"}
    for group in set(groups.values()):
        assert len({first[key] for key in groups if groups[key] == group}) == 1
    assert sum(value == "train" for value in first.values()) == 36


def test_find_leakage_reports_shared_scenes_and_duplicates():
    base = {"candidate_id": "1", "source_image": "a", "scene_id": "s", "split": "train"}
    other = {"candidate_id": "2", "source_image": "b", "scene_id": "t", "split": "test"}
    assert find_leakage([base, other]) == []
    assert len(find_leakage([base, {**other, "scene_id": "s"}])) == 1
    assert find_leakage([base, other], [("a", "b", 1.0)]) == ["same whale in a and b"]


def test_background_windows_avoid_whales():
    import random

    box = Box(30, 30, 20, 20)
    points = sample_background((128, 128), [box], 64, 2, random.Random(0))
    assert points
    for x, y in points:
        assert x - 32 >= 40 or y - 32 >= 40
    assert sample_background((128, 128), [Box(64, 64, 60, 60)], 64, 2, random.Random(0)) == []


def test_unlabeled_images_are_excluded(source_root):
    (source_root / "obj_train_data/real/whale0003.txt").write_text("")
    images, _, excluded = load_sources(source_root)
    assert len(images) == 9
    assert excluded == ["obj_train_data/real/whale0003.tif"]


def test_manifest_has_contract_fields_and_no_leakage(source_root):
    images, boxes, _ = load_sources(source_root)
    rows = build_rows(images, boxes, 64, 2, seed=42)
    assert rows == build_rows(images, boxes, 64, 2, seed=42)
    validate_candidates(rows)
    assert {"label", "split", "crop_path"} <= set(rows[0])
    assert {row["label"] for row in rows} == {0, 1}
    assert find_leakage(rows) == []


def test_eval_items_are_deterministic_and_only_training_augments(source_root):
    images, boxes, _ = load_sources(source_root)
    rows = build_rows(images, boxes, 64, 2, seed=42)
    plain = CandidateCropDataset(rows, source_root)
    assert torch.equal(plain[0]["image"], plain[0]["image"])
    torch.manual_seed(0)
    training = CandidateCropDataset(rows, source_root, training=True)
    assert any(
        not torch.equal(training[0]["image"], plain[0]["image"]) for _ in range(5)
    )
    assert set(plain[0]) == {"image", "label", "candidate_id", "scene_id"}


def test_normalization_removes_water_color_but_keeps_contrast():
    crop = torch.full((3, 10, 10), 0.4)
    crop[:, 0, 0] = 0.43
    result = normalize_crop(crop, scale=0.015)
    assert result[:, 5, 5].tolist() == [0.0, 0.0, 0.0]
    assert result[0, 0, 0].item() == pytest.approx(2.0, abs=1e-4)
    assert torch.allclose(result, normalize_crop(crop + 0.1, scale=0.015), atol=1e-4)


def test_labeled_dev2_candidates_feed_the_cropper(source_root):
    name = "obj_train_data/real/whale0000.tif"
    found = [candidate(x_px=29.0, y_px=27.0), candidate(candidate_id="c2", x_px=100.0)]
    rows = label_candidates(found, {"s1": [Box(30, 28, 20, 16)]}, max_distance_px=10)
    rows = [{**row, "source_image": name, "crop_size": 64} for row in rows]
    data = CandidateCropDataset(rows, source_root)
    assert [data[0]["label"], data[1]["label"]] == [1, 0]
    assert data[0]["image"].shape == (3, 224, 224)
    assert data[0]["candidate_id"] == "c1" and data[0]["scene_id"] == "s1"


def test_loaders_run_through_dev1_runner(source_root, tmp_path):
    images, boxes, _ = load_sources(source_root)
    manifest = write_records(build_rows(images, boxes, 64, 2, 42), tmp_path / "m.csv")
    loaders = make_dataloaders(manifest, source_root, batch_size=4)
    batch = next(iter(loaders["train"]))
    assert batch["image"].shape[1:] == (3, 224, 224)
    assert batch["image"].dtype == torch.float32 and batch["label"].ndim == 1
    result = run_experiment(
        loaders["train"], loaders["val"], loaders["test"], tmp_path / "out"
    )
    ids = {row["candidate_id"] for row in read_records(manifest)}
    assert {row["candidate_id"] for row in result["predictions"]} <= ids


def test_extract_rejects_unsafe_paths(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../evil.txt", "x")
    with pytest.raises(ValueError, match="Unsafe"):
        extract(archive, tmp_path / "out")
