"""Tests for the generic experiment runner and candidate comparison."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.combined import compare_candidate_filtering
from src.experiments.runner import run_experiment


def _loader(seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(4, 3, 224, 224, generator=generator)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=2)


def test_generic_runner_creates_real_data_ready_artifacts(tmp_path: Path) -> None:
    result = run_experiment(
        train_loader=_loader(1),
        val_loader=_loader(2),
        test_loader=_loader(3),
        output_dir=tmp_path / "run",
        model_name="baseline_cnn",
        epochs=1,
        seed=42,
        extra_config={"data": "unit_test_fixture"},
    )

    assert (tmp_path / "run" / "best_model.pt").exists()
    assert (tmp_path / "run" / "predictions.csv").exists()
    assert (tmp_path / "run" / "metrics.json").exists()
    assert result["config"]["data"] == "unit_test_fixture"
    assert len(result["predictions"]) == 4


def test_candidate_filtering_comparison() -> None:
    rows = [
        {"label": 1, "predicted_class": 1},
        {"label": 1, "predicted_class": 0},
        {"label": 0, "predicted_class": 0},
        {"label": 0, "predicted_class": 0},
        {"label": 0, "predicted_class": 1},
    ]

    result = compare_candidate_filtering(rows)

    assert result["candidates_before"] == 5
    assert result["candidates_after"] == 2
    assert result["candidate_reduction"] == 3
    assert result["candidate_reduction_fraction"] == 0.6

    assert result["whale_candidates_before"] == 2
    assert result["whales_retained_after"] == 1
    assert result["candidate_level_whale_recall_after"] == 0.5

    assert result["false_positives_before"] == 3
    assert result["false_positives_after"] == 1
    assert result["false_positives_removed"] == 2
    assert result["false_positive_reduction_fraction"] == 2 / 3
