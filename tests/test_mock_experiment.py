"""Tests for the WhaleVision mock end-to-end experiment runner."""

import json
from pathlib import Path

from src.experiments.mock_experiment import run_mock_experiment


def test_baseline_mock_experiment_creates_expected_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "baseline"

    result = run_mock_experiment(
        output_dir=output_dir,
        model_name="baseline_cnn",
        epochs=1,
        batch_size=2,
        seed=7,
    )

    expected_files = [
        "best_model.pt",
        "predictions.csv",
        "metrics.json",
        "config.json",
        "history.json",
        "confusion_matrix.png",
        "loss_history.png",
        "f1_history.png",
    ]

    for filename in expected_files:
        path = output_dir / filename
        assert path.exists(), f"Missing expected artifact: {filename}"
        assert path.stat().st_size > 0

    assert result["config"]["model_name"] == "baseline_cnn"

    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics


def test_resnet18_mock_experiment_runs_without_pretrained_download(tmp_path: Path) -> None:
    output_dir = tmp_path / "resnet"

    result = run_mock_experiment(
        output_dir=output_dir,
        model_name="resnet18",
        epochs=1,
        batch_size=2,
        seed=9,
    )

    assert (output_dir / "best_model.pt").exists()
    assert (output_dir / "metrics.json").exists()
    assert result["config"]["model_name"] == "resnet18"
