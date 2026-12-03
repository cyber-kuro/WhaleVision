"""Tests for transfer learning, inference export, and reporting helpers."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.evaluation.inference import collect_predictions, save_predictions_csv
from src.evaluation.reporting import (
    confusion_matrix_2x2,
    metrics_summary,
    plot_confusion_matrix,
    plot_metric_history,
    plot_training_history,
)
from src.models.baseline_cnn import BaselineCNN
from src.models.transfer import build_resnet18


class _DictDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int):
        return {
            "image": torch.randn(3, 224, 224),
            "label": torch.tensor(index % 2, dtype=torch.long),
            "candidate_id": f"candidate-{index}",
            "scene_id": "mock-scene",
        }


def test_resnet18_output_shape_without_download() -> None:
    model = build_resnet18(pretrained=False)
    images = torch.randn(2, 3, 224, 224)

    logits = model(images)

    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_collect_predictions_and_save_csv(tmp_path: Path) -> None:
    model = BaselineCNN()
    loader = DataLoader(_DictDataset(), batch_size=2)

    rows = collect_predictions(model, loader)

    assert len(rows) == 2
    assert rows[0]["scene_id"] == "mock-scene"
    assert 0.0 <= float(rows[0]["whale_probability"]) <= 1.0

    output = save_predictions_csv(rows, tmp_path / "predictions.csv")

    assert output.exists()
    assert "candidate_id" in output.read_text(encoding="utf-8")


def test_reporting_helpers_create_expected_outputs(tmp_path: Path) -> None:
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]

    matrix = confusion_matrix_2x2(y_true, y_pred)
    summary = metrics_summary(y_true, y_pred)

    assert matrix.tolist() == [[1, 1], [1, 1]]
    assert summary["tp"] == 1
    assert summary["fp"] == 1
    assert summary["fn"] == 1
    assert summary["tn"] == 1

    confusion_path = plot_confusion_matrix(
        y_true,
        y_pred,
        tmp_path / "confusion.png",
    )

    assert confusion_path.exists()
    assert confusion_path.stat().st_size > 0


def test_history_plots_are_created(tmp_path: Path) -> None:
    history = [
        {
            "epoch": 1,
            "train": {"loss": 0.9, "precision": 0.5, "recall": 0.5, "f1": 0.5},
            "val": {"loss": 1.0, "precision": 0.4, "recall": 0.5, "f1": 0.44},
        },
        {
            "epoch": 2,
            "train": {"loss": 0.7, "precision": 0.6, "recall": 0.6, "f1": 0.6},
            "val": {"loss": 0.8, "precision": 0.5, "recall": 0.6, "f1": 0.55},
        },
    ]

    loss_path = plot_training_history(history, tmp_path / "loss.png")
    f1_path = plot_metric_history(history, tmp_path / "f1.png", metric="f1")

    assert loss_path.exists()
    assert f1_path.exists()
    assert loss_path.stat().st_size > 0
    assert f1_path.stat().st_size > 0
