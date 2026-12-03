"""Reusable experiment runner for WhaleVision.

This module is dataset-agnostic. It accepts compatible PyTorch DataLoaders,
trains a selected model, evaluates the best checkpoint, and writes a standard
artifact bundle. Real data can replace mock data without changing this code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal

import torch
from torch import nn

from src.evaluation.inference import collect_predictions, save_predictions_csv
from src.evaluation.reporting import (
    metrics_summary,
    plot_confusion_matrix,
    plot_metric_history,
    plot_training_history,
)
from src.models.baseline_cnn import BaselineCNN
from src.models.training import fit, set_seed
from src.models.transfer import build_resnet18


ModelName = Literal["baseline_cnn", "resnet18"]


def build_model(
    model_name: ModelName,
    pretrained: bool = False,
) -> nn.Module:
    """Construct a supported WhaleVision classifier."""
    if model_name == "baseline_cnn":
        return BaselineCNN()

    if model_name == "resnet18":
        return build_resnet18(pretrained=pretrained)

    raise ValueError(f"Unsupported model_name: {model_name}")


def run_experiment(
    train_loader: Iterable[Any],
    val_loader: Iterable[Any],
    test_loader: Iterable[Any],
    output_dir: str | Path,
    model_name: ModelName = "baseline_cnn",
    epochs: int = 1,
    learning_rate: float = 0.001,
    seed: int = 42,
    pretrained: bool = False,
    device: torch.device | str = "cpu",
    decision_threshold: float = 0.50,
    extra_config: dict[str, object] | None = None,
) -> dict[str, object]:
    """Train, evaluate, and save a standard WhaleVision artifact bundle."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    if not 0.0 <= decision_threshold <= 1.0:
        raise ValueError("decision_threshold must be between 0 and 1.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    model = build_model(model_name=model_name, pretrained=pretrained)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    checkpoint_path = output_dir / "best_model.pt"

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        epochs=epochs,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    prediction_rows = collect_predictions(
        model=model,
        data_loader=test_loader,
        device=device,
        whale_threshold=decision_threshold,
    )

    y_true = [int(row["label"]) for row in prediction_rows]
    y_pred = [int(row["predicted_class"]) for row in prediction_rows]
    summary = metrics_summary(y_true, y_pred)

    save_predictions_csv(prediction_rows, output_dir / "predictions.csv")
    plot_confusion_matrix(y_true, y_pred, output_dir / "confusion_matrix.png")
    plot_training_history(history, output_dir / "loss_history.png")
    plot_metric_history(history, output_dir / "f1_history.png", metric="f1")

    config: dict[str, object] = {
        "model_name": model_name,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "pretrained": pretrained,
        "device": str(device),
        "decision_threshold": decision_threshold,
    }

    if extra_config:
        config.update(extra_config)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    with (output_dir / "history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    return {
        "output_dir": str(output_dir),
        "checkpoint": str(checkpoint_path),
        "metrics": summary,
        "config": config,
        "history": history,
        "predictions": prediction_rows,
    }
