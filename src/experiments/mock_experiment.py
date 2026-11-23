"""Mock experiment runner for WhaleVision.

This module proves that the complete Dev 1 pipeline works before real whale
data or teammate modules are available. It intentionally uses synthetic data
that follow the frozen [3, 224, 224] image contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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


def _mock_loader(
    num_examples: int,
    batch_size: int,
    seed: int,
) -> DataLoader:
    """Create deterministic fake RGB crops and binary labels."""
    generator = torch.Generator().manual_seed(seed)

    images = torch.randn(
        num_examples,
        3,
        224,
        224,
        generator=generator,
    )
    labels = torch.randint(
        low=0,
        high=2,
        size=(num_examples,),
        generator=generator,
        dtype=torch.long,
    )

    return DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size,
        shuffle=False,
    )


def _build_model(model_name: ModelName) -> nn.Module:
    """Construct a supported mock-experiment model without downloads."""
    if model_name == "baseline_cnn":
        return BaselineCNN()

    if model_name == "resnet18":
        return build_resnet18(pretrained=False)

    raise ValueError(f"Unsupported model_name: {model_name}")


def run_mock_experiment(
    output_dir: str | Path,
    model_name: ModelName = "baseline_cnn",
    epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 0.001,
    seed: int = 42,
) -> dict[str, object]:
    """Run a complete synthetic WhaleVision experiment.

    The function trains on mock data, validates, reloads the best checkpoint,
    evaluates on a held-out mock test set, and writes the same artifact types
    expected from the future real-data experiment.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)

    train_loader = _mock_loader(8, batch_size, seed)
    val_loader = _mock_loader(4, batch_size, seed + 1)
    test_loader = _mock_loader(4, batch_size, seed + 2)

    model = _build_model(model_name)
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
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    prediction_rows = collect_predictions(model, test_loader)

    y_true = [int(row["label"]) for row in prediction_rows]
    y_pred = [int(row["predicted_class"]) for row in prediction_rows]

    summary = metrics_summary(y_true, y_pred)

    save_predictions_csv(
        prediction_rows,
        output_dir / "predictions.csv",
    )
    plot_confusion_matrix(
        y_true,
        y_pred,
        output_dir / "confusion_matrix.png",
    )
    plot_training_history(
        history,
        output_dir / "loss_history.png",
    )
    plot_metric_history(
        history,
        output_dir / "f1_history.png",
        metric="f1",
    )

    config = {
        "model_name": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "data": "synthetic_mock",
    }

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
    }


def main() -> None:
    """Run a one-epoch baseline mock experiment from the command line."""
    result = run_mock_experiment(
        output_dir="results/mock_experiment",
        model_name="baseline_cnn",
        epochs=1,
    )
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
