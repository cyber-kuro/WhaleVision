"""Mock experiment runner for WhaleVision.

This module supplies synthetic DataLoaders to the reusable experiment runner.
It verifies the complete Dev 1 pipeline before real whale data are available.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.experiments.runner import ModelName, run_experiment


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


def run_mock_experiment(
    output_dir: str | Path,
    model_name: ModelName = "baseline_cnn",
    epochs: int = 1,
    batch_size: int = 2,
    learning_rate: float = 0.001,
    seed: int = 42,
) -> dict[str, object]:
    """Run a complete synthetic WhaleVision experiment."""
    train_loader = _mock_loader(8, batch_size, seed)
    val_loader = _mock_loader(4, batch_size, seed + 1)
    test_loader = _mock_loader(4, batch_size, seed + 2)

    return run_experiment(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        output_dir=output_dir,
        model_name=model_name,
        epochs=epochs,
        learning_rate=learning_rate,
        seed=seed,
        pretrained=False,
        device="cpu",
        extra_config={
            "data": "synthetic_mock",
            "batch_size": batch_size,
        },
    )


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
