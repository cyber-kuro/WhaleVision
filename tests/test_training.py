"""Tests for the reusable WhaleVision training pipeline."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.baseline_cnn import BaselineCNN
from src.models.training import (
    fit,
    set_seed,
    train_one_epoch,
    validate_one_epoch,
)


def _fake_loader(num_examples: int = 4, batch_size: int = 2) -> DataLoader:
    images = torch.randn(num_examples, 3, 224, 224)
    labels = torch.tensor([i % 2 for i in range(num_examples)], dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size)


def test_train_one_epoch_returns_finite_metrics() -> None:
    set_seed(42)

    model = BaselineCNN()
    loader = _fake_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    result = train_one_epoch(model, loader, optimizer, criterion)

    assert result.loss >= 0.0
    assert torch.isfinite(torch.tensor(result.loss))
    assert 0.0 <= result.precision <= 1.0
    assert 0.0 <= result.recall <= 1.0
    assert 0.0 <= result.f1 <= 1.0


def test_validate_one_epoch_does_not_create_gradients() -> None:
    set_seed(42)

    model = BaselineCNN()
    loader = _fake_loader()
    criterion = nn.CrossEntropyLoss()

    result = validate_one_epoch(model, loader, criterion)

    assert result.loss >= 0.0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_fit_saves_best_checkpoint_and_history(tmp_path: Path) -> None:
    set_seed(42)

    model = BaselineCNN()
    train_loader = _fake_loader()
    val_loader = _fake_loader()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    checkpoint_path = tmp_path / "best_model.pt"

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        epochs=2,
        checkpoint_path=checkpoint_path,
    )

    assert checkpoint_path.exists()
    assert len(history) == 2

    for row in history:
        assert "epoch" in row
        assert "train" in row
        assert "val" in row
        assert "loss" in row["train"]
        assert "f1" in row["train"]
        assert "loss" in row["val"]
        assert "f1" in row["val"]


def test_dictionary_batch_contract_is_supported() -> None:
    class DictDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int):
            return {
                "image": torch.randn(3, 224, 224),
                "label": torch.tensor(index % 2, dtype=torch.long),
                "candidate_id": f"candidate-{index}",
                "scene_id": "mock-scene",
            }

    set_seed(42)

    model = BaselineCNN()
    loader = DataLoader(DictDataset(), batch_size=2)
    criterion = nn.CrossEntropyLoss()

    result = validate_one_epoch(model, loader, criterion)

    assert result.loss >= 0.0
