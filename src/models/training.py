"""Reusable training utilities for WhaleVision classifiers.

The functions in this module intentionally depend only on:
- a PyTorch model,
- a compatible DataLoader,
- an optimizer,
- a loss function.

They do not depend on WhaleVision's real satellite dataset, which allows
Dev 1 to build and test the training pipeline independently.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from src.evaluation.metrics import binary_classification_metrics


@dataclass(frozen=True)
class EpochResult:
    """Metrics collected from one complete train or validation epoch."""

    loss: float
    precision: float
    recall: float
    f1: float


def set_seed(seed: int = 42) -> None:
    """Set common random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _unpack_batch(batch: Any) -> tuple[Tensor, Tensor]:
    """Extract image and label tensors from tuple/list or dictionary batches."""
    if isinstance(batch, dict):
        if "image" not in batch or "label" not in batch:
            raise KeyError("Dictionary batches must contain 'image' and 'label'.")
        return batch["image"], batch["label"]

    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]

    raise TypeError(
        "Expected each batch to be a dict with image/label or a tuple/list "
        "whose first two items are images and labels."
    )


def _finish_epoch(
    total_loss: float,
    total_examples: int,
    true_labels: list[int],
    predicted_labels: list[int],
) -> EpochResult:
    """Build an EpochResult from accumulated losses and predictions."""
    if total_examples == 0:
        raise ValueError("DataLoader produced zero examples.")

    metrics = binary_classification_metrics(true_labels, predicted_labels)

    return EpochResult(
        loss=total_loss / total_examples,
        precision=metrics.precision,
        recall=metrics.recall,
        f1=metrics.f1,
    )


def train_one_epoch(
    model: nn.Module,
    data_loader: Iterable[Any],
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device | str = "cpu",
) -> EpochResult:
    """Train the model for one epoch and return aggregate metrics."""
    model.train()
    model.to(device)

    total_loss = 0.0
    total_examples = 0
    true_labels: list[int] = []
    predicted_labels: list[int] = []

    for batch in data_loader:
        images, labels = _unpack_batch(batch)
        images = images.to(device)
        labels = labels.to(device=device, dtype=torch.long)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise ValueError("Training loss became non-finite.")

        loss.backward()
        optimizer.step()

        batch_size = labels.shape[0]
        total_loss += float(loss.detach().item()) * batch_size
        total_examples += batch_size

        predictions = torch.argmax(logits.detach(), dim=1)
        true_labels.extend(labels.detach().cpu().tolist())
        predicted_labels.extend(predictions.cpu().tolist())

    return _finish_epoch(
        total_loss=total_loss,
        total_examples=total_examples,
        true_labels=true_labels,
        predicted_labels=predicted_labels,
    )


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    data_loader: Iterable[Any],
    criterion: nn.Module,
    device: torch.device | str = "cpu",
) -> EpochResult:
    """Evaluate the model for one epoch without gradient updates."""
    model.eval()
    model.to(device)

    total_loss = 0.0
    total_examples = 0
    true_labels: list[int] = []
    predicted_labels: list[int] = []

    for batch in data_loader:
        images, labels = _unpack_batch(batch)
        images = images.to(device)
        labels = labels.to(device=device, dtype=torch.long)

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise ValueError("Validation loss became non-finite.")

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

        predictions = torch.argmax(logits, dim=1)
        true_labels.extend(labels.cpu().tolist())
        predicted_labels.extend(predictions.cpu().tolist())

    return _finish_epoch(
        total_loss=total_loss,
        total_examples=total_examples,
        true_labels=true_labels,
        predicted_labels=predicted_labels,
    )


def fit(
    model: nn.Module,
    train_loader: Iterable[Any],
    val_loader: Iterable[Any],
    optimizer: Optimizer,
    criterion: nn.Module,
    epochs: int,
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> list[dict[str, Any]]:
    """Train for multiple epochs and save the checkpoint with best validation F1.

    Returns a history list containing one dictionary per epoch.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_val_f1 = float("-inf")

    for epoch in range(1, epochs + 1):
        train_result = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        val_result = validate_one_epoch(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        history.append(
            {
                "epoch": epoch,
                "train": asdict(train_result),
                "val": asdict(val_result),
            }
        )

        if val_result.f1 > best_val_f1:
            best_val_f1 = val_result.f1
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": val_result.f1,
                },
                checkpoint_path,
            )

    return history
