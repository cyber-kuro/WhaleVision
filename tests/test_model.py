"""Smoke tests for the WhaleVision baseline CNN."""

import torch
from torch import nn

from src.models.baseline_cnn import BaselineCNN, predict_whale


def test_forward_batch_size_one() -> None:
    model = BaselineCNN()
    images = torch.randn(1, 3, 224, 224)

    logits = model(images)

    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


def test_forward_larger_batch() -> None:
    model = BaselineCNN()
    images = torch.randn(4, 3, 224, 224)

    logits = model(images)

    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all()


def test_predict_whale_returns_valid_probabilities() -> None:
    model = BaselineCNN()
    images = torch.randn(3, 3, 224, 224)

    predicted_classes, whale_probabilities = predict_whale(model, images)

    assert predicted_classes.shape == (3,)
    assert whale_probabilities.shape == (3,)
    assert torch.all((predicted_classes == 0) | (predicted_classes == 1))
    assert torch.all(whale_probabilities >= 0.0)
    assert torch.all(whale_probabilities <= 1.0)


def test_one_fake_training_step() -> None:
    torch.manual_seed(42)

    model = BaselineCNN()
    model.train()

    images = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    logits = model(images)
    loss = criterion(logits, labels)

    assert torch.isfinite(loss)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def test_wrong_input_shape_raises_value_error() -> None:
    model = BaselineCNN()
    wrong_shape = torch.randn(2, 1, 224, 224)

    try:
        model(wrong_shape)
    except ValueError:
        pass
    else:
        raise AssertionError("BaselineCNN should reject non-RGB input.")
