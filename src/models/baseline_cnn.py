"""Simple CNN baseline for WhaleVision.

This model is intentionally small and easy to understand. It is the first
deep-learning baseline for the project, not the final model.

Input contract:
    float tensor with shape [B, 3, 224, 224]

Output contract:
    logits with shape [B, 2]

Class mapping:
    0 = non-whale
    1 = whale
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class BaselineCNN(nn.Module):
    """Small convolutional neural network for whale/non-whale classification."""

    def __init__(self) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),

            # Convert each of the 64 feature maps into one summary value.
            # This keeps the classifier small and avoids a huge fully connected layer.
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Linear(in_features=64, out_features=2)

    def forward(self, x: Tensor) -> Tensor:
        """Return two logits per image: non-whale and whale."""
        if x.ndim != 4:
            raise ValueError(
                f"Expected input shape [B, 3, 224, 224], got {tuple(x.shape)}."
            )

        if x.shape[1:] != (3, 224, 224):
            raise ValueError(
                f"Expected input shape [B, 3, 224, 224], got {tuple(x.shape)}."
            )

        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


@torch.no_grad()
def predict_whale(model: nn.Module, images: Tensor) -> tuple[Tensor, Tensor]:
    """Return predicted classes and whale probabilities.

    Returns
    -------
    predicted_classes:
        Integer tensor with shape [B]. 0 = non-whale, 1 = whale.
    whale_probabilities:
        Float tensor with shape [B]. Each value is between 0 and 1.
    """
    model.eval()

    logits = model(images)
    probabilities = torch.softmax(logits, dim=1)

    predicted_classes = torch.argmax(probabilities, dim=1)
    whale_probabilities = probabilities[:, 1]

    return predicted_classes, whale_probabilities
