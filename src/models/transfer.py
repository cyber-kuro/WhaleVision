"""Transfer-learning model options for WhaleVision.

The default test/development path uses weights=None so no internet access is
required. For a real training run, pretrained=True requests torchvision's
ImageNet-pretrained ResNet-18 weights.
"""

from __future__ import annotations

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(
    pretrained: bool = False,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a ResNet-18 classifier with two WhaleVision output classes.

    Parameters
    ----------
    pretrained:
        If True, request torchvision's default ImageNet weights. This may
        require a local cache or internet access.
    freeze_backbone:
        If True, freeze all original ResNet parameters and train only the
        replacement final classification layer.
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 2)

    return model
