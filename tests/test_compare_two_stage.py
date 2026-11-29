"""Two-stage checks on tiny generated images; no weights are downloaded."""

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.integration.compare_two_stage import STAGES, hold_batchnorm, run_one, unfreeze
from src.models.transfer import build_resnet18
from src.preprocessing.io import Box


def test_only_the_head_learns_until_unfrozen():
    model = build_resnet18(freeze_backbone=True)
    layers = hold_batchnorm(model)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def step(parameters):
        model.train()
        optimizer = torch.optim.Adam(parameters, lr=1e-2)
        nn.functional.cross_entropy(model(torch.randn(4, 3, 64, 64)), torch.tensor([0, 1, 0, 1])).backward()
        optimizer.step()
        return {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}

    assert step(model.fc.parameters()) == {"fc.weight", "fc.bias"}
    unfreeze(model, layers)
    changed = step(model.parameters())
    assert {"conv1.weight", "layer4.0.conv1.weight", "bn1.running_mean"} <= changed


def test_both_stages_are_scored(tmp_path):
    rows = []
    for i in range(6):
        pixels = np.random.default_rng(i).integers(60, 90, (128, 128, 3), dtype=np.uint8)
        if i % 2:
            pixels[56:72, 56:72] = 220
        Image.fromarray(pixels).save(tmp_path / f"{i}.tif")
        rows.append(
            {
                "scene_id": str(i), "candidate_id": f"{i}_c0", "x_px": 64.0, "y_px": 64.0,
                "label": i % 2, "source_image": f"{i}.tif", "crop_size": 64,
            }
        )
    boxes = {f"{i}.tif": [Box(64, 64, 16, 16)] for i in (1, 3, 5)}
    data = {"fold": 0, "train": rows, "val": rows, "test": rows, "test_boxes": boxes}
    checkpoint = tmp_path / "current.pt"
    result = run_one(data, tmp_path, 0, False, "cpu", checkpoint, epochs=(1, 1))
    assert not checkpoint.exists()
    for stage in STAGES:
        assert result[stage]["whales"] == 3 and 0 <= result[stage]["whales_found"] <= 3
        assert len(result[stage]["history"]) == 1
