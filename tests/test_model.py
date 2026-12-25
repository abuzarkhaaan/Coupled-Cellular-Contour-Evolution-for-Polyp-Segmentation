import json
from pathlib import Path

import pytest
import torch

from polypseg.model import CoupledModel
from polypseg.unet import UNetLite

VARIANTS = json.loads(Path(__file__).parents[1].joinpath("configs/ablation.json").read_text())


@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_shape_range_and_gradients(variant):
    model = CoupledModel(8, steps=3, **VARIANTS[variant])
    pred, phi = model(torch.rand(2, 3, 32, 32))
    assert pred.shape == phi.shape == (2, 1, 32, 32)
    assert 0 <= pred.min().item() and pred.max().item() <= 1
    pred.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_unet_matches_model_interface():
    pred, logits = UNetLite(8)(torch.rand(1, 3, 32, 32))
    assert pred.shape == logits.shape == (1, 1, 32, 32)
