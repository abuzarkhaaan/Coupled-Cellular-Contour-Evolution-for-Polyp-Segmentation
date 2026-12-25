import pytest
import torch

from polypseg.metrics import dice, iou, mean_metric


def test_perfect_overlap():
    t = (torch.rand(1, 1, 8, 8) > 0.5).float()
    assert abs(dice(t, t).item() - 1) < 1e-4
    assert abs(iou(t, t).item() - 1) < 1e-4


def test_half_overlap():
    p = torch.tensor([1.0, 1.0, 0.0, 0.0])
    t = torch.tensor([0.0, 1.0, 1.0, 0.0])
    assert abs(dice(p, t).item() - 0.5) < 1e-4
    assert abs(iou(p, t).item() - 1 / 3) < 1e-4


def test_mean_metric():
    assert mean_metric([{"dice": 1}, {"dice": 3}]) == 2
    with pytest.raises(ValueError):
        mean_metric([])
