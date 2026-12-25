import pytest
import torch

from polypseg.augment import augment_pair, hflip, jitter, rot90, vflip
from polypseg.schedulers import build_schedule, cosine, step_decay, warmup


def test_flips_and_rotation_invert():
    x = torch.rand(3, 16, 16)
    assert hflip(hflip(x)).equal(x)
    assert vflip(vflip(x)).equal(x)
    assert rot90(rot90(x, 1), 3).equal(x)
    assert float(jitter(x).max()) <= 1


def test_augment_keeps_image_and_mask_aligned():
    mask = (torch.rand(1, 16, 16) > 0.5).float()
    for _ in range(20):
        image, moved = augment_pair(mask.repeat(3, 1, 1), mask)
        assert ((image[:1] > 0).float()).equal(moved)


def test_cosine_endpoints():
    assert abs(cosine(0, 10, 1.0) - 1.0) < 1e-3
    assert cosine(10, 10, 1.0) < 1e-3


def test_step_and_warmup():
    assert step_decay(0, 1.0, 10, 0.5) == 1.0
    assert step_decay(10, 1.0, 10, 0.5) == 0.5
    assert warmup(0, 1.0, 10) < 1.0 and warmup(100, 1.0, 10) == 1.0


def test_build_schedule():
    assert build_schedule("cosine", 0.1, 100)(0) > 0
    with pytest.raises(ValueError):
        build_schedule("unknown", 0.1, 100)
