import torch

from polypseg.levelset import (
    gradient, grad_mag, curvature, edge_map, evolve, adaptive_steps, zero_crossing_mask,
)


def test_gradient_shapes():
    phi = torch.rand(1, 1, 16, 16)
    gx, gy = gradient(phi)
    assert gx.shape == phi.shape and gy.shape == phi.shape


def test_grad_mag_nonnegative():
    assert (grad_mag(torch.rand(1, 1, 8, 8)) >= 0).all()


def test_curvature_shape():
    phi = torch.rand(1, 1, 8, 8)
    assert curvature(phi).shape == phi.shape


def test_evolve_shape_and_finite():
    phi = torch.rand(1, 1, 16, 16)
    edge = edge_map(torch.rand(1, 3, 16, 16))
    out = evolve(phi, edge, steps=3)
    assert out.shape == phi.shape and torch.isfinite(out).all()


def test_adaptive_steps_bounds():
    e = torch.zeros(1, 1, 4, 4)
    assert adaptive_steps(e, 5, 40) == 5
    assert adaptive_steps(e + 10, 5, 40) == 40


def test_mask_binary():
    m = zero_crossing_mask(torch.randn(1, 1, 8, 8))
    assert set(m.unique().tolist()) <= {0.0, 1.0}
