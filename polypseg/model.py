"""Coupled cellular-automaton and level-set segmentation model."""
import torch
import torch.nn as nn

from polypseg.coupling import FeedbackFusion, Gate
from polypseg.levelset import curvature, grad_mag
from polypseg.unet import UNetLite


class CellularStep(nn.Module):
    """One residual update of the cellular state from its 3x3 neighbourhood."""

    def __init__(self, ch=16, hidden=64):
        super().__init__()
        self.perceive = nn.Conv2d(ch, ch * 3, 3, padding=1, groups=ch, bias=False)
        self.update = nn.Sequential(
            nn.Conv2d(ch * 3, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, ch, 1, bias=False))

    def forward(self, h, step_size=0.1):
        return h + step_size * torch.tanh(self.update(self.perceive(h)))


class ContourStep(nn.Module):
    """One level-set update with learned velocity and curvature weights."""

    def __init__(self, ch=16):
        super().__init__()
        self.terms = nn.Conv2d(ch + 1, 2, 1)

    def forward(self, phi, h, dt=0.25, bound=5.0):
        velocity, smoothing = self.terms(torch.cat([h, phi], 1)).chunk(2, 1)
        bend = curvature(phi, 1e-3).clamp(-bound, bound)
        force = torch.tanh(velocity) + torch.sigmoid(smoothing) * bend
        return (phi + dt * grad_mag(phi, 1e-3) * force).clamp(-bound, bound)


class CoupledModel(nn.Module):
    """Jointly evolve cellular state and contour; returns (probability, phi).

    The flags disable the contour gate, the level-set update and the contour
    feedback for ablation. Without the level set the contour is read directly
    from the final cellular state.
    """

    def __init__(self, ch=16, steps=8, gate=True, levelset=True, feedback=True):
        super().__init__()
        self.steps = steps
        self.encode = nn.Conv2d(3, ch, 3, padding=1)
        self.cell = CellularStep(ch)
        self.contour_init = nn.Conv2d(ch, 1, 1)
        self.gate = Gate(ch) if gate else None
        self.contour = ContourStep(ch) if levelset else None
        self.feedback = FeedbackFusion(ch) if feedback else None

    def forward(self, x):
        h = torch.tanh(self.encode(x))
        phi = self.contour_init(h)
        for _ in range(self.steps):
            state = self.feedback(h, phi) if self.feedback else h
            state = self.gate(state, phi) if self.gate else state
            h = self.cell(state)
            phi = self.contour(phi, h) if self.contour else self.contour_init(h)
        return torch.sigmoid(phi), phi


def build_model(cfg):
    if cfg.get("model", "coupled") == "unet":
        return UNetLite(cfg["channels"])
    flags = {k: cfg[k] for k in ("gate", "levelset", "feedback") if k in cfg}
    return CoupledModel(cfg["channels"], cfg["steps"], **flags)
