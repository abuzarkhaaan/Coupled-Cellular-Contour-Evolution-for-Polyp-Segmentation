"""Modules exchanging information between cellular state and contour."""
import torch
import torch.nn as nn


class Gate(nn.Module):
    """Scale the cellular state by a contour-dependent gate."""

    def __init__(self, ch):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(ch + 1, ch, 3, padding=1), nn.Sigmoid())

    def forward(self, h, phi):
        return h * self.gate(torch.cat([h, torch.sigmoid(phi)], 1))


class FeedbackFusion(nn.Module):
    """Add contour feedback to the cellular state."""

    def __init__(self, ch):
        super().__init__()
        self.mix = nn.Conv2d(ch + 1, ch, 1)

    def forward(self, h, phi):
        return h + self.mix(torch.cat([h, phi], 1))
