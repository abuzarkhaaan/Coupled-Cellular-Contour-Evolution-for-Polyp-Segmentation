"""Two-level U-Net baseline."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x)


class UNetLite(nn.Module):
    """Returns (probability, logits), matching CoupledModel."""

    def __init__(self, ch=16):
        super().__init__()
        self.enc1 = ConvBlock(3, ch)
        self.enc2 = ConvBlock(ch, ch * 2)
        self.up = nn.ConvTranspose2d(ch * 2, ch, 2, stride=2)
        self.dec1 = ConvBlock(ch * 2, ch)
        self.head = nn.Conv2d(ch, 1, 1)

    def forward(self, x):
        skip = self.enc1(x)
        deep = self.enc2(F.max_pool2d(skip, 2))
        logits = self.head(self.dec1(torch.cat([self.up(deep), skip], 1)))
        return torch.sigmoid(logits), logits
