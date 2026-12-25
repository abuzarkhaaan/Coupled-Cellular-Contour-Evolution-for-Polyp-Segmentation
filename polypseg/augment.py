"""Geometric transforms shared by image and mask, plus image-only jitter."""
import torch


def hflip(x):
    return torch.flip(x, [-1])


def vflip(x):
    return torch.flip(x, [-2])


def rot90(x, turns):
    return torch.rot90(x, turns, [-2, -1])


def jitter(x, amount=0.1):
    scale = 1 + amount * (2 * torch.rand(1).item() - 1)
    return (x * scale).clamp(0, 1)


def augment_pair(image, mask):
    if torch.rand(1).item() < 0.5:
        image, mask = hflip(image), hflip(mask)
    if torch.rand(1).item() < 0.5:
        image, mask = vflip(image), vflip(mask)
    turns = int(torch.randint(0, 4, (1,)))
    return jitter(rot90(image, turns)), rot90(mask, turns)
