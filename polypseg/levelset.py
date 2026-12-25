"""Finite-difference level-set operators."""
import torch
import torch.nn.functional as F


def gradient(phi):
    gx = F.pad(phi[..., :, 1:] - phi[..., :, :-1], (0, 1))
    gy = F.pad(phi[..., 1:, :] - phi[..., :-1, :], (0, 0, 0, 1))
    return gx, gy


def grad_mag(phi, eps=1e-6):
    gx, gy = gradient(phi)
    return torch.sqrt(gx ** 2 + gy ** 2 + eps)


def curvature(phi, eps=1e-6):
    gx, gy = gradient(phi)
    norm = torch.sqrt(gx ** 2 + gy ** 2 + eps)
    dxx, _ = gradient(gx / norm)
    _, dyy = gradient(gy / norm)
    return dxx + dyy


def edge_map(image):
    return grad_mag(image.mean(1, keepdim=True))


def speed(edge, alpha=1.0):
    return torch.exp(-alpha * edge)


def evolve(phi, edge, steps=20, dt=0.05, mu=0.2, alpha=1.0):
    g = speed(edge, alpha)
    for _ in range(steps):
        phi = phi + dt * g * grad_mag(phi) * (mu * curvature(phi) + 1.0)
    return phi


def zero_crossing_mask(phi):
    return (phi > 0).float()


def adaptive_steps(edge, lo=5, hi=40):
    return int(lo + (hi - lo) * min(1.0, edge.mean().item() * 4))
