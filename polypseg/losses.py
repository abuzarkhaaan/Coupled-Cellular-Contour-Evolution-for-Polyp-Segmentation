"""Segmentation losses."""
import torch.nn.functional as F


def dice_loss(pred, target, eps=1e-6):
    inter = (pred * target).sum((1, 2, 3))
    total = pred.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (total + eps)).mean()


def tv_loss(phi):
    return ((phi[..., 1:, :] - phi[..., :-1, :]).abs().mean()
            + (phi[..., :, 1:] - phi[..., :, :-1]).abs().mean())


def segmentation_loss(phi, pred, target, tv_weight=0.1):
    """Cross-entropy and Dice, with total variation smoothing the contour."""
    bce = F.binary_cross_entropy_with_logits(phi, target)
    return bce + dice_loss(pred, target) + tv_weight * tv_loss(phi)
