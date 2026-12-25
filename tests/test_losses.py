import torch

from polypseg.losses import dice_loss, segmentation_loss, tv_loss


def test_tv_nonnegative():
    assert tv_loss(torch.rand(1, 1, 8, 8)).item() >= 0


def test_dice_loss_range():
    p = torch.rand(1, 1, 8, 8)
    t = (torch.rand(1, 1, 8, 8) > 0.5).float()
    assert 0 <= dice_loss(p, t).item() <= 1
    assert dice_loss(t, t).item() < 1e-4


def test_segmentation_loss_prefers_correct_contour():
    t = torch.zeros(1, 1, 8, 8)
    t[..., 2:6, 2:6] = 1
    phi = 4 * (2 * t - 1)
    right = segmentation_loss(phi, torch.sigmoid(phi), t)
    wrong = segmentation_loss(-phi, torch.sigmoid(-phi), t)
    assert torch.isfinite(right) and right < wrong
