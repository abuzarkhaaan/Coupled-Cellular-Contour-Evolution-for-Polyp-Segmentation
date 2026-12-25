"""Per-image evaluation."""
import torch
import torch.nn.functional as F

from polypseg.data import PolypDataset
from polypseg.metrics import dice, iou
from polypseg.model import build_model
from polypseg.utils import default_device


def evaluate_model(model, dataset, device):
    """Score each image, resizing predictions to the mask's resolution."""
    model.eval()
    rows = []
    with torch.no_grad():
        for image, mask, image_id in (dataset[i] for i in range(len(dataset))):
            pred, _ = model(image[None].to(device))
            pred = pred.cpu()
            if pred.shape[-2:] != mask.shape[-2:]:
                pred = F.interpolate(pred, mask.shape[-2:], mode="bilinear", align_corners=False)
            rows.append({
                "image_id": image_id,
                "dice": round(dice(pred[0], mask).item(), 4),
                "iou": round(iou(pred[0], mask).item(), 4),
            })
    return rows


def evaluate(cfg, datasets=None, split="test"):
    """Load the configured checkpoint and score one split."""
    device = default_device()
    dataset = PolypDataset(cfg["manifest"], cfg["data_root"], split, datasets, cfg["size"],
                           native_mask=cfg["native_resolution"])
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(cfg["checkpoint"], map_location=device, weights_only=True))
    return evaluate_model(model, dataset, device)
