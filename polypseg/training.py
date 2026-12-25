"""Model training with checkpoint selection on validation Dice."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from polypseg.data import PolypDataset
from polypseg.evaluation import evaluate_model
from polypseg.losses import segmentation_loss
from polypseg.metrics import mean_metric
from polypseg.model import build_model
from polypseg.schedulers import build_schedule
from polypseg.utils import default_device, load_json, save_json, seed_all, sha256_file


def save_checkpoint(model, path):
    """Save weights and record their hash in the folder's index.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    index_path = path.parent / "index.json"
    index = load_json(index_path) if index_path.exists() else {}
    index[path.name] = {"sha256": sha256_file(path)}
    save_json(index, index_path)


def train(cfg, datasets=None):
    seed_all(cfg["seed"])
    device = default_device()
    data = PolypDataset(cfg["manifest"], cfg["data_root"], "train", datasets,
                        cfg["size"], augment=cfg["augment"])
    validation = PolypDataset(cfg["manifest"], cfg["data_root"], "validation", datasets,
                              cfg["size"])
    loader = DataLoader(data, batch_size=cfg["batch_size"], shuffle=True)
    model = build_model(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    schedule = build_schedule(cfg["schedule"], cfg["lr"], cfg["epochs"] * len(loader))
    step, best = 0, -1.0
    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        for image, mask, _ in loader:
            for group in optimizer.param_groups:
                group["lr"] = schedule(step)
            image, mask = image.to(device), mask.to(device)
            pred, phi = model(image)
            loss = segmentation_loss(phi, pred, mask, cfg["tv_weight"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
            step += 1
        score = mean_metric(evaluate_model(model, validation, device))
        print(f"epoch {epoch + 1}: loss {total / len(loader):.4f}, validation dice {score:.4f}")
        if score > best:
            best = score
            save_checkpoint(model, cfg["checkpoint"])
    return best
