"""Polyp image and mask loading driven by a frame manifest."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from polypseg.augment import augment_pair
from polypseg.manifest import read_manifest


def load_image(path, size=None):
    image = Image.open(path).convert("RGB")
    if size:
        image = image.resize((size, size), Image.BILINEAR)
    array = np.array(image, dtype=np.float32) / 255
    return torch.from_numpy(array).permute(2, 0, 1)


def load_mask(path, size=None):
    mask = Image.open(path).convert("L")
    if size:
        mask = mask.resize((size, size), Image.NEAREST)
    return torch.from_numpy((np.array(mask) > 127).astype(np.float32))[None]


class PolypDataset(Dataset):
    """Yields (image, mask, image_id) for the retained frames of one split."""

    def __init__(self, manifest, data_root, split, datasets=None, size=256,
                 augment=False, native_mask=False):
        self.rows = [
            r for r in read_manifest(manifest, split)
            if r["duplicate_decision"] == "keep"
            and (datasets is None or r["dataset"] in datasets)
        ]
        if not self.rows:
            raise ValueError(f"no '{split}' frames for {datasets or 'any dataset'} in {manifest}")
        self.root = Path(data_root)
        self.size = size
        self.augment = augment
        self.native_mask = native_mask

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = load_image(self.root / row["image_path"], self.size)
        mask = load_mask(self.root / row["mask_path"], None if self.native_mask else self.size)
        if self.augment:
            image, mask = augment_pair(image, mask)
        return image, mask, row["image_id"]
