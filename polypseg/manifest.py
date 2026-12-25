"""Build and read frame manifests from dataset folders."""
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dctn

from polypseg.utils import sha256_file

FIELDS = ["image_id", "dataset", "image_path", "mask_path", "sha256", "phash",
          "group_id", "split", "duplicate_decision", "matched_duplicate"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def perceptual_hash(path):
    """64-bit DCT hash of the greyscale image, as 16 hex digits."""
    grey = Image.open(path).convert("L").resize((32, 32), Image.LANCZOS)
    low = dctn(np.asarray(grey, dtype=np.float64))[:8, :8]
    bits = (low > np.median(low)).flatten()
    return format(int("".join("1" if b else "0" for b in bits), 2), "016x")


def read_groups(path, image_column, group_column):
    """Map image file stem to its sequence or video identifier."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {Path(r[image_column]).stem: r[group_column] for r in csv.DictReader(f)}


def build_rows(name, root, images, masks, groups=None):
    """List every image/mask pair of a dataset with its measured hashes."""
    root = Path(root)
    mask_by_stem = {p.stem: p for p in (root / masks).iterdir()
                    if p.suffix.lower() in IMAGE_SUFFIXES}
    rows = []
    for path in sorted((root / images).iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem not in mask_by_stem:
            raise FileNotFoundError(f"no mask for {path}")
        if groups is not None and path.stem not in groups:
            raise KeyError(f"no group for {path}")
        rows.append({
            "image_id": f"{name}/{path.stem}",
            "dataset": name,
            "image_path": path.relative_to(root).as_posix(),
            "mask_path": mask_by_stem[path.stem].relative_to(root).as_posix(),
            "group_id": groups[path.stem] if groups else "",
        })
    paths = [root / r["image_path"] for r in rows]
    with ThreadPoolExecutor(4) as pool:
        hashes = zip(pool.map(sha256_file, paths), pool.map(perceptual_hash, paths))
        return [dict(r, sha256=s, phash=p) for r, (s, p) in zip(rows, hashes)]


def build_sequence_rows(name, root, sequences, images, masks):
    """List a dataset stored as one folder of images and masks per sequence."""
    rows = []
    for folder in sorted(p for p in (Path(root) / sequences).iterdir() if p.is_dir()):
        prefix = folder.relative_to(root).as_posix()
        found = build_rows(f"{name}/{folder.name}", root, f"{prefix}/{images}", f"{prefix}/{masks}")
        rows += [dict(r, dataset=name, group_id=folder.name) for r in found]
    return rows


def assign_splits(rows, seed=0, train=0.7, validation=0.1):
    """Split one dataset by group, or by image when it has no groups."""
    units = {}
    for row in rows:
        units.setdefault(row["group_id"] or row["image_id"], []).append(row)
    keys = sorted(units)
    random.Random(seed).shuffle(keys)
    out, seen = [], 0
    for key in keys:
        position = seen / len(rows)
        split = ("train" if position < train
                 else "validation" if position < train + validation else "test")
        out += [dict(r, split=split) for r in units[key]]
        seen += len(units[key])
    return sorted(out, key=lambda r: r["image_id"])


def write_manifest(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path, split=None):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if split is None or r["split"] == split]
