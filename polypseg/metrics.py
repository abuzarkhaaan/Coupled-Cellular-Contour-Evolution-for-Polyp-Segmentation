"""Segmentation metrics."""


def dice(pred, target, threshold=0.5, eps=1e-6):
    pred = (pred > threshold).float()
    inter = (pred * target).sum()
    return (2 * inter + eps) / (pred.sum() + target.sum() + eps)


def iou(pred, target, threshold=0.5, eps=1e-6):
    pred = (pred > threshold).float()
    inter = (pred * target).sum()
    return (inter + eps) / (pred.sum() + target.sum() - inter + eps)


def mean_metric(rows, key="dice"):
    if not rows:
        raise ValueError("no rows to average")
    return sum(float(r[key]) for r in rows) / len(rows)
