"""Learning-rate schedules as functions of the optimiser step."""
import math


def cosine(step, total, base, min_lr=1e-6):
    progress = min(step, total) / total
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * progress))


def step_decay(step, base, every=10, gamma=0.5):
    return base * gamma ** (step // every)


def warmup(step, base, warm=100):
    return base * min(1.0, (step + 1) / warm)


def build_schedule(name, base, total):
    if name == "cosine":
        return lambda s: cosine(s, total, base)
    if name == "step":
        return lambda s: step_decay(s, base, every=max(1, total // 3))
    if name == "warmup":
        return lambda s: warmup(s, base, warm=max(1, total // 10))
    if name == "constant":
        return lambda s: base
    raise ValueError(f"unknown schedule: {name}")
