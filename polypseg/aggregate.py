"""Summary statistics over result files."""
import csv
import statistics


def summarize(values):
    v = [float(x) for x in values]
    return {
        "n": len(v),
        "mean": statistics.mean(v),
        "std": statistics.stdev(v) if len(v) > 1 else None,
        "min": min(v),
        "max": max(v),
    }


def group_by(path, keys, value):
    groups = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            groups.setdefault("/".join(row[k] for k in keys), []).append(row[value])
    return {k: summarize(v) for k, v in groups.items()}
