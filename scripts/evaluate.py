"""Score a trained checkpoint on the test split."""
import argparse

from polypseg.evaluation import evaluate
from polypseg.export import write_csv
from polypseg.metrics import mean_metric
from polypseg.utils import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--out", default="results/per_image.csv")
    a = p.parse_args()
    rows = evaluate(load_config(a.config))
    write_csv(rows, a.out)
    dice, iou = mean_metric(rows, "dice"), mean_metric(rows, "iou")
    print(f"dice {dice:.4f}, iou {iou:.4f}, n={len(rows)}")


if __name__ == "__main__":
    main()
