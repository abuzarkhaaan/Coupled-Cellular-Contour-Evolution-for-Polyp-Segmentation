"""Train and test every fold and seed of an evaluation protocol."""
import argparse
from pathlib import Path

from polypseg.evaluation import evaluate
from polypseg.export import write_csv
from polypseg.metrics import mean_metric
from polypseg.protocols import folds
from polypseg.training import train
from polypseg.utils import load_config, load_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--datasets", default="configs/datasets.json")
    p.add_argument("--variant", default="full", help="variant name in configs/ablation.json")
    p.add_argument("--out-dir", default="results")
    a = p.parse_args()
    cfg = {**load_config(a.config), **load_json("configs/ablation.json")[a.variant]}
    run_name = f"{Path(a.config).stem}_{a.variant}"
    datasets = [n for n, s in load_json(a.datasets).items() if s.get("split") != "external"]
    summary = []
    for fold, train_sets, test_sets in folds(cfg["mode"], datasets):
        for seed in cfg["seeds"]:
            name = f"{run_name}_{fold}_seed{seed}"
            run_cfg = dict(cfg, seed=seed, checkpoint=f"checkpoints/{name}.pt")
            train(run_cfg, train_sets)
            rows = evaluate(run_cfg, test_sets)
            write_csv(rows, f"{a.out_dir}/{name}.csv")
            summary.append({"fold": fold, "seed": seed, "dice": round(mean_metric(rows, "dice"), 4),
                            "iou": round(mean_metric(rows, "iou"), 4), "images": len(rows)})
            write_csv(summary, f"{a.out_dir}/{run_name}_per_seed.csv")
            print(f"{name}: dice {summary[-1]['dice']}")


if __name__ == "__main__":
    main()
