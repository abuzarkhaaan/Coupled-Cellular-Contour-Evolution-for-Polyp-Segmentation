"""Average a per-seed result file over seeds."""
import argparse

from polypseg.aggregate import group_by


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("per_seed", help="CSV written by run_protocol.py")
    p.add_argument("--metric", default="dice")
    a = p.parse_args()
    for fold, s in group_by(a.per_seed, ["fold"], a.metric).items():
        std = "n/a" if s["std"] is None else f"{s['std']:.4f}"
        print(f"{fold}: mean={s['mean']:.4f} std={std} n={s['n']}")


if __name__ == "__main__":
    main()
