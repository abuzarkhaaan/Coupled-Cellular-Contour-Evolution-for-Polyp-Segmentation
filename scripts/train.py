"""Train one model from a config file."""
import argparse

from polypseg.training import train
from polypseg.utils import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.json")
    a = p.parse_args()
    best = train(load_config(a.config))
    print(f"best validation dice {best:.4f}")


if __name__ == "__main__":
    main()
