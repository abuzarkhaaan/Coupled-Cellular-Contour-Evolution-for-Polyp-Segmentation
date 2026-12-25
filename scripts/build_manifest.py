"""Hash, de-duplicate and split the datasets into a frame manifest."""
import argparse
from collections import Counter
from pathlib import Path

from polypseg.dedupe import dedupe
from polypseg.manifest import (
    assign_splits, build_rows, build_sequence_rows, read_groups, write_manifest,
)
from polypseg.utils import load_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data")
    p.add_argument("--datasets", default="configs/datasets.json")
    p.add_argument("--out", default="manifests/frames.csv")
    p.add_argument("--max-dist", type=int, default=0, help="pHash distance treated as duplicate")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rows = []
    for name, spec in load_json(a.datasets).items():
        if "sequences" in spec:
            found = build_sequence_rows(name, a.data_root, spec["sequences"], spec["images"],
                                        spec["masks"])
            rows += [dict(r, split=spec["split"]) for r in found]
            continue
        groups = None
        if "groups" in spec:
            g = spec["groups"]
            groups = read_groups(Path(a.data_root) / g["file"], g["image_column"],
                                 g["group_column"])
        found = build_rows(name, a.data_root, spec["images"], spec["masks"], groups)
        rows += assign_splits(found, a.seed)
    rows = dedupe(rows, a.max_dist)
    write_manifest(rows, a.out)
    counts = Counter((r["dataset"], r["split"]) for r in rows if r["duplicate_decision"] == "keep")
    for (name, split), n in sorted(counts.items()):
        print(f"{name:20s} {split:10s} {n}")
    dropped = sum(r["duplicate_decision"] == "duplicate" for r in rows)
    print(f"wrote {len(rows)} frames ({dropped} duplicates) to {a.out}")


if __name__ == "__main__":
    main()
