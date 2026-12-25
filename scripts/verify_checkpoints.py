"""Check saved checkpoints against the hashes in their index."""
import sys
from pathlib import Path

from polypseg.utils import load_json, sha256_file


def main(folder="checkpoints"):
    problems = 0
    for name, meta in load_json(Path(folder) / "index.json").items():
        path = Path(folder) / name
        if not path.exists():
            print(f"{name}: missing")
        elif sha256_file(path) != meta["sha256"]:
            print(f"{name}: hash mismatch")
        else:
            continue
        problems += 1
    print("ok" if not problems else f"{problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
