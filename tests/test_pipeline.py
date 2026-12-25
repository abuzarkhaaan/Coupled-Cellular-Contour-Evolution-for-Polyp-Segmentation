import numpy as np
from PIL import Image

from polypseg.evaluation import evaluate
from polypseg.manifest import assign_splits, build_rows, write_manifest
from polypseg.dedupe import dedupe
from polypseg.protocols import folds
from polypseg.training import train
from polypseg.utils import load_json, sha256_file


def test_manifest_train_evaluate(tmp_path):
    rng = np.random.default_rng(0)
    for folder in ("images", "masks"):
        (tmp_path / folder).mkdir()
    for i in range(20):
        mask = np.zeros((40, 48), np.uint8)
        r, c = rng.integers(0, 20, 2)
        mask[r:r + 15, c:c + 15] = 255
        image = rng.integers(0, 80, (40, 48, 3), np.uint8) + (mask // 2)[..., None]
        Image.fromarray(image).save(tmp_path / f"images/{i}.png")
        Image.fromarray(mask).save(tmp_path / f"masks/{i}.png")
    rows = dedupe(assign_splits(build_rows("set", tmp_path, "images", "masks")))
    write_manifest(rows, tmp_path / "frames.csv")
    checkpoint = tmp_path / "ckpt/model.pt"
    cfg = {"manifest": tmp_path / "frames.csv", "data_root": tmp_path, "checkpoint": checkpoint,
           "seed": 0, "channels": 8, "steps": 2, "size": 32, "batch_size": 4, "lr": 1e-3,
           "tv_weight": 0.1, "epochs": 1, "schedule": "cosine", "augment": True,
           "native_resolution": True}
    train(cfg, ["set"])
    scores = evaluate(cfg, ["set"])
    expected = [r for r in rows if r["split"] == "test" and r["duplicate_decision"] == "keep"]
    assert [s["image_id"] for s in scores] == [r["image_id"] for r in expected]
    assert load_json(checkpoint.parent / "index.json")["model.pt"]["sha256"] == \
        sha256_file(checkpoint)


def test_leave_one_out_never_trains_on_the_test_set():
    for _, train_sets, test_sets in folds("leave_one_out", ["a", "b", "c"]):
        assert len(train_sets) == 2 and not set(train_sets) & set(test_sets)
