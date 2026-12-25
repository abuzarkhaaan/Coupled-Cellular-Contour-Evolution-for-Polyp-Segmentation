from PIL import Image

from polypseg.dedupe import dedupe, hamming
from polypseg.manifest import (
    FIELDS, assign_splits, build_sequence_rows, read_manifest, write_manifest,
)


def test_hamming():
    assert hamming("ff", "fe") == 1
    assert hamming("0", "0") == 0


def test_dedupe_marks_duplicates():
    rows = [
        {"image_id": "a", "phash": "ff"},
        {"image_id": "b", "phash": "ff"},
        {"image_id": "c", "phash": "00"},
    ]
    out = dedupe(rows, max_dist=0)
    assert [r["duplicate_decision"] for r in out] == ["keep", "duplicate", "keep"]
    assert out[1]["matched_duplicate"] == "a"


def test_splits_keep_groups_together():
    rows = [{"image_id": f"i{i:03d}", "group_id": f"g{i // 5}"} for i in range(100)]
    out = assign_splits(rows)
    by_group = {}
    for r in out:
        by_group.setdefault(r["group_id"], set()).add(r["split"])
    assert len(out) == 100
    assert all(len(s) == 1 for s in by_group.values())
    assert {r["split"] for r in out} == {"train", "validation", "test"}


def test_manifest_roundtrip(tmp_path):
    row = dict.fromkeys(FIELDS, "") | {"image_id": "set/1", "split": "train"}
    write_manifest([row], tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv", "train") == [row]
    assert read_manifest(tmp_path / "m.csv", "test") == []


def test_sequence_rows_have_unique_ids_and_groups(tmp_path):
    for seq in ("seq1", "seq2"):
        for folder in ("images", "masks"):
            (tmp_path / "set" / seq / folder).mkdir(parents=True)
            Image.new("L", (40, 40)).save(tmp_path / "set" / seq / folder / "0.png")
    rows = build_sequence_rows("set", tmp_path, "set", "images", "masks")
    assert [r["image_id"] for r in rows] == ["set/seq1/0", "set/seq2/0"]
    assert [r["group_id"] for r in rows] == ["seq1", "seq2"]
    assert rows[0]["mask_path"] == "set/seq1/masks/0.png"
