# Coupled Cellular-Contour Evolution for Polyp Segmentation

Polyp segmentation with a neural cellular automaton coupled to an adaptive level-set contour, with tools for cross-dataset evaluation.

## Layout

| Path | Contents |
|---|---|
| `polypseg/` | Model, level-set operators, losses, data loading, training, evaluation |
| `scripts/` | Command-line entry points |
| `configs/` | Dataset paths, protocols and ablation variants |
| `manifests/` | Frame manifest: hashes, splits and duplicates |
| `results/` | Generated result tables |
| `tests/` | Unit tests |

## Setup

```bash
pip install -e . -r requirements-dev.txt
pytest -q
```

## Data

Download the datasets from their providers and arrange them as below, or edit `configs/datasets.json`.

```
data/
  Kvasir-SEG/{images,masks}/
  CVC-ClinicDB/metadata.csv
  CVC-ClinicDB/PNG/{Original,Ground Truth}/
  CVC-ColonDB/{images,masks}/
  ETIS-LaribPolypDB/{images,masks}/
  PolypGen/positive_cropped/seq*/{images,masks}/
```

Then hash, de-duplicate and split the frames:

```bash
python scripts/build_manifest.py
```

This writes `manifests/frames.csv`; the included copy was built from local copies of all five datasets. PolypGen covers the 2,225 positive sequence frames only, is marked `external` and is never used for training. Frames with identical perceptual hashes are marked as duplicates and skipped.

CVC-ClinicDB is split by sequence. The other development datasets have no group identifiers in this layout and are split by image, so frames of one video can fall in different splits.

## Usage

```bash
python scripts/train.py --config configs/default.json
python scripts/evaluate.py --config configs/default.json

python scripts/run_protocol.py --config configs/leave_one_out.json
python scripts/run_protocol.py --config configs/leave_one_out.json --variant no_gate
python scripts/summarize_results.py results/leave_one_out_full_per_seed.csv
```

Protocols are `within_dataset`, `leave_one_out` and `original_resolution`. The default settings are small, for quick runs.


