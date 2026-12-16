# Data provenance

This repository ships two pinned artefacts. Both are byte-identical to their
upstream sources; changing either one requires re-running
`scripts/fetch_matbench.py --update`, which rewrites the SHA-256 pins.

## 1. `matbench_steels.json.gz` — the dataset

| Field | Value |
|---|---|
| Task | `matbench_steels` (MatBench v0.1) |
| Upstream URL | https://ml.materialsproject.org/projects/matbench_steels.json.gz |
| Size | 312 samples |
| Input | chemical formula string (atomic proportions, e.g. `Fe0.62C0.001Mn0.001…`) |
| Target | yield strength, **MPa** (experimental) |
| Official baseline | MAD = **229.374 MPa** (`matbench_v0.1_dataset_metadata.json`) |
| Licence | MatBench data are distributed for open benchmarking; cite the paper below |

Retrieved: 2026-12-01. Pinned in `data/matbench_steels.sha256`.

## 2. `matbench_steels_folds.json` — the official split

| Field | Value |
|---|---|
| Upstream URL | https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_validation.json |
| Key | `splits.matbench_steels` |
| Folds | 5 (test sizes 63, 63, 62, 62, 62) |
| Sample ids | `mb-steels-001` … `mb-steels-312` |

MatBench assigns ids by row position (`matbench/data_ops.py`:
`f"mb-steels-{i + 1:03d}" for i in df.index`), so `mb-steels-NNN` maps to row
`NNN-1` of the bundled JSON. The loader asserts that the five folds partition
all 312 ids with no train/test overlap.

Pinned in `data/matbench_steels_folds.sha256`.

## Citations

1. Dunn, A., Wang, Q., Ganose, A., Dopp, D., Jain, A.
   *Benchmarking materials property prediction methods: the Matbench test set
   and Automatminer reference algorithm.* npj Computational Materials **6**, 138
   (2020). https://doi.org/10.1038/s41524-020-00406-3
2. MatBench v0.1 leaderboard, `matbench_steels` task:
   https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/
   — best reported MAE **87.7627 MPa** (MODNet v0.1.12), used here only as an
   external upper reference, never as a locally reproduced number.

## What is *not* stored here

No scraped web tables, no hand-transcribed values, no augmented or imputed
rows. Every number in `results/` is computed by `src/benchmark.py` from the two
files above.
