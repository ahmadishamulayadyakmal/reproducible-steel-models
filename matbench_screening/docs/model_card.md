# Model card — composition → yield-strength Ridge screener

**Version:** 0.1.0 · **Date:** 2026-12-01

## Intended use

Rank candidate steel-like compositions by predicted yield strength (MPa)
before committing to a lab heat. The model is a linear rule-of-mixtures
baseline for screening triage only. It is **not** a substitute for
experimental validation, phase validation, or process qualification.

## Data

- Source, licence and checksum: `data/synthetic_steels.csv` — SYNTHETIC
  surrogate, no licence restrictions, SHA-256 in
  `data/synthetic_steels.sha256`. Not MatBench data, not plant data.
- Number of samples and splits: 300 rows, fixed 5-fold assignment (60 test
  rows per fold), balanced by seeded permutation.
- Official benchmark split used (if any): none for these numbers. `--source
  official` loads the official MatBench v0.1 `matbench_steels` folds when the
  optional packages and network are available; that route was unreachable in
  this checkout.
- Leakage checks: train/test indices disjoint and covering all rows
  (`tests/test_data.py`); per-fold predictions checked against fold membership
  (`tests/test_benchmark.py`); fixed `alpha=1.0`, no test-fold tuning.

## Features and target

- Features (units included): atomic fractions for 118 elements (dimensionless
  at. fraction; absent elements = 0). No wt%↔at% conversion.
- Target (units included): yield strength in MPa.
- Feature selection / domain justification: a complete elemental composition
  vector is the minimal auditable representation for a mixture baseline; it
  avoids opaque featurisation and keeps every input traceable.

## Reproducibility

- Seed, library versions, commands: seed 42; Python 3.13, numpy 2.5.5,
  pandas 3.1.1, scikit-learn 1.9.1. `python -m src.benchmark --source
  synthetic --out results`; `python -m pytest -q`. Generator: `python -m
  src.generate_synthetic`.
- Artefacts recorded: `results/metrics.json`, `results/per_fold.csv`,
  `results/predictions.csv`, `results/shortlist.csv`, dataset SHA-256.

## Metrics

| Metric | Value | Baseline | Interval / uncertainty |
|---|---|---|---|
| MAE (MPa) | 26.9 | 32.9 (mean) | ±1.6 MPa (sd over 5 folds) |
| RMSE (MPa) | 33.3 | 40.2 (mean) | ±2.2 MPa (sd over 5 folds) |

All values computed locally on the synthetic surrogate. External MatBench
leaderboard values in `README.md` are literature context only.

## Limitations

- Out-of-distribution behaviour: not assessed; the surrogate covers a narrow
  compositional range by construction.
- Known failure modes: malformed composition strings are rejected; elements
  outside the 118-symbol vocabulary raise `ValueError`; official-data route
  fails clearly without `matbench`/`matminer` or network access.
- What the model must **not** be used for: certifying a heat, claiming
  experimental accuracy, or comparing directly with MatBench leaderboard
  scores. Shortlist intervals are heuristic, not calibrated.
