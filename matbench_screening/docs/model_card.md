# Model card — composition → yield-strength screener

**Version:** 0.2.0 · **Date:** 2026-12-01

## Intended use

Rank candidate steel-like compositions by predicted yield strength (MPa)
before committing to a lab heat. Two estimators are shipped: a linear Ridge
rule-of-mixtures baseline and a shallow gradient-boosting model. Both are
screening triage tools only. They are **not** a substitute for experimental
validation, phase validation, or process qualification.

## Data

- Source: real MatBench v0.1 `matbench_steels` — 312 experimental steels,
  chemical formula → measured yield strength in MPa. The file is byte-identical
  to upstream and SHA-256 pinned; see `data/PROVENANCE.md` and
  `data/matbench_steels.sha256`.
- Split: the **official** MatBench v0.1 five-fold split (`mb-steels-001..312`),
  pinned in `data/matbench_steels_folds.json`. Test sizes 62/62/62/63/63.
- Leakage checks: folds partition all 312 ids with no train/test overlap
  (`tests/test_matbench_data.py`); per-fold predictions are matched against fold
  membership (`tests/test_benchmark.py`); the GBM configuration is selected by
  *inner* 4-fold CV inside each training fold, never on the held-out fold.
- `data/synthetic_steels.csv` is a synthetic fixture used only by unit tests and
  is never reported as a result.

## Features and target

- Features (units included): atomic fractions for 118 elements (dimensionless
  at. fraction; absent elements = 0). No wt%↔at% conversion.
- Target (units included): yield strength in MPa.
- Feature selection / domain justification: a complete elemental composition
  vector is the minimal auditable representation for a mixture model; it avoids
  opaque featurisation and keeps every input traceable.

## Reproducibility

- Commands: `python scripts/fetch_matbench.py --check`,
  `python -m src.benchmark --source official --out results`,
  `python -m pytest -q`. Library versions are recorded in `results/metrics.json`
  (Python 3.13, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1).
- Artefacts recorded: `results/metrics.json` (including the GBM config chosen
  per fold), `results/per_fold.csv`, `results/predictions.csv`,
  `results/shortlist.csv`, plus the dataset and split SHA-256 pins.

## Metrics

Official 5-fold CV, all errors in MPa.

| Metric | Mean baseline | Ridge | Gradient boosting |
|---|---|---|---|
| MAE | 229.7 ± 10.8 | 205.4 ± 13.3 | **91.8 ± 12.2** |
| RMSE | 301.2 ± 24.0 | 274.3 ± 19.4 | **134.6 ± 27.2** |

MatBench's published baseline for this task is MAD = 229.374 MPa; its best
leaderboard entry is MAE = 87.7627 MPa (MODNet v0.1.12). Both are external
references — the second is *not* reproduced here.

## Limitations

- 312 samples, high-strength steels only (1006–2510 MPa, mean 1421 MPa). Plain
  C–Mn structural steels are not represented.
- Composition only: processing, heat treatment, grain size and defects are
  absent from the data yet dominate real yield strength.
- The GBM grid is author-chosen; the inner-CV score is conditional on that grid.
- Out-of-distribution behaviour is not assessed.
- Known failure modes: malformed composition strings are rejected; elements
  outside the 118-symbol vocabulary raise `ValueError`.
- What the model must **not** be used for: certifying a heat, claiming
  experimental accuracy, or as a MatBench leaderboard submission. Shortlist
  intervals are heuristic (~±268 MPa at 95%), not calibrated.
