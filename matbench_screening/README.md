# Composition screening before lab trials (C04)

> This folder was the repository `alloy-screening-benchmark`; it now lives in `reproducible-steel-models/matbench_screening/` with its history. Its best model (HistGradientBoosting, MAE 91.84 MPa) and the root part's best model (hybrid ExtraTrees, MAE 77.47 MPa) are different models. Both are listed in one table in the [root README](../README.md).

## Industrial problem

Every trial heat costs time and material. A plant needs to rank candidate
compositions by predicted property before melting, and to know how much to
trust the ranking.

**Why it happens.** Small heterogeneous materials datasets make it easy to
overfit with a random split; without an official benchmark, scores are not
comparable. This repo therefore runs a fixed-fold harness with a deliberately
plain baseline, so any improvement is measured on held-out compositions.

**What is actually in this checkout.** The real MatBench v0.1
`matbench_steels` task: **312 experimental steels**, chemical formula -> measured
yield strength in **MPa**, scored on the **official five-fold split**. The
dataset and the split are both bundled and SHA-256 pinned, so the numbers below
are reproducible offline from a clean checkout — no `matbench` install, no
network at run time.

## Data (no plant data)

| Artefact | Content | Pin |
|---|---|---|
| `data/matbench_steels.json.gz` | 312 steels, formula -> yield strength (MPa), byte-identical to upstream | `data/matbench_steels.sha256` |
| `data/matbench_steels_folds.json` | official MatBench v0.1 5-fold split, `mb-steels-001..312` | `data/matbench_steels_folds.sha256` |
| `data/synthetic_steels.csv` | SYNTHETIC fixture used only by tests | `data/synthetic_steels.sha256` |

- Upstream: <https://ml.materialsproject.org/projects/matbench_steels.json.gz>
  and the MatBench `matbench_v0.1_validation.json` split file. Retrieval date,
  URLs, citations and licence notes: `data/PROVENANCE.md`.
- Re-pin or re-verify: `python scripts/fetch_matbench.py --update|--check`.
  `--check` runs offline and is part of CI.
- Atomic proportions only; wt% is never silently converted to at%.
- No proprietary alloy database, no plant data, no API keys, no binaries over
  50 MB.

> Plant numbers quoted from papers are external literature, not independently
> reproduced results. Nothing in this repository is a trial-heat claim.

## Tool chain

Python 3.9+, `numpy`, `pandas`, `scikit-learn` (`Ridge`,
`HistGradientBoostingRegressor`), `pytest`, and a local 118-column
atomic-fraction featurizer. No `pymatgen`, `matminer`, XGBoost, MLflow or SHAP
dependency is required.

## Reproduce (clean checkout)

```bash
python -m venv .venv
# Windows: .venv\Scripts\python -m pip install -r requirements.txt
# Linux/macOS: .venv/bin/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/fetch_matbench.py --check
.venv/Scripts/python -m src.benchmark --source official --out results
.venv/Scripts/python -m pytest -q
```

Runtime on a laptop CPU: ~65 s for the full benchmark (the inner-CV model
selection dominates), ~5 s for the test suite. The CLI writes `metrics.json`,
`per_fold.csv`, `predictions.csv` and `shortlist.csv` into `--out`. All paths
resolve relative to the repository root.

## Method

1. Parse each composition string into atomic fractions (one column per
   element, 118 columns; absent elements are zero).
2. Use the **official MatBench folds** — no random split is used for any
   reported number.
3. For each fold, fit three predictors on the training portion only:
   - **Mean baseline:** predict the training-set mean yield strength (MPa).
     MatBench scores every task against this (its MAD for `matbench_steels` is
     **229.374 MPa**).
   - **Ridge:** `Ridge(alpha=1.0)`, fixed in advance.
   - **Gradient boosting:** `HistGradientBoostingRegressor`, 400 iterations,
     `random_state=0`. Its configuration is chosen by **inner 4-fold CV on the
     training fold only** (`src/benchmark.py:_select_gbm`), so the outer score
     is not inflated by selection on the held-out data. The config chosen for
     each fold is recorded in `metrics.json`.
4. Score held-out predictions with MAE and RMSE in MPa; report mean ± standard
   deviation across the five folds.

## Results (computed locally in this checkout)

Environment: Python 3.13, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1,
312 steels, official 5 folds (62/62/62/63/63 test rows).

| Metric (MPa) | Mean baseline | Ridge | Gradient boosting |
|---|---:|---:|---:|
| MAE (mean ± sd over folds) | 229.7 ± 10.8 | 205.4 ± 13.3 | **91.8 ± 12.2** |
| RMSE (mean ± sd over folds) | 301.2 ± 24.0 | 274.3 ± 19.4 | **134.6 ± 27.2** |
| MAE change vs baseline | — | −24.4 MPa (−10.6%) | **−137.9 MPa (−60.0%)** |

Gradient boosting beats the mean baseline in **all five folds**. The linear
model barely moves (10.6%): yield strength in this set is strongly
non-additive in composition, which is the useful negative result here.

Machine-readable values: `results/metrics.json`, `results/per_fold.csv`,
`results/predictions.csv`. Ranked candidate shortlist with heuristic 95% bands:
`results/shortlist.csv`.

**External reference, not reproduced here:** the MatBench v0.1 per-task
leaderboard lists a best MAE of **87.7627 MPa** (MODNet v0.1.12) for
`matbench_steels`, see the
[per-task leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)
and [DOI 10.1038/s41524-020-00406-3](https://doi.org/10.1038/s41524-020-00406-3).
Our composition-only GBM at 91.8 MPa is within ~5% of that number, but it is
**not** a leaderboard submission: different featurisation, no structure input,
no submission validation.

## Validation & claims

- Same data, same split, same metric definition as MatBench v0.1. The loader
  asserts that the five folds partition all 312 ids with no train/test overlap.
- `pytest -q` (29 tests) covers parser correctness, metric units, fold
  disjointness/no-leakage, checksum guarding (a tampered dataset must raise),
  and a cross-check that the fold-wise mean baseline lands on MatBench's
  published MAD (229.374 MPa) within 3 MPa.
- CI verifies the pinned artefacts, runs the real benchmark and asserts
  `GBM < Ridge < baseline`, then runs pytest.
- Every number in `results/` is computed by `src/benchmark.py` from the two
  pinned files. No value is hand-entered.

## Limitations

- **312 samples, high-strength steels only.** The set is skewed to very strong
  alloys (1006–2510 MPa, mean 1421 MPa); MAE on a plain C–Mn structural steel
  is not represented here.
- Composition only. Processing route, heat treatment, grain size and defect
  population are not in the data and dominate real yield strength.
- The GBM hyperparameter *grid* was written by the author, and the inner-CV
  selection is only as good as that grid; a different grid would give a
  different (possibly better) score.
- The shortlist interval is `±1.96 ×` out-of-fold residual standard deviation
  (heuristic, ~±268 MPa here, not calibrated). It must not be read as a
  certified confidence interval for a real heat.
- Feature importance / ranking here is association, not causation.
- **Failure case:** compositions containing an element outside the 118-symbol
  vocabulary, or malformed strings such as `Fe-0.5Cr1.5`, raise `ValueError`
  rather than being silently scored as zero.
- wt% inputs are not converted to at%; users must supply atomic proportions.

## Journal references

- **R08** ([DOI](https://doi.org/10.1038/s41524-020-00406-3)) — official splits, Automatminer comparator, leaderboard framing.
- **R02** ([DOI](https://doi.org/10.1063/1.4812323)) — Materials Project data provenance and mandatory citation.
- **R04** ([DOI](https://doi.org/10.1038/s41524-017-0056-5)) — descriptor and UQ methodology.
- **R05** ([DOI](https://doi.org/10.1038/s41586-018-0337-2)) — ML pipeline: data -> representation -> model.
- **R06** — `pymatgen` library.
- **R07** ([DOI](https://doi.org/10.1016/j.commatsci.2018.05.018)) — `matminer` featurization.
- **D04** ([source](https://matbench.materialsproject.org/)) — MatBench download and version pinning.
- **D08** ([source](https://materialsproject.org/)) — Materials Project licence and citation.

## Repository layout

- `README.md` — case summary, data policy, method, results and limitations.
- `CONTRIBUTING.md` — how to propose changes.
- `requirements.txt`, `pyproject.toml` — clean-checkout dependencies and pytest config.
- `src/composition.py`, `src/features.py` — parser and atomic-fraction representation.
- `src/data.py`, `src/generate_synthetic.py` — loaders, checksum guards, synthetic test fixture generator.
- `src/metrics.py`, `src/benchmark.py` — unit-explicit metrics and fixed-fold harness/CLI.
- `tests/` — parser, metric, data-integrity and benchmark tests.
- `scripts/fetch_matbench.py` — re-download and re-pin the upstream artefacts.
- `data/` — pinned MatBench dataset + official folds, synthetic test fixture, candidate list, provenance notes.
- `results/` — locally computed metrics, per-fold predictions and shortlist.
- `docs/index.md`, `docs/model_card.md`, `docs/vv_template.md` — reporting templates and filled reports.
- `.github/workflows/ci.yml` — verifies the data pins, runs the real benchmark, then pytest.

Only open data and published literature are used. No plant or proprietary data
are included. All artefacts are written in English.
