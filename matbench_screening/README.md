# Composition screening before lab trials (C04)

## Industrial problem

Every trial heat costs time and material. A plant needs to rank candidate
compositions by predicted property before melting, and to know how much to
trust the ranking.

**Why it happens.** Small heterogeneous materials datasets make it easy to
overfit with a random split; without an official benchmark, scores are not
comparable. This repo therefore implements a fixed-fold harness with a
deliberately plain baseline, so any improvement is measured on held-out
compositions rather than on a fit to the whole dataset.

**What is actually in this checkout.** The official MatBench v0.1 data host
and the GitHub/PyPI routes needed to fetch it were unreachable from the
development sandbox. The headline numbers below are therefore computed on a
**deterministic synthetic surrogate** (`data/synthetic_steels.csv`, seed 42,
300 rows, target in MPa) that exists to make the harness runnable offline.
They are **benchmark-harness results, not materials-science results**. The
code path for the real official folds is implemented and documented; see
`--source official` below.

## Data (no plant data)

- **Bundled default:** `data/synthetic_steels.csv` — SYNTHETIC, clearly
  labelled, checksum-verified, composition → yield strength in **MPa**.
  Atomic proportions only; wt% is never silently converted to at%. Full
  generator recipe: `data/README.md`.
- **Optional official route:** MatBench v0.1 `matbench_steels` (312
  experimentally measured steel yield strengths, target in MPa, official
  fixed 5 folds) via `matbench`/`matminer`. External dataset reference:
  [MatBench](https://matbench.materialsproject.org/) and
  [DOI 10.1038/s41524-020-00406-3](https://doi.org/10.1038/s41524-020-00406-3).
- Materials Project (R02/D08, CC BY 4.0, academic use only) is cited as data
  provenance only; no Materials Project data is bundled here.
- No proprietary alloy database, no plant data, no API keys, no binaries over
  50 MB. Every bundled file is plain text.

> Plant numbers quoted from papers are external literature, not independently
> reproduced results. Nothing in this repository is a trial-heat claim.

## Tool chain

Actually used here: Python 3.9+, `numpy`, `pandas`, `scikit-learn` (Ridge),
`pytest`, and a local 118-column atomic-fraction featurizer. No `pymatgen`,
`matminer`, XGBoost, MLflow or SHAP dependency is required for the default
route; those remain reference tools for the full MatBench workflow.

## Reproduce (clean checkout)

```bash
python -m venv .venv
# Windows: .venv\Scripts\python -m pip install -r requirements.txt
# Linux/macOS: .venv/bin/python -m pip install -r requirements.txt
.venv/Scripts/python -m src.benchmark --source synthetic --out results
.venv/Scripts/python -m pytest -q
```

Optional official benchmark (requires `pip install matbench matminer` and
network access):

```bash
.venv/Scripts/python -m src.benchmark --source official --out results-official
```

The CLI prints the summary and writes `metrics.json`, `per_fold.csv`,
`predictions.csv` and `shortlist.csv` into `--out`. All paths resolve relative
to the repository root; there are no absolute personal paths or hidden kernel
state.

## Method

1. Parse each composition string into atomic fractions (one column per
   element, 118 columns; absent elements are zero).
2. Split with **fixed folds** — the synthetic surrogate uses a seeded,
   exactly balanced 5-fold assignment; `--source official` uses the official
   MatBench folds. No random split is used for a headline number.
3. For each fold, fit two models on the training portion only:
   - **Mean baseline:** predict the training-set mean yield strength (MPa).
   - **Ridge:** `sklearn.linear_model.Ridge(alpha=1.0)`, fixed in advance;
     no hyperparameter is tuned on a test fold.
4. Score held-out predictions with MAE and RMSE in MPa, then report the
   mean ± standard deviation across the five folds.

## Results (computed locally in this checkout)

Environment: Python 3.13, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1,
seed 42, 300 synthetic rows, 5 fixed folds, 60 test rows per fold.

| Metric (MPa) | Mean baseline | Ridge | Change |
|---|---:|---:|---:|
| MAE (mean ± sd over folds) | 32.9 ± 3.2 | **26.9 ± 1.6** | −6.1 MPa (−18.4%) |
| RMSE (mean ± sd over folds) | 40.2 ± 2.9 | **33.3 ± 2.2** | −6.9 MPa |

Ridge beats the mean baseline in **all five folds** on both MAE and RMSE.
Machine-readable values: `results/metrics.json`, `results/per_fold.csv`,
`results/predictions.csv`. The ranked candidate shortlist with heuristic 95%
bands is `results/shortlist.csv`.

**External literature, not reproduced here:** the MatBench v0.1
`matbench_steels` per-task leaderboard lists a best MAE near **80 MPa**
(e.g. TPOT-Mat 79.9 ± 13.6 MPa), see the
[per-task leaderboard](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)
and [R08 DOI 10.1038/s41524-020-00406-3](https://doi.org/10.1038/s41524-020-00406-3).
This number is quoted only for context; **no comparison is claimed** between
our synthetic-surrogate score and that experimental-data leaderboard.

## Validation & claims

- Official folds only for official results; the bundled surrogate uses fixed
  seeded folds and is always labelled as such.
- Seed, library versions, fold assignments, per-fold predictions and artefact
  checksums are recorded in `results/metrics.json`, `results/predictions.csv`
  and `data/synthetic_steels.sha256`.
- `pytest -q` covers parser correctness, metric units, data integrity, fold
  disjointness/no-leakage, and the baseline-beating property.
- Only the two headline metrics above are claimed as locally computed. No
  leaderboard score is reproduced by this checkout.

## Limitations

- **The headline dataset is synthetic.** A linear signal plus Gaussian noise
  was built in, so Ridge beating the mean baseline is expected; this validates
  the *harness*, not the metallurgy. Do not cite these MAE/RMSE values as
  steel property-prediction performance.
- **Failure case:** compositions containing an element outside the 118-symbol
  vocabulary, or malformed strings such as `Fe-0.5Cr1.5`, are rejected with a
  `ValueError` rather than silently scored as zero. The official route will
  also fail with a clear `RuntimeError` if `matbench`/`matminer` or network
  access are unavailable.
- The shortlist interval is `±1.96 ×` out-of-fold residual standard deviation
  (heuristic, not calibrated). It must not be read as a certified confidence
  interval for a real heat.
- Feature importance / ranking here is association, not causation. DFT- and
  derived targets are not plant heats; domain shift to real alloys is flagged
  explicitly and no trial-heat claim is made.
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
- `src/data.py`, `src/generate_synthetic.py` — loaders, checksum, synthetic generator.
- `src/metrics.py`, `src/benchmark.py` — unit-explicit metrics and fixed-fold harness/CLI.
- `tests/` — parser, metric, data-integrity and benchmark tests.
- `data/` — bundled synthetic dataset, candidates and their provenance notes.
- `results/` — locally computed metrics, per-fold predictions and shortlist.
- `docs/index.md`, `docs/model_card.md`, `docs/vv_template.md` — reporting templates and filled reports.
- `.github/workflows/ci.yml` — installs dependencies, runs the benchmark smoke check and pytest.

Only open data and published literature are used. No plant or proprietary data
are included. All artefacts are written in English.
