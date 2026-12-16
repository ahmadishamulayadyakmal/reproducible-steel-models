# Changelog

## [0.2.0] — 2026-12-01

- **Switched the headline benchmark to real data**: the bundled
  `matbench_steels` task (312 experimental steels, yield strength in MPa) now
  ships with the official MatBench v0.1 five-fold split, both SHA-256 pinned.
  No `matbench`/`matminer` install and no network access are needed at run time.
- Added `scripts/fetch_matbench.py` (`--check` offline / `--update` re-pin) and
  `data/PROVENANCE.md`; CI verifies the pins before scoring.
- Added a `HistGradientBoostingRegressor` comparator whose configuration is
  chosen by inner 4-fold CV on each training fold (no selection on test data).
- Replaced the synthetic headline numbers with locally computed official-fold
  results: baseline MAE 229.7 MPa, Ridge 205.4 MPa, GBM 91.8 MPa (60.0% lower
  than baseline). MatBench publishes MAD 229.374 MPa and best MAE 87.7627 MPa;
  the latter is external reference only.
- Added `tests/test_matbench_data.py`: shape, fold partition, normalised
  compositions, checksum tampering, and a cross-check that the mean baseline
  reproduces MatBench's published MAD.

## [Unreleased]

- Added a runnable fixed-fold composition-screening harness (mean baseline vs
  Ridge) with unit-explicit MAE/RMSE reporting in MPa.
- Added a deterministic, checksum-verified SYNTHETIC surrogate dataset and an
  optional `--source official` MatBench v0.1 fold loader.
- Added parser, metric, data-integrity and benchmark tests; CI now installs
  requirements, runs a benchmark smoke check and executes pytest.
- Added locally computed results, ranked shortlist, filled model card and V&V
  report. No leaderboard reproduction is claimed.
