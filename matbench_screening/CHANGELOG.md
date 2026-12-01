# Changelog

## [Unreleased]

- Added a runnable fixed-fold composition-screening harness (mean baseline vs
  Ridge) with unit-explicit MAE/RMSE reporting in MPa.
- Added a deterministic, checksum-verified SYNTHETIC surrogate dataset and an
  optional `--source official` MatBench v0.1 fold loader.
- Added parser, metric, data-integrity and benchmark tests; CI now installs
  requirements, runs a benchmark smoke check and executes pytest.
- Added locally computed results, ranked shortlist, filled model card and V&V
  report. No leaderboard reproduction is claimed.
