# V&V report — C04 composition screening benchmark

**Solver / model version:** 0.1.0 · **Date:** 2026-12-01
**Reference:** MatBench v0.1 protocol,
[DOI 10.1038/s41524-020-00406-3](https://doi.org/10.1038/s41524-020-00406-3);
official per-task leaderboard
[matbench_steels](https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_steels/)
(external literature context only).

## 1. Question

Can the fixed-fold harness detect a real improvement of a composition-based
Ridge model over a mean baseline, reported in MPa, without test-fold leakage —
and is the harness runnable from a clean checkout?

## 2. Method

- Analytical solution / benchmark / experimental data: deterministic
  synthetic surrogate with a known linear rule-of-mixtures signal plus
  Gaussian noise (seed 42, 300 rows, target in MPa). Not experimental data.
- Mesh or sample points: 300 compositions; 118-dimensional atomic-fraction
  feature vector; 5 fixed folds of 60 held-out rows each.
- Time step and tolerances: not applicable (no time integration). Ridge
  `alpha=1.0`, fixed before evaluation.
- Compiler, flags, library versions, seed: Python 3.13, numpy 2.5.5,
  pandas 3.1.1, scikit-learn 1.9.1, seed 42.
- Exact command: `python -m src.benchmark --source synthetic --out results`

## 3. Results

| Quantity | Computed | Reference | Error | Tolerance | Pass? |
|---|---|---|---|---|---|
| MAE baseline (MPa) | 32.9 | n/a (synthetic harness) | — | — | recorded |
| MAE Ridge (MPa) | 26.9 | baseline 32.9 | −6.1 MPa | improvement > 0 | Pass |
| RMSE baseline (MPa) | 40.2 | n/a (synthetic harness) | — | — | recorded |
| RMSE Ridge (MPa) | 33.3 | baseline 40.2 | −6.9 MPa | improvement > 0 | Pass |
| Folds where Ridge wins | 5 / 5 | expected 5 / 5 | 0 | all folds | Pass |
| pytest suite | 23 passed | green | 0 | 0 failures | Pass |

## 4. Convergence

- Refinement levels: not applicable (no spatial/temporal discretisation).
  Model-order checks were replaced by fold-count reporting (5 folds, per-fold
  standard deviation in `results/metrics.json`).
- Observed order of accuracy: not applicable.
- GCI (fine grid): not applicable.
- Does the result lie in the asymptotic range?: not applicable.

## 5. Limitations

- Where the comparison is weak: the signal is synthetic and linear, so Ridge
  beating the mean baseline is built in. This validates plumbing, not
  metallurgical accuracy. The official MatBench folds were not reachable in
  this environment, so no reproduction of the published leaderboard is claimed.
- What was **not** tested: calibration of interval estimates, OOD
  extrapolation, wt%-to-at% conversion, real heats, and the official route
  end-to-end.

## 6. Reproduction

Exact command and commit used:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m src.benchmark --source synthetic --out results
.venv/Scripts/python -m pytest -q
```

Commit SHA is recorded in the pull request description. No solver convergence
parameter exists; the seeded generator guarantees byte-identical input data
once `src/generate_synthetic.py` is re-run.
