# Reproducible Steel-Property Models (Case 01)

> **What this project does:** Demonstrates how to build, verify, and audit **fully reproducible machine learning models for steel quality control and yield-strength prediction** using open datasets, strict leakage control, pure-Python metallurgical descriptors, SHA-256 data provenance, nested cross-validation, and adaptive cross-conformal prediction intervals.

The repository has two parts: the `metalkit` package at the root (UCI Steel Plates Faults and MatBench steels) and [`matbench_screening/`](matbench_screening/) (a fixed-fold screening benchmark on MatBench steels, imported from the former `alloy-screening-benchmark` repository with its history).

**Protocols and sample sizes.** UCI Steel Plates Faults: n = 1,941 plates, 5 stratified 80/20 splits (seeds 42, 7, 11, 19, 23), so each test set has about 389 plates; "±" is the standard deviation over the 5 seeds. MatBench steels: n = 312 steels, the official 5 folds; "±" is the standard deviation over the 5 folds. Every number is computed on public data only.

---

## Why this case matters

In steel metallurgy and materials informatics, published ML papers frequently report impressive accuracy or $R^2$ values that downstream quality laboratories cannot reproduce. When release or screening decisions depend on an unreproducible model, engineering risk increases.

Common root causes addressed by this repository:
- Unpinned software environments and unseeded stochastic models.
- Missing input data checksums and split fingerprints.
- Subtle data leakage during feature construction, hyperparameter tuning, or uncertainty calibration.
- Conflating quoted literature benchmarks with independently reproduced results.

---

## Headline Results (v0.7.0)

**Verdict:** Adoption gate **PASS** (evaluated strictly on open public benchmarks; **no plant or proprietary data** are used).

| Benchmark | Metric | Headline Model (Mean ± SD) | Nested ExtraTrees | Fixed ExtraTrees | Linear Baseline |
|---|---|---:|---:|---:|---:|
| **UCI Steel Plates Faults** | Accuracy (7-class mutually exclusive) | **0.8185 ± 0.0066** | 0.7486 ± 0.0072 | 0.6936 ± 0.0114 | 0.5013 (Logistic) |
| **UCI Steel Plates Faults** | Macro F1 (7-class mutually exclusive) | **0.8319 ± 0.0119** | 0.8114 ± 0.0164 | 0.7755 ± 0.0219 | 0.6207 (Logistic) |
| **MatBench `matbench_steels`** | Yield strength — MAE (MPa) | **77.4728 ± 7.4580** | 77.6894 ± 7.2132 | 79.1707 ± 8.6980 | 205.3600 (Ridge) |
| **MatBench `matbench_steels`** | Yield strength — RMSE (MPa) | **110.7562 ± 12.7624** | 111.0717 ± 12.3347 | 112.0894 ± 12.5902 | 274.2509 (Ridge) |
| **MatBench `matbench_steels`** | Yield strength — $R^2$ | **0.8588 ± 0.0404** | 0.8581 ± 0.0398 | 0.8566 ± 0.0374 | 0.1624 (Ridge) |

- **7-class fault ensemble (+6.99 percentage points, one dataset, n = 1,941, 5 seeds):** The 7 fault labels are mutually exclusive (every row has exactly one). A single-label soft-voting **ExtraTrees + GradientBoosting** ensemble raises accuracy from `0.7486 ± 0.0072` (nested multi-label ExtraTrees) to **0.8185 ± 0.0066** (standalone 7-class ExtraTrees: `0.8093`; GradientBoosting: `0.8026`). The gain is measured on this one dataset and split protocol only.
- **Hybrid regression (composition + metallurgical descriptors), n = 312, 5 official folds:** An inner-CV hybrid ensemble combining atomic-fraction ExtraTrees and pure-Python metallurgical descriptors (`MetallurgicalDescriptorVectorizer`: atomic-size mismatch $\delta$, electronegativity spread, VEC, mixing entropy $\Delta S_{\text{mix}}$, $C_{\text{eq}}$, $\text{Cr}_{\text{eq}}$, $\text{Ni}_{\text{eq}}$) achieves **77.47 ± 7.46 MPa MAE** and **$R^2 = 0.8588$** (outperforming the `GradientBoostingRegressor` comparator at `92.33 ± 10.26 MPa` and `RandomForest` at `89.63 ± 7.44 MPa`).
- **Adaptive 90% Cross-Conformal Intervals:** Scaling out-of-fold residuals by each steel's tree-ensemble spread $\hat{\sigma}(x)$ strictly on training folds achieves **90.42% ± 5.65%** empirical coverage while reducing median interval width by **23.3%** (from `389.08 MPa` constant width down to **298.37 ± 41.17 MPa** median / `343.96 MPa` mean).
- **Adoption Gate:** Passes on every official fold (**62.46%–68.66%** MAE reduction vs. train-mean `229.74 MPa`, mean $R^2 = 0.8588 \ge 0.70$).
- **External Literature Context (Not Reproduced):** MatBench MODNet v0.1.12 (**87.7627 MPa MAE**, Dunn et al., 2020) and NIMS steel fatigue (**$R^2 > 0.97$**, Agrawal et al., 2014) are quoted strictly as external literature context.

### MatBench steels: both model sets side by side

Same task (312 steels, yield strength in MPa), same official 5 folds, same pinned data file (SHA-256 `473bc495...`). The two parts use different models and different features, so the best numbers are not the same model. MAE is the mean over the 5 folds, with the fold standard deviation.

| Part | Model | Features | MAE (MPa) | RMSE (MPa) |
|---|---|---|---:|---:|
| `metalkit` (repo root) | Hybrid ExtraTrees (best) | atomic fractions + metallurgical descriptors | 77.47 ± 7.46 | 110.76 ± 12.76 |
| `metalkit` (repo root) | Nested ExtraTrees | atomic fractions | 77.69 ± 7.21 | 111.07 ± 12.33 |
| `metalkit` (repo root) | GradientBoostingRegressor | atomic fractions + metallurgical descriptors | 92.33 ± 10.26 | not reported |
| `matbench_screening/` | HistGradientBoostingRegressor (best of that part) | atomic fractions | 91.84 ± 12.23 | 134.61 ± 27.19 |
| both | Ridge | atomic fractions | 205.36 (root: ± 11.94; screening: ± 13.34) | 274.25 |

The two Ridge rows agree. The two gradient-boosting rows (92.33 and 91.84) are different scikit-learn estimators with different features. Their gap of 0.49 MPa is well inside one fold standard deviation (10 to 12 MPa), so there is no evidence that either is better. The extra-trees models are about 15 MPa better than both.

![Table 1: Case 01 Springer-style quantitative summary scorecard](docs/figures/c01_scorecard.svg)

![Fig. 1: Case 01 model progression, fold-wise yield-strength accuracy, and adoption-gate verification](docs/figures/c01_model_comparison.svg)

![Fig. 2: Sample-level parity, adaptive 90% conformal residual calibration, and 7-class fault confusion matrix](docs/figures/c01_diagnostics.svg)

Detailed tables, leakage-control proofs, and claim boundaries are documented in [`docs/results.md`](docs/results.md). The historical baseline reproducibility audit is preserved in [`docs/reproducibility_audit.md`](docs/reproducibility_audit.md).

---

## Results at a glance

All figures are drawn by `python figures/make_figures.py` from `results/metrics.json`, `matbench_screening/results/metrics.json` and `matbench_screening/results/per_fold.csv`; the script asserts that every plotted number equals the value reported in this README. PNG (600 dpi) is in `figures/png/`, vector PDF in `figures/pdf/`. Public data only; no plant data.

**Fig. 1.** ![Fig. 1](figures/png/fig1_matbench_mae_both_model_sets.png)
MatBench steels, n = 312, official 5 folds, yield-strength MAE, mean ± SD over folds; both model sets side by side.
*Reading:* the ExtraTrees models (77 to 79 MPa) beat both gradient-boosting models (92 MPa) and Ridge (205 MPa); the two Ridge bars agree.

**Fig. 2.** ![Fig. 2](figures/png/fig2_parity_with_90pct_intervals.png)
Hybrid ExtraTrees, n = 312 out-of-fold predictions (5 official folds); bars are the 90 % adaptive conformal interval of each steel.
*Reading:* predictions follow the diagonal; 11 of the 15 steels above 2,000 MPa are predicted below their observed value, and intervals widen there.

**Fig. 3.** ![Fig. 3](figures/png/fig3_conformal_coverage_vs_nominal.png)
Empirical coverage of the 90 % intervals per MatBench fold (n = 62 or 63 test steels each): constant-width cross-conformal (nested ExtraTrees) versus adaptive width (hybrid).
*Reading:* mean coverage is 0.920 (constant) and 0.904 (adaptive); fold 1 of the adaptive method is low at 0.794.

**Fig. 4.** ![Fig. 4](figures/png/fig4_fault_confusion_matrix.png)
UCI Steel Plates Faults, 7-class soft-voting ensemble; row-normalised confusion matrix of test predictions pooled over the 5 seeds (5 × 389 = 1,945 test rows).
*Reading:* Z Scratch, K Scratch and Stains are recognised at 0.89 to 0.95; Pastry (0.57) and Bumps (0.70) are most often confused with Other Faults.

**Fig. 5.** ![Fig. 5](figures/png/fig5_fault_models_accuracy_f1.png)
UCI Steel Plates Faults, n = 1,941, five stratified 80/20 splits (seeds 42, 7, 11, 19, 23); accuracy and macro F1, mean ± SD over seeds.
*Reading:* moving from multi-label models to a single-label 7-class ensemble lifts accuracy from 0.749 (nested ExtraTrees) to 0.819.

**Fig. 6.** ![Fig. 6](figures/png/fig6_matbench_mae_per_fold.png)
MatBench steels, MAE of each model in each of the 5 official folds (63, 63, 62, 62, 62 test steels).
*Reading:* the baseline and Ridge sit far above in every fold; the four tree models stay within 25 MPa of one another and swap order from fold to fold.

**Fig. 7.** ![Fig. 7](figures/png/fig7_adoption_gate_per_fold.png)
Adoption gate per fold: MAE reduction versus the train-mean predictor (threshold 50 % on every fold, plus mean R² ≥ 0.70).
*Reading:* the hybrid reduces MAE by 62 to 69 % in every fold and passes; Ridge reduces it by 9 to 13 % and fails.

**Caveats.**
- The multi-label models and the 7-class models in Fig. 4 and 5 use different label definitions, so their accuracies are compared as reported, not as a controlled ablation.
- Fig. 4 pools five overlapping test sets, so a plate can appear in more than one seed; its row counts total 1,945, not 1,941.
- Fig. 1 and Fig. 6 mix two code bases with different features; the 0.49 MPa gap between the two boosting models is inside one fold SD.
- Model choice inside each fold uses inner CV on the training part only, but the five official folds are the only test data; choosing the headline model by looking at them is not a separate hold-out.
- The fold-1 coverage shortfall in Fig. 3 rests on 63 test steels; with so few steels, per-fold coverage varies by several points.
- No statistical test was run on any difference between models. Per-sample conformal widths for UCI faults and a calibration curve over several nominal levels do not exist in the results files, so they are not drawn.
- The figures are not run in CI: `environment.yml` pins no `matplotlib`. Run the script locally with `pip install matplotlib`.

---

## Quick Start & Reproduction

### 1. Create the pinned environment

```bash
micromamba create -f environment.yml
micromamba activate metallurgy-portfolio
python -m pip install --no-deps -e .
```

*(Alternatively, use `pixi` with `pixi.toml` or the provided `Dockerfile`.)*

### 2. Download the open datasets

Download the three pinned public files listed in [`data/SOURCES.md`](data/SOURCES.md) into `data/raw/`. The CLI verifies every SHA-256 checksum and byte count before running.

### 3. Reproduce metrics, figures, and tests

```bash
# Run all 11 experiments twice and verify exact determinism
python -m metalkit.cli reproduce --data-dir data/raw --output-dir results

# Regenerate all 3 Springer-style SVG figures from results/metrics.json
python -m metalkit.cli report --metrics results/metrics.json

# Run Python unit and reproducibility tests
python -m pytest
```

The screening part runs on its own (about 65 s on a laptop CPU, no download needed):

```bash
cd matbench_screening
python -m pip install -r requirements.txt
python scripts/fetch_matbench.py --check
python -m src.benchmark --source official --out results
python -m pytest -q
```

If [`just`](https://github.com/casey/just) is installed:

```bash
just reproduce
just figures
just test-py
```

---

## Data Policy (Open Data Only)

Only open datasets and published literature are used. **No plant or proprietary data are stored or used here.**

- **UCI Steel Plates Faults** ([UCI Archive](https://archive.ics.uci.edu/dataset/198/steel+plates+faults), CC BY 4.0) — 1,941 plates, 27 process/geometry features, 7 mutually exclusive fault classes.
- **MatBench `matbench_steels`** ([MatBench](https://matbench.materialsproject.org/)) — 312 steel compositions with yield strength (MPa) and the official 5-fold cross-validation splits (`random_state=18012019`).

All upstream URLs, exact SHA-256 digests, and byte sizes are recorded in [`data/SOURCES.md`](data/SOURCES.md).

---

## Software & Verification Stack

- **Python scientific stack (exact pins):** `numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.14.1`, `scikit-learn==1.5.2`, `joblib==1.4.2`, `threadpoolctl==3.5.0`.
- **Package & CLI:** `metalkit` (deterministic experiments, pure-NumPy metallurgical descriptors, SHA-256 provenance manifests, stdlib-only Springer-style SVG generator).
- **Fortran kernel scaffold:** `libthermo` with `fpm.toml` and self-contained unit tests (`fpm test`).
- **Environment & CI:** `environment.yml`, `pixi.toml`, `Dockerfile`, and GitHub Actions cross-OS CI matrix (`ubuntu-latest` and `windows-latest`).

---

## Key Journal References

- **Dunn et al. (2020)**, *npj Computational Materials*, 6, 138 ([DOI: 10.1038/s41524-020-00406-3](https://doi.org/10.1038/s41524-020-00406-3)) — Official MatBench `matbench_steels` benchmark splits and leaderboard context.
- **Ward et al. (2018)**, *Computational Materials Science*, 152, 60–69 ([DOI: 10.1016/j.commatsci.2018.05.018](https://doi.org/10.1016/j.commatsci.2018.05.018)) — Composition-weighted elemental descriptors (`matminer` / Magpie inspiration).
- **Agrawal et al. (2014)**, *Integrating Materials and Manufacturing Innovation*, 3, 8 ([DOI: 10.1186/2193-9772-3-8](https://doi.org/10.1186/2193-9772-3-8)) — External fatigue-strength literature benchmark (quoted only, not reproduced).
- **ASME V&V 10 / V&V 20** — Verification, validation, and uncertainty-quantification claim discipline.

---

## Scope & Limitations

- **Public data only:** No industrial plant data are used; models are not validated for production material release.
- **Composition-only descriptors (`matbench_steels`):** Atomic-fraction and elemental physics indices do not encode heat treatment, rolling schedules, or microstructure.
- **Screening uncertainty bands:** Adaptive cross-conformal 90% intervals achieve 90.42% empirical coverage with a 298.4 MPa median width; they serve as screening guidance, not release tolerances.
- **Small samples:** 312 steels (5 folds) and 1,941 plates (5 seeds). The hybrid model (77.47 MPa) and nested ExtraTrees (77.69 MPa) differ by 0.22 MPa, far below the fold standard deviation of about 7 MPa, so they are not distinguishable. The 7-class gain (+6.99 points, SD about 0.007) is large next to its seed spread, but it is one dataset.
- **Non-equivalent external comparison:** MODNet uses `matminer` featurization and neural architectures not reproduced here; our lower numerical MAE is **not** advertised as a like-for-like benchmark win.

---

## Repository Structure

```text
├── src/metalkit/          # Core Python package (datasets, descriptors, baselines, provenance, report, CLI)
├── src/fortran/libthermo/ # Modern Fortran unit-conversion kernel scaffold + fpm test
├── matbench_screening/    # Fixed-fold MatBench screening benchmark (own README, tests, data pins)
├── tests/                 # Automated pytest suite (24 tests: unit, descriptors, provenance, determinism, figures)
├── data/SOURCES.md        # Open-dataset manifest with SHA-256 checksums and URLs
├── results/               # Committed deterministic metrics.json and provenance.json
├── docs/                  # Results report, model card, V&V template, audit, 3 Springer-style SVGs
└── .github/workflows/     # Cross-OS CI (Ubuntu + Windows, Python + Fortran)
```

See [`docs/index.md`](docs/index.md) for the complete documentation map and [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution guidelines.
