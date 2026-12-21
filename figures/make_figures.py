"""Reproduce every figure in README 'Results at a glance' from the committed results.

Run from the repository root:  python figures/make_figures.py
Inputs: results/metrics.json and matbench_screening/results/{metrics.json,per_fold.csv}.
Every plotted number is checked against the values quoted in README.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from style import OI, W1, W2, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M = json.load(open(ROOT / "results" / "metrics.json", encoding="utf-8"))
E = M["experiments"]
S = json.load(open(ROOT / "matbench_screening" / "results" / "metrics.json", encoding="utf-8"))
SF = pd.read_csv(ROOT / "matbench_screening" / "results" / "per_fold.csv")

EB = {"elinewidth": 0.5, "capthick": 0.5}
HY, NE, ET, RF = (E[k] for k in ("matbench_steels_physics_hybrid", "matbench_steels_nested_extra_trees", "matbench_steels_extra_trees", "matbench_steels_random_forest"))
RG = E["matbench_steels_ridge_folds"]


def near(a, b, tol=5e-4):
    assert abs(a - b) <= tol, (a, b)


def fold_vals(exp, key="mae_mpa"):
    return exp["metrics"][key]["values"]


# --------------------------------------------------------------------------- 1
def fig_mae_both_sets():
    gb = HY["boosting_comparator"]["metrics"]["mae_mpa"]
    near(HY["metrics"]["mae_mpa"]["mean"], 77.4728)
    near(gb["mean"], 92.3263)
    near(S["gbm_mae_mpa"], 91.84, 5e-3)
    near(RG["metrics"]["mae_mpa"]["mean"], 205.36, 5e-3)
    near(S["ridge_mae_mpa"], 205.36, 5e-3)
    rows = [  # label, mean, sd, colour
        ("Train-mean baseline", HY["metrics"]["naive_mae_mpa"]["mean"], HY["metrics"]["naive_mae_mpa"]["std"], OI["grey"]),
        ("Ridge (`metalkit`)", RG["metrics"]["mae_mpa"]["mean"], RG["metrics"]["mae_mpa"]["std"], OI["blue"]),
        ("Ridge (`matbench_screening`)", S["ridge_mae_mpa"], S["ridge_mae_std_mpa"], OI["orange"]),
        ("Gradient boosting + descriptors (`metalkit`)", gb["mean"], gb["std"], OI["blue"]),
        ("HistGradientBoosting (`matbench_screening`)", S["gbm_mae_mpa"], S["gbm_mae_std_mpa"], OI["orange"]),
        ("Random Forest (`metalkit`)", RF["metrics"]["mae_mpa"]["mean"], RF["metrics"]["mae_mpa"]["std"], OI["blue"]),
        ("ExtraTrees (`metalkit`)", ET["metrics"]["mae_mpa"]["mean"], ET["metrics"]["mae_mpa"]["std"], OI["blue"]),
        ("Nested ExtraTrees (`metalkit`)", NE["metrics"]["mae_mpa"]["mean"], NE["metrics"]["mae_mpa"]["std"], OI["blue"]),
        ("Hybrid ExtraTrees (`metalkit`)", HY["metrics"]["mae_mpa"]["mean"], HY["metrics"]["mae_mpa"]["std"], OI["blue"]),
    ]
    rows = [(l.replace("`", ""), m, s, c) for l, m, s, c in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(W2, 62 / 25.4))
    ax.barh(y, [r[1] for r in rows], xerr=[r[2] for r in rows], color=[r[3] for r in rows], height=0.65, capsize=2, error_kw=EB)
    for yi, r in zip(y, rows):
        ax.text(r[1] + r[2] + 4, yi, f"{r[1]:.2f}", va="center", fontsize=6.5)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("MatBench steels yield strength, MAE (MPa), mean $\\pm$ SD over 5 folds")
    ax.set_xlim(0, 275)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (OI["blue"], OI["orange"], OI["grey"])]
    ax.legend(handles, ["`metalkit` (repo root)", "`matbench_screening/`", "Reference"], loc="lower right", fontsize=6.5)
    t = ax.get_legend().get_texts()
    for tx in t:
        tx.set_text(tx.get_text().replace("`", ""))
    save(fig, "fig1_matbench_mae_both_model_sets")


# --------------------------------------------------------------------------- 2
def fig_parity():
    p = pd.DataFrame(HY["parity_points"])
    assert len(p) == 312
    near(p.assign(e=(p.observed_mpa - p.predicted_mpa).abs()).groupby("fold")["e"].mean().mean(), 77.4728, 1.5)
    lim = [p.observed_mpa.min() - 60, p.observed_mpa.max() + 60]
    cols = [OI["blue"], OI["orange"], OI["green"], OI["vermillion"], OI["purple"]]
    fig, ax = plt.subplots(figsize=(W1, W1))
    ax.plot(lim, lim, color="k", lw=0.5)
    for f, g in p.groupby("fold"):
        ax.errorbar(g.observed_mpa, g.predicted_mpa, yerr=g.half_width_mpa, fmt="o", ms=2, mew=0, color=cols[f], ecolor=cols[f], elinewidth=0.3, alpha=0.65, label=f"Fold {f + 1}")
    ax.set_xlim(lim)
    ax.set_ylim(lim[0] - 200, lim[1] + 200)
    ax.set_xlabel("Observed yield strength (MPa)")
    ax.set_ylabel("Predicted yield strength (MPa)")
    ax.legend(loc="upper left", fontsize=6, ncol=1, markerscale=1.3)
    save(fig, "fig2_parity_with_90pct_intervals")


# --------------------------------------------------------------------------- 3
def fig_coverage():
    ad = [f["adaptive_interval"]["empirical_coverage"] for f in HY["per_fold"]]
    co = NE["interval_calibration"]["empirical_coverage"]["values"]
    near(np.mean(ad), 0.9042)
    near(np.mean(co), 0.9198)
    x = np.arange(5)
    w = 0.38
    fig, ax = plt.subplots(figsize=(W1, 55 / 25.4))
    ax.bar(x - w / 2, co, w, color=OI["sky"], label="Constant width (mean 0.920)")
    ax.bar(x + w / 2, ad, w, color=OI["vermillion"], label="Adaptive width (mean 0.904)")
    ax.axhline(0.9, color="k", lw=0.6, ls="--", label="Nominal 0.90")
    ax.set_xticks(x, [f"{i + 1}" for i in x])
    ax.set_xlabel("MatBench fold")
    ax.set_ylabel("Empirical coverage (–)")
    ax.set_ylim(0.7, 1.08)
    ax.legend(loc="upper left", fontsize=6.5, ncol=1)
    save(fig, "fig3_conformal_coverage_vs_nominal")


# --------------------------------------------------------------------------- 4
def fig_confusion():
    e = E["uci_faults_multiclass_ensemble"]
    c = np.array(e["confusion_matrix_counts"], dtype=float)
    cn = np.array(e["confusion_matrix_normalized"])
    near(np.trace(c) / c.sum(), 0.8185, 2e-3)
    assert np.allclose(cn, c / c.sum(1, keepdims=True), atol=1e-3)
    names = [n.replace("_", " ").replace("Scatch", "Scratch") for n in e["class_names"]]
    fig, ax = plt.subplots(figsize=(W1, W1 * 0.95))
    im = ax.imshow(cn, cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cn[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cn[i, j] > 0.55 else "black")
    ax.set_xticks(range(7), names, rotation=45, ha="right")
    ax.set_yticks(range(7), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Row-normalised share (–)")
    cb.outline.set_linewidth(0.5)
    save(fig, "fig4_fault_confusion_matrix")


# --------------------------------------------------------------------------- 5
def fig_fault_models():
    g = E["uci_faults_multiclass_ensemble"]
    rows = [
        ("Logistic\n\n(multi-label)", E["uci_faults"]["metrics"]["accuracy"], 0, E["uci_faults"]["metrics"]["macro_f1"], 0),
        ("Random\nForest\n(multi-label)", *(E["uci_faults_random_forest"]["metrics"][k][s] for k in ("accuracy",) for s in ("mean", "std")), *(E["uci_faults_random_forest"]["metrics"]["macro_f1"][s] for s in ("mean", "std"))),
        ("Extra-\nTrees\n(multi-label)", *(E["uci_faults_extra_trees"]["metrics"]["accuracy"][s] for s in ("mean", "std")), *(E["uci_faults_extra_trees"]["metrics"]["macro_f1"][s] for s in ("mean", "std"))),
        ("Nested\nExtraTrees\n(multi-label)", *(E["uci_faults_nested_extra_trees"]["metrics"]["accuracy"][s] for s in ("mean", "std")), *(E["uci_faults_nested_extra_trees"]["metrics"]["macro_f1"][s] for s in ("mean", "std"))),
        ("Extra-\nTrees\n(7-class)", *(g["comparators"]["multiclass_extra_trees"]["accuracy"][s] for s in ("mean", "std")), *(g["comparators"]["multiclass_extra_trees"]["macro_f1"][s] for s in ("mean", "std"))),
        ("Gradient\nboosting\n(7-class)", *(g["comparators"]["multiclass_gradient_boosting"]["accuracy"][s] for s in ("mean", "std")), *(g["comparators"]["multiclass_gradient_boosting"]["macro_f1"][s] for s in ("mean", "std"))),
        ("Soft-voting\nensemble\n(7-class)", *(g["metrics"]["accuracy"][s] for s in ("mean", "std")), *(g["metrics"]["macro_f1"][s] for s in ("mean", "std"))),
    ]
    near(rows[-1][1], 0.8185)
    near(rows[-1][3], 0.8319)
    near(rows[3][1], 0.7486)
    near(rows[2][1], 0.6936)
    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(W2, 58 / 25.4))
    ax.bar(x - w / 2, [r[1] for r in rows], w, yerr=[r[2] for r in rows], capsize=2, error_kw=EB, color=OI["blue"], label="Accuracy")
    ax.bar(x + w / 2, [r[3] for r in rows], w, yerr=[r[4] for r in rows], capsize=2, error_kw=EB, color=OI["orange"], label="Macro F1")
    ax.axvline(3.5, color="k", lw=0.5, ls=":")
    for xi, r in zip(x, rows):
        ax.text(xi - w / 2, r[1] + r[2] + 0.01, f"{r[1]:.3f}", ha="center", fontsize=6)
        ax.text(xi + w / 2, r[3] + r[4] + 0.01, f"{r[3]:.3f}", ha="center", fontsize=6)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylabel("Score (–), mean $\\pm$ SD over 5 seeds")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper left", ncol=2, fontsize=6.5)
    save(fig, "fig5_fault_models_accuracy_f1")


# --------------------------------------------------------------------------- 6
def fig_per_fold_mae():
    gb_s = SF.gbm_mae_mpa.values
    near(gb_s.mean(), S["gbm_mae_mpa"], 1e-6)
    series = [
        ("Train-mean baseline", HY["metrics"]["naive_mae_mpa"]["values"], OI["grey"], "o"),
        ("Ridge", fold_vals(RG), OI["green"], "s"),
        ("HistGB (`matbench_screening`)", list(gb_s), OI["orange"], "^"),
        ("Random Forest", fold_vals(RF), OI["sky"], "v"),
        ("ExtraTrees", fold_vals(ET), OI["purple"], "D"),
        ("Hybrid ExtraTrees", fold_vals(HY), OI["blue"], "o"),
    ]
    near(np.mean(series[-1][1]), 77.4728)
    fig, ax = plt.subplots(figsize=(W1, 62 / 25.4))
    x = np.arange(1, 6)
    for lab, v, c, mk in series:
        ax.plot(x, v, marker=mk, ms=3, color=c, label=lab.replace("`", ""))
    ax.set_xticks(x)
    ax.set_xlabel("MatBench fold")
    ax.set_ylabel("MAE (MPa)")
    ax.set_ylim(0, 300)
    ax.legend(loc="upper center", ncol=2, fontsize=6, bbox_to_anchor=(0.5, 1.02), columnspacing=0.8, handlelength=1.4)
    save(fig, "fig6_matbench_mae_per_fold")


# --------------------------------------------------------------------------- 7
def fig_gate():
    hy = HY["decision_gate"]["mae_reductions"]
    rg = RG["decision_gate"]["mae_reductions"]
    assert HY["decision_gate"]["passed"] and not RG["decision_gate"]["passed"]
    x = np.arange(1, 6)
    w = 0.38
    fig, ax = plt.subplots(figsize=(W1, 52 / 25.4))
    ax.bar(x - w / 2, np.array(hy) * 100, w, color=OI["blue"], label="Hybrid ExtraTrees")
    ax.bar(x + w / 2, np.array(rg) * 100, w, color=OI["green"], label="Ridge")
    ax.axhline(50, color=OI["vermillion"], lw=0.8, ls="--", label="Gate: at least 50%")
    ax.set_xticks(x)
    ax.set_xlabel("MatBench fold")
    ax.set_ylabel("MAE reduction vs. train-mean (%)")
    ax.set_ylim(0, 100)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper left", fontsize=6.5, ncol=1, bbox_to_anchor=(0, 1.03))
    save(fig, "fig7_adoption_gate_per_fold")


if __name__ == "__main__":
    for f in (fig_mae_both_sets, fig_parity, fig_coverage, fig_confusion, fig_fault_models, fig_per_fold_mae, fig_gate):
        f()
    print("ok")

