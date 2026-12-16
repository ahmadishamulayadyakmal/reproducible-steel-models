"""Fixed-fold screening benchmark: mean baseline vs. composition models.

Run from the repository root::

    .venv/Scripts/python -m src.benchmark --source official --out results

Three predictors are compared on the official MatBench v0.1 five-fold split:

* **mean baseline** - predicts the training-set mean yield strength (MPa).
  This is the reference MatBench scores every task against (MAD = 229.374 MPa).
* **Ridge** - a linear model on the 118-column atomic-fraction vector.  It is
  kept deliberately: it shows how much of the signal is *not* linear.
* **gradient boosting** - ``HistGradientBoostingRegressor`` on the same
  features, for the nonlinear composition -> strength response.

Hyperparameters are fixed *before* looking at any test fold (``RandomState(0)``),
so there is no tuning leakage.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from .data import REPO_ROOT, TARGET_COLUMN, BenchmarkData, load
from .features import composition_matrix
from .metrics import mae_mpa, rmse_mpa

RIDGE_ALPHA = 1.0
GBM_RANDOM_STATE = 0
Z_95 = 1.96

# Small, explicit grid.  The config is chosen by *inner* cross-validation on
# each training fold only, so the outer CV score is not inflated by having
# looked at the held-out fold.
GBM_GRID = (
    {"learning_rate": 0.06, "max_leaf_nodes": 7, "l2_regularization": 1.0},
    {"learning_rate": 0.06, "max_leaf_nodes": 15, "l2_regularization": 1.0},
    {"learning_rate": 0.06, "max_leaf_nodes": 31, "l2_regularization": 1.0},
    {"learning_rate": 0.10, "max_leaf_nodes": 15, "l2_regularization": 0.1},
    {"learning_rate": 0.03, "max_leaf_nodes": 15, "l2_regularization": 5.0},
    {"learning_rate": 0.10, "max_leaf_nodes": 7, "l2_regularization": 0.1},
)
INNER_FOLDS = 4


@dataclass(frozen=True)
class FoldResult:
    """Metrics for one fixed fold; every error is in MPa."""

    fold: int
    n_train: int
    n_test: int
    baseline_mae_mpa: float
    baseline_rmse_mpa: float
    ridge_mae_mpa: float
    ridge_rmse_mpa: float
    gbm_mae_mpa: float
    gbm_rmse_mpa: float
    gbm_config: str


def _make_gbm(config: dict) -> HistGradientBoostingRegressor:
    """Build the fixed-budget gradient-boosting model for one config."""
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=400,
        max_leaf_nodes=int(config["max_leaf_nodes"]),
        learning_rate=float(config["learning_rate"]),
        l2_regularization=float(config["l2_regularization"]),
        min_samples_leaf=4,
        early_stopping=False,
        random_state=GBM_RANDOM_STATE,
    )


def _config_label(config: dict) -> str:
    return (
        f"lr={config['learning_rate']:g},"
        f"leaves={int(config['max_leaf_nodes'])},"
        f"l2={config['l2_regularization']:g}"
    )


def _select_gbm(X_train: np.ndarray, y_train: np.ndarray) -> dict:
    """Pick a GBM config using inner CV on the training fold only."""
    if len(GBM_GRID) == 1:
        return GBM_GRID[0]
    inner = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=GBM_RANDOM_STATE)
    best_config, best_score = GBM_GRID[0], float("inf")
    for config in GBM_GRID:
        scores = []
        for fit_idx, val_idx in inner.split(X_train):
            model = _make_gbm(config).fit(X_train[fit_idx], y_train[fit_idx])
            pred = np.asarray(model.predict(X_train[val_idx]), dtype=float)
            scores.append(mae_mpa(y_train[val_idx], pred))
        score = float(np.mean(scores))
        if score < best_score:
            best_config, best_score = config, score
    return best_config


def _mean_baseline(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """Predict the training-set mean for every test sample (MPa)."""
    return np.full(n_test, float(np.mean(y_train)), dtype=float)


def run_benchmark(data: BenchmarkData) -> Tuple[List[FoldResult], pd.DataFrame]:
    """Evaluate baseline and Ridge on every fixed fold.

    Returns the per-fold results and a long-format table of out-of-fold
    predictions (one row per held-out sample).
    """
    X = composition_matrix(data.frame["composition"].tolist())
    y = data.frame[TARGET_COLUMN].to_numpy(dtype=float)
    results: List[FoldResult] = []
    prediction_rows = []

    for fold_number, (train, test) in enumerate(data.folds, start=1):
        X_train, X_test = X[train], X[test]
        y_train, y_test = y[train], y[test]

        baseline_pred = _mean_baseline(y_train, len(test))
        ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True).fit(X_train, y_train)
        ridge_pred = np.asarray(ridge.predict(X_test), dtype=float)
        gbm_config = _select_gbm(X_train, y_train)
        gbm = _make_gbm(gbm_config).fit(X_train, y_train)
        gbm_pred = np.asarray(gbm.predict(X_test), dtype=float)

        results.append(
            FoldResult(
                fold=fold_number,
                n_train=len(train),
                n_test=len(test),
                baseline_mae_mpa=mae_mpa(y_test, baseline_pred),
                baseline_rmse_mpa=rmse_mpa(y_test, baseline_pred),
                ridge_mae_mpa=mae_mpa(y_test, ridge_pred),
                ridge_rmse_mpa=rmse_mpa(y_test, ridge_pred),
                gbm_mae_mpa=mae_mpa(y_test, gbm_pred),
                gbm_rmse_mpa=rmse_mpa(y_test, gbm_pred),
                gbm_config=_config_label(gbm_config),
            )
        )
        for position, true_value, base, ridge_v, gbm_v in zip(
            test, y_test, baseline_pred, ridge_pred, gbm_pred
        ):
            prediction_rows.append(
                {
                    "fold": fold_number,
                    "sample_id": data.frame.iloc[position]["sample_id"],
                    "true_mpa": float(true_value),
                    "baseline_pred_mpa": float(base),
                    "ridge_pred_mpa": float(ridge_v),
                    "gbm_pred_mpa": float(gbm_v),
                }
            )

    return results, pd.DataFrame(prediction_rows)


def summarise(
    data: BenchmarkData, results: List[FoldResult], predictions: pd.DataFrame
) -> dict:
    """Aggregate per-fold metrics into a mean +/- std summary."""
    fields = (
        "baseline_mae_mpa",
        "baseline_rmse_mpa",
        "ridge_mae_mpa",
        "ridge_rmse_mpa",
        "gbm_mae_mpa",
        "gbm_rmse_mpa",
    )
    summary = {
        "benchmark_version": "0.2.0",
        "source": data.source,
        "split": data.split_label,
        "target_unit": data.target_unit,
        "seed": data.seed,
        "n_samples": int(len(data.frame)),
        "n_folds": int(len(data.folds)),
        "ridge_alpha": RIDGE_ALPHA,
        "gbm_random_state": GBM_RANDOM_STATE,
        "gbm_selection": "inner {}-fold CV on each training fold".format(INNER_FOLDS),
        "gbm_configs_per_fold": [result.gbm_config for result in results],
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": _sklearn_version(),
        },
    }
    for field in fields:
        values = np.array([getattr(result, field) for result in results], dtype=float)
        summary[field] = float(values.mean())
        summary[field.replace("_mpa", "_std_mpa")] = float(values.std(ddof=1))
    for model in ("ridge", "gbm"):
        improvement = summary["baseline_mae_mpa"] - summary[f"{model}_mae_mpa"]
        summary[f"{model}_mae_improvement_mpa"] = improvement
        summary[f"{model}_mae_improvement_pct"] = (
            100.0 * improvement / summary["baseline_mae_mpa"]
        )
    if "mae_improvement_mpa" not in summary:
        summary["mae_improvement_mpa"] = summary["gbm_mae_improvement_mpa"]
        summary["mae_improvement_pct"] = summary["gbm_mae_improvement_pct"]
    residuals = predictions["true_mpa"].to_numpy() - predictions["gbm_pred_mpa"].to_numpy()
    summary["oof_residual_std_mpa"] = float(residuals.std(ddof=1))
    summary["best_model"] = "gbm"
    return summary


def _sklearn_version() -> str:
    import sklearn

    return sklearn.__version__


def rank_shortlist(data: BenchmarkData, residual_std_mpa: float, out_dir: Path) -> pd.DataFrame:
    """Rank candidate compositions by a model fitted on all labelled data.

    The interval is a heuristic 95% band (``+/- 1.96 * out-of-fold residual
    std``), not a calibrated predictive interval.
    """
    candidates_path = REPO_ROOT / "data" / "candidates.csv"
    candidates = pd.read_csv(candidates_path)
    X = composition_matrix(data.frame["composition"].tolist())
    y = data.frame[TARGET_COLUMN].to_numpy(dtype=float)
    model = _make_gbm(_select_gbm(X, y)).fit(X, y)
    X_candidates = composition_matrix(candidates["composition"].tolist())
    predicted = np.asarray(model.predict(X_candidates), dtype=float)
    half_width = Z_95 * residual_std_mpa
    shortlist = pd.DataFrame(
        {
            "rank": np.arange(1, len(candidates) + 1),
            "candidate_id": candidates["candidate_id"],
            "composition": candidates["composition"],
            "predicted_yield_strength_mpa": np.round(predicted, 1),
            "ci95_low_mpa": np.round(predicted - half_width, 1),
            "ci95_high_mpa": np.round(predicted + half_width, 1),
        }
    ).sort_values("predicted_yield_strength_mpa", ascending=False)
    shortlist["rank"] = np.arange(1, len(shortlist) + 1)
    shortlist.to_csv(out_dir / "shortlist.csv", index=False, lineterminator="\n")
    return shortlist


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("official", "synthetic"),
        default="official",
        help="real MatBench v0.1 steels task (default) or the synthetic test fixture",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results", help="output directory"
    )
    args = parser.parse_args(argv)

    data = load(args.source)
    results, predictions = run_benchmark(data)
    summary = summarise(data, results, predictions)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame([asdict(result) for result in results]).to_csv(
        args.out / "per_fold.csv", index=False, lineterminator="\n"
    )
    predictions.to_csv(args.out / "predictions.csv", index=False, lineterminator="\n")
    shortlist = rank_shortlist(data, summary["oof_residual_std_mpa"], args.out)

    print(f"source: {data.source}")
    print(f"split:  {data.split_label}")
    print(f"samples: {summary['n_samples']}  folds: {summary['n_folds']}")
    print(
        f"MAE  mean baseline {summary['baseline_mae_mpa']:.1f} MPa  |  "
        f"Ridge {summary['ridge_mae_mpa']:.1f} MPa "
        f"({summary['ridge_mae_improvement_pct']:.1f}% lower)  |  "
        f"GBM {summary['gbm_mae_mpa']:.1f} MPa "
        f"({summary['gbm_mae_improvement_pct']:.1f}% lower)"
    )
    print(
        f"RMSE mean baseline {summary['baseline_rmse_mpa']:.1f} MPa  |  "
        f"Ridge {summary['ridge_rmse_mpa']:.1f} MPa  |  "
        f"GBM {summary['gbm_rmse_mpa']:.1f} MPa"
    )
    print(f"artefacts written to {args.out}")
    print("top shortlist candidate:")
    print(shortlist.head(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
