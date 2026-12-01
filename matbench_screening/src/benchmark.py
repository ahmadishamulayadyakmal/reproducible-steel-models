"""Fixed-fold screening benchmark: mean baseline vs. composition Ridge.

Run from the repository root::

    .venv/Scripts/python -m src.benchmark --source synthetic --out results

The baseline predicts the training-set mean yield strength (MPa).  The model
is a Ridge regression on a 118-column atomic-fraction vector.  Hyperparameters
are fixed *before* looking at any test fold, so there is no tuning leakage.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .data import REPO_ROOT, TARGET_COLUMN, BenchmarkData, load
from .features import composition_matrix
from .metrics import mae_mpa, rmse_mpa

RIDGE_ALPHA = 1.0
Z_95 = 1.96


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
        model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
        model.fit(X_train, y_train)
        ridge_pred = np.asarray(model.predict(X_test), dtype=float)

        results.append(
            FoldResult(
                fold=fold_number,
                n_train=len(train),
                n_test=len(test),
                baseline_mae_mpa=mae_mpa(y_test, baseline_pred),
                baseline_rmse_mpa=rmse_mpa(y_test, baseline_pred),
                ridge_mae_mpa=mae_mpa(y_test, ridge_pred),
                ridge_rmse_mpa=rmse_mpa(y_test, ridge_pred),
            )
        )
        for position, true_value, base, ridge in zip(test, y_test, baseline_pred, ridge_pred):
            prediction_rows.append(
                {
                    "fold": fold_number,
                    "sample_id": data.frame.iloc[position]["sample_id"],
                    "true_mpa": float(true_value),
                    "baseline_pred_mpa": float(base),
                    "ridge_pred_mpa": float(ridge),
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
    )
    summary = {
        "benchmark_version": "0.1.0",
        "source": data.source,
        "split": data.split_label,
        "target_unit": data.target_unit,
        "seed": data.seed,
        "n_samples": int(len(data.frame)),
        "n_folds": int(len(data.folds)),
        "ridge_alpha": RIDGE_ALPHA,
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
    summary["mae_improvement_mpa"] = (
        summary["baseline_mae_mpa"] - summary["ridge_mae_mpa"]
    )
    summary["mae_improvement_pct"] = (
        100.0 * summary["mae_improvement_mpa"] / summary["baseline_mae_mpa"]
    )
    residuals = predictions["true_mpa"].to_numpy() - predictions["ridge_pred_mpa"].to_numpy()
    summary["oof_residual_std_mpa"] = float(residuals.std(ddof=1))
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
    model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True).fit(X, y)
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
        choices=("synthetic", "official"),
        default="synthetic",
        help="bundled synthetic surrogate (default) or official MatBench folds",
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
    print(
        f"MAE  mean baseline {summary['baseline_mae_mpa']:.1f} MPa  |  "
        f"Ridge {summary['ridge_mae_mpa']:.1f} MPa  "
        f"({summary['mae_improvement_pct']:.1f}% lower)"
    )
    print(
        f"RMSE mean baseline {summary['baseline_rmse_mpa']:.1f} MPa  |  "
        f"Ridge {summary['ridge_rmse_mpa']:.1f} MPa"
    )
    print(f"artefacts written to {args.out}")
    print("top shortlist candidate:")
    print(shortlist.head(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
