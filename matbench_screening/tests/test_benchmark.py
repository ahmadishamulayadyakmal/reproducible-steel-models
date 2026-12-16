"""Benchmark tests: baseline comparison, leakage and artefact contracts."""

import numpy as np
import pandas as pd

from src.benchmark import rank_shortlist, run_benchmark, summarise
from src.data import load


def test_ridge_beats_mean_baseline_on_every_fold():
    data = load("synthetic")
    results, _ = run_benchmark(data)
    assert len(results) == 5
    for result in results:
        assert result.ridge_mae_mpa < result.baseline_mae_mpa
        assert result.ridge_rmse_mpa < result.baseline_rmse_mpa
        assert result.n_train + result.n_test == len(data.frame)


def test_out_of_fold_predictions_cover_each_sample_once():
    data = load("synthetic")
    results, predictions = run_benchmark(data)
    assert len(predictions) == len(data.frame)
    assert predictions["sample_id"].nunique() == len(data.frame)
    assert (predictions.groupby("sample_id").size() == 1).all()
    assert np.isfinite(predictions["ridge_pred_mpa"]).all()
    # Each fold's test set matches the fold definition, i.e. no train leakage.
    for fold_number, (_, test_ids) in enumerate(data.folds, start=1):
        expected = set(data.frame.iloc[test_ids]["sample_id"])
        actual = set(predictions.loc[predictions["fold"] == fold_number, "sample_id"])
        assert actual == expected


def test_summary_equals_mean_of_per_fold_metrics():
    data = load("synthetic")
    results, predictions = run_benchmark(data)
    summary = summarise(data, results, predictions)
    assert summary["target_unit"] == "MPa"
    assert summary["baseline_mae_mpa"] == np.mean(
        [r.baseline_mae_mpa for r in results]
    )
    assert summary["ridge_mae_mpa"] == np.mean([r.ridge_mae_mpa for r in results])
    assert summary["mae_improvement_mpa"] > 0
    assert summary["mae_improvement_pct"] > 0


def test_shortlist_is_ranked_with_positive_intervals(tmp_path):
    data = load("synthetic")
    _, predictions = run_benchmark(data)
    residual_std = (
        predictions["true_mpa"] - predictions["ridge_pred_mpa"]
    ).std(ddof=1)
    shortlist = rank_shortlist(data, float(residual_std), tmp_path)
    assert isinstance(shortlist, pd.DataFrame)
    values = shortlist["predicted_yield_strength_mpa"].to_numpy()
    assert np.all(np.diff(values) <= 0), "shortlist must be sorted descending"
    assert (shortlist["ci95_high_mpa"] > shortlist["predicted_yield_strength_mpa"]).all()
    assert (shortlist["ci95_low_mpa"] < shortlist["predicted_yield_strength_mpa"]).all()
    assert (tmp_path / "shortlist.csv").is_file()
