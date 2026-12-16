"""Metric tests: exact hand-computed values and explicit MPa units."""

import numpy as np
import pytest

from src.metrics import mae_mpa, rmse_mpa


def test_mae_and_rmse_exact_values_in_mpa():
    # Errors of 10, 0 and 20 MPa -> MAE 10 MPa, RMSE sqrt(500/3) MPa.
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 200.0, 280.0])
    assert mae_mpa(y_true, y_pred) == pytest.approx(10.0, abs=1e-12)
    assert rmse_mpa(y_true, y_pred) == pytest.approx(np.sqrt(500.0 / 3.0), abs=1e-12)


def test_zero_error_and_mae_not_greater_than_rmse():
    y = np.array([250.0, 400.0, 900.0])
    assert mae_mpa(y, y) == 0.0
    assert rmse_mpa(y, y) == 0.0
    assert mae_mpa(y, y + 12.0) <= rmse_mpa(y, y + 12.0)


def test_rejects_bad_shapes_and_non_finite_values():
    with pytest.raises(ValueError):
        mae_mpa(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        rmse_mpa(np.array([1.0]), np.array([np.nan]))
    with pytest.raises(ValueError):
        mae_mpa(np.array([]), np.array([]))
