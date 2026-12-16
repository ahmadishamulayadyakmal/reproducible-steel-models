"""Regression metrics with explicit units.

All arrays are expected to be yield strengths in **MPa**.  Consequently the
returned MAE and RMSE are also in MPa.  Keeping the implementation local makes
the unit contract testable and avoids relying on a library default.
"""

from __future__ import annotations

import numpy as np


def _as_mpa(y: np.ndarray) -> np.ndarray:
    array = np.asarray(y, dtype=float)
    if array.ndim != 1:
        raise ValueError("target arrays must be one-dimensional")
    if array.size == 0:
        raise ValueError("target arrays must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError("target arrays must contain only finite values")
    return array


def mae_mpa(y_true, y_pred) -> float:
    """Mean absolute error in MPa (inputs must be in MPa)."""
    true, pred = _as_mpa(y_true), _as_mpa(y_pred)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.mean(np.abs(true - pred)))


def rmse_mpa(y_true, y_pred) -> float:
    """Root-mean-square error in MPa (inputs must be in MPa)."""
    true, pred = _as_mpa(y_true), _as_mpa(y_pred)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.sqrt(np.mean((true - pred) ** 2)))
