"""Data-integrity tests for the bundled surrogate dataset."""

import hashlib

import numpy as np
import pytest

from src.composition import fractions_sum_to_one, parse_composition
from src.features import composition_matrix
from src.data import (
    BUNDLED_CSV,
    BUNDLED_SHA256,
    TARGET_COLUMN,
    load,
    load_bundled,
)


def test_bundled_checksum_matches():
    expected = BUNDLED_SHA256.read_text(encoding="utf-8").strip()
    actual = hashlib.sha256(BUNDLED_CSV.read_bytes()).hexdigest()
    assert actual == expected


def test_bundled_schema_units_and_physical_range():
    data = load_bundled()
    assert data.source == "synthetic-surrogate"
    assert data.target_unit == "MPa"
    assert len(data.frame) == 300
    y = data.frame[TARGET_COLUMN].to_numpy(dtype=float)
    assert np.all(np.isfinite(y))
    # Synthetic surrogate values are engineered to stay in a plausible steel range.
    assert 100 <= y.min() <= y.max() <= 1000


def test_every_composition_parses_and_is_normalised():
    data = load_bundled()
    for text in data.frame["composition"]:
        assert fractions_sum_to_one(parse_composition(text), atol=1e-6)


def test_fixed_folds_are_disjoint_and_cover_all_rows():
    data = load("synthetic")
    n = len(data.frame)
    assert len(data.folds) == 5
    covered = set()
    for train, test in data.folds:
        assert set(train).isdisjoint(test)
        covered.update(train)
        covered.update(test)
    assert covered == set(range(n))
    # Every fold is exactly 1/5 of the data for this deterministic assignment.
    assert all(len(test) == n // 5 for _, test in data.folds)


def test_no_near_duplicate_compositions():
    """Continuous synthetic draws must not collapse to duplicate compositions."""
    data = load_bundled()
    X = composition_matrix(data.frame["composition"].tolist())
    distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() > 1e-3
