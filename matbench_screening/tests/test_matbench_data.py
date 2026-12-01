"""Integrity tests for the real MatBench v0.1 steels data path.

These tests are fast: they load and validate the pinned artefacts, they do not
fit the full benchmark.  The point is to fail loudly if anyone edits the data,
swaps the split, or breaks the loader.
"""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import src.data as data_module
from src.data import load_official

REPO_ROOT = Path(__file__).resolve().parents[1]

# Published by matbench_v0.1_dataset_metadata.json for matbench_steels.
PUBLISHED_MAD_MPA = 229.374
EXPECTED_TEST_SIZES = [62, 62, 62, 63, 63]


def test_official_task_has_the_upstream_shape():
    data = load_official()
    assert len(data.frame) == 312
    assert len(data.folds) == 5
    assert data.target_unit == "MPa"
    assert data.source == "matbench_v0.1/matbench_steels"
    assert (data.frame["yield_strength_mpa"] > 0).all()
    ids = data.frame["sample_id"].tolist()
    assert ids[0] == "mb-steels-001"
    assert ids[-1] == "mb-steels-312"
    assert len(set(ids)) == 312


def test_official_folds_partition_every_sample_exactly_once():
    data = load_official()
    test_sizes = sorted(len(test) for _, test in data.folds)
    assert test_sizes == EXPECTED_TEST_SIZES
    counts = np.zeros(len(data.frame), dtype=int)
    for train, test in data.folds:
        assert not set(train) & set(test)
        counts[test] += 1
    assert (counts == 1).all(), "every sample must be held out exactly once"


def test_official_compositions_are_normalised_atomic_fractions():
    from src.composition import parse_composition

    data = load_official()
    for formula in data.frame["composition"].head(25):
        fractions = parse_composition(formula)
        assert abs(sum(fractions.values()) - 1.0) < 1e-6
        assert all(value > 0 for value in fractions.values())


def test_mean_baseline_reproduces_the_published_matbench_mad():
    """The fold-wise mean baseline must land on MatBench's published MAD.

    This is the cross-check that the bundled bytes really are the task MatBench
    scores; a wrong dataset or a shuffled target would move this number.
    """
    data = load_official()
    y = data.frame["yield_strength_mpa"].to_numpy(dtype=float)
    fold_maes = [
        float(np.mean(np.abs(y[test] - y[train].mean()))) for train, test in data.folds
    ]
    assert abs(np.mean(fold_maes) - PUBLISHED_MAD_MPA) < 3.0


def test_checksum_guard_rejects_a_modified_dataset(tmp_path, monkeypatch):
    with gzip.open(data_module.MATBENCH_DATASET, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["data"][0][1] = payload["data"][0][1] + 1.0
    tampered = tmp_path / "tampered.json.gz"
    with gzip.open(tampered, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    monkeypatch.setattr(data_module, "MATBENCH_DATASET", tampered)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_official()


def test_fetch_script_verifies_pinned_artefacts_offline():
    result = subprocess.run(
        [sys.executable, "scripts/fetch_matbench.py", "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "5 official folds" in result.stdout
