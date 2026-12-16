"""Dataset loading, integrity checks and fixed fold definitions.

Two sources are supported:

``official`` (default)
    The real MatBench v0.1 ``matbench_steels`` task: 312 experimental steels,
    chemical formula -> measured yield strength in MPa, with the official
    five-fold split.  Both artefacts are bundled in ``data/`` and pinned by
    SHA-256, so the benchmark runs offline and every reported number is
    traceable to upstream bytes.  Re-pin with ``scripts/fetch_matbench.py``.

``synthetic``
    A small, deterministic surrogate in ``data/synthetic_steels.csv``.  It is
    used only for parser/edge-case tests and smoke runs.  It is **not**
    MatBench data and must never be reported as an experimental result.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_CSV = REPO_ROOT / "data" / "synthetic_steels.csv"
BUNDLED_SHA256 = REPO_ROOT / "data" / "synthetic_steels.sha256"
MATBENCH_DATASET = REPO_ROOT / "data" / "matbench_steels.json.gz"
MATBENCH_DATASET_SHA256 = REPO_ROOT / "data" / "matbench_steels.sha256"
MATBENCH_FOLDS = REPO_ROOT / "data" / "matbench_steels_folds.json"
MATBENCH_FOLDS_SHA256 = REPO_ROOT / "data" / "matbench_steels_folds.sha256"
MATBENCH_SAMPLE_PREFIX = "mb-steels"
TARGET_COLUMN = "yield_strength_mpa"
REQUIRED_COLUMNS = ("sample_id", "composition", TARGET_COLUMN, "fold")

Fold = Tuple[List[int], List[int]]


@dataclass(frozen=True)
class BenchmarkData:
    """A loaded benchmark with fixed (non-random) fold assignments."""

    frame: pd.DataFrame
    folds: List[Fold]
    source: str
    split_label: str
    target_unit: str = "MPa"
    seed: int | None = None

    def validate(self) -> None:
        """Raise ``ValueError`` if the dataset violates its own contract."""
        for column in REQUIRED_COLUMNS:
            if column not in self.frame.columns:
                raise ValueError(f"missing required column {column!r}")
        if self.frame[list(REQUIRED_COLUMNS)].isna().any().any():
            raise ValueError("dataset contains NaN values")
        y = self.frame[TARGET_COLUMN].to_numpy(dtype=float)
        if not (y > 0).all():
            raise ValueError("yield strengths must be positive")
        n = len(self.frame)
        seen = set()
        for train, test in self.folds:
            if not train or not test:
                raise ValueError("each fold needs non-empty train and test sets")
            if set(train) & set(test):
                raise ValueError("train and test indices overlap in a fold")
            seen.update(train)
            seen.update(test)
        if seen != set(range(n)):
            raise ValueError("folds do not exactly cover the dataset")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundled() -> BenchmarkData:
    """Load the bundled synthetic surrogate and verify its checksum."""
    if not BUNDLED_CSV.is_file():
        raise FileNotFoundError(f"bundled dataset not found: {BUNDLED_CSV}")
    expected = BUNDLED_SHA256.read_text(encoding="utf-8").strip()
    actual = _sha256(BUNDLED_CSV)
    if actual != expected:
        raise ValueError(
            f"bundled dataset checksum mismatch: expected {expected}, got {actual}"
        )
    frame = pd.read_csv(BUNDLED_CSV)
    folds: List[Fold] = []
    for fold_number in sorted(frame["fold"].unique()):
        train = [int(i) for i in frame.index[frame["fold"] != fold_number]]
        test = [int(i) for i in frame.index[frame["fold"] == fold_number]]
        folds.append((train, test))
    data = BenchmarkData(
        frame=frame,
        folds=folds,
        source="synthetic-surrogate",
        split_label="fixed 5-fold (synthetic, deterministic; NOT official MatBench)",
        seed=42,
    )
    data.validate()
    return data


def _verify_pinned(path: Path, checksum_path: Path) -> str:
    """Return the SHA-256 of ``path`` after checking it against its pinfile."""
    if not path.is_file():
        raise FileNotFoundError(f"bundled artefact not found: {path}")
    if not checksum_path.is_file():
        raise FileNotFoundError(f"checksum file not found: {checksum_path}")
    expected = checksum_path.read_text(encoding="utf-8").split()[0]
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(
            f"bundled artefact checksum mismatch for {path.name}: "
            f"expected {expected}, got {actual}. "
            "Re-download with scripts/fetch_matbench.py --update."
        )
    return actual


def load_official() -> BenchmarkData:
    """Load the real MatBench v0.1 ``matbench_steels`` task, offline.

    The dataset is the upstream file byte-for-byte (see ``data/PROVENANCE.md``),
    so no ``matbench``/``matminer`` install and no network access are needed.
    Sample ids follow MatBench's own convention: row *i* (0-based) is
    ``mb-steels-{i+1:03d}``, which is exactly how MatBench assigns ids in
    ``matbench.data_ops.load``.
    """
    _verify_pinned(MATBENCH_DATASET, MATBENCH_DATASET_SHA256)
    _verify_pinned(MATBENCH_FOLDS, MATBENCH_FOLDS_SHA256)

    with gzip.open(MATBENCH_DATASET, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    columns = payload["columns"]
    if columns != ["composition", "yield strength"]:
        raise ValueError(f"unexpected MatBench columns: {columns!r}")

    rows = payload["data"]
    frame = pd.DataFrame(
        {
            "sample_id": [
                f"{MATBENCH_SAMPLE_PREFIX}-{i + 1:03d}" for i in range(len(rows))
            ],
            "composition": [row[0] for row in rows],
            TARGET_COLUMN: [float(row[1]) for row in rows],
            "fold": -1,
        }
    )

    id_to_position = {sid: pos for pos, sid in enumerate(frame["sample_id"])}
    fold_payload = json.loads(MATBENCH_FOLDS.read_text(encoding="utf-8"))
    folds: List[Fold] = []
    for entry in sorted(fold_payload["folds"], key=lambda item: item["fold"]):
        try:
            train = [id_to_position[sid] for sid in entry["train"]]
            test = [id_to_position[sid] for sid in entry["test"]]
        except KeyError as exc:  # pragma: no cover - guarded by checksum
            raise ValueError(f"fold references unknown sample id {exc}") from exc
        folds.append((train, test))
        for position in test:
            frame.iloc[position, frame.columns.get_loc("fold")] = entry["fold"]

    data = BenchmarkData(
        frame=frame,
        folds=folds,
        source="matbench_v0.1/matbench_steels",
        split_label=(
            "official MatBench v0.1 fixed 5-fold (mb-steels-001..312, "
            "pinned validation split)"
        ),
        target_unit="MPa",
        seed=None,
    )
    data.validate()
    return data


def load(source: str = "official") -> BenchmarkData:
    """Load a benchmark by source name.

    ``official`` is the real MatBench task and the default for every reported
    result; ``synthetic`` exists only for tests and offline smoke runs.
    """
    if source == "official":
        return load_official()
    if source == "synthetic":
        return load_bundled()
    raise ValueError(f"unknown data source {source!r}; use 'official' or 'synthetic'")

