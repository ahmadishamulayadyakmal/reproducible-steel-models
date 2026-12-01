"""Dataset loading, integrity checks and fixed fold definitions.

Two sources are supported:

``synthetic`` (default)
    A small, deterministic, clearly-labelled surrogate dataset bundled in
    ``data/synthetic_steels.csv``.  It exists so the harness is runnable from
    a clean checkout without network access.  It is **not** MatBench data and
    must never be reported as an experimental benchmark result.

``official``
    The real MatBench v0.1 ``matbench_steels`` task with its official fixed
    folds, loaded through ``matbench``/``matminer`` when those optional
    packages and network access are available.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_CSV = REPO_ROOT / "data" / "synthetic_steels.csv"
BUNDLED_SHA256 = REPO_ROOT / "data" / "synthetic_steels.sha256"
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


def load_official() -> BenchmarkData:
    """Load MatBench v0.1 ``matbench_steels`` with its official fixed folds.

    Requires the optional ``matbench`` and ``matminer`` packages plus network
    access on first use.  Raises ``RuntimeError`` with a clear message if the
    optional infrastructure is unavailable.
    """
    try:
        from matbench.bench import MatbenchBenchmark  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Official MatBench folds need optional packages: "
            "pip install matbench matminer (and network access on first load)."
        ) from exc

    try:
        benchmark = MatbenchBenchmark(autoload=False, subset=["matbench_steels"])
        task = benchmark.matbench_steels
        task.load()
    except Exception as exc:  # network/cache failures surface here
        raise RuntimeError(f"could not load matbench_steels: {exc}") from exc

    raw = task.df
    input_column = task.metadata.input_type
    target_column = task.metadata.target
    unit = str(task.metadata.get("unit", "") or "").strip().lower()

    y = raw[target_column].astype(float).to_numpy()
    if unit in {"gpa", "gigapascal"}:
        y = y * 1000.0
    elif unit not in {"", "mpa", "megapascal"}:
        raise RuntimeError(f"unsupported target unit reported by MatBench: {unit!r}")

    frame = pd.DataFrame(
        {
            "sample_id": [str(i) for i in raw.index],
            "composition": raw[input_column].astype(str).to_numpy(),
            TARGET_COLUMN: y,
            "fold": -1,
        }
    )
    id_to_position = {sid: pos for pos, sid in enumerate(frame["sample_id"])}
    folds: List[Fold] = []
    for fold_number in task.folds:
        fold_key = task.folds_map[fold_number]
        split = task.validation[fold_key]
        train = [id_to_position[str(i)] for i in split.train]
        test = [id_to_position[str(i)] for i in split.test]
        folds.append((train, test))
        for pos in test:
            frame.iloc[pos, frame.columns.get_loc("fold")] = fold_number

    data = BenchmarkData(
        frame=frame,
        folds=folds,
        source="matbench-v0.1/matbench_steels",
        split_label="official MatBench v0.1 fixed 5 folds",
        target_unit="MPa",
        seed=None,
    )
    data.validate()
    return data


def load(source: str = "synthetic") -> BenchmarkData:
    """Load a benchmark by source name."""
    if source == "synthetic":
        return load_bundled()
    if source == "official":
        return load_official()
    raise ValueError(f"unknown data source {source!r}; use 'synthetic' or 'official'")
