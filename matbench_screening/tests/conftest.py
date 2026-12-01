"""Make the repository root importable when pytest is invoked from elsewhere."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest  # noqa: E402

import src.benchmark as benchmark_module  # noqa: E402


@pytest.fixture(autouse=True)
def _single_gbm_config(monkeypatch):
    """Keep unit tests fast: skip the inner-CV grid, keep the real code path.

    The full grid is exercised by ``python -m src.benchmark`` itself (and in
    CI), not by every test that happens to touch ``run_benchmark``.
    """
    monkeypatch.setattr(benchmark_module, "GBM_GRID", benchmark_module.GBM_GRID[:1])
