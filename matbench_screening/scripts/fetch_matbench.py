#!/usr/bin/env python3
"""Fetch and pin the real MatBench v0.1 ``matbench_steels`` task.

This script downloads the two upstream artefacts and rewrites the bundled
copies in ``data/``:

``data/matbench_steels.json.gz``
    The dataset exactly as served by the Materials Project
    (composition formula strings -> yield strength in MPa).

``data/matbench_steels_folds.json``
    The official five-fold split from ``matbench_v0.1_validation.json``,
    normalised to ``mb-steels-NNN`` sample ids.

Run from the repository root::

    python scripts/fetch_matbench.py --check     # verify bundled copies only
    python scripts/fetch_matbench.py --update    # re-download and re-pin

``--check`` is what CI uses: it needs no network and fails loudly if the
committed data drifts from its recorded checksum.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

DATASET_URL = "https://ml.materialsproject.org/projects/matbench_steels.json.gz"
FOLDS_URL = (
    "https://raw.githubusercontent.com/materialsproject/matbench/main/"
    "matbench/matbench_v0.1_validation.json"
)
TASK = "matbench_steels"
DATASET_PATH = DATA_DIR / "matbench_steels.json.gz"
DATASET_SHA = DATA_DIR / "matbench_steels.sha256"
FOLDS_PATH = DATA_DIR / "matbench_steels_folds.json"
FOLDS_SHA = DATA_DIR / "matbench_steels_folds.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_lf(path: Path, text: str) -> None:
    """Write text with LF endings only.

    The pinned checksum is computed over the bytes that land in git, and
    ``.gitattributes`` forces ``eol=lf``; writing CRLF here would hash a
    different byte string than a fresh clone checks out.
    """
    path.write_bytes(text.encode("utf-8"))


def _download(url: str, timeout: float = 120.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "c04-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def build_folds(raw_validation: bytes) -> dict:
    """Extract the official split for one task and normalise it."""
    payload = json.loads(raw_validation)["splits"][TASK]
    folds = []
    for key in sorted(payload):
        split = payload[key]
        folds.append(
            {
                "fold": int(key.split("_")[-1]),
                "train": sorted(split["train"]),
                "test": sorted(split["test"]),
            }
        )
    return {
        "task": TASK,
        "benchmark": "matbench_v0.1",
        "source_url": FOLDS_URL,
        "n_splits": len(folds),
        "folds": folds,
    }


def verify() -> int:
    """Verify the committed artefacts against their pinned checksums."""
    ok = True
    for path, checksum_file in (
        (DATASET_PATH, DATASET_SHA),
        (FOLDS_PATH, FOLDS_SHA),
    ):
        if not path.is_file() or not checksum_file.is_file():
            print(f"MISSING {path} or {checksum_file}")
            ok = False
            continue
        expected = checksum_file.read_text(encoding="utf-8").split()[0]
        actual = sha256(path)
        if actual != expected:
            print(f"CHECKSUM MISMATCH {path.name}: {actual} != {expected}")
            ok = False
        else:
            print(f"ok {path.name} sha256={actual[:16]}...")
    if ok:
        with gzip.open(DATASET_PATH, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        n_rows = len(payload["data"])
        folds = json.loads(FOLDS_PATH.read_text(encoding="utf-8"))
        print(f"ok {n_rows} samples, {folds['n_splits']} official folds")
        if n_rows != 312 or folds["n_splits"] != 5:
            print("unexpected dataset shape for matbench_steels")
            ok = False
    return 0 if ok else 1


def update() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading {DATASET_URL}")
    DATASET_PATH.write_bytes(_download(DATASET_URL))
    _write_lf(DATASET_SHA, sha256(DATASET_PATH) + "\n")

    print(f"downloading {FOLDS_URL}")
    folds = build_folds(_download(FOLDS_URL))
    _write_lf(FOLDS_PATH, json.dumps(folds, indent=1, sort_keys=False) + "\n")
    _write_lf(FOLDS_SHA, sha256(FOLDS_PATH) + "\n")
    print("re-pinned bundled artefacts; run --check to confirm")
    return verify()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="verify bundled data")
    group.add_argument("--update", action="store_true", help="re-download and re-pin")
    args = parser.parse_args(argv)
    return verify() if args.check else update()


if __name__ == "__main__":
    sys.exit(main())
