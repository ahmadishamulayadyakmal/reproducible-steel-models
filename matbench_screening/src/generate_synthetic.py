"""Regenerate the bundled SYNTHETIC surrogate dataset.

Run from the repository root::

    .venv/Scripts/python -m src.generate_synthetic

The generator is fully seeded.  It produces a small composition -> yield
strength dataset with a documented linear rule-of-mixtures signal plus Gaussian
noise.  **This is not experimental data and not MatBench data.**  It exists so
that the benchmark harness and its tests are runnable offline.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
SEED = 42
N_SAMPLES = 300
NOISE_MPA = 25.0

# Coefficients are synthetic model parameters (MPa per unit atomic fraction),
# chosen only to create a learnable signal.  They are NOT literature values.
COEFFICIENTS = {
    "C": 4000.0,
    "Mn": 600.0,
    "Cr": 400.0,
    "Ni": 200.0,
    "Mo": 1500.0,
    "Si": 900.0,
    "V": 2200.0,
    "Nb": 3000.0,
}


def _composition_strings(solute: dict[str, np.ndarray]) -> list[str]:
    elements = list(solute) + ["Fe"]
    values = [solute[name] for name in solute] + [
        1.0 - sum(solute.values())
    ]
    strings = []
    for row in zip(*values):
        strings.append(
            "".join(f"{element}{value:.6f}" for element, value in zip(elements, row))
        )
    return strings


def main() -> None:
    rng = np.random.default_rng(SEED)
    solute = {
        "C": rng.uniform(0.0005, 0.012, N_SAMPLES),
        "Mn": rng.uniform(0.002, 0.020, N_SAMPLES),
        "Cr": rng.uniform(0.0, 0.18, N_SAMPLES),
        "Ni": rng.uniform(0.0, 0.12, N_SAMPLES),
        "Mo": rng.uniform(0.0, 0.030, N_SAMPLES),
        "Si": rng.uniform(0.0, 0.010, N_SAMPLES),
        "V": rng.uniform(0.0, 0.008, N_SAMPLES),
        "Nb": rng.uniform(0.0, 0.004, N_SAMPLES),
    }

    signal = np.zeros(N_SAMPLES, dtype=float)
    for element, coefficient in COEFFICIENTS.items():
        signal += coefficient * solute[element]
    strengths = np.rint(
        np.clip(150.0 + signal + rng.normal(0.0, NOISE_MPA, N_SAMPLES), 100.0, None)
    ).astype(int)

    # Deterministic, exactly balanced 5-fold assignment (no random-split headline).
    folds = np.empty(N_SAMPLES, dtype=int)
    folds[rng.permutation(N_SAMPLES)] = np.arange(N_SAMPLES) % 5

    frame = pd.DataFrame(
        {
            "sample_id": [f"SYN-{i:04d}" for i in range(1, N_SAMPLES + 1)],
            "composition": _composition_strings(solute),
            "yield_strength_mpa": strengths,
            "fold": folds,
        }
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "synthetic_steels.csv"
    frame.to_csv(csv_path, index=False, lineterminator="\n")
    (DATA_DIR / "synthetic_steels.sha256").write_text(
        hashlib.sha256(csv_path.read_bytes()).hexdigest() + "\n", encoding="utf-8"
    )

    candidates = pd.DataFrame(
        {
            "candidate_id": [f"CAND-{i:02d}" for i in range(1, 11)],
            "composition": [
                "Fe0.9900C0.0050Mn0.0050",
                "Fe0.9800C0.0080Cr0.0120",
                "Fe0.9600C0.0100Cr0.0200Ni0.0100",
                "Fe0.9500C0.0060Cr0.0300Mo0.0140",
                "Fe0.9300C0.0090Cr0.0400Ni0.0150Mo0.0060",
                "Fe0.9000C0.0120Cr0.0600Ni0.0200Mo0.0080",
                "Fe0.8800C0.0100Cr0.0800Ni0.0250V0.0050",
                "Fe0.8500C0.0110Cr0.1000Ni0.0300Mo0.0090",
                "Fe0.8320C0.0090Cr0.1200Ni0.0350Nb0.0040",
                "Fe0.7900C0.0120Cr0.1500Ni0.0400Mo0.0080",
            ],
        }
    )
    candidates.to_csv(DATA_DIR / "candidates.csv", index=False, lineterminator="\n")
    print(f"wrote {csv_path} ({len(frame)} rows) and candidates.csv")


if __name__ == "__main__":
    main()
