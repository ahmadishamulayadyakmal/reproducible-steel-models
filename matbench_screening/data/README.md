# Bundled data — provenance and limitations

> **Headline data are now the real MatBench v0.1 `matbench_steels` task.**
> See `data/PROVENANCE.md`. Everything below about `synthetic_steels.csv`
> applies to the test fixture only; it is no longer the reported dataset.

## `synthetic_steels.csv` (SYNTHETIC — NOT experimental data)

**This file is a deterministic synthetic surrogate. It is not MatBench data,
not Materials Project data, and not plant data. No experimental claim is made
from it.**

It exists solely so the benchmark harness is runnable from a clean checkout
without network access. Regenerate it with:

```bash
.venv/Scripts/python -m src.generate_synthetic
```

Generator (seed `42`, 300 rows, see `src/generate_synthetic.py`):

- Atomic proportions: `C ~ U(0.0005, 0.012)`, `Mn ~ U(0.002, 0.020)`,
  `Cr ~ U(0, 0.18)`, `Ni ~ U(0, 0.12)`, `Mo ~ U(0, 0.030)`,
  `Si ~ U(0, 0.010)`, `V ~ U(0, 0.008)`, `Nb ~ U(0, 0.004)`; Fe is the
  balance. All numbers are **atomic proportions**, not wt%.
- Target (MPa): `150 + 4000*C + 600*Mn + 400*Cr + 200*Ni + 1500*Mo
  + 900*Si + 2200*V + 3000*Nb + N(0, 25 MPa)`, rounded to the nearest MPa
  and clipped at 100 MPa. Coefficients are synthetic model parameters, not
  literature strengthening constants.
- Split: exactly balanced 5-fold assignment from a seeded permutation; folds
  are fixed, never random at reporting time.
- Checksum: see `synthetic_steels.sha256` (verified on every load).

## `candidates.csv`

Ten fixed, human-readable candidate compositions used only to demonstrate
the ranked-shortlist output. They are hypothetical screening candidates, not
measured heats.

## Official data (optional)

`--source official` loads the real MatBench v0.1 `matbench_steels` task
(312 experimentally measured steel yield strengths, target in MPa) with its
official fixed folds via `matbench`/`matminer`. This requires those optional
packages and network access on first use. See `README.md` for why the official
route was not used for the headline numbers in this checkout.
