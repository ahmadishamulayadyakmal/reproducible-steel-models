"""Composition representation used by the screening models.

The representation is deliberately simple and auditable: one column per
element, holding its atomic fraction (0 for absent elements).  It is a linear
mixture ("rule-of-mixtures") representation, sufficient for a baseline
screening model and free of any hidden featurisation download.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .composition import ELEMENTS, parse_composition

ELEMENT_INDEX = {symbol: i for i, symbol in enumerate(ELEMENTS)}


def composition_matrix(compositions: Iterable[str]) -> np.ndarray:
    """Return an ``(n_samples, 118)`` matrix of atomic fractions.

    Column order is ``src.composition.ELEMENTS`` (atomic-number order).  Rows
    sum to 1.0.  Unknown element symbols raise ``ValueError`` from the parser.
    """
    rows = []
    for text in compositions:
        row = np.zeros(len(ELEMENTS), dtype=float)
        for symbol, fraction in parse_composition(text).items():
            row[ELEMENT_INDEX[symbol]] = fraction
        rows.append(row)
    if not rows:
        return np.zeros((0, len(ELEMENTS)), dtype=float)
    return np.vstack(rows)
