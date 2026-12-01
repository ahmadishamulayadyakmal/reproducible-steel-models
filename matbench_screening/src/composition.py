"""Minimal, dependency-free parser for composition strings.

Convention
----------
Every number in a composition string is interpreted as a **relative atomic
proportion** (at. proportion) and is normalised to sum to 1.0.  A bare symbol
such as ``"Fe"`` means an atomic proportion of 1.0 for that element.

This parser deliberately does **not** convert between wt% and at%: the two
are not interchangeable for alloy screening, and silently mixing them is a
known source of spurious model performance.  Input data must already be in
atomic proportions.
"""

from __future__ import annotations

import math
import re
from typing import Dict

# All 118 IUPAC element symbols, in atomic-number order.  Kept local so the
# parser has no third-party dependency and can be used in tests/CI cheaply.
ELEMENTS: tuple[str, ...] = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
ELEMENT_SET = frozenset(ELEMENTS)

_TOKEN = r"([A-Z][a-z]?)(\d+(?:\.\d+)?|\.\d+)?"
_FULL = re.compile(r"^(?:" + _TOKEN + r")+$")
_TOKENS = re.compile(_TOKEN)


def parse_composition(text: str) -> Dict[str, float]:
    """Parse a composition string into normalised atomic fractions.

    Args:
        text: e.g. ``"Fe0.7Cr0.2Ni0.1"`` or ``"Fe70Cr20Ni10"``.  Both forms
            are relative atomic proportions; neither is a wt% input.

    Returns:
        Mapping ``element -> atomic fraction`` summing to 1.0.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if the string is empty, malformed, contains an unknown
            element symbol, or has a non-positive/zero total proportion.
    """
    if not isinstance(text, str):
        raise TypeError("composition must be a string")
    compact = "".join(text.split())
    if not compact:
        raise ValueError("empty composition string")
    if not _FULL.fullmatch(compact):
        raise ValueError(f"malformed composition string: {text!r}")

    raw: Dict[str, float] = {}
    for match in _TOKENS.finditer(compact):
        symbol = match.group(1)
        if symbol not in ELEMENT_SET:
            raise ValueError(f"unknown element symbol {symbol!r} in {text!r}")
        weight = float(match.group(2)) if match.group(2) is not None else 1.0
        if not (weight > 0) or not math.isfinite(weight):
            raise ValueError(f"invalid proportion for {symbol!r} in {text!r}")
        raw[symbol] = raw.get(symbol, 0.0) + weight

    total = sum(raw.values())
    if not (total > 0) or not math.isfinite(total):
        raise ValueError(f"non-positive total proportion in {text!r}")
    return {symbol: weight / total for symbol, weight in raw.items()}


def fractions_sum_to_one(fractions: Dict[str, float], atol: float = 1e-9) -> bool:
    """Return True if a parsed composition is normalised within ``atol``."""
    return abs(sum(fractions.values()) - 1.0) <= atol
