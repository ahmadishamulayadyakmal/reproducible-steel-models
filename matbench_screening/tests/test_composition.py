"""Parser tests: normalisation, element validation and the at%/wt% guard."""

import pytest

from src.composition import fractions_sum_to_one, parse_composition


def test_normalises_atomic_proportions():
    parsed = parse_composition("Fe0.7Cr0.2Ni0.1")
    assert parsed == pytest.approx(
        {"Fe": 0.7, "Cr": 0.2, "Ni": 0.1}, abs=1e-12
    )
    assert fractions_sum_to_one(parsed)


def test_bare_symbols_and_bare_numbers_are_relative_proportions():
    # Bare numbers are normalised relative atomic proportions, NOT wt%.
    assert parse_composition("Fe70Cr20Ni10") == pytest.approx(
        parse_composition("Fe0.7Cr0.2Ni0.1"), abs=1e-12
    )
    assert parse_composition("Fe") == {"Fe": 1.0}


def test_duplicate_elements_are_summed_before_normalisation():
    parsed = parse_composition("Fe0.25Fe0.25Cr0.50")
    assert parsed == pytest.approx({"Fe": 0.5, "Cr": 0.5}, abs=1e-12)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Fe0.5Xx0.5",       # unknown element symbol
        "fe0.5Cr0.5",       # lower-case element symbol
        "Fe-0.5Cr1.5",      # negative proportion
        "Fe0.5+Cr0.5",      # stray operator
        "Fe0.0Cr1.0",       # zero proportion
    ],
)
def test_rejects_invalid_strings(text):
    with pytest.raises((ValueError, TypeError)):
        parse_composition(text)


def test_rejects_non_string():
    with pytest.raises(TypeError):
        parse_composition(42)
