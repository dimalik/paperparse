"""Tests for ground_short — grounding of short model-proposed strings (PKG-30)."""
from __future__ import annotations

import pytest

from paperparse.grounding_short import TRIM, ground_short

POSITIVE = [
    # (candidate, source, expected text, expected exact or None = either)
    ("Niki Parmr", "Noam Shazeer, Niki Parmar, Jakob Uszkoreit", "Niki Parmar", False),
    ("Vaswanni", "by Vaswani, A. and Shazeer, N.", "Vaswani", False),
    ("Vaswani", "Vaswani, A. and Shazeer, N.", "Vaswani", True),
    ("Jones, M.", "Jones, M., and Lee, K.", "Jones, M.", None),
    ("NIPS", "In NIPS, 2017.", "NIPS", None),
    ("2017", "In NIPS, 2017.", "2017", True),
    ("(2017)", "Smith et al. (2017) show", "(2017)", None),
    ("Google Brain", "Google Brain∗ and Google Research", "Google Brain", None),
]

NEGATIVE = [
    ("Lee", "Leo Breiman"),
    ("Li", "Linear"),
    ("Nici Parmr", "Niki Parmar"),
    ("Niki Parmar", "Nikita Palmer"),
    ("published in 2018", "published in 2017"),
    ("   ", "abc"),
    ("", "abc"),
    ("abc", ""),
    ("ACL", "ACM Press"),  # short tier: exact only
]


@pytest.mark.parametrize("cand,src,text,exact", POSITIVE)
def test_positive(cand, src, text, exact):
    g = ground_short(cand, src)
    assert g is not None
    assert g.text == text
    assert src[g.start:g.end] == g.text
    if exact is not None:
        assert g.exact is exact


@pytest.mark.parametrize("cand,src", NEGATIVE)
def test_negative(cand, src):
    assert ground_short(cand, src) is None


def test_fuzzy_span_trimmed_of_attached_punctuation():
    # ground() widens "Vaswanni" to the token "Vaswani,"; the comma is trimmed
    g = ground_short("Vaswanni", "by Vaswani, A. and Shazeer, N.")
    assert g is not None and g.text == "Vaswani" and not g.text.endswith(",")


def test_trim_keeps_punctuation_the_candidate_has():
    g = ground_short("Shazeer, N.", "by Vaswani, A. and Shazeer, N.")
    assert g is not None and g.text == "Shazeer, N."


def test_mid_tier_one_edit_allowed_two_rejected():
    src = "authors: Jakob Uszkoreit and others"
    assert ground_short("Uszkoreit", src).text == "Uszkoreit"
    g = ground_short("Uszkoreet", src)  # 1 substitution, L=9
    assert g is not None and g.text == "Uszkoreit" and not g.exact
    assert ground_short("Uszkoraet", src) is None  # 2 substitutions


def test_long_tier_no_edit_limit():
    src = "The dominant sequence transduction models are based on complex recurrent networks."
    cand = "The dominant sequence transductoin models are based on complex recurent networks"
    g = ground_short(cand, src)
    assert g is not None and not g.exact
    assert src[g.start:g.end] == g.text


def test_trim_set():
    for ch in ",;:.!?()[]{}\"'“”‘’*∗†‡§¶‖ \t":
        assert ch in TRIM
    assert "-" not in TRIM


@pytest.mark.parametrize("cand,src", [(c, s) for c, s, _, _ in POSITIVE]
                         + NEGATIVE + [("Parmar", "Niki Parmar,"), ("N.", "Shazeer, N.")])
def test_span_invariant(cand, src):
    g = ground_short(cand, src)
    if g is not None:
        assert src[g.start:g.end] == g.text and g.start < g.end


def test_transposition_counts_as_one_edit():
    src = "Ada Example and Bob Sample"
    g = ground_short("Bob Sampel", src)  # adjacent swap: OSA distance 1
    assert g is not None and g.text == "Bob Sample" and not g.exact
    assert ground_short("Bob Sxmplx", src) is None  # 2 substitutions still rejected
