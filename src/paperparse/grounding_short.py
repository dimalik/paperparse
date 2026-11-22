"""Grounding of short model-proposed strings (addendum §32 / PKG-30).

The single rule for reference fields, author names, affiliations and table cells:
the minimum score and the edit budget depend on the length of the candidate, and the
grounded span is trimmed of punctuation the candidate does not start or end with.
"""

from __future__ import annotations

from rapidfuzz.distance import OSA  # adjacent transposition = 1 edit

from paperparse import grounding, textnorm
from paperparse.grounding import Grounded

__all__ = ["TRIM", "ground_short"]

TRIM = frozenset(" \t,;:.!?()[]{}\"'“”‘’*∗†‡§¶‖")

# (max squashed length, min_score for ground, max edits (None = no limit), exact only)
_TIERS: tuple[tuple[int | None, float, int | None, bool], ...] = (
    (4, 0.92, 0, True),
    (12, 0.80, 1, False),
    (30, 0.88, 2, False),
    (None, 0.92, None, False),
)


def _tier(length: int) -> tuple[float, int | None, bool]:
    for max_len, min_score, max_edits, exact_only in _TIERS:
        if max_len is None or length <= max_len:
            return min_score, max_edits, exact_only
    raise AssertionError("unreachable")


def ground_short(candidate: str, source: str) -> Grounded | None:
    """Ground a short candidate string in ``source``; None when it does not ground."""
    c = textnorm.clean_line(candidate)
    if not c:
        return None
    min_score, max_edits, exact_only = _tier(len(textnorm.squash(c)))

    g = grounding.ground(c, source, min_score=min_score)
    if g is None:
        return None
    if exact_only and not g.exact:
        return None

    start, end = g.start, g.end
    while start < end and source[start] in TRIM and source[start] != c[0]:
        start += 1
    while start < end and source[end - 1] in TRIM and source[end - 1] != c[-1]:
        end -= 1
    if start >= end:
        return None

    if not g.exact and max_edits is not None:
        d = OSA.distance(textnorm.norm_match(c, "lenient"),
                         textnorm.norm_match(source[start:end], "lenient"))
        if d > max_edits:
            return None

    return Grounded(start, end, text=source[start:end], score=g.score, exact=g.exact)
