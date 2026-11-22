"""Snap-to-source grounding (DESIGN §5.3).

Any model-proposed string is either replaced by an exact substring of the
source (``Grounded.text == source[start:end]``) or rejected (``None``).
Callers store ``Grounded.text`` / the offsets, never the candidate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from paperparse.textnorm import Level, norm_match, norm_match_spans

__all__ = ["Grounded", "find_all", "ground", "ground_all"]

_DIGITS = re.compile(r"\d+")

_Spans = list[tuple[int, int]]


@dataclass(frozen=True)
class Grounded:
    start: int
    end: int
    text: str
    score: float
    exact: bool


def _span_to_source(spans: _Spans, ns: int, ne: int) -> tuple[int, int]:
    """Normalized half-open span [ns, ne) -> original half-open span."""
    return spans[ns][0], spans[ne - 1][1]


def _on_boundaries(spans: _Spans, ns: int, ne: int) -> bool:
    """Span does not split the expansion of a single source char/sequence."""
    if ns > 0 and spans[ns - 1][1] > spans[ns][0]:
        return False
    if ne < len(spans) and spans[ne][0] < spans[ne - 1][1]:
        return False
    return True


def _joined(a: str, b: str) -> bool:
    return a.isalnum() and b.isalnum()


def _boundary_clean(source: str, start: int, end: int, h: str, ns: int, ne: int) -> bool:
    """Match is not inside a word/number, in the source AND the normalized form.

    Source: ``source[start-1]``/``source[start]`` and ``source[end-1]``/
    ``source[end]`` are not both alphanumeric (``str.isalnum``). Normalized:
    the same test on ``h`` around ``[ns, ne)``, so that combining marks
    (``cafe\u0301s``) and U+00AD (``Li\u00adnear``) count as part of the word.
    Punctuation is a boundary ("28" grounds in "28.4").
    """
    if start > 0 and _joined(source[start - 1], source[start]):
        return False
    if end < len(source) and _joined(source[end - 1], source[end]):
        return False
    if ns > 0 and _joined(h[ns - 1], h[ns]):
        return False
    if ne < len(h) and _joined(h[ne - 1], h[ne]):
        return False
    return True


def find_all(
    needle: str,
    haystack: str,
    level: Level = "lenient",
    *,
    boundary: bool = True,
) -> list[tuple[int, int]]:
    """All non-overlapping occurrences of ``needle`` in ``haystack``.

    Matching is done on ``norm_match`` forms; offsets are into the ORIGINAL
    haystack and cover every source char consumed by the matched normalized
    chars. Matches that would split one source character's expansion are
    skipped. With ``boundary=True`` (default) only boundary-clean occurrences
    (not inside a word or number, see :func:`ground`) count; ``boundary=False``
    is for callers that search squash-form text.
    """
    n = norm_match(needle, level)
    if not n:
        return []
    h, spans = norm_match_spans(haystack, level)
    return _find_norm(n, h, spans, haystack, boundary=boundary)


def _find_norm(
    n: str,
    h: str,
    spans: _Spans,
    source: str,
    *,
    boundary: bool,
    limit: int = 0,
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    pos = 0
    while True:
        i = h.find(n, pos)
        if i < 0:
            break
        j = i + len(n)
        if _on_boundaries(spans, i, j):
            start, end = _span_to_source(spans, i, j)
            if not boundary or _boundary_clean(source, start, end, h, i, j):
                out.append((start, end))
                if limit and len(out) >= limit:
                    break
                pos = j
                continue
        pos = i + 1
    return out


def _expand_to_tokens(source: str, start: int, end: int) -> tuple[int, int]:
    # Trim whitespace the window may begin/end on, then grow outward to the
    # whitespace-token boundaries of the source.
    while start < end and source[start].isspace():
        start += 1
    while end > start and source[end - 1].isspace():
        end -= 1
    while start > 0 and not source[start - 1].isspace():
        start -= 1
    while end < len(source) and not source[end].isspace():
        end += 1
    return start, end


def _word_window_score(cn: str, h: str, ns: int, ne: int, cutoff: float) -> float | None:
    """Fuzzy window [ns, ne) of normalized ``h`` does not ground inside a word.

    After trimming whitespace off the window, an edge is *mid-word* when the
    normalized char just outside it is alphanumeric (widening would add it;
    the normalized form makes combining marks and U+00AD part of the word).
    A mid-word edge is snapped outward to the end of that alphanumeric run, and
    the window is kept only if ``fuzz.ratio`` of the candidate against the
    snapped window still reaches ``cutoff``. Returns that ratio (100.0 when
    no edge is mid-word), or ``None`` to reject. This rejects "Li" in "Linear"
    while keeping deletion typos ("transfomer" -> "transformer"), whose
    candidate-length window always ends one char short of the word.
    """
    while ns < ne and h[ns].isspace():
        ns += 1
    while ne > ns and h[ne - 1].isspace():
        ne -= 1
    if ns >= ne:
        return 100.0
    ws, we = ns, ne
    while ws > 0 and h[ws - 1].isalnum():
        ws -= 1
    while we < len(h) and h[we].isalnum():
        we += 1
    if (ws, we) == (ns, ne):
        return 100.0
    snapped = fuzz.ratio(cn, h[ws:we], score_cutoff=cutoff)
    return snapped or None


def _digits_ok(candidate: str, text: str) -> bool:
    return _DIGITS.findall(candidate) == _DIGITS.findall(text)


def ground(
    candidate: str,
    source: str,
    *,
    min_score: float = 0.92,
    level: Level = "lenient",
) -> Grounded | None:
    """Snap ``candidate`` to the best-matching substring of ``source``.

    1. Exact: first *boundary-clean* occurrence of the normalized candidate in
       the normalized source -> ``exact=True``, ``score=1.0`` (span not
       expanded; it covers every source char consumed, e.g. combining marks).
       Boundary-clean: neither end splits two alphanumerics, in the source nor
       in the normalized form ("2017" is not exact in "20171", "Li" not in
       "Linear"); punctuation is a boundary ("28" is exact in "28.4").
    2. Fuzzy: best ``rapidfuzz.fuzz.partial_ratio_alignment`` window
       (score/100), expanded outward to whitespace-token boundaries of
       ``source``. A window that starts or ends mid-word is kept only if,
       snapped to the word's edges, it still scores ``min_score`` with
       ``fuzz.ratio`` (see :func:`_word_window_score`); the reported score is
       the lower of the alignment score and that snapped score. If the
       normalized candidate is longer than the normalized source, the whole
       source is scored with ``fuzz.ratio`` instead (a partial match of a
       short source inside a long candidate is not a grounding).
    Returns ``None`` if the candidate is empty/whitespace, the score is below
    ``min_score``, the window grounds inside a word, or the digit sequences of
    candidate and grounded text differ.
    """
    if not candidate or not candidate.strip() or not source:
        return None
    cn = norm_match(candidate, level)
    if not cn:
        return None
    sn, spans = norm_match_spans(source, level)
    if not sn:
        return None

    # 1. exact normalized substring (first boundary-clean occurrence)
    for start, end in _find_norm(cn, sn, spans, source, boundary=True, limit=1):
        text = source[start:end]
        if _digits_ok(candidate, text):
            return Grounded(start, end, text, 1.0, True)
        break  # first occurrence only; fall through to fuzzy

    # 2. fuzzy
    cutoff = min_score * 100.0
    if len(cn) > len(sn):
        score = fuzz.ratio(cn, sn, score_cutoff=cutoff)
        if not score:
            return None
        ns, ne = 0, len(sn)
    else:
        al = fuzz.partial_ratio_alignment(cn, sn, score_cutoff=cutoff)
        if al is None or al.dest_end <= al.dest_start:
            return None
        score, ns, ne = al.score, al.dest_start, al.dest_end
        word = _word_window_score(cn, sn, ns, ne, cutoff)
        if word is None:
            return None
        score = min(score, word)
    start, end = _span_to_source(spans, ns, ne)
    start, end = _expand_to_tokens(source, start, end)
    if end <= start:
        return None
    text = source[start:end]
    if not _digits_ok(candidate, text):
        return None
    return Grounded(start, end, text, score / 100.0, False)


def ground_all(candidates: list[str], source: str, **kw) -> list[Grounded | None]:
    """:func:`ground` for each candidate against the same source."""
    return [ground(c, source, **kw) for c in candidates]
