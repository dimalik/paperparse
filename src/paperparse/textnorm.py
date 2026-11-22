"""Text canonicalization and match normalization (DESIGN §5.1, §5.2).

Pure functions, no I/O. These functions define what "exact text" means for the
whole project:

* :func:`clean_line` / :func:`clean_line_map` — per-line canonical cleanup.
* :func:`join_lines` — canonical block text from text-layer lines (§5.1).
* :func:`norm_match` / :func:`norm_match_map` — comparison-only normalization
  (§5.2); never stored.

Every ``*_map`` function returns, for each output character, the index of the
source character that produced it. Maps are built character by character (or
per canonical-composition segment) so they stay correct through expansions such
as ``ﬁ`` -> ``fi`` or NFKC ``½`` -> ``1⁄2``: every output char produced by one
source char (or one combining sequence) maps to that source char (or to the
first char of the sequence).

Every ``*_spans`` function returns, for each output character, the half-open
source interval ``[a, b)`` of ALL source characters consumed to produce it: a
composed character covers its base plus combining marks, each expansion
character of a ligature covers the whole ligature, a whitespace run collapsed to
one space covers the run. A deleted U+00AD is attached to the interval of the
following output character (of the preceding one at the end of the string).
Other removed characters (stripped whitespace, a space removed before closing
punctuation, squash-deleted spaces and ``-``) are attached to nothing. The
source span of a normalized slice ``[i, j)`` is ``[spans[i][0], spans[j-1][1])``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Literal

__all__ = [
    "LIGATURES",
    "JoinResult",
    "Level",
    "build_lexicon",
    "clean_line",
    "clean_line_map",
    "clean_line_spans",
    "join_lines",
    "norm_match",
    "norm_match_map",
    "norm_match_spans",
    "squash",
    "tokens",
]

Level = Literal["strict", "lenient", "squash"]

LIGATURES: dict[str, str] = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬅ": "st",
    "ﬆ": "st",
}
SOFT_HYPHEN = "­"
LINE_HYPHENS = ("-", "‐")

# Lenient folds (§5.2).
_FOLD: dict[str, str] = {}
for _ch in "‘’‚′":  # ‘ ’ ‚ ′
    _FOLD[_ch] = "'"
for _ch in "“”„″":  # “ ” „ ″
    _FOLD[_ch] = '"'
for _ch in "‐‑‒–—−":  # ‐ ‑ ‒ – — −
    _FOLD[_ch] = "-"

# Punctuation before which a space is removed at the lenient level. Only
# closing/terminal marks: opening brackets and (ambiguous, folded) quotes are
# excluded so that `said "x"` keeps its space.
_CLOSING_PUNCT = frozenset(".,;:!?)]}")

# Word token for the dehyphenation lexicon (letters, internal hyphens).
_TOKEN_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_LEFT_RE = re.compile(r"([^\W\d_]+(?:-[^\W\d_]+)*)[-‐]$")
_RIGHT_RE = re.compile(r"[^\W\d_]+(?:[-‐][^\W\d_]+)*")

# Per output char: (interval_start, interval_end, producer). ``producer`` is
# the source char that produced the output char (what ``*_map`` returns); the
# interval may additionally cover attached deleted chars (U+00AD).
_Src = tuple[int, int, int]
_Pairs = tuple[list[str], list[_Src]]


# ---------------------------------------------------------------------------
# mapped primitives: operate on parallel lists (chars, source records)
# ---------------------------------------------------------------------------


def _is_segment_boundary(prev: str, ch: str, form: str) -> bool:
    """True if ``ch`` cannot compose/reorder with what precedes it."""
    if unicodedata.combining(ch):
        return False
    norm = unicodedata.normalize
    return norm(form, prev + ch) == norm(form, prev) + norm(form, ch)


def _normalize_mapped(chars: list[str], srcs: list[_Src], form: str) -> _Pairs:
    """Unicode-normalize while keeping per-output-char source records.

    The input is cut into segments that normalize independently (a starter plus
    following combining marks, or composing starter pairs such as Hangul jamo).
    A segment that normalization leaves unchanged is mapped 1:1. Otherwise every
    output char gets the interval of the whole segment; its producer is the
    segment's first source char, or the 1:1 producer when the lengths agree.
    """
    s = "".join(chars)
    if s.isascii() or unicodedata.is_normalized(form, s):
        return list(chars), list(srcs)
    out_c: list[str] = []
    out_s: list[_Src] = []
    n = len(chars)
    i = 0
    while i < n:
        j = i + 1
        while j < n and not _is_segment_boundary(chars[j - 1], chars[j], form):
            j += 1
        seg = "".join(chars[i:j])
        normed = unicodedata.normalize(form, seg)
        out_c.extend(normed)
        if normed == seg:
            out_s.extend(srcs[i:j])
        else:
            a = min(r[0] for r in srcs[i:j])
            b = max(r[1] for r in srcs[i:j])
            if len(normed) == j - i:
                out_s.extend((a, b, r[2]) for r in srcs[i:j])
            else:
                out_s.extend([(a, b, srcs[i][2])] * len(normed))
        i = j
    return out_c, out_s


def _collapse_ws_mapped(chars: list[str], srcs: list[_Src]) -> _Pairs:
    """Whitespace runs -> one ASCII space (covering the run); strip.

    The space's producer is the run's first char.
    """
    out_c: list[str] = []
    out_s: list[_Src] = []
    prev_ws = False
    for c, r in zip(chars, srcs):
        if c.isspace():
            if prev_ws:
                a, _, p = out_s[-1]
                out_s[-1] = (a, r[1], p)
            elif out_c:
                out_c.append(" ")
                out_s.append(r)
                prev_ws = True
            # leading whitespace (out_c empty) is dropped = lstrip
        else:
            out_c.append(c)
            out_s.append(r)
            prev_ws = False
    if out_c and out_c[-1] == " ":
        out_c.pop()
        out_s.pop()
    return out_c, out_s


def _clean_mapped(s: str) -> _Pairs:
    chars: list[str] = []
    srcs: list[_Src] = []
    pending: int | None = None  # start of a run of deleted U+00AD
    for j, c in enumerate(s):
        if c == SOFT_HYPHEN:
            if pending is None:
                pending = j
            continue
        a = j if pending is None else pending
        pending = None
        rep = LIGATURES.get(c)
        if rep is None:
            chars.append(c)
            srcs.append((a, j + 1, j))
        else:
            chars.extend(rep)
            srcs.extend([(a, j + 1, j)] * len(rep))
    if pending is not None and srcs:
        # trailing U+00AD: attach to the preceding output char (all output
        # chars sharing its interval, e.g. a ligature's expansion)
        last = srcs[-1]
        k = len(srcs) - 1
        while k >= 0 and srcs[k][:2] == last[:2]:
            srcs[k] = (srcs[k][0], len(s), srcs[k][2])
            k -= 1
    chars, srcs = _normalize_mapped(chars, srcs, "NFC")
    return _collapse_ws_mapped(chars, srcs)


def _fold_mapped(chars: list[str], srcs: list[_Src]) -> _Pairs:
    return [_FOLD.get(c, c) for c in chars], list(srcs)


def _producers(srcs: list[_Src]) -> list[int]:
    return [r[2] for r in srcs]


def _intervals(srcs: list[_Src]) -> list[tuple[int, int]]:
    return [(r[0], r[1]) for r in srcs]


# ---------------------------------------------------------------------------
# §5.1 per-line cleanup
# ---------------------------------------------------------------------------


def clean_line_map(s: str) -> tuple[str, list[int]]:
    """Canonical per-line cleanup with an output->source index map.

    Ligature expansion, U+00AD deletion, NFC, whitespace runs -> one space,
    strip. Nothing else (no NFKC, no quote folding, no case folding).
    """
    chars, srcs = _clean_mapped(s)
    return "".join(chars), _producers(srcs)


def clean_line_spans(s: str) -> tuple[str, list[tuple[int, int]]]:
    """:func:`clean_line` with the source interval of every output char."""
    chars, srcs = _clean_mapped(s)
    return "".join(chars), _intervals(srcs)


def clean_line(s: str) -> str:
    """Canonical per-line cleanup (see :func:`clean_line_map`)."""
    return clean_line_map(s)[0]


def tokens(s: str) -> list[str]:
    """Whitespace tokens of ``clean_line(s)``."""
    return clean_line(s).split()


def _ends_with_line_hyphen(s: str) -> bool:
    return s.endswith(LINE_HYPHENS)


def _ends_with_soft_hyphen(raw: str) -> bool:
    """Raw line ends with U+00AD, ignoring trailing whitespace."""
    return raw.rstrip().endswith(SOFT_HYPHEN)


def build_lexicon(lines: Iterable[str]) -> set[str]:
    """Casefolded word tokens of all cleaned lines (document lexicon).

    Excludes the last token of a line that ends with a hyphen (or, on the raw
    line, with U+00AD) and the first token of the (next non-empty) line that
    follows it: those are the fragments whose true form is unknown.
    """
    lex: set[str] = set()
    prev_hyphen = False
    for raw in lines:
        line = clean_line(raw)
        if not line:
            continue
        toks = _TOKEN_RE.findall(line)
        lo = 1 if prev_hyphen else 0
        hi = len(toks)
        ends_hyphen = _ends_with_line_hyphen(line) or _ends_with_soft_hyphen(raw)
        if ends_hyphen:
            hi -= 1
        for t in toks[lo:hi]:
            lex.add(t.casefold())
        prev_hyphen = ends_hyphen
    return lex


# ---------------------------------------------------------------------------
# §5.1 join
# ---------------------------------------------------------------------------


@dataclass
class JoinResult:
    """Canonical block text plus provenance maps.

    ``char_map[i]`` is ``(line_index, offset_in_raw_line)`` of the raw
    character that produced ``text[i]``, or ``None`` for an inserted joining
    space.
    """

    text: str
    line_starts: list[int] = field(default_factory=list)
    dehyph: list[int] = field(default_factory=list)
    char_map: list[tuple[int, int] | None] = field(default_factory=list)


def _is_soft_hyphen_candidate(a: str, b: str) -> bool:
    return (
        len(a) >= 2
        and a[-1] in LINE_HYPHENS
        and a[-2].isalpha()
        and bool(b)
        and b[0].islower()
    )


def _keep_hyphen(a: str, b: str, lexicon: set[str] | None) -> bool:
    if lexicon is None:
        return False
    ml = _LEFT_RE.search(a)
    mr = _RIGHT_RE.match(b)
    if ml is None or mr is None:
        return False
    left, right = ml.group(1), mr.group(0)
    head = re.split(r"[-‐]", right, maxsplit=1)[0]
    fused = f"{left}{head}".casefold()
    if head != right:
        # The fragment after the line-end hyphen is itself part of a hyphenated
        # compound ("English-" + "to-German"): the hyphen is a compound hyphen
        # unless the fused head ("Englishto") is attested in the document.
        return fused not in lexicon
    compound = f"{left}-{right}".casefold()
    return compound in lexicon and fused not in lexicon


def join_lines(lines: list[str], lexicon: set[str] | None = None) -> JoinResult:
    """Join text-layer lines into canonical block text (§5.1).

    A raw line ending with U+00AD (ignoring trailing whitespace) is joined to
    the next non-empty line with no space; the U+00AD is dropped and the join
    offset recorded in ``dehyph`` (this takes precedence over the rule below).
    Soft-hyphen candidate (cleaned A ends with ``-``/U+2010 preceded by a
    letter, cleaned B starts lowercase): joined with no space; the hyphen is
    kept iff ``left-right`` is in ``lexicon`` and ``leftright`` is not, or
    iff B's first token is itself hyphenated (``to-German``) and ``left`` fused
    with its first part is not in ``lexicon``; otherwise removed and its
    offset recorded in ``dehyph``. ``lexicon=None``
    means always remove. Other pairs are joined with exactly one space.
    Empty lines contribute nothing; their ``line_starts`` entry equals the next
    line's start (or ``len(text)`` at the end).
    """
    buf: list[str] = []
    cmap: list[tuple[int, int] | None] = []
    starts: list[int | None] = [None] * len(lines)
    dehyph: list[int] = []
    prev: str | None = None
    prev_shy = False
    for li, raw in enumerate(lines):
        cleaned, m = clean_line_map(raw)
        if not cleaned:
            continue
        if prev is not None:
            if prev_shy:
                dehyph.append(len(buf))
            elif _is_soft_hyphen_candidate(prev, cleaned):
                if not _keep_hyphen(prev, cleaned, lexicon):
                    buf.pop()
                    cmap.pop()
                    dehyph.append(len(buf))
            else:
                buf.append(" ")
                cmap.append(None)
        starts[li] = len(buf)
        buf.extend(cleaned)
        cmap.extend((li, j) for j in m)
        prev = cleaned
        prev_shy = _ends_with_soft_hyphen(raw)
    nxt = len(buf)
    for i in range(len(starts) - 1, -1, -1):
        if starts[i] is None:
            starts[i] = nxt
        else:
            nxt = starts[i]  # type: ignore[assignment]
    return JoinResult(
        text="".join(buf),
        line_starts=[int(x) for x in starts],  # type: ignore[arg-type]
        dehyph=dehyph,
        char_map=cmap,
    )


# ---------------------------------------------------------------------------
# §5.2 match normalization
# ---------------------------------------------------------------------------


def _lenient_mapped(chars: list[str], srcs: list[_Src]) -> _Pairs:
    # Fold before NFKC (NFKC would turn ″ into ′′ and ‑ into ‐) and after
    # (NFKC may yield foldable chars, e.g. from compatibility forms).
    chars, srcs = _fold_mapped(chars, srcs)
    chars, srcs = _normalize_mapped(chars, srcs, "NFKC")
    chars, srcs = _fold_mapped(chars, srcs)
    chars, srcs = _collapse_ws_mapped(chars, srcs)
    out_c: list[str] = []
    out_s: list[_Src] = []
    for c, r in zip(chars, srcs):
        if c in _CLOSING_PUNCT and out_c and out_c[-1] == " ":
            out_c.pop()
            out_s.pop()
        folded = c.casefold()
        out_c.extend(folded)
        out_s.extend([r] * len(folded))
    return out_c, out_s


def _norm_match_mapped(s: str, level: Level) -> _Pairs:
    if level not in ("strict", "lenient", "squash"):
        raise ValueError(f"unknown normalization level: {level!r}")
    chars, srcs = _clean_mapped(s)
    if level != "strict":
        chars, srcs = _lenient_mapped(chars, srcs)
    if level == "squash":
        keep = [k for k, c in enumerate(chars) if c != " " and c != "-"]
        chars = [chars[k] for k in keep]
        srcs = [srcs[k] for k in keep]
    return chars, srcs


def norm_match_map(s: str, level: Level) -> tuple[str, list[int]]:
    """Comparison normalization with an output->source index map (§5.2).

    * ``strict``: §5.1 per-line cleanup applied to the whole string
      (newlines are whitespace, so they collapse too).
    * ``lenient``: strict + quote/dash folding + NFKC + whitespace re-collapse
      + removal of spaces before closing punctuation (``.,;:!?)]}``) + casefold.
    * ``squash``: lenient + deletion of all spaces and ``-``.
    """
    chars, srcs = _norm_match_mapped(s, level)
    return "".join(chars), _producers(srcs)


def norm_match_spans(s: str, level: Level) -> tuple[str, list[tuple[int, int]]]:
    """:func:`norm_match` with the source interval of every output char."""
    chars, srcs = _norm_match_mapped(s, level)
    return "".join(chars), _intervals(srcs)


def norm_match(s: str, level: Level) -> str:
    """Comparison normalization (see :func:`norm_match_map`)."""
    return norm_match_map(s, level)[0]


def squash(s: str) -> str:
    """``norm_match(s, "squash")``."""
    return norm_match(s, "squash")
