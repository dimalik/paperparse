"""Parse-quality proxy: parsed title / abstract against arXiv's. Deterministic, no model, no I/O.

- ``fold``: NFKC; TeX accents (``\\"u``) → the letter; Greek letters, as LaTeX commands
  (``\\alpha``, ``\\varepsilon``, ``\\Omega``) or as characters (``α``, ``ϵ``, ``Ω``), → their names
  (``alpha``, ``epsilon``, ``omega``); other LaTeX commands and ``$`` removed; diacritics folded; lower
  case; non-alphanumerics → spaces; collapsed (``lit.ids.title_key`` style).
- ``title_sim``: ``difflib.SequenceMatcher`` ratio of the two folded titles (0 when either is empty).
- ``abstract_f1``: token F1 over the folded word tokens as multisets (0 when either is empty).
- ``parsed_title_abstract``: the parsed ``paper.title`` / ``paper.abstract`` by the rule of
  ``corpus.chunker.chunk_paper`` (kept equal by a test), without chunking the paper.

The output bytes of ``meta/quality.jsonl`` depend on this module: bump ``layout.QUALITY_FORMAT``
when they change.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

__all__ = ["fold", "tokens", "title_sim", "abstract_f1", "parsed_title_abstract", "DIGITS", "GREEK"]

DIGITS = 4  # rounding of both scores
_TEX_ACCENT = re.compile(r"\\[\"'`^~=.]\s*\{?\s*([A-Za-z])\s*\}?")
_TEX_CMD = re.compile(r"\\[A-Za-z]+\*?|\\.")
GREEK = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu",
         "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega")
_TEX_GREEK = re.compile(r"\\(?:var)?(" + "|".join(GREEK) + r")(?![A-Za-z])", re.I)


def _greek_name(c: str) -> str | None:
    if not ("\u0370" <= c <= "\u03ff" or "\u1f00" <= c <= "\u1fff"):
        return None
    words = unicodedata.name(c, "").lower().split()
    if "greek" not in words:
        return None
    # e.g. GREEK SMALL LETTER FINAL SIGMA, GREEK LUNATE EPSILON SYMBOL, GREEK THETA SYMBOL
    return next((w for w in words if w in GREEK), None)


def _greek_chars(s: str) -> str:
    out = []
    for c in s:
        g = _greek_name(c)
        out.append(f" {g} " if g else c)
    return "".join(out)
_ABSTRACT_HEAD = re.compile(r"^\s*abstract\s*$", re.I)  # = corpus.chunker._ABSTRACT_HEAD


def fold(text) -> str:
    s = unicodedata.normalize("NFKC", text if isinstance(text, str) else "")
    s = _TEX_ACCENT.sub(r"\1", s)
    s = _TEX_GREEK.sub(lambda m: f" {m.group(1).lower()} ", s)
    s = _TEX_CMD.sub(" ", s).replace("$", " ")
    s = _greek_chars(s)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def tokens(text) -> list[str]:
    return fold(text).split()


def title_sim(parsed, reference) -> float:
    a, b = fold(parsed), fold(reference)
    if not a or not b:
        return 0.0
    return round(SequenceMatcher(None, a, b, autojunk=False).ratio(), DIGITS)


def abstract_f1(parsed, reference) -> float:
    p, r = Counter(tokens(parsed)), Counter(tokens(reference))
    if not p or not r:
        return 0.0
    common = sum((p & r).values())
    if not common:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(r.values())
    return round(2 * prec * rec / (prec + rec), DIGITS)


def parsed_title_abstract(doc: dict) -> tuple[str, str]:
    """``(title, abstract)`` as ``corpus.chunker.chunk_paper`` sets ``paper.title`` / ``paper.abstract``."""
    blocks = [b for b in doc.get("blocks") or [] if isinstance(b, dict)]
    flow = sorted((b for b in blocks if b.get("order") is not None and not b.get("merged_into")),
                  key=lambda b: b["order"])
    title = next((b.get("text") or "" for b in flow if b.get("role") == "title"), "")
    cur_head: dict[int, object] = {}
    last = None
    for i, b in enumerate(flow):
        if b.get("role") == "heading":
            last = b.get("id")
        cur_head[i] = last
    abs_blocks = [b for b in flow if b.get("role") == "abstract"]
    if not abs_blocks:
        heads = {b.get("id") for b in flow
                 if b.get("role") == "heading" and _ABSTRACT_HEAD.match(b.get("text") or "")} - {None}
        abs_blocks = [b for i, b in enumerate(flow) if b.get("role") == "paragraph" and cur_head[i] in heads]
    abstract = "\n\n".join((b.get("md") or "").strip() for b in abs_blocks if (b.get("md") or "").strip())
    return (title if isinstance(title, str) else ""), abstract
