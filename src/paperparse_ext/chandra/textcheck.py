"""Deterministic check of Chandra text against the PDF text layer, and diacritic repair.

Per text-bearing block: the text-layer words whose centre lies inside the block's bbox (in
extraction order, line-end hyphens joined) are compared with Chandra's text after the same
normalisation as chandra-eval/compare.py (NFKC, quotes/dashes unified, inline LaTeX flattened,
lower case). ``score`` = max(character ratio, alphanumeric-only ratio), 0-100.

Flags (``Check.flags``):
- ``low_match``           score < 90 and the text layer is trustworthy here
- ``diacritics_mismatch`` the non-ASCII letters (accented / non-Latin) of the two sides differ
- ``no_textlayer``        nothing to check against (scanned page or empty bbox): informational

Repair: when the text layer is trustworthy for the block (diacritic-folded score >= 90) and a
Chandra word differs from a text-layer word *only* in diacritics, the text-layer spelling wins
(e.g. Maltese ``izzewwigha`` -> ``iżżewwiġha``). Every replacement is recorded.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from html import unescape

import pymupdf as fitz
from bs4 import BeautifulSoup, NavigableString
from rapidfuzz import fuzz

__all__ = ["norm", "fold", "TextLayer", "Check", "check_block", "repair_html", "MATCH_MIN",
           "nonascii_letters", "compose_spacing_accents"]

MATCH_MIN = 90.0
FOLD_TRUST = 90.0

_QUOTES = {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
           "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',
           "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2010": "-", "\u2011": "-",
           "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2022": " ", "\u00b7": " ",
           "\u2026": "...", "\ufb01": "fi", "\ufb02": "fl", "\u00ad": ""}

_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
          "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "θ", "iota": "ι", "kappa": "κ",
          "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
          "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ",
          "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
          "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω", "times": "×",
          "cdot": "·", "pm": "±", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠",
          "approx": "≈", "sim": "∼", "in": "∈", "infty": "∞", "sum": "Σ", "prod": "Π",
          "rightarrow": "→", "to": "→", "leftarrow": "←", "partial": "∂", "nabla": "∇",
          "ell": "ℓ", "circ": "∘", "%": "%", "mid": "|", "ldots": "...", "dots": "...",
          "cdots": "...", "{": "{", "}": "}", "_": "_", "&": "&", "#": "#", "$": "$"}

# letters without a Unicode decomposition that still "carry" a diacritic
_STROKE = str.maketrans({"ħ": "h", "Ħ": "H", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d",
                         "Đ": "D", "ı": "i", "ŧ": "t", "Ŧ": "T", "ƀ": "b", "ɨ": "i"})
_SPACING_ACCENTS = {"¨": "\u0308", "´": "\u0301", "`": "\u0300", "ˆ": "\u0302", "˜": "\u0303",
                    "¸": "\u0327", "ˇ": "\u030c", "˚": "\u030a", "˙": "\u0307", "¯": "\u0304",
                    "˘": "\u0306", "˝": "\u030b", "^": "\u0302", "~": "\u0303"}
_SPACING_RX = re.compile("([¨´`ˆ˜ˇ˚˙¯˘˝])\\s?([A-Za-zı])")
_CEDILLA_RX = re.compile("([A-Za-z])\\s?([¸˛])")


def compose_spacing_accents(s: str) -> str:
    """LaTeX-typeset PDFs often extract 'naïve' as 'na¨ıve': compose accent + letter."""
    def rep(m):
        base = "i" if m.group(2) == "ı" else m.group(2)
        return unicodedata.normalize("NFC", base + _SPACING_ACCENTS[m.group(1)])
    s = _CEDILLA_RX.sub(lambda m: unicodedata.normalize(
        "NFC", m.group(1) + ("\u0327" if m.group(2) == "¸" else "\u0328")), s)
    return _SPACING_RX.sub(rep, s)


def latex_plain(s: str) -> str:
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|boldsymbol|bm|"
               r"operatorname|textbf|textit|emph|hat|tilde|bar|vec|overline|widehat|"
               r"widetilde|mathscr|mathfrak)\s*", "", s)
    s = re.sub(r"\\(left|right|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\([A-Za-z]+|.)", lambda m: _GREEK.get(m.group(1), " "), s)
    return s.replace("{", "").replace("}", "").replace("^", "").replace("_", "").replace("~", " ")


def norm(s: str) -> str:
    """compare.py's norm_text + lower case."""
    s = unicodedata.normalize("NFKC", unescape(s or ""))
    for k, v in _QUOTES.items():
        s = s.replace(k, v)
    s = re.sub(r"\$\$(.+?)\$\$", lambda m: latex_plain(m.group(1)), s, flags=re.S)
    s = re.sub(r"\$(.+?)\$", lambda m: latex_plain(m.group(1)), s, flags=re.S)
    s = re.sub(r"</?(sup|sub|i|b|em|strong|u)>", "", s)
    s = s.replace("*", "").replace("__", "")
    s = re.sub(r"(?m)^\s*[-*]\s+", "", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def fold(s: str) -> str:
    """Remove diacritics (incl. stroke letters such as ħ, ł)."""
    s = unicodedata.normalize("NFKD", s.translate(_STROKE))
    return "".join(c for c in s if not unicodedata.combining(c))


def nonascii_letters(s: str) -> Counter:
    s = unicodedata.normalize("NFKC", s)
    return Counter(c for c in s if ord(c) > 127 and c.isalpha())


def _alnum(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", fold(s))


# ---------------------------------------------------------------- text layer
@dataclass
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    block: int
    line: int


class TextLayer:
    """Words of one page (PDF points, top-left origin, rotation applied)."""

    def __init__(self, words: list[Word], page_chars: int, junk_chars: int):
        self.words = words
        self.page_chars = page_chars
        self.junk_chars = junk_chars

    @classmethod
    def from_page(cls, page: fitz.Page) -> TextLayer:
        rm = page.rotation_matrix
        ws = []
        for x0, y0, x1, y1, t, b, ln, _n in page.get_text("words", sort=False):
            r = fitz.Rect(x0, y0, x1, y1)
            if page.rotation:
                r = r * rm
            ws.append(Word(r.x0, r.y0, r.x1, r.y1, t, b, ln))
        txt = "".join(w.text for w in ws)
        junk = sum(1 for c in txt if c == "\ufffd" or 0xE000 <= ord(c) <= 0xF8FF) + txt.count("(cid:")
        return cls(ws, len(txt), junk)

    @property
    def usable(self) -> bool:
        return self.page_chars >= 50 and self.junk_chars <= 0.05 * self.page_chars

    def words_in(self, bbox, pad: float = 2.0) -> list[Word]:
        x0, y0, x1, y1 = bbox
        return [w for w in self.words
                if x0 - pad <= (w.x0 + w.x1) / 2 <= x1 + pad and y0 - pad <= (w.y0 + w.y1) / 2 <= y1 + pad]

    def text_in(self, bbox, pad: float = 2.0) -> str:
        return join_words(self.words_in(bbox, pad))

    def assign(self, bboxes: list, pad: float = 3.0) -> list[list[Word]]:
        """Partition the words among bboxes: each word goes to the smallest bbox that contains its
        centre; failing that, to the nearest bbox within ``pad``; else it is dropped."""
        out: list[list[Word]] = [[] for _ in bboxes]
        areas = [max(1e-6, (b[2] - b[0]) * (b[3] - b[1])) for b in bboxes]
        for w in self.words:
            cx, cy = (w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2
            inside, near, best = None, None, -pad
            for i, (x0, y0, x1, y1) in enumerate(bboxes):
                m = min(cx - x0, x1 - cx, cy - y0, y1 - cy)
                if m >= 0:
                    if inside is None or areas[i] < areas[inside]:
                        inside = i
                elif m >= best:
                    best, near = m, i
            bi = inside if inside is not None else near
            if bi is not None:
                out[bi].append(w)
        return out

    def lines_in(self, bbox, pad: float = 2.0) -> list[tuple[list[float], str]]:
        """Text lines (bbox, text) inside bbox, in extraction order."""
        groups: dict[tuple[int, int], list[Word]] = {}
        for w in self.words_in(bbox, pad):
            groups.setdefault((w.block, w.line), []).append(w)
        out = []
        for ws in groups.values():
            out.append(([min(w.x0 for w in ws), min(w.y0 for w in ws), max(w.x1 for w in ws),
                         max(w.y1 for w in ws)], " ".join(w.text for w in ws)))
        return out


def join_words(ws: list[Word], compose: bool = True) -> str:
    out: list[str] = []
    for i, w in enumerate(ws):
        t = w.text
        nxt = ws[i + 1] if i + 1 < len(ws) else None
        if out and out[-1].endswith("\x00"):
            out[-1] = out[-1][:-1] + t
            continue
        if (nxt is not None and t.endswith("-") and len(t) > 2 and t[-2].isalpha()
                and (nxt.block, nxt.line) != (w.block, w.line) and nxt.text[:1].islower()):
            out.append(t[:-1] + "\x00")
            continue
        out.append(t)
    txt = " ".join(out).replace("\x00", "")
    return unicodedata.normalize("NFKC", compose_spacing_accents(txt) if compose else txt)


# ---------------------------------------------------------------- check + repair
@dataclass
class Check:
    score: float | None
    fold_score: float | None
    flags: list[str] = field(default_factory=list)
    textlayer: str = ""
    repairs: list[dict] = field(default_factory=list)


def _score(a: str, b: str) -> float:
    na, nb = norm(a), norm(b)
    if not na and not nb:
        return 100.0
    r1 = fuzz.ratio(na, nb)
    aa, ab = _alnum(na), _alnum(nb)
    r2 = fuzz.ratio(aa, ab) if (aa or ab) else 0.0
    # Chandra's inline LaTeX vs glyph text: compare the letters-only view as well
    return max(r1, r2)


def _clean_tl_word(w: str) -> bool:
    return not any(c in _SPACING_ACCENTS for c in w) and unicodedata.normalize("NFC", w) == w


_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.U)


def alpha_count(alphabet: Counter, c: str) -> int:
    """Occurrences of letter ``c`` on the page, counted with its other case (``Ħ`` + ``ħ``)."""
    forms = {c} | {x for x in (c.lower(), c.upper()) if len(x) == 1}
    return sum(alphabet[x] for x in forms)


def _in_alphabet(w: str, alphabet: Counter, min_alpha: int) -> bool:
    return all(alpha_count(alphabet, c) >= min_alpha for c in w if ord(c) > 127)


def repair_html(html: str, tl_text: str, page_alphabet: Counter | None = None,
                min_alpha: int = 3) -> tuple[str, list[dict]]:
    """Restore accents Chandra dropped: a Chandra word in plain ASCII (outside maths) becomes the
    text-layer word that differs from it only in diacritics, when that word is unique and clean
    (no separately drawn accents) and each of its accented letters occurs >= ``min_alpha`` times
    on the page, either case counted (part of the page's alphabet, not an extraction accident).
    A Chandra word that is itself printed in the block's text layer is kept (both spellings occur).
    ``tl_text`` must be the raw extraction (no accent composition). Chandra words that already
    carry accents are never changed (text-layer encodings are the usual culprit there)."""
    tlmap: dict[str, set[str]] = {}
    tl_words = set(_WORD.findall(tl_text))
    for w in tl_words:
        if len(w) >= 2 and _clean_tl_word(w) and any(ord(c) > 127 for c in w):
            if page_alphabet is not None and not _in_alphabet(w, page_alphabet, min_alpha):
                continue
            tlmap.setdefault(fold(w), set()).add(w)
    if not tlmap:
        return html, []
    soup = BeautifulSoup(html, "html.parser")
    changes: Counter = Counter()

    def fix(m):
        w = m.group(0)
        if any(ord(c) > 127 for c in w) or w in tl_words:
            return w
        cands = tlmap.get(fold(w))
        if not cands or len(cands) != 1:
            return w
        t = next(iter(cands))
        if t != w and fold(t) == fold(w):
            changes[(w, t)] += 1
            return t
        return w

    for s in list(soup.find_all(string=True)):
        if s.find_parent("math") is not None or not isinstance(s, NavigableString):
            continue
        new = _WORD.sub(fix, str(s))
        if new != str(s):
            s.replace_with(NavigableString(new))
    if not changes:
        return html, []
    return str(soup), [{"from": a, "to": b, "count": n} for (a, b), n in changes.items()]


def page_support(chandra_text: str, page_norm: str, piece: int = 160) -> float:
    """compare.py's support_vs_textlayer, piecewise: the worst partial_ratio of ~160-char pieces
    of the block against the whole page's text layer (order- and bbox-free)."""
    t = norm(chandra_text)
    if not t or not page_norm:
        return 0.0
    pieces, cur = [], ""
    for w in t.split(" "):
        if cur and len(cur) + 1 + len(w) > piece:
            pieces.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        pieces.append(cur)
    if len(pieces) > 1 and len(pieces[-1]) < 40:
        last = pieces.pop()
        pieces[-1] += " " + last
    return min(fuzz.partial_ratio(p, page_norm) for p in pieces)


def _n_accented(w: str) -> int:
    return sum(1 for c in w if ord(c) > 127)


def prose_agrees(chandra_text: str, tl_text: str) -> bool:
    """Prose words agree although maths notation differs: >= 97 % of Chandra's words outside
    maths are in the text layer and >= 90 % of the text layer's alphabetic words are in Chandra."""
    cw = [fold(w).lower() for w in _words(_no_math(chandra_text))]
    tl_set = {fold(w).lower() for w in _words(tl_text)}
    tw = [fold(w).lower() for w in _words(tl_text) if len(w) >= 4 and w.isalpha()]
    ch_norm = fold(norm(chandra_text))
    if len(cw) < 5 or not tw:
        return False
    rec_c = sum(1 for w in cw if w in tl_set) / len(cw)
    rec_t = sum(1 for w in tw if w in ch_norm) / len(tw)
    return rec_c >= 0.97 and rec_t >= 0.90


def page_alphabet(words: list[Word]) -> Counter:
    return Counter(c for w in words for c in unicodedata.normalize("NFC", w.text) if ord(c) > 127 and c.isalpha())


def check_block(chandra_text: str, html: str, words: list[Word] | None,
                page_norm: str | None = None, alphabet: Counter | None = None) -> tuple[Check, str]:
    """Check one block against its text-layer words (None: page without a usable text layer).
    When the bbox-local match is low, the block is re-checked against the whole page text
    (``page_norm``): Chandra's bbox can be offset or the block can span columns while its text
    is right; that case gets ``bbox_offset`` instead of ``low_match``.
    Returns the check and the (possibly repaired) HTML."""
    if words is None:
        return Check(None, None, ["no_textlayer"]), html
    tl_text = join_words(words)
    if len(norm(tl_text)) < 3:
        return Check(None, None, ["no_textlayer"]), html
    fs = float(fuzz.ratio(_alnum(norm(chandra_text)), _alnum(norm(tl_text))))
    repairs: list[dict] = []
    if fs >= FOLD_TRUST and diacritic_words_differ(_no_math(chandra_text), tl_text, alphabet):
        html, repairs = repair_html(html, join_words(words, compose=False), alphabet)
        if repairs:
            from .htmlmd import to_text
            chandra_text = to_text(html)
    sc = round(_score(chandra_text, tl_text), 1)
    flags = []
    if sc < MATCH_MIN:
        if "$" in chandra_text and prose_agrees(chandra_text, tl_text):
            flags.append("maths_notation_only")
        elif page_norm and len(norm(chandra_text)) >= 12 and page_support(chandra_text, page_norm) >= 95:
            flags.append("bbox_offset")
        else:
            flags.append("low_match")
    if diacritic_words_differ(_no_math(chandra_text), tl_text, alphabet):
        flags.append("diacritics_mismatch")
    if repairs:
        flags.append("diacritics_repaired")
    return Check(sc, round(fs, 1), flags, tl_text, repairs), html


def _no_math(s: str) -> str:
    return re.sub(r"\$\$.+?\$\$|\$.+?\$", " ", s, flags=re.S)


def _words(s: str, min_len: int = 3) -> list[str]:
    return [w for w in _WORD.findall(unicodedata.normalize("NFKC", s)) if len(w) >= min_len]


def diacritic_words_differ(chandra: str, tl: str, alphabet: Counter | None = None,
                           min_alpha: int = 3) -> bool:
    """A word with accented / non-Latin letters on one side whose diacritic-folded form is on the
    other side with different letters (e.g. Chandra 'izzewwigha' vs text layer 'iżżewwiġha').
    Words of < 3 letters (maths glyphs such as 'ŷ') are ignored; with the page ``alphabet``,
    2-letter words are compared too when each non-ASCII letter of the text-layer word occurs
    >= ``min_alpha`` times on the page, either case counted (Maltese 'Ħa')."""
    if alphabet is None:
        cw, tw = set(_words(chandra)), set(_words(tl))
    else:
        cw = set(_words(chandra, 2))
        tw = {w for w in _words(tl, 2) if len(w) >= 3 or _in_alphabet(w, alphabet, min_alpha)}
    cf = {fold(w) for w in cw}
    for w in tw:
        if any(ord(c) > 127 for c in w) and w not in cw and fold(w) in cf:
            return True
    tnon = {fold(w) for w in tw if any(ord(c) > 127 for c in w)}
    for w in cw:
        # Chandra accented, text layer plain ASCII: the text layer usually lost a separately
        # drawn accent (LaTeX), so only a different accent on both sides counts
        if any(ord(c) > 127 for c in w) and w not in tw and fold(w) in tnon:
            return True
    return False
