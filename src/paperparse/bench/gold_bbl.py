"""Enrich gold references with fields parsed from the LaTeX source ``.bbl`` (DESIGN §16.2).

The ``.bbl`` is BibTeX/biblatex output shipped in the arXiv e-print. It is treated as
untrusted text: it is scanned, never executed or expanded. Every field taken from it is
validated against the HTML-derived ``GoldReference.raw`` before it enters the gold; a
field that cannot be validated stays None ("never guess").

CLI: ``python -m paperparse.bench.gold_bbl --paper ID [ID ...] | --all``
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rapidfuzz import fuzz

from paperparse.bench.schema import GoldDoc, GoldReference
from paperparse.textnorm import squash

__all__ = [
    "detex", "BblEntry", "parse_bbl", "first_author_surname", "EnrichReport",
    "enrich_references", "find_bbls", "enrich_one", "main",
]

Style = Literal["newblock", "ieee", "biblatex", "splncs", "unstructured"]

MATCH_MIN = 85.0  # partial_ratio for pairing a bbl entry with a gold reference
VALID_MIN = 92.0  # partial_ratio for accepting the bbl title against the raw text
ORDER_FRACTION = 0.8
MAX_BBL_BYTES = 5_000_000  # larger files are ignored (untrusted input)

# Same pattern as gold_html (package 10) so a reset reproduces its baseline year.
# A year is not part of a longer number or of an identifier such as arXiv:1905.01969.
_YEAR = re.compile(r"(?<![\d.:/])(?:19|20)\d{2}(?!\d|[.:/]\d)")
# Same as gold_html's reference year (letter suffix kept: "2019a").
_YEAR_SUFFIXED = re.compile(r"(?<![\d.:/])(?:19|20)\d{2}[a-z]?(?!\d|[.:/]\d)")
_MARKERS = re.compile("[\ufff9-\ufffc]")

# ------------------------------------------------------------------ detex

_ACCENTS: dict[str, str] = {
    "'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303",
    "=": "\u0304", ".": "\u0307", "u": "\u0306", "v": "\u030c", "H": "\u030b",
    "c": "\u0327", "k": "\u0328", "r": "\u030a", "d": "\u0323", "b": "\u0331",
    "t": "\u0361",
}
_LETTERS: dict[str, str] = {
    "l": "ł", "L": "Ł", "o": "ø", "O": "Ø", "ss": "ß", "ae": "æ", "AE": "Æ",
    "oe": "œ", "OE": "Œ", "aa": "å", "AA": "Å", "i": "ı", "j": "ȷ", "SS": "SS",
    "dh": "ð", "DH": "Ð", "th": "þ", "TH": "Þ", "ng": "ŋ", "NG": "Ŋ", "DJ": "Đ", "dj": "đ",
}
_SYMBOLS: dict[str, str] = {
    "ldots": "...", "dots": "...", "textellipsis": "...", "textendash": "–",
    "textemdash": "—", "S": "§", "P": "¶", "copyright": "©", "textregistered": "®",
    "texttrademark": "™", "textquotesingle": "'", "textquotedblleft": "“",
    "textquotedblright": "”", "textquoteleft": "‘", "textquoteright": "’",
    "textasciitilde": "~", "textbackslash": "\\", "textbar": "|", "textless": "<",
    "textgreater": ">", "textunderscore": "_", "textasciicircum": "^", "&": "&",
    "%": "%", "_": "_", "$": "$", "#": "#", "{": "{", "}": "}",
    "\\": " ", " ": " ", ",": " ", ";": " ", ":": " ", ">": " ", "!": "", "-": "",
    "@": "", "/": "", "\n": " ", "\t": " ", "\r": " ",
}
# Commands whose FIRST brace argument is dropped (the second one is kept as text).
_DROP_FIRST_ARG = {"href", "bibinfo", "BIBforeignlanguage", "bibfield"}
# Commands dropped together with their one brace argument.
_DROP_ARG = {"hspace", "vspace", "label", "bibitemdeclare", "urlstyle", "bibAnnoteFile",
             "bibAnnote", "providecommand", "newcommand", "renewcommand", "csname"}
# Commands followed by a TeX dimension/number that is dropped.
_DROP_NUMBER = {"penalty", "hskip", "vskip", "kern", "hyphenpenalty", "linebreak"}
_DIMEN = re.compile(r"\s*-?[\d.]+\s*(?:pt|em|ex|mm|cm|in|bp|sp|mu)?(?:\s*plus\s*-?[\d.]+\s*\w*)?"
                    r"(?:\s*minus\s*-?[\d.]+\s*\w*)?")


def _strip_comments(s: str) -> str:
    """Drop ``%`` comments (an unescaped ``%`` up to and including the newline and the
    next line's leading blanks, as TeX does)."""
    return re.sub(r"(?<!\\)%[^\n]*(?:\n[ \t]*)?", "", s)


def _read_group(s: str, i: int) -> tuple[str, int]:
    """``s[i] == '{'``: return (content, index after the matching ``}``). Unbalanced input
    returns the rest of the string."""
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\n\r":
        i += 1
    return i


def _read_command(s: str, i: int) -> tuple[str, int]:
    """``s[i] == '\\'``: return (command name, index after it)."""
    j = i + 1
    if j >= len(s):
        return "", j
    if s[j].isascii() and s[j].isalpha():
        k = j
        while k < len(s) and s[k].isascii() and s[k].isalpha():
            k += 1
        return s[j:k], k
    return s[j], j + 1


def _accent_base(s: str, i: int) -> tuple[str, int]:
    """Read the argument of an accent command at ``i``: ``{x}``, ``\\i`` or a single char."""
    i = _skip_ws(s, i) if i < len(s) and s[i] in " \t\n" else i
    if i >= len(s):
        return "", i
    if s[i] == "{":
        content, j = _read_group(s, i)
        return _detex(content), j
    if s[i] == "\\":
        name, j = _read_command(s, i)
        return _LETTERS.get(name, ""), j
    return s[i], i + 1


def _apply_accent(base: str, mark: str) -> str:
    if not base:
        return ""
    head = {"ı": "i", "ȷ": "j"}.get(base[0], base[0])
    return unicodedata.normalize("NFC", head + mark) + base[1:]


def _detex(s: str) -> str:
    out: list[str] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            name, j = _read_command(s, i)
            if name in _ACCENTS:
                base, j = _accent_base(s, j)
                out.append(_apply_accent(base, _ACCENTS[name]))
            elif name in _LETTERS:
                out.append(_LETTERS[name])
                if s[i + 1:i + 2].isalpha():
                    j = _skip_ws(s, j)  # TeX swallows the space after a control word
            elif name in _SYMBOLS:
                out.append(_SYMBOLS[name])
            elif name in _DROP_FIRST_ARG:
                k = _skip_ws(s, j)
                if k < n and s[k] == "{":
                    _, j = _read_group(s, k)
            elif name in _DROP_ARG:
                k = _skip_ws(s, j)
                if k < n and s[k] == "{":
                    _, j = _read_group(s, k)
            elif name in _DROP_NUMBER:
                m = _DIMEN.match(s, j)
                if m:
                    j = m.end()
                out.append(" ")
            elif name == "newblock":
                out.append(" ")
            # Any other command (formatting such as \emph, \textit, \em, \url, \natexlab,
            # \mbox, \BIBentryALTinterwordspacing, unknown macros) is dropped; its brace
            # argument, if any, survives as text when the braces are removed below.
            i = j
            continue
        if c in "{}$":
            i += 1
            continue
        if c == "~":
            out.append(" ")
            i += 1
            continue
        if s.startswith("``", i):
            out.append("“")
            i += 2
            continue
        if s.startswith("''", i):
            out.append("”")
            i += 2
            continue
        if s.startswith("---", i):
            out.append("—")
            i += 3
            continue
        if s.startswith("--", i):
            out.append("–")
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def detex(s: str) -> str:
    """LaTeX fragment -> plain Unicode text (comments stripped, accents resolved,
    formatting commands dropped keeping their argument, braces removed, ``~`` -> space,
    whitespace collapsed)."""
    text = unicodedata.normalize("NFC", _detex(_strip_comments(s)))
    return " ".join(text.split())


# ------------------------------------------------------------------ surnames

_PARTICLES = {
    "van", "von", "der", "den", "de", "del", "della", "di", "da", "dos", "das", "du", "la",
    "le", "ten", "ter", "zu", "af", "al", "el", "bin", "ibn", "st.", "y", "vander", "vom",
}
_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
_INITIAL = re.compile(r"^(?:[A-ZÀ-ÞŁØ][a-z]?\.?)(?:-?[A-ZÀ-ÞŁØ][a-z]?\.?)*$")
_ET_AL = re.compile(r"\bet\.?\s*al\b\.?|\band others\b|\bothers\b", re.IGNORECASE)


# One initial token: "K", "K.", "Th.", "J.-P." (a dot-less two-letter token like "He" is a
# name, not an initial).
_INITIAL_TOK = re.compile(r"^[A-ZÀ-ÞŁØ](?:[a-z]?\.)?(?:-[A-ZÀ-ÞŁØ](?:[a-z]?\.)?)*$")


def _is_initials(chunk: str) -> bool:
    toks = chunk.split()
    return bool(toks) and all(_INITIAL_TOK.match(t) or t.lower() in _PARTICLES
                              for t in toks) and any("." in t or len(t) == 1 for t in toks)


def first_author_surname(authors_text: str) -> str | None:
    """First author's surname from a (detexed) author list.

    The first author runs up to the first ``,`` or `` and ``. In "Surname, F." form the
    whole first chunk is the surname; otherwise it is the last token with any preceding
    lowercase particles ("van der") attached. "et al." is stripped.
    """
    text = _ET_AL.sub(" ", authors_text)
    text = re.sub(r"\((?:eds?|editors?)\.?\)", " ", text, flags=re.IGNORECASE)
    text = " ".join(text.split()).strip(" .,;:")
    if not text:
        return None
    chunks = [c.strip(" .;:") for c in re.split(r",|\band\b|&", text)]
    chunks = [c for c in chunks if c]
    if not chunks:
        return None
    first = chunks[0]
    toks = first.split()
    if len(toks) > 1:
        toks = [t for t in toks if t.lower() not in _SUFFIXES]
    # the last token is never a particle ("Quoc Le", "Yilun Du"), and a capitalized given
    # name that happens to spell a particle ("Da Li") is not one either
    nonparticle = [t for k, t in enumerate(toks)
                   if k == len(toks) - 1 or t not in _PARTICLES]
    surname_form = len(chunks) > 1 and (len(nonparticle) <= 1 or _is_initials(chunks[1]))
    if surname_form:
        surname = " ".join(toks)
    else:
        k = len(toks) - 1
        while k > 0 and toks[k - 1] in _PARTICLES:  # lowercase particles only
            k -= 1
        surname = " ".join(toks[k:])
    surname = surname.strip(" .,;:")
    if not surname or _INITIAL.match(surname) and "." in surname:
        return None
    return surname


# ------------------------------------------------------------------ parsing

@dataclass
class BblEntry:
    key: str
    label: str
    authors_text: str
    title: str | None
    rest: str
    year: str | None
    style: Style
    first_author_surname: str | None = None


def _clean_title(t: str) -> str | None:
    t = detex(t)
    t = re.sub(r",\s*(?:19|20)\d{2}[a-z]?\s*\.?$", "", t)  # misc entries: "Title, 2017."
    t = t.strip(" .,;:“”\"")
    return t or None


def _last_year(s: str) -> str | None:
    ys = _YEAR.findall(s)
    return ys[-1] if ys else None


def _read_bracket(s: str, i: int) -> tuple[str, int]:
    """``s[i] == '['``: read to the matching ``]`` outside braces."""
    depth = 0
    j = i + 1
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "]" and depth <= 0:
            return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


_BIBITEM = re.compile(r"\\bibitem(?![A-Za-z])")
_END_BIB = re.compile(r"\\end\s*\{thebibliography\}")
_IEEE_TITLE = re.compile(r"``(.+?)''", re.DOTALL)


# splncs / Springer: "Surname, I., Other, J.: Title of the work. In: Venue. pp. 1--9 (2012)"
# or "...: Title of the work (2014), arXiv:1411.5752".
_SPLNCS_AUTHORS = re.compile(r"^(?P<a>[^:]{2,}?[A-ZÀ-ÞŁØ][a-z]?\.(?:-?[A-ZÀ-ÞŁØ][a-z]?\.)*)"
                             r"(?:,? et al\.)?:\s+(?P<r>.+)$", re.DOTALL)
_SPLNCS_TITLE_END = re.compile(r"\.\s+(?=In:|[A-Z(\\]|$)|\.$|\s+\((?:19|20)\d{2}[a-z]?\)")


def _splncs(body: str) -> tuple[str, str, str] | None:
    """(authors, title, rest) of a splncs-style entry, or None."""
    m = _SPLNCS_AUTHORS.match(body.strip())
    if m is None:
        return None
    authors, rest = m.group("a").strip(), m.group("r").strip()
    if not re.search(r",\s*[A-ZÀ-ÞŁØ][a-z]?\.", authors):  # needs "Surname, I." form
        return None
    e = _SPLNCS_TITLE_END.search(rest)
    if e is None:
        return None
    title = _clean_title(rest[:e.start()])
    if not title or len(title.split()) < 2:
        return None
    return authors, title, rest[e.start():].strip(" .,")


def _parse_bibitems(text: str) -> list[BblEntry]:
    out: list[BblEntry] = []
    starts = [m.start() for m in _BIBITEM.finditer(text)]
    for n_item, st in enumerate(starts):
        end = starts[n_item + 1] if n_item + 1 < len(starts) else len(text)
        m_end = _END_BIB.search(text, st, end)
        if m_end:
            end = m_end.start()
        i = _skip_ws(text, st + len("\\bibitem"))
        label = ""
        if i < end and text[i] == "[":
            raw_label, i = _read_bracket(text, i)
            label = detex(raw_label)
            i = _skip_ws(text, i)
        key = ""
        if i < end and text[i] == "{":
            key_raw, i = _read_group(text, i)
            key = key_raw.strip()
        body = text[i:end]
        year = _last_year(detex(body))
        parts = re.split(r"\\newblock(?![A-Za-z])", body)
        title: str | None
        if len(parts) > 1:
            style: Style = "newblock"
            authors_raw, title_raw, rest_raw = parts[0], parts[1], " ".join(parts[2:])
            title = _clean_title(title_raw)
            authors = detex(authors_raw)
            rest = detex(rest_raw)
        elif (m := _IEEE_TITLE.search(body)) is not None:
            style = "ieee"
            title = _clean_title(m.group(1))
            authors = detex(body[:m.start()]).rstrip(" ,")
            rest = detex(body[m.end():]).lstrip(" ,")
        elif (sp := _splncs(detex(body))) is not None:
            style = "splncs"
            authors, title, rest = sp
        else:
            style = "unstructured"
            title = None
            authors = detex(body)
            rest = ""
        out.append(BblEntry(key=key, label=label, authors_text=authors, title=title,
                            rest=rest, year=year, style=style,
                            first_author_surname=first_author_surname(authors)))
    return out


_ENTRY = re.compile(r"\\entry\s*\{([^}]*)\}\s*\{([^}]*)\}")
_ENDENTRY = re.compile(r"\\endentry(?![A-Za-z])")


def _biblatex_field(body: str, name: str) -> str | None:
    for m in re.finditer(r"\\field\s*\{" + re.escape(name) + r"\}\s*", body):
        if m.end() < len(body) and body[m.end()] == "{":
            return _read_group(body, m.end())[0]
    return None


def _name_part(record: str, part: str) -> str | None:
    m = re.search(r"(?<![A-Za-z])" + part + r"\s*=\s*", record)
    if not m or m.end() >= len(record) or record[m.end()] != "{":
        return None
    return detex(_read_group(record, m.end())[0]) or None


def _biblatex_names(body: str) -> list[tuple[str, str | None, str | None]]:
    """``\\name{author}{N}{}{ {{...family={X},given={Y}...}} ... }`` -> [(family, prefix,
    given)]."""
    m = re.search(r"\\name\s*\{author\}\s*\{[^}]*\}\s*\{[^}]*\}\s*", body)
    if not m or m.end() >= len(body) or body[m.end()] != "{":
        return []
    names_block, _ = _read_group(body, m.end())
    out = []
    i = 0
    while i < len(names_block):
        if names_block[i] == "{":
            rec, i = _read_group(names_block, i)
            fam = _name_part(rec, "family")
            if fam:
                out.append((fam, _name_part(rec, "prefix"), _name_part(rec, "given")))
        else:
            i += 1
    return out


def _parse_biblatex(text: str) -> list[BblEntry]:
    out: list[BblEntry] = []
    for m in _ENTRY.finditer(text):
        m_end = _ENDENTRY.search(text, m.end())
        body = text[m.end(): m_end.start() if m_end else len(text)]
        names = _biblatex_names(body)
        title_raw = _biblatex_field(body, "title")
        year_raw = _biblatex_field(body, "year") or _biblatex_field(body, "date")
        label = detex(_biblatex_field(body, "labelalpha") or "")
        surname = None
        if names:
            fam, prefix, _ = names[0]
            surname = f"{prefix} {fam}" if prefix else fam
        authors = ", ".join(" ".join(p for p in (g, pre, f) if p) for f, pre, g in names)
        year = _last_year(year_raw) if year_raw else None
        out.append(BblEntry(key=m.group(1).strip(), label=label, authors_text=authors,
                            title=_clean_title(title_raw) if title_raw else None,
                            rest="", year=year, style="biblatex",
                            first_author_surname=surname))
    return out


def parse_bbl(text: str) -> list[BblEntry]:
    """Parse a ``.bbl`` (thebibliography with ``\\bibitem`` or biblatex ``\\entry``)."""
    text = _strip_comments(text)
    if _ENTRY.search(text) and "\\field" in text:
        return _parse_biblatex(text)
    return _parse_bibitems(text)


# ------------------------------------------------------------------ enrichment

@dataclass
class EnrichReport:
    paper_id: str
    bbl: str | None = None  # path relative to the source dir
    bbl_entries: int = 0
    references: int = 0
    mode: Literal["order", "fuzzy", "none"] = "none"
    matched: int = 0  # gold references paired with a bbl entry
    with_title: int = 0  # paired AND validated against raw -> fields_source "bbl"
    rejected: int = 0  # paired but the title failed validation
    styles: Counter[str] = field(default_factory=Counter)
    note: str = ""

    def line(self) -> str:
        if self.note:
            return f"{self.paper_id}: {self.note}"
        st = ",".join(f"{k}={v}" for k, v in sorted(self.styles.items()))
        return (f"{self.paper_id}: bbl={self.bbl} entries={self.bbl_entries} "
                f"references={self.references} mode={self.mode} matched={self.matched} "
                f"with_title={self.with_title} rejected={self.rejected} styles[{st}]")


def _sq(s: str) -> str:
    return squash(_MARKERS.sub(" ", s))


def _score(title_sq: str, raw_sq: str) -> float:
    if not title_sq or not raw_sq:
        return 0.0
    return float(fuzz.partial_ratio(title_sq, raw_sq))


def _validated(title: str, raw: str) -> bool:
    """The .bbl title is covered by the reference raw text in the right direction:
    ``squash(title)`` is contained in ``squash(raw)``, or
    ``partial_ratio(title, raw) >= VALID_MIN`` AND the title is not longer than the raw
    text (partial_ratio is symmetric: a title that contains the whole raw text plus
    invented words would otherwise score 100). Both sides squashed."""
    t, r = _sq(title), _sq(raw)
    if not t:
        return False
    return t in r or (_score(t, r) >= VALID_MIN and len(t) <= len(r))


def find_bbls(source_dir: Path) -> list[Path]:
    """Regular ``.bbl`` files under ``source_dir``; symlinks and oversize files skipped."""
    if not source_dir.is_dir():
        return []
    root = source_dir.resolve()
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for fn in sorted(filenames):
            if not fn.lower().endswith(".bbl"):
                continue
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_BBL_BYTES:
                continue
            out.append(p)
    return out


def _read_text(p: Path) -> str:
    data = p.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _baseline(ref: GoldReference) -> GoldReference:
    """The package-10 (HTML-only) state of a reference."""
    years = _YEAR_SUFFIXED.findall(ref.raw)
    year = years[-1] if years else None
    return ref.model_copy(update={"title": None, "first_author_surname": None, "year": year,
                                  "fields_source": "html" if year else "none"})


def _year_in(year: str, raw: str) -> bool:
    return re.search(rf"(?<!\d){re.escape(year)}(?!\d)", raw) is not None


def _pair(entries: list[BblEntry], refs: list[GoldReference]
          ) -> tuple[Literal["order", "fuzzy", "none"], list[tuple[int, int]]]:
    """Return (mode, [(ref index, entry index)])."""
    t_sq = [_sq(e.title) if e.title else "" for e in entries]
    r_sq = [_sq(r.raw) for r in refs]
    if entries and len(entries) == len(refs):
        ok = sum(_score(t_sq[k], r_sq[k]) >= MATCH_MIN for k in range(len(refs)))
        if ok >= ORDER_FRACTION * len(refs):
            return "order", [(k, k) for k in range(len(refs))]
    cand: list[tuple[float, int, int, int]] = []
    for ei, t in enumerate(t_sq):
        if not t:
            continue
        for ri, r in enumerate(r_sq):
            sc = _score(t, r)
            if sc >= MATCH_MIN:
                cand.append((-sc, abs(ei - ri), ri, ei))
    cand.sort()
    used_r: set[int] = set()
    used_e: set[int] = set()
    pairs = []
    for _, _, ri, ei in cand:
        if ri in used_r or ei in used_e:
            continue
        used_r.add(ri)
        used_e.add(ei)
        pairs.append((ri, ei))
    return ("fuzzy" if pairs else "none"), sorted(pairs)


def enrich_references(gold: GoldDoc, source_dir: Path) -> EnrichReport:
    """Set ``title``/``year``/``first_author_surname`` (``fields_source="bbl"``) on the
    gold references from the best ``.bbl`` under ``source_dir``. Mutates ``gold`` in place.

    Deterministic and idempotent: references enriched by an earlier run that no longer
    validate are reset to their HTML baseline. Without a usable ``.bbl`` nothing changes.
    """
    rep = EnrichReport(paper_id=gold.paper_id, references=len(gold.references))
    parsed: list[tuple[Path, list[BblEntry]]] = []
    for p in find_bbls(source_dir):
        entries = parse_bbl(_read_text(p))
        if entries:
            parsed.append((p, entries))
    if not parsed:
        rep.note = "skipped (no .bbl)"
        return rep
    n = len(gold.references)
    path, entries = min(parsed, key=lambda pe: (abs(len(pe[1]) - n), -pe[0].stat().st_size,
                                                str(pe[0])))
    try:
        rep.bbl = str(path.relative_to(source_dir.resolve()))
    except ValueError:
        rep.bbl = path.name
    rep.bbl_entries = len(entries)
    rep.styles = Counter(e.style for e in entries)

    mode, pairs = _pair(entries, gold.references)
    rep.mode = mode
    new_refs = [_baseline(r) if r.fields_source == "bbl" else r for r in gold.references]
    for ri, ei in pairs:
        e, ref = entries[ei], new_refs[ri]
        if not e.title:
            continue
        rep.matched += 1
        if not _validated(e.title, ref.raw):
            rep.rejected += 1
            continue
        base = _baseline(ref)
        year = e.year if e.year and _year_in(e.year, ref.raw) else base.year
        surname = e.first_author_surname
        if surname and _sq(surname) not in _sq(ref.raw):
            surname = None
        new_refs[ri] = ref.model_copy(update={
            "title": e.title, "year": year, "first_author_surname": surname,
            "fields_source": "bbl"})
        rep.with_title += 1
    gold.references = new_refs
    return rep


# ------------------------------------------------------------------ CLI

def enrich_one(paper_id: str, papers_root: Path, gold_root: Path) -> EnrichReport:
    gold_path = gold_root / paper_id / "gold.json"
    if not gold_path.is_file():
        return EnrichReport(paper_id=paper_id, note="skipped (no gold.json)")
    source_dir = papers_root / paper_id / "source"
    gold = GoldDoc.model_validate_json(gold_path.read_text(encoding="utf-8"))
    rep = enrich_references(gold, source_dir)
    if rep.note:
        return rep
    GoldDoc.model_validate(gold.model_dump())  # still a valid GoldDoc
    data = gold.model_dump_json(indent=1, by_alias=True) + "\n"
    if data != gold_path.read_text(encoding="utf-8"):
        tmp = gold_path.with_suffix(".json.tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(gold_path)
    return rep


def _iter_ids(args: argparse.Namespace) -> Iterator[str]:
    if args.all:
        from paperparse.bench.manifest import load_manifest

        for entry in load_manifest(args.manifest).papers:
            yield entry.paper_id
    else:
        yield from args.paper


def main(argv: list[str] | None = None) -> int:
    from paperparse.bench.blind import (
        clear_generator_error, gold_root_for, is_blind, is_unattended, record_generator_error,
        split_map)
    from paperparse.bench.manifest import DEFAULT_MANIFEST, PAPERS_ROOT

    ap = argparse.ArgumentParser(prog="python -m paperparse.bench.gold_bbl",
                                 description="Enrich gold references from .bbl files")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--paper", nargs="+", metavar="ID")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--papers-root", type=Path, default=PAPERS_ROOT)
    ap.add_argument("--gold-root", type=Path, default=None,
                    help="default: bench/gold, bench/gold_gen for gen-split papers, "
                         "bench/gold_shadow for shadow-split papers")
    args = ap.parse_args(argv)
    rc = 0
    splits = split_map(args.manifest)
    for pid in _iter_ids(args):
        split = splits.get(pid, "dev")
        root = args.gold_root if args.gold_root is not None else gold_root_for(split)
        try:
            print(enrich_one(pid, args.papers_root, root).line())
            if is_unattended(split):
                clear_generator_error(root / pid, "gold_bbl")
        except Exception as e:  # noqa: BLE001
            if is_unattended(split):  # unattended build: the paper becomes unusable
                record_generator_error(root / pid, "gold_bbl", e)
            # blind splits: the exception class only, never content from the paper
            msg = type(e).__name__ if is_blind(split) else f"{type(e).__name__}: {e}"
            print(f"{pid}: FAILED ({msg})")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
