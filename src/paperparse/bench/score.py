"""Score a predicted `Document` against benchmark test records (DESIGN §16.4).

``score_test(test, view)`` implements the pass semantics of every test type;
``score_document(doc, tests)`` scores a whole test file.

CLI::

    python -m paperparse.bench.score --doc document.json --tests tests.jsonl \
        [--gold gold.json] [--alignment alignment.json] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from paperparse.bench.predview import (
    Hit, PredView, lenient, lenient_eq, norm_label, norm_url,
)
from paperparse.bench.schema import BenchTest, load_tests
from paperparse.bench.tablegrid import (
    Grid, build_grid, neighbour, single_cell_rows, vertical_walk,
)
from paperparse.geometry import area, intersect
from paperparse.model import Cell, Document, Section, Table
from paperparse.textnorm import squash

__all__ = [
    "TestResult", "score_test", "score_document", "latex_tokens", "latex_sim",
    "CITATION_WINDOW", "FOOTNOTE_PREFIX", "CAPTION_PREFIX", "DISPLAY_SIM", "main",
]

CITATION_WINDOW = 60  # max chars between end of context_before and mention start
FOOTNOTE_PREFIX = 40  # squash chars of text_start compared
CAPTION_PREFIX = 40  # squash chars of caption_start compared

# PKG-20261123-139 measurement tolerances (BENCHMARK-v1 "Measurement change PKG-139").
# Each only adds ways to pass. Module-level switches, read at call time; they are set
# only by tests and attribution scripts (no config key, no environment switch).
SINGLE_CELL_ROWS = True  # M1: the column extent of a single-cell table row is not scored
STRIP_REF_MARK = True  # M3: expected table_cell texts also accepted without U+FFFA marks
DOTTED_CAPTION_LABELS = True  # M4: "Figure B.2." in the caption-start label tolerance
REF_MARK = "\ufffa"

Sub = bool | float | None


@dataclass
class TestResult:
    __test__ = False  # not a pytest class

    id: str
    type: str
    passed: bool | None
    subchecks: dict[str, Sub] = field(default_factory=dict)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _short(s: Any, n: int = 60) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


# ---------------------------------------------------------------- text tests

def _find(view: PredView, text: str, max_diffs: int) -> tuple[int, list[Hit]]:
    return view.find_fuzzy(text, max_diffs)


def _text_present(t: BenchTest, v: PredView) -> TestResult:
    dist, hits = _find(v, t.params["text"], t.max_diffs)
    ok = bool(hits)
    det = f"found {len(hits)}x" if ok else f"not found (best edit distance {dist})"
    return TestResult(t.id, t.type, ok, {}, det)


def _text_absent(t: BenchTest, v: PredView) -> TestResult:
    _, hits = _find(v, t.params["text"], t.max_diffs)
    if hits:
        return TestResult(t.id, t.type, False, {}, f"present in flow block {hits[0].block_id}")
    return TestResult(t.id, t.type, True, {}, "absent from flow")


def _region_not_flow(t: BenchTest, v: PredView) -> TestResult:
    if not v.has_usable_bboxes():
        return TestResult(t.id, t.type, None, {}, "n/a: prediction has no usable bboxes")
    box = tuple(t.params["bbox"])
    a = area(box)  # type: ignore[arg-type]
    if a <= 0:
        return TestResult(t.id, t.type, None, {}, "n/a: test bbox has zero area")
    page = t.params["page"]
    for b in v.flow:
        if b.page != page:  # only flow blocks of the test's page (addendum §27.3)
            continue
        inter = intersect(b.bbox, box)  # type: ignore[arg-type]
        if inter is not None and area(inter) / a > 0.5:
            return TestResult(t.id, t.type, False, {},
                              f"flow block {b.id} covers {area(inter) / a:.0%} of region")
    return TestResult(t.id, t.type, True, {}, "no flow block overlaps the region")


def _order(t: BenchTest, v: PredView) -> TestResult:
    """Passes when some occurrence of `before` starts before some occurrence of `after`.
    ``subchecks["ambiguous"]`` is True when either string occurs more than once."""
    _, hb = _find(v, t.params["before"], t.max_diffs)
    _, ha = _find(v, t.params["after"], t.max_diffs)
    sub: dict[str, Sub] = {"before_found": bool(hb), "after_found": bool(ha),
                           "ambiguous": len(hb) > 1 or len(ha) > 1}
    if not hb or not ha:
        missing = [k for k, h in (("before", hb), ("after", ha)) if not h]
        return TestResult(t.id, t.type, False, sub, f"not found: {', '.join(missing)}")
    first_before = min(h.flow_offset for h in hb)
    last_after = max(h.flow_offset for h in ha)
    ok = last_after > first_before
    det = "in order" if ok else (f"'after' at {last_after} precedes 'before' at "
                                 f"{first_before}")
    if sub["ambiguous"]:
        det += f" (ambiguous: before {len(hb)}x, after {len(ha)}x)"
    return TestResult(t.id, t.type, ok, sub, det)


def _in_section(t: BenchTest, v: PredView) -> TestResult:
    hits = v.find(t.params["text"])
    if not hits:
        return TestResult(t.id, t.type, False, {"text_found": False}, "text not found")
    want = t.params["section_title"]
    seen: list[str] = []
    for h in hits:
        titles = v.block_section_titles(h.block_id)
        if any(_title_eq(s, want) for s in titles):
            return TestResult(t.id, t.type, True, {"text_found": True},
                              f"block {h.block_id} in section")
        seen.extend(titles)
    return TestResult(t.id, t.type, False, {"text_found": True},
                      f"sections seen: {_short(seen)}")


# ---------------------------------------------------------------- headings

# A printed section label at the start of a title, followed by whitespace. The gold keeps
# label and title apart; a PDF prints them together and a parser may keep the label in
# the title. Forms, in order: a section number ("3", "3.1.", "A.1", "A.", "IV."); an
# enumerator closed by a parenthesis ("1)", "a)"); an appendix label: the word
# "appendix" (any case) with an identifier (capital letter, roman numeral or digits, each
# optionally with ".digits" groups) and optional ".", ":" or dash, or without identifier
# and with a mandatory ".", ":" or dash. "Appendix Proofs" (title words follow the word
# directly) is not a label.
_NUM_PREFIX = re.compile(
    r"^\s*(?:[0-9]+(?:\.[0-9]+)*\.?|[A-Z](?:\.[0-9]+)+\.?|[A-Z]\.|[IVX]+\."
    r"|[0-9]+\)|[A-Za-z]\)"
    r"|(?i:appendix)(?:\s+(?:[A-Z]|[IVXLC]+|[0-9]+)(?:\.[0-9]+)*(?:\s*[.:\-–—])?"
    r"|\s*[.:\-–—]))\s+")


def _strip_closing_punct(s: str | None) -> str | None:
    """PKG-112 (form H): trailing white space, then ONE trailing "." or ":" if present,
    then trailing white space again are removed. The gold title is the argument of the
    sectioning command; whether the printed closing punctuation ("Encoder:", "Trust.") is
    inside the argument or added by the class cannot be seen on the page."""
    if s is None:
        return None
    s = s.rstrip()
    if s[-1:] in (".", ":"):
        s = s[:-1]
    return s.rstrip()


def _title_eq(section_title: str, want: str) -> bool:
    """Lenient-equal, also after dropping a leading printed section label (number,
    enumerator, appendix label; ``_NUM_PREFIX``) on either side. Both titles are first
    compared without one closing "." or ":" (``_strip_closing_punct``, PKG-112). Used
    wherever a section title is compared with a gold title (``heading``, its ``parent``
    sub-check, the ``in_section`` lookup); not for table, figure, reference or citation
    strings."""
    section_title, want = _strip_closing_punct(section_title), _strip_closing_punct(want)
    if lenient_eq(section_title, want):
        return True
    a = _NUM_PREFIX.sub("", section_title, count=1)
    b = _NUM_PREFIX.sub("", want, count=1)
    return bool(a) and bool(b) and lenient_eq(a, b)


def _num_eq(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return lenient(a).rstrip(".") == lenient(b).rstrip(".")


_APPENDIX_WORD = re.compile(r"^\s*appendix\b\s*", re.IGNORECASE)


def _strip_appendix(s: str) -> str:
    return _APPENDIX_WORD.sub("", s, count=1)


def _number_ok(pred: str | None, gold: str, printed: str | None) -> bool:
    """PKG-89 `number` sub-check: the predicted number equals the gold number (LaTeX tag
    form, e.g. "II-A", "Appendix B") or the label printed on the heading line
    (`number_printed`, e.g. "A.", "B"), also after removing a leading word "Appendix"
    from either side; a heading printed without a label ("") and predicted without a
    number also counts. Tests without `number_printed` (generated before PKG-89) keep
    the old comparison with the gold number only."""
    if printed is None:
        return _num_eq(pred, gold)
    targets = [gold, printed]
    if any(_num_eq(pred, x) for x in targets):
        return True
    if pred is not None and any(_num_eq(_strip_appendix(pred), _strip_appendix(x))
                                for x in targets):
        return True
    return printed == "" and pred is None


_HEADING_SUBS = ("level", "number", "parent", "depth")
# sub-checks that choose among same-title candidates (PKG-75: `depth` does not)
_HEADING_CHOICE = ("level", "number", "parent")


def _heading_subchecks(sec: Section, p: dict[str, Any], v: PredView) -> dict[str, Sub]:
    """level: predicted level == gold LaTeX rank; depth: predicted level == gold nesting
    depth (None for tests generated before PKG-75); number (gold tag form or printed
    label, ``_number_ok``); parent (title of the predicted parent section)."""
    sub: dict[str, Sub] = dict.fromkeys(_HEADING_SUBS)
    if p.get("level") is not None:
        sub["level"] = sec.level == p["level"]
    if p.get("number") is not None:
        printed = p.get("number_printed")
        sub["number"] = _number_ok(sec.number, str(p["number"]),
                                   None if printed is None else str(printed))
    if p.get("parent_title") is not None:
        parent = v.sections.get(sec.parent) if sec.parent else None
        sub["parent"] = parent is not None and _title_eq(parent.title, p["parent_title"])
    if p.get("depth") is not None:
        sub["depth"] = sec.level == p["depth"]
    return sub


def _n_true(sub: dict[str, Sub]) -> int:
    return sum(1 for x in sub.values() if x is True)


def _heading(t: BenchTest, v: PredView) -> TestResult:
    p = t.params
    cands = [s for s in v.sections.values() if _title_eq(s.title, p["title"])]
    if not cands:
        return TestResult(t.id, t.type, False, dict.fromkeys(_HEADING_SUBS),
                          "no section with that title")
    best = max(cands, key=lambda s: _n_true(
        {k: x for k, x in _heading_subchecks(s, p, v).items() if k in _HEADING_CHOICE}))
    sub = _heading_subchecks(best, p, v)
    return TestResult(t.id, t.type, True, sub, f"section {best.id}")


# ---------------------------------------------------------------- tables

def _rows(c: Cell) -> range:
    return range(c.r, c.r + max(1, c.rs))


def _cols(c: Cell) -> range:
    return range(c.c, c.c + max(1, c.cs))


def _pred_grid(table: Table) -> Grid:
    """Span-aware grid of a predicted table (cells beyond n_rows/n_cols included).
    Raises ValueError above ``tablegrid.MAX_POSITIONS`` covered positions."""
    n_rows = max([table.n_rows] + [c.r + max(1, c.rs) for c in table.cells])
    n_cols = max([table.n_cols] + [c.c + max(1, c.cs) for c in table.cells])
    return build_grid(table.cells, n_rows, n_cols)


def _top_headings(table: Table, cell: Cell,
                  singles: dict[int, Cell] | None = None) -> list[Cell]:
    """Header cells over the cell's columns; plus (PKG-139 M1) the cell of every
    single-cell row in the header, for every column."""
    cols = set(_cols(cell))
    hr = table.header_rows
    out = [c for c in table.cells
           if c is not cell and (c.r < hr or c.is_header) and cols & set(_cols(c))]
    for r, s in sorted((singles or {}).items()):
        if s is not cell and (r < hr or s.is_header) and all(s is not c for c in out):
            out.append(s)
    return out


def _left_headings(table: Table, cell: Cell) -> list[Cell]:
    rows = set(_rows(cell))
    return [c for c in table.cells if c is not cell and c.c == 0 and rows & set(_rows(c))]


_RELATIONS = ("left", "right", "up", "down", "top_heading", "left_heading")


def _vertical(grid: Grid, cell: Cell, rel: str, want: tuple[str, ...],
              singles: dict[int, Cell]) -> bool:
    """PKG-139 M1 for up / down (see ``tablegrid.vertical_walk``). The cell of a
    single-cell row: ``neighbour`` with the cell as stored or taken at full width.
    Any other cell: the walk's stopping cell or any single-cell row cell passed on the way."""
    if any(s is cell for s in singles.values()):
        n = neighbour(grid, cell, rel)
        if n is not None and _matches(n.text, want):
            return True
        wide = Cell(r=cell.r, c=0, rs=1, cs=grid.n_cols, text=cell.text, bbox=None,
                    is_header=cell.is_header)
        n = neighbour(grid, wide, rel)
        return n is not None and n is not cell and _matches(n.text, want)
    stop, noted = vertical_walk(grid, cell, rel, singles)
    return any(x is not None and _matches(x.text, want) for x in (stop, *noted))


def _expected(s: Any) -> tuple[str, ...] | None:
    """The accepted forms of an expected text of a table_cell test: the string as stored,
    and (PKG-139 M3) the string with its U+FFFA marks removed, unless that form is empty or
    white space only. None when the test has no such expectation."""
    if s is None:
        return None
    forms = (s,)
    if STRIP_REF_MARK and isinstance(s, str) and REF_MARK in s:
        stripped = s.replace(REF_MARK, "")
        if stripped.strip():
            forms = (s, stripped)
    return forms


def _matches(text: str | None, want: tuple[str, ...] | None) -> bool:
    """`text` lenient-equals one of the accepted forms `want` (see ``_expected``)."""
    return want is not None and any(lenient_eq(text, w) for w in want)


def _cell_relations(table: Table, grid: Grid, cell: Cell, p: dict[str, Any],
                    singles: dict[int, Cell] | None = None) -> dict[str, Sub]:
    """left/right/up/down: the cell's ``tablegrid.neighbour`` in that direction has the
    expected text. top_heading / left_heading: some header cell above the cell's columns /
    some first-column cell in its rows has it. `singles` (PKG-139 M1, single-cell rows of
    the table) widens up / down / top_heading as ``_vertical`` / ``_top_headings`` say."""
    singles = singles or {}
    sub: dict[str, Sub] = {}
    for rel in _RELATIONS:
        want = _expected(p.get(rel))
        if want is None:
            continue
        if rel == "top_heading":
            sub[rel] = any(_matches(c.text, want)
                           for c in _top_headings(table, cell, singles))
        elif rel == "left_heading":
            sub[rel] = any(_matches(c.text, want) for c in _left_headings(table, cell))
        elif rel in ("up", "down") and singles:
            sub[rel] = _vertical(grid, cell, rel, want, singles)
        else:
            n = neighbour(grid, cell, rel)
            sub[rel] = n is not None and _matches(n.text, want)
    return sub


def _table_shape(t: BenchTest, v: PredView) -> TestResult:
    p = t.params
    tables = v.tables.get(norm_label(p["label"]), [])
    if not tables:
        return TestResult(t.id, t.type, False, {"n_rows": False, "n_cols": False},
                          "no table with that label")
    best = max(tables, key=lambda x: (x.n_rows == p["n_rows"]) + (x.n_cols == p["n_cols"]))
    sub: dict[str, Sub] = {"n_rows": best.n_rows == p["n_rows"],
                           "n_cols": best.n_cols == p["n_cols"]}
    ok = bool(sub["n_rows"] and sub["n_cols"])
    return TestResult(t.id, t.type, ok, sub,
                      f"{best.id}: {best.n_rows}x{best.n_cols}, want {p['n_rows']}x{p['n_cols']}")


def _table_cell(t: BenchTest, v: PredView) -> TestResult:
    p = t.params
    tables = v.tables.get(norm_label(p["label"]), [])
    if not tables:
        return TestResult(t.id, t.type, False, {"cell": False}, "no table with that label")
    best: tuple[int, Table, Cell, dict[str, Sub]] | None = None
    oversize = 0
    for tab in tables:
        try:
            grid = _pred_grid(tab)
        except ValueError:
            oversize += 1
            continue
        singles = single_cell_rows(tab.cells, grid) if SINGLE_CELL_ROWS else {}
        for c in tab.cells:
            if not _matches(c.text, _expected(p["cell"])):
                continue
            sub = _cell_relations(tab, grid, c, p, singles)
            score = _n_true(sub)
            if best is None or score > best[0]:
                best = (score, tab, c, sub)
    if best is None:
        why = f" ({oversize} oversize table(s) skipped)" if oversize else ""
        return TestResult(t.id, t.type, False, {"cell": False}, "cell text not found" + why)
    _, tab, c, sub = best
    ok = all(x is True for x in sub.values())
    failed = [k for k, x in sub.items() if x is not True]
    det = f"{tab.id} r{c.r}c{c.c}" + (f"; failed: {', '.join(failed)}" if failed else "")
    return TestResult(t.id, t.type, ok, {"cell": True, **sub}, det)


# ---------------------------------------------------------------- footnotes

def _footnote(t: BenchTest, v: PredView) -> TestResult:
    p = t.params
    want = squash(p["text_start"])[:FOOTNOTE_PREFIX]
    marker_sq = squash(p.get("marker") or "")
    prefixes = [x for x in {marker_sq} if x]
    cands = []
    for fn in v.footnotes:
        s = squash(fn.text)
        forms = [s] + [s[len(m):] for m in {*prefixes, squash(fn.marker or "")}
                       if m and s.startswith(m)]
        if any(f.startswith(want) for f in forms):
            cands.append(fn)
    ctx = p.get("context_before")
    if not cands:
        return TestResult(t.id, t.type, False,
                          {"not_in_flow": None, "marker": None, "ref_site": None},
                          "no footnote with that text")
    ctx_blocks: set[str] | None = None
    if ctx:
        ctx_blocks = set()
        for h in v.find(ctx):
            ctx_blocks.update({h.block_id, h.end_block_id})

    def subs(fn: Any) -> dict[str, Sub]:
        not_in_flow = all(bid not in v.flow_index for bid in fn.block_ids)
        sub: dict[str, Sub] = {
            "not_in_flow": not_in_flow,
            "marker": lenient_eq(fn.marker, p.get("marker")) if p.get("marker") else None,
            "ref_site": None,
        }
        if ctx_blocks is not None:
            sub["ref_site"] = any(s.block_id in ctx_blocks for s in fn.ref_sites)
        return sub

    best = max(cands, key=lambda fn: (bool(subs(fn)["not_in_flow"]), _n_true(subs(fn))))
    sub = subs(best)
    ok = bool(sub["not_in_flow"])
    det = f"{best.id}" + ("" if ok else ": footnote block is in the flow")
    return TestResult(t.id, t.type, ok, sub, det)


# ---------------------------------------------------------------- references

def _ref_count(t: BenchTest, v: PredView) -> TestResult:
    n = len(v.references)
    return TestResult(t.id, t.type, n == t.params["n"], {}, f"{n} references, want {t.params['n']}")


def _strip_end(s: str | None) -> str:
    return lenient(s).rstrip(" .,;:")


def _reference_subchecks(ref: Any, p: dict[str, Any]) -> dict[str, Sub]:
    sub: dict[str, Sub] = {"index": None, "title_field": None, "year": None,
                           "first_author": None}
    # PKG-99: the printed number when the test carries it (int: compare; null: the entry
    # kept no printed number, not evaluated); without the key, the HTML order `index`
    if "index_printed" in p:
        if p["index_printed"] is not None:
            sub["index"] = ref.index == p["index_printed"]
    elif p.get("index") is not None:
        sub["index"] = ref.index == p["index"]
    if p.get("title") is not None:
        sub["title_field"] = (ref.fields.title is not None
                              and _strip_end(ref.fields.title) == _strip_end(p["title"]))
    if p.get("year") is not None:
        sub["year"] = ref.fields.year is not None and lenient_eq(ref.fields.year, str(p["year"]))
    if p.get("first_author_surname") is not None:
        sub["first_author"] = bool(ref.fields.authors) and (
            lenient(p["first_author_surname"]) in lenient(ref.fields.authors[0]))
    return sub


def _reference(t: BenchTest, v: PredView) -> TestResult:
    p = t.params
    q = squash(p["title"])
    cands = [r for r in v.references if q and q in squash(r.raw)]
    if not cands:
        return TestResult(t.id, t.type, False,
                          {"index": None, "title_field": None, "year": None,
                           "first_author": None},
                          "no reference raw contains the title")
    best = max(cands, key=lambda r: _n_true(_reference_subchecks(r, p)))
    return TestResult(t.id, t.type, True, _reference_subchecks(best, p), f"{best.id}")


def _citation(t: BenchTest, v: PredView) -> TestResult:
    p = t.params
    hits = v.find(p["context_before"])
    if not hits:
        return TestResult(t.id, t.type, False, {"context_found": False, "mention": False},
                          "context_before not found")
    titles = [squash(x) for x in p["ref_titles"]]
    near = False
    for h in hits:
        for m in v.citations.get(h.end_block_id, []):
            gap = m.start - h.end_offset
            if not 0 <= gap <= CITATION_WINDOW:
                continue
            near = True
            raws = [squash(v.ref_by_id[r].raw) for r in m.ref_ids if r in v.ref_by_id]
            if all(any(tt in raw for raw in raws) for tt in titles):
                return TestResult(t.id, t.type, True,
                                  {"context_found": True, "mention": True, "refs": True},
                                  f"mention {m.id}")
    if near:
        return TestResult(t.id, t.type, False,
                          {"context_found": True, "mention": True, "refs": False},
                          "mention found but its references do not match the titles")
    return TestResult(t.id, t.type, False, {"context_found": True, "mention": False},
                      "no citation mention within 60 chars after the context")


# ---------------------------------------------------------------- equations

_LATEX_DROP = re.compile(r"\\left(?![A-Za-z])|\\right(?![A-Za-z])|\\[,!;]|\s+")
_LATEX_UNIFY = re.compile(r"\\(?:text|operatorname)(?![A-Za-z])")
_LATEX_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|.", re.S)


def latex_tokens(s: str) -> list[str]:
    s = _LATEX_UNIFY.sub(r"\\mathrm", s)
    s = _LATEX_DROP.sub("", s)
    return _LATEX_TOKEN.findall(s)


def latex_sim(a: str | None, b: str | None) -> float:
    """Token-level normalized Levenshtein similarity (0.0 when either side is None)."""
    if a is None or b is None:
        return 0.0
    ta, tb = latex_tokens(a), latex_tokens(b)
    if not ta and not tb:
        return 1.0
    return float(Levenshtein.normalized_similarity(ta, tb))


def eq_number(s: str | None) -> str:
    return re.sub(r"[\s()\[\]]", "", s or "").casefold()


DISPLAY_SIM = 0.70  # PKG-111: fixed before any count; not tuned


def _display_subchecks(v: PredView, latex: Any) -> dict[str, Sub]:
    """PKG-111 sub-checks of an `equation` test whose gold has `latex` (else none).

    ``display``: some predicted equation, numbered or not, has ``latex_sim`` ≥
    DISPLAY_SIM with the gold LaTeX. ``display_numbered`` (only when ``display``): the
    predicted equation of highest similarity (first in document order on a tie) has a
    number. They say how a failing test fails: no display (F1), display without number
    (F2), display with another number (F3). Pass state does not depend on them."""
    if latex is None:
        return {}
    best_i, best = -1, -1.0
    for i, e in enumerate(v.doc.equations):
        s = latex_sim(e.latex, latex)
        if s > best:
            best_i, best = i, s
    if best_i < 0 or best < DISPLAY_SIM:
        return {"display": False}
    return {"display": True, "display_numbered": v.doc.equations[best_i].number is not None}


def _equation(t: BenchTest, v: PredView) -> TestResult:
    p = t.params
    want = eq_number(str(p["number"]))
    cands = [e for e in v.doc.equations if e.number is not None and eq_number(e.number) == want]
    disp = _display_subchecks(v, p.get("latex"))
    if not cands:
        return TestResult(t.id, t.type, False, {"latex_sim": None, **disp},
                          f"no equation numbered {p['number']}")
    sim: float | None = None
    if p.get("latex") is not None:
        sim = max(latex_sim(e.latex, p["latex"]) for e in cands)
    return TestResult(t.id, t.type, True, {"latex_sim": sim, **disp}, f"{cands[0].id}")


# ---------------------------------------------------------------- figures

_CAPTION_LABEL = re.compile(r"^(?:figure|fig\.?|table|tab\.?)\s*[0-9a-z]+[.:]?\s*")
_CAPTION_LABEL_DOTTED = re.compile(
    r"^(?:figure|fig\.?|table|tab\.?)\s*[0-9a-z]+(?:\.[0-9]+)+[.:]?\s*")


def _caption_starts(caption: str, label: str, start: str) -> bool:
    """`caption` starts with the first CAPTION_PREFIX squash characters of `start`
    (a leading "Figure 3:" label in the predicted caption is tolerated)."""
    cap, want = squash(caption), squash(start)[:CAPTION_PREFIX]
    if not want:
        return True
    if cap.startswith(want):
        return True
    # tolerate a leading label ("Figure 3:" / "Fig. 3.") in the predicted caption; then
    # (PKG-139 M4) a dotted label id ("Figure B.2.", "Table A.1:")
    for rx in (_CAPTION_LABEL, _CAPTION_LABEL_DOTTED) if DOTTED_CAPTION_LABELS else (
            _CAPTION_LABEL,):
        m = rx.match(lenient(caption))
        if m and squash(lenient(caption)[m.end():]).startswith(want):
            return True
    return False


def _figure(t: BenchTest, v: PredView) -> TestResult:
    """A Figure with the label exists on the test's page and its caption starts with
    `caption_start`. Figure boxes are not scored (addendum P11, §27.2)."""
    p = t.params
    figs = v.figures.get(norm_label(p["label"]), [])
    sub: dict[str, Sub] = {"page": None, "caption": None}
    if not figs:
        return TestResult(t.id, t.type, False, sub, "no figure with that label")

    def score(f: Any) -> tuple[bool, bool]:
        page_ok = t.page is None or f.page == t.page
        return page_ok, _caption_starts(f.caption_text, p["label"], p["caption_start"])

    best = max(figs, key=score)
    page_ok, cap_ok = score(best)
    sub["page"] = page_ok
    sub["caption"] = cap_ok
    bad = [k for k in ("page", "caption") if not sub[k]]
    return TestResult(t.id, t.type, page_ok and cap_ok, sub,
                      f"{best.id}" + (f"; failed: {', '.join(bad)}" if bad else ""))


# ---------------------------------------------------------------- urls, metadata

def _url(t: BenchTest, v: PredView) -> TestResult:
    u = norm_url(t.params["url"])
    ok = u in v.urls
    return TestResult(t.id, t.type, ok, {}, "found" if ok else f"{u} not in links/resources")


def _metadata_title(t: BenchTest, v: PredView) -> TestResult:
    got = v.doc.metadata.title
    ok = lenient_eq(got, t.params["title"])
    return TestResult(t.id, t.type, ok, {}, f"predicted: {_short(got)}")


def _metadata_authors(t: BenchTest, v: PredView) -> TestResult:
    got = [a.name for a in v.doc.metadata.authors]
    want = list(t.params["names"])
    ok = len(got) == len(want) and all(lenient_eq(a, b) for a, b in zip(got, want))
    return TestResult(t.id, t.type, ok, {}, f"predicted: {_short(got, 100)}")


def _metadata_email(t: BenchTest, v: PredView) -> TestResult:
    want = t.params["email"].strip()
    ok = any(a.email is not None and a.email.strip() == want for a in v.doc.metadata.authors)
    return TestResult(t.id, t.type, ok, {}, "found" if ok else "not found")


# ---------------------------------------------------------------- dispatch

SCORERS: dict[str, Callable[[BenchTest, PredView], TestResult]] = {
    "text_present": _text_present,
    "text_absent": _text_absent,
    "region_not_flow": _region_not_flow,
    "order": _order,
    "heading": _heading,
    "in_section": _in_section,
    "table_shape": _table_shape,
    "table_cell": _table_cell,
    "footnote": _footnote,
    "ref_count": _ref_count,
    "reference": _reference,
    "citation": _citation,
    "equation": _equation,
    "figure": _figure,
    "url": _url,
    "metadata_title": _metadata_title,
    "metadata_authors": _metadata_authors,
    "metadata_email": _metadata_email,
}


def score_test(test: BenchTest, view: PredView) -> TestResult:
    return SCORERS[test.type](test, view)


def score_document(doc: Document, tests: Iterable[BenchTest]) -> list[TestResult]:
    """Score every test; a scorer exception fails that test (detail says why)."""
    view = PredView(doc)
    out: list[TestResult] = []
    for t in tests:
        try:
            out.append(score_test(t, view))
        except Exception as e:  # noqa: BLE001 - one bad test must not kill a run
            out.append(TestResult(t.id, t.type, False, {},
                                  f"scorer error: {type(e).__name__}: {e}"))
    return out


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    from paperparse.bench.metrics import document_metrics
    from paperparse.bench.report import aggregate, format_rates
    from paperparse.bench.schema import GoldDoc

    ap = argparse.ArgumentParser(prog="python -m paperparse.bench.score")
    ap.add_argument("--doc", required=True, type=Path)
    ap.add_argument("--tests", required=True, type=Path)
    ap.add_argument("--gold", type=Path)
    ap.add_argument("--alignment", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    doc = Document.from_json(a.doc)
    tests = load_tests(a.tests)
    results = score_document(doc, tests)
    agg = aggregate(results, tests)
    out: dict[str, Any] = {
        "results": [_result_record(r, t) for r, t in zip(results, tests)],
        "aggregates": agg,
    }
    if a.gold is not None:
        gold = GoldDoc.model_validate_json(a.gold.read_text(encoding="utf-8"))
        alignment = (json.loads(a.alignment.read_text(encoding="utf-8"))
                     if a.alignment is not None else None)
        out["metrics"] = document_metrics(doc, gold, alignment, tests=tests)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(format_rates(agg["all"]["by_type"], "type"))
    if "metrics" in out:
        print()
        for k, val in out["metrics"].items():
            print(f"{k}: {val}")
    return 0


def _result_record(r: TestResult, t: BenchTest) -> dict[str, Any]:
    d = r.to_dict()
    d.update(paper_id=t.paper_id, pdf_id=t.pdf_id, tags=list(t.tags), verified=t.verified)
    return d


if __name__ == "__main__":
    sys.exit(main())
