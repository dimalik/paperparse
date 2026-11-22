"""Generate benchmark unit tests from a layout-independent gold (DESIGN §16.5).

``align`` locates every gold string in one concrete PDF (arXiv or venue layout);
``generate`` turns the located strings into olmOCR-bench-style ``BenchTest``s;
``write_outputs`` writes ``alignment.<pdf_id>.json``, ``tests.<pdf_id>.jsonl``
(after ``overrides.yaml``) and the review notes. Nothing here depends on figure or table
coordinates (addendum P11, §27.2).

CLI: ``python -m paperparse.bench.testgen --paper ID [--pdf arxiv|venue] | --all``.
``--all`` takes the papers and their effective splits from the active set
(``bench/active.yaml``). Test- and gen-split papers are generated blind: no review
notes. An existing ``overrides.yaml`` (a gold correction) is still applied for test papers;
gen papers have none. testgen never creates or modifies ``overrides.yaml``. Gen papers go to ``bench/gold_gen/`` (default gold root by split),
which gets a one-line-per-pair ``STATUS.md``.

Independence rule: this module must not import the pipeline's layout code
(``paperparse.layout``, ``stages``, ``pipeline``, ``context``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from paperparse.bench.locate import EntryLabel, Location, PdfIndex
from paperparse.bench.manifest import BLIND_SPLITS, UNATTENDED_SPLITS
from paperparse.bench.tablegrid import build_grid, neighbour
from paperparse.bench.schema import (
    PARAM_KINDS, BenchTest, GoldCell, GoldDoc, GoldTable, Overrides, apply_overrides,
    dump_tests, load_tests,
)
from paperparse.model import BBox
from paperparse.pdf.atoms import Line
from paperparse.textnorm import squash

__all__ = [
    "Alignment", "align", "generate", "furniture_lines", "write_outputs", "run_one", "main",
    "TEST_WORDS", "TEXT_PRESENT_CAP", "CROSS_TEXT_PRESENT_CAP", "ORDER_CAP", "IN_SECTION_CAP",
    "TABLE_CELL_CAP", "CITATION_CAP", "USABLE_COVERAGE", "BODY_ONLY_APPENDIX", "usable",
    "blank_params", "gen_status_rows", "write_gen_status",
]

TEST_WORDS = 12
TEXT_PRESENT_CAP = 150  # single-block strings
CROSS_TEXT_PRESENT_CAP = 60  # cross-block strings, on top of TEXT_PRESENT_CAP (§27.4)
ORDER_CAP = 120
IN_SECTION_CAP = 40
TABLE_CELL_CAP = 12
CITATION_CAP = 60
USABLE_COVERAGE = 0.85  # on coverage_body (non-appendix fragments)
BODY_ONLY_APPENDIX = 0.5  # a usable pair below this coverage_appendix is tagged body_only
PLACEHOLDERS = ("￼", "￻")
REF_MARK = "\ufffa"  # wraps the (literal) text of a cross reference / URL in gold strings
# The arXiv margin stamp ("arXiv:1706.03762v7  [cs.CL]  2 Aug 2023"). The version and
# the [category] are required so that arXiv ids cited in reference entries do not match.
ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}v\d+\s*\[[^\]]+\]")
PRIORITY_TAGS = frozenset({"cross_column", "cross_page", "across_float"})
CITE_MARK = "\ufffb"  # wraps the rendered text of a citation in gold strings
# A TeX control sequence ("\\times", "\\log"): LaTeX source, never printed text (PKG-45 H2)
TEX_CONTROL = re.compile(r"\\[A-Za-z]+")


# ---------------------------------------------------------------- alignment

class Alignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper_id: str
    pdf_id: str
    fragments: dict[str, list[Location | None]]
    headings: dict[str, Location | None]
    captions: dict[str, Location | None]
    # float id -> the label as printed in this PDF ("Table 1" for gold "TABLE I")
    caption_labels: dict[str, str] = {}
    footnotes: dict[str, Location | None]
    # footnote id -> the marker printed in front of the footnote body in this PDF
    footnote_marks: dict[str, str] = {}
    references: dict[str, Location | None]
    two_column_pages: list[int]
    coverage: float  # located fragments / all fragments
    # located non-appendix fragments / all non-appendix fragments (decides usability)
    coverage_body: float = 0.0
    # located appendix fragments / all appendix fragments; None without appendix fragments
    coverage_appendix: float | None = None
    rates: dict[str, float]


def usable(al: Alignment) -> bool:
    """A pair is usable when ``coverage_body >= USABLE_COVERAGE`` (same rule for every
    pdf_id)."""
    return al.coverage_body >= USABLE_COVERAGE


def body_only(al: Alignment) -> bool:
    """A usable pair whose appendix is (mostly) absent from the PDF."""
    return (usable(al) and al.coverage_appendix is not None
            and al.coverage_appendix < BODY_ONLY_APPENDIX)


def _words(s: str, n: int | None = None) -> str:
    """First `n` words of `s`, stopping before the first word with a math/cite placeholder.

    Cross-reference / URL marks (U+FFFA) are dropped: the text they wrap is printed."""
    out: list[str] = []
    for w in s.replace(REF_MARK, "").split():
        if any(p in w for p in PLACEHOLDERS):
            break
        out.append(w)
        if n is not None and len(out) >= n:
            break
    return " ".join(out)


_PLACEHOLDER_RUN = re.compile("\ufffb[^\ufffb]*\ufffb|[\ufffb\ufffc]")


def _strip_placeholders(s: str) -> str:
    """Remove cite runs (U+FFFB ... U+FFFB) and math placeholders; collapse whitespace."""
    return " ".join(_PLACEHOLDER_RUN.sub(" ", s).split())


def _cell_text(s: str) -> str | None:
    """Table cell text as printed: the cite delimiters (U+FFFB) are removed and the
    visible citation text is kept ("ByteNet \ufffb[18]\ufffb" -> "ByteNet [18]");
    whitespace collapsed. None when the cell holds math (U+FFFC), contains a TeX control
    sequence (math source that leaked into the text, PKG-45 H2) or is blank."""
    if "\ufffc" in s or TEX_CONTROL.search(s):
        return None
    t = " ".join(s.replace("\ufffb", "").split())
    return t or None


def _test_string(fragment: str) -> str:
    return " ".join(fragment.split()[:TEST_WORDS])


def _heading_strings(number: str | None, title: str) -> list[str]:
    """Search strings of a heading: "N Title", the printed "N. Title" form, "Title"."""
    out = []
    if number:
        out.append(f"{number} {title}")
        if not number.rstrip().endswith("."):
            out.append(f"{number}. {title}")
    out.append(title)
    return out


_LABEL = re.compile(r"^(figure|fig\.?|table|tab\.?)\s*(\S+)$", re.IGNORECASE)
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _roman(s: str) -> int | None:
    if not s or any(c not in _ROMAN for c in s):
        return None
    total = 0
    for i, c in enumerate(s):
        v = _ROMAN[c]
        total += -v if i + 1 < len(s) and _ROMAN[s[i + 1]] > v else v
    return total


def _to_roman(n: int) -> str:
    """Upper-case roman numeral of a positive integer (plain conversion)."""
    out = []
    for v, sym in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
                   (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"),
                   (4, "IV"), (1, "I")):
        while n >= v:
            out.append(sym)
            n -= v
    return "".join(out)


def _label_variant_groups(label: str) -> tuple[list[str], list[str]]:
    """(variants located since PKG-39, variants added by PKG-63). The first group is
    `label` plus Figure/Fig. and arabic for roman numbers ("TABLE IV" -> "Table 4",
    "Fig. 2" -> "Figure 2"); the second is roman for arabic numbers ("Table 2" ->
    "Table II"), for the PDFs that print a roman number where the gold has an arabic one."""
    out = [label]
    added: list[str] = []
    m = _LABEL.match(label.strip())
    if m:
        kind, num = m.groups()
        words = ["Figure", "Fig."] if kind.lower().startswith("fig") else ["Table"]
        nums = [num]
        r = _roman(num)
        if r is not None:
            nums.append(str(r))
        out += [f"{w} {n}" for w in words for n in nums]
        if num.isdigit() and int(num) > 0:
            added = [f"{w} {_to_roman(int(num))}" for w in words]
    out = list(dict.fromkeys(out))
    return out, [v for v in dict.fromkeys(added) if v not in out]


def _label_variants(label: str) -> list[str]:
    """`label` plus the forms a PDF may print instead (``_label_variant_groups``, in
    candidate order)."""
    old, new = _label_variant_groups(label)
    return old + new


def _caption_strings(label: str, caption: str) -> list[tuple[str, str, bool]]:
    """(search string, label variant, line-anchored) triples in candidate order.

    First every string located since PKG-39: ``"<label>: <start>"``, ``"<label>. <start>"``
    for the first variant group, original label first (not line-anchored). Then the
    PKG-63 strings, variant-major / form-minor over all variants: the two forms for the
    roman variants, and ``"<label> <start>"`` (label separated from the caption only by
    a space or a line break) for every variant. The added strings are line-anchored: a
    caption starts a text line, the same words in mid-line are a reference in prose. The
    bare form needs a caption start (a label alone is not a caption). Every caption
    located by a first-group string keeps its location and label."""
    first = _words(caption, 6)
    old_v, new_v = _label_variant_groups(label)
    out: list[tuple[str, str, bool]] = []
    for v in old_v:
        out += [(f"{v}: {first}".strip(), v, False), (f"{v}. {first}".strip(), v, False)]
    seen = {s for s, _, _ in out}
    for v in old_v + new_v:
        forms = [f"{v}: {first}", f"{v}. {first}"] + ([f"{v} {first}"] if first.strip() else [])
        for s in (f.strip() for f in forms):
            if s not in seen:
                seen.add(s)
                out.append((s, v, True))
    return out


def _raw_start(ref: Any) -> str:
    """The first six words of a reference's raw text, without its printed label."""
    raw = ref.raw.strip()
    if ref.label and raw.startswith(ref.label):
        raw = raw[len(ref.label):]
    return _words(raw, 6)


def _ref_string(ref: Any) -> str:
    """The first search string of a reference: a ``.bbl`` title, else the raw start."""
    if ref.title and ref.fields_source == "bbl":
        return ref.title
    return _raw_start(ref)


def _ref_strings(ref: Any) -> list[str]:
    """Search strings of a reference in order: ``_ref_string`` (as before PKG-85, so a
    reference located by it keeps its location), then a title that did not come from a
    ``.bbl`` (LaTeXML's ``ltx_bib_title``; the raw start of such an item is LaTeXML's own
    formatting of the author list, which the PDF may print differently)."""
    out = [_ref_string(ref)]
    if ref.title and ref.title not in out:
        out.append(ref.title)
    return out


def _first_located(index: PdfIndex, strings: Iterable[str],
                   after: Location | None = None,
                   line_start: bool = False) -> tuple[str, Location] | None:
    for s in strings:
        if not squash(s):
            continue
        loc = index.locate(s, after=after, line_start=line_start)
        if loc is not None:
            return s, loc
    return None


def _heading_label_forms(number: str | None) -> tuple[str, ...]:
    """The labels a numbered heading may print in front of its title when the full number
    is not printed (PKG-97): the last component of `number` (split on "." and "-", empty
    parts dropped) with "." or ")" — ("A.", "A)") for "III-A", ("1.", "1)") for "II.1".
    Empty for a number with fewer than 2 components. No bare form: a lone letter is also
    an article."""
    if not number:
        return ()
    comps = [c for c in re.split(r"[.-]", number) if c]
    if len(comps) < 2:
        return ()
    return (f"{comps[-1]}.", f"{comps[-1]})")


def _labelled_heading(index: PdfIndex, number: str | None, title: str,
                      prev_head: Location | None,
                      hit: tuple[str, Location] | None) -> Location | None:
    """PKG-97 rule O. The location of a heading is today's `hit`, except when it was found
    by the bare title and the gold number has a label form (``_heading_label_forms``):
    then the first line-start candidate of the title after `prev_head` whose printed label
    (``line_prefix``) is one of those forms is taken, if there is one. A heading that the
    source numbers is located where its label is printed, before a label-less occurrence
    of the same words (a figure label, an enumerated list item) is considered."""
    if hit is None:
        return None
    forms = {squash(f) for f in _heading_label_forms(number)}
    if not forms or hit[0] != _heading_strings(number, title)[-1]:
        return hit[1]
    after = index.order_key(prev_head) if prev_head is not None else None
    for c in index.candidates(title):
        if not index.starts_line(c, number_prefix=True):
            continue
        if after is not None and index.order_key(c) <= after:
            continue
        label = index.line_prefix(c, [title], title)
        if label is not None and squash(label) in forms:
            return c
    return hit[1]


def align(gold: GoldDoc, index: PdfIndex, *, paper_id: str, pdf_id: str) -> Alignment:
    fragments: dict[str, list[Location | None]] = {}
    headings: dict[str, Location | None] = {}
    prev: Location | None = None
    prev_head: Location | None = None
    for e in gold.elements:
        if e.kind == "heading":
            # a printed heading starts a text line (own-line or run-in head); the same
            # words in mid-line are prose, not this heading (line-anchored location)
            hit = _first_located(index, _heading_strings(e.number, e.text), after=prev_head,
                                 line_start=True)
            loc = _labelled_heading(index, e.number, e.text, prev_head, hit)
            headings[e.id] = loc
            if loc is not None:
                prev_head = loc
            continue
        locs: list[Location | None] = []
        for frag in e.fragments:
            loc = index.locate(frag, after=prev) if squash(frag) else None
            locs.append(loc)
            if loc is not None:
                prev = loc
        fragments[e.id] = locs

    captions: dict[str, Location | None] = {}
    caption_labels: dict[str, str] = {}
    for item in [*gold.figures, *gold.tables]:
        cands = _caption_strings(item.label, item.caption)
        captions[item.id] = None
        for s, variant, anchored in cands:
            loc = index.locate(s, line_start=anchored) if squash(s) else None
            if loc is not None:
                captions[item.id] = loc
                caption_labels[item.id] = variant
                break

    footnotes: dict[str, Location | None] = {}
    footnote_marks: dict[str, str] = {}
    for fn in gold.footnotes:
        s = _words(fn.text, 8)
        footnotes[fn.id] = None
        if not squash(s):
            continue
        # a footnote body starts a line (after its marker); the same words in mid-line
        # (a URL repeated in a caption or in another footnote) are not this footnote
        for cand in index.candidates(s):
            mark = _footnote_prefix(index, cand, s)
            if mark is not None:
                footnotes[fn.id] = cand
                footnote_marks[fn.id] = mark or fn.mark
                break

    references: dict[str, Location | None] = {}
    for ref in gold.references:
        hit = _first_located(index, _ref_strings(ref))
        references[ref.id] = hit[1] if hit else None

    all_frags = [loc for locs in fragments.values() for loc in locs]
    n_frag = len(all_frags)
    coverage = sum(1 for x in all_frags if x is not None) / n_frag if n_frag else 0.0
    in_app = {e.id: e.in_appendix for e in gold.elements}
    body = [x for eid, locs in fragments.items() if not in_app[eid] for x in locs]
    app = [x for eid, locs in fragments.items() if in_app[eid] for x in locs]
    coverage_body = sum(1 for x in body if x is not None) / len(body) if body else 0.0
    coverage_appendix = (sum(1 for x in app if x is not None) / len(app)) if app else None

    def rate(vals: list[Location | None]) -> float | None:
        return sum(1 for v in vals if v is not None) / len(vals) if vals else None

    rates: dict[str, float] = {}
    for kind, vals in [("fragments", all_frags), ("headings", list(headings.values())),
                       ("captions", list(captions.values())),
                       ("footnotes", list(footnotes.values())),
                       ("references", list(references.values()))]:
        r = rate(vals)
        if r is not None:
            rates[kind] = r

    return Alignment(
        paper_id=paper_id, pdf_id=pdf_id, fragments=fragments, headings=headings,
        captions=captions, caption_labels=caption_labels, footnotes=footnotes,
        footnote_marks=footnote_marks,
        references=references,
        two_column_pages=[p for p in range(index.n_pages) if index.two_column(p)],
        coverage=coverage, coverage_body=coverage_body, coverage_appendix=coverage_appendix,
        rates=rates,
    )


# "1", "12", "a", "*", "†", and the IEEE form "1." / "1)"
_MARK_PREFIX = re.compile(r"^(?:\d{1,3}|[a-z]|[*∗†‡§¶‖#⋆♯♮♭♠♣♥♦]{1,3})[.)]?$")


def _footnote_prefix(index: PdfIndex, loc: Location, text: str) -> str | None:
    """The marker in front of `text` when `text` starts the first line of `loc`
    ("" when the line starts with the text itself); None when `text` starts mid-line."""
    line = index.atoms.line(loc.line_ids[0])
    t = line.text.strip()
    q = squash(text)[:12]
    for i in range(0, min(len(t), 4) + 1):
        rest = squash(t[i:])
        if rest and (rest.startswith(q) or q.startswith(rest)):
            prefix = t[:i].strip()
            if prefix and not _MARK_PREFIX.match(prefix):
                return None
            return prefix.rstrip(".)") if len(prefix) > 1 else prefix
    return None


def _is_figure_label(label: str) -> bool:
    """True for "Figure 3" / "Fig. 3"; False for "", "Algorithm 1", "Table 2"."""
    m = _LABEL.match(label.strip())
    return m is not None and m.group(1).lower().startswith("fig")


# ---------------------------------------------------------------- generation

def _visible_shape(tab: GoldTable) -> tuple[int, int]:
    """(rows, cols) of the table as printed: rows / columns that no non-empty cell covers
    (LaTeX spacer columns ``@{\\hskip}``/``c`` left empty, blank spacer rows) are not
    counted."""
    rows: set[int] = set()
    cols: set[int] = set()
    for c in tab.cells:
        if not c.text.strip():
            continue
        rows.update(range(c.r, c.r + max(1, c.rs)))
        cols.update(range(c.c, c.c + max(1, c.cs)))
    rows &= set(range(tab.n_rows))
    cols &= set(range(tab.n_cols))
    return (len(rows), len(cols)) if rows and cols else (tab.n_rows, tab.n_cols)


def _hash_form(text: str) -> str:
    """Line text with every digit replaced by ``#`` and whitespace collapsed."""
    return " ".join(re.sub(r"\d", "#", text).split())


def _round(b: BBox) -> list[float]:
    return [round(float(v), 2) for v in b]


def _horizontal(ln: Line) -> bool:
    return abs(ln.dir[0]) > abs(ln.dir[1])


def _same_row(a: Line, b: Line) -> bool:
    """True when the baseline of either line lies within the other's vertical extent."""
    return (a.bbox[1] <= b.baseline_y <= a.bbox[3]) or (b.bbox[1] <= a.baseline_y <= b.bbox[3])


def _recurrent(lines: list[tuple[int, Line, str]], threshold: int) -> set[str]:
    """Ids of the lines whose ``#``-form occurs among `lines` on >= `threshold` pages at
    the same vertical position (centre y within half the line's height)."""
    by_form: dict[str, list[tuple[int, float]]] = {}
    for p, ln, form in lines:
        by_form.setdefault(form, []).append((p, (ln.bbox[1] + ln.bbox[3]) / 2.0))
    out: set[str] = set()
    for _, ln, form in lines:
        cy = (ln.bbox[1] + ln.bbox[3]) / 2.0
        tol = (ln.bbox[3] - ln.bbox[1]) / 2.0
        if len({q for q, y in by_form[form] if abs(y - cy) <= tol}) >= threshold:
            out.add(ln.id)
    return out


def furniture_lines(idx: PdfIndex) -> list[tuple[int, Line]]:
    """Page-furniture lines (addendum §27.3 + orchestrator decision on PKG-37), sorted
    by (page, y, x).

    The body extent of a page is computed from its body lines that are not recurrent
    (same ``#``-form at the same position on >= T pages, among all lines). A candidate
    is a non-empty line lying entirely above or below that extent. It is furniture when
    (c) RECURRENT: candidates with the same ``#``-form (digits -> ``#``) occur on
        >= ``T = max(2, min(3, n_pages))`` pages at the same vertical position (centre y
        within half the candidate's line height); x may differ;
    (b) ALONE IN ITS ROW: every other line sharing its row (baseline overlap) is itself
        a recurrent candidate (a running title with a page number beside it);
    (a) OUTERMOST: no other text line lies between it and the page's top edge (header)
        or bottom edge (footer); only lines of its own row may sit level with it.
    Side-margin lines (non-horizontal text, arXiv stamps) take no part in (a) and (b).
    arXiv-stamp lines are furniture by pattern, wherever they are."""
    threshold = max(2, min(3, idx.n_pages))
    # lines recurring at the same position (any line of any page) are not body text: a
    # running title in body font must not stretch the body extent over itself
    every = [(pa.index, ln, _hash_form(ln.text)) for pa in idx.atoms.pages
             for ln in pa.lines if ln.text.strip()]
    repeat = _recurrent(every, threshold)
    cands: list[tuple[int, Line, str, bool]] = []  # (page, line, #-form, is_header)
    for pa in idx.atoms.pages:
        ext = idx.body_extent(pa.index, exclude=repeat)
        if ext is None:
            continue
        top, bottom = ext
        for ln in pa.lines:
            if not ln.text.strip():
                continue
            if ln.bbox[3] <= top or ln.bbox[1] >= bottom:
                cands.append((pa.index, ln, _hash_form(ln.text), ln.bbox[3] <= top))
    recurrent = _recurrent([(p, ln, form) for p, ln, form, _ in cands], threshold)
    furn: list[tuple[int, Line]] = []
    seen: set[str] = set()
    for p, ln, _, is_header in cands:
        if ln.id not in recurrent:
            continue
        others = [o for o in idx.atoms.pages[p].lines
                  if o.id != ln.id and o.text.strip() and _horizontal(o)
                  and not ARXIV_STAMP.search(o.text)]
        row = [o for o in others if _same_row(ln, o)]
        if any(o.id not in recurrent for o in row):  # (b)
            continue
        rest = [o for o in others if not _same_row(ln, o)]
        if is_header:
            outer = any((o.bbox[1] + o.bbox[3]) / 2.0 < ln.bbox[1] for o in rest)
        else:
            outer = any((o.bbox[1] + o.bbox[3]) / 2.0 > ln.bbox[3] for o in rest)
        if outer:  # (a)
            continue
        furn.append((p, ln))
        seen.add(ln.id)
    for pa in idx.atoms.pages:
        for ln in pa.lines:
            if ln.id not in seen and ARXIV_STAMP.search(ln.text):
                furn.append((pa.index, ln))
                seen.add(ln.id)
    furn.sort(key=lambda x: (x[0], x[1].bbox[1], x[1].bbox[0]))
    return furn


def blank_params(params: dict[str, Any]) -> list[str]:
    """Names of string (or string-list) params whose generated value is blank."""
    out = []
    for k, v in params.items():
        kind = PARAM_KINDS.get(k)
        if kind == "str" and isinstance(v, str) and not v.strip():
            out.append(k)
        elif kind == "strlist" and isinstance(v, list) and (
                not v or any(isinstance(x, str) and not x.strip() for x in v)):
            out.append(k)
    return sorted(out)


NUMBERED_MIN_SHARE = 0.9  # PKG-99: share of located references that must keep a label
NUMBERED_MIN = 5  # PKG-99: and at least this many


def _earliest_lis(nums: list[int]) -> list[int]:
    """Positions of a longest strictly increasing subsequence of `nums`; of several, the
    one whose positions are lexicographically smallest (the earliest run)."""
    n = len(nums)
    run = [1] * n  # length of the longest increasing run starting at i
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            if nums[j] > nums[i] and run[j] + 1 > run[i]:
                run[i] = run[j] + 1
    out: list[int] = []
    need = max(run, default=0)
    for i in range(n):
        if need and run[i] == need and (not out or nums[i] > nums[out[-1]]):
            out.append(i)
            need -= 1
    return out


def printed_numbers(index: PdfIndex, located: list[tuple[str, Location]],
                    n_refs: int) -> dict[str, int | None] | None:
    """PKG-99: the number printed in front of each located reference (ids of `located`, in
    gold order), or None when the PDF's bibliography is not numbered. Rule: labels from
    ``PdfIndex.entry_label``; the form found for more references wins (ties: bracket),
    labels of the other form are dropped; a number outside 1..2*n_refs is dropped; the
    remaining holders, in print order (``entry_label_key``; ties keep gold order), keep
    their number only on the earliest longest strictly increasing run, and a reference on
    that run is dropped too when another holder of its number stands between its two
    neighbours on the run. Numbered when the references that keep a number are at least
    90 % of the located ones and at least 5; a reference that kept none maps to None."""
    labels: dict[str, EntryLabel | None] = {rid: index.entry_label(loc) for rid, loc in located}
    forms = Counter(lab.form for lab in labels.values() if lab is not None)
    if not forms:
        return None
    form = "bracket" if forms["bracket"] >= forms["dot"] else "dot"
    holders = [rid for rid, _ in located
               if (lab := labels[rid]) is not None and lab.form == form
               and 1 <= lab.number <= 2 * n_refs]
    holders.sort(key=lambda rid: index.entry_label_key(labels[rid]))  # type: ignore[arg-type]
    nums = [labels[rid].number for rid in holders]  # type: ignore[union-attr]
    run = _earliest_lis(nums)
    kept: dict[str, int] = {}
    for j, i in enumerate(run):
        lo = run[j - 1] if j > 0 else -1
        hi = run[j + 1] if j + 1 < len(run) else len(holders)
        if any(q != i and nums[q] == nums[i] and lo < q < hi for q in range(len(nums))):
            continue  # another holder of the number could stand in for this one
        kept[holders[i]] = nums[i]
    if len(kept) < NUMBERED_MIN_SHARE * len(located) or len(kept) < NUMBERED_MIN:
        return None
    return {rid: kept.get(rid) for rid, _ in located}


class _Gen:
    def __init__(self, gold: GoldDoc, index: PdfIndex, alignment: Alignment, *,
                 paper_id: str, pdf_id: str, style: str, split: str) -> None:
        self.gold, self.index, self.al = gold, index, alignment
        self.paper_id, self.pdf_id = paper_id, pdf_id
        self.style, self.split = style, split
        self._rngs: dict[str, random.Random] = {}
        self.body_only = body_only(alignment)
        self.tests: list[BenchTest] = []
        self._seen: set[str] = set()
        self.notes: list[str] = []
        self.elements = {e.id: e for e in gold.elements}
        # heading element ids that got a `heading` test (filled by headings())
        self.heading_tested: set[str] = set()
        n = index.n_pages
        self.doc_two_col = n > 0 and sum(index.two_column(p) for p in range(n)) * 2 > n
        self.block_of: dict[str, tuple[int, int]] = {
            ln.id: (b.page, b.index) for b in index.blocks for ln in b.lines}

    # -- helpers
    def note(self, kind: str, msg: str) -> None:
        self.notes.append(f"{kind}: {msg}")

    def rng(self, stream: str) -> random.Random:
        """The seeded rng of one test type (`stream`): a change in one generator does not
        reshuffle the samples of the others."""
        if stream not in self._rngs:
            key = f"{self.paper_id}{self.pdf_id}:{stream}"
            self._rngs[stream] = random.Random(int(hashlib.sha1(key.encode()).hexdigest(), 16))
        return self._rngs[stream]

    def tags(self, page: int | None, appendix: bool = False,
             extra: Iterable[str] = ()) -> list[str]:
        two = self.index.two_column(page) if page is not None else self.doc_two_col
        out = [f"style:{self.style}", f"split:{self.split}",
               "two_column" if two else "single_column"]
        if appendix:
            out.append("appendix")
        if self.body_only:
            out.append("body_only")
        out.extend(extra)
        return out

    def add(self, type: str, params: dict[str, Any], page: int | None, *,
            appendix: bool = False, extra: Iterable[str] = ()) -> None:
        blank = blank_params(params)
        if blank:  # a blank generated param skips this one test, never the whole paper
            self.note("blank_param", f"{type} skipped: blank {', '.join(blank)}")
            return
        t = BenchTest.make(type, params, paper_id=self.paper_id, pdf_id=self.pdf_id,
                           page=page, tags=self.tags(page, appendix, extra))
        if t.id in self._seen:  # ids are unique within one (paper, pdf)
            return
        self._seen.add(t.id)
        self.tests.append(t)

    def sample(self, items: list[Any], k: int, stream: str) -> list[Any]:
        """Up to `k` items, sampled with the rng of `stream`, kept in input order."""
        if len(items) <= k:
            return list(items)
        idx = sorted(self.rng(stream).sample(range(len(items)), k))
        return [items[i] for i in idx]

    def float_boxes(self, page: int) -> list[BBox]:
        """Text boxes of the located captions (figures and tables) and footnotes on
        `page`; figure/table regions themselves are never used (P11)."""
        boxes = [loc.bbox for loc in self.al.captions.values()
                 if loc is not None and loc.page == page]
        boxes += [loc.bbox for loc in self.al.footnotes.values()
                  if loc is not None and loc.page == page]
        return boxes

    def pair_tags(self, a: Location, b: Location) -> list[str]:
        tags: list[str] = []
        if a.page != b.page:
            tags.append("cross_page")
        elif a.column is not None and b.column is not None and a.column != b.column:
            tags.append("cross_column")
        else:
            ba = {self.block_of.get(i) for i in a.line_ids}
            bb = {self.block_of.get(i) for i in b.line_ids}
            if len(ba) == 1 and ba == bb and None not in ba:
                tags.append("same_block")
        pa = self.index.atoms.pages[b.page]
        mid = pa.width / 2.0
        band = {0: (0.0, mid), 1: (mid, pa.width)}.get(b.column, (0.0, pa.width))  # type: ignore[arg-type]
        same_band = a.page == b.page and a.column == b.column
        for f in self.float_boxes(b.page):
            if min(f[2], band[1]) - max(f[0], band[0]) < 20:
                continue
            if same_band:
                ok = a.bbox[3] <= f[1] and f[3] <= b.bbox[1]
            else:
                ok = f[3] <= b.bbox[1]
            if ok:
                tags.append("across_float")
                break
        return tags

    def cross_tags(self, s: str, loc: Location) -> list[str]:
        """Tags of a test string: ``cross_block`` when `s` occurs in no single source
        block, plus ``cross_page`` / ``cross_column`` when the two parts of its (cross-block)
        location lie on different pages / in different columns."""
        if self.index.occurs(s):
            return []
        tags = ["cross_block"]
        if loc.cross_block and loc.page2 is not None:
            if loc.page2 != loc.page:
                tags.append("cross_page")
            elif (loc.column is not None and loc.column2 is not None
                  and loc.column != loc.column2):
                tags.append("cross_column")
        return tags

    # -- per type
    def located_fragments(self) -> list[tuple[Any, str, Location]]:
        out = []
        for e in self.gold.elements:
            if e.kind == "heading":
                continue
            for frag, loc in zip(e.fragments, self.al.fragments.get(e.id, [])):
                if loc is not None:
                    out.append((e, frag, loc))
                    if loc.wrapped:
                        self.note("wrapped", f"{e.id}: {frag[:160]}")
                else:
                    self.note("fragment", f"{e.id}: {frag[:160]}")
        return out

    def text_present(self, frags: list[tuple[Any, str, Location]]) -> None:
        by_page: dict[int, list[tuple[Any, str, Location]]] = {}
        cross: list[tuple[Any, str, Location, list[str]]] = []
        seen: set[str] = set()
        for e, frag, loc in frags:
            s = _test_string(frag)
            if squash(s) in seen:
                continue
            seen.add(squash(s))
            # a string split over two PDF text blocks passes only when the prediction puts
            # the two blocks next to each other: tagged, capped separately (§27.4, P13)
            tags = self.cross_tags(s, loc)
            if tags:
                cross.append((e, s, loc, tags))
                continue
            by_page.setdefault(loc.page, []).append((e, s, loc))
        for items in by_page.values():
            self.rng("text_present").shuffle(items)
        picked: list[tuple[Any, str, Location]] = []
        queues = [by_page[p] for p in sorted(by_page)]
        while len(picked) < TEXT_PRESENT_CAP and any(queues):
            for q in queues:
                if q and len(picked) < TEXT_PRESENT_CAP:
                    picked.append(q.pop(0))
        for e, s, loc in picked:
            self.add("text_present", {"text": s}, loc.page, appendix=e.in_appendix)
        for e, s, loc, tags in self.sample(cross, CROSS_TEXT_PRESENT_CAP, "text_present_cross"):
            self.add("text_present", {"text": s}, loc.page, appendix=e.in_appendix,
                     extra=tags)

    def order(self, frags: list[tuple[Any, str, Location]]) -> None:
        pairs: list[tuple[str, str, Location, list[str], bool]] = []
        # Pair gold-consecutive eligible fragments. A member must be unique in the PDF
        # (count == 1, the scorer compares first occurrences) and must not have a wrapped
        # location (its position is unknown); such a fragment is skipped and its neighbours
        # are paired. Cross-block members are eligible and tag the pair (§27.4).
        ok: list[tuple[Any, str, Location]] = []
        for e, f, loc in frags:
            s = _test_string(f)
            if loc.wrapped or self.index.count(s) != 1:
                continue
            ok.append((e, s, loc))
        for (ea, sa, la), (eb, sb, lb) in zip(ok, ok[1:]):
            if squash(sa) == squash(sb):
                continue
            cb = ["cross_block"] if (not self.index.occurs(sa)
                                     or not self.index.occurs(sb)) else []
            pairs.append((sa, sb, la, self.pair_tags(la, lb) + cb,
                          ea.in_appendix or eb.in_appendix))
        prio = [p for p in pairs if PRIORITY_TAGS & set(p[3])][:ORDER_CAP]
        rest = [p for p in pairs if not PRIORITY_TAGS & set(p[3])]
        rest = self.sample(rest, ORDER_CAP - len(prio), "order")
        for sa, sb, la, tags, app in prio + rest:
            self.add("order", {"before": sa, "after": sb}, la.page, appendix=app, extra=tags)

        # heading pairs (not counted in the cap)
        heads = []
        for e in self.gold.elements:
            if e.kind != "heading":
                continue
            loc = self.al.headings.get(e.id)
            if loc is None or loc.wrapped:
                continue
            hit = next((s for s in _heading_strings(e.number, e.text)
                        if squash(s) and self.index.count(s) > 0), None)
            if hit is not None:
                heads.append((e, hit, loc))
        for (ea, sa, la), (eb, sb, lb) in zip(heads, heads[1:]):
            if squash(sa) == squash(sb):
                continue
            # the scorer compares FIRST occurrences: the later heading's string must not
            # occur before the heading itself ("Model Architecture" mentioned in a caption)
            first = self.index.candidates(sb)
            if not first or self.index.order_key(first[0]) != self.index.order_key(lb):
                continue
            cb = ["cross_block"] if (not self.index.occurs(sa)
                                     or not self.index.occurs(sb)) else []
            self.add("order", {"before": sa, "after": sb}, la.page,
                     appendix=ea.in_appendix or eb.in_appendix,
                     extra=self.pair_tags(la, lb) + cb)

    def furniture(self) -> None:
        furn = furniture_lines(self.index)
        # one test per furniture line; the page is part of the params (and so of the id)
        for p, ln in furn:
            self.add("region_not_flow", {"page": p, "bbox": _round(ln.bbox)}, p)

        gold_sq = [squash(e.text) for e in self.gold.elements] + [squash(self.gold.title)]
        title_sq = squash(self.gold.title)
        done: set[str] = set()
        for p, ln in furn:
            text = ln.text.strip()
            form = _hash_form(text)
            if form in done:
                continue
            done.add(form)
            sq = squash(text)
            if sum(c.isalpha() for c in text) < 12 or not sq:
                continue
            if any(sq in g for g in gold_sq) or (title_sq and title_sq in sq):
                continue
            self.add("text_absent", {"text": text}, p)

    def headings(self) -> None:
        for e in self.gold.elements:
            if e.kind != "heading":
                continue
            loc = self.al.headings.get(e.id)
            if loc is None:
                self.note("heading", f"{e.id}: {' '.join(_heading_strings(e.number, e.text)[:1])}")
                continue
            if loc.wrapped:
                self.note("wrapped", f"{e.id} (heading): {e.text[:160]}")
            parent = e.section_path[-2] if len(e.section_path) >= 2 else None
            # depth = nesting as printed: headings on the gold section path, itself
            # included (a top-level section or appendix is 1); `level` stays the LaTeX
            # rank (a \paragraph is 4 wherever it stands). Not part of the test id.
            params: dict[str, Any] = {"title": e.text, "level": e.level, "number": e.number,
                                      "parent_title": parent, "depth": len(e.section_path)}
            # number_printed (PKG-89) = the label printed before the title on the located
            # line ("" when the line starts with the title); absent when it cannot be read
            # off a line-start match. Not part of the test id.
            printed = self.index.line_prefix(loc, _heading_strings(e.number, e.text), e.text)
            if printed is not None:
                params["number_printed"] = printed
            self.add("heading", params, loc.page, appendix=e.in_appendix)
            self.heading_tested.add(e.id)

    def in_section(self, frags: list[tuple[Any, str, Location]]) -> None:
        # the heading element that opens each paragraph's section (last heading with that
        # section path before the paragraph); a section whose heading has no `heading`
        # test (not printed as a line-anchored heading in this PDF) is not named by an
        # in_section test either (PKG-45 H3)
        owner: dict[str, str | None] = {}
        current: dict[tuple[str, ...], str] = {}
        for e in self.gold.elements:
            if e.kind == "heading":
                current[tuple(e.section_path)] = e.id
            else:
                owner[e.id] = current.get(tuple(e.section_path))
        cands = []
        for e, f, loc in frags:
            if e.kind != "paragraph" or not e.section_path:
                continue
            if owner.get(e.id) not in self.heading_tested:
                self.note("in_section", f"{e.id}: section {e.section_path[-1][:80]!r} "
                                        "has no heading test")
                continue
            cands.append((e, f, loc))
        for e, f, loc in self.sample(cands, IN_SECTION_CAP, "in_section"):
            self.add("in_section", {"text": _test_string(f), "section_title": e.section_path[-1]},
                     loc.page, appendix=e.in_appendix)

    def tables(self) -> None:
        for tab in self.gold.tables:
            cap = self.al.captions.get(tab.id)
            if cap is None:
                self.note("table", f"{tab.label}: caption not located")
                continue
            if tab.nested:
                continue
            multi = any(c.rs > 1 or c.cs > 1 for c in tab.cells)
            extra = ["has_multispan"] if multi else []
            label = self.al.caption_labels.get(tab.id, tab.label)
            n_rows, n_cols = _visible_shape(tab)
            self.add("table_shape", {"label": label, "n_rows": n_rows,
                                     "n_cols": n_cols}, cap.page,
                     appendix=tab.in_appendix, extra=extra)
            self._cells(tab, label, cap.page, extra)

    def _cells(self, tab: GoldTable, label: str, page: int, extra: list[str]) -> None:
        try:
            grid = build_grid(tab.cells, tab.n_rows, tab.n_cols)
        except ValueError as exc:
            self.note("table_cell", f"{tab.label}: {exc}; no cell tests")
            return
        texts = {id(c): (None if c.has_math else _cell_text(c.text)) for c in tab.cells}
        counts = Counter(t for t in texts.values() if t is not None)
        eligible = []
        for c in tab.cells:
            t = texts[id(c)]
            if t is None or len(t) < 2 or counts[t] != 1:
                continue
            if self.index.locate_words(t, page) is None:
                self.note("table_cell", f"{tab.label} r{c.r}c{c.c}: {t[:80]}")
                continue
            eligible.append(c)

        def value(n: GoldCell | None, key: str) -> str | None:
            if n is None or n.has_math:
                return None
            v = _cell_text(n.text)
            # a citation's printed text depends on the PDF (numbering differs between
            # versions): a neighbour holding a citation is kept only when it is printed on
            # the table's page of this PDF (PKG-45 H1); the cell itself always is
            if v is not None and CITE_MARK in n.text and self.index.locate_words(v, page) is None:
                self.note("table_cell", f"{tab.label} r{n.r}c{n.c}: {key} with citation "
                                        f"not printed on page {page}: {v[:80]}")
                return None
            return v

        for c in self.sample(eligible, TABLE_CELL_CAP, "table_cell"):
            params: dict[str, Any] = {"label": label, "cell": texts[id(c)]}
            for key in ("left", "right", "up", "down"):
                v = value(neighbour(grid, c, key), key)
                if v is not None:
                    params[key] = v
            if c.c > 0:
                v = value(grid.at(c.r, 0), "left_heading")
                if v is not None:
                    params["left_heading"] = v
            self.add("table_cell", params, page, appendix=tab.in_appendix, extra=extra)

    def footnotes(self) -> None:
        for fn in self.gold.footnotes:
            loc = self.al.footnotes.get(fn.id)
            if loc is None:
                self.note("footnote", f"{fn.id}: {fn.text[:120]}")
                continue
            # a context like "." or "results" does not pin down the reference site
            ctx = fn.context_before
            cb = ctx if (len(ctx.split()) >= 2 and sum(ch.isalnum() for ch in ctx) >= 8
                         and self.index.count(ctx) > 0) else None
            mark = self.al.footnote_marks.get(fn.id, fn.mark)
            start = _words(fn.text, 8)
            if not start.strip():  # e.g. a footnote that starts with math or a cite
                self.note("footnote", f"{fn.id}: empty text_start; no test")
                continue
            self.add("footnote", {"marker": mark, "text_start": start,
                                  "context_before": cb}, loc.page)

    def references(self) -> None:
        refs = self.gold.references
        located = [(r, self.al.references.get(r.id)) for r in refs]
        n_loc = sum(1 for _, loc in located if loc is not None)
        if refs and n_loc >= 0.8 * len(refs):
            first = next(loc for _, loc in located if loc is not None)
            self.add("ref_count", {"n": len(refs)}, first.page)
        elif refs:
            self.note("ref_count", f"only {n_loc}/{len(refs)} references located")
        # index_printed (PKG-99) = the number printed in front of the entry, 0-based; null
        # when the entry kept no number; absent when the bibliography is not numbered.
        # `index` (HTML order) stays. Not part of the test id.
        printed = printed_numbers(self.index, [(r.id, loc) for r, loc in located
                                               if loc is not None], len(refs))
        for r, loc in located:
            if loc is None:
                self.note("reference", f"{r.id}: {_ref_string(r)[:120]}")
                continue
            title = self.printed_title(r)
            if title is None:
                if r.title is not None:
                    self.note("reference", f"{r.id}: title not printed: {r.title[:120]}")
                continue
            params: dict[str, Any] = {"title": title, "index": r.index, "year": r.year,
                                      "first_author_surname": r.first_author_surname}
            if printed is not None:
                n = printed.get(r.id)
                params["index_printed"] = None if n is None else n - 1
            self.add("reference", params, loc.page)

    def printed_title(self, ref: Any) -> str | None:
        """The reference's title as a test string: a ``.bbl`` title (the reference was
        located by it), or a title from the HTML only when the PDF prints it (a reference
        located by its raw start may print a different title form)."""
        if not ref.title:
            return None
        if ref.fields_source == "bbl" or self.index.count(ref.title) > 0:
            return ref.title
        return None

    def citations(self) -> None:
        refs = {r.id: r for r in self.gold.references}
        cands = []
        for cit in self.gold.citations:
            cb = cit.context_before
            if len(cb.split()) < 3 or not cit.ref_ids:
                continue
            targets = [refs.get(i) for i in cit.ref_ids]
            if any(t is None or self.al.references.get(t.id) is None for t in targets):
                self.note("citation", f"{cit.id}: target reference not located")
                continue
            if self.index.count(cb) != 1:
                self.note("citation", f"{cit.id}: context not unique/located: {cb[:80]}")
                continue
            loc = self.index.locate(cb)
            if loc is None:
                continue
            titles = [self.printed_title(t) or _ref_string(t) for t in targets]
            cands.append((cit, cb, titles, loc))
        for cit, cb, titles, loc in self.sample(cands, CITATION_CAP, "citation"):
            e = self.elements.get(cit.element_id)
            self.add("citation", {"context_before": cb, "ref_titles": titles}, loc.page,
                     appendix=bool(e and e.in_appendix))

    def equations(self) -> None:
        for eq in self.gold.equations:
            if not eq.number:
                continue
            if self.index.ends_line(f"({eq.number})"):
                latex = eq.latex if eq.latex.strip() else None
                self.add("equation", {"number": eq.number, "latex": latex}, None)
            else:
                self.note("equation", f"{eq.id}: ({eq.number}) not found at a line end")

    def figures(self) -> None:
        for fig in self.gold.figures:
            cap = self.al.captions.get(fig.id)
            if cap is None:
                self.note("figure", f"{fig.label}: caption not located")
                continue
            label = self.al.caption_labels.get(fig.id, fig.label)
            if not _is_figure_label(label):
                self.note("figure", f"{fig.id}: label {label!r} is not a figure label; no test")
                continue
            self.add("figure", {"label": label, "caption_start": _words(fig.caption, 6)},
                     cap.page, appendix=fig.in_appendix)

    def urls(self) -> None:
        links: dict[str, int] = {}
        for pa in self.index.atoms.pages:
            for lk in pa.links:
                if lk.kind == "uri" and lk.uri:
                    links.setdefault(_norm_url(lk.uri), pa.index)
        for url in self.gold.urls:
            nu = _norm_url(url)
            if not nu:
                continue
            cands = self.index.candidates(nu)
            page = cands[0].page if cands else None
            if page is None:
                page = links.get(nu)
            if page is None:
                self.note("url", url)
                continue
            self.add("url", {"url": url}, page)

    def metadata(self) -> None:
        def on_page0(s: str) -> bool:
            return bool(squash(s)) and any(c.page == 0 for c in self.index.candidates(s))

        if self.gold.title and on_page0(self.gold.title):
            self.add("metadata_title", {"title": self.gold.title}, 0)
        else:
            self.note("metadata", f"title not on page 0: {self.gold.title[:80]}")
        names = [a.name for a in self.gold.authors]
        if names and all(on_page0(n) for n in names):
            self.add("metadata_authors", {"names": names}, 0)
        elif names:
            self.note("metadata", "not every author name is on page 0")
        if self.index.n_pages:
            page0 = "\n".join(ln.text for ln in self.index.atoms.pages[0].lines)
            for a in self.gold.authors:
                for em in a.emails:
                    if em in page0:
                        self.add("metadata_email", {"email": em}, 0)
                    else:
                        self.note("metadata", f"email not on page 0: {em}")


def _norm_url(url: str) -> str:
    u = url.strip()
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u)
    u = re.sub(r"^www\.", "", u, flags=re.IGNORECASE)
    u = u.rstrip("/")
    return squash(u)


def generate(gold: GoldDoc, index: PdfIndex, alignment: Alignment, *, paper_id: str,
             pdf_id: str, style: str, split: str) -> tuple[list[BenchTest], list[str]]:
    """Tests for one (paper, pdf) plus review notes ("<kind>: <message>")."""
    g = _Gen(gold, index, alignment, paper_id=paper_id, pdf_id=pdf_id, style=style,
             split=split)
    frags = g.located_fragments()
    g.text_present(frags)
    g.order(frags)
    g.furniture()
    g.headings()
    g.in_section(frags)
    g.tables()
    g.footnotes()
    g.references()
    g.citations()
    g.equations()
    g.figures()
    g.urls()
    g.metadata()
    return g.tests, g.notes


# ---------------------------------------------------------------- outputs

MAX_NOTE_LINES = 200


def _notes_md(pdf_id: str, notes: list[str]) -> str:
    groups: dict[str, list[str]] = {}
    for n in notes:
        kind, _, msg = n.partition(": ")
        groups.setdefault(kind, []).append(msg)
    lines = [f"# Unlocated / skipped gold items ({pdf_id})", ""]
    for kind in sorted(groups):
        lines += [f"## {kind} ({len(groups[kind])})", ""]
        lines += [f"- {m}" for m in groups[kind]]
        lines.append("")
    if len(lines) > MAX_NOTE_LINES:
        lines = lines[:MAX_NOTE_LINES - 1] + [f"... ({len(notes)} notes in total, truncated)"]
    return "\n".join(lines).rstrip("\n") + "\n"


def write_outputs(out_dir: str | Path, alignment: Alignment, tests: list[BenchTest],
                  notes: list[str], *, blind: bool = False,
                  use_overrides: bool = True) -> list[BenchTest]:
    """Write alignment, tests (after overrides) and review notes; return final tests.

    `blind` (test and gen papers, addendum §27.1): no ``review/`` notes are written (a stale
    notes file of this pdf is removed). `use_overrides`: apply an existing
    ``overrides.yaml`` (gold corrections; True for dev and test, False for gen). The
    overrides file is only ever read, never created or modified."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paper_id, pdf_id = alignment.paper_id, alignment.pdf_id
    (out / f"alignment.{pdf_id}.json").write_text(
        json.dumps(alignment.model_dump(mode="json"), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    notes = list(notes)
    ov_path = out / "overrides.yaml"
    if use_overrides and ov_path.exists():
        tests, unknown = apply_overrides(tests, Overrides.load(ov_path), paper_id=paper_id,
                                         pdf_id=pdf_id)
        # ids from the other pdf_id are expected to be unknown here; keep it quiet
        if unknown:
            notes.append(f"overrides: {len(unknown)} override ids not in this PDF's tests")
    tests_path = out / f"tests.{pdf_id}.jsonl"
    dump_tests(tests, tests_path)
    # round trip: what the runner will read must load (unique ids, this pair only)
    tests = load_tests(tests_path, expect=(paper_id, pdf_id))
    review = out / "review"
    if blind:
        (review / f"unlocated.{pdf_id}.md").unlink(missing_ok=True)
        if review.is_dir() and not any(review.iterdir()):
            review.rmdir()
        return tests
    review.mkdir(exist_ok=True)
    (review / f"unlocated.{pdf_id}.md").write_text(_notes_md(pdf_id, notes), encoding="utf-8")
    return tests


# ---------------------------------------------------------------- CLI

def run_one(paper_id: str, pdf_id: str, pdf_path: Path, gold_path: Path, out_dir: Path, *,
            style: str, split: str) -> dict[str, Any]:
    from paperparse.pdf.extract import extract

    gold = GoldDoc.model_validate_json(gold_path.read_text(encoding="utf-8"))
    index = PdfIndex(extract(pdf_path))
    al = align(gold, index, paper_id=paper_id, pdf_id=pdf_id)
    tests, notes = generate(gold, index, al, paper_id=paper_id, pdf_id=pdf_id, style=style,
                            split=split)
    ok = usable(al)
    if not ok:
        notes = [*notes, f"unusable: coverage_body {al.coverage_body:.3f} < "
                         f"{USABLE_COVERAGE}; tests.{pdf_id}.jsonl not written"]
    final = write_outputs(out_dir, al, tests, notes, blind=split in BLIND_SPLITS,
                          use_overrides=split not in UNATTENDED_SPLITS)
    if not ok:
        # an unusable pair is not part of the benchmark: no tests file, so the runner
        # (which selects pairs by tests file) skips it; alignment + review stay for triage
        (Path(out_dir) / f"tests.{pdf_id}.jsonl").unlink(missing_ok=True)
        final = []
    return {"paper_id": paper_id, "pdf_id": pdf_id, "coverage": al.coverage,
            "coverage_body": al.coverage_body, "coverage_appendix": al.coverage_appendix,
            "body_only": body_only(al),
            "rates": al.rates, "tests": dict(sorted(Counter(t.type for t in final).items())),
            "n_tests": len(final), "usable": ok}


GEN_STATUS_HEADER = ("| paper_id | pdf_id | style | coverage | coverage_body | coverage_appendix | "
                     "usable | tests | error |")


def _fmt(x: Any) -> str:
    return f"{x:.3f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else "—"


def gen_status_rows(gold_root: Path, papers_root: Path,
                    entries: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """One row per (paper, pdf) of the generalization set whose PDF exists: coverages,
    usable, number of tests and the generator error (stage: exception class), if any.
    `entries` are (paper_id, style). Nothing about the paper's content is read."""
    from paperparse.bench.blind import generator_errors

    rows = []
    for pid, style in entries:
        gold_dir = Path(gold_root) / pid
        errs = generator_errors(gold_dir)
        for pdf_id in ("arxiv", "venue"):
            if not (Path(papers_root) / pid / f"{pdf_id}.pdf").is_file():
                continue
            al: dict[str, Any] = {}
            al_path = gold_dir / f"alignment.{pdf_id}.json"
            if al_path.is_file():
                try:
                    al = json.loads(al_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    al = {}
            tp = gold_dir / f"tests.{pdf_id}.jsonl"
            n = (sum(1 for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip())
                 if tp.is_file() else 0)
            mine = {k: v for k, v in errs.items() if ":" not in k or k == f"testgen:{pdf_id}"}
            error = "; ".join(f"{k}: {v}" for k, v in sorted(mine.items()))
            if not error and not (gold_dir / "gold.json").is_file():
                error = "no gold.json"
            body = al.get("coverage_body")
            ok = (not error and tp.is_file() and isinstance(body, (int, float))
                  and body >= USABLE_COVERAGE)
            rows.append({"paper_id": pid, "pdf_id": pdf_id, "style": style,
                         "coverage": al.get("coverage"), "coverage_body": body,
                         "coverage_appendix": al.get("coverage_appendix"), "usable": ok,
                         "tests": n if ok else 0, "error": error})
    return rows


def write_gen_status(gold_root: Path, papers_root: Path,
                     entries: list[tuple[str, str]], *,
                     title: str = "Generalization gold set status") -> Path:
    """`<gold_root>/STATUS.md` for an unattended set (gen, shadow): one line per pair."""
    rows = gen_status_rows(gold_root, papers_root, entries)
    L = [f"# {title}",
         "",
         "Built unattended (addendum §27.1, PKG-20261116-33): no spot-fixes, no overrides, "
         "no review artifacts. Usable = coverage_body >= "
         f"{USABLE_COVERAGE} and no generator error. Do not open the papers or their tests.",
         "",
         GEN_STATUS_HEADER,
         "|---|---|---|---:|---:|---:|---|---:|---|"]
    for r in rows:
        L.append(f"| {r['paper_id']} | {r['pdf_id']} | {r['style']} | {_fmt(r['coverage'])} | "
                 f"{_fmt(r['coverage_body'])} | {_fmt(r['coverage_appendix'])} | "
                 f"{'yes' if r['usable'] else 'no'} | {r['tests']} | {r['error'] or '—'} |")
    L.append("")
    out = Path(gold_root) / "STATUS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    from paperparse.bench.blind import (
        GOLD_ROOT, clear_generator_error, generator_errors, gold_root_for, is_blind,
        is_unattended, record_generator_error)
    from paperparse.bench.manifest import (
        PAPERS_ROOT, PROJECT_ROOT, active_entries, load_manifest)

    ap = argparse.ArgumentParser(prog="python -m paperparse.bench.testgen",
                                 description="Locate gold in PDFs and generate bench tests.")
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--paper", action="append", help="paper id (repeatable)")
    sel.add_argument("--all", action="store_true",
                     help="every paper of the active set (bench/active.yaml)")
    ap.add_argument("--pdf", choices=["arxiv", "venue"], help="only this PDF (default: both)")
    ap.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "bench" / "papers.yaml")
    ap.add_argument("--active", type=Path, default=None,
                    help="active set (default: active.yaml next to the manifest)")
    ap.add_argument("--papers-root", type=Path, default=PAPERS_ROOT)
    ap.add_argument("--gold-root", type=Path, default=None,
                    help="default: bench/gold, bench/gold_gen for gen-split papers, "
                         "bench/gold_shadow for shadow-split papers")
    a = ap.parse_args(argv)

    manifest = load_manifest(a.manifest)
    active = active_entries(a.manifest, a.active)
    splits = {p.paper_id: p.split for p in manifest.papers}
    splits.update({e.paper_id: e.split for e in active})  # effective (inherited) split
    entries = ([manifest.get(e.paper_id) for e in active] if a.all
               else [manifest.get(p) for p in a.paper])
    pdf_ids = [a.pdf] if a.pdf else ["arxiv", "venue"]
    gen_roots: dict[Path, str] = {}  # unattended gold root -> its split
    rc = 0
    for entry in entries:
        split = splits[entry.paper_id]
        root = a.gold_root if a.gold_root is not None else gold_root_for(split)
        blind = is_blind(split)
        gold_dir = root / entry.paper_id
        gold_path = gold_dir / "gold.json"
        if is_unattended(split):
            gen_roots[root] = split
        for pdf_id in pdf_ids:
            pdf_path = a.papers_root / entry.paper_id / f"{pdf_id}.pdf"
            if not pdf_path.exists():
                print(f"{entry.paper_id}/{pdf_id}: skipped (no PDF)")
                continue
            if not gold_path.exists():
                print(f"{entry.paper_id}/{pdf_id}: skipped (no gold.json)")
                continue
            stage = f"testgen:{pdf_id}"
            upstream = {k: v for k, v in generator_errors(gold_dir).items() if ":" not in k}
            if is_unattended(split) and upstream:
                # a gold generator crashed on this paper: unusable, no tests file
                (gold_dir / f"tests.{pdf_id}.jsonl").unlink(missing_ok=True)
                print(f"{entry.paper_id}/{pdf_id}: skipped (generator error: "
                      f"{', '.join(sorted(upstream))})")
                continue
            try:
                s = run_one(entry.paper_id, pdf_id, pdf_path, gold_path, gold_dir,
                            style=entry.style, split=split)
            except Exception as exc:  # report and continue with the next paper
                if is_unattended(split):
                    record_generator_error(gold_dir, stage, exc)
                    (gold_dir / f"tests.{pdf_id}.jsonl").unlink(missing_ok=True)
                msg = type(exc).__name__ if blind else f"{type(exc).__name__}: {exc}"
                print(f"{entry.paper_id}/{pdf_id}: ERROR {msg}")
                rc = 1
                continue
            if is_unattended(split):
                clear_generator_error(gold_dir, stage)
            types = ", ".join(f"{k}={v}" for k, v in s["tests"].items())
            app = s["coverage_appendix"]
            print(f"{entry.paper_id}/{pdf_id}: coverage={s['coverage']:.3f} "
                  f"body={s['coverage_body']:.3f} "
                  f"appendix={'-' if app is None else f'{app:.3f}'} "
                  f"usable={s['usable']} body_only={s['body_only']} "
                  f"tests={s['n_tests']} [{types}]")
    titles = {"gen": "Generalization gold set status", "shadow": "Shadow fold (fold C) gold set status"}
    for root, rsplit in sorted(gen_roots.items()):
        if root.resolve() == GOLD_ROOT.resolve():
            continue  # bench/gold/STATUS.md is the curated dev/test status file
        entries_ = [(e.paper_id, manifest.get(e.paper_id).style) for e in active
                    if e.split == rsplit]
        path = write_gen_status(root, a.papers_root, entries_, title=titles[rsplit])
        print(f"{rsplit} status written to {path}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
