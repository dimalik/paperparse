"""Stage `citations` (DESIGN §10.2, §24; PKG-25).

Finds in-text citation mentions and links them to `Reference`s, records other internal
cross-references, and collects URLs with a host-based resource classification. Every
mention, xref and link span is an exact range of `Block.text` (P1).

Resolution order:
1. **PDF internal links** — the block text under each link rect becomes a mention
   (destination inside a bibliography entry) or an `XRef` (destination at a caption,
   float content, equation, heading or footnote block). Destinations are matched
   column-aware: only lines/blocks whose horizontal extent holds the destination x.
2. **Citation syntax** — numeric `[3, 5–7]` and author-year `Name et al. (2019)` markers
   in the remaining text, resolved by label/index or by first-author surname + year.
3. **LLM** — markers still unresolved go to a text-only call that answers with a
   reference id (enum) or null.
4. **Groups** (`citations.group_mentions`) — adjacent mentions separated only by list
   punctuation become one mention carrying all their references.

No paper-specific logic (P10); figures and tables are reached through their caption and
member blocks only, never through boxes (P11).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from paperparse import textnorm
from paperparse.context import ParseContext, block_char_boxes, offsets_for_rect
from paperparse.geometry import intersect, area, union
from paperparse.llm import CacheMiss, LLMBadOutput, LLMError, LLMUnavailable, concurrency
from paperparse.llm.concurrency import ChatRequest
from paperparse.llm.prompts import citations as prompt
from paperparse.model import (FLOW_ROLES, FURNITURE_ROLES, Block, CitationMention, Document,
                              InlineAnn, Link, Reference, Resource, XRef)
from paperparse.pdf.atoms import LinkAtom, Line, Point

NAME = "citations"
LLM_BATCH = 30  # mentions per resolve call (package spec)

__all__ = [
    "NAME", "NUMERIC_RE", "LOCATOR_RE", "AUTHOR_YEAR_RE", "URL_RE", "reference_lines_by_ref",
    "reference_at", "target_at", "mention_style", "LinkResults", "mentions_from_links",
    "MarkerResults", "mentions_from_markers", "resolve_with_llm", "group_mentions",
    "RangeStats", "numeric_range_brackets", "join_numeric_ranges",
    "collect_links",
    "normalize_url", "classify_url", "classify_resources", "run",
]

# §10.2 regexes
NUMERIC_RE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
AUTHOR_YEAR_RE = re.compile(
    r"\(?([A-Z][\w'’-]+(?: et al\.| and [A-Z][\w'’-]+| & [A-Z][\w'’-]+)?),?\s*\(?"
    r"((?:19|20)\d{2}[a-z]?)\)?")
_STYLE_NUMERIC = re.compile(r"^\[?\d+[a-z]?\]?$")
_YEAR4 = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_YEAR_TOKEN = re.compile(r"(?<![\w.])((?:19|20)\d{2})([a-z]?)(?![\w])")
_NUM_LABEL = re.compile(r"^\[?\s*(\d+)\s*[\].]?$")
# PKG-82 R: a range part inside a numeric bracket; the text joining two bracketed numbers
_RANGE_PART = re.compile(r"\d+\s*[-–]\s*\d+")
_RANGE_JOIN = re.compile(r"\s*[-–]\s*")
# PKG-137 G: a link text of digits only
_DIGITS = re.compile(r"[0-9]+")
# PKG-82 L: `[numbers sep pinpoint]` — numbers as NUMERIC_RE accepts them, `,` or `;`, then
# a pinpoint of at most 40 characters: a word of >= 2 letters, an abbreviation ending in a
# period, or `§`, followed by a token holding a digit or a roman numeral, then anything
# without brackets up to `]`
_ROMAN = r"(?=[IVXivx])(?:X{0,3}(?:IX|IV|V?I{0,3})|x{0,3}(?:ix|iv|v?i{0,3}))(?![^\W\d_])"
LOCATOR_RE = re.compile(
    r"\[(\d+(?:\s*[-–,]\s*\d+)*)\s*[,;]\s*"
    r"(?=[^\[\]]{1,40}\])"
    r"(?:§\s*|(?:[^\W\d_]{2,}|[^\W\d_]+\.)\s+)"
    r"(?:[^\s\[\]]*\d[^\s\[\]]*|" + _ROMAN + r")"
    r"[^\[\]]*\]")

# URLs: scheme, www., or a bare code-host path not preceded by a host/path character
URL_RE = re.compile(r"(?:https?://|(?<![\w./@-])www\.|(?<![\w./@-])github\.com/)[^\s<>\"]+")
_URL_TAIL = re.compile(r"[^\s<>\"]+")
_URL_SPECIAL = set("/._=?#&%~:-")
_DOMAIN_START = re.compile(r"^[a-z0-9-]+\.[a-z]{2,}")
_TRAIL_PUNCT = ".,;:"
_CLOSE_OPEN = {")": "(", "]": "[", "}": "{"}

LINK_BLOCK_ROLES = FLOW_ROLES | {"figure_caption", "table_caption", "footnote", "table_body"}
MARKER_BLOCK_ROLES = (FLOW_ROLES - {"reference_entry"}) | {"figure_caption", "table_caption",
                                                           "footnote"}

# §10.2 host table
_CODE_HOSTS = ("github.com", "gitlab.com", "bitbucket.org", "codeberg.org", "sourceforge.net")
_PAPER_HOSTS = ("arxiv.org", "doi.org", "aclanthology.org", "openreview.net")
_DATASET_HOSTS = ("zenodo.org", "figshare.com")


# ---------------------------------------------------------------- small helpers

def _blocks(doc: Document) -> dict[str, Block]:
    return {b.id: b for b in doc.blocks}


def _on_host(host: str, base: str) -> bool:
    return host == base or host.endswith("." + base)


def _in_column(x0: float, x1: float, px: float, tol: float) -> bool:
    """Destination x lies in [x0 - tol, x1]: anchors sit at or just left of a column."""
    return x0 - tol <= px <= x1


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def _trim_citation(text: str, s: int, e: int) -> tuple[int, int]:
    """Whitespace, a leading '(' that opens the citation, separators and unmatched ')'."""
    s, e = _trim(text, s, e)
    changed = True
    while changed and s < e:
        changed = False
        if text[s] == "(" and e - s > 1:
            s += 1
            changed = True
        elif text[e - 1] in ",;" and e - s > 1:
            e -= 1
            changed = True
        elif text[e - 1] in ")]":
            seg = text[s:e]
            close, open_ = text[e - 1], _CLOSE_OPEN[text[e - 1]]
            if seg.count(close) > seg.count(open_) and e - s > 1:
                e -= 1
                changed = True
        s2, e2 = _trim(text, s, e)
        changed = changed or (s2, e2) != (s, e)
        s, e = s2, e2
    return s, e


def mention_style(text: str) -> str:
    """`numeric` for `[12]`-like text, `author_year` for a year or a capitalised start."""
    if _STYLE_NUMERIC.match(text):
        return "numeric"
    if _YEAR4.search(text) or (text[:1].isupper()):
        return "author_year"
    return "other"


def _is_internal(lk: LinkAtom) -> bool:
    return (lk.kind in ("goto", "named") and lk.dest_page is not None
            and lk.dest_point is not None)


# ---------------------------------------------------------------- reference lines

def reference_lines_by_ref(ctx: ParseContext) -> dict[str, list[Line]]:
    """Text-layer lines of each reference, rebuilt from the bibliography lines.

    `Reference` stores no line ids; the references stage builds each entry from a run
    of consecutive bibliography lines whose canonical join is `raw`, so the runs are
    recovered by exact `raw` equality, scanning forward (with a small resync window).
    """
    key = f"{NAME}.ref_lines"
    if key in ctx.scratch:
        return ctx.scratch[key]
    from paperparse.stages.references import reference_lines

    doc = ctx.doc
    assert doc is not None
    out: dict[str, list[Line]] = {}
    lines = reference_lines(ctx) if ctx.atoms is not None else []
    p = 0
    for ref in doc.references:
        found = False
        for q in range(p, min(p + 6, len(lines))):
            for k in range(1, len(lines) - q + 1):
                joined = textnorm.join_lines([ln.text for ln in lines[q:q + k]],
                                             ctx.lexicon).text
                if joined == ref.raw:
                    out[ref.id] = lines[q:q + k]
                    p, found = q + k, True
                    break
                if len(joined) > len(ref.raw) + 2:
                    break
            if found:
                break
        if not found:
            out[ref.id] = []
    ctx.scratch[key] = out
    return out


def reference_at(ctx: ParseContext, page: int, point: Point) -> Reference | None:
    """The reference a link destination on `page` points at, or None (column-aware).

    Among references whose first line on `page` lies in the destination's column, the
    one whose first line has the smallest top y >= point.y - h (h = that line's height);
    else the reference one of whose (in-column) line boxes contains the point.
    """
    doc = ctx.doc
    assert doc is not None
    tol = ctx.config.citations.column_tol
    px, py = point
    by_ref = reference_lines_by_ref(ctx)
    best: tuple[float, Reference] | None = None
    for ref in doc.references:
        on_page = [ln for ln in by_ref.get(ref.id, []) if ln.page == page]
        if not on_page:
            continue
        first = on_page[0]
        x0, y0, x1, y1 = first.bbox
        if not _in_column(x0, x1, px, tol):
            continue
        if y0 >= py - (y1 - y0) and (best is None or y0 < best[0]):
            best = (y0, ref)
    if best is not None:
        # a non-bibliography block between the destination and that line (same column)
        # means the destination is something else, e.g. a float above the bibliography
        between = [b for b in doc.blocks
                   if b.page == page and b.role != "reference_entry"
                   and b.role not in FURNITURE_ROLES
                   and _in_column(b.bbox[0], b.bbox[2], px, tol)
                   and py - 1.0 <= b.bbox[1] < best[0] - 1.0]
        if not between:
            return best[1]
    for ref in doc.references:
        for ln in by_ref.get(ref.id, []):
            x0, y0, x1, y1 = ln.bbox
            if ln.page == page and x0 <= px <= x1 and y0 <= py <= y1:
                return ref
    return None


def target_at(ctx: ParseContext, page: int, point: Point) -> tuple[str, str | None]:
    """(target kind, id) for a non-reference destination, via the nearest block.

    The nearest block in the destination's column whose top y >= point.y - h (h = its
    first line's height) decides: a figure/table caption block or a member block of a
    figure (`text_block_ids`) / table (`body_block_ids`); an equation's block; a heading
    (its section); a footnote block; otherwise ("other", None). Never uses float boxes.
    """
    doc = ctx.doc
    assert doc is not None
    tol = ctx.config.citations.column_tol
    px, py = point
    best: tuple[float, Block] | None = None
    for b in doc.blocks:
        if b.page != page or not _in_column(b.bbox[0], b.bbox[2], px, tol):
            continue
        try:
            fl = ctx.line(b.line_ids[0]).bbox
            h = fl[3] - fl[1]
        except (AssertionError, KeyError, IndexError):
            h = 0.0
        top = b.bbox[1]
        if top >= py - h:
            dist = abs(top - py)
            if best is None or dist < best[0]:
                best = (dist, b)
    if best is None:
        return "other", None
    bid = best[1].id
    for f in doc.figures:
        if bid in f.caption_block_ids:
            return "figure", f.id
    for t in doc.tables:
        if bid in t.caption_block_ids:
            return "table", t.id
    for f in doc.figures:
        if bid in f.text_block_ids:
            return "figure", f.id
    for t in doc.tables:
        if bid in t.body_block_ids:
            return "table", t.id
    for e in doc.equations:
        if e.block_id == bid:
            return "equation", e.id
    for s in doc.sections:
        if s.heading_block_id == bid:
            return "section", s.id
    for fn in doc.footnotes:
        if bid in fn.block_ids:
            return "footnote", fn.id
    return "other", None


# ---------------------------------------------------------------- mentions from links

@dataclass
class _Hit:
    block: Block
    start: int
    end: int
    kind: str  # "cite" or an XRef target_kind
    target: str | None


@dataclass
class LinkResults:
    mentions: list[CitationMention] = field(default_factory=list)
    xrefs: list[XRef] = field(default_factory=list)
    n_raw: int = 0  # link-derived mentions + xrefs before merging
    n_unmapped: int = 0
    n_internal: int = 0  # internal links with a resolved destination


def _owning_block(blocks: list[Block], rect) -> Block | None:
    best: tuple[float, Block] | None = None
    for b in blocks:
        inter = intersect(b.bbox, rect)
        if inter is None:
            continue
        a = area(inter)
        if a > 0 and (best is None or a > best[0]):
            best = (a, b)
    return best[1] if best else None


def mentions_from_links(ctx: ParseContext) -> LinkResults:
    doc = ctx.doc
    assert doc is not None and ctx.atoms is not None
    res = LinkResults()
    by_page: dict[int, list[Block]] = {}
    for b in doc.blocks:
        if b.role in LINK_BLOCK_ROLES:
            by_page.setdefault(b.page, []).append(b)
    hits: list[_Hit] = []
    for pa in ctx.atoms.pages:
        for lk in pa.links:
            if not _is_internal(lk):
                continue
            res.n_internal += 1
            blk = _owning_block(by_page.get(lk.page, []), lk.bbox)
            span = offsets_for_rect(ctx, blk, lk.bbox) if blk is not None else None
            if span is not None:
                span = _trim(blk.text, *span)
            if blk is None or span is None or span[0] >= span[1]:
                res.n_unmapped += 1
                ctx.diag("info", "link_unmapped",
                         f"internal link to page {lk.dest_page} maps to no block text",
                         stage=NAME, page=lk.page, block_id=blk.id if blk else None)
                continue
            assert lk.dest_page is not None and lk.dest_point is not None
            ref = reference_at(ctx, lk.dest_page, lk.dest_point)
            if ref is not None:
                hits.append(_Hit(blk, span[0], span[1], "cite", ref.id))
            else:
                kind, tid = target_at(ctx, lk.dest_page, lk.dest_point)
                hits.append(_Hit(blk, span[0], span[1], kind, tid))
    res.n_raw = len(hits)

    # merge: same block, same target, ranges at most 2 characters apart
    hits.sort(key=lambda h: (h.block.id, h.kind, h.target or "", h.start, h.end))
    merged: list[_Hit] = []
    for h in hits:
        last = merged[-1] if merged else None
        if (last is not None and last.block.id == h.block.id and last.kind == h.kind
                and last.target == h.target and h.start - last.end <= 2):
            last.end = max(last.end, h.end)
            last.start = min(last.start, h.start)
        else:
            merged.append(_Hit(h.block, h.start, h.end, h.kind, h.target))
    bracket_span = ctx.config.citations.link_bracket_span
    for h in merged:
        text = h.block.text
        if h.kind == "cite":
            s, e = _trim_citation(text, h.start, h.end)
            # "Name (2019" with the closing parenthesis just outside the link rect
            if (e < len(text) and text[e] == ")"
                    and text[s:e].count("(") > text[s:e].count(")")):
                e += 1
            # PKG-137 G: digits only, directly inside `[` `]` -> the brackets belong to it
            if (bracket_span and _DIGITS.fullmatch(text[s:e]) and s > 0
                    and text[s - 1] == "[" and e < len(text) and text[e] == "]"):
                s, e = s - 1, e + 1
            res.mentions.append(CitationMention(
                id="", block_id=h.block.id, start=s, end=e, text=text[s:e],
                style=mention_style(text[s:e]), ref_ids=[h.target] if h.target else [],
                source="pdf_link", resolved=True))
        else:
            res.xrefs.append(XRef(block_id=h.block.id, start=h.start, end=h.end,
                                  text=text[h.start:h.end], target_kind=h.kind,
                                  target_id=h.target))
    return res


# ---------------------------------------------------------------- mentions from markers

@dataclass
class MarkerResults:
    mentions: list[CitationMention] = field(default_factory=list)
    numeric_skipped: bool = False
    numeric_out_of_range: int = 0  # numeric_gate "marker": markers with an unmapped number
    author_year_skipped: bool = False


def _numeric_label(ref: Reference) -> int | None:
    if ref.label is None:
        return None
    m = _NUM_LABEL.match(ref.label.strip())
    return int(m.group(1)) if m else None


def _numeric_bibliography(refs: list[Reference]) -> bool:
    """More than half of the references carry a numeric label ([12] or 12.)."""
    return bool(refs) and sum(_numeric_label(r) is not None for r in refs) * 2 > len(refs)


def _expand_numbers(inner: str) -> list[int] | None:
    out: list[int] = []
    for part in inner.split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b < a:
                return None
            out.extend(range(a, b + 1))
        elif part.isdigit():
            out.append(int(part))
        else:
            return None
    return out


_SPLIT_AUTHORS = re.compile(r",|\band\b|&|;")


def _first_author_words(ref: Reference) -> set[str]:
    """Casefolded words of the first author: `fields.authors[0]`, else the start of raw."""
    if ref.fields.authors:
        seg = ref.fields.authors[0]
    else:
        raw = ref.raw
        if ref.label and raw.startswith(ref.label):
            raw = raw[len(ref.label):]
        seg = _SPLIT_AUTHORS.split(raw.strip(), maxsplit=1)[0]
        seg = seg.split(". ")[0] if len(seg) > 60 else seg
    return {w.casefold() for w in re.findall(r"[^\W\d_][\w'’-]*", seg)}


def _ref_years(ref: Reference) -> set[str]:
    """Year tokens of a reference ("2019", "2019a"): the year field, else those in raw."""
    raw_years = {a + b for a, b in _YEAR_TOKEN.findall(ref.raw)}
    if ref.fields.year:
        y = ref.fields.year.strip()
        out = {y}
        out.update(t for t in raw_years if t[:4] == y[:4] and len(t) == 5)
        return out
    return raw_years


def _year_match(year: str, ref_years: set[str]) -> bool:
    if len(year) == 5:
        return year in ref_years
    return any(y[:4] == year for y in ref_years)


def _surname(name: str) -> str:
    return name.split()[0].casefold()


def _overlaps(s: int, e: int, ranges: list[tuple[int, int]]) -> bool:
    return any(s < re_ and rs < e for rs, re_ in ranges)


def mentions_from_markers(ctx: ParseContext,
                          taken: dict[str, list[tuple[int, int]]] | None = None
                          ) -> MarkerResults:
    """Numeric and author-year markers in flow, caption and footnote blocks.

    `taken` = block id -> ranges of link-derived mentions; overlapping markers are
    skipped. `citations.numeric_gate`: "document" uses numeric markers only when the
    largest cited number is <= the number of references; "marker" decides per marker (a
    marker none of whose numbers maps to a reference is not a mention; one with some
    unmapped numbers stays unresolved). Author-year markers run only when the
    bibliography is not numerically labelled.
    """
    doc = ctx.doc
    assert doc is not None
    taken = taken or {}
    refs = doc.references
    out = MarkerResults()
    blocks = [b for b in doc.blocks if b.role in MARKER_BLOCK_ROLES]

    # -- numeric
    found: list[tuple[Block, int, int, list[int]]] = []
    locator = ctx.config.citations.numeric_locator
    for b in blocks:
        ms = list(NUMERIC_RE.finditer(b.text))
        if locator:  # PKG-82 L: `[7, Theorem 5]` cites 7 (the pinpoint is not stored)
            ms = sorted([*ms, *LOCATOR_RE.finditer(b.text)], key=lambda m: m.start())
        for m in ms:
            if _overlaps(m.start(), m.end(), taken.get(b.id, [])):
                continue
            ns = _expand_numbers(m.group(1))
            if ns:  # a descending range is not a citation
                found.append((b, m.start(), m.end(), ns))
    if found:
        top = max(max(ns) for *_, ns in found)
        per_marker = ctx.config.citations.numeric_gate == "marker"
        if top > len(refs) and not per_marker:
            out.numeric_skipped = True
            ctx.diag("info", "numeric_markers_skipped",
                     f"{len(found)} numeric markers not used: largest cited number "
                     f"{top} vs {len(refs)} references", stage=NAME)
        else:
            by_label = {n: r for r in refs if (n := _numeric_label(r)) is not None}
            use_label = _numeric_bibliography(refs)
            n_partial = n_dropped = 0
            for b, s, e, ns in found:
                ids: list[str] = []
                missing = False
                for n in ns:
                    r = (by_label.get(n) if use_label
                         else (refs[n - 1] if 1 <= n <= len(refs) else None))
                    if r is None:
                        missing = True
                    elif r.id not in ids:
                        ids.append(r.id)
                if per_marker and missing:
                    # a marker is a citation only if at least one of its numbers maps
                    if not ids:
                        n_dropped += 1
                        continue
                    n_partial += 1
                out.mentions.append(CitationMention(
                    id="", block_id=b.id, start=s, end=e, text=b.text[s:e], style="numeric",
                    ref_ids=ids, source="marker_match", resolved=bool(ids) and not missing))
            if n_partial or n_dropped:
                out.numeric_out_of_range = n_partial + n_dropped
                ctx.diag("info", "numeric_markers_out_of_range",
                         f"{n_partial + n_dropped} of {len(found)} numeric markers cite a "
                         f"number without a reference: {n_partial} kept unresolved, "
                         f"{n_dropped} not used; largest cited number {top} vs "
                         f"{len(refs)} references", stage=NAME)

    # -- author-year
    ay: list[tuple[Block, re.Match[str]]] = []
    for b in blocks:
        for m in AUTHOR_YEAR_RE.finditer(b.text):
            if not _overlaps(m.start(), m.end(), taken.get(b.id, [])):
                ay.append((b, m))
    if ay and _numeric_bibliography(refs):
        out.author_year_skipped = True
        ctx.diag("info", "author_year_markers_skipped",
                 f"{len(ay)} author-year markers not used: the bibliography is numerically "
                 f"labelled", stage=NAME)
        return out
    words = {r.id: _first_author_words(r) for r in refs}
    years = {r.id: _ref_years(r) for r in refs}
    for b, m in ay:
        s, e = _trim_citation(b.text, m.start(), m.end())
        sur, year = _surname(m.group(1)), m.group(2)
        cands = [r for r in refs if sur in words[r.id] and _year_match(year, years[r.id])]
        ok = len(cands) == 1
        out.mentions.append(CitationMention(
            id="", block_id=b.id, start=s, end=e, text=b.text[s:e], style="author_year",
            ref_ids=[cands[0].id] if ok else [], source="marker_match", resolved=ok))
    return out


# ---------------------------------------------------------------- numeric ranges

@dataclass
class RangeStats:
    """Counts of the `numeric_ranges` diagnostic (PKG-82 R)."""
    expanded: int = 0  # brackets that became one mention of every number
    added: int = 0  # numbers cited by an expanded bracket / joined range and not linked
    unmapped: int = 0  # left unchanged: some number has no reference with that label
    conflict: int = 0  # left unchanged: a link in the bracket points outside its numbers
    joined: int = 0  # `[6]–[8]` ranges joined into one mention

    def any(self) -> bool:
        return bool(self.expanded or self.added or self.unmapped or self.conflict
                    or self.joined)


def _labels(refs: list[Reference]) -> tuple[dict[int, Reference], dict[str, int | None]]:
    """(printed number -> reference, reference id -> printed number); as the marker pass."""
    by_label = {n: r for r in refs if (n := _numeric_label(r)) is not None}
    return by_label, {r.id: _numeric_label(r) for r in refs}


def numeric_range_brackets(ctx: ParseContext, links: list[CitationMention],
                           stats: RangeStats) -> list[CitationMention]:
    """PKG-82 R, one bracket: `[11–13]` whose link mentions cover only some numbers.

    For every NUMERIC_RE bracket with a range part in a marker-role block that contains
    link-derived mentions: if every number maps to a reference by its printed label and
    every contained link's reference has a label among the numbers, the contained link
    mentions are replaced by one mention spanning the bracket, `ref_ids` in ascending
    number order (`pdf_link` if every number was linked, else `marker_match`).
    Otherwise the bracket is left unchanged and counted. Never uses reference positions.
    Returns the new list of link mentions (kept + bracket mentions).
    """
    doc = ctx.doc
    assert doc is not None
    refs = doc.references
    if not links or not _numeric_bibliography(refs):
        return links
    by_label, label_of = _labels(refs)
    by_block: dict[str, list[CitationMention]] = {}
    for cm in links:
        by_block.setdefault(cm.block_id, []).append(cm)
    drop: set[int] = set()
    added: list[CitationMention] = []
    for b in doc.blocks:
        if b.role not in MARKER_BLOCK_ROLES or b.id not in by_block:
            continue
        cms = by_block[b.id]
        for m in NUMERIC_RE.finditer(b.text):
            if not _RANGE_PART.search(m.group(1)):
                continue
            ns = _expand_numbers(m.group(1))
            if not ns:
                continue
            s, e = m.start(), m.end()
            inside = [c for c in cms if s <= c.start and c.end <= e]
            if not inside:
                continue
            if any(n not in by_label for n in ns):
                stats.unmapped += 1
                continue
            ins = {id(c) for c in inside}
            crossing = any(c.start < e and s < c.end for c in cms if id(c) not in ins)
            linked = [label_of.get(r) for c in inside for r in c.ref_ids]
            if crossing or any(not c.ref_ids for c in inside) or any(
                    n not in ns for n in linked):
                stats.conflict += 1
                continue
            nums = sorted(set(ns))
            stats.expanded += 1
            stats.added += sum(1 for n in nums if n not in linked)
            drop.update(id(c) for c in inside)
            added.append(CitationMention(
                id="", block_id=b.id, start=s, end=e, text=b.text[s:e], style="numeric",
                ref_ids=[by_label[n].id for n in nums],
                source="pdf_link" if all(n in linked for n in nums) else "marker_match",
                resolved=True))
    if not added:
        return links
    return [*(c for c in links if id(c) not in drop), *added]


def join_numeric_ranges(doc: Document, mentions: list[CitationMention],
                        stats: RangeStats) -> list[CitationMention]:
    """PKG-82 R, two brackets: `[6]–[8]` cites 6, 7 and 8.

    Two numeric-style mentions of one block, each with exactly one reference whose
    printed labels are a < b, with only `-` / `–` (and whitespace) between them and not
    inside one bracket (that case is `numeric_range_brackets`'), become one mention
    from the first start to the second end with the references labelled a … b; all
    must map by label, else nothing changes. `source` is `pdf_link` only if every
    number was linked.
    """
    refs = doc.references
    if not mentions or not _numeric_bibliography(refs):
        return mentions
    by_label, label_of = _labels(refs)
    blocks = _blocks(doc)
    by_block: dict[str, list[CitationMention]] = {}
    for cm in mentions:
        by_block.setdefault(cm.block_id, []).append(cm)
    out: list[CitationMention] = []
    changed = False
    for bid, ms in by_block.items():
        text = blocks[bid].text
        brackets = [(m.start(), m.end()) for m in NUMERIC_RE.finditer(text)]
        ms = sorted(ms, key=lambda c: (c.start, c.end))
        i = 0
        while i < len(ms):
            x = ms[i]
            y = ms[i + 1] if i + 1 < len(ms) else None
            if y is not None and _joinable(text, x, y, label_of, by_label, brackets):
                a, b = label_of[x.ref_ids[0]], label_of[y.ref_ids[0]]
                assert a is not None and b is not None
                both = x.source == "pdf_link" and y.source == "pdf_link"
                out.append(CitationMention(
                    id="", block_id=bid, start=x.start, end=y.end, text=text[x.start:y.end],
                    style="numeric", ref_ids=[by_label[n].id for n in range(a, b + 1)],
                    source="pdf_link" if both and b == a + 1 else "marker_match",
                    resolved=True))
                stats.joined += 1
                stats.added += b - a - 1
                changed = True
                i += 2
                continue
            out.append(x)
            i += 1
    return out if changed else mentions


def _joinable(text: str, x: CitationMention, y: CitationMention,
              label_of: dict[str, int | None], by_label: dict[int, Reference],
              brackets: list[tuple[int, int]]) -> bool:
    if x.style != "numeric" or y.style != "numeric":
        return False
    if len(x.ref_ids) != 1 or len(y.ref_ids) != 1 or not (x.resolved and y.resolved):
        return False
    if x.end > y.start or not _RANGE_JOIN.fullmatch(text[x.end:y.start]):
        return False
    a, b = label_of.get(x.ref_ids[0]), label_of.get(y.ref_ids[0])
    if a is None or b is None or not a < b:
        return False
    if any(s <= x.start and y.end <= e for s, e in brackets):
        return False  # one bracket: numeric_range_brackets decides
    return all(n in by_label for n in range(a, b + 1))


# ---------------------------------------------------------------- LLM resolve

def _mention_keys(text: str) -> tuple[set[str], str | None]:
    """Capitalised name tokens and the 4-digit year of a mention."""
    names = {w.casefold() for w in re.findall(r"[A-Z][\w'’-]+", text)}
    names -= {"et", "al", "and"}
    y = _YEAR4.search(text)
    return names, (y.group(0) if y else None)


def _resolve_batch(batch: list[tuple[CitationMention, dict[str, int]]],
                   blocks: dict[str, Block], order: dict[str, int], raw: dict[str, str],
                   max_candidates: int
                   ) -> tuple[list[str], dict[str, CitationMention], ChatRequest]:
    """(candidate ids, mention by id, request) of one resolve batch (the one builder of
    the serial call and the prefetch wave)."""
    total: dict[str, int] = {}
    for _, sc in batch:
        for rid, v in sc.items():
            total[rid] = total.get(rid, 0) + v
    cand_ids = sorted(total, key=lambda rid: (-total[rid], order[rid]))
    cand_ids = sorted(cand_ids[:max(1, max_candidates)], key=order.__getitem__)
    rows: list[tuple[str, str, str]] = []
    by_mid: dict[str, CitationMention] = {}
    for k, (cm, _) in enumerate(batch):
        mid = f"m{k + 1}"
        by_mid[mid] = cm
        text = blocks[cm.block_id].text
        half = max(0, (prompt.CONTEXT_CHARS - (cm.end - cm.start)) // 2)
        lo = max(0, cm.start - half)
        rows.append((mid, cm.text, text[lo:lo + prompt.CONTEXT_CHARS]))
    req = ChatRequest(prompt.build_messages(rows, [(i, raw[i]) for i in cand_ids]),
                      stage=NAME, prompt_version=prompt.VERSION, think=False,
                      temperature=0.0, max_tokens=prompt.max_tokens(len(rows)),
                      json_schema=prompt.schema(list(by_mid), cand_ids))
    return cand_ids, by_mid, req


def resolve_with_llm(ctx: ParseContext, mentions: list[CitationMention]) -> tuple[int, int]:
    """Resolve unresolved `marker_match` mentions with id-only LLM calls.

    Returns (calls attempted, calls that failed). A returned non-null id resolves the
    mention; errors leave mentions unresolved.
    """
    doc = ctx.doc
    assert doc is not None
    cfg = ctx.config.citations
    if not cfg.llm_resolve or ctx.llm is None or not doc.references:
        return 0, 0
    refs = doc.references
    words = {r.id: _first_author_words(r) for r in refs}
    years = {r.id: _ref_years(r) for r in refs}
    blocks = _blocks(doc)

    todo: list[tuple[CitationMention, dict[str, int]]] = []
    for cm in mentions:
        if cm.resolved or cm.source != "marker_match":
            continue
        names, year = _mention_keys(cm.text)
        score: dict[str, int] = {}
        for r in refs:
            sc = 2 * bool(names & words[r.id]) + (year is not None
                                                   and any(y[:4] == year for y in years[r.id]))
            if sc:
                score[r.id] = sc
        if score:
            todo.append((cm, score))
    if not todo:
        return 0, 0

    calls = failed = resolved = 0
    order = {r.id: i for i, r in enumerate(refs)}
    raw = {r.id: r.raw for r in refs}
    # every batch the loop may reach (`max_resolve_calls`), built up front: a batch's
    # request depends only on `todo`, never on earlier answers
    starts = list(range(0, len(todo), LLM_BATCH))[:max(0, cfg.max_resolve_calls)]
    plans = [_resolve_batch(todo[b0:b0 + LLM_BATCH], blocks, order, raw,
                            cfg.max_candidates) for b0 in starts]
    concurrency.prefetch(ctx.llm, (req for _, _, req in plans))
    for cand_ids, by_mid, req in plans:
        calls += 1
        try:
            r = ctx.llm.chat(req.messages, **req.kwargs())
            if r.finish == "length":
                raise LLMBadOutput("citations answer truncated (finish=length)")
            links = (r.parsed or {}).get("links") or []
        except LLMUnavailable as exc:
            failed += 1
            ctx.diag("warn", "citations_llm_failed",
                     f"LLM unavailable ({str(exc)[:120]}); mentions stay unresolved",
                     stage=NAME)
            break
        except (LLMError, CacheMiss) as exc:
            failed += 1
            ctx.diag("warn", "citations_llm_failed",
                     f"{type(exc).__name__}: {str(exc)[:160]}; mentions stay unresolved",
                     stage=NAME)
            continue
        seen: set[str] = set()
        for item in links:
            if not isinstance(item, dict):
                continue
            mid, rid = item.get("mention"), item.get("ref")
            if mid in seen or mid not in by_mid:
                continue
            seen.add(mid)
            if isinstance(rid, str) and rid in cand_ids:
                cm = by_mid[mid]
                cm.ref_ids = [rid]
                cm.resolved = True
                resolved += 1
    if calls > failed:
        ctx.diag("info", "citations_llm_resolved",
                 f"{resolved} of {len(todo)} unresolved mentions resolved by the LLM "
                 f"({calls} calls)", stage=NAME)
    return calls, failed


# ---------------------------------------------------------------- citation groups

_GROUP_SEP = re.compile(r"[\s,;]*")


def _merge_group(text: str, run: list[CitationMention]) -> CitationMention:
    if len(run) == 1:
        return run[0]
    s, e = run[0].start, max(m.end for m in run)
    ids: list[str] = []
    for m in run:
        ids.extend(r for r in m.ref_ids if r not in ids)
    return CitationMention(
        id="", block_id=run[0].block_id, start=s, end=e, text=text[s:e], style=run[0].style,
        ref_ids=ids,
        source="pdf_link" if all(m.source == "pdf_link" for m in run) else "marker_match",
        resolved=all(m.resolved for m in run))


def group_mentions(blocks: dict[str, Block], mentions: list[CitationMention]
                   ) -> list[tuple[CitationMention, list[CitationMention]]]:
    """(group mention, its members) per citation group (DESIGN §10.2, PKG-44).

    Within one block, a maximal run of mentions sorted by start in which the block text
    between consecutive mentions consists only of whitespace, `,` and `;` is one group:
    it spans first start .. last end, its `ref_ids` are the ordered union of the
    members', it is `pdf_link` only if every member is, and resolved only if every member
    is. A single mention is its own group (returned unchanged).
    """
    by_block: dict[str, list[CitationMention]] = {}
    for cm in mentions:
        by_block.setdefault(cm.block_id, []).append(cm)
    out: list[tuple[CitationMention, list[CitationMention]]] = []
    for bid, ms in by_block.items():
        text = blocks[bid].text
        ms = sorted(ms, key=lambda c: (c.start, c.end))
        run = [ms[0]]
        end = ms[0].end
        for cm in ms[1:]:
            if _GROUP_SEP.fullmatch(text[end:cm.start]):  # empty when overlapping
                run.append(cm)
                end = max(end, cm.end)
            else:
                out.append((_merge_group(text, run), run))
                run, end = [cm], cm.end
        out.append((_merge_group(text, run), run))
    return out


# ---------------------------------------------------------------- links

def normalize_url(url: str) -> str:
    """Scheme, `www.` and a trailing `/` removed; casefolded."""
    u = url.strip().casefold()
    u = re.sub(r"^[a-z][a-z0-9+.-]*://", "", u)
    if u.startswith("www."):
        u = u[4:]
    return u.rstrip("/")


def _clean_url_end(s: str) -> str:
    while s:
        if s[-1] in _TRAIL_PUNCT:
            s = s[:-1]
        elif s[-1] in _CLOSE_OPEN and s.count(s[-1]) > s.count(_CLOSE_OPEN[s[-1]]):
            s = s[:-1]
        else:
            break
    return s


def _joins_url(prev: str, nxt: str) -> bool:
    """A URL that reaches a line end continues on the next line.

    The next line must start with URL characters (no whitespace first), and the break
    must look URL-internal. When the URL so far ends in sentence punctuation (`.,;:` or
    an unbalanced closing bracket), the next token must be URL-shaped (contain `/` or
    start with a lowercase domain). Otherwise the URL must end with a URL separator
    (`/ - _ = ? # & % ~`) or the next token must contain one. A plain word (`for`,
    `The`) after a complete URL is never joined.
    """
    if not nxt or not prev:
        return False
    tok = _clean_url_end(nxt)
    if _clean_url_end(prev) != prev:
        # ends like a sentence ("…/faq)." or "https://blog."): join only when the next
        # token is itself URL-shaped (a path or a lowercase domain)
        return "/" in tok or bool(_DOMAIN_START.match(tok))
    if prev[-1] in _URL_SPECIAL:
        return True
    return any(c in _URL_SPECIAL for c in tok)


def _text_urls(block: Block) -> list[tuple[int, int, str]]:
    """(start, end, url) of URLs in `block.text`; a URL broken at a line end is joined
    (the stored URL has no joining space; a removed line-end hyphen is restored)."""
    text = block.text
    line_starts = set(block.line_starts[1:])
    dehyph = set(block.dehyph)
    out: list[tuple[int, int, str]] = []
    pos = 0
    while True:
        m = URL_RE.search(text, pos)
        if m is None:
            break
        s, e = m.start(), m.end()
        pieces = [(s, e)]
        # a joining space at `e` that starts a new line: the raw line ended inside a URL
        while e < len(text) and text[e] == " " and (e + 1) in line_starts:
            nm = _URL_TAIL.match(text, e + 1)
            if nm is None or not _joins_url(text[s:e], nm.group(0)):
                break
            pieces.append((nm.start(), nm.end()))
            e = nm.end()
        url = ""
        for ps, pe in pieces:
            for i in range(ps, pe):
                if i in dehyph and i > s:
                    url += "-"
                url += text[i]
        cleaned = _clean_url_end(url)
        cut = len(url) - len(cleaned)
        end = e - cut
        if cleaned and not cleaned.endswith(("://", "www.")):
            out.append((s, end, cleaned))
        pos = max(e, s + 1)
    return out


def collect_links(ctx: ParseContext) -> list[Link]:
    """URI annotations, then text URLs not already covered by an annotation URL."""
    doc = ctx.doc
    assert doc is not None
    links: list[Link] = []
    by_page: dict[int, list[Block]] = {}
    for b in doc.blocks:
        by_page.setdefault(b.page, []).append(b)
    if ctx.atoms is not None:
        for pa in ctx.atoms.pages:
            for lk in pa.links:
                if lk.kind != "uri" or not lk.uri:
                    continue
                blk = _owning_block(by_page.get(lk.page, []), lk.bbox)
                span = offsets_for_rect(ctx, blk, lk.bbox) if blk is not None else None
                if span is not None:
                    span = _trim(blk.text, *span)
                    if span[0] >= span[1]:
                        span = None
                links.append(Link(url=lk.uri, page=lk.page, bbox=lk.bbox,
                                  block_id=blk.id if span is not None else None,
                                  start=span[0] if span else None,
                                  end=span[1] if span else None, source="annotation"))
    annotated = {normalize_url(lk.url) for lk in links}
    for b in doc.blocks:
        if b.role in FURNITURE_ROLES:
            continue
        for s, e, url in _text_urls(b):
            if normalize_url(url) in annotated:
                continue
            bbox = None
            if ctx.atoms is not None:
                try:
                    boxes = [x for x in block_char_boxes(ctx, b)[s:e] if x is not None]
                    bbox = union(*boxes) if boxes else None
                except (AssertionError, KeyError, ValueError):
                    bbox = None
            links.append(Link(url=url, page=b.page, bbox=bbox, block_id=b.id, start=s,
                              end=e, source="text"))
    return links


# ---------------------------------------------------------------- resources

def _host_path(url: str) -> tuple[str, str]:
    u = url if re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I) else "http://" + url
    try:
        sp = urlsplit(u)
        host = (sp.hostname or "").casefold()
        path = sp.path
    except ValueError:
        host, path = "", ""
    if host.startswith("www."):
        host = host[4:]
    return host, path


def classify_url(url: str) -> tuple[str, str]:
    """(resource kind, host) by the §10.2 host table."""
    host, path = _host_path(url)
    segs = [p for p in path.split("/") if p]
    first = segs[0].casefold() if segs else ""
    if any(_on_host(host, h) for h in _CODE_HOSTS):
        return "code_repo", host
    if _on_host(host, "huggingface.co"):
        if first == "datasets":
            return "dataset", host
        if first == "spaces":
            return "demo", host
        if len(segs) >= 2:
            return "model", host
        return "other", host
    if (any(_on_host(host, h) for h in _DATASET_HOSTS) or "datahub" in host
            or (_on_host(host, "kaggle.com") and first == "datasets")):
        return "dataset", host
    if any(_on_host(host, h) for h in _PAPER_HOSTS):
        return "paper", host
    if host.endswith(".github.io"):
        return "project_page", host
    return "other", host


def classify_resources(doc: Document) -> list[Resource]:
    """One Resource per distinct normalized URL of `doc.links` (first-seen URL kept)."""
    blocks = _blocks(doc)
    groups: dict[str, list[Link]] = {}
    for lk in doc.links:
        groups.setdefault(normalize_url(lk.url), []).append(lk)
    out: list[Resource] = []
    for _, lks in groups.items():
        url = lks[0].url
        kind, host = classify_url(url)
        bids: list[str] = []
        for lk in lks:
            if lk.block_id is not None and lk.block_id not in bids:
                bids.append(lk.block_id)
        in_fn = any(blocks[b].role == "footnote" for b in bids if b in blocks)
        out.append(Resource(kind=kind, url=url, host=host, block_ids=bids, in_footnote=in_fn,
                            own=None))
    return out


# ---------------------------------------------------------------- run

def _reading_keys(doc: Document) -> dict[str, float]:
    """Block id -> reading position: flow order; floats right after their anchor;
    anything else at the end of its page."""
    keys: dict[str, float] = {}
    page_max: dict[int, float] = {}
    for b in doc.blocks:
        if b.order is not None:
            keys[b.id] = float(b.order)
            page_max[b.page] = max(page_max.get(b.page, -1.0), float(b.order))
    running = -1.0
    page_end: dict[int, float] = {}
    for p in sorted({b.page for b in doc.blocks}):
        running = max(running, page_max.get(p, running))
        page_end[p] = running
    for idx, b in enumerate(doc.blocks):
        if b.id in keys:
            continue
        anchor = keys.get(b.float_anchor) if b.float_anchor else None
        base = anchor if anchor is not None else page_end.get(b.page, -1.0)
        keys[b.id] = base + 0.5 + idx * 1e-6
    return keys


def _cite_ann(cm: CitationMention) -> InlineAnn:
    return InlineAnn(start=cm.start, end=cm.end, kind="cite",
                     target=cm.ref_ids[0] if cm.resolved and cm.ref_ids else None)


def _add_anns(doc: Document,
              members: dict[str, list[CitationMention]] | None = None) -> None:
    """Cite, xref and link annotations; `members` = mention id -> the mentions grouped
    into it (one cite annotation per member span with that member's target)."""
    blocks = _blocks(doc)
    new: dict[str, list[InlineAnn]] = {}
    members = members or {}
    for cm in doc.citations:
        for m in members.get(cm.id, [cm]):
            new.setdefault(cm.block_id, []).append(_cite_ann(m))
    for x in doc.xrefs:
        new.setdefault(x.block_id, []).append(InlineAnn(start=x.start, end=x.end,
                                                        kind="xref", target=x.target_id))
    for lk in doc.links:
        if lk.block_id is not None and lk.start is not None and lk.end is not None:
            new.setdefault(lk.block_id, []).append(InlineAnn(start=lk.start, end=lk.end,
                                                             kind="link", target=lk.url))
    for bid, anns in new.items():
        b = blocks.get(bid)
        if b is None:
            continue
        have = {(a.start, a.end, a.kind, a.target) for a in b.anns}
        add: list[InlineAnn] = []
        for a in anns:
            k = (a.start, a.end, a.kind, a.target)
            if k not in have:
                have.add(k)
                add.append(a)
        if add:
            b.anns = [*b.anns, *add]


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    has_internal = ctx.atoms is not None and any(
        lk.kind in ("goto", "named") for pa in ctx.atoms.pages for lk in pa.links)
    lr = mentions_from_links(ctx) if ctx.atoms is not None else LinkResults()
    if not has_internal:
        ctx.diag("info", "no_internal_links", "the PDF has no internal links", stage=NAME)
    ranges = ctx.config.citations.numeric_ranges
    rs = RangeStats()
    if ranges:  # PKG-82 R: before `taken`, so an expanded bracket is not a marker again
        lr.mentions = numeric_range_brackets(ctx, lr.mentions, rs)
    taken: dict[str, list[tuple[int, int]]] = {}
    for cm in lr.mentions:
        taken.setdefault(cm.block_id, []).append((cm.start, cm.end))
    mr = mentions_from_markers(ctx, taken)
    calls, failed = resolve_with_llm(ctx, mr.mentions)  # per item, before grouping

    keys = _reading_keys(doc)
    found = [*lr.mentions, *mr.mentions]
    if ranges:  # PKG-82 R: `[6]–[8]`, before grouping so `, [12]` still joins
        found = join_numeric_ranges(doc, found, rs)
        if rs.any():
            ctx.diag("info", "numeric_ranges",
                     f"{rs.expanded} range brackets expanded, {rs.added} numbers added, "
                     f"{rs.unmapped} left unchanged (number without labelled reference), "
                     f"{rs.conflict} left unchanged (link outside the bracket's numbers), "
                     f"{rs.joined} cross-bracket ranges joined", stage=NAME)
    groups: dict[int, list[CitationMention]] = {}
    if ctx.config.citations.group_mentions and found:
        grouped = group_mentions(_blocks(doc), found)
        found = [g for g, _ in grouped]
        groups = {id(g): ms for g, ms in grouped if len(ms) > 1}
        if groups:
            ctx.diag("info", "citation_groups",
                     f"{sum(map(len, groups.values()))} mentions merged into "
                     f"{len(groups)} citation groups", stage=NAME)
    mentions = sorted(found, key=lambda c: (keys.get(c.block_id, math.inf), c.start, c.end))
    for i, cm in enumerate(mentions):
        cm.id = f"cit-{i + 1:04d}"
    members = {cm.id: groups[id(cm)] for cm in mentions if id(cm) in groups}
    doc.citations = mentions
    doc.xrefs = sorted(lr.xrefs, key=lambda x: (keys.get(x.block_id, math.inf), x.start))
    doc.links = collect_links(ctx)
    doc.resources = classify_resources(doc)
    _add_anns(doc, members)

    n = len(mentions)
    unresolved = sum(1 for c in mentions if not c.resolved)
    by_src = {"pdf_link": sum(c.source == "pdf_link" for c in mentions),
              "marker_match": sum(c.source == "marker_match" for c in mentions)}
    ctx.diag("info", "citations_summary",
             f"{n} mentions ({by_src['pdf_link']} pdf_link, {by_src['marker_match']} "
             f"marker_match), {unresolved} unresolved; {len(doc.xrefs)} xrefs; "
             f"{len(doc.links)} links; {len(doc.resources)} resources", stage=NAME)
    if n and unresolved / n > 0.1:
        ctx.diag("warn", "citations_unresolved",
                 f"{unresolved} of {n} citation mentions are unresolved", stage=NAME)
    if calls:
        ctx.prompt_versions[NAME] = prompt.VERSION
        ctx.stage_methods[NAME] = "llm" if calls > failed else "fallback"
    else:
        ctx.stage_methods[NAME] = "rules"
