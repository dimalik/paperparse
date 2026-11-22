"""Stage `footnotes` (stage 8; DESIGN §8.4, amended by §20 P4′ and §21).

Which blocks are footnotes, and which footnote blocks continue each other, is decided by
the page-layout pass (`Block.role == "footnote"`, `ctx.cont`). This stage only:

- groups the footnote blocks into `Footnote` objects (marker, exact text-layer text,
  kind);
- links each footnote to the superscript marker(s) in the body that refer to it
  (`Footnote.ref_sites` + `InlineAnn(kind="footnote_ref")`);
- keeps footnote blocks out of the reading flow (`ctx.page_order`).

No LLM calls; every string comes from block text (P1).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from paperparse import textnorm
from paperparse.context import ParseContext, span_runs
from paperparse.model import FLOW_ROLES, Block, Footnote, InlineAnn, Site
from paperparse.verify import FOOTNOTE_MARKER_MAX

NAME = "footnotes"

__all__ = ["NAME", "FOOTNOTE_SITE_WINDOW", "parse_marker", "group_footnotes",
           "link_ref_sites", "run"]

# A digit-marked footnote with no reference site on its own page may link to a site on
# one of the previous FOOTNOTE_SITE_WINDOW pages (nearest first): a footnote can be set
# on the page after the one that cites it. Generic default; no config knob exists yet.
FOOTNOTE_SITE_WINDOW = 2

MARKER_RE = re.compile(r"^\s*(\d{1,3}|[∗*†‡§¶‖]+)(?=\s|[^\W\d_])")
SITE_ROLES: frozenset[str] = (FLOW_ROLES - {"equation"}) | {
    "figure_caption", "table_caption", "table_body"}


# ---------------------------------------------------------------- markers

def _runs(ctx: ParseContext, block: Block, pred) -> list[tuple[int, int]]:
    """`span_runs`, or [] when the block cannot be mapped to its atoms."""
    if ctx.atoms is None:
        return []
    try:
        return span_runs(ctx, block, pred)
    except (KeyError, ValueError):
        return []


def parse_marker(block: Block, ctx: ParseContext) -> tuple[str | None, int]:
    """(marker, offset in `block.text` where the footnote body starts).

    Marker = a leading superscript run (one token, at most `FOOTNOTE_MARKER_MAX` chars,
    the bound verification allows for a marker), else a leading digit (1-3) or symbol
    run followed by whitespace or directly by a letter. No marker -> (None, 0).
    """
    text = block.text
    lead = len(text) - len(text.lstrip())
    for s, e in _runs(ctx, block, lambda sp: sp.superscript):
        if s != lead:
            break
        marker = text[s:e]
        if marker and len(marker) <= FOOTNOTE_MARKER_MAX and not any(
                c.isspace() for c in marker):
            body = e
            while body < len(text) and text[body].isspace():
                body += 1
            return marker, body
        break
    m = MARKER_RE.match(text)
    if m is None:
        return None, 0
    body = m.end(1)
    while body < len(text) and text[body].isspace():
        body += 1
    return m.group(1), body


def _is_symbol(marker: str) -> bool:
    return bool(marker) and not marker.isdigit()


# ---------------------------------------------------------------- grouping

@dataclass
class _Group:
    blocks: list[Block]
    marker: str
    body_start: int


def _col(b: Block) -> int:
    return b.column if b.column is not None else 0


def _reading_seq(ctx: ParseContext, page: int) -> list[str]:
    """Block ids of `page` in reading order: flow order, then the rest in rule order."""
    assert ctx.doc is not None
    seq: list[str] = []
    seen: set[str] = set()
    for src in (ctx.page_order.get(page, []), ctx.rule_order.get(page, [])):
        for i in src:
            if i not in seen:
                seen.add(i)
                seq.append(i)
    rest = sorted((b for b in ctx.doc.blocks if b.page == page and b.id not in seen),
                  key=lambda b: (b.bbox[1], b.bbox[0], b.id))
    seq.extend(b.id for b in rest)
    return seq


def _first_body_heading(ctx: ParseContext) -> Block | None:
    """First page-0 heading after the abstract (reading order); None if there is none."""
    doc = ctx.doc
    assert doc is not None
    blocks = [doc.block(i) for i in _reading_seq(ctx, 0)] if doc.pages else []
    last_abs = max((k for k, b in enumerate(blocks) if b.role == "abstract"), default=-1)
    for b in blocks[last_abs + 1:]:
        if b.role == "heading":
            return b
    return None


def _follows_table_body(ctx: ParseContext, b: Block) -> bool:
    """Nearest non-footnote block above `b` in its column (same page) is `table_body`."""
    doc = ctx.doc
    assert doc is not None
    above = [x for x in doc.blocks
             if x.page == b.page and x.id != b.id and _col(x) == _col(b)
             and x.role != "footnote" and x.bbox[1] < b.bbox[1]]
    if not above:
        return False
    prev = max(above, key=lambda x: (x.bbox[3], x.bbox[1]))
    return prev.role == "table_body"


def _kind(ctx: ParseContext, g: _Group, table_body_ids: set[str],
          body_heading: Block | None) -> str:
    first = g.blocks[0]
    if any(b.id in table_body_ids for b in g.blocks) or _follows_table_body(ctx, first):
        return "table"
    if first.page == 0:
        if _is_symbol(g.marker):
            return "author"
        # no body heading on page 0: the whole page lies before the first body heading
        if body_heading is None or first.bbox[3] <= body_heading.bbox[1]:
            return "author"
    return "body"


def group_footnotes(ctx: ParseContext) -> list[Footnote]:
    """Footnotes from the `footnote` blocks, ids `fn-01…` in (page, column, y) order."""
    doc = ctx.doc
    assert doc is not None
    fblocks = sorted((b for b in doc.blocks if b.role == "footnote"),
                     key=lambda b: (b.page, _col(b), b.bbox[1], b.id))
    groups: list[_Group] = []
    prev: Block | None = None
    for b in fblocks:
        marker, body = parse_marker(b, ctx)
        cur = groups[-1] if groups else None
        if ctx.cont.get(b.id) is True and cur is not None and prev is not None:
            first_on_page = prev.page != b.page
            if not first_on_page or prev.page == b.page - 1:
                cur.blocks.append(b)
                prev = b
                continue
        if marker is not None:
            groups.append(_Group(blocks=[b], marker=marker, body_start=body))
        elif cur is not None and prev is not None and prev.page == b.page \
                and _col(prev) == _col(b):
            cur.blocks.append(b)
        else:
            groups.append(_Group(blocks=[b], marker="", body_start=0))
            ctx.diag("info", "footnote_no_marker",
                     "footnote block starts no footnote marker and continues none",
                     stage=NAME, page=b.page, block_id=b.id)
        prev = b

    table_body_ids = {i for t in doc.tables for i in t.body_block_ids}
    body_heading = _first_body_heading(ctx)
    out: list[Footnote] = []
    for k, g in enumerate(groups, start=1):
        first = g.blocks[0]
        parts = [first.text[g.body_start:], *(b.text for b in g.blocks[1:])]
        text = textnorm.join_lines(parts, ctx.lexicon).text
        out.append(Footnote(id=f"fn-{k:02d}", page=first.page, marker=g.marker,
                            block_ids=[b.id for b in g.blocks], text=text,
                            kind=_kind(ctx, g, table_body_ids, body_heading),  # type: ignore[arg-type]
                            ref_sites=[]))
    return out


# ---------------------------------------------------------------- reference sites

@dataclass(frozen=True)
class _Cand:
    page: int
    seq: int  # block position in the page's reading order
    block_id: str
    start: int
    end: int
    text: str


def _page_candidates(ctx: ParseContext, page: int) -> list[_Cand]:
    """Superscript runs that may be footnote references on `page`, in reading order."""
    doc = ctx.doc
    assert doc is not None
    out: list[_Cand] = []
    for k, bid in enumerate(_reading_seq(ctx, page)):
        b = doc.block(bid)
        if b.role not in SITE_ROLES:
            continue
        sups = _runs(ctx, b, lambda sp: sp.superscript)
        if not sups:
            continue
        maths = _runs(ctx, b, lambda sp: sp.math_font)
        for s, e in sups:
            txt = b.text[s:e]
            # an exponent: a superscript digit right after a math-font character
            if txt.isdigit() and s > 0 and any(ms <= s - 1 < me for ms, me in maths):
                continue
            out.append(_Cand(page=page, seq=k, block_id=b.id, start=s, end=e, text=txt))
    return out


def _assign(fns: list[Footnote], sites: list[_Cand], claimed: set[_Cand],
            got: dict[str, list[_Cand]]) -> None:
    """Sites (reading order) to footnotes sharing a marker on one page.

    One footnote takes every site; several take them in order, one each, and the last
    footnote keeps any surplus.
    """
    free = [c for c in sites if c not in claimed]
    if not free or not fns:
        return
    for j, c in enumerate(free):
        fn = fns[min(j, len(fns) - 1)]
        got.setdefault(fn.id, []).append(c)
        claimed.add(c)


def _segment(text: str, known: set[str]) -> list[tuple[int, int]] | None:
    """Greedy longest-first split of `text` into markers from `known`; None if no clean split."""
    if not text or not known:
        return None
    by_len = sorted(known, key=len, reverse=True)
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(text):
        m = next((k for k in by_len if k and text.startswith(k, i)), None)
        if m is None:
            return None
        out.append((i, i + len(m)))
        i += len(m)
    return out


def _split_combined(cands: list[_Cand], known: set[str]) -> list[_Cand]:
    """Replace each run that is not itself a known marker but is a concatenation of known
    markers (e.g. "∗†" after an author name) by one candidate per marker."""
    out: list[_Cand] = []
    for c in cands:
        segs = None if c.text in known else _segment(c.text, known)
        if not segs or len(segs) < 2:
            out.append(c)
            continue
        for s, e in segs:
            out.append(_Cand(page=c.page, seq=c.seq, block_id=c.block_id,
                             start=c.start + s, end=c.start + e, text=c.text[s:e]))
    return out


def link_ref_sites(ctx: ParseContext, footnotes: Iterable[Footnote]) -> None:
    """Fill `ref_sites` of each footnote and annotate the site blocks."""
    doc = ctx.doc
    assert doc is not None
    fns = [f for f in footnotes]
    cache: dict[int, list[_Cand]] = {}

    def known_markers(page: int) -> set[str]:
        """Markers that may be cited on `page`: any marker of a footnote on the page, and
        digit markers of footnotes on the following FOOTNOTE_SITE_WINDOW pages."""
        return {f.marker for f in fns if f.marker and (
            f.page == page
            or (f.marker.isdigit() and page < f.page <= page + FOOTNOTE_SITE_WINDOW))}

    def cands(page: int, marker: str) -> list[_Cand]:
        if page not in cache:
            raw = _page_candidates(ctx, page) if 0 <= page < len(doc.pages) else []
            cache[page] = _split_combined(raw, known_markers(page))
        return [c for c in cache[page] if c.text == marker]

    claimed: set[_Cand] = set()
    got: dict[str, list[_Cand]] = {}

    # same page first
    by_key: dict[tuple[int, str], list[Footnote]] = {}
    for f in fns:
        if f.marker:
            by_key.setdefault((f.page, f.marker), []).append(f)
    for (page, marker), group in by_key.items():
        _assign(group, cands(page, marker), claimed, got)

    # digit markers: the nearest earlier page within the window
    pending = [f for f in fns if f.marker.isdigit() and f.id not in got]
    for d in range(1, FOOTNOTE_SITE_WINDOW + 1):
        if not pending:
            break
        by_key = {}
        for f in pending:
            by_key.setdefault((f.page - d, f.marker), []).append(f)
        for (page, marker), group in by_key.items():
            if page >= 0:
                _assign(group, cands(page, marker), claimed, got)
        pending = [f for f in pending if f.id not in got]

    for f in fns:
        sites = sorted(got.get(f.id, []), key=lambda c: (c.page, c.seq, c.start))
        f.ref_sites = [Site(block_id=c.block_id, start=c.start, end=c.end) for c in sites]
        for c in sites:
            b = doc.block(c.block_id)
            if not any(a.kind == "footnote_ref" and a.start == c.start and a.end == c.end
                       and a.target == f.id for a in b.anns):
                b.anns.append(InlineAnn(start=c.start, end=c.end, kind="footnote_ref",
                                        target=f.id))
        if not sites:
            ctx.diag("info", "footnote_unlinked",
                     f"footnote {f.id} (marker {f.marker!r}) has no reference site",
                     stage=NAME, page=f.page, block_id=f.block_ids[0] if f.block_ids else None)


# ---------------------------------------------------------------- stage

def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    fns = group_footnotes(ctx)
    link_ref_sites(ctx, fns)
    doc.footnotes = fns
    fn_ids = {i for f in fns for i in f.block_ids}
    for page, ids in list(ctx.page_order.items()):
        if any(i in fn_ids for i in ids):
            ctx.page_order[page] = [i for i in ids if i not in fn_ids]
    ctx.stage_methods[NAME] = "rules"
