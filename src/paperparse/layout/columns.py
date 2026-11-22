"""Zones and columns by rules (DESIGN §6.1).

A page is cut into horizontal **zones** stacked top to bottom; each zone has one or
more **columns** (left to right).  The algorithm is a recursive XY-cut specialised for
academic layouts:

1. Gutter candidates come from a coverage histogram of "voting" lines (body-size
   lines with enough chars): an x-run of >= `min_gutter` pt, centred in the middle part
   of the text width, that is much less covered than the text on both sides of it.
   Full-width items (title, abstract, wide captions) cross the gutter, so the run
   is a valley rather than empty; the valley is what makes the cut robust.  Voting
   boxes are clipped to the page and the bin count is capped (`max_histogram_bins`).
2. Every line or spanning hint (wide image/drawing) that crosses a gutter by more
   than `span_cross` pt on both sides is a *spanning item*.  Overlapping spanning items form
   full-width bands; lines whose centre lies inside a band belong to it.
3. The non-band lines between two bands form a segment.  A segment keeps a gutter
   when the gutter persists over >= `persist` of its occupied height and each side
   holds >= `min_side_lines` lines (or both sides hold a body-text line).  Segments without a gutter are
   single-column; adjacent single-column pieces merge into one full-width zone.

Page furniture isolated in the top/bottom margin (running headers, page numbers)
does not take part in zoning: it would otherwise create extra full-width zones.
Rotated lines (watermarks, axis labels) are not zoned either.  `classify_lines`
exposes this split so `layout.segments` uses exactly the same line sets.

Every threshold is a field of `config.LayoutConfig` (DESIGN §26); public functions
take an optional `cfg` (default: the generic defaults).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from paperparse.config import LayoutConfig
from paperparse.geometry import union
from paperparse.model import BBox, Zone
from paperparse.pdf.atoms import DocAtoms, Line, PageAtoms

__all__ = [
    "body_font_size", "line_size", "is_horizontal", "is_voter", "text_extent",
    "PageLines", "classify_lines", "find_gutters", "detect_zones", "assign_column",
    "ColumnCandidate", "column_candidates",
]

# Every threshold is a `LayoutConfig` knob (DESIGN §26); functions take `cfg`
# (default: the generic defaults).
_DEFAULT_CFG = LayoutConfig()


def _c(cfg: LayoutConfig | None) -> LayoutConfig:
    return _DEFAULT_CFG if cfg is None else cfg


# ---------------------------------------------------------------- line helpers

def is_horizontal(line: Line, cfg: LayoutConfig | None = None) -> bool:
    c = _c(cfg)
    dx, dy = line.dir
    return dx > c.horizontal_min_dx and abs(dy) < c.horizontal_max_dy


def line_size(line: Line) -> float:
    """Dominant font size of a line (char-weighted mode, 0.1 pt resolution)."""
    c: Counter[float] = Counter()
    for sp in line.spans:
        n = sum(1 for ch in sp.text if not ch.isspace())
        if n:
            c[round(sp.size, 1)] += n
    if not c:
        return round(max((sp.size for sp in line.spans), default=0.0), 1)
    return c.most_common(1)[0][0]


def is_voter(line: Line, body_size: float, cfg: LayoutConfig | None = None,
             size_test: bool = True) -> bool:
    """Body-size line with enough characters to vote for gutters.

    `size_test=False` (the candidate search of `column_candidates`, PKG-87) keeps only the
    `vote_min_chars` test: every line with enough characters votes, whatever its size.
    """
    c = _c(cfg)
    if not size_test:
        return len(line.text.strip()) >= c.vote_min_chars
    if len(line.text.strip()) < c.vote_min_chars or body_size <= 0:
        return False
    return abs(line_size(line) - body_size) <= c.vote_size_tol * body_size


def body_font_size(atoms: DocAtoms | PageAtoms | Iterable[PageAtoms] | Iterable[Line],
                   cfg: LayoutConfig | None = None) -> float:
    """Document-wide mode of span sizes weighted by char count (0.1 pt resolution)."""
    if isinstance(atoms, DocAtoms):
        lines: Iterable[Line] = (ln for p in atoms.pages for ln in p.lines)
    elif isinstance(atoms, PageAtoms):
        lines = atoms.lines
    else:
        items = list(atoms)
        if items and isinstance(items[0], PageAtoms):
            lines = (ln for p in items for ln in p.lines)  # type: ignore[union-attr]
        else:
            lines = items  # type: ignore[assignment]
    c: Counter[float] = Counter()
    for ln in lines:
        if not is_horizontal(ln, cfg):
            continue
        for sp in ln.spans:
            n = sum(1 for ch in sp.text if not ch.isspace())
            if n:
                c[round(sp.size, 1)] += n
    if not c:
        return _c(cfg).default_body_size
    best = max(c.values())
    return min(s for s, n in c.items() if n == best)  # ties: the smaller size


def text_extent(lines: Sequence[Line], body_size: float,
                cfg: LayoutConfig | None = None) -> tuple[float, float] | None:
    """x-range of the voting lines (else of all lines); None when there are no lines."""
    voters = [ln for ln in lines if is_voter(ln, body_size, cfg)]
    src = voters or list(lines)
    if not src:
        return None
    return min(ln.bbox[0] for ln in src), max(ln.bbox[2] for ln in src)


@dataclass
class PageLines:
    """Horizontal body lines (`core`), isolated margin furniture and rotated lines."""

    core: list[Line]
    top: list[Line]
    bottom: list[Line]
    rotated: list[Line]


def classify_lines(page: PageAtoms, body_size: float,
                   cfg: LayoutConfig | None = None) -> PageLines:
    """Split a page's lines into core / top-margin / bottom-margin / rotated.

    A margin line lies entirely in the top `margin_top` (below `margin_bottom`) of the
    page and is separated from every core line by >= `margin_gap` x body size.
    """
    c = _c(cfg)
    horiz = [ln for ln in page.lines if is_horizontal(ln, c)]
    rotated = [ln for ln in page.lines if not is_horizontal(ln, c)]
    gap = c.margin_gap * body_size
    top_lim = c.margin_top * page.height
    bot_lim = c.margin_bottom * page.height
    top_c = [ln for ln in horiz if ln.bbox[3] <= top_lim]
    bot_c = [ln for ln in horiz if ln.bbox[1] >= bot_lim]
    rest = [ln for ln in horiz if ln.bbox[3] > top_lim and ln.bbox[1] < bot_lim]
    top: list[Line] = []
    bottom: list[Line] = []
    if rest:
        body_top = min(ln.bbox[1] for ln in rest)
        body_bot = max(ln.bbox[3] for ln in rest)
        top = [ln for ln in top_c if ln.bbox[3] <= body_top - gap]
        bottom = [ln for ln in bot_c if ln.bbox[1] >= body_bot + gap]
    else:  # only margin-band text on the page: keep the bands only if both exist
        if top_c and bot_c:
            top, bottom = top_c, bot_c
    ids = {ln.id for ln in top} | {ln.id for ln in bottom}
    core = [ln for ln in horiz if ln.id not in ids]
    return PageLines(core=core, top=top, bottom=bottom, rotated=rotated)


# ---------------------------------------------------------------- gutters

def _finite(b: BBox) -> bool:
    return all(math.isfinite(v) for v in b)


def _clip(b: BBox, page_size: tuple[float, float] | None) -> BBox:
    if page_size is None or not all(math.isfinite(v) for v in page_size):
        return b
    w, h = page_size
    return (min(max(b[0], 0.0), w), min(max(b[1], 0.0), h),
            min(max(b[2], 0.0), w), min(max(b[3], 0.0), h))


def _bins(width: float, ref_width: float, c: LayoutConfig) -> tuple[float, int]:
    """Bin width and bin count of the coverage histogram over `width`.

    At most `min(ceil(ref_width / bin), max_histogram_bins)` bins; the bin width grows
    when the cap applies.
    """
    cap = max(2, c.max_histogram_bins)
    bw = c.bin
    if ref_width > 0 and math.ceil(ref_width / bw) > cap:
        bw = ref_width / cap
    nb = min(int(math.ceil(width / bw)) + 1, math.ceil(ref_width / c.bin), cap)
    return bw, max(1, nb)


def _coverage(boxes: list[BBox], ax0: float, bw: float, nb: int) -> list[int]:
    """Number of boxes covering each of `nb` bins of width `bw` starting at `ax0`."""
    diff = [0] * (nb + 1)
    for b in boxes:
        i0 = min(nb, max(0, int(math.floor((b[0] - ax0) / bw))))
        i1 = min(nb, max(0, int(math.ceil((b[2] - ax0) / bw))))
        diff[i0] += 1
        diff[i1] -= 1
    cov = []
    acc = 0
    for i in range(nb):
        acc += diff[i]
        cov.append(acc)
    return cov


def find_gutters(lines: Sequence[Line], body_size: float,
                 cfg: LayoutConfig | None = None,
                 page_size: tuple[float, float] | None = None,
                 size_test: bool = True) -> list[tuple[float, float]]:
    """Page-level gutter candidates (x0, x1), left to right.

    Lines with non-finite coordinates do not vote; with `page_size` = (width, height)
    the voting boxes are clipped to the page rectangle first.  The histogram has a
    bounded number of bins (`_bins`).  `size_test` is passed to `is_voter`.
    """
    c = _c(cfg)
    voters: list[Line] = []
    boxes: list[BBox] = []
    for ln in lines:
        if not _finite(ln.bbox) or not is_voter(ln, body_size, c, size_test):
            continue
        b = _clip(ln.bbox, page_size)
        if b[2] <= b[0]:
            continue          # entirely outside the page
        voters.append(ln)
        boxes.append(b)
    if len(voters) < 2:
        return []
    ax0 = min(b[0] for b in boxes)
    ax1 = max(b[2] for b in boxes)
    width = ax1 - ax0
    if width < c.min_text_width_gutters * c.min_gutter:
        return []
    ref = width           # clipped boxes: width <= page width
    if page_size is not None and math.isfinite(page_size[0]) and page_size[0] > width:
        ref = page_size[0]
    bw, nb = _bins(width, ref, c)
    cov = _coverage(boxes, ax0, bw, nb)
    nb = len(cov)
    lo = int((c.gutter_lo * width) / bw)
    hi = int((c.gutter_hi * width) / bw)
    mid = cov[lo:hi + 1]
    if not mid:
        return []
    m = min(mid)
    tol = max(c.valley_tol_min, int(c.valley_tol_frac * len(voters)))
    edges = list(zip(voters, boxes))
    out: list[tuple[float, float]] = []
    # a tolerant pass (ragged edges), then an exact one: with a sparse column the
    # tolerant run can swallow that column and touch the text edge
    for thr in (m + tol, m):
        for g in _valley_gutters(cov, thr, lo, hi, ax0, width, bw, edges, c):
            if not any(g[0] < o[1] and o[0] < g[1] for o in out):
                out.append(g)
    return sorted(out)


def _valley_gutters(cov: list[int], thr: int, lo: int, hi: int, ax0: float, width: float,
                    bw: float, voters: list[tuple[Line, BBox]],
                    c: LayoutConfig) -> list[tuple[float, float]]:
    nb = len(cov)
    out: list[tuple[float, float]] = []
    i = 0
    while i < nb:
        if cov[i] > thr:
            i += 1
            continue
        j = i
        while j + 1 < nb and cov[j + 1] <= thr:
            j += 1
        s, e = i, j
        i = j + 1
        if s == 0 or e == nb - 1:
            continue  # touches the text edge: a margin, not a gutter
        centre = (s + e) / 2
        if not lo <= centre <= hi:
            continue
        m_r = min(cov[s:e + 1])
        left_max = max(cov[:s])
        right_max = max(cov[e + 1:])
        side = min(left_max, right_max)
        if side < m_r + c.valley_min_drop or m_r > c.valley_ratio * side:
            continue
        # gutter edges: robust right edge of the text ending in/left of the valley and
        # robust left edge of the text starting in/right of it (a few intruding lines,
        # e.g. a long affiliation line, must not close the gutter)
        rx0 = ax0 + s * bw
        rx1 = ax0 + (e + 1) * bw
        reach = c.edge_reach * width
        lefts = sorted(b[2] for _, b in voters if rx0 - reach <= b[2] <= rx1 and b[0] < rx0)
        rights = sorted(b[0] for _, b in voters if rx0 <= b[0] <= rx1 + reach and b[2] > rx1)
        if not lefts or not rights:
            continue
        g0 = _quantile(lefts, c.edge_q)
        g1 = _quantile(rights, 1.0 - c.edge_q)
        if g1 - g0 >= c.min_gutter:
            out.append((round(g0, 2), round(g1, 2)))
    return out


def _quantile(xs: list[float], q: float) -> float:
    """Nearest-rank quantile of sorted `xs`."""
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def _crosses(b: BBox, g: tuple[float, float], c: LayoutConfig) -> bool:
    return b[0] < g[0] - c.span_cross and b[2] > g[1] + c.span_cross


def _union_len(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    cur: tuple[float, float] | None = None
    for a, b in sorted(intervals):
        if cur is None or a > cur[1]:
            if cur is not None:
                total += cur[1] - cur[0]
            cur = (a, b)
        else:
            cur = (cur[0], max(cur[1], b))
    if cur is not None:
        total += cur[1] - cur[0]
    return total


def _gutter_holds(lines: list[Line], g: tuple[float, float], body_size: float,
                  c: LayoutConfig, size_test: bool = True) -> bool:
    left = [ln for ln in lines if (ln.bbox[0] + ln.bbox[2]) / 2 < g[0]]
    right = [ln for ln in lines if (ln.bbox[0] + ln.bbox[2]) / 2 > g[1]]
    if not left or not right:
        return False
    enough = len(left) >= c.min_side_lines and len(right) >= c.min_side_lines
    if not enough:
        enough = (any(is_voter(ln, body_size, c, size_test) for ln in left)
                  and any(is_voter(ln, body_size, c, size_test) for ln in right))
    if not enough:
        return False
    occupied = _union_len([(ln.bbox[1], ln.bbox[3]) for ln in lines])
    if occupied <= 0:
        return False
    intr = [(ln.bbox[1], ln.bbox[3]) for ln in lines
            if ln.bbox[2] > g[0] + c.gutter_intrude and ln.bbox[0] < g[1] - c.gutter_intrude]
    return 1.0 - _union_len(intr) / occupied >= c.persist


def _yc(b: BBox) -> float:
    return (b[1] + b[3]) / 2


def _xc(b: BBox) -> float:
    return (b[0] + b[2]) / 2


def _absorb_tails(core: Sequence[Line], bands: list[list[float]],
                  member: dict[str, int], c: LayoutConfig) -> None:
    """Pull the short last line(s) of a full-width paragraph (e.g. a wide caption)
    into its band: directly below the band's lowest line, same size, normal leading,
    left-aligned or centred with it."""
    free = sorted((ln for ln in core if ln.id not in member), key=lambda ln: ln.bbox[1])
    for bi in range(len(bands)):
        while True:
            mem = [ln for ln in core if member.get(ln.id) == bi]
            if not mem:
                break
            last = max(mem, key=lambda ln: (ln.bbox[3], -ln.bbox[0]))
            size = line_size(last) or 1.0
            row = [ln for ln in mem if abs(ln.bbox[3] - last.bbox[3]) <= c.tail_row_tol * size]
            rx0 = min(ln.bbox[0] for ln in row)
            rx1 = max(ln.bbox[2] for ln in row)
            cands = [ln for ln in free
                     if ln.id not in member
                     and last.bbox[3] - c.tail_above * size <= ln.bbox[1]
                     <= last.bbox[3] + c.tail_gap * size
                     and abs(line_size(ln) - size) <= c.tail_size_tol]
            if not cands:
                break
            cx0 = min(ln.bbox[0] for ln in cands)
            cx1 = max(ln.bbox[2] for ln in cands)
            em = c.tail_align * size
            if not (abs(cx0 - rx0) <= em or abs((cx0 + cx1) / 2 - (rx0 + rx1) / 2) <= em):
                break
            if cx1 > rx1 + em:
                break
            for ln in cands:
                member[ln.id] = bi
            bands[bi][1] = max(bands[bi][1], max(ln.bbox[3] for ln in cands))


@dataclass
class _Piece:
    lines: list[Line]
    hints: list[BBox]
    gutters: list[tuple[float, float]]          # empty = single column
    ref_cols: list[list[float] | None] | None = None   # voter column x-ranges


def _ref_cols(lines: Sequence[Line], gutters: list[tuple[float, float]],
              body_size: float, c: LayoutConfig,
              size_test: bool = True) -> list[list[float] | None]:
    cols: list[list[float] | None] = [None] * (len(gutters) + 1)
    for ln in lines:
        if not is_voter(ln, body_size, c, size_test) or any(_crosses(ln.bbox, g, c) for g in gutters):
            continue
        k = sum(1 for g in gutters if _xc(ln.bbox) > (g[0] + g[1]) / 2)
        cur = cols[k]
        cols[k] = ([ln.bbox[0], ln.bbox[2]] if cur is None
                   else [min(cur[0], ln.bbox[0]), max(cur[1], ln.bbox[2])])
    return cols


def _merge_singles(pieces: list[_Piece]) -> list[_Piece]:
    merged: list[_Piece] = []
    for pc in pieces:
        if not pc.lines and not pc.hints:
            continue
        if merged and not pc.gutters and not merged[-1].gutters:
            merged[-1].lines.extend(pc.lines)
            merged[-1].hints.extend(pc.hints)
        else:
            merged.append(pc)
    return merged


def _split(lines: list[Line], hints: Sequence[BBox], gutters: list[tuple[float, float]],
           body_size: float, c: LayoutConfig, size_test: bool = True) -> list[_Piece]:
    """Cut `lines` into full-width bands (spanning items) and column segments."""
    ref = _ref_cols(lines, gutters, body_size, c, size_test)
    span_boxes: list[BBox] = [ln.bbox for ln in lines
                              if any(_crosses(ln.bbox, g, c) for g in gutters)]
    hint_boxes = [h for h in hints if any(_crosses(h, g, c) for g in gutters)]
    span_boxes += hint_boxes
    bands: list[list[float]] = []
    for y0, y1 in sorted((b[1], b[3]) for b in span_boxes):
        if bands and y0 <= bands[-1][1]:
            bands[-1][1] = max(bands[-1][1], y1)
        else:
            bands.append([y0, y1])

    member: dict[str, int] = {}
    for ln in lines:
        yc = _yc(ln.bbox)
        for i, (a, b) in enumerate(bands):
            if a - 0.01 <= yc <= b + 0.01:
                member[ln.id] = i
                break
    if c.zone_absorb_tails:
        _absorb_tails(lines, bands, member, c)

    # walk top-down; alternate segments and bands
    pieces: list[_Piece] = []
    band_piece: dict[int, _Piece] = {}
    seg: list[Line] = []
    entries: list[tuple[float, int, float, Line | None, int | None]] = []
    for ln in lines:
        entries.append((_yc(ln.bbox), 1, ln.bbox[0], ln, member.get(ln.id)))
    for i, (a, b) in enumerate(bands):
        entries.append(((a + b) / 2, 0, 0.0, None, i))
    entries.sort(key=lambda e: (e[0], e[1], e[2]))
    for _, _, _, ln, bi in entries:
        if bi is None:
            assert ln is not None
            seg.append(ln)
            continue
        if bi not in band_piece:
            if seg:
                pieces.append(_Piece(seg, [], list(gutters), ref))
                seg = []
            bp = _Piece([], [], [])
            band_piece[bi] = bp
            pieces.append(bp)
        if ln is not None:
            band_piece[bi].lines.append(ln)
    if seg:
        pieces.append(_Piece(seg, [], list(gutters), ref))
    for h in hint_boxes:
        yc = _yc(h)
        for i, (a, b) in enumerate(bands):
            if a <= yc <= b and i in band_piece:
                band_piece[i].hints.append(h)
                break
    for pc in pieces:
        if pc.gutters:
            pc.gutters = [g for g in pc.gutters
                          if _gutter_holds(pc.lines, g, body_size, c, size_test)]
    out = _merge_singles(pieces)
    return out


def _slabs(lines: list[Line], hints: list[BBox],
           body_size: float, c: LayoutConfig) -> list[tuple[list[Line], list[BBox]]]:
    """Horizontal slabs separated by full-width white space (the X part of XY-cut)."""
    srt = sorted(lines, key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    slabs: list[list[Line]] = []
    bottom = -1e9
    for ln in srt:
        if not slabs or ln.bbox[1] > bottom + c.slab_gap * body_size:
            slabs.append([ln])
            bottom = ln.bbox[3]
        else:
            slabs[-1].append(ln)
            bottom = max(bottom, ln.bbox[3])
    out: list[tuple[list[Line], list[BBox]]] = [(s, []) for s in slabs]
    for h in hints:
        yc = _yc(h)

        def dist(i: int) -> float:
            y0 = min(ln.bbox[1] for ln in slabs[i])
            y1 = max(ln.bbox[3] for ln in slabs[i])
            return 0.0 if y0 <= yc <= y1 else min(abs(yc - y0), abs(yc - y1))

        if out:
            out[min(range(len(out)), key=lambda i: (dist(i), i))][1].append(h)
    return out


def _strong(lines: list[Line], gutters: list[tuple[float, float]], body_size: float,
            c: LayoutConfig, size_test: bool = True) -> bool:
    """Every gutter has >= `min_side_lines` voting lines on each side."""
    voters = [ln for ln in lines if is_voter(ln, body_size, c, size_test)]
    for g in gutters:
        left = sum(1 for ln in voters if ln.bbox[2] <= g[1] and _xc(ln.bbox) < g[0])
        right = sum(1 for ln in voters if ln.bbox[0] >= g[0] and _xc(ln.bbox) > g[1])
        if left < c.min_side_lines or right < c.min_side_lines:
            return False
    return True


def _layout(lines: list[Line], hints: list[BBox], body_size: float, c: LayoutConfig,
            refine: bool = True,
            page_size: tuple[float, float] | None = None,
            size_test: bool = True) -> list[_Piece]:
    gutters = find_gutters(lines, body_size, c, page_size=page_size, size_test=size_test)
    pieces = (_split(lines, hints, gutters, body_size, c, size_test) if gutters
              else [_Piece(list(lines), list(hints), [])])
    if not refine or not c.zone_slab_refine:
        return pieces
    out: list[_Piece] = []
    for pc in pieces:
        if pc.gutters or len(pc.lines) < c.min_refine_lines:
            out.append(pc)
            continue
        for sl, sh in _slabs(pc.lines, pc.hints, body_size, c):
            g = find_gutters(sl, body_size, c, page_size=page_size, size_test=size_test)
            if g and _strong(sl, g, body_size, c, size_test):
                out.extend(_layout(sl, sh, body_size, c, refine=False, page_size=page_size,
                                   size_test=size_test))
            else:
                out.append(_Piece(sl, sh, []))
    return _merge_singles(out)


def _zone(pc: _Piece) -> Zone:
    boxes = [ln.bbox for ln in pc.lines] + list(pc.hints)
    zb = union(*boxes)
    if not pc.gutters:
        return Zone(bbox=zb, columns=[zb])
    gs = pc.gutters
    ncol = len(gs) + 1
    xr: list[list[float] | None] = [None] * ncol
    for ln in pc.lines:
        k = sum(1 for g in gs if _xc(ln.bbox) > (g[0] + g[1]) / 2)
        cur = xr[k]
        xr[k] = ([ln.bbox[0], ln.bbox[2]] if cur is None
                 else [min(cur[0], ln.bbox[0]), max(cur[1], ln.bbox[2])])
    # widen with the voter column extents (only when no gutter was dropped)
    ref = pc.ref_cols
    if ref is not None and len(ref) == ncol:
        for k in range(ncol):
            rc = ref[k]
            if rc is not None:
                cur = xr[k]
                xr[k] = list(rc) if cur is None else [min(cur[0], rc[0]), max(cur[1], rc[1])]
    cols: list[BBox] = []
    for k in range(ncol):
        cur = xr[k]
        if cur is None:
            cur = [zb[0] if k == 0 else gs[k - 1][1], zb[2] if k == ncol - 1 else gs[k][0]]
        x0, x1 = cur
        if k > 0:            # never reach across the gutter into the neighbour
            x0 = max(x0, gs[k - 1][0])
        if k < ncol - 1:
            x1 = min(x1, gs[k][1])
        cols.append((x0, zb[1], x1, zb[3]))
    return Zone(bbox=union(zb, *cols), columns=cols)


def _pieces(page: PageAtoms, body_size: float, spanning: Sequence[BBox],
            c: LayoutConfig) -> list[_Piece]:
    """Today's pieces of a page (`_layout` over the core lines and spanning hints)."""
    core = [ln for ln in classify_lines(page, body_size, c).core if _finite(ln.bbox)]
    hints = [b for b in spanning if _finite(b)]
    if not core:
        return []
    return _layout(list(core), list(hints), body_size, c,
                   page_size=(page.width, page.height))


def _second_search(pc: _Piece, body_size: float, c: LayoutConfig,
                   page_size: tuple[float, float]) -> list[_Piece] | None:
    """The candidate search of one of today's pieces (PKG-87): the same layout search on
    the piece's own lines and hints with the size test of `is_voter` off; None when the
    piece is not eligible (multi-column today, or fewer than `min_refine_lines` lines)."""
    if pc.gutters or len(pc.lines) < c.min_refine_lines:
        return None
    return _layout(list(pc.lines), list(pc.hints), body_size, c, page_size=page_size,
                   size_test=False)


@dataclass(frozen=True)
class ColumnCandidate:
    """A region that the size-agnostic search finds multi-column inside a piece that
    today's zoning leaves single-column (PKG-87).

    `piece` = index of that single-column piece among today's pieces of the page (top to
    bottom), `index` = index of the region among the pieces of the second search of that
    piece; `gutters` left to right; `line_ids` in the piece's order.
    """

    piece: int
    index: int
    bbox: BBox
    gutters: tuple[tuple[float, float], ...]
    line_ids: tuple[str, ...]


def column_candidates(page: PageAtoms, body_size: float, spanning: Sequence[BBox] = (),
                      cfg: LayoutConfig | None = None) -> list[ColumnCandidate]:
    """Candidate column regions of a page, top to bottom (DESIGN §6.1, PKG-87).

    For every piece that `detect_zones` leaves single-column and that has >=
    `min_refine_lines` lines, the layout search runs once more on that piece's own lines
    and hints with the size test of `is_voter` switched off (every other threshold as
    is).  Every multi-column piece of that second search is a candidate.  Geometry only
    proposes: whether a region is columns or one unit read across is decided elsewhere.
    """
    c = _c(cfg)
    out: list[ColumnCandidate] = []
    page_size = (page.width, page.height)
    for i, pc in enumerate(_pieces(page, body_size, spanning, c)):
        second = _second_search(pc, body_size, c, page_size)
        if second is None:
            continue
        for j, sp in enumerate(second):
            if not sp.gutters or not sp.lines:
                continue
            out.append(ColumnCandidate(
                piece=i, index=j, bbox=_zone(sp).bbox,
                gutters=tuple((float(g[0]), float(g[1])) for g in sp.gutters),
                line_ids=tuple(ln.id for ln in sp.lines)))
    return out


def detect_zones(page: PageAtoms, body_size: float,
                 spanning: Sequence[BBox] = (), cfg: LayoutConfig | None = None,
                 accepted: Iterable[ColumnCandidate] = ()) -> list[Zone]:
    """Zones top-to-bottom, each with its columns left-to-right (DESIGN §6.1).

    Page-level gutters first; single-column pieces are then cut into slabs at
    full-width white space and each slab gets its own gutter search (recursive
    XY-cut, one level), which catches column text below a full-width table whose
    cell columns hide the page gutter.  Lines with a non-finite coordinate (dropped by
    extraction anyway) take no part in zoning.

    `accepted` (PKG-87): candidates of `column_candidates` that were judged to be
    columns.  The single-column piece each one came from is replaced by the pieces of its
    second search, in which every multi-column piece not accepted is made single-column
    again; adjacent single-column pieces are merged.  No accepted candidate (the
    default) gives today's zones.
    """
    c = _c(cfg)
    pieces = _pieces(page, body_size, spanning, c)
    acc = {(a.piece, a.index): a.line_ids for a in accepted}
    if acc:
        page_size = (page.width, page.height)
        out: list[_Piece] = []
        for i, pc in enumerate(pieces):
            second = (_second_search(pc, body_size, c, page_size)
                      if any(k[0] == i for k in acc) else None)
            hit = second is not None and any(
                sp.gutters and acc.get((i, j)) == tuple(ln.id for ln in sp.lines)
                for j, sp in enumerate(second))
            if not hit:
                out.append(pc)
                continue
            assert second is not None
            for j, sp in enumerate(second):
                if sp.gutters and acc.get((i, j)) != tuple(ln.id for ln in sp.lines):
                    sp.gutters, sp.ref_cols = [], None
                out.append(sp)
        pieces = _merge_singles(out)
    return [_zone(pc) for pc in pieces if pc.lines or pc.hints]


def assign_column(zone: Zone, bbox: BBox, cfg: LayoutConfig | None = None) -> int | None:
    """Column index of `bbox` in `zone`; None when it spans >= 2 columns.

    A box overlapping no column is given the nearest one.
    """
    cols = zone.columns
    if len(cols) <= 1:
        return 0
    c = _c(cfg)
    w = max(0.0, bbox[2] - bbox[0])
    need = min(c.span_cross, c.assign_min_overlap_frac * w) if w > 0 else 0.0
    hits = []
    for k, c in enumerate(cols):
        ov = min(bbox[2], c[2]) - max(bbox[0], c[0])
        if ov > need and ov > 0:
            hits.append((ov, k))
    if len(hits) >= 2:
        return None
    if len(hits) == 1:
        return hits[0][1]
    xc = _xc(bbox)

    def dist(c: BBox) -> float:
        if c[0] <= xc <= c[2]:
            return 0.0
        return min(abs(xc - c[0]), abs(xc - c[2]))

    return min(range(len(cols)), key=lambda k: (dist(cols[k]), k))
