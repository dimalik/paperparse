"""Segmentation of a page's lines into blocks, in rule reading order (DESIGN §6.2, §6.3).

Lines are assigned to zones (by vertical position) and to columns (`assign_column`).
Within a column, lines on one baseline form a **row**; a row whose fragments are
separated by a wide gap (> `wide_gap_em`: table cells, author grids, side-by-side
captions) is split into **cells**.  Plain rows are grouped into text blocks top-down; a new
block starts when any §6.2 break rule fires.  Cells never join text blocks: a cell
continues the cell directly above it (same size, normal leading, horizontal overlap)
or starts its own block, so table/grid fragments stack into lanes instead of being
mixed with paragraph lines.

Rule reading order: top-margin furniture, then zones top-to-bottom, columns
left-to-right, blocks by top y; then bottom-margin furniture; rotated lines last
(each its own block).  Sort key `(zone, column, round(y0, 1), x0)`.

Over-segment rather than under-segment: merging later is cheap, splitting is not.
Every threshold is a field of `config.LayoutConfig` (DESIGN §26); caption starts are
recognised by `layout.rules.caption_kind`, the same recognizer the role rules use.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from paperparse.config import LayoutConfig
from paperparse.geometry import union
from paperparse.layout.columns import assign_column, classify_lines, line_size
from paperparse.layout.rules import caption_kind
from paperparse.model import BBox, Zone
from paperparse.pdf.atoms import Line, PageAtoms, RuleLine

__all__ = ["Group", "segment_groups", "segment_page"]

_BULLET_RE = re.compile(r"^\s*(?:[•◦▪▫‣∙●○■□➢►▸]|[-–—*](?=\s))")
_ENUM_RE = re.compile(
    r"^\s*(?:\(?\d{1,2}[.)]|\([a-z]\)|[a-z]\)|\((?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\)"
    r"|(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\)|\[\d{1,3}\])\s")
# An enumerator only starts a new item when the previous line could end one; this
# keeps "... ResNet-" / "34. Right:" and "as shown in" / "[12] and" together.
_ITEM_END_RE = re.compile(r"[.:;!?)\]]\s*$")
_FN_SYMBOLS = "∗†‡§¶‖*"
_SUP_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_LABEL_RE = re.compile(
    r"^\s*(?:\[[^\]\s]{1,12}\]|[•◦▪▫‣∙●○■□➢►▸]|\(?\d{1,2}[.)]|\([a-z0-9]{1,3}\))\s+(?=\S)")
_LABEL_ONLY_RE = re.compile(
    r"^\s*(?:\[[^\]\s]{1,12}\]|[•◦▪▫‣∙●○■□➢►▸]|\(?\d{1,2}[.)]|\([a-z0-9]{1,3}\))\s*$")
_EQNUM_RE = re.compile(r"^\(\s*[A-Z]?\d+(?:\.\d+)*[a-z]?\s*\)$")


# ---------------------------------------------------------------- rows

def _baseline(line: Line, size: float) -> float:
    best = None
    best_n = -1
    for sp in line.spans:
        if round(sp.size, 1) != size:
            continue
        n = sum(1 for ch in sp.text if not ch.isspace())
        if n > best_n:
            best, best_n = sp, n
    return best.origin[1] if best is not None else line.baseline_y


@dataclass
class _Row:
    lines: list[Line]
    size: float
    baseline: float
    bbox: BBox
    bold: bool
    text: str
    cell: bool = False   # a fragment cluster of a wide-gap row
    hang_x: float | None = None   # x where the text after a leading label starts

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def x1(self) -> float:
        return self.bbox[2]


def _label_hang_x(line: Line) -> float | None:
    """x of the first char after a leading label ("[3]", "•", "2.", "(a)", "[Abc12]")."""
    m = _LABEL_RE.match(line.text)
    if not m:
        return None
    k = m.end()
    i = 0
    for sp in line.spans:
        for ch in sp.chars:
            for _ in ch.c:
                if i == k:
                    return ch.bbox[0]
                i += 1
    return None


def _make_row(lines: list[Line], c: LayoutConfig, cell: bool = False,
              hang_x: float | None = None) -> _Row:
    lines = sorted(lines, key=lambda ln: (ln.bbox[0], ln.bbox[1]))
    if c.seg_hanging_indent and hang_x is None and not cell:
        if len(lines) >= 2 and _LABEL_ONLY_RE.match(lines[0].text):
            hang_x = lines[1].bbox[0]
        else:
            hang_x = _label_hang_x(lines[0])
    counts: dict[float, int] = defaultdict(int)
    bold = total = 0
    for ln in lines:
        for sp in ln.spans:
            n = sum(1 for ch in sp.text if not ch.isspace())
            counts[round(sp.size, 1)] += n
            total += n
            if sp.bold:
                bold += n
    if counts and max(counts.values()) > 0:
        best = max(counts.values())
        size = min(s for s, n in counts.items() if n == best)
    else:
        size = max(line_size(ln) for ln in lines)
    main = max(lines, key=lambda ln: sum(1 for ch in ln.text if not ch.isspace()))
    return _Row(
        lines=lines,
        size=size,
        baseline=_baseline(main, line_size(main)),
        bbox=union(*(ln.bbox for ln in lines)),
        bold=total > 0 and bold / total >= c.bold_frac,
        text=" ".join(ln.text.strip() for ln in lines).strip(),
        cell=cell,
        hang_x=hang_x,
    )


def _rows(lines: list[Line], c: LayoutConfig,
          extent: tuple[float, float] | None = None) -> list[list[_Row]]:
    """Rows top-down; each item is [plain row] or [cell, cell, ...] for a wide-gap row.

    `extent` = the column's x-range: a wide-gap row running edge to edge with few
    clusters is a loosely justified text line, not table cells.
    """
    info = sorted(((_baseline(ln, line_size(ln)), ln) for ln in lines),
                  key=lambda t: (t[0], t[1].bbox[0]))
    raw: list[list[tuple[float, Line]]] = []
    for bl, ln in info:
        if raw:
            cur = raw[-1]
            ref_bl = cur[0][0]
            sz = max(line_size(ln), max(line_size(x) for _, x in cur))
            same = abs(bl - ref_bl) <= c.row_baseline_tol * max(sz, 1.0)
            if same:
                cur.append((bl, ln))
                continue
        raw.append([(bl, ln)])
    out: list[list[_Row]] = []
    for grp in raw:
        frags = sorted((ln for _, ln in grp), key=lambda ln: ln.bbox[0])
        row = _make_row(frags, c)
        if len(frags) == 1:
            out.append([row])
            continue
        clusters: list[list[Line]] = [[frags[0]]]
        for ln in frags[1:]:
            gap = ln.bbox[0] - max(x.bbox[2] for x in clusters[-1])
            if gap > c.wide_gap_em * row.size:
                clusters.append([ln])
            else:
                clusters[-1].append(ln)
        # a trailing equation number stays with its equation
        if c.seg_eqnum_attach and len(clusters) >= 2:
            last = " ".join(ln.text.strip() for ln in clusters[-1])
            if _EQNUM_RE.match(last):
                tail = clusters.pop()
                clusters[-1].extend(tail)
        if c.seg_label_merge and len(clusters) == 2:
            lab = "".join(ln.text for ln in clusters[0]).strip()
            txt = " ".join(ln.text.strip() for ln in clusters[1])
            if len(lab.replace(" ", "")) <= c.label_max_chars and len(txt) >= c.label_text_chars:
                out.append([_make_row(frags, c, hang_x=clusters[1][0].bbox[0])])
                continue
        if len(clusters) == 1 or (c.seg_cell_lanes and extent is not None
                                  and _justified(row, clusters, extent, c)):
            out.append([row])
        else:
            out.append([_make_row(cl, c, cell=True) for cl in clusters])
    return out


def _justified(row: _Row, clusters: list[list[Line]], extent: tuple[float, float],
               c: LayoutConfig) -> bool:
    em = row.size or 1.0
    if len(clusters) > c.justified_max_clusters:
        return False
    if row.x0 > extent[0] + c.justified_left_em * em or row.x1 < extent[1] - c.justified_right_em * em:
        return False
    gaps = [b[0].bbox[0] - max(ln.bbox[2] for ln in a) for a, b in zip(clusters, clusters[1:])]
    return max(gaps) <= c.justified_max_gap_em * em


# ---------------------------------------------------------------- break rules

def _starts_marker(row: _Row, c: LayoutConfig, prev: _Row | None = None) -> bool:
    """Line starts with a bullet / enumerator / footnote marker.

    With `prev` given, an enumerator counts only when `prev` ends like an item
    (sentence/list punctuation) or stops well short of `cur`'s right edge.
    """
    t = row.text
    if not t:
        return False
    if _BULLET_RE.match(t):
        return True
    if _ENUM_RE.match(t):
        if prev is None or _ITEM_END_RE.search(prev.text) \
                or prev.x1 < row.x1 - c.item_short_em * (prev.size or 1.0):
            return True
    if t[0] in _FN_SYMBOLS or t[0] in _SUP_DIGITS:
        return True
    first = row.lines[0]
    for sp in first.spans:
        s = sp.text.strip()
        if not s:
            continue
        if sp.superscript and (s.isdigit() or all(c in _FN_SYMBOLS for c in s)
                               or (len(s) <= c.sup_marker_max_chars and s.isalpha())):
            return True
        break
    return False


@dataclass
class _Blk:
    rows: list[_Row] = field(default_factory=list)

    @property
    def x0(self) -> float:
        return min(r.x0 for r in self.rows)

    @property
    def x1(self) -> float:
        return max(r.x1 for r in self.rows)

    def is_caption(self) -> bool:
        return caption_kind(self.rows[0].text) is not None

    def hanging(self, c: LayoutConfig) -> bool:
        """First row at L, every later row aligned at an indent L + h."""
        if len(self.rows) < 2:
            return False
        r0, r1 = self.rows[0], self.rows[1]
        em = r1.size or 1.0
        if r1.x0 - r0.x0 < c.indent_em * em:
            return False
        return all(abs(r.x0 - r1.x0) <= c.align_em * em for r in self.rows[1:])


class _Ctx:
    def __init__(self, rules: Sequence[RuleLine], pitch: dict[float, float], c: LayoutConfig):
        self.rules = [r for r in rules if r.horizontal]
        self.pitch = pitch
        self.c = c

    def med_pitch(self, size: float) -> float:
        key = round(size * 2) / 2
        if key in self.pitch:
            return self.pitch[key]
        near = [k for k in self.pitch if abs(k - key) <= self.c.pitch_near]
        if near:
            k = min(near, key=lambda k: (abs(k - key), k))
            return self.pitch[k] * size / k if k else self.c.default_pitch * size
        return self.c.default_pitch * size

    def gap_break(self, prev: _Row, cur: _Row) -> bool:
        size = max(prev.size, cur.size)
        return cur.baseline - prev.baseline > self.med_pitch(size) + self.c.gap_k * size

    def rule_between(self, prev: _Row, cur: _Row) -> bool:
        tol = self.c.rule_between_tol
        top, bot = prev.bbox[3] - tol, cur.bbox[1] + tol
        x0 = min(prev.x0, cur.x0)
        x1 = max(prev.x1, cur.x1)
        for r in self.rules:
            y = (r.y0 + r.y1) / 2
            if top <= y <= bot and min(r.x1, x1) - max(r.x0, x0) > 0:
                return True
        return False


def _continues(prev: _Row, cur: _Row, c: LayoutConfig) -> bool:
    """`cur` is aligned with `prev` (used for the hanging-indent look-ahead)."""
    return (abs(cur.size - prev.size) <= c.size_jump
            and abs(cur.x0 - prev.x0) <= c.align_em * (cur.size or 1.0))


def _text_break(cx: _Ctx, blk: _Blk, cur: _Row, nxt: _Row | None, last_hanging: bool) -> bool:
    c = cx.c
    prev = blk.rows[-1]
    em = cur.size or 1.0
    if abs(cur.size - prev.size) > c.size_jump:
        return True
    if cx.gap_break(prev, cur):
        return True
    if prev.bold != cur.bold:
        return True
    if caption_kind(cur.text) is not None or _starts_marker(cur, c, prev):
        return True
    if cx.rule_between(prev, cur):
        return True
    if cur.x1 <= prev.x0 or cur.x0 >= prev.x1:
        return True
    if blk.is_caption():
        return cur.x0 < blk.x0 - c.caption_em * em or cur.x1 > blk.x1 + c.caption_em * em
    first = blk.rows[0]
    if c.seg_hanging_indent and len(blk.rows) == 1 and first.hang_x is not None \
            and abs(cur.x0 - first.hang_x) <= c.align_em * em:
        return False             # continuation aligned with the text after a label
    d = cur.x0 - prev.x0
    if abs(d) > c.max_indent_em * em:
        return True
    if c.seg_hanging_indent and blk.hanging(c):
        return abs(cur.x0 - blk.rows[1].x0) > c.align_em * em
    if d >= c.indent_em * em:
        if not c.seg_hanging_indent:
            return True          # indented line: a new paragraph (or a continuation the VLM joins)
        if len(blk.rows) >= 2:
            return True          # indented line after aligned lines: new paragraph
        if nxt is not None and not nxt.cell and _continues(cur, nxt, c) \
                and not cx.gap_break(cur, nxt):
            return False         # hanging continuation (stays indented)
        if _starts_marker(prev, c):
            return False         # list item continuation
        if nxt is not None and (cx.gap_break(cur, nxt) or abs(nxt.size - cur.size) > c.size_jump):
            return False         # cur ends a unit: 2-line hanging entry, not a 1-line paragraph
        return not last_hanging  # 2-line entry inside a hanging list
    if d <= -c.indent_em * em and len(blk.rows) >= 2:
        return True              # dedent after an aligned run (list item / quote ends)
    return False


def _cell_continues(cx: _Ctx, prev: _Row, cur: _Row) -> bool:
    c = cx.c
    if abs(cur.size - prev.size) > c.size_jump or prev.bold != cur.bold:
        return False
    if cx.gap_break(prev, cur) or cx.rule_between(prev, cur):
        return False
    if caption_kind(cur.text) is not None or _starts_marker(cur, c, prev):
        return False
    return min(prev.x1, cur.x1) - max(prev.x0, cur.x0) > 0


def _column_blocks(items: list[list[_Row]], cx: _Ctx) -> list[_Blk]:
    blocks: list[_Blk] = []
    text: _Blk | None = None
    lanes: list[_Blk] = []
    last_hanging = False
    for i, item in enumerate(items):
        if len(item) == 1 and not item[0].cell:
            cur = item[0]
            lanes = []
            nxt = None
            if i + 1 < len(items) and len(items[i + 1]) == 1:
                nxt = items[i + 1][0]
            if text is not None and not _text_break(cx, text, cur, nxt, last_hanging):
                text.rows.append(cur)
                continue
            if text is not None:
                last_hanging = text.hanging(cx.c) or (
                    len(text.rows) >= 2 and _starts_marker(text.rows[0], cx.c))
            text = _Blk([cur])
            blocks.append(text)
            continue
        if text is not None:
            last_hanging = text.hanging(cx.c) or (
                len(text.rows) >= 2 and _starts_marker(text.rows[0], cx.c))
        text = None
        if not cx.c.seg_cell_lanes:
            blocks.extend(_Blk([cell]) for cell in item)
            continue
        new_lanes: list[_Blk] = []
        used: set[int] = set()
        for cell in item:
            lane = None
            for k, ln in enumerate(lanes):
                if k not in used and _cell_continues(cx, ln.rows[-1], cell):
                    lane = ln
                    used.add(k)
                    break
            if lane is None:
                lane = _Blk([cell])
                blocks.append(lane)
            else:
                lane.rows.append(cell)
            new_lanes.append(lane)
        lanes = new_lanes
    return blocks


def _pitch_table(items_by_col: list[list[list[_Row]]], c: LayoutConfig) -> dict[float, float]:
    samples: dict[float, list[float]] = defaultdict(list)
    for items in items_by_col:
        plain = [it[0] for it in items if len(it) == 1 and not it[0].cell]
        for a, b in zip(plain, plain[1:]):
            if abs(a.size - b.size) > c.size_jump or a.size <= 0:
                continue
            p = b.baseline - a.baseline
            if c.pitch_min * a.size <= p <= c.pitch_max * a.size:
                samples[round(a.size * 2) / 2].append(p)
    return {k: statistics.median(v) for k, v in samples.items() if len(v) >= c.pitch_min_samples}


# ---------------------------------------------------------------- public API

@dataclass
class Group:
    """Lines of one future block, with its zone/column (None = not in a column)."""

    lines: list[Line]
    zone: int | None
    column: int | None

    @property
    def bbox(self) -> BBox:
        return union(*(ln.bbox for ln in self.lines))


def _zone_of(zones: Sequence[Zone], b: BBox, c: LayoutConfig) -> int:
    yc = (b[1] + b[3]) / 2
    cands = [i for i, z in enumerate(zones) if z.bbox[1] <= yc <= z.bbox[3]]
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        def score(i: int) -> tuple[float, int]:
            z = zones[i].bbox
            ov = min(b[3], z[3]) - max(b[1], z[1])
            fits = 1 if assign_column(zones[i], b, c) is not None else 0
            return (-fits, -ov, i)
        return min(cands, key=score)  # type: ignore[arg-type,return-value]

    def dist(i: int) -> float:
        z = zones[i].bbox
        return z[1] - yc if yc < z[1] else yc - z[3]

    return min(range(len(zones)), key=lambda i: (dist(i), i))


def segment_groups(page: PageAtoms, zones: Sequence[Zone], body_size: float,
                   cfg: LayoutConfig | None = None) -> list[Group]:
    """Groups of lines (future blocks) in rule reading order, with zone/column."""
    c = cfg if cfg is not None else LayoutConfig()
    pl = classify_lines(page, body_size, c)
    nz = len(zones)
    # region key -> lines; key = (zone, column) with zone -1 / nz for margins
    regions: dict[tuple[int, int], list[Line]] = defaultdict(list)
    none_col: dict[int, list[Line]] = defaultdict(list)
    for ln in pl.top:
        regions[(-1, 0)].append(ln)
    for ln in pl.bottom:
        regions[(nz, 0)].append(ln)
    if nz == 0:
        for ln in pl.core:
            regions[(0, 0)].append(ln)
    else:
        for ln in pl.core:
            zi = _zone_of(zones, ln.bbox, c)
            col = assign_column(zones[zi], ln.bbox, c)
            if col is None:
                none_col[zi].append(ln)
            else:
                regions[(zi, col)].append(ln)

    def extent(key: tuple[int, int], lines: list[Line]) -> tuple[float, float]:
        zi, col = key
        if 0 <= zi < nz and col < len(zones[zi].columns):
            colb = zones[zi].columns[col]
            return colb[0], colb[2]
        return min(ln.bbox[0] for ln in lines), max(ln.bbox[2] for ln in lines)

    items_by_region = {k: _rows(v, c, extent(k, v)) for k, v in regions.items()}
    none_items = {k: _rows(v, c) for k, v in none_col.items()}
    cx = _Ctx(page.rules, _pitch_table(list(items_by_region.values())
                                       + list(none_items.values()), c), c)

    keyed: list[tuple[tuple[float, float, float, float], Group]] = []
    single_zone = {i for i, z in enumerate(zones) if len(z.columns) <= 1}
    for (zi, col), items in items_by_region.items():
        in_col = 0 <= zi < nz
        for blk in _column_blocks(items, cx):
            lines = [ln for r in blk.rows for ln in r.lines]
            g = Group(lines=lines, zone=zi if in_col else None,
                      column=(0 if zi in single_zone else col) if in_col else None)
            b = g.bbox
            keyed.append(((zi, col, round(b[1], 1), b[0]), g))
    for zi, items in none_items.items():
        col_lines = [ln for (z, _), v in regions.items() if z == zi for ln in v]
        first_y = min((ln.bbox[1] for ln in col_lines), default=0.0)
        for blk in _column_blocks(items, cx):
            lines = [ln for r in blk.rows for ln in r.lines]
            g = Group(lines=lines, zone=zi, column=None)
            b = g.bbox
            ck = -1 if b[1] <= first_y else 10_000
            keyed.append(((zi, ck, round(b[1], 1), b[0]), g))
    for ln in sorted(pl.rotated, key=lambda ln: (round(ln.bbox[1], 1), ln.bbox[0])):
        b = ln.bbox
        keyed.append(((nz + 1, 0, round(b[1], 1), b[0]), Group([ln], None, None)))
    keyed.sort(key=lambda t: t[0])
    return [g for _, g in keyed]


def segment_page(page: PageAtoms, zones: Sequence[Zone], body_size: float,
                 cfg: LayoutConfig | None = None) -> list[list[Line]]:
    """Groups of lines (= future blocks), already in rule reading order (§6.2, §6.3)."""
    return [g.lines for g in segment_groups(page, zones, body_size, cfg)]

