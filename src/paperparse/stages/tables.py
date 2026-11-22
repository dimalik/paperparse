"""Stage `tables`: tables entirely from the VLM, exact by post-hoc grounding (DESIGN §23.2,
§32.2, §20 P8/P11/P12).

Per page with at least one `table` region (stage 4) or `table_caption` block:

1. first view — one call with the page image and the page's table caption blocks; the
   VLM returns every table on the page (structure + cell strings, spans at the top-left
   position, empty cells omitted);
2. each answer is validated (`validate_table`; with `tables.output: grid` the rows of
   strings are parsed by `structure_from_grid`) and matched to a region / caption block;
3. every cell string is grounded to whole words of the page's text layer
   (`ground_cell`): the stored text is the text-layer string, never the VLM string,
   unless the cell cannot be grounded (then it is kept with `grounded=False`);
4. second view — one call per table on a crop of its rough VLM box (or the whole page);
   the two grounded versions are compared (`tables_agree`). Disagreement keeps the
   version with the higher grounded share and flags `inconsistent`.

An answer cut at its ``max_tokens`` (`LLMTruncated`) is, with `tables.truncation_retry:
double`, retried once with twice the budget (first and second view); with `same` the
first view repeats the identical request and the second view gives up.

With `tables.output: grid` (PKG-73) an answer (first view: of any of its tables; second
view: of its table) with a row shorter than the table's width is asked once more, with
the model's own answer and the short rows named (``attempt=2``); the answer with fewer
short rows is kept. A short row that survives is padded on the right, never realigned.

With `tables.invalid_requery` (PKG-48 behaviour T; output "cells" only) a first-view
object that is not a valid grid but names, by `caption_id`, a table caption of the page
that no valid table of the same answer names is asked once more on its own: the
single-table request of the second view, in the grid encoding (it cannot state a span
collision; PKG-73's width re-ask included). A parsed answer becomes a table tied to that
caption, flagged `requeried`, and gets the normal second view in the cells encoding; a
failed answer leaves the object dropped (info diagnostic `table_requery` either way).

`tables.prompt_variant` (PKG-49) selects the wording of the cells-encoding prompts of
both views: "v1" = `tables/v2`; "rows" = plus the row rules (`tables/v2+rows`). Grid
prompts, schemas, parsers and every check are the same for both values.

Structure and cell assignment are the VLM's job: there is no geometric word-to-cell
assignment, no rule grid, no rule-line or drawing-based detection. Words only serve to
make cell strings exact. No LLM -> no tables (§32.6).
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from paperparse import textnorm
from paperparse.config import TablesConfig
from paperparse.context import ParseContext
from paperparse.geometry import union
from paperparse.grounding_short import ground_short
from paperparse.layout.regions import Region
from paperparse.layout.rules import caption_kind
from paperparse.llm import (CacheMiss, LLMBadOutput, LLMError, LLMTruncated, LLMUnavailable,
                            concurrency)
from paperparse.llm.concurrency import ChatRequest
from paperparse.llm.prompts import tables as prompt
from paperparse.llm.prompts.page_layout import short_id
from paperparse.model import FLOW_ROLES, BBox, Block, Cell, InlineAnn, Table
from paperparse.pdf.atoms import Span, Word
from paperparse.pdf.render import render_crop, render_page
from paperparse.stages.page_layout import PROTECTED_ROLES

__all__ = [
    "NAME", "VERIFY_STAGE", "MAX_GRID", "RawCell", "Structure", "CellGround",
    "GroundedTable", "validate_table", "structure_from_grid", "ground_cell", "ground_table",
    "tables_agree", "build_table", "run",
]

NAME = "tables"
VERIFY_STAGE = "tables_verify"
# PKG-69 (`tables.truncation_retry: double`): answer budget of the one retry of a cut answer
TRUNCATION_FACTOR = 2
MAX_GRID = 3000  # n_rows * n_cols above this is not a table answer we accept
ZERO_BOX: BBox = (0.0, 0.0, 0.0, 0.0)
_MAX_SPLITS = 20_000  # per chunk count, bounds the multi-line search on long cells

_DIGITS = re.compile(r"\d+")


# ---------------------------------------------------------------- structures

@dataclass
class RawCell:
    r: int
    c: int
    rs: int
    cs: int
    text: str


@dataclass
class Structure:
    caption_id: str | None  # short id as answered ("b012"); None for "none" / 2nd view
    label: str
    n_rows: int
    n_cols: int
    header_rows: int
    cells: list[RawCell]
    # grid answers only (`structure_from_grid`): rows padded on the right, and span
    # markers no cell consumed (both read as empty positions); not part of equality.
    # short_rows: (0-based row index, entries written) of the rows shorter than the
    # width; ncols_mismatch: all rows have one length that differs from the declared
    # n_cols (`declared_cols`).
    ragged_rows: int = field(default=0, compare=False)
    orphan_markers: int = field(default=0, compare=False)
    short_rows: list[tuple[int, int]] = field(default_factory=list, compare=False)
    ncols_mismatch: bool = field(default=False, compare=False)
    declared_cols: int | None = field(default=None, compare=False)
    # PKG-48 behaviour T: the table came from the single-table re-ask of an invalid
    # first-view object (flag `requeried`); not part of equality
    requeried: bool = field(default=False, compare=False)


@dataclass
class CellGround:
    words: list[Word]
    text: str
    bbox: BBox


@dataclass
class GroundedTable:
    structure: Structure
    grounds: list[CellGround | None]  # parallel to structure.cells
    grounded_share: float

    def text(self, i: int) -> str:
        g = self.grounds[i]
        return g.text if g is not None else self.structure.cells[i].text

    @property
    def n_ungrounded(self) -> int:
        return sum(1 for g in self.grounds if g is None)


# ---------------------------------------------------------------- validation

def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def validate_table(raw: Any) -> Structure | None:
    """A Structure, or None when the answer is not a consistent grid.

    None when: a field is missing or of the wrong type, a cell lies outside
    `n_rows x n_cols`, two cells overlap (spans considered), `n_rows * n_cols > MAX_GRID`,
    or there are no cells. Cells with blank text are empty cells and are dropped first.
    Rows or columns without any cell are kept (missing values are legitimate).
    """
    if not isinstance(raw, dict):
        return None
    n_rows, n_cols = _int(raw.get("n_rows")), _int(raw.get("n_cols"))
    header_rows = _int(raw.get("header_rows"))
    cells_raw = raw.get("cells")
    if n_rows is None or n_cols is None or n_rows < 1 or n_cols < 1:
        return None
    if n_rows * n_cols > MAX_GRID or not isinstance(cells_raw, list):
        return None
    cells: list[RawCell] = []
    for d in cells_raw:
        if not isinstance(d, dict):
            return None
        r, c, rs, cs = (_int(d.get(k)) for k in ("r", "c", "rs", "cs"))
        text = d.get("text")
        if r is None or c is None or rs is None or cs is None or not isinstance(text, str):
            return None
        if not text.strip():
            continue
        cells.append(RawCell(r=r, c=c, rs=rs, cs=cs, text=text))
    if not cells:
        return None
    occupied: set[tuple[int, int]] = set()
    for cell in cells:
        if cell.r < 0 or cell.c < 0 or cell.rs < 1 or cell.cs < 1:
            return None
        if cell.r + cell.rs > n_rows or cell.c + cell.cs > n_cols:
            return None
        for pos in itertools.product(range(cell.r, cell.r + cell.rs),
                                     range(cell.c, cell.c + cell.cs)):
            if pos in occupied:
                return None
            occupied.add(pos)
    cap = raw.get("caption_id")
    label = raw.get("label")
    return Structure(
        caption_id=cap if isinstance(cap, str) and cap != "none" else None,
        label=label.strip() if isinstance(label, str) else "",
        n_rows=n_rows, n_cols=n_cols,
        header_rows=min(max(header_rows or 0, 0), n_rows),
        cells=cells)


_MARKERS = (prompt.SPAN_LEFT, prompt.SPAN_UP)


def structure_from_grid(raw: Any) -> Structure | None:
    """A Structure from a grid answer (`tables.output: grid`), or None.

    `rows` is a list of rows of strings; `n_cols` is the declared width (an int >= 1, else
    treated as absent). n_rows = number of rows. When all rows have one length, n_cols =
    that length and no row is short (`ncols_mismatch` when a declared width differs).
    Otherwise n_cols = max(declared width, longest row) and the rows shorter than it are
    short rows: padded with "" on the right, recorded in `short_rows` (0-based index,
    entries written; `ragged_rows` = their number). Rows are never realigned. Entries are
    stripped; "<<" and "^^" are span markers. In row-major order every entry with text
    not yet covered is a cell: cs = 1 + the run of "<<" directly to its right, rs = 1 +
    the run of following rows in which its column is "^^" and each further column of
    the cell is "^^" or "<<". A marker no cell consumed is an empty position
    (`orphan_markers`). Overlapping cells cannot arise.

    None when `raw` is not a dict, `rows` is not a non-empty list of lists of strings,
    no entry holds text, or n_rows * n_cols > MAX_GRID. header_rows is clamped to
    0 … n_rows; caption_id and label as in `validate_table`.
    """
    if not isinstance(raw, dict):
        return None
    rows = raw.get("rows")
    if not isinstance(rows, list) or not rows:
        return None
    if not all(isinstance(row, list) and all(isinstance(e, str) for e in row)
               for row in rows):
        return None
    declared = _int(raw.get("n_cols"))
    if declared is not None and declared < 1:
        declared = None
    lengths = {len(row) for row in rows}
    longest = max(lengths)
    if len(lengths) == 1:
        n_cols, mismatch = longest, declared is not None and declared != longest
    else:
        n_cols, mismatch = max(declared or 0, longest), False
    n_rows = len(rows)
    if n_cols < 1 or n_rows * n_cols > MAX_GRID:
        return None
    short = [(i, len(row)) for i, row in enumerate(rows) if len(row) < n_cols]
    grid = [[e.strip() for e in row] + [""] * (n_cols - len(row)) for row in rows]
    if not any(e and e not in _MARKERS for row in grid for e in row):
        return None
    left, up = prompt.SPAN_LEFT, prompt.SPAN_UP
    covered = [[False] * n_cols for _ in range(n_rows)]
    cells: list[RawCell] = []
    for r in range(n_rows):
        for c in range(n_cols):
            text = grid[r][c]
            if covered[r][c] or not text or text in _MARKERS:
                continue
            cs = 1
            while c + cs < n_cols and grid[r][c + cs] == left and not covered[r][c + cs]:
                cs += 1
            rs = 1
            while (r + rs < n_rows and grid[r + rs][c] == up and not covered[r + rs][c]
                   and all(grid[r + rs][k] in _MARKERS and not covered[r + rs][k]
                           for k in range(c + 1, c + cs))):
                rs += 1
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    covered[rr][cc] = True
            cells.append(RawCell(r=r, c=c, rs=rs, cs=cs, text=text))
    orphans = sum(1 for r in range(n_rows) for c in range(n_cols)
                  if grid[r][c] in _MARKERS and not covered[r][c])
    header_rows = _int(raw.get("header_rows"))
    cap = raw.get("caption_id")
    label = raw.get("label")
    return Structure(
        caption_id=cap if isinstance(cap, str) and cap != "none" else None,
        label=label.strip() if isinstance(label, str) else "",
        n_rows=n_rows, n_cols=n_cols,
        header_rows=min(max(header_rows or 0, 0), n_rows),
        cells=cells, ragged_rows=len(short), orphan_markers=orphans, short_rows=short,
        ncols_mismatch=mismatch, declared_cols=declared)


def _parse(ctx: ParseContext, raw: Any) -> Structure | None:
    """One table answer under `tables.output` (the cells path is `validate_table`)."""
    if ctx.config.tables.output == "grid":
        return structure_from_grid(raw)
    return validate_table(raw)


def _grid_diags(ctx: ParseContext, s: Structure, page: int, what: str) -> None:
    """Info diagnostics of a parsed grid answer (only grid answers have nonzero counts)."""
    if s.ragged_rows:
        ctx.diag("info", "table_grid_ragged",
                 f"{what}: {s.ragged_rows} row(s) shorter than the table's width "
                 f"({s.n_cols} entries), padded with empty positions on the right",
                 stage=NAME, page=page)
    if s.ncols_mismatch:
        ctx.diag("info", "table_grid_ncols_mismatch",
                 f"{what}: n_cols {s.declared_cols} declared, every row has {s.n_cols} "
                 f"entries; the rows' width is used", stage=NAME, page=page)
    if s.orphan_markers:
        ctx.diag("info", "table_grid_orphan_markers",
                 f"{what}: {s.orphan_markers} span marker(s) not attached to a cell, "
                 f"read as empty positions", stage=NAME, page=page)


# ---------------------------------------------------------------- grounding

def _digits(s: str) -> list[str]:
    """Digit sequences after NFKC (a superscript "¹⁹" is the digits "19")."""
    return _DIGITS.findall(unicodedata.normalize("NFKC", s))


def _words_text(words: Iterable[Word], rank: dict[str, int],
                lexicon: set[str] | None) -> str:
    """The line-aware join of `words` (exactly what verify's I3′ recomputes)."""
    by_line: dict[str, list[Word]] = {}
    for w in words:
        by_line.setdefault(w.line_id, []).append(w)
    lines = sorted(by_line, key=lambda lid: rank.get(lid, 1 << 30))
    texts = [" ".join(w.text for w in sorted(by_line[lid], key=lambda w: w.char_start))
             for lid in lines]
    return textnorm.join_lines(texts, lexicon).text


@dataclass
class _Match:
    line: int           # index into the line set
    rank: int           # page reading rank of the line
    words: list[Word]
    score: float = 1.0


class _LineSet:
    """Lines (as word lists) prepared for matching; built once per table/page."""

    def __init__(self, lines: Sequence[Sequence[Word]], rank: dict[str, int]) -> None:
        self.lines = [sorted(ws, key=lambda w: w.char_start) for ws in lines if ws]
        self.ranks = [rank.get(ws[0].line_id, 1 << 30) for ws in self.lines]
        self.sq = [[textnorm.squash(w.text) for w in ws] for ws in self.lines]
        self._joined: list[tuple[str, list[tuple[int, int]]]] | None = None
        self._memo: dict[str, list[_Match]] = {}

    def joined(self, li: int) -> tuple[str, list[tuple[int, int]]]:
        """The line's words joined by single spaces, and each word's (start, end)."""
        if self._joined is None:
            out = []
            for ws in self.lines:
                offs: list[tuple[int, int]] = []
                pos = 0
                for w in ws:
                    offs.append((pos, pos + len(w.text)))
                    pos += len(w.text) + 1
                out.append((" ".join(w.text for w in ws), offs))
            self._joined = out
        return self._joined[li]

    def runs(self, text: str) -> list[_Match]:
        """Step (a): contiguous word runs within one line whose squash equals `text`'s,
        with equal digit sequences; in line order."""
        hit = self._memo.get(text)
        if hit is not None:
            return hit
        target = textnorm.squash(text)
        digits = _digits(text)
        out: list[_Match] = []
        if target:
            for li, sqs in enumerate(self.sq):
                ws = self.lines[li]
                for i, s0 in enumerate(sqs):
                    if not s0 or not target.startswith(s0):
                        continue
                    acc = ""
                    for j in range(i, len(sqs)):
                        acc += sqs[j]
                        if acc == target:
                            run = ws[i:j + 1]
                            src = " ".join(w.text for w in run)
                            if textnorm.squash(src) == target and _digits(src) == digits:
                                out.append(_Match(li, self.ranks[li], run))
                            break
                        if not target.startswith(acc):
                            break
        else:
            # A cell with no squash content (a dash placeholder): compare lenient forms
            # over runs of the same number of words.
            want = textnorm.norm_match(text, "lenient")
            n = len(text.split())
            if want and n:
                for li, ws in enumerate(self.lines):
                    for i in range(len(ws) - n + 1):
                        src = " ".join(w.text for w in ws[i:i + n])
                        if (textnorm.norm_match(src, "lenient") == want
                                and _digits(src) == digits):
                            out.append(_Match(li, self.ranks[li], ws[i:i + n]))
        self._memo[text] = out
        return out


def _unused(m: _Match, used: set[str]) -> bool:
    return not any(w.id in used for w in m.words)


def _pick(cands: list[_Match], text: str, used: set[str]) -> _Match | None:
    """Unused words first, then a run equal to the cell under strict normalization
    (case and punctuation as printed), then page order."""
    if not cands:
        return None
    want = textnorm.norm_match(text, "strict")

    def key(m: _Match) -> tuple[bool, bool]:
        src = " ".join(w.text for w in m.words)
        return (not _unused(m, used), textnorm.norm_match(src, "strict") != want)
    return min(cands, key=key)


def _multi_line(ls: _LineSet, text: str, used: set[str], max_lines: int) -> list[Word] | None:
    """Step (b): the cell's tokens in 2…max_lines consecutive chunks, each matching (a)
    on its own line, lines in increasing page order; fewest chunks first, then a
    combination of unused words."""
    tokens = text.split()
    n = len(tokens)
    digits = _digits(text)
    for k in range(2, min(max_lines, n) + 1):
        splits = list(itertools.islice(itertools.combinations(range(1, n), k - 1),
                                       _MAX_SPLITS))
        for only_unused in (True, False):
            for cuts in splits:
                bounds = (0, *cuts, n)
                chunks = [" ".join(tokens[bounds[t]:bounds[t + 1]]) for t in range(k)]
                cands = [ls.runs(ch) for ch in chunks]
                if not all(cands):
                    continue
                if only_unused:
                    cands = [[m for m in cs if _unused(m, used)] for cs in cands]
                    if not all(cands):
                        continue
                combo = _increasing(cands, 0, -1)
                if combo is None:
                    continue
                words = [w for m in combo for w in m.words]
                if _digits(" ".join(w.text for w in words)) == digits:
                    return words
    return None


def _increasing(cands: list[list[_Match]], t: int, last: int) -> list[_Match] | None:
    if t == len(cands):
        return []
    for m in cands[t]:
        if m.rank <= last:
            continue
        rest = _increasing(cands, t + 1, m.rank)
        if rest is not None:
            return [m, *rest]
    return None


def _short(ls: _LineSet, text: str, used: set[str]) -> list[Word] | None:
    """Step (c): `ground_short` on every line, widened to whole words; best score."""
    digits = _digits(text)
    best: tuple[float, bool, int] | None = None
    best_words: list[Word] | None = None
    for li in range(len(ls.lines)):
        src, offs = ls.joined(li)
        g = ground_short(text, src)
        if g is None:
            continue
        words = [w for w, (s, e) in zip(ls.lines[li], offs) if s < g.end and e > g.start]
        if not words or _digits(" ".join(w.text for w in words)) != digits:
            continue
        key = (g.score, not any(w.id in used for w in words), -li)
        if best is None or key > best:
            best, best_words = key, words
    return best_words


def _ground_in(ls: _LineSet, text: str, used: set[str], cfg: TablesConfig) -> list[Word] | None:
    m = _pick(ls.runs(text), text, used)
    if m is not None:
        return list(m.words)
    if len(text.split()) >= 2 and cfg.max_cell_lines >= 2:
        words = _multi_line(ls, text, used, cfg.max_cell_lines)
        if words is not None:
            return words
    return _short(ls, text, used)


def _rank_of(page_lines: Sequence[Sequence[Word]],
             scope_lines: Sequence[Sequence[Word]]) -> dict[str, int]:
    rank: dict[str, int] = {}
    for ws in page_lines:
        if ws:
            rank.setdefault(ws[0].line_id, len(rank))
    for ws in scope_lines:  # scope lines missing from the page list (hand-built input)
        if ws:
            rank.setdefault(ws[0].line_id, len(rank))
    return rank


def _cell_ground(words: list[Word], rank: dict[str, int],
                 lexicon: set[str] | None) -> CellGround:
    return CellGround(words=words, text=_words_text(words, rank, lexicon),
                      bbox=union(*(w.bbox for w in words)))


def ground_cell(text: str, scope_lines: Sequence[Sequence[Word]],
                page_lines: Sequence[Sequence[Word]], used: set[str], cfg: TablesConfig,
                *, lexicon: set[str] | None = None) -> CellGround | None:
    """Snap a VLM cell string to whole text-layer words (§23.2 step 2); None if it fails.

    Lines are word lists; `page_lines` in page reading order. Steps (a) exact run,
    (b) multi-line chunks, (c) `ground_short`, first on `scope_lines`, then on
    `page_lines`. The digit sequences of the cell and of the matched source must be
    equal. Words in `used` are avoided when an equal alternative exists. `lexicon` is the
    document lexicon used to join lines (as verify does).
    """
    rank = _rank_of(page_lines, scope_lines)
    return _ground_with(text, [_LineSet(scope_lines, rank), _LineSet(page_lines, rank)],
                        used, cfg, rank, lexicon)


def _ground_with(text: str, sets: list[_LineSet], used: set[str], cfg: TablesConfig,
                 rank: dict[str, int], lexicon: set[str] | None) -> CellGround | None:
    if not text.strip():
        return None
    for ls in sets:
        if not ls.lines:
            continue
        words = _ground_in(ls, text, used, cfg)
        if words is not None:
            return _cell_ground(words, rank, lexicon)
    return None


def ground_table(structure: Structure, scope_lines: Sequence[Sequence[Word]],
                 page_lines: Sequence[Sequence[Word]], cfg: TablesConfig,
                 *, lexicon: set[str] | None = None) -> GroundedTable:
    """Ground every cell (row-major); words used by earlier cells are avoided first."""
    rank = _rank_of(page_lines, scope_lines)
    sets = [_LineSet(scope_lines, rank), _LineSet(page_lines, rank)]
    used: set[str] = set()
    grounds: list[CellGround | None] = []
    for cell in structure.cells:
        g = _ground_with(cell.text, sets, used, cfg, rank, lexicon)
        if g is not None:
            used.update(w.id for w in g.words)
        grounds.append(g)
    n = len(grounds)
    share = sum(1 for g in grounds if g is not None) / n if n else 0.0
    return GroundedTable(structure=structure, grounds=grounds, grounded_share=share)


def tables_agree(a: GroundedTable, b: GroundedTable, agree_frac: float) -> bool:
    """§32.2 step 3: same grid size and >= agree_frac of the occupied positions hold
    lenient-equal final texts in both versions."""
    sa, sb = a.structure, b.structure
    if sa.n_rows != sb.n_rows or sa.n_cols != sb.n_cols:
        return False
    ta = {(c.r, c.c): a.text(i) for i, c in enumerate(sa.cells)}
    tb = {(c.r, c.c): b.text(i) for i, c in enumerate(sb.cells)}
    positions = set(ta) | set(tb)
    if not positions:
        return True
    same = sum(1 for p in positions if p in ta and p in tb
               and textnorm.norm_match(ta[p], "lenient") == textnorm.norm_match(tb[p], "lenient"))
    return same / len(positions) >= agree_frac


# ---------------------------------------------------------------- table assembly

def _label_number(label: str | None) -> tuple[str | None, str | None]:
    if not label:
        return None, None
    ck = caption_kind(label.strip() + ":")
    if ck is None:
        return label, None
    return ck[1], ck[2]


def _line_spans(ctx: ParseContext, line_id: str) -> list[Span | None]:
    """Source span per code point of the line's text."""
    ln = ctx.line(line_id)
    out: list[Span | None] = []
    for sp in ln.spans:
        for ch in sp.chars:
            out.extend(sp for _ in ch.c)
    return out


def _cell_anns(ctx: ParseContext, g: CellGround) -> list[InlineAnn]:
    """sup/sub/bold runs of a grounded cell, from its words' source spans."""
    if ctx.atoms is None:
        return []
    by_line: dict[str, list[Word]] = {}
    for w in g.words:
        by_line.setdefault(w.line_id, []).append(w)
    rank = {ln.id: i for p in ctx.atoms.pages for i, ln in enumerate(p.lines)}
    lines = sorted(by_line, key=lambda lid: rank.get(lid, 1 << 30))
    texts: list[str] = []
    srcs: list[list[Span | None]] = []
    for lid in lines:
        spans = _line_spans(ctx, lid)
        ws = sorted(by_line[lid], key=lambda w: w.char_start)
        t: list[str] = []
        s: list[Span | None] = []
        for k, w in enumerate(ws):
            if k:
                t.append(" ")
                s.append(None)
            t.append(w.text)
            s.extend(spans[w.char_start + i] if w.char_start + i < len(spans) else None
                     for i in range(len(w.text)))
        texts.append("".join(t))
        srcs.append(s)
    jr = textnorm.join_lines(texts, ctx.lexicon)
    if jr.text != g.text:
        return []
    per_char: list[tuple[int, Span | None] | None] = []
    for m in jr.char_map:
        if m is None:
            per_char.append(None)
        else:
            li, off = m
            per_char.append((li, srcs[li][off] if off < len(srcs[li]) else None))

    anns: list[InlineAnn] = []
    preds = (("sup", lambda sp: sp.superscript), ("sub", lambda sp: sp.subscript),
             ("bold", lambda sp: sp.bold))
    for kind, pred in preds:
        start: int | None = None
        cur_line = -1
        for i, pc in enumerate([*per_char, None]):
            line = pc[0] if pc is not None else -1
            # a run ends at a line join, at a char without the property, or at the end;
            # a space between two words of one line (no span) neither starts nor ends it
            hit = None if pc is None or pc[1] is None else bool(pred(pc[1]))
            ends = pc is None or (line != cur_line and start is not None) or hit is False
            if ends and start is not None:
                e = i
                while e > start and g.text[e - 1].isspace():
                    e -= 1
                if start < e:
                    anns.append(InlineAnn(start=start, end=e, kind=kind))  # type: ignore[arg-type]
                start = None
            if pc is not None:
                cur_line = line
            if hit and start is None:
                start = i
    anns.sort(key=lambda a: (a.start, a.kind))
    return anns


def _may_convert(ctx: ParseContext, b: Block) -> bool:
    """The role policy gate stage 4 applies to float content (protected roles stay)."""
    if b.role_source == "vlm":
        return True
    role, conf = b.role, b.role_conf
    cfg = ctx.config
    if role in PROTECTED_ROLES and conf is not None and conf >= cfg.page_layout.protect_conf:
        return False
    if role == "unknown" or conf is None:
        return True
    if cfg.role_policy == "vlm":
        return True
    if cfg.role_policy == "hybrid":
        return conf < cfg.page_layout.hybrid_conf
    return False


def _body_blocks(ctx: ParseContext, page: int, gt: GroundedTable, region: Region | None,
                 exclude: set[str]) -> list[str]:
    """Region content ∪ blocks with >= body_word_frac of their words in grounded cells;
    blocks that may not be table body (captions, protected or gated roles) are left out."""
    doc = ctx.doc
    assert doc is not None and ctx.atoms is not None
    used = {w.id for g in gt.grounds if g is not None for w in g.words}
    content = set(region.content_ids) if region is not None else set()
    words_by_line: dict[str, int] = {}
    used_by_line: dict[str, int] = {}
    for w in ctx.atoms.pages[page].words:
        words_by_line[w.line_id] = words_by_line.get(w.line_id, 0) + 1
        if w.id in used:
            used_by_line[w.line_id] = used_by_line.get(w.line_id, 0) + 1
    frac = ctx.config.tables.body_word_frac
    out: list[str] = []
    for b in doc.blocks:
        if b.page != page or b.id in exclude:
            continue
        n = sum(words_by_line.get(lid, 0) for lid in b.line_ids)
        k = sum(used_by_line.get(lid, 0) for lid in b.line_ids)
        if b.id not in content and not (n and k / n >= frac):
            continue
        if b.role == "table_body":
            out.append(b.id)
        elif b.role in FLOW_ROLES and _may_convert(ctx, b):
            b.role_alt = b.role
            b.role = "table_body"
            b.role_source = "merged"
            b.level = None
            order = ctx.page_order.get(page)
            if order is not None and b.id in order:
                order.remove(b.id)
            out.append(b.id)
    return out


def build_table(ctx: ParseContext, page: int, gt: GroundedTable, region: Region | None,
                caption_block: Block | None, *, table_id: str = "tbl-00",
                exclude_body: set[str] | None = None) -> Table:
    """The Table for one kept version (cells, label, caption, body blocks, bbox).

    Converts its body blocks to `table_body` (out of `ctx.page_order`).
    """
    st = gt.structure
    caption_ids = [caption_block.id] if caption_block is not None else []
    caption_text = caption_block.text if caption_block is not None else ""
    parsed = caption_kind(caption_text) if caption_block is not None else None
    if parsed is not None:
        label, number = parsed[1], parsed[2]
    else:
        label, number = _label_number(st.label or (region.label if region else None))

    cells: list[Cell] = []
    for raw, g in zip(st.cells, gt.grounds):
        hdr = raw.r < st.header_rows
        if g is not None:
            cells.append(Cell(r=raw.r, c=raw.c, rs=raw.rs, cs=raw.cs, text=g.text,
                              bbox=g.bbox, is_header=hdr, anns=_cell_anns(ctx, g),
                              word_ids=[w.id for w in g.words], grounded=True))
        else:
            cells.append(Cell(r=raw.r, c=raw.c, rs=raw.rs, cs=raw.cs, text=raw.text,
                              bbox=None, is_header=hdr, word_ids=[], grounded=False))

    boxes = [c.bbox for c in cells if c.bbox is not None]
    if boxes:
        bbox = union(*boxes)
    elif region is not None and region.bbox_vlm is not None:
        bbox = region.bbox_vlm
    else:
        bbox = ZERO_BOX

    exclude = set(exclude_body or ()) | set(caption_ids)
    body = _body_blocks(ctx, page, gt, region, exclude)
    flags = [f"ungrounded_cells:{gt.n_ungrounded}"] if gt.n_ungrounded else []
    return Table(id=table_id, label=label, number=number, page=page, bbox=bbox,
                 caption_block_ids=caption_ids, caption_text=caption_text,
                 body_block_ids=body, n_rows=st.n_rows, n_cols=st.n_cols,
                 header_rows=st.header_rows, cells=cells, structure_source="vlm",
                 flags=flags)


# ---------------------------------------------------------------- stage

@dataclass
class _State:
    unavailable: bool = False
    any_ok: bool = False
    any_failed: bool = False


@dataclass
class _Pending:
    page: int
    structure: Structure
    region: Region | None = None
    caption: Block | None = None
    extra_flags: list[str] = field(default_factory=list)


def _table_pages(ctx: ParseContext) -> list[int]:
    doc = ctx.doc
    assert doc is not None
    pages = {p for p, rs in ctx.regions.items() if any(r.kind == "table" for r in rs)}
    pages |= {b.page for b in doc.blocks if b.role == "table_caption"}
    return sorted(pages)


def _page_lines(ctx: ParseContext, page: int) -> tuple[dict[str, list[Word]], list[list[Word]]]:
    assert ctx.atoms is not None
    pa = ctx.atoms.pages[page]
    by_line: dict[str, list[Word]] = {ln.id: [] for ln in pa.lines}
    for w in pa.words:
        by_line.setdefault(w.line_id, []).append(w)
    return by_line, [by_line[ln.id] for ln in pa.lines]


def _scope_lines(ctx: ParseContext, page: int, region: Region | None,
                 by_line: dict[str, list[Word]]) -> list[list[Word]]:
    doc = ctx.doc
    assert doc is not None
    ids = list(region.content_ids) if region is not None and region.content_ids else []
    if not ids:
        ids = [b.id for b in doc.blocks if b.page == page and b.role == "table_body"]
    out: list[list[Word]] = []
    for bid in ids:
        out.extend(by_line.get(lid, []) for lid in doc.block(bid).line_ids)
    return out


def _request(messages: list[dict], *, stage: str, max_tokens: int, schema: dict,
             version: str, attempt: int = 0) -> ChatRequest:
    return ChatRequest(messages, stage=stage, prompt_version=version, think=False,
                       max_tokens=max_tokens, temperature=0.0, json_schema=schema,
                       attempt=attempt)


def _chat(ctx: ParseContext, req: ChatRequest) -> Any:
    assert ctx.llm is not None
    return ctx.llm.chat(req.messages, **req.kwargs()).parsed


def first_view_request(ctx: ParseContext, page: int, captions: list[Block]) -> ChatRequest:
    """The attempt-0 first-view request of `page` (the one builder of the serial call
    and the prefetch plan; the retry is the same request with ``attempt=1``)."""
    dpi = ctx.config.tables.page_dpi
    png, _, _ = concurrency.render_memo(ctx, ("page", page, dpi),
                                        lambda: render_page(ctx.pdf_path, page, dpi))
    caps = [(short_id(b.id), b.text) for b in captions]
    out, var = ctx.config.tables.output, ctx.config.tables.prompt_variant
    return _request(prompt.build_messages(png, caps, out, var), stage=NAME,
                    max_tokens=prompt.MAX_TOKENS,
                    schema=prompt.schema([c for c, _ in caps], out),
                    version=prompt.version(out, var))


def _escalated(req: ChatRequest) -> ChatRequest:
    """§32.2 (PKG-69): the retry of an answer cut at its ``max_tokens`` — the same
    messages and schema, ``attempt=1``, twice the answer budget. At temperature 0 the
    identical request is cut at the same place; only the affected page pays."""
    return replace(req, attempt=1, max_tokens=TRUNCATION_FACTOR * req.max_tokens)


def _retry_diag(ctx: ParseContext, view: str, req: ChatRequest, page: int,
                ok: bool, what: str = "") -> None:
    ctx.diag("info", "tables_truncation_retry",
             f"{view} ({req.stage}){what}: answer cut at max_tokens="
             f"{req.max_tokens // TRUNCATION_FACTOR}, retried with max_tokens="
             f"{req.max_tokens}: {'ok' if ok else 'failed'}", stage=NAME, page=page)


def _first_view(ctx: ParseContext, page: int, captions: list[Block],
                st: _State) -> list[Any] | None:
    req = first_view_request(ctx, page, captions)
    double = ctx.config.tables.truncation_retry == "double"
    last: Exception | None = None
    for attempt in (0, 1):
        escalate = double and attempt == 1 and isinstance(last, LLMTruncated)
        r = _escalated(req) if escalate else replace(req, attempt=attempt)
        try:
            parsed = _chat(ctx, r)
        except LLMUnavailable as e:
            if escalate:
                _retry_diag(ctx, "first view", r, page, False)
            st.unavailable = True
            ctx.diag("warn", "tables_failed",
                     f"LLM unavailable; no table calls for the rest of the document: {e}",
                     stage=NAME, page=page)
            return None
        except (LLMBadOutput, CacheMiss, LLMError) as e:
            last = e
            if escalate:
                _retry_diag(ctx, "first view", r, page, False)
            continue
        tables = parsed.get("tables") if isinstance(parsed, dict) else None
        if escalate:
            _retry_diag(ctx, "first view", r, page, isinstance(tables, list))
        if isinstance(tables, list):
            st.any_ok = True
            if ctx.config.tables.output == "grid":
                return _width_first(ctx, page, r, parsed, tables, st)
            return tables
        last = LLMBadOutput("answer has no 'tables' list")
    st.any_failed = True
    ctx.diag("warn", "tables_failed",
             f"table transcription failed after a retry: {last!s}"[:300],
             stage=NAME, page=page)
    return None


# ---- PKG-73: one re-ask of a grid answer with rows shorter than the table's width

WIDTH_ATTEMPT = 2  # attempt number of the width re-ask (0 = first ask, 1 = retry)


def _short_total(structs: Iterable[Structure | None]) -> int:
    return sum(len(s.short_rows) for s in structs if s is not None)


def _width_fault(s: Structure, position: int | None) -> prompt.WidthFault:
    return prompt.WidthFault(position=position, label=s.label, width=s.n_cols,
                             short_rows=[(i + 1, n) for i, n in s.short_rows])


def _width_reask(ctx: ParseContext, req: ChatRequest, parsed: Any,
                 faults: list[prompt.WidthFault], st: _State) -> tuple[Any, str | None]:
    """(parsed re-ask answer, None) or (None, why it failed). Same stage, schema,
    max_tokens and version as `req`, ``attempt=2``; never retried."""
    r = replace(req, messages=prompt.width_reask_messages(req.messages, parsed, faults),
                attempt=WIDTH_ATTEMPT)
    try:
        return _chat(ctx, r), None
    except LLMUnavailable as e:
        st.unavailable = True
        return None, type(e).__name__
    except (LLMBadOutput, CacheMiss, LLMError) as e:
        return None, type(e).__name__


def _width_diag(ctx: ParseContext, page: int, view: str, before: int,
                after: int | None, kept_reask: bool, why: str | None = None) -> None:
    if after is None:
        msg = f"{view}: {before} short row(s); re-ask failed ({why}); kept the first answer"
    else:
        msg = (f"{view}: short rows {before} -> {after}; kept the "
               f"{'re-ask' if kept_reask else 'first'} answer")
    ctx.diag("info", "table_grid_width_retry", msg, stage=NAME, page=page)


def _width_first(ctx: ParseContext, page: int, req: ChatRequest, parsed: Any,
                 tables: list[Any], st: _State) -> list[Any]:
    """§32.2 (PKG-73): a first-view grid answer in which a table has short rows is asked
    once more with the short rows named; the answer with fewer short rows in total is
    kept (tie: the first). A failed, cut or unparsable re-ask keeps the first answer."""
    structs = [structure_from_grid(raw) for raw in tables]
    faults = [_width_fault(s, k + 1) for k, s in enumerate(structs)
              if s is not None and s.short_rows]
    if not faults:
        return tables
    before = _short_total(structs)
    again, why = _width_reask(ctx, req, parsed, faults, st)
    tables2 = again.get("tables") if isinstance(again, dict) else None
    if not isinstance(tables2, list):
        _width_diag(ctx, page, "first view", before, None, False,
                    why or "answer has no 'tables' list")
        return tables
    after = _short_total(structure_from_grid(raw) for raw in tables2)
    _width_diag(ctx, page, "first view", before, after, after < before)
    return tables2 if after < before else tables


def _width_second(ctx: ParseContext, p: _Pending, label: str, req: ChatRequest,
                  parsed: Any, s: Structure, st: _State, view: str | None = None) -> Structure:
    """The width re-ask of a second-view grid answer (same rule as `_width_first`); also
    of the single-table re-ask of an invalid first-view object (PKG-48, `view` names it)."""
    if not s.short_rows:
        return s
    view = view or f"second view of {label or 'a table'}"
    before = len(s.short_rows)
    again, why = _width_reask(ctx, req, parsed, [_width_fault(s, None)], st)
    s2 = structure_from_grid(again) if again is not None else None
    if s2 is None:
        _width_diag(ctx, p.page, view, before, None, False, why or "not a valid grid")
        return s
    after = len(s2.short_rows)
    _width_diag(ctx, p.page, view, before, after, after < before)
    return s2 if after < before else s


def second_view_request(ctx: ParseContext, p: _Pending, label: str,
                        caption_start: str, output: str | None = None) -> ChatRequest:
    """The second-view request of one matched table (the one builder of the serial call
    and the prefetch plan). `output` overrides `tables.output` (PKG-48: the single-table
    re-ask of an invalid first-view object is this request in the grid encoding)."""
    cfg = ctx.config.tables
    doc = ctx.doc
    assert doc is not None
    png: bytes | None = None
    if p.region is not None and p.region.bbox_vlm is not None:
        pg = doc.pages[p.page]
        mx, my = cfg.crop_margin_frac * pg.width, cfg.crop_margin_frac * pg.height
        x0, y0, x1, y1 = p.region.bbox_vlm
        try:
            box = (x0 - mx, y0 - my, x1 + mx, y1 + my)
            png, _, _, _ = concurrency.render_memo(
                ctx, ("crop", p.page, box, cfg.crop_dpi, 0),
                lambda: render_crop(ctx.pdf_path, p.page, box, dpi=cfg.crop_dpi, pad_pt=0))
        except ValueError:
            png = None
    if png is None:
        dpi = cfg.verify_page_dpi
        png, _, _ = concurrency.render_memo(ctx, ("page", p.page, dpi),
                                            lambda: render_page(ctx.pdf_path, p.page, dpi))
    out = cfg.output if output is None else output
    var = cfg.prompt_variant  # PKG-49; cells encoding only (prompt.version / builders)
    return _request(prompt.build_one_messages(png, label, caption_start, out, var),
                    stage=VERIFY_STAGE, max_tokens=prompt.ONE_MAX_TOKENS,
                    schema=prompt.one_schema(out), version=prompt.version(out, var))


def _second_view(ctx: ParseContext, p: _Pending, label: str, caption_start: str,
                 st: _State) -> Structure | None:
    req = second_view_request(ctx, p, label, caption_start)
    try:
        parsed = _chat(ctx, req)
    except LLMUnavailable:
        st.unavailable = True
        return None
    except LLMTruncated:
        if ctx.config.tables.truncation_retry != "double":
            return None
        return _second_view_escalated(ctx, p, label, _escalated(req), st)
    except (LLMBadOutput, CacheMiss, LLMError):
        return None
    s = _parse(ctx, parsed)
    if s is not None and ctx.config.tables.output == "grid":
        s = _width_second(ctx, p, label, req, parsed, s, st)
        _grid_diags(ctx, s, p.page, f"second view of {label or 'a table'}")
    return s


def _second_view_escalated(ctx: ParseContext, p: _Pending, label: str, req: ChatRequest,
                           st: _State) -> Structure | None:
    what = f" of {label}" if label else ""
    try:
        parsed = _chat(ctx, req)
    except LLMUnavailable:
        _retry_diag(ctx, "second view", req, p.page, False, what)
        st.unavailable = True
        return None
    except (LLMBadOutput, CacheMiss, LLMError):
        _retry_diag(ctx, "second view", req, p.page, False, what)
        return None
    s = _parse(ctx, parsed)
    _retry_diag(ctx, "second view", req, p.page, s is not None, what)
    if s is not None and ctx.config.tables.output == "grid":
        s = _width_second(ctx, p, label, req, parsed, s, st)
        _grid_diags(ctx, s, p.page, f"second view of {label or 'a table'}")
    return s


# ---- PKG-48 behaviour T: single-table re-ask of an invalid first-view object

REQUERY_OUTPUT = "grid"  # the re-ask's encoding: it cannot state a span collision


def _requery_caption(raw: Any, captions: list[Block], named: set[str]) -> Block | None:
    """The table caption block of the page an invalid first-view object names by
    `caption_id`, unless a valid table of the same answer names it (else None)."""
    if not isinstance(raw, dict):
        return None
    cid = raw.get("caption_id")
    if not isinstance(cid, str) or cid == "none" or cid in named:
        return None
    return next((b for b in captions
                 if b.role == "table_caption" and short_id(b.id) == cid), None)


def _requery(ctx: ParseContext, page: int, raw: Any, cap: Block,
             st: _State) -> Structure | None:
    """§32.2 (PKG-48): the existing single-table request for the caption `cap` (crop of
    the rough box of the table region that lists the caption, else the whole page),
    built in the grid encoding, ``attempt=0``; PKG-73's width re-ask included. The
    parsed table, tied to `cap` and flagged `requeried`, or None (failed, cut or not a
    valid grid: the object stays dropped). Info diagnostic `table_requery`."""
    kind = caption_kind(cap.text)
    label = kind[1] if kind is not None else (
        raw.get("label").strip() if isinstance(raw.get("label"), str) else "")
    region = next((r for r in ctx.regions.get(page, [])
                   if r.kind == "table" and cap.id in r.caption_ids), None)
    p = _Pending(page=page, structure=Structure(None, label, 1, 1, 0, []), region=region,
                 caption=cap)
    req = second_view_request(ctx, p, label, cap.text[:60], output=REQUERY_OUTPUT)
    view = f"re-ask of {label or 'a table'}"
    s: Structure | None = None
    why = ""
    try:
        parsed = _chat(ctx, req)
    except LLMUnavailable as e:
        st.unavailable = True
        why = type(e).__name__
    except (LLMBadOutput, CacheMiss, LLMError) as e:
        why = type(e).__name__
    else:
        s = structure_from_grid(parsed)
        if s is None:
            why = "not a valid grid"
        else:
            s = _width_second(ctx, p, label, req, parsed, s, st, view=view)
            _grid_diags(ctx, s, page, view)
    if s is None:
        ctx.diag("info", "table_requery",
                 f"{label or 'table'}: invalid first-view object re-asked in the grid "
                 f"encoding; failed ({why}); dropped", stage=NAME, page=page,
                 block_id=cap.id)
        return None
    s.caption_id = short_id(cap.id)
    s.label = s.label or label
    s.requeried = True
    ctx.diag("info", "table_requery",
             f"{label or 'table'}: invalid first-view object re-asked in the grid "
             f"encoding; recovered ({s.n_rows}x{s.n_cols}, {len(s.short_rows)} short "
             f"row(s))", stage=NAME, page=page, block_id=cap.id)
    return s


def _match(ctx: ParseContext, page: int, structs: list[Structure],
           captions: list[Block]) -> list[_Pending]:
    """Tie each table to a caption block (by caption id) and a region (by caption id,
    else by order of appearance among the page's table regions)."""
    regions = [r for r in ctx.regions.get(page, []) if r.kind == "table"]
    by_short = {short_id(b.id): b for b in captions}
    used_caps: set[str] = set()
    used_regions: set[int] = set()
    out = [_Pending(page=page, structure=s) for s in structs]
    for p in out:  # pass 1: caption ids
        cid = p.structure.caption_id
        b = by_short.get(cid) if cid is not None else None
        if b is None or b.id in used_caps:
            continue
        used_caps.add(b.id)
        p.caption = b
        for k, r in enumerate(regions):
            if k not in used_regions and b.id in r.caption_ids:
                used_regions.add(k)
                p.region = r
                break
    for p in out:  # pass 2: order of appearance
        if p.region is not None or p.caption is not None:
            continue
        for k, r in enumerate(regions):
            if k in used_regions:
                continue
            free = [c for c in r.caption_ids if c not in used_caps
                    and c in {b.id for b in captions}]
            if any(c in used_caps for c in r.caption_ids):
                continue  # this region's caption already went to another table
            used_regions.add(k)
            p.region = r
            if free:
                used_caps.add(free[0])
                p.caption = next(b for b in captions if b.id == free[0])
            break
    return out


def _page_captions(ctx: ParseContext, page: int) -> list[Block]:
    doc = ctx.doc
    assert doc is not None
    ids = {b.id for b in doc.blocks if b.page == page and b.role == "table_caption"}
    for r in ctx.regions.get(page, []):
        if r.kind == "table":
            ids.update(c for c in r.caption_ids if doc.block(c).role == "table_caption")
    return [b for b in doc.blocks if b.id in ids]


def _prefetch(ctx: ParseContext, pages: list[int]) -> None:
    """Prefetch waves (only when the client prefetches; no side effects on ctx/doc).

    Wave 1: the attempt-0 first view of every table page. Wave 2 (with
    `tables.consistency_check`), pages in order: the wave-1 answer is peeked, validated
    and matched as in the serial loop, and the second view of every matched table is
    prefetched."""
    llm = ctx.llm
    if not concurrency.active(llm) or not pages:
        return
    assert llm is not None
    plans = []
    for page in pages:
        captions = _page_captions(ctx, page)
        plans.append((page, captions, first_view_request(ctx, page, captions)))
    llm.prefetch([req for *_, req in plans])
    if not ctx.config.tables.consistency_check:
        return
    for page, captions, req in plans:
        res = llm.peek(req)
        tables = res.parsed.get("tables") if res is not None and isinstance(res.parsed, dict) \
            else None
        if not isinstance(tables, list):
            continue
        structs = [s for s in (_parse(ctx, raw) for raw in tables) if s is not None]
        second = []
        for p in _match(ctx, page, structs, captions):
            label, caption_start = _check_label(p)
            second.append(second_view_request(ctx, p, label, caption_start))
        llm.prefetch(second)


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None and ctx.atoms is not None
    cfg = ctx.config.tables
    pages = _table_pages(ctx)
    doc.tables = []

    if ctx.llm is None:
        if pages:
            ctx.diag("warn", "tables_skipped_no_llm",
                     f"no LLM: tables on {len(pages)} page(s) are not transcribed; their "
                     f"text stays in the flow", stage=NAME)
        ctx.stage_methods[NAME] = "skipped"
        return

    ctx.prompt_versions[NAME] = prompt.version(cfg.output, cfg.prompt_variant)
    ctx.prompt_versions[VERIFY_STAGE] = prompt.version(cfg.output, cfg.prompt_variant)
    requery = cfg.invalid_requery and cfg.output == "cells"
    if requery:
        ctx.prompt_versions["tables_requery"] = prompt.version(REQUERY_OUTPUT)
    st = _State()
    tables: list[Table] = []
    claimed_body: set[str] = set()
    _prefetch(ctx, pages)

    for page in pages:
        if st.unavailable:
            break
        captions = _page_captions(ctx, page)
        answers = _first_view(ctx, page, captions, st)
        if answers is None:
            continue
        slots: list[Structure | None] = []
        for k, raw in enumerate(answers):
            s = _parse(ctx, raw)
            if s is None:
                ctx.diag("warn", "table_invalid",
                         f"table #{k + 1} of the page answer is not a valid grid; dropped",
                         stage=NAME, page=page)
            else:
                _grid_diags(ctx, s, page, f"table #{k + 1} of the page answer")
            slots.append(s)
        if requery and not st.unavailable:
            named = {s.caption_id for s in slots if s is not None and s.caption_id}
            for k, raw in enumerate(answers):
                cap = None if slots[k] is not None else _requery_caption(raw, captions, named)
                if cap is None or st.unavailable:
                    continue
                named.add(short_id(cap.id))  # one re-ask per caption
                slots[k] = _requery(ctx, page, raw, cap, st)
        structs = [s for s in slots if s is not None]
        by_line, page_lines = _page_lines(ctx, page)
        for p in _match(ctx, page, structs, captions):
            scope = _scope_lines(ctx, page, p.region, by_line)
            first = ground_table(p.structure, scope, page_lines, cfg, lexicon=ctx.lexicon)
            kept, flags = first, []
            if cfg.consistency_check:
                kept, flags = _check(ctx, p, first, scope, page_lines, st)
            if p.structure.requeried:
                flags = ["requeried", *flags]
            t = build_table(ctx, page, kept, p.region, p.caption,
                            table_id=f"tbl-{len(tables) + 1:02d}", exclude_body=claimed_body)
            t.flags.extend(flags)
            claimed_body.update(t.body_block_ids)
            tables.append(t)

    # table caption blocks left without a table
    used_caps = {c for t in tables for c in t.caption_block_ids}
    for b in doc.blocks:
        if b.role == "table_caption" and b.id not in used_caps:
            ctx.diag("warn", "table_missing",
                     f"table caption {b.text[:40]!r} has no transcribed table",
                     stage=NAME, page=b.page, block_id=b.id)

    doc.tables = tables
    if st.any_ok or not pages:
        ctx.stage_methods[NAME] = "vlm"
    else:
        ctx.stage_methods[NAME] = "fallback"


def _check_label(p: _Pending) -> tuple[str | None, str]:
    """(label, caption start) the second view is asked for."""
    if p.caption is not None:
        parsed = caption_kind(p.caption.text)
        label = parsed[1] if parsed is not None else p.structure.label
        return label, p.caption.text[:60]
    label = p.structure.label or (p.region.label if p.region and p.region.label else "")
    return label, ""


def _check(ctx: ParseContext, p: _Pending, first: GroundedTable,
           scope: list[list[Word]], page_lines: list[list[Word]],
           st: _State) -> tuple[GroundedTable, list[str]]:
    """§32.2: second view, comparison, and the kept version with its flags."""
    cfg = ctx.config.tables
    label, caption_start = _check_label(p)
    if st.unavailable:
        return first, ["unverified"]
    second_s = _second_view(ctx, p, label, caption_start, st)
    if second_s is None:
        ctx.diag("info", "table_unverified",
                 f"second transcription of {label or 'a table'!s} failed or was invalid",
                 stage=NAME, page=p.page)
        return first, ["unverified"]
    second = ground_table(second_s, scope, page_lines, cfg, lexicon=ctx.lexicon)
    if tables_agree(first, second, cfg.agree_frac):
        return first, []
    kept = second if second.grounded_share > first.grounded_share else first
    which = "second" if kept is second else "first"
    ctx.diag("warn", "table_inconsistent",
             f"{label or 'table'}: the two transcriptions disagree "
             f"({first.structure.n_rows}x{first.structure.n_cols}, grounded "
             f"{first.grounded_share:.2f} vs {second.structure.n_rows}x"
             f"{second.structure.n_cols}, grounded {second.grounded_share:.2f}); "
             f"kept the {which}", stage=NAME, page=p.page)
    if kept is second and second_s.caption_id is None:
        kept.structure.caption_id = first.structure.caption_id
    return kept, ["inconsistent"]
