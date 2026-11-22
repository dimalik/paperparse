"""Parse context shared by all stages, and block/text-offset helpers (DESIGN §15.2).

`make_block` is the only place `Block` objects are constructed. The offset helpers
(`block_char_boxes`, `offsets_for_rect`, `span_runs`) map between `block.text`
offsets and the text-layer atoms by re-running `textnorm.join_lines` and following
its `char_map`, so they stay aligned through ligature expansion, whitespace
collapse and hyphen removal.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from paperparse import textnorm
from paperparse.config import Config
from paperparse.geometry import coverage, union
from paperparse.layout.regions import Region
from paperparse.model import BBox, Block, Diagnostic, Document, FontSummary, Provenance
from paperparse.pdf.atoms import DocAtoms, Line, Span, Word

if TYPE_CHECKING:
    from paperparse.llm import FakeLLM, LLMClient

__all__ = [
    "ParseContext",
    "make_block",
    "block_char_boxes",
    "block_char_sources",
    "offsets_for_rect",
    "span_runs",
]

Severity = Literal["info", "warn", "error"]


@dataclass
class ParseContext:
    pdf_path: Path
    config: Config
    llm: LLMClient | FakeLLM | None
    atoms: DocAtoms | None = None
    doc: Document | None = None  # created by the pipeline right after `extract`
    lexicon: set[str] = field(default_factory=set)
    rule_order: dict[int, list[str]] = field(default_factory=dict)  # page -> block ids
    regions: dict[int, list[Region]] = field(default_factory=dict)
    page_order: dict[int, list[str]] = field(default_factory=dict)  # page -> flow ids
    cont: dict[str, bool] = field(default_factory=dict)
    prompt_versions: dict[str, str] = field(default_factory=dict)
    stage_methods: dict[str, str] = field(default_factory=dict)
    # per-parse caches of stage helpers (e.g. the rule layer's body size), keyed by
    # "<module>.<name>"; never serialized
    scratch: dict[str, Any] = field(default_factory=dict)
    # Diagnostics emitted while `doc` is None; flushed when `doc` is assigned.
    _pending: list[Diagnostic] = field(default_factory=list, init=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name == "doc" and value is not None:
            pending = self.__dict__.get("_pending")
            if pending:
                value.diagnostics.extend(pending)
                pending.clear()

    def diag(self, severity: Severity, code: str, message: str, *, stage: str,
             page: int | None = None, block_id: str | None = None) -> None:
        d = Diagnostic(severity=severity, code=code, stage=stage, message=message,
                       page=page, block_id=block_id)
        if self.doc is None:
            self._pending.append(d)
        else:
            self.doc.diagnostics.append(d)

    def line(self, line_id: str) -> Line:
        assert self.atoms is not None, "atoms not extracted yet"
        return self.atoms.line(line_id)

    def words_in(self, page: int, bbox: BBox) -> list[Word]:
        assert self.atoms is not None, "atoms not extracted yet"
        return self.atoms.pages[page].words_in(bbox)


# ---------------------------------------------------------------- block construction

def _font_summary(lines: list[Line]) -> FontSummary:
    counts: Counter[tuple[str, float, bool, bool]] = Counter()
    total: Counter[tuple[str, float, bool, bool]] = Counter()
    for ln in lines:
        for sp in ln.spans:
            key = (sp.font, round(sp.size, 1), sp.bold, sp.italic)
            counts[key] += sum(1 for c in sp.text if not c.isspace())
            total[key] += len(sp.text)
    best = counts if any(counts.values()) else total
    if not best:
        return FontSummary(name="", size=0.0, bold=False, italic=False)
    name, size, bold, italic = best.most_common(1)[0][0]  # ties: first seen
    return FontSummary(name=name, size=size, bold=bold, italic=italic)


def make_block(ctx: ParseContext, page: int, idx: int, lines: list[Line]) -> Block:
    """Build a Block from text-layer lines (the only Block constructor)."""
    if not lines:
        raise ValueError("make_block needs at least one line")
    raw = [ln.text for ln in lines]
    jr = textnorm.join_lines(raw, ctx.lexicon)
    return Block(
        id=f"p{page:03d}-b{idx:03d}",
        page=page,
        bbox=union(*(ln.bbox for ln in lines)),
        role="unknown",
        text=jr.text,
        raw_lines=raw,
        line_ids=[ln.id for ln in lines],
        line_starts=jr.line_starts,
        dehyph=jr.dehyph,
        font=_font_summary(lines),
        provenance=Provenance(source="text_layer"),
    )


# ---------------------------------------------------------------- offset helpers

def _line_codepoints(line: Line) -> list[tuple[BBox, Span]]:
    """(char bbox, source span) for every code point of `line.text`."""
    out: list[tuple[BBox, Span]] = []
    for sp in line.spans:
        for ch in sp.chars:
            out.extend((ch.bbox, sp) for _ in ch.c)
    return out


def _sources(ctx: ParseContext, block: Block) -> list[tuple[int, BBox, Span] | None]:
    """Per char of `block.text`: (line index, char bbox, span), None for joining spaces."""
    lines = [ctx.line(lid) for lid in block.line_ids]
    jr = textnorm.join_lines([ln.text for ln in lines], ctx.lexicon)
    if jr.text != block.text:
        raise ValueError(f"block {block.id}: text does not rebuild from its lines")
    per_line = [_line_codepoints(ln) for ln in lines]
    out: list[tuple[int, BBox, Span] | None] = []
    for m in jr.char_map:
        if m is None:
            out.append(None)
            continue
        li, off = m
        cps = per_line[li]
        if off < len(cps):
            bbox, sp = cps[off]
            out.append((li, bbox, sp))
        else:  # Line.text and its chars disagree; should not happen
            out.append(None)
    return out


def block_char_sources(ctx: ParseContext,
                       block: Block) -> list[tuple[int, BBox, Span] | None]:
    """Per char of `block.text`: (index into `block.line_ids`, char bbox, source span);
    None for inserted joining spaces. ValueError when the text does not rebuild."""
    return _sources(ctx, block)


def block_char_boxes(ctx: ParseContext, block: Block) -> list[BBox | None]:
    """One bbox per char of `block.text`; None for inserted joining spaces."""
    return [None if s is None else s[1] for s in _sources(ctx, block)]


def offsets_for_rect(ctx: ParseContext, block: Block, rect: BBox,
                     min_cover: float = 0.5) -> tuple[int, int] | None:
    """(start, end) spanning the chars with >= `min_cover` of their area in `rect`."""
    first: int | None = None
    last = -1
    for i, b in enumerate(block_char_boxes(ctx, block)):
        if b is not None and coverage(b, rect) >= min_cover:
            if first is None:
                first = i
            last = i
    return None if first is None else (first, last + 1)


def span_runs(ctx: ParseContext, block: Block,
              pred: Callable[[Span], bool]) -> list[tuple[int, int]]:
    """Ranges of `block.text` whose source spans satisfy `pred`.

    A run is a maximal stretch of chars from spans satisfying `pred` on one line;
    runs never cross a line boundary, are whitespace-trimmed, and empty runs are
    dropped.
    """
    text = block.text
    runs: list[tuple[int, int]] = []
    start: int | None = None
    cur_line = -1
    memo: dict[int, bool] = {}

    def close(end: int) -> None:
        nonlocal start
        if start is not None:
            s, e = start, end
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if s < e:
                runs.append((s, e))
        start = None

    for i, src in enumerate(_sources(ctx, block)):
        if src is None:
            close(i)
            continue
        li, _, sp = src
        key = id(sp)
        ok = memo.get(key)
        if ok is None:
            ok = memo[key] = bool(pred(sp))
        if not ok or li != cur_line:
            close(i)
        cur_line = li
        if ok and start is None:
            start = i
    close(len(text))
    return runs
