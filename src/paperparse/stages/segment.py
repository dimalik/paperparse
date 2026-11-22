"""Stage `segment`: zones/columns, blocks and rule reading order (DESIGN §6.1–§6.3).

For every page: spanning hints (images and non-rule drawing clusters wider than
`layout.hint_min_frac` of the text width), `detect_zones`, `segment_page`, then one Block
per group with `make_block` (idx = position in rule order).  All thresholds come from
`ctx.config.layout`.  Fills `doc.pages[p].zones`,
`ctx.rule_order[p]` and `doc.blocks`.  Pages without a text layer get no blocks.

Column check (`layout.column_check: vlm`, PKG-87): before zoning, `column_candidates`
proposes regions that a size-agnostic gutter search finds multi-column inside pieces the
rule zoning leaves single-column.  One request per page with candidates (stage
`column_check`, the page image at `layout_dpi`, one row per region) asks the model
whether each region is `columns` or `across`; only regions answered `columns` are
re-zoned (`detect_zones(..., accepted=...)`).  A failed or malformed answer, an
unavailable LLM or no LLM leaves the rule zones of the page unchanged.
"""

from __future__ import annotations

from typing import Any

from paperparse.config import LayoutConfig
from paperparse.context import ParseContext, make_block
from paperparse.geometry import area, to_norm1000
from paperparse.layout.columns import (
    ColumnCandidate,
    body_font_size,
    classify_lines,
    column_candidates,
    detect_zones,
    text_extent,
)
from paperparse.layout.segments import segment_groups
from paperparse.llm import CacheMiss, LLMError, LLMUnavailable, concurrency
from paperparse.llm.concurrency import ChatRequest
from paperparse.llm.prompts import column_check as check_prompt
from paperparse.model import BBox, Block
from paperparse.pdf.atoms import Line, PageAtoms
from paperparse.pdf.render import render_page

NAME = "segment"
CHECK_STAGE = "column_check"


def spanning_hints(page: PageAtoms, body_size: float,
                   cfg: LayoutConfig | None = None) -> list[BBox]:
    """Images / non-rule drawing clusters wider than `hint_min_frac` of the text width."""
    c = cfg if cfg is not None else LayoutConfig()
    ext = text_extent(classify_lines(page, body_size, c).core, body_size, c)
    if ext is None:
        return []
    width = ext[1] - ext[0]
    if width <= 0:
        return []
    page_area = page.width * page.height
    boxes: list[BBox] = [im.bbox for im in page.images]
    boxes += [d.bbox for d in page.drawings if not d.is_rule_only]
    out = []
    for b in boxes:
        if page_area > 0 and area(b) >= c.background_frac * page_area:
            continue  # page background
        if b[2] - b[0] > c.hint_min_frac * width:
            out.append(b)
    return out


# ---------------------------------------------------------------- column check (PKG-87)

def _page_png(ctx: ParseContext, page: int, dpi: int) -> bytes:
    return concurrency.render_memo(ctx, ("page", page, dpi),
                                   lambda: render_page(ctx.pdf_path, page, dpi))[0]


def _heads(lines: list[Line], gutters: tuple[tuple[float, float], ...]) -> list[str]:
    """Text of the first (topmost) line of each column of a region, left to right; lines
    crossing a gutter are not used."""
    first: list[Line | None] = [None] * (len(gutters) + 1)
    for ln in lines:
        b = ln.bbox
        if any(b[0] < g[0] and b[2] > g[1] for g in gutters):
            continue
        xc = (b[0] + b[2]) / 2
        k = sum(1 for g in gutters if xc > (g[0] + g[1]) / 2)
        cur = first[k]
        if cur is None or (b[1], b[0]) < (cur.bbox[1], cur.bbox[0]):
            first[k] = ln
    return [ln.text if ln is not None else "" for ln in first]


def column_check_request(ctx: ParseContext, pa: PageAtoms,
                         cands: list[ColumnCandidate]) -> ChatRequest:
    """The column-check request of one page: page image at `layout_dpi`, one row per
    candidate region (ids R1… in candidate order)."""
    assert ctx.doc is not None
    pg = ctx.doc.pages[pa.index]
    by_id = {ln.id: ln for ln in pa.lines}
    rows = []
    for k, cd in enumerate(cands):
        box = to_norm1000(cd.bbox, pg.width, pg.height)
        splits = [to_norm1000(((g[0] + g[1]) / 2, 0.0, (g[0] + g[1]) / 2, 0.0),
                              pg.width, pg.height)[0] for g in cd.gutters]
        heads = _heads([by_id[i] for i in cd.line_ids if i in by_id], cd.gutters)
        rows.append(check_prompt.format_row(check_prompt.region_id(k), box, splits, heads))
    dpi = ctx.config.layout_dpi
    msgs = check_prompt.build_messages(_page_png(ctx, pa.index, dpi), pa.index,
                                       len(ctx.doc.pages), rows)
    ids = [check_prompt.region_id(k) for k in range(len(cands))]
    return ChatRequest(msgs, stage=CHECK_STAGE, prompt_version=check_prompt.VERSION,
                       think=False, temperature=0.0,
                       max_tokens=check_prompt.max_tokens(len(cands)),
                       json_schema=check_prompt.schema(ids))


def parse_answer(parsed: Any, ids: list[str]) -> dict[str, str] | None:
    """{region id: layout} when every id of the page occurs exactly once with a known
    layout; None otherwise."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("regions"), list):
        return None
    out: dict[str, str] = {}
    for r in parsed["regions"]:
        if not isinstance(r, dict):
            return None
        rid, lay = r.get("id"), r.get("layout")
        if rid not in ids or rid in out or lay not in check_prompt.LAYOUTS:
            return None
        out[rid] = lay
    return out if len(out) == len(ids) else None


def _ask(ctx: ParseContext, req: ChatRequest, ids: list[str]) -> tuple[dict[str, str] | None, str]:
    """(answer, failure reason); `LLMUnavailable` propagates."""
    assert ctx.llm is not None
    try:
        res = ctx.llm.chat(req.messages, **req.kwargs())
    except LLMUnavailable:
        raise
    except (LLMError, CacheMiss) as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:160]}"
    if res.finish == "length":
        return None, "answer truncated (finish=length)"
    ans = parse_answer(res.parsed, ids)
    return (ans, "") if ans is not None else (None, "malformed answer")


def column_check(ctx: ParseContext, pages: list[tuple[PageAtoms, list[ColumnCandidate]]]
                 ) -> dict[int, list[ColumnCandidate]]:
    """Ask the model about every page with candidates; {page: candidates answered
    `columns`}. Pages whose request cannot be built (e.g. the page image fails to render),
    pages with a failed answer and pages after `LLMUnavailable` are left out (rule zones)."""
    accepted: dict[int, list[ColumnCandidate]] = {}
    if ctx.llm is None or not pages:
        return accepted
    ctx.prompt_versions[CHECK_STAGE] = check_prompt.VERSION
    built: list[tuple[PageAtoms, list[ColumnCandidate], ChatRequest]] = []
    for pa, cands in pages:
        try:
            built.append((pa, cands, column_check_request(ctx, pa, cands)))
        except Exception as exc:  # noqa: BLE001 - a page that cannot be asked keeps its zones
            ctx.diag("warn", "column_check_failed",
                     f"page {pa.index}: request not built ({type(exc).__name__}: "
                     f"{str(exc)[:120]}); rule zones kept", stage=NAME, page=pa.index)
    try:
        concurrency.prefetch(ctx.llm, (req for _, _, req in built))
    except LLMUnavailable as exc:
        ctx.diag("warn", "column_check_failed",
                 f"LLM unavailable ({str(exc)[:120]}); rule zones kept on {len(built)} pages",
                 stage=NAME)
        return accepted
    for n, (pa, cands, req) in enumerate(built):
        ids = [check_prompt.region_id(k) for k in range(len(cands))]
        try:
            ans, why = _ask(ctx, req, ids)
        except LLMUnavailable as exc:
            ctx.diag("warn", "column_check_failed",
                     f"page {pa.index}: LLM unavailable ({str(exc)[:120]}); rule zones kept "
                     f"on this page and the {len(built) - n - 1} remaining pages",
                     stage=NAME, page=pa.index)
            break
        if ans is None:
            ctx.diag("warn", "column_check_failed",
                     f"page {pa.index}: {why}; rule zones kept", stage=NAME, page=pa.index)
            continue
        ctx.diag("info", "column_check",
                 f"page {pa.index}: {len(ids)} regions; "
                 + ", ".join(f"{i} {ans[i]}" for i in ids), stage=NAME, page=pa.index)
        acc = [cd for i, cd in zip(ids, cands) if ans[i] == "columns"]
        if acc:
            accepted[pa.index] = acc
    return accepted


# ---------------------------------------------------------------- run

def run(ctx: ParseContext) -> None:
    assert ctx.atoms is not None and ctx.doc is not None
    cfg = ctx.config.layout
    body = body_font_size(ctx.atoms, cfg)
    blocks: list[Block] = []
    accepted: dict[int, list[ColumnCandidate]] = {}
    if cfg.column_check == "vlm" and ctx.llm is not None:
        asked = []
        for pa in ctx.atoms.pages:
            if pa.text_layer == "none" or not pa.lines:
                continue
            cands = column_candidates(pa, body, spanning_hints(pa, body, cfg), cfg)
            if cands:
                asked.append((pa, cands))
        accepted = column_check(ctx, asked)
    for pa in ctx.atoms.pages:
        page = ctx.doc.pages[pa.index]
        ids: list[str] = []
        if pa.text_layer == "none" or not pa.lines:
            page.zones = []
            ctx.rule_order[pa.index] = ids
            continue
        zones = detect_zones(pa, body, spanning_hints(pa, body, cfg), cfg,
                             accepted=accepted.get(pa.index, ()))
        page.zones = zones
        for idx, g in enumerate(segment_groups(pa, zones, body, cfg)):
            b = make_block(ctx, pa.index, idx, g.lines)
            b.column = g.column
            blocks.append(b)
            ids.append(b.id)
        ctx.rule_order[pa.index] = ids
    # built page by page, idx ascending: already sorted by (page, idx)
    ctx.doc.blocks = blocks
    ctx.stage_methods[NAME] = "rules"
