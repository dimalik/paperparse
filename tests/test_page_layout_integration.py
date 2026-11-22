"""Integration tests for stage `page_layout` against the live VLM (localhost:9931).

Run: `.venv/bin/python -m pytest -q -m integration tests/test_page_layout_integration.py`.
Answers are cached in the project cache (`cache/llm`), so a rerun is served from cache.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fixtures.synth import H_REFS, RESULTS_P2
from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.llm import LLMCache, LLMClient
from paperparse.model import FLOW_ROLES
from paperparse.pipeline import _new_document
from paperparse.stages import extract, page_layout, rule_roles, segment

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[1]


def run_stage(pdf: Path, pages: set[int] | None = None,
              **cfg) -> tuple[ParseContext, LLMClient]:
    config = Config(**cfg)
    client = LLMClient(config.llm.base_url, config.llm.model_tag,
                       LLMCache(str(REPO / config.llm.cache_dir), "rw"))
    if not client.ping():
        pytest.skip("LLM server not reachable")
    ctx = ParseContext(pdf_path=Path(pdf), config=config, llm=client)
    extract.run(ctx)
    ctx.lexicon = textnorm.build_lexicon(ln.text for p in ctx.atoms.pages for ln in p.lines)
    ctx.doc = _new_document(ctx)
    segment.run(ctx)
    rule_roles.run(ctx)
    if pages is not None:  # only the chosen pages are sent to the VLM
        for pg in ctx.doc.pages:
            if pg.index not in pages:
                pg.text_layer = "suspect"
    page_layout.run(ctx)
    return ctx, client


def blocks_with(ctx: ParseContext, text: str, page: int | None = None):
    sq = textnorm.squash(text)
    return [b for b in ctx.doc.blocks
            if (page is None or b.page == page) and sq in textnorm.squash(b.text)]


def check_invariants(ctx: ParseContext) -> None:
    for pg in ctx.doc.pages:
        order = ctx.page_order.get(pg.index, [])
        flow = {b.id for b in ctx.doc.blocks if b.page == pg.index and b.role in FLOW_ROLES}
        assert len(order) == len(set(order)) and set(order) == flow


def test_synth_two_col(synth_two_col):
    pdf, spec = synth_two_col
    ctx, client = run_stage(pdf)
    st = client.stats["page_layout"]
    assert st["calls"] == 2, st                       # first attempt valid on both pages
    assert not [d for d in ctx.doc.diagnostics
                if d.code in ("page_layout_fallback", "layout_ids_repaired")]
    assert all(p.layout_source == "vlm" for p in ctx.doc.pages)
    check_invariants(ctx)

    for a, b in spec.cross_column_pairs:
        (ba,), (bb,) = blocks_with(ctx, a), blocks_with(ctx, b)
        order = ctx.page_order[ba.page]
        assert ba.id == bb.id or order.index(ba.id) < order.index(bb.id)
    (r2,) = blocks_with(ctx, RESULTS_P2, 1)
    (refs,) = [b for b in ctx.doc.blocks if b.page == 1 and b.text == H_REFS]
    assert ctx.page_order[1].index(r2.id) < ctx.page_order[1].index(refs.id)

    cells = {c for row in spec.table_grid for c in row}
    table_blocks = [b for b in ctx.doc.blocks if b.page == 1 and b.text.split()
                    and all(tok in cells for tok in b.text.split())]
    assert table_blocks
    assert all(b.role == "table_body" for b in table_blocks), \
        [(b.text, b.role) for b in table_blocks]
    for fn in spec.footnotes:
        found = blocks_with(ctx, fn["text"], fn["page"])
        assert found and all(b.role == "footnote" for b in found)


def _page_with(pdf: Path, needle: str) -> int:
    import pymupdf
    with pymupdf.open(pdf) as d:
        return next(i for i, p in enumerate(d) if needle in p.get_text())


@pytest.mark.needs_paper
def test_attention_three_pages(attention_pdf):
    fig_p = _page_with(attention_pdf, "Figure 1:")
    tab_p = _page_with(attention_pdf, "Table 2:")
    pages = {0, fig_p, tab_p}
    ctx, client = run_stage(attention_pdf, pages)
    assert client.stats["page_layout"]["calls"] == 3
    assert all(ctx.doc.pages[p].layout_source == "vlm" for p in pages)
    check_invariants(ctx)

    title = [b for b in ctx.doc.blocks if b.page == 0 and b.role == "title"]
    largest = max((b for b in ctx.doc.blocks if b.page == 0 and b.role != "watermark"),
                  key=lambda b: b.font.size)
    assert [b.id for b in title] == [largest.id]
    notes = [b for b in ctx.doc.blocks
             if b.page == 0 and b.text[:1] in ("∗", "†", "‡")]
    assert len(notes) >= 3 and all(b.role == "footnote" for b in notes)

    def caption_starts(r, prefix):
        return any(ctx.doc.block(c).text.startswith(prefix) for c in r.caption_ids)

    assert any(r.kind == "figure" and caption_starts(r, "Figure 1")
               for r in ctx.regions[fig_p])
    tabs = [r for r in ctx.regions[tab_p] if r.kind == "table" and caption_starts(r, "Table 2")]
    assert tabs and tabs[0].content_ids and tabs[0].label == "Table 2"

    # rerun: 100% cached
    ctx2, client2 = run_stage(attention_pdf, pages)
    st = client2.stats["page_layout"]
    assert st["calls"] == st["cached"] == 3
    assert [(b.id, b.role) for b in ctx2.doc.blocks] == [(b.id, b.role) for b in ctx.doc.blocks]


def test_synth_two_col_split_output(synth_two_col):
    pdf, spec = synth_two_col
    ctx, client = run_stage(pdf, page_layout={"output": "split"})
    assert client.stats["page_layout"]["calls"] == 2
    assert all(p.layout_source == "vlm" for p in ctx.doc.pages)
    check_invariants(ctx)
    for fn in spec.footnotes:
        assert all(b.role == "footnote" for b in blocks_with(ctx, fn["text"], fn["page"]))
