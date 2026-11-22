"""Integration test for stage `tables` against the live VLM (localhost:9931).

Run: `.venv/bin/python -m pytest -q -s -m integration tests/test_tables_integration.py`.
Answers are cached in the project cache (`cache/llm`), so a rerun is served from cache.

The live check is limited to two pages of attention.pdf (the server slot is shared):
page 7 (Table 2: multi-column header, many numbers) and page 8 (Table 3: multirow
cells and many empty positions). Every other page gets the rule layout and no table call.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse import verify as verify_mod
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.llm import LLMCache, LLMClient
from paperparse.pipeline import _new_document
from paperparse.stages import extract, page_layout, rule_roles, segment
from paperparse.stages import tables as tb

pytestmark = [pytest.mark.integration, pytest.mark.needs_paper]

REPO = Path(__file__).resolve().parents[1]
PDF = REPO / "papers" / "attention.pdf"
PAGES = {7: "Table 2", 8: "Table 3"}


def run_tables(monkeypatch) -> tuple[ParseContext, LLMClient]:
    config = Config()
    client = LLMClient(config.llm.base_url, config.llm.model_tag,
                       LLMCache(str(REPO / config.llm.cache_dir), "rw"))
    if not client.ping():
        pytest.skip("LLM server not reachable")
    ctx = ParseContext(pdf_path=PDF, config=config, llm=client)
    extract.run(ctx)
    ctx.lexicon = textnorm.build_lexicon(ln.text for p in ctx.atoms.pages for ln in p.lines)
    ctx.doc = _new_document(ctx)
    segment.run(ctx)
    rule_roles.run(ctx)
    for pg in ctx.doc.pages:  # only the chosen pages are sent to the VLM
        if pg.index not in PAGES:
            pg.text_layer = "suspect"
    page_layout.run(ctx)
    real = tb._table_pages
    monkeypatch.setattr(tb, "_table_pages", lambda c: [p for p in real(c) if p in PAGES])
    tb.run(ctx)
    return ctx, client


def test_attention_tables(monkeypatch):
    ctx, client = run_tables(monkeypatch)
    doc = ctx.doc
    by_label = {t.label: t for t in doc.tables}
    report = []
    for t in doc.tables:
        bad = [c.text for c in t.cells if not c.grounded]
        report.append(f"{t.id} {t.label} p{t.page} {t.n_rows}x{t.n_cols} hdr={t.header_rows} "
                      f"cells={len(t.cells)} grounded={1 - len(bad) / max(1, len(t.cells)):.3f} "
                      f"flags={t.flags} ungrounded={bad}")
    for stage in ("tables", "tables_verify", "page_layout"):
        report.append(f"{stage}: {client.stats.get(stage)}")
    print("\n" + "\n".join(report))

    for page, label in PAGES.items():
        assert label in by_label, report
        assert by_label[label].page == page

    t2 = by_label["Table 2"]
    # printed grid: Model | BLEU EN-DE, EN-FR | Training Cost EN-DE, EN-FR
    assert t2.n_cols == 5
    assert any(c.grounded and c.text == "28.4" for c in t2.cells)
    assert any(c.grounded and "Transformer (big)" in c.text for c in t2.cells)
    assert any(c.is_header and "BLEU" in c.text and c.cs >= 2 for c in t2.cells)

    cells = [c for t in doc.tables for c in t.cells]
    share = sum(c.grounded for c in cells) / len(cells)
    assert share >= 0.9, report

    errors = [d for d in verify_mod.verify(doc, ctx.atoms, ctx.lexicon)
              if d.severity == "error" and "table" in d.message]
    assert errors == []

    # a rerun is fully cached
    ctx2, client2 = run_tables(monkeypatch)
    for stage in ("tables", "tables_verify"):
        st = client2.stats[stage]
        assert st["calls"] == st["cached"], st
    assert [t.model_dump() for t in ctx2.doc.tables] == [t.model_dump() for t in doc.tables]
