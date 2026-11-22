"""Integration test for stage `references` against the live LLM (localhost:9931).

Run: `.venv/bin/python -m pytest -q -m integration tests/test_references_integration.py`.
The layout comes from the rule stages (no VLM page-layout calls), so only the reference
calls reach the server: about 1 split call and 1 field call per 10 entries. Answers are
cached in the project cache (`cache/llm`), so a rerun is served from cache.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.llm import LLMCache, LLMClient
from paperparse.pipeline import STAGES, _new_document
from paperparse.stages import references as rs
from paperparse.verify import verify

pytestmark = [pytest.mark.integration, pytest.mark.needs_paper]

REPO = Path(__file__).resolve().parents[1]
ATTENTION = REPO / "papers" / "attention.pdf"


def prepare(pdf: Path) -> ParseContext:
    """Rule stages up to (excluding) `references`, without any LLM."""
    ctx = ParseContext(pdf_path=pdf, config=Config(use_llm=False), llm=None)
    for name, mod in STAGES:
        if name == "references":
            break
        mod.run(ctx)
        if name == "extract":
            ctx.lexicon = textnorm.build_lexicon(
                ln.text for p in ctx.atoms.pages for ln in p.lines)
            ctx.doc = _new_document(ctx)
    return ctx


def run_refs(pdf: Path) -> tuple[ParseContext, LLMClient]:
    config = Config()
    client = LLMClient(config.llm.base_url, config.llm.model_tag,
                       LLMCache(str(REPO / config.llm.cache_dir), "rw"))
    if not client.ping():
        pytest.skip("LLM server not reachable")
    ctx = prepare(pdf)
    ctx.config, ctx.llm = config, client
    rs.run(ctx)
    return ctx, client


def test_attention_references_live():
    ctx, client = run_refs(ATTENTION)
    refs = ctx.doc.references
    lines = rs.reference_lines(ctx)
    rule_count = len(sorted(rs.rule_starts(ctx, lines) | {0}))
    assert len(refs) == rule_count
    assert ctx.stage_methods["references"] == "llm"
    assert "strategy llm" in next(d.message for d in ctx.doc.diagnostics
                                  if d.code == "reference_split_strategy")
    n = len(refs)
    assert sum(1 for r in refs if r.fields.title) >= 0.9 * n
    assert sum(1 for r in refs if r.fields.authors) >= 0.9 * n
    for r in refs:
        for fld, spans in r.field_spans.items():
            vals = r.fields.authors if fld == "authors" else [getattr(r.fields, fld)]
            assert [r.raw[s:e] for s, e in spans] == vals
    bad = [d for d in verify(ctx.doc, ctx.atoms, ctx.lexicon)
           if d.code in ("span_mismatch", "derived_text_mismatch")]
    assert bad == []

    # rerun: fully cached
    ctx2, client2 = run_refs(ATTENTION)
    for stage in ("references_split", "references"):
        st = client2.stats[stage]
        assert st["calls"] == st["cached"] and st["calls"] > 0
    assert [r.model_dump() for r in ctx2.doc.references] == [r.model_dump() for r in refs]
