"""Integration test for stage `equations` against the live VLM (localhost:9931).

Run: `.venv/bin/python -m pytest -q -m integration tests/test_equations_integration.py`.
Answers are cached in the project cache (`cache/llm`), so a rerun is served from cache.

To keep live LLM use small, only two dev pages of attention.pdf (0-based 3 and 4, which hold
display equations (1) and (2) and the unnumbered multi-head formulas) go through the VLM
page-layout pass; the other pages use the rule layout. `tables` is not run (no tables on
these pages; it has its own LLM calls).
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.llm import LLMCache, LLMClient
from paperparse.pipeline import _new_document
from paperparse.stages import equations, extract, figures, page_layout, rule_roles, segment

pytestmark = [pytest.mark.integration, pytest.mark.needs_paper]

REPO = Path(__file__).resolve().parents[1]
PAGES = {3, 4}


def run_to_equations(pdf: Path) -> tuple[ParseContext, LLMClient]:
    config = Config()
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
    for pg in ctx.doc.pages:
        if pg.index not in PAGES:
            pg.text_layer = "suspect"  # only the chosen pages are sent to the VLM
    page_layout.run(ctx)
    figures.run(ctx)
    return ctx, client


def test_attention_equations(attention_pdf):
    ctx, client = run_to_equations(attention_pdf)
    t0 = time.perf_counter()
    equations.run(ctx)
    secs = time.perf_counter() - t0
    eqs = [e for e in ctx.doc.equations if e.page in PAGES]
    st = dict(client.stats.get("equations", {}))
    print(f"\n{len(eqs)} equations, {secs:.1f} s, stats {st}")
    for e in eqs:
        print(f"  {e.id} p{e.page} n={e.number} score={e.validation_score} "
              f"ok={e.validated} glyphs={e.glyphs[:60]!r} latex={(e.latex or '')[:80]!r}")
    assert ctx.stage_methods["equations"] == "vlm"
    (eq1,) = [e for e in eqs if e.number == "1"]
    assert eq1.latex is not None and r"\sqrt" in eq1.latex
    assert "softmax" in eq1.latex.casefold()
    assert eq1.validated and eq1.latex_source == "vlm"
    numbered = [e for e in eqs if e.number is not None]
    assert numbered and sum(e.validated for e in numbered) >= 0.8 * len(numbered)

    # rerun: every call is served from the cache
    before = dict(client.stats.get("equations", {}))
    equations.run(ctx)
    after = client.stats["equations"]
    assert after["calls"] - before["calls"] == after["cached"] - before.get("cached", 0)
    assert [e.latex for e in ctx.doc.equations if e.page in PAGES] == [e.latex for e in eqs]
