"""Integration test for the metadata author call against the live VLM (localhost:9931).

Run: `.venv/bin/python -m pytest -q -m integration tests/test_metadata_integration.py`.
Only the metadata stage talks to the server (the earlier stages run without an LLM).
Answers are cached in the project cache (`cache/llm`), so a rerun is served from cache.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse.llm import LLMCache, LLMClient
from paperparse.stages import metadata as md_stage
from paperparse.stages.metadata import extract_emails
from paperparse.textnorm import squash
from test_metadata import no_i9, pre_ctx

pytestmark = [pytest.mark.integration, pytest.mark.needs_paper]

REPO = Path(__file__).resolve().parents[1]


def run_live(pdf: Path):
    ctx = pre_ctx(pdf)
    cfg = ctx.config
    client = LLMClient(cfg.llm.base_url, cfg.llm.model_tag,
                       LLMCache(str(REPO / cfg.llm.cache_dir), "rw"))
    if not client.ping():
        pytest.skip("LLM server not reachable")
    ctx.llm = client
    md_stage.run(ctx)
    return ctx, client


def test_attention_authors(attention_pdf):
    ctx, client = run_live(attention_pdf)
    md = ctx.doc.metadata
    st = client.stats["metadata"]
    print(f"\nmetadata call: cached={st['cached']} secs={st['secs']:.1f} "
          f"prompt={st['prompt_tokens']} completion={st['completion_tokens']}")
    for a in md.authors:
        print(f"  {a.name!r:24} marks={a.marks} email={a.email} affs={a.affiliations}")
    assert ctx.stage_methods["metadata"] == "llm"
    assert md.title == "Attention Is All You Need"
    assert len(md.authors) == 8
    for a in md.authors:
        bid, s, e = a.spans["name"]
        assert ctx.doc.block(bid).text[s:e] == a.name
    assert any(squash(a.name) == squash("Łukasz Kaiser") for a in md.authors)
    page0 = [b for b in ctx.doc.blocks if b.page == 0]
    regex = {h.email for b in page0 for h in extract_emails(b.text)}
    assert len(regex) == 8
    assert {"lukaszkaiser@google.com", "nikip@google.com"} <= regex
    assert {a.email for a in md.authors} == regex
    no_i9(ctx)

    # rerun: served from the cache
    _, again = run_live(attention_pdf)
    assert again.stats["metadata"]["cached"] == 1
