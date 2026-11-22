"""Integration test for the second pass against the live VLM (localhost:9931).

Run: `.venv/bin/python -m pytest -q -m integration tests/test_second_pass_integration.py`.
Answers are cached in the project cache (`cache/llm`), so a rerun is served from cache.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.layout import second_pass as sp
from paperparse.llm import LLMCache, LLMClient
from paperparse.model import FLOW_ROLES
from paperparse.pipeline import _new_document
from paperparse.stages import extract, rule_roles, segment
from paperparse.stages.page_layout import Signals
from test_second_pass import WRONG, B, first_of

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[1]


def rule_ctx(pdf: Path, **cfg) -> tuple[ParseContext, LLMClient]:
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
    return ctx, client


def test_order_check_fixes_right_column_first(synth_two_col):
    pdf, spec = synth_two_col
    ctx, client = rule_ctx(pdf, second_pass={"role_check": False})
    first = first_of(ctx, 0, order=WRONG)
    signals = Signals(repaired_ids=[], order_differs_from_rules=True, multi_column=True,
                      disagreements=[])
    out = sp.refine_page(ctx, 0, first, signals)
    assert client.stats["second_pass"]["calls"] == 1
    (d,) = [d for d in ctx.doc.diagnostics if d.code == "order_second_pass"]
    assert d.message in ("B", "other"), d.message
    flow = [i for i in out.order if out.roles[i] in FLOW_ROLES]
    assert sorted(flow) == sorted(i for i in first.order if first.roles[i] in FLOW_ROLES)
    for a, b in spec.cross_column_pairs:
        ia = [i for i in flow if textnorm.squash(a) in textnorm.squash(ctx.doc.block(i).text)]
        ib = [i for i in flow if textnorm.squash(b) in textnorm.squash(ctx.doc.block(i).text)]
        assert len(ia) == 1 and len(ib) == 1
        assert ia[0] == ib[0] or flow.index(ia[0]) < flow.index(ib[0])
    assert flow.index(B(0, "b009")) < flow.index(B(0, "b011"))
