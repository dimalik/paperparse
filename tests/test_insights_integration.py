"""Integration test for the insights stage against the live LLM (localhost:9931).

Run: `.venv/bin/python -m pytest -q -m integration tests/test_insights_integration.py`.

The pipeline runs as far as it has landed. To keep the shared server free, the upstream
stages are served read-only from the project cache (`cache/llm`; a miss makes the stage
fall back), and only the insights call may reach the server (read-write cache, so a rerun
is served from cache).
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from paperparse.config import Config
from paperparse.llm import LLMCache, LLMClient
from paperparse.pipeline import parse

pytestmark = [pytest.mark.integration, pytest.mark.needs_paper]

REPO = Path(__file__).resolve().parents[1]


class Router:
    """Sends `stage="insights"` to a read-write client and everything else to a ro one."""

    def __init__(self, config: Config) -> None:
        c = config.llm
        cache_dir = str(REPO / c.cache_dir)
        self.model_tag = c.model_tag
        self.live = LLMClient(c.base_url, c.model_tag, LLMCache(cache_dir, "rw"))
        self.ro = LLMClient(c.base_url, c.model_tag, LLMCache(cache_dir, "ro"))

    def chat(self, messages, *, stage: str, **kw):
        return (self.live if stage == "insights" else self.ro).chat(messages, stage=stage, **kw)

    @property
    def stats(self) -> dict:
        return {**self.ro.stats, **self.live.stats}

    def ping(self) -> bool:
        return self.live.ping()


def _parse(pdf: Path, config: Config):
    router = Router(config)
    t0 = time.monotonic()
    doc = parse(pdf, config, llm=router)
    return doc, router.live.stats.get("insights", {}), time.monotonic() - t0


def test_attention_insights(attention_pdf):
    config = Config()
    if not Router(config).ping():
        pytest.skip("LLM server not reachable")
    doc, st, secs = _parse(attention_pdf, config)
    print(f"\ninsights stats: {st}; parse wall {secs:.1f}s")

    if doc.insights is None:
        codes = [(d.code, d.message) for d in doc.diagnostics if d.stage == "insights"]
        pytest.fail(f"no insights: {codes}")
    ins = doc.insights
    claims = ([c for c in (ins.tldr, ins.problem) if c is not None] + ins.contributions
              + ins.methods + ins.results + ins.limitations)
    supported = sum(c.supported for c in claims) / len(claims)
    print(f"tldr={ins.tldr is not None} problem={ins.problem is not None} "
          f"contributions={len(ins.contributions)} methods={len(ins.methods)} "
          f"results={len(ins.results)} limitations={len(ins.limitations)} "
          f"datasets={ins.datasets} own_code={ins.own_code} "
          f"supported={supported:.2f} "
          f"numbers_supported={sum(r.numbers_supported for r in ins.results)}/"
          f"{len(ins.results)}")

    assert doc.pipeline.stage_methods["insights"] == "llm"
    assert len(ins.contributions) >= 3 and len(ins.results) >= 3
    assert supported >= 0.8
    assert any(r.numbers_supported for r in ins.results)
    bad = [d for d in doc.diagnostics
           if d.code in ("dangling_id", "generated_text_unlabelled")]
    assert not bad
    ev_errors = [d for d in doc.diagnostics if d.code in ("span_mismatch", "derived_text_mismatch")
                 and "insights" in d.message]
    assert not ev_errors

    # rerun: served from the cache
    doc2, st2, _ = _parse(attention_pdf, config)
    assert st2.get("calls", 0) >= 1 and st2.get("cached") == st2.get("calls")
    assert doc2.insights == ins
