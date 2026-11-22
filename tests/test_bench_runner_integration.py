"""Integration: the image-only VLM Markdown baseline against the real server at :9931.

Run with: .venv/bin/python -m pytest -q -m integration tests/test_bench_runner_integration.py
Uses the project LLM cache (cache/llm) so later benchmark runs reuse the pages.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from paperparse.bench.baselines import VLM_STAGE, baseline_vlm_markdown, first_pages_copy
from paperparse.llm import LLMCache, LLMClient
from paperparse.textnorm import squash

pytestmark = [pytest.mark.integration, pytest.mark.needs_paper]

REPO = Path(__file__).resolve().parent.parent


def _client() -> LLMClient:
    return LLMClient(cache=LLMCache(REPO / "cache" / "llm", "rw"), timeout=600)


def test_vlm_markdown_two_pages_cached(attention_pdf: Path, tmp_path: Path) -> None:
    llm = _client()
    if not llm.ping():
        pytest.fail("LLM server at localhost:9931 is not reachable")
    pdf = first_pages_copy(attention_pdf, tmp_path / "attention.first2.pdf", 2)

    t0 = time.perf_counter()
    doc = baseline_vlm_markdown(pdf, llm)
    cold = time.perf_counter() - t0
    st = llm.stats[VLM_STAGE]
    print(f"first call: {cold:.1f}s, stats={st}")
    assert len(doc.pages) == 2 and st["calls"] == 2
    assert squash("Attention Is All You Need") in squash(doc.flow_text())
    assert doc.pipeline.llm_stats[VLM_STAGE]["calls"] == 2

    llm2 = _client()
    t0 = time.perf_counter()
    doc2 = baseline_vlm_markdown(pdf, llm2)
    warm = time.perf_counter() - t0
    st2 = llm2.stats[VLM_STAGE]
    print(f"second call: {warm:.2f}s, stats={st2}")
    assert st2["calls"] == 2 and st2["cached"] == st2["calls"]
    assert doc2.flow_text() == doc.flow_text()
