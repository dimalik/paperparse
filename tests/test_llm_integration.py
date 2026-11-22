"""Integration tests against the real llama.cpp server at localhost:9931.

Run with: .venv/bin/python -m pytest -q -m integration tests/test_llm_integration.py
"""
from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from paperparse.llm import LLMCache, LLMClient, image_part

pytestmark = pytest.mark.integration

PV = "integration-test/v1"


@pytest.fixture
def client(tmp_path: Path) -> LLMClient:
    c = LLMClient(cache=LLMCache(tmp_path / "llm", "rw"), timeout=300)
    if not c.ping():
        pytest.fail("LLM server at localhost:9931 is not reachable")
    return c


def test_text_json_schema(client: LLMClient) -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}, "word": {"type": "string"}},
        "required": ["answer", "word"],
        "additionalProperties": False,
    }
    msgs = [{"role": "user", "content": "What is 2+3? Also give the English word for that number."}]
    r = client.chat(msgs, stage="itest", prompt_version=PV, json_schema=schema, max_tokens=200)
    print(f"text call: {r.secs:.2f}s usage={r.usage}")
    assert r.finish == "stop"
    assert isinstance(r.parsed, dict) and set(r.parsed) == {"answer", "word"}
    assert isinstance(r.parsed["answer"], int) and isinstance(r.parsed["word"], str)
    assert r.parsed["answer"] == 5


@pytest.mark.needs_paper
def test_image_title_and_cache(client: LLMClient, attention_pdf: Path) -> None:
    doc = pymupdf.open(attention_pdf)
    png = doc[0].get_pixmap(dpi=144).tobytes("png")
    msgs = [{"role": "user", "content": [
        image_part(png),
        {"type": "text", "text": "What is the title of this paper? Answer with the title only."},
    ]}]
    r1 = client.chat(msgs, stage="itest", prompt_version=PV, max_tokens=100)
    print(f"image call: {r1.secs:.2f}s usage={r1.usage}")
    assert not r1.cached
    assert "Attention" in r1.content

    r2 = client.chat(msgs, stage="itest", prompt_version=PV, max_tokens=100)
    assert r2.cached and r2.secs == 0.0 and r2.content == r1.content and r2.key == r1.key
    st = client.stats["itest"]
    assert st["calls"] == 2 and st["cached"] == 1
