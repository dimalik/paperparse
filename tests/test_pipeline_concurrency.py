"""PKG-43: documents do not depend on LLM concurrency (FakeLLM, no real model).

`parse` with a pure, schema-driven FakeLLM responder at max_concurrency 1 and 8 must give
byte-identical Document JSON, including `pipeline.llm_stats` and diagnostics order;
budget, latches, LLM errors and crashes behave the same.
"""
from __future__ import annotations

import json
import threading
from typing import Any

import pytest
from helpers_llm import schema_responder

from paperparse.config import Config
from paperparse.llm import FakeLLM, LLMError, LLMUnavailable
from paperparse.pipeline import parse

LLM_STAGES = {"page_layout", "second_pass", "runin_head", "tables", "tables_verify", "equations",
              "references_split", "references", "citations", "metadata", "insights"}
T = 30  # seconds per parse at most


def _text(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    return " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict))


def _page_of(messages: list[dict]) -> int | None:
    import re
    for m in messages:
        hit = re.search(r"\bPage (\d+) of \d+\.", _text(m))
        if hit:
            return int(hit.group(1)) - 1
    return None


def _parse(pdf, n: int, cfg: dict | None = None, override=None) -> tuple[bytes, FakeLLM]:
    """Document JSON bytes (source path neutralized) of a parse at concurrency `n`."""
    llm = FakeLLM(schema_responder(override=override), max_concurrency=n)
    box: dict[str, Any] = {}

    def go() -> None:
        try:
            box["doc"] = parse(pdf, Config.model_validate(cfg or {}), llm=llm)
        except BaseException as e:  # noqa: BLE001
            box["err"] = e
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(T)
    assert not t.is_alive(), "parse did not finish (deadlock?)"
    assert "err" not in box, box.get("err")
    llm.discard_prefetched()
    assert llm.settle(T)
    llm.close()
    d = json.loads(box["doc"].model_dump_json())
    d["source"]["path"] = "x.pdf"
    return json.dumps(d, sort_keys=False).encode(), llm


def _diags(raw: bytes, code: str) -> list[dict]:
    return [x for x in json.loads(raw)["diagnostics"] if x["code"] == code]


def _keys(llm: FakeLLM) -> list[str]:
    from paperparse.llm.concurrency import ChatRequest
    return [llm.request_key(ChatRequest(c["messages"], **{k: v for k, v in c.items()
                                                           if k != "messages"}))
            for c in llm.calls]


@pytest.fixture(params=["two_col", "single_col", "attention"])
def pdf(request, synth_two_col, synth_single, repo_root):
    if request.param == "two_col":
        return synth_two_col[0]
    if request.param == "single_col":
        return synth_single[0]
    path = repo_root / "papers" / "attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    return path


def test_byte_identical_at_1_and_8(pdf) -> None:
    """The key test: same bytes (llm_stats and diagnostics order included); at 8 the
    calls really ran concurrently (their order differs) and were prefetched."""
    a, la = _parse(pdf, 1)
    b, lb = _parse(pdf, 8)
    assert a == b
    ka, kb = _keys(la), _keys(lb)
    assert set(ka) <= set(kb)  # 8 may prefetch calls the serial path never makes
    stats = json.loads(a)["pipeline"]["llm_stats"]
    assert "page_layout" in stats
    assert lb.n_prefetched > 0 and la.n_prefetched == 0
    if pdf.name == "attention.pdf":
        assert ka != kb
        assert len((set(stats) & LLM_STAGES) - {"page_layout"}) >= 4, sorted(stats)


def test_second_pass_budget_exhausted_mid_document(repo_root) -> None:
    path = repo_root / "papers" / "attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    cfg = {"second_pass": {"max_calls_per_paper": 3}}
    a, _ = _parse(path, 1, cfg)
    b, _ = _parse(path, 8, cfg)
    assert len(_diags(a, "second_pass_budget")) == 1
    assert json.loads(a)["pipeline"]["llm_stats"]["second_pass"]["calls"] <= 3
    assert a == b


def _layout_fail(page: int, exc: BaseException):
    def override(messages, kw):
        if kw["stage"] == "page_layout" and _page_of(messages) == page:
            return exc
        return None
    return override


def test_unavailable_on_a_middle_page(repo_root) -> None:
    path = repo_root / "papers" / "attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    ov = _layout_fail(6, LLMUnavailable("down"))
    a, _ = _parse(path, 1, override=ov)
    b, _ = _parse(path, 8, override=ov)
    assert a == b
    fb = _diags(a, "page_layout_fallback")
    assert fb and fb[0]["page"] == 6 and "all later pages" in fb[0]["message"]


def test_llm_error_on_one_page(synth_two_col) -> None:
    ov = _layout_fail(1, LLMError("HTTP 500"))
    a, _ = _parse(synth_two_col[0], 1, override=ov)
    b, _ = _parse(synth_two_col[0], 8, override=ov)
    assert a == b
    fb = _diags(a, "page_layout_fallback")
    assert [d["page"] for d in fb] == [1]


def test_non_llm_exception_is_the_same_stage_crash(synth_two_col) -> None:
    def ov(messages, kw):
        if kw["stage"] == "page_layout" and _page_of(messages) == 1:
            return RuntimeError("responder bug")
        return None
    a, _ = _parse(synth_two_col[0], 1, override=ov)
    b, _ = _parse(synth_two_col[0], 8, override=ov)
    assert a == b
    crash = _diags(a, "stage_crashed")
    assert len(crash) == 1 and crash[0]["stage"] == "page_layout"
    assert "responder bug" in crash[0]["message"]
    # _parse joined the parse thread within T, settled every discarded call and shut the
    # pool down: no thread is left blocked on a future
    busy = [t for t in threading.enumerate() if t.name.startswith("paperparse-llm")
            and t.is_alive() and not t.daemon]
    for t in busy:
        t.join(T)
        assert not t.is_alive()


def test_default_parse_starts_no_pool_thread(synth_single) -> None:
    before = {t.ident for t in threading.enumerate()}
    _, llm = _parse(synth_single[0], 1)
    new = [t for t in threading.enumerate()
           if t.ident not in before and t.name.startswith("paperparse-llm")]
    assert not new and not llm._limiter.started and llm.n_prefetched == 0
