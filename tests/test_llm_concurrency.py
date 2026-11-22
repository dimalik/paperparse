"""PKG-43: limiter, prefetch/peek/consume, single-flight, stats totals, context overflow,
global limit, server_info. Stub HTTP server on 127.0.0.1 only; no real model."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Iterator

import pytest
from helpers_llm import Stub, completion

from paperparse.llm import (ChatRequest, FakeLLM, LLMBadOutput, LLMCache, LLMClient,
                            LLMContextOverflow, LLMError)
from paperparse.llm.concurrency import Limiter, reset_limiters, shared_limiter

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
T = 20  # seconds: no test waits longer


@pytest.fixture
def stub() -> Iterator[Stub]:
    s = Stub()
    yield s
    s.close()


def _msgs(i: int | str) -> list[dict]:
    return [{"role": "user", "content": f"request {i}"}]


def _req(i: int | str, **kw) -> ChatRequest:
    return ChatRequest(_msgs(i), stage=kw.pop("stage", "s"), prompt_version="v1",
                       json_schema=kw.pop("json_schema", SCHEMA), **kw)


def _client(url: str, n: int = 1, cache: LLMCache | None = None) -> LLMClient:
    return LLMClient(base_url=url, model_tag="test", cache=cache, max_concurrency=n,
                     sleep=lambda s: None, retry_delay=0.0)


def _run_threads(fn, n: int) -> list:
    out: list = [None] * n
    errs: list = []

    def work(k: int) -> None:
        try:
            out[k] = fn(k)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(T)
        assert not t.is_alive()
    assert not errs, errs
    return out


# ---------------------------------------------------------------- limiter / registry

def test_shared_limiter_registry() -> None:
    a = shared_limiter("http://x:1", 3)
    assert shared_limiter("http://x:1/", 3) is a
    assert shared_limiter("http://y:1", 1) is not a
    with pytest.raises(ValueError):
        shared_limiter("http://x:1", 4)
    reset_limiters()
    assert shared_limiter("http://x:1", 4).max_concurrency == 4


def test_limiter_rejects_zero_and_starts_lazily() -> None:
    with pytest.raises(ValueError):
        Limiter(0)
    lim = Limiter(2)
    assert not lim.started
    assert lim.submit(lambda: 7).result(T) == 7
    assert lim.started
    lim.shutdown()


def test_clients_of_one_url_share_the_limiter(stub: Stub) -> None:
    a, b = _client(stub.url, 3), _client(stub.url, 3)
    assert a._limiter is b._limiter and a.session()._limiter is a._limiter
    with pytest.raises(ValueError):
        _client(stub.url, 2)


# ---------------------------------------------------------------- default = today

def test_default_prefetch_is_a_noop(stub: Stub) -> None:
    c = _client(stub.url)
    assert c.prefetch([_req(1), _req(2)]) == 0
    assert not c._limiter.started and stub.requests == []
    f = FakeLLM(lambda m, **kw: {"n": 1})
    assert f.prefetch([_req(1)]) == 0 and f.calls == [] and not f._limiter.started
    assert f.peek(_req(1)) is None


def test_fake_list_responder_rejected_above_one() -> None:
    with pytest.raises(ValueError):
        FakeLLM([{"n": 1}], max_concurrency=2)
    FakeLLM([{"n": 1}], max_concurrency=1)


def test_fake_key_is_a_cache_key() -> None:
    f = FakeLLM(lambda m, **kw: {"n": 1})
    r = f.chat(_msgs(1), stage="s", prompt_version="v1", json_schema=SCHEMA)
    assert len(r.key) == 64 and r.key == f.request_key(_req(1))


# ---------------------------------------------------------------- prefetch / peek / consume

def test_prefetch_peek_consume_and_discard() -> None:
    # requests 4 and 5 are never consumed; they block on `gate` so that both are
    # deterministically *running* (not queued, hence not cancellable) at discard time
    gate = threading.Event()
    started = {4: threading.Event(), 5: threading.Event()}

    def responder(m, **kw):
        i = int(m[0]["content"].split()[-1])
        if i in started:
            started[i].set()
            assert gate.wait(T)
        return {"n": len(m[0]["content"])}

    f = FakeLLM(responder, max_concurrency=4)
    reqs = [_req(i) for i in range(6)]
    assert f.prefetch(reqs + [reqs[0]]) == 6  # duplicate keys are skipped
    assert f.prefetch([reqs[1]]) == 0
    assert f.peek(reqs[2]).parsed == {"n": len("request 2")}
    assert f.stats == {}  # peeking records nothing
    for r in reqs[:4]:
        assert f.chat(r.messages, **r.kwargs()).parsed["n"] == len(r.messages[0]["content"])
    assert f.stats["s"]["calls"] == 4
    assert all(e.wait(T) for e in started.values())
    assert f.discard_prefetched() == 2
    gate.set()
    assert f.settle(T)
    assert f.stats["s"]["calls"] == 4
    assert f.unconsumed["s"]["calls"] == 2
    assert len(f.calls) == 6
    # a consumed key is no longer pending: a repeat runs inline, as in a serial run
    r = reqs[0]
    f.chat(r.messages, **r.kwargs())
    assert len(f.calls) == 7 and f.stats["s"]["calls"] == 5
    f.close()


def test_settle_waits_for_unconsumed_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    # A future is done (and concurrent.futures.wait returns) before its done-callbacks
    # run; settle() must still only report True once the stats are in `unconsumed`.
    from paperparse.llm.concurrency import Prefetching

    entered, release = threading.Event(), threading.Event()
    account = Prefetching._account_unconsumed

    def held_account(self, fut, *a):
        entered.set()
        assert release.wait(T)
        account(self, fut, *a)
    monkeypatch.setattr(FakeLLM, "_account_unconsumed", held_account)

    gate, started = threading.Event(), threading.Event()

    def responder(m, **kw):
        started.set()
        assert gate.wait(T)
        return {"n": 1}

    f = FakeLLM(responder, max_concurrency=2)
    f.prefetch([_req(0)])
    assert started.wait(T)
    assert f.discard_prefetched() == 1
    gate.set()
    assert entered.wait(T)  # the call has finished; its accounting is held
    assert not f.settle(0.05)
    assert f.unconsumed == {}
    release.set()
    assert f.settle(T)
    assert f.unconsumed["s"]["calls"] == 1
    f.close()


def test_prefetched_exception_is_reraised_at_consumption() -> None:
    def responder(m, **kw):
        if m[0]["content"].endswith("1"):
            return LLMBadOutput("nope")
        if m[0]["content"].endswith("2"):
            return RuntimeError("boom")
        return {"n": 0}

    f = FakeLLM(responder, max_concurrency=4)
    reqs = [_req(i) for i in range(4)]
    f.prefetch(reqs)
    assert f.peek(reqs[1]) is None
    with pytest.raises(LLMBadOutput):
        f.chat(reqs[1].messages, **reqs[1].kwargs())
    with pytest.raises(RuntimeError):
        f.chat(reqs[2].messages, **reqs[2].kwargs())
    assert f.stats["s"] == {"calls": 0, "cached": 0, "attempts": 1, "failed_attempts": 1,
                            "prompt_tokens": 0, "completion_tokens": 0, "secs": 0.0}
    f.discard_prefetched()  # unconsumed exceptions are swallowed
    assert f.settle(T)
    f.close()


def test_session_has_own_stats_and_shares_calls() -> None:
    f = FakeLLM(lambda m, **kw: {"n": 1}, max_concurrency=2)
    s1, s2 = f.session(), f.session()
    s1.chat(_msgs(1), stage="a", prompt_version="v", json_schema=SCHEMA)
    s2.chat(_msgs(2), stage="b", prompt_version="v", json_schema=SCHEMA)
    assert list(s1.stats) == ["a"] and list(s2.stats) == ["b"] and f.stats == {}
    assert len(f.calls) == 2 and s1._limiter is f._limiter
    f.close()


# ---------------------------------------------------------------- single-flight

def test_single_flight_one_http_request(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, completion('{"n": 5}'))
    stub.gate = threading.Event()
    base = _client(stub.url, 8, LLMCache(tmp_path / "c", "off"))
    clients = [base.session() for _ in range(8)]
    lim = base._limiter

    def release() -> None:
        deadline = time.monotonic() + T
        while time.monotonic() < deadline and not (stub.waiting == 1 and lim.joins == 7):
            time.sleep(0.01)
        stub.gate.set()
    threading.Thread(target=release, daemon=True).start()
    res = _run_threads(lambda k: clients[k].chat(_msgs("same"), stage="s",
                                                 prompt_version="v1", json_schema=SCHEMA), 8)
    assert len(stub.requests) == 1 and lim.joins == 7
    tot = {k: sum(c.stats["s"][k] for c in clients) for k in ("calls", "attempts", "cached")}
    assert tot == {"calls": 8, "attempts": 1, "cached": 7}
    assert len({r.content for r in res}) == 1
    assert sum(r.cached for r in res) == 7 and all(r.secs == 0 for r in res if r.cached)


def test_single_flight_leader_failure_is_shared(stub: Stub) -> None:
    stub.reply = (200, completion("not json"))
    stub.gate = threading.Event()
    base = _client(stub.url, 4)
    clients = [base.session() for _ in range(4)]
    lim = base._limiter

    def release() -> None:
        deadline = time.monotonic() + T
        while time.monotonic() < deadline and lim.joins < 3:
            time.sleep(0.01)
        stub.gate.set()
    threading.Thread(target=release, daemon=True).start()

    def call(k: int):
        try:
            clients[k].chat(_msgs("x"), stage="s", prompt_version="v1", json_schema=SCHEMA)
        except LLMBadOutput as e:
            return e
    errs = _run_threads(call, 4)
    assert len(stub.requests) == 1 and all(isinstance(e, LLMBadOutput) for e in errs)
    recorded = [c.stats for c in clients if c.stats]
    assert len(recorded) == 1 and recorded[0]["s"]["failed_attempts"] == 1


# ---------------------------------------------------------------- stats totals

def _flaky(body: dict) -> tuple[int, object]:
    text = body["messages"][0]["content"]
    i = int(text.split()[-1])
    if i % 7 == 3:
        return 200, completion("{not json", prompt_tokens=i, completion_tokens=2)
    return 200, completion(json.dumps({"n": i}), prompt_tokens=i, completion_tokens=3)


def _drive(client, n: int, consume: int) -> list:
    reqs = [_req(i) for i in range(n)]
    client.prefetch(reqs)
    out = []
    for r in reqs[:consume]:
        try:
            out.append(client.chat(r.messages, **r.kwargs()).parsed)
        except LLMError as e:
            out.append(type(e).__name__)
    return out


def test_stats_totals_equal_serial(stub: Stub) -> None:
    stub.respond = _flaky
    serial = _client(stub.url, 1)
    a = _drive(serial, 200, 200)
    reset_limiters()
    conc = _client(stub.url, 8)
    b = _drive(conc, 200, 200)
    assert a == b
    keys = ("calls", "attempts", "failed_attempts", "prompt_tokens", "completion_tokens",
            "cached")
    assert {k: serial.stats["s"][k] for k in keys} == {k: conc.stats["s"][k] for k in keys}
    assert conc.unconsumed == {} and serial.stats["s"]["failed_attempts"] == 29
    assert conc.stats["s"]["secs"] > 0


def test_unconsumed_only_in_unconsumed(stub: Stub) -> None:
    stub.respond = _flaky
    c = _client(stub.url, 8)
    _drive(c, 40, 10)
    c.discard_prefetched()
    assert c.settle(T)
    assert c.stats["s"]["calls"] + c.stats["s"]["failed_attempts"] == 10
    u = c.unconsumed["s"]
    assert u["calls"] + u["failed_attempts"] + c.stats["s"]["attempts"] <= 40 + 10
    assert c.stats["s"]["attempts"] + u["attempts"] <= 40


# ---------------------------------------------------------------- context overflow

LLAMA_400 = {"error": {"code": 400, "message": "the request exceeds the available context "
                       "size, try increasing it", "type": "exceed_context_size_error",
                       "n_prompt_tokens": 40000, "n_ctx": 32768}}
VLLM_400 = {"object": "error", "message": "This model's maximum context length is 32768 "
            "tokens. However, you requested 40000 tokens.", "type": "BadRequestError",
            "code": 400}


@pytest.mark.parametrize("payload", [LLAMA_400, VLLM_400])
def test_http_context_overflow(stub: Stub, tmp_path: Path, payload: dict) -> None:
    stub.reply = (400, payload)
    cache = LLMCache(tmp_path / "c", "rw")
    c = _client(stub.url, 1, cache)
    with pytest.raises(LLMContextOverflow) as ei:
        c.chat(_msgs(1), stage="s", prompt_version="v1", max_tokens=6000, json_schema=SCHEMA)
    assert "max_tokens=6000" in str(ei.value)
    if payload is LLAMA_400:
        assert "prompt_tokens=40000" in str(ei.value) and "n_ctx=32768" in str(ei.value)
    s = c.stats["s"]
    assert s["attempts"] == 1 and s["failed_attempts"] == 1 and s["context_overflows"] == 1
    assert not [f for f in (tmp_path / "c").rglob("*.json")  # PKG-72: failure records only
                if "failure" not in json.loads(f.read_text(encoding="utf-8"))]


def test_other_4xx_is_plain_error(stub: Stub) -> None:
    stub.reply = (400, {"error": {"message": "bad grammar"}})
    c = _client(stub.url)
    with pytest.raises(LLMError) as ei:
        c.chat(_msgs(1), stage="s", prompt_version="v1", json_schema=SCHEMA)
    assert not isinstance(ei.value, LLMContextOverflow)
    assert "context_overflows" not in c.stats["s"]


def test_length_before_max_tokens_is_overflow(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, completion('{"n": 1', finish="length", completion_tokens=100))
    c = _client(stub.url, 1, LLMCache(tmp_path / "c", "rw"))
    with pytest.raises(LLMContextOverflow):
        c.chat(_msgs(1), stage="s", prompt_version="v1", max_tokens=500, json_schema=SCHEMA)
    assert c.stats["s"]["context_overflows"] == 1 and c.stats["s"]["failed_attempts"] == 1
    assert not [f for f in (tmp_path / "c").rglob("*.json")  # PKG-72: failure records only
                if "failure" not in json.loads(f.read_text(encoding="utf-8"))]


def test_length_at_max_tokens_is_plain_bad_output(stub: Stub) -> None:
    stub.reply = (200, completion('{"n": 1', finish="length", completion_tokens=500))
    c = _client(stub.url)
    with pytest.raises(LLMBadOutput) as ei:
        c.chat(_msgs(1), stage="s", prompt_version="v1", max_tokens=500, json_schema=SCHEMA)
    assert not isinstance(ei.value, LLMContextOverflow)
    assert list(c.stats["s"]) == ["calls", "cached", "attempts", "failed_attempts",
                                  "prompt_tokens", "completion_tokens", "secs"]


def test_non_schema_length_unchanged(stub: Stub) -> None:
    stub.reply = (200, completion("partial text", finish="length", completion_tokens=3))
    c = _client(stub.url)
    r = c.chat(_msgs(1), stage="s", prompt_version="v1", max_tokens=500)
    assert r.finish == "length" and r.content == "partial text"


# ---------------------------------------------------------------- global limit

def test_global_limit_across_pair_threads(stub: Stub) -> None:
    stub.respond = lambda body: (200, completion(json.dumps({"n": 1})))
    stub.delay = 0.03
    base = _client(stub.url, 3)

    def pair(k: int) -> int:
        s = base.session()  # one session per pair, like the runner
        reqs = [_req(f"{k} {i}") for i in range(6)]
        s.prefetch(reqs)
        for r in reqs:
            try:
                s.chat(r.messages, **r.kwargs())
            except LLMError:
                pass
        # an inline call (not prefetched) also goes through the same limit
        _client(stub.url, 3).chat(_msgs(f"inline {k}"), stage="s", prompt_version="v1")
        return len(reqs)
    assert sum(_run_threads(pair, 4)) == 24
    assert len(stub.requests) == 28
    assert 1 < stub.max_inflight <= 3


# ---------------------------------------------------------------- server_info

def test_server_info(stub: Stub) -> None:
    c = _client(stub.url)
    assert c.server_info() == {"total_slots": None, "n_ctx_slot": None}  # 404
    stub.props = {"total_slots": 2, "default_generation_settings": {"n_ctx": 32768}}
    assert c.server_info() == {"total_slots": 2, "n_ctx_slot": 32768}
    stub.props = {"total_slots": "two"}
    assert c.server_info() == {"total_slots": None, "n_ctx_slot": None}


def test_server_info_unreachable() -> None:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    c = LLMClient(base_url=f"http://127.0.0.1:{port}")
    assert c.server_info() == {"total_slots": None, "n_ctx_slot": None}
    assert FakeLLM(lambda m, **kw: {}).server_info() == {"total_slots": None,
                                                         "n_ctx_slot": None}
