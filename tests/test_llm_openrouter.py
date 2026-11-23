"""OpenRouter backend of LLMClient (side-test). Mocked HTTP only: `urlopen` of the
client module is replaced, so no request leaves the process."""
from __future__ import annotations

import hashlib
import io
import json
import random
import urllib.error
from pathlib import Path
from typing import Any, Callable

import pytest
from helpers_llm import _gen
from pydantic import ValidationError

from paperparse.config import Config
from paperparse.llm import (LLMCache, LLMClient, LLMError, LLMRunAborted, LLMUnavailable,
                            image_part)
from paperparse.llm import client as client_mod

SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
MSGS = [{"role": "user", "content": [{"type": "text", "text": "Give the title."},
                                     image_part(b"\x89PNG fake bytes")]}]
KEY = "sk-or-test-secret-0123456789"
MODEL = "vendor/some-model"


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a: object) -> bool:
        return False


def _ok(content: str = '{"title": "T"}', *, reasoning: str = "thought", cost: float = 0.001,
        finish: str = "stop") -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content,
                                     "reasoning": reasoning}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": cost,
                      "completion_tokens_details": {"reasoning_tokens": 3}}}


class Wire:
    """Replaces `urlopen`: records (url, headers, body) and answers with `script`
    entries: a dict (200 JSON) or an int (HTTP error status)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sent: list[tuple[str, dict, bytes]] = []
        self.script: list[Any] = []
        self.default: Any = _ok()
        monkeypatch.setattr(client_mod.urllib.request, "urlopen", self)

    def __call__(self, req: Any, timeout: float | None = None) -> _Resp:
        self.sent.append((req.full_url, dict(req.header_items()), req.data))
        reply = self.script.pop(0) if self.script else self.default
        if isinstance(reply, int):
            raise urllib.error.HTTPError(req.full_url, reply, "err", {},  # type: ignore[arg-type]
                                         io.BytesIO(b'{"error":{"message":"x"}}'))
        return _Resp(json.dumps(reply).encode())

    def bodies(self) -> list[dict]:
        return [json.loads(d) for _, _, d in self.sent if d is not None]


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    client_mod.reset_openrouter_meter()
    yield Wire(monkeypatch)
    client_mod.reset_openrouter_meter()


def _or_client(cache: LLMCache | None = None, *, budget: float | None = None,
               sleeps: list | None = None, **kw: Any) -> LLMClient:
    return LLMClient(base_url="https://or.invalid/api", model_tag=f"openrouter:{MODEL}",
                     cache=cache, provider="openrouter", model=MODEL,
                     meter=client_mod.OpenRouterMeter(budget),
                     sleep=(sleeps.append if sleeps is not None else (lambda s: None)), **kw)


# ------------------------------------------------------------------ body + headers
def test_openrouter_body_mapping(wire: Wire) -> None:
    c = _or_client()
    c.chat(MSGS, stage="metadata", prompt_version="metadata/v1", think=False,
           max_tokens=99, json_schema=SCHEMA)
    url, _, _ = wire.sent[0]
    assert url == "https://or.invalid/api/v1/chat/completions"
    body = wire.bodies()[0]
    assert body == {
        "model": MODEL,
        "messages": MSGS,
        "max_tokens": 99,
        "temperature": 0.0,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 0,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "out", "schema": SCHEMA}},
        "reasoning": {"enabled": False},
        "provider": {"require_parameters": True},
        "usage": {"include": True},
    }
    for k in ("cache_prompt", "reasoning_format", "chat_template_kwargs"):
        assert k not in body


def test_openrouter_body_ignores_cache_prompt(wire: Wire) -> None:
    wire.default = _ok()
    c = _or_client(cache_prompt=False)
    c.chat(MSGS, stage="s", prompt_version="v", max_tokens=99, json_schema=SCHEMA)
    assert "cache_prompt" not in wire.bodies()[0]


def test_openrouter_think_and_no_schema(wire: Wire) -> None:
    wire.default = _ok("plain text")
    _or_client().chat(MSGS, stage="insights", prompt_version="v", think=True, max_tokens=5)
    body = wire.bodies()[0]
    assert body["reasoning"] == {"enabled": True}
    assert "response_format" not in body


def test_authorization_header_and_key_never_stored(wire: Wire, tmp_path: Path) -> None:
    c = _or_client(LLMCache(tmp_path, "rw"))
    c.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    _, headers, data = wire.sent[0]
    assert headers["Authorization"] == "Bearer " + KEY
    assert headers["Content-type"] == "application/json"
    assert KEY.encode() not in data
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert KEY not in f.read_text(encoding="utf-8")
    assert KEY not in repr(c)


def test_missing_key_aborts_the_run(wire: Wire, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(LLMRunAborted, match="OPENROUTER_API_KEY"):
        _or_client().chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    assert wire.sent == []


# ------------------------------------------------------------------ response parsing
def test_reasoning_parsed_and_cache_key_model_tag(wire: Wire, tmp_path: Path) -> None:
    wire.default = _ok(reasoning="because")
    c = _or_client(LLMCache(tmp_path, "rw"))
    r = c.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    assert r.parsed == {"title": "T"} and r.reasoning == "because"
    assert r.usage["cost"] == 0.001
    entry = json.loads(next(tmp_path.rglob("*.json")).read_text(encoding="utf-8"))
    assert entry["request"]["model_tag"] == f"openrouter:{MODEL}"
    # a llama.cpp client never sees this entry (different key)
    local = LLMClient(base_url="http://127.0.0.1:1", model_tag="qwen3.8-27b-q4kxl",
                      cache=LLMCache(tmp_path, "ro"))
    from paperparse.llm import CacheMiss
    with pytest.raises(CacheMiss):
        local.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    # replay: cached, no new request, no cost added
    r2 = c.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    assert r2.cached and len(wire.sent) == 1 and c.meter.cost_usd == pytest.approx(0.001)


def test_schema_failure_is_a_failed_attempt_and_paid(wire: Wire) -> None:
    wire.default = _ok('{"nope": 1}', cost=0.002)
    c = _or_client()
    with pytest.raises(LLMError):
        c.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    assert c.stats["metadata"]["failed_attempts"] == 1
    assert c.meter.cost_usd == pytest.approx(0.002)


# ------------------------------------------------------------------ errors + retry
def test_402_stops_the_run_and_later_requests(wire: Wire) -> None:
    wire.script = [402]
    c = _or_client()
    with pytest.raises(LLMRunAborted, match="402"):
        c.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    assert not isinstance(LLMRunAborted("x"), Exception)  # not swallowed by stages
    with pytest.raises(LLMRunAborted):  # sticky: no further HTTP
        c.chat(MSGS, stage="tables", prompt_version="v", json_schema=SCHEMA)
    assert len(wire.sent) == 1


def test_401_aborts(wire: Wire) -> None:
    wire.script = [401]
    with pytest.raises(LLMRunAborted, match="key"):
        _or_client().chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)


def test_429_and_5xx_retried_with_backoff(wire: Wire) -> None:
    wire.script = [429, 503, _ok()]
    sleeps: list[float] = []
    c = _or_client(sleeps=sleeps)
    r = c.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    assert r.parsed == {"title": "T"}
    assert sleeps == [5.0, 10.0] and len(wire.sent) == 3
    assert c.meter.retries == {"429": 1, "503": 1}
    assert c.stats["metadata"]["failed_attempts"] == 0


def test_error_body_with_200_is_retried(wire: Wire) -> None:
    wire.script = [{"error": {"code": 502, "message": "upstream"}}, _ok()]
    c = _or_client()
    assert c.chat(MSGS, stage="metadata", prompt_version="v",
                  json_schema=SCHEMA).parsed == {"title": "T"}
    assert c.meter.retries == {"502": 1}


def test_retries_exhausted_surface_as_unavailable(wire: Wire) -> None:
    wire.default = 500
    sleeps: list[float] = []
    c = _or_client(sleeps=sleeps, max_retries=3, max_retry_delay=8.0)
    with pytest.raises(LLMUnavailable):
        c.chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)
    assert sleeps == [5.0, 8.0, 8.0] and len(wire.sent) == 4
    assert c.meter.exhausted == 1
    assert "metadata" not in c.stats  # never an answer: not an attempt (as unreachable)


def test_other_4xx_is_llm_error(wire: Wire) -> None:
    wire.script = [400]
    with pytest.raises(LLMError):
        _or_client().chat(MSGS, stage="metadata", prompt_version="v", json_schema=SCHEMA)


# ------------------------------------------------------------------ budget
def test_budget_cap_stops_before_exceeding(wire: Wire) -> None:
    wire.default = _ok(cost=0.4)
    c = _or_client(budget=1.0)
    for i in range(2):  # 0.4, 0.8 spent
        c.chat(MSGS, stage="metadata", prompt_version=f"v{i}", json_schema=SCHEMA)
    with pytest.raises(LLMRunAborted, match="budget"):  # 0.8 + 0.4 > 1.0
        c.chat(MSGS, stage="metadata", prompt_version="v2", json_schema=SCHEMA)
    assert len(wire.sent) == 2
    snap = c.meter.snapshot()
    assert snap["cost_usd"] == pytest.approx(0.8) and snap["requests"] == 2
    assert snap["reasoning_tokens"] == 6 and snap["aborted"]


def test_meter_shared_across_sessions_and_configs(wire: Wire) -> None:
    cfg = Config.model_validate({"llm": {"provider": "openrouter", "model": MODEL,
                                         "budget_usd": 2.0, "cache_mode": "off"}})
    a = LLMClient.from_config(cfg.llm, None)
    b = LLMClient.from_config(cfg.llm, None).session()
    assert a.meter is b.meter and a.meter.budget_usd == 2.0


# ------------------------------------------------------------------ config + factory
def test_from_config_llamacpp_is_the_old_client() -> None:
    c = LLMClient.from_config(Config().llm, None)
    assert (c.base_url, c.model_tag, c.provider, c.meter) == (
        "http://localhost:9931", "qwen3.8-27b-q4kxl", "llamacpp", None)


def test_from_config_openrouter(wire: Wire) -> None:
    cfg = Config.model_validate({"llm": {"provider": "openrouter", "model": MODEL,
                                         "context_size": 262144}})
    c = LLMClient.from_config(cfg.llm, None)
    assert c.base_url == "https://openrouter.ai/api"
    assert c.model_tag == f"openrouter:{MODEL}" == cfg.llm.effective_model_tag()
    assert c.server_info() == {"total_slots": None, "n_ctx_slot": 262144}


def test_openrouter_needs_model() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({"llm": {"provider": "openrouter"}})


@pytest.mark.parametrize("llm", [
    {"provider": "openrouter", "model": MODEL},
    {"provider": "openrouter", "model": "other/model", "api_key_env": "X",
     "context_size": 1000, "budget_usd": 4.5},
    {"context_size": 65536},
    {"budget_usd": 1.0},
])
def test_backend_keys_excluded_from_hash(llm: dict) -> None:
    assert Config.model_validate({"llm": llm}).config_hash() == "652021c1fca2"  # default since PKG-137 G phase A (citations.link_bracket_span: true)
    assert Config().config_hash() == "652021c1fca2"  # default since PKG-137 G phase A (citations.link_bracket_span: true)


# ------------------------------------------------------------------ credits + runner
def test_credits_and_runner_preflight(wire: Wire) -> None:
    from paperparse.bench.runner import _openrouter_preflight

    wire.script = [{"data": {"total_credits": 5, "total_usage": 1.25}}]
    assert client_mod.openrouter_credits() == {"total_credits": 5.0, "total_usage": 1.25,
                                               "remaining": 3.75}
    url, headers, _ = wire.sent[0]
    assert url == "https://openrouter.ai/api/v1/credits"
    assert headers["Authorization"] == "Bearer " + KEY
    cfg = Config.model_validate({"llm": {"provider": "openrouter", "model": MODEL}})
    wire.script = [{"data": {"total_credits": 0, "total_usage": 0}}]
    with pytest.raises(LLMRunAborted, match="no credits"):
        _openrouter_preflight("paperparse", cfg)
    # llama.cpp, ro cache and non-LLM systems never call the credits endpoint
    n = len(wire.sent)
    assert _openrouter_preflight("paperparse", Config()) is None
    ro = Config.model_validate({"llm": {"provider": "openrouter", "model": MODEL,
                                        "cache_mode": "ro"}})
    assert _openrouter_preflight("paperparse", ro) is None
    assert _openrouter_preflight("pymupdf_raw", cfg) is None
    assert len(wire.sent) == n


# ------------------------------------------------------------------ llama.cpp pin
# sha256 over (url, sorted headers, body bytes) of every request LLMClient sends while
# parsing papers/attention.pdf with schema-generated answers; captured before the
# provider keys existed. provider=llamacpp must stay byte-identical.
ATTENTION_WIRE = (89, "4f32b15773144b240a5e3379574afbbb857b9b2fdfbee113640940b5b9ddb86b")


def _schema_wire(sent: list) -> Callable[..., _Resp]:
    def urlopen(req: Any, timeout: float | None = None) -> _Resp:
        data = req.data
        sent.append((req.full_url, sorted(req.header_items()), data))
        body = json.loads(data)
        rng = random.Random(int.from_bytes(hashlib.sha256(data).digest()[:8], "big"))
        rf = body.get("response_format")
        ans = _gen(rf["json_schema"]["schema"], rng) if rf else "text answer"
        content = ans if isinstance(ans, str) else json.dumps(ans)
        out = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return _Resp(json.dumps(out).encode())
    return urlopen


@pytest.mark.needs_paper
def test_llamacpp_wire_bytes_unchanged_on_attention(attention_pdf: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    from paperparse import pipeline

    sent: list = []
    monkeypatch.setattr(client_mod.urllib.request, "urlopen", _schema_wire(sent))
    # pinned on the text view of the references split (the default when the fingerprint
    # was taken; PKG-86 flipped the default to "image")
    # and on page_layout.runin_extent "style" (the default before the PKG-67 flip)
    cfg = Config.model_validate({"llm": {"cache_mode": "off"},
                                 "references": {"split_view": "text"},
                                 "page_layout": {"runin_extent": "style"}})
    c = LLMClient.from_config(cfg.llm, None)
    pipeline.parse(attention_pdf, cfg, llm=c)
    h = hashlib.sha256()
    for url, hdrs, data in sent:
        h.update(url.encode())
        h.update(json.dumps(hdrs).encode())
        h.update(data)
    assert (len(sent), h.hexdigest()) == ATTENTION_WIRE


def test_runner_server_info_never_queries_local_server_for_openrouter(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from paperparse.bench import runner

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("fetch_server_info must not be called")

    monkeypatch.setattr(client_mod, "fetch_server_info", boom)
    cfg = Config.model_validate({"llm": {"provider": "openrouter", "model": MODEL,
                                         "context_size": 4096}})
    assert runner._server_info("paperparse", cfg, None) == {"total_slots": None,
                                                            "n_ctx_slot": 4096}


# ---------------------------------------------------------------- PKG-95 runner _server_info, ro

class _HeldClient:
    def __init__(self, raises: bool) -> None:
        self.raises = raises

    def server_info(self) -> dict[str, int | None]:
        if self.raises:
            raise AssertionError("server_info must not be called")
        return {"total_slots": 2, "n_ctx_slot": 16384}


def test_runner_server_info_ro_held_client_is_silent() -> None:
    from paperparse.bench import runner
    cfg = Config.model_validate({"llm": {"cache_mode": "ro", "context_size": 33792}})
    assert runner._server_info("paperparse", cfg, _HeldClient(True)) == {
        "total_slots": None, "n_ctx_slot": 33792}


def test_runner_server_info_rw_held_client_answers_as_before() -> None:
    from paperparse.bench import runner
    cfg = Config.model_validate({"llm": {"cache_mode": "rw", "context_size": 33792}})
    assert runner._server_info("paperparse", cfg, _HeldClient(False)) == {
        "total_slots": 2, "n_ctx_slot": 16384}
