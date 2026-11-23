"""Unit tests for LLMClient (against a stub HTTP server) and FakeLLM. No real model."""
from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Iterator

import pytest
from helpers_llm import Stub, completion

from paperparse.llm import (
    CacheMiss,
    FakeLLM,
    LLMBadOutput,
    LLMCache,
    LLMClient,
    LLMError,
    LLMResult,
    LLMTruncated,
    LLMUnavailable,
    image_part,
)

SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
MSGS = [{"role": "user", "content": [{"type": "text", "text": "Give the title."},
                                     image_part(b"\x89PNG fake bytes")]}]


_completion = completion  # moved to tests/helpers_llm.py (PKG-43)


@pytest.fixture
def stub() -> Iterator[Stub]:
    s = Stub()
    yield s
    s.close()


def _dead_url() -> str:
    """A localhost URL with nothing listening (connection refused)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _client(url: str, cache: LLMCache | None, sleeps: list | None = None) -> LLMClient:
    return LLMClient(base_url=url, model_tag="test-model", cache=cache,
                     sleep=(sleeps.append if sleeps is not None else (lambda s: None)))


def _cache_files(d: Path) -> list[Path]:
    return sorted(d.rglob("*.json"))


def _answer_files(d: Path) -> list[Path]:
    """Cache files that are answers (PKG-72: failed attempts leave failure records)."""
    return [f for f in _cache_files(d)
            if "failure" not in json.loads(f.read_text(encoding="utf-8"))]


# ------------------------------------------------------------------ HTTP path
def test_request_body_shape(stub: Stub, tmp_path: Path) -> None:
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    c.chat(MSGS, stage="metadata", prompt_version="metadata/v1", think=True,
           max_tokens=99, json_schema=SCHEMA)
    body = stub.requests[0]
    assert body["cache_prompt"] is True and body["seed"] == 0
    assert body["top_p"] == 0.95 and body["top_k"] == 20
    assert body["reasoning_format"] == "deepseek"
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["max_tokens"] == 99 and body["temperature"] == 0.0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    # the server must receive the real image, not the hash
    assert body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_same_request_twice_is_cached(stub: Stub, tmp_path: Path) -> None:
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    r1 = c.chat(MSGS, stage="metadata", prompt_version="metadata/v1", json_schema=SCHEMA)
    r2 = c.chat(MSGS, stage="metadata", prompt_version="metadata/v1", json_schema=SCHEMA)
    assert len(stub.requests) == 1
    assert isinstance(r1, LLMResult)
    assert (r1.cached, r2.cached) == (False, True)
    assert r2.secs == 0.0 and r1.key == r2.key
    assert r1.parsed == r2.parsed == {"title": "Attention"}
    assert r2.reasoning == "hmm" and r2.finish == "stop"
    st = c.stats["metadata"]
    assert st["calls"] == 2 and st["cached"] == 1
    assert st["prompt_tokens"] == 11 and st["completion_tokens"] == 7


def test_cache_files_have_no_base64(stub: Stub, tmp_path: Path) -> None:
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    c.chat(MSGS, stage="metadata", prompt_version="metadata/v1", json_schema=SCHEMA)
    files = _cache_files(tmp_path)
    assert len(files) == 1
    text = files[0].read_text()
    assert "base64," not in text
    entry = json.loads(text)
    assert entry["request"]["stage"] == "metadata"
    assert entry["request"]["messages"][0]["content"][1]["image_url"]["url"].startswith("sha256:")


def test_cache_prompt_default_body_is_byte_identical_to_before() -> None:
    body = LLMClient._body(MSGS, think=False, max_tokens=7, temperature=0.0, json_schema=None)
    assert body == {
        "messages": MSGS, "max_tokens": 7, "temperature": 0.0, "top_p": 0.95, "top_k": 20,
        "seed": 0, "cache_prompt": True, "reasoning_format": "deepseek",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert list(body) == ["messages", "max_tokens", "temperature", "top_p", "top_k", "seed",
                          "cache_prompt", "reasoning_format", "chat_template_kwargs"]


def test_cache_prompt_false_is_sent_and_key_is_the_same(stub: Stub, tmp_path: Path) -> None:
    on = LLMClient(base_url=stub.url, model_tag="test-model", cache=LLMCache(tmp_path / "a", "rw"),
                   sleep=lambda s: None)
    off = LLMClient(base_url=stub.url, model_tag="test-model",
                    cache=LLMCache(tmp_path / "b", "rw"), sleep=lambda s: None,
                    cache_prompt=False)
    r_on = on.chat(MSGS, stage="s", prompt_version="v")
    r_off = off.chat(MSGS, stage="s", prompt_version="v")
    assert stub.requests[0]["cache_prompt"] is True
    assert stub.requests[1]["cache_prompt"] is False
    assert r_on.key == r_off.key
    stub.requests[1]["cache_prompt"] = True
    assert stub.requests[0] == stub.requests[1]


def test_cache_prompt_from_config(stub: Stub) -> None:
    from paperparse.config import Config
    c = LLMClient.from_config(Config.model_validate(
        {"llm": {"base_url": stub.url, "cache_prompt": False}}).llm, None)
    assert c.cache_prompt is False
    assert LLMClient.from_config(Config().llm, None).cache_prompt is True


def test_key_ignores_base_url_and_timeout(stub: Stub, tmp_path: Path) -> None:
    cache = LLMCache(tmp_path, "rw")
    r1 = _client(stub.url, cache).chat(MSGS, stage="s", prompt_version="v")
    other = LLMClient(base_url=_dead_url(), model_tag="test-model", cache=cache, timeout=5,
                      sleep=lambda s: None)
    r2 = other.chat(MSGS, stage="s", prompt_version="v")
    assert r2.cached and r1.key == r2.key
    assert len(stub.requests) == 1


def test_ro_mode_hit_with_server_down_and_miss(stub: Stub, tmp_path: Path) -> None:
    _client(stub.url, LLMCache(tmp_path, "rw")).chat(MSGS, stage="s", prompt_version="v")
    ro = _client(_dead_url(), LLMCache(tmp_path, "ro"))
    r = ro.chat(MSGS, stage="s", prompt_version="v")
    assert r.cached and r.content == '{"title": "Attention"}' and r.parsed is None
    with pytest.raises(CacheMiss):
        ro.chat(MSGS, stage="s", prompt_version="v2")


def test_refresh_mode_overwrites(stub: Stub, tmp_path: Path) -> None:
    _client(stub.url, LLMCache(tmp_path, "rw")).chat(MSGS, stage="s", prompt_version="v")
    stub.reply = (200, _completion("fresh"))
    r = _client(stub.url, LLMCache(tmp_path, "refresh")).chat(MSGS, stage="s", prompt_version="v")
    assert not r.cached and r.content == "fresh" and len(stub.requests) == 2
    again = _client(_dead_url(), LLMCache(tmp_path, "ro")).chat(MSGS, stage="s", prompt_version="v")
    assert again.content == "fresh"


def test_off_mode_never_reads_or_writes(stub: Stub, tmp_path: Path) -> None:
    c = _client(stub.url, LLMCache(tmp_path / "c", "off"))
    a = c.chat(MSGS, stage="s", prompt_version="v")
    b = c.chat(MSGS, stage="s", prompt_version="v")
    assert not a.cached and not b.cached and len(stub.requests) == 2
    assert not (tmp_path / "c").exists()


def test_no_cache_object(stub: Stub) -> None:
    c = _client(stub.url, None)
    c.chat(MSGS, stage="s", prompt_version="v")
    c.chat(MSGS, stage="s", prompt_version="v")
    assert len(stub.requests) == 2


@pytest.mark.parametrize("finish,content", [("length", '{"title": "Att'), ("stop", "not json")])
def test_bad_output_not_cached(stub: Stub, tmp_path: Path, finish: str, content: str) -> None:
    stub.reply = (200, _completion(content, finish))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMBadOutput):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    assert _answer_files(tmp_path) == []  # PKG-72: failure record only
    # second call goes to the server again (nothing was cached)
    with pytest.raises(LLMBadOutput):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    assert len(stub.requests) == 2


def test_parse_json_output_length_raises_truncated() -> None:
    # PKG-69: a cut answer is its own LLMBadOutput subclass; the message is unchanged
    # (it is copied into the tables_failed diagnostic, which is part of the document)
    from paperparse.llm.client import LLMContextOverflow, parse_json_output
    with pytest.raises(LLMTruncated) as ei:
        parse_json_output('{"title": "Att', "length")
    assert isinstance(ei.value, LLMBadOutput) and not isinstance(ei.value, LLMContextOverflow)
    assert str(ei.value) == "output truncated (finish_reason=length) for a json_schema request"
    with pytest.raises(LLMBadOutput) as ei:
        parse_json_output("not json", "stop")
    assert not isinstance(ei.value, LLMTruncated)


def test_cut_at_max_tokens_raises_truncated_not_cached(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, _completion('{"title": "Att', "length", completion_tokens=50))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMTruncated):
        c.chat(MSGS, stage="s", prompt_version="v", max_tokens=50, json_schema=SCHEMA)
    assert _answer_files(tmp_path) == []  # PKG-72: failure record only
    st = c.stats["s"]
    assert (st["attempts"], st["failed_attempts"]) == (1, 1) and "context_overflows" not in st


def test_length_without_schema_is_returned_and_cached(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, _completion("partial text", "length"))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    r = c.chat(MSGS, stage="s", prompt_version="v")
    assert r.finish == "length" and r.parsed is None
    assert len(_cache_files(tmp_path)) == 1


def test_http_error_maps_to_llmerror(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (500, "x" * 1000)
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMError) as ei:
        c.chat(MSGS, stage="s", prompt_version="v")
    assert not isinstance(ei.value, LLMUnavailable)
    msg = str(ei.value)
    assert "500" in msg and "x" * 300 in msg and "x" * 301 not in msg
    assert _cache_files(tmp_path) == []
    assert len(stub.requests) == 1  # HTTP errors are not retried


def test_connection_refused_retries_once_then_unavailable(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    c = _client(_dead_url(), LLMCache(tmp_path, "rw"), sleeps)
    attempts = []
    real_post = LLMClient._post

    def counting_post(self: LLMClient, path: str, body: dict) -> dict:
        attempts.append(path)
        return real_post(self, path, body)

    monkeypatch.setattr(LLMClient, "_post", counting_post)
    with pytest.raises(LLMUnavailable):
        c.chat(MSGS, stage="s", prompt_version="v")
    assert len(attempts) == 2
    assert sleeps == [5.0]
    assert _cache_files(tmp_path) == []


def test_ping(stub: Stub) -> None:
    assert LLMClient(base_url=stub.url).ping() is True
    assert LLMClient(base_url=_dead_url()).ping() is False


# -------------------------------------------------------------------- FakeLLM
def test_fake_list_mode() -> None:
    fake = FakeLLM([{"title": "A"}, "plain text", LLMBadOutput("boom")])
    r1 = fake.chat(MSGS, stage="metadata", prompt_version="metadata/v1", json_schema=SCHEMA)
    assert r1.parsed == {"title": "A"} and json.loads(r1.content) == {"title": "A"}
    r2 = fake.chat(MSGS, stage="metadata", prompt_version="metadata/v1")
    assert r2.content == "plain text" and r2.parsed is None
    with pytest.raises(LLMBadOutput):
        fake.chat(MSGS, stage="refs", prompt_version="refs/v3")
    with pytest.raises(AssertionError, match="FakeLLM exhausted"):
        fake.chat(MSGS, stage="refs", prompt_version="refs/v3")
    assert [c["stage"] for c in fake.calls] == ["metadata", "metadata", "refs", "refs"]
    assert fake.calls[2]["prompt_version"] == "refs/v3"
    assert fake.calls[0]["messages"] is MSGS and fake.calls[0]["json_schema"] == SCHEMA
    assert fake.stats["metadata"]["calls"] == 2


def test_fake_callable_mode() -> None:
    seen: list[dict] = []

    def responder(messages: list[dict], **kw: object) -> dict:
        seen.append(dict(kw))
        return {"stage": kw["stage"], "n": len(messages)}

    fake = FakeLLM(responder)
    r = fake.chat(MSGS, stage="tables", prompt_version="tables/v1", attempt=2)
    assert r.parsed == {"stage": "tables", "n": 1}
    assert seen[0]["prompt_version"] == "tables/v1" and seen[0]["attempt"] == 2
    assert fake.calls[0]["stage"] == "tables" and fake.calls[0]["prompt_version"] == "tables/v1"


# ------------------------------------------------- local schema validation (PKG-30)
BLOCKS_SCHEMA = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"enum": ["b0", "b1"]},
                               "role": {"enum": ["paragraph", "heading"]}},
                "required": ["id", "role"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["blocks"],
    "additionalProperties": False,
}
VALID_BLOCKS = {"blocks": [{"id": "b0", "role": "heading"}, {"id": "b1", "role": "paragraph"}]}
INVALID_BLOCKS = [
    None,
    [],
    {"blocks": [{"id": "b9", "role": "paragraph"}]},
    {"blocks": [{"id": "b0", "role": "paragraph", "conf": 0.9}]},
    {"blocks": [{"id": "b0"}]},
]


@pytest.mark.parametrize("answer", INVALID_BLOCKS, ids=["null", "list", "bad_enum",
                                                        "extra_key", "missing_role"])
def test_schema_invalid_answer_raises_and_is_not_cached(stub: Stub, tmp_path: Path,
                                                         answer: object) -> None:
    stub.reply = (200, _completion(json.dumps(answer)))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMBadOutput, match="JSON schema"):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA)
    assert _answer_files(tmp_path) == []  # PKG-72: failure record only
    st = c.stats["s"]
    assert (st["calls"], st["attempts"], st["failed_attempts"]) == (0, 1, 1)


def test_schema_error_message_has_at_most_three_problems(stub: Stub, tmp_path: Path) -> None:
    bad = {"blocks": [{"id": f"x{i}", "role": "r"} for i in range(4)]}
    stub.reply = (200, _completion(json.dumps(bad)))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMBadOutput) as ei:
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA)
    msg = str(ei.value)
    assert msg.count("not in enum") == 3 and "(+5 more)" in msg


def test_schema_valid_answer_cached_and_edited_entry_is_a_miss(stub: Stub,
                                                               tmp_path: Path) -> None:
    stub.reply = (200, _completion(json.dumps(VALID_BLOCKS)))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    r = c.chat(MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA)
    assert r.parsed == VALID_BLOCKS and not r.cached
    files = _cache_files(tmp_path)
    assert len(files) == 1
    assert c.chat(MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA).cached

    # edit the cache file to an invalid answer -> treated as a miss, server asked again
    entry = json.loads(files[0].read_text())
    entry["response"]["content"] = json.dumps({"blocks": [{"id": "b7", "role": "heading"}]})
    files[0].write_text(json.dumps(entry))
    r2 = c.chat(MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA)
    assert not r2.cached and r2.parsed == VALID_BLOCKS
    assert len(stub.requests) == 2
    # ... and the entry was rewritten with the valid answer
    assert json.loads(json.loads(files[0].read_text())["response"]["content"]) == VALID_BLOCKS


def test_ro_cache_with_invalid_entry_is_cache_miss(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, _completion(json.dumps(VALID_BLOCKS)))
    _client(stub.url, LLMCache(tmp_path, "rw")).chat(MSGS, stage="s", prompt_version="v",
                                                     json_schema=BLOCKS_SCHEMA)
    f = _cache_files(tmp_path)[0]
    entry = json.loads(f.read_text())
    entry["response"]["content"] = "null"
    f.write_text(json.dumps(entry))
    with pytest.raises(CacheMiss):
        _client(_dead_url(), LLMCache(tmp_path, "ro")).chat(
            MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA)


@pytest.mark.parametrize("answer", INVALID_BLOCKS, ids=["null", "list", "bad_enum",
                                                        "extra_key", "missing_role"])
def test_fake_validates_dict_and_str_replies(answer: object) -> None:
    # None / [] are not dict replies; they are sent as JSON strings
    replies: list = [answer if isinstance(answer, dict) else json.dumps(answer)]
    replies.append(json.dumps(answer))
    fake = FakeLLM(replies)
    for _ in replies:
        with pytest.raises(LLMBadOutput):
            fake.chat(MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA)

    off = FakeLLM(list(replies), validate=False)
    for _ in replies:
        r = off.chat(MSGS, stage="s", prompt_version="v", json_schema=BLOCKS_SCHEMA)
        assert r.parsed == answer


def test_fake_valid_reply_and_no_schema_not_validated() -> None:
    fake = FakeLLM([VALID_BLOCKS, {"anything": 1}])
    assert fake.chat(MSGS, stage="s", prompt_version="v",
                     json_schema=BLOCKS_SCHEMA).parsed == VALID_BLOCKS
    assert fake.chat(MSGS, stage="s", prompt_version="v").parsed == {"anything": 1}


# ---------------------------------------------------------------- attempt stats


def test_stats_count_every_attempt_that_reached_the_server(stub: Stub, tmp_path: Path) -> None:
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    # truncated (usage counted), schema-invalid, HTTP error, then success, then cached
    stub.reply = (200, _completion('{"title": "Att', "length"))
    with pytest.raises(LLMBadOutput):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    stub.reply = (200, _completion(json.dumps({"x": 1})))
    with pytest.raises(LLMBadOutput):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA, attempt=1)
    stub.reply = (500, "boom")
    with pytest.raises(LLMError):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA, attempt=2)
    stub.reply = (200, _completion(json.dumps({"title": "T"})))
    c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA, attempt=3)
    c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA, attempt=3)
    st = c.stats["s"]
    assert (st["calls"], st["cached"]) == (2, 1)
    assert (st["attempts"], st["failed_attempts"]) == (4, 3)
    # 11/7 tokens per stub completion; the HTTP error has no usage
    assert (st["prompt_tokens"], st["completion_tokens"]) == (33, 21)
    assert st["secs"] > 0.0


def test_unreachable_server_is_not_an_attempt(tmp_path: Path) -> None:
    c = _client(_dead_url(), None, [])
    with pytest.raises(LLMUnavailable):
        c.chat(MSGS, stage="s", prompt_version="v")
    assert c.stats.get("s", {}).get("attempts", 0) == 0


def test_fake_stats_count_failed_attempts() -> None:
    fake = FakeLLM([LLMBadOutput("trunc"), "not json", {"x": 1}, LLMUnavailable("down"),
                    LLMError("HTTP 500"), {"title": "T"}])
    for _ in range(5):
        with pytest.raises(LLMError):
            fake.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    fake.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    st = fake.stats["s"]
    assert (st["calls"], st["attempts"], st["failed_attempts"]) == (1, 5, 4)


# ---------------------------------------------------------------- PKG-72 failure records

OVERFLOW_400 = {"error": {"code": 400, "message": "the request exceeds the available context "
                          "size, try increasing it", "type": "exceed_context_size_error",
                          "n_prompt_tokens": 40000, "n_ctx": 32768}}


def _records(d: Path) -> list[dict]:
    out = [json.loads(f.read_text(encoding="utf-8")) for f in _cache_files(d)]
    return [e for e in out if "failure" in e]


def _no_secs(stats: dict) -> dict:
    return {k: {kk: vv for kk, vv in v.items() if kk != "secs"} for k, v in stats.items()}


def test_truncated_rw_records_failure_ro_replays_it(stub: Stub, tmp_path: Path) -> None:
    from paperparse.llm.client import LLMContextOverflow
    stub.reply = (200, _completion('{"title": "Att', "length", completion_tokens=50))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMTruncated) as ei:
        c.chat(MSGS, stage="s", prompt_version="v", max_tokens=50, json_schema=SCHEMA)
    msg = str(ei.value)
    (rec,) = _records(tmp_path)
    assert rec["failure"] == {"type": "LLMTruncated", "message": msg}
    assert rec["response"]["finish"] == "length" and rec["response"]["content"] == '{"title": "Att'
    assert rec["request"]["max_tokens"] == 50 and "base64" not in json.dumps(rec)
    # rw: the record is a miss -> the same request is sent again, stats as without it
    c2 = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMTruncated):
        c2.chat(MSGS, stage="s", prompt_version="v", max_tokens=50, json_schema=SCHEMA)
    assert len(stub.requests) == 2 and stub.requests[0] == stub.requests[1]
    fresh = _client(stub.url, LLMCache(tmp_path / "other", "rw"))
    with pytest.raises(LLMTruncated):
        fresh.chat(MSGS, stage="s", prompt_version="v", max_tokens=50, json_schema=SCHEMA)
    assert _no_secs(c2.stats) == _no_secs(fresh.stats) == _no_secs(c.stats)
    # ro: the recorded exception, identical message, nothing in stats, server not asked
    ro = _client(_dead_url(), LLMCache(tmp_path, "ro"))
    with pytest.raises(LLMTruncated) as ei:
        ro.chat(MSGS, stage="s", prompt_version="v", max_tokens=50, json_schema=SCHEMA)
    assert str(ei.value) == msg and not isinstance(ei.value, LLMContextOverflow)
    assert ro.stats == {}


@pytest.mark.parametrize("bad", ["not json", json.dumps({"x": 1})])
def test_invalid_answer_recorded_and_replayed_as_bad_output(stub: Stub, tmp_path: Path,
                                                            bad: str) -> None:
    stub.reply = (200, _completion(bad))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMBadOutput) as ei:
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    (rec,) = _records(tmp_path)
    assert rec["failure"]["type"] == "LLMBadOutput"
    ro = _client(_dead_url(), LLMCache(tmp_path, "ro"))
    with pytest.raises(LLMBadOutput) as e2:
        ro.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    assert type(e2.value) is LLMBadOutput and str(e2.value) == str(ei.value)
    assert ro.stats == {}


def test_http_overflow_recorded_with_null_response(stub: Stub, tmp_path: Path) -> None:
    from paperparse.llm.client import LLMContextOverflow
    stub.reply = (400, OVERFLOW_400)
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMContextOverflow) as ei:
        c.chat(MSGS, stage="s", prompt_version="v", max_tokens=6000, json_schema=SCHEMA)
    (rec,) = _records(tmp_path)
    assert rec["response"] is None
    assert rec["failure"] == {"type": "LLMContextOverflow", "message": str(ei.value)}
    assert c.stats["s"]["context_overflows"] == 1
    ro = _client(_dead_url(), LLMCache(tmp_path, "ro"))
    with pytest.raises(LLMContextOverflow) as e2:
        ro.chat(MSGS, stage="s", prompt_version="v", max_tokens=6000, json_schema=SCHEMA)
    assert str(e2.value) == str(ei.value) and ro.stats == {}


def test_length_overflow_recorded_with_response(stub: Stub, tmp_path: Path) -> None:
    from paperparse.llm.client import LLMContextOverflow
    stub.reply = (200, _completion('{"title": "A', "length", completion_tokens=10))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMContextOverflow):
        c.chat(MSGS, stage="s", prompt_version="v", max_tokens=500, json_schema=SCHEMA)
    (rec,) = _records(tmp_path)
    assert rec["failure"]["type"] == "LLMContextOverflow" and rec["response"]["finish"] == "length"


def test_unavailable_and_http_500_write_nothing(stub: Stub, tmp_path: Path) -> None:
    with pytest.raises(LLMUnavailable):
        _client(_dead_url(), LLMCache(tmp_path, "rw"), []).chat(
            MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    stub.reply = (500, "boom")
    with pytest.raises(LLMError) as ei:
        _client(stub.url, LLMCache(tmp_path, "rw")).chat(
            MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    assert not isinstance(ei.value, LLMBadOutput)
    assert _cache_files(tmp_path) == []
    with pytest.raises(CacheMiss):
        _client(_dead_url(), LLMCache(tmp_path, "ro")).chat(
            MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)


def test_malformed_response_recorded(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, {"no": "choices"})
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMBadOutput, match="malformed"):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    (rec,) = _records(tmp_path)
    assert rec["response"] is None and rec["failure"]["type"] == "LLMBadOutput"


def test_unknown_recorded_type_replays_as_bad_output(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, _completion("not json"))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMBadOutput):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    (f,) = _cache_files(tmp_path)
    e = json.loads(f.read_text(encoding="utf-8"))
    e["failure"] = {"type": "SomethingElse", "message": "odd"}
    f.write_text(json.dumps(e), encoding="utf-8")
    with pytest.raises(LLMBadOutput) as ei:
        _client(_dead_url(), LLMCache(tmp_path, "ro")).chat(
            MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    assert type(ei.value) is LLMBadOutput and str(ei.value) == "odd"


def test_answer_after_record_replaces_it(stub: Stub, tmp_path: Path) -> None:
    stub.reply = (200, _completion("not json"))
    c = _client(stub.url, LLMCache(tmp_path, "rw"))
    with pytest.raises(LLMBadOutput):
        c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    stub.reply = (200, _completion(json.dumps({"title": "T"})))
    r = c.chat(MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    assert r.parsed == {"title": "T"} and _records(tmp_path) == []
    r2 = _client(_dead_url(), LLMCache(tmp_path, "ro")).chat(
        MSGS, stage="s", prompt_version="v", json_schema=SCHEMA)
    assert r2.cached and r2.parsed == {"title": "T"}


# ---------------------------------------------------------------- PKG-77 context_size wiring

def _local(url: str, **llm):
    from paperparse.config import Config
    cfg = Config.model_validate({"llm": {"base_url": url, **llm}})
    return LLMClient.from_config(cfg.llm, None)


def test_from_config_local_passes_context_size_unreachable() -> None:
    c = _local(_dead_url(), context_size=33792)
    assert c.context_size == 33792
    assert c.server_info()["n_ctx_slot"] == 33792


def test_from_config_local_props_wins_over_context_size(stub: Stub) -> None:
    stub.props = {"total_slots": 2, "default_generation_settings": {"n_ctx": 16384}}
    info = _local(stub.url, context_size=33792).server_info()
    assert info == {"total_slots": 2, "n_ctx_slot": 16384}


def test_from_config_local_props_without_n_ctx_falls_back(stub: Stub) -> None:
    stub.props = {"total_slots": 2}
    info = _local(stub.url, context_size=33792).server_info()
    assert info == {"total_slots": 2, "n_ctx_slot": 33792}


def test_from_config_local_no_context_size_unreachable_is_none() -> None:
    c = _local(_dead_url())
    assert c.context_size is None
    assert c.server_info()["n_ctx_slot"] is None


def test_build_llm_passes_context_size() -> None:
    from paperparse.config import Config
    from paperparse.pipeline import build_llm
    cfg = Config.model_validate({"llm": {"base_url": _dead_url(), "context_size": 33792,
                                         "cache_mode": "ro"}})
    client, reason = build_llm(cfg)
    assert reason is None and client.server_info()["n_ctx_slot"] == 33792


def test_config_hash_ignores_context_size() -> None:
    from paperparse.config import Config
    base = Config().config_hash()
    assert base == "652021c1fca2"  # default since PKG-137 G phase A (citations.link_bracket_span: true)
    assert Config.model_validate({"llm": {"context_size": 33792}}).config_hash() == base
