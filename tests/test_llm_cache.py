"""Unit tests for paperparse.llm.cache (no server needed)."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from paperparse.llm import CacheMiss, LLMCache, image_part, make_key
from paperparse.llm.cache import canonical_json, normalize_messages

PNG_A = b"\x89PNG\r\n\x1a\nAAAA"
PNG_B = b"\x89PNG\r\n\x1a\nAAAB"


def _msgs(png: bytes = PNG_A, text: str = "title?") -> list[dict]:
    return [{"role": "user", "content": [{"type": "text", "text": text}, image_part(png)]}]


BASE = dict(
    model_tag="m1",
    stage="metadata",
    prompt_version="metadata/v1",
    think=False,
    max_tokens=4096,
    temperature=0.0,
    json_schema={"type": "object"},
    attempt=0,
)


def _key(**over) -> str:
    kw = {**BASE, "messages": _msgs()}
    kw.update(over)
    return make_key(**kw)


def test_key_is_deterministic_sha256_hex() -> None:
    k1, k2 = _key(), _key()
    assert k1 == k2
    assert len(k1) == 64 and all(c in "0123456789abcdef" for c in k1)


@pytest.mark.parametrize(
    "override",
    [
        {"messages": _msgs(PNG_B)},
        {"messages": _msgs(text="other")},
        {"prompt_version": "metadata/v2"},
        {"stage": "references"},
        {"think": True},
        {"temperature": 0.2},
        {"max_tokens": 1024},
        {"json_schema": {"type": "array"}},
        {"json_schema": None},
        {"attempt": 1},
        {"model_tag": "m2"},
    ],
    ids=lambda o: next(iter(o)),
)
def test_key_changes_with_every_input(override: dict) -> None:
    assert _key(**override) != _key()


def test_normalize_replaces_data_urls_with_hash() -> None:
    norm = normalize_messages(_msgs())
    url = norm[0]["content"][1]["image_url"]["url"]
    assert url.startswith("sha256:") and len(url) == len("sha256:") + 64
    assert "base64," not in canonical_json(norm)
    # input untouched
    assert _msgs()[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_key_ignores_base64_formatting_only_bytes_matter() -> None:
    # Same bytes, different MIME header -> different string but identical decoded bytes.
    alt = [{"role": "user", "content": [{"type": "text", "text": "title?"},
            {"type": "image_url", "image_url": {
                "url": "data:image/x-png;base64," + base64.b64encode(PNG_A).decode()}}]}]
    assert _key(messages=alt) == _key()


def test_put_get_roundtrip_layout_and_no_base64(tmp_path: Path) -> None:
    c = LLMCache(tmp_path, "rw")
    k = _key()
    c.put(k, {"messages": _msgs()}, {"content": "{}"})
    p = tmp_path / k[:2] / f"{k}.json"
    assert p.is_file()
    assert "base64," not in p.read_text()
    entry = c.get(k)
    assert entry is not None
    assert entry["key"] == k and entry["response"] == {"content": "{}"}
    assert "created" in entry
    assert list(p.parent.glob("*.tmp")) == []  # atomic write leaves no temp files


def test_modes(tmp_path: Path) -> None:
    k = _key()
    LLMCache(tmp_path, "rw").put(k, {}, {"content": "v1"})

    ro = LLMCache(tmp_path, "ro")
    assert ro.get(k)["response"]["content"] == "v1"
    ro.put(k, {}, {"content": "ro-write"})
    assert ro.get(k)["response"]["content"] == "v1"  # ro never writes

    ref = LLMCache(tmp_path, "refresh")
    assert ref.get(k) is None  # refresh ignores hits
    ref.put(k, {}, {"content": "v2"})
    assert LLMCache(tmp_path, "rw").get(k)["response"]["content"] == "v2"  # overwritten

    off = LLMCache(tmp_path / "off", "off")
    off.put(k, {}, {"content": "x"})
    assert off.get(k) is None
    assert not (tmp_path / "off").exists()


def test_bad_mode_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        LLMCache(tmp_path, "readonly")


def test_corrupt_entry_is_a_miss(tmp_path: Path) -> None:
    c = LLMCache(tmp_path, "rw")
    k = _key()
    p = c.path(k)
    p.parent.mkdir(parents=True)
    p.write_text("{not json")
    assert c.get(k) is None


def test_cachemiss_is_exception() -> None:
    assert issubclass(CacheMiss, Exception)
    json.dumps(BASE)  # key material is JSON-serialisable


def test_cache_stress_concurrent_put_get(tmp_path) -> None:
    """PKG-43: 16 threads x 200 put/get over 20 overlapping keys on one cache."""
    import json as _json
    import threading

    from paperparse.llm.cache import LLMCache as _Cache

    cache = _Cache(tmp_path / "c", "rw")
    keys = [f"{k:02x}" + "ab" * 31 for k in range(20)]
    errors: list[BaseException] = []
    bad: list[object] = []

    def work(t: int) -> None:
        try:
            for i in range(200):
                key = keys[(t * 7 + i) % len(keys)]
                if i % 2:
                    cache.put(key, {"stage": "s", "t": t, "i": i},
                              {"content": "x" * (i % 50), "t": t, "i": i})
                else:
                    e = cache.get(key)
                    if e is not None and not (e.get("key") == key and "request" in e
                                              and "response" in e and "created" in e):
                        bad.append(e)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
    ts = [threading.Thread(target=work, args=(t,), daemon=True) for t in range(16)]
    for th in ts:
        th.start()
    for th in ts:
        th.join(60)
        assert not th.is_alive()
    assert not errors and not bad
    assert not list((tmp_path / "c").rglob("*.tmp"))
    files = list((tmp_path / "c").rglob("*.json"))
    assert len(files) == 20
    for f in files:
        assert _json.loads(f.read_text(encoding="utf-8"))["key"] == f.stem


# ---------------------------------------------------------------- PKG-72 failure records

def _req(png: bytes = PNG_A) -> dict:
    return {**BASE, "messages": _msgs(png)}


def test_put_failure_writes_record_without_base64(tmp_path: Path) -> None:
    c = LLMCache(tmp_path, "rw")
    c.put_failure("ab" * 32, _req(), "LLMTruncated", "cut", {"content": "{", "finish": "length"})
    e = c.get("ab" * 32)
    assert e["failure"] == {"type": "LLMTruncated", "message": "cut"}
    assert e["response"] == {"content": "{", "finish": "length"} and e["key"] == "ab" * 32
    raw = c.path("ab" * 32).read_text(encoding="utf-8")
    assert "base64" not in raw and base64.b64encode(PNG_A).decode() not in raw
    assert e["request"]["messages"] == normalize_messages(_msgs())
    c.put_failure("cd" * 32, _req(), "LLMContextOverflow", "too long")
    assert c.get("cd" * 32)["response"] is None


def test_put_failure_never_replaces_answer_and_answer_replaces_record(tmp_path: Path) -> None:
    c = LLMCache(tmp_path, "rw")
    c.put("ab" * 32, _req(), {"content": "ok"})
    c.put_failure("ab" * 32, _req(), "LLMBadOutput", "bad")
    e = c.get("ab" * 32)
    assert "failure" not in e and e["response"] == {"content": "ok"}
    c.put_failure("cd" * 32, _req(), "LLMBadOutput", "bad")
    c.put_failure("cd" * 32, _req(), "LLMTruncated", "cut again")   # record replaces record
    assert c.get("cd" * 32)["failure"]["type"] == "LLMTruncated"
    c.put("cd" * 32, _req(), {"content": "ok"})
    e = c.get("cd" * 32)
    assert "failure" not in e and e["response"] == {"content": "ok"}


@pytest.mark.parametrize("mode", ["ro", "off"])
def test_put_failure_not_written_when_not_writable(tmp_path: Path, mode: str) -> None:
    LLMCache(tmp_path, mode).put_failure("ab" * 32, _req(), "LLMBadOutput", "bad")
    assert not list(tmp_path.rglob("*.json"))
