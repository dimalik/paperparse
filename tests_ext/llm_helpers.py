"""A fake local OpenAI-compatible chat endpoint (vLLM / llama-server) for the enrich pass tests.

The meta answer is built from the request's own input lines (``[b:<id>] text``), so its quotes are
verbatim and ground; the context answer is one short sentence. ``garbage_if(user_text)`` makes a
request answer non-JSON text; ``status`` / ``fail_if`` give HTTP errors.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
from pathlib import Path

LOCK_VERSION = json.loads((Path(__file__).resolve().parents[1] / "serve" / "vllm.lock").read_text())["vllm"]
SERVED = "Qwen/Qwen3.8-27B"
URL = "http://127.0.0.1:8400/v1"
_LINE = re.compile(r"^\[(b:[^\]]+)\] (?:#+ )?(.*)$")


def input_lines(user: str) -> list[tuple[str, str]]:
    out = []
    for ln in user.split("\n"):
        m = _LINE.match(ln)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def good_meta(user: str, *, quote_ok: bool = True) -> dict:
    lines = input_lines(user)
    bid, text = lines[1] if len(lines) > 1 else lines[0]
    q = " ".join(text.split()[:6])
    ev = [{"id": bid, "quote": q if quote_ok else "words that are not in the line"}]
    return {"summary": {"tldr": {"text": "Widgets are studied.", "evidence": ev},
                        "problem": {"text": "Widgets matter.", "evidence": ev}},
            "keywords": [{"term": "widgets"}, {"term": "widget analysis"}, {"term": "WA"}],
            "meta": {"tasks": [{"name": "widget study", "evidence": ev}], "datasets": [], "methods": [],
                     "metrics": [], "model_families": [], "contributions": [], "limitations": [],
                     "languages": [{"name": "English", "code": "en", "evidence": ev}],
                     "paper_type": "analysis", "code_urls": []}}


class FakeChat:
    """``(url, body | None, key | None) -> (status, json)``; records every call."""

    def __init__(self, *, served: str = SERVED, version: str | None = LOCK_VERSION, answer=None, garbage_if=None,
                 status: int = 200, fail_if=None, reject_if=None, cut_if=None, during=None, max_model_len=None,
                 reject_message: str = "prompt too long"):
        self.served, self.version = served, version
        self.answer = answer  # (user text, n-th attempt) -> dict | str
        self.garbage_if = garbage_if
        self.status = status
        self.fail_if = fail_if  # user text -> True: HTTP 503
        self.reject_if = reject_if  # user text -> True: HTTP 400
        self.cut_if = cut_if  # (user text, body) -> True: the answer is cut (finish_reason "length")
        self.during = during  # (user text, body) -> None: called while a request is answered
        self.max_model_len = max_model_len
        self.reject_message = reject_message
        self.calls: list = []
        self.lock = threading.Lock()

    @property
    def chat_calls(self):
        return [c for c in self.calls if c[0].endswith("/chat/completions")]

    def __call__(self, url, body, key):
        assert key is None, "a local endpoint never gets a key"
        with self.lock:
            self.calls.append((url, body, key))
        if body is None:
            if url.endswith("/version"):
                return (200, {"version": self.version}) if self.version else (404, {})
            if url.endswith("/models"):
                m = {"id": self.served, "object": "model"}
                if self.max_model_len:
                    m["max_model_len"] = self.max_model_len
                return 200, {"object": "list", "data": [m]}
            return 404, {}
        user = body["messages"][1]["content"]
        attempt = sum(1 for m in body["messages"] if m["role"] == "user")
        if self.fail_if is not None and self.fail_if(user):
            return 503, {"error": {"message": "overloaded"}}
        if self.reject_if is not None and self.reject_if(user):
            return 400, {"error": {"message": self.reject_message}}
        if self.during is not None:
            self.during(user, body)
        if self.status != 200:
            return self.status, {"error": {"message": f"HTTP {self.status}"}}
        if "situates" in body["messages"][0]["content"]:
            sec = re.search(r"^Section: (.*)$", user, re.M).group(1)
            content = f"This chunk belongs to the part {sec} of the paper."
        elif user == "ping" and body.get("max_tokens") == 1:  # the pool's probe (``ChatClient.probe``)
            content = "ok"
        elif self.garbage_if is not None and self.garbage_if(user):
            content = "Sure! Here are the keywords: widgets, gadgets"
        else:
            a = self.answer(user, attempt) if self.answer else good_meta(user)
            content = a if isinstance(a, str) else json.dumps(a)
        finish = "length" if (self.cut_if is not None and self.cut_if(user, body)) else "stop"
        if finish == "length":
            content = content[: len(content) // 2]
        return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                  "finish_reason": finish}],
                     "usage": {"prompt_tokens": len(user) // 4, "completion_tokens": len(content) // 4}}


@contextlib.contextmanager
def fake_llm(fake: FakeChat):
    from paperparse_ext.enrich import llm
    old = llm.TRANSPORT
    llm.TRANSPORT = fake
    try:
        yield fake
    finally:
        llm.TRANSPORT = old
