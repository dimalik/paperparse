"""Small chat client for the local Qwen server (llama.cpp, :9931): thinking off, JSON-schema output.

The request shape follows ``swapcheck.check_think_off_json`` / ``findbench.judge._body``. The
transport is injectable (``Callable[[dict], dict]``) so tests run without a server.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Callable

__all__ = ["QWEN_BASE", "Qwen", "http_transport", "healthy", "model_id"]

QWEN_BASE = "http://localhost:9931"
Transport = Callable[[dict], dict]


def http_transport(body: dict, url: str = QWEN_BASE + "/v1/chat/completions", timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(path: str, timeout: float = 3) -> dict:
    with urllib.request.urlopen(QWEN_BASE + path, timeout=timeout) as r:
        return json.loads(r.read())


def healthy() -> bool:
    try:
        return _get("/health").get("status") == "ok"
    except (OSError, ValueError):
        return False


def model_id() -> str:
    try:
        data = _get("/v1/models").get("data") or []
        if data:
            return data[0]["id"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        return _get("/props").get("model_alias") or "unknown"
    except (OSError, ValueError):
        return "unknown"


class Qwen:
    """``chat_json(prompt, schema, max_tokens) -> dict``; counts calls."""

    def __init__(self, transport: Transport | None = None, *, temperature: float = 0.7, seed: int = 0):
        self.send = transport or http_transport
        self.temperature = temperature
        self.seed = seed
        self.calls = 0

    def body(self, prompt: str, schema: dict, max_tokens: int, temperature: float | None = None) -> dict:
        return {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                "temperature": self.temperature if temperature is None else temperature,
                "top_p": 0.95, "top_k": 20, "seed": self.seed, "cache_prompt": False,
                "reasoning_format": "deepseek", "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}}

    def chat_json(self, prompt: str, schema: dict, max_tokens: int = 256, *,
                  temperature: float | None = None) -> dict:
        self.calls += 1
        resp = self.send(self.body(prompt, schema, max_tokens, temperature))
        content = resp["choices"][0]["message"]["content"]
        out = json.loads(content)
        if not isinstance(out, dict):
            raise ValueError("expected a JSON object")
        for k in schema.get("required") or []:
            if k not in out:
                raise ValueError(f"missing key {k!r}")
        return out
