"""Test helpers for the LLM layer (no real model, no network beyond 127.0.0.1).

* `Stub` — a llama.cpp-like HTTP server (``/v1/chat/completions``, ``/health``,
  ``/props``); a fixed ``reply`` or a per-request ``respond`` callable, an optional gate
  that holds every request, and in-flight tracking.
* `schema_responder` — a FakeLLM responder that is a pure function of the request: the
  answer is generated from the request's JSON schema, seeded by the sha256 of the
  normalized request, after a hash-derived 0–5 ms sleep (so completion order differs
  from submission order when calls run concurrently).
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from paperparse.llm.cache import canonical_json, normalize_messages


def completion(content: str, finish: str = "stop", prompt_tokens: int = 11,
               completion_tokens: int = 7) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content,
                                 "reasoning_content": "hmm"}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
        "timings": {"predicted_per_second": 85.0},
    }


class Stub:
    """Mimics llama.cpp's /v1/chat/completions. Set ``reply`` to (status, payload), or
    ``respond`` to ``f(request_body) -> (status, payload)``. When ``gate`` is set, every
    POST waits for it (``waiting`` counts those waiting). ``max_inflight`` is the largest
    number of POSTs handled at once. ``props`` is served on GET /props (404 if None)."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.reply: tuple[int, object] = (200, completion('{"title": "Attention"}'))
        self.respond: Callable[[dict], tuple[int, object]] | None = None
        self.gate: threading.Event | None = None
        self.delay = 0.0
        self.props: dict | None = None
        self.lock = threading.Lock()
        self.inflight = 0
        self.max_inflight = 0
        self.waiting = 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n))
                with stub.lock:
                    stub.requests.append(body)
                    stub.inflight += 1
                    stub.max_inflight = max(stub.max_inflight, stub.inflight)
                try:
                    if stub.gate is not None:
                        with stub.lock:
                            stub.waiting += 1
                        stub.gate.wait(10)
                    if stub.delay:
                        time.sleep(stub.delay)
                    status, payload = (stub.respond(body) if stub.respond is not None
                                       else stub.reply)
                finally:
                    with stub.lock:
                        stub.inflight -= 1
                data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/props" and stub.props is not None:
                    data = json.dumps(stub.props).encode()
                    self.send_response(200)
                else:
                    data = b"{}"
                    self.send_response(200 if self.path == "/health" else 404)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def close(self) -> None:
        if self.gate is not None:
            self.gate.set()
        self.server.shutdown()
        self.server.server_close()


# ---------------------------------------------------------------- schema responder

def request_seed(messages: list[dict], kw: dict) -> int:
    """sha256 of the normalized request (messages + every chat keyword)."""
    material = canonical_json({"messages": normalize_messages(messages), **kw})
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")


def _gen(schema: Any, rng: random.Random, depth: int = 0) -> Any:
    if not isinstance(schema, dict):
        return None
    if "anyOf" in schema:
        return _gen(rng.choice(schema["anyOf"]), rng, depth)
    if "enum" in schema:
        return rng.choice(schema["enum"])
    t = schema.get("type")
    if isinstance(t, list):
        t = rng.choice(t)
    if t == "object":
        props = schema.get("properties", {})
        req = set(schema.get("required", []))
        if {"n_rows", "n_cols", "cells"} <= set(props):  # a consistent table grid
            nr, nc = rng.randint(1, 4), rng.randint(1, 3)
            out = {k: _gen(v, rng, depth + 1) for k, v in props.items()
                   if k in req and k not in ("n_rows", "n_cols", "cells", "header_rows")}
            out.update(n_rows=nr, n_cols=nc, header_rows=rng.randint(0, 1),
                       cells=[{"r": r, "c": c, "rs": 1, "cs": 1,
                               "text": f"v{rng.randint(0, 99)}"}
                              for r in range(nr) for c in range(nc)])
            return out
        return {k: _gen(v, rng, depth + 1) for k, v in props.items()
                if k in req or rng.random() < 0.5}
    if t == "array":
        items = schema.get("items", {})
        lo, hi = schema.get("minItems", 0), schema.get("maxItems")
        id_enum = (items.get("properties", {}).get("id", {}).get("enum")
                   if isinstance(items, dict) and items.get("type") == "object" else None)
        if id_enum:  # one item per id (a layout-like answer), occasionally one dropped
            ids = list(id_enum)
            if len(ids) > 3 and rng.random() < 0.3:
                ids.pop(rng.randrange(len(ids)))
            out = []
            for i in ids:
                d = _gen(items, rng, depth + 1)
                d["id"] = i
                out.append(d)
            return out
        if isinstance(items, dict) and "enum" in items:  # ids: a permutation of a subset
            vals = list(items["enum"])
            rng.shuffle(vals)
            if rng.random() < 0.5:
                vals = vals[:rng.randint(0, len(vals))]
            return vals
        n = rng.randint(lo, hi if hi is not None else max(lo, 3 if depth < 3 else lo))
        return [_gen(items, rng, depth + 1) for _ in range(n)]
    if t == "string":
        return f"w{rng.randint(0, 9999)}"
    if t == "integer":
        lo = schema.get("minimum", 0)
        return rng.randint(lo, schema.get("maximum", lo + 1000 if lo == 0 else lo + 5))
    if t == "number":
        return round(rng.random(), 3)
    if t == "boolean":
        return rng.random() < 0.5
    if t == "null":
        return None
    return None


def schema_answer(messages: list[dict], kw: dict) -> Any:
    rng = random.Random(request_seed(messages, kw))
    schema = kw.get("json_schema")
    if schema is None:
        return f"text answer {rng.randint(0, 9999)}"
    out = _gen(schema, rng)
    return out if isinstance(out, dict) else json.dumps(out)  # FakeLLM: dict or str


def schema_responder(*, sleep: bool = True,
                     override: Callable[[list[dict], dict], Any] | None = None
                     ) -> Callable[..., Any]:
    """A pure FakeLLM responder; `override(messages, kw)` may return a reply (an answer
    or an exception instance) instead of the generated one (None: generated)."""

    def responder(messages: list[dict], **kw: Any) -> Any:
        if sleep:
            time.sleep((request_seed(messages, kw) % 6) / 1000.0)
        if override is not None:
            r = override(messages, kw)
            if r is not None:
                return r
        return schema_answer(messages, kw)

    return responder
