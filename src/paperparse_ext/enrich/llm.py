"""A local OpenAI-compatible chat endpoint (vLLM or llama.cpp) for the enrich passes (PKG-177).

``ChatClient(base_url)`` accepts only local base URLs: the host must be ``localhost``, a loopback
address or a private address (10/8, 172.16/12, 192.168/16, fc00::/7); anything else (a hosted
API, a public address, any other host name — no name is resolved) raises ``NotLocal`` before a
request is made. No key is ever sent. The transport is ``corpus.embed.EndpointClient``'s
(``(url, body | None, key | None) -> (status, json)``); tests set ``TRANSPORT``.

Requests follow the model card of Qwen3.8-27B for the non-thinking mode: ``chat_template_kwargs:
{"enable_thinking": false}``; output is constrained with ``response_format: {type: json_schema}``
(both vLLM and llama-server accept it). Temperature and seed are the caller's (the passes use 0 and a
fixed seed; the card's suggested sampling for non-thinking mode is 0.7 / top-p 0.8, which would not
be reproducible).

Errors: HTTP 400 → ``InputRejected`` (this one input; never an endpoint failure, never retried);
HTTP 429 / 5xx / a broken connection → retried ``retries`` times (``Retry-After`` honoured up to
600 s), then ``LLMError`` (the caller counts it against the endpoint); a malformed response body
(no ``choices``, no string ``content``) → ``LLMError``; an answer that is not one JSON object or was
cut by ``max_tokens`` → ``BadOutput`` (carries the raw text, so the caller can ask once more).

``run_pool`` drives many items over many endpoints: ``threads`` worker threads per endpoint; an
``LLMError`` puts the item back and counts against its endpoint (3 in a row drop it; none left →
``ServiceDown``); every worker catches everything, records it and stops the pool; the main thread
re-raises the first error.
"""

from __future__ import annotations

import ipaddress
import json
import queue
import threading
import time
from urllib.parse import urlparse

__all__ = ["ChatClient", "LLMError", "InputRejected", "BadOutput", "NotLocal", "ServiceDown", "check_local",
           "run_pool", "TRANSPORT", "MAX_CONSECUTIVE_FAILURES"]

TRANSPORT = None  # tests: a fake ``(url, body | None, key | None) -> (status, json)``; None = HTTP
MAX_CONSECUTIVE_FAILURES = 3
MAX_RETRY_AFTER = 600.0
DEFAULT_TIMEOUT = 900.0  # a long prompt on a busy server can take minutes
_sleep = time.sleep  # tests replace it
_LOCAL_NAMES = {"localhost", "localhost.localdomain"}


class NotLocal(ValueError):
    """The base URL is not a local endpoint."""


class LLMError(RuntimeError):
    def __init__(self, message: str = "", status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status, self.retry_after = status, retry_after


class InputRejected(LLMError):
    """HTTP 400 for this input: an input error, not an endpoint failure."""


class BadOutput(Exception):
    """The model's answer is not usable (not JSON, not an object, cut by ``max_tokens``)."""

    def __init__(self, reason: str, raw: str = "", usage: dict | None = None):
        super().__init__(reason)
        self.reason, self.raw, self.usage = reason, raw, usage or {}


class ServiceDown(RuntimeError):
    """Every endpoint failed ``MAX_CONSECUTIVE_FAILURES`` requests in a row."""


def check_local(base_url: str) -> str:
    """``base_url`` without a trailing slash, or ``NotLocal``."""
    try:
        u = urlparse(str(base_url))
    except ValueError as e:
        raise NotLocal(f"not a URL: {base_url!r}") from e
    host = (u.hostname or "").lower()
    if u.scheme not in ("http", "https") or not host:
        raise NotLocal(f"not an http(s) URL: {base_url!r}")
    if host not in _LOCAL_NAMES:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            raise NotLocal(f"{base_url!r}: only local endpoints are allowed (localhost, a loopback or private "
                           f"address); host {host!r} is a name that is not resolved") from None
        if not (ip.is_loopback or (ip.is_private and not ip.is_link_local and not ip.is_unspecified)):
            raise NotLocal(f"{base_url!r}: {ip} is not a loopback or private address; hosted models are not used")
    return str(base_url).rstrip("/")


def _retry_after(resp) -> float | None:
    from ..corpus.embed import RETRY_AFTER_KEY
    v = resp.get(RETRY_AFTER_KEY) if isinstance(resp, dict) else None
    try:
        return min(MAX_RETRY_AFTER, max(0.0, float(v))) if v is not None else None
    except (TypeError, ValueError):
        return None


def _message(resp) -> str:
    e = resp.get("error") if isinstance(resp, dict) else None
    if isinstance(e, dict):
        return str(e.get("message") or "")[:300]
    return str(e or "")[:300]


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def parse_json_answer(text: str) -> dict:
    """The JSON object of an answer (a surrounding Markdown code fence is removed); ``ValueError``."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError(f"the answer is a JSON {type(obj).__name__}, not an object")
    return obj


class ChatClient:
    """``complete`` / ``complete_json`` against ``<base_url>/chat/completions`` of a local server."""

    def __init__(self, base_url: str, *, model: str | None = None, transport=None, timeout: float = DEFAULT_TIMEOUT,
                 retries: int = 2):
        self.base = check_local(base_url)  # before anything else: a hosted URL never gets a request
        from ..corpus.embed import EndpointClient
        self.model = model
        self.retries = max(0, int(retries))
        self._ep = EndpointClient(self.base, None, transport or TRANSPORT, timeout=timeout)

    def __repr__(self) -> str:
        return f"ChatClient(base={self.base!r}, model={self.model!r})"

    def get(self, path: str) -> tuple[int, dict]:
        from ..corpus.embed import EmbedError
        try:
            return self._ep.get(path)
        except EmbedError as e:
            raise LLMError(str(e)) from e

    def models(self) -> list[str]:
        """Model ids the server serves (``GET /models``); ``LLMError`` when it does not answer."""
        status, resp = self.get("models")
        if status != 200:
            raise LLMError(f"GET {self.base}/models: HTTP {status} {_message(resp)}", status)
        return [str(m.get("id")) for m in resp.get("data") or [] if isinstance(m, dict) and m.get("id")]

    def _post(self, body: dict) -> dict:
        from ..corpus.embed import EmbedError
        last: LLMError | None = None
        for attempt in range(self.retries + 1):
            try:
                status, resp = self._ep.post("chat/completions", body)
            except EmbedError as e:  # connection refused, timeout, broken exchange
                last = LLMError(f"{self.base}: {e}")
            else:
                if status == 200:
                    return resp
                if status == 400:
                    raise InputRejected(f"{self.base}: HTTP 400 {_message(resp)}", 400)
                last = LLMError(f"{self.base}: HTTP {status} {_message(resp)}", status, _retry_after(resp))
                if status not in (408, 409, 429) and status < 500:
                    raise last  # another 4xx: retrying the same request will not help
            if attempt < self.retries:
                _sleep(last.retry_after if last.retry_after is not None else min(30.0, 2.0 ** attempt))
        raise last  # type: ignore[misc]

    def complete(self, messages: list[dict], *, max_tokens: int, seed: int, temperature: float = 0.0,
                 schema: dict | None = None) -> tuple[str, dict, str]:
        """``(content, usage, finish_reason)``; usage = ``{tokens_in, tokens_out}`` (None when absent)."""
        body = {"messages": messages, "max_tokens": int(max_tokens), "temperature": float(temperature),
                "seed": int(seed), "chat_template_kwargs": {"enable_thinking": False}}
        if self.model:
            body["model"] = self.model
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "schema": schema, "strict": True}}
        resp = self._post(body)
        ch = resp.get("choices")
        if not isinstance(ch, list) or not ch or not isinstance(ch[0], dict):
            raise LLMError(f"{self.base}: response without choices")
        msg = ch[0].get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        if content is not None and not isinstance(content, str):
            raise LLMError(f"{self.base}: response content is not a string")
        u = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        usage = {"tokens_in": _int(u.get("prompt_tokens")), "tokens_out": _int(u.get("completion_tokens"))}
        return content or "", usage, str(ch[0].get("finish_reason") or "")

    def complete_json(self, messages: list[dict], schema: dict, max_tokens: int, seed: int,
                      temperature: float = 0.0) -> tuple[dict, dict]:
        """``(object, usage)``; ``BadOutput`` when the answer is cut, empty or not one JSON object."""
        text, usage, finish = self.complete(messages, max_tokens=max_tokens, seed=seed, temperature=temperature,
                                            schema=schema)
        if finish == "length":
            raise BadOutput(f"the answer was cut at max_tokens={max_tokens}", text, usage)
        if not text.strip():
            raise BadOutput("empty answer", text, usage)
        try:
            return parse_json_answer(text), usage
        except ValueError as e:
            raise BadOutput(f"not a JSON object: {e}", text, usage) from None


# --- the pool -----------------------------------------------------------------------------------

class Endpoint:
    def __init__(self, client: ChatClient):
        self.client = client
        self.url = client.base
        self.fails = 0
        self.dropped = False
        self.items = 0
        self.busy = 0.0
        self.last_error = ""

    def info(self, seconds: float) -> dict:
        return {"url": self.url, "items": self.items, "busy_seconds": round(self.busy, 3), "dropped": self.dropped,
                "items_per_minute": round(self.items * 60.0 / seconds, 3) if seconds > 0 else None,
                "last_error": self.last_error or None}


def run_pool(endpoints: list[Endpoint], items: list, threads: int, fn, on_result, log=None) -> None:
    """``fn(client, item) -> result`` for every item; ``on_result(item, result, endpoint)`` is called
    under the pool's lock. ``LLMError`` from ``fn``: the item goes back to the queue and counts
    against its endpoint. Anything else stops the pool and is re-raised here."""
    work: queue.Queue = queue.Queue()
    for it in items:
        work.put(it)
    lock = threading.Lock()
    pending = [len(items)]
    errors: list[BaseException] = []
    stop = threading.Event()
    if not items:
        return

    def worker(ep: Endpoint):
        try:
            while not stop.is_set() and not ep.dropped:
                try:
                    it = work.get(timeout=0.05)
                except queue.Empty:
                    with lock:
                        if pending[0] == 0:
                            return
                    continue
                t0 = time.monotonic()
                try:
                    res = fn(ep.client, it)
                except LLMError as e:
                    work.put(it)
                    with lock:
                        ep.fails += 1
                        ep.last_error = str(e)[:300]
                        if ep.fails >= MAX_CONSECUTIVE_FAILURES and not ep.dropped:
                            ep.dropped = True
                            if log:
                                log(f"endpoint {ep.url} dropped after {ep.fails} failed requests in a row: "
                                    f"{ep.last_error}")
                    continue
                with lock:
                    ep.fails = 0
                    ep.items += 1
                    ep.busy += time.monotonic() - t0
                    on_result(it, res, ep)
                    pending[0] -= 1
                    if pending[0] == 0:
                        stop.set()
        except BaseException as e:  # noqa: BLE001 - recorded, re-raised by the main thread
            with lock:
                errors.append(e)
            stop.set()

    ths = [threading.Thread(target=worker, args=(ep,), daemon=True, name=f"llm-{i}-{j}")
           for i, ep in enumerate(endpoints) for j in range(max(1, int(threads)))]
    for t in ths:
        t.start()
    while any(t.is_alive() for t in ths):
        for t in ths:
            t.join(timeout=0.2)
        with lock:
            if all(ep.dropped for ep in endpoints) and pending[0] > 0:
                stop.set()
    if errors:
        raise errors[0]
    if pending[0] > 0:
        raise ServiceDown("every endpoint failed 3 requests in a row; finished work is kept. Last errors: "
                          f"{[ep.last_error for ep in endpoints]}")
