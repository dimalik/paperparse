"""A local OpenAI-compatible chat endpoint (vLLM or llama.cpp) for the enrich passes (PKG-177).

Local only. ``check_local(base_url)`` accepts ``http(s)://`` URLs whose host is ``localhost`` or an
IP address (an IPv4-mapped IPv6 address is unmapped first) in the allow-list ``ALLOWED_NETWORKS``:
127.0.0.0/8, ::1, 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, fc00::/7. No host name other than
``localhost`` is accepted (nothing is resolved); user info, a query, a fragment, a backslash or
percent-encoding in the host are refused; surrounding whitespace is stripped. ``ChatClient`` checks
before anything else, so a refused URL never gets a request. Requests go through this module's own
opener: no proxy (``http_proxy`` and friends are ignored), no redirect (a 3xx answer is an error).
No key is ever sent. Tests replace the transport (``TRANSPORT``: ``(url, body | None, key) ->
(status, json)``).

Requests follow the model card of Qwen3.8-27B for the non-thinking mode (``chat_template_kwargs:
{"enable_thinking": false}``) and constrain the answer with ``response_format: json_schema``.
Sampling is the caller's: ``temperature`` and ``seed``, plus an optional ``sampling`` dict
(``top_p``, ``top_k``, ``min_p``, ``presence_penalty``) sent as given.

Errors: HTTP 400 → ``InputRejected`` (this input only; never an endpoint failure, never retried; its
``server_message`` is the server's own message, without the endpoint URL, so equal refusals compare
equal across endpoints);
HTTP 408 / 409 / 429 / 5xx / a broken connection / a refused redirect → retried ``retries`` times
(``Retry-After`` honoured up to 600 s), then ``LLMError``; another 4xx → ``LLMError`` at once; a
malformed body → ``LLMError``; an answer that is cut by ``max_tokens``, empty, holds a think tag, or
is not one JSON object → ``BadOutput`` (with the raw text and the usage).

``run_pool(endpoints, items, threads, fn, on_result, on_fail=…)``: ``threads`` workers per endpoint.
``LLMError`` from ``fn`` puts the item back; an item gets at most ``MAX_ITEM_ATTEMPTS`` (3)
attempts across endpoints, then ``on_fail(item, "endpoint_error", message)``. When an endpoint has
failed ``MAX_CONSECUTIVE_FAILURES`` (3) *distinct* items in a row, or an item has failed its last
attempt on it, it is probed first
(``ChatClient.probe``: ``GET /models`` and a one-token chat request; its other workers wait): when the
probe answers, the endpoint stays and the failures stay counted against the items (poisoned items
reach their 3 attempts and become ``endpoint_error``; they never stop the run); when it does not, the
endpoint is dropped (that last attempt and failures of its in-flight items are then not counted, so a
dead endpoint never uses up an item, and dead endpoints always end in ``ServiceDown``) and probed again every
``REPROBE_SECONDS`` (60) while others keep working; every endpoint dropped at once → ``ServiceDown``.
Every worker catches everything, records it and stops the pool; the main thread re-raises the first error.
On any exit (also Ctrl-C) the pool sets ``stop`` in ``finally`` and joins its workers for at most
``JOIN_SECONDS``; a result that arrives after ``stop`` is dropped, so the caller's books are written
after the workers end.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

__all__ = ["ChatClient", "LLMError", "InputRejected", "BadOutput", "NotLocal", "ServiceDown", "ConfigError",
           "check_local", "run_pool", "Endpoint", "TRANSPORT", "ALLOWED_NETWORKS", "MAX_CONSECUTIVE_FAILURES",
           "MAX_ITEM_ATTEMPTS", "REPROBE_SECONDS", "JOIN_SECONDS", "local_opener", "THINK_TAGS"]

TRANSPORT = None  # tests: a fake ``(url, body | None, key | None) -> (status, json)``; None = HTTP
MAX_CONSECUTIVE_FAILURES = 3
MAX_ITEM_ATTEMPTS = 3
REPROBE_SECONDS = 60.0
JOIN_SECONDS = 30.0
MAX_RETRY_AFTER = 600.0
DEFAULT_TIMEOUT = 900.0  # a long prompt on a busy server can take minutes
RETRY_AFTER_KEY = "_retry_after"
THINK_TAGS = ("<think>", "</think>")
ALLOWED_NETWORKS = tuple(ipaddress.ip_network(n) for n in
                         ("127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))
_sleep = time.sleep  # tests replace it
_now = time.monotonic  # tests replace it


class NotLocal(ValueError):
    """The base URL is not a local endpoint."""


class LLMError(RuntimeError):
    def __init__(self, message: str = "", status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status, self.retry_after = status, retry_after


class InputRejected(LLMError):
    """HTTP 400 for this input: an input error, not an endpoint failure. ``server_message``: the
    server's message alone (no endpoint URL), for comparing refusals across endpoints."""

    def __init__(self, message: str = "", status: int | None = None, retry_after: float | None = None,
                 server_message: str = ""):
        super().__init__(message, status, retry_after)
        self.server_message = server_message


class BadOutput(Exception):
    """The model's answer is not usable (cut by ``max_tokens``, empty, a think tag, not a JSON object)."""

    def __init__(self, reason: str, raw: str = "", usage: dict | None = None, cut: bool = False):
        super().__init__(reason)
        self.reason, self.raw, self.usage, self.cut = reason, raw, usage or {}, cut


class ServiceDown(RuntimeError):
    """Every endpoint failed ``MAX_CONSECUTIVE_FAILURES`` distinct requests in a row."""


class ConfigError(RuntimeError):
    """A systematic failure (e.g. the first K answers all the same HTTP 400): a configuration problem."""


# --- the local-only guard -----------------------------------------------------------------------

def check_local(base_url: str) -> str:
    """``base_url`` (stripped, no trailing slash) when it names a local endpoint, else ``NotLocal``."""
    raw = str(base_url if base_url is not None else "").strip()
    if not raw or "\\" in raw or any(ord(c) < 33 for c in raw):
        raise NotLocal(f"not a plain URL: {base_url!r}")
    try:
        u = urlsplit(raw)
        port = u.port  # ValueError on a bad port
    except ValueError as e:
        raise NotLocal(f"not a URL: {base_url!r} ({e})") from None
    if u.scheme not in ("http", "https"):
        raise NotLocal(f"not an http(s) URL: {base_url!r}")
    if u.query or u.fragment or "?" in raw or "#" in raw:
        raise NotLocal(f"{base_url!r}: a base URL has no query or fragment")
    if "@" in u.netloc or u.username is not None or u.password is not None:
        raise NotLocal(f"{base_url!r}: user info in a base URL is not allowed")
    host = (u.hostname or "").lower()
    if not host or "%" in u.netloc:
        raise NotLocal(f"{base_url!r}: no plain host")
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            raise NotLocal(f"{base_url!r}: only localhost or an address of {[str(n) for n in ALLOWED_NETWORKS]} "
                           f"is allowed; host {host!r} is a name, which is not resolved") from None
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not any(ip in n for n in ALLOWED_NETWORKS if n.version == ip.version):
            raise NotLocal(f"{base_url!r}: {ip} is not in the local allow-list {[str(n) for n in ALLOWED_NETWORKS]}; "
                           f"hosted models are not used")
    del port
    return raw.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.URLError(f"HTTP {code} redirect to {newurl!r} refused (local endpoints never redirect)")


def local_opener() -> urllib.request.OpenerDirector:
    """No proxy, no redirect."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


_OPENER = local_opener()


def _http(url: str, body: dict | None, key, timeout: float = DEFAULT_TIMEOUT) -> tuple[int, dict]:
    """POST ``body`` as JSON (``None``: GET) through ``_OPENER``; ``(status, json object)``; a
    ``Retry-After`` header of an error answer under ``RETRY_AFTER_KEY``. ``OSError`` when the exchange breaks."""
    assert key is None, "a local endpoint never gets a key"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        try:
            with _OPENER.open(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                out = json.loads(e.read() or b"{}")
            except ValueError:
                out = {}
            out = out if isinstance(out, dict) else {}
            ra = e.headers.get("Retry-After") if e.headers is not None else None
            if ra is not None:
                out[RETRY_AFTER_KEY] = ra
            return e.code, out
    except http.client.HTTPException as e:
        raise OSError(f"{type(e).__name__}: {e}") from e


def _retry_after(resp) -> float | None:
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
        self.base = check_local(base_url)  # before anything else: a refused URL never gets a request
        self.model = model
        self.retries = max(0, int(retries))
        self.timeout = timeout
        self._transport = transport or TRANSPORT

    def __repr__(self) -> str:
        return f"ChatClient(base={self.base!r}, model={self.model!r})"

    def _do(self, path: str, body: dict | None) -> tuple[int, dict]:
        url = f"{self.base}/{path.lstrip('/')}"
        try:
            if self._transport is not None:
                status, resp = self._transport(url, body, None)
            else:
                status, resp = _http(url, body, None, self.timeout)
        except (OSError, ValueError, http.client.HTTPException) as e:
            raise LLMError(f"{self.base}: request failed: {type(e).__name__}: {e}") from e
        return status, resp if isinstance(resp, dict) else {"_not_an_object": resp}

    def get(self, path: str) -> tuple[int, dict]:
        return self._do(path, None)

    def models(self) -> list[str]:
        """Model ids the server serves (``GET /models``); ``LLMError`` when it does not answer."""
        return [str(m.get("id")) for m in self.models_info() if m.get("id")]

    def models_info(self) -> list[dict]:
        """The ``data`` entries of ``GET /models`` (vLLM adds ``max_model_len``)."""
        status, resp = self.get("models")
        if status != 200:
            raise LLMError(f"GET {self.base}/models: HTTP {status} {_message(resp)}", status)
        return [m for m in resp.get("data") or [] if isinstance(m, dict)]

    def probe(self) -> bool:
        """Does the endpoint answer? ``GET /models`` and a one-token chat request (no retry); an HTTP 400
        to the chat request still counts as an answer."""
        body = {"messages": [{"role": "system", "content": "Answer with one word."},
                             {"role": "user", "content": "ping"}],
                "max_tokens": 1, "temperature": 0.0, "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}
        if self.model:
            body["model"] = self.model
        try:
            self.models_info()
            status, _ = self._do("chat/completions", body)
        except LLMError:
            return False
        return status in (200, 400)

    def _post(self, body: dict) -> dict:
        last: LLMError | None = None
        for attempt in range(self.retries + 1):
            try:
                status, resp = self._do("chat/completions", body)
            except LLMError as e:  # connection refused, timeout, broken exchange, refused redirect
                last = e
            else:
                if status == 200:
                    return resp
                if status == 400:
                    m = _message(resp)
                    raise InputRejected(f"{self.base}: HTTP 400 {m}", 400, server_message=f"HTTP 400 {m}")
                last = LLMError(f"{self.base}: HTTP {status} {_message(resp)}", status, _retry_after(resp))
                if status not in (408, 409, 429) and status < 500:
                    raise last  # another 4xx (or a 3xx): retrying the same request will not help
            if attempt < self.retries:
                _sleep(last.retry_after if last.retry_after is not None else min(30.0, 2.0 ** attempt))
        raise last  # type: ignore[misc]

    def complete(self, messages: list[dict], *, max_tokens: int, seed: int, temperature: float = 0.0,
                 schema: dict | None = None, sampling: dict | None = None) -> tuple[str, dict, str]:
        """``(content, usage, finish_reason)``; usage = ``{tokens_in, tokens_out}`` (None when absent)."""
        body = {"messages": messages, "max_tokens": int(max_tokens), "temperature": float(temperature),
                "seed": int(seed), "chat_template_kwargs": {"enable_thinking": False}}
        for k, v in (sampling or {}).items():
            body[k] = v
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
                      temperature: float = 0.0, sampling: dict | None = None) -> tuple[dict, dict]:
        """``(object, usage)``; ``BadOutput`` when the answer is cut, empty, holds a think tag or is not
        one JSON object."""
        text, usage, finish = self.complete(messages, max_tokens=max_tokens, seed=seed, temperature=temperature,
                                            schema=schema, sampling=sampling)
        if finish == "length":
            raise BadOutput(f"the answer was cut at max_tokens={max_tokens}", text, usage, cut=True)
        if not text.strip():
            raise BadOutput("empty answer", text, usage)
        if any(t in text for t in THINK_TAGS):
            raise BadOutput("the answer holds a think tag (thinking mode leaked)", text, usage)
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
        self.failed_items: set = set()  # distinct items failed in a row
        self.dropped = False
        self.probing = False  # a worker is probing it; its other workers wait
        self.dropped_at = 0.0
        self.reprobes = 0
        self.probes_kept = 0  # probes at the threshold that found it answering (poisoned items, not the endpoint)
        self.items = 0
        self.busy = 0.0
        self.last_error = ""

    def info(self, seconds: float) -> dict:
        return {"url": self.url, "items": self.items, "busy_seconds": round(self.busy, 3), "dropped": self.dropped,
                "items_per_minute": round(self.items * 60.0 / seconds, 3) if seconds > 0 else None,
                "reprobes": self.reprobes, "probes_kept": self.probes_kept, "last_error": self.last_error or None}


def run_pool(endpoints: list[Endpoint], items: list, threads: int, fn, on_result, log=None, on_fail=None,
             stop: threading.Event | None = None, key=None) -> None:
    """``fn(client, item) -> result`` for every item. ``on_result(item, result, endpoint)`` and
    ``on_fail(item, code, message)`` are called under the pool's lock and never after ``stop`` is set.
    ``key(item)`` identifies an item (default ``id``)."""
    if not items:
        return
    stop = stop if stop is not None else threading.Event()
    key = key or id
    work: queue.Queue = queue.Queue()
    for it in items:
        work.put(it)
    lock = threading.Lock()
    pending = [len(items)]
    attempts: dict = {}
    errors: list[BaseException] = []

    def finish_one():
        pending[0] -= 1
        if pending[0] == 0:
            stop.set()

    def reprobe(ep: Endpoint) -> None:
        if _now() - ep.dropped_at < REPROBE_SECONDS:
            stop.wait(0.2)
            return
        if not ep.client.probe():
            ep.dropped_at = _now()
            return
        with lock:
            ep.dropped, ep.fails, ep.failed_items = False, 0, set()
            ep.reprobes += 1
        if log:
            log(f"endpoint {ep.url} answers again; back in the pool")

    def worker(ep: Endpoint):
        try:
            while not stop.is_set():
                if ep.dropped:
                    reprobe(ep)
                    continue
                if ep.probing:
                    stop.wait(0.05)
                    continue
                try:
                    it = work.get(timeout=0.05)
                except queue.Empty:
                    continue
                t0 = _now()
                try:
                    res = fn(ep.client, it)
                except LLMError as e:
                    with lock:
                        if stop.is_set():
                            return
                        k = key(it)
                        ep.last_error = str(e)[:300]
                        if ep.dropped or ep.probing:  # possibly the endpoint's fault: not counted against the item
                            work.put(it)
                            continue
                        attempts[k] = attempts.get(k, 0) + 1
                        if k not in ep.failed_items:
                            ep.failed_items.add(k)
                            ep.fails += 1
                        # an item's last attempt is settled only after a probe: a dead endpoint never uses it up
                        last = attempts[k] >= MAX_ITEM_ATTEMPTS
                        threshold = ep.fails >= MAX_CONSECUTIVE_FAILURES
                        if not last:
                            work.put(it)
                        if last or threshold:
                            ep.probing = True
                        else:
                            continue
                    answers = ep.client.probe()  # outside the lock
                    msg = ""
                    with lock:
                        ep.probing = False
                        if stop.is_set():
                            return  # the pool is stopping: nothing more is booked
                        if answers:  # the item is poisoned, not the endpoint: it stays
                            if threshold:
                                ep.fails, ep.failed_items = 0, set()
                                msg = (f"endpoint {ep.url}: {MAX_CONSECUTIVE_FAILURES} distinct failed requests in a "
                                       f"row, but it answers a probe; kept (the failures count against the items)")
                            ep.probes_kept += 1
                            if last:
                                if on_fail is not None:
                                    on_fail(it, "endpoint_error", str(e)[:500])
                                finish_one()
                        else:
                            ep.dropped, ep.dropped_at = True, _now()
                            msg = (f"endpoint {ep.url} dropped after {ep.fails} distinct failed requests in a row "
                                   f"and a failed probe: {ep.last_error}; re-probed every {REPROBE_SECONDS:g} s")
                            if last:  # the endpoint's fault: this attempt is not counted
                                attempts[k] -= 1
                                work.put(it)
                    if log and msg:
                        log(msg)
                    continue
                with lock:
                    if stop.is_set():
                        return  # the pool is stopping: a late result is dropped
                    ep.fails, ep.failed_items = 0, set()
                    ep.items += 1
                    ep.busy += _now() - t0
                    on_result(it, res, ep)
                    finish_one()
        except BaseException as e:  # noqa: BLE001 - recorded, re-raised by the main thread
            with lock:
                errors.append(e)
            stop.set()

    ths = [threading.Thread(target=worker, args=(ep,), daemon=True, name=f"llm-{i}-{j}")
           for i, ep in enumerate(endpoints) for j in range(max(1, int(threads)))]
    down = False
    try:
        for t in ths:  # inside the try: an interrupt while starting also stops what has started
            t.start()
        while any(t.is_alive() for t in ths):
            for t in ths:
                t.join(timeout=0.2)
            with lock:
                if all(ep.dropped for ep in endpoints) and pending[0] > 0 and not stop.is_set():
                    down = True
                    stop.set()
    finally:
        stop.set()
        deadline = time.monotonic() + JOIN_SECONDS
        for t in ths:
            if t.ident is not None:
                t.join(timeout=max(0.0, deadline - time.monotonic()))
    if errors:
        raise errors[0]
    if down or pending[0] > 0:
        raise ServiceDown("every endpoint failed 3 distinct requests in a row and did not answer a probe; finished "
                          "work is kept. Last errors: "
                          f"{[ep.last_error for ep in endpoints]}")
