"""Cached client for the local llama.cpp server (OpenAI-compatible; stdlib only).

See design §13 and docs/CONCURRENCY.md. Requests are issued one at a time unless
``max_concurrency > 1``: then stages may ``prefetch`` the requests they will make, pool
threads send them (at most ``max_concurrency`` in flight per server, shared by every
client of the same ``base_url`` in the process), and the serial ``chat`` call joins the
prefetched outcome by cache key ("prefetch + serial replay"). Stats are recorded where a
result is consumed, so per-stage stats equal those of a serial run.
"""
from __future__ import annotations

import base64
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from .cache import CacheMiss, LLMCache, key_material, make_key
from .concurrency import ChatRequest, Limiter, Prefetching, shared_limiter
from .schema_check import validate


class LLMError(RuntimeError):
    """Any failure talking to the LLM server (HTTP errors included)."""


class LLMUnavailable(LLMError):
    """Connection refused / timed out (after one retry)."""


class LLMBadOutput(LLMError):
    """The model answered but the output is unusable (truncated, invalid JSON, or not
    matching the request's JSON Schema)."""


class LLMTruncated(LLMBadOutput):
    """A json_schema answer cut at ``finish_reason=length`` at its ``max_tokens`` (a cut
    before ``max_tokens`` is an `LLMContextOverflow`). At temperature 0 the identical
    request is cut at the same place; a caller may retry with a larger budget."""


class LLMContextOverflow(LLMBadOutput):
    """The request did not fit the server's context slot: an HTTP 4xx naming the context
    size, or a json_schema answer cut at ``finish_reason=length`` before ``max_tokens``.
    Counted as a failed attempt and in the stage's ``context_overflows``. Like every
    `LLMBadOutput` after the server was reached, it is stored as a failure record that only
    a ``ro`` cache reads (re-raised, nothing counted); ``rw`` re-issues the request."""

_OVERFLOW_PHRASES = ("exceed_context_size", "context size", "context length",
                     "maximum context")

OPENROUTER_BASE_URL = "https://openrouter.ai/api"


class LLMTransient(LLMUnavailable):
    """OpenRouter: HTTP 429 / 408 / 5xx (or the same code in an ``error`` body). Retried
    with exponential backoff; when the retries are exhausted it surfaces like an
    unreachable server (the stage falls back, no attempt is counted)."""


class LLMRunAborted(BaseException):
    """Stop the whole run (not a stage failure): OpenRouter reports no credits (HTTP
    402), rejects the key (401/403), the key is missing, or the cost budget
    (``llm.budget_usd``) would be exceeded. Deliberately a BaseException so the
    per-stage and per-pair ``except Exception`` handlers do not swallow it."""


class OpenRouterMeter:
    """Process-wide cost / retry accounting of OpenRouter requests (thread-safe).

    ``check()`` before every request raises `LLMRunAborted` once aborted, or when the
    spent cost plus the largest single-request cost seen so far would exceed the
    budget. ``add(usage)`` sums ``usage.cost`` (a failed attempt is paid for too)."""

    def __init__(self, budget_usd: float | None = None) -> None:
        self.budget_usd = budget_usd
        self._lock = threading.Lock()
        self.cost_usd = 0.0
        self.max_cost_usd = 0.0
        self.requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.retries: dict[str, int] = {}
        self.exhausted = 0
        self.aborted: str | None = None

    def check(self) -> None:
        with self._lock:
            if self.aborted is not None:
                raise LLMRunAborted(self.aborted)
            b = self.budget_usd
            if b is not None and self.cost_usd + self.max_cost_usd > b:
                self.aborted = (f"OpenRouter budget: spent ${self.cost_usd:.4f}; the next "
                                f"request (up to ${self.max_cost_usd:.4f}) would exceed "
                                f"llm.budget_usd=${b:.2f}")
                raise LLMRunAborted(self.aborted)

    def add(self, usage: Any) -> None:
        usage = usage if isinstance(usage, dict) else {}
        cost = usage.get("cost")
        cost = float(cost) if isinstance(cost, (int, float)) else 0.0
        details = usage.get("completion_tokens_details")
        with self._lock:
            self.requests += 1
            self.cost_usd += cost
            self.max_cost_usd = max(self.max_cost_usd, cost)
            self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            if isinstance(details, dict):
                self.reasoning_tokens += int(details.get("reasoning_tokens", 0) or 0)

    def note_retry(self, reason: str) -> None:
        with self._lock:
            self.retries[reason] = self.retries.get(reason, 0) + 1

    def note_exhausted(self) -> None:
        with self._lock:
            self.exhausted += 1

    def abort(self, message: str) -> LLMRunAborted:
        with self._lock:
            if self.aborted is None:
                self.aborted = message
        return LLMRunAborted(message)

    def snapshot(self) -> dict:
        with self._lock:
            return {"cost_usd": round(self.cost_usd, 6), "requests": self.requests,
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "reasoning_tokens": self.reasoning_tokens,
                    "retries": dict(sorted(self.retries.items())),
                    "retries_exhausted": self.exhausted, "budget_usd": self.budget_usd,
                    "aborted": self.aborted}


_METER: OpenRouterMeter | None = None
_METER_LOCK = threading.Lock()


def openrouter_meter(budget_usd: float | None = None) -> OpenRouterMeter:
    """The process-wide meter; a given `budget_usd` (re)sets its cap."""
    global _METER
    with _METER_LOCK:
        if _METER is None:
            _METER = OpenRouterMeter(budget_usd)
        elif budget_usd is not None:
            _METER.budget_usd = budget_usd
        return _METER


def reset_openrouter_meter() -> None:
    """Tests: forget the process-wide meter."""
    global _METER
    with _METER_LOCK:
        _METER = None


def openrouter_credits(api_key_env: str = "OPENROUTER_API_KEY",
                       timeout: float = 20) -> dict:
    """``GET /api/v1/credits``: ``{"total_credits", "total_usage", "remaining"}``.
    Raises `LLMRunAborted` when the key is missing or rejected, `LLMError` otherwise."""
    key = os.environ.get(api_key_env) or ""
    if not key:
        raise LLMRunAborted(f"OpenRouter: environment variable {api_key_env} is not set")
    req = urllib.request.Request(OPENROUTER_BASE_URL + "/v1/credits",
                                 headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise LLMRunAborted(f"OpenRouter rejected the API key (HTTP {e.code})") from None
        raise LLMError(f"OpenRouter credits: HTTP {e.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise LLMError(f"OpenRouter credits: {e!r}") from None
    d = data.get("data") if isinstance(data, dict) else None
    if not isinstance(d, dict):
        raise LLMError("OpenRouter credits: unexpected response")
    tc, tu = float(d.get("total_credits") or 0), float(d.get("total_usage") or 0)
    return {"total_credits": tc, "total_usage": tu, "remaining": round(tc - tu, 6)}


@dataclass
class LLMResult:
    content: str
    parsed: Any
    reasoning: str
    finish: str | None
    usage: dict
    timings: dict
    secs: float
    cached: bool
    key: str


def image_part(png_bytes: bytes) -> dict:
    """OpenAI-style image content part with a base64 PNG data-URL."""
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")},
    }


def _new_stage_stats() -> dict:
    # calls = successful answers (fresh + cached); attempts = requests that reached the
    # server (successful or not); tokens/secs are summed over all attempts.
    return {"calls": 0, "cached": 0, "attempts": 0, "failed_attempts": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "secs": 0.0}


def _add_attempt(s: dict, usage: dict | None, secs: float, *, failed: bool) -> None:
    usage = usage if isinstance(usage, dict) else {}
    s["attempts"] += 1
    if failed:
        s["failed_attempts"] += 1
    s["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
    s["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
    s["secs"] += float(secs or 0.0)


def record_stats(stats: dict[str, dict], stage: str, result: LLMResult) -> None:
    """Record a successful answer (a fresh one also counts as an attempt)."""
    s = stats.setdefault(stage, _new_stage_stats())
    s["calls"] += 1
    if result.cached:
        s["cached"] += 1
        return
    _add_attempt(s, result.usage, result.secs, failed=False)


def record_failed_attempt(stats: dict[str, dict], stage: str, usage: dict | None = None,
                          secs: float = 0.0) -> None:
    """Record a request that reached the server but produced no usable answer
    (HTTP error, truncated, invalid JSON/schema, malformed response)."""
    _add_attempt(stats.setdefault(stage, _new_stage_stats()), usage, secs, failed=True)


def parse_json_output(content: str, finish: str | None) -> Any:
    """Parse a schema-constrained answer; raise LLMBadOutput if unusable."""
    if finish == "length":
        raise LLMTruncated("output truncated (finish_reason=length) for a json_schema request")
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError) as e:
        raise LLMBadOutput(f"invalid JSON output: {e}; content starts {content[:200]!r}") from e


def check_schema(parsed: Any, json_schema: dict) -> None:
    """Raise LLMBadOutput (first three problems) if ``parsed`` violates ``json_schema``."""
    problems = validate(parsed, json_schema)
    if problems:
        more = f" (+{len(problems) - 3} more)" if len(problems) > 3 else ""
        raise LLMBadOutput("answer does not match the JSON schema: "
                           + "; ".join(problems[:3]) + more)


@dataclass
class LLMClient(Prefetching):
    """Blocking client with optional prefetching (see the module docstring).

    Single-flight: a request whose key is already being sent by any client of the same
    server in this process waits for that request instead of issuing a second one. The
    waiter counts the leader's answer as a cached answer (``calls`` and ``cached`` + 1,
    ``result.cached`` True, ``secs`` 0); if the leader failed, the waiter re-raises the
    same exception and records nothing.
    """

    base_url: str = "http://localhost:9931"
    model_tag: str = "qwen3.8-27b-q4kxl"
    cache: LLMCache | None = None
    timeout: float = 1800
    retry_delay: float = 5.0
    sleep: Callable[[float], None] = time.sleep
    stats: dict[str, dict] = field(default_factory=dict)
    max_concurrency: int = 1
    # Backend (see `LLMConfig`); with "llamacpp" nothing below is used.
    provider: str = "llamacpp"
    model: str | None = None
    api_key_env: str = "OPENROUTER_API_KEY"
    context_size: int | None = None
    max_retries: int = 5          # openrouter: retries of 429 / 5xx / unreachable
    max_retry_delay: float = 60.0
    meter: OpenRouterMeter | None = None
    cache_prompt: bool = True     # llamacpp body field; not sent to openrouter

    def __post_init__(self) -> None:
        if self.provider not in ("llamacpp", "openrouter"):
            raise ValueError(f"unknown LLM provider {self.provider!r}")
        if self.provider == "openrouter":
            if not self.model:
                raise ValueError("provider 'openrouter' needs a model id")
            if self.meter is None:
                self.meter = openrouter_meter()
        self._limiter: Limiter = shared_limiter(self.base_url, self.max_concurrency)
        self._init_prefetch()

    @classmethod
    def from_config(cls, c: Any, cache: LLMCache | None) -> "LLMClient":
        """The client for an `LLMConfig` (llamacpp: exactly the pre-provider client)."""
        if c.provider == "openrouter":
            return cls(OPENROUTER_BASE_URL, c.effective_model_tag(), cache,
                       max_concurrency=c.max_concurrency, provider="openrouter",
                       model=c.model, api_key_env=c.api_key_env,
                       context_size=c.context_size,
                       meter=openrouter_meter(c.budget_usd))
        return cls(c.base_url, c.model_tag, cache, max_concurrency=c.max_concurrency,
                   context_size=c.context_size,
                   cache_prompt=getattr(c, "cache_prompt", True))

    @property
    def is_openrouter(self) -> bool:
        return self.provider == "openrouter"

    # ------------------------------------------------------------------ public
    def session(self) -> "LLMClient":
        """A view sharing transport, cache and limiter, with its own ``stats``,
        ``unconsumed`` and pending table (per-paper accounting of a shared client)."""
        return replace(self, stats={})

    def request_key(self, req: ChatRequest) -> str:
        return make_key(messages=req.messages, model_tag=self.model_tag, **req.kwargs())

    def _execute(self, req: ChatRequest, key: str, stats: dict[str, dict]) -> LLMResult:
        """Cache lookup -> request -> validation -> cache write; stats go to `stats`."""
        stage, json_schema = req.stage, req.json_schema
        cache = self.cache
        if cache is not None and cache.readable:
            entry = cache.get(key)
            result = None
            if isinstance(entry, dict) and "failure" in entry:
                # A recorded failed attempt: `ro` replays it (no stats), `rw` re-issues.
                if cache.mode == "ro":
                    raise _replayed_failure(entry["failure"])
                entry = None
            if entry is not None:
                try:
                    result = self._result_from_response(entry["response"], key, json_schema,
                                                        cached=True)
                except (LLMBadOutput, KeyError, TypeError, AttributeError):
                    result = None  # an entry that fails validation is a miss
            if result is not None:
                record_stats(stats, stage, result)
                return result
            if cache.mode == "ro":
                raise CacheMiss(f"no cached response for key {key} (stage={stage})")

        fut, leader = self._limiter.lead_or_join(key)
        if not leader:
            response = fut.result()  # re-raises the leader's exception
            result = self._result_from_response(response, key, json_schema, cached=True)
            record_stats(stats, stage, result)
            return result
        try:
            result, response = self._fresh(req, key, stats)
        except BaseException as e:
            fut.set_exception(e)
            self._limiter.done(key, fut)
            raise
        fut.set_result(response)
        self._limiter.done(key, fut)
        return result

    def _fresh(self, req: ChatRequest, key: str,
               stats: dict[str, dict]) -> tuple[LLMResult, dict]:
        stage, json_schema = req.stage, req.json_schema
        body = self._body(req.messages, think=req.think, max_tokens=req.max_tokens,
                          temperature=req.temperature, json_schema=json_schema,
                          cache_prompt=self.cache_prompt)
        if self.is_openrouter:
            body = self._openrouter_body(body, self.model or "", think=req.think)
        with self._limiter.semaphore:
            if self.meter is not None:
                self.meter.check()
            t0 = time.monotonic()
            try:
                out = self._post_with_retry("/v1/chat/completions", body)
            except LLMUnavailable:
                raise  # never reached the server: not an attempt
            except LLMError as e:
                record_failed_attempt(stats, stage, None, time.monotonic() - t0)
                if isinstance(e, LLMContextOverflow):
                    _count_overflow(stats, stage)
                if isinstance(e, LLMBadOutput):
                    self._put_failure(req, key, e, None)
                raise
            secs = time.monotonic() - t0

        usage = out.get("usage") if isinstance(out, dict) else None
        if self.meter is not None:
            self.meter.add(usage)
        try:
            choice = out["choices"][0]
            msg = choice.get("message") or {}
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            record_failed_attempt(stats, stage, usage, secs)
            bad = LLMBadOutput(f"malformed server response: {str(out)[:300]}")
            self._put_failure(req, key, bad, None)
            raise bad from e
        reasoning_field = "reasoning" if self.is_openrouter else "reasoning_content"
        response = {
            "content": msg.get("content") or "",
            "reasoning": msg.get(reasoning_field) or "",
            "finish": choice.get("finish_reason"),
            "usage": out.get("usage") or {},
            "timings": out.get("timings") or {},
            "secs": secs,
        }
        overflow = _length_overflow(response, req)
        if overflow is not None:
            record_failed_attempt(stats, stage, response["usage"], secs)
            _count_overflow(stats, stage)
            self._put_failure(req, key, overflow, response)
            raise overflow
        # Raises LLMBadOutput before any answer is written to the cache.
        try:
            result = self._result_from_response(response, key, json_schema, cached=False)
        except LLMBadOutput as e:
            record_failed_attempt(stats, stage, response["usage"], secs)
            self._put_failure(req, key, e, response)
            raise

        cache = self.cache
        if cache is not None and cache.writable:
            cache.put(key, key_material(messages=req.messages, model_tag=self.model_tag,
                                        **req.kwargs()), response)
        record_stats(stats, stage, result)
        return result, response

    def _put_failure(self, req: ChatRequest, key: str, e: LLMBadOutput,
                     response: dict | None) -> None:
        """Failure record of an attempt that reached the server (writable cache only)."""
        cache = self.cache
        if cache is not None and cache.writable:
            cache.put_failure(key, key_material(messages=req.messages,
                                                model_tag=self.model_tag, **req.kwargs()),
                              type(e).__name__, str(e), response)

    def server_info(self) -> dict[str, int | None]:
        """Best effort ``GET /props`` (llama.cpp); see `fetch_server_info`. OpenRouter
        has no slots; ``n_ctx_slot`` is ``context_size`` there."""
        if self.is_openrouter:
            return {"total_slots": None, "n_ctx_slot": self.context_size}
        info = fetch_server_info(self.base_url)
        if info.get("n_ctx_slot") is None and self.context_size is not None:
            info["n_ctx_slot"] = self.context_size
        return info

    def ping(self) -> bool:
        """True if the server answers ``/health`` or ``/v1/models`` within 3 s."""
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(self.base_url.rstrip("/") + path, timeout=3) as r:
                    if 200 <= r.status < 300:
                        return True
            except (urllib.error.URLError, OSError, ValueError):
                continue
        return False

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _body(messages: list[dict], *, think: bool, max_tokens: int, temperature: float,
              json_schema: dict | None, cache_prompt: bool = True) -> dict:
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 0,
            "cache_prompt": bool(cache_prompt),
            "reasoning_format": "deepseek",
            "chat_template_kwargs": {"enable_thinking": think},
        }
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": json_schema},
            }
        return body

    @staticmethod
    def _openrouter_body(body: dict, model: str, *, think: bool) -> dict:
        """The OpenRouter form of a llama.cpp body: `model` + `reasoning` instead of the
        llama.cpp-only fields; `require_parameters` so no provider silently drops
        json_schema / seed / top_k; `usage.include` for the cost."""
        out: dict[str, Any] = {"model": model}
        for k in ("messages", "max_tokens", "temperature", "top_p", "top_k", "seed",
                  "response_format"):
            if k in body:
                out[k] = body[k]
        out["reasoning"] = {"enabled": bool(think)}
        out["provider"] = {"require_parameters": True}
        out["usage"] = {"include": True}
        return out

    @staticmethod
    def _result_from_response(response: dict, key: str, json_schema: dict | None,
                              *, cached: bool) -> LLMResult:
        content = response.get("content") or ""
        finish = response.get("finish")
        parsed = None
        if json_schema is not None:
            parsed = parse_json_output(content, finish)
            check_schema(parsed, json_schema)
        return LLMResult(
            content=content,
            parsed=parsed,
            reasoning=response.get("reasoning") or "",
            finish=finish,
            usage=response.get("usage") or {},
            timings=response.get("timings") or {},
            secs=0.0 if cached else float(response.get("secs", 0.0)),
            cached=cached,
            key=key,
        )

    def _post_with_retry(self, path: str, body: dict) -> dict:
        if self.is_openrouter:
            return self._post_with_backoff(path, body)
        last: BaseException | None = None
        for n in range(2):
            if n:
                self.sleep(self.retry_delay)
            try:
                return self._post(path, body)
            except LLMUnavailable as e:
                last = e
        assert last is not None
        raise last

    def _post_with_backoff(self, path: str, body: dict) -> dict:
        """OpenRouter: 429 / 5xx / unreachable retried `max_retries` times with
        exponential backoff (retry_delay * 2^k, capped at max_retry_delay)."""
        last: LLMUnavailable | None = None
        for n in range(self.max_retries + 1):
            if n:
                assert last is not None and self.meter is not None
                self.meter.note_retry(getattr(last, "reason", "unreachable"))
                self.sleep(min(self.retry_delay * 2 ** (n - 1), self.max_retry_delay))
                self.meter.check()
            try:
                return self._post(path, body)
            except LLMUnavailable as e:
                last = e
        assert last is not None
        if self.meter is not None:
            self.meter.note_exhausted()
        raise last

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.is_openrouter:
            key = os.environ.get(self.api_key_env) or ""
            if not key:
                raise self._abort(f"OpenRouter: environment variable {self.api_key_env} "
                                  f"is not set")
            headers["Authorization"] = "Bearer " + key
        return headers

    def _abort(self, message: str) -> LLMRunAborted:
        return self.meter.abort(message) if self.meter is not None else LLMRunAborted(message)

    def _openrouter_error(self, code: int, path: str, text: str) -> BaseException:
        """Map an OpenRouter error status (HTTP or in an ``error`` body) to an exception."""
        if code == 402:
            return self._abort(f"OpenRouter: insufficient credits (HTTP 402 from {path}); "
                               f"run stopped: {text[:200]}")
        if code in (401, 403):
            return self._abort(f"OpenRouter rejected the API key (HTTP {code} from {path})")
        if code in (408, 429) or code >= 500:
            e = LLMTransient(f"HTTP {code} from {path}: {text[:300]}")
            e.reason = str(code)  # type: ignore[attr-defined]
            return e
        return LLMError(f"HTTP {code} from {path}: {text[:300]}")

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base_url.rstrip("/") + path, data=data,
                                     headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            try:
                text = e.read().decode("utf-8", "replace")
            except Exception:
                text = ""
            if 400 <= e.code < 500 and any(p in text.lower() for p in _OVERFLOW_PHRASES):
                raise _http_overflow(e.code, path, text, body) from e
            if self.is_openrouter:
                raise self._openrouter_error(e.code, path, text) from None
            raise LLMError(f"HTTP {e.code} from {path}: {text[:300]}") from e
        except urllib.error.URLError as e:
            raise LLMUnavailable(f"cannot reach {self.base_url}: {e.reason}") from e
        except (TimeoutError, socket.timeout, ConnectionError) as e:
            raise LLMUnavailable(f"cannot reach {self.base_url}: {e!r}") from e
        try:
            out = json.loads(raw)
        except json.JSONDecodeError as e:
            if self.is_openrouter and not raw.strip():
                raise LLMTransient(f"empty response from {path}") from None
            raise LLMError(f"non-JSON response from {path}: {raw[:300]!r}") from e
        if (self.is_openrouter and isinstance(out, dict) and not out.get("choices")
                and isinstance(out.get("error"), dict)):
            err = out["error"]
            code = _int_or_none(err.get("code")) or 500
            raise self._openrouter_error(code, path, json.dumps(err)[:300])
        return out


# ---------------------------------------------------------------- server info

def fetch_server_info(base_url: str) -> dict[str, int | None]:
    """Best effort ``GET /props`` (llama.cpp): ``{"total_slots", "n_ctx_slot"}`` from
    ``total_slots`` and ``default_generation_settings.n_ctx``; both None on any error or
    another server (vLLM has no ``/props``). Never raises."""
    info: dict[str, int | None] = {"total_slots": None, "n_ctx_slot": None}
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/props", timeout=3) as r:
            data = json.loads(r.read())
    except Exception:
        return info
    if not isinstance(data, dict):
        return info
    gen = data.get("default_generation_settings")
    info["total_slots"] = _int_or_none(data.get("total_slots"))
    info["n_ctx_slot"] = _int_or_none(gen.get("n_ctx") if isinstance(gen, dict) else None)
    return info


# ---------------------------------------------------------------- failure records

_REPLAYABLE: dict[str, type[LLMBadOutput]] = {
    "LLMBadOutput": LLMBadOutput, "LLMTruncated": LLMTruncated,
    "LLMContextOverflow": LLMContextOverflow}


def _replayed_failure(failure: Any) -> LLMBadOutput:
    """The exception of a failure record (unknown class name -> `LLMBadOutput`)."""
    failure = failure if isinstance(failure, dict) else {}
    cls = _REPLAYABLE.get(str(failure.get("type")), LLMBadOutput)
    return cls(str(failure.get("message", "")))


# ---------------------------------------------------------------- context overflow

def _count_overflow(stats: dict[str, dict], stage: str) -> None:
    """Per-stage ``context_overflows``: the key exists only once an overflow occurred."""
    s = stats.setdefault(stage, _new_stage_stats())
    s["context_overflows"] = s.get("context_overflows", 0) + 1


def _int_or_none(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _http_overflow(code: int, path: str, text: str, body: dict) -> LLMContextOverflow:
    n_prompt = n_ctx = None
    try:
        err = json.loads(text)
        err = err.get("error", err) if isinstance(err, dict) else {}
        if isinstance(err, dict):
            n_prompt = _int_or_none(err.get("n_prompt_tokens"))
            n_ctx = _int_or_none(err.get("n_ctx"))
    except (json.JSONDecodeError, TypeError, AttributeError):
        pass
    return LLMContextOverflow(
        f"context overflow (HTTP {code} from {path}): prompt_tokens="
        f"{n_prompt if n_prompt is not None else '?'}, max_tokens={body.get('max_tokens')}"
        + (f", slot n_ctx={n_ctx}" if n_ctx is not None else "")
        + f": {text[:200]}")


def _length_overflow(response: dict, req: ChatRequest) -> LLMContextOverflow | None:
    """A json_schema answer cut at ``length`` before its ``max_tokens``: the context ran
    out, not the answer budget."""
    if req.json_schema is None or response.get("finish") != "length":
        return None
    usage = response.get("usage") or {}
    done = _int_or_none(usage.get("completion_tokens"))
    if done is None or done >= req.max_tokens:
        return None
    return LLMContextOverflow(
        f"context overflow (finish=length after {done} of max_tokens={req.max_tokens} "
        f"completion tokens): prompt_tokens={usage.get('prompt_tokens', '?')}")
