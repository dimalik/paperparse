"""Bounded LLM concurrency: "prefetch + serial replay" (DESIGN §13, docs/CONCURRENCY.md).

Stage code keeps its serial control flow. Before a serial loop, a stage may submit the
requests it expects to make (``llm.prefetch([...])``); pool threads do HTTP and cache
I/O only. The serial loop's ordinary ``chat()`` then *joins* the prefetched outcome by
cache key instead of issuing the request, so results are consumed at the serial call
index, never by arrival, and documents do not depend on completion order. A wrong or
missing prediction costs time, never correctness: ``chat()`` issues the call inline.

* `ChatRequest` — one ``chat()`` call as a value (what builders return).
* `Limiter` — semaphore + lazily started executor + single-flight in-flight table.
* `shared_limiter` — one limiter per ``base_url`` per process (a global limit per server).
* `Prefetching` — the per-client pending table, ``prefetch`` / ``peek`` / ``chat`` /
  ``discard_prefetched`` shared by `LLMClient` and `FakeLLM`.

Rules that rule out deadlock: a pool task never calls ``prefetch``, ``peek`` or ``chat``
and never waits on a future except a single-flight leader that is itself running; the
semaphore is held only around the HTTP request.
"""
from __future__ import annotations

import copy
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable

__all__ = ["ChatRequest", "Limiter", "Prefetching", "shared_limiter", "reset_limiters",
           "merge_stats", "prefetch", "active", "render_memo", "RENDER_MEMO"]

RENDER_MEMO = "llm.render_memo"  # ctx.scratch key; the pipeline drops it after each stage


@dataclass(frozen=True)
class ChatRequest:
    """The arguments of one ``chat()`` call."""

    messages: list
    stage: str = ""
    prompt_version: str = ""
    think: bool = False
    max_tokens: int = 4096
    temperature: float = 0.0
    json_schema: dict | None = None
    attempt: int = 0

    def kwargs(self) -> dict[str, Any]:
        """Keyword arguments of ``chat`` (everything but ``messages``)."""
        return {"stage": self.stage, "prompt_version": self.prompt_version,
                "think": self.think, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "json_schema": self.json_schema,
                "attempt": self.attempt}


class Limiter:
    """At most `max_concurrency` requests in flight (semaphore), a pool of the same size
    for prefetched calls (started on first use), and a single-flight table
    ``{key: Future}`` of requests currently being sent."""

    def __init__(self, max_concurrency: int) -> None:
        if int(max_concurrency) < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency!r}")
        self.max_concurrency = int(max_concurrency)
        self.semaphore = threading.BoundedSemaphore(self.max_concurrency)
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._inflight: dict[str, Future] = {}
        self.joins = 0  # single-flight joiners so far (diagnostics and tests)

    @property
    def started(self) -> bool:
        return self._executor is not None

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.max_concurrency,
                                                    thread_name_prefix="paperparse-llm")
            ex = self._executor
        return ex.submit(fn, *args)

    def lead_or_join(self, key: str) -> tuple[Future, bool]:
        """(future, True) when the caller must send `key` and resolve the future;
        (leader's future, False) when the same key is already in flight."""
        with self._lock:
            fut = self._inflight.get(key)
            if fut is not None:
                self.joins += 1
                return fut, False
            fut = Future()
            self._inflight[key] = fut
            return fut, True

    def done(self, key: str, fut: Future) -> None:
        with self._lock:
            if self._inflight.get(key) is fut:
                del self._inflight[key]

    def n_inflight(self) -> int:
        with self._lock:
            return len(self._inflight)

    def shutdown(self) -> None:
        with self._lock:
            ex, self._executor = self._executor, None
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


_REGISTRY: dict[str, Limiter] = {}
_REGISTRY_LOCK = threading.Lock()


def shared_limiter(base_url: str, max_concurrency: int) -> Limiter:
    """The process-wide limiter of `base_url`; a different limit for a known url raises
    ValueError (one server, one limit)."""
    key = base_url.rstrip("/")
    with _REGISTRY_LOCK:
        lim = _REGISTRY.get(key)
        if lim is None:
            lim = _REGISTRY[key] = Limiter(max_concurrency)
        elif lim.max_concurrency != int(max_concurrency):
            raise ValueError(f"LLM server {key} already has max_concurrency="
                             f"{lim.max_concurrency}; got {max_concurrency}")
        return lim


def reset_limiters() -> None:
    """Forget every shared limiter (tests)."""
    with _REGISTRY_LOCK:
        lims = list(_REGISTRY.values())
        _REGISTRY.clear()
    for lim in lims:
        lim.shutdown()


def merge_stats(dst: dict[str, dict], src: dict[str, dict]) -> None:
    """Add per-stage stats `src` into `dst` (keys in first-seen order)."""
    from .client import _new_stage_stats

    for stage, s in src.items():
        d = dst.setdefault(stage, _new_stage_stats())
        for k, v in s.items():
            d[k] = d.get(k, 0) + v


# outcome of a prefetched call: (result or None, exception or None, private stats)
Outcome = tuple[Any, "BaseException | None", dict]


class Prefetching:
    """Prefetch bookkeeping shared by `LLMClient` and `FakeLLM`.

    The host provides ``max_concurrency``, ``stats``, ``_limiter``, ``request_key(req)``
    and ``_execute(req, key, stats)``, and calls ``_init_prefetch()``.

    * ``prefetch(requests)``: no-op at ``max_concurrency <= 1``; otherwise submits every
      request whose key is not already pending in this client.
    * ``chat(...)``: a pending key is waited for, popped, its private stats merged into
      ``stats`` (in the consuming thread), and its result returned or its exception
      re-raised; otherwise the call runs inline as before.
    * ``peek(request)``: the pending result without consuming it (planning only); None
      when not pending or failed.
    * ``discard_prefetched()``: cancels queued calls, leaves running ones; their stats go
      to ``unconsumed`` (never to ``stats``); their exceptions are swallowed.
    """

    max_concurrency: int
    stats: dict[str, dict]
    unconsumed: dict[str, dict]

    def _init_prefetch(self) -> None:
        self._pending: dict[str, Future] = {}
        self._plock = threading.Lock()
        self._ulock = threading.Lock()
        self._discarded: list[Future] = []
        self.unconsumed = {}
        self.n_prefetched = 0

    # host hooks
    def request_key(self, req: ChatRequest) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def _execute(self, req: ChatRequest, key: str, stats: dict) -> Any:  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------------ public
    def prefetch(self, requests: Iterable[ChatRequest]) -> int:
        """Submit `requests` to the pool; returns how many were submitted."""
        if self.max_concurrency <= 1:
            return 0
        n = 0
        for req in requests:
            key = self.request_key(req)
            with self._plock:
                if key in self._pending:
                    continue
                self._pending[key] = self._limiter.submit(self._task, req, key)
            n += 1
        self.n_prefetched += n
        return n

    def chat(self, messages: list[dict], *, stage: str, prompt_version: str,
             think: bool = False, max_tokens: int = 4096, temperature: float = 0.0,
             json_schema: dict | None = None, attempt: int = 0) -> Any:
        req = ChatRequest(messages, stage, prompt_version, think, max_tokens, temperature,
                          json_schema, attempt)
        key = self.request_key(req)
        with self._plock:
            fut = self._pending.pop(key, None)
        if fut is None:
            return self._execute(req, key, self.stats)
        if fut.cancelled():  # cannot happen for a pending future; be safe
            return self._execute(req, key, self.stats)
        result, exc, stats = fut.result()
        merge_stats(self.stats, stats)
        if exc is not None:
            raise exc
        return result

    def peek(self, req: ChatRequest) -> Any:
        key = self.request_key(req)
        with self._plock:
            fut = self._pending.get(key)
        if fut is None:
            return None
        result, exc, _ = fut.result()
        # a copy: planning code can never alter what the serial path consumes
        return None if exc is not None else copy.deepcopy(result)

    def is_pending(self, req: ChatRequest) -> bool:
        with self._plock:
            return self.request_key(req) in self._pending

    def discard_prefetched(self) -> int:
        """Drop every pending call; returns how many were dropped."""
        with self._plock:
            futs = list(self._pending.values())
            self._pending.clear()
        for f in futs:
            if f.cancel():
                continue
            # settle() waits on `accounted`, not on `f`: a future is done (and wait()
            # returns) before its done-callbacks have run, so waiting on `f` could
            # return before its stats are in ``unconsumed``.
            accounted: Future = Future()
            with self._ulock:
                self._discarded.append(accounted)
            f.add_done_callback(lambda fut, acc=accounted: self._account_unconsumed(fut, acc))
        return len(futs)

    def settle(self, timeout: float | None = None) -> bool:
        """Wait until discarded calls still running have finished and their stats have
        been merged into ``unconsumed``. True when all did within `timeout`."""
        with self._ulock:
            futs = list(self._discarded)
        from concurrent.futures import wait
        done, not_done = wait(futs, timeout=timeout)
        with self._ulock:
            self._discarded = [f for f in self._discarded if f in not_done]
        return not not_done

    # ----------------------------------------------------------------- helpers
    def _task(self, req: ChatRequest, key: str) -> Outcome:
        stats: dict[str, dict] = {}
        try:
            return self._execute(req, key, stats), None, stats
        except Exception as e:  # re-raised at consumption, swallowed if unconsumed
            return None, e, stats

    def _account_unconsumed(self, fut: Future, accounted: Future) -> None:
        """Merge a discarded call's stats into ``unconsumed``, then resolve `accounted`
        (what ``settle`` waits on)."""
        try:
            if fut.cancelled():
                return
            try:
                _, _, stats = fut.result()
            except BaseException:  # pragma: no cover - _task never raises
                return
            with self._ulock:
                merge_stats(self.unconsumed, stats)
        finally:
            accounted.set_result(None)


def active(llm: Any) -> bool:
    """True when `llm` prefetches (``max_concurrency > 1``): stages plan waves only then."""
    return (llm is not None and hasattr(llm, "prefetch")
            and int(getattr(llm, "max_concurrency", 1) or 1) > 1)


def render_memo(ctx: Any, key: tuple, render: Callable[[], Any]) -> Any:
    """`render()` memoized per stage in ``ctx.scratch`` when the client prefetches (a
    plan and the serial path then render the same image once); otherwise a plain call.
    Calling thread only (PyMuPDF never runs in a pool thread)."""
    if not active(getattr(ctx, "llm", None)):
        return render()
    memo = ctx.scratch.setdefault(RENDER_MEMO, {})
    if key not in memo:
        memo[key] = render()
    return memo[key]


def prefetch(llm: Any, requests: Iterable[ChatRequest]) -> int:
    """``llm.prefetch(requests)`` when `llm` prefetches; else nothing (the iterable is not
    consumed, so plans cost nothing at ``max_concurrency == 1``)."""
    if not active(llm):
        return 0
    return llm.prefetch(list(requests))
