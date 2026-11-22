"""Scriptable stand-in for ``LLMClient`` used by unit tests (design §13)."""
from __future__ import annotations

import json
import threading
from typing import Any, Callable, Union

from .cache import make_key
from .client import (LLMError, LLMResult, LLMUnavailable, check_schema, parse_json_output,
                     record_failed_attempt, record_stats)
from .concurrency import ChatRequest, Limiter, Prefetching

Reply = Union[dict, str, BaseException]
Responder = Union[Callable[..., Reply], list]


class FakeLLM(Prefetching):
    """Same ``chat`` / ``prefetch`` / ``peek`` / ``discard_prefetched`` / ``session``
    surface as ``LLMClient``.

    ``responder`` is either a callable ``(messages, **kw) -> dict | str | Exception``
    or a list of such values consumed in order. A dict becomes ``parsed`` (and
    ``content=json.dumps(dict)``); a str becomes ``content`` (and is JSON-parsed like
    the real client when ``json_schema`` is given); an Exception instance is raised.
    With ``validate=True`` (default) a dict or str reply to a ``json_schema`` request is
    checked against the schema like the real client does (``LLMBadOutput`` on mismatch).

    ``max_concurrency > 1`` turns prefetching on (own limiter and pool, not the shared
    registry; no single-flight). The responder may then be called from several threads
    at once and must be a pure function of the request; a list responder is rejected
    (``ValueError``: it is order-dependent by nature), and the order of ``calls`` is
    unspecified. Result keys are cache keys (``make_key`` with ``model_tag="fake"``).
    """

    model_tag = "fake"

    def __init__(self, responder: Responder, *, validate: bool = True,
                 max_concurrency: int = 1, _shared: tuple | None = None) -> None:
        self.validate = validate
        self.max_concurrency = int(max_concurrency)
        if isinstance(responder, list):
            if self.max_concurrency > 1:
                raise ValueError("a list responder is order-dependent; use a callable "
                                 "responder with max_concurrency > 1")
            self._queue: list | None = list(responder)
            self._fn: Callable[..., Reply] | None = None
        elif callable(responder):
            self._queue = None
            self._fn = responder
        else:
            raise TypeError("responder must be a callable or a list")
        if _shared is None:
            self.calls: list[dict] = []
            self._limiter = Limiter(self.max_concurrency)
            self._qlock = threading.Lock()
        else:
            self.calls, self._limiter, self._qlock, self._queue = _shared
        self.stats: dict[str, dict] = {}
        self._init_prefetch()

    def session(self) -> "FakeLLM":
        """A view sharing responder, ``calls`` and limiter, with its own ``stats``,
        ``unconsumed`` and pending table."""
        return FakeLLM(self._fn if self._fn is not None else [], validate=self.validate,
                       max_concurrency=self.max_concurrency,
                       _shared=(self.calls, self._limiter, self._qlock, self._queue))

    def server_info(self) -> dict[str, int | None]:
        return {"total_slots": None, "n_ctx_slot": None}

    def close(self) -> None:
        """Stop the pool threads (tests)."""
        self._limiter.shutdown()

    def request_key(self, req: ChatRequest) -> str:
        return make_key(messages=req.messages, model_tag="fake", **req.kwargs())

    def _execute(self, req: ChatRequest, key: str, stats: dict[str, dict]) -> LLMResult:
        kw: dict[str, Any] = req.kwargs()
        stage, json_schema = req.stage, req.json_schema
        messages = req.messages
        self.calls.append({"messages": messages, **kw})

        if self._queue is not None:
            with self._qlock:
                if not self._queue:
                    raise AssertionError("FakeLLM exhausted")
                reply = self._queue.pop(0)
        else:
            assert self._fn is not None
            reply = self._fn(messages, **kw)

        if isinstance(reply, BaseException):
            # Like the real client: LLMUnavailable never reached the server; any other
            # LLMError (HTTP error, bad output) is a failed attempt.
            if isinstance(reply, LLMError) and not isinstance(reply, LLMUnavailable):
                record_failed_attempt(stats, stage)
            raise reply
        if isinstance(reply, dict):
            content, parsed = json.dumps(reply), reply
        elif isinstance(reply, str):
            content = reply
            try:
                parsed = parse_json_output(content, "stop") if json_schema is not None else None
            except LLMError:
                record_failed_attempt(stats, stage)
                raise
        else:
            raise TypeError(f"FakeLLM responder returned {type(reply).__name__}")
        if json_schema is not None and self.validate:
            try:
                check_schema(parsed, json_schema)
            except LLMError:
                record_failed_attempt(stats, stage)
                raise

        result = LLMResult(
            content=content,
            parsed=parsed,
            reasoning="",
            finish="stop",
            usage={},
            timings={},
            secs=0.0,
            cached=False,
            key=key,
        )
        record_stats(stats, stage, result)
        return result
