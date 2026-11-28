"""The local chat model for query generation (QS-G, QS-C rewrites, QS-R): bounded asks and a lazy pool.

Only ``enrich.llm.ChatClient`` is used, so only local endpoints are ever asked (it refuses any other
host before a request). Settings, endpoints and preflight are those of the enrich pass
(``index.json: enrich``; ``stage_enrich.llm_settings`` / ``llm_endpoints`` / ``llm_preflight``).

``Asker.ask`` sends ``[system, user]`` with a JSON schema whose strings carry ``maxLength`` (a bound at
grammar level), temperature 0 and the run's seed. An answer cut at ``max_tokens`` or not one JSON
object is asked once more with ``seed + 1`` (recorded as ``retries``); after that the item gets
``None`` and a reason (a per-item failure, never a requeue). HTTP 400 is ``input_rejected`` for this
item. Other ``LLMError`` propagate to ``enrich.llm.run_pool``, which puts the item back and counts it
against the endpoint (three in a row drop it; none left → ``ServiceDown``).

If the first ``SYSTEMATIC_REJECTS`` (8) items are all rejected with HTTP 400, ``InputSystematic`` stops
the run before those decisions are logged (a configuration error, exit 2), so nothing is frozen
(``LazyPool`` holds early 400s across runs; ``close()`` logs a short remainder).

``LazyPool`` preflights only when an item actually needs a request: a run whose decisions are all in
the decision logs sends nothing (not even ``GET /models``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable

__all__ = ["SYSTEM", "QUERY_SCHEMA", "BOOL_SCHEMA", "Asker", "LazyPool", "profile_sha", "fill", "MAX_QUERY_CHARS",
           "select_in_order", "NoModel", "InputSystematic", "SYSTEMATIC_REJECTS", "input_digest"]

MAX_QUERY_CHARS = 400
SYSTEM = ("You help build a search benchmark over a library of academic papers. Follow the rules exactly and "
          "answer with one JSON object only.")
QUERY_SCHEMA = {"type": "object", "properties": {"query": {"type": "string", "minLength": 1,
                                                           "maxLength": MAX_QUERY_CHARS}},
                "required": ["query"], "additionalProperties": False}
BOOL_SCHEMA = {"type": "object", "properties": {"answers": {"type": "boolean"}}, "required": ["answers"],
               "additionalProperties": False}
QUERY_MAX_TOKENS = 200
BOOL_MAX_TOKENS = 16


def fill(template: str, **kw) -> str:
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v if v is not None else ""))
    return out


def input_digest(*parts) -> str:
    """16 hex of the canonical JSON of a decision's inputs: decision keys carry it, so a changed source
    text, cell or prompt argument is a new key (asked again), never a stale answer reused."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def profile_sha(model: str, prompts: dict[str, str], seed: int) -> str:
    """sha256 over the model name, every prompt text, the schemas, the sampling and the system text:
    a decision made under another profile is not current."""
    body = {"model": model, "prompts": dict(sorted(prompts.items())), "query_schema": QUERY_SCHEMA,
            "bool_schema": BOOL_SCHEMA, "system": SYSTEM, "temperature": 0.0, "seed": int(seed),
            "max_tokens": [QUERY_MAX_TOKENS, BOOL_MAX_TOKENS]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class Asker:
    """One item's asks against one client; counts calls and retries."""

    def __init__(self, client, seed: int):
        self.client = client
        self.seed = int(seed)
        self.calls = 0
        self.retries = 0

    def ask(self, prompt: str, schema: dict, max_tokens: int) -> tuple[dict | None, str | None]:
        from ..enrich import llm
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
        last = None
        for attempt in range(2):
            self.calls += 1
            try:
                obj, _ = self.client.complete_json(msgs, schema, max_tokens, self.seed + attempt, 0.0)
            except llm.InputRejected:
                return None, "input_rejected"
            except llm.BadOutput as e:
                last = e.reason
                if attempt == 0:
                    self.retries += 1
                continue
            missing = [k for k in schema.get("required") or [] if k not in obj]
            if missing:
                last = f"missing {missing}"
                if attempt == 0:
                    self.retries += 1
                continue
            return obj, None
        return None, f"bad_output: {last}"

    def query(self, prompt: str) -> tuple[str | None, str | None]:
        obj, why = self.ask(prompt, QUERY_SCHEMA, QUERY_MAX_TOKENS)
        if obj is None:
            return None, why
        q = " ".join(str(obj.get("query") or "").split())
        return (q, None) if q else (None, "empty")

    def yes(self, prompt: str) -> tuple[bool | None, str | None]:
        obj, why = self.ask(prompt, BOOL_SCHEMA, BOOL_MAX_TOKENS)
        if obj is None:
            return None, why
        v = obj.get("answers")
        return (v, None) if isinstance(v, bool) else (None, "bad_output: answers is not a boolean")


SYSTEMATIC_REJECTS = 8


class InputSystematic(RuntimeError):
    """The first ``SYSTEMATIC_REJECTS`` answers were all HTTP 400: a configuration error, not bad inputs."""


class LazyPool:
    """``run(items, fn, on_result)`` over the local endpoints; preflight on the first call only.
    ``fn(asker, item) -> decision``. ``stats``: items asked, model calls, retries, endpoint errors.

    HTTP 400 answers that come before any other answer are held on the pool (not logged): after
    ``SYSTEMATIC_REJECTS`` of them the run stops with ``InputSystematic`` and nothing is frozen; the
    first other answer (in any later ``run``) logs them as per-item input errors, and so does
    ``close()`` (a run that ended with fewer than ``SYSTEMATIC_REJECTS``). An item that fails on the
    endpoints ``MAX_ITEM_ATTEMPTS`` times is not logged (asked again next run) and counted."""

    def __init__(self, settings: dict, options: dict, root, log: Callable[[str], None], seed: int):
        self.s = settings
        self.options = options
        self.root = root
        self.log = log
        self.seed = seed
        self.endpoints = None
        self.provenance: dict = {}
        self.stats = {"items": 0, "calls": 0, "retries": 0, "endpoint_errors": 0, "input_rejected": 0}
        self.rejected = 0
        self.accepted_or_other = 0
        self.held: list = []  # (on_result, item, decision)

    @property
    def model(self) -> str:
        return self.s["served_model"]

    @property
    def batch(self) -> int:
        """Items per pool run: every thread of every endpoint busy (at least 8)."""
        return max(8, int(self.s.get("threads") or 1) * len(self.endpoints or [None]))

    def _start(self):
        from ..enrich import llm
        from ..index.stage_enrich import llm_endpoints, llm_preflight
        urls = llm_endpoints(self.options, self.s, self.root)
        self.provenance = llm_preflight(urls, self.s, self.log)
        self.endpoints = [llm.Endpoint(llm.ChatClient(u, model=self.s["served_model"], transport=llm.TRANSPORT))
                          for u in urls]

    def _flush(self) -> None:
        while self.held:
            cb, item, dec = self.held.pop(0)
            cb(item, dec)

    def close(self) -> None:
        """Log the held HTTP 400s as per-item input errors (fewer than ``SYSTEMATIC_REJECTS`` came)."""
        self._flush()

    def run(self, items: list, fn: Callable, on_result: Callable) -> None:
        if not items:
            return
        from ..enrich import llm
        if self.endpoints is None:
            self._start()

        def work(client, item):
            a = Asker(client, self.seed)
            res = fn(a, item)
            return res, a.calls, a.retries

        def done(item, res, ep):
            dec, calls, retries = res
            self.stats["items"] += 1
            self.stats["calls"] += calls
            self.stats["retries"] += retries
            dec = {**dec, "model": self.model, "calls": calls}
            if dec.get("why") == "input_rejected":
                self.stats["input_rejected"] += 1
                if self.accepted_or_other == 0:
                    self.rejected += 1
                    self.held.append((on_result, item, dec))
                    if self.rejected >= SYSTEMATIC_REJECTS:
                        self.held.clear()
                        raise InputSystematic(f"the first {self.rejected} requests were all rejected with HTTP 400: "
                                              f"a configuration error (model name, context length?); nothing frozen")
                    return
            self.accepted_or_other += 1
            self._flush()
            on_result(item, dec)

        def failed(item, code, message):
            self.stats["endpoint_errors"] += 1
            self.log(f"an item failed on the endpoints {llm.MAX_ITEM_ATTEMPTS} times ({code}): {message[:200]}; "
                     f"not logged, asked again next run")

        llm.run_pool(self.endpoints, items, int(self.s.get("threads") or 1), work, done, log=self.log,
                     on_fail=failed)


class NoModel(RuntimeError):
    """A decision is missing and no model pool was given."""


def select_in_order(order: list, *, key: Callable, profile: str, log, pool: "LazyPool | None", decide: Callable,
                    admissible: Callable, accept: Callable, done: Callable, batch: int = 16) -> None:
    """Walk ``order``; an admissible item without a current decision in ``log`` is asked (with the next
    undecided admissible items, up to ``batch``, in one pool run); accepted decisions go to
    ``accept(item, decision)`` in order until ``done()``. The selection is a function of the order and
    the decisions only, so a second run over a full log asks nothing and gives the same result."""
    i, n = 0, len(order)
    while i < n and not done():
        it = order[i]
        if not admissible(it):
            i += 1
            continue
        dec = log.get(key(it), profile)
        if dec is None:
            if pool is None:
                raise NoModel(f"no decision for {key(it)} and no model endpoint")
            size = max(1, int(getattr(pool, "batch", 0) or batch))
            pending, seen, j = [], set(), i
            while j < n and len(pending) < size:
                x = order[j]
                k = key(x)
                if k not in seen and admissible(x) and log.get(k, profile) is None:
                    pending.append(x)
                    seen.add(k)
                j += 1

            def on_result(item, d, _k=key):
                log.put({**d, "key": _k(item), "profile": profile})

            pool.run(pending, decide, on_result)
            dec = log.get(key(it), profile)
            if dec is None:  # held back (an early HTTP 400) or failed on the endpoints: skipped this run
                i += 1
                continue
        if dec.get("outcome") == "accepted":
            accept(it, dec)
        i += 1
