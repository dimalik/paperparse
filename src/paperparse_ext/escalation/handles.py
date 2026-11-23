"""Append-only JSONL store of submission intents and submit handles.

Lines (every append flushed and fsynced before the call returns):

- ``intent``: written before ``Provider.submit`` is called. It carries the idempotency key
  (the intent id), provider, model, mode, the attempt number and output-token limit of
  every request, and a full copy of every request, so that a handle can be resumed and its
  overlays derived after a re-parse, when the requests can no longer be built.
- ``intent_closed``: the provider certainly did not accept the submission.
- ``submitted``: the handle the provider returned for an intent, written before the first
  poll. A handle is keyed by (provider, handle id).
- ``closed``: the handle is finished (all results stored and settled, or the provider
  reported the job as not billable).

An intent without a ``submitted`` line and without ``intent_closed`` is an ambiguous
submission: the provider may have accepted it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from .models import EscalationRequest, SubmitHandle

__all__ = ["HandleStore", "Intent", "HandleRecord", "HandleConflict", "CloseReason"]

CloseReason = Literal["settled", "not_billable"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class HandleConflict(Exception):
    """The provider returned a handle id that is already recorded for another intent."""

    def __init__(self, provider: str, handle_id: str, other_intent: str) -> None:
        super().__init__(f"provider {provider} returned handle {handle_id}, which is already "
                         f"recorded for another submission")
        self.provider = provider
        self.handle_id = handle_id
        self.other_intent = other_intent


@dataclass
class Intent:
    intent_id: str  # the idempotency key of the submission
    provider: str
    model: str
    mode: str
    attempts: dict[str, int]
    max_output_tokens: dict[str, int]
    requests: dict[str, EscalationRequest]
    submitted_on: date | None = None  # the price date of the submission
    closed: str | None = None  # reason, if closed without a handle


@dataclass
class HandleRecord:
    handle: SubmitHandle
    intent: Intent
    open: bool = True


class HandleStore:
    def __init__(self, path: Path, now: Callable[[], datetime] = _utcnow) -> None:
        self.path = Path(path)
        self.now = now

    def _ts(self) -> str:
        dt = self.now()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()

    def _append(self, line: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())

    def _lines(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    # --- writes -------------------------------------------------------------------------
    def add_intent(self, intent_id: str, *, provider: str, model: str, mode: str,
                   requests: Sequence[EscalationRequest], attempts: Mapping[str, int],
                   max_output_tokens: Mapping[str, int],
                   submitted_on: date | None = None) -> None:
        self._append({"ts": self._ts(), "kind": "intent", "intent_id": intent_id,
                      "provider": provider, "model": model, "mode": mode,
                      "submitted_on": None if submitted_on is None
                      else submitted_on.isoformat(),
                      "attempts": {k: int(v) for k, v in attempts.items()},
                      "max_output_tokens": {k: int(v) for k, v in max_output_tokens.items()},
                      "requests": [r.model_dump(mode="json") for r in requests]})

    def close_intent(self, intent_id: str, reason: Literal["not_accepted"]) -> None:
        self._append({"ts": self._ts(), "kind": "intent_closed", "intent_id": intent_id,
                      "reason": reason})

    def add(self, handle: SubmitHandle, *, intent_id: str) -> None:
        """Record the handle of `intent_id`. Raises HandleConflict if (provider, handle id)
        is already recorded for another intent; the same intent again is a no-op."""
        for e in self._lines():
            if (e["kind"] == "submitted" and e["handle"]["provider"] == handle.provider
                    and e["handle"]["handle_id"] == handle.handle_id):
                if e["intent_id"] == intent_id:
                    return
                raise HandleConflict(handle.provider, handle.handle_id, e["intent_id"])
        self._append({"ts": self._ts(), "kind": "submitted", "intent_id": intent_id,
                      "handle": handle.model_dump(mode="json")})

    def close(self, provider: str, handle_id: str, reason: CloseReason) -> None:
        self._append({"ts": self._ts(), "kind": "closed", "provider": provider,
                      "handle_id": handle_id, "reason": reason})

    # --- reads --------------------------------------------------------------------------
    def _parse(self) -> tuple[dict[str, Intent], dict[tuple[str, str], HandleRecord],
                              set[str]]:
        intents: dict[str, Intent] = {}
        handles: dict[tuple[str, str], HandleRecord] = {}
        with_handle: set[str] = set()
        for e in self._lines():
            k = e["kind"]
            if k == "intent":
                intents[e["intent_id"]] = Intent(
                    intent_id=e["intent_id"], provider=e["provider"], model=e["model"],
                    mode=e["mode"], attempts=dict(e["attempts"]),
                    max_output_tokens=dict(e["max_output_tokens"]),
                    requests={r["request_id"]: EscalationRequest.model_validate(r)
                              for r in e["requests"]},
                    submitted_on=(date.fromisoformat(e["submitted_on"])
                                  if e.get("submitted_on") else None))
            elif k == "intent_closed" and e["intent_id"] in intents:
                intents[e["intent_id"]].closed = e["reason"]
            elif k == "submitted":
                h = SubmitHandle.model_validate(e["handle"])
                intent = intents.get(e["intent_id"])
                if intent is None:
                    raise ValueError(f"{self.path}: handle {h.handle_id} without its intent")
                handles[(h.provider, h.handle_id)] = HandleRecord(h, intent)
                with_handle.add(e["intent_id"])
            elif k == "closed":
                rec = handles.get((e["provider"], e["handle_id"]))
                if rec is not None:
                    rec.open = False
        return intents, handles, with_handle

    def record(self, provider: str, handle_id: str) -> HandleRecord | None:
        return self._parse()[1].get((provider, handle_id))

    def open_handles(self, provider: str | None = None) -> list[SubmitHandle]:
        """Submitted and not closed, in submission order."""
        return [r.handle for r in self.open_records(provider)]

    def open_records(self, provider: str | None = None) -> list[HandleRecord]:
        return [r for r in self._parse()[1].values()
                if r.open and (provider is None or r.handle.provider == provider)]

    def intents(self, provider: str | None = None) -> list[Intent]:
        return [i for i in self._parse()[0].values()
                if provider is None or i.provider == provider]

    def max_attempt(self, request_id: str) -> int:
        """Highest attempt number of `request_id` in any intent, or 0."""
        return max((i.attempts[request_id] for i in self._parse()[0].values()
                    if request_id in i.attempts), default=0)

    def intent_of(self, request_id: str, attempt: int) -> Intent | None:
        for i in self._parse()[0].values():
            if i.attempts.get(request_id) == attempt:
                return i
        return None

    def ambiguous_intents(self, provider: str | None = None) -> list[Intent]:
        """Intents with no handle that were not closed as not accepted."""
        intents, _, with_handle = self._parse()
        return [i for i in intents.values()
                if i.intent_id not in with_handle and i.closed is None
                and (provider is None or i.provider == provider)]
