"""Spending caps with an append-only ledger (design §4.6).

State is rebuilt from the ledger on every call, so several processes may append to it.
The committed amount of a request is its settled sum plus its open reservation.
A ``hold`` line marks an open reservation as held (money that may already be owed); it
changes no amount. A later reserve, settle or release line of the request clears the mark.

Every read-check-append (reserve, settle, release, hold) runs under one inter-process lock:
an exclusive ``flock`` on ``<ledger>.lock``. Two processes therefore cannot pass the caps
together. Every append is flushed and fsynced before the call returns.

Every reserve line carries the request's attempt number (1, 2, ...), assigned under the lock.
Settle, release and hold lines carry the attempt they belong to; a result settles only the
reservation of its own attempt.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel

from .estimate import Estimate
from .models import EscalationRequest, EscalationResult, Money

__all__ = ["BudgetConfig", "BudgetExceeded", "Budget", "HoldEvent", "SettleOutcome"]

HoldEvent = Literal["submit_ambiguous", "fetch_protocol_error", "fetch_missing_result",
                    "fetch_error", "handle_write_failed", "handle_conflict", "poll_error",
                    "result_conflict",
                    "poll_exhausted", "provider_failed"]
SettleOutcome = Literal["settled", "duplicate", "without_reservation"]
_HOLD_EVENTS = frozenset(get_args(HoldEvent))


_fsync = os.fsync  # module-level, so a test can count the ledger's own fsyncs


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class BudgetConfig(BaseModel, extra="forbid"):
    # 0 is allowed and means "nothing may be spent".
    max_usd_per_request: Money = 0.50
    max_usd_per_paper: Money = 2.00
    max_usd_per_day: Money = 5.00
    max_usd_total: Money = 25.00


class BudgetExceeded(RuntimeError):
    def __init__(self, cap: str, limit: float, would_be: float) -> None:
        super().__init__(f"budget cap {cap} exceeded: {would_be:.6f} > {limit:.6f} USD")
        self.cap = cap
        self.limit = limit
        self.would_be = would_be


@dataclass
class _Amount:
    usd: float
    day: date
    source_sha256: str
    provider: str | None = None
    model: str | None = None
    attempt: int | None = None  # attempt number of the request (1, 2, ...)


@dataclass
class _Req:
    settled: list[_Amount] = field(default_factory=list)
    open: _Amount | None = None
    held: str | None = None  # hold event of the open reservation, if any
    n_reserves: int = 0  # reserve lines seen
    max_attempt: int = 0  # highest attempt number on any line of the request

    def day_committed(self, today: date) -> list[_Amount]:
        """What may be billed today: settled today, plus the open reservation (any date)."""
        return ([a for a in self.settled if a.day == today]
                + ([self.open] if self.open is not None else []))

    def committed(self) -> list[_Amount]:
        return self.settled + ([self.open] if self.open is not None else [])


def _day(ts: str) -> date:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.date()


class Budget:
    def __init__(self, ledger_path: Path, cfg: BudgetConfig = BudgetConfig(),
                 now: Callable[[], datetime] = _utcnow) -> None:
        self.path = Path(ledger_path)
        self.cfg = cfg
        self.now = now
        self._tlock = threading.RLock()
        self._depth = 0

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Exclusive inter-process lock on the ledger; re-entrant within this object.

        The runner also holds it around its own check-then-reserve step and around the
        store-settle-overlay writes of a fetched result."""
        with self._tlock:
            if self._depth:
                self._depth += 1
                try:
                    yield
                finally:
                    self._depth -= 1
                return
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.lock_path, "a+b") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                self._depth = 1
                try:
                    yield
                finally:
                    self._depth = 0
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    _locked = locked  # earlier name

    # --- ledger -------------------------------------------------------------------
    def _ts(self) -> str:
        dt = self.now()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()

    def _append(self, lines: list[dict]) -> None:
        if not lines:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n"
                       for x in lines)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            _fsync(f.fileno())

    def _state(self) -> dict[str, _Req]:
        reqs: dict[str, _Req] = {}
        if not self.path.exists():
            return reqs
        with open(self.path, encoding="utf-8") as f:
            for n, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                e = json.loads(line)
                usd = float(e["usd"])
                if not math.isfinite(usd) or usd < 0:
                    raise ValueError(f"ledger {self.path} line {n}: invalid usd")
                r = reqs.setdefault(e["request_id"], _Req())
                attempt = e.get("attempt")
                if e["kind"] == "reserve":
                    r.n_reserves += 1
                    if attempt is None:
                        attempt = r.n_reserves
                if attempt is not None:
                    r.max_attempt = max(r.max_attempt, int(attempt))
                amt = _Amount(usd, _day(e["ts"]), e["source_sha256"],
                              e.get("provider"), e.get("model"), attempt)
                if e["kind"] == "reserve":
                    r.open = amt
                    r.held = None
                elif e["kind"] == "settle":
                    if r.open is not None and (attempt is None
                                               or r.open.attempt == attempt):
                        r.open = None
                        r.held = None
                    r.settled.append(amt)
                elif e["kind"] == "release":
                    if r.open is not None and (attempt is None
                                               or r.open.attempt == attempt):
                        r.open = None
                        r.held = None
                elif e["kind"] == "hold":
                    if r.open is not None and (attempt is None
                                               or r.open.attempt == attempt):
                        r.held = e.get("event")
        return reqs

    @staticmethod
    def _committed(state: dict[str, _Req]) -> list[_Amount]:
        return [a for r in state.values() for a in r.committed()]

    @staticmethod
    def _today(state: dict[str, _Req], today: date) -> float:
        """Daily-cap measure: settled today plus every open (or held) reservation."""
        return sum(a.usd for r in state.values() for a in r.day_committed(today))

    # --- API ----------------------------------------------------------------------
    def reserve(self, requests: Sequence[EscalationRequest], est: Estimate, *,
                attempt_floor: Mapping[str, int] | None = None) -> dict[str, int]:
        """Reserve every request of `est` or nothing (BudgetExceeded / ValueError).

        The read of the ledger, the cap checks and the append run under one lock.
        Returns the attempt number assigned to each request id: 1 + the highest attempt of
        the request seen in the ledger or in `attempt_floor` (the runner passes the highest
        attempt found in the result store and the intents), so numbers never restart."""
        with self.locked():
            return self._reserve(requests, est, attempt_floor or {})

    def _reserve(self, requests: Sequence[EscalationRequest], est: Estimate,
                 attempt_floor: Mapping[str, int]) -> dict[str, int]:
        sha_of = {r.request_id: r.source_sha256 for r in requests}
        state = self._state()
        for re in est.requests:
            if re.request_id not in sha_of:
                raise ValueError(f"request {re.request_id} of the estimate is not in "
                                 f"`requests`")
            cur = state.get(re.request_id)
            if cur is not None and cur.open is not None:
                raise ValueError(f"request {re.request_id} already has an open reservation")
        ids = [re.request_id for re in est.requests]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate request ids in the estimate")

        cfg = self.cfg
        for re in est.requests:  # summed over every attempt of the request
            cur = state.get(re.request_id)
            would = (sum(a.usd for a in cur.committed()) if cur is not None else 0.0) \
                + re.cost_usd
            if would > cfg.max_usd_per_request:
                raise BudgetExceeded("per_request", cfg.max_usd_per_request, would)

        committed = self._committed(state)
        new_by_paper: dict[str, float] = {}
        for re in est.requests:
            sha = sha_of[re.request_id]
            new_by_paper[sha] = new_by_paper.get(sha, 0.0) + re.cost_usd
        for sha, new in new_by_paper.items():
            would = sum(a.usd for a in committed if a.source_sha256 == sha) + new
            if would > cfg.max_usd_per_paper:
                raise BudgetExceeded("per_paper", cfg.max_usd_per_paper, would)

        ts = self._ts()
        today = _day(ts)
        new_total = sum(re.cost_usd for re in est.requests)
        would = self._today(state, today) + new_total
        if would > cfg.max_usd_per_day:
            raise BudgetExceeded("per_day", cfg.max_usd_per_day, would)
        would = sum(a.usd for a in committed) + new_total
        if would > cfg.max_usd_total:
            raise BudgetExceeded("total", cfg.max_usd_total, would)

        attempts: dict[str, int] = {}
        for re in est.requests:
            cur = state.get(re.request_id)
            seen = max(cur.n_reserves, cur.max_attempt) if cur is not None else 0
            attempts[re.request_id] = max(seen, int(attempt_floor.get(re.request_id, 0))) + 1
        self._append([{"ts": ts, "kind": "reserve", "request_id": re.request_id,
                       "source_sha256": sha_of[re.request_id], "provider": est.provider,
                       "model": est.model, "usd": re.cost_usd,
                       "attempt": attempts[re.request_id]} for re in est.requests])
        return attempts

    def settle(self, result: EscalationResult, source_sha256: str, *,
               attempt: int | None = None, usd: float | None = None,
               flags: Sequence[str] = ()) -> None:
        """Unconditional settle line (an operator's manual settle). `usd` defaults to the
        billed cost of `result`. The runner uses `settle_attempt`."""
        with self.locked():
            self._settle_line(result, source_sha256, attempt, usd, flags)

    def _settle_line(self, result: EscalationResult, source_sha256: str,
                     attempt: int | None, usd: float | None, flags: Sequence[str]) -> None:
        amount = result.usage.cost_usd if usd is None else float(usd)
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("settle amount must be finite and >= 0")
        line = {"ts": self._ts(), "kind": "settle", "request_id": result.request_id,
                "source_sha256": source_sha256, "provider": result.provider,
                "model": result.model, "usd": amount}
        if attempt is not None:
            line["attempt"] = attempt
        if flags:
            line["flags"] = list(flags)
        self._append([line])

    def settle_attempt(self, result: EscalationResult, source_sha256: str, attempt: int,
                       *, usd: float | None = None, flags: Sequence[str] = ()
                       ) -> SettleOutcome:
        """Settle the billed `result` of (request id, `attempt`), under the lock.

        - a settle line of this attempt exists → ``duplicate``, nothing written;
        - the open reservation is of this attempt → settled (``settled``);
        - otherwise (released by hand, lost line, or a newer attempt is open) the billed
          result is still settled, flagged ``settled_without_reservation``, and counts
          against the caps (``without_reservation``). A billed result is never dropped.
        """
        with self.locked():
            cur = self._state().get(result.request_id)
            if cur is not None and any(a.attempt == attempt for a in cur.settled):
                return "duplicate"
            if cur is not None and cur.open is not None and cur.open.attempt == attempt:
                self._settle_line(result, source_sha256, attempt, usd, flags)
                return "settled"
            self._settle_line(result, source_sha256, attempt, usd,
                              [*flags, "settled_without_reservation"])
            return "without_reservation"

    def is_settled(self, request_id: str, attempt: int) -> bool:
        with self.locked():
            cur = self._state().get(request_id)
        return cur is not None and any(a.attempt == attempt for a in cur.settled)

    def release(self, request_id: str, *, attempt: int | None = None) -> bool:
        """Release the open reservation (of `attempt`, if given); True if one was released."""
        with self.locked():
            cur = self._state().get(request_id)
            if cur is None or cur.open is None:
                return False
            if attempt is not None and cur.open.attempt != attempt:
                return False
            self._append([{"ts": self._ts(), "kind": "release", "request_id": request_id,
                           "source_sha256": cur.open.source_sha256,
                           "provider": cur.open.provider, "model": cur.open.model,
                           "usd": 0.0, "attempt": cur.open.attempt}])
            return True

    def hold(self, request_id: str, event: HoldEvent, detail: str = "") -> None:
        """Mark the open reservation of `request_id` as held. It stays open and counted.

        `detail` must never carry provider message text; callers pass a type name or a
        fixed reason code.
        """
        if event not in _HOLD_EVENTS:
            raise ValueError(f"unknown hold event {event!r}")
        with self.locked():
            cur = self._state().get(request_id)
            if cur is None or cur.open is None:
                raise ValueError(f"request {request_id} has no open reservation to hold")
            self._append([{"ts": self._ts(), "kind": "hold", "request_id": request_id,
                           "source_sha256": cur.open.source_sha256,
                           "provider": cur.open.provider, "model": cur.open.model,
                           "usd": cur.open.usd, "event": event, "detail": detail,
                           "attempt": cur.open.attempt}])

    def open_reservations(self) -> dict[str, dict]:
        """{request_id: {"usd", "provider", "model", "source_sha256", "attempt", "held"}}."""
        with self.locked():
            state = self._state()
        return {rid: {"usd": r.open.usd, "provider": r.open.provider,
                      "model": r.open.model, "source_sha256": r.open.source_sha256,
                      "attempt": r.open.attempt, "held": r.held}
                for rid, r in state.items() if r.open is not None}

    def spent(self) -> dict:
        """{"total", "today", "per_paper": {sha: usd}, "open_reservations": {id: usd},
        "held": {id: event}}. "today" is the daily-cap measure: settled today plus every open
        reservation of any date; held: open reservations carrying a hold mark."""
        with self.locked():
            state = self._state()
        committed = self._committed(state)
        today = _day(self._ts())
        per_paper: dict[str, float] = {}
        for a in committed:
            per_paper[a.source_sha256] = per_paper.get(a.source_sha256, 0.0) + a.usd
        return {
            "total": sum(a.usd for a in committed),
            "today": self._today(state, today),
            "per_paper": per_paper,
            "open_reservations": {rid: r.open.usd for rid, r in state.items()
                                  if r.open is not None},
            "held": {rid: r.held for rid, r in state.items()
                     if r.open is not None and r.held is not None},
        }
