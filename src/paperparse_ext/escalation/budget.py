"""Spending caps with an append-only ledger (design §4.6).

State is rebuilt from the ledger on every call, so several processes may append to it.
The committed amount of a request is its settled sum plus its open reservation.
A ``hold`` line marks an open reservation as held (money that may already be owed); it
changes no amount. A later reserve, settle or release line of the request clears the mark.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel

from .estimate import Estimate
from .models import EscalationRequest, EscalationResult, Money

__all__ = ["BudgetConfig", "BudgetExceeded", "Budget", "HoldEvent"]

HoldEvent = Literal["submit_ambiguous", "fetch_protocol_error", "fetch_missing_result"]
_HOLD_EVENTS = frozenset(get_args(HoldEvent))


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


@dataclass
class _Req:
    settled: list[_Amount] = field(default_factory=list)
    open: _Amount | None = None
    held: str | None = None  # hold event of the open reservation, if any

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
                amt = _Amount(usd, _day(e["ts"]), e["source_sha256"],
                              e.get("provider"), e.get("model"))
                if e["kind"] == "reserve":
                    r.open = amt
                    r.held = None
                elif e["kind"] == "settle":
                    r.open = None
                    r.held = None
                    r.settled.append(amt)
                elif e["kind"] == "release":
                    r.open = None
                    r.held = None
                elif e["kind"] == "hold":
                    r.held = e.get("event")
        return reqs

    @staticmethod
    def _committed(state: dict[str, _Req]) -> list[_Amount]:
        return [a for r in state.values() for a in r.committed()]

    # --- API ----------------------------------------------------------------------
    def reserve(self, requests: Sequence[EscalationRequest], est: Estimate) -> None:
        """Reserve every request of `est` or nothing (BudgetExceeded / ValueError)."""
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
        for re in est.requests:
            if re.cost_usd > cfg.max_usd_per_request:
                raise BudgetExceeded("per_request", cfg.max_usd_per_request, re.cost_usd)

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
        would = sum(a.usd for a in committed if a.day == today) + new_total
        if would > cfg.max_usd_per_day:
            raise BudgetExceeded("per_day", cfg.max_usd_per_day, would)
        would = sum(a.usd for a in committed) + new_total
        if would > cfg.max_usd_total:
            raise BudgetExceeded("total", cfg.max_usd_total, would)

        self._append([{"ts": ts, "kind": "reserve", "request_id": re.request_id,
                       "source_sha256": sha_of[re.request_id], "provider": est.provider,
                       "model": est.model, "usd": re.cost_usd} for re in est.requests])

    def settle(self, result: EscalationResult, source_sha256: str) -> None:
        self._append([{"ts": self._ts(), "kind": "settle", "request_id": result.request_id,
                       "source_sha256": source_sha256, "provider": result.provider,
                       "model": result.model, "usd": result.usage.cost_usd}])

    def release(self, request_id: str) -> None:
        cur = self._state().get(request_id)
        if cur is None or cur.open is None:
            return
        self._append([{"ts": self._ts(), "kind": "release", "request_id": request_id,
                       "source_sha256": cur.open.source_sha256,
                       "provider": cur.open.provider, "model": cur.open.model,
                       "usd": 0.0}])

    def hold(self, request_id: str, event: HoldEvent, detail: str = "") -> None:
        """Mark the open reservation of `request_id` as held. It stays open and counted.

        `detail` must never carry provider message text; callers pass a type name or a
        fixed reason code.
        """
        if event not in _HOLD_EVENTS:
            raise ValueError(f"unknown hold event {event!r}")
        cur = self._state().get(request_id)
        if cur is None or cur.open is None:
            raise ValueError(f"request {request_id} has no open reservation to hold")
        self._append([{"ts": self._ts(), "kind": "hold", "request_id": request_id,
                       "source_sha256": cur.open.source_sha256,
                       "provider": cur.open.provider, "model": cur.open.model,
                       "usd": cur.open.usd, "event": event, "detail": detail}])

    def spent(self) -> dict:
        """{"total", "today", "per_paper": {sha: usd}, "open_reservations": {id: usd},
        "held": {id: event}} (held: open reservations carrying a hold mark)."""
        state = self._state()
        committed = self._committed(state)
        today = _day(self._ts())
        per_paper: dict[str, float] = {}
        for a in committed:
            per_paper[a.source_sha256] = per_paper.get(a.source_sha256, 0.0) + a.usd
        return {
            "total": sum(a.usd for a in committed),
            "today": sum(a.usd for a in committed if a.day == today),
            "per_paper": per_paper,
            "open_reservations": {rid: r.open.usd for rid, r in state.items()
                                  if r.open is not None},
            "held": {rid: r.held for rid, r in state.items()
                     if r.open is not None and r.held is not None},
        }
