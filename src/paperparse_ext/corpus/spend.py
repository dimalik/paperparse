"""Spend ledger and hard caps for paid corpus calls (embeddings, rerank). Standard library only.

Caps, enforced before every paid call with the call's worst-case cost:
- ``MONTH_CAP`` ($2.00): ledger spend of the current calendar month (UTC), embed + rerank together;
- ``COMMAND_CAP`` ($0.50): spend of one command (one ``Budget`` object).
A call that would cross a cap is not made (``CapExceeded``); callers degrade (e.g. to BM25).
Every paid call is appended to the ledger (jsonl) with the provider's ``usage.cost`` when given,
else the estimate. Ledger: ``$PAPERPARSE_SPEND_LEDGER`` or ``~/.cache/paperparse/corpus/spend-ledger.jsonl``.

``Budget(scope="bulk", command_cap=X)`` is the hosted comparison arms' budget (design §0.5, PKG-173):
the command cap must be given explicitly, the monthly everyday cap does not apply, its ledger lines
carry ``"scope": "bulk"`` and ``month_spent()`` does not count them. All bulk spend together is held
under ``BULK_CEILING`` (the user's approved $56).

PKG-20261128-191, committed reservations (provider batch jobs that finish hours after they are submitted):
``Budget.commit(worst, **entry)`` checks the caps with the job's worst case and appends a *pending* ledger line
(``reservation_id``, ``reserved_usd``, ``cost_usd`` 0) before the job is created; ``Budget.settle(rid, cost)`` appends
the line that settles it with the actual cost (``settles``). Until it is settled a pending line counts at its
reserved amount: ``month_spent``, ``bulk_spent`` and every cap check (the $56 ceiling included) see it, also from
another command (a resumed job settles a reservation an earlier command made; ``own=False`` keeps it out of this
command's own cap). A reservation that is never settled (a kill before the job existed) keeps counting: the safe side.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

__all__ = ["MONTH_CAP", "COMMAND_CAP", "BULK_CEILING", "CapExceeded", "Budget", "default_ledger", "month_spent",
           "bulk_spent", "SCOPES", "pending_reservations", "refuse_home_under_tests"]

MONTH_CAP = 2.00
COMMAND_CAP = 0.50
BULK_CEILING = 56.00   # every bulk (comparison-arm) command together, all months (user decision U2)
SCOPES = ("everyday", "bulk")


class CapExceeded(RuntimeError):
    pass


def refuse_home_under_tests(var: str) -> None:
    """Tests never touch the real home cache or ledger: under pytest a default path needs ``var`` set (the test
    trees' conftest sets it to a temporary file)."""
    if os.environ.get("PYTEST_CURRENT_TEST") is not None:
        raise RuntimeError(f"under pytest {var} must point at a temporary file (the real ~/.cache/paperparse is "
                           f"never used by tests)")


def default_ledger() -> Path:
    env = os.environ.get("PAPERPARSE_SPEND_LEDGER")
    if env:
        return Path(env)
    refuse_home_under_tests("PAPERPARSE_SPEND_LEDGER")
    return Path.home() / ".cache/paperparse/corpus/spend-ledger.jsonl"


def _month(ts: float | None = None) -> str:
    return time.strftime("%Y-%m", time.gmtime(ts))


def _lines(ledger: Path) -> list[dict]:
    if not ledger.is_file():
        return []
    out = []
    for line in ledger.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict):
            out.append(e)
    return out


def pending_reservations(ledger: Path, **match) -> dict:
    """``{reservation_id: its pending line}`` of every committed reservation not settled yet (``match``: only lines
    whose fields equal these values, e.g. ``inputs_digest``)."""
    lines = _lines(ledger)
    settled = {e.get("settles") for e in lines if e.get("settles")}
    return {e["reservation_id"]: e for e in lines if e.get("reservation_id") and e["reservation_id"] not in settled
            and all(e.get(k) == v for k, v in match.items())}


def _amount(e: dict, pending: dict) -> float:
    """What a line counts: its cost; a pending reservation also its reserved amount."""
    v = float(e.get("cost_usd") or 0.0)
    if e.get("reservation_id") in pending:
        v += float(e.get("reserved_usd") or 0.0)
    return v


def month_spent(ledger: Path, month: str | None = None) -> float:
    month = month or _month()
    lines = _lines(ledger)
    if not lines:
        return 0.0
    pending = pending_reservations(ledger) if any(e.get("reservation_id") for e in lines) else {}
    total = 0.0
    for e in lines:
        if e.get("month") == month and e.get("scope", "everyday") != "bulk":
            total += _amount(e, pending)
    return total


def bulk_spent(ledger: Path) -> float:
    """Every ``"scope": "bulk"`` ledger line, all months (pending reservations at their reserved amount)."""
    lines = _lines(ledger)
    pending = pending_reservations(ledger) if any(e.get("reservation_id") for e in lines) else {}
    total = 0.0
    for e in lines:
        if e.get("scope") == "bulk":
            total += _amount(e, pending)
    return total


class Budget:
    """One command's view of the caps. Thread-safe; ``reserve`` before a call, ``record`` after."""

    def __init__(self, ledger: Path | None = None, *, month_cap: float = MONTH_CAP,
                 command_cap: float | None = None, scope: str = "everyday"):
        if scope not in SCOPES:
            raise ValueError(f"unknown budget scope {scope!r}; known: {list(SCOPES)}")
        if scope == "bulk" and (command_cap is None or command_cap <= 0):
            raise ValueError("a bulk budget needs an explicit positive command cap (--max-usd)")
        self.ledger = Path(ledger) if ledger else default_ledger()
        self.scope = scope
        self.month_cap = month_cap
        self.command_cap = COMMAND_CAP if command_cap is None else command_cap
        self.spent = 0.0          # this command, actual
        self._reserved = 0.0
        self._committed: dict[str, float] = {}  # this command's pending ledger reservations {rid: worst}
        self._lock = threading.Lock()
        self._month_start = month_spent(self.ledger)
        self._bulk_start = bulk_spent(self.ledger) if scope == "bulk" else 0.0

    def month_total(self) -> float:
        """Everyday spend this month (a bulk budget's own spend is not part of it)."""
        return self._month_start + ((self.spent + self.committed) if self.scope == "everyday" else 0.0)

    def bulk_total(self) -> float:
        return self._bulk_start + ((self.spent + self.committed) if self.scope == "bulk" else 0.0)

    @property
    def committed(self) -> float:
        """This command's reservations written to the ledger and not settled yet."""
        return sum(self._committed.values())

    def reserve(self, worst_usd: float) -> None:
        with self._lock:
            self._check(worst_usd)
            self._reserved += worst_usd

    def _check(self, worst_usd: float) -> None:
        """Raise ``CapExceeded`` when ``worst_usd`` more would cross a cap (under the lock)."""
        held = self.spent + self._reserved + self.committed
        if held + worst_usd > self.command_cap + 1e-12:
            raise CapExceeded(f"per-command cap ${self.command_cap:.2f} would be exceeded "
                              f"(spent ${self.spent:.4f}, pending ${self.committed:.4f}, next call up to "
                              f"${worst_usd:.4f})")
        if self.scope == "bulk":
            if self._bulk_start + held + worst_usd > BULK_CEILING + 1e-12:
                raise CapExceeded(f"bulk ceiling ${BULK_CEILING:.2f} would be exceeded "
                                  f"(bulk ledger ${self._bulk_start + self.spent + self.committed:.4f} incl. "
                                  f"pending reservations, next call up to ${worst_usd:.4f})")
        elif self._month_start + held + worst_usd > self.month_cap + 1e-12:
            raise CapExceeded(f"monthly cap ${self.month_cap:.2f} would be exceeded "
                              f"(month ${self._month_start + self.spent + self.committed:.4f}, next call up to "
                              f"${worst_usd:.4f})")

    def _append(self, e: dict) -> None:
        if self.scope == "bulk":
            e["scope"] = "bulk"
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def commit(self, worst_usd: float, **entry) -> str:
        """Check the caps with ``worst_usd`` and append a pending reservation line; returns its id. It counts at
        ``worst_usd`` everywhere until ``settle``."""
        with self._lock:
            self._check(worst_usd)
            rid = uuid.uuid4().hex
            e = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "month": _month(), "cost_usd": 0.0,
                 "reserved_usd": round(float(worst_usd), 8), "reservation_id": rid, "status": "pending", **entry}
            self._append(e)
            self._committed[rid] = float(worst_usd)
            return rid

    def settle(self, rid: str, cost_usd: float, **entry) -> bool:
        """Settle reservation ``rid`` with the actual cost (a new ledger line ``settles: rid``); ``False`` and no line
        when ``rid`` is not pending in the ledger (already settled, or unknown). A reservation this command committed
        becomes this command's spend; an earlier command's (a resumed job) only moves the ledger totals read at start
        (the ceiling), never this command's own cap."""
        with self._lock:
            pend = pending_reservations(self.ledger)
            if rid not in pend:
                self._committed.pop(rid, None)
                return False
            worst = self._committed.pop(rid, None)
            if worst is not None:
                self.spent += float(cost_usd)
            else:
                prev = float((pend.get(rid) or {}).get("reserved_usd") or 0.0)
                if self.scope == "bulk":
                    self._bulk_start += float(cost_usd) - prev
                else:
                    self._month_start += float(cost_usd) - prev
            e = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "month": _month(),
                 "cost_usd": round(float(cost_usd), 8), "settles": rid, **entry}
            self._append(e)
            return True

    def record(self, worst_usd: float, cost_usd: float, **entry) -> None:
        """Release the reservation and append the actual cost to the ledger."""
        with self._lock:
            self._reserved = max(0.0, self._reserved - worst_usd)
            self.spent += cost_usd
            e = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "month": _month(),
                 "cost_usd": round(cost_usd, 8), **entry}
            if self.scope == "bulk":
                e["scope"] = "bulk"
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def release(self, worst_usd: float) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - worst_usd)
