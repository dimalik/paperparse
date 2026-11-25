"""Spend ledger and hard caps for paid corpus calls (embeddings, rerank). Standard library only.

Caps, enforced before every paid call with the call's worst-case cost:
- ``MONTH_CAP`` ($2.00): ledger spend of the current calendar month (UTC), embed + rerank together;
- ``COMMAND_CAP`` ($0.50): spend of one command (one ``Budget`` object).
A call that would cross a cap is not made (``CapExceeded``); callers degrade (e.g. to BM25).
Every paid call is appended to the ledger (jsonl) with the provider's ``usage.cost`` when given,
else the estimate. Ledger: ``$PAPERPARSE_SPEND_LEDGER`` or ``~/.cache/paperparse/corpus/spend-ledger.jsonl``.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

__all__ = ["MONTH_CAP", "COMMAND_CAP", "CapExceeded", "Budget", "default_ledger", "month_spent"]

MONTH_CAP = 2.00
COMMAND_CAP = 0.50


class CapExceeded(RuntimeError):
    pass


def default_ledger() -> Path:
    env = os.environ.get("PAPERPARSE_SPEND_LEDGER")
    return Path(env) if env else Path.home() / ".cache/paperparse/corpus/spend-ledger.jsonl"


def _month(ts: float | None = None) -> str:
    return time.strftime("%Y-%m", time.gmtime(ts))


def month_spent(ledger: Path, month: str | None = None) -> float:
    month = month or _month()
    if not ledger.is_file():
        return 0.0
    total = 0.0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("month") == month:
            total += float(e.get("cost_usd") or 0.0)
    return total


class Budget:
    """One command's view of the caps. Thread-safe; ``reserve`` before a call, ``record`` after."""

    def __init__(self, ledger: Path | None = None, *, month_cap: float = MONTH_CAP,
                 command_cap: float = COMMAND_CAP):
        self.ledger = Path(ledger) if ledger else default_ledger()
        self.month_cap = month_cap
        self.command_cap = command_cap
        self.spent = 0.0          # this command, actual
        self._reserved = 0.0
        self._lock = threading.Lock()
        self._month_start = month_spent(self.ledger)

    def month_total(self) -> float:
        return self._month_start + self.spent

    def reserve(self, worst_usd: float) -> None:
        with self._lock:
            cmd = self.spent + self._reserved + worst_usd
            month = self._month_start + self.spent + self._reserved + worst_usd
            if cmd > self.command_cap + 1e-12:
                raise CapExceeded(f"per-command cap ${self.command_cap:.2f} would be exceeded "
                                  f"(spent ${self.spent:.4f}, next call up to ${worst_usd:.4f})")
            if month > self.month_cap + 1e-12:
                raise CapExceeded(f"monthly cap ${self.month_cap:.2f} would be exceeded "
                                  f"(month ${self._month_start + self.spent:.4f}, next call up to ${worst_usd:.4f})")
            self._reserved += worst_usd

    def record(self, worst_usd: float, cost_usd: float, **entry) -> None:
        """Release the reservation and append the actual cost to the ledger."""
        with self._lock:
            self._reserved = max(0.0, self._reserved - worst_usd)
            self.spent += cost_usd
            e = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "month": _month(),
                 "cost_usd": round(cost_usd, 8), **entry}
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def release(self, worst_usd: float) -> None:
        with self._lock:
            self._reserved = max(0.0, self._reserved - worst_usd)
