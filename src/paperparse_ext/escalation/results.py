"""Append-only JSONL store of escalation results.

The runner stores a result at most once per (request id, attempt), with ``attempt`` set,
flushed and fsynced before the result is settled.
"""

from __future__ import annotations

import os
from pathlib import Path

from .models import EscalationResult

__all__ = ["ResultStore"]


class ResultStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def add(self, result: EscalationResult) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(result.model_dump_json() + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _all(self) -> list[EscalationResult]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(EscalationResult.model_validate_json(line))
        return out

    def all_for(self, request_id: str, provider: str, model: str) -> list[EscalationResult]:
        """Every stored result of this request, provider and model, in store order."""
        return [r for r in self._all()
                if (r.request_id, r.provider, r.model) == (request_id, provider, model)]

    def get_attempt(self, request_id: str, provider: str, model: str,
                    attempt: int) -> EscalationResult | None:
        """The stored result of (request id, provider, model, attempt), if any."""
        for r in self._all():
            if (r.request_id, r.provider, r.model, r.attempt) == (request_id, provider,
                                                                   model, attempt):
                return r
        return None

    def max_attempt(self, request_id: str) -> int:
        """Highest attempt number stored for `request_id` (any provider and model), or 0."""
        return max((r.attempt for r in self._all()
                    if r.request_id == request_id and r.attempt is not None), default=0)

    def get(self, request_id: str, provider: str, model: str) -> EscalationResult | None:
        hit = None
        for r in self._all():
            if (r.request_id, r.provider, r.model) == (request_id, provider, model):
                hit = r
        return hit

    def has_ok(self, request_id: str, provider: str, model: str) -> bool:
        return any((r.request_id, r.provider, r.model, r.status)
                   == (request_id, provider, model, "ok") for r in self._all())
