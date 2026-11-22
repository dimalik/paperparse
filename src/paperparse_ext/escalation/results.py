"""Append-only JSONL store of escalation results."""

from __future__ import annotations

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

    def _all(self) -> list[EscalationResult]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.append(EscalationResult.model_validate_json(line))
        return out

    def get(self, request_id: str, provider: str, model: str) -> EscalationResult | None:
        hit = None
        for r in self._all():
            if (r.request_id, r.provider, r.model) == (request_id, provider, model):
                hit = r
        return hit

    def has_ok(self, request_id: str, provider: str, model: str) -> bool:
        return any((r.request_id, r.provider, r.model, r.status)
                   == (request_id, provider, model, "ok") for r in self._all())
