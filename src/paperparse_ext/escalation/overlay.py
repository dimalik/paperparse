"""Overlay sidecar: escalated answers with provenance, never applied to the document (§4.7).

Records are appended to a JSONL file; a status change appends a new record with the same
``overlay_id``. Accepting an overlay needs a validation step outside this package.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from paperparse.model import Document

from .models import KIND_OF_TASK, BasedOn, EscalationRequest, EscalationResult, Task

__all__ = ["Overlay", "OverlayStore", "overlay_id", "resolve_overlays"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Overlay(BaseModel, extra="forbid"):
    overlay_id: str
    source_sha256: str
    item_id: str
    target_id: str | None
    target_kind: Literal["equation", "table", "page"]
    task: Task
    value: dict
    provider: str
    model: str
    request_id: str
    created: str
    based_on: BasedOn
    status: Literal["proposed", "accepted", "rejected"]
    validation: dict | None = None


def overlay_id(request_id: str, provider: str, model: str) -> str:
    return hashlib.sha256(f"{request_id}|{provider}/{model}".encode("utf-8")
                          ).hexdigest()[:24]


class OverlayStore:
    def __init__(self, path: Path, now: Callable[[], datetime] = _utcnow) -> None:
        self.path = Path(path)
        self.now = now

    def _ts(self) -> str:
        dt = self.now()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()

    def _append(self, ov: Overlay) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(ov.model_dump_json() + "\n")

    def _records(self) -> list[Overlay]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [Overlay.model_validate_json(line) for line in f if line.strip()]

    def propose(self, request: EscalationRequest, result: EscalationResult) -> Overlay:
        if result.status != "ok" or result.output is None:
            raise ValueError(f"result of {result.request_id} has status {result.status!r}; "
                             f"only 'ok' results become overlays")
        if result.request_id != request.request_id:
            raise ValueError("result does not belong to the request")
        ov = Overlay(
            overlay_id=overlay_id(request.request_id, result.provider, result.model),
            source_sha256=request.source_sha256, item_id=request.item_id,
            target_id=request.target_id, target_kind=KIND_OF_TASK[request.task],
            task=request.task, value=result.output, provider=result.provider,
            model=result.model, request_id=request.request_id, created=self._ts(),
            based_on=request.based_on, status="proposed", validation=None,
        )
        self._append(ov)
        return ov

    def set_status(self, overlay_id: str, status: Literal["accepted", "rejected"],
                   validation: dict) -> Overlay:
        latest = {o.overlay_id: o for o in self._records()}
        if overlay_id not in latest:
            raise KeyError(f"unknown overlay {overlay_id}")
        ov = latest[overlay_id].model_copy(update={"status": status,
                                                   "validation": validation})
        ov = Overlay.model_validate(ov.model_dump())
        self._append(ov)
        return ov

    def all(self) -> list[Overlay]:
        """Latest record per overlay_id, in order of first appearance."""
        latest: dict[str, Overlay] = {}
        for o in self._records():
            latest[o.overlay_id] = o  # dict keeps first-insertion order
        return list(latest.values())


def _stale(o: Overlay, doc: Document) -> bool:
    b = o.based_on
    return (b.source_sha256 != doc.source.sha256
            or b.model_tag != doc.pipeline.model_tag
            or b.config_hash != doc.pipeline.config_hash)


def resolve_overlays(doc: Document, overlays: Sequence[Overlay]
                     ) -> tuple[dict[str, Overlay], list[Overlay]]:
    """({target_id: newest accepted non-stale overlay}, stale overlays). `doc` is read only."""
    chosen: dict[str, Overlay] = {}
    stale: list[Overlay] = []
    for o in overlays:
        if _stale(o, doc):
            stale.append(o)
            continue
        if o.status != "accepted" or o.target_id is None:
            continue
        cur = chosen.get(o.target_id)
        if cur is None or o.created >= cur.created:
            chosen[o.target_id] = o
    return chosen, stale
