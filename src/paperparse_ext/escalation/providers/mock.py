"""Deterministic in-memory provider for tests and dry runs. Contacts nothing."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Literal

from ..estimate import estimate
from ..pricing import PriceBook
from ..models import EscalationRequest, EscalationResult, SubmitHandle, Usage

__all__ = ["MockProvider"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _mock_output(r: EscalationRequest) -> dict:
    lo = r.local_output
    if r.task == "equation_latex":
        return {"latex": "\\mathrm{MOCK}_{" + r.request_id[:8] + "}",
                "number": lo.get("number")}
    if r.task == "table_grid":
        return {
            "n_rows": int(lo.get("n_rows", 0)), "n_cols": int(lo.get("n_cols", 0)),
            "header_rows": int(lo.get("header_rows", 0)),
            "cells": [{"r": c["r"], "c": c["c"], "rs": c.get("rs", 1),
                       "cs": c.get("cs", 1), "text": c.get("text", "")}
                      for c in lo.get("cells", [])],
        }
    return {"equations": [], "tables": []}


class MockProvider:
    name = "mock"
    supports_batch = True

    def __init__(self, book: PriceBook, *, fail_ids: Sequence[str] = (),
                 refuse_ids: Sequence[str] = (), polls_until_done: int = 1,
                 now: Callable[[], datetime] = _utcnow) -> None:
        self.book = book
        self.fail_ids = set(fail_ids)
        self.refuse_ids = set(refuse_ids)
        self.polls_until_done = polls_until_done
        self.now = now
        self.submit_calls = 0
        self._jobs: dict[str, tuple[list[EscalationRequest], int]] = {}

    def submit(self, requests: Sequence[EscalationRequest], *, model: str,
               mode: Literal["batch", "sync"]) -> SubmitHandle:
        self.submit_calls += 1
        ids = [r.request_id for r in requests]
        hid = hashlib.sha256(("".join(ids) + mode + str(self.submit_calls))
                             .encode("utf-8")).hexdigest()[:16]
        self._jobs[hid] = (list(requests), 0)
        return SubmitHandle(provider=self.name, model=model, mode=mode, handle_id=hid,
                            request_ids=ids, submitted_at=_iso(self.now()))

    def _job(self, handle: SubmitHandle) -> tuple[list[EscalationRequest], int]:
        try:
            return self._jobs[handle.handle_id]
        except KeyError:
            raise KeyError(f"unknown handle {handle.handle_id}") from None

    def poll(self, handle: SubmitHandle) -> Literal["pending", "done", "failed"]:
        reqs, n = self._job(handle)
        if n == -1 or handle.mode == "sync" or n >= self.polls_until_done:
            self._jobs[handle.handle_id] = (reqs, -1)  # -1: done
            return "done"
        self._jobs[handle.handle_id] = (reqs, n + 1)
        return "pending"

    def fetch(self, handle: SubmitHandle) -> list[EscalationResult]:
        reqs, n = self._job(handle)
        if n != -1:
            raise RuntimeError(f"handle {handle.handle_id} is not done")
        now = self.now()
        est = estimate(reqs, "mock/mock-1", mode=handle.mode, on=now.date(), book=self.book)
        by_id = {e.request_id: e for e in est.requests}
        out: list[EscalationResult] = []
        for r in reqs:
            common = dict(request_id=r.request_id, provider=self.name, model=handle.model,
                          mode=handle.mode, received_at=_iso(now))
            zero = Usage(input_tokens=0, output_tokens=0, cost_usd=0.0)
            if r.request_id in self.fail_ids:
                out.append(EscalationResult(status="error", output=None, error="mock failure",
                                            usage=zero, **common))
            elif r.request_id in self.refuse_ids:
                out.append(EscalationResult(status="refused", output=None,
                                            error="mock refusal", usage=zero, **common))
            else:
                e = by_id[r.request_id]
                out.append(EscalationResult(
                    status="ok", output=_mock_output(r), error=None,
                    usage=Usage(input_tokens=e.input_tokens, output_tokens=e.output_tokens,
                                cost_usd=e.cost_usd), **common))
        return out
