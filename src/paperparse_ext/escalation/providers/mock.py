"""Deterministic in-memory provider for tests and dry runs. Contacts nothing."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from ..estimate import estimate
from ..pricing import PriceBook, price_for
from ..models import EscalationRequest, EscalationResult, SubmitHandle, Usage
from .base import Billing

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
    """Deterministic provider for tests and dry runs. Contacts nothing.

    - `job_failed`: poll reports ``failed`` instead of ``done``; `billing`: the answer of
      `reconcile`.
    - `overrun_ids`: bill 100 output tokens above the limit; `misbill_ids`: report half the
      true cost (to exercise the settle check).
    - The idempotency key is honoured: a second submit with a known key returns the first
      submission's handle and creates no second job (``jobs_created`` counts jobs).
    - `state_path`: keep the jobs in a JSON file instead of memory, so that another process
      (a restart) can poll and fetch them.
    """

    name = "mock"
    supports_batch = True

    def __init__(self, book: PriceBook, *, fail_ids: Sequence[str] = (),
                 refuse_ids: Sequence[str] = (), polls_until_done: int = 1,
                 job_failed: bool = False, billing: Billing = "unknown",
                 overrun_ids: Sequence[str] = (), misbill_ids: Sequence[str] = (),
                 state_path: Path | None = None,
                 now: Callable[[], datetime] = _utcnow) -> None:
        self.book = book
        self.fail_ids = set(fail_ids)
        self.refuse_ids = set(refuse_ids)
        self.polls_until_done = polls_until_done
        self.job_failed = job_failed
        self.billing = billing
        self.overrun_ids = set(overrun_ids)
        self.misbill_ids = set(misbill_ids)
        self.state_path = Path(state_path) if state_path is not None else None
        self.now = now
        self.submit_calls = 0
        self.poll_calls = 0
        self.reconcile_calls = 0
        self.max_output_tokens: dict[str, int] = {}
        # handle id -> {"requests": [json], "n": polls (-1 done), "key", "mode", "model",
        #               "submitted_at"}
        self._jobs: dict[str, dict] = {}
        self._load()

    # --- provider-side state ------------------------------------------------------------
    def _load(self) -> None:
        if self.state_path is not None and self.state_path.exists():
            self._jobs = json.loads(self.state_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.state_path is None:
            return
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(self._jobs), encoding="utf-8")
        os.replace(tmp, self.state_path)

    @property
    def jobs_created(self) -> int:
        return len(self._jobs)

    def _handle_of(self, hid: str) -> SubmitHandle:
        j = self._jobs[hid]
        return SubmitHandle(provider=self.name, model=j["model"], mode=j["mode"],
                            handle_id=hid,
                            request_ids=[r["request_id"] for r in j["requests"]],
                            submitted_at=j["submitted_at"])

    def submit(self, requests: Sequence[EscalationRequest], *, model: str,
               mode: Literal["batch", "sync"], max_output_tokens: Mapping[str, int],
               idempotency_key: str) -> SubmitHandle:
        self.submit_calls += 1
        self._load()
        ids = [r.request_id for r in requests]
        missing = [i for i in ids if i not in max_output_tokens]
        if missing:
            raise ValueError(f"no output-token limit for {', '.join(missing)}")
        if not idempotency_key:
            raise ValueError("an idempotency key is required")
        for hid, j in self._jobs.items():
            if j["key"] == idempotency_key:
                return self._handle_of(hid)  # same submission: no second job, one bill
        self.max_output_tokens.update({i: int(max_output_tokens[i]) for i in ids})
        hid = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:16]
        self._jobs[hid] = {"requests": [r.model_dump(mode="json") for r in requests],
                           "n": 0, "key": idempotency_key, "mode": mode, "model": model,
                           "submitted_at": _iso(self.now()),
                           "max_output_tokens": {i: int(max_output_tokens[i]) for i in ids}}
        self._save()
        return self._handle_of(hid)

    def _job(self, handle: SubmitHandle) -> dict:
        self._load()
        try:
            return self._jobs[handle.handle_id]
        except KeyError:
            raise KeyError(f"unknown handle {handle.handle_id}") from None

    def poll(self, handle: SubmitHandle) -> Literal["pending", "done", "failed"]:
        self.poll_calls += 1
        j = self._job(handle)
        if j["n"] == -1 or j["mode"] == "sync" or j["n"] >= self.polls_until_done:
            if self.job_failed:
                return "failed"
            j["n"] = -1  # done
            self._save()
            return "done"
        j["n"] += 1
        self._save()
        return "pending"

    def reconcile(self, handle: SubmitHandle) -> Billing:
        self._job(handle)
        self.reconcile_calls += 1
        return self.billing

    def fetch(self, handle: SubmitHandle) -> list[EscalationResult]:
        j = self._job(handle)
        if j["n"] != -1:
            raise RuntimeError(f"handle {handle.handle_id} is not done")
        reqs = [EscalationRequest.model_validate(r) for r in j["requests"]]
        limits = j["max_output_tokens"]
        mode = j["mode"]
        now = self.now()
        est = estimate(reqs, "mock/mock-1", mode=mode, on=now.date(), book=self.book)
        by_id = {e.request_id: e for e in est.requests}
        out: list[EscalationResult] = []
        for r in reqs:
            common = dict(request_id=r.request_id, provider=self.name, model=j["model"],
                          mode=mode, received_at=_iso(now))
            zero = Usage(input_tokens=0, output_tokens=0, cost_usd=0.0)
            if r.request_id in self.fail_ids:
                out.append(EscalationResult(status="error", output=None, error="mock failure",
                                            usage=zero, **common))
            elif r.request_id in self.refuse_ids:
                out.append(EscalationResult(status="refused", output=None,
                                            error="mock refusal", usage=zero, **common))
            else:
                e = by_id[r.request_id]
                n_out, cost = e.output_tokens, e.cost_usd
                if r.request_id in self.overrun_ids:
                    p = price_for(self.book, self.name, "mock-1", now.date())
                    p_out = (p.out_usd_per_mtok if mode == "sync"
                             else p.batch_out_usd_per_mtok)
                    assert p_out is not None
                    n_out = limits[r.request_id] + 100
                    cost = e.cost_usd + (n_out - e.output_tokens) * p_out / 1e6
                if r.request_id in self.misbill_ids:
                    cost = cost / 2
                out.append(EscalationResult(
                    status="ok", output=_mock_output(r), error=None,
                    usage=Usage(input_tokens=e.input_tokens, output_tokens=n_out,
                                cost_usd=cost), **common))
        return out
