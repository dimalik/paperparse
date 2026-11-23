"""Phases of the restart / two-process tests of PKG-146 amendment (a).

Run as ``python escalation_restart_phases.py PHASE ROOT [ARG]``. Each phase is one Python
process; processes share only the files under ROOT (ledger, results, handles, overlays and
the mock provider's job file). The last stdout line is a JSON summary. A "crash" is
``os._exit(3)``: no cleanup, no exception handler runs.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import paperparse_ext.escalation as esc
from paperparse_ext.escalation import (
    BasedOn, Budget, EscalationRequest, MockProvider, OverlayStore, ResultStore,
    load_pricebook, run_escalation,
)

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ON = date(2026, 11, 20)
SHA = "a" * 64
BOOK = load_pricebook()


def req(rid: str) -> EscalationRequest:
    return EscalationRequest(
        request_id=rid, source_sha256=SHA, item_id="eq-001", target_id="eq-001",
        task="equation_latex", prompt_version="escalate/equation_latex/v0", priority="normal",
        images=[], text_layer="", local_output={}, reasons=[],
        based_on=BasedOn(source_sha256=SHA, model_tag=None, config_hash="c",
                         local_output_sha256="0" * 64))


def crash(*_a, **_k):
    sys.stdout.flush()
    os._exit(3)


def _scope(reqs):
    """The supplied requests as resume scope: each paper with its complete request set."""
    by: dict = {}
    for r in reqs:
        by.setdefault(r.source_sha256, []).append(r)
    return [esc.Paper(sha, tuple(v)) for sha, v in by.items()]


class Env:
    def __init__(self, root: Path, budget_cls=Budget, overlay_cls=OverlayStore,
                 handles_cls=None):
        self.root = root
        self.budget = budget_cls(root / "ledger.jsonl", now=lambda: T0)
        self.results = ResultStore(root / "results.jsonl")
        self.overlays = overlay_cls(root / "overlays.jsonl", now=lambda: T0)
        self.handles = (handles_cls or esc.HandleStore)(root / "handles.jsonl")

    def mock(self, cls=MockProvider, shared=True, **kw):
        if shared:  # provider-side job state on disk, visible to the next process
            kw["state_path"] = self.root / "mock.json"
        return cls(BOOK, now=lambda: T0, **kw)

    def run(self, reqs, p, mode="batch", **kw):
        return run_escalation(reqs, provider=p, model="mock", mode=mode, book=BOOK,
                              budget=self.budget, results=self.results,
                              overlays=self.overlays, on=ON, handles=self.handles, **kw)

    def resume(self, reqs, p, **kw):
        return esc.resume_escalation(_scope(reqs), provider=p, budget=self.budget,
                                     results=self.results, overlays=self.overlays,
                                     book=BOOK, on=ON, handles=self.handles, **kw)


class SubmitTimeout(MockProvider):
    def submit(self, *a, **k):
        self.submit_calls += 1
        raise TimeoutError("did the provider accept it?")


def summary(env: Env, p=None, **extra) -> dict:
    s = env.budget.spent()
    return {"submits": None if p is None else p.submit_calls,
            "open": sorted(s["open_reservations"]), "held": s["held"],
            "total": s["total"], "n_overlays": len(env.overlays.all()), **extra}


def main() -> None:
    phase, root = sys.argv[1], Path(sys.argv[2])
    arg = sys.argv[3] if len(sys.argv) > 3 else ""
    r = [req("r1")]
    out: dict = {}

    if phase == "A1":  # error result stored, crash before it is settled
        class CrashSettle(Budget):
            settle = crash
            settle_attempt = crash
        env = Env(root, budget_cls=CrashSettle)
        env.run(r, env.mock(fail_ids=["r1"]))
        out = {"unexpected": "no crash"}
    elif phase == "A2":  # restart: resume settles the stored result of its own attempt
        env = Env(root)
        p = env.mock(fail_ids=["r1"])
        res = env.resume(r, p)
        out = summary(env, p, resumed=[x.status for x in res])
    elif phase == "A3":  # retry; submit outcome unknown
        env = Env(root)
        p = env.mock(cls=SubmitTimeout)
        try:
            env.run(r, p)
        except TimeoutError:
            pass
        out = summary(env, p)
    elif phase == "A4":  # restart: the held reservation must not be settled from the old result
        env = Env(root)
        p = env.mock()
        try:
            env.run(r, p)
            out = summary(env, p, unresolved=None)
        except esc.UnresolvedReservations as exc:
            out = summary(env, p, unresolved=exc.request_ids)
    elif phase == "E1":  # settled, crash before the overlay is proposed
        class CrashPropose(OverlayStore):
            propose = crash
        env = Env(root, overlay_cls=CrashPropose)
        env.run(r, env.mock())
        out = {"unexpected": "no crash"}
    elif phase == "E2":
        env = Env(root)
        p = env.mock()
        env.resume(r, p)
        again = env.run(r, p)
        out = summary(env, p, again=len(again))
    elif phase == "I1":  # submitted, crash before the handle is written
        class CrashHandle(esc.HandleStore):
            add = crash
        env = Env(root, handles_cls=CrashHandle)
        env.run(r, env.mock(), mode=arg or "batch")
        out = {"unexpected": "no crash"}
    elif phase == "I2":
        env = Env(root)
        p = env.mock()
        try:
            env.run(r, p, mode=arg or "batch")
            out = summary(env, p, unresolved=None)
        except esc.UnresolvedReservations as exc:
            out = summary(env, p, unresolved=exc.request_ids)
    elif phase == "D_B":  # decides, then waits inside reserve for A to finish
        go_a, a_done = root / "B_in_reserve", root / "A_done"

        class Waiting(Budget):
            def reserve(self, *a, **k):
                go_a.touch()
                t = time.monotonic()
                while not a_done.exists() and time.monotonic() - t < 3.0:
                    time.sleep(0.01)
                return super().reserve(*a, **k)
        env = Env(root, budget_cls=Waiting)
        p = env.mock(shared=False)
        try:
            out = summary(env, p, results=[x.status for x in env.run(r, p)])
        except Exception as exc:  # noqa: BLE001
            out = summary(env, p, error=type(exc).__name__)
    elif phase == "D_A":
        go_a, a_done = root / "B_in_reserve", root / "A_done"
        while not go_a.exists():
            time.sleep(0.005)
        env = Env(root)
        p = env.mock(shared=False)
        try:
            out = summary(env, p, results=[x.status for x in env.run(r, p)])
        except Exception as exc:  # noqa: BLE001
            out = summary(env, p, error=type(exc).__name__)
        finally:
            a_done.touch()
    elif phase == "P0":  # leave a pending handle
        env = Env(root)
        p = env.mock(polls_until_done=10)
        try:
            env.run(r, p, max_polls=1)
        except esc.PollExhausted:
            pass
        out = summary(env, p)
    elif phase == "PR":  # concurrent resumes of one handle
        go = root / "go"
        while not go.exists():
            time.sleep(0.005)
        env = Env(root)
        p = env.mock(polls_until_done=0)
        res = env.resume(r, p, max_polls=50)
        out = summary(env, p, resumed=len(res))
    else:
        raise SystemExit(f"unknown phase {phase}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
