"""PKG-146 amendment (a): money-path fixes after the review (groups 1 and 2).

Scenario names follow "PKG-146 reviewer verdict" in handoffs/RUN-STATE.md. Restart and
two-process cases run `escalation_restart_phases.py` in separate Python processes that share
only the files on disk. New names are reached through the package module (``esc.X``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import paperparse_ext.escalation as esc
from paperparse_ext.escalation import (
    BasedOn, Budget, BudgetConfig, EscalationRequest, EscalationResult, MockProvider,
    OverlayStore, ResultStore, Usage, load_pricebook, run_escalation,
)

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ON = date(2026, 11, 20)
SHA = "a" * 64
PHASES = Path(__file__).resolve().parent / "escalation_restart_phases.py"


@pytest.fixture(scope="module")
def book():
    return load_pricebook()


def _req(rid, sha=SHA):
    return EscalationRequest(
        request_id=rid, source_sha256=sha, item_id="eq-001", target_id="eq-001",
        task="equation_latex", prompt_version="escalate/equation_latex/v0", priority="normal",
        images=[], text_layer="", local_output={}, reasons=[],
        based_on=BasedOn(source_sha256=sha, model_tag=None, config_hash="c",
                         local_output_sha256="0" * 64))


def _scope(reqs):
    """The supplied requests as resume scope: each paper with its complete request set."""
    by: dict = {}
    for r in reqs:
        by.setdefault(r.source_sha256, []).append(r)
    return [esc.Paper(sha, tuple(v)) for sha, v in by.items()]


class Env:
    def __init__(self, root: Path, cfg: BudgetConfig = BudgetConfig(), budget_cls=Budget,
                 overlay_cls=OverlayStore):
        now = lambda: T0  # noqa: E731
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.ledger = root / "ledger.jsonl"
        self.results_path = root / "results.jsonl"
        self.budget = budget_cls(self.ledger, cfg, now=now)
        self.results = ResultStore(self.results_path)
        self.overlays = overlay_cls(root / "overlays.jsonl", now=now)

    def run(self, reqs, provider, book, mode="batch", budget=None, **kw):
        return run_escalation(reqs, provider=provider, model="mock", mode=mode, book=book,
                              budget=budget or self.budget, results=self.results,
                              overlays=self.overlays, on=ON, **kw)

    def resume(self, reqs, provider, book, budget=None, **kw):
        return esc.resume_escalation(_scope(reqs), provider=provider, budget=budget or self.budget,
                                     results=self.results, overlays=self.overlays,
                                     book=book, on=ON, **kw)

    def handles(self):
        return esc.HandleStore(self.root / "handles.jsonl")

    def lines(self, kind=None):
        if not self.ledger.exists():
            return []
        out = [json.loads(x) for x in self.ledger.read_text(encoding="utf-8").splitlines()
               if x.strip()]
        return out if kind is None else [e for e in out if e["kind"] == kind]

    def stored(self):
        if not self.results_path.exists():
            return []
        return [json.loads(x) for x in self.results_path.read_text().splitlines() if x]


def _mock(book, **kw):
    return MockProvider(book, now=lambda: T0, **kw)


class _SubmitTimeout(MockProvider):
    def submit(self, *a, **k):
        self.submit_calls += 1
        raise TimeoutError("did the provider accept it?")


def _phase(phase, root, *args, timeout=60):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
           "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.Popen([sys.executable, str(PHASES), phase, str(root), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=env, cwd=root)


def _done(proc, rc=0, timeout=60):
    out, err = proc.communicate(timeout=timeout)
    assert proc.returncode == rc, err[-2000:]
    if rc != 0:
        return None
    return json.loads(out.strip().splitlines()[-1])


def _run_phase(phase, root, *args, rc=0):
    return _done(_phase(phase, root, *args), rc=rc)


# --- Group 1 ------------------------------------------------------------------------------

def test_scenario_a_old_result_never_settles_new_reservation(book, tmp_path):
    """Crash between store and settle, resume, then an ambiguous retry: the held
    reservation of attempt 2 is not settled from attempt 1's $0 result; no resubmit."""
    env = Env(tmp_path)
    r = [_req("r1")]
    crashed = []

    class CrashOnce(Budget):
        def _crash(self):
            if not crashed:
                crashed.append(1)
                raise KeyboardInterrupt("crash before settle")

        def settle(self, *a, **k):
            self._crash()
            return super().settle(*a, **k)

        def settle_attempt(self, *a, **k):
            self._crash()
            return super().settle_attempt(*a, **k)

    p1 = _mock(book, fail_ids=["r1"])
    with pytest.raises(KeyboardInterrupt):
        env.run(r, p1, book, budget=CrashOnce(env.ledger, now=lambda: T0))
    assert [x.status for x in env.resume(r, p1, book)] == ["error"]
    assert len(env.stored()) == 1 and len(env.lines("settle")) == 1   # stored once

    with pytest.raises(TimeoutError):
        env.run(r, _SubmitTimeout(book, now=lambda: T0), book)
    assert env.budget.spent()["held"] == {"r1": "submit_ambiguous"}

    p3 = _mock(book)
    with pytest.raises(esc.UnresolvedReservations) as ei:
        env.run(r, p3, book)
    assert ei.value.request_ids == ["r1"] and p3.submit_calls == 0
    assert env.budget.spent()["held"] == {"r1": "submit_ambiguous"}
    assert len(env.lines("settle")) == 1
    assert "reconcile_handle" in str(ei.value)


def test_scenario_a_no_crash_variant(book, tmp_path):
    """Codex's variant: attempt 1's $0 result stored, its reservation released by
    not_billable; attempt 2 ambiguous → never settled from attempt 1's result."""
    env = Env(tmp_path)
    r = [_req("r1")]
    p = _mock(book, polls_until_done=10, billing="not_billable")
    with pytest.raises(RuntimeError, match="polls"):
        env.run(r, p, book, max_polls=1)
    env.results.add(EscalationResult(
        request_id="r1", provider="mock", model="mock-1", mode="batch", status="error",
        output=None, error="x", usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0),
        received_at=T0.isoformat(), attempt=1))
    (h,) = env.handles().open_handles()
    esc.reconcile_handle(h.handle_id, provider=p, budget=env.budget, handles=env.handles())
    with pytest.raises(TimeoutError):
        env.run(r, _SubmitTimeout(book, now=lambda: T0), book)
    p3 = _mock(book)
    with pytest.raises(esc.UnresolvedReservations):
        env.run(r, p3, book)
    assert p3.submit_calls == 0
    assert env.budget.spent()["held"] == {"r1": "submit_ambiguous"}
    assert all(e.get("attempt") != 2 for e in env.lines("settle"))


def test_scenario_a_across_restarts(tmp_path):
    _run_phase("A1", tmp_path, rc=3)
    a2 = _run_phase("A2", tmp_path)
    assert a2["resumed"] == ["error"] and a2["open"] == []
    a3 = _run_phase("A3", tmp_path)
    assert a3["held"] == {"r1": "submit_ambiguous"}
    a4 = _run_phase("A4", tmp_path)
    assert a4["unresolved"] == ["r1"] and a4["submits"] == 0
    assert a4["held"] == {"r1": "submit_ambiguous"}


def test_scenario_c_billed_result_never_dropped(book, tmp_path):
    env = Env(tmp_path)
    r = [_req("r1")]
    p = _mock(book, polls_until_done=10)
    with pytest.raises(RuntimeError, match="polls"):
        env.run(r, p, book, max_polls=2)
    assert env.budget.release("r1")            # manual release by an operator
    assert env.budget.spent()["total"] == 0
    res = env.resume(r, p, book, max_polls=20)
    assert [x.status for x in res] == ["ok"]
    (settle,) = env.lines("settle")
    assert "settled_without_reservation" in settle["flags"]
    assert settle["usd"] == pytest.approx(res[0].usage.cost_usd) and settle["usd"] > 0
    assert env.budget.spent()["total"] == pytest.approx(settle["usd"])   # caps count it
    assert len(env.stored()) == 1
    assert env.handles().open_handles() == []
    # handle closed only after both writes
    lines = [json.loads(x) for x in (tmp_path / "handles.jsonl").read_text().splitlines()]
    assert lines[-1]["kind"] == "closed"
    assert env.resume(r, p, book) == [] and len(env.lines("settle")) == 1


def test_ledger_appends_are_fsynced(book, tmp_path, monkeypatch):
    # Amendment b: patch only the ledger module's fsync; one fsync per ledger append.
    import paperparse_ext.escalation.budget as bmod
    synced, appends = [], []
    real_fsync, real_append = bmod._fsync, bmod.Budget._append
    monkeypatch.setattr(bmod, "_fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1])
    monkeypatch.setattr(bmod.Budget, "_append",
                        lambda self, lines: (appends.append(len(lines)),
                                             real_append(self, lines))[1])
    env = Env(tmp_path)
    env.run([_req("r1"), _req("r2")], _mock(book), book)
    nonempty = [n for n in appends if n]
    assert len(nonempty) >= 3                   # one reserve append, two settles
    assert len(synced) == len(nonempty)         # exactly one fsync per ledger append


def test_fetch_raising_is_held(book, tmp_path):
    class FetchFails(MockProvider):
        def fetch(self, handle):
            raise ConnectionError("reset by peer at 10.0.0.1")

    env = Env(tmp_path)
    with pytest.raises(ConnectionError):
        env.run([_req("r1")], FetchFails(book, now=lambda: T0), book)
    assert env.budget.spent()["held"] == {"r1": "fetch_error"}
    (hold,) = env.lines("hold")
    assert hold["detail"] == "ConnectionError" and "10.0.0.1" not in json.dumps(hold)
    assert len(env.handles().open_handles()) == 1 and env.lines("release") == []


# --- Group 2 ------------------------------------------------------------------------------

def test_scenario_d_two_processes_one_submit(tmp_path):
    b = _phase("D_B", tmp_path)
    a = _phase("D_A", tmp_path)
    rb, ra = _done(b), _done(a)
    assert ra["submits"] + rb["submits"] == 1, (ra, rb)
    lines = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert sum(1 for e in lines if e["kind"] == "settle") == 1
    assert sum(1 for e in lines if e["kind"] == "reserve") == 1


def test_two_processes_resume_one_handle_settle_once(tmp_path):
    p0 = _run_phase("P0", tmp_path)
    assert p0["held"] == {"r1": "poll_exhausted"}
    procs = [_phase("PR", tmp_path) for _ in range(2)]
    (tmp_path / "go").touch()
    outs = [_done(p) for p in procs]
    assert sorted(o["resumed"] for o in outs) == [0, 1]
    lines = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert sum(1 for e in lines if e["kind"] == "settle") == 1
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("mode", ["batch", "sync"])
def test_intent_without_handle_held_across_restart(tmp_path, mode):
    _run_phase("I1", tmp_path, mode, rc=3)
    hs = esc.HandleStore(tmp_path / "handles.jsonl")
    assert len(hs.ambiguous_intents()) == 1 and hs.open_handles() == []
    i2 = _run_phase("I2", tmp_path, mode)
    assert i2["unresolved"] == ["r1"] and i2["submits"] == 0
    assert i2["held"] == {"r1": "submit_ambiguous"}


def test_intent_written_before_submit(book, tmp_path):
    env = Env(tmp_path)
    seen = {}

    class Spy(MockProvider):
        def submit(self, requests, **kw):
            hs = esc.HandleStore(tmp_path / "handles.jsonl")
            seen["intents"] = [i.intent_id for i in hs.ambiguous_intents()]
            seen["key"] = kw["idempotency_key"]
            return super().submit(requests, **kw)

    env.run([_req("r1")], Spy(book, now=lambda: T0), book)
    assert seen["intents"] == [seen["key"]] == [esc.idempotency_key({"r1": 1})]


def test_mock_honours_idempotency_key(book):
    p = _mock(book, polls_until_done=0)
    r = [_req("r1")]
    h1 = p.submit(r, model="mock-1", mode="batch", max_output_tokens={"r1": 600},
                  idempotency_key="k")
    h2 = p.submit(r, model="mock-1", mode="batch", max_output_tokens={"r1": 600},
                  idempotency_key="k")
    assert h1.handle_id == h2.handle_id and p.jobs_created == 1
    h3 = p.submit(r, model="mock-1", mode="batch", max_output_tokens={"r1": 600},
                  idempotency_key="k2")
    assert h3.handle_id != h1.handle_id and p.jobs_created == 2


def test_scenario_e_overlay_rederived_after_crash(book, tmp_path):
    class OvFailOnce(OverlayStore):
        n = 0

        def propose(self, *a, **k):
            OvFailOnce.n += 1
            if OvFailOnce.n == 1:
                raise OSError("disk")
            return super().propose(*a, **k)

    env = Env(tmp_path, overlay_cls=OvFailOnce)
    r = [_req("r1")]
    p = _mock(book)
    with pytest.raises(OSError):
        env.run(r, p, book)
    assert len(env.lines("settle")) == 1 and env.overlays.all() == []
    env.resume(r, p, book)
    assert len(env.overlays.all()) == 1 and p.submit_calls == 1
    assert len(env.lines("settle")) == 1


def test_scenario_e_across_restart(tmp_path):
    _run_phase("E1", tmp_path, rc=3)
    e2 = _run_phase("E2", tmp_path)
    assert e2["n_overlays"] == 1 and e2["submits"] == 0 and e2["again"] == 0


def test_write_order_result_settle_overlay(book, tmp_path):
    env = Env(tmp_path)
    order = []

    class Spy(OverlayStore):
        def propose(self, request, result):
            order.append((len(env.stored()), len(env.lines("settle"))))
            return super().propose(request, result)

    env.overlays = Spy(tmp_path / "overlays.jsonl", now=lambda: T0)
    env.run([_req("r1")], _mock(book), book)
    assert order == [(1, 1)]


def test_scenario_f_pending_handle_across_reparse(book, tmp_path):
    env = Env(tmp_path)
    p = _mock(book, polls_until_done=10)
    with pytest.raises(RuntimeError, match="polls"):
        env.run([_req("r1")], p, book, max_polls=2)
    r2 = [_req("r1-reparsed")]
    res = env.resume(r2, p, book, max_polls=20)
    assert [x.request_id for x in res] == ["r1"]
    (stored,) = env.stored()
    assert stored["stale"] is True and stored["attempt"] == 1
    assert env.budget.spent()["open_reservations"] == {}
    assert len(env.lines("settle")) == 1 and env.overlays.all() == []
    assert env.handles().open_handles() == []
    p2 = _mock(book)
    assert [x.status for x in env.run(r2, p2, book)] == ["ok"] and p2.submit_calls == 1
    assert [o.request_id for o in env.overlays.all()] == ["r1-reparsed"]


def test_settle_mismatch_settles_larger(book, tmp_path):
    dear = book.model_copy(update={"entries": [
        e.model_copy(update={"batch_in_usd_per_mtok": 500.0, "batch_out_usd_per_mtok": 500.0})
        if e.provider == "mock" else e for e in book.entries]})
    cfg = BudgetConfig(max_usd_per_request=100, max_usd_per_paper=100, max_usd_per_day=100,
                       max_usd_total=100)
    env = Env(tmp_path, cfg)
    p = _mock(dear, misbill_ids=["r1"])
    (res,) = env.run([_req("r1")], p, dear)
    (settle,) = env.lines("settle")
    expected = (res.usage.input_tokens + res.usage.output_tokens) * 500.0 / 1e6
    assert res.usage.cost_usd == pytest.approx(expected / 2)
    assert settle["usd"] == pytest.approx(expected)
    assert settle["flags"] == ["settle_mismatch"]
    env2 = Env(tmp_path / "ok", cfg)
    env2.run([_req("r1")], _mock(dear), dear)
    assert "flags" not in env2.lines("settle")[0]


def test_refused_is_terminal(book, tmp_path):
    env = Env(tmp_path)
    r = [_req("r1")]
    env.run(r, _mock(book, refuse_ids=["r1"]), book)
    p = _mock(book)
    out = env.run(r, p, book)
    assert list(out) == [] and p.submit_calls == 0
    assert out.skipped == {"r1": "refused"} and out.skip_counts == {"refused": 1}
    out = env.run(r, p, book, retry=["r1"])
    assert [x.status for x in out] == ["ok"] and p.submit_calls == 1


def test_error_twice_then_terminal(book, tmp_path):
    env = Env(tmp_path)
    r = [_req("r1")]
    p = _mock(book, fail_ids=["r1"])
    assert [x.status for x in env.run(r, p, book)] == ["error"]
    assert [x.status for x in env.run(r, p, book)] == ["error"]
    out = env.run(r, p, book)
    assert list(out) == [] and out.skipped == {"r1": "error_limit"} and p.submit_calls == 2
    assert [x.status for x in env.run(r, _mock(book), book, retry=["r1"])] == ["ok"]


def test_duplicate_handle_id_is_protocol_error(book, tmp_path):
    class SameHandle(MockProvider):
        def submit(self, requests, **kw):
            h = super().submit(requests, **kw)
            if not hasattr(self, "first"):
                self.first = h.handle_id
                return h
            return h.model_copy(update={"handle_id": self.first})

    env = Env(tmp_path)
    p = SameHandle(book, now=lambda: T0, polls_until_done=10)
    with pytest.raises(RuntimeError, match="polls"):
        env.run([_req("r1")], p, book, max_polls=1)
    with pytest.raises(esc.ProviderProtocolError) as ei:
        env.run([_req("r2")], p, book, max_polls=1)
    assert ei.value.reason == "duplicate_handle"
    assert env.budget.spent()["held"] == {"r1": "handle_conflict", "r2": "handle_conflict"}
    assert env.stored() == [] and env.lines("release") == []
    (h,) = env.handles().open_handles()
    assert h.request_ids == ["r1"]


def test_handles_keyed_by_provider_and_id(tmp_path):
    from paperparse_ext.escalation import SubmitHandle
    hs = esc.HandleStore(tmp_path / "handles.jsonl")
    for prov, key in (("mock", "k1"), ("other", "k2")):
        hs.add_intent(key, provider=prov, model="m", mode="batch", requests=[_req("r1")],
                      attempts={"r1": 1}, max_output_tokens={"r1": 1})
        hs.add(SubmitHandle(provider=prov, model="m", mode="batch", handle_id="h",
                            request_ids=["r1"], submitted_at=T0.isoformat()), intent_id=key)
    assert hs.record("mock", "h").intent.intent_id == "k1"
    assert hs.record("other", "h").intent.intent_id == "k2"
    hs.close("mock", "h", "settled")
    assert [h.provider for h in hs.open_handles()] == ["other"]
