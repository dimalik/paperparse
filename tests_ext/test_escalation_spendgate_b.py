"""PKG-146 amendment (b): invariants N, G, H, the resume order and failures, handles.add
under the lock, and the policy decisions 7-10. New names via ``esc.X``."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

import paperparse_ext.escalation as esc
from paperparse_ext.escalation import (
    BasedOn, Budget, BudgetConfig, BudgetExceeded, EscalationRequest, EscalationResult,
    MockProvider, OverlayStore, ResultStore, Usage, load_pricebook, run_escalation,
)
from paperparse_ext.escalation.estimate import Estimate, RequestEstimate

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ON = date(2026, 11, 20)
A, B, C = "a" * 64, "b" * 64, "c" * 64


@pytest.fixture(scope="module")
def book():
    return load_pricebook()


def _req(rid, sha=A, item="eq-001"):
    return EscalationRequest(
        request_id=rid, source_sha256=sha, item_id=item, target_id=item,
        task="equation_latex", prompt_version="escalate/equation_latex/v0", priority="normal",
        images=[], text_layer="", local_output={}, reasons=[],
        based_on=BasedOn(source_sha256=sha, model_tag=None, config_hash="c",
                         local_output_sha256="0" * 64))


class Env:
    def __init__(self, root: Path, cfg: BudgetConfig = BudgetConfig()):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.ledger = root / "ledger.jsonl"
        self.budget = Budget(self.ledger, cfg, now=lambda: T0)
        self.results_path = root / "results.jsonl"
        self.results = ResultStore(self.results_path)
        self.overlays = OverlayStore(root / "overlays.jsonl", now=lambda: T0)

    def run(self, reqs, p, book, **kw):
        kw.setdefault("on", ON)
        return run_escalation(reqs, provider=p, model="mock", mode="batch", book=book,
                              budget=self.budget, results=self.results,
                              overlays=self.overlays, **kw)

    def resume(self, scope, p, book, **kw):
        return esc.resume_escalation(scope, provider=p, budget=self.budget,
                                     results=self.results, overlays=self.overlays,
                                     book=book, **kw)

    def handles(self):
        return esc.HandleStore(self.root / "handles.jsonl")

    def lines(self, kind=None):
        if not self.ledger.exists():
            return []
        out = [json.loads(x) for x in self.ledger.read_text().splitlines() if x.strip()]
        return out if kind is None else [e for e in out if e["kind"] == kind]

    def stored(self):
        if not self.results_path.exists():
            return []
        return [json.loads(x) for x in self.results_path.read_text().splitlines() if x]


def _mock(book, **kw):
    return MockProvider(book, now=lambda: T0, **kw)


def _pending(env, reqs, book, p):
    with pytest.raises(RuntimeError, match="polls"):
        env.run(reqs, p, book, max_polls=1)


# --- N: attempt numbers never restart -----------------------------------------------------

def test_attempts_never_restart_with_new_ledger(book, tmp_path):
    env = Env(tmp_path)
    r = [_req("r1")]
    assert [x.status for x in env.run(r, _mock(book, fail_ids=["r1"]), book)] == ["error"]
    env.ledger.rename(tmp_path / "ledger-2026-11.jsonl")      # an operator starts a new ledger
    (tmp_path / "ledger.jsonl.lock").unlink()
    p = _mock(book)
    out = env.run(r, p, book)
    assert [(x.status, x.attempt) for x in out] == [("ok", 2)]
    (reserve,) = env.lines("reserve")
    assert reserve["attempt"] == 2
    (settle,) = env.lines("settle")
    assert settle["attempt"] == 2 and settle["usd"] == pytest.approx(out[0].usage.cost_usd)
    assert [s["attempt"] for s in env.stored()] == [1, 2]
    assert env.budget.spent()["open_reservations"] == {}
    assert env.handles().open_handles() == []


def test_differing_stored_result_raises_and_holds(book, tmp_path):
    """A fetched result that differs from the stored one of the same attempt is never
    taken for a duplicate: resume reports it and the handle stays open."""
    env = Env(tmp_path)
    r = [_req("r1")]
    p = _mock(book, polls_until_done=3)
    _pending(env, r, book, p)
    env.budget.release("r1")       # so step (1) of resume leaves the stored result alone
    env.results.add(EscalationResult(
        request_id="r1", provider="mock", model="mock-1", mode="batch", status="error",
        output=None, error="x", usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0),
        received_at=T0.isoformat(), attempt=1))
    with pytest.raises(esc.ResumeFailed) as ei:
        env.resume(esc.ALL, p, book, max_polls=10)
    (h,) = env.handles().open_handles()                    # not closed on a false duplicate
    assert ei.value.failures == [(h.handle_id, "ResultConflict")]
    assert len(env.stored()) == 1 and env.lines("settle") == []


def test_result_conflict_holds_open_reservation(book, tmp_path):
    from paperparse_ext.escalation import runner
    env = Env(tmp_path)
    p = _mock(book, polls_until_done=3)
    _pending(env, [_req("r1")], book, p)
    stored = EscalationResult(
        request_id="r1", provider="mock", model="mock-1", mode="batch", status="error",
        output=None, error="x", usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0),
        received_at=T0.isoformat(), attempt=1)
    env.results.add(stored)
    fetched = stored.model_copy(update={"status": "ok", "error": None, "attempt": None,
                                        "output": {"latex": "y", "number": None}})
    rec = env.handles().open_records()[0]
    with pytest.raises(esc.ResultConflict):
        runner._record(rec.intent.requests["r1"], fetched, 1, standing="current",
                       limit=None, budget=env.budget, results=env.results,
                       overlays=env.overlays, book=book, price_on=ON, settle_on=ON)
    assert env.budget.spent()["held"] == {"r1": "result_conflict"}
    assert env.lines("settle") == [] and len(env.stored()) == 1


# --- G and H: staleness against the paper; explicit resume scope ---------------------------

def test_partial_request_set_never_marks_current_stale(book, tmp_path):
    env = Env(tmp_path)
    r1, r2 = _req("r1"), _req("r2", item="eq-002")
    p = _mock(book, polls_until_done=3)
    _pending(env, [r1, r2], book, p)
    out = env.resume(esc.ALL, p, book, max_polls=10)       # no paper given: undecided
    assert sorted(x.request_id for x in out) == ["r1", "r2"]
    assert [s["stale"] for s in env.stored()] == [False, False]
    assert env.overlays.all() == []
    env.run([r2], p, book)                                    # partial set
    assert [o.request_id for o in env.overlays.all()] == ["r2"]
    env.run([r1, r2], p, book)                                # full set
    assert sorted(o.request_id for o in env.overlays.all()) == ["r1", "r2"]
    assert not any(s["stale"] for s in env.stored()) and p.submit_calls == 1


def test_handle_spanning_two_papers_scoped_resume(book, tmp_path):
    env = Env(tmp_path)
    ra, rb = _req("ra", sha=A), _req("rb", sha=B)
    p = _mock(book, polls_until_done=3)
    _pending(env, [ra, rb], book, p)
    env.resume([esc.Paper(A, (ra,))], p, book, max_polls=10)
    stale = {s["request_id"]: s["stale"] for s in env.stored()}
    assert stale == {"ra": False, "rb": False}                # rb outside scope: not marked
    assert [o.request_id for o in env.overlays.all()] == ["ra"]
    env.resume([esc.Paper(B, (rb,))], p, book)               # rb's own paper: overlay now
    assert sorted(o.request_id for o in env.overlays.all()) == ["ra", "rb"]


def test_resume_scope_all_and_papers(book, tmp_path):
    env = Env(tmp_path)
    ra, rb = _req("ra", sha=A), _req("rb", sha=B)
    p = _mock(book, polls_until_done=3)
    _pending(env, [ra], book, p)
    _pending(env, [rb], book, p)
    none = env.resume([esc.Paper(C, ())], p, book)
    assert list(none) == [] and none.matched == 0 and "nothing" in none.note
    assert len(env.handles().open_handles()) == 2
    out = env.resume([esc.Paper(A, (ra,))], p, book, max_polls=10)
    assert [x.request_id for x in out] == ["ra"] and len(env.handles().open_handles()) == 1
    out = env.resume(esc.ALL, p, book, max_polls=10)
    assert [x.request_id for x in out] == ["rb"] and env.handles().open_handles() == []


def test_paper_without_current_requests_is_resumable(book, tmp_path):
    env = Env(tmp_path)
    p = _mock(book, polls_until_done=3)
    _pending(env, [_req("r1")], book, p)
    out = env.resume([esc.Paper(A, ())], p, book, max_polls=10)   # re-parse dropped the item
    assert [x.request_id for x in out] == ["r1"]
    (st,) = env.stored()
    assert st["stale"] is True and env.overlays.all() == []
    assert env.budget.spent()["open_reservations"] == {} and len(env.lines("settle")) == 1


# --- resume order and failures ---------------------------------------------------------------

class _FetchFails(MockProvider):
    def fetch(self, handle):
        raise ConnectionError("down")


def test_resume_settles_stored_before_fetch(book, tmp_path):
    env = Env(tmp_path)
    r = [_req("r1")]
    p = _mock(book, polls_until_done=0)
    _pending(env, r, book, _mock(book, polls_until_done=3))
    # what the provider returned before a crash: stored, never settled
    ok = EscalationResult(
        request_id="r1", provider="mock", model="mock-1", mode="batch", status="ok",
        output={"latex": "x", "number": None}, error=None,
        usage=Usage(input_tokens=1500, output_tokens=600, cost_usd=0.00105),
        received_at=T0.isoformat(), attempt=1)
    env.results.add(ok)
    f = _FetchFails(book, now=lambda: T0, polls_until_done=0)
    f._jobs, f.state_path = p._jobs, None
    with pytest.raises(esc.ResumeFailed):
        env.resume([esc.Paper(A, tuple(r))], f, book)
    (settle,) = env.lines("settle")
    assert settle["attempt"] == 1 and settle["usd"] == pytest.approx(0.00105)
    assert [o.request_id for o in env.overlays.all()] == ["r1"]
    assert env.budget.spent()["open_reservations"] == {}


def test_resume_continues_after_failing_handle(book, tmp_path):
    class PollFailsFor(MockProvider):
        bad: set = set()

        def poll(self, handle):
            if handle.request_ids == ["r1"] and self.bad:
                raise TimeoutError("poll timed out")
            return super().poll(handle)

    env = Env(tmp_path)
    p = PollFailsFor(book, now=lambda: T0, polls_until_done=3)
    _pending(env, [_req("r1")], book, p)
    _pending(env, [_req("r2", item="eq-002")], book, p)
    p.bad = {"on"}
    with pytest.raises(esc.ResumeFailed) as ei:
        env.resume(esc.ALL, p, book, max_polls=10)
    (h1,) = [h for h in env.handles().open_handles() if h.request_ids == ["r1"]]
    assert ei.value.failures == [(h1.handle_id, "TimeoutError")]
    assert [x.request_id for x in ei.value.results] == ["r2"]
    assert [s["request_id"] for s in env.lines("settle")] == ["r2"]
    assert env.budget.spent()["held"] == {"r1": "poll_error"}


def test_handles_add_inside_ledger_lock(book, tmp_path):
    env = Env(tmp_path)
    seen = []

    class Spy(esc.HandleStore):
        def add(self, handle, **kw):
            seen.append(env.budget._depth > 0)
            return super().add(handle, **kw)

    env.run([_req("r1")], _mock(book), book, handles=Spy(tmp_path / "handles.jsonl"))
    assert seen == [True]


# --- policy decisions 7-10 --------------------------------------------------------------------

def test_settle_at_larger_even_within_tolerance(book, tmp_path):
    env = Env(tmp_path)
    p = _mock(book, misbill_ids=["r1"])                       # bills half, < one cent off
    (res,) = env.run([_req("r1")], p, book)
    (settle,) = env.lines("settle")
    computed = (res.usage.input_tokens + res.usage.output_tokens) * 0.5 / 1e6
    assert res.usage.cost_usd == pytest.approx(computed / 2)
    assert settle["usd"] == pytest.approx(computed)            # the larger amount
    assert "flags" not in settle                               # inside the tolerance: no flag


def test_price_from_submit_date(book, tmp_path):
    mock = next(e for e in book.entries if e.provider == "mock")
    dated = book.model_copy(update={"entries": [e for e in book.entries
                                                if e.provider != "mock"] + [
        mock.model_copy(update={"valid_to": ON}),
        mock.model_copy(update={"valid_from": ON + timedelta(days=1),
                                "batch_in_usd_per_mtok": 1.0,
                                "batch_out_usd_per_mtok": 1.0})]})
    env = Env(tmp_path)
    p = _mock(dated, polls_until_done=3)
    _pending(env, [_req("r1")], dated, p)
    (res,) = env.resume([esc.Paper(A, (_req("r1"),))], p, dated,
                        on=ON + timedelta(days=1), max_polls=10)
    (settle,) = env.lines("settle")
    assert settle["usd"] == pytest.approx(res.usage.cost_usd)   # the price on the intent
    assert settle["flags"] == ["price_changed_since_submit"]


def _r(rid):
    return _req(rid)


def _est(rid, usd):
    return Estimate(provider="mock", model="mock-1", mode="batch", on=ON,
                    requests=[RequestEstimate(request_id=rid, input_tokens=1,
                                              output_tokens=1, cost_usd=usd)],
                    input_tokens=1, output_tokens=1, total_usd=usd, verified=True)


def _res(rid, usd):
    return EscalationResult(request_id=rid, provider="mock", model="mock-1", mode="batch",
                            status="error", output=None, error="x",
                            usage=Usage(input_tokens=0, output_tokens=0, cost_usd=usd),
                            received_at=T0.isoformat())


def test_per_request_cap_summed_over_attempts(tmp_path):
    cfg = BudgetConfig(max_usd_per_request=0.5, max_usd_per_paper=10, max_usd_per_day=10,
                       max_usd_total=10)
    b = Budget(tmp_path / "ledger.jsonl", cfg, now=lambda: T0)
    b.reserve([_r("r1")], _est("r1", 0.3))
    b.settle_attempt(_res("r1", 0.3), A, 1)
    n = len((tmp_path / "ledger.jsonl").read_text().splitlines())
    with pytest.raises(BudgetExceeded) as ei:                  # 0.3 settled + 0.3 > 0.5
        b.reserve([_r("r1")], _est("r1", 0.3))
    assert ei.value.cap == "per_request" and ei.value.would_be == pytest.approx(0.6)
    assert len((tmp_path / "ledger.jsonl").read_text().splitlines()) == n


def test_daily_cap_counts_open_reservations_of_any_date(tmp_path):
    clock = {"t": T0 - timedelta(days=1)}
    cfg = BudgetConfig(max_usd_per_request=1, max_usd_per_paper=10, max_usd_per_day=1.0,
                       max_usd_total=10)
    b = Budget(tmp_path / "ledger.jsonl", cfg, now=lambda: clock["t"])
    b.reserve([_r("old")], _est("old", 0.4))                  # yesterday, still open
    b.reserve([_r("done")], _est("done", 0.5))
    b.settle_attempt(_res("done", 0.5), A, 1)                  # settled yesterday: not today
    clock["t"] = T0
    assert b.spent()["today"] == pytest.approx(0.4)
    with pytest.raises(BudgetExceeded) as ei:                  # 0.4 open + 0.7 > 1.0
        b.reserve([_r("new")], _est("new", 0.7))
    assert ei.value.cap == "per_day"
    b.reserve([_r("new")], _est("new", 0.6))                   # 0.4 + 0.6 <= 1.0
