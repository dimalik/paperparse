"""PKG-20261123-146: the "Before N5" spend gate (design §8.1), closed on the mock provider.

New names are reached through the package module (``esc.X``) so that each test fails on its
own on the pre-gate code instead of breaking the whole module at import.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import sys
import textwrap
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

import paperparse_ext.escalation as esc
from paperparse_ext.escalation import (
    BasedOn, Budget, BudgetConfig, EscalationRequest, EscalationResult, MockProvider, OverlayStore,
    PriceEntry, RequestEstimate, ResultStore, Usage, estimate, load_pricebook,
    requests_from_manifest, resolve_overlays, run_escalation,
)
from paperparse_ext.escalation.estimate import Estimate
from paperparse_ext.hardpages import flag, paper_dir, write_artifacts

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ON = date(2026, 11, 20)
PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "paperparse_ext" / "escalation"


@pytest.fixture(scope="module")
def book():
    return load_pricebook()


@pytest.fixture()
def store(tmp_path):
    return tmp_path / "store"


@pytest.fixture()
def pdir(synth_doc, synth_pdf, store):
    write_artifacts(synth_doc, synth_pdf, flag(synth_doc), store)
    return paper_dir(store, synth_doc.source.sha256)


@pytest.fixture()
def reqs(pdir):
    return requests_from_manifest(pdir)


def _scope(reqs):
    """The supplied requests as resume scope: each paper with its complete request set."""
    by: dict = {}
    for r in reqs:
        by.setdefault(r.source_sha256, []).append(r)
    return [esc.Paper(sha, tuple(v)) for sha, v in by.items()]


class Env:
    def __init__(self, root: Path, cfg: BudgetConfig = BudgetConfig(), budget_cls=Budget):
        now = lambda: T0  # noqa: E731
        self.root = root
        self.ledger = root / "ledger.jsonl"
        self.results_path = root / "results.jsonl"
        self.handles_path = root / "handles.jsonl"
        self.budget = budget_cls(self.ledger, cfg, now=now)
        self.results = ResultStore(self.results_path)
        self.overlays = OverlayStore(root / "overlays.jsonl", now=now)

    def run(self, reqs, provider, book, mode="batch", **kw):
        return run_escalation(reqs, provider=provider, model="mock", mode=mode, book=book,
                              budget=self.budget, results=self.results,
                              overlays=self.overlays, on=ON, **kw)

    def resume(self, reqs, provider, **kw):
        kw.setdefault("book", load_pricebook())
        kw.setdefault("on", ON)
        return esc.resume_escalation(_scope(reqs), provider=provider, budget=self.budget,
                                     results=self.results, overlays=self.overlays, **kw)

    def handles(self):
        return esc.HandleStore(self.handles_path)

    def lines(self, kind=None):
        if not self.ledger.exists():
            return []
        out = [json.loads(x) for x in self.ledger.read_text(encoding="utf-8").splitlines()
               if x.strip()]
        return out if kind is None else [e for e in out if e["kind"] == kind]


def _mock(book, **kw):
    return MockProvider(book, now=lambda: T0, **kw)


def _ids(reqs):
    return sorted(r.request_id for r in reqs)


# --- 1. reserve under an inter-process lock ---------------------------------------------

_RESERVER = textwrap.dedent('''
    import sys, time
    from datetime import date, datetime, timezone
    from pathlib import Path
    from paperparse_ext.escalation import (
        BasedOn, Budget, BudgetConfig, BudgetExceeded, EscalationRequest)
    from paperparse_ext.escalation.estimate import Estimate, RequestEstimate

    ledger, rid, go = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    sha = "a" * 64

    class Slow(Budget):
        def _state(self):  # widen the read-check-append window
            s = super()._state()
            time.sleep(0.5)
            return s

    req = EscalationRequest(
        request_id=rid, source_sha256=sha, item_id="eq-001", target_id="eq-001",
        task="equation_latex", prompt_version="escalate/equation_latex/v0",
        priority="normal", images=[], text_layer="", local_output={}, reasons=[],
        based_on=BasedOn(source_sha256=sha, model_tag=None, config_hash="c",
                         local_output_sha256="0" * 64))
    est = Estimate(provider="mock", model="mock-1", mode="batch", on=date(2026, 11, 20),
                   requests=[RequestEstimate(request_id=rid, input_tokens=1,
                                             output_tokens=1, cost_usd=0.1)],
                   input_tokens=1, output_tokens=1, total_usd=0.1, verified=True)
    cfg = BudgetConfig(max_usd_per_request=1, max_usd_per_paper=1, max_usd_per_day=1,
                       max_usd_total=0.15)
    b = Slow(Path(ledger), cfg,
             now=lambda: datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc))
    while not go.exists():
        time.sleep(0.005)
    try:
        b.reserve([req], est)
        print("ok")
    except BudgetExceeded:
        print("exceeded")
''')


def test_reserve_lock_two_processes(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    go = tmp_path / "go"
    script = tmp_path / "reserver.py"
    script.write_text(_RESERVER, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
           "PYTHONDONTWRITEBYTECODE": "1"}
    procs = [subprocess.Popen([sys.executable, str(script), str(ledger), rid, str(go)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env=env, cwd=tmp_path)
             for rid in ("r1", "r2")]
    go.touch()
    outs = []
    for p in procs:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
        outs.append(out.strip())
    assert sorted(outs) == ["exceeded", "ok"]
    lines = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and lines[0]["kind"] == "reserve" and lines[0]["usd"] == 0.1
    assert Budget(ledger, now=lambda: T0).spent()["total"] == pytest.approx(0.1)


def test_settle_release_hold_take_the_lock(tmp_path):
    taken = []

    class Spy(Budget):
        def locked(self):
            taken.append(1)
            return super().locked()

    b = Spy(tmp_path / "ledger.jsonl", now=lambda: T0)
    sha = "a" * 64
    req = EscalationRequest(
        request_id="r1", source_sha256=sha, item_id="eq-001", target_id="eq-001",
        task="equation_latex", prompt_version="escalate/equation_latex/v0",
        priority="normal", images=[], text_layer="", local_output={}, reasons=[],
        based_on=BasedOn(source_sha256=sha, model_tag=None, config_hash="c",
                         local_output_sha256="0" * 64))
    est = Estimate(provider="mock", model="mock-1", mode="batch", on=ON,
                   requests=[RequestEstimate(request_id="r1", input_tokens=1,
                                             output_tokens=1, cost_usd=0.1)],
                   input_tokens=1, output_tokens=1, total_usd=0.1, verified=True)
    res = EscalationResult(request_id="r1", provider="mock", model="mock-1", mode="batch",
                           status="ok", output={}, error=None,
                           usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.05),
                           received_at=T0.isoformat())
    for op in (lambda: b.reserve([req], est), lambda: b.hold("r1", "submit_ambiguous"),
               lambda: b.release("r1"), lambda: b.reserve([req], est),
               lambda: b.settle_attempt(res, sha, 2), lambda: b.settle(res, sha)):
        n = len(taken)
        op()
        assert len(taken) > n
    assert b.lock_path.exists()


# --- 2. handle persisted before polling; resume without a second submit ------------------

class _PollCrash(MockProvider):
    """The first poll raises; records whether the handle was persisted at that moment."""

    def __init__(self, book, handles_path):
        super().__init__(book, now=lambda: T0)
        self.handles_path = handles_path
        self.crashed = False
        self.persisted_at_first_poll = None

    def poll(self, handle):
        if not self.crashed:
            self.crashed = True
            ids = [h.handle_id for h in esc.HandleStore(self.handles_path).open_handles()]
            self.persisted_at_first_poll = handle.handle_id in ids
            raise RuntimeError("crash between submit and poll")
        return super().poll(handle)


def test_handle_persisted_before_poll_and_resume(book, reqs, tmp_path):
    env = Env(tmp_path)
    p = _PollCrash(book, env.handles_path)
    with pytest.raises(RuntimeError, match="crash"):
        env.run(reqs, p, book)
    assert p.persisted_at_first_poll is True
    (h,) = env.handles().open_handles("mock")
    assert sorted(h.request_ids) == _ids(reqs)
    spent = env.budget.spent()
    assert sorted(spent["open_reservations"]) == _ids(reqs)
    assert spent["held"] == {i: "poll_error" for i in _ids(reqs)}
    assert env.lines("release") == []

    res = env.resume(reqs, p)
    assert [r.status for r in res] == ["ok", "ok", "ok"]
    assert p.submit_calls == 1
    assert env.budget.spent()["open_reservations"] == {}
    assert len(env.lines("settle")) == 3 and len(env.overlays.all()) == 3
    assert env.handles().open_handles() == []
    assert env.resume(reqs, p) == []          # nothing left to resume
    assert env.run(reqs, p, book) == [] and p.submit_calls == 1


# --- 3. reservations survive poll exhaustion; release only after reconciliation -----------

def _exhaust(env, book, reqs, **kw):
    p = _mock(book, polls_until_done=10, **kw)
    with pytest.raises(RuntimeError, match="polls") as ei:
        env.run(reqs, p, book, max_polls=3)
    assert type(ei.value).__name__ == "PollExhausted"
    return p


def test_poll_exhausted_held_and_resumable(book, reqs, tmp_path):
    env = Env(tmp_path)
    p = _exhaust(env, book, reqs)
    spent = env.budget.spent()
    assert spent["held"] == {i: "poll_exhausted" for i in _ids(reqs)}
    assert env.lines("release") == []
    assert len(env.handles().open_handles()) == 1
    res = env.resume(reqs, p, max_polls=20)
    assert [r.status for r in res] == ["ok", "ok", "ok"]
    assert p.submit_calls == 1
    assert env.budget.spent()["open_reservations"] == {}
    assert env.lines("release") == []


@pytest.mark.parametrize("billing", ["billable", "unknown"])
def test_poll_exhausted_reconcile_not_certain_keeps_hold(book, reqs, tmp_path, billing):
    env = Env(tmp_path)
    p = _exhaust(env, book, reqs, billing=billing)
    (h,) = env.handles().open_handles()
    assert esc.reconcile_handle(h.handle_id, provider=p, budget=env.budget,
                                handles=env.handles()) == billing
    assert env.budget.spent()["held"] == {i: "poll_exhausted" for i in _ids(reqs)}
    assert env.lines("release") == []
    assert len(env.handles().open_handles()) == 1


def test_poll_exhausted_reconcile_not_billable_releases(book, reqs, tmp_path):
    env = Env(tmp_path)
    p = _exhaust(env, book, reqs, billing="not_billable")
    (h,) = env.handles().open_handles()
    assert esc.reconcile_handle(h.handle_id, provider=p, budget=env.budget,
                                handles=env.handles()) == "not_billable"
    assert env.budget.spent()["open_reservations"] == {}
    assert env.budget.spent()["total"] == 0
    assert len(env.lines("release")) == 3
    assert env.handles().open_handles() == []
    res = env.run(reqs, _mock(book), book)   # resubmittable once released
    assert [r.status for r in res] == ["ok", "ok", "ok"]


def test_provider_failed_not_billable_releases(book, reqs, tmp_path):
    env = Env(tmp_path)
    p = _mock(book, job_failed=True, billing="not_billable")
    with pytest.raises(esc.ProviderJobFailed) as ei:
        env.run(reqs, p, book)
    assert ei.value.released is True and p.reconcile_calls == 1
    assert env.budget.spent()["open_reservations"] == {}
    assert len(env.lines("release")) == 3 and env.lines("hold") == []
    assert env.handles().open_handles() == []


@pytest.mark.parametrize("billing", ["billable", "unknown"])
def test_provider_failed_otherwise_held(book, reqs, tmp_path, billing):
    env = Env(tmp_path)
    p = _mock(book, job_failed=True, billing=billing)
    with pytest.raises(esc.ProviderJobFailed) as ei:
        env.run(reqs, p, book)
    assert ei.value.released is False
    spent = env.budget.spent()
    assert spent["held"] == {i: "provider_failed" for i in _ids(reqs)}
    assert env.lines("release") == []
    assert {h["detail"] for h in env.lines("hold")} == {billing}
    assert len(env.handles().open_handles()) == 1


def test_provider_failed_reconcile_raises_is_held(book, reqs, tmp_path):
    class _ReconcileRaises(MockProvider):
        def reconcile(self, handle):
            raise ConnectionError("down")

    env = Env(tmp_path)
    p = _ReconcileRaises(book, job_failed=True, now=lambda: T0)
    with pytest.raises(esc.ProviderJobFailed):
        env.run(reqs, p, book)
    assert env.budget.spent()["held"] == {i: "provider_failed" for i in _ids(reqs)}
    assert env.lines("release") == []


# --- 4. re-parse dead end: based_on is part of the request id ------------------------------

def test_reparse_gets_new_id_old_result_stale(book, synth_doc, synth_pdf, store, pdir, reqs,
                                              tmp_path):
    env = Env(tmp_path / "work")
    p1 = _mock(book)
    assert len(env.run(reqs, p1, book)) == 3
    for o in env.overlays.all():
        env.overlays.set_status(o.overlay_id, "accepted", {"by": "test"})
    old_ovs = {o.overlay_id for o in env.overlays.all()}

    doc2 = synth_doc.model_copy(update={
        "pipeline": synth_doc.pipeline.model_copy(update={"model_tag": "qwen-next"})})
    write_artifacts(doc2, synth_pdf, flag(doc2), store)  # the re-parse
    reqs2 = requests_from_manifest(pdir)
    assert [r.item_id for r in reqs2] == [r.item_id for r in reqs]
    assert set(_ids(reqs2)).isdisjoint(_ids(reqs))

    p2 = _mock(book)
    res = env.run(reqs2, p2, book)
    assert [r.status for r in res] == ["ok", "ok", "ok"] and p2.submit_calls == 1
    chosen, stale = resolve_overlays(doc2, env.overlays.all())
    assert {o.overlay_id for o in stale} == old_ovs
    assert not any(o.overlay_id in old_ovs for o in chosen.values())

    # Same item, no re-parse: never paid twice.
    assert _ids(requests_from_manifest(pdir)) == _ids(reqs2)
    assert env.run(requests_from_manifest(pdir), p2, book) == [] and p2.submit_calls == 1


def test_local_answer_change_changes_id(pdir, reqs):
    from paperparse_ext.hardpages import load_manifest
    it = next(i for i in load_manifest(pdir).items if i.kind == "table")
    path = pdir / it.local_output
    data = json.loads(path.read_text(encoding="utf-8"))
    data["caption"] = (data.get("caption") or "") + " (re-parsed)"
    path.write_text(json.dumps(data), encoding="utf-8")
    after = {r.item_id: r.request_id for r in requests_from_manifest(pdir)}
    before = {r.item_id: r.request_id for r in reqs}
    assert after[it.item_id] != before[it.item_id]
    assert all(after[k] == v for k, v in before.items() if k != it.item_id)


# --- 5. output bound ---------------------------------------------------------------------

def test_output_limit_passed_reserved_and_overrun_flagged(book, reqs, tmp_path):
    env = Env(tmp_path)
    tbl = reqs[1].request_id
    p = _mock(book, overrun_ids=[tbl])
    res = {r.request_id: r for r in env.run(reqs, p, book)}
    est = estimate(reqs, "mock", mode="batch", on=ON, book=book)
    assert p.max_output_tokens == {e.request_id: e.output_tokens for e in est.requests}
    entry = next(e for e in book.entries if e.provider == "mock")
    reserved = {e["request_id"]: e["usd"] for e in env.lines("reserve")}
    by_est = {e.request_id: e for e in est.requests}
    for rid, usd in reserved.items():   # reserved amount = input + the output limit
        assert usd == pytest.approx(
            (by_est[rid].input_tokens * entry.batch_in_usd_per_mtok
             + p.max_output_tokens[rid] * entry.batch_out_usd_per_mtok) / 1e6)
    settles = {e["request_id"]: e for e in env.lines("settle")}
    assert res[tbl].usage.output_tokens > p.max_output_tokens[tbl]
    assert settles[tbl]["usd"] == pytest.approx(res[tbl].usage.cost_usd)
    assert settles[tbl]["usd"] > reserved[tbl]
    assert settles[tbl]["flags"] == ["output_over_limit"]
    assert all("flags" not in e for rid, e in settles.items() if rid != tbl)
    assert env.budget.spent()["total"] == pytest.approx(
        sum(r.usage.cost_usd for r in res.values()))


# --- 6. batch support enforced -------------------------------------------------------------

class _NoBatch(MockProvider):
    supports_batch = False


def test_batch_unsupported_raises_before_reserve(book, reqs, tmp_path):
    env = Env(tmp_path)
    p = _NoBatch(book, now=lambda: T0)
    with pytest.raises(ValueError, match="batch") as ei:
        env.run(reqs, p, book, mode="batch")
    assert type(ei.value).__name__ == "UnsupportedMode"
    assert p.submit_calls == 0 and not env.ledger.exists()
    assert [r.status for r in env.run(reqs, p, book, mode="sync")] == ["ok", "ok", "ok"]


# --- 7. unverified prices -------------------------------------------------------------------

def _unverified(book):
    return book.model_copy(update={"entries": [
        e.model_copy(update={"verified": False}) if e.provider == "mock" else e
        for e in book.entries]})


def test_unverified_price_refused_without_confirmation(book, reqs, tmp_path):
    ub = _unverified(book)
    est = estimate(reqs, "mock", mode="batch", on=ON, book=ub)   # dry run still prices it
    assert est.verified is False and est.total_usd > 0
    env = Env(tmp_path)
    p = _mock(ub)
    with pytest.raises(ValueError, match="unverified") as ei:
        env.run(reqs, p, ub)
    assert type(ei.value).__name__ == "UnverifiedPrice"
    assert p.submit_calls == 0 and not env.ledger.exists()


def test_unverified_price_with_confirmation_runs(book, reqs, tmp_path):
    ub = _unverified(book)
    env = Env(tmp_path)
    p = _mock(ub)
    res = env.run(reqs, p, ub, allow_unverified_price=True)
    assert [r.status for r in res] == ["ok", "ok", "ok"] and p.submit_calls == 1


# --- 8. open reservations checked before the cache filter ----------------------------------

def test_stored_ok_result_with_open_reservation(book, reqs, tmp_path):
    """Crash between ResultStore.add and Budget.settle: the stored result of the same
    attempt settles it (amendment a: matched by attempt; an untagged result never does)."""
    env = Env(tmp_path)
    est = estimate(reqs, "mock", mode="batch", on=ON, book=book)
    attempts = env.budget.reserve(reqs, est)
    fetched = [EscalationResult(
        request_id=e.request_id, provider="mock", model="mock-1", mode="batch",
        status="ok", output={"latex": "x", "number": None}, error=None,
        usage=Usage(input_tokens=e.input_tokens, output_tokens=e.output_tokens,
                    cost_usd=e.cost_usd), received_at=T0.isoformat())
        for e in est.requests]
    untagged = Env(tmp_path / "untagged")
    untagged.budget.reserve(reqs, est)
    for r in fetched:
        untagged.results.add(r)
    with pytest.raises(RuntimeError, match="open reservation"):
        untagged.run(reqs, _mock(book), book)
    assert untagged.lines("settle") == []
    fetched = [r.model_copy(update={"attempt": attempts[r.request_id]}) for r in fetched]
    for r in fetched:
        env.results.add(r)

    p2 = _mock(book)
    assert env.run(reqs, p2, book) == []
    assert p2.submit_calls == 0
    spent = env.budget.spent()
    assert spent["open_reservations"] == {}
    assert spent["total"] == pytest.approx(sum(r.usage.cost_usd for r in fetched))
    assert len(env.lines("settle")) == 3
    assert len(env.overlays.all()) == 3
    assert env.run(reqs, p2, book) == [] and len(env.lines("settle")) == 3  # settled once


def test_cached_ok_with_foreign_open_reservation_blocks(book, reqs, tmp_path):
    env = Env(tmp_path)
    assert len(env.run(reqs, _mock(book), book)) == 3      # all cached as ok
    rid = reqs[0].request_id
    foreign = Estimate(provider="mock", model="mock-2", mode="batch", on=ON,
                       requests=[RequestEstimate(request_id=rid, input_tokens=1,
                                                 output_tokens=1, cost_usd=0.01)],
                       input_tokens=1, output_tokens=1, total_usd=0.01, verified=True)
    env.budget.reserve(reqs, foreign)
    p = _mock(book)
    with pytest.raises(RuntimeError, match="open reservation") as ei:
        env.run(reqs, p, book)
    assert ei.value.request_ids == [rid] and p.submit_calls == 0
    assert env.budget.spent()["open_reservations"] == {rid: pytest.approx(0.01)}


# --- 9. hold failure chained; strict money ---------------------------------------------------

class _HoldFails(Budget):
    def hold(self, request_id, event, detail=""):
        raise OSError("disk full at /secret/path")


class _SubmitRaising(MockProvider):
    def __init__(self, book, exc):
        super().__init__(book, now=lambda: T0)
        self.exc = exc

    def submit(self, requests, *, model, mode, max_output_tokens=None,
               idempotency_key=None):
        self.submit_calls += 1
        raise self.exc


def test_hold_failure_chained_to_submit_error(book, reqs, tmp_path, caplog):
    env = Env(tmp_path, budget_cls=_HoldFails)
    exc = RuntimeError("submit boom")
    with caplog.at_level(logging.ERROR, logger="paperparse_ext.escalation"):
        with pytest.raises(RuntimeError) as ei:
            env.run(reqs, _SubmitRaising(book, exc), book)
    assert ei.value is exc
    ctx = ei.value.__context__
    notes = " ".join(getattr(ei.value, "__notes__", []))
    assert isinstance(ctx, OSError) or "OSError" in notes
    assert "OSError" in notes
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "OSError" in logged and "disk full" not in logged
    # the reservations stay open: nothing was released
    assert sorted(env.budget.spent()["open_reservations"]) == _ids(reqs)
    assert env.lines("release") == []


def test_money_strict():
    for bad in (True, False, "0.1", "1"):
        with pytest.raises(ValueError):
            Usage(input_tokens=0, output_tokens=0, cost_usd=bad)
        with pytest.raises(ValueError):
            BudgetConfig(max_usd_total=bad)
        with pytest.raises(ValueError):
            RequestEstimate(request_id="r", input_tokens=0, output_tokens=0, cost_usd=bad)
        with pytest.raises(ValueError):
            PriceEntry(provider="p", model="m", in_usd_per_mtok=bad, out_usd_per_mtok=1,
                       batch_in_usd_per_mtok=None, batch_out_usd_per_mtok=None,
                       image={"method": "fixed", "tokens": 1}, verified=True)
    assert Usage(input_tokens=0, output_tokens=0, cost_usd=1).cost_usd == 1.0
    assert BudgetConfig(max_usd_total=0).max_usd_total == 0.0
    assert Usage.model_validate_json(
        '{"input_tokens": 0, "output_tokens": 0, "cost_usd": 2}').cost_usd == 2.0


# --- 12. no network client, no key from the environment --------------------------------------

NET = {"socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp",
       "websocket", "websockets", "grpc", "subprocess", "anthropic", "openai", "google",
       "openrouter", "boto3", "botocore"}


def test_no_network_client_or_key_env():
    files = sorted(PKG_DIR.rglob("*.py"))
    assert len(files) >= 14
    for f in files:
        src = f.read_text(encoding="utf-8")
        assert "openrouter.env" not in src and "API_KEY" not in src, f
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] if node.level == 0 else []
            elif isinstance(node, ast.Attribute):
                assert node.attr not in ("environ", "getenv", "environb"), f
                continue
            elif isinstance(node, ast.Name):
                assert node.id not in ("environ", "getenv"), f
                continue
            else:
                continue
            for m in mods:
                assert m.split(".")[0] not in NET, f"{f.name} imports {m}"
    assert esc.registered() == ["mock"]
