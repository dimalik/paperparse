"""PKG-20261120-R4: mock provider, registry, runner, mock-run CLI and network isolation."""

from __future__ import annotations

import ast
import json
import socket
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from paperparse.llm.schema_check import validate
from paperparse_ext.escalation import (
    OUTPUT_SCHEMAS, Budget, BudgetConfig, BudgetExceeded, MockProvider, OverlayStore,
    ResultStore, get_provider, load_pricebook, registered, requests_from_manifest,
    run_escalation,
)
from paperparse_ext.escalation.cli import main
from paperparse_ext.hardpages import flag, paper_dir, write_artifacts

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ON = date(2026, 11, 20)
PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "paperparse_ext" / "escalation"


@pytest.fixture(scope="module")
def book():
    return load_pricebook()


@pytest.fixture()
def pdir(synth_doc, synth_pdf, tmp_path):
    write_artifacts(synth_doc, synth_pdf, flag(synth_doc), tmp_path / "store")
    return paper_dir(tmp_path / "store", synth_doc.source.sha256)


@pytest.fixture()
def reqs(pdir):
    return requests_from_manifest(pdir)


class Env:
    def __init__(self, root: Path, cfg: BudgetConfig = BudgetConfig()):
        now = lambda: T0  # noqa: E731
        self.ledger = root / "ledger.jsonl"
        self.budget = Budget(self.ledger, cfg, now=now)
        self.results = ResultStore(root / "results.jsonl")
        self.overlays = OverlayStore(root / "overlays.jsonl", now=now)

    def run(self, reqs, provider, book, mode="batch", **kw):
        return run_escalation(reqs, provider=provider, model="mock", mode=mode, book=book,
                              budget=self.budget, results=self.results,
                              overlays=self.overlays, on=ON, **kw)


def _mock(book, **kw):
    return MockProvider(book, now=lambda: T0, **kw)


def _limits(reqs, n=10_000):
    return {r.request_id: n for r in reqs}


def test_registry(book):
    assert "mock" in registered()
    p = get_provider("mock", book=book)
    assert p.name == "mock" and p.supports_batch
    with pytest.raises(KeyError, match="mock"):
        get_provider("nope")


def test_mock_poll_fetch(book, reqs):
    p = _mock(book, polls_until_done=2)
    h = p.submit(reqs, model="mock-1", mode="batch", max_output_tokens=_limits(reqs),
                 idempotency_key="k1")
    assert len(h.handle_id) == 16 and h.request_ids == [r.request_id for r in reqs]
    with pytest.raises(RuntimeError):
        p.fetch(h)
    assert [p.poll(h), p.poll(h), p.poll(h), p.poll(h)] == ["pending", "pending", "done", "done"]
    res = p.fetch(h)
    assert [r.status for r in res] == ["ok", "ok", "ok"]
    hs = p.submit(reqs, model="mock-1", mode="sync", max_output_tokens=_limits(reqs),
                  idempotency_key="k2")
    assert hs.handle_id != h.handle_id and p.submit_calls == 2
    assert p.poll(hs) == "done"
    sync = p.fetch(hs)
    assert sync[0].usage.cost_usd == pytest.approx(2 * res[0].usage.cost_usd)


def test_mock_outputs_validate(book, reqs):
    p = _mock(book, polls_until_done=0)
    h = p.submit(reqs, model="mock-1", mode="batch", max_output_tokens=_limits(reqs),
                 idempotency_key="k1")
    assert p.poll(h) == "done"
    res = p.fetch(h)
    by = {r.request_id: r for r in res}
    for rq in reqs:
        out = by[rq.request_id].output
        assert validate(out, OUTPUT_SCHEMAS[rq.task]) == [], rq.task
    eq, tbl, _ = reqs
    assert by[eq.request_id].output["latex"] == "\\mathrm{MOCK}_{" + eq.request_id[:8] + "}"
    assert by[eq.request_id].output["number"] == eq.local_output.get("number")
    t = by[tbl.request_id].output
    assert (t["n_rows"], t["n_cols"], t["header_rows"]) == (3, 3, 1)
    assert len(t["cells"]) == 9 and set(t["cells"][0]) == {"r", "c", "rs", "cs", "text"}
    # page_transcribe schema with a non-empty table also validates
    page_val = {"equations": [{"latex": "x", "number": None}],
                "tables": [{**t, "label": None}]}
    assert validate(page_val, OUTPUT_SCHEMAS["page_transcribe"]) == []
    assert validate({"latex": 1}, OUTPUT_SCHEMAS["equation_latex"]) != []


def test_run_escalation(book, reqs, tmp_path):
    env = Env(tmp_path)
    p = _mock(book)
    res = env.run(reqs, p, book)
    assert [r.status for r in res] == ["ok", "ok", "ok"]
    ovs = env.overlays.all()
    assert len(ovs) == 3 and {o.status for o in ovs} == {"proposed"}
    assert [o.target_kind for o in ovs] == ["equation", "table", "page"]
    assert env.budget.spent()["total"] == pytest.approx(sum(r.usage.cost_usd for r in res))
    assert env.budget.spent()["open_reservations"] == {}
    assert p.submit_calls == 1
    assert env.run(reqs, p, book) == []
    assert p.submit_calls == 1


def test_run_with_failure_then_retry(book, reqs, tmp_path):
    env = Env(tmp_path)
    bad = reqs[1].request_id
    p = _mock(book, fail_ids=[bad])
    res = env.run(reqs, p, book)
    assert [r.status for r in res] == ["ok", "error", "ok"]
    assert len(env.overlays.all()) == 2
    settles = [json.loads(x) for x in env.ledger.read_text().splitlines()]
    bad_settle = [e for e in settles if e["kind"] == "settle" and e["request_id"] == bad]
    assert len(bad_settle) == 1 and bad_settle[0]["usd"] == 0
    p2 = _mock(book)
    res2 = env.run(reqs, p2, book)
    assert p2.submit_calls == 1
    assert [r.request_id for r in res2] == [bad]
    assert len(env.overlays.all()) == 3
    all_res = [json.loads(x) for x in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert env.budget.spent()["total"] == pytest.approx(
        sum(r["usage"]["cost_usd"] for r in all_res))


def test_refusal_no_overlay(book, reqs, tmp_path):
    env = Env(tmp_path)
    res = env.run(reqs, _mock(book, refuse_ids=[reqs[0].request_id]), book, mode="sync")
    assert [r.status for r in res] == ["refused", "ok", "ok"]
    assert len(env.overlays.all()) == 2


def test_budget_blocks_submit(book, reqs, tmp_path):
    env = Env(tmp_path, BudgetConfig(max_usd_per_request=0.000001))
    p = _mock(book)
    with pytest.raises(BudgetExceeded) as ei:
        env.run(reqs, p, book)
    assert ei.value.cap == "per_request"
    assert p.submit_calls == 0
    assert not (tmp_path / "ledger.jsonl").exists()


def test_poll_exhaustion_holds(book, reqs, tmp_path):
    # PKG-146 (gate "Before N5"): poll exhaustion keeps the reservations (was: released).
    env = Env(tmp_path)
    sleeps = []
    with pytest.raises(RuntimeError, match="polls"):
        env.run(reqs, _mock(book, polls_until_done=10), book, max_polls=3,
                sleep=sleeps.append)
    assert sleeps == [1.0, 1.0]
    spent = env.budget.spent()
    assert sorted(spent["open_reservations"]) == sorted(r.request_id for r in reqs)
    assert spent["held"] == {r.request_id: "poll_exhausted" for r in reqs}
    assert spent["total"] > 0


def test_model_provider_mismatch(book, reqs, tmp_path):
    env = Env(tmp_path)
    with pytest.raises(ValueError, match="provider"):
        run_escalation(reqs, provider=_mock(book), model="opus", mode="batch", book=book,
                       budget=env.budget, results=env.results, overlays=env.overlays, on=ON)


def test_mock_run_cli_without_network(pdir, tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    work = tmp_path / "work"
    assert main(["mock-run", str(pdir), "--work", str(work)]) == 0
    out = capsys.readouterr().out
    assert "3 results: ok 3" in out and "ledger total $" in out
    for name in ("ledger.jsonl", "results.jsonl", "overlays.jsonl"):
        assert (work / name).exists()
    assert main(["mock-run", str(pdir), "--work", str(work), "--mode", "sync"]) == 0
    assert "0 results" in capsys.readouterr().out


FORBIDDEN = {"socket", "ssl", "http", "urllib", "requests", "httpx", "subprocess"}


def test_no_network_imports_or_secrets():
    files = sorted(PKG_DIR.rglob("*.py"))
    assert len(files) >= 13
    for f in files:
        src = f.read_text(encoding="utf-8")
        assert "openrouter.env" not in src and "API_KEY" not in src, f
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] if node.level == 0 else []
            else:
                continue
            for m in mods:
                assert m.split(".")[0] not in FORBIDDEN, f"{f.name} imports {m}"
