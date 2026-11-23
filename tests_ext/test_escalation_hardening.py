"""PKG-20261120-F2: escalation hardening (review items R4-1 .. R4-5)."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from paperparse_ext.escalation import (
    Budget, BudgetConfig, EstimateConfig, IncompleteFetch, MockProvider, OverlayStore,
    PriceEntry, ProviderProtocolError, RequestEstimate, ResultStore, SubmitNotAccepted,
    UnresolvedReservations, Usage, estimate, load_pricebook, requests_from_manifest,
    run_escalation,
)
from paperparse_ext.escalation.cli import main
from paperparse_ext.hardpages import flag, load_manifest, paper_dir, write_artifacts

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ON = date(2026, 11, 20)
EXT_DIR = Path(__file__).resolve().parents[1] / "src" / "paperparse_ext"
PKG_DIR = EXT_DIR / "escalation"
BAD = [float("nan"), float("inf"), float("-inf"), -0.01]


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
        self.results_path = root / "results.jsonl"
        self.overlays_path = root / "overlays.jsonl"
        self.budget = Budget(self.ledger, cfg, now=now)
        self.results = ResultStore(self.results_path)
        self.overlays = OverlayStore(self.overlays_path, now=now)

    def run(self, reqs, provider, book, mode="batch", **kw):
        return run_escalation(reqs, provider=provider, model="mock", mode=mode, book=book,
                              budget=self.budget, results=self.results,
                              overlays=self.overlays, on=ON, **kw)

    def lines(self, kind=None):
        if not self.ledger.exists():
            return []
        out = [json.loads(x) for x in self.ledger.read_text(encoding="utf-8").splitlines()
               if x.strip()]
        return out if kind is None else [e for e in out if e["kind"] == kind]


def _mock(book, **kw):
    return MockProvider(book, now=lambda: T0, **kw)


class _FetchTampering(MockProvider):
    def __init__(self, book, tamper):
        super().__init__(book, now=lambda: T0)
        self.tamper = tamper

    def fetch(self, handle):
        return self.tamper(super().fetch(handle))


class _SubmitRaising(MockProvider):
    def __init__(self, book, exc):
        super().__init__(book, now=lambda: T0)
        self.exc = exc

    def submit(self, requests, *, model, mode, max_output_tokens, idempotency_key):
        self.submit_calls += 1
        raise self.exc


# --- R4-1 ------------------------------------------------------------------------------

def test_no_stdlib_shadowing_module_names():
    assert not (PKG_DIR / "types.py").exists()
    assert (PKG_DIR / "models.py").exists()
    stems = [f.stem for f in EXT_DIR.rglob("*.py") if not f.stem.startswith("__")]
    assert "models" in stems
    shadow = sorted(s for s in stems if s in sys.stdlib_module_names)
    assert shadow == []


# --- R4-2 ------------------------------------------------------------------------------

def _price(**kw):
    base = dict(provider="p", model="m", in_usd_per_mtok=1.0, out_usd_per_mtok=1.0,
                batch_in_usd_per_mtok=0.5, batch_out_usd_per_mtok=0.5,
                image={"method": "fixed", "tokens": 1}, verified=True)
    return PriceEntry(**{**base, **kw})


@pytest.mark.parametrize("bad", BAD, ids=["nan", "inf", "-inf", "neg"])
def test_money_fields_reject_bad_values(bad):
    with pytest.raises(ValueError):
        Usage(input_tokens=0, output_tokens=0, cost_usd=bad)
    for cap in ("max_usd_per_request", "max_usd_per_paper", "max_usd_per_day",
                "max_usd_total"):
        with pytest.raises(ValueError):
            BudgetConfig(**{cap: bad})
    for field in ("in_usd_per_mtok", "out_usd_per_mtok", "batch_in_usd_per_mtok",
                  "batch_out_usd_per_mtok"):
        with pytest.raises(ValueError):
            _price(**{field: bad})
    with pytest.raises(ValueError):
        RequestEstimate(request_id="r", input_tokens=0, output_tokens=0, cost_usd=bad)


def test_token_and_estimate_config_bounds():
    with pytest.raises(ValueError):
        Usage(input_tokens=-1, output_tokens=0, cost_usd=0.0)
    with pytest.raises(ValueError):
        Usage(input_tokens=0, output_tokens=-1, cost_usd=0.0)
    for x in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            EstimateConfig(chars_per_token=x)
    with pytest.raises(ValueError):
        EstimateConfig(prompt_overhead_tokens=-1)
    with pytest.raises(ValueError):
        EstimateConfig(output_tokens={"page_transcribe": -1, "table_grid": 1,
                                      "equation_latex": 1})
    with pytest.raises(ValueError):
        _price(image={"method": "fixed", "tokens": -1})
    with pytest.raises(ValueError):
        _price(image={"method": "patch", "patch": 28, "max_side_px": 0})
    # defaults, zero caps, None batch prices and the shipped price book still load
    EstimateConfig()
    BudgetConfig()
    BudgetConfig(max_usd_total=0)
    _price(batch_in_usd_per_mtok=None, batch_out_usd_per_mtok=None)
    assert load_pricebook().entries


@pytest.mark.parametrize("usd", ["NaN", "-1"])
def test_ledger_rejects_invalid_usd(tmp_path, usd):
    ledger = tmp_path / "ledger.jsonl"
    good = {"ts": T0.isoformat(), "kind": "reserve", "request_id": "r1",
            "source_sha256": "a" * 64, "provider": "mock", "model": "mock-1", "usd": 0.1}
    bad = json.dumps({**good, "request_id": "r2", "usd": 0}).replace(
        '"usd": 0', f'"usd": {usd}')
    ledger.write_text(json.dumps(good) + "\n" + bad + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        Budget(ledger, now=lambda: T0).spent()


# --- R4-3 ------------------------------------------------------------------------------

def _item(pdir, kind):
    m = load_manifest(pdir)
    return m, next(it for it in m.items if it.kind == kind)


def test_untouched_artifacts_build_three_requests(pdir, reqs):
    assert [r.task for r in reqs] == ["equation_latex", "table_grid", "page_transcribe"]
    assert all(r.images and r.images[0].width_px > 0 for r in reqs)
    assert [r.request_id for r in requests_from_manifest(pdir)] == \
        [r.request_id for r in reqs]


def test_crop_sha_mismatch(pdir):
    _, it = _item(pdir, "equation")
    assert it.crop is not None
    with open(pdir / it.crop, "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="sha256 mismatch") as ei:
        requests_from_manifest(pdir)
    assert it.item_id in str(ei.value)


def test_page_image_sha_mismatch(pdir):
    m, it = _item(pdir, "page")
    page = next(p for p in m.pages if p.page == it.page)
    assert page.image is not None
    with open(pdir / page.image, "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="sha256 mismatch") as ei:
        requests_from_manifest(pdir)
    assert it.item_id in str(ei.value)


def test_missing_crop(pdir):
    _, it = _item(pdir, "table")
    assert it.crop is not None
    (pdir / it.crop).unlink()
    with pytest.raises(ValueError, match="cannot be read") as ei:
        requests_from_manifest(pdir)
    assert it.item_id in str(ei.value)


# --- R4-4 ------------------------------------------------------------------------------

def _assert_protocol_state(env, reqs):
    ids = [r.request_id for r in reqs]
    assert not env.results_path.exists() or env.results_path.read_text() == ""
    assert env.overlays.all() == []
    assert env.lines("settle") == []
    spent = env.budget.spent()
    assert sorted(spent["open_reservations"]) == sorted(ids)
    assert spent["held"] == {i: "fetch_protocol_error" for i in ids}


def _dup(res):
    return res + [res[0]]


def _unknown(res):
    return [res[0].model_copy(update={"request_id": "x" * 24}), *res[1:]]


def _identity(res):
    return [*res[:-1], res[-1].model_copy(update={"model": "other"})]


@pytest.mark.parametrize("tamper,reason", [(_dup, "duplicate_ids"),
                                           (_unknown, "unknown_ids"),
                                           (_identity, "identity_mismatch")])
def test_fetch_protocol_errors(book, reqs, tmp_path, tamper, reason):
    env = Env(tmp_path)
    with pytest.raises(ProviderProtocolError) as ei:
        env.run(reqs, _FetchTampering(book, tamper), book)
    assert ei.value.reason == reason
    _assert_protocol_state(env, reqs)
    holds = env.lines("hold")
    assert len(holds) == 3 and {h["detail"] for h in holds} == {reason}


def test_fetch_missing_result(book, reqs, tmp_path):
    env = Env(tmp_path)
    third = reqs[2].request_id
    with pytest.raises(IncompleteFetch) as ei:
        env.run(reqs, _FetchTampering(book, lambda res: res[:-1]), book)
    assert ei.value.missing == [third]
    assert len(ei.value.results) == 2
    stored = env.results_path.read_text().splitlines()
    assert len(stored) == 2
    assert len(env.overlays.all()) == 2
    assert len(env.lines("settle")) == 2
    spent = env.budget.spent()
    assert list(spent["open_reservations"]) == [third]
    assert spent["held"] == {third: "fetch_missing_result"}


# --- R4-5 ------------------------------------------------------------------------------

def test_ambiguous_submit_keeps_reservations(book, reqs, tmp_path):
    env = Env(tmp_path)
    ids = [r.request_id for r in reqs]
    exc = RuntimeError("boom sk-secret-123")
    with pytest.raises(RuntimeError) as ei:
        env.run(reqs, _SubmitRaising(book, exc), book)
    assert ei.value is exc
    spent = env.budget.spent()
    assert sorted(spent["open_reservations"]) == sorted(ids)
    reserved = sum(e["usd"] for e in env.lines("reserve"))
    assert spent["total"] == pytest.approx(reserved) and spent["total"] > 0
    holds = env.lines("hold")
    assert len(holds) == 3
    assert all(h["event"] == "submit_ambiguous" and h["detail"] == "RuntimeError"
               for h in holds)
    assert "sk-secret-123" not in env.ledger.read_text(encoding="utf-8")
    assert not env.results_path.exists()
    assert env.overlays.all() == []


def test_retry_blocked_until_released(book, reqs, tmp_path):
    env = Env(tmp_path)
    ids = [r.request_id for r in reqs]
    with pytest.raises(RuntimeError):
        env.run(reqs, _SubmitRaising(book, RuntimeError("x")), book)
    healthy = _mock(book)
    n_lines = len(env.lines())
    with pytest.raises(UnresolvedReservations) as ei:
        env.run(reqs, healthy, book)
    assert ei.value.request_ids == ids
    assert healthy.submit_calls == 0
    assert len(env.lines()) == n_lines  # nothing reserved or written
    for i in ids:
        env.budget.release(i)
    res = env.run(reqs, healthy, book)
    assert [r.status for r in res] == ["ok", "ok", "ok"]
    assert env.budget.spent()["held"] == {}


def test_definite_rejection_releases(book, reqs, tmp_path):
    env = Env(tmp_path)
    with pytest.raises(SubmitNotAccepted):
        env.run(reqs, _SubmitRaising(book, SubmitNotAccepted("no")), book)
    spent = env.budget.spent()
    assert spent["open_reservations"] == {}
    assert spent["total"] == 0
    assert len(env.lines("release")) == 3
    assert env.lines("hold") == []
    res = env.run(reqs, _mock(book), book)
    assert [r.status for r in res] == ["ok", "ok", "ok"]


def test_budget_hold(book, reqs, tmp_path):
    env = Env(tmp_path)
    b = env.budget
    rid = reqs[0].request_id
    with pytest.raises(ValueError):
        b.hold(rid, "submit_ambiguous")
    b.reserve(reqs, estimate(reqs, "mock", mode="batch", on=ON, book=book))
    with pytest.raises(ValueError):
        b.hold(rid, "nope")  # type: ignore[arg-type]
    before = b.spent()["total"]
    b.hold(rid, "submit_ambiguous", "RuntimeError")
    assert b.spent()["held"] == {rid: "submit_ambiguous"}
    assert b.spent()["total"] == pytest.approx(before)
    hold = env.lines("hold")[0]
    reserve = next(e for e in env.lines("reserve") if e["request_id"] == rid)
    assert hold["usd"] == reserve["usd"] and hold["source_sha256"] == reserve["source_sha256"]
    b.release(rid)
    assert b.spent()["held"] == {}
    assert rid not in b.spent()["open_reservations"]


# --- CLI -------------------------------------------------------------------------------

def test_cli_mock_run_unresolved(book, pdir, reqs, tmp_path, capsys):
    work = tmp_path / "work"
    Budget(work / "ledger.jsonl").reserve(
        reqs, estimate(reqs, "mock", mode="batch", on=ON, book=book))
    assert main(["mock-run", str(pdir), "--work", str(work)]) == 1
    err = capsys.readouterr().err
    lines = err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("error:")
    assert not (work / "results.jsonl").exists()
