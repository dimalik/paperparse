"""PKG-20261120-R4: budget caps and the append-only ledger."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from paperparse_ext.escalation import (
    BasedOn, Budget, BudgetConfig, BudgetExceeded, EscalationRequest, EscalationResult,
    Usage,
)
from paperparse_ext.escalation.estimate import Estimate, RequestEstimate

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _req(rid, sha="a" * 64):
    return EscalationRequest(
        request_id=rid, source_sha256=sha, item_id="eq-001", target_id="eq-001",
        task="equation_latex", prompt_version="escalate/equation_latex/v0", priority="normal",
        images=[], text_layer="", local_output={}, reasons=[],
        based_on=BasedOn(source_sha256=sha, model_tag=None, config_hash="c",
                         local_output_sha256="0" * 64))


def _est(*pairs):
    reqs = [RequestEstimate(request_id=rid, input_tokens=1, output_tokens=1, cost_usd=usd)
            for rid, usd in pairs]
    return Estimate(provider="mock", model="mock-1", mode="batch", on=date(2026, 11, 20),
                    requests=reqs, input_tokens=len(reqs), output_tokens=len(reqs),
                    total_usd=sum(u for _, u in pairs), verified=True)


def _res(rid, usd, status="ok"):
    return EscalationResult(request_id=rid, provider="mock", model="mock-1", mode="batch",
                            status=status, output={} if status == "ok" else None,
                            error=None if status == "ok" else "x",
                            usage=Usage(input_tokens=0, output_tokens=0, cost_usd=usd),
                            received_at=T0.isoformat())


def _lines(p):
    return p.read_text(encoding="utf-8").splitlines() if p.exists() else []


@pytest.fixture()
def ledger(tmp_path):
    return tmp_path / "ledger.jsonl"


def test_reserve_settle_release(ledger):
    b = Budget(ledger, now=Clock(T0))
    b.reserve([_req("r1"), _req("r2")], _est(("r1", 0.1), ("r2", 0.2)))
    assert len(_lines(ledger)) == 2
    s = b.spent()
    assert s["total"] == pytest.approx(0.3) and s["today"] == pytest.approx(0.3)
    assert s["open_reservations"] == {"r1": pytest.approx(0.1), "r2": pytest.approx(0.2)}
    b.settle(_res("r1", 0.05), "a" * 64)
    s = b.spent()
    assert s["total"] == pytest.approx(0.25)
    assert set(s["open_reservations"]) == {"r2"}
    b.release("r2")
    s = b.spent()
    assert s["total"] == pytest.approx(0.05) and s["open_reservations"] == {}
    assert s["per_paper"] == {"a" * 64: pytest.approx(0.05)}
    n = len(_lines(ledger))
    b.release("r2")  # no open reservation -> no-op
    assert len(_lines(ledger)) == n


@pytest.mark.parametrize("cfg,pairs,cap", [
    (BudgetConfig(max_usd_per_request=0.1), [("r1", 0.05), ("r2", 0.2)], "per_request"),
    (BudgetConfig(max_usd_per_paper=0.25), [("r1", 0.2), ("r2", 0.2)], "per_paper"),
    (BudgetConfig(max_usd_per_paper=10, max_usd_per_day=0.3), [("r1", 0.2), ("r2", 0.2)],
     "per_day"),
    (BudgetConfig(max_usd_per_paper=10, max_usd_per_day=10, max_usd_total=0.3),
     [("r1", 0.2), ("r2", 0.2)], "total"),
])
def test_caps(ledger, cfg, pairs, cap):
    b = Budget(ledger, cfg, now=Clock(T0))
    with pytest.raises(BudgetExceeded) as ei:
        b.reserve([_req(r) for r, _ in pairs], _est(*pairs))
    assert ei.value.cap == cap
    assert ei.value.would_be > ei.value.limit
    assert not ledger.exists() or _lines(ledger) == []


def test_per_paper_counts_committed(ledger):
    b = Budget(ledger, BudgetConfig(max_usd_per_paper=0.5), now=Clock(T0))
    b.reserve([_req("r1")], _est(("r1", 0.3)))
    b.reserve([_req("x", sha="b" * 64)], _est(("x", 0.3)))  # other paper: fine
    with pytest.raises(BudgetExceeded) as ei:
        b.reserve([_req("r2")], _est(("r2", 0.3)))
    assert ei.value.cap == "per_paper" and ei.value.would_be == pytest.approx(0.6)


def test_yesterday_counts_for_total_not_day(ledger):
    # PKG-146 amendment b, decision 10: the daily cap counts what is settled today plus every
    # open reservation of any date; yesterday's SETTLED amount still does not count.
    clock = Clock(T0 - timedelta(days=1))
    cfg = BudgetConfig(max_usd_per_paper=100, max_usd_per_day=1.2, max_usd_total=1.5)
    b = Budget(ledger, cfg, now=clock)
    b.reserve([_req("r1")], _est(("r1", 0.4)))
    b.settle(_res("r1", 0.4), "a" * 64)
    b.reserve([_req("r2")], _est(("r2", 0.4)))
    clock.t = T0
    s = b.spent()
    assert s["today"] == pytest.approx(0.4) and s["total"] == pytest.approx(0.8)
    b.reserve([_req("r3")], _est(("r3", 0.45)))  # per day: 0.4 open + 0.45 <= 1.2
    b.settle(_res("r3", 0.45), "a" * 64)
    with pytest.raises(BudgetExceeded) as ei:  # day 1.15 <= 1.2; total: 1.25 + 0.3 > 1.5
        b.reserve([_req("r4")], _est(("r4", 0.3)))
    assert ei.value.cap == "total"
    assert b.spent()["today"] == pytest.approx(0.85)


def test_retry_after_settle_keeps_cost(ledger):
    b = Budget(ledger, now=Clock(T0))
    b.reserve([_req("r1")], _est(("r1", 0.1)))
    b.settle(_res("r1", 0.02, status="error"), "a" * 64)
    b.reserve([_req("r1")], _est(("r1", 0.1)))
    assert b.spent()["total"] == pytest.approx(0.12)
    b.settle(_res("r1", 0.09), "a" * 64)
    assert b.spent()["total"] == pytest.approx(0.11)


def test_double_reserve_raises(ledger):
    b = Budget(ledger, now=Clock(T0))
    b.reserve([_req("r1")], _est(("r1", 0.1)))
    n = len(_lines(ledger))
    with pytest.raises(ValueError, match="open reservation"):
        b.reserve([_req("r1")], _est(("r1", 0.1)))
    assert len(_lines(ledger)) == n


def test_settle_without_reservation_records(ledger):
    b = Budget(ledger, now=Clock(T0))
    b.settle(_res("z", 0.07), "c" * 64)
    assert b.spent()["per_paper"] == {"c" * 64: pytest.approx(0.07)}
