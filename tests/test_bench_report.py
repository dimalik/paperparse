"""Tests for paperparse.bench.report."""

from __future__ import annotations

import json

from test_bench_score import T

from paperparse.bench.report import aggregate, compare, main, target_bars, write_report
from paperparse.bench.score import TestResult


def _setup():
    tests = [
        T("text_present", text="a", tags=["split:dev", "two_column"], paper_id="p1"),
        T("text_present", text="b", tags=["split:dev"], paper_id="p1", verified=True),
        T("region_not_flow", page=0, bbox=[0, 0, 1, 1], tags=["split:test"], paper_id="p2"),
        T("order", before="a", after="b", tags=["cross_column", "split:test"], paper_id="p2"),
    ]
    results = [
        TestResult(tests[0].id, "text_present", True, {}, ""),
        TestResult(tests[1].id, "text_present", False, {}, "not found"),
        TestResult(tests[2].id, "region_not_flow", None, {}, "n/a"),
        TestResult(tests[3].id, "order", True, {}, ""),
    ]
    return tests, results


def test_aggregate_excludes_na():
    tests, results = _setup()
    agg = aggregate(results, tests)
    a = agg["all"]
    assert a["overall"] == {"n": 4, "passed": 2, "failed": 1, "na": 1, "rate": 2 / 3}
    assert a["by_type"]["region_not_flow"]["rate"] is None
    assert a["by_type"]["region_not_flow"]["na"] == 1
    assert a["by_type"]["text_present"]["rate"] == 0.5
    assert a["by_paper"]["p2"]["rate"] == 1.0
    assert a["by_split"]["dev"]["rate"] == 0.5 and a["by_split"]["test"]["na"] == 1
    assert a["by_tag"]["cross_column"]["rate"] == 1.0
    v = agg["verified"]
    assert v["overall"]["n"] == 1 and v["overall"]["rate"] == 0.0


def test_write_report_files(tmp_path):
    tests, results = _setup()
    metrics = {"p1/arxiv": {"text_sim": 0.9, "figure_recall": None, "verify_errors": 0}}
    write_report(tmp_path / "run", results, tests, metrics, {"system": "x", "run_id": "r1"})
    data = json.loads((tmp_path / "run" / "results.json").read_text())
    assert len(data["results"]) == 4 and data["results"][0]["paper_id"] == "p1"
    assert data["run_meta"]["system"] == "x"
    md = (tmp_path / "run" / "summary.md").read_text()
    assert "## Pass rate by type" in md and "| text_present | 2 | 1 | 1 | 0 | 50.0% |" in md
    assert "## Target bars (v1, targets for the full system)" in md
    assert "not acceptance criteria" in md and data["target_bars_note"]
    assert "| text_present >= 99% | 50.0% | 2 | not met |" in md
    assert "| order[cross_column] >= 95% | 100.0% | 1 | met |" in md
    assert "| zero verification errors | 0 | 1 | met |" in md
    assert "PASS" not in md and "MISS" not in md
    assert "## Document metrics" in md and "text_sim" in md
    assert "Failing tests (top 30 of 1)" in md and tests[1].id in md


def test_target_bars_no_data_is_miss():
    bars = {b["bar"]: b for b in target_bars([], {})}
    assert all(b["status"] == "not met" for b in bars.values())
    assert bars["figure >= 95%"]["value"] is None
    assert not any("recall@0.5" in b or "IoU" in b for b in bars)


def test_figure_bar_uses_figure_test_pass_rate():
    recs = [{"type": "figure", "passed": True, "tags": []}] * 19 + \
        [{"type": "figure", "passed": False, "tags": []}]
    (bar,) = [b for b in target_bars(recs, {}) if b["bar"] == "figure >= 95%"]
    assert bar["value"] == 0.95 and bar["n"] == 20 and bar["status"] == "met"


def test_compare_lists_flips(tmp_path, capsys):
    tests, results = _setup()
    write_report(tmp_path / "a", results, tests)
    flipped = [TestResult(results[0].id, "text_present", False, {}, "lost it"),
               TestResult(results[1].id, "text_present", True, {}, ""),
               results[2], results[3]]
    write_report(tmp_path / "b", flipped, tests)
    out = compare(tmp_path / "a", tmp_path / "b")
    assert "## By type" in out and "## By tag" in out
    p2f = out.split("Flipped pass -> fail (1)")[1].split("Flipped fail -> pass")[0]
    f2p = out.split("Flipped fail -> pass (1)")[1]
    assert results[0].id in p2f and results[1].id not in p2f
    assert results[1].id in f2p
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert results[0].id in capsys.readouterr().out


def test_compare_no_flips(tmp_path):
    tests, results = _setup()
    write_report(tmp_path / "a", results, tests)
    write_report(tmp_path / "b", results, tests)
    out = compare(tmp_path / "a", tmp_path / "b")
    assert "Flipped pass -> fail (0)" in out and "Flipped fail -> pass (0)" in out


# ---------------------------------------------------------------- PKG-20261116-39

def test_subcheck_rates_and_flips(tmp_path):
    from test_bench_score import _sec_doc, run

    t = T("heading", title="Data", level=1, number="2.1", parent_title="Method")
    wrong = run(t, _sec_doc())  # passes with a wrong level
    assert wrong.passed is True and wrong.subchecks["level"] is False
    right = TestResult(t.id, t.type, True, {**wrong.subchecks, "level": True}, "")
    agg = aggregate([wrong], [t])["all"]
    assert agg["subchecks"]["heading"]["level"] == {"n": 1, "true": 0, "rate": 0.0}
    assert agg["subchecks"]["heading"]["number"]["rate"] == 1.0
    assert "parent" in agg["subchecks"]["heading"]  # True -> counted
    write_report(tmp_path / "a", [right], [t])
    write_report(tmp_path / "b", [wrong], [t])
    md = (tmp_path / "b" / "summary.md").read_text()
    assert "## Sub-check rates" in md and "| heading | level | 1 | 0 | 0.0% |" in md
    out = compare(tmp_path / "a", tmp_path / "b")
    assert "Flipped pass -> fail (0)" in out  # the pass/fail view sees nothing ...
    assert "| heading.level | 100.0% | 0.0% | -100.0 |" in out  # ... the sub-checks do
    assert "## Sub-check flips (1)" in out and f"{t.id} (heading, p1): level True -> False" in out


def test_subcheck_rates_skip_none_and_numbers():
    t = T("equation", number="1", latex="x")
    r = TestResult(t.id, t.type, True, {"latex_sim": 0.5, "other": None}, "")
    assert aggregate([r], [t])["all"]["subchecks"] == {}


# ---------------------------------------------------------------- PKG-20261116-33

import os  # noqa: E402

import pytest  # noqa: E402

from paperparse.bench.cli import main as cli_main  # noqa: E402
from paperparse.bench.report import gap, latest_gap, milestone_check  # noqa: E402


def _res(d, split: str, overall: float, types: dict[str, tuple[float, int]], run_id=None):
    """A hand-made results.json: rates in %, (rate, n) per type."""
    def b(rate, n):
        p = round(rate / 100 * n)
        return {"n": n, "passed": p, "failed": n - p, "na": 0, "rate": rate / 100}
    n_all = sum(n for _, n in types.values()) or 100
    agg = {"overall": b(overall, n_all), "by_type": {t: b(r, n) for t, (r, n) in types.items()},
           "by_tag": {}, "subchecks": {}}
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps({
        "run_meta": {"run_id": run_id or d.name, "split": split},
        "aggregates": {"all": agg}}))
    return d


def test_gap_table_and_file(tmp_path):
    dev = _res(tmp_path / "m1-dev", "dev", 80.0, {"text_present": (90.0, 200), "order": (70.0, 100)})
    tst = _res(tmp_path / "m1-test", "test", 75.0, {"text_present": (88.0, 150), "order": (60.0, 90)})
    gen = _res(tmp_path / "m1-gen", "gen", 70.0, {"text_present": (85.0, 100)})
    text = gap(dev, tst, gen)
    assert (dev / "gap.md").read_text() == text
    assert "| overall | 80.0 | 75.0 | 70.0 | +5.0 | +10.0 |" in text
    assert "| order | 70.0 | 60.0 | — | +10.0 | — |" in text
    assert "| text_present | 90.0 | 88.0 | 85.0 | +2.0 | +5.0 |" in text
    assert "m1-dev" in text and "m1-gen" in text
    # without gen
    assert "| overall | 80.0 | 75.0 | — | +5.0 | — |" in gap(dev, tst)
    with pytest.raises(ValueError, match="expected a 'test' run"):
        gap(dev, gen)


def test_cli_gap_and_dev_report_includes_latest_gap(tmp_path, capsys):
    reports = tmp_path / "reports"
    dev = _res(reports / "m1-dev", "dev", 80.0, {"order": (70.0, 100)})
    _res(reports / "m1-test", "test", 77.0, {"order": (65.0, 100)})
    assert cli_main(["gap", "m1-dev", "m1-test", "--reports-root", str(reports)]) == 0
    assert "| overall | 80.0 | 77.0 |" in capsys.readouterr().out
    assert latest_gap(reports) == (dev / "gap.md").read_text()
    tests, results = _setup()
    run_dir = write_report(reports / "dev-new", results, tests,
                           run_meta={"split": "dev", "run_id": "dev-new"})
    md = (run_dir / "summary.md").read_text()
    assert "## Generalization gap" in md and "| overall | 80.0 | 77.0 |" in md
    # an older and a newer gap.md: the newest wins
    other = _res(reports / "m0-dev", "dev", 50.0, {})
    (other / "gap.md").write_text("OLD GAP")
    os.utime(other / "gap.md", (1, 1))
    assert latest_gap(reports) == (dev / "gap.md").read_text()


def test_dev_report_without_milestone(tmp_path):
    tests, results = _setup()
    run_dir = write_report(tmp_path / "r", results, tests, run_meta={"split": "dev"})
    assert "no milestone yet" in (run_dir / "summary.md").read_text()
    run_dir = write_report(tmp_path / "s", results, tests)  # no split: no gap section
    assert "Generalization gap" not in (run_dir / "summary.md").read_text()


def _milestones(tmp_path, new_test: float, new_gen: float, type_drop: float = 0.0):
    t = {"order": (70.0, 100), "url": (50.0, 10)}
    prev = [_res(tmp_path / "p-dev", "dev", 70.0, t), _res(tmp_path / "p-test", "test", 65.0, t),
            _res(tmp_path / "p-gen", "gen", 60.0, t)]
    new = [_res(tmp_path / "n-dev", "dev", 74.0, t),
           _res(tmp_path / "n-test", "test", new_test, {"order": (70.0 - type_drop, 100),
                                                        "url": (20.0, 10)}),
           _res(tmp_path / "n-gen", "gen", new_gen, t)]
    return [*prev, *new]


def test_milestone_check_no(tmp_path, capsys):
    runs = _milestones(tmp_path, new_test=66.5, new_gen=61.2)  # +1.5 / +1.2 >= 4/4
    overfit, reasons, text = milestone_check(*runs)
    assert not overfit and reasons == [] and "overfit: no" in text
    assert cli_main(["milestone-check", *map(str, runs)]) == 0
    assert "overfit: no" in capsys.readouterr().out


def test_milestone_check_yes(tmp_path, capsys):
    runs = _milestones(tmp_path, new_test=65.5, new_gen=61.5)  # test +0.5 < 1.0
    overfit, reasons, text = milestone_check(*runs)
    assert overfit and "overfit: yes" in text
    assert any("test by only +0.5" in r for r in reasons)
    assert not any("gen" in r for r in reasons)
    assert cli_main(["milestone-check", *map(str, runs)]) == 0
    out = capsys.readouterr().out
    assert "overfit: yes" in out and "+4.0" in out


def test_milestone_check_regressions(tmp_path):
    # gen regressed by 0.6 overall; test type "order" (n=100) dropped by 2.5, while the
    # small type "url" (n=10) dropping 30 points does not count
    runs = _milestones(tmp_path, new_test=66.0, new_gen=59.4, type_drop=2.5)
    overfit, reasons, _ = milestone_check(*runs)
    assert overfit
    assert any("gen regressed by -0.6" in r for r in reasons)
    assert any("test type order regressed by -2.5" in r for r in reasons)
    assert not any("url" in r for r in reasons)


def test_compare_blind_runs_uses_aggregates(tmp_path):
    a = _res(tmp_path / "a", "test", 60.0, {"order": (60.0, 100)})
    b = _res(tmp_path / "b", "test", 65.0, {"order": (65.0, 100)})
    out = compare(a, b)
    assert "aggregates only" in out and "| order | 60.0% | 65.0% | +5.0 |" in out
    assert "Flipped" not in out
