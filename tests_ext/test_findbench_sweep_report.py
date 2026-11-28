"""PKG-20261127-186: the sweep report (held-out numbers only in the summary), the tunables table and
``emit-config``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperparse_ext.findbench import sweep as S
from paperparse_ext.findbench import sweep_report as R

CFG = {"sha256": "f" * 64, "sweeps": [
    {"id": "S-A", "title": "agg", "params": {"agg": ["max", "sum3"]}, "default": {"agg": "max"}, "joint": False,
     "sets": {"primary": ["qs-c"]}, "primary_metric": "paper_recall@20", "min_gain": 2},
    {"id": "S-P", "title": "pool", "params": {"pool": [25, 50, 100, 200, 400]}, "default": {"pool": 100},
     "joint": False, "sets": {"primary": ["qs-g"]}, "primary_metric": "recall@100", "min_gain": 2,
     "resweep_on_full": True},
    {"id": "S-B2", "title": "k1 b", "params": {"bm25_k1": [0.9, 1.2]}, "default": {"bm25_k1": 1.2}, "joint": False,
     "sets": {"primary": ["qs-g"]}, "primary_metric": "primary_ndcg@10", "min_gain": 2}]}

TUNE_ROWS = [{"arm": "S-A:agg=max", "default": True, "mean": 0.41, "ci": [0.38, 0.44], "n_units": 30,
              "status": "ok", "vs_default": None, "secondary": {}},
             {"arm": "S-A:agg=sum3", "default": False, "mean": 0.47, "ci": [0.44, 0.50], "n_units": 30,
              "status": "ok", "vs_default": {"diff": 0.06, "interval": [0.03, 0.09]}, "secondary": {"p95": 12.0}}]
STATE = {"split_sha256": "s" * 64, "sweeps": {
    "S-A": {"status": "adopted", "why": "gain", "adopted_values": {"agg": "sum3"}, "judged": True,
            "selection": {"status": "selected", "winner": "S-A:agg=sum3", "metric": "paper_recall@20", "gain": 0.06,
                          "interval": [0.03, 0.09], "tiebreak_step": 1, "why": "gain", "table": TUNE_ROWS},
            "adoption": {"status": "adopted", "confirmation": "confirmed",
                         "held_out": {"metric": "paper_recall@20", "diff": 0.0517, "interval": [0.02, 0.08],
                                      "n": 40, "n_units": 33, "status": "confirmed"}}},
    "S-P": {"status": "adopted", "adopted_values": {"pool": 200},
            "selection": {"status": "selected", "winner": "S-P:pool=200", "table": TUNE_ROWS[:1]},
            "adoption": {"status": "adopted", "confirmation": "not confirmed (too few held-out units)"}},
    "S-B2": {"status": "not confirmed", "selection": {"status": "selected", "table": TUNE_ROWS},
             "adoption": {"status": "not confirmed", "confirmation": "rejected",
                          "held_out": {"metric": "primary_ndcg@10", "diff": -0.01, "interval": [-0.03, 0.01],
                                       "n_units": 30}}}},
    "adopted": {"values": {"agg": "sum3", "pool": 200}, "params": {"agg": "sum3", "pool": 200}}}


def test_summary_holds_held_out_numbers_only():
    rep = R.build(CFG, STATE)
    md = R.render_md(rep, {"sha256": "x" * 64, "counts": {"qs-g": {"tuning": 10, "held_out": 12, "excluded": 1}},
                           "components": 21})
    lines = md.splitlines()
    assert lines[0] == f"sweep file sha256: {'f' * 64}" and lines[2].startswith("split xxxxxxxxxxxx:")
    assert "adopted 2 (confirmed 1)" in lines[2] and "not confirmed 1" in lines[2]
    summary = md.split("## Summary (held-out numbers only)", 1)[1].split("\n## ", 1)[0]
    assert "0.0517" in summary and "0.0600" not in summary and "0.47" not in summary
    # the tuning label appears only inside the selection tables and the selection lines
    inside = False
    for ln in lines:
        if ln.startswith("### Selection table"):
            inside = True
            continue
        if inside and ln.strip() and not ln.startswith("|"):
            inside = False
        if R.TUNING_LABEL in ln:
            assert inside or ln.startswith(("- selected", "- skipped candidates", "- branch", "- keep rule",
                                             "- must-not-lose sets")) or ln.startswith("### Selection"), ln
    assert R.TUNING_LABEL not in summary and R.TUNING_LABEL not in "\n".join(lines[:6])


def test_tunables_table_is_the_first_table_of_bench_md(tmp_path):
    t = R.tunables_md(CFG, STATE)
    assert "| S-A | agg | \"max\" | \"sum3\" | 0.0517 | [+0.0200, +0.0800] | confirmed |" in t
    assert "| S-B2 | bm25_k1 | 1.2 | – |" in t and "not confirmed" in t
    md = "# Bench\n\n| gate | verdict |\n|---|---|\n"
    out = R.put_tunables(md, t)
    assert out.index("## Tunables") < out.index("| gate |")
    assert R.put_tunables(out, t) == out  # replaced in place, never twice


def test_emit_config_fills_placeholders_and_adds_resweep_grids(tmp_path):
    from paperparse_ext.index.layout import new_config, read_config
    from paperparse_ext.index.stage_ann import resolve_grid
    tpl = new_config(parsed_roots=[tmp_path], sample=None)
    tpl["search_params"] = "{{sweeps:params}}"
    tpl["defaults"] = {"agg": "{{sweep:agg}}", "pool": "{{sweep:pool}}", "bm25_k1": "{{sweep:bm25_k1}}"}
    out = R.emit_config(CFG, STATE, tpl)
    assert out["defaults"] == {"agg": "sum3", "pool": 200, "bm25_k1": 1.2}  # not adopted: the default
    assert out["search_params"] == {"agg": "sum3", "pool": 200} and out["sweeps_sha256"] == "f" * 64
    assert out["resweep"] == {"S-P": {"pool": [100, 200, 400]}}
    d = tmp_path / "full"
    d.mkdir()
    (d / "index.json").write_text(json.dumps(out))
    assert read_config(d)["schema"] == tpl["schema"]  # an index.json the index tools read
    resolve_grid(read_config(d))
    with pytest.raises(ValueError, match="no sweep has the knob"):
        R.emit_config(CFG, STATE, {"x": "{{sweep:nope}}"})


def test_write_puts_reports_and_the_tunables_into_bench_md(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "bench.md").write_text("# bench\n\n| gate |\n")
    jp, mp = R.write(tmp_path, CFG, STATE)
    assert json.loads(jp.read_text())["counts"]["adopted"] == 2 and mp.read_text().startswith("sweep file sha256:")
    assert "## Tunables" in (tmp_path / "reports" / "bench.md").read_text()
