"""PKG-43: context-budget report over a synthetic cache directory (no LLM)."""
from __future__ import annotations

import json
from pathlib import Path

from paperparse.llm.ctx_report import build_report, format_report, main, recommend, scan


def _entry(d: Path, key: str, stage: str, max_tokens: int, usage: dict | None,
           model_tag: str = "m") -> None:
    p = d / key[:2] / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    resp = {"content": "{}"}
    if usage is not None:
        resp["usage"] = usage
    p.write_text(json.dumps({"key": key, "created": 0,
                             "request": {"stage": stage, "max_tokens": max_tokens,
                                         "model_tag": model_tag},
                             "response": resp}))


def _cache(tmp_path: Path) -> Path:
    d = tmp_path / "cache"
    # ctx 1000: slots 1000 / 500 / 250
    _entry(d, "aa01", "layout", 100, {"prompt_tokens": 100, "completion_tokens": 50})
    _entry(d, "aa02", "layout", 100, {"prompt_tokens": 180, "completion_tokens": 90})
    _entry(d, "ab03", "layout", 100, None)                       # no usage: skipped
    _entry(d, "bb04", "insights", 300, {"prompt_tokens": 400, "completion_tokens": 50})
    _entry(d, "bb05", "insights", 300, {"prompt_tokens": 150, "completion_tokens": 20})
    _entry(d, "cc06", "tables", 50, {"prompt_tokens": 120, "completion_tokens": 40},
           model_tag="other")
    (d / "zz").mkdir()
    (d / "zz" / "zz07.json").write_text("{corrupt")
    return d


def test_scan_and_maxima(tmp_path: Path) -> None:
    entries, bad = scan(_cache(tmp_path))
    assert bad == 1 and len(entries) == 6
    rep = build_report(entries, 1000)
    lay, ins = rep["stages"]["layout"], rep["stages"]["insights"]
    assert (lay["entries"], lay["no_usage"]) == (3, 1)
    assert (lay["max_prompt"], lay["max_strict"], lay["max_observed"]) == (180, 280, 270)
    assert (ins["max_prompt"], ins["p99_prompt"], ins["max_strict"]) == (400, 400, 700)
    assert ins["max_observed"] == 450
    a = rep["all"]
    assert a["entries"] == 6 and a["no_usage"] == 1 and a["max_strict"] == 700


def test_overflow_counts_and_recommendation(tmp_path: Path) -> None:
    entries, _ = scan(_cache(tmp_path))
    rep = build_report(entries, 1000)
    o = rep["all"]["overflow"]
    assert (o[1]["slot"], o[2]["slot"], o[4]["slot"]) == (1000, 500, 250)
    assert (o[1]["strict"], o[1]["observed"]) == (0, 0)
    assert (o[2]["strict"], o[2]["observed"]) == (1, 0)          # insights 700 > 500
    assert (o[4]["strict"], o[4]["observed"]) == (3, 2)  # strict 280, 700, 450; observed 270, 450
    assert abs(o[4]["strict_share"] - 3 / 5) < 1e-9
    best, over = recommend(rep)
    assert best == 1 and over == {2: ["insights"], 4: ["insights", "layout"]}
    text = format_report(rep)
    assert "Recommendation: --parallel 1" in text
    assert "At --parallel 2 strict overflows only in: insights." in text
    # a larger context makes N = 2 safe
    best, over = recommend(build_report(entries, 1400))
    assert best == 2 and over == {4: ["insights"]}  # slot 350: layout 280 fits


def test_model_tag_filter_and_cli(tmp_path: Path, capsys) -> None:
    d = _cache(tmp_path)
    assert {e.stage for e in scan(d, "other")[0]} == {"tables"}
    assert main([str(d), "--ctx-size", "1000"]) == 0
    out = capsys.readouterr().out
    assert "| (all) | 6 | 1 |" in out and "1 unreadable cache file(s) skipped" in out
    assert main([str(tmp_path / "missing")]) == 2


def test_scan_skips_failure_records(tmp_path: Path) -> None:
    # PKG-72: a failure record is neither an entry nor an unreadable file
    d = _cache(tmp_path)
    p = d / "dd" / "dd08.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"key": "dd08", "created": 0, "response": None,
                             "request": {"stage": "insights", "max_tokens": 300,
                                         "model_tag": "m"},
                             "failure": {"type": "LLMContextOverflow", "message": "x"}}))
    entries, bad = scan(d)
    assert bad == 1 and len(entries) == 6
