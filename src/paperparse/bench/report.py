"""Aggregation, run reports and run comparison (DESIGN §16.6).

* ``aggregate(results, tests)`` — pass rates by type / paper / tag / split, for all
  tests and for ``verified`` tests only. n/a results (``passed is None``) are
  counted separately and excluded from rates. ``subchecks`` gives, per test type and
  sub-check key, the share of ``True`` among the boolean sub-check values (None and
  numeric sub-checks such as ``latex_sim`` are not counted): a test can pass while a
  sub-check (heading level, reference fields, footnote marker, ...) fails.
* ``write_report(run_dir, results, tests, metrics=None, run_meta=None)`` —
  writes ``results.json`` and ``summary.md``.
* ``compare(run_dir_a, run_dir_b) -> str`` — per-type/per-tag deltas, flipped tests,
  sub-check rate deltas and tests whose sub-check flipped (rates only for blind runs).
* ``gap(run_dev, run_test, run_gen=None)`` — dev−test / dev−gen gap table (§28 item 4),
  written to ``gap.md`` in the dev run directory; a dev run's summary includes the most
  recent ``gap.md`` under the reports root.
* ``milestone_check(...)`` — the overfitting flag of §28 item 5.

Blind splits (``test``, ``gen``; addendum §27.1): ``write_report`` writes aggregates only
— overall, by test type, by tag (``gen``: ``style:*``, ``two_column``/``single_column``,
``cross_block``, ``body_only`` only), sub-check rates and document-metric means. No
per-test results, no per-paper rows, no failing-test listing.

The target bars (``TARGET_BARS``) are design targets for the full paperparse system
(§16.6). They are reported as ``met`` / ``not met`` for every run, but they are not an
acceptance oracle: a baseline meeting a bar says nothing about whether the benchmark or
a generator is correct (the only baseline criterion is the §27.4 sanity gate).

CLI: ``python -m paperparse.bench.report compare <run_dir_a> <run_dir_b>``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from paperparse.bench.blind import public_tag
from paperparse.bench.manifest import BLIND_SPLITS, OPEN_SPLITS
from paperparse.bench.metrics import METRIC_KEYS
from paperparse.bench.score import TestResult

__all__ = ["aggregate", "write_report", "compare", "format_rates", "format_subchecks",
           "target_bars", "load_results", "TARGET_BARS", "TARGET_BARS_NOTE", "main",
           "blind_aggregate", "metric_means", "gap", "milestone_check", "latest_gap",
           "GAP_FILE", "NO_MILESTONE"]

GAP_FILE = "gap.md"
NO_MILESTONE = "no milestone yet"

RESULTS_FILE = "results.json"
SUMMARY_FILE = "summary.md"
TOP_FAILURES = 30

# (name, test types, required tag or None, threshold) — rate bars over all tests.
# Targets for the full paperparse system, not acceptance criteria for any baseline.
TARGET_BARS_NOTE = ("Design targets for the full paperparse system (DESIGN §16.6). They are "
                    "not acceptance criteria: a baseline meeting or missing a bar is not a "
                    "verdict on the benchmark (the only baseline criterion is the §27.4 "
                    "sanity gate).")
TARGET_BARS: list[tuple[str, tuple[str, ...], str | None, float]] = [
    ("text_present >= 99%", ("text_present",), None, 0.99),
    ("order >= 98%", ("order",), None, 0.98),
    ("order[cross_column] >= 95%", ("order",), "cross_column", 0.95),
    ("text_absent/region_not_flow >= 98%", ("text_absent", "region_not_flow"), None, 0.98),
    ("headings >= 95%", ("heading",), None, 0.95),
    ("table_cell >= 90%", ("table_cell",), None, 0.90),
    ("footnotes >= 90%", ("footnote",), None, 0.90),
    ("ref_count exact on >= 90% of papers", ("ref_count",), None, 0.90),
    ("citation >= 90%", ("citation",), None, 0.90),
    ("figure >= 95%", ("figure",), None, 0.95),  # label + page + caption; no box (§27.2)
]


# ---------------------------------------------------------------- aggregation

def _meta(t: Any) -> dict[str, Any]:
    """(type, paper_id, pdf_id, tags, verified) of a BenchTest or a result record dict."""
    if isinstance(t, Mapping):
        return {"type": t["type"], "paper_id": t.get("paper_id", "?"),
                "pdf_id": t.get("pdf_id", "?"), "tags": list(t.get("tags", [])),
                "verified": bool(t.get("verified", False))}
    return {"type": t.type, "paper_id": t.paper_id, "pdf_id": t.pdf_id,
            "tags": list(t.tags), "verified": t.verified}


def _passed(r: Any) -> bool | None:
    return r["passed"] if isinstance(r, Mapping) else r.passed


def _rid(r: Any) -> str:
    return r["id"] if isinstance(r, Mapping) else r.id


def _subs(r: Any) -> Mapping[str, Any]:
    sub = r.get("subchecks") if isinstance(r, Mapping) else getattr(r, "subchecks", None)
    return sub if isinstance(sub, Mapping) else {}


def _bucket() -> dict[str, Any]:
    return {"n": 0, "passed": 0, "failed": 0, "na": 0, "rate": None}


def _add(b: dict[str, Any], passed: bool | None) -> None:
    b["n"] += 1
    if passed is None:
        b["na"] += 1
    elif passed:
        b["passed"] += 1
    else:
        b["failed"] += 1


def _finish(groups: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    for b in groups.values():
        scored = b["passed"] + b["failed"]
        b["rate"] = b["passed"] / scored if scored else None
    return dict(sorted(groups.items()))


def _agg(pairs: list[tuple[Any, dict[str, Any]]]) -> dict[str, Any]:
    overall = _bucket()
    by: dict[str, dict[str, dict[str, Any]]] = {
        "by_type": {}, "by_paper": {}, "by_tag": {}, "by_split": {}}
    subs: dict[str, dict[str, dict[str, Any]]] = {}
    for r, m in pairs:
        for k, val in _subs(r).items():
            if isinstance(val, bool):
                b = subs.setdefault(m["type"], {}).setdefault(k, {"n": 0, "true": 0,
                                                                  "rate": None})
                b["n"] += 1
                b["true"] += int(val)
        p = _passed(r)
        _add(overall, p)
        _add(by["by_type"].setdefault(m["type"], _bucket()), p)
        _add(by["by_paper"].setdefault(m["paper_id"], _bucket()), p)
        for tag in m["tags"]:
            _add(by["by_tag"].setdefault(tag, _bucket()), p)
            if tag.startswith("split:"):
                _add(by["by_split"].setdefault(tag[6:], _bucket()), p)
    _finish({"_": overall})
    for per_key in subs.values():
        for b in per_key.values():
            b["rate"] = b["true"] / b["n"] if b["n"] else None
    subchecks = {t: dict(sorted(v.items())) for t, v in sorted(subs.items())}
    return {"overall": overall, **{k: _finish(v) for k, v in by.items()},
            "subchecks": subchecks}


def aggregate(results: Sequence[TestResult | Mapping[str, Any]],
              tests: Iterable[Any]) -> dict[str, Any]:
    """Pass rates for ``all`` tests and ``verified`` tests only.

    `tests` are BenchTests (or dicts with type/paper_id/tags/verified) matched to
    results by id. Results whose test is unknown are skipped.
    """
    meta = {(t["id"] if isinstance(t, Mapping) else t.id): _meta(t) for t in tests}
    pairs = [(r, meta[_rid(r)]) for r in results if _rid(r) in meta]
    return {"all": _agg(pairs), "verified": _agg([(r, m) for r, m in pairs if m["verified"]])}


# ---------------------------------------------------------------- formatting

def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def _num(x: Any) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def format_rates(groups: Mapping[str, Mapping[str, Any]], key: str) -> str:
    lines = [f"| {key} | n | passed | failed | n/a | rate |", "|---|---:|---:|---:|---:|---:|"]
    for name, b in groups.items():
        lines.append(f"| {name} | {b['n']} | {b['passed']} | {b['failed']} | {b['na']} | "
                     f"{_pct(b['rate'])} |")
    return "\n".join(lines)


def format_subchecks(subchecks: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    lines = ["| type | sub-check | n | true | rate |", "|---|---|---:|---:|---:|"]
    for t, per_key in subchecks.items():
        for k, b in per_key.items():
            lines.append(f"| {t} | {k} | {b['n']} | {b['true']} | {_pct(b['rate'])} |")
    return "\n".join(lines)


def _rate_for(records: list[dict[str, Any]], types: tuple[str, ...],
              tag: str | None) -> tuple[float | None, int]:
    p = f = 0
    for r in records:
        if r["type"] not in types or (tag is not None and tag not in r.get("tags", [])):
            continue
        if r["passed"] is True:
            p += 1
        elif r["passed"] is False:
            f += 1
    return (p / (p + f) if p + f else None), p + f


def _mean_metric(metrics: Mapping[str, Mapping[str, Any]], key: str) -> float | None:
    vals = [m.get(key) for m in metrics.values()]
    nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(nums) / len(nums) if nums else None


def target_bars(records: list[dict[str, Any]],
                metrics: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate the §16.6 v1 target bars (targets for the full system, not an acceptance
    oracle; see ``TARGET_BARS_NOTE``). A bar without data is ``not met``."""
    out: list[dict[str, Any]] = []
    for name, types, tag, thr in TARGET_BARS:
        rate, n = _rate_for(records, types, tag)
        out.append({"bar": name, "value": rate, "n": n,
                    "status": "met" if rate is not None and rate >= thr else "not met"})
    ver = [m.get("verify_errors") for m in metrics.values() if m.get("verify_errors") is not None]
    total = sum(ver) if ver else None
    out.append({"bar": "zero verification errors", "value": total, "n": len(ver),
                "status": "met" if total == 0 else "not met"})
    return out


def _metric_keys() -> list[str]:
    return list(METRIC_KEYS) + ["diag_errors", "verify_errors", "unverified_block_share",
                                "insight_grounding_rate", "table_cells_grounded_rate",
                                "llm_calls", "llm_attempts", "llm_failed_attempts", "prompt_tokens",
                                "completion_tokens",
                                "llm_secs", "wall_secs"]


def metric_means(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Mean of every document metric over the pairs (None when no pair has a number)."""
    keys = list(dict.fromkeys(_metric_keys() + [k for m in metrics.values() for k in m]))
    return {k: _mean_metric(metrics, k) for k in keys}


def concurrency_of(run_meta: Mapping[str, Any]) -> tuple[int, int]:
    """(llm.max_concurrency, paper concurrency) of a run; 1 when not recorded."""
    return (int(run_meta.get("llm_max_concurrency") or 1),
            int(run_meta.get("paper_concurrency") or 1))


def cache_prompt_of(run_meta: Mapping[str, Any]) -> bool:
    """llm.cache_prompt of a run; True (the default) when not recorded."""
    v = run_meta.get("llm_cache_prompt")
    return True if v is None else bool(v)


def _concurrency_lines(run_meta: Mapping[str, Any]) -> list[str]:
    if "llm_max_concurrency" not in run_meta and "paper_concurrency" not in run_meta:
        return []
    llm, papers = concurrency_of(run_meta)
    L = [f"- Concurrency: llm={llm}, papers={papers}"]
    if "llm_cache_prompt" in run_meta:
        L[0] += f", cache_prompt={'on' if cache_prompt_of(run_meta) else 'off'}"
    k = int(run_meta.get("context_overflows") or 0)
    if k > 0:
        L.append(f"- Context overflows: {k}")
    return L


def _concurrency_note(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    ca, cb = concurrency_of(a.get("run_meta", {})), concurrency_of(b.get("run_meta", {}))
    pa, pb = cache_prompt_of(a.get("run_meta", {})), cache_prompt_of(b.get("run_meta", {}))
    out: list[str] = []
    if ca != cb:
        out.append(f"- concurrency differs (A llm={ca[0]}, papers={ca[1]}; B llm={cb[0]}, "
                   f"papers={cb[1]}): timing columns are not comparable")
    if pa != pb:
        out.append(f"- cache_prompt differs (A {'on' if pa else 'off'}, B "
                   f"{'on' if pb else 'off'}): answers and timing are not comparable")
    return out


def _summary_md(records: list[dict[str, Any]], agg: dict[str, Any],
                metrics: Mapping[str, Mapping[str, Any]], run_meta: Mapping[str, Any],
                gap_md: str | None = None) -> str:
    a = agg["all"]
    o = a["overall"]
    L: list[str] = ["# Benchmark report", ""]
    if run_meta.get("system"):
        L.append(f"- System: `{run_meta['system']}`")
    if run_meta.get("run_id"):
        L.append(f"- Run: `{run_meta['run_id']}`")
    L.append(f"- Tests: {o['n']} (passed {o['passed']}, failed {o['failed']}, n/a {o['na']}); "
             f"pass rate {_pct(o['rate'])}")
    L += _concurrency_lines(run_meta)
    v = agg["verified"]["overall"]
    L.append(f"- Verified tests: {v['n']}; pass rate {_pct(v['rate'])}")
    L += ["", "## Pass rate by type", "", format_rates(a["by_type"], "type"), "",
          "## Pass rate by type (verified only)", "",
          format_rates(agg["verified"]["by_type"], "type"), "",
          "## Pass rate by tag", "", format_rates(a["by_tag"], "tag"), "",
          "## Pass rate by split", "", format_rates(a["by_split"], "split"), "",
          "## Pass rate by paper", "", format_rates(a["by_paper"], "paper"), "",
          "## Sub-check rates", "",
          "Share of `True` among boolean sub-check values, per test type; a test can "
          "pass while a sub-check fails.", "",
          format_subchecks(a.get("subchecks", {})), ""]

    bad = {k: v for k, v in (run_meta.get("pairs") or {}).items()
           if isinstance(v, Mapping) and v.get("status", "ok") != "ok"}
    if bad:
        L += ["## Pairs not scored normally", "", "| pair | status | error |",
              "|---|---|---|"]
        for k, v in sorted(bad.items()):
            err = str(v.get("error") or "").replace("|", "\\|").replace("\n", " ")
            L.append(f"| {k} | {v.get('status')} | {err} |")
        L.append("")

    L += ["## Target bars (v1, targets for the full system)", "", TARGET_BARS_NOTE, "",
          "| bar | value | n | status |", "|---|---:|---:|---|"]
    for b in target_bars(records, metrics):
        val = b["value"]
        sval = _pct(val) if isinstance(val, float) else _num(val)
        L.append(f"| {b['bar']} | {sval} | {b['n']} | {b['status']} |")
    L.append("")

    if metrics:
        keys = _metric_keys()
        names = list(metrics)
        L += ["## Document metrics", "", "| metric | mean | " + " | ".join(names) + " |",
              "|---|---:|" + "---:|" * len(names)]
        for k in keys:
            L.append(f"| {k} | {_num(_mean_metric(metrics, k))} | "
                     + " | ".join(_num(metrics[n].get(k)) for n in names) + " |")
        L.append("")

    if gap_md is not None:  # dev runs only
        L += ["## Generalization gap (latest milestone, §28 item 4)", "", gap_md.strip(), ""]

    fails = [r for r in records if r["passed"] is False]
    fails.sort(key=lambda r: (r["type"], r.get("paper_id", ""), r["id"]))
    L += [f"## Failing tests (top {TOP_FAILURES} of {len(fails)})", ""]
    if fails:
        L += ["| id | type | paper/pdf | detail |", "|---|---|---|---|"]
        for r in fails[:TOP_FAILURES]:
            det = str(r.get("detail", "")).replace("|", "\\|").replace("\n", " ")
            L.append(f"| {r['id']} | {r['type']} | {r.get('paper_id', '?')}/"
                     f"{r.get('pdf_id', '?')} | {det} |")
    else:
        L.append("none")
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- write / load

def _records(results: Sequence[TestResult | Mapping[str, Any]],
             tests: Iterable[Any]) -> list[dict[str, Any]]:
    meta = {(t["id"] if isinstance(t, Mapping) else t.id): _meta(t) for t in tests}
    out = []
    for r in results:
        d = dict(r) if isinstance(r, Mapping) else r.to_dict()
        m = meta.get(d["id"])
        if m is not None:
            d.update(paper_id=m["paper_id"], pdf_id=m["pdf_id"], tags=m["tags"],
                     verified=m["verified"])
            d.setdefault("type", m["type"])
        out.append(d)
    return out


def blind_aggregate(records: list[dict[str, Any]], split: str) -> dict[str, Any]:
    """Aggregates a blind run may keep: overall, by type, by (public) tag, sub-checks."""
    a = aggregate(records, records)["all"]
    return {"overall": a["overall"], "by_type": a["by_type"],
            "by_tag": {t: b for t, b in a["by_tag"].items() if public_tag(split, t)},
            "subchecks": a["subchecks"]}


def _blind_summary_md(agg: dict[str, Any], means: Mapping[str, Any],
                      run_meta: Mapping[str, Any]) -> str:
    o = agg["overall"]
    L: list[str] = [f"# Benchmark report (blind split `{run_meta.get('split')}`)", "",
                    "Aggregates only (addendum §27.1): no documents, no per-test results, "
                    "no per-paper breakdown.", ""]
    if run_meta.get("system"):
        L.append(f"- System: `{run_meta['system']}`")
    if run_meta.get("run_id"):
        L.append(f"- Run: `{run_meta['run_id']}`")
    L.append(f"- Pairs: {run_meta.get('n_pairs', '?')}; statuses: "
             + (", ".join(f"{k} {v}" for k, v in (run_meta.get("pair_status_counts")
                                                   or {}).items()) or "—"))
    L.append(f"- Tests: {o['n']} (passed {o['passed']}, failed {o['failed']}, n/a {o['na']}); "
             f"pass rate {_pct(o['rate'])}")
    L += _concurrency_lines(run_meta)
    L += ["", "## Pass rate by type", "", format_rates(agg["by_type"], "type"), "",
          "## Pass rate by tag", "", format_rates(agg["by_tag"], "tag"), "",
          "## Sub-check rates", "", format_subchecks(agg.get("subchecks", {})), "",
          "## Document metric means", "", "| metric | mean |", "|---|---:|"]
    L += [f"| {k} | {_num(v)} |" for k, v in means.items()]
    L.append("")
    errs = run_meta.get("error_counts") or []
    L += ["## Errors (stage, exception class)", ""]
    if errs:
        L += ["| stage | exception | pairs |", "|---|---|---:|"]
        L += [f"| {e['stage']} | {e['exception']} | {e['count']} |" for e in errs]
    else:
        L.append("none")
    L.append("")
    return "\n".join(L)


def latest_gap(reports_root: Path, exclude: Path | None = None) -> str | None:
    """Text of the most recent ``gap.md`` (by modification time) under `reports_root`."""
    root = Path(reports_root)
    if not root.is_dir():
        return None
    cands = [p for p in root.glob(f"*/{GAP_FILE}")
             if exclude is None or p.parent.resolve() != Path(exclude).resolve()]
    if not cands:
        return None
    best = max(cands, key=lambda p: (p.stat().st_mtime, str(p)))
    return best.read_text(encoding="utf-8")


def write_report(run_dir: str | Path, results: Sequence[TestResult | Mapping[str, Any]],
                 tests: Iterable[Any], metrics: Mapping[str, Mapping[str, Any]] | None = None,
                 run_meta: Mapping[str, Any] | None = None) -> Path:
    """Write ``results.json`` and ``summary.md`` into `run_dir`; return run_dir.

    `metrics` maps a pair key (e.g. ``"<paper_id>/<pdf_id>"``) to the dict of
    `document_metrics`. `run_meta` is stored verbatim. When ``run_meta["split"]`` is a
    blind split only aggregates are written (see the module docstring); the caller is
    responsible for keeping paper ids out of `run_meta`.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tests = list(tests)
    records = _records(results, tests)
    metrics = dict(metrics or {})
    split = (run_meta or {}).get("split")
    if split in BLIND_SPLITS:
        agg = blind_aggregate(records, str(split))
        means = metric_means(metrics)
        data = {"run_meta": dict(run_meta or {}), "blind": True,
                "aggregates": {"all": agg}, "metric_means": means}
        (run_dir / RESULTS_FILE).write_text(json.dumps(data, indent=1, ensure_ascii=False),
                                            encoding="utf-8")
        (run_dir / SUMMARY_FILE).write_text(_blind_summary_md(agg, means, run_meta or {}),
                                            encoding="utf-8")
        return run_dir
    agg = aggregate(records, records)
    data = {
        "run_meta": dict(run_meta or {}),
        "aggregates": agg,
        "metrics": metrics,
        "target_bars": target_bars(records, metrics),
        "target_bars_note": TARGET_BARS_NOTE,
        "results": records,
    }
    (run_dir / RESULTS_FILE).write_text(json.dumps(data, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    gap_md = ((latest_gap(run_dir.parent, exclude=run_dir) or NO_MILESTONE)
              if split in OPEN_SPLITS else None)
    (run_dir / SUMMARY_FILE).write_text(
        _summary_md(records, agg, metrics, run_meta or {}, gap_md=gap_md), encoding="utf-8")
    return run_dir


def load_results(run_dir: str | Path) -> dict[str, Any]:
    p = Path(run_dir)
    if p.is_dir():
        p = p / RESULTS_FILE
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- compare

def _delta_table(ga: Mapping[str, Any], gb: Mapping[str, Any], key: str) -> list[str]:
    L = [f"| {key} | A | B | delta | n A | n B |", "|---|---:|---:|---:|---:|---:|"]
    for name in sorted(set(ga) | set(gb)):
        ra = ga.get(name, {}).get("rate")
        rb = gb.get(name, {}).get("rate")
        d = "—" if ra is None or rb is None else f"{100 * (rb - ra):+.1f}"
        L.append(f"| {name} | {_pct(ra)} | {_pct(rb)} | {d} | {ga.get(name, {}).get('n', 0)} | "
                 f"{gb.get(name, {}).get('n', 0)} |")
    return L


def _compare_aggregates(run_dir_a: str | Path, run_dir_b: str | Path,
                        a: Mapping[str, Any], b: Mapping[str, Any]) -> str:
    """Rate deltas only (a blind run has no per-test results to flip)."""
    aa, ab = a["aggregates"]["all"], b["aggregates"]["all"]
    L = [f"# Compare A = `{run_dir_a}` vs B = `{run_dir_b}` (aggregates only: blind run)", "",
         f"- overall: {_pct(aa['overall']['rate'])} -> {_pct(ab['overall']['rate'])}",
         *_concurrency_note(a, b),
         "", "## By type", "", *_delta_table(aa["by_type"], ab["by_type"], "type"),
         "", "## By tag", "", *_delta_table(aa["by_tag"], ab["by_tag"], "tag"), "",
         "## Sub-check rates", "", "| type.sub-check | A | B | delta | n A | n B |",
         "|---|---:|---:|---:|---:|---:|"]
    sa, sb = aa.get("subchecks", {}), ab.get("subchecks", {})
    for t in sorted(set(sa) | set(sb)):
        for k in sorted(set(sa.get(t, {})) | set(sb.get(t, {}))):
            ba, bb = sa.get(t, {}).get(k, {}), sb.get(t, {}).get(k, {})
            x, y = ba.get("rate"), bb.get("rate")
            d = "—" if x is None or y is None else f"{100 * (y - x):+.1f}"
            L.append(f"| {t}.{k} | {_pct(x)} | {_pct(y)} | {d} | {ba.get('n', 0)} | "
                     f"{bb.get('n', 0)} |")
    L.append("")
    return "\n".join(L)


def compare(run_dir_a: str | Path, run_dir_b: str | Path) -> str:
    """Markdown: per-type and per-tag rate deltas (B − A) and flipped test ids."""
    a, b = load_results(run_dir_a), load_results(run_dir_b)
    if "results" not in a or "results" not in b:
        return _compare_aggregates(run_dir_a, run_dir_b, a, b)
    ra = {r["id"]: r for r in a["results"]}
    rb = {r["id"]: r for r in b["results"]}
    aa = aggregate(a["results"], a["results"])["all"]
    ab = aggregate(b["results"], b["results"])["all"]
    common = sorted(set(ra) & set(rb))
    p2f = [i for i in common if ra[i]["passed"] is True and rb[i]["passed"] is False]
    f2p = [i for i in common if ra[i]["passed"] is False and rb[i]["passed"] is True]
    L = [f"# Compare A = `{run_dir_a}` vs B = `{run_dir_b}`", "",
         f"- overall: {_pct(aa['overall']['rate'])} -> {_pct(ab['overall']['rate'])}",
         f"- tests only in A: {len(set(ra) - set(rb))}; only in B: {len(set(rb) - set(ra))}",
         *_concurrency_note(a, b),
         "", "## By type", "", *_delta_table(aa["by_type"], ab["by_type"], "type"),
         "", "## By tag", "", *_delta_table(aa["by_tag"], ab["by_tag"], "tag"), "",
         f"## Flipped pass -> fail ({len(p2f)})", ""]
    L += [f"- {i} ({rb[i]['type']}, {rb[i].get('paper_id', '?')}): {rb[i].get('detail', '')}"
          for i in p2f] or ["none"]
    L += ["", f"## Flipped fail -> pass ({len(f2p)})", ""]
    L += [f"- {i} ({rb[i]['type']}, {rb[i].get('paper_id', '?')})" for i in f2p] or ["none"]
    L += ["", "## Sub-check rates", "", "| type.sub-check | A | B | delta | n A | n B |",
          "|---|---:|---:|---:|---:|---:|"]
    sa, sb = aa.get("subchecks", {}), ab.get("subchecks", {})
    for t in sorted(set(sa) | set(sb)):
        for k in sorted(set(sa.get(t, {})) | set(sb.get(t, {}))):
            ba, bb = sa.get(t, {}).get(k, {}), sb.get(t, {}).get(k, {})
            x, y = ba.get("rate"), bb.get("rate")
            d = "—" if x is None or y is None else f"{100 * (y - x):+.1f}"
            L.append(f"| {t}.{k} | {_pct(x)} | {_pct(y)} | {d} | {ba.get('n', 0)} | "
                     f"{bb.get('n', 0)} |")
    flips: list[str] = []
    for i in common:
        xa, xb = _subs(ra[i]), _subs(rb[i])
        for k in sorted(set(xa) & set(xb)):
            if isinstance(xa[k], bool) and isinstance(xb[k], bool) and xa[k] != xb[k]:
                flips.append(f"- {i} ({rb[i]['type']}, {rb[i].get('paper_id', '?')}): "
                             f"{k} {xa[k]} -> {xb[k]}")
    L += ["", f"## Sub-check flips ({len(flips)})", ""]
    L += flips or ["none"]
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- gap / milestone

MIN_TYPE_N = 50  # §28 item 5: per-type regressions count for types with >= 50 tests


def _run_rates(run_dir: str | Path, expect_split: str) -> dict[str, Any]:
    """Overall and per-type pass rates (in points) of a run of `expect_split`."""
    data = load_results(run_dir)
    split = data.get("run_meta", {}).get("split")
    if split != expect_split:
        raise ValueError(f"{run_dir}: expected a {expect_split!r} run, got split {split!r}")
    agg = data["aggregates"]["all"]
    pts = lambda b: None if b.get("rate") is None else 100.0 * b["rate"]  # noqa: E731
    return {"run_id": data["run_meta"].get("run_id", str(run_dir)),
            "overall": pts(agg["overall"]), "n": agg["overall"]["n"],
            "by_type": {t: (pts(b), b["passed"] + b["failed"])
                        for t, b in agg["by_type"].items()}}


def _p(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}"


def _d(x: float | None, y: float | None) -> str:
    return "—" if x is None or y is None else f"{x - y:+.1f}"


def gap(run_dev: str | Path, run_test: str | Path, run_gen: str | Path | None = None) -> str:
    """Markdown table of overall and per-type pass rates (points) of a milestone's dev,
    test and (optional) gen runs with the dev−test and dev−gen differences; written to
    ``gap.md`` in `run_dev`."""
    dev, tst = _run_rates(run_dev, "dev"), _run_rates(run_test, "test")
    gen = _run_rates(run_gen, "gen") if run_gen is not None else None
    L = ["# Generalization gap", "",
         f"Milestone runs: dev `{dev['run_id']}`, test `{tst['run_id']}`"
         + (f", gen `{gen['run_id']}`" if gen else ", gen —") + ". Pass rates in %, "
         "differences in points.", "",
         "| scope | dev | test | gen | dev−test | dev−gen |",
         "|---|---:|---:|---:|---:|---:|"]
    g_over = gen["overall"] if gen else None
    L.append(f"| overall | {_p(dev['overall'])} | {_p(tst['overall'])} | {_p(g_over)} | "
             f"{_d(dev['overall'], tst['overall'])} | {_d(dev['overall'], g_over)} |")
    types = sorted(set(dev["by_type"]) | set(tst["by_type"]) | set(gen["by_type"] if gen else ()))
    for t in types:
        dv = dev["by_type"].get(t, (None, 0))[0]
        tv = tst["by_type"].get(t, (None, 0))[0]
        gv = gen["by_type"].get(t, (None, 0))[0] if gen else None
        L.append(f"| {t} | {_p(dv)} | {_p(tv)} | {_p(gv)} | {_d(dv, tv)} | {_d(dv, gv)} |")
    L.append("")
    text = "\n".join(L)
    out = Path(run_dev)
    if not out.is_dir():
        out = out.parent
    (out / GAP_FILE).write_text(text, encoding="utf-8")
    return text


def milestone_check(prev_dev: str | Path, prev_test: str | Path, prev_gen: str | Path,
                    new_dev: str | Path, new_test: str | Path,
                    new_gen: str | Path) -> tuple[bool, list[str], str]:
    """§28 item 5. The batch between two milestones is ``overfit`` when dev improved by
    >= 2 points overall while test or gen improved by less than a quarter of that, or
    when test or gen regressed by more than 0.5 point overall, or by more than 2 points
    in a test type with >= 50 scored tests in both milestones.

    Returns (overfit, reasons, report text)."""
    pd_, nd = _run_rates(prev_dev, "dev"), _run_rates(new_dev, "dev")
    others = {"test": (_run_rates(prev_test, "test"), _run_rates(new_test, "test")),
              "gen": (_run_rates(prev_gen, "gen"), _run_rates(new_gen, "gen"))}
    reasons: list[str] = []
    d_dev = (None if pd_["overall"] is None or nd["overall"] is None
             else nd["overall"] - pd_["overall"])
    L = ["# Milestone check (§28 item 5)", "",
         f"- dev: {_p(pd_['overall'])} -> {_p(nd['overall'])} "
         f"({'—' if d_dev is None else f'{d_dev:+.1f}'} points)"]
    for name, (prev, new) in others.items():
        d = (None if prev["overall"] is None or new["overall"] is None
             else new["overall"] - prev["overall"])
        L.append(f"- {name}: {_p(prev['overall'])} -> {_p(new['overall'])} "
                 f"({'—' if d is None else f'{d:+.1f}'} points)")
        if d is None:
            continue
        if d_dev is not None and d_dev >= 2.0 and d < d_dev / 4:
            reasons.append(f"dev improved by {d_dev:+.1f} points but {name} by only "
                           f"{d:+.1f} (< a quarter, {d_dev / 4:.2f})")
        if d < -0.5:
            reasons.append(f"{name} regressed by {d:+.1f} points overall (> 0.5)")
        for t in sorted(set(prev["by_type"]) & set(new["by_type"])):
            (pv, pn), (nv, nn) = prev["by_type"][t], new["by_type"][t]
            if pv is None or nv is None or pn < MIN_TYPE_N or nn < MIN_TYPE_N:
                continue
            if nv - pv < -2.0:
                reasons.append(f"{name} type {t} regressed by {nv - pv:+.1f} points "
                               f"(> 2; n {pn} -> {nn})")
    overfit = bool(reasons)
    L += ["", f"overfit: {'yes' if overfit else 'no'}"]
    L += [f"- {r}" for r in reasons]
    L.append("")
    return overfit, reasons, "\n".join(L)


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse.bench.report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="compare two run directories")
    c.add_argument("run_dir_a", type=Path)
    c.add_argument("run_dir_b", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        print(compare(a.run_dir_a, a.run_dir_b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
