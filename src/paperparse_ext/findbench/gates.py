"""Every gate of the ladder as a function (design [D85] §4.1, §4.2, §5.3, §6, §9.4; [FD] §5.6; PKG-20261127-181).

A gate returns ``{gate, verdict, value, threshold, interval, evidence_variants, reviewed, n, n_units,
largest_share, why, choice?, details?}``; ``verdict`` is ``pass`` | ``fail`` | ``not decided`` |
``not confirmed``. A quality gate chooses a default; it never stops the release. ``reviewed`` is False until
``audit-apply`` accepted the judge (kappa ≥ 0.6).

Decision validity (addendum C-rules PKG-180 / PKG-181):

- **Sets.** Only sets that count (``counts: true``; the G150 buckets when complete) enter a gate. Record-level
  gates on QS-G, QS-Q, QS-S (nDCG@10); paper-level gates on QS-C (raw), QS-L, QS-U (Recall@20); G-KW2 and G-CC
  on their human-origin (``origin`` human / citation) queries; the results keep rules on QS-R.
- **Selection vs confirmation.** G150 (``core``, buckets G-a…G-d) and every held-out-only set (QS-U, added
  sets) never select — not even before ``bench/sets/split.json`` exists. With a split, selection uses the
  tuning queries only and a selected change is confirmed on the held-out queries (G150 included): same sign
  and at least half the tuning gain, else the verdict is ``not confirmed`` (the default stays).
- **Unit minimum.** A gate is decided only with ≥ ``MIN_UNITS`` split units among the compared queries;
  an interval over one unit never excludes 0. Every row shows n, n_units and the largest unit's share.
- **Judged coverage.** Metrics that use judgments (nDCG, Recall@20, fail@20) decide only when every pool
  compared (top 5; top 20 for G150) is fully judged or gold; an unjudged pair never counts as grade 0.
- **Arms.** A variant that failed or stopped part-way (``partial``) never decides a gate.
- **Lexical vs dense** (G2, G4): adopted only when the gain's sign on the human-origin queries agrees with the
  pooled one; a human-origin gain of exactly 0 counts as disagreement; no human-origin query: ``not decided``
  (G2) / the smaller arm stays, ``not confirmed`` (G4).

Every interval is a paired bootstrap over split units, 2 000 resamples, fixed seed. Ties go to the simpler /
cheaper arm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .metrics import compare_units, mean_ci, unit_components

__all__ = ["Evidence", "g0", "g1", "g2", "g4", "storage_form", "header", "g_ann2", "keep_section", "keep_context",
           "keep_row_bm25", "keep_row_dense", "keep_card0", "g_cc", "g_kw2", "agg_default", "g_rr", "planner_loss",
           "latency_table", "RECORD_SETS", "PAPER_SETS", "RESULT_SETS", "HUMAN_ORIGINS", "NDCG", "R20",
           "ROW_DENSE_MAX_ROWS", "all_gates", "MIN_UNITS", "JUDGED_METRICS", "coverage_of", "NOT_DECIDED", "g_res2",
           "RES2_MIN_PRECISION", "RES2_MIN_PRECISION_LO", "RES2_MIN_GAIN"]

RECORD_SETS = ("qs-g", "G-c", "qs-q", "qs-s")
PAPER_SETS = ("G-a", "G-b", "qs-c", "qs-l", "qs-u")
RESULT_SETS = ("qs-r", "G-d")
HUMAN_ORIGINS = ("human", "citation")
NDCG = "primary_ndcg@10"
R20 = "paper_recall@20"
HIT5 = "primary_hit@5"
JUDGED_METRICS = {NDCG, R20, "paper_ndcg@10", "ndcg@10", "fail@20", "judged_hit@5"}
ROW_DENSE_MAX_ROWS = 25_000_000
MIN_UNITS = 20
NOT_DECIDED = "not decided"
NOT_CONFIRMED = "not confirmed"
POOL_DEPTH, CORE_POOL_DEPTH = 5, 20


def coverage_of(runs: dict, queries: Sequence[dict], judged: dict) -> dict:
    """``{variant: {qid: bool}}``: every record in the line's judged pool (top 5; top 20 for G150) is judged or
    gold."""
    qmap = {q["qid"]: q for q in queries}
    out: dict = {}
    for v, lines in runs.items():
        for qid, line in lines.items():
            q = qmap.get(qid)
            if q is None:
                continue
            depth = CORE_POOL_DEPTH if "core" in (q.get("_sets") or []) else POOL_DEPTH
            gold = set(line.get("gold_chunk_ids") or (q.get("gold") or {}).get("chunk_ids") or [])
            jq = judged.get(qid) or {}
            out.setdefault(v, {})[qid] = all(h["chunk_id"] in jq or h["chunk_id"] in gold
                                             for h in line["hits"][:depth])
    return out


def _links(root: Path, log=None) -> tuple[list, str | None]:
    try:
        from .sets_common import Corpus
        return list(Corpus(root).links()), None
    except Exception as e:  # noqa: BLE001 - advisory: components then come from the query papers only
        return [], f"split units: corpus links unavailable ({type(e).__name__}: {e}); components from query papers only"


@dataclass
class Evidence:
    """Scores and what they mean: ``scored`` ``{variant: {qid: scores}}``, ``qmap`` ``{qid: query}`` (with
    ``_sets``), ``units`` ``{qid: split unit}``, ``counts`` ``{set: counts}``, ``ops`` ``{variant: {status,
    latency}}``, ``split`` ``{qid: tuning | held_out}`` (None: no split.json), ``held_only`` (held-out-only
    sets), ``coverage`` (None: not measured, taken as complete), ``reviewed``."""
    scored: dict
    qmap: dict
    units: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    ops: dict = field(default_factory=dict)
    reviewed: bool = False
    census: dict = field(default_factory=dict)
    top10: dict | None = None
    split: dict | None = None
    held_only: set = field(default_factory=lambda: {"qs-u"})
    coverage: dict | None = None
    warnings: list = field(default_factory=list)
    results: dict | None = None  # PKG-182: step 11 scores {variant: {qid: scores}} (None: step 11 never ran)
    results_precision: dict | None = None  # PKG-182: the human tuple audit (results_bench.sheet_precision)
    results_root: Path | None = None  # PKG-182: where the step-11 report-only numbers are computed

    @classmethod
    def load(cls, root: Path, queries: Sequence[dict] | None = None, *, judged=None, links: Iterable | None = None,
             store=None, runs: dict | None = None, info: dict | None = None,
             meta_path: Path | None = None) -> "Evidence":
        """``links`` None: read from the index (a failure is an advisory warning); with ``split.json`` its
        components are the units (PKG-186 wrote them). ``meta_path``: another runner's ``run-meta.json``
        (the sweeps' ``bench/sweeps/runs``)."""
        from .judge import load_all_judgments, load_runs
        from .ladder import RUNS_DIR, load_bench
        from .report import _split, ops_v3, score_runs_v3
        root = Path(root)
        if queries is None or info is None:
            q2, info2 = load_bench(root)
            queries = q2 if queries is None else queries
            info = info2 if info is None else info
        if judged is None:
            judged = load_all_judgments(root / "bench")
        runs = load_runs(root / RUNS_DIR) if runs is None else runs
        meta_p = Path(meta_path) if meta_path is not None else root / RUNS_DIR / "run-meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        warnings = []
        if links is None:
            links, w = _links(root)
            if w:
                warnings.append(w)
        split, split_units = _split(root)
        units = unit_components(queries, links)
        if split_units:
            units.update({q: u for q, u in split_units.items() if q in units})
        audit = root / "bench" / "audit.json"
        reviewed = bool(json.loads(audit.read_text()).get("reviewed")) if audit.is_file() else False
        held = {k for k, v in (info.get("sets") or {}).items() if v.get("held_out_only")} | {"qs-u"}
        from .results_bench import load_results, score_lines, sheet_precision
        step11 = load_results(root)
        return cls(scored=score_runs_v3(runs, queries, judged, store), qmap={q["qid"]: q for q in queries},
                   units=units, counts={k: v["counts"] for k, v in info["sets"].items()}, ops=ops_v3(runs, meta),
                   reviewed=reviewed, split=split, held_only=held, coverage=coverage_of(runs, queries, judged),
                   warnings=warnings, results=None if step11 is None else score_lines(step11, queries, root),
                   results_precision=None if step11 is None else sheet_precision(root), results_root=root)

    # --- selections ---------------------------------------------------------------------------------
    def has(self, v: str) -> bool:
        """The arm ran to the end (a failed or partial arm never decides)."""
        return bool(self.scored.get(v)) and (self.ops.get(v) or {}).get("status", "ok") == "ok"

    def _selectable(self, q: dict) -> bool:
        sets = q.get("_sets") or [q.get("set")]
        if "core" in sets or any(s in self.held_only for s in sets):
            return False
        return self.split is None or self.split.get(q["qid"]) == "tuning"

    def qids(self, sets: Sequence[str], *, human: bool = False, pred=None, role: str = "select") -> set:
        """Counting queries of ``sets``; ``role`` ``select`` (never G150 / held-out-only; tuning when split),
        ``confirm`` (the held-out side, G150 included; empty without a split) or ``all``."""
        out = set()
        for qid, q in self.qmap.items():
            mem = [s for s in (q.get("_sets") or [q.get("set")]) if s in sets and self.counts.get(s)]
            if not mem:
                continue
            if human and q.get("origin") not in HUMAN_ORIGINS:
                continue
            if pred is not None and not pred(q):
                continue
            if role == "select" and not self._selectable(q):
                continue
            if role == "confirm" and (self.split is None or self.split.get(qid) != "held_out"):
                continue
            out.add(qid)
        return out

    def covered(self, variants: Sequence[str], qids: set) -> float:
        """The share of (variant, query) pools among ``qids`` that are fully judged."""
        if self.coverage is None:
            return 1.0
        cells = [self.coverage.get(v, {}).get(q, False) for v in variants for q in qids
                 if q in (self.scored.get(v) or {})]
        return (sum(cells) / len(cells)) if cells else 1.0

    def cmp(self, a: str, b: str, metric: str, qids: set) -> dict:
        return compare_units(self.scored.get(a, {}), self.scored.get(b, {}), metric, self.units, qids=qids)

    def mean(self, v: str, metric: str, qids: set) -> dict:
        return mean_ci(self.scored.get(v, {}), metric, self.units, qids=qids)

    def slices(self, qids: set) -> dict[str, set]:
        """``{"<set>/<type>": qids}`` among ``qids`` (the no-slice-loses rules)."""
        out: dict[str, set] = {}
        for qid in qids:
            q = self.qmap[qid]
            for s in q.get("_sets") or [q.get("set")]:
                if self.counts.get(s):
                    out.setdefault(f"{s}/{q.get('type')}", set()).add(qid)
        return out

    def problem(self, variants: Sequence[str], metric: str, c: dict, qids: set) -> str | None:
        """Why a comparison cannot decide (None: it can)."""
        if not c.get("n"):
            return "no counting query in the gate's sets"
        if c["n_units"] < MIN_UNITS:
            return f"only {c['n_units']} split unit(s) among {c['n']} queries ({MIN_UNITS} needed)"
        if metric in JUDGED_METRICS:
            cov = self.covered(variants, qids)
            if cov < 1.0:
                return f"judged coverage of the compared pools {cov:.0%} < 100 % (unjudged pairs are not grade 0)"
        return None


def _res(gate: str, ev: Evidence, verdict: str, *, value=None, threshold=None, interval=None, variants=(), why="",
         n=None, n_units=None, largest_share=None, **extra) -> dict:
    out = {"gate": gate, "verdict": verdict, "value": value, "threshold": threshold, "interval": interval,
           "evidence_variants": list(variants), "reviewed": bool(ev.reviewed), "n": n, "n_units": n_units,
           "largest_share": largest_share, "why": why}
    out.update(extra)
    return out


def _iv(c: dict) -> list | None:
    return None if c.get("lo") is None else [c["lo"], c["hi"]]


def _cn(c: dict) -> dict:
    return {"n": c.get("n"), "n_units": c.get("n_units"), "largest_share": c.get("largest_share")}


MIN_CONFIRM_UNITS = 10


def _confirm(ev: Evidence, a: str, b: str, metric: str, sets, gain: float, *, human=False, pred=None) -> tuple[bool, dict]:
    """Held-out confirmation of a selected gain on the metric and population that won: same sign and ≥ half of
    it. ``(rejected, details)``: ``rejected`` only when the held-out side can decide (≥ ``MIN_CONFIRM_UNITS``
    split units, its pools fully judged) and disagrees; with fewer units or unjudged pools the choice stands,
    labelled "not confirmed" (C-rules PKG-181 delta ruling). No split: nothing to confirm."""
    if ev.split is None:
        return False, {}
    qids = ev.qids(sets, human=human, pred=pred, role="confirm")
    c = ev.cmp(a, b, metric, qids)
    det = {"diff": c["diff"], "interval": _iv(c), **_cn(c), "metric": metric}
    if not c["n"] or c["n_units"] < MIN_CONFIRM_UNITS:
        det.update(status="not confirmed", why=f"held-out side has {c['n_units']} split unit(s) "
                                               f"(< {MIN_CONFIRM_UNITS}): the tuning choice stands, unconfirmed")
        return False, {"held_out": det, "confirmation": "not confirmed (too few held-out units)"}
    if metric in JUDGED_METRICS and ev.covered([a, b], qids) < 1.0:
        det.update(status="not confirmed", why="held-out pools not fully judged: the tuning choice stands, unconfirmed")
        return False, {"held_out": det, "confirmation": "not confirmed (held-out pools not fully judged)"}
    ok = c["diff"] > 0 and c["diff"] >= 0.5 * gain
    det.update(status="confirmed" if ok else "rejected")
    return (not ok), {"held_out": det, "confirmation": "confirmed" if ok else "rejected"}


def _gain(ev: Evidence, gate: str, a: str, b: str, metric: str, sets, min_gain: float, *, human=False, pred=None,
          variants=None, threshold_text=None, slices_max_loss: float | None = None) -> dict:
    """``a`` replaces ``b`` when the gain on ``metric`` over the selection queries of ``sets`` is ≥ ``min_gain``
    with an interval excluding 0 (and, with ``slices_max_loss``, no slice loses more than it); with a split the
    gain must be confirmed on the held-out side."""
    vs = variants or [a, b]
    thr = threshold_text or min_gain
    if not (ev.has(a) and ev.has(b)):
        bad = a if not ev.has(a) else b
        st = (ev.ops.get(bad) or {}).get("status")
        return _res(gate, ev, NOT_DECIDED, variants=vs, threshold=thr,
                    why=f"{bad} did not run" + (f" to the end ({st})" if st and st != "ok" else ""))
    qids = ev.qids(sets, human=human, pred=pred)
    c = ev.cmp(a, b, metric, qids)
    why_not = ev.problem([a, b], metric, c, qids)
    if why_not:
        return _res(gate, ev, NOT_DECIDED, value=c["diff"], variants=vs, threshold=thr, interval=_iv(c), why=why_not,
                    **_cn(c))
    ok = c["diff"] >= min_gain - 1e-12 and c["excludes_zero"] and c["lo"] > 0
    why = f"gain {c['diff']:+.3f} on {metric}" + ("" if c["excludes_zero"] else " (interval includes 0)")
    losers = {}
    if slices_max_loss is not None:
        for name, sq in sorted(ev.slices(qids).items()):
            s = ev.cmp(a, b, metric, sq)
            if s["n"] and s["diff"] < -slices_max_loss - 1e-12:
                losers[name] = round(s["diff"], 4)
        if losers:
            ok = False
            why += f"; slices losing more than {slices_max_loss}: {losers}"
    extra = {"slice_losses": losers} if slices_max_loss is not None else {}
    verdict = "pass" if ok else "fail"
    if ok:
        rejected, det = _confirm(ev, a, b, metric, sets, c["diff"], human=human, pred=pred)
        extra.update(det)
        if rejected:
            verdict, why = NOT_CONFIRMED, why + "; rejected on the held-out queries (default kept)"
        elif det.get("confirmation", "").startswith("not confirmed"):
            why += "; " + det["held_out"]["why"]
    return _res(gate, ev, verdict, value=c["diff"], threshold=thr, interval=_iv(c), variants=vs, why=why,
                **_cn(c), **extra)


def _human_sign(ev: Evidence, a: str, b: str) -> dict:
    """The gain of ``a`` over ``b`` on the human-origin selection queries (nDCG@10 on record sets, Recall@20
    on paper sets); ``agrees`` None when there is none; a diff of exactly 0 counts as disagreement."""
    rec = ev.qids(RECORD_SETS, human=True)
    pap = ev.qids(PAPER_SETS, human=True)
    out = {"record": ev.cmp(a, b, NDCG, rec) if rec else None, "paper": ev.cmp(a, b, R20, pap) if pap else None}
    diffs = [c["diff"] for c in out.values() if c and c["n"]]
    out["agrees"] = None if not diffs else all(d > 0 for d in diffs)
    return out


# --- [FD] G0–G2 ----------------------------------------------------------------------------------

def _type_q(ev, sets, types):
    return ev.qids(sets, pred=lambda q: q.get("type") in types)


def _mean_gate(ev: Evidence, gate: str, v: str, metric: str, qids: set, threshold: float, why: str) -> dict:
    if not ev.has(v):
        return _res(gate, ev, NOT_DECIDED, threshold=threshold, variants=[v], why=f"{v} did not run to the end")
    m = ev.mean(v, metric, qids)
    c = {"n": m["n"], "n_units": m["n_units"], "largest_share": m["largest_share"]}
    why_not = ev.problem([v], metric, c, qids)
    if why_not:
        return _res(gate, ev, NOT_DECIDED, value=m["mean"], threshold=threshold, variants=[v], why=why_not, **c)
    return _res(gate, ev, "pass" if m["mean"] >= threshold else "fail", value=m["mean"], threshold=threshold,
                interval=[m["lo"], m["hi"]], variants=[v], why=why, **c)


def planner_loss(ev: Evidence) -> dict:
    """Step 1 (G-LEX's planner rule, ≤ 1 point): ``bm25`` against ``bm25-raw`` (planner off)."""
    vs = ["bm25", "bm25-raw"]
    if not (ev.has("bm25") and ev.has("bm25-raw")):
        return _res("planner-loss", ev, NOT_DECIDED, variants=vs, threshold=-0.01, why="bm25 or bm25-raw did not run")
    qs = ev.qids(RECORD_SETS + PAPER_SETS + RESULT_SETS)
    c = ev.cmp("bm25", "bm25-raw", "recall_deep", qs)
    why_not = ev.problem(vs, "recall_deep", c, qs)
    if why_not:
        return _res("planner-loss", ev, NOT_DECIDED, value=c["diff"], variants=vs, threshold=-0.01, why=why_not,
                    **_cn(c))
    return _res("planner-loss", ev, "pass" if c["diff"] >= -0.01 else "fail", value=c["diff"], threshold=-0.01,
                interval=_iv(c), variants=vs, why="Recall@25 of bm25 minus bm25-raw (planner off)", **_cn(c))


def g0(ev: Evidence) -> dict:
    return _mean_gate(ev, "G0", "bm25", "recall_deep", _type_q(ev, RECORD_SETS, ("T2",)), 0.80, "BM25 Recall@25 on T2")


def g1(ev: Evidence) -> dict:
    a = _mean_gate(ev, "G1", "hybrid", "recall_deep", _type_q(ev, RECORD_SETS, ("T2",)), 0.90, "")
    b = _mean_gate(ev, "G1", "hybrid", "recall_deep", _type_q(ev, RECORD_SETS + RESULT_SETS, ("T3",)), 0.80, "")
    thr = {"T2": 0.90, "T3": 0.80}
    if NOT_DECIDED in (a["verdict"], b["verdict"]):
        why = "; ".join(f"{t}: {x['why']}" for t, x in (("T2", a), ("T3", b)) if x["verdict"] == NOT_DECIDED)
        return _res("G1", ev, NOT_DECIDED, threshold=thr, variants=["hybrid"], why=why,
                    n=(a["n"] or 0) + (b["n"] or 0), n_units=min(a["n_units"] or 0, b["n_units"] or 0))
    ok = a["verdict"] == "pass" and b["verdict"] == "pass"
    return _res("G1", ev, "pass" if ok else "fail", value={"T2": a["value"], "T3": b["value"]}, threshold=thr,
                interval={"T2": a["interval"], "T3": b["interval"]}, variants=["hybrid"], n=a["n"] + b["n"],
                n_units=min(a["n_units"], b["n_units"]),
                largest_share=max(a["largest_share"] or 0, b["largest_share"] or 0),
                why="hybrid Recall@25 on T2 and T3")


def g2(ev: Evidence) -> dict:
    """hybrid vs bm25: + ≥ 3 nDCG@10 or + ≥ 5 Recall@25 (interval excludes 0) on the record sets; adopted only
    when the human-origin sign agrees (a human-origin diff of exactly 0 counts as disagreement; none at all:
    not decided)."""
    vs = ["hybrid", "bm25"]
    thr = "+0.03 nDCG@10 or +0.05 Recall@25"
    if not (ev.has("hybrid") and ev.has("bm25")):
        return _res("G2", ev, NOT_DECIDED, threshold=thr, variants=vs, why="hybrid or bm25 did not run to the end")
    qs = ev.qids(RECORD_SETS)
    nd = ev.cmp("hybrid", "bm25", NDCG, qs)
    rd = ev.cmp("hybrid", "bm25", "recall_deep", qs)
    why_not = ev.problem(vs, NDCG, nd, qs)
    if why_not:
        return _res("G2", ev, NOT_DECIDED, value=nd["diff"], threshold=thr, variants=vs, why=why_not, **_cn(nd))
    ok = (nd["diff"] >= 0.03 and nd["excludes_zero"] and nd["lo"] > 0) or \
         (rd["n"] and rd["diff"] >= 0.05 and rd["excludes_zero"] and rd["lo"] > 0)
    hs = _human_sign(ev, "hybrid", "bm25")
    rds = "n.a." if rd.get("diff") is None else f"{rd['diff']:+.3f}"
    verdict, why = ("pass" if ok else "fail"), f"nDCG@10 {nd['diff']:+.3f}, Recall@25 {rds}"
    if not ok and not nd["excludes_zero"]:
        why += " (interval includes 0)"
    extra = {}
    if ok and hs["agrees"] is None:
        verdict, why = NOT_DECIDED, why + "; no counting human-origin query: the sign could not be confirmed"
    elif ok and not hs["agrees"]:
        neg = any(c and c["n"] and c["diff"] < 0 for c in (hs["record"], hs["paper"]))
        verdict, why = "fail", why + ("; the human-origin sets disagree in sign" if neg
                                      else "; the human-origin sets show no gain (0 counts as disagreement)")
    elif ok:
        won_nd = nd["diff"] >= 0.03 and nd["excludes_zero"] and nd["lo"] > 0
        rejected, extra = _confirm(ev, "hybrid", "bm25", NDCG if won_nd else "recall_deep", RECORD_SETS,
                                   nd["diff"] if won_nd else rd["diff"])
        if rejected:
            verdict, why = NOT_CONFIRMED, why + "; rejected on the held-out queries"
        elif extra.get("confirmation", "").startswith("not confirmed"):
            why += "; " + extra["held_out"]["why"]
    return _res("G2", ev, verdict, value=nd["diff"], threshold=thr, interval=_iv(nd), variants=vs, why=why,
                details={"ndcg10": nd, "recall_deep": rd, "human": hs}, **_cn(nd), **extra)


# --- bake-off and storage ------------------------------------------------------------------------

def _arm_beats(ev: Evidence, big: str, small: str, min_gain: float) -> tuple[bool, dict, str | None]:
    rec, pap = ev.qids(RECORD_SETS), ev.qids(PAPER_SETS)
    c_r = ev.cmp(big, small, NDCG, rec) if rec else {"n": 0}
    c_p = ev.cmp(big, small, R20, pap) if pap else {"n": 0}
    probs = [p for c, q, m in ((c_r, rec, NDCG), (c_p, pap, R20)) if c.get("n")
             for p in [ev.problem([big, small], m, c, q)] if p]
    usable = [c for c in (c_r, c_p) if c.get("n") and c["n_units"] >= MIN_UNITS]
    if not usable:
        return False, {"record_ndcg10": c_r, "paper_recall20": c_p}, (probs[0] if probs else "no counting query")
    if probs:
        return False, {"record_ndcg10": c_r, "paper_recall20": c_p}, probs[0]

    def wins(c):
        return bool(c.get("n")) and c["diff"] >= min_gain - 1e-12 and c["excludes_zero"] and c["lo"] > 0

    def not_lose(c):
        return not c.get("n") or c["diff"] >= 0

    ok = (wins(c_r) and not_lose(c_p)) or (wins(c_p) and not_lose(c_r))
    return ok, {"record_ndcg10": c_r, "paper_recall20": c_p}, None


def g4(ev: Evidence, local: Sequence[str], hosted: Sequence[str] = (), min_gain: float = 0.05) -> dict:
    """Bake-off selection among local arms (``local`` smallest first): a larger arm replaces the smaller one
    only with a gain ≥ 5 points (nDCG@10 record sets, or Recall@20 paper sets, the other not losing) whose
    interval excludes 0, whose human-origin sign agrees (True; None keeps the smaller arm, ``not confirmed``)
    and, with a split, that the held-out queries confirm. Hosted arms never change the choice; a hosted arm
    ≥ 5 points ahead is named in ``hosted_lead``."""
    run = [v for v in local if ev.has(v)]
    if not run:
        return _res("G4", ev, NOT_DECIDED, threshold=min_gain, variants=list(local) + list(hosted),
                    why="no local arm ran", choice=None, hosted_lead=[])
    chosen, steps = run[0], []
    for big in run[1:]:
        ok, det, prob = _arm_beats(ev, big, chosen, min_gain)
        hs = _human_sign(ev, big, chosen)
        status = "replaces" if ok else ("not decided: " + prob if prob else "smaller stays")
        if ok and hs["agrees"] is None:
            ok, status = False, "not confirmed: no human-origin query (the smaller arm stays)"
        elif ok and not hs["agrees"]:
            ok, status = False, "human-origin sign disagrees (the smaller arm stays)"
        if ok:
            cr = det["record_ndcg10"]
            rec_won = bool(cr.get("n")) and cr["diff"] >= min_gain - 1e-12 and cr["excludes_zero"] and cr["lo"] > 0
            won = cr if rec_won else det["paper_recall20"]
            rejected, extra = _confirm(ev, big, chosen, NDCG if rec_won else R20, RECORD_SETS if rec_won else PAPER_SETS,
                                       won.get("diff") or 0.0)
            det.update(extra)
            if rejected:
                ok, status = False, "rejected on the held-out queries (the smaller arm stays)"
            elif extra.get("confirmation", "").startswith("not confirmed"):
                status = "replaces; " + extra["held_out"]["why"]
        steps.append({"larger": big, "smaller": chosen, "replaces": ok, "status": status, **det,
                      "human_agrees": hs["agrees"]})
        if ok:
            chosen = big
    lead = []
    for h in hosted:
        if ev.has(h):
            ok, det, _ = _arm_beats(ev, h, chosen, min_gain)
            if ok:
                d = [c["diff"] for c in det.values() if c.get("n")]
                lead.append({"arm": h, "points": round(100 * max(d), 1), **det})
    first = steps[0]["record_ndcg10"] if steps and steps[0]["record_ndcg10"].get("n") else {}
    return _res("G4", ev, "pass", value=chosen, threshold=min_gain, variants=list(local) + list(hosted),
                why=("the smallest local arm stays" if chosen == run[0] else f"{chosen} replaces the smaller arm(s)")
                + ("; " + "; ".join(s["status"] for s in steps if not s["replaces"]) if steps else ""),
                choice=chosen, comparisons=steps, hosted_lead=lead, **_cn(first))


def _noninferiority(ev: Evidence, a: str, b: str, sets, tolerance: float, *, two_sided: bool = False) -> dict | None:
    """Advisory held-out check of a tolerance choice (storage form, first stage; C-rules PKG-181 delta ruling):
    the held-out diff of ``a`` against ``b`` stays within ``tolerance``. Never changes the verdict. None without
    a split."""
    if ev.split is None or a == b:
        return None
    qids = ev.qids(sets, role="confirm")
    c = ev.cmp(a, b, NDCG, qids)
    if not c["n"] or c["n_units"] < MIN_CONFIRM_UNITS:
        return {"advisory": True, "status": "not checked", "why": f"{c['n_units']} held-out split unit(s)", **_cn(c)}
    within = abs(c["diff"]) < tolerance if two_sided else c["diff"] >= -tolerance
    return {"advisory": True, "status": "within tolerance" if within else "outside tolerance", "diff": c["diff"],
            "interval": _iv(c), **_cn(c)}


def storage_form(ev: Evidence, full: str, forms: Sequence[str], max_loss: float = 0.01) -> dict:
    """The smallest stored form whose pooled nDCG@10 is within 1 point of the full form (point estimate, unit
    minimum and judged coverage apply)."""
    qs = ev.qids(RECORD_SETS + PAPER_SETS)

    def size(name: str) -> tuple:
        parts = name.split("@")[1:]
        int8 = "int8" in parts
        dims = next((int(x) for x in parts if x.isdigit()), 10 ** 6)  # no cut: the full width (largest)
        return (dims * (1 if int8 else 2), name)

    if not ev.has(full):
        return _res("storage-form", ev, NOT_DECIDED, threshold=-max_loss, variants=[full, *forms],
                    why=f"{full} did not run", choice=None)
    rows, choice, last = [], full, {}
    for f in sorted([x for x in forms if ev.has(x)], key=size):
        c = ev.cmp(f, full, NDCG, qs)
        prob = ev.problem([f, full], NDCG, c, qs)
        rows.append({"form": f, "diff": c["diff"], "interval": _iv(c), **_cn(c), "problem": prob})
        last = c
        if not prob and c["diff"] >= -max_loss and choice == full:
            choice = f
    if not rows or all(r["problem"] for r in rows):
        return _res("storage-form", ev, NOT_DECIDED, threshold=-max_loss, variants=[full, *forms],
                    why=(rows[0]["problem"] if rows else "no derived form ran"), choice=full, forms=rows, **_cn(last))
    return _res("storage-form", ev, "pass", value=choice, threshold=-max_loss, variants=[full, *forms],
                why="the smallest form within 1 point of the full form", choice=choice, forms=rows,
                held_out_check=_noninferiority(ev, choice, full, RECORD_SETS + PAPER_SETS, max_loss), **_cn(last))


def header(ev: Evidence) -> dict:
    """C31: ``hdr`` stays unless ``hdr_llm`` adds ≥ 3 nDCG@10 (interval excludes 0) or cuts the top-20
    failure rate on QS-Q by ≥ 20 % relative (paired over split units, interval excluding 0, unit minimum)."""
    g = _gain(ev, "header", "hdr_llm", "hdr", NDCG, RECORD_SETS, 0.03,
              threshold_text="+0.03 nDCG@10 or -20 % fail@20 on QS-Q")
    g["choice"] = "hdr"
    if not (ev.has("hdr_llm") and ev.has("hdr")):
        return g
    qq = ev.qids(("qs-q",))
    c = ev.cmp("hdr_llm", "hdr", "fail@20", qq)
    base = ev.mean("hdr", "fail@20", qq)
    cut = None
    prob = ev.problem(["hdr_llm", "hdr"], "fail@20", c, qq)
    if not prob and base["mean"]:
        cut = -c["diff"] / base["mean"]
        if cut >= 0.20 and c["excludes_zero"] and c["hi"] < 0 and g["verdict"] in ("fail", NOT_DECIDED,
                                                                                    NOT_CONFIRMED):
            g.update(verdict="pass", why=f"fail@20 on QS-Q cut by {cut:.0%} (interval {_iv(c)})")
            rejected, det = _confirm(ev, "hdr", "hdr_llm", "fail@20", ("qs-q",), -c["diff"])  # its own branch
            g.update(det)
            if rejected:
                g.update(verdict=NOT_CONFIRMED, why=g["why"] + "; rejected on the held-out queries")
    g["fail20_cut_qsq"] = cut
    g["fail20"] = {"diff": c["diff"], "interval": _iv(c), **_cn(c), "problem": prob}
    g["choice"] = "hdr_llm" if g["verdict"] == "pass" else "hdr"
    if ev.has("nohdr"):
        g["nohdr_vs_hdr"] = ev.cmp("nohdr", "hdr", NDCG, ev.qids(RECORD_SETS))
    return g


def g_ann2(ev: Evidence, types: Sequence[str], max_diff: float = 0.01) -> dict:
    """G-ANN2: ``dense-ann-<type>`` within 1 nDCG@10 point of ``dense-exact``; the choice is the passing
    type with the lowest p95, ties in the order binary, ivfpq, hnsw."""
    qs = ev.qids(RECORD_SETS + PAPER_SETS)
    rows, ok, last = [], [], {}
    if not ev.has("dense-exact"):
        return _res("G-ANN2", ev, NOT_DECIDED, threshold=max_diff, variants=["dense-exact"],
                    why="dense-exact did not run", choice=None)
    order = {t: i for i, t in enumerate(("binary", "ivfpq", "hnsw"))}
    for t in types:
        v = f"dense-ann-{t}"
        if not ev.has(v):
            rows.append({"type": t, "verdict": NOT_DECIDED, "why": f"{v} did not run to the end"})
            continue
        c = ev.cmp(v, "dense-exact", NDCG, qs)
        last = c
        prob = ev.problem([v, "dense-exact"], NDCG, c, qs)
        p95 = ((ev.ops.get(v) or {}).get("latency") or {}).get("total", {}).get("p95")
        good = not prob and abs(c["diff"]) < max_diff
        rows.append({"type": t, "diff": c["diff"], "interval": _iv(c), **_cn(c), "p95_ms": p95, "why": prob,
                     "verdict": NOT_DECIDED if prob else ("pass" if good else "fail")})
        if good:
            ok.append((p95 if p95 is not None else float("inf"), order.get(t, 9), t))
    choice = min(ok)[2] if ok else None
    verdict = "pass" if ok else ("fail" if any(r["verdict"] == "fail" for r in rows) else NOT_DECIDED)
    why = "|nDCG@10(ann) - nDCG@10(exact)| < 0.01; lowest p95 wins"
    if verdict == NOT_DECIDED:
        why = next((r["why"] for r in rows if r.get("why")), "no first stage ran")
    hoc = _noninferiority(ev, f"dense-ann-{choice}", "dense-exact", RECORD_SETS + PAPER_SETS, max_diff,
                          two_sided=True) if choice else None
    return _res("G-ANN2", ev, verdict, value=choice, threshold=max_diff, variants=["dense-exact"] +
                [f"dense-ann-{t}" for t in types], why=why, choice=choice, types=rows, held_out_check=hoc,
                **_cn(last))


# --- keep rules ----------------------------------------------------------------------------------

def _base_of(ev: Evidence, v: str) -> str:
    """The variant a step-6..9 variant is compared with (``ops[v]['baseline']``, else ``hybrid`` / ``bm25``)."""
    b = (ev.ops.get(v) or {}).get("baseline")
    if b:
        return b
    return "hybrid" if ev.has("hybrid") else "bm25"


def keep_section(ev: Evidence) -> dict:
    g = _gain(ev, "keep-section", "+section", _base_of(ev, "+section"), NDCG, RECORD_SETS + PAPER_SETS, 0.03,
              pred=lambda q: q.get("type") == "T5" or q.get("target") == "section",
              threshold_text="+0.03 nDCG@10 on section-target queries, no slice loses > 0.01")
    if g["verdict"] == "pass":
        allq = ev.qids(RECORD_SETS + PAPER_SETS)
        lose = {n: round(c["diff"], 4) for n, sq in ev.slices(allq).items()
                for c in [ev.cmp("+section", _base_of(ev, "+section"), NDCG, sq)] if c["n"] and c["diff"] < -0.01}
        if lose:
            g.update(verdict="fail", why=g["why"] + f"; slices losing > 0.01: {lose}")
    return g


def keep_context(ev: Evidence) -> dict:
    return _gain(ev, "keep-context (G7)", "+context", _base_of(ev, "+context"), HIT5, RECORD_SETS + RESULT_SETS, 0.05,
                 pred=lambda q: q.get("type") in ("T3", "T4") or q.get("target") in ("table", "figure", "result"),
                 threshold_text="+0.05 hit@5 on table + figure queries, no slice loses > 0.01", slices_max_loss=0.01)


def _results_gain(ev: Evidence, gate: str, v: str) -> dict:
    pred = lambda q: q.get("type") == "T3" or q.get("target") == "result"  # noqa: E731
    a = _gain(ev, gate, v, _base_of(ev, v), HIT5, RESULT_SETS + RECORD_SETS, 0.05, pred=pred,
              threshold_text="+0.05 hit@5 or number-hit@5")
    if a["verdict"] != "fail":
        return a
    b = _gain(ev, gate, v, _base_of(ev, v), "number_hit@5_shown", RESULT_SETS + RECORD_SETS, 0.05, pred=pred,
              threshold_text="+0.05 hit@5 or number-hit@5")
    return b if b["verdict"] == "pass" else a


def keep_row_bm25(ev: Evidence) -> dict:
    return _results_gain(ev, "keep-row-bm25 (C28)", "+row-bm25")


def keep_row_dense(ev: Evidence) -> dict:
    g = _results_gain(ev, "keep-row-dense (C28)", "+row-dense")
    rows = ev.census.get("table_row")
    g["census_table_rows"] = rows
    if g["verdict"] == "pass":
        if rows is None:
            g["why"] += "; the full build's row census is not known here (decided on the full build: ≤ 25 M rows)"
        elif rows > ROW_DENSE_MAX_ROWS:
            g.update(verdict="fail", why=g["why"] + f"; census {rows} rows > {ROW_DENSE_MAX_ROWS}")
    return g


def keep_card0(ev: Evidence) -> dict:
    """Ratified (C-rules PKG-181): + ≥ 3 Recall@20 on the paper-level sets, paired interval excluding 0."""
    return _gain(ev, "keep-card0", "+card0", _base_of(ev, "+card0"), R20, PAPER_SETS, 0.03,
                 threshold_text="+0.03 Recall@20 on paper-level sets, no slice loses > 0.01", slices_max_loss=0.01)


def g_cc(ev: Evidence) -> dict:
    """G-CC: + ≥ 3 Recall@20 on the human-origin paper-level sets under the hold-out."""
    return _gain(ev, "G-CC", "+cited", _base_of(ev, "+cited"), R20, PAPER_SETS, 0.03, human=True,
                 threshold_text="+0.03 Recall@20 on human-origin paper-level sets")


def g_kw2(ev: Evidence, v: str) -> dict:
    """G-KW2: ``+card1`` / ``+facet`` stay only with + ≥ 3 points on the human-origin paper-level sets, no
    slice losing more than 2. The "+ ≥ 5 on facet queries" branch needs a facet query set, which does not exist."""
    g = _gain(ev, f"G-KW2 {v}", v, _base_of(ev, v), R20, PAPER_SETS, 0.03, human=True,
              threshold_text="+0.03 Recall@20 on human-origin paper-level sets, no slice loses > 0.02",
              slices_max_loss=0.02)
    g["why"] += "; the facet-query branch (+0.05 on facet queries) is not evaluated: no facet query set"
    return g


def agg_default(ev: Evidence) -> dict:
    """S-A: ``sum3`` replaces ``max`` with + ≥ 2 Recall@20 on paper-level sets (interval excludes 0) and paper
    nDCG@10 not losing."""
    g = _gain(ev, "aggregation", "agg-sum3", _base_of(ev, "agg-sum3"), R20, PAPER_SETS, 0.02,
              threshold_text="+0.02 Recall@20 on paper-level sets; nDCG@10 not losing")
    if g["verdict"] == "pass":
        c = ev.cmp("agg-sum3", _base_of(ev, "agg-sum3"), "paper_ndcg@10", ev.qids(PAPER_SETS))
        if c["n"] and c["diff"] < 0:
            g.update(verdict="fail", why=g["why"] + "; paper nDCG@10 loses")
    g["choice"] = "sum3" if g["verdict"] == "pass" else "max"
    return g


def _rr_cost(name: str) -> tuple:
    """(model size in billions from the rerank registry's checkpoint id, pool, name): cheaper first."""
    import re
    model, _, pool = name.removeprefix("rerank-").rpartition("@")
    size = float("inf")
    try:
        from paperparse_ext.corpus.rerank import RERANK_MODELS
        spec = RERANK_MODELS.get(model)
        m = re.search(r"(\d+(?:\.\d+)?)B\b", spec.hf_id if spec else "", re.I)
        if m:
            size = float(m.group(1))
    except ImportError:
        pass
    return (size, int(pool) if pool.isdigit() else 0, name)


def g_rr(ev: Evidence, arms: Sequence[str], min_gain: float = 0.03) -> dict:
    """G-RR: every rerank arm × pool that ran (any profile) against the shared ``R-0`` (+ ≥ 3 nDCG@10 pooled,
    interval excludes 0); the cheapest passing arm (smaller model, then smaller pool) wins; none → no rerank."""
    rows = []
    for a in arms:
        g = _gain(ev, f"G-RR {a}", a, "R-0", NDCG, RECORD_SETS + PAPER_SETS, min_gain)
        p95 = ((ev.ops.get(a) or {}).get("latency") or {}).get("rerank", {}).get("p95")
        rows.append({"arm": a, "verdict": g["verdict"], "diff": g["value"], "interval": g["interval"], "n": g["n"],
                     "n_units": g["n_units"], "rerank_p95_ms": p95, "why": g["why"]})
    passing = sorted((_rr_cost(r["arm"]) for r in rows if r["verdict"] == "pass"))
    choice = passing[0][2] if passing else None
    verdict = "pass" if choice else ("fail" if any(r["verdict"] == "fail" for r in rows) else NOT_DECIDED)
    why = "cheapest passing arm" if choice else ("no arm passes: no rerank" if verdict == "fail" else
                                                 (rows[0]["why"] if rows else "no rerank arm ran"))
    first = next((r for r in rows if r["n"]), {})
    return _res("G-RR", ev, verdict, value=choice, threshold=min_gain, variants=["R-0", *arms], why=why,
                choice=choice, arms=rows, n=first.get("n"), n_units=first.get("n_units"))


# --- results layer (PKG-182) ---------------------------------------------------------------------

RES2_MIN_PRECISION = 0.90
RES2_MIN_PRECISION_LO = 0.85
RES2_MIN_GAIN = 0.10


def g_res2(ev: Evidence) -> dict:
    """G-RES2 (step 11): ``find-results`` becomes the results default (``choice: tuples``) only when

    - ``cell_hit@5`` gains ≥ 10 points over ``rows`` on the QS-R selection queries (never G-d / G150; tuning
      queries when split), paired over split units, ≥ ``MIN_UNITS`` units; and
    - the human tuple audit (``results_bench.sheet_precision``; verdicts bound to fact id + label hash; every row
      of the sheet holds a valid verdict, none stale or invalid — D1) gives a
      precision with mean ≥ 0.90 and lower bootstrap bound ≥ 0.85, bootstrapped by paper over ≥ ``MIN_UNITS``
      papers; and
    - with a split, the held-out side confirms: ≥ ``MIN_CONFIRM_UNITS`` units, same sign and ≥ half the gain,
      and a held-out label agreement (report-only ``cell_report`` on the held-out queries) that is known and
      ≥ 0.90. Too few units or an unknown held-out precision: "not confirmed" (rows).

    Fewer units than needed, or an unfilled sheet: "not decided" (rows). Otherwise ``choice: rows``
    (``release.json: defaults.results``). The automatic gold-cell report is attached, never deciding."""
    from .metrics import compare_units, mean_ci
    vs = ["find-results", "rows"]
    thr = {"tuple_precision": RES2_MIN_PRECISION, "tuple_precision_lo": RES2_MIN_PRECISION_LO,
           "cell_hit@5_gain": RES2_MIN_GAIN, "papers": MIN_UNITS}
    sc = ev.results
    if not sc or not sc.get("find-results") or not sc.get("rows"):
        return _res("G-RES2", ev, NOT_DECIDED, threshold=thr, variants=vs, why="step 11 did not run", choice="rows")
    pred = lambda q: q.get("target") == "result"  # noqa: E731
    sel = ev.qids(RESULT_SETS, pred=pred)
    hit = compare_units(sc["find-results"], sc["rows"], "cell_hit@5", ev.units, qids=sel)
    det: dict = {"cell_hit@5": {"find-results": mean_ci(sc["find-results"], "cell_hit@5", ev.units, qids=sel)["mean"],
                                "rows": mean_ci(sc["rows"], "cell_hit@5", ev.units, qids=sel)["mean"],
                                "gain": hit["diff"], "interval": _iv(hit), **_cn(hit)}}
    sp = ev.results_precision or {}
    if sp.get("scores"):
        pm = mean_ci(sp["scores"], "tuple_ok", sp["units"])
        det["tuple_precision"] = {"mean": pm["mean"], "interval": [pm["lo"], pm["hi"]], "judged": sp["judged"],
                                  "papers": pm["n_units"], "largest_share": pm["largest_share"],
                                  "stale": sp.get("stale"), "invalid": sp.get("invalid"), "unit": "paper"}
    else:
        pm = None
        det["tuple_precision"] = {"mean": None, "judged": 0, "papers": 0, "stale": sp.get("stale"),
                                  "invalid": sp.get("invalid"), "unit": "paper"}
    if ev.results_root is not None:
        try:
            from .results_bench import cell_report
            det["gold_cell_report"] = cell_report(ev.results_root, [ev.qmap[q] for q in ev.qmap])
        except Exception as e:  # noqa: BLE001 - report-only
            det["gold_cell_report"] = {"error": f"{type(e).__name__}: {e}"}
    if not hit["n"]:
        return _res("G-RES2", ev, NOT_DECIDED, threshold=thr, variants=vs, why="no counting results query",
                    choice="rows", details=det)
    if hit["n_units"] < MIN_UNITS:
        return _res("G-RES2", ev, NOT_DECIDED, value=hit["diff"], threshold=thr, variants=vs, interval=_iv(hit),
                    why=f"only {hit['n_units']} split unit(s) among {hit['n']} queries ({MIN_UNITS} needed)",
                    choice="rows", details=det, **_cn(hit))
    text = (f"find-results cell_hit@5 {det['cell_hit@5']['find-results']:.3f} vs rows "
            f"{det['cell_hit@5']['rows']:.3f} (gain {hit['diff']:+.3f})")
    if hit["diff"] < RES2_MIN_GAIN - 1e-12:
        return _res("G-RES2", ev, "fail", value=hit["diff"], threshold=thr, interval=_iv(hit), variants=vs,
                    why=text + f"; cell_hit@5 gain {hit['diff']:+.3f} < +{RES2_MIN_GAIN}", choice="rows",
                    details=det, **_cn(hit))
    incomplete = sp.get("complete") is False or any(sp.get(k) for k in ("unfilled", "stale", "invalid"))
    if pm is None or pm["n_units"] < MIN_UNITS or incomplete:
        n_p = 0 if pm is None else pm["n_units"]
        why = (f"; tuple audit incomplete: {sp.get('unfilled', 0)} row(s) without a verdict, {sp.get('stale', 0)} "
               f"stale, {sp.get('invalid', 0)} invalid (every row needs a valid verdict; fill "
               f"bench/gold/results-tuples.tsv)" if incomplete else
               f"; tuple audit: verdicts from {n_p} paper(s) ({MIN_UNITS} needed; fill bench/gold/results-tuples.tsv)")
        return _res("G-RES2", ev, NOT_DECIDED, value=hit["diff"], threshold=thr, interval=_iv(hit), variants=vs,
                    why=text + why, choice="rows", details=det, **_cn(hit))
    p_ok = pm["mean"] >= RES2_MIN_PRECISION - 1e-12 and pm["lo"] >= RES2_MIN_PRECISION_LO - 1e-12
    text += f"; audited precision {pm['mean']:.3f} (lower bound {pm['lo']:.3f}, {pm['n_units']} papers)"
    if not p_ok:
        return _res("G-RES2", ev, "fail", value=hit["diff"], threshold=thr, interval=_iv(hit), variants=vs,
                    why=text + f" < {RES2_MIN_PRECISION} / {RES2_MIN_PRECISION_LO}", choice="rows", details=det,
                    **_cn(hit))
    verdict, extra = "pass", {}
    if ev.split is not None:
        conf = ev.qids(RESULT_SETS, pred=pred, role="confirm")
        ch = compare_units(sc["find-results"], sc["rows"], "cell_hit@5", ev.units, qids=conf)
        hp = None
        if ev.results_root is not None and conf:
            try:
                from .results_bench import cell_report
                rep = cell_report(ev.results_root, [ev.qmap[q] for q in conf], qids=conf)
                vals = [(rep[s]["label_agreement"], rep[s]["judged"]) for s in ("qs-r", "G-d")
                        if rep[s]["label_agreement"] is not None]
                hp = sum(a * n for a, n in vals) / sum(n for _, n in vals) if vals else None
            except Exception:  # noqa: BLE001
                hp = None
        held = {"gain": ch["diff"], "interval": _iv(ch), **_cn(ch), "precision": hp}
        if not ch["n"] or ch["n_units"] < MIN_CONFIRM_UNITS:
            verdict, extra = NOT_CONFIRMED, {"held_out": held, "confirmation": "not confirmed (too few held-out units)"}
        elif hp is None:
            verdict, extra = NOT_CONFIRMED, {"held_out": held,
                                             "confirmation": "not confirmed (no held-out precision)"}
        elif ch["diff"] > 0 and ch["diff"] >= 0.5 * hit["diff"] and hp >= RES2_MIN_PRECISION:
            extra = {"held_out": held, "confirmation": "confirmed"}
        else:
            verdict, extra = NOT_CONFIRMED, {"held_out": held, "confirmation": "rejected"}
        if verdict != "pass":
            text += f"; {extra['confirmation']} on the held-out queries (rows kept)"
    return _res("G-RES2", ev, verdict, value=hit["diff"], threshold=thr, interval=_iv(hit), variants=vs, why=text,
                choice="tuples" if verdict == "pass" else "rows", details=det, **_cn(hit), **extra)


# --- latency -------------------------------------------------------------------------------------

def latency_table(ev: Evidence) -> dict:
    """``{variant: {stage: {p50, p95}}}`` from the run lines' timings."""
    return {v: (ev.ops.get(v) or {}).get("latency") or {} for v in ev.scored}


def all_gates(ev: Evidence, state: dict) -> list[dict]:
    """Every gate re-decided on ``ev`` for the variants ``state`` (``bench/ladder.json``) planned; a gate whose
    variants never ran is listed as ``not decided``."""
    steps = state.get("steps") or {}

    def names(step):
        return [v["name"] for v in (steps.get(str(step)) or {}).get("variants") or []]

    s2 = (steps.get("2") or {}).get("variants") or []
    local = [v["name"] for v in s2 if v.get("note") == "local"]
    hosted = [v["name"] for v in s2 if v.get("note") == "hosted comparison arm"]
    g4r = g4(ev, local, hosted)
    full = g4r.get("choice") or (local[0] if local else "dense-exact")
    return [planner_loss(ev), g0(ev), g1(ev), g2(ev), g4r,
            storage_form(ev, full, [v["name"] for v in s2 if v.get("derived_from") == full]),
            header(ev), g_ann2(ev, [n.removeprefix("dense-ann-") for n in names(4) if n.startswith("dense-ann-")]),
            keep_section(ev), keep_context(ev), keep_row_bm25(ev), keep_row_dense(ev), keep_card0(ev), g_cc(ev),
            g_kw2(ev, "+card1"), g_kw2(ev, "+facet"), agg_default(ev),
            g_rr(ev, [n for n in names(10) if n.startswith("rerank-")])] + ([g_res2(ev)] if ev.results is not None else [])
