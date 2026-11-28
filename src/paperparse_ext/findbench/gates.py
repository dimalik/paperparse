"""Every gate of the ladder as a function (design [D85] §4.1, §4.2, §5.3, §6, §9.4; [FD] §5.6; PKG-20261127-181).

A gate returns ``{gate, verdict, value, threshold, interval, evidence_variants, reviewed, n, n_units, why,
choice?, details?}``; ``verdict`` is ``pass`` | ``fail`` | ``not decided`` (an input is missing: a
variant did not run, no counting query in the gate's sets). A quality gate chooses a default; it never
stops the release. ``reviewed`` is False until ``audit-apply`` accepted the judge (kappa ≥ 0.6).

Sets per gate (only sets that count: a set below its minimum, ``counts: false``, is shown in the report
and never enters a gate; the G150 buckets count when complete): record-level gates on QS-G, G-c, QS-Q,
QS-S (nDCG@10, ``primary_ndcg@10``); paper-level gates on G-a, G-b, QS-C (raw), QS-L, QS-U
(Recall@20, ``paper_recall@20``); G-KW2 and G-CC on the human-origin queries (``origin`` human or
citation) of the paper-level sets; the results keep rules on QS-R and G-d. Lexical-vs-dense decisions
(G2, G4) adopt only when the sign of the gain on the human-origin queries agrees with the pooled one
(addendum C-rules PKG-180). Every interval is a paired bootstrap over split units (connected components
of the queries' papers), 2 000 resamples, fixed seed. Ties go to the simpler / cheaper arm.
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
           "ROW_DENSE_MAX_ROWS", "all_gates"]

RECORD_SETS = ("qs-g", "G-c", "qs-q", "qs-s")
PAPER_SETS = ("G-a", "G-b", "qs-c", "qs-l", "qs-u")
RESULT_SETS = ("qs-r", "G-d")
HUMAN_ORIGINS = ("human", "citation")
NDCG = "primary_ndcg@10"
R20 = "paper_recall@20"
HIT5 = "primary_hit@5"
ROW_DENSE_MAX_ROWS = 25_000_000
NOT_DECIDED = "not decided"


@dataclass
class Evidence:
    """Scores and what they mean: ``scored`` ``{variant: {qid: scores}}``, ``qmap`` ``{qid: query}`` (with
    ``_sets``), ``units`` ``{qid: split unit}``, ``counts`` ``{set: counts}``, ``ops`` ``{variant: {status,
    latency}}``, ``reviewed``."""
    scored: dict
    qmap: dict
    units: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    ops: dict = field(default_factory=dict)
    reviewed: bool = False
    census: dict = field(default_factory=dict)
    top10: dict | None = None

    @classmethod
    def load(cls, root: Path, queries: Sequence[dict] | None = None, *, judged=None, links: Iterable = (),
             store=None, runs: dict | None = None, info: dict | None = None) -> "Evidence":
        from .judge import load_all_judgments, load_runs
        from .ladder import RUNS_DIR, load_bench
        from .report import ops_v3, score_runs_v3
        root = Path(root)
        if queries is None or info is None:
            q2, info2 = load_bench(root)
            queries = q2 if queries is None else queries
            info = info2 if info is None else info
        if judged is None:
            judged = load_all_judgments(root / "bench")
        runs = load_runs(root / RUNS_DIR) if runs is None else runs
        meta_p = root / RUNS_DIR / "run-meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        scored = score_runs_v3(runs, queries, judged, store)
        audit = root / "bench" / "audit.json"
        reviewed = bool(json.loads(audit.read_text()).get("reviewed")) if audit.is_file() else False
        return cls(scored=scored, qmap={q["qid"]: q for q in queries},
                   units=unit_components(queries, links), counts={k: v["counts"] for k, v in info["sets"].items()},
                   ops=ops_v3(runs, meta), reviewed=reviewed)

    # --- selections ---------------------------------------------------------------------------------
    def has(self, v: str) -> bool:
        st = (self.ops.get(v) or {}).get("status", "ok")
        return bool(self.scored.get(v)) and st in ("ok", "partial")

    def qids(self, sets: Sequence[str], *, human: bool = False, pred=None) -> set:
        out = set()
        for qid, q in self.qmap.items():
            mem = [s for s in (q.get("_sets") or [q.get("set")]) if s in sets and self.counts.get(s)]
            if not mem:
                continue
            if human and q.get("origin") not in HUMAN_ORIGINS:
                continue
            if pred is not None and not pred(q):
                continue
            out.add(qid)
        return out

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


def _res(gate: str, ev: Evidence, verdict: str, *, value=None, threshold=None, interval=None, variants=(), why="",
         n=None, n_units=None, **extra) -> dict:
    out = {"gate": gate, "verdict": verdict, "value": value, "threshold": threshold, "interval": interval,
           "evidence_variants": list(variants), "reviewed": bool(ev.reviewed), "n": n, "n_units": n_units, "why": why}
    out.update(extra)
    return out


def _iv(c: dict) -> list | None:
    return None if c.get("lo") is None else [c["lo"], c["hi"]]


def _gain(ev: Evidence, gate: str, a: str, b: str, metric: str, qids: set, min_gain: float, *, variants=None,
          threshold_text=None, slices_max_loss: float | None = None, slice_metric: str | None = None) -> dict:
    """``a`` replaces ``b`` when the gain on ``metric`` over ``qids`` is ≥ ``min_gain`` with an interval
    excluding 0 (and, with ``slices_max_loss``, no slice loses more than it)."""
    vs = variants or [a, b]
    if not (ev.has(a) and ev.has(b)):
        return _res(gate, ev, NOT_DECIDED, variants=vs, threshold=threshold_text or min_gain,
                    why=f"{a if not ev.has(a) else b} did not run")
    c = ev.cmp(a, b, metric, qids)
    if not c["n"]:
        return _res(gate, ev, NOT_DECIDED, variants=vs, threshold=threshold_text or min_gain,
                    why="no counting query in the gate's sets")
    ok = c["diff"] >= min_gain - 1e-12 and c["excludes_zero"] and c["lo"] > 0
    why = (f"gain {c['diff']:+.3f} on {metric}" + ("" if c["excludes_zero"] else " (interval includes 0)"))
    losers = {}
    if slices_max_loss is not None:
        for name, sq in sorted(ev.slices(qids).items()):
            s = ev.cmp(a, b, slice_metric or metric, sq)
            if s["n"] and s["diff"] < -slices_max_loss - 1e-12:
                losers[name] = round(s["diff"], 4)
        if losers:
            ok = False
            why += f"; slices losing more than {slices_max_loss}: {losers}"
    return _res(gate, ev, "pass" if ok else "fail", value=c["diff"], threshold=threshold_text or min_gain,
                interval=_iv(c), variants=vs, n=c["n"], n_units=c["n_units"], why=why,
                **({"slice_losses": losers} if slices_max_loss is not None else {}))


def _human_sign(ev: Evidence, a: str, b: str) -> dict:
    """The gain of ``a`` over ``b`` on the human-origin queries: nDCG@10 on record sets, Recall@20 on
    paper sets; ``agrees`` is None when there is none."""
    rec = ev.qids(RECORD_SETS, human=True)
    pap = ev.qids(PAPER_SETS, human=True)
    out = {"record": ev.cmp(a, b, NDCG, rec) if rec else None, "paper": ev.cmp(a, b, R20, pap) if pap else None}
    diffs = [c["diff"] for c in out.values() if c and c["n"]]
    out["agrees"] = None if not diffs else all(d > 0 for d in diffs)
    return out


# --- [FD] G0–G2 ----------------------------------------------------------------------------------

def _type_q(ev, sets, types):
    return ev.qids(sets, pred=lambda q: q.get("type") in types)


def planner_loss(ev: Evidence) -> dict:
    """Step 1 (G-LEX's planner rule, ≤ 1 point): ``bm25`` against ``bm25-raw`` (planner off)."""
    qs = ev.qids(RECORD_SETS + PAPER_SETS + RESULT_SETS)
    if not (ev.has("bm25") and ev.has("bm25-raw")):
        return _res("planner-loss", ev, NOT_DECIDED, variants=["bm25", "bm25-raw"], threshold=-0.01,
                    why="bm25 or bm25-raw did not run")
    c = ev.cmp("bm25", "bm25-raw", "recall_deep", qs)
    if not c["n"]:
        return _res("planner-loss", ev, NOT_DECIDED, variants=["bm25", "bm25-raw"], threshold=-0.01,
                    why="no counting query")
    return _res("planner-loss", ev, "pass" if c["diff"] >= -0.01 else "fail", value=c["diff"], threshold=-0.01,
                interval=_iv(c), variants=["bm25", "bm25-raw"], n=c["n"], n_units=c["n_units"],
                why="Recall@25 of bm25 minus bm25-raw (planner off)")


def g0(ev: Evidence) -> dict:
    qs = _type_q(ev, RECORD_SETS, ("T2",))
    if not ev.has("bm25"):
        return _res("G0", ev, NOT_DECIDED, threshold=0.80, variants=["bm25"], why="bm25 did not run")
    m = ev.mean("bm25", "recall_deep", qs)
    if not m["n"]:
        return _res("G0", ev, NOT_DECIDED, threshold=0.80, variants=["bm25"], why="no counting T2 query")
    return _res("G0", ev, "pass" if m["mean"] >= 0.80 else "fail", value=m["mean"], threshold=0.80,
                interval=[m["lo"], m["hi"]], variants=["bm25"], n=m["n"], n_units=m["n_units"],
                why="BM25 Recall@25 on T2")


def g1(ev: Evidence) -> dict:
    if not ev.has("hybrid"):
        return _res("G1", ev, NOT_DECIDED, threshold={"T2": 0.90, "T3": 0.80}, variants=["hybrid"],
                    why="hybrid did not run")
    m2 = ev.mean("hybrid", "recall_deep", _type_q(ev, RECORD_SETS, ("T2",)))
    m3 = ev.mean("hybrid", "recall_deep", _type_q(ev, RECORD_SETS + RESULT_SETS, ("T3",)))
    if not m2["n"] or not m3["n"]:
        return _res("G1", ev, NOT_DECIDED, threshold={"T2": 0.90, "T3": 0.80}, variants=["hybrid"],
                    why="no counting T2 or T3 query")
    ok = m2["mean"] >= 0.90 and m3["mean"] >= 0.80
    return _res("G1", ev, "pass" if ok else "fail", value={"T2": m2["mean"], "T3": m3["mean"]},
                threshold={"T2": 0.90, "T3": 0.80}, interval={"T2": [m2["lo"], m2["hi"]], "T3": [m3["lo"], m3["hi"]]},
                variants=["hybrid"], n=m2["n"] + m3["n"], why="hybrid Recall@25 on T2 and T3")


def g2(ev: Evidence) -> dict:
    """hybrid vs bm25: + ≥ 3 nDCG@10 or + ≥ 5 Recall@25 (interval excludes 0), pooled over the record
    sets; adopted only when the human-origin sign agrees."""
    vs = ["hybrid", "bm25"]
    if not (ev.has("hybrid") and ev.has("bm25")):
        return _res("G2", ev, NOT_DECIDED, threshold="+0.03 nDCG@10 or +0.05 Recall@25", variants=vs,
                    why="hybrid or bm25 did not run")
    qs = ev.qids(RECORD_SETS)
    nd = ev.cmp("hybrid", "bm25", NDCG, qs)
    rd = ev.cmp("hybrid", "bm25", "recall_deep", qs)
    if not nd["n"]:
        return _res("G2", ev, NOT_DECIDED, threshold="+0.03 nDCG@10 or +0.05 Recall@25", variants=vs,
                    why="no counting record-level query")
    ok = (nd["diff"] >= 0.03 and nd["excludes_zero"] and nd["lo"] > 0) or \
         (rd["n"] and rd["diff"] >= 0.05 and rd["excludes_zero"] and rd["lo"] > 0)
    hs = _human_sign(ev, "hybrid", "bm25")
    rds = "n.a." if rd.get("diff") is None else f"{rd['diff']:+.3f}"
    verdict, why = ("pass" if ok else "fail"), f"nDCG@10 {nd['diff']:+.3f}, Recall@25 {rds}"
    if not ok and not nd["excludes_zero"]:
        why += " (interval includes 0)"
    if ok and hs["agrees"] is None:
        verdict, why = NOT_DECIDED, why + "; no counting human-origin query: the sign could not be confirmed"
    elif ok and not hs["agrees"]:
        neg = any(c and c["n"] and c["diff"] < 0 for c in (hs["record"], hs["paper"]))
        verdict, why = "fail", why + ("; the human-origin sets disagree in sign" if neg
                                      else "; the human-origin sets show no gain (the sign is not confirmed)")
    return _res("G2", ev, verdict, value=nd["diff"], threshold="+0.03 nDCG@10 or +0.05 Recall@25",
                interval=_iv(nd), variants=vs, n=nd["n"], n_units=nd["n_units"], why=why,
                details={"ndcg10": nd, "recall_deep": rd, "human": hs})


# --- bake-off and storage ------------------------------------------------------------------------

def _arm_beats(ev: Evidence, big: str, small: str, min_gain: float) -> tuple[bool, dict]:
    rec, pap = ev.qids(RECORD_SETS), ev.qids(PAPER_SETS)
    c_r = ev.cmp(big, small, NDCG, rec) if rec else {"n": 0}
    c_p = ev.cmp(big, small, R20, pap) if pap else {"n": 0}

    def wins(c):
        return bool(c.get("n")) and c["diff"] >= min_gain - 1e-12 and c["excludes_zero"] and c["lo"] > 0

    def not_lose(c):
        return not c.get("n") or c["diff"] >= 0

    ok = (wins(c_r) and not_lose(c_p)) or (wins(c_p) and not_lose(c_r))
    return ok, {"record_ndcg10": c_r, "paper_recall20": c_p}


def g4(ev: Evidence, local: Sequence[str], hosted: Sequence[str] = (), min_gain: float = 0.05) -> dict:
    """Bake-off selection among local arms (``local`` smallest first): a larger arm replaces the smaller
    one only with a gain ≥ 5 points (nDCG@10 record sets, or Recall@20 paper sets, the other not losing)
    whose interval excludes 0 and whose human-origin sign agrees; hosted arms never change the choice, a
    hosted arm ≥ 5 points ahead of the choice is named in ``hosted_lead``."""
    run = [v for v in local if ev.has(v)]
    if not run:
        return _res("G4", ev, NOT_DECIDED, threshold=min_gain, variants=list(local) + list(hosted),
                    why="no local arm ran", choice=None, hosted_lead=[])
    chosen, steps = run[0], []
    for big in run[1:]:
        ok, det = _arm_beats(ev, big, chosen, min_gain)
        hs = _human_sign(ev, big, chosen)
        if ok and hs["agrees"] is False:
            ok = False
        steps.append({"larger": big, "smaller": chosen, "replaces": ok, **det, "human_agrees": hs["agrees"]})
        if ok:
            chosen = big
    lead = []
    for h in hosted:
        if ev.has(h):
            ok, det = _arm_beats(ev, h, chosen, min_gain)
            if ok:
                d = [c["diff"] for c in det.values() if c.get("n")]
                lead.append({"arm": h, "points": round(100 * max(d), 1), **det})
    return _res("G4", ev, "pass", value=chosen, threshold=min_gain, variants=list(local) + list(hosted),
                why=("the smallest local arm stays" if chosen == run[0] else f"{chosen} replaces the smaller arm(s)"),
                choice=chosen, comparisons=steps, hosted_lead=lead, n=None)


def storage_form(ev: Evidence, full: str, forms: Sequence[str], max_loss: float = 0.01) -> dict:
    """The smallest stored form whose pooled nDCG@10 is within 1 point of the full form (point estimate)."""
    qs = ev.qids(RECORD_SETS + PAPER_SETS)

    def size(name: str) -> tuple:
        int8 = name.endswith("@int8")
        dims = int(name.rsplit("@", 1)[1]) if "@" in name and not int8 else 10 ** 6
        return (dims * (1 if int8 else 2), name)

    rows = []
    choice = full
    if not ev.has(full):
        return _res("storage-form", ev, NOT_DECIDED, threshold=-max_loss, variants=[full, *forms],
                    why=f"{full} did not run", choice=None)
    for f in sorted([x for x in forms if ev.has(x)], key=size):
        c = ev.cmp(f, full, "primary_ndcg@10", qs)
        rows.append({"form": f, "diff": c["diff"], "interval": _iv(c), "n": c["n"]})
        if c["n"] and c["diff"] >= -max_loss and choice == full:
            choice = f
    if not any(r["n"] for r in rows):
        return _res("storage-form", ev, NOT_DECIDED, threshold=-max_loss, variants=[full, *forms],
                    why="no derived form scored on a counting query", choice=full, forms=rows)
    return _res("storage-form", ev, "pass", value=choice, threshold=-max_loss, variants=[full, *forms],
                why="the smallest form within 1 point of the full form", choice=choice, forms=rows)


def header(ev: Evidence) -> dict:
    """C31: ``hdr`` stays unless ``hdr_llm`` adds ≥ 3 nDCG@10 (interval excludes 0) or cuts the top-20
    failure rate on QS-Q by ≥ 20 % relative."""
    g = _gain(ev, "header", "hdr_llm", "hdr", NDCG, ev.qids(RECORD_SETS), 0.03,
              threshold_text="+0.03 nDCG@10 or -20 % fail@20 on QS-Q")
    if g["verdict"] == NOT_DECIDED:
        g["choice"] = "hdr"
        return g
    qq = ev.qids(("qs-q",))
    f_new = ev.mean("hdr_llm", "fail@20", qq)
    f_old = ev.mean("hdr", "fail@20", qq)
    cut = None
    if f_new["n"] and f_old["n"] and f_old["mean"]:
        cut = 1 - f_new["mean"] / f_old["mean"]
        if cut >= 0.20 and g["verdict"] != "pass":
            g.update(verdict="pass", why=g["why"] + f"; fail@20 on QS-Q cut by {cut:.0%}")
    g["fail20_cut_qsq"] = cut
    g["choice"] = "hdr_llm" if g["verdict"] == "pass" else "hdr"
    if ev.has("nohdr"):
        g["nohdr_vs_hdr"] = ev.cmp("nohdr", "hdr", NDCG, ev.qids(RECORD_SETS))
    return g


def g_ann2(ev: Evidence, types: Sequence[str], max_diff: float = 0.01) -> dict:
    """G-ANN2: ``dense-ann-<type>`` within 1 nDCG@10 point of ``dense-exact``; the choice is the passing
    type with the lowest p95 (dense stage + embed), ties in the order binary, ivfpq, hnsw."""
    qs = ev.qids(RECORD_SETS + PAPER_SETS)
    rows, ok = [], []
    if not ev.has("dense-exact"):
        return _res("G-ANN2", ev, NOT_DECIDED, threshold=max_diff, variants=["dense-exact"], why="dense-exact did not run",
                    choice=None)
    order = {t: i for i, t in enumerate(("binary", "ivfpq", "hnsw"))}
    for t in types:
        v = f"dense-ann-{t}"
        if not ev.has(v):
            rows.append({"type": t, "verdict": NOT_DECIDED})
            continue
        c = ev.cmp(v, "dense-exact", NDCG, qs)
        p95 = ((ev.ops.get(v) or {}).get("latency") or {}).get("total", {}).get("p95")
        good = bool(c["n"]) and abs(c["diff"]) < max_diff
        rows.append({"type": t, "diff": c["diff"], "interval": _iv(c), "n": c["n"], "p95_ms": p95,
                     "verdict": "pass" if good else ("fail" if c["n"] else NOT_DECIDED)})
        if good:
            ok.append((p95 if p95 is not None else float("inf"), order.get(t, 9), t))
    choice = min(ok)[2] if ok else None
    verdict = "pass" if ok else ("fail" if any(r["verdict"] == "fail" for r in rows) else NOT_DECIDED)
    return _res("G-ANN2", ev, verdict, value=choice, threshold=max_diff, variants=["dense-exact"] +
                [f"dense-ann-{t}" for t in types], why="|nDCG@10(ann) - nDCG@10(exact)| < 0.01; lowest p95 wins",
                choice=choice, types=rows)


# --- keep rules ----------------------------------------------------------------------------------

def _base_of(ev: Evidence, v: str) -> str:
    """The variant a step-6..9 variant is compared with: the step's base (``hybrid`` or what was adopted);
    the runner names it in ``ops[v]['baseline']`` when set, else ``hybrid`` / ``bm25``."""
    b = (ev.ops.get(v) or {}).get("baseline")
    if b:
        return b
    return "hybrid" if ev.has("hybrid") else "bm25"


def keep_section(ev: Evidence) -> dict:
    qs = ev.qids(RECORD_SETS + PAPER_SETS, pred=lambda q: q.get("type") == "T5" or q.get("target") == "section")
    g = _gain(ev, "keep-section", "+section", _base_of(ev, "+section"), NDCG, qs, 0.03,
              threshold_text="+0.03 nDCG@10 on section-target queries, no slice loses > 0.01")
    if g["verdict"] == "pass":
        allq = ev.qids(RECORD_SETS + PAPER_SETS)
        lose = {n: round(c["diff"], 4) for n, sq in ev.slices(allq).items()
                for c in [ev.cmp("+section", _base_of(ev, "+section"), NDCG, sq)] if c["n"] and c["diff"] < -0.01}
        if lose:
            g.update(verdict="fail", why=g["why"] + f"; slices losing > 0.01: {lose}")
    return g


def keep_context(ev: Evidence) -> dict:
    qs = ev.qids(RECORD_SETS + RESULT_SETS, pred=lambda q: q.get("type") in ("T3", "T4")
                 or q.get("target") in ("table", "figure", "result"))
    return _gain(ev, "keep-context (G7)", "+context", _base_of(ev, "+context"), HIT5, qs, 0.05,
                 threshold_text="+0.05 hit@5 on table + figure queries, no slice loses > 0.01", slices_max_loss=0.01)


def _results_gain(ev: Evidence, gate: str, v: str) -> dict:
    qs = ev.qids(RESULT_SETS + RECORD_SETS, pred=lambda q: q.get("type") == "T3" or q.get("target") == "result")
    a = _gain(ev, gate, v, _base_of(ev, v), HIT5, qs, 0.05, threshold_text="+0.05 hit@5 or number-hit@5")
    if a["verdict"] != "fail":
        return a
    b = _gain(ev, gate, v, _base_of(ev, v), "number_hit@5_shown", qs, 0.05,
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
    return _gain(ev, "keep-card0", "+card0", _base_of(ev, "+card0"), R20, ev.qids(PAPER_SETS), 0.03,
                 threshold_text="+0.03 Recall@20 on paper-level sets, no slice loses > 0.01", slices_max_loss=0.01)


def g_cc(ev: Evidence) -> dict:
    """G-CC: + ≥ 3 Recall@20 on the human-origin paper-level sets under the hold-out (the runner passes
    each query's ``exclude``)."""
    return _gain(ev, "G-CC", "+cited", _base_of(ev, "+cited"), R20, ev.qids(PAPER_SETS, human=True), 0.03,
                 threshold_text="+0.03 Recall@20 on human-origin paper-level sets")


def g_kw2(ev: Evidence, v: str) -> dict:
    """G-KW2: ``+card1`` / ``+facet`` stay only with + ≥ 3 points on the human-origin paper-level sets, no
    slice losing more than 2 (the facet-query branch needs a facet query set, which does not exist)."""
    return _gain(ev, f"G-KW2 {v}", v, _base_of(ev, v), R20, ev.qids(PAPER_SETS, human=True), 0.03,
                 threshold_text="+0.03 Recall@20 on human-origin paper-level sets, no slice loses > 0.02",
                 slices_max_loss=0.02)


def agg_default(ev: Evidence) -> dict:
    """S-A: ``sum3`` replaces ``max`` with + ≥ 2 Recall@20 on paper-level sets (interval excludes 0) and
    paper nDCG@10 not losing."""
    g = _gain(ev, "aggregation", "agg-sum3", _base_of(ev, "agg-sum3"), R20, ev.qids(PAPER_SETS), 0.02,
              threshold_text="+0.02 Recall@20 on paper-level sets; nDCG@10 not losing")
    if g["verdict"] == "pass":
        c = ev.cmp("agg-sum3", _base_of(ev, "agg-sum3"), "paper_ndcg@10", ev.qids(PAPER_SETS))
        if c["n"] and c["diff"] < 0:
            g.update(verdict="fail", why=g["why"] + "; paper nDCG@10 loses")
    g["choice"] = "sum3" if g["verdict"] == "pass" else "max"
    return g


def _rr_cost(name: str) -> tuple:
    model, _, pool = name.removeprefix("rerank-").rpartition("@")
    size = 0.0
    for tok in model.replace("-", " ").split():
        if tok.endswith("b"):
            try:
                size = float(tok[:-1])
            except ValueError:
                pass
    return (size, int(pool) if pool.isdigit() else 0, name)


def g_rr(ev: Evidence, arms: Sequence[str], min_gain: float = 0.03) -> dict:
    """G-RR: each rerank arm × pool against ``R-0`` (+ ≥ 3 nDCG@10 pooled, interval excludes 0); the
    cheapest passing arm (smaller model, then smaller pool) wins; none → no rerank."""
    qs = ev.qids(RECORD_SETS + PAPER_SETS)
    rows = []
    for a in arms:
        g = _gain(ev, f"G-RR {a}", a, "R-0", NDCG, qs, min_gain)
        p95 = ((ev.ops.get(a) or {}).get("latency") or {}).get("rerank", {}).get("p95")
        rows.append({"arm": a, "verdict": g["verdict"], "diff": g["value"], "interval": g["interval"], "n": g["n"],
                     "rerank_p95_ms": p95, "why": g["why"]})
    passing = sorted((_rr_cost(r["arm"]) for r in rows if r["verdict"] == "pass"))
    choice = passing[0][2] if passing else None
    verdict = "pass" if choice else ("fail" if any(r["verdict"] == "fail" for r in rows) else NOT_DECIDED)
    return _res("G-RR", ev, verdict, value=choice, threshold=min_gain, variants=["R-0", *arms],
                why="cheapest passing arm" if choice else "no arm passes: no rerank", choice=choice, arms=rows)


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
    out = [planner_loss(ev), g0(ev), g1(ev), g2(ev), g4r,
           storage_form(ev, full, [v["name"] for v in s2 if v.get("derived_from") == full]),
           header(ev), g_ann2(ev, [n.removeprefix("dense-ann-") for n in names(4) if n.startswith("dense-ann-")]),
           keep_section(ev), keep_context(ev), keep_row_bm25(ev), keep_row_dense(ev), keep_card0(ev), g_cc(ev),
           g_kw2(ev, "+card1"), g_kw2(ev, "+facet"), agg_default(ev),
           g_rr(ev, [n for n in names(10) if n.startswith("rerank-")])]
    return out
