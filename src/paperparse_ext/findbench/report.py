"""findbench report: metric tables per type, per-variant operations, gates (design §5.6), the
reranker comparison (§4.1) and the validity section. Markdown + JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .judge import load_judgments, load_runs
from .metrics import aggregate, compare, overlap_band, record_grade, score_query

__all__ = ["score_runs", "build_report", "render_md", "write_report", "derive_rerank", "TYPES"]

TYPES = tuple(f"T{i}" for i in range(1, 9))
FAMILIES = ("primary_hit@1", "primary_hit@5", "primary_mrr", "primary_ndcg@10", "recall_deep",
            "judged_hit@5", "section_hit@5")
T8_VARIANTS = ("hybrid-t8-raw", "hybrid", "hybrid-t8-oracle")
NDCG = "primary_ndcg@10"
MIN_REVIEWED = 35
NEMO, COHERE = "hybrid-rerank", "hybrid-rerank-cohere"


def score_runs(runs: dict[str, dict[str, dict]], queries: Sequence[dict], judged: dict, store=None) -> dict:
    """``{variant: {qid: scores}}``. The ideal DCG of a query is the same for every variant: it uses
    the grades of all records any variant returned for it (plus gold and judged records)."""
    qmap = {q["qid"]: q for q in queries if q.get("status") != "dropped"}
    bodies: dict[str, str | None] = {}

    def body_of(cid: str):
        if store is None:
            return None
        if cid not in bodies:
            c = store.get_chunk(cid)
            bodies[cid] = c.get("body") if c else None
        return bodies[cid]

    known: dict[str, dict[str, int]] = {}
    known_p: dict[str, dict[str, int]] = {}
    for lines in runs.values():
        for qid, line in lines.items():
            q = qmap.get(qid)
            if q is None:
                continue
            jq = judged.get(qid, {})
            kq = known.setdefault(qid, {})
            kp = known_p.setdefault(qid, {})
            gp = set((q.get("gold") or {}).get("paper_ids") or [])
            for h in line["hits"]:
                g = record_grade(q, h, jq)
                kq[h["chunk_id"]] = max(kq.get(h["chunk_id"], 0), g)
                pg = 2 if h["paper_id"] in gp else int(jq.get(h["chunk_id"], 0))
                kp[h["paper_id"]] = max(kp.get(h["paper_id"], 0), pg)
    out: dict[str, dict[str, dict]] = {}
    for v, lines in runs.items():
        for qid, line in lines.items():
            q = qmap.get(qid)
            if q is None:
                continue
            s = score_query(q, line["hits"], judged.get(qid, {}), known=known.get(qid), known_papers=known_p.get(qid),
                            body_of=body_of if q.get("type") == "T3" else None)
            s["latency_ms"] = line.get("latency_ms")
            s["mode"] = line.get("mode")
            out.setdefault(v, {})[qid] = s
    return out


def _pct(vals, p):
    vals = [float(x) for x in vals if x is not None]
    return float(np.percentile(vals, p)) if vals else None


def _ops(variant: str, scores: dict, meta: dict) -> dict:
    vm = (meta.get("variants") or {}).get(variant, {})
    lat = [s.get("latency_ms") for s in scores.values()]
    modes: dict[str, int] = {}
    for s in scores.values():
        modes[s.get("mode")] = modes.get(s.get("mode"), 0) + 1
    n_done = vm.get("n_done", len(scores))
    cost = vm.get("cost_usd")
    return {"status": vm.get("status", "ok" if scores else "absent"), "n_scored": len(scores), "n_done": n_done,
            "reason": vm.get("reason"), "median_latency_ms": _pct(lat, 50), "p90_latency_ms": _pct(lat, 90),
            "cost_usd": cost, "cost_per_query": (cost / n_done) if (cost is not None and n_done) else None,
            "modes": modes, "rerank_model": vm.get("rerank_model"), "input": vm.get("input")}


def _usable(v: str, scored: dict, ops: dict) -> bool:
    return v in scored and bool(scored[v]) and ops.get(v, {}).get("status") != "unavailable"


def _partial_note(vs: Sequence[str], ops: dict, n: int | None) -> str | None:
    if any(ops.get(v, {}).get("status") == "partial" for v in vs):
        return f"partial, n = {n}"
    return None


def _type_mean(scores: dict, qmap: dict, t: str, metric: str):
    vals = [s[metric] for qid, s in scores.items() if qmap[qid].get("type") == t and metric in s]
    return (float(np.mean(vals)), len(vals)) if vals else (None, 0)


def _gates(scored: dict, ops: dict, qmap: dict) -> dict:
    g: dict[str, dict] = {}

    def na(why):
        return {"result": "n.a.", "why": why}

    # G0
    if _usable("bm25", scored, ops):
        m, n = _type_mean(scored["bm25"], qmap, "T2", "recall_deep")
        g["G0"] = na("no T2 queries") if m is None else {
            "result": "pass" if m >= 0.80 else "fail", "bm25_T2_recall_deep": m, "n": n,
            "note": _partial_note(["bm25"], ops, n)}
    else:
        g["G0"] = na("bm25 absent or unavailable")
    # G1
    if _usable("hybrid", scored, ops):
        m2, n2 = _type_mean(scored["hybrid"], qmap, "T2", "recall_deep")
        m3, n3 = _type_mean(scored["hybrid"], qmap, "T3", "recall_deep")
        if m2 is None or m3 is None:
            g["G1"] = na("no T2 or no T3 queries")
        else:
            g["G1"] = {"result": "pass" if (m2 >= 0.90 and m3 >= 0.80) else "fail", "hybrid_T2_recall_deep": m2,
                       "n_T2": n2, "hybrid_T3_recall_deep": m3, "n_T3": n3,
                       "note": _partial_note(["hybrid"], ops, n2 + n3)}
    else:
        g["G1"] = na("hybrid absent or unavailable")
    # G2
    if _usable("hybrid", scored, ops) and _usable("bm25", scored, ops):
        a, b = scored["hybrid"], scored["bm25"]
        nd = compare(a, b, NDCG)
        rd = compare(a, b, "recall_deep")
        t8 = compare(a, b, NDCG, qids=[q for q in qmap if qmap[q].get("type") == "T8"])
        ok = ((nd["n"] and nd["diff"] >= 0.03 and nd["excludes_zero"])
              or (rd["n"] and rd["diff"] >= 0.05 and rd["excludes_zero"])
              or (t8["n"] and t8["diff"] >= 0.08 and t8["excludes_zero"] and nd["diff"] >= 0))
        g["G2"] = na("no shared queries") if not nd["n"] else {
            "result": "pass" if ok else "fail", "ndcg10": nd, "recall_deep": rd, "T8_ndcg10": t8,
            "note": _partial_note(["hybrid", "bm25"], ops, nd["n"])}
    else:
        g["G2"] = na("hybrid or bm25 absent or unavailable")
    # G3 (Nemotron, Cohere)
    for label, v in (("G3-nemotron", NEMO), ("G3-cohere", COHERE)):
        if _usable(v, scored, ops) and _usable("hybrid", scored, ops):
            c = compare(scored[v], scored["hybrid"], NDCG)
            if not c["n"]:
                g[label] = na("no shared queries")
                g[label]["variant"] = v
                continue
            lat = ops[v]["median_latency_ms"]
            cpq = ops[v]["cost_per_query"] or 0.0
            ok = c["diff"] >= 0.03 and c["excludes_zero"] and lat is not None and lat <= 2000 and cpq <= 0.005
            g[label] = {"result": "pass" if ok else "fail", "variant": v, "ndcg10_vs_hybrid": c,
                        "median_latency_ms": lat, "cost_per_query": cpq,
                        "note": _partial_note([v, "hybrid"], ops, c["n"])}
        else:
            g[label] = na(f"{v} or hybrid absent or unavailable")
            g[label]["variant"] = v
    return g


def derive_rerank(gates: dict, cmp_vs_hybrid: dict, form_diffs: dict) -> dict:
    """The three derived lines of note 7, by these rules only.

    ``cmp_vs_hybrid``: ``{variant: compare(variant, hybrid)}`` for Nemotron and Cohere;
    ``form_diffs``: ``{"labelled": compare(..), "alex": compare(..)}`` against ``plain``."""
    nemo_ok = gates.get("G3-nemotron", {}).get("result") == "pass"
    coh_ok = gates.get("G3-cohere", {}).get("result") == "pass"
    default = NEMO if nemo_ok else (COHERE if coh_ok else None)
    fallback = None
    if default is not None:
        other = COHERE if default == NEMO else NEMO
        c = cmp_vs_hybrid.get(other)
        if c and c.get("n") and c["hi"] is not None and not (c["hi"] < 0):
            fallback = other
    best, best_d = "plain", None
    for form in ("labelled", "alex"):
        c = form_diffs.get(form)
        if c and c.get("n") and c["diff"] >= 0.03 and c["excludes_zero"] and (best_d is None or c["diff"] > best_d):
            best, best_d = form, c["diff"]
    names = {NEMO: "nemotron", COHERE: "cohere", None: "none"}
    return {"default": names[default], "default_variant": default, "fallback": names[fallback],
            "fallback_variant": fallback, "input_form": best}


def _splits(scored: dict, qmap: dict) -> dict:
    out: dict = {}
    for v, sc in scored.items():
        bands: dict[str, list] = {}
        aspects: dict[str, list] = {}
        for qid, s in sc.items():
            q = qmap[qid]
            if q.get("type") not in ("T1", "T2"):
                continue
            b = overlap_band(q.get("overlap"))
            if b:
                bands.setdefault(b, []).append(s)
            aspects.setdefault(q.get("aspect") or "none", []).append(s)

        def agg(rows):
            return {"n": len(rows), "primary_hit@5": float(np.mean([r["primary_hit@5"] for r in rows])),
                    NDCG: float(np.mean([r[NDCG] for r in rows]))}
        out[v] = {"overlap": {k: agg(r) for k, r in sorted(bands.items())},
                  "aspect": {k: agg(r) for k, r in sorted(aspects.items())}}
    return out


def build_report(runs: dict, queries: Sequence[dict], judged: dict, *, meta: dict | None = None, store=None,
                 n_flags: int | None = None, kappa: dict | None = None, label: str = "report") -> dict:
    meta = meta or {}
    qmap = {q["qid"]: q for q in queries if q.get("status") != "dropped"}
    scored = score_runs(runs, queries, judged, store)
    order = list(meta.get("variants") or {})
    for v in sorted(scored):
        if v not in order:
            order.append(v)
    ops = {v: _ops(v, scored.get(v, {}), meta) for v in order}
    tables = {}
    for fam in FAMILIES:
        rows = {}
        for v in order:
            agg = aggregate(scored.get(v, {}).values()) if scored.get(v) else {}
            rows[v] = {c: (agg.get(c, {}) or {}).get(fam) for c in (*TYPES, "pooled")}
            rows[v]["n"] = {c: (agg.get(c, {}) or {}).get("n", 0) for c in (*TYPES, "pooled")}
            if fam == "primary_hit@5" and "T3" in agg:
                rows[v]["T3_number"] = {"hit@5": agg["T3"].get("primary_hit@5"),
                                        "shown": agg["T3"].get("number_hit@5_shown"),
                                        "body": agg["T3"].get("number_hit@5_body")}
        tables[fam] = rows
    t8 = {}
    for m in ("primary_hit@5", NDCG, "recall_deep"):
        row = {}
        for v in T8_VARIANTS:
            row[v] = _type_mean(scored.get(v, {}), qmap, "T8", m)[0] if v in scored else None
        o = row.get("hybrid-t8-oracle")
        row["loss_vs_oracle"] = {v: (None if o is None or row[v] is None else o - row[v])
                                 for v in ("hybrid-t8-raw", "hybrid")}
        t8[m] = row
    gates = _gates(scored, ops, qmap)

    def cmpv(a, b):
        if _usable(a, scored, ops) and _usable(b, scored, ops):
            return compare(scored[a], scored[b], NDCG)
        return None
    comparisons = {"hybrid-rerank - hybrid-rerank-cohere": cmpv(NEMO, COHERE),
                   "hybrid-rerank-labelled - hybrid-rerank": cmpv("hybrid-rerank-labelled", NEMO),
                   "hybrid-rerank-alex - hybrid-rerank": cmpv("hybrid-rerank-alex", NEMO)}
    vs_h = {NEMO: cmpv(NEMO, "hybrid"), COHERE: cmpv(COHERE, "hybrid")}
    derived = derive_rerank(gates, vs_h, {"labelled": comparisons["hybrid-rerank-labelled - hybrid-rerank"],
                                          "alex": comparisons["hybrid-rerank-alex - hybrid-rerank"]})
    status_counts: dict[str, int] = {}
    for q in queries:
        status_counts[q.get("status", "auto")] = status_counts.get(q.get("status", "auto"), 0) + 1
    too_easy = []
    if scored.get("bm25"):
        for t in TYPES:
            m, n = _type_mean(scored["bm25"], qmap, t, "primary_hit@1")
            if m is not None and m > 0.90:
                too_easy.append({"type": t, "bm25_hit@1": m, "n": n})
    reviewed = status_counts.get("accepted", 0) + status_counts.get("fixed", 0)
    validity = {"status_counts": status_counts, "too_easy": too_easy, "flags": n_flags,
                "kappa": kappa, "reviewed": reviewed, "unreviewed": reviewed < MIN_REVIEWED}
    return {"schema": "findbench-report/1", "label": label, "variants": order, "ops": ops, "tables": tables,
            "t8": t8, "gates": gates, "rerank": {"comparisons": comparisons, "vs_hybrid": vs_h, **derived},
            "splits": _splits(scored, qmap), "validity": validity,
            "run_meta": {k: meta.get(k) for k in ("variants_sha256", "queries_sha256", "db", "counts", "started",
                                                   "ended", "cost_usd")}}


def _f(x, nd=3):
    return "–" if x is None else f"{x:.{nd}f}"


def _cmp_s(c):
    if not c or not c.get("n"):
        return "n.a."
    return f"{c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}], n = {c['n']}"


def render_md(r: dict) -> str:
    L = [f"# findbench report: {r['label']}", ""]
    rm = r["run_meta"]
    L += [f"db `{rm.get('db')}`; queries sha256 `{(rm.get('queries_sha256') or '')[:12]}`; variants sha256 "
          f"`{(rm.get('variants_sha256') or '')[:12]}`; run {rm.get('started')} – {rm.get('ended')}; "
          f"cost ${_f(rm.get('cost_usd'), 4)}", ""]
    for fam, rows in r["tables"].items():
        L += [f"## {fam}", "", "| variant | " + " | ".join(TYPES) + " | pooled |",
              "|---|" + "---|" * (len(TYPES) + 1)]
        for v, row in rows.items():
            cells = []
            for c in (*TYPES, "pooled"):
                if fam == "primary_hit@5" and c == "T3" and "T3_number" in row:
                    t = row["T3_number"]
                    cells.append(f"{_f(t['hit@5'])} / {_f(t['shown'])} / {_f(t['body'])}")
                else:
                    cells.append(_f(row.get(c)))
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        if fam == "primary_hit@5":
            L += ["", "T3 cell: table hit@5 / number-hit@5 shown / number-hit@5 body."]
        L.append("")
    L += ["## T8: query variants", "", "| metric | raw_tail | distilled (hybrid) | oracle | loss raw | loss distilled |",
          "|---|---|---|---|---|---|"]
    for m, row in r["t8"].items():
        lo = row["loss_vs_oracle"]
        L.append(f"| {m} | {_f(row['hybrid-t8-raw'])} | {_f(row['hybrid'])} | {_f(row['hybrid-t8-oracle'])} | "
                 f"{_f(lo['hybrid-t8-raw'])} | {_f(lo['hybrid'])} |")
    L += ["", "## Variants", "", "| variant | status | scored | median ms | p90 ms | $/query | modes | reason |",
          "|---|---|---|---|---|---|---|---|"]
    for v, o in r["ops"].items():
        modes = ", ".join(f"{k}: {n}" for k, n in sorted(o["modes"].items(), key=lambda x: str(x[0])))
        L.append(f"| {v} | {o['status']} | {o['n_scored']} | {_f(o['median_latency_ms'], 0)} | "
                 f"{_f(o['p90_latency_ms'], 0)} | {_f(o['cost_per_query'], 5)} | {modes} | {o['reason'] or ''} |")
    L += ["", "## Gates", ""]
    for name, g in r["gates"].items():
        detail = {k: v for k, v in g.items() if k not in ("result", "note")}
        parts = []
        for k, v in detail.items():
            if isinstance(v, dict) and "diff" in v:
                parts.append(f"{k} {_cmp_s(v)}")
            elif isinstance(v, float):
                parts.append(f"{k} {_f(v)}")
            else:
                parts.append(f"{k} {v}")
        note = f" ({g['note']})" if g.get("note") else ""
        L.append(f"- **{name}**: {g['result']}{note} — " + "; ".join(parts))
    rr = r["rerank"]
    L += ["", "## Rerank comparison (pooled nDCG@10, paired bootstrap)", ""]
    for k, c in rr["comparisons"].items():
        L.append(f"- {k}: {_cmp_s(c)}")
    for k, c in rr["vs_hybrid"].items():
        L.append(f"- {k} - hybrid: {_cmp_s(c)}")
    L += [f"- **default**: {rr['default']}", f"- **fallback**: {rr['fallback']}",
          f"- **input form**: {rr['input_form']}", ""]
    L += ["## T1/T2 splits (primary hit@5 / nDCG@10)", ""]
    for v, sp in r["splits"].items():
        parts = [f"overlap {k}: {_f(a['primary_hit@5'])} / {_f(a[NDCG])} (n = {a['n']})" for k, a in sp["overlap"].items()]
        parts += [f"aspect {k}: {_f(a['primary_hit@5'])} / {_f(a[NDCG])} (n = {a['n']})" for k, a in sp["aspect"].items()]
        if parts:
            L.append(f"- {v}: " + "; ".join(parts))
    va = r["validity"]
    L += ["", "## Validity", "",
          "- queries by status: " + ", ".join(f"{k} {n}" for k, n in sorted(va["status_counts"].items())),
          "- too easy (bm25 hit@1 > 0.90): " + (", ".join(f"{t['type']} ({_f(t['bm25_hit@1'])}, n = {t['n']})"
                                                       for t in va["too_easy"]) or "none"),
          f"- flags: {'n.a.' if va['flags'] is None else va['flags']}",
          "- judge agreement (kappa): " + ("n.a." if not va["kappa"] or va["kappa"].get("kappa") is None
                                           else f"{va['kappa']['kappa']:.3f} (n = {va['kappa']['n']})")]
    if va["unreviewed"]:
        L.append(f"- unreviewed ({va['reviewed']} queries accepted or fixed; {MIN_REVIEWED} needed)")
    else:
        L.append(f"- reviewed: {va['reviewed']} queries accepted or fixed")
    return "\n".join(L) + "\n"


def write_report(report: dict, out: Path) -> tuple[Path, Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    label = report["label"]
    md, js = out / f"{label}.md", out / f"{label}.json"
    md.write_text(render_md(report), encoding="utf-8")
    js.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return md, js


def load_all(runs_dir: Path, judgments: Path | None):
    return load_runs(runs_dir), load_judgments(judgments)
