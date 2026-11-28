"""findbench report: metric tables per type, per-variant operations, gates (design §5.6), the
reranker comparison (§4.1) and the validity section. Markdown + JSON.

PKG-20261127-181 (the ``bench`` stage): ``score_runs_v3`` adds Recall@100, Recall@pool, Recall@20 of papers
and the top-20 failure to each score; ``build_bench_report`` / ``render_bench_md``: the gate table first
(every gate with its verdict and evidence, labelled "unreviewed" until ``audit-apply`` accepted the judge),
then the held-out summary when ``bench/sets/split.json`` exists, one section per ladder step (every rung
with intervals over split units, per set, per lexical-ease band and per BM25 rank of the gold), the G150
table on its own, the latency table (p50 / p95 per stage), the bake-off table, skipped sets and steps,
and "added sets" (``add-set``). ``write_audit_sheets``: ``bench/gold/audit-pools.tsv`` (30 seeded G150
queries with their judged pools) and ``bench/gold/agreement.tsv`` (30 judged pairs); a sheet holding any
filled verdict is never overwritten (the new one goes to ``<name>.new.tsv``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .judge import SHEET_CHARS, load_judgments, load_runs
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


# --- PKG-20261127-181: the bench report -------------------------------------------------------------

STAGE_KEYS = ("planner", "fts", "embed", "dense", "rescore", "lists", "fusion", "rerank", "other", "total")
EASE_BANDS = ("<0.2", "0.2-0.4", ">0.4")
RANK_BANDS = ("1", "2-10", "11-100", ">100 / absent")
AUDIT_POOLS, AGREEMENT = "audit-pools.tsv", "agreement.tsv"
AUDIT_COLUMNS = ("qid", "query_sha256", "chunk_id", "query", "text", "human_grade")
AUDIT_N = 30


def _q_in_space(q: dict, line: dict) -> dict:
    """The query as the line's chunking sees it: a chunk / db variant's line carries its mapped gold records."""
    if "gold_chunk_ids" not in line:
        return q
    return {**q, "gold": {**(q.get("gold") or {}), "chunk_ids": list(line["gold_chunk_ids"])}}


def score_runs_v3(runs: dict, queries: Sequence[dict], judged: dict, store=None) -> dict:
    """Per-query scores of v3 run lines: ``score_query`` (the ideal DCG shared by every variant of the same
    chunking, ``space``) plus ``recall@100``, ``recall@pool`` (the fused units against ``gold_units``; the
    denominator uses the requested pool size), ``paper_recall@20`` (relevant papers the same for every
    variant) and ``fail@20``."""
    from .metrics import fail_at_20, paper_recall_at, recall_at
    qmap = {q["qid"]: q for q in queries if q.get("status") != "dropped"}
    bodies: dict = {}

    def body_of(cid):
        if store is None:
            return None
        if cid not in bodies:
            c = store.get_chunk(cid)
            bodies[cid] = c.get("body") if c else None
        return bodies[cid]

    known: dict = {}
    known_p: dict = {}
    rel: dict[str, set] = {}
    for v, lines in runs.items():
        for qid, line in lines.items():
            q = qmap.get(qid)
            if q is None:
                continue
            qe = _q_in_space(q, line)
            sp = line.get("space") or "default"
            jq = judged.get(qid, {})
            kq = known.setdefault((qid, sp), {})
            kp = known_p.setdefault(qid, {})
            gp = set((q.get("gold") or {}).get("paper_ids") or [])
            for h in line["hits"]:
                g = record_grade(qe, h, jq)
                kq[h["chunk_id"]] = max(kq.get(h["chunk_id"], 0), g)
                pg = 2 if h["paper_id"] in gp else int(jq.get(h["chunk_id"], 0))
                kp[h["paper_id"]] = max(kp.get(h["paper_id"], 0), pg)
                if int(jq.get(h.get("chunk_id"), 0)) >= 2:
                    rel.setdefault(qid, set()).add(h.get("paper_id"))
    out: dict = {}
    for v, lines in runs.items():
        for qid, line in lines.items():
            q = qmap.get(qid)
            if q is None:
                continue
            qe = _q_in_space(q, line)
            jq = judged.get(qid, {})
            s = score_query(qe, line["hits"], jq, known=known.get((qid, line.get("space") or "default")),
                            known_papers=known_p.get(qid), body_of=body_of if q.get("type") == "T3" else None)
            s["latency_ms"] = line.get("latency_ms")
            s["mode"] = line.get("mode")
            pool, gold = line.get("pool") or [], line.get("gold_units") or []
            size = int(line.get("pool_size") or max(1, len(pool)))
            s["recall@100"] = recall_at(pool, gold, 100) if "pool" in line else None
            s["recall@pool"] = recall_at(pool, gold, size) if "pool" in line else None
            s["paper_recall@20"] = paper_recall_at(q, line["hits"], 20, jq, relevant=rel.get(qid, set()))
            s["fail@20"] = fail_at_20(qe, line["hits"], jq)
            s["timings"] = line.get("timings")
            out.setdefault(v, {})[qid] = s
    return out


def ops_v3(runs: dict, meta: dict) -> dict:
    """``{variant: {status, reason, baseline, step, n, embedder, rerank, latency: {stage: {p50, p95}}}}``."""
    out = {}
    names = list(dict.fromkeys(list((meta.get("variants") or {})) + sorted(runs)))
    for v in names:
        vm = (meta.get("variants") or {}).get(v) or {}
        lines = list((runs.get(v) or {}).values())
        lat: dict = {}
        for key in STAGE_KEYS:
            vals = [((ln.get("timings") or {}).get(key)) for ln in lines]
            if key == "total":
                vals = [ln.get("latency_ms") for ln in lines]
            vals = [float(x) for x in vals if isinstance(x, (int, float))]
            if vals:
                lat[key] = {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95))}
        out[v] = {"status": vm.get("status", "ok" if lines else "absent"), "reason": vm.get("reason"),
                  "baseline": vm.get("baseline"), "step": vm.get("step"), "n": len(lines),
                  "n_planned": vm.get("n_planned"), "embedder": vm.get("embedder"), "rerank": vm.get("rerank"),
                  "latency": lat}
    return out


def _ci(m: dict) -> dict:
    return {"mean": m["mean"], "lo": m["lo"], "hi": m["hi"], "n": m["n"]}


def _bm25_rank_band(line: dict | None) -> str:
    if not line:
        return RANK_BANDS[3]
    gold = set(line.get("gold_units") or [])
    for i, u in enumerate(line.get("pool") or [], 1):
        if u in gold:
            return "1" if i == 1 else ("2-10" if i <= 10 else ("11-100" if i <= 100 else RANK_BANDS[3]))
    return RANK_BANDS[3]


def _primary(q: dict) -> str:
    from .metrics import primary_level
    return "paper_recall@20" if primary_level(q) == "paper" else "primary_ndcg@10"


def rung_tables(ev, runs: dict, groups: dict[str, set]) -> dict:
    """``{variant: {group: {metric: {mean, lo, hi, n}}}}`` for the rung metrics (intervals over split units)."""
    from .metrics import mean_ci
    out: dict = {}
    for v, sc in ev.scored.items():
        row = {}
        for gname, qids in groups.items():
            qs = qids & set(sc)
            if not qs:
                continue
            cell = {}
            for m in ("primary_ndcg@10", "paper_recall@20", "primary_hit@5", "recall@100", "fail@20"):
                r = mean_ci(sc, m, ev.units, qids=qs)
                if r["n"]:
                    cell[m] = _ci(r)
            row[gname] = cell
        out[v] = row
    return out


def band_tables(ev, runs: dict) -> dict:
    """Per variant, the primary metric by lexical-ease band (containment) and by BM25 rank of the gold."""
    bm25 = runs.get("bm25") or {}
    out: dict = {}
    for v, sc in ev.scored.items():
        ease: dict = {}
        rank: dict = {}
        for qid, s in sc.items():
            q = ev.qmap.get(qid) or {}
            val = s.get(_primary(q))
            if val is None:
                continue
            c = (q.get("ease") or {}).get("containment", q.get("overlap"))
            b = overlap_band(c) or "unknown"
            ease.setdefault(b, []).append(val)
            rank.setdefault(_bm25_rank_band(bm25.get(qid)), []).append(val)
        out[v] = {"ease": {k: {"mean": float(np.mean(x)), "n": len(x)} for k, x in sorted(ease.items())},
                  "bm25_rank": {k: {"mean": float(np.mean(x)), "n": len(x)} for k, x in sorted(rank.items())}}
    return out


def _groups(ev, info: dict) -> dict[str, set]:
    from .gates import PAPER_SETS, RECORD_SETS, RESULT_SETS
    g: dict[str, set] = {}
    for gname, sets in (("record (all shown)", RECORD_SETS), ("paper (all shown)", PAPER_SETS),
                        ("results (all shown)", RESULT_SETS)):
        qs = {qid for qid, q in ev.qmap.items() if set(q.get("_sets") or []) & set(sets)}
        if qs:
            g[gname] = qs
    for name in sorted(info.get("sets") or {}):
        qs = {qid for qid, q in ev.qmap.items() if name in (q.get("_sets") or [])}
        if qs:
            g[name] = qs
    return g


def _split(root: Path) -> tuple[dict | None, dict | None]:
    """``({qid: tuning | held_out}, {qid: unit} | None)`` from ``bench/sets/split.json`` (``(None, None)``
    without it); the units when the file carries them (``units``), else the caller derives components."""
    from .ladder import SPLIT_FILE
    from .sets_common import read_text
    p = Path(root) / SPLIT_FILE
    if not p.is_file():
        return None, None
    d = json.loads(read_text(p))
    sides: dict = {}
    for _, m in (d.get("queries") or {}).items():
        for qid, side in m.items():
            sides[qid] = side
    units = d.get("units") if isinstance(d.get("units"), dict) else None
    return sides, units


def build_bench_report(root: Path, ev, runs: dict, state: dict, info: dict, gates: list[dict], *,
                       notes: Sequence[str] = (), added: dict | None = None, flipped: list | None = None) -> dict:
    root = Path(root)
    groups = _groups(ev, info)
    sides, _ = _split(root)
    held = None
    if sides is not None:
        from .gates import PAPER_SETS, RECORD_SETS
        hq = {q for q, sd in sides.items() if sd == "held_out"}
        tq = {q for q, sd in sides.items() if sd == "tuning"}
        held = {"held_out": rung_tables(ev, runs, {"record": groups.get("record (all shown)", set()) & hq,
                                                   "paper": groups.get("paper (all shown)", set()) & hq}),
                "tuning": rung_tables(ev, runs, {"record": groups.get("record (all shown)", set()) & tq,
                                                 "paper": groups.get("paper (all shown)", set()) & tq}),
                "sets": {"record": list(RECORD_SETS), "paper": list(PAPER_SETS)}}
    core = {qid for qid, q in ev.qmap.items() if "core" in (q.get("_sets") or [])}
    bake_p = root / "reports" / "bakeoff.json"
    bake = json.loads(bake_p.read_text()) if bake_p.is_file() else None
    steps = {}
    for k, st in sorted((state.get("steps") or {}).items(), key=lambda x: int(x[0])):
        steps[k] = {"title": st.get("title"), "notes": st.get("notes") or [],
                    "variants": [v["name"] for v in st.get("variants") or []],
                    "status": st.get("status") or {}}
    return {"schema": "findbench-bench-report/1", "reviewed": bool(ev.reviewed),
            "label": "reviewed" if ev.reviewed else "unreviewed", "gates": gates, "chosen": state.get("chosen") or {},
            "steps": steps, "rungs": rung_tables(ev, runs, groups), "bands": band_tables(ev, runs),
            "g150": rung_tables(ev, runs, {"G150": core}) if core else {},
            "latency": {v: o.get("latency") for v, o in ev.ops.items() if o.get("latency")},
            "ops": {v: {k: o.get(k) for k in ("status", "reason", "baseline", "step", "n", "n_planned", "embedder",
                                              "rerank")} for v, o in ev.ops.items()},
            "sets": info.get("sets") or {}, "skipped_sets": info.get("skipped") or {}, "held_out": held,
            "split": "bench/sets/split.json" if sides is not None else None, "bakeoff": bake, "notes": list(notes),
            "added": added, "flipped": flipped, "sweeps": None,
            "coverage": {v: {"covered": sum(m.values()), "n": len(m), "share": (sum(m.values()) / len(m)) if m else 1.0}
                         for v, m in (ev.coverage or {}).items()},
            "warnings": list(getattr(ev, "warnings", []) or []), "stale_steps": state.get("stale_steps") or []}


def _num(x, nd=3):
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return "–" if x is None else str(x)


def _civ(c: dict | None) -> str:
    if not c or c.get("mean") is None:
        return "–"
    return f"{c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] (n {c['n']})"


def gate_line(g: dict) -> str:
    iv = g.get("interval")
    if isinstance(iv, list) and iv and iv[0] is not None:
        ivs = f"[{iv[0]:+.3f}, {iv[1]:+.3f}]"
    elif isinstance(iv, dict):
        ivs = "; ".join(f"{k} [{a:.3f}, {b:.3f}]" for k, (a, b) in iv.items() if a is not None)
    else:
        ivs = "–"
    val = g.get("value")
    if isinstance(val, dict):
        val = ", ".join(f"{k} {_num(x)}" for k, x in val.items())
    elif isinstance(val, float):
        val = f"{val:+.3f}"
    why = str(g.get("why") or "").replace("|", "/")
    share = "–" if g.get("largest_share") is None else f"{g['largest_share']:.2f}"
    return (f"| {g['gate']} | {g['verdict']} | {val if val is not None else '–'} | {g.get('threshold')} | {ivs} | "
            f"{_num(g.get('n'))} / {_num(g.get('n_units'))} / "
            f"{share} | "
            f"{', '.join(g.get('evidence_variants') or [])} | "
            f"{'yes' if g.get('reviewed') else 'unreviewed'} | {why} |")


def render_bench_md(r: dict) -> str:
    lab = r["label"]
    L = []
    bake = r.get("bakeoff") or {}
    if bake.get("first_line"):
        L += [f"**{bake['first_line']}**", ""]
    L += [f"## Gates ({lab})", "", "| gate | verdict | value | threshold | interval (95 %, split units) | "
          "n / units / largest unit share | evidence | reviewed | why |", "|---|---|---|---|---|---|---|---|---|"]
    L += [gate_line(g) for g in r["gates"]]
    ch = r.get("chosen") or {}
    L += ["", "Chosen (mechanically, on the numbers above): " + (", ".join(f"{k} = {v}" for k, v in sorted(ch.items()))
                                                                 or "nothing yet"), ""]
    if ch.get("storage_form"):
        L += [f"Storage form chosen for the full run: {ch['storage_form']}; the later steps of this run used the "
              "arm's full stored form (float16, native width).", ""]
    if r.get("stale_steps"):
        L += ["**Stale steps** (their base changed when the choices were re-decided; rerun them): "
              + ", ".join(str(x) for x in r["stale_steps"]), ""]
    for w in r.get("warnings") or []:
        L += [f"- WARN {w}"]
    if r.get("flipped"):
        L += ["## Choices that changed on re-deciding", ""] + [f"- {x}" for x in r["flipped"]] + [""]
    if r.get("held_out"):
        L += [f"## Summary: held-out numbers ({lab})", "", "| variant | record nDCG@10 | paper Recall@20 |", "|---|---|---|"]
        for v, row in r["held_out"]["held_out"].items():
            L.append(f"| {v} | {_civ((row.get('record') or {}).get('primary_ndcg@10'))} | "
                     f"{_civ((row.get('paper') or {}).get('paper_recall@20'))} |")
        L += ["", "Tuning-split numbers are in the JSON report (`held_out.tuning`), labelled.", ""]
    else:
        L += ["No `bench/sets/split.json` (written by the sweeps): every number below pools tuning and held-out "
              "queries.", ""]
    sets = r.get("sets") or {}
    L += [f"## Sets ({lab})", "", "| set | n | counts | source |", "|---|---|---|---|"]
    L += [f"| {k} | {v.get('n')} | {'yes' if v.get('counts') else 'no (shown, not in gates)'} | {v.get('source')} |"
          for k, v in sorted(sets.items())]
    for k, why in sorted((r.get("skipped_sets") or {}).items()):
        L.append(f"| {k} | 0 | skipped | {why} |")
    L.append("")
    for k, st in (r.get("steps") or {}).items():
        L += [f"## Step {k}: {st['title']} ({lab})", ""]
        for n in st["notes"]:
            L.append(f"- note: {n}")
        if st["notes"]:
            L.append("")
        if not st["variants"]:
            L += ["(no variant ran)", ""]
            continue
        L += ["| variant | status | group | nDCG@10 | Recall@20 (papers) | hit@5 | Recall@100 | fail@20 |",
              "|---|---|---|---|---|---|---|---|"]
        for v in st["variants"]:
            row = (r.get("rungs") or {}).get(v) or {}
            stat = (st.get("status") or {}).get(v) or (r["ops"].get(v) or {}).get("status")
            reason = (r["ops"].get(v) or {}).get("reason")
            if not row:
                L.append(f"| {v} | {stat}{' — ' + str(reason).replace('|', '/') if reason else ''} | – | – | – | – | – | – |")
                continue
            for gname, cell in row.items():
                if gname.endswith("(all shown)"):
                    L.append(f"| {v} | {stat} | {gname} | {_civ(cell.get('primary_ndcg@10'))} | "
                             f"{_civ(cell.get('paper_recall@20'))} | {_civ(cell.get('primary_hit@5'))} | "
                             f"{_civ(cell.get('recall@100'))} | {_civ(cell.get('fail@20'))} |")
        L.append("")
        L += ["Per set (primary metric: nDCG@10 for records, Recall@20 for papers):", ""]
        for v in st["variants"]:
            row = (r.get("rungs") or {}).get(v) or {}
            parts = []
            for gname, cell in row.items():
                if gname.endswith("(all shown)"):
                    continue
                c = cell.get("paper_recall@20") if gname in ("qs-c", "qs-k", "qs-l", "qs-u", "G-a", "G-b") \
                    else cell.get("primary_ndcg@10")
                parts.append(f"{gname} {_civ(c)}")
            if parts:
                L.append(f"- {v}: " + "; ".join(parts))
            b = (r.get("bands") or {}).get(v)
            if b:
                L.append("  - by lexical ease (containment): " + "; ".join(
                    f"{k} {x['mean']:.3f} (n {x['n']})" for k, x in b["ease"].items()))
                L.append("  - by BM25 rank of the gold: " + "; ".join(
                    f"{k} {x['mean']:.3f} (n {x['n']})" for k, x in b["bm25_rank"].items()))
        L.append("")
    if r.get("g150"):
        L += [f"## G150 (own table; {lab})", "", "| variant | nDCG@10 | Recall@20 (papers) | hit@5 |", "|---|---|---|---|"]
        for v, row in r["g150"].items():
            c = row.get("G150") or {}
            L.append(f"| {v} | {_civ(c.get('primary_ndcg@10'))} | {_civ(c.get('paper_recall@20'))} | "
                     f"{_civ(c.get('primary_hit@5'))} |")
        L.append("")
    cov = r.get("coverage") or {}
    if cov:
        L += ["## Judged coverage of the pools (top 5; G150 top 20)", "",
              "A gate whose compared pools are not fully judged is not decided (unjudged pairs are not grade 0).", "",
              "| variant | covered queries | share |", "|---|---|---|"]
        L += [f"| {v} | {c['covered']} / {c['n']} | {c['share']:.2f} |" for v, c in sorted(cov.items())]
        L.append("")
    L += ["## Latency (ms, p50 / p95 per stage)", "",
          "Query-embedding time is excluded: the ladder's query vectors come from the cache (`bench/sets/qvecs`); "
          "`embed` measures only the cache lookup.", "", "| variant | " + " | ".join(STAGE_KEYS) + " |",
          "|---|" + "---|" * len(STAGE_KEYS)]
    for v, lat in (r.get("latency") or {}).items():
        L.append(f"| {v} | " + " | ".join(
            f"{lat[k]['p50']:.1f} / {lat[k]['p95']:.1f}" if k in lat else "–" for k in STAGE_KEYS) + " |")
    L.append("")
    if bake:
        L += [f"## Bake-off ({lab})", "", bake.get("table_md") or "", ""]
    if r.get("added"):
        L += [f"## Added sets ({lab})", ""]
        for name, a in r["added"].items():
            L += [f"### {name}", "", "| gate | before | with " + name + " | flipped |", "|---|---|---|---|"]
            for row in a.get("gates") or []:
                L.append(f"| {row['gate']} | {row['before']} | {row['with']} | {'yes' if row['flipped'] else 'no'} |")
            L.append("")
    if r.get("notes"):
        L += ["## Notes", ""] + [f"- {n}" for n in r["notes"]] + [""]
    return "\n".join(L) + "\n"


def _filled(path: Path) -> bool:
    from .sets_common import read_text
    if not path.is_file():
        return False
    lines = read_text(path).splitlines()
    if not lines:
        return False
    head = lines[0].split("\t")
    if "human_grade" not in head:
        return False
    i = head.index("human_grade")
    return any(len(x.split("\t")) > i and x.split("\t")[i].strip() for x in lines[1:])


def _tsv_cell(x) -> str:
    return " ".join(str("" if x is None else x).split())


def write_audit_sheets(root: Path, queries: Sequence[dict], judged_lines: Sequence[dict], store, *,
                       seed: int = 20261127, n: int = AUDIT_N) -> dict:
    """``bench/gold/audit-pools.tsv``: ``n`` seeded G150 queries with every judged record of their pool;
    ``bench/gold/agreement.tsv``: ``n`` seeded judged pairs (all sets). Rows carry ``query_sha256`` (the
    verdict binds to the query and its gold). A sheet holding a filled ``human_grade`` is kept and the
    new one goes to ``<name>.new.tsv``."""
    from paperparse_ext.index.layout import write_text_atomic

    from .sets_common import guard_path, hkey, query_sha256
    gdir = Path(root) / "bench" / "gold"
    gdir.mkdir(parents=True, exist_ok=True)
    qmap = {q["qid"]: q for q in queries}
    last: dict = {}
    for j in judged_lines:
        if j["qid"] in qmap:
            last[(j["qid"], j["chunk_id"])] = j
    core = sorted({qid for qid, _ in last if "core" in (qmap[qid].get("_sets") or [])},
                  key=lambda x: hkey(seed, "audit-pools", x))[:n]
    pairs = sorted(last, key=lambda k: hkey(seed, "agreement", *k))[:n]
    texts: dict = {}

    def text(cid):
        if cid not in texts:
            c = store.get_chunk(cid) if store is not None else None
            texts[cid] = (f"{(c or {}).get('header') or ''} {(c or {}).get('body') or ''}")[:SHEET_CHARS]
        return texts[cid]

    out = {}
    for name, rows in ((AUDIT_POOLS, [(q, c) for q in core for (qq, c) in sorted(last) if qq == q]),
                       (AGREEMENT, pairs)):
        lines = ["\t".join(AUDIT_COLUMNS)]
        for qid, cid in rows:
            q = qmap[qid]
            lines.append("\t".join(_tsv_cell(x) for x in (qid, query_sha256(q), cid, q.get("query"), text(cid), "")))
        path = gdir / name
        if _filled(path):
            path = gdir / (name[:-4] + ".new.tsv")
        write_text_atomic(guard_path(path), "\n".join(lines) + "\n")
        out[name] = {"rows": len(rows), "written": str(path)}
    return out


# --- audit-apply ---------------------------------------------------------------------------------

KAPPA_MIN = 0.6


def _read_sheet(path: Path) -> list[dict]:
    from .sets_common import read_text
    lines = read_text(path).splitlines()
    if not lines:
        return []
    head = lines[0].lstrip("﻿").split("\t")
    out = []
    for i, ln in enumerate(lines[1:], 2):
        cells = ln.split("\t")
        row = dict(zip(head, cells + [""] * (len(head) - len(cells))))
        row["_line"] = i
        out.append(row)
    return out


def gate_flips(before: Sequence[dict], after: Sequence[dict]) -> list[str]:
    """Gates whose verdict or choice differs between two gate lists."""
    b = {g["gate"]: g for g in before}
    out = []
    for g in after:
        o = b.get(g["gate"])
        if o is None:
            continue
        if o["verdict"] != g["verdict"] or o.get("choice") != g.get("choice"):
            out.append(f"{g['gate']}: {o['verdict']}{' / ' + str(o.get('choice')) if 'choice' in o else ''} → "
                       f"{g['verdict']}{' / ' + str(g.get('choice')) if 'choice' in g else ''}")
    return out


def deciding_pairs(ev, gates: Sequence[dict], judged: dict, limit: int = 50) -> list[dict]:
    """Judged non-gold pairs inside the top 10 of exactly one of a decided gate's two variants: the pairs
    whose grade can change that gate (for adjudication)."""
    out, seen = [], set()
    for g in gates:
        vs = g.get("evidence_variants") or []
        if g["verdict"] not in ("pass", "fail") or len(vs) < 2:
            continue
        a, b = vs[0], vs[1]
        runs_a, runs_b = ev.scored.get(a) or {}, ev.scored.get(b) or {}
        for qid in sorted(set(runs_a) & set(runs_b)):
            for cid, grade in sorted((judged.get(qid) or {}).items()):
                key = (qid, cid)
                if key in seen:
                    continue
                ta = cid in ((ev.top10 or {}).get(a, {}).get(qid) or [])
                tb = cid in ((ev.top10 or {}).get(b, {}).get(qid) or [])
                if ta != tb:
                    seen.add(key)
                    out.append({"gate": g["gate"], "qid": qid, "chunk_id": cid, "judge_grade": grade})
                    if len(out) >= limit:
                        return out
    return out


def audit_apply(root: Path, pools: Path, agreement: Path, *, store=None, links=None) -> dict:
    """Under the index lock: ``_audit_apply``; the bench manifest then records the new file hashes."""
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stage_bench import refresh_manifest
    from paperparse_ext.index.stages import Lock
    with Lock(Layout(root), "audit-apply"):
        out = _audit_apply(Path(root), Path(pools), Path(agreement), store=store, links=links)
        if not out.get("error"):
            refresh_manifest(root)
    return out


def _audit_apply(root: Path, pools: Path, agreement: Path, *, store=None, links=None) -> dict:
    """Apply the user's audit sheets: kappa of the agreement sheet (human vs judge, grades ≥ 1 vs 0), the
    human grades of both sheets laid over the judgments (``bench/judgments.human.jsonl``), every gate
    re-decided; ``reviewed`` when kappa ≥ 0.6, else the pairs that decide a gate are listed. A row whose
    ``query_sha256`` no longer matches its query is stale and not applied."""
    from paperparse_ext.index.layout import write_json_atomic

    from .gates import Evidence, all_gates
    from .judge import HUMAN_FILE, load_runs
    from .ladder import RUNS_DIR, load_bench, load_state
    from .metrics import cohen_kappa
    from .sets_common import query_sha256
    root = Path(root)
    bench = root / "bench"
    queries, info = load_bench(root)
    qmap = {q["qid"]: q for q in queries}
    judged = load_judgments(bench / "judgments.jsonl")  # the judge's own grades (the overlay is rebuilt below)
    rows = {"pools": _read_sheet(Path(pools)), "agreement": _read_sheet(Path(agreement))}
    human: dict = {}
    stale, bad = [], []
    kh, km = [], []
    for sheet, rs in rows.items():
        for r in rs:
            g = (r.get("human_grade") or "").strip()
            if not g:
                continue
            if g not in ("0", "1", "2"):
                bad.append(f"{sheet} line {r['_line']}: human_grade {g!r} is not 0, 1 or 2")
                continue
            q = qmap.get(r.get("qid"))
            if q is None or query_sha256(q) != r.get("query_sha256"):
                stale.append(f"{sheet} line {r['_line']}: {r.get('qid')}")
                continue
            human[(r["qid"], r["chunk_id"])] = int(g)
            if sheet == "agreement":
                jg = (judged.get(r["qid"]) or {}).get(r["chunk_id"])
                if jg is not None:
                    kh.append(int(g))
                    km.append(int(jg))
    if bad:
        return {"error": "invalid sheet rows", "rows": bad}
    kappa = cohen_kappa(kh, km) if kh else None
    reviewed = kappa is not None and kappa >= KAPPA_MIN
    corrected = {q: dict(m) for q, m in judged.items()}
    for (qid, cid), g in human.items():
        corrected.setdefault(qid, {})[cid] = g
    lines = [{"qid": qid, "chunk_id": cid, "grade": g, "judge": "human", "query_sha256": query_sha256(qmap[qid])}
             for (qid, cid), g in sorted(human.items())]
    from paperparse_ext.index.layout import dumps_line, write_text_atomic
    write_text_atomic(bench / HUMAN_FILE, "".join(dumps_line(x) + "\n" for x in lines))
    runs = load_runs(root / RUNS_DIR)
    state = load_state(root)
    ev0 = Evidence.load(root, queries, judged=judged, links=links, store=store, runs=runs, info=info)
    ev1 = Evidence.load(root, queries, judged=corrected, links=links, store=store, runs=runs, info=info)
    ev0.reviewed = False
    ev1.reviewed = reviewed
    g0, g1 = all_gates(ev0, state), all_gates(ev1, state)
    flips = gate_flips(g0, g1)
    out = {"kappa": kappa, "n": len(kh), "reviewed": reviewed, "applied": len(human), "stale": stale,
           "flipped": flips}
    if not reviewed:
        ev1.top10 = {v: {q: [h["chunk_id"] for h in ln["hits"][:10]] for q, ln in m.items()} for v, m in runs.items()}
        out["deciding_pairs"] = deciding_pairs(ev1, g1, judged)
    write_json_atomic(bench / "audit.json", out)
    return out
