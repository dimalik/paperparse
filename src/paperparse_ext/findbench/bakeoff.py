"""Embedder bake-off (design [D85] §4.1, G4; PKG-20261127-181): ``paperparse-findbench bakeoff --index DIR
[--max-usd 1]``.

Works on any index holding vectors of several arms (on the laptop: the sample release with the hosted
comparison arms of PKG-173). Query vectors of the hosted arms are embedded through the hosted endpoint
under ``Budget(scope="bulk", command_cap=max_usd)`` (a few thousand short texts per arm; cents); local
arms use the cached ``bench/sets/qvecs`` (the ladder's ``qvecs`` step; no local endpoint is called here).
Each arm runs as ``dense-exact-<arm>`` (exact search, the ladder's step-2 variants; existing run lines are
reused). Output ``reports/bakeoff.{json,md}``: per arm nDCG@10 (record-level sets), Recall@20 (paper-level
sets), QS-L′ (not run: LitSearch's own corpus is not searchable through the index), the share of corpus
inputs cut at the model's limit, and the query-embedding cost. Selection among local arms only (``gates.g4``):
a larger local arm replaces a smaller one only with a gain ≥ 5 points whose interval excludes 0; a hosted
arm ≥ 5 points ahead of the chosen local arm is named in the first line (``hosted arm X leads the best local
arm by N points``); the selection is unchanged.

PKG-20261128-191, the hosted subset H (``bench/hosted-subset.json``, ``paperparse-findbench hosted-subset``): when the
file exists the hosted arms are scored on H only (``<arm>@H``: exact search restricted to H before the cut,
``findbench.run`` ``paper_subset``) and every local arm is scored twice — on the full pilot (G4's selection, unchanged)
and on H (``<arm>@H``). The **calibration** table compares the local arms on both: H is comparable when the local arms
rank in the same order on H as on the full pilot and every pairwise gap on H is within ±2 points of the full gap or at
least 0.7 × it (record nDCG@10 and paper Recall@20, each where it has queries); otherwise it is labelled **not
comparable at subset size** and so is the hosted lead. The hosted lead is measured on H: a hosted arm against the
chosen local arm re-scored on H (≥ 5 points, interval excluding 0). Every row shows n and n_units.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

__all__ = ["bakeoff", "bakeoff_report", "first_line", "calibration", "ON_H", "CAL_TOL", "CAL_RATIO", "NOT_COMPARABLE"]

ON_H = "@H"                 # suffix of an arm scored on the hosted subset
CAL_TOL = 0.02              # ±2 points
CAL_RATIO = 0.7             # or at least 0.7 × the full gap
NOT_COMPARABLE = "not comparable at subset size"


def first_line(g4: dict, subset: dict | None = None, verdict: str | None = None) -> str | None:
    lead = sorted(g4.get("hosted_lead") or [], key=lambda x: -x["points"])
    if not lead or not g4.get("choice"):
        return None
    top = lead[0]
    line = f"hosted arm {top['arm']} leads the best local arm ({g4['choice']}) by {top['points']:g} points"
    if subset is not None:
        line += f" on the hosted subset ({len(subset.get('paper_ids') or [])} papers)"
        if verdict != "comparable":
            line += f" — {verdict}" if str(verdict).startswith("not comparable") else f" — calibration {verdict}"
    return line


def calibration(ev, local, on_h: dict, *, tol: float = CAL_TOL, ratio: float = CAL_RATIO) -> dict:
    """Local arms on the full pilot against the same arms on H (``on_h``: ``{arm: arm on H}``): ``{verdict, metrics:
    {metric: {full, subset, order_full, order_subset, pairs, ok}}}``; verdict ``comparable`` | ``not comparable at
    subset size`` | ``not checked: …``."""
    from .gates import NDCG, PAPER_SETS, R20, RECORD_SETS
    ran = [a for a in local if ev.has(a) and ev.has(on_h.get(a, ""))]
    out: dict = {"arms": ran, "tolerance_points": round(tol * 100, 6), "ratio": ratio, "metrics": {}}
    if len(ran) < 2:
        out["verdict"] = "not checked: fewer than two local arms ran on both"
        return out
    oks = []
    for metric, sets in ((NDCG, RECORD_SETS), (R20, PAPER_SETS)):
        qs = set(ev.qids(sets))
        for a in ran:  # the queries every compared arm scored, on both sides (the subset skips some)
            qs &= set(ev.scored.get(a) or {}) & set(ev.scored.get(on_h[a]) or {})
        full = {a: ev.mean(a, metric, qs) for a in ran}
        sub = {a: ev.mean(on_h[a], metric, qs) for a in ran}
        if any(full[a].get("mean") is None or sub[a].get("mean") is None for a in ran):
            continue
        f = {a: full[a]["mean"] for a in ran}
        h = {a: sub[a]["mean"] for a in ran}
        of = sorted(ran, key=lambda a: (-f[a], a))
        oh = sorted(ran, key=lambda a: (-h[a], a))
        pairs = []
        for i, a in enumerate(of):
            for b in of[i + 1:]:
                gf, gh = f[a] - f[b], h[a] - h[b]
                ok = abs(gh - gf) <= tol + 1e-12 or (gf > 0 and gh >= ratio * gf - 1e-12)
                pairs.append({"a": a, "b": b, "gap_full": round(gf, 6), "gap_subset": round(gh, 6), "ok": ok})
        m_ok = of == oh and all(x["ok"] for x in pairs)
        oks.append(m_ok)
        out["metrics"][metric] = {"full": {a: {"mean": f[a], "n": full[a].get("n"), "n_units": full[a].get("n_units")}
                                           for a in ran},
                                  "subset": {a: {"mean": h[a], "n": sub[a].get("n"), "n_units": sub[a].get("n_units")}
                                             for a in ran},
                                  "order_full": of, "order_subset": oh, "pairs": pairs, "ok": m_ok}
    if not oks:
        out["verdict"] = "not checked: no metric has queries on both"
    else:
        out["verdict"] = "comparable" if all(oks) else NOT_COMPARABLE
    return out


def _arm_row(ev, name: str) -> dict:
    from .gates import PAPER_SETS, R20, RECORD_SETS
    rec = ev.mean(name, "primary_ndcg@10", ev.qids(RECORD_SETS))
    pap = ev.mean(name, R20, ev.qids(PAPER_SETS))
    return {"arm": name, "record_ndcg10": rec, "paper_recall20": pap, "status": (ev.ops.get(name) or {}).get("status"),
            "n": rec.get("n"), "n_units": rec.get("n_units"), "paper_n": pap.get("n"), "paper_n_units": pap.get("n_units")}


def bakeoff_report(ev, local: Sequence[str], hosted: Sequence[str], extras: dict | None = None, *,
                   subset: dict | None = None, local_on_h: dict | None = None, stale: list | None = None) -> dict:
    """The bake-off table and selection on ``ev`` (``gates.Evidence``); ``extras``: ``{arm: {cut_share,
    cost_usd, model}}``. ``subset`` (the hosted subset record) with ``local_on_h`` (``{local arm: its name on H}``):
    ``hosted`` are arms scored on H; the hosted lead is measured against the chosen local arm on H and the
    calibration table is added."""
    from .gates import _arm_beats, g4
    extras = extras or {}
    g = g4(ev, list(local), [] if subset is not None else list(hosted))
    cal = None
    if subset is not None:
        on_h = dict(local_on_h or {})
        cal = calibration(ev, list(local), on_h)
        if stale:  # PKG-191 review: H no longer anchors the read sets' gold, or queries were skipped on it
            from .hosted_subset import STALE
            cal.update(verdict=STALE, stale=list(stale))
        lead = []
        ref = on_h.get(g.get("choice") or "")
        for h in hosted:
            if ref and ev.has(h) and ev.has(ref):
                ok, det, _ = _arm_beats(ev, h, ref, 0.05)
                if ok:
                    d = [c["diff"] for c in det.values() if c.get("n")]
                    lead.append({"arm": h, "points": round(100 * max(d), 1), "against": ref, **det})
        g["hosted_lead"] = lead
        g["hosted_lead_on"] = "hosted subset"
    rows = []
    names = list(local) + (list((local_on_h or {}).values()) if subset is not None else []) + list(hosted)
    for name in names:
        r = _arm_row(ev, name)
        kind = ("local" if name in local else "local (re-scored on H)" if name in (local_on_h or {}).values()
                else "hosted (comparison, on H)" if subset is not None else "hosted (comparison)")
        r.update(kind=kind, qs_l_prime="not run", **(extras.get(name) or {}))
        rows.append(r)
    fl = first_line(g, subset, cal["verdict"] if cal else None) if subset is not None else first_line(g)

    def civ(c):
        return "–" if not c or c.get("mean") is None else (f"{c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] "
                                                           f"(n {c['n']}, units {c.get('n_units')})")

    md = ["| arm | kind | nDCG@10 (record sets) | Recall@20 (paper sets) | QS-L′ | cut inputs | query cost $ |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        cut = r.get("cut_share")
        md.append(f"| {r['arm']} | {r['kind']} | {civ(r['record_ndcg10'])} | {civ(r['paper_recall20'])} | not run | "
                  f"{'–' if cut is None else f'{cut:.4f}'} | {r.get('cost_usd', 0.0):.4f} |")
    md.append("")
    md.append(f"Selection (local arms only, full pilot): **{g.get('choice')}** — {g.get('why')}"
              + (" (unreviewed)" if not ev.reviewed else ""))
    if cal is not None:
        md += ["", f"Hosted subset H: {len(subset.get('paper_ids') or [])} papers ({(subset.get('counts') or {}).get('gold')} "
                   f"gold), sha256 {str(subset.get('sha256'))[:12]}; calibration: **{cal['verdict']}** (same order and "
                   f"every gap within ±{cal['tolerance_points']:g} points or ≥ {cal['ratio']:g} × the full gap)", "",
               "| metric | arm | full | on H |", "|---|---|---|---|"]
        for metric, m in cal["metrics"].items():
            for a in m["order_full"]:
                fu, su = m["full"][a], m["subset"][a]
                md.append(f"| {metric} | {a} | {fu['mean']:.3f} (n {fu['n']}, units {fu['n_units']}) | "
                          f"{su['mean']:.3f} (n {su['n']}, units {su['n_units']}) |")
    out = {"schema": "findbench-bakeoff/1", "first_line": fl, "choice": g.get("choice"), "g4": g, "arms": rows,
           "reviewed": bool(ev.reviewed), "table_md": "\n".join(md)}
    if cal is not None:
        out["calibration"] = cal
        out["subset"] = {"file": "bench/hosted-subset.json", "sha256": subset.get("sha256"),
                         "n": len(subset.get("paper_ids") or []), "counts": subset.get("counts")}
    return out


def _cut_share(root: Path, model_id: str) -> float | None:
    from paperparse_ext.corpus.vectors import slug

    from .sets_common import read_text
    p = Path(root) / "vectors" / slug(model_id) / "meta.json"
    if not p.is_file():
        return None
    m = json.loads(read_text(p))
    n = sum(int(s.get("n") or 0) for s in m.get("shards") or [])
    cut = sum(int(s.get("cut") or 0) for s in m.get("shards") or [])
    return (cut / n) if n else None


def bakeoff(root: Path, store, *, max_usd: float = 1.0, ledger: Path | None = None, transport=None,
            links=None, log: Callable | None = None) -> tuple[int, dict]:
    """Under the index lock: ``_bakeoff``; the bench manifest then records the files it wrote."""
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stage_bench import refresh_manifest
    from paperparse_ext.index.stages import Lock
    with Lock(Layout(root), "bakeoff"):
        code, rep = _bakeoff(Path(root), store, max_usd=max_usd, ledger=ledger, transport=transport, links=links,
                             log=log)
        refresh_manifest(root)
    return code, rep


def _bakeoff(root: Path, store, *, max_usd: float = 1.0, ledger: Path | None = None, transport=None,
             links=None, log: Callable | None = None) -> tuple[int, dict]:
    """Run the bake-off; ``(exit code, report)``. Exit 2: fewer than two arms with query vectors."""
    from paperparse_ext.corpus.spend import Budget, CapExceeded

    from .gates import Evidence
    from .ladder import RUNS_DIR, embed_qvecs, inventory, load_bench, plan_step
    from .run import run_variants
    root = Path(root)
    queries, info = load_bench(root)
    inv = inventory(root, store)
    budget = Budget(ledger, scope="bulk", command_cap=max_usd)
    extras: dict = {}
    notes: list[str] = []
    for mid, a in sorted(inv["arms"].items()):
        if a["local"] or "hdr" not in a["sets"]:
            continue
        try:
            r = embed_qvecs(root, mid, queries, allow_hosted=True, budget=budget, transport=transport, log=log)
            extras.setdefault(mid, {})["cost_usd"] = r["cost_usd"]
        except CapExceeded as e:
            notes.append(f"{mid}: stopped at the cap (${max_usd}): {e}")
        except (LookupError, ValueError, OSError) as e:
            notes.append(f"{mid}: no query vectors ({type(e).__name__}: {e})")
    inv = inventory(root, store)
    variants, pnotes = plan_step(2, inv, {"chosen": {}}, subset_arms=True)
    variants = [v for v in variants if not v.get("derived_from")]
    notes += pnotes
    local = [v["name"] for v in variants if v.get("note") == "local"]
    hosted = [v["name"] for v in variants if v.get("note") == "hosted comparison arm"]
    if len(local) + len(hosted) < 2:
        return 2, {"error": "fewer than two arms with vectors and query vectors", "notes": notes}
    from .hosted_subset import SUBSET_FILE, load_subset, subset_path
    subset, local_on_h = None, None
    if subset_path(root).is_file():
        try:
            subset = load_subset(subset_path(root))
        except ValueError as e:
            notes.append(f"hosted subset not used: {e}")
    sub_only = [v["name"] for v in variants if (inv["arms"].get(v.get("embedder")) or {}).get("subset_only")]
    if sub_only and subset is None:
        return 2, {"error": f"{sub_only} have vectors of the hosted subset only, but bench/hosted-subset.json is "
                            f"missing or unusable (paperparse-findbench hosted-subset)", "notes": notes}
    if subset is not None:  # hosted arms on H only; local arms on the full pilot and on H
        local_on_h = {n: n + ON_H for n in local}
        on_h = [dict(v, name=v["name"] + ON_H, paper_subset=SUBSET_FILE) for v in variants]
        variants = [v for v in variants if v["name"] in local] + on_h
        hosted = [h + ON_H for h in hosted]
    from .ladder import QVECS_DIR
    from .run import CachedEmbedder, QvecCache
    cache = QvecCache(root / QVECS_DIR)
    ran = run_variants(store, queries, variants, root / RUNS_DIR,
                       embedders={v["name"]: (CachedEmbedder(cache, v["embedder"]), "") for v in variants}, log=log)
    stale = None
    if subset is not None:
        from .hosted_subset import stale_reasons
        stale = stale_reasons(root, subset, store=store, queries=queries,
                              skipped={k: (m or {}).get("subset_skipped") for k, m in ran.items() if k.endswith(ON_H)})
        notes += [f"hosted subset: {r}" for r in stale]
    ev = Evidence.load(root, queries, links=links, info=info)
    for v in variants:
        e = extras.setdefault(v["name"], {})
        e.update(model=v["embedder"], cut_share=_cut_share(root, v["embedder"]),
                 cost_usd=(extras.get(v["embedder"]) or {}).get("cost_usd", 0.0))
    rep = bakeoff_report(ev, local, hosted, extras, subset=subset, local_on_h=local_on_h, stale=stale)
    rep["notes"] = notes
    rep["cost_usd"] = round(budget.spent, 6)
    rep["max_usd"] = max_usd
    out = root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    from paperparse_ext.index.layout import write_json_atomic, write_text_atomic
    write_json_atomic(out / "bakeoff.json", rep)
    md = ([f"**{rep['first_line']}**", ""] if rep["first_line"] else []) + \
        [f"# Embedder bake-off ({'reviewed' if rep['reviewed'] else 'unreviewed'})", "", rep["table_md"], ""] + \
        [f"- note: {n}" for n in notes] + ["", f"query-embedding spend this run: ${rep['cost_usd']:.4f} "
                                               f"(cap ${max_usd})", ""]
    write_text_atomic(out / "bakeoff.md", "\n".join(md))
    return 0, rep
