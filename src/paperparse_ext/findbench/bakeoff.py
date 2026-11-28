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
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

__all__ = ["bakeoff", "bakeoff_report", "first_line"]


def first_line(g4: dict) -> str | None:
    lead = sorted(g4.get("hosted_lead") or [], key=lambda x: -x["points"])
    if not lead or not g4.get("choice"):
        return None
    top = lead[0]
    return f"hosted arm {top['arm']} leads the best local arm ({g4['choice']}) by {top['points']:g} points"


def _arm_row(ev, name: str) -> dict:
    from .gates import PAPER_SETS, R20, RECORD_SETS
    rec = ev.mean(name, "primary_ndcg@10", ev.qids(RECORD_SETS))
    pap = ev.mean(name, R20, ev.qids(PAPER_SETS))
    return {"arm": name, "record_ndcg10": rec, "paper_recall20": pap, "status": (ev.ops.get(name) or {}).get("status")}


def bakeoff_report(ev, local: Sequence[str], hosted: Sequence[str], extras: dict | None = None) -> dict:
    """The bake-off table and selection on ``ev`` (``gates.Evidence``); ``extras``: ``{arm: {cut_share,
    cost_usd, model}}``."""
    from .gates import g4
    extras = extras or {}
    g = g4(ev, list(local), list(hosted))
    rows = []
    for name in list(local) + list(hosted):
        r = _arm_row(ev, name)
        r.update(kind="local" if name in local else "hosted (comparison)", qs_l_prime="not run",
                 **(extras.get(name) or {}))
        rows.append(r)
    fl = first_line(g)

    def civ(c):
        return "–" if not c or c.get("mean") is None else f"{c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] (n {c['n']})"

    md = ["| arm | kind | nDCG@10 (record sets) | Recall@20 (paper sets) | QS-L′ | cut inputs | query cost $ |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        cut = r.get("cut_share")
        md.append(f"| {r['arm']} | {r['kind']} | {civ(r['record_ndcg10'])} | {civ(r['paper_recall20'])} | not run | "
                  f"{'–' if cut is None else f'{cut:.4f}'} | {r.get('cost_usd', 0.0):.4f} |")
    md.append("")
    md.append(f"Selection (local arms only): **{g.get('choice')}** — {g.get('why')}"
              + (" (unreviewed)" if not ev.reviewed else ""))
    return {"schema": "findbench-bakeoff/1", "first_line": fl, "choice": g.get("choice"), "g4": g, "arms": rows,
            "reviewed": bool(ev.reviewed), "table_md": "\n".join(md)}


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
    variants, pnotes = plan_step(2, inv, {"chosen": {}})
    variants = [v for v in variants if not v.get("derived_from")]
    notes += pnotes
    local = [v["name"] for v in variants if v.get("note") == "local"]
    hosted = [v["name"] for v in variants if v.get("note") == "hosted comparison arm"]
    if len(local) + len(hosted) < 2:
        return 2, {"error": "fewer than two arms with vectors and query vectors", "notes": notes}
    from .ladder import QVECS_DIR
    from .run import CachedEmbedder, QvecCache
    cache = QvecCache(root / QVECS_DIR)
    run_variants(store, queries, variants, root / RUNS_DIR,
                 embedders={v["name"]: (CachedEmbedder(cache, v["embedder"]), "") for v in variants}, log=log)
    ev = Evidence.load(root, queries, links=links, info=info)
    for v in variants:
        e = extras.setdefault(v["name"], {})
        e.update(model=v["embedder"], cut_share=_cut_share(root, v["embedder"]),
                 cost_usd=(extras.get(v["embedder"]) or {}).get("cost_usd", 0.0))
    rep = bakeoff_report(ev, local, hosted, extras)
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
