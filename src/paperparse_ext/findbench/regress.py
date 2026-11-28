"""Regression pack (design [D85] §9.5; PKG-20261127-181): ``bench/regress/`` and ``paperparse-findbench regress
--index DIR [--update]``.

The pack: ``queries.jsonl`` (G150 + ``N_WIDER`` seeded wider queries), ``qvecs/<slug>.npy`` (their query
vectors per arm: no embedder is ever needed), ``variants.json`` (the chosen non-rerank variants,
``findbench-variants/3``), ``judgments.jsonl`` (the judged pairs of these queries, frozen with the pack)
and ``baseline.json`` (``build_id`` of the index, per variant: pooled nDCG@10, nDCG@10 per slice
``<set>/<type>``, first-stage recall@100 against exact search when the variant has a first stage, latency
p50 / p95). ``regress`` re-runs the variants into ``bench/regress/last/`` (fresh every time), compares with
the baseline and exits 1 when pooled nDCG@10 drops by more than ``MAX_POOLED_DROP``, any slice by more than
``MAX_SLICE_DROP``, a first-stage recall@100 is below ``MIN_FIRST_STAGE_RECALL`` or a p95 rose by more than
``MAX_P95_RISE``; ``--update`` (explicit) rewrites the baseline. A baseline is never compared across build
ids (exit 2). Each index carries its own baseline (the full release on the server, the sample on the laptop).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .run import CachedEmbedder, QvecCache, vector_set_of

__all__ = ["PACK", "N_WIDER", "freeze_pack", "measure", "regress", "compare", "first_stage_recall", "pack_sha256",
           "MAX_POOLED_DROP", "MAX_SLICE_DROP", "MIN_FIRST_STAGE_RECALL", "MAX_P95_RISE"]

PACK = "bench/regress"
N_WIDER = 300
MAX_POOLED_DROP = 0.015
MAX_SLICE_DROP = 0.04
MIN_FIRST_STAGE_RECALL = 0.95
MAX_P95_RISE = 0.50
FIRST_STAGES = ("hnsw", "binary", "ivfpq")


def _build_id(root: Path) -> str | None:
    from .sets_common import read_text
    p = Path(root) / "index.json"
    return json.loads(read_text(p)).get("build_id") if p.is_file() else None


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    from paperparse_ext.index.layout import dumps_line, write_text_atomic

    from .sets_common import guard_path
    write_text_atomic(guard_path(path), "".join(dumps_line(r) + "\n" for r in rows))


def freeze_pack(root: Path, queries: Sequence[dict], variants: Sequence[dict], *, seed: int = 20261127,
                n_wider: int = N_WIDER, judgments: Path | None = None) -> dict:
    """Write the pack's queries, query vectors, variants and judgments (not the baseline)."""
    from .ladder import QVECS_DIR
    from .sets_common import hkey, read_jsonl
    root = Path(root)
    pack = root / PACK
    pack.mkdir(parents=True, exist_ok=True)
    core = [q for q in queries if "core" in (q.get("_sets") or [])]
    wider = sorted((q for q in queries if "core" not in (q.get("_sets") or [])),
                   key=lambda q: hkey(seed, "regress", q["qid"]))[:n_wider]
    pick = sorted(core + wider, key=lambda q: q["qid"])
    _write_jsonl(pack / "queries.jsonl", pick)
    variants = [dict(v) for v in variants if not v.get("rerank")]
    from paperparse_ext.index.layout import write_json_atomic
    write_json_atomic(pack / "variants.json", {"schema": "findbench-variants/3", "variants": variants})
    src, dst = QvecCache(root / QVECS_DIR), QvecCache(pack / "qvecs")
    n_vec = {}
    for model in sorted({v["embedder"] for v in variants if v.get("embedder")}):
        vecs = {}
        for q in pick:
            v = src.get(model, q["query"])
            if v is not None:
                vecs[src.key_for(model, q["query"])] = v
        if vecs:
            dst.add(model, vecs)
        n_vec[model] = dst.has(model)
    jl = read_jsonl(judgments) if judgments and Path(judgments).is_file() else []
    keep = {q["qid"] for q in pick}
    _write_jsonl(pack / "judgments.jsonl", [j for j in jl if j.get("qid") in keep])
    return {"queries": len(pick), "core": len(core), "wider": len(wider), "variants": [v["name"] for v in variants],
            "qvecs": n_vec}


def first_stage_recall(store, variant: dict, cache: QvecCache, queries: Sequence[dict], *, k: int = 100) -> float | None:
    """Mean recall@k of the variant's first stage against exact search (flat shards) on the pack's query
    vectors, symmetric as the ann stage measures it (``index.annrecall``): both lists fetched to 2k rows,
    deduplicated by the record's text hash, cut to k distinct texts, tie-aware, denominator min(k, |truth|).
    None when the variant has no first stage."""
    fs = variant.get("first_stage")
    if fs not in FIRST_STAGES or not variant.get("embedder"):
        return None
    from paperparse_ext.corpus.search import DEFAULT_KINDS
    from paperparse_ext.index.annrecall import dedupe, recall_at
    emb = CachedEmbedder(cache, variant["embedder"], dims=(variant.get("vector_form") or {}).get("dims"))
    vs = vector_set_of(variant)
    rec = []
    for q in queries:
        try:
            qv = emb.embed_query(q["query"])
        except Exception:  # noqa: BLE001 - a query without a vector is not measured
            continue
        base = {"vector_set": vs}
        exact = store.dense_search(variant["embedder"], qv, kinds=list(DEFAULT_KINDS), limit=2 * k,
                                   params={**base, "first_stage": "flat"})
        got = store.dense_search(variant["embedder"], qv, kinds=list(DEFAULT_KINDS), limit=2 * k,
                                 params={**base, "first_stage": fs})
        ids = list(dict.fromkeys([c for c, _ in exact] + [c for c, _ in got]))
        row = {c: i for i, c in enumerate(ids)}
        shas = store.chunk_shas(ids) if hasattr(store, "chunk_shas") else {}
        sha8 = np.array([int((shas.get(c) or "0")[:16] or "0", 16) for c in ids], dtype=np.uint64)
        t = dedupe([(row[c], sc) for c, sc in exact], sha8, k)
        if t:
            rec.append(recall_at(dedupe([(row[c], sc) for c, sc in got], sha8, k), t, k))
    return float(np.mean(rec)) if rec else None


def pack_sha256(root: Path) -> str:
    """sha256 over the pack's queries, variants, judgments and query vectors (what the baseline measured)."""
    import hashlib
    pack = Path(root) / PACK
    h = hashlib.sha256()
    files = [pack / "queries.jsonl", pack / "variants.json", pack / "judgments.jsonl"]
    files += sorted((pack / "qvecs").glob("*")) if (pack / "qvecs").is_dir() else []
    for f in files:
        if f.is_file():
            h.update(f.relative_to(pack).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


def measure(root: Path, store, *, clock: Callable[[], float] | None = None, log=None) -> dict:
    """Run the pack's variants fresh and measure them (the baseline's shape)."""
    from .gates import Evidence
    from .judge import load_judgments, load_runs
    from .run import load_variants, run_variants
    from .sets_common import read_jsonl
    root = Path(root)
    pack = root / PACK
    if not (pack / "queries.jsonl").is_file():
        raise FileNotFoundError(f"no regression pack under {pack} (run bench --steps report first)")
    queries = read_jsonl(pack / "queries.jsonl")
    variants = load_variants(pack / "variants.json")
    cache = QvecCache(pack / "qvecs")
    last = pack / "last"
    if last.exists():
        shutil.rmtree(last)
    embs = {v["name"]: (CachedEmbedder(cache, v["embedder"], dims=(v.get("vector_form") or {}).get("dims")), "")
            for v in variants if v.get("embedder")}
    meta = run_variants(store, queries, variants, last, embedders=embs, log=log, clock=clock)
    judged = load_judgments(pack / "judgments.jsonl")
    sets = sorted({s for q in queries for s in (q.get("_sets") or [q.get("set")])})
    info = {"sets": {s: {"counts": True} for s in sets}}
    ev = Evidence.load(root, queries, judged=judged, runs=load_runs(last), info=info)
    out = {"build_id": _build_id(root), "pack_sha256": pack_sha256(root), "variants": {}}
    for v in variants:
        name = v["name"]
        sc = ev.scored.get(name) or {}
        vals = {q: s.get("primary_ndcg@10") for q, s in sc.items() if s.get("primary_ndcg@10") is not None}
        slices: dict = {}
        for qid, x in vals.items():
            q = ev.qmap[qid]
            for s in q.get("_sets") or [q.get("set")]:
                slices.setdefault(f"{s}/{q.get('type')}", []).append(x)
        lat = ((ev.ops.get(name) or {}).get("latency") or {}).get("total") or {}
        out["variants"][name] = {
            "status": (meta.get(name) or {}).get("status"), "n": len(vals),
            "pooled_ndcg10": float(np.mean(list(vals.values()))) if vals else None,
            "slices": {k: {"ndcg10": float(np.mean(x)), "n": len(x)} for k, x in sorted(slices.items())},
            "first_stage_recall100": first_stage_recall(store, v, cache, queries),
            "latency_ms": {"p50": lat.get("p50"), "p95": lat.get("p95")}}
    return out


def compare(base: dict, now: dict) -> list[str]:
    """The failures of ``now`` against ``base`` (empty: pass). A slice, value or count the baseline had and
    the run lacks (or has fewer queries for) is a failure too."""
    fails = []
    for name, b in (base.get("variants") or {}).items():
        n = (now.get("variants") or {}).get(name)
        if n is None or n.get("status") not in ("ok",):
            fails.append(f"{name}: did not run ({(n or {}).get('status')})")
            continue
        if (n.get("n") or 0) < (b.get("n") or 0):
            fails.append(f"{name}: {n.get('n')} queries scored, the baseline had {b.get('n')}")
        if b.get("pooled_ndcg10") is not None:
            if n.get("pooled_ndcg10") is None:
                fails.append(f"{name}: no pooled nDCG@10 (the baseline had {b['pooled_ndcg10']:.3f})")
            else:
                d = n["pooled_ndcg10"] - b["pooled_ndcg10"]
                if d < -MAX_POOLED_DROP - 1e-12:
                    fails.append(f"{name}: pooled nDCG@10 dropped {-d * 100:.1f} points ({b['pooled_ndcg10']:.3f} → "
                                 f"{n['pooled_ndcg10']:.3f}; limit {MAX_POOLED_DROP * 100:g})")
        for sl, bs in (b.get("slices") or {}).items():
            ns = (n.get("slices") or {}).get(sl)
            if ns is None:
                fails.append(f"{name}: slice {sl} missing (the baseline had n = {bs.get('n')})")
                continue
            if ns.get("n", 0) < bs.get("n", 0):
                fails.append(f"{name}: slice {sl} has {ns.get('n')} queries, the baseline had {bs.get('n')}")
            d = ns["ndcg10"] - bs["ndcg10"]
            if d < -MAX_SLICE_DROP - 1e-12:
                fails.append(f"{name}: slice {sl} nDCG@10 dropped {-d * 100:.1f} points ({bs['ndcg10']:.3f} → "
                             f"{ns['ndcg10']:.3f}; limit {MAX_SLICE_DROP * 100:g})")
        r, br = n.get("first_stage_recall100"), b.get("first_stage_recall100")
        if br is not None and r is None:
            fails.append(f"{name}: first-stage recall@100 not measured (the baseline had {br:.3f})")
        elif r is not None and r < MIN_FIRST_STAGE_RECALL:
            fails.append(f"{name}: first-stage recall@100 {r:.3f} < {MIN_FIRST_STAGE_RECALL}")
        bp, np95 = (b.get("latency_ms") or {}).get("p95"), (n.get("latency_ms") or {}).get("p95")
        if bp and np95 is None:
            fails.append(f"{name}: no p95 latency measured")
        elif bp and np95 > bp * (1 + MAX_P95_RISE):
            fails.append(f"{name}: p95 latency {np95:.1f} ms > {bp:.1f} ms × {1 + MAX_P95_RISE:g}")
    return fails


def regress(root: Path, store, *, update: bool = False, clock=None, log=None) -> tuple[int, dict]:
    """Under the index lock: ``_regress``; ``--update`` records the new baseline's hash in the bench manifest."""
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stage_bench import refresh_manifest
    from paperparse_ext.index.stages import Lock
    with Lock(Layout(root), "regress"):
        code, rep = _regress(Path(root), store, update=update, clock=clock, log=log)
        if update and code == 0:
            refresh_manifest(root)
    return code, rep


def _regress(root: Path, store, *, update: bool = False, clock=None, log=None) -> tuple[int, dict]:
    """``(exit code, report)``: 0 pass (or baseline written), 1 a regression, 2 no pack / no baseline /
    a baseline of another build."""
    from paperparse_ext.index.layout import write_json_atomic

    from .sets_common import read_text
    root = Path(root)
    pack = root / PACK
    bpath = pack / "baseline.json"
    build = _build_id(root)
    if not build:
        return 2, {"error": "index.json has no build_id: a baseline must name its build"}
    if not update:
        if not bpath.is_file():
            return 2, {"error": f"no baseline {bpath}: run regress --update once (explicit)"}
        base = json.loads(read_text(bpath))
        if base.get("build_id") != build:
            return 2, {"error": f"the baseline belongs to build {base.get('build_id')!r}, this index is {build!r}: "
                                f"a baseline is never compared across builds (regress --update writes this index's)"}
        if base.get("pack_sha256") != pack_sha256(root):
            return 2, {"error": "the regression pack changed since its baseline (the last bench report re-froze its "
                                "queries, variants, judgments or query vectors): run regress --update to re-baseline"}
    try:
        now = measure(root, store, clock=clock, log=log)
    except FileNotFoundError as e:
        return 2, {"error": str(e)}
    if update:
        write_json_atomic(bpath, now)
        return 0, {"updated": str(bpath), "baseline": now}
    fails = compare(base, now)
    return (1 if fails else 0), {"pass": not fails, "failures": fails, "build_id": build, "now": now}
