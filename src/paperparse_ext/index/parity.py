"""Serving parity (G-PAR) and latency (G-REL) of a release, on the server (full) and the laptop (sample)
(design [D85] §8.2; PKG-20261127-184).

``parity --index DIR --serving``: ``N_TEXTS`` seeded records of the base kinds of the default vector set are
embedded through the local query embedder (``corpus.embed.query_embedder``; a local endpoint is required) with
the model's document template, cut to the set's width, and compared with their stored vectors by cosine. Full
release: median ≥ 0.999 and minimum ≥ 0.995 (same weights, same server stack). Sample: median ≥ 0.99, 5th
percentile ≥ 0.98, and top-10 overlap ≥ 0.9 between exact dense search with the fresh query vector and with the
regression pack's cached query vector on ``N_QUERIES`` regression queries (the laptop may run a quantised build).
Then the reranker smoke (6 / 6, ``index.rerank_smoke``) when a local reranker is up.

``parity --index DIR --hosted-fallback`` (laptop; needs the key; < $0.01): the same measures with the sample
thresholds for the registry's hosted fallback of the default embedder; ``fallback_ok`` is recorded, and a failed
(or absent) fallback is removed from the corpus's resolution order (``defaults.hosted_fallback = null``).

``latency --index DIR [--n 100]``: the regression queries through ``scripts/paperparse-corpus search`` as
subprocesses (process start included) with the release defaults and local query models only
(``--query-embedder local --no-rerank-fallback`` on both passes; the gated baseline adds ``--no-rerank``). Full: p50 ≤ 1.5 s, p95 ≤ 3 s; sample: p50 ≤ 1.0 s, p95 ≤ 2.0 s (hybrid without
rerank; nearest-rank percentiles). With rerank: reported, not gated. Without a local query embedder the lexical
+ card path is measured (``--mode bm25``) and the dense part is reported ``not run: no local query embedder``.

Results go into ``release.json: gates`` of the copy measured (``G-PAR``, ``G-PAR-fallback``, ``G-REL``) and the
function's return value; nothing here is part of ``release_sha256``.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np

__all__ = ["THRESHOLDS", "LATENCY", "N_TEXTS", "N_QUERIES", "decide", "cosine_stats", "serving_parity",
           "parity_measures", "latency", "latency_decide", "regression_queries", "release_kind", "NO_LOCAL_QE",
           "rerank_parity_inputs"]

THRESHOLDS = {"full": {"median": 0.999, "min": 0.995}, "sample": {"median": 0.99, "p5": 0.98, "overlap": 0.9}}
LATENCY = {"full": {"p50": 1.5, "p95": 3.0}, "sample": {"p50": 1.0, "p95": 2.0}}
N_TEXTS = 200
N_QUERIES = 50
SEED = 20261127
TOP_K = 10
NO_LOCAL_QE = "not run: no local query embedder"


def release_kind(root: Path) -> str:
    from .release import load_release
    rel = load_release(root)
    if rel and rel.get("kind") in THRESHOLDS:
        return rel["kind"]
    try:
        cfg = json.loads((Path(root) / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    return "sample" if cfg.get("sample") else "full"


def _unit(m: np.ndarray, dim: int | None = None) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    if m.ndim == 1:
        m = m[None, :]
    if dim and m.shape[1] > dim:
        m = m[:, :dim]
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def cosine_stats(fresh: np.ndarray, stored: np.ndarray) -> dict:
    """Row-wise cosines of two ``[n, d]`` matrices (the fresh ones cut to the stored width) and their median,
    minimum and nearest-rank 5th percentile."""
    stored = _unit(stored)
    fresh = _unit(fresh, stored.shape[1])
    if fresh.shape != stored.shape:
        raise ValueError(f"parity: {fresh.shape} fresh vectors for {stored.shape} stored ones")
    cos = np.sum(fresh * stored, axis=1)
    s = np.sort(cos)
    k = max(1, -(-5 * len(s) // 100))
    return {"n": int(len(s)), "median": round(float(np.median(s)), 6) if len(s) else None,
            "min": round(float(s[0]), 6) if len(s) else None, "p5": round(float(s[k - 1]), 6) if len(s) else None}


def decide(kind: str, cos: dict, overlap: float | None) -> dict:
    """The G-PAR decision for ``kind`` (``full`` | ``sample``) from cosine stats and the mean top-10 overlap."""
    th = THRESHOLDS[kind]
    checks = []
    for name, v in (("median", cos.get("median")), ("min", cos.get("min")), ("p5", cos.get("p5"))):
        if name in th:
            checks.append({"name": f"cosine_{name}", "value": v, "threshold": th[name], "op": ">=",
                           "ok": v is not None and v >= th[name]})
    if "overlap" in th:
        checks.append({"name": f"top{TOP_K}_overlap", "value": overlap, "threshold": th["overlap"], "op": ">=",
                       "ok": overlap is not None and overlap >= th["overlap"]})
    return {"ok": bool(checks) and all(c["ok"] for c in checks), "kind": kind, "thresholds": th, "checks": checks}


def regression_queries(root: Path, n: int) -> list[dict]:
    """The first ``n`` queries of the regression pack, by qid."""
    from ..findbench.sets_common import read_text  # every open of bench files goes through the blind-path guard
    p = Path(root) / "bench" / "regress" / "queries.jsonl"
    if not p.is_file():
        return []
    rows = [json.loads(x) for x in read_text(p).splitlines() if x.strip()]
    return sorted((r for r in rows if r.get("query")), key=lambda r: str(r.get("qid")))[:n]


def _sample_rows(root: Path, store, vset: str, n: int, seed: int) -> tuple[list[str], list[str], np.ndarray]:
    """``(chunk ids, texts as embedded, stored vectors)`` of ``n`` seeded live rows of the base kinds whose record
    text still matches what was embedded."""
    from ..corpus import vindex
    from ..corpus.chunker import BASE_KINDS
    from ..corpus.vecstore import VecStore
    vs = VecStore(Path(root) / "vectors" / vset)
    rm = vindex.load_rowmap(vs, **vindex.record_sources(Path(root), vs, store), save=False)
    sh = vindex.ShardSet(vs)
    ok = rm.known().copy()
    km = rm.kind_mask(BASE_KINDS)
    if km is not None:
        ok &= km
    tomb = vs.tombstones()
    ok[tomb[tomb < rm.n]] = False
    rows = np.nonzero(ok)[0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(rows)
    ids, texts, picked = [], [], []
    for i in range(0, len(order), 4 * n):
        part = [int(r) for r in order[i:i + 4 * n]]
        got = store.get_chunks([rm.chunk_id(r) for r in part])
        for r in part:
            c = got.get(rm.chunk_id(r))
            if not c or not (c.get("text_embed") or "").strip():
                continue
            if int((c.get("text_sha256") or "0")[:16], 16) != int(rm.sha8[r]):
                continue  # the record changed since it was embedded: not a parity sample
            ids.append(rm.chunk_id(r))
            texts.append(c["text_embed"])
            picked.append(r)
            if len(picked) == n:
                break
        if len(picked) == n:
            break
    order_rows = np.asarray(picked, dtype=np.int64)
    return ids, texts, sh.gather(order_rows) if len(order_rows) else np.zeros((0, sh.dim), dtype=np.float32)


def _overlap(store, model_id: str, vset: str, dim: int, pairs: list[tuple[np.ndarray, np.ndarray]]) -> float | None:
    from ..corpus.search import DEFAULT_KINDS
    vals = []
    for fresh, cached in pairs:
        a = store.dense_search(model_id, _unit(fresh, dim)[0].astype(np.float32), kinds=list(DEFAULT_KINDS), limit=TOP_K,
                               params={"vector_set": vset, "first_stage": "flat"})
        b = store.dense_search(model_id, _unit(cached, dim)[0].astype(np.float32), kinds=list(DEFAULT_KINDS),
                               limit=TOP_K, params={"vector_set": vset, "first_stage": "flat"})
        if not b:
            continue
        vals.append(len({c for c, _ in a} & {c for c, _ in b}) / min(TOP_K, len(b)))
    return round(float(np.mean(vals)), 6) if vals else None


def parity_measures(root: Path, store, embedder, *, vset: str, model_id: str, kind: str, n: int = N_TEXTS,
                    n_queries: int = N_QUERIES, seed: int = SEED) -> dict:
    """Cosine stats on ``n`` records and (sample) the top-10 overlap on ``n_queries`` regression queries with a
    cached query vector, for ``embedder`` (``embed_texts(texts) -> [n, d]`` with the document template,
    ``embed_query(text) -> [d]``)."""
    ids, texts, stored = _sample_rows(root, store, vset, n, seed)
    if not ids:
        return {"error": f"no live record with a current vector in vectors/{vset}", "n_texts": 0}
    fresh = np.asarray(embedder.embed_texts(texts), dtype=np.float32)
    cos = cosine_stats(fresh, stored)
    overlap, nq = None, 0
    if "overlap" in THRESHOLDS[kind]:
        from ..findbench.run import QvecCache
        cache = QvecCache(Path(root) / "bench" / "regress" / "qvecs")
        pairs = []
        for q in regression_queries(root, n_queries):
            cv = cache.get(model_id.split("@")[0], q["query"])
            if cv is None:
                continue
            pairs.append((np.asarray(embedder.embed_query(q["query"]), dtype=np.float32), cv))
        nq = len(pairs)
        overlap = _overlap(store, model_id, vset, stored.shape[1], pairs) if pairs else None
    return {"cosine": cos, "overlap": overlap, "n_texts": len(ids), "n_queries": nq, "vector_set": vset}


def serving_parity(root: Path, embedder, *, kind: str | None = None, store=None, vset: str | None = None,
                   model_id: str | None = None, reranker=None, n: int = N_TEXTS, n_queries: int = N_QUERIES,
                   seed: int = SEED) -> dict:
    """G-PAR for ``embedder`` against the release's default vector set (``vset``), plus the reranker smoke when a
    ``reranker`` is given."""
    from ..corpus.db import open_db
    from ..findbench.run import vector_set_of
    from .release import load_release
    root = Path(root)
    kind = kind or release_kind(root)
    d = (load_release(root) or {}).get("defaults") or {}
    model_id = model_id or d.get("embedder") or getattr(embedder, "model_id", None)
    if not model_id:
        return {"ok": False, "error": "no default embedder in release.json (defaults.embedder)"}
    vset = vset or vector_set_of({"embedder": model_id, "text_form": d.get("text_form"),
                                  "vector_form": d.get("vector_form")})
    own = store is None
    store = store or open_db(root / "corpus.sqlite")
    try:
        m = parity_measures(root, store, embedder, vset=vset, model_id=model_id, kind=kind, n=n,
                            n_queries=n_queries, seed=seed)
    finally:
        if own:
            store.close()
    if m.get("error"):
        return {"ok": False, "kind": kind, "model_id": model_id, **m}
    out = {**decide(kind, m["cosine"], m["overlap"]), "model_id": model_id, **m}
    if reranker is not None:
        from .rerank_smoke import SmokeError, load_smoke, smoke
        try:
            sm = smoke(reranker, load_smoke(), getattr(reranker, "model_id", None))
            out["rerank_smoke"] = {"ok": bool(sm.get("ok")), "order_ok": sm.get("order_ok"), "of": sm.get("of")}
        except (SmokeError, Exception) as e:  # noqa: BLE001 - the smoke's own failure is a failed smoke
            out["rerank_smoke"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out["ok"] = out["ok"] and out["rerank_smoke"]["ok"]
    else:
        out["rerank_smoke"] = "not run: no local reranker"
    return out


# --- latency --------------------------------------------------------------------------------------

def _nearest(values: list[float], q: int) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[max(1, -(-q * len(s) // 100)) - 1]


def latency_decide(kind: str, seconds: list[float]) -> dict:
    th = LATENCY[kind]
    p50, p95 = _nearest(seconds, 50), _nearest(seconds, 95)
    ok = p50 is not None and p95 is not None and p50 <= th["p50"] and p95 <= th["p95"]
    return {"ok": ok, "kind": kind, "n": len(seconds), "p50_s": None if p50 is None else round(p50, 4),
            "p95_s": None if p95 is None else round(p95, 4), "thresholds_s": th}


def _default_script() -> Path:
    from .layout import repo_root
    return repo_root() / "scripts" / "paperparse-corpus"


def _timer(argv: list[str]) -> float:
    t0 = time.perf_counter()
    r = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                       timeout=600)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"search exited {r.returncode}")
    return dt


def latency(root: Path, *, n: int = 100, kind: str | None = None, local_qe: bool, rerank_local: bool = False,
            timer: Callable[[list[str]], float] | None = None, script: Path | None = None) -> dict:
    """G-REL (see the module notes). ``timer(argv) -> seconds`` runs one search (tests inject timings)."""
    root = Path(root)
    kind = kind or release_kind(root)
    timer = timer or _timer
    qs = regression_queries(root, n)
    if not qs:
        return {"ok": False, "kind": kind, "error": "no regression queries (bench/regress/queries.jsonl)"}
    base = [str(script or _default_script()), "search"]
    # both passes: local query models only (no hosted embedder, no hosted rerank fallback); the gated baseline
    # also turns a default reranker off (hybrid without rerank, design §8.2)
    tail = ["--corpus", str(root), "--query-embedder", "local", "--no-rerank-fallback"]
    no_rr = ["--no-rerank"]
    if not local_qe:
        tail += ["--mode", "bm25"]
    errors = 0
    secs = []
    for q in qs:
        try:
            secs.append(float(timer([*base, q["query"], *tail, *no_rr])))
        except Exception:  # noqa: BLE001 - a failed search is counted, not timed
            errors += 1
    res = latency_decide(kind, secs)
    res["errors"] = errors
    if errors:
        res["ok"] = False
    res["path"] = "hybrid (release defaults, local query models)" if local_qe else "lexical + card (bm25)"
    res["dense"] = "ran" if local_qe else NO_LOCAL_QE
    if not local_qe:
        res["gated"] = False  # the dense part did not run: reported, exit 0
    if rerank_local and local_qe:
        from .release import load_release
        rr = ((load_release(root) or {}).get("defaults") or {}).get("rerank") or {}
        rr_args = ["--rerank", *([rr["model"]] if rr.get("model") else [])]
        if isinstance(rr.get("pool"), int):
            rr_args += ["--rerank-pool", str(rr["pool"])]
        rs = []
        for q in qs:
            try:
                rs.append(float(timer([*base, q["query"], *tail, *rr_args])))
            except Exception:  # noqa: BLE001
                pass
        r = latency_decide(kind, rs)
        res["rerank"] = {"p50_s": r["p50_s"], "p95_s": r["p95_s"], "n": r["n"], "gated": False}
    else:
        res["rerank"] = "not run: no local reranker" if local_qe else NO_LOCAL_QE
    return res


# --- hosted rerank fallback (PKG-179 ``rerank-parity`` on the bench's run files) ---------------------------

def rerank_parity_inputs(root: Path, model: str, pool: int | None, out_dir: Path) -> dict:
    """The inputs of ``paperparse-corpus rerank-parity`` from the bench's run file of the adopted rerank variant
    (``bench/runs/rerank-<model>@<pool>.jsonl``, step 10 of PKG-181; tier B of the release): ``queries.jsonl``
    (qid, query) and ``local.jsonl`` (qid, items = the record hits' chunk ids and local rerank scores). Only
    record-unit lines (no ``unit_id``) of the regression pack's queries are used (query text read only from
    ``bench/regress/queries.jsonl`` through the blind-path guard; held-out sets are never opened): their reranked
    text is the record's header and body, which ``rerank-parity`` reads from the corpus. Returns ``{queries, local_scores, n, variant}`` or ``{error}``."""
    from ..findbench.ladder import RUNS_DIR
    root, out_dir = Path(root), Path(out_dir)
    runs = root / RUNS_DIR
    cands = [runs / f"rerank-{model}@{pool}.jsonl"] if pool else sorted(runs.glob(f"rerank-{model}@*.jsonl"))
    f = next((c for c in cands if c.is_file()), None)
    if f is None:
        return {"error": f"no bench run file of rerank-{model}@{pool or '*'} under {RUNS_DIR} (bring bench/ back, or "
                         f"pull --tier B)"}
    from ..findbench.sets_common import read_text
    qtext = {str(q["qid"]): q["query"] for q in regression_queries(root, 10 ** 9)}  # the pack only, never held-out sets
    qs, loc = [], []
    for line in read_text(f).splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        hits = [h for h in d.get("hits") or [] if h.get("chunk_id") and not h.get("unit_id")
                and isinstance(h.get("score"), (int, float))]
        q = qtext.get(str(d.get("qid")))
        if q and len(hits) > TOP_K:
            qs.append({"qid": d["qid"], "query": q})
            loc.append({"qid": d["qid"], "items": [{"id": h["chunk_id"], "score": h["score"]} for h in hits]})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "queries.jsonl").write_text("".join(json.dumps(x) + "\n" for x in qs), encoding="utf-8")
    (out_dir / "local.jsonl").write_text("".join(json.dumps(x) + "\n" for x in loc), encoding="utf-8")
    return {"queries": str(out_dir / "queries.jsonl"), "local_scores": str(out_dir / "local.jsonl"), "n": len(qs),
            "variant": f.stem}
