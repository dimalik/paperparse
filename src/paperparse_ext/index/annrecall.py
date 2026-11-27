"""Recall check of first-stage indexes against exact search (gate G-ANN; PKG-174).

Queries: ``bench/sets/qvecs/<set>.npy`` (real query vectors, ``[n, dim]``) when present, plus
``RECORD_QUERIES`` seeded record vectors, each with its own row excluded. The truth is the exact top
100 of ``FlatShards.search_many``. Every (build, search-time parameter) combination is run one query
at a time with FAISS on one thread (``faiss.omp_set_num_threads(1)``) through the whole pipeline
(first stage + exact rescoring + the delta); its latency is the wall time of that call.

Recall is computed over *distinct texts* and is *tie-aware* (``RECALL_RULE``): both the exact list
(fetched to 2 × 100) and the returned list are de-duplicated by the record's ``text_sha256`` (the
row map's 8-byte prefix; rows without one count by row), and a returned text counts for recall@k when
its exact cosine is at least the k-th distinct exact cosine minus ``TIE_EPS`` — so equal texts and
exact vector ties are never counted as misses for picking another copy.

Choice rule (``choose``): a combination passes when recall@100 ≥ 0.95, recall@10 ≥ 0.97 and p95 ≤
120 ms (``index.json: gates`` may change the three thresholds; they are measurements). Per type the
passing combination with the lowest p95 wins (ties: less RAM, then the order of the grid); the
default is the passing type with the lowest p95 (ties to the smaller RAM). No type passes → the
type with the best recall@100 (then recall@10) is the default and the gate fails.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

__all__ = ["RECORD_QUERIES", "TRUTH_K", "TIE_EPS", "THRESHOLDS", "record_queries", "load_qvecs", "truth",
           "recall_at", "measure", "dedupe", "RECALL_RULE", "choose", "percentile", "LATENCY_HOOK", "clock"]

RECORD_QUERIES = 1000
TRUTH_K = 100
TIE_EPS = 1e-5
RECALL_RULE = "distinct texts (text_sha256), tie-aware (a hit counts when its exact cosine ≥ the k-th exact cosine − 1e-5)"
THRESHOLDS = {"ann_recall_at_100": 0.95, "ann_recall_at_10": 0.97, "ann_p95_ms": 120.0}
clock = time.perf_counter
LATENCY_HOOK = None  # tests: ``(type, key, combo, measured_ms) -> ms`` (injected timings)


def percentile(values, q: int) -> float:
    """Nearest rank (deterministic)."""
    if not len(values):
        return 0.0
    s = sorted(values)
    k = max(1, -(-q * len(s) // 100))
    return float(s[k - 1])


def record_queries(n_rows: int, live: np.ndarray | None, count: int, seed: int) -> np.ndarray:
    """``count`` seeded live row numbers (sorted)."""
    cand = np.arange(n_rows) if live is None else np.nonzero(live)[0]
    if cand.size <= count:
        return cand.astype(np.int64)
    return np.sort(np.random.default_rng(seed).choice(cand, size=count, replace=False)).astype(np.int64)


def load_qvecs(path: Path, dim: int) -> np.ndarray | None:
    """Real query vectors when the file exists and has the set's width (else None)."""
    try:
        q = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None
    if q.ndim != 2 or q.shape[1] != dim or not q.shape[0]:
        return None
    q = q.astype(np.float32)
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def dedupe(rows, scores, sha8: np.ndarray | None, k: int) -> list[float]:
    """Scores of the first ``k`` distinct texts of a best-first list."""
    seen, out = set(), []
    for r, s in zip(rows, scores):
        r = int(r)
        if r < 0 or not np.isfinite(s):
            break
        key = int(sha8[r]) if sha8 is not None and int(sha8[r]) else -(r + 1)
        if key in seen:
            continue
        seen.add(key)
        out.append(float(s))
        if len(out) == k:
            break
    return out


def truth(flat, Q: np.ndarray, exclude: np.ndarray, live: np.ndarray | None, sha8: np.ndarray | None = None,
          k: int = TRUTH_K) -> list[np.ndarray]:
    """Per query the exact cosines of the top ``k`` distinct texts (best first)."""
    rows, scores = flat.search_many(Q, 2 * k, exclude=exclude, row_mask=live)
    return [np.asarray(dedupe(rows[i], scores[i], sha8, k), dtype=np.float64) for i in range(Q.shape[0])]


def recall_at(got_scores: list[float], truth_scores: np.ndarray, k: int) -> float:
    t = truth_scores[:k]
    t = t[np.isfinite(t)]
    if not t.size:
        return 1.0
    kk = int(t.size)
    thr = float(t[-1]) - TIE_EPS
    return min(1.0, sum(1 for s in got_scores[:kk] if s >= thr) / kk)


def measure(di, stage, combos: list[dict], Q: np.ndarray, exclude: np.ndarray, truth_scores: list,
            *, limit: int = TRUTH_K, log=None) -> list[dict]:
    """One row per combination: recall@10, recall@100, p50 / p95 latency (ms), queries."""
    try:
        import faiss
        threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
    except ImportError:  # pragma: no cover - a first stage is only measured when FAISS imports
        faiss, threads = None, None
    live = di.live
    sha8 = di.rowmap.sha8 if di.rowmap is not None else None
    out = []
    try:
        for combo in combos:
            lat, r10, r100 = [], [], []
            for i in range(Q.shape[0]):
                own = int(exclude[i])
                lim = limit + (1 if own >= 0 else 0)
                eff = stage.effective(lim, combo)
                t0 = clock()
                hits = stage.search(Q[i], lim, row_mask=live, params=combo, eff=eff)
                if stage.covered < di.shards.n:
                    hits += di.flat.search(Q[i], lim, row_mask=live, lo=stage.covered)
                    hits.sort(key=lambda h: (-h[1], h[0]))
                ms = (clock() - t0) * 1000.0
                if LATENCY_HOOK is not None:
                    ms = LATENCY_HOOK(stage.kind, stage.key, combo, ms)
                kept = [(r, s) for r, s in hits if r != own][:limit]
                scores = dedupe([r for r, _ in kept], [s for _, s in kept], sha8, limit)
                lat.append(ms)
                r10.append(recall_at(scores, truth_scores[i], 10))
                r100.append(recall_at(scores, truth_scores[i], 100))
            eff = stage.effective(limit, combo)
            row = {"type": stage.kind, "key": stage.key, "ef_search": eff.get("ef_search"),
                   "nprobe": eff.get("nprobe"), "rescore": combo.get("rescore"),
                   "rescore_effective": eff["rescore"], "queries": int(Q.shape[0]),
                   "recall_at_10": round(float(np.mean(r10)), 4) if r10 else None,
                   "recall_at_100": round(float(np.mean(r100)), 4) if r100 else None,
                   "p50_ms": round(percentile(lat, 50), 3), "p95_ms": round(percentile(lat, 95), 3),
                   "recall_rule": "distinct texts, tie-aware"}
            out.append(row)
            if log:
                log(f"{stage.kind} {stage.key} {combo}: recall@10 {row['recall_at_10']}, recall@100 "
                    f"{row['recall_at_100']}, p95 {row['p95_ms']} ms")
    finally:
        if faiss is not None and threads:
            faiss.omp_set_num_threads(threads)
    return out


def _passes(r: dict, thr: dict) -> bool:
    return (r.get("recall_at_100") is not None and r["recall_at_100"] >= thr["ann_recall_at_100"]
            and r["recall_at_10"] >= thr["ann_recall_at_10"] and r["p95_ms"] <= thr["ann_p95_ms"])


def choose(rows: list[dict], thr: dict | None = None) -> dict:
    """``{default, per_type, gate_ok}`` from sweep rows (each with ``type``, ``key``, recalls, ``p95_ms``,
    ``ram_bytes``); marks ``passes`` on every row."""
    thr = {**THRESHOLDS, **(thr or {})}
    per_type: dict = {}
    for i, r in enumerate(rows):
        r["passes"] = _passes(r, thr)
        r["_i"] = i
    for t in sorted({r["type"] for r in rows}):
        mine = [r for r in rows if r["type"] == t]
        ok = [r for r in mine if r["passes"]]
        if ok:
            best = min(ok, key=lambda r: (r["p95_ms"], r.get("ram_bytes") or 0, r["_i"]))
        else:
            best = max(mine, key=lambda r: (r["recall_at_100"] or 0, r["recall_at_10"] or 0, -r["p95_ms"], -r["_i"]))
        per_type[t] = best
    passing = [b for b in per_type.values() if b["passes"]]
    if passing:
        default = min(passing, key=lambda r: (r["p95_ms"], r.get("ram_bytes") or 0, r["_i"]))
    elif per_type:
        default = max(per_type.values(), key=lambda r: (r["recall_at_100"] or 0, r["recall_at_10"] or 0,
                                                         -r["p95_ms"], -r["_i"]))
    else:
        default = None
    for r in rows:
        r.pop("_i", None)
    return {"default": default, "per_type": per_type, "gate_ok": bool(passing)}
