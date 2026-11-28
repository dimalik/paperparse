"""Recall check of first-stage indexes against exact search (gate G-ANN; PKG-174).

Queries: ``bench/sets/qvecs/<set>.npy`` (real query vectors, ``[n, dim]``) when present, plus
``RECORD_QUERIES`` seeded record vectors, each with its own row excluded. Recall is reported for all
queries and, separately, for the real ones (``*_real``).

**Symmetric recall** (``RECALL_RULE``; C-rule of the PKG-174 review). The truth is the exact list and
the measured list is the full pipeline's (first stage + exact rescoring + the delta), both fetched to
the same depth (``2 × 100`` rows), both de-duplicated by the record's text hash (the row map's 8-byte
``text_sha256`` prefix; rows without one count by row), both cut to ``k`` distinct texts. recall@k =
(measured texts whose exact cosine ≥ the k-th truth cosine − ``TIE_EPS``) / min(k, |truth|), so
exact search scores 1.0 on any corpus, duplicates and ties included. Queries whose truth has fewer
than 100 distinct texts are counted (``truth_short``). The measured call uses the effective
parameters of a production call (``limit`` 100); its rescoring depth is raised to the fetch depth
only when it is smaller (``rescore_recall``).

**Latency** is a separate call at production depth (``limit`` 100, plus the own row), one query at a
time with FAISS on one thread; ``candidates_mean`` is the mean number of ids FAISS actually returned
(``efSearch`` below ``k`` returns fewer good ones). **Open cost** per build, measured in-process with a
warm page cache (a lower bound for a cold query process): ``open_ms`` (open the
index files, build the in-memory index) and ``open_rss_mb`` (resident memory added by opening).

**Choice** (``choose``): a combination passes when recall@100 ≥ 0.95, recall@10 ≥ 0.97 and p95 ≤ 120
ms (``index.json: gates`` may change these measurement thresholds). The ranking key is p95 + open_ms
(one query per process, today's CLI), or p95 alone when ``index.json: ann.resident`` is true (a
long-lived query process); the rule used is echoed. Per type the passing combination with the lowest
key wins (ties: less RAM, then grid order); the default is the passing type with the lowest key (ties
to the smaller RAM). No type passes → the best recall@100 (then recall@10, then the lowest key) and
the gate fails (advisory).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

__all__ = ["RECORD_QUERIES", "TRUTH_K", "TIE_EPS", "THRESHOLDS", "RECALL_RULE", "record_queries", "load_qvecs",
           "truth", "recall_at", "dedupe", "measure", "choose", "percentile", "LATENCY_HOOK", "OPEN_HOOK", "clock", "rss_mb",
           "rule_name"]

RECORD_QUERIES = 1000
TRUTH_K = 100
DEPTH = 2 * TRUTH_K
TIE_EPS = 1e-5
RECALL_RULE = ("symmetric: truth and measured lists fetched to 2×100 rows, de-duplicated by text_sha256, cut to k; "
               "tie-aware (a hit counts when its exact cosine ≥ the k-th truth cosine − 1e-5); denominator min(k, |truth|)")
THRESHOLDS = {"ann_recall_at_100": 0.95, "ann_recall_at_10": 0.97, "ann_p95_ms": 120.0}
clock = time.perf_counter
LATENCY_HOOK = None  # tests: ``(type, key, combo, measured_ms) -> ms`` (injected timings)
OPEN_HOOK = None  # tests: ``(type, key, measured_open_ms) -> ms`` (injected open cost)


def percentile(values, q: int) -> float:
    """Nearest rank (deterministic)."""
    if not len(values):
        return 0.0
    s = sorted(values)
    k = max(1, -(-q * len(s) // 100))
    return float(s[k - 1])


def rss_mb() -> float:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * 4096 / 1e6
    except (OSError, ValueError, IndexError):
        return 0.0


def rule_name(resident: bool) -> str:
    return "p95 (resident query process)" if resident else "p95 + open_ms (one query per process)"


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


def dedupe(hits, sha8: np.ndarray | None, k: int, exclude: int = -1) -> list[float]:
    """Scores of the first ``k`` distinct texts of a best-first ``[(row, score)]`` list."""
    seen, out = set(), []
    for r, s in hits:
        r = int(r)
        if r == exclude:
            continue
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
    """Per query the exact cosines of the top ``k`` distinct texts (best first), fetched to ``2k`` rows."""
    lists = flat.search_many(Q, 2 * k, exclude=exclude, row_mask=live)
    return [np.asarray(dedupe(h, sha8, k), dtype=np.float64) for h in lists]


def recall_at(got_scores: list[float], truth_scores, k: int) -> float:
    """Measured distinct-text scores (best first) against the truth's: tie-aware, denominator min(k, |truth|)."""
    t = np.asarray(truth_scores, dtype=np.float64)[:k]
    if not t.size:
        return 1.0
    thr = float(t[-1]) - TIE_EPS
    return min(1.0, sum(1 for s in got_scores[:k] if s >= thr) / t.size)


def measure(di, stage, combos: list[dict], Q: np.ndarray, exclude: np.ndarray, truth_scores: list,
            *, n_real: int = 0, limit: int = TRUTH_K, log=None) -> list[dict]:
    """One row per combination (see the module notes)."""
    try:
        import faiss
        threads = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
    except ImportError:  # exact search only
        faiss, threads = None, None
    sha8 = di.rowmap.sha8
    out = []
    try:
        for combo in combos:
            lat, r10, r100, cands = [], [], [], []
            eff0 = stage.effective(limit + 1, combo)
            for i in range(Q.shape[0]):
                own = int(exclude[i])
                lim = limit + (1 if own >= 0 else 0)
                eff = dict(eff0)
                if "rescore" in eff:
                    eff["rescore"] = max(eff["rescore"], DEPTH + 1)
                deep, _ = di.search(Q[i], DEPTH + 1, params=combo, stage=stage, eff=eff)  # untimed: recall
                got = dedupe(deep, sha8, limit, own)
                r10.append(recall_at(got, truth_scores[i], 10))
                r100.append(recall_at(got, truth_scores[i], 100))
                t0 = clock()
                di.search(Q[i], lim, params=combo, stage=stage)  # timed: production depth and parameters
                ms = (clock() - t0) * 1000.0
                if LATENCY_HOOK is not None:
                    ms = LATENCY_HOOK(stage.kind, stage.key, combo, ms)
                lat.append(ms)
                if stage.last_candidates is not None:
                    cands.append(stage.last_candidates)
            eff = stage.effective(limit + 1, combo)
            real = slice(0, n_real)
            row = {"type": stage.kind, "key": stage.key, "ef_search": eff.get("ef_search"),
                   "nprobe": eff.get("nprobe"), "rescore": combo.get("rescore"),
                   "rescore_effective": eff.get("rescore"),
                   "rescore_recall": max(eff["rescore"], DEPTH + 1) if "rescore" in eff else None,
                   "candidates_mean": round(float(np.mean(cands)), 1) if cands else None,
                   "queries": int(Q.shape[0]),
                   "recall_at_10": round(float(np.mean(r10)), 4) if r10 else None,
                   "recall_at_100": round(float(np.mean(r100)), 4) if r100 else None,
                   "queries_real": n_real,
                   "recall_at_10_real": round(float(np.mean(r10[real])), 4) if n_real else None,
                   "recall_at_100_real": round(float(np.mean(r100[real])), 4) if n_real else None,
                   "truth_short": int(sum(1 for t in truth_scores if len(t) < TRUTH_K)),
                   "p50_ms": round(percentile(lat, 50), 3), "p95_ms": round(percentile(lat, 95), 3),
                   "recall_rule": "symmetric, distinct texts, tie-aware"}
            out.append(row)
            if log:
                log(f"{stage.kind} {stage.key} {combo}: recall@10 {row['recall_at_10']}, recall@100 "
                    f"{row['recall_at_100']}, p95 {row['p95_ms']} ms, candidates {row['candidates_mean']}")
    finally:
        if faiss is not None and threads:
            faiss.omp_set_num_threads(threads)
    return out


def _passes(r: dict, thr: dict) -> bool:
    return (r.get("recall_at_100") is not None and r["recall_at_100"] >= thr["ann_recall_at_100"]
            and r["recall_at_10"] >= thr["ann_recall_at_10"] and r["p95_ms"] <= thr["ann_p95_ms"])


def choose(rows: list[dict], thr: dict | None = None, *, resident: bool = False) -> dict:
    """``{default, per_type, gate_ok, rule}`` from sweep rows (``type``, ``key``, recalls, ``p95_ms``,
    ``open_ms``, ``ram_bytes``); marks ``passes`` and ``rank_ms`` on every row."""
    thr = {**THRESHOLDS, **(thr or {})}
    per_type: dict = {}
    for i, r in enumerate(rows):
        r["passes"] = _passes(r, thr)
        r["rank_ms"] = round(r["p95_ms"] + (0.0 if resident else float(r.get("open_ms") or 0.0)), 3)
        r["_i"] = i

    def key(r):
        return r["rank_ms"], r.get("ram_bytes") or 0, r["_i"]

    def best_recall(r):
        return r["recall_at_100"] or 0, r["recall_at_10"] or 0, -r["rank_ms"], -r["_i"]

    for t in sorted({r["type"] for r in rows}):
        mine = [r for r in rows if r["type"] == t]
        ok = [r for r in mine if r["passes"]]
        per_type[t] = min(ok, key=key) if ok else max(mine, key=best_recall)
    passing = [b for b in per_type.values() if b["passes"]]
    if passing:
        default = min(passing, key=key)
    elif per_type:
        default = max(per_type.values(), key=best_recall)
    else:
        default = None
    for r in rows:
        r.pop("_i", None)
    return {"default": default, "per_type": per_type, "gate_ok": bool(passing), "rule": rule_name(resident)}
