"""findbench metrics (design §5.6, PKG-152 note 4/5): per-query scores, aggregation, paired bootstrap.

A run line is ``{qid, variant, mode, latency_ms, hits: [{rank, chunk_id, paper_id, section_id, kind,
object_id, score, text}]}``. Grades: 2 = chunk gold, 1 = same section as gold; a judged grade for
(qid, chunk_id) raises a grade, never lowers it.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Iterable, Sequence

import numpy as np

__all__ = ["norm_text", "value_in", "primary_level", "record_grade", "score_query", "aggregate",
           "compare", "cohen_kappa", "BOOT_N", "BOOT_SEED", "DEEP", "overlap_band"]

BOOT_N = 2000
BOOT_SEED = 20261125
DEEP = 25
HIT_KS = (1, 3, 5, 10)
LEVELS = ("chunk", "section", "paper")

_TARGET_LEVEL = {"passage": "chunk", "result": "chunk", "figure": "chunk", "equation": "chunk",
                 "section": "section", "paper": "paper"}
_TYPE_LEVEL = {"T1": "chunk", "T2": "chunk", "T3": "chunk", "T4": "chunk", "T7": "chunk",
               "T5": "section", "T6": "paper"}

_WRAP = re.compile(r"\\(?:mathbf|textbf)\{([^{}]*)\}")


def norm_text(text: str) -> str:
    """Copy of ``text`` for number matching: no ``*``/``_`` emphasis, ``$``, ``\\mathbf{}``,
    ``\\textbf{}``, ``\\bf``, ``%``; unicode minus becomes ``-``."""
    t = text or ""
    prev = None
    while prev != t:  # nested wrappers
        prev = t
        t = _WRAP.sub(r"\1", t)
    t = t.replace("\\bf", "")
    t = t.replace("\u2212", "-")
    for ch in ("*", "_", "$", "%"):
        t = t.replace(ch, "")
    return t


def value_in(value: str, text: str) -> bool:
    """``value`` occurs in ``norm_text(text)`` not glued to other digits."""
    v = norm_text(str(value)).strip()
    if not v:
        return False
    return re.search(r"(?<![\d.,])" + re.escape(v) + r"(?![\d])", norm_text(text)) is not None


def primary_level(q: dict) -> str:
    t = q.get("type")
    if t == "T8":
        return _TARGET_LEVEL.get(q.get("target") or "passage", "chunk")
    return _TYPE_LEVEL.get(t, "chunk")


def _gold_sets(q: dict) -> tuple[set, set, set]:
    g = q.get("gold") or {}
    return (set(g.get("chunk_ids") or []), {tuple(s) for s in (g.get("sections") or [])},
            set(g.get("paper_ids") or []))


def record_grade(q: dict, hit: dict, judged: dict | None = None) -> int:
    chunks, sections, _ = _gold_sets(q)
    g = 0
    if hit.get("chunk_id") in chunks:
        g = 2
    elif (hit.get("paper_id"), hit.get("section_id")) in sections:
        g = 1
    if judged and hit.get("chunk_id") in judged:
        g = max(g, int(judged[hit["chunk_id"]]))
    return g


def _dcg(grades: Sequence[int], n: int = 10) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(list(grades)[:n]))


def _ndcg(grades: Sequence[int], ideal_pool: Iterable[int]) -> float:
    ideal = _dcg(sorted(ideal_pool, reverse=True))
    return _dcg(grades) / ideal if ideal > 0 else 0.0


def _first(flags: Sequence[bool]) -> int | None:
    for i, f in enumerate(flags, 1):
        if f:
            return i
    return None


def score_query(q: dict, hits: Sequence[dict], judged: dict | None = None, *,
                known: dict | None = None, known_papers: dict | None = None,
                body_of: Callable[[str], str | None] | None = None) -> dict:
    """Scores of one ranked hit list for one query.

    ``judged``: ``{chunk_id: grade}`` for this query. ``known`` / ``known_papers``: further known
    record / paper grades for the ideal DCG (e.g. section-gold records seen by any variant), so
    every variant is normalised by the same ideal. The ideal is built from the gold records (2),
    the judged records, ``known`` and the grades of the list itself. ``body_of(chunk_id)`` gives
    the full stored body (T3 number-hit on the body)."""
    judged = judged or {}
    hits = sorted(hits, key=lambda h: h.get("rank", 0))
    gchunks, gsections, gpapers = _gold_sets(q)
    level = primary_level(q)

    is_chunk = [h.get("chunk_id") in gchunks for h in hits]
    is_sec = [(h.get("paper_id"), h.get("section_id")) in gsections for h in hits]
    papers: list[str] = []
    paper_grade: dict[str, int] = {}
    for h in hits:
        pid = h.get("paper_id")
        jg = int(judged.get(h.get("chunk_id"), 0))
        if pid not in paper_grade:
            papers.append(pid)
            paper_grade[pid] = 0
        paper_grade[pid] = max(paper_grade[pid], jg)
    for pid in papers:
        if pid in gpapers:
            paper_grade[pid] = 2
    is_paper = [p in gpapers for p in papers]

    flags = {"chunk": is_chunk, "section": is_sec, "paper": is_paper}
    out: dict = {"qid": q.get("qid"), "type": q.get("type"), "level": level, "n_hits": len(hits)}
    for lv, fl in flags.items():
        r = _first(fl)
        for k in HIT_KS + (DEEP,):
            out[f"{lv}_hit@{k}"] = 1.0 if r is not None and r <= k else 0.0
        out[f"{lv}_mrr"] = 1.0 / r if r else 0.0

    grades = [record_grade(q, h, judged) for h in hits]
    ideal: dict[str, int] = {c: 2 for c in gchunks}
    for src in (judged, known or {}):
        for c, g in src.items():
            ideal[c] = max(ideal.get(c, 0), int(g))
    for h, g in zip(hits, grades):
        ideal[h["chunk_id"]] = max(ideal.get(h["chunk_id"], 0), g)
    out["ndcg@10"] = _ndcg(grades, ideal.values())

    pgrades = [paper_grade[p] for p in papers]
    pideal: dict[str, int] = {p: 2 for p in gpapers}
    for p, g in (known_papers or {}).items():
        pideal[p] = max(pideal.get(p, 0), int(g))
    for p, g in zip(papers, pgrades):
        pideal[p] = max(pideal.get(p, 0), g)
    out["paper_ndcg@10"] = _ndcg(pgrades, pideal.values())

    top_grades = pgrades if level == "paper" else grades
    out["judged_hit@5"] = 1.0 if any(g == 2 for g in top_grades[:5]) else 0.0
    out["recall_deep"] = out[f"{level}_hit@{DEEP}"]
    for k in HIT_KS:
        out[f"primary_hit@{k}"] = out[f"{level}_hit@{k}"]
    out["primary_mrr"] = out[f"{level}_mrr"]
    out["primary_ndcg@10"] = out["paper_ndcg@10"] if level == "paper" else out["ndcg@10"]

    if q.get("type") == "T3":
        values = [v for v in ((q.get("gold") or {}).get("values") or []) if str(v).strip()]
        top = hits[:5]
        out["number_hit@5_shown"] = 1.0 if any(value_in(v, h.get("text") or "") for h in top for v in values) else 0.0
        body_hit = 0.0
        for h in top:
            body = body_of(h["chunk_id"]) if body_of else None
            if body is None:
                body = h.get("text") or ""
            if any(value_in(v, body) for v in values):
                body_hit = 1.0
                break
        out["number_hit@5_body"] = body_hit
    return out


def overlap_band(x) -> str | None:
    if x is None:
        return None
    x = float(x)
    return "<0.2" if x < 0.2 else ("0.2-0.4" if x <= 0.4 else ">0.4")


def aggregate(scores: Iterable[dict], metrics: Sequence[str] | None = None) -> dict:
    """``{type: {metric: mean, "n": count}, "pooled": {...}}`` over per-query score dicts."""
    scores = list(scores)
    groups: dict[str, list[dict]] = {}
    for s in scores:
        groups.setdefault(s["type"], []).append(s)
    groups["pooled"] = scores

    def mean(rows, m):
        vals = [r[m] for r in rows if m in r and r[m] is not None]
        return float(np.mean(vals)) if vals else None

    out = {}
    for g, rows in groups.items():
        ms = metrics or sorted({m for r in rows for m, v in r.items() if isinstance(v, float)})
        out[g] = {"n": len(rows), **{m: mean(rows, m) for m in ms}}
    return out


def compare(a: dict, b: dict, metric: str, *, n_boot: int = BOOT_N, seed: int = BOOT_SEED,
            qids: Iterable[str] | None = None) -> dict:
    """Paired bootstrap of ``mean(A - B)`` over the queries both scored.

    ``a`` / ``b``: ``{qid: score dict}``. Returns ``{diff, lo, hi, n, excludes_zero}``; ``diff`` is
    the observed mean difference, ``lo`` / ``hi`` the 2.5 / 97.5 percentiles of the resampled means."""
    shared = sorted(set(a) & set(b) if qids is None else set(a) & set(b) & set(qids))
    shared = [q for q in shared if metric in a[q] and metric in b[q]]
    n = len(shared)
    if n == 0:
        return {"diff": None, "lo": None, "hi": None, "n": 0, "excludes_zero": False}
    d = np.array([a[q][metric] - b[q][metric] for q in shared], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    diff = float(d.mean())
    return {"diff": diff, "lo": lo, "hi": hi, "n": n, "excludes_zero": bool(lo > 0 or hi < 0)}


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Kappa of two binary raters (grades collapsed to >= 1 vs 0)."""
    pairs = [(int(x) >= 1, int(y) >= 1) for x, y in zip(a, b)]
    n = len(pairs)
    if n == 0:
        return None
    po = sum(x == y for x, y in pairs) / n
    pa = sum(x for x, _ in pairs) / n
    pb = sum(y for _, y in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)
