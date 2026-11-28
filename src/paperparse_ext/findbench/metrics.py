"""findbench metrics (design §5.6, PKG-152 note 4/5): per-query scores, aggregation, paired bootstrap.

A run line is ``{qid, variant, mode, latency_ms, hits: [{rank, chunk_id, paper_id, section_id, kind,
object_id, score, text}]}``. Grades: 2 = chunk gold, 1 = same section as gold; a judged grade for
(qid, chunk_id) raises a grade, never lowers it.

PKG-20261127-181: ``recall_at`` (Recall@n over a ranked unit list against the gold units; both lists deduped
by the same key at the same depth, denominator min(n, |gold|): a perfect system scores 1.0 on a duplicated
corpus), ``fail_at_20`` (no relevant result in the top 20), ``paper_recall_at`` (Recall@n of gold papers
over the distinct papers of a hit list), ``unit_components`` / ``compare_units`` (the paired bootstrap
resamples split units — connected components of the queries' papers — not queries; addendum C-rules
PKG-180). ``primary_level`` of a query whose type is not a T-code follows its ``target``.
"""

from __future__ import annotations

import math
import re
from typing import Callable, Iterable, Sequence

import numpy as np

__all__ = ["norm_text", "value_in", "primary_level", "record_grade", "score_query", "aggregate",
           "compare", "cohen_kappa", "BOOT_N", "BOOT_SEED", "DEEP", "overlap_band", "recall_at", "fail_at_20",
           "paper_recall_at", "unit_components", "compare_units", "cohen_kappa_graded", "mean_ci"]

BOOT_N = 2000
BOOT_SEED = 20261125
DEEP = 25
HIT_KS = (1, 3, 5, 10)
LEVELS = ("chunk", "section", "paper")

_TARGET_LEVEL = {"passage": "chunk", "result": "chunk", "figure": "chunk", "equation": "chunk",
                 "table": "chunk", "section": "section", "paper": "paper"}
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
    if t == "T8" or t not in _TYPE_LEVEL:  # T8, and any type that is not a T-code: by target
        return _TARGET_LEVEL.get(q.get("target") or "passage", "chunk")
    return _TYPE_LEVEL[t]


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


def recall_at(ranked: Sequence, gold: Iterable, n: int, *, key: Callable | None = None) -> float | None:
    """Recall@n: the share of the gold units found among the first ``n`` distinct units of ``ranked``.
    ``key`` maps a unit to its identity (e.g. a text hash) and is applied to both lists; the denominator
    is min(n, |distinct gold|). None when there is no gold."""
    kf = key or (lambda x: x)
    truth = {kf(g) for g in gold}
    truth.discard(None)
    if not truth or n <= 0:
        return None
    seen: list = []
    for u in ranked:
        x = kf(u)
        if x is None or x in seen:
            continue
        seen.append(x)
        if len(seen) >= n:
            break
    return len(truth & set(seen)) / min(n, len(truth))


def paper_recall_at(q: dict, hits: Sequence[dict], n: int = 20, judged: dict | None = None, *,
                    relevant: Iterable[str] | None = None) -> float | None:
    """Recall@n of the query's relevant papers over the distinct papers of the hit list. ``relevant``: the
    query's relevant papers, the same for every variant (gold papers and the papers of records judged 2
    in any variant's list: ``report.score_runs_v3``); without it, the gold papers and the papers of this
    list's records judged 2."""
    rel = set((q.get("gold") or {}).get("paper_ids") or [])
    if relevant is not None:
        rel |= set(relevant)
    elif judged:
        for h in hits:
            if int(judged.get(h.get("chunk_id"), 0)) >= 2:
                rel.add(h.get("paper_id"))
    hits = sorted(hits, key=lambda h: h.get("rank", 0))
    return recall_at([h.get("paper_id") for h in hits], rel, n)


def fail_at_20(q: dict, hits: Sequence[dict], judged: dict | None = None) -> float:
    """1.0 when none of the first 20 results is relevant at the query's primary level (gold, or a record
    judged 2), else 0.0 (the top-20 failure rate is its mean)."""
    judged = judged or {}
    gchunks, gsections, gpapers = _gold_sets(q)
    level = primary_level(q)
    hits = sorted(hits, key=lambda h: h.get("rank", 0))[:20]
    for h in hits:
        if int(judged.get(h.get("chunk_id"), 0)) >= 2:
            return 0.0
        if level == "paper" and h.get("paper_id") in gpapers:
            return 0.0
        if level == "section" and (h.get("paper_id"), h.get("section_id")) in gsections:
            return 0.0
        if level == "chunk" and h.get("chunk_id") in gchunks:
            return 0.0
    return 1.0


def unit_components(queries: Iterable[dict], links: Iterable[Sequence[str]] = ()) -> dict[str, str]:
    """``{qid: unit}``: connected components over each query's papers (source ∪ gold ∪ excluded citing
    papers, ``sets_common.query_papers``) and ``links``; a query without papers is its own unit."""
    from .sets_common import query_papers
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra

    for a, b in links:
        union(a, b)
    qs = list(queries)
    for q in qs:
        ps = query_papers(q)
        for p in ps[1:]:
            union(ps[0], p)
    out = {}
    for q in qs:
        ps = query_papers(q)
        out[q["qid"]] = f"c:{find(ps[0])}" if ps else f"q:{q['qid']}"
    return out


def compare_units(a: dict, b: dict, metric: str, units: dict[str, str] | None = None, *, n_boot: int = BOOT_N,
                  seed: int = BOOT_SEED, qids: Iterable[str] | None = None) -> dict:
    """Paired bootstrap of ``mean(A - B)`` over the queries both scored, resampling split units
    (``units``: ``{qid: unit}``; a qid without a unit is its own unit) with replacement; a resample's
    statistic is the mean over all queries of the drawn units. Returns ``{diff, lo, hi, n, n_units,
    excludes_zero}`` like ``compare``."""
    shared = sorted(set(a) & set(b) if qids is None else set(a) & set(b) & set(qids))
    shared = [q for q in shared if a[q].get(metric) is not None and b[q].get(metric) is not None]
    n = len(shared)
    if n == 0:
        return {"diff": None, "lo": None, "hi": None, "n": 0, "n_units": 0, "largest_share": None,
                "excludes_zero": False}
    units = units or {}
    groups: dict[str, list[float]] = {}
    for q in shared:
        groups.setdefault(units.get(q) or f"q:{q}", []).append(float(a[q][metric]) - float(b[q][metric]))
    keys = sorted(groups)
    sums = np.array([sum(groups[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(groups[k]) for k in keys], dtype=np.float64)
    m = len(keys)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    diff = float(sums.sum() / cnts.sum())
    # one unit has no between-unit variance: its interval is a point and never excludes 0
    return {"diff": diff, "lo": lo, "hi": hi, "n": n, "n_units": m, "largest_share": float(cnts.max() / cnts.sum()),
            "excludes_zero": bool(m >= 2 and (lo > 0 or hi < 0))}


def mean_ci(scores: dict, metric: str, units: dict[str, str] | None = None, *, n_boot: int = BOOT_N,
            seed: int = BOOT_SEED, qids: Iterable[str] | None = None) -> dict:
    """Mean of ``metric`` with a 95 % bootstrap interval over split units: ``{mean, lo, hi, n, n_units}``."""
    zero = {q: {metric: 0.0} for q in scores}
    c = compare_units(scores, zero, metric, units, n_boot=n_boot, seed=seed, qids=qids)
    return {"mean": c["diff"], "lo": c["lo"], "hi": c["hi"], "n": c["n"], "n_units": c["n_units"],
            "largest_share": c["largest_share"]}


def cohen_kappa_graded(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Unweighted kappa over the three grades 0 / 1 / 2 (the audit's agreement)."""
    pairs = [(int(x), int(y)) for x, y in zip(a, b)]
    n = len(pairs)
    if n == 0:
        return None
    po = sum(x == y for x, y in pairs) / n
    pe = sum((sum(x == g for x, _ in pairs) / n) * (sum(y == g for _, y in pairs) / n) for g in (0, 1, 2))
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)
