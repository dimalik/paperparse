"""The ``facet`` list (design §5.1, §6; PKG-20261127-178): query → matched facet values → scored papers.

Facets are model-written (enrich ``meta/v1``: tasks, datasets, methods, metrics, model families,
languages, keywords); only grounded meta items are in the facet table. They **boost, never filter**:
the list scores only papers already in at least one other list of the query (``candidates``), so a
facet alone never brings a paper in, and 85k papers sharing one common value are never ranked.

Matching. The query is normalised with ``enrich.schema.norm_term`` and split into words (at most
``MAX_TOKENS``); every n-gram of 1 to ``MAX_N`` words is looked up for each kind of ``KINDS`` through
``store.facet_papers`` (the index's normalisation and alias file; languages by name only, never by a
bare 2–3 letter token such as "it" or "to"). Longest match first: n-grams are taken from the longest to
the shortest, left to right; a match consumes its words. One n-gram may match several kinds.

Score of a candidate (``params.facet_score``): ``idf`` (default) Σ over the matched values it holds of
``log(1 + N / df)`` (``N`` = papers with a record of the current profile, ``df`` = papers holding the
value); ``count`` the number of matched values it holds; ``idf_kind`` the ``idf`` terms times a
per-kind weight (``params.facet_kind_weights``; default task and dataset 2, others 1). Sums in SQL.
Keywords (``params.facet_keywords``): ``in_text`` (default) counts a keyword only for papers whose text
contains it — the flag comes from the ``card1`` file's ``keyword_in_text`` table, written by the cards
stage from the enrich records until the facet table carries it; without that table keywords are left
out with a note; ``all`` counts every model-written keyword. Ties by paper id (the fusion gives tied
scores one shared rank). No SQL here (``corpus/db.py`` → ``enrich/store.py``).
"""

from __future__ import annotations

import math

__all__ = ["KINDS", "MAX_N", "MAX_TOKENS", "SCORES", "KEYWORDS", "DEFAULT_KIND_WEIGHTS", "ngrams", "match",
           "weights", "rank"]

KINDS = ("task", "dataset", "method", "metric", "model_family", "language", "keyword")
MAX_N = 4
MAX_TOKENS = 64
SCORES = ("idf", "count", "idf_kind")
KEYWORDS = ("in_text", "all")
DEFAULT_KIND_WEIGHTS = {"task": 2.0, "dataset": 2.0, "method": 1.0, "metric": 1.0, "model_family": 1.0,
                        "language": 1.0, "keyword": 1.0}


def _words(query: str) -> list[str]:
    from ..enrich.schema import norm_term
    return norm_term(query).split()[:MAX_TOKENS]


def ngrams(words: list[str], max_n: int = MAX_N) -> list[tuple[int, int, str]]:
    """``(start, n, text)`` longest first, then left to right."""
    out = []
    for n in range(min(max_n, len(words)), 0, -1):
        for i in range(0, len(words) - n + 1):
            out.append((i, n, " ".join(words[i:i + n])))
    return out


def match(store, query: str) -> dict | None:
    """``{"matches": [{kind, value, norm, name, df, span}], "n_papers", "profile_id"}`` after
    longest-match consumption; None when the store has no facet table."""
    words = _words(query)
    grams = ngrams(words)
    if not hasattr(store, "facet_papers"):
        return None
    got = store.facet_papers([(k, g) for _, _, g in grams for k in KINDS])
    if got is None:
        return None
    vals = got["values"]
    used = [False] * len(words)
    matches = []
    for i, n, g in grams:
        if any(used[i:i + n]):
            continue
        hit = [(k, vals[(k, g)]) for k in KINDS if (k, g) in vals]
        if not hit:
            continue
        for j in range(i, i + n):
            used[j] = True
        for k, v in hit:
            matches.append({"kind": k, "value": g, "norm": v["norm"], "name": v["name"], "df": v["df"],
                            "span": [i, i + n]})
    return {"matches": matches, "n_papers": got["n_papers"], "profile_id": got.get("profile_id")}


def weights(m: dict, *, score: str = "idf", kind_weights: dict | None = None) -> dict:
    """``{(kind, norm): weight}`` of the matched values (a value reached twice counts once)."""
    if score not in SCORES:
        raise ValueError(f"unknown facet score {score!r}; expected one of {SCORES}")
    kw = {**DEFAULT_KIND_WEIGHTS, **(kind_weights or {})}
    n = max(1, int(m["n_papers"] or 0))
    out: dict = {}
    for x in m["matches"]:
        key = (x["kind"], x["norm"])
        if key in out:
            continue
        if score == "count":
            t = 1.0
        else:
            t = math.log(1.0 + n / max(1, int(x["df"])))
            if score == "idf_kind":
                t *= float(kw.get(x["kind"], 1.0))
        out[key] = t
    return out


def rank(store, m: dict, candidates, *, score: str = "idf", kind_weights: dict | None = None,
         keywords: str = "in_text") -> tuple[list[tuple[str, float, list[dict]]], list[str]]:
    """``([(paper_id, score, matched values)] best first — float64, ties by paper id — over the
    ``candidates`` holding a matched value, notes)``."""
    if keywords not in KEYWORDS:
        raise ValueError(f"facet keywords must be one of {KEYWORDS}, not {keywords!r}")
    w = weights(m, score=score, kind_weights=kind_weights)
    cands = sorted(set(candidates))
    notes: list[str] = []
    if not w or not cands:
        return [], notes
    kw_vals = {k: v for k, v in w.items() if k[0] == "keyword"} if keywords == "in_text" else {}
    plain = {k: v for k, v in w.items() if k not in kw_vals}
    acc = dict(store.facet_scores(plain, cands) or {}) if plain else {}
    held = store.facet_holdings(list(w), cands) or []
    keep_kw: set = set()
    if kw_vals:
        kw_rows = [(p, n) for p, k, n, _ in held if k == "keyword"]
        flags = store.keywords_in_text(kw_rows) if hasattr(store, "keywords_in_text") else None
        if flags is None:
            notes.append("facet keywords: no in-text flags (no card1 keyword table); keywords left out")
        else:
            keep_kw = flags
            for p, n in kw_rows:
                if (p, n) in flags:
                    acc[p] = acc.get(p, 0.0) + kw_vals[("keyword", n)]
    why: dict[str, list[dict]] = {}
    for p, k, n, name in held:
        if k == "keyword" and kw_vals and (p, n) not in keep_kw:
            continue
        why.setdefault(p, []).append({"kind": k, "value": n, "name": name})
    ranked = [(p, s, why.get(p, [])) for p, s in acc.items() if s > 0]
    return sorted(ranked, key=lambda x: (-x[1], x[0])), notes
