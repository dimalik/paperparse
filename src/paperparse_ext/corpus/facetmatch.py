"""The ``facet`` list (design §5.1, §6; PKG-20261127-178): query → matched facet values → ranked papers.

Facets are model-written (enrich ``meta/v1``: tasks, datasets, methods, metrics, model families,
languages, keywords); only grounded meta items are in the facet table (keywords: all, as stored by
``enrich.store``). They **boost, never filter**: this list is one more ranked list in the fusion.

Matching. The query is normalised with ``enrich.schema.norm_term`` and split into words (at most
``MAX_TOKENS``); every n-gram of 1 to ``MAX_N`` words is looked up for each kind of ``KINDS`` through
``store.facet_papers`` (which applies the same normalisation and the alias file the index applied).
Longest match first: n-grams are taken from the longest to the shortest, left to right; a match
consumes its words, so a value inside a longer matched value is never counted again ("grammatical
error correction" does not also count "error correction"). One n-gram may match several kinds.

Score of a paper (``params.facet_score``): ``idf`` (default) Σ over the matched values it holds of
``log(1 + N / df)`` (``N`` = papers with a record of the current profile, ``df`` = papers holding the
value); ``count`` the number of matched values it holds; ``idf_kind`` the ``idf`` terms times a
per-kind weight (``params.facet_kind_weights``; default task and dataset 2, others 1). Ties by paper id.
No SQL here (``corpus/db.py`` → ``enrich/store.py``).
"""

from __future__ import annotations

import math

__all__ = ["KINDS", "MAX_N", "MAX_TOKENS", "SCORES", "DEFAULT_KIND_WEIGHTS", "ngrams", "match", "rank"]

KINDS = ("task", "dataset", "method", "metric", "model_family", "language", "keyword")
MAX_N = 4
MAX_TOKENS = 64
SCORES = ("idf", "count", "idf_kind")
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
    """``{"matches": [{kind, value, norm, name, df, papers, span}], "n_papers", "profile_id"}`` after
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
                            "papers": v["papers"], "span": [i, i + n]})
    return {"matches": matches, "n_papers": got["n_papers"], "profile_id": got.get("profile_id")}


def rank(m: dict, *, score: str = "idf", kind_weights: dict | None = None) -> list[tuple[str, float, list[dict]]]:
    """``[(paper_id, score, matched values)]`` best first (float64, ties by paper id)."""
    if score not in SCORES:
        raise ValueError(f"unknown facet score {score!r}; expected one of {SCORES}")
    kw = {**DEFAULT_KIND_WEIGHTS, **(kind_weights or {})}
    n = max(1, int(m["n_papers"] or 0))
    acc: dict[str, float] = {}
    why: dict[str, list[dict]] = {}
    seen: set = set()
    for x in m["matches"]:
        key = (x["kind"], x["norm"])
        if key in seen:  # the same stored value reached by two n-grams counts once
            continue
        seen.add(key)
        df = max(1, int(x["df"]))
        if score == "count":
            t = 1.0
        else:
            t = math.log(1.0 + n / df)
            if score == "idf_kind":
                t *= float(kw.get(x["kind"], 1.0))
        for pid in x["papers"]:
            acc[pid] = acc.get(pid, 0.0) + t
            why.setdefault(pid, []).append({"kind": x["kind"], "value": x["norm"], "name": x["name"]})
    return [(p, s, why[p]) for p, s in sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))]
