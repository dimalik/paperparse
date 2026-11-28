"""``paperparse-corpus graph …``: the graph tools over a corpus directory's catalog, one JSON object each.

``WORK`` arguments are what ``lit`` accepts (``lit.cli.resolve_ref``: work id, ``arxiv:…``, ``doi:…``,
a corpus paper id prefix, …); an unknown work → ``RefError`` (exit 3). Every output echoes the
effective parameters under ``params`` and describes each work with ``work_id, title, year, arxiv,
have, in_corpus, paper_id`` (``in_corpus``: the work holds a corpus bundle, ``graph.corpus_works`` — the same
definition the graph uses; ``paper_id``: its corpus paper, the first of ``graph.corpus_papers``, else
null). ``expand`` options of the find protocol (PKG-183; filters applied before the ``k`` cut):
``--in-corpus`` (only works with a corpus paper), ``--exclude-paper ID`` (repeatable: skip those
papers), ``--skip-unknown`` (seeds that resolve to no work are listed under ``unknown_seeds`` instead of
exit 3, unless none is left) and ``--contexts`` (each row gains ``context``: one citation sentence
between it and a linking seed from the corpus index opened read-only, or null; an unreadable index gives
``degraded``); ``dropped_before_cut`` counts the filtered rows and says ``capped`` when the over-fetch
(10 000 rows) was exhausted. Read-only: the catalog is opened with ``mode=ro`` (no schema script, no
``meta`` write) and never created (no catalog → exit 3); only ``graph.npz`` is written beside it.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["COMMANDS", "run_graph", "describe"]

BUSY_TIMEOUT_S = 30  # a build writing the catalog holds its lock for one transaction at a time
COMMANDS = ("related", "path", "co-cited", "coupled", "ppr", "expand", "stats")


def describe(cat, wid: str, corpus: set[str] | None = None, papers: dict | None = None) -> dict:
    from .graph import corpus_works

    w = cat.get_work(wid) or {}
    ids = cat.idents(wid)
    corpus = corpus if corpus is not None else corpus_works(cat)
    out = {"work_id": wid, "title": w.get("title"), "year": w.get("year"),
           "arxiv": (ids.get("arxiv") or [None])[0], "have": cat.have(wid), "in_corpus": wid in corpus}
    if papers is not None:
        out["paper_id"] = (papers.get(wid) or [None])[0]
    return out


def _rows(cat, rows: list[dict], corpus: set[str], papers: dict | None = None) -> list[dict]:
    out = []
    for r in rows:
        d = describe(cat, r["work_id"], corpus, papers)
        out.append({**d, **{k: v for k, v in r.items() if k not in d}})
    return out


def open_readonly(path: Path):
    """A ``lit.catalog.SqliteCatalog`` on a read-only connection: unlike ``open_catalog`` it runs no
    DDL and writes no ``meta`` row (``lit/`` is not changed for this; the object is the same class)."""
    import sqlite3

    from ..lit.catalog import SqliteCatalog

    cat = SqliteCatalog.__new__(SqliteCatalog)
    cat.path = Path(path)
    cat.corpus = cat.path.parent
    cat.conn = sqlite3.connect(f"{cat.path.resolve().as_uri()}?mode=ro", uri=True, isolation_level=None,
                               timeout=BUSY_TIMEOUT_S)
    cat.conn.row_factory = sqlite3.Row
    cat._depth = 0
    return cat


CONTEXT_CHARS = 400


def _attach_contexts(corpus_dir: Path, rows: list[dict], seed_papers: dict) -> str | None:
    """``row["context"]``: one citation context between the row's paper and a linking seed's paper
    (``cites``: the seed's sentence about the row; ``cited-by``: the row's sentence about the seed),
    read from the corpus index opened read-only (``cite_context`` records, PKG-176); null when there is
    none. Returns a degraded note when the index is absent or unreadable (every context null)."""
    import sqlite3

    from ..corpus.bundle import db_path
    from ..corpus.db import CiteContextReader

    for r in rows:
        r["context"] = None
    db = db_path(corpus_dir)
    if not db.is_file():
        return "contexts unavailable: no corpus index"
    reader = None
    try:
        reader = CiteContextReader(db)
        for r in rows:
            if not r.get("paper_id"):
                continue
            for v in r.get("via") or []:
                seed = seed_papers.get(v.get("seed"))
                if not seed:
                    continue
                d = v.get("direction")
                pairs = {"cites": [(seed, r["paper_id"])], "cited-by": [(r["paper_id"], seed)]}.get(
                    d, [(seed, r["paper_id"]), (r["paper_id"], seed)])
                for citing, cited in pairs:
                    c = reader.between(citing, cited)
                    if c:
                        text = c["body"] or ""
                        r["context"] = {"chunk_id": c["chunk_id"], "citing_paper_id": citing, "cited_paper_id": cited,
                                        "text": text[:CONTEXT_CHARS], "truncated": len(text) > CONTEXT_CHARS}
                        break
                if r["context"]:
                    break
    except sqlite3.Error as e:
        for r in rows:
            r["context"] = None
        return f"contexts unavailable: {type(e).__name__}: {e}"
    finally:
        if reader is not None:
            reader.close()
    return None


def run_graph(a, corpus: Path) -> dict:
    """Run one ``graph`` subcommand (``a.graph_cmd``) against ``corpus``. Raises ``RefError``
    (unknown work, no catalog: exit 3; the catalog locked past ``BUSY_TIMEOUT_S`` or unreadable:
    ``catalog_error``, exit 1) and ``ValueError`` (a parameter out of bounds)."""
    import sqlite3

    from ..lit.cli import RefError

    try:
        return _run_graph(a, corpus)
    except sqlite3.OperationalError as e:
        raise RefError("catalog_error", f"catalog not readable now ({e}); retry when the build's write is done",
                       1) from None


def _run_graph(a, corpus: Path) -> dict:
    from ..lit.cli import RefError, resolve_ref
    from ..lit.config import catalog_path
    from . import graph as G

    corpus_dir = Path(corpus)
    path = catalog_path(corpus)
    if not path.is_file():
        raise RefError("not_found", f"no catalog in {corpus}", 3)
    cmd = a.graph_cmd
    G.check_params(**{k: getattr(a, k) for k in ("limit", "k", "per_seed", "max_hops", "hops", "alpha", "damping",
                                                  "hub_percentile") if hasattr(a, k)},
                   **({"path_limit": a.path_limit} if hasattr(a, "path_limit") else {}))
    cat = open_readonly(path)
    try:
        unknown = []
        if cmd == "expand" and getattr(a, "skip_unknown", False):
            works = []
            for x in a.works:
                try:
                    works.append(resolve_ref(cat, x))
                except RefError as e:
                    if e.code != "not_found":
                        raise
                    unknown.append(x)
            if not works:
                raise RefError("not_found", f"no seed resolves to a work: {unknown}", 3)
            works = list(dict.fromkeys(works))
        else:
            works = [resolve_ref(cat, x) for x in (getattr(a, "works", None) or [])]
        G.check_params(seeds=len(works) or None)
        g = G.load(cat)
        papers = G.corpus_papers(cat)
        corpus = set(papers)

        def describe_(w):
            return describe(cat, w, corpus, papers)

        def rows(r):
            return _rows(cat, r, corpus, papers)
        if cmd == "stats":
            return {"stats": g.stats(a.hub_percentile), "params": {"hub_percentile": a.hub_percentile}}
        if cmd == "related":
            rows_ = g.related(works[0], a.direction, a.limit, a.in_corpus)
            return {"work": describe_(works[0]), "direction": a.direction, "neighbours": rows(rows_),
                    "params": {"direction": a.direction, "limit": a.limit, "in_corpus": a.in_corpus}}
        if cmd == "path":
            res = g.path(works[0], works[1], a.max_hops, a.path_limit, a.through_hubs, a.hub_percentile)
            names = {n for p in res["paths"] for n in p["nodes"]}
            return {"from": describe_(works[0]), "to": describe_(works[1]), "paths": res["paths"],
                    "works": {n: describe_(n) for n in sorted(names)}, "hub_threshold": res["hub_threshold"],
                    "params": {"max_hops": a.max_hops, "limit": a.path_limit, "through_hubs": a.through_hubs,
                               "hub_percentile": a.hub_percentile}}
        if cmd == "co-cited":
            return {"work": describe_(works[0]), "results": rows(g.co_cited(works[0], a.k)),
                    "params": {"k": a.k}}
        if cmd == "coupled":
            return {"work": describe_(works[0]), "results": rows(g.coupled(works[0], a.k)),
                    "params": {"k": a.k}}
        if cmd == "ppr":
            return {"seeds": [describe_(w) for w in works],
                    "results": rows(g.ppr(works, a.k, a.alpha)),
                    "params": {"k": a.k, "alpha": a.alpha, "iterations": G.PPR_ITERATIONS}}
        if cmd == "expand":
            in_corpus = bool(getattr(a, "in_corpus", False))
            exclude = set(getattr(a, "exclude_paper", None) or [])
            if len(exclude) > G.LIMITS["k"][1]:
                raise ValueError(f"--exclude-paper: at most {G.LIMITS['k'][1]} papers")
            filtered = in_corpus or bool(exclude)
            fetch = G.LIMITS["k"][1] if filtered else a.k
            rows_ = g.expand(works, hops=a.hops, per_seed=a.per_seed, damping=a.damping,
                             hub_percentile=a.hub_percentile, k=fetch)
            # capped: the over-fetch hit its limit, so candidates beyond it were never seen by the filters
            dropped = {"not_in_corpus": 0, "excluded": 0, "capped": bool(filtered and len(rows_) >= fetch)}
            if filtered:  # before the cut (expand orders by score, then work id: filter + cut = cut of the filtered)
                keep = []
                for r in rows_:
                    pids = papers.get(r["work_id"]) or []
                    if in_corpus and not pids:
                        dropped["not_in_corpus"] += 1
                    elif exclude and any(p in exclude for p in pids):
                        dropped["excluded"] += 1
                    else:
                        keep.append(r)
                rows_ = keep[:a.k]
            seeds = [describe_(w) for w in works]
            res = rows(rows_)
            ctx_note = None
            if getattr(a, "contexts", False):
                ctx_note = _attach_contexts(corpus_dir, res, {s["work_id"]: s.get("paper_id") for s in seeds})
            out = {"seeds": seeds, "results": res,
                   "params": {"hops": a.hops, "per_seed": a.per_seed, "damping": a.damping,
                              "hub_percentile": a.hub_percentile, "k": a.k}}
            if filtered or unknown or getattr(a, "contexts", False):
                out["params"].update({"in_corpus": in_corpus, "exclude_papers": len(exclude),
                                      "contexts": bool(getattr(a, "contexts", False))})
                out["dropped_before_cut"] = dropped
            if unknown:
                out["unknown_seeds"] = unknown
            if ctx_note:
                out["degraded"] = [ctx_note]
            return out
        raise ValueError(f"unknown graph command {cmd}")
    finally:
        cat.close()
