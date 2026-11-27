"""``paperparse-corpus graph …``: the graph tools over a corpus directory's catalog, one JSON object each.

``WORK`` arguments are what ``lit`` accepts (``lit.cli.resolve_ref``: work id, ``arxiv:…``, ``doi:…``,
a corpus paper id prefix, …); an unknown work → ``RefError`` (exit 3). Every output echoes the
effective parameters under ``params`` and describes each work with ``work_id, title, year, arxiv,
have, in_corpus`` (``in_corpus``: the work holds a corpus bundle, ``graph.corpus_works`` — the same
definition the graph uses). Read-only: the catalog is opened with ``mode=ro`` (no schema script, no
``meta`` write) and never created (no catalog → exit 3); only ``graph.npz`` is written beside it.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["COMMANDS", "run_graph", "describe"]

BUSY_TIMEOUT_S = 30  # a build writing the catalog holds its lock for one transaction at a time
COMMANDS = ("related", "path", "co-cited", "coupled", "ppr", "expand", "stats")


def describe(cat, wid: str, corpus: set[str] | None = None) -> dict:
    from .graph import corpus_works

    w = cat.get_work(wid) or {}
    ids = cat.idents(wid)
    corpus = corpus if corpus is not None else corpus_works(cat)
    return {"work_id": wid, "title": w.get("title"), "year": w.get("year"),
            "arxiv": (ids.get("arxiv") or [None])[0], "have": cat.have(wid), "in_corpus": wid in corpus}


def _rows(cat, rows: list[dict], corpus: set[str]) -> list[dict]:
    out = []
    for r in rows:
        d = describe(cat, r["work_id"], corpus)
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

    path = catalog_path(corpus)
    if not path.is_file():
        raise RefError("not_found", f"no catalog in {corpus}", 3)
    cmd = a.graph_cmd
    G.check_params(**{k: getattr(a, k) for k in ("limit", "k", "per_seed", "max_hops", "hops", "alpha", "damping",
                                                  "hub_percentile") if hasattr(a, k)},
                   **({"path_limit": a.path_limit} if hasattr(a, "path_limit") else {}))
    cat = open_readonly(path)
    try:
        works = [resolve_ref(cat, x) for x in (getattr(a, "works", None) or [])]
        G.check_params(seeds=len(works) or None)
        g = G.load(cat)
        corpus = G.corpus_works(cat)

        def describe_(w):
            return describe(cat, w, corpus)

        def rows(r):
            return _rows(cat, r, corpus)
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
            rows_ = g.expand(works, hops=a.hops, per_seed=a.per_seed, damping=a.damping,
                            hub_percentile=a.hub_percentile, k=a.k)
            return {"seeds": [describe_(w) for w in works], "results": rows(rows_),
                    "params": {"hops": a.hops, "per_seed": a.per_seed, "damping": a.damping,
                               "hub_percentile": a.hub_percentile, "k": a.k}}
        raise ValueError(f"unknown graph command {cmd}")
    finally:
        cat.close()
