"""``paperparse-corpus graph …``: the graph tools over a corpus directory's catalog, one JSON object each.

``WORK`` arguments are what ``lit`` accepts (``lit.cli.resolve_ref``: work id, ``arxiv:…``, ``doi:…``,
a corpus paper id prefix, …); an unknown work → ``RefError`` (exit 3). Every output echoes the
effective parameters under ``params`` and describes each work with ``work_id, title, year, arxiv,
have, in_corpus``. Read-only: the catalog is never created here (no catalog → exit 3).
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["COMMANDS", "run_graph", "describe"]

COMMANDS = ("related", "path", "co-cited", "coupled", "ppr", "expand", "stats")


def describe(cat, wid: str) -> dict:
    w = cat.get_work(wid) or {}
    ids = cat.idents(wid)
    have = cat.have(wid)
    return {"work_id": wid, "title": w.get("title"), "year": w.get("year"),
            "arxiv": (ids.get("arxiv") or [None])[0], "have": have, "in_corpus": have == "parsed"}


def _rows(cat, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        d = describe(cat, r["work_id"])
        out.append({**d, **{k: v for k, v in r.items() if k not in d or k == "in_corpus"}})
    return out


def run_graph(a, corpus: Path) -> dict:
    """Run one ``graph`` subcommand (``a.graph_cmd``) against ``corpus``. Raises ``RefError``
    (unknown work, no catalog) and ``ValueError`` (a parameter out of bounds)."""
    from ..lit.catalog import open_catalog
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
    cat = open_catalog(path)
    try:
        works = [resolve_ref(cat, x) for x in (getattr(a, "works", None) or [])]
        G.check_params(seeds=len(works) or None)
        g = G.load(cat)
        if cmd == "stats":
            return {"stats": g.stats(a.hub_percentile), "params": {"hub_percentile": a.hub_percentile}}
        if cmd == "related":
            rows = g.related(works[0], a.direction, a.limit, a.in_corpus)
            return {"work": describe(cat, works[0]), "direction": a.direction, "neighbours": _rows(cat, rows),
                    "params": {"direction": a.direction, "limit": a.limit, "in_corpus": a.in_corpus}}
        if cmd == "path":
            res = g.path(works[0], works[1], a.max_hops, a.path_limit, a.through_hubs, a.hub_percentile)
            names = {n for p in res["paths"] for n in p["nodes"]}
            return {"from": describe(cat, works[0]), "to": describe(cat, works[1]), "paths": res["paths"],
                    "works": {n: describe(cat, n) for n in sorted(names)}, "hub_threshold": res["hub_threshold"],
                    "params": {"max_hops": a.max_hops, "limit": a.path_limit, "through_hubs": a.through_hubs,
                               "hub_percentile": a.hub_percentile}}
        if cmd == "co-cited":
            return {"work": describe(cat, works[0]), "results": _rows(cat, g.co_cited(works[0], a.k)),
                    "params": {"k": a.k}}
        if cmd == "coupled":
            return {"work": describe(cat, works[0]), "results": _rows(cat, g.coupled(works[0], a.k)),
                    "params": {"k": a.k}}
        if cmd == "ppr":
            return {"seeds": [describe(cat, w) for w in works],
                    "results": _rows(cat, g.ppr(works, a.k, a.alpha)),
                    "params": {"k": a.k, "alpha": a.alpha, "iterations": G.PPR_ITERATIONS}}
        if cmd == "expand":
            rows = g.expand(works, hops=a.hops, per_seed=a.per_seed, damping=a.damping,
                            hub_percentile=a.hub_percentile, k=a.k)
            return {"seeds": [describe(cat, w) for w in works], "results": _rows(cat, rows),
                    "params": {"hops": a.hops, "per_seed": a.per_seed, "damping": a.damping,
                               "hub_percentile": a.hub_percentile, "k": a.k}}
        raise ValueError(f"unknown graph command {cmd}")
    finally:
        cat.close()
