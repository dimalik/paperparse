"""``lit search``, ``lit cites``, ``lit similar`` (design §2.6, §4, §9.2).

Search: per phrasing one list per source (local corpus ``group="paper"``, OpenAlex, S2; 20 each;
``semantic`` adds one OpenAlex semantic list for the first phrasing); every record resolved to a
work; reciprocal rank fusion (k = 60) over all lists; excluded works dropped (after following
``merged_into``); the year filter re-applied where the year is known; top ``k``.

A source that is unavailable, degraded or out of allowance never fails the command; it is named
in ``sources``. ``answered`` lists the sources that returned at least one list.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import events
from .catalog import Catalog
from .config import credentials as load_credentials
from .transport import Client, ProviderError, status_text
from .local import sync_bundle
from .resolve import upsert_record
from .sources import S2, OpenAlex

__all__ = ["RRF_K", "PER_LIST", "make_sources", "LocalSearch", "search", "cites", "similar", "result_obj",
           "ensure_provider_id", "allowance", "rrf_lists"]

RRF_K = 60
PER_LIST = 20
ABSTRACT_CHARS = 400
MAX_AUTHORS = 5
SOURCES = ("local", "openalex", "s2")


def make_sources(catalog: Catalog, creds=None, *, transport=None, clock=time, fresh: bool = False) -> dict:
    """``{"openalex": OpenAlex, "s2": S2}`` over one ``Client`` each; credentials from ``config``."""
    creds = load_credentials() if creds is None else creds
    return {"openalex": OpenAlex(Client("openalex", catalog, transport, clock, creds, fresh)),
            "s2": S2(Client("s2", catalog, transport, clock, creds, fresh))}


class LocalSearch:
    """The corpus search of ``paperparse-corpus search`` (hybrid, same embedder and budget
    construction), grouped by paper. ``search(q, k)`` → ordered ``paper_id`` list."""

    name = "local"

    def __init__(self, corpus: Path):
        from ..corpus.read import open_index
        from ..corpus.spend import Budget
        self.corpus = Path(corpus)
        self.store = open_index(self.corpus)  # NotFound when there is no index
        self.budget = Budget()
        self._emb = None

    def _embedder(self):
        if self._emb is None:
            from ..corpus.cli import _embedder
            emb, why, _ = _embedder(argparse.Namespace(model=None, dimensions=None), self.budget, self.store)
            self._emb = (emb, why)
        return self._emb

    def search(self, q: str, k: int = PER_LIST) -> list[str]:
        from ..corpus.search import search as corpus_search
        emb, why = self._embedder()
        res = corpus_search(self.store, q, k=k, group="paper", mode="hybrid", embedder=emb, embedder_error=why)
        return [h["paper_id"] for h in res.get("hits") or []]

    def close(self) -> None:
        self.store.close()


def allowance(sources: dict) -> dict:
    c = sources["openalex"].client
    return {"openalex_used_usd": round(c.usage_today()["cost_units"], 6), "openalex_cap_usd": c.cap_usd()}


def _cut_authors(a: list) -> list:
    return a[:MAX_AUTHORS] + (["et al."] if len(a) > MAX_AUTHORS else [])


def result_obj(catalog: Catalog, wid: str, *, score: float | None = None, lists: list | None = None) -> dict:
    w = catalog.get_work(wid)
    out = {"work_id": w["work_id"], "title": w["title"], "year": w["year"], "venue": w["venue"],
           "authors": _cut_authors(w["authors"] or []), "abstract": (w["abstract"] or "")[:ABSTRACT_CHARS] or None,
           "cited_by_count": w["cited_by_count"], "ids": catalog.idents(w["work_id"]),
           "have": catalog.have(w["work_id"])}
    if score is not None:
        out["score"] = round(score, 6)
    if lists is not None:
        out["lists"] = lists
    return out


def _live(catalog: Catalog, wid: str) -> str:
    w = catalog.get_work(wid)
    return w["work_id"] if w else wid


def rrf_lists(lists: list[dict], k: int = RRF_K) -> list[tuple[str, float, list]]:
    """``lists``: ``[{"source", "phrasing", ..., "ids": [work ids best first]}]``. Returns
    ``[(work_id, score, [{"source", "phrasing", "rank", ...}])]`` best first; ties by best single
    rank, then work id."""
    score: dict[str, float] = {}
    where: dict[str, list] = {}
    best: dict[str, int] = {}
    for li in lists:
        meta = {k2: v for k2, v in li.items() if k2 != "ids"}
        for r, wid in enumerate(li["ids"], 1):
            score[wid] = score.get(wid, 0.0) + 1.0 / (k + r)
            where.setdefault(wid, []).append({**meta, "rank": r})
            best[wid] = min(best.get(wid, r), r)
    order = sorted(score, key=lambda w: (-score[w], best[w], w))
    return [(w, score[w], where[w]) for w in order]


def _dedupe(ids: list[str]) -> list[str]:
    seen: set = set()
    return [w for w in ids if not (w in seen or seen.add(w))]


def _in_years(w: dict, year_from, year_to) -> bool:
    y = w.get("year")
    if y is None:
        return True
    return (year_from is None or y >= year_from) and (year_to is None or y <= year_to)


def _resolve_refs(catalog: Catalog, refs) -> tuple[set, list]:
    from .cli import RefError, resolve_ref
    got, unknown = set(), []
    for ref in refs or []:
        try:
            got.add(resolve_ref(catalog, ref))
        except RefError:
            unknown.append(ref)
    return got, unknown


def search(corpus: Path, catalog: Catalog, phrasings: list[str], *, need: str | None = None,
           sources=SOURCES, k: int = 20, year_from: int | None = None, year_to: int | None = None,
           semantic: bool = False, exclude=(), fresh: bool = False, sort: str = "rank",
           providers: dict | None = None, local=None, session: str | None = None) -> dict:
    """``providers``: ``make_sources(...)`` (built with ``fresh`` when None). ``local``: object with
    ``search(q, k) -> [paper_id]`` (``LocalSearch(corpus)`` when None)."""
    phrasings = [p for p in (x.strip() for x in phrasings) if p]
    if not phrasings:
        raise ValueError("no query")
    if sort not in ("rank", "year"):
        raise ValueError(f"sort must be rank or year: {sort}")
    unknown = [s for s in sources if s not in SOURCES]
    if unknown:
        raise ValueError(f"unknown source(s): {', '.join(unknown)}; expected {', '.join(SOURCES)}")
    providers = providers or make_sources(catalog, fresh=fresh)
    status = {s: ("ok" if s in sources else "not_requested") for s in SOURCES}
    answered: set = set()
    own_local = False
    if "local" in sources and local is None:
        try:
            local = LocalSearch(corpus)
            own_local = True
        except Exception as e:  # no index yet: the source is unavailable, not the command
            status["local"] = f"unavailable: {type(e).__name__}"
    if status["s2"] == "ok" and not providers["s2"].available:
        status["s2"] = f"unavailable: {providers['s2'].reason}"

    def local_work(pid: str) -> str | None:
        hit = catalog.versions_by_paper_prefix(pid)
        if hit:
            return _live(catalog, hit[0]["work_id"])
        from ..corpus.bundle import papers_dir
        r = sync_bundle(catalog, papers_dir(Path(corpus)) / pid, session=session)
        return r.get("work_id")

    lists: list[dict] = []
    try:
        for i, q in enumerate(phrasings):
            calls = [("local", False), ("openalex", False), ("s2", False)]
            if semantic and i == 0:
                calls.insert(2, ("openalex", True))
            for name, sem in calls:
                if status[name] != "ok":
                    continue
                try:
                    if name == "local":
                        ids = [w for w in (local_work(p) for p in local.search(q, PER_LIST)) if w]
                    else:
                        recs = providers[name].search(q, PER_LIST, year_from, year_to, semantic=sem)
                        ids = [upsert_record(catalog, r, session=session) for r in recs]
                except ProviderError as e:
                    status[name] = status_text(e)
                    continue
                except Exception as e:  # local search failure (index, embedder): name it, go on
                    if name != "local":
                        raise
                    status[name] = f"error: {type(e).__name__}"
                    continue
                answered.add(name)
                li = {"source": name, "phrasing": i, "ids": ids}
                if sem:
                    li["semantic"] = True
                lists.append(li)
    finally:
        if own_local:
            local.close()

    for li in lists:  # later upserts may have merged works named by earlier lists
        li["ids"] = _dedupe([_live(catalog, w) for w in li["ids"]])
    excluded, exclude_unknown = _resolve_refs(catalog, exclude)
    fused = []
    for wid, score, where in rrf_lists(lists):
        if wid in excluded:
            continue
        w = catalog.get_work(wid)
        if w is None or not _in_years(w, year_from, year_to):
            continue
        fused.append((wid, score, where, w.get("year")))
    if sort == "year":
        fused.sort(key=lambda x: (x[3] is None, -(x[3] or 0)))  # stable: rank order within a year
    fused = fused[:max(1, int(k))]
    results = [result_obj(catalog, wid, score=score, lists=where) for wid, score, where, _ in fused]
    out = {"need": need or phrasings[0], "phrasings": phrasings, "sources": status,
           "allowance": allowance(providers), "results": results}
    if exclude_unknown:
        out["exclude_unknown"] = exclude_unknown
    out["answered"] = sorted(answered)
    events.append(corpus, "search", {
        "need": out["need"], "phrasings": phrasings, "sources": status,
        "filters": {"from": list(sources), "year_from": year_from, "year_to": year_to, "exclude": list(exclude or []),
                    "semantic": semantic, "sort": sort, "k": k},
        "results": [{"work_id": r["work_id"], "lists": r["lists"]} for r in results]}, session=session)
    return out


def ensure_provider_id(catalog: Catalog, src, wid: str, *, session: str | None = None) -> str | None:
    """The work's identifier at ``src`` (``s2`` / ``openalex``); looked up through its DOI or arXiv
    id (S2 also ACL) and stored when missing. None when no route exists or the lookup finds nothing."""
    ids = catalog.idents(wid)
    if ids.get(src.name):
        return ids[src.name][0]
    for scheme in ("doi", "arxiv", "acl") if src.name == "s2" else ("doi", "arxiv"):
        if ids.get(scheme):
            rec = src.lookup(scheme, ids[scheme][0])
            if rec is not None and rec["ids"].get(src.name):
                upsert_record(catalog, rec, session=session)
                return rec["ids"][src.name]
    return None


def _order(items: list[dict], sort: str) -> list[dict]:
    if sort == "year":
        return sorted(items, key=lambda r: (r["year"] is None, -(r["year"] or 0)))
    return sorted(items, key=lambda r: (r["cited_by_count"] is None, -(r["cited_by_count"] or 0)))


def cites(corpus: Path, catalog: Catalog, wid: str, *, direction: str, limit: int = 40,
          year_from: int | None = None, sort: str = "cited", providers: dict | None = None,
          session: str | None = None) -> dict:
    """Neighbours of ``wid``. ``refs``: S2 references when S2 is usable, else OpenAlex.
    ``citing``: OpenAlex citing works (``sort``), plus the first S2 citations page for contexts."""
    if direction not in ("refs", "citing"):
        raise ValueError(f"direction must be refs or citing: {direction}")
    if sort not in ("cited", "year"):
        raise ValueError(f"sort must be cited or year: {sort}")
    providers = providers or make_sources(catalog)
    s2, oa = providers["s2"], providers["openalex"]
    status = {"openalex": "not_used", "s2": "ok" if s2.available else f"unavailable: {s2.reason}"}
    anchor = wid
    got: dict[str, dict] = {}  # work id → {"lists": [...], "contexts": [...]}

    def run(src, call):
        try:
            pid = ensure_provider_id(catalog, src, anchor, session=session)
            if pid is None:
                status[src.name] = "error: no_provider_id"
                return False
            recs = call(pid)
        except ProviderError as e:
            status[src.name] = status_text(e)
            return False
        status[src.name] = "ok"
        edges = []
        for rank, rec in enumerate(recs, 1):
            nid = upsert_record(catalog, rec, session=session)
            meta = rec.get("edge")
            a = _live(catalog, anchor)
            src_w, dst_w = (a, nid) if direction == "refs" else (nid, a)
            edges.append({"src_work": src_w, "dst_work": dst_w, "source": src.name, "meta": meta})
            g = got.setdefault(nid, {"lists": [], "contexts": []})
            g["lists"].append({"source": src.name, "rank": rank})
            if meta and meta.get("contexts") and not g["contexts"]:
                g["contexts"] = meta["contexts"]
        catalog.add_edges(edges)
        catalog.set_edge_fetch(_live(catalog, anchor), direction, src.name, len(recs), len(recs) < limit)
        return True

    if direction == "refs":
        done = s2.available and run(s2, lambda pid: s2.references(pid, limit))
        if not done:
            run(oa, lambda pid: oa.references(pid, limit))
    else:
        run(oa, lambda pid: oa.citing(pid, limit, sort, year_from))
        if s2.available:
            run(s2, lambda pid: s2.citing(pid, limit))
    items = []
    for nid, g in got.items():
        live = _live(catalog, nid)
        if live == _live(catalog, anchor):
            continue
        w = catalog.get_work(live)
        if year_from is not None and w.get("year") is not None and w["year"] < year_from:
            continue
        r = result_obj(catalog, live, lists=g["lists"])
        if g["contexts"]:
            r["contexts"] = g["contexts"]
        items.append(r)
    merged: dict[str, dict] = {}
    for r in items:  # two neighbours may have become one work
        m = merged.setdefault(r["work_id"], r)
        if m is not r:
            m["lists"] += r["lists"]
            if r.get("contexts") and not m.get("contexts"):
                m["contexts"] = r["contexts"]
    results = _order(list(merged.values()), sort)[:max(1, int(limit))]
    answered = sorted(n for n, s in status.items() if s == "ok")
    out = {"work_id": _live(catalog, anchor), "direction": direction, "sources": status,
           "allowance": allowance(providers), "results": results, "answered": answered}
    events.append(corpus, "expand", {"anchor": out["work_id"], "direction": direction, "sources": status,
                                     "filters": {"limit": limit, "year_from": year_from, "sort": sort},
                                     "results": [r["work_id"] for r in results]}, session=session)
    return out


def similar(corpus: Path, catalog: Catalog, positive: list[str], *, negative=(), limit: int = 20,
            providers: dict | None = None, session: str | None = None) -> dict:
    """S2 recommendations from positive and negative works when S2 is usable, else OpenAlex
    ``related_works`` of the first positive."""
    providers = providers or make_sources(catalog)
    s2, oa = providers["s2"], providers["openalex"]
    status = {"openalex": "not_used", "s2": "ok" if s2.available else f"unavailable: {s2.reason}"}
    recs, used = None, None
    if s2.available:
        try:
            pos = [p for p in (ensure_provider_id(catalog, s2, w, session=session) for w in positive) if p]
            neg = [p for p in (ensure_provider_id(catalog, s2, w, session=session) for w in negative) if p]
            if pos:
                recs, used = s2.recommend(pos, neg, limit), "s2"
            else:
                status["s2"] = "error: no_provider_id"
        except ProviderError as e:
            status["s2"] = status_text(e)
    if recs is None:
        try:
            oid = ensure_provider_id(catalog, oa, positive[0], session=session)
            if oid is None:
                status["openalex"] = "error: no_provider_id"
            else:
                recs, used = oa.recommend([oid], [], limit), "openalex"
                status["openalex"] = "ok"
        except ProviderError as e:
            status["openalex"] = status_text(e)
    anchors = {_live(catalog, w) for w in [*positive, *negative]}
    results, seen = [], set()
    for rank, rec in enumerate(recs or [], 1):
        nid = _live(catalog, upsert_record(catalog, rec, session=session))
        if nid in anchors or nid in seen:
            continue
        seen.add(nid)
        results.append(result_obj(catalog, nid, lists=[{"source": used, "rank": rank}]))
    results = results[:max(1, int(limit))]
    out = {"positive": [_live(catalog, w) for w in positive], "negative": [_live(catalog, w) for w in negative],
           "sources": status, "allowance": allowance(providers), "results": results,
           "answered": [used] if recs is not None else []}
    events.append(corpus, "expand", {"anchor": out["positive"], "negative": out["negative"], "direction": "similar",
                                     "sources": status, "filters": {"limit": limit},
                                     "results": [r["work_id"] for r in results]}, session=session)
    return out

