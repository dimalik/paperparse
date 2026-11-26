"""``lit`` / ``python -m paperparse_ext.lit`` — one JSON object on stdout (design §4).

Commands: ``search``, ``cites``, ``similar``, ``providers``, ``show WORK``, ``sync-local [--resolve]``.
Exit codes: 0 ok (``search``/``cites``/``similar``: at least one source answered), 1 error (or no
source answered), 2 usage (also an ambiguous reference), 3 not found.
Corpus directory: ``--corpus DIR``, else ``$PAPERPARSE_CORPUS``, else ``~/.local/share/paperparse/corpus``.

A ``WORK`` is a work id, ``doi:…``, ``arxiv:…``, ``s2:…``, ``openalex:…``, ``acl:…``, an arxiv.org /
doi.org / aclanthology.org URL, or a corpus ``paper_id`` prefix (6–16 hex).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import CatalogError, SqliteCatalog, open_catalog
from .config import catalog_path, corpus_dir
from .ids import derived_ids, parse_work_ref
from .transport import ProviderError
from .local import resolve_local, sync_local

__all__ = ["main", "resolve_ref", "RefError"]


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


class _UsageError(Exception):
    pass


class RefError(Exception):
    def __init__(self, code: str, message: str, exit_code: int, **extra):
        super().__init__(message)
        self.code, self.exit_code, self.extra = code, exit_code, extra


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # JSON on stdout instead of argparse's usage text
        raise _UsageError(f"{self.prog}: {message}")


def _fail(code: str, message: str, exit_code: int, **extra) -> int:
    print(f"error: {message}", file=sys.stderr)
    _print({"error": {"code": code, "message": message, **extra}})
    return exit_code


def _build() -> argparse.ArgumentParser:
    ap = _Parser(prog="lit", description="Literature catalog: works, identifiers, versions, local bundles.")
    ap.add_argument("--corpus", help="corpus directory (default $PAPERPARSE_CORPUS or "
                                     "~/.local/share/paperparse/corpus)")
    ap.add_argument("--session", help="research session id (recorded in events)")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        # also accepted after the command; SUPPRESS keeps a value given before it
        p.add_argument("--corpus", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--session", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        return p

    p = cmd("show", "metadata, all identifiers, versions, what we hold, jobs, fetched neighbourhoods")
    p.add_argument("work")
    p = cmd("sync-local", "make a work and a local version for every corpus bundle (offline)")
    p.add_argument("--resolve", action="store_true",
                   help="then look the works up at the providers (by DOI / arXiv id, else S2 title match)")
    p = cmd("search", "one merged candidate list from the local corpus, OpenAlex and Semantic Scholar")
    p.add_argument("query")
    p.add_argument("--q", action="append", default=[], help="another phrasing (repeatable, up to 5 in all)")
    p.add_argument("--need", help="the information need behind the phrasings (recorded)")
    p.add_argument("--from", dest="sources", default="local,openalex,s2", help="sources (default all three)")
    p.add_argument("--semantic", action="store_true", help="add one OpenAlex semantic search for the first phrasing")
    p.add_argument("--year-from", type=int)
    p.add_argument("--year-to", type=int)
    p.add_argument("--sort", choices=("rank", "year"), default="rank")
    p.add_argument("-k", type=int, default=20)
    p.add_argument("--exclude", action="append", default=[], metavar="WORK")
    p.add_argument("--fresh", action="store_true", help="do not read the provider cache")
    p = cmd("cites", "neighbours in the citation graph (stored as edges)")
    p.add_argument("work")
    p.add_argument("--direction", choices=("refs", "citing"), required=True)
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--year-from", type=int)
    p.add_argument("--sort", choices=("year", "cited"), default="cited")
    p.add_argument("--fresh", action="store_true")
    p = cmd("similar", "works like these (S2 recommendations; without S2, OpenAlex related works)")
    p.add_argument("work", nargs="+")
    p.add_argument("--not", dest="negative", nargs="+", default=[], metavar="WORK")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--fresh", action="store_true")
    cmd("providers", "which sources are usable, credentials present (yes/no), today's usage")
    return ap


def resolve_ref(cat: SqliteCatalog, text: str) -> str:
    """Current work id for a ``WORK`` argument. Raises ``RefError``."""
    try:
        scheme, value = parse_work_ref(text)
    except ValueError as e:
        raise RefError("usage", str(e), 2) from None
    if scheme == "work":
        w = cat.get_work(value)
        if w is None:
            raise RefError("not_found", f"no such work: {value}", 3)
        return w["work_id"]
    if scheme == "paper":
        hits = cat.versions_by_paper_prefix(value)
        pids = sorted({h["paper_id"] for h in hits})
        if not pids:
            raise RefError("not_found", f"no work for paper id prefix: {value}", 3)
        if len(pids) > 1:
            raise RefError("ambiguous", f"paper id prefix {value} matches {len(pids)} papers", 2,
                           candidates=[{"paper_id": h["paper_id"], "work_id": cat.get_work(h["work_id"])["work_id"]}
                                       for h in hits])
        wid = hits[0]["work_id"]
    else:
        wid = cat.find_ident(scheme, value)
        if wid is None and scheme == "doi":
            extra = derived_ids({"doi": value})
            wid = next((w for s in ("arxiv", "acl") if s in extra and (w := cat.find_ident(s, extra[s]))), None)
        if wid is None:
            raise RefError("not_found", f"no work with {scheme}:{value}", 3)
    w = cat.get_work(wid)
    if w is None:
        raise RefError("not_found", f"no such work: {wid}", 3)
    return w["work_id"]


_FETCHABLE = ("doi", "arxiv", "s2", "openalex")


def _fetch_ref(cat: SqliteCatalog, text: str, providers: dict, session: str | None) -> str:
    """``resolve_ref``; an unknown ``doi:`` / ``arxiv:`` / ``s2:`` / ``openalex:`` reference is looked
    up at the providers (S2 first when it has a key, then OpenAlex) and stored."""
    from .transport import ProviderError, status_text
    from .resolve import upsert_record
    try:
        return resolve_ref(cat, text)
    except RefError as e:
        if e.code != "not_found":
            raise
        scheme, value = parse_work_ref(text)
        if scheme not in _FETCHABLE:
            raise
        tried = {}
        for name in ("s2", "openalex"):
            src = providers[name]
            if not src.available or (name == "s2" and scheme == "openalex") or (name == "openalex" and scheme == "s2"):
                continue
            try:
                rec = src.lookup(scheme, value)
            except ProviderError as pe:
                tried[name] = status_text(pe)
                continue
            if rec is not None:
                upsert_record(cat, rec, session=session)
                return resolve_ref(cat, text)
            tried[name] = "not_found"
        raise RefError("not_found", f"no work with {scheme}:{value}", 3, providers=tried) from None


def _show(cat: SqliteCatalog, wid: str) -> dict:
    w = cat.get_work(wid)
    work = {k: w[k] for k in ("work_id", "title", "year", "venue", "authors", "abstract", "cited_by_count")}
    work["ids"] = cat.idents(wid)
    work["oa"] = w["oa"]
    versions = [{k: v for k, v in r.items() if k != "work_id"} for r in cat.versions(wid)]
    return {"work": work, "versions": versions, "have": cat.have(wid), "jobs": cat.jobs(wid),
            "edges_fetched": cat.edge_fetches(wid)}


def _providers(corpus: Path) -> dict:
    import time
    from ..corpus.bundle import bundle_dirs
    from .config import credentials
    from .transport import allowance_cap, utc_day
    present = credentials().present()
    day = utc_day(time.time())
    use = {"openalex": {"requests": 0, "cost_units": 0.0}, "s2": {"requests": 0, "cost_units": 0.0}}
    path = catalog_path(corpus)
    if path.is_file():  # read-only: no catalog is created to answer this
        cat = open_catalog(path)
        try:
            use = {p: cat.usage(p, day) for p in use}
        finally:
            cat.close()
    return {"local": {"papers": len(bundle_dirs(corpus))},
            "openalex": {"key": present["OPENALEX_API_KEY"], "used_usd": round(use["openalex"]["cost_units"], 6),
                         "cap_usd": allowance_cap(present["OPENALEX_API_KEY"]),
                         "requests_today": use["openalex"]["requests"]},
            "s2": {"key": present["S2_API_KEY"], "requests_today": use["s2"]["requests"]}}


def main(argv: list[str] | None = None, *, transport=None, clock=None, local=None) -> int:
    """``transport``, ``clock``, ``local``: test seams for the provider clients and the local search."""
    try:
        a = _build().parse_args(argv)
    except _UsageError as e:
        return _fail("usage", str(e), 2)
    corpus = corpus_dir(a.corpus)
    rc = 0

    def sources(cat):
        import time
        from .search import make_sources
        return make_sources(cat, transport=transport, clock=clock or time, fresh=getattr(a, "fresh", False))

    try:
        if a.cmd == "show":
            path = catalog_path(corpus)
            if not path.is_file():  # read-only: do not create a catalog to answer "not found"
                try:
                    parse_work_ref(a.work)
                except ValueError as e:
                    return _fail("usage", str(e), 2)
                return _fail("not_found", f"no catalog in {corpus} (run `lit sync-local`)", 3)
            cat = open_catalog(path)
            try:
                res = _show(cat, _fetch_ref(cat, a.work, sources(cat), a.session))
            finally:
                cat.close()
        elif a.cmd == "sync-local":
            cat = open_catalog(catalog_path(corpus))
            try:
                res = sync_local(Path(corpus), cat, session=a.session)
                if a.resolve:
                    p = sources(cat)
                    res["resolve"] = resolve_local(cat, p["s2"], p["openalex"], session=a.session)
            finally:
                cat.close()
        elif a.cmd == "providers":
            res = _providers(Path(corpus))
        else:
            from .search import cites, search, similar
            cat = open_catalog(catalog_path(corpus))
            try:
                p = sources(cat)
                if a.cmd == "search":
                    phrasings = [a.query, *a.q]
                    if len(phrasings) > 5:
                        return _fail("usage", "at most 5 phrasings (the query and 4 --q)", 2)
                    srcs = [x.strip() for x in a.sources.split(",") if x.strip()]
                    bad = [x for x in srcs if x not in ("local", "openalex", "s2")]
                    if bad or not srcs:
                        return _fail("usage", f"--from takes local, openalex, s2 (got {a.sources!r})", 2)
                    res = search(Path(corpus), cat, phrasings, need=a.need, sources=srcs, k=a.k,
                                 year_from=a.year_from, year_to=a.year_to, semantic=a.semantic, exclude=a.exclude,
                                 fresh=a.fresh, sort=a.sort, providers=p, local=local, session=a.session)
                elif a.cmd == "cites":
                    wid = _fetch_ref(cat, a.work, p, a.session)
                    res = cites(Path(corpus), cat, wid, direction=a.direction, limit=a.limit,
                                year_from=a.year_from, sort=a.sort, providers=p, session=a.session)
                else:
                    pos = [_fetch_ref(cat, w, p, a.session) for w in a.work]
                    neg = [_fetch_ref(cat, w, p, a.session) for w in a.negative]
                    res = similar(Path(corpus), cat, pos, negative=neg, limit=a.limit, providers=p,
                                  session=a.session)
            finally:
                cat.close()
            if not res.get("answered"):
                rc = 1
                print("error: no source answered", file=sys.stderr)
    except RefError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except (OSError, ValueError, CatalogError, ProviderError) as e:
        return _fail("error", f"{type(e).__name__}: {e}", 1)
    _print(res)
    return rc
