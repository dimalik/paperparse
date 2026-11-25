"""``lit`` / ``python -m paperparse_ext.lit`` — one JSON object on stdout (design §4).

Commands in this phase: ``show WORK``, ``sync-local``. Exit codes: 0 ok, 1 error, 2 usage
(also an ambiguous reference or a feature not available yet), 3 not found.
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
from .local import sync_local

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
    p.add_argument("--resolve", action="store_true", help="look the works up at the providers (not available yet)")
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


def _show(cat: SqliteCatalog, wid: str) -> dict:
    w = cat.get_work(wid)
    work = {k: w[k] for k in ("work_id", "title", "year", "venue", "authors", "abstract", "cited_by_count")}
    work["ids"] = cat.idents(wid)
    work["oa"] = w["oa"]
    versions = [{k: v for k, v in r.items() if k != "work_id"} for r in cat.versions(wid)]
    return {"work": work, "versions": versions, "have": cat.have(wid), "jobs": cat.jobs(wid),
            "edges_fetched": cat.edge_fetches(wid)}


def main(argv: list[str] | None = None) -> int:
    try:
        a = _build().parse_args(argv)
    except _UsageError as e:
        return _fail("usage", str(e), 2)
    corpus = corpus_dir(a.corpus)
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
                res = _show(cat, resolve_ref(cat, a.work))
            finally:
                cat.close()
        else:  # sync-local
            if a.resolve:
                return _fail("not_available", "sync-local --resolve needs the provider clients (not built yet)", 2)
            cat = open_catalog(catalog_path(corpus))
            try:
                res = sync_local(Path(corpus), cat, session=a.session)
            finally:
                cat.close()
    except RefError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except (OSError, ValueError, CatalogError) as e:
        return _fail("error", f"{type(e).__name__}: {e}", 1)
    _print(res)
    return 0
