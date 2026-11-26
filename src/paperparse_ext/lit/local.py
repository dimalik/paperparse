"""Offline ``lit sync-local``: every corpus bundle becomes a work with a ``local`` version (design §2.4).

``resolve_local`` is the online ``--resolve`` step.

Identifiers are read from the first page (the blocks on the lowest page number) by pattern; an
identifier kind is used only when exactly one distinct value of it is found there. Bundles are
only read, never changed. Idempotent.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..corpus.bundle import bundle_dirs
from .catalog import Catalog
from .ids import norm_arxiv, norm_doi, title_key
from .resolve import upsert

__all__ = ["sync_local", "sync_bundle", "resolve_local", "first_page_ids"]

_ARXIV_STAMP = re.compile(r"arXiv:\s?(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
_DOI_TEXT = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")


def _load(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def first_page_ids(doc: dict) -> dict:
    """``{"arxiv": id, "arxiv_version": vN | None, "doi": doi}`` (keys only when unambiguous)."""
    items = [b for b in (doc.get("blocks") or []) if isinstance(b, dict) and isinstance(b.get("page"), int)]
    items += [f for f in (doc.get("furniture") or []) if isinstance(f, dict) and isinstance(f.get("page"), int)]
    if not items:
        return {}
    first = min(b["page"] for b in items)
    texts = []
    for b in items:
        if b["page"] == first:
            texts.extend(t for t in {b.get("text") or "", b.get("md") or ""} if t)
    text = "\n".join(texts)
    out: dict = {}
    arx: dict = {}
    for m in _ARXIV_STAMP.finditer(text):
        aid, ver = norm_arxiv(m.group(1))
        if aid:
            arx.setdefault(aid, set()).add(ver)
    if len(arx) == 1:
        aid, vers = next(iter(arx.items()))
        out["arxiv"] = aid
        vs = {v for v in vers if v}
        out["arxiv_version"] = vs.pop() if len(vs) == 1 else None
    dois = {d for m in _DOI_TEXT.finditer(text) if (d := norm_doi(m.group(0).rstrip(".,;)")))}
    if len(dois) == 1:
        out["doi"] = dois.pop()
    return out


def sync_bundle(catalog: Catalog, d: Path, *, session: str | None = None) -> dict:
    """One bundle → work + ``local`` version. ``{"work_id", "status", "arxiv", "doi"}`` or ``{"error"}``."""
    man = _load(d / "manifest.json")
    doc = _load(d / "paper.json")
    sha = man.get("source_sha256") or (doc.get("source") or {}).get("sha256")
    if not sha:
        return {"error": "no source_sha256"}
    found = first_page_ids(doc)
    ids = {"sha256": sha}
    for k in ("arxiv", "doi"):
        if found.get(k):
            ids[k] = found[k]
    rec = {"source": "local", "ids": ids, "title": man.get("title"), "arxiv_version": found.get("arxiv_version")}
    res = upsert(catalog, rec, session=session)
    pipeline = man.get("pipeline") or doc.get("pipeline") or {}
    catalog.add_version(res.work_id, kind="local", label=found.get("arxiv_version"),
                        pdf_sha256=sha, paper_id=man.get("paper_id") or d.name,
                        fidelity="chandra+opus" if pipeline.get("escalation") else "chandra",
                        n_pages=man.get("n_pages"), fetched_at=man.get("created"))
    return {"work_id": res.work_id, "status": res.status, "arxiv": "arxiv" in ids, "doi": "doi" in ids}


def sync_local(corpus: Path, catalog: Catalog, *, session: str | None = None) -> dict:
    out = {"bundles": 0, "works_new": 0, "works_matched": 0, "with_arxiv": 0, "with_doi": 0, "errors": []}
    for d in bundle_dirs(Path(corpus)):
        r = sync_bundle(catalog, d, session=session)
        if "error" in r:
            out["errors"].append({"bundle": d.name, "error": r["error"]})
            continue
        out["bundles"] += 1
        out["with_arxiv"] += r["arxiv"]
        out["with_doi"] += r["doi"]
        out["works_new" if r["status"] == "new" else "works_matched"] += 1
    return out


def _first(ids: dict, scheme: str) -> str | None:
    v = ids.get(scheme)
    return v[0] if v else None


def resolve_local(catalog: Catalog, s2, openalex, *, session: str | None = None) -> dict:
    """``sync-local --resolve`` (design §2.4): every local work that lacks the identifier of an
    available provider is looked up there by DOI or arXiv id (S2 also by ACL id); a work with none
    of these is matched by S2 ``title_match``, accepted only when the title keys are equal, and then
    looked up at OpenAlex through the identifiers S2 gave. Every record found is upserted with the
    work's ``sha256`` added, so it joins this work (and fills authors, year, venue, ids; a local
    title is replaced, see ``resolve``). A provider that fails is named in ``sources`` and skipped
    for the remaining works."""
    from .transport import ProviderError, status_text

    status = {"s2": "ok" if s2.available else f"unavailable: {s2.reason}", "openalex": "ok"}
    out = {"resolved_by_id": 0, "resolved_by_title": 0, "unresolved": 0, "already": 0, "unresolved_works": []}

    def call(src, fn, *args):
        if status[src.name] != "ok":
            return None
        try:
            return fn(*args)
        except ProviderError as e:
            status[src.name] = status_text(e)
            return None

    def bind(wid, rec):
        sha = _first(catalog.idents(wid), "sha256")
        if sha:
            rec = {**rec, "ids": {**rec["ids"], "sha256": sha}}
        upsert(catalog, rec, session=session)
        w = catalog.get_work(wid)
        return w["work_id"] if w else wid

    for wid in catalog.local_works():
        ids = catalog.idents(wid)
        want = [src for src in (s2, openalex) if src.available and src.name not in ids]
        if not want:
            out["already"] += 1
            continue
        how = None
        for src in want:
            ids = catalog.idents(wid)
            if src.name in ids:
                continue
            schemes = ("doi", "arxiv", "acl") if src.name == "s2" else ("doi", "arxiv")
            rec = None
            for scheme in schemes:
                if _first(ids, scheme):
                    rec = call(src, src.lookup, scheme, _first(ids, scheme))
                    if rec is not None:
                        break
            if rec is not None:
                wid = bind(wid, rec)
                how = how or "id"
                continue
            if src.name == "s2" and not any(_first(ids, s) for s in schemes):
                w = catalog.get_work(wid)
                if w and (w.get("title") or "").strip():
                    m = call(src, src.title_match, w["title"])
                    if m is not None and title_key(m.get("title")) == title_key(w["title"]):
                        wid = bind(wid, m)
                        how = "title"
        if how == "title":
            out["resolved_by_title"] += 1
        elif how == "id":
            out["resolved_by_id"] += 1
        else:
            out["unresolved"] += 1
            out["unresolved_works"].append(wid)
    out["sources"] = status
    return out

