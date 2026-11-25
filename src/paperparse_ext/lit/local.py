"""Offline ``lit sync-local``: every corpus bundle becomes a work with a ``local`` version (design §2.4).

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
from .ids import norm_arxiv, norm_doi
from .resolve import upsert

__all__ = ["sync_local", "first_page_ids"]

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


def sync_local(corpus: Path, catalog: Catalog, *, session: str | None = None) -> dict:
    out = {"bundles": 0, "works_new": 0, "works_matched": 0, "with_arxiv": 0, "with_doi": 0, "errors": []}
    for d in bundle_dirs(Path(corpus)):
        man = _load(d / "manifest.json")
        doc = _load(d / "paper.json")
        sha = man.get("source_sha256") or (doc.get("source") or {}).get("sha256")
        if not sha:
            out["errors"].append({"bundle": d.name, "error": "no source_sha256"})
            continue
        out["bundles"] += 1
        found = first_page_ids(doc)
        ids = {"sha256": sha}
        for k in ("arxiv", "doi"):
            if found.get(k):
                ids[k] = found[k]
        out["with_arxiv"] += "arxiv" in ids
        out["with_doi"] += "doi" in ids
        rec = {"source": "local", "ids": ids, "title": man.get("title"),
               "arxiv_version": found.get("arxiv_version")}
        res = upsert(catalog, rec, session=session)
        out["works_new" if res.status == "new" else "works_matched"] += 1
        pipeline = man.get("pipeline") or doc.get("pipeline") or {}
        catalog.add_version(res.work_id, kind="local", label=found.get("arxiv_version"),
                            pdf_sha256=sha, paper_id=man.get("paper_id") or d.name,
                            fidelity="chandra+opus" if pipeline.get("escalation") else "chandra",
                            n_pages=man.get("n_pages"), fetched_at=man.get("created"))
    return out
