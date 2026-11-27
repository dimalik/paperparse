"""Identity resolution: one provider record → one work (design §2.4).

Rules, in order:
1. Any shared strong identifier → that work. When the record's identifiers point at several
   existing works, they are merged into the oldest (by ``first_seen``); every other gets
   ``merged_into`` and one ``identity_merge`` event is logged per merged-away work.
2. No strong match: the work with an equal title key of at least 25 characters, a year at most
   1 apart and the same first-author surname (all three required).
3. Otherwise a new work.

Field precedence: a non-empty value is never replaced by an empty one (title, year, venue,
authors and type keep the first non-empty value); the longer abstract wins and records
``abstract_source``; ``cited_by_count`` is the maximum; ``oa`` locations accumulate, unique by URL.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import events
from .catalog import Catalog, now_iso
from .ids import STRONG_SCHEMES, norm_ids, surname, title_key

__all__ = ["MIN_TITLE_KEY", "WorkIdExhausted", "Upsert", "upsert", "upsert_record", "new_work_id", "merge_fields", "year_of",
           "author_names"]

MIN_TITLE_KEY = 25
WORK_ID_MIN_HEX, WORK_ID_MAX_HEX = 12, 20  # lit.ids.WORK_ID_RE: w[0-9a-f]{12,20}


@dataclass(frozen=True)
class Upsert:
    work_id: str
    status: str  # "new" | "matched" | "merged" (matched and merged existing works)
    arxiv_version: str | None
    merged: tuple[str, ...] = ()


def _empty(v) -> bool:
    return v is None or (isinstance(v, (str, list, dict)) and not (v.strip() if isinstance(v, str) else v))


def year_of(v) -> int | None:
    """The year as an int, or None."""
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def author_names(v) -> list:
    """Author names (strings, or dicts with ``name`` / ``display_name``), stripped, empties dropped."""
    out = []
    for a in v or []:
        if isinstance(a, dict):
            a = a.get("name") or a.get("display_name")
        if isinstance(a, str) and a.strip():
            out.append(a.strip())
    return out


_year, _authors = year_of, author_names  # the former private names


def _oa(v, default_source: str | None) -> list[dict]:
    out = []
    for e in v or []:
        if isinstance(e, str):
            e = {"url": e}
        if not isinstance(e, dict) or not (e.get("url") or "").strip():
            continue
        out.append({"url": e["url"].strip(), "license": e.get("license"), "source": e.get("source") or default_source})
    return out


class WorkIdExhausted(ValueError):
    """Every work id ``WORK_ID_RE`` allows for this seed (12, 14, …, 20 hex) is taken."""


def new_work_id(catalog: Catalog, ids: dict, tkey: str, year) -> str:
    """``w`` + 12 hex of sha256 of the first strong identifier (``scheme:value``) or of
    ``title:<key>:<year>``; extended by 2 hex while the id is taken, at most to 20 hex (the
    ``WORK_ID_RE`` limit); when all five are taken → ``WorkIdExhausted``."""
    seed = next((f"{s}:{ids[s]}" for s in STRONG_SCHEMES if ids.get(s)), None)
    if seed is None:
        seed = f"title:{tkey}:{'' if year is None else year}"
    h = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    for n in range(WORK_ID_MIN_HEX, WORK_ID_MAX_HEX + 1, 2):
        if not catalog.has_work_id(f"w{h[:n]}"):
            return f"w{h[:n]}"
    raise WorkIdExhausted(f"no free work id for {seed!r}: w{h[:WORK_ID_MIN_HEX]}… taken at every length up to "
                          f"{WORK_ID_MAX_HEX} hex (too many works with this title and year?)")


def merge_fields(work: dict, rec: dict, source: str | None, abstract_source: str | None = None) -> dict:
    """Changed columns when ``rec`` (record-shaped: title, year, venue, authors, abstract, type,
    cited_by_count, oa) is folded into ``work`` under the precedence rules. Empty dict = no change."""
    upd: dict = {}
    title = (rec.get("title") or "").strip() or None
    if title and _empty(work.get("title")):
        upd["title"] = title
        upd["title_norm"] = title_key(title)
    year = _year(rec.get("year"))
    if year is not None and work.get("year") is None:
        upd["year"] = year
    for k in ("venue", "type"):
        v = (rec.get(k) or "").strip() if isinstance(rec.get(k), str) else None
        if v and _empty(work.get(k)):
            upd[k] = v
    authors = _authors(rec.get("authors"))
    if authors and not work.get("authors"):
        upd["authors"] = authors
        upd["first_author_norm"] = surname(authors)
    abstract = (rec.get("abstract") or "").strip() if isinstance(rec.get("abstract"), str) else ""
    if abstract and len(abstract) > len((work.get("abstract") or "").strip()):
        upd["abstract"] = abstract
        upd["abstract_source"] = abstract_source or source
    cbc = rec.get("cited_by_count")
    if isinstance(cbc, int) and not isinstance(cbc, bool) and (work.get("cited_by_count") is None
                                                               or cbc > work["cited_by_count"]):
        upd["cited_by_count"] = cbc
    have = list(work.get("oa") or [])
    urls = {e["url"] for e in have}
    added = False
    for e in _oa(rec.get("oa"), source):
        if e["url"] not in urls:
            have.append(e)
            urls.add(e["url"])
            added = True
    if added:
        upd["oa"] = have
    return upd


def _apply(catalog: Catalog, work: dict, rec: dict, source, abstract_source=None) -> None:
    upd = merge_fields(work, rec, source, abstract_source)
    if upd:
        upd["updated_at"] = now_iso()
        catalog.update_work(work["work_id"], upd)


def _title_match(catalog: Catalog, tkey: str, year, sname) -> dict | None:
    if len(tkey) < MIN_TITLE_KEY or year is None or not sname:
        return None
    for w in catalog.title_candidates(tkey):
        if w.get("year") is not None and abs(w["year"] - year) <= 1 and w.get("first_author_norm") == sname:
            return w
    return None


def upsert(catalog: Catalog, record: dict, *, session: str | None = None, title_match: bool = True) -> Upsert:
    """Resolve ``record`` (the normalised provider record) to a work, create or update it, attach
    its identifiers. Atomic. ``title_match=False`` (opt-in) skips rule 2: without a strong match the
    record always gets a new work."""
    source = record.get("source")
    ids, version = norm_ids(record.get("ids"))
    if record.get("arxiv_version"):
        version = str(record["arxiv_version"]).lower()
    tkey = title_key(record.get("title"))
    year = _year(record.get("year"))
    sname = surname(_authors(record.get("authors")))
    with catalog.transaction():
        hits: list[dict] = []
        for scheme in STRONG_SCHEMES:
            if scheme in ids:
                wid = catalog.find_ident(scheme, ids[scheme])
                w = catalog.get_work(wid) if wid else None
                if w and all(h["work_id"] != w["work_id"] for h in hits):
                    hits.append(w)
        merged: list[str] = []
        if hits:
            hits.sort(key=lambda w: (w["first_seen"] or "", w["work_id"]))
            keep = hits[0]
            for gone in hits[1:]:
                catalog.merge_works(keep["work_id"], gone["work_id"])
                _apply(catalog, keep, gone, gone.get("abstract_source"), gone.get("abstract_source"))
                keep = catalog.get_work(keep["work_id"])
                merged.append(gone["work_id"])
                if catalog.corpus is not None:
                    events.append(catalog.corpus, "identity_merge",
                                  {"kept": keep["work_id"], "merged": gone["work_id"], "source": source,
                                   "ids": ids}, session=session)
            work, status = keep, ("merged" if merged else "matched")
        else:
            work = _title_match(catalog, tkey, year, sname) if title_match else None
            status = "matched"
            if work is None:
                now = now_iso()
                wid = new_work_id(catalog, ids, tkey, year)
                catalog.insert_work({"work_id": wid, "title": None, "title_norm": tkey or None, "year": None,
                                     "authors": [], "oa": [], "first_seen": now, "updated_at": now})
                work = catalog.get_work(wid)
                status = "new"
        _apply(catalog, work, record, source)
        for scheme, value in ids.items():
            catalog.add_ident(scheme, value, work["work_id"], source)
    return Upsert(work["work_id"], status, version, tuple(merged))


def upsert_record(catalog: Catalog, record: dict, *, session: str | None = None) -> str:
    """``upsert`` returning only the work id."""
    return upsert(catalog, record, session=session).work_id
