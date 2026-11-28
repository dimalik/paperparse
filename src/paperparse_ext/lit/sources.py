"""OpenAlex, Semantic Scholar and Unpaywall over ``transport.Client`` (PKG-20261128-187; ported from the
PKG-156 branch: ``search``, ``lookup``, ``citing`` and the record normalisers). Every method returns
normalised records (``source``, ``ids``, ``title``, ``year``, ``venue``, ``authors``, ``abstract``,
``type``, ``cited_by_count``, ``oa``), which ``lit.guard`` resolves into works.

Container keys the parsers rely on: OpenAlex lists ``results``; S2 search and citations ``data`` (with
``citingPaper``); S2 ``/paper/batch`` a list aligned with the ids sent (``null`` = not found). A body without its container key raises ``ProviderError(provider,
"unexpected_response")`` naming the top-level keys. ``Unpaywall.locations(doi)`` reads only
``best_oa_location.url_for_pdf`` and ``oa_locations[].url_for_pdf``; any other shape yields ``[]``.

Live status (PKG-187 smoke, 2026-11-28): OpenAlex search / lookup / citing, Unpaywall and the arXiv PDF
were verified; Semantic Scholar answered 429 to the keyless search, so ``S2.search`` and ``S2.citing``
(and with them the S2 half of ``session newer``) stay **unverified** until a live smoke passes.

Batching (PKG-20261128-190; unverified live until the paced check after the merge):

- ``S2.batch(ids, fields)``: ``POST /paper/batch?fields=…`` with ``{"ids": […]}``, at most ``S2_BATCH_MAX``
  (500) ids per call, fewer when the fields are heavy (``S2_BATCH_HEAVY``: abstract / tldr 200,
  ``citations.*`` / ``references.*`` 10, embedding 100) so a response stays well under S2's 10 MB; ``null``
  entries are not found. A 400 on a chunk of several ids is retried id by id (C-171: a whole-request 4xx is
  a per-item retry); an id that alone answers 400 is not found. ``S2.lookup_many(pairs)`` resolves
  ``(scheme, value)`` pairs through it (one id: ``lookup``).
- ``S2.citing(…, year_from=Y)`` sends ``publicationDateOrYear=Y:``.
- ``OpenAlex.resolve(pairs)``: ``(scheme, value)`` DOI / arXiv pairs → W-ids; one value is a free single
  lookup, several one ``filter=doi:https://doi.org/a|…`` list call per ``OA_OR_MAX`` (100) values (arXiv as
  ``10.48550/arxiv.<id>``; a DOI holding ``|`` or ``,`` is looked up alone).
- ``OpenAlex.citing_many(works, per_work, year_from, paged)``: ``filter=cites:W1|…|Wn`` (≤ ``OA_OR_MAX``)
  with ``referenced_works`` selected, newest first; each work is attributed locally to the seeds it
  references, at most ``per_work`` per seed. ``per_page`` (≤ 100) is shared by all seeds: with ``paged``
  (a key: cursor paging) up to ``OA_MAX_PAGES`` pages are read while a seed still has fewer than
  ``per_work``; otherwise one page, and ``truncated`` says that more citing works existed.
"""

from __future__ import annotations

import urllib.parse

from .ids import norm_acl, norm_arxiv, norm_doi, norm_openalex, norm_pmid, norm_s2
from .transport import Client, ProviderError

__all__ = ["S2_FIELDS", "OPENALEX_SELECT", "OpenAlex", "S2", "Unpaywall", "openalex_record", "s2_record",
           "openalex_abstract", "COST_SEARCH", "COST_LIST", "CONTEXT_CHARS", "S2_BATCH_MAX", "S2_BATCH_HEAVY",
           "OA_OR_MAX", "OA_PER_PAGE", "OA_MAX_PAGES", "s2_batch_size"]

# Only the fields the normalisers read (no tldr, no counts or ids that are never used).
S2_FIELDS = "paperId,title,abstract,year,authors,externalIds,citationCount,venue,publicationTypes"
# ``title`` only: OpenAlex's ``display_name`` is the same string (the parser still falls back to it).
OPENALEX_SELECT = ("id,doi,title,publication_year,authorships,primary_location,cited_by_count,"
                   "abstract_inverted_index,open_access,type,best_oa_location")
_OA_FIELDS = OPENALEX_SELECT
_OA_FIELDS_NOSEARCH = OPENALEX_SELECT
_S2_PAPER_FIELDS = S2_FIELDS + ",openAccessPdf"
_S2_EDGE_FIELDS = "contexts," + _S2_PAPER_FIELDS

OPENALEX_WORKS = "https://api.openalex.org/works"
S2_GRAPH = "https://api.semanticscholar.org/graph/v1"
UNPAYWALL_V2 = "https://api.unpaywall.org/v2"
COST_SEARCH = 0.001
COST_LIST = 0.0001
CONTEXT_CHARS = 400
S2_BATCH_MAX = 500
S2_BATCH_HEAVY = (("citations", 10), ("references", 10), ("embedding", 100), ("abstract", 200), ("tldr", 200))
S2_CITATIONS_MAX = 1000
OA_OR_MAX = 100
OA_PER_PAGE = 100
OA_MAX_PAGES = 5
_OA_RESOLVE_SELECT = "id,doi"
_OA_CITING_SELECT = OPENALEX_SELECT + ",referenced_works"


def s2_batch_size(fields: str) -> int:
    """Ids per ``/paper/batch`` call for these fields: ``S2_BATCH_MAX``, shrunk for heavy fields."""
    names = [f.strip().split(".", 1)[0] for f in (fields or "").split(",") if f.strip()]
    return min([S2_BATCH_MAX] + [n for name, n in S2_BATCH_HEAVY if name in names])


def _int(v) -> int | None:
    try:
        return int(v) if v is not None and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


def _str(v) -> str | None:
    return v if isinstance(v, str) and v.strip() else None


def openalex_abstract(value) -> str | None:
    if not isinstance(value, dict):
        return None
    positions: list[tuple[int, str]] = []
    for token, offsets in value.items():
        for offset in offsets if isinstance(offsets, list) else []:
            if isinstance(offset, int):
                positions.append((offset, str(token)))
    return " ".join(token for _, token in sorted(positions)) or None


def _ids(raw: dict) -> dict:
    return {k: v for k, v in raw.items() if v}


def openalex_record(item: dict) -> dict | None:
    if not isinstance(item, dict):
        return None
    authors = []
    for a in item.get("authorships") or []:
        au = a.get("author") if isinstance(a, dict) else None
        if isinstance(au, dict) and isinstance(au.get("display_name"), str) and au["display_name"].strip():
            authors.append(au["display_name"])
    primary = item.get("primary_location") if isinstance(item.get("primary_location"), dict) else {}
    venue = _str(primary["source"].get("display_name")) if isinstance(primary.get("source"), dict) else None
    oa = []
    best = item.get("best_oa_location") if isinstance(item.get("best_oa_location"), dict) else {}
    if _str(best.get("pdf_url")):
        oa.append({"url": best["pdf_url"].strip(), "license": _str(best.get("license")), "source": "openalex"})
    acc = item.get("open_access") if isinstance(item.get("open_access"), dict) else {}
    if _str(acc.get("oa_url")) and all(e["url"] != acc["oa_url"].strip() for e in oa):
        oa.append({"url": acc["oa_url"].strip(), "license": None, "source": "openalex"})
    return {
        "source": "openalex",
        "ids": _ids({"openalex": norm_openalex(item.get("id")), "doi": norm_doi(item.get("doi"))}),
        "title": _str(item.get("title")) or _str(item.get("display_name")),
        "year": _int(item.get("publication_year")),
        "venue": venue,
        "authors": authors,
        "abstract": openalex_abstract(item.get("abstract_inverted_index")),
        "type": _str(item.get("type")),
        "cited_by_count": _int(item.get("cited_by_count")),
        "oa": oa,
    }


def s2_record(item: dict) -> dict | None:
    if not isinstance(item, dict) or not (item.get("paperId") or item.get("title")):
        return None
    ext = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}
    pdf = item.get("openAccessPdf") if isinstance(item.get("openAccessPdf"), dict) else {}
    oa = []
    if _str(pdf.get("url")):
        oa.append({"url": pdf["url"].strip(), "license": _str(pdf.get("license")), "source": "s2"})
    types = item.get("publicationTypes") if isinstance(item.get("publicationTypes"), list) else []
    return {
        "source": "s2",
        "ids": _ids({"s2": norm_s2(item.get("paperId")), "doi": norm_doi(ext.get("DOI")),
                     "arxiv": norm_arxiv(ext.get("ArXiv"))[0], "acl": norm_acl(ext.get("ACL")),
                     "pmid": norm_pmid(ext.get("PubMed"))}),
        "title": _str(item.get("title")),
        "year": _int(item.get("year")),
        "venue": _str(item.get("venue")),
        "authors": [a["name"] for a in item.get("authors") or []
                    if isinstance(a, dict) and isinstance(a.get("name"), str) and a["name"].strip()],
        "abstract": _str(item.get("abstract")),
        "type": str(types[0]).lower() if types else None,
        "cited_by_count": _int(item.get("citationCount")),
        "oa": oa,
    }


def _rows(provider: str, body, key: str) -> list:
    if not isinstance(body, dict) or not isinstance(body.get(key), list):
        top = sorted(body) if isinstance(body, dict) else type(body).__name__
        raise ProviderError(provider, "unexpected_response", f"no list {key!r}; top-level keys {top}")
    return body[key]


def _check(provider: str, r) -> None:
    if r.status != 200:
        raise ProviderError(provider, r.status)


def _year_filter(year_from, year_to) -> list[str]:
    out = []
    if year_from is not None:
        out.append(f"from_publication_date:{int(year_from)}-01-01")
    if year_to is not None:
        out.append(f"to_publication_date:{int(year_to)}-12-31")
    return out


class OpenAlex:
    name = "openalex"

    def __init__(self, client: Client):
        self.client = client

    def search(self, q: str, k: int = 20, year_from=None, year_to=None) -> list[dict]:
        params = {"search": q, "per_page": max(1, min(int(k), 50)), "select": _OA_FIELDS}
        f = _year_filter(year_from, year_to)
        if f:
            params["filter"] = ",".join(f)
        r = self.client.get(OPENALEX_WORKS, params, kind="search", cost_units=COST_SEARCH)
        _check(self.name, r)
        return [x for x in (openalex_record(i) for i in _rows(self.name, r.body, "results")) if x]

    def lookup(self, scheme: str, value: str) -> dict | None:
        if scheme == "openalex":
            path = norm_openalex(value)
        elif scheme == "doi":
            path = f"doi:{value}"
        elif scheme == "arxiv":
            path = f"doi:10.48550/arxiv.{value}"
        else:
            return None
        if not path:
            return None
        r = self.client.get(f"{OPENALEX_WORKS}/{urllib.parse.quote(path, safe=':/.')}",
                            {"select": _OA_FIELDS_NOSEARCH}, kind="lookup")
        if r.status == 404:
            return None
        _check(self.name, r)
        rec = openalex_record(r.body)
        if rec is None or not rec["ids"].get("openalex"):
            top = sorted(r.body) if isinstance(r.body, dict) else type(r.body).__name__
            raise ProviderError(self.name, "unexpected_response", f"no work id; top-level keys {top}")
        return rec

    def citing(self, work: str, limit: int = 25, year_from=None) -> list[dict]:
        """Works citing ``work`` (an OpenAlex W-id), newest first."""
        wid = norm_openalex(work)
        if not wid:
            raise ValueError(f"not an OpenAlex work id: {work!r}")
        f = [f"cites:{wid}", *_year_filter(year_from, None)]
        params = {"filter": ",".join(f), "per_page": max(1, min(int(limit), 100)), "select": _OA_FIELDS_NOSEARCH,
                  "sort": "publication_date:desc"}
        r = self.client.get(OPENALEX_WORKS, params, kind="citing", cost_units=COST_LIST)
        _check(self.name, r)
        return [x for x in (openalex_record(i) for i in _rows(self.name, r.body, "results")) if x]


    def resolve(self, pairs) -> dict:
        """``{(scheme, value): W-id}`` for DOI / arXiv pairs that OpenAlex knows (others absent). One value: a
        free single lookup; several: ``filter=doi:…|…`` list calls of at most ``OA_OR_MAX`` values."""
        want: dict[str, list] = {}
        for sc, v in pairs:
            d = norm_doi(v) if sc == "doi" else (norm_doi(f"10.48550/arxiv.{v}") if sc == "arxiv" and v else None)
            if d:
                want.setdefault(d, []).append((sc, v))
        out: dict = {}
        alone = [d for d in want if "|" in d or "," in d]
        listed = [d for d in want if d not in alone]
        if len(listed) == 1:
            alone, listed = alone + listed, []
        for d in alone:
            rec = self.lookup("doi", d)
            for p in want[d]:
                if rec and rec["ids"].get("openalex"):
                    out[p] = rec["ids"]["openalex"]
        for i in range(0, len(listed), OA_OR_MAX):
            chunk = listed[i:i + OA_OR_MAX]
            params = {"filter": "doi:" + "|".join(f"https://doi.org/{d}" for d in chunk),
                      "per_page": OA_PER_PAGE, "select": _OA_RESOLVE_SELECT}
            r = self.client.get(OPENALEX_WORKS, params, kind="lookup", cost_units=COST_LIST)
            _check(self.name, r)
            for item in _rows(self.name, r.body, "results"):
                if not isinstance(item, dict):
                    continue
                d, w = norm_doi(item.get("doi")), norm_openalex(item.get("id"))
                if d in want and w:
                    for p in want[d]:
                        out.setdefault(p, w)
        return out

    def citing_many(self, works, per_work: int = 25, year_from=None, paged: bool = False) -> tuple[dict, dict]:
        """Works citing any of ``works`` (W-ids), newest first: ``({W: [record, …]}, info)``; each record is
        attributed to the given works it references (``referenced_works``), at most ``per_work`` per work.
        ``info``: ``{calls, read, count, truncated}`` (``count``: OpenAlex's total; ``truncated``: a work has
        fewer than ``per_work`` while more citing works exist unread)."""
        ws = list(dict.fromkeys(w for w in (norm_openalex(x) for x in works) if w))
        if not ws:
            raise ValueError(f"no OpenAlex work id in {works!r}")
        per_work = max(1, int(per_work))
        out: dict = {w: [] for w in ws}
        info = {"calls": 0, "read": 0, "count": 0, "truncated": False}
        for i in range(0, len(ws), OA_OR_MAX):
            chunk = ws[i:i + OA_OR_MAX]
            f = ["cites:" + "|".join(chunk), *_year_filter(year_from, None)]
            params = {"filter": ",".join(f), "per_page": max(1, min(OA_PER_PAGE, per_work * len(chunk))),
                      "select": _OA_CITING_SELECT, "sort": "publication_date:desc"}
            if paged:
                params["cursor"] = "*"
            read, count, pages = 0, 0, 0
            while True:
                r = self.client.get(OPENALEX_WORKS, params, kind="citing", cost_units=COST_LIST)
                _check(self.name, r)
                pages += 1
                info["calls"] += 1
                rows = _rows(self.name, r.body, "results")
                meta = r.body.get("meta") if isinstance(r.body.get("meta"), dict) else {}
                count = _int(meta.get("count")) or count
                for item in rows:
                    read += 1
                    rec = openalex_record(item)
                    if rec is None:
                        continue
                    refs = {norm_openalex(x) for x in (item.get("referenced_works") or [])
                            if isinstance(x, str)} if isinstance(item.get("referenced_works"), list) else set()
                    for w in chunk:
                        if w in refs and len(out[w]) < per_work:
                            out[w].append(rec)
                short = any(len(out[w]) < per_work for w in chunk)
                more = count > read and bool(rows)
                nxt = meta.get("next_cursor") if paged else None
                if not (short and more and isinstance(nxt, str) and nxt and pages < OA_MAX_PAGES):
                    break
                params = {**params, "cursor": nxt}
            info["read"] += read
            info["count"] += count
            info["truncated"] = info["truncated"] or (count > read and any(len(out[w]) < per_work for w in chunk))
        return out, info


class S2:
    name = "s2"

    def __init__(self, client: Client):
        self.client = client

    @staticmethod
    def lookup_id(scheme: str, value: str) -> str | None:
        return {"s2": value, "doi": f"DOI:{value}", "arxiv": f"ARXIV:{value}", "acl": f"ACL:{value}",
                "pmid": f"PMID:{value}"}.get(scheme)

    def _get(self, path: str, params: dict, kind: str):
        return self.client.get(f"{S2_GRAPH}{path}", params, kind=kind)

    def search(self, q: str, k: int = 20, year_from=None, year_to=None) -> list[dict]:
        params = {"query": q, "limit": max(1, min(int(k), 100)), "fields": _S2_PAPER_FIELDS}
        if year_from is not None or year_to is not None:
            params["year"] = f"{'' if year_from is None else int(year_from)}-{'' if year_to is None else int(year_to)}"
        r = self._get("/paper/search", params, "search")
        _check(self.name, r)
        if isinstance(r.body, dict) and "data" not in r.body and r.body.get("total") == 0:
            return []  # S2 omits ``data`` when nothing matched
        return [x for x in (s2_record(i) for i in _rows(self.name, r.body, "data")) if x]

    def lookup(self, scheme: str, value: str) -> dict | None:
        pid = self.lookup_id(scheme, value)
        if pid is None:
            return None
        r = self._get(f"/paper/{urllib.parse.quote(pid, safe=':/.')}", {"fields": _S2_PAPER_FIELDS}, "lookup")
        if r.status == 404:
            return None
        _check(self.name, r)
        rec = s2_record(r.body)
        if rec is None:
            top = sorted(r.body) if isinstance(r.body, dict) else type(r.body).__name__
            raise ProviderError(self.name, "unexpected_response", f"no paper; top-level keys {top}")
        return rec

    def batch(self, ids, fields: str = _S2_PAPER_FIELDS) -> list:
        """``POST /paper/batch`` for ``ids`` (S2 forms: raw id, ``ARXIV:…``, ``DOI:…``): one normalised record
        or None (not found) per id, in order; chunks of ``s2_batch_size(fields)``."""
        ids = [str(i) for i in ids]
        uniq = list(dict.fromkeys(ids))
        found: dict = {}
        n = s2_batch_size(fields)
        for i in range(0, len(uniq), n):
            chunk = uniq[i:i + n]
            r = self.client.post(f"{S2_GRAPH}/paper/batch", {"fields": fields}, {"ids": chunk}, kind="lookup")
            if r.status == 400 and len(chunk) > 1:  # a whole-request 400: id by id
                for pid in chunk:
                    found[pid] = self._one(pid, fields)
                continue
            if r.status == 400:
                found[chunk[0]] = None
                continue
            _check(self.name, r)
            if not isinstance(r.body, list) or len(r.body) != len(chunk):
                top = sorted(r.body) if isinstance(r.body, dict) else type(r.body).__name__
                raise ProviderError(self.name, "unexpected_response",
                                    f"batch: no list of {len(chunk)} entries; got {top}")
            for pid, item in zip(chunk, r.body):
                found[pid] = s2_record(item) if item is not None else None
        return [found[i] for i in ids]

    def _one(self, pid: str, fields: str):
        r = self._get(f"/paper/{urllib.parse.quote(pid, safe=':/.')}", {"fields": fields}, "lookup")
        if r.status in (400, 404):
            return None
        _check(self.name, r)
        return s2_record(r.body)

    def lookup_many(self, pairs) -> list:
        """One record or None per ``(scheme, value)``: through ``batch`` when more than one id is asked."""
        pids = [self.lookup_id(sc, v) for sc, v in pairs]
        asked = [p for p in pids if p is not None]
        if len(set(asked)) <= 1:
            got = {p: self.lookup(*pair) for p, pair in zip(pids, pairs) if p is not None}
        else:
            got = dict(zip(asked, self.batch(asked)))
        return [got.get(p) if p is not None else None for p in pids]

    def citing(self, scheme: str, value: str, limit: int = 25, year_from=None) -> list[dict]:
        """Papers citing the paper named ``scheme:value`` (``ARXIV:`` / ``DOI:`` / raw S2 id form);
        each record carries ``edge.contexts`` (each cut to ``CONTEXT_CHARS``). ``year_from`` is sent as
        ``publicationDateOrYear=Y:``. 404 → ``[]``."""
        pid = self.lookup_id(scheme, value)
        if pid is None:
            return []
        params = {"limit": max(1, min(int(limit), S2_CITATIONS_MAX)), "fields": _S2_EDGE_FIELDS}
        if year_from is not None:
            params["publicationDateOrYear"] = f"{int(year_from)}:"
        r = self._get(f"/paper/{urllib.parse.quote(pid, safe=':/.')}/citations", params, "citing")
        if r.status == 404:
            return []
        _check(self.name, r)
        out = []
        for row in _rows(self.name, r.body, "data"):
            rec = s2_record(row.get("citingPaper")) if isinstance(row, dict) else None
            if rec is None:
                continue
            ctx = [c for c in (row.get("contexts") or []) if isinstance(c, str) and c.strip()]
            rec["edge"] = {"contexts": [c[:CONTEXT_CHARS] for c in ctx[:3]]}
            out.append(rec)
        return out


class Unpaywall:
    name = "unpaywall"

    def __init__(self, client: Client):
        self.client = client

    @property
    def available(self) -> bool:
        return self.client.has_key  # the e-mail

    def locations(self, doi: str) -> list[dict]:
        """``[{url, license, source: "unpaywall"}]`` from ``best_oa_location.url_for_pdf``, then each
        ``oa_locations[].url_for_pdf``; ``[]`` for any other shape, a 404, or no e-mail (no request)."""
        d = norm_doi(doi)
        if not d or not self.available:
            return []
        r = self.client.get(f"{UNPAYWALL_V2}/{urllib.parse.quote(d, safe='/.:')}", {}, kind="lookup")
        if r.status == 404:
            return []
        _check(self.name, r)
        body = r.body if isinstance(r.body, dict) else {}
        out: list[dict] = []
        locs = [body.get("best_oa_location")]
        if isinstance(body.get("oa_locations"), list):
            locs += body["oa_locations"]
        for loc in locs:
            if not isinstance(loc, dict):
                continue
            url = _str(loc.get("url_for_pdf"))
            if url and all(e["url"] != url.strip() for e in out):
                out.append({"url": url.strip(), "license": _str(loc.get("license")), "source": "unpaywall"})
        return out
