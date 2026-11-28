"""OpenAlex, Semantic Scholar and Unpaywall over ``transport.Client`` (PKG-20261128-187; ported from the
PKG-156 branch: ``search``, ``lookup``, ``citing`` and the record normalisers). Every method returns
normalised records (``source``, ``ids``, ``title``, ``year``, ``venue``, ``authors``, ``abstract``,
``type``, ``cited_by_count``, ``oa``), which ``lit.guard`` resolves into works.

Container keys the parsers rely on: OpenAlex lists ``results``; S2 search and citations ``data`` (with
``citingPaper``). A body without its container key raises ``ProviderError(provider,
"unexpected_response")`` naming the top-level keys. ``Unpaywall.locations(doi)`` reads only
``best_oa_location.url_for_pdf`` and ``oa_locations[].url_for_pdf``; any other shape yields ``[]``.

Live status (PKG-187 smoke, 2026-11-28): OpenAlex search / lookup / citing, Unpaywall and the arXiv PDF
were verified; Semantic Scholar answered 429 to the keyless search, so ``S2.search`` and ``S2.citing``
(and with them the S2 half of ``session newer``) stay **unverified** until a live smoke passes.
"""

from __future__ import annotations

import urllib.parse

from .ids import norm_acl, norm_arxiv, norm_doi, norm_openalex, norm_pmid, norm_s2
from .transport import Client, ProviderError

__all__ = ["S2_FIELDS", "OPENALEX_SELECT", "OpenAlex", "S2", "Unpaywall", "openalex_record", "s2_record",
           "openalex_abstract", "COST_SEARCH", "COST_LIST", "CONTEXT_CHARS"]

# Only the fields the normalisers read (no tldr, no counts or ids that are never used).
S2_FIELDS = "paperId,title,abstract,year,authors,externalIds,citationCount,venue,publicationTypes"
OPENALEX_SELECT = ("id,doi,title,display_name,publication_year,authorships,primary_location,cited_by_count,"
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

    def citing(self, scheme: str, value: str, limit: int = 25) -> list[dict]:
        """Papers citing the paper named ``scheme:value`` (``ARXIV:`` / ``DOI:`` / raw S2 id form);
        each record carries ``edge.contexts`` (each cut to ``CONTEXT_CHARS``). 404 → ``[]``."""
        pid = self.lookup_id(scheme, value)
        if pid is None:
            return []
        r = self._get(f"/paper/{urllib.parse.quote(pid, safe=':/.')}/citations",
                      {"limit": max(1, min(int(limit), 100)), "fields": _S2_EDGE_FIELDS}, "citing")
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
