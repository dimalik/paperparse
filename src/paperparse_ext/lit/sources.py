"""OpenAlex and Semantic Scholar over ``http.Client`` (design §2.5). Every method returns normalised
records (the PKG-155 shape: ``source``, ``ids``, ``title``, ``year``, ``venue``, ``authors``,
``abstract``, ``type``, ``cited_by_count``, ``oa``), which ``resolve.upsert`` folds into works.

Field handling ported from alexandria ``paper_retrieval/backend.py`` (``S2_FIELDS``,
``OPENALEX_SELECT``, ``_normalize_openalex``, ``_normalize_s2``, ``_openalex_abstract``,
``_openalex_id``, ``_s2_lookup_id``, ``_clean_doi``); transport, dedupe and ``mailto`` are not.

Container keys the parsers rely on: OpenAlex lists ``results``; S2 search, citations and
references ``data`` (with ``citingPaper`` / ``citedPaper``); S2 recommendations
``recommendedPapers``; S2 title match ``data[0]``. A body without its container key raises
``ProviderError(provider, "unexpected_response")``.
"""

from __future__ import annotations

import urllib.parse

from .transport import Client, ProviderError, ProviderUnavailable
from .ids import norm_acl, norm_arxiv, norm_doi, norm_openalex, norm_pmid, norm_s2

__all__ = ["S2_FIELDS", "OPENALEX_SELECT", "OpenAlex", "S2", "openalex_record", "s2_record",
           "openalex_abstract", "MAX_SEMANTIC_QUERY"]

S2_FIELDS = (
    "paperId,corpusId,title,abstract,year,authors,externalIds,url,"
    "citationCount,referenceCount,influentialCitationCount,venue,"
    "publicationTypes,fieldsOfStudy,tldr"
)
OPENALEX_SELECT = (
    "id,doi,title,display_name,publication_year,authorships,primary_location,"
    "cited_by_count,referenced_works,related_works,abstract_inverted_index,"
    "open_access,type,topics,relevance_score"
)
_OA_FIELDS = OPENALEX_SELECT + ",best_oa_location"
_OA_FIELDS_NOSEARCH = _OA_FIELDS.replace(",relevance_score", "")  # lookups and filter lists have no relevance
_S2_PAPER_FIELDS = S2_FIELDS + ",openAccessPdf"
_S2_EDGE_FIELDS = "contexts,intents,isInfluential," + _S2_PAPER_FIELDS

OPENALEX_WORKS = "https://api.openalex.org/works"
S2_GRAPH = "https://api.semanticscholar.org/graph/v1"
S2_RECOMMEND = "https://api.semanticscholar.org/recommendations/v1/papers"
MAX_SEMANTIC_QUERY = 2000
COST_SEARCH = 0.001
COST_LIST = 0.0001


def _int(v) -> int | None:
    try:
        return int(v) if v is not None and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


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
        if isinstance(au, dict) and au.get("display_name"):
            authors.append(str(au["display_name"]))
    primary = item.get("primary_location") if isinstance(item.get("primary_location"), dict) else {}
    venue = primary["source"].get("display_name") if isinstance(primary.get("source"), dict) else None
    oa = []
    best = item.get("best_oa_location") if isinstance(item.get("best_oa_location"), dict) else {}
    if (best.get("pdf_url") or "").strip():
        oa.append({"url": best["pdf_url"].strip(), "license": best.get("license"), "source": "openalex"})
    acc = item.get("open_access") if isinstance(item.get("open_access"), dict) else {}
    if (acc.get("oa_url") or "").strip() and all(e["url"] != acc["oa_url"].strip() for e in oa):
        oa.append({"url": acc["oa_url"].strip(), "license": None, "source": "openalex"})
    return {
        "source": "openalex",
        "ids": _ids({"openalex": norm_openalex(item.get("id")), "doi": norm_doi(item.get("doi"))}),
        "title": item.get("title") or item.get("display_name"),
        "year": _int(item.get("publication_year")),
        "venue": venue,
        "authors": authors,
        "abstract": openalex_abstract(item.get("abstract_inverted_index")),
        "type": item.get("type"),
        "cited_by_count": _int(item.get("cited_by_count")),
        "oa": oa,
        "referenced_works": [w for w in (norm_openalex(x) for x in item.get("referenced_works") or []) if w],
        "related_works": [w for w in (norm_openalex(x) for x in item.get("related_works") or []) if w],
    }


def s2_record(item: dict) -> dict | None:
    if not isinstance(item, dict) or not (item.get("paperId") or item.get("title")):
        return None
    ext = item.get("externalIds") if isinstance(item.get("externalIds"), dict) else {}
    pdf = item.get("openAccessPdf") if isinstance(item.get("openAccessPdf"), dict) else {}
    oa = []
    if (pdf.get("url") or "").strip():
        oa.append({"url": pdf["url"].strip(), "license": pdf.get("license"), "source": "s2"})
    types = item.get("publicationTypes") if isinstance(item.get("publicationTypes"), list) else []
    return {
        "source": "s2",
        "ids": _ids({"s2": norm_s2(item.get("paperId")), "doi": norm_doi(ext.get("DOI")),
                     "arxiv": norm_arxiv(ext.get("ArXiv"))[0], "acl": norm_acl(ext.get("ACL")),
                     "pmid": norm_pmid(ext.get("PubMed"))}),
        "title": item.get("title"),
        "year": _int(item.get("year")),
        "venue": item.get("venue") or None,
        "authors": [str(a["name"]) for a in item.get("authors") or [] if isinstance(a, dict) and a.get("name")],
        "abstract": item.get("abstract"),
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
    available = True
    reason = None

    def __init__(self, client: Client):
        self.client = client

    def search(self, q: str, k: int = 20, year_from=None, year_to=None, semantic: bool = False) -> list[dict]:
        params = {"per_page": min(int(k), 50), "select": _OA_FIELDS}
        if semantic:
            params["search.semantic"] = q[:MAX_SEMANTIC_QUERY]
        else:
            params["search"] = q
        f = _year_filter(year_from, year_to)
        if f:
            params["filter"] = ",".join(f)
        r = self.client.get(OPENALEX_WORKS, params, kind="semantic" if semantic else "search",
                            cost_units=COST_SEARCH)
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

    def citing(self, work: str, limit: int = 40, sort: str = "cited", year_from=None) -> list[dict]:
        f = [f"cites:{norm_openalex(work)}", *_year_filter(year_from, None)]
        params = {"filter": ",".join(f), "per_page": min(int(limit), 100), "select": _OA_FIELDS_NOSEARCH,
                  "sort": "publication_date:desc" if sort == "year" else "cited_by_count:desc"}
        r = self.client.get(OPENALEX_WORKS, params, kind="citing", cost_units=COST_LIST)
        _check(self.name, r)
        return [x for x in (openalex_record(i) for i in _rows(self.name, r.body, "results")) if x]

    def _follow(self, work: str, field: str, limit: int) -> list[dict]:
        rec = self.lookup("openalex", work)
        if rec is None:
            return []
        out = []
        for wid in rec[field][:max(0, int(limit))]:
            x = self.lookup("openalex", wid)
            if x is not None:
                out.append(x)
        return out

    def references(self, work: str, limit: int = 40) -> list[dict]:
        return self._follow(work, "referenced_works", limit)

    def recommend(self, pos: list[str], neg: list[str] | None = None, limit: int = 20) -> list[dict]:
        return self._follow(pos[0], "related_works", limit) if pos else []

    def title_match(self, title: str):
        raise ProviderUnavailable(self.name, "not_supported")


class S2:
    name = "s2"

    def __init__(self, client: Client):
        self.client = client
        self.available = client.has_key
        self.reason = None if self.available else "no_key"

    def _need(self) -> None:
        if not self.available:
            raise ProviderUnavailable(self.name, "no_key")

    @staticmethod
    def lookup_id(scheme: str, value: str) -> str | None:
        return {"s2": value, "doi": f"DOI:{value}", "arxiv": f"ARXIV:{value}", "acl": f"ACL:{value}",
                "pmid": f"PMID:{value}"}.get(scheme)

    def _get(self, path: str, params: dict, kind: str):
        return self.client.get(f"{S2_GRAPH}{path}", params, kind=kind)

    def search(self, q: str, k: int = 20, year_from=None, year_to=None, semantic: bool = False) -> list[dict]:
        self._need()
        params = {"query": q, "limit": min(int(k), 100), "fields": _S2_PAPER_FIELDS}
        if year_from is not None or year_to is not None:
            params["year"] = f"{'' if year_from is None else int(year_from)}-{'' if year_to is None else int(year_to)}"
        r = self._get("/paper/search", params, "search")
        _check(self.name, r)
        if isinstance(r.body, dict) and "data" not in r.body and r.body.get("total") == 0:
            return []  # S2 omits ``data`` when nothing matched
        return [x for x in (s2_record(i) for i in _rows(self.name, r.body, "data")) if x]

    def lookup(self, scheme: str, value: str) -> dict | None:
        self._need()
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

    def _edges(self, work: str, path: str, key: str, limit: int, kind: str) -> list[dict]:
        self._need()
        r = self._get(f"/paper/{work}/{path}", {"limit": min(int(limit), 100), "fields": _S2_EDGE_FIELDS}, kind)
        _check(self.name, r)
        out = []
        for row in _rows(self.name, r.body, "data"):
            rec = s2_record(row.get(key)) if isinstance(row, dict) else None
            if rec is None:
                continue
            ctx = [c for c in (row.get("contexts") or []) if isinstance(c, str) and c.strip()]
            rec["edge"] = {"is_influential": bool(row.get("isInfluential")),
                           "intents": [i for i in (row.get("intents") or []) if isinstance(i, str)],
                           "contexts": [c[:400] for c in ctx[:3]]}
            out.append(rec)
        return out

    def citing(self, work: str, limit: int = 40, sort: str = "cited", year_from=None) -> list[dict]:
        return self._edges(work, "citations", "citingPaper", limit, "citing")

    def references(self, work: str, limit: int = 40) -> list[dict]:
        return self._edges(work, "references", "citedPaper", limit, "refs")

    def recommend(self, pos: list[str], neg: list[str] | None = None, limit: int = 20) -> list[dict]:
        self._need()
        r = self.client.post(S2_RECOMMEND, {"limit": min(int(limit), 500), "fields": _S2_PAPER_FIELDS},
                             kind="search", body={"positivePaperIds": list(pos), "negativePaperIds": list(neg or [])})
        _check(self.name, r)
        return [x for x in (s2_record(i) for i in _rows(self.name, r.body, "recommendedPapers")) if x]

    def title_match(self, title: str) -> dict | None:
        self._need()
        r = self._get("/paper/search/match", {"query": title, "fields": _S2_PAPER_FIELDS}, "lookup")
        if r.status == 404:
            return None
        _check(self.name, r)
        rows = _rows(self.name, r.body, "data")
        return s2_record(rows[0]) if rows else None
