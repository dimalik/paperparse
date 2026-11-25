"""Identifier normalisation and work references (design §2.4, §4). Deterministic, no I/O.

Every normaliser returns ``None`` for a value it cannot read; it never raises.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["STRONG_SCHEMES", "SCHEMES", "norm_doi", "norm_arxiv", "norm_s2", "norm_openalex", "norm_acl",
           "norm_pmid", "norm_sha256", "norm_ident", "norm_ids", "derived_ids", "title_key", "surname",
           "parse_work_ref", "WORK_ID_RE"]

# Order matters: the first strong identifier present names a new work (resolve.new_work_id).
STRONG_SCHEMES = ("doi", "arxiv", "s2", "openalex", "acl", "sha256")
SCHEMES = STRONG_SCHEMES + ("pmid",)

WORK_ID_RE = re.compile(r"w[0-9a-f]{12,20}")
_ARXIV_NEW = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
_ARXIV_OLD = re.compile(r"([a-z][a-z\-]*(?:\.[a-z]{2})?/\d{7})(v\d+)?")
_DOI = re.compile(r"10\.\d{4,9}/\S+")
_DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/",
                 "doi.org/", "dx.doi.org/", "doi:")
_ARXIV_DOI = "10.48550/arxiv."
_ACL_DOI = "10.18653/v1/"
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_OPENALEX = re.compile(r"w\d+")
_ACL = re.compile(r"[a-z0-9][a-z0-9.\-]*[a-z0-9]")


def _s(v) -> str:
    return v.strip() if isinstance(v, str) else ("" if v is None else str(v).strip())


def norm_doi(v) -> str | None:
    s = _s(v)
    low = s.lower()
    for p in _DOI_PREFIXES:
        if low.startswith(p):
            s = s[len(p):].strip()
            break
    s = s.lower()
    return s if _DOI.fullmatch(s) else None


def norm_arxiv(v) -> tuple[str | None, str | None]:
    """``(id, version)``: ``arXiv:2301.01234v3`` → ``("2301.01234", "v3")``; old-style ids
    (``cs/0301001``) kept; URL and DOI forms accepted. Lower case."""
    s = _s(v).lower()
    for p in ("https://", "http://"):
        if s.startswith(p):
            s = s[len(p):]
    for p in ("www.arxiv.org/", "arxiv.org/", "export.arxiv.org/"):
        if s.startswith(p):
            s = s[len(p):]
            for q in ("abs/", "pdf/", "html/"):
                if s.startswith(q):
                    s = s[len(q):]
                    break
            break
    if s.startswith("doi.org/"):
        s = s[len("doi.org/"):]
    if s.startswith(_ARXIV_DOI):
        s = s[len(_ARXIV_DOI):]
    if s.startswith("arxiv:"):
        s = s[len("arxiv:"):].strip()
    s = s.rstrip("/")
    if s.endswith(".pdf"):
        s = s[:-4]
    for rx in (_ARXIV_NEW, _ARXIV_OLD):
        m = rx.fullmatch(s)
        if m:
            return m.group(1), m.group(2)
    return None, None


def norm_s2(v) -> str | None:
    s = _s(v).lower().rstrip("/")
    if "/" in s:
        s = s.rsplit("/", 1)[1]
    return s if _HEX40.fullmatch(s) else None


def norm_openalex(v) -> str | None:
    s = _s(v).lower().rstrip("/")
    if "/" in s:
        s = s.rsplit("/", 1)[1]
    return s.upper() if _OPENALEX.fullmatch(s) else None


def norm_acl(v) -> str | None:
    s = _s(v).lower()
    for p in ("https://", "http://"):
        if s.startswith(p):
            s = s[len(p):]
    for p in ("www.aclanthology.org/", "aclanthology.org/", "aclweb.org/anthology/", "www.aclweb.org/anthology/"):
        if s.startswith(p):
            s = s[len(p):]
            break
    if s.startswith(_ACL_DOI):
        s = s[len(_ACL_DOI):]
    s = s.rstrip("/")
    if s.endswith(".pdf"):
        s = s[:-4]
    return s if _ACL.fullmatch(s) else None


def norm_pmid(v) -> str | None:
    s = _s(v).lower()
    if s.startswith("pmid:"):
        s = s[5:].strip()
    return s if s.isdigit() and s.isascii() else None


def norm_sha256(v) -> str | None:
    s = _s(v).lower()
    return s if _HEX64.fullmatch(s) else None


def norm_ident(scheme: str, value) -> str | None:
    if scheme == "arxiv":
        return norm_arxiv(value)[0]
    f = {"doi": norm_doi, "s2": norm_s2, "openalex": norm_openalex, "acl": norm_acl,
         "pmid": norm_pmid, "sha256": norm_sha256}.get(scheme)
    return f(value) if f else None


def derived_ids(ids: dict) -> dict:
    """A copy of ``ids`` plus the identifiers a DOI implies: ``10.48550/arxiv.<id>`` → ``arxiv``,
    ``10.18653/v1/<id>`` → ``acl``. Existing values are kept."""
    out = dict(ids)
    doi = norm_doi(ids.get("doi"))
    if doi:
        if doi.startswith(_ARXIV_DOI) and not out.get("arxiv"):
            a, _ = norm_arxiv(doi)
            if a:
                out["arxiv"] = a
        if doi.startswith(_ACL_DOI) and not out.get("acl"):
            a = norm_acl(doi)
            if a:
                out["acl"] = a
    return out


def norm_ids(ids: dict | None) -> tuple[dict, str | None]:
    """Normalise every known scheme (unreadable values dropped), add derived ids.
    Returns ``(ids, arxiv_version)``; the version comes from the arXiv id if it carried one."""
    out: dict = {}
    version = None
    for scheme in SCHEMES:
        raw = (ids or {}).get(scheme)
        if raw in (None, ""):
            continue
        if scheme == "arxiv":
            v, version = norm_arxiv(raw)
        else:
            v = norm_ident(scheme, raw)
        if v:
            out[scheme] = v
    return derived_ids(out), version


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def title_key(title) -> str:
    """Lower case, diacritics folded, non-alphanumerics to spaces, collapsed."""
    s = _fold(_s(title)).lower()
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def surname(authors) -> str | None:
    """Last token of the first author, lower case, ASCII-folded."""
    if not authors:
        return None
    first = authors[0]
    if isinstance(first, dict):
        first = first.get("name") or first.get("display_name") or ""
    toks = title_key(first).split()
    if not toks:
        return None
    return toks[-1].encode("ascii", "ignore").decode() or toks[-1]


def parse_work_ref(text) -> tuple[str, str]:
    """``(scheme, value)`` for a ``WORK`` argument. Schemes: ``work``, ``doi``, ``arxiv``, ``s2``,
    ``openalex``, ``acl``, ``pmid``, ``paper`` (corpus ``paper_id`` prefix, 6–16 hex).
    Raises ``ValueError`` when the text is none of these."""
    raw = _s(text)
    s = raw.lower()
    if WORK_ID_RE.fullmatch(s):
        return "work", s
    scheme, sep, rest = s.partition(":")
    if sep and scheme in SCHEMES and not rest.startswith("//"):
        v = norm_ident(scheme, raw[len(scheme) + 1:])
        if v:
            return scheme, v
        raise ValueError(f"not a valid {scheme} identifier: {raw}")
    host = s.split("://", 1)[1] if "://" in s else s
    host = host[4:] if host.startswith("www.") else host
    if host.startswith(("arxiv.org/", "export.arxiv.org/")):
        v, _ = norm_arxiv(raw)
        if v:
            return "arxiv", v
    elif host.startswith(("doi.org/", "dx.doi.org/")):
        d = norm_doi(raw)
        if d:
            return "doi", d
    elif host.startswith(("aclanthology.org/", "aclweb.org/anthology/")):
        v = norm_acl(raw)
        if v:
            return "acl", v
    elif host.startswith("openalex.org/"):
        v = norm_openalex(raw)
        if v:
            return "openalex", v
    elif re.fullmatch(r"[0-9a-f]{6,16}", s):
        return "paper", s
    elif _DOI.fullmatch(s):
        return "doi", s
    elif _ARXIV_NEW.fullmatch(s):
        return "arxiv", _ARXIV_NEW.fullmatch(s).group(1)
    raise ValueError(f"not a work reference: {raw}")
