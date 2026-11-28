"""Open-access PDF resolution and download for one work (PKG-20261128-187, R10 / R12).

``get(work, clients, unpaywall=None, max_pages=MAX_PAGES, held=None) -> Accepted | NoOpenPdf``; sources in
order, the first accepted wins:

1. a held PDF (``held``: a path the caller already accepted; no request);
2. ``https://arxiv.org/pdf/<arxiv id>`` (client ``arxiv``);
3. ``https://aclanthology.org/<acl id>.pdf`` (client ``acl``);
4. the work's ``oa`` URLs — only those the providers returned (client ``download``);
5. Unpaywall ``url_for_pdf`` locations, when the work has a DOI and the e-mail is configured.

Nothing else: no publisher guessing, no login, no cookie; shadow-library hosts and non-public addresses
are refused by the transport before any connection. A download is accepted when the status is 200, the
body starts with ``%PDF``, it is at most ``MAX_BYTES`` and has at most ``max_pages`` pages (PyMuPDF,
imported lazily). Nothing accepted → ``NoOpenPdf(tried=[{url_host, reason}], landing)`` — a valid outcome.
"""

from __future__ import annotations

import hashlib
import re
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from .transport import DownloadRefused, ProviderError, status_text

__all__ = ["MAX_BYTES", "MAX_PAGES", "MAX_PAGES_FORCE", "Accepted", "NoOpenPdf", "get", "sources", "page_count",
           "REJECT_REASONS"]

MAX_BYTES = 50 * 1024 * 1024
MAX_PAGES = 60
MAX_PAGES_FORCE = 150
REJECT_REASONS = ("not_pdf", "too_large", "too_many_pages", "unreadable_pdf")
_OLD_ACL = re.compile(r"[a-z]\d{2}-\d{4}")


@dataclass
class Accepted:
    via: str                 # held | arxiv | acl | oa | unpaywall
    url: str | None
    license: str | None
    n_pages: int | None
    data: bytes | None = None  # None for a held PDF
    sha256: str | None = None
    path: Path | None = None   # the held PDF

    @property
    def host(self) -> str | None:
        return (urllib.parse.urlsplit(self.url).hostname or None) if self.url else None


@dataclass
class NoOpenPdf:
    tried: list = field(default_factory=list)
    landing: str | None = None


def page_count(data: bytes) -> int | None:
    try:
        import pymupdf
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return int(doc.page_count)
    except Exception:  # noqa: BLE001 - any parser failure is an unreadable PDF
        return None


def _first(ids: dict, scheme: str):
    v = ids.get(scheme)
    if isinstance(v, list):
        return v[0] if v else None
    return v


def sources(work: dict) -> list[tuple[str, str, str | None]]:
    """``[(via, url, license)]`` of the direct sources (arXiv, ACL, ``oa``), deduplicated by URL."""
    ids = work.get("ids") or {}
    out: list[tuple[str, str, str | None]] = []
    arx = _first(ids, "arxiv")
    if arx:
        out.append(("arxiv", f"https://arxiv.org/pdf/{arx}", None))
    acl = _first(ids, "acl")
    if acl:
        out.append(("acl", f"https://aclanthology.org/{acl.upper() if _OLD_ACL.fullmatch(acl) else acl}.pdf", None))
    for e in work.get("oa") or []:
        if isinstance(e, dict) and isinstance(e.get("url"), str) and e["url"].strip():
            lic = e.get("license") if isinstance(e.get("license"), str) else None
            out.append(("oa", e["url"].strip(), lic))
    seen, res = set(), []
    for via, url, lic in out:
        if url not in seen:
            seen.add(url)
            res.append((via, url, lic))
    return res


def _host(url: str) -> str | None:
    try:
        return urllib.parse.urlsplit(url).hostname
    except ValueError:
        return None


def _try(client, via: str, url: str, lic, max_pages: int, tried: list) -> Accepted | None:
    try:
        d = client.stream(url, MAX_BYTES)
    except DownloadRefused as e:
        tried.append({"url_host": _host(url), "reason": f"refused: {e.reason}"})
        return None
    except ProviderError as e:
        tried.append({"url_host": _host(url), "reason": status_text(e)})
        return None
    if d.status != 200:
        tried.append({"url_host": _host(url), "reason": f"http_{d.status}"})
        return None
    if d.truncated or len(d.body) > MAX_BYTES:
        tried.append({"url_host": _host(url), "reason": "too_large"})
        return None
    if not d.body.startswith(b"%PDF"):
        tried.append({"url_host": _host(url), "reason": "not_pdf"})
        return None
    n = page_count(d.body)
    if n is None:
        tried.append({"url_host": _host(url), "reason": "unreadable_pdf"})
        return None
    if n > max_pages:
        tried.append({"url_host": _host(url), "reason": "too_many_pages", "n_pages": n})
        return None
    return Accepted(via, d.url or url, lic, n, d.body, hashlib.sha256(d.body).hexdigest())


def get(work: dict, clients: dict, unpaywall=None, max_pages: int = MAX_PAGES, held: Path | None = None,
        held_pages: int | None = None) -> Accepted | NoOpenPdf:
    """``clients``: ``{"arxiv": Client, "acl": Client, "download": Client}``; ``unpaywall``: a
    ``sources.Unpaywall`` (its ``available`` is False without the e-mail: no request)."""
    if held is not None and Path(held).is_file():
        return Accepted("held", None, None, held_pages, path=Path(held))
    tried: list = []
    for via, url, lic in sources(work):
        got = _try(clients["arxiv" if via == "arxiv" else "acl" if via == "acl" else "download"], via, url, lic,
                   max_pages, tried)
        if got:
            return got
    doi = _first(work.get("ids") or {}, "doi")
    if doi and unpaywall is not None and unpaywall.available:
        try:
            locs = unpaywall.locations(doi)
        except ProviderError as e:
            tried.append({"url_host": "api.unpaywall.org", "reason": status_text(e)})
            locs = []
        done = {u for _, u, _ in sources(work)}
        for loc in locs:
            if loc["url"] in done:
                continue
            done.add(loc["url"])
            got = _try(clients["download"], "unpaywall", loc["url"], loc.get("license"), max_pages, tried)
            if got:
                return got
    return NoOpenPdf(tried, f"https://doi.org/{doi}" if doi else None)
