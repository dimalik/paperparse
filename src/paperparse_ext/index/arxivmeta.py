"""arXiv metadata by id: the API client (pacer, cache, retry), the Atom parser, the snapshot reader
and the normalised record of ``meta/arxiv-meta.jsonl``. Standard library only; no credentials.

Record (one per kept inventory row; keys sorted by ``dumps_line``)::

    {paper_id, arxiv_id, version_requested, version_returned, title, abstract, authors: [str],
     primary_category, categories: [str], published, updated, year, doi, journal_ref, comment,
     source: "api" | "snapshot", found: bool}

Whitespace in the free-text fields (title, abstract, author names, comment, journal reference) is
collapsed to single spaces; nothing else is rewritten. Dates are ``YYYY-MM-DDTHH:MM:SSZ``;
``year`` is taken from ``published``.

The API (``GET <api_url>?id_list=<ids>&max_results=<n>``, Atom XML) is asked through an injected
*transport* ``(url, headers, timeout) -> (status, body)`` that raises ``OSError`` on a network
error, so tests never open a socket. ``Client`` spaces requests at least ``min_interval_s`` from
the end of the previous response (``clock``, injectable) and retries 429 / 5xx / network errors /
unreadable bodies after each of ``retry_waits_s``; then the request counts as failed.

The output bytes depend on this module: bump ``layout.ARXIV_META_FORMAT`` when they change.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

from ..lit.ids import norm_arxiv

__all__ = ["API_URL", "USER_AGENT", "DEFAULTS", "RECORD_KEYS", "AtomError", "parse_atom", "make_record",
           "snapshot_fields", "read_snapshot", "urllib_transport", "Client", "api_params", "cache_name",
           "read_cache", "write_cache", "read_records"]

API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "paperparse-index/1 (personal research tool)"
# Tunables (``index.json: arxiv_api``); today's values. None of them changes an output byte.
DEFAULTS = {
    "api_url": API_URL,
    "batch_size": 100,
    "min_interval_s": 3.0,
    "retry_waits_s": [30.0, 60.0, 120.0],
    "max_failed_in_a_row": 5,
    "timeout_s": 60.0,
    "single_retry": True,
}
RECORD_KEYS = ("paper_id", "arxiv_id", "version_requested", "version_returned", "title", "abstract", "authors",
               "primary_category", "categories", "published", "updated", "year", "doi", "journal_ref", "comment",
               "source", "found")
FIELD_KEYS = ("version_returned", "title", "abstract", "authors", "primary_category", "categories", "published",
              "updated", "doi", "journal_ref", "comment")
_A = "{http://www.w3.org/2005/Atom}"
_X = "{http://arxiv.org/schemas/atom}"
_SNAP_ID = re.compile(r'\{\s*"id"\s*:\s*"((?:[^"\\]|\\.)*)"')
_SAFE = re.compile(r"[^0-9A-Za-z.\-]")


class AtomError(ValueError):
    """The body is not an Atom feed."""


def _ws(v) -> str | None:
    if not isinstance(v, str):
        return None
    s = " ".join(v.split())
    return s or None


def _date(v) -> str | None:
    """API dates pass through (``2017-06-12T17:57:34Z``); RFC 2822 snapshot dates are converted."""
    s = _ws(v)
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", s):
        return s
    try:
        d = parsedate_to_datetime(s)
    except (TypeError, ValueError, IndexError):
        return s
    if d.utcoffset():
        d = d - d.utcoffset()
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(el) -> str | None:
    return None if el is None else _ws("".join(el.itertext()))


def parse_atom(body: bytes) -> dict[str, dict]:
    """``{arxiv_id: fields}`` for every entry of an Atom feed whose ``id`` is an arXiv abstract URL
    (error entries, whose id is an ``api/errors`` URL, are skipped). Raises ``AtomError`` when the
    body is not an Atom feed. The first entry of an id wins."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError as e:
        raise AtomError(f"not XML: {e}") from None
    if root.tag != f"{_A}feed":
        raise AtomError(f"not an Atom feed (root {root.tag!r})")
    out: dict[str, dict] = {}
    for e in root.findall(f"{_A}entry"):
        url = _text(e.find(f"{_A}id")) or ""
        if "/abs/" not in url:
            continue
        aid, ver = norm_arxiv(url)
        if not aid or aid in out:
            continue
        pc = e.find(f"{_X}primary_category")
        out[aid] = {
            "version_returned": ver,
            "title": _text(e.find(f"{_A}title")),
            "abstract": _text(e.find(f"{_A}summary")),
            "authors": [n for a in e.findall(f"{_A}author") if (n := _text(a.find(f"{_A}name")))],
            "primary_category": pc.get("term") if pc is not None else None,
            "categories": [t for c in e.findall(f"{_A}category") if (t := c.get("term"))],
            "published": _date(_text(e.find(f"{_A}published"))),
            "updated": _date(_text(e.find(f"{_A}updated"))),
            "doi": _text(e.find(f"{_X}doi")),
            "journal_ref": _text(e.find(f"{_X}journal_ref")),
            "comment": _text(e.find(f"{_X}comment")),
        }
    return out


def make_record(paper_id: str, arxiv_id: str, version: str | None, fields: dict | None, source: str) -> dict:
    """The normalised record; ``fields`` None → ``found: false`` with empty metadata."""
    f = fields or {}
    rec = {"paper_id": paper_id, "arxiv_id": arxiv_id, "version_requested": version, "source": source,
           "found": fields is not None}
    for k in FIELD_KEYS:
        rec[k] = f.get(k)
    rec["authors"] = list(f.get("authors") or [])
    rec["categories"] = list(f.get("categories") or [])
    pub = rec["published"]
    rec["year"] = int(pub[:4]) if isinstance(pub, str) and pub[:4].isdigit() else None
    return {k: rec[k] for k in RECORD_KEYS}


# --- snapshot -----------------------------------------------------------------------------------

def _snap_author(p) -> str | None:
    if not isinstance(p, list):
        return None
    last, first, suffix = (list(p) + ["", "", ""])[:3]
    return _ws(" ".join(x for x in (first, last, suffix) if isinstance(x, str) and x.strip()))


def snapshot_fields(row: dict) -> dict:
    """The fields of one snapshot row (``id, title, abstract, authors, authors_parsed, categories,
    doi, journal-ref, comments, versions[{version, created}], update_date``): ``version_returned``
    = the last entry of ``versions``, ``published`` = the first version's date, ``updated`` = the
    last version's date, ``primary_category`` = the first category."""
    vers = [v for v in row.get("versions") or [] if isinstance(v, dict)]
    cats = (row.get("categories") or "").split() if isinstance(row.get("categories"), str) else []
    parsed = row.get("authors_parsed")
    if isinstance(parsed, list) and parsed:
        authors = [a for a in map(_snap_author, parsed) if a]
    else:
        authors = [a for a in (_ws(x) for x in re.split(r",|\band\b", row.get("authors") or "")) if a]
    last = _ws(vers[-1].get("version")) if vers else None
    return {
        "version_returned": last.lower() if last else None,
        "title": _ws(row.get("title")),
        "abstract": _ws(row.get("abstract")),
        "authors": authors,
        "primary_category": cats[0] if cats else None,
        "categories": cats,
        "published": _date(vers[0].get("created")) if vers else None,
        "updated": _date(vers[-1].get("created")) if vers else None,
        "doi": _ws(row.get("doi")),
        "journal_ref": _ws(row.get("journal-ref")),
        "comment": _ws(row.get("comments")),
    }


def read_snapshot(path: str | Path, wanted: set[str]) -> dict[str, dict]:
    """Stream the snapshot once; ``{arxiv_id: fields}`` for the rows whose id is in ``wanted``
    (normalised ids). The first row of an id wins; unreadable lines are skipped."""
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = _SNAP_ID.match(line)
            if m and "\\" not in m.group(1):  # cheap pre-filter: most rows are not ours
                aid, _ = norm_arxiv(m.group(1))
                if aid not in wanted or aid in out:
                    continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            aid, _ = norm_arxiv(row.get("id"))
            if aid in wanted and aid not in out:
                out[aid] = snapshot_fields(row)
    return out


# --- API client ---------------------------------------------------------------------------------

def api_params(cfg: dict) -> dict:
    """``DEFAULTS`` overlaid with ``index.json: arxiv_api`` (unknown keys ignored)."""
    given = cfg.get("arxiv_api") if isinstance(cfg.get("arxiv_api"), dict) else {}
    p = {k: given.get(k, v) for k, v in DEFAULTS.items()}
    p["retry_waits_s"] = [float(x) for x in p["retry_waits_s"]]
    p["batch_size"] = int(p["batch_size"])
    p["max_failed_in_a_row"] = int(p["max_failed_in_a_row"])
    p["min_interval_s"] = float(p["min_interval_s"])
    p["timeout_s"] = float(p["timeout_s"])
    p["single_retry"] = bool(p["single_retry"])
    return p


def urllib_transport(url: str, headers: dict, timeout: float) -> tuple[int, bytes]:
    """One GET (one connection, closed after the response). HTTP errors return their status."""
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URL
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        try:
            body = e.read()
        except OSError:
            body = b""
        return e.code, body


class Client:
    def __init__(self, transport=urllib_transport, *, clock=time.monotonic, sleep=time.sleep,
                 api_url: str = API_URL, min_interval_s: float = 3.0, retry_waits_s=(30.0, 60.0, 120.0),
                 timeout_s: float = 60.0, log=None):
        self.transport, self.clock, self.sleep = transport, clock, sleep
        self.api_url, self.min_interval_s = api_url, float(min_interval_s)
        self.retry_waits_s, self.timeout_s = [float(w) for w in retry_waits_s], float(timeout_s)
        self.log = log or (lambda _m: None)
        self.requests = 0
        self._last_end: float | None = None

    def url(self, ids: list[str], max_results: int) -> str:
        q = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": max_results}, safe=",/")
        return f"{self.api_url}?{q}"

    def _pace(self) -> None:
        if self._last_end is None:
            return
        wait = self.min_interval_s - (self.clock() - self._last_end)
        if wait > 0:
            self.sleep(wait)

    def fetch(self, ids: list[str], max_results: int) -> tuple[bytes | None, str | None]:
        """``(body, None)`` for an Atom feed, else ``(None, last error)`` after the retries."""
        url = self.url(ids, max_results)
        headers = {"User-Agent": USER_AGENT, "Accept": "application/atom+xml"}
        err = None
        for wait in [*self.retry_waits_s, None]:
            self._pace()
            retry = True
            try:
                status, body = self.transport(url, headers, self.timeout_s)
            except OSError as e:
                status, body, err = None, b"", f"{type(e).__name__}: {e}"
            finally:
                self._last_end = self.clock()
                self.requests += 1
            if status is not None:
                if status == 200:
                    try:
                        parse_atom(body)
                        return body, None
                    except AtomError as e:
                        err = f"HTTP 200 but {e}"
                else:
                    err = f"HTTP {status}"
                    retry = status == 429 or status >= 500
            if not retry or wait is None:
                break
            self.log(f"{err}; waiting {wait:g} s")
            self.sleep(wait)
        return None, err


# --- cache --------------------------------------------------------------------------------------

def cache_name(kind: str, key) -> str:
    """``batch-NNNNN`` or ``single-<id with unsafe characters as _>``."""
    return f"batch-{int(key):05d}" if kind == "batch" else f"single-{_SAFE.sub('_', str(key))}"


def read_cache(cache: Path, name: str, ids: list[str]) -> bytes | None:
    """The cached response when ``<name>.xml`` exists and ``<name>.ids`` lists exactly ``ids``."""
    x, i = cache / f"{name}.xml", cache / f"{name}.ids"
    try:
        if i.read_text(encoding="utf-8") != "".join(s + "\n" for s in ids):
            return None
        return x.read_bytes()
    except OSError:
        return None


def write_cache(cache: Path, name: str, ids: list[str], body: bytes) -> None:
    from .layout import write_bytes_atomic, write_text_atomic

    write_bytes_atomic(cache / f"{name}.xml", body)
    write_text_atomic(cache / f"{name}.ids", "".join(s + "\n" for s in ids))


def read_records(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]
