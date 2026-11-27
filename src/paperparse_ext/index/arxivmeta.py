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
*transport* ``(url, headers, timeout) -> (status, body, response headers)`` that raises ``OSError``
on a network error (also a truncated body), so tests never open a socket. ``Client`` spaces
requests at least ``min_interval_s`` from the end of the previous response (``clock``, injectable)
and retries 429 / 5xx / network errors / unreadable bodies / a multi-id feed that answers none of
its ids after each of ``retry_waits_s`` (or ``Retry-After`` when longer, at most
``RETRY_AFTER_MAX_S``); then the request counts as ``failed`` — also every 4xx other than 400.
HTTP 400 is ``rejected`` at once (arXiv answers a batch holding one malformed id with 400), and so
is a multi-id batch still answering none of its ids after all retries: the caller asks its ids
singly.

``Cache`` is indexed by id, not by position: each response is ``resp-<sha256(ids)[:16]>.xml`` with
``.ids`` (the ids it was asked for); a cache directory can be copied between index directories.

The output bytes depend on this module: bump ``layout.ARXIV_META_FORMAT`` when they change.
"""

from __future__ import annotations

import hashlib
import http.client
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
           "snapshot_fields", "read_snapshot", "urllib_transport", "Client", "Fetch", "api_params", "cache_name",
           "Cache", "retry_after", "read_records", "RETRY_AFTER_MAX_S", "NEGATIVE_BODY"]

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
    body is not an Atom feed. The first entry of an id wins.

    Keyed by the id *without* version: this relies on a request never asking for two versions of one
    id (the inventory keeps one row per arXiv id; ``stage_meta`` asserts it per request)."""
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

RETRY_AFTER_MAX_S = 600.0
# Cached for a single id that the API refused (4xx): an empty feed, i.e. "asked, not answered".
NEGATIVE_BODY = (b'<?xml version="1.0" encoding="UTF-8"?>\n<!-- paperparse-index: the arXiv API refused this '
                 b'id (HTTP 4xx); no entry -->\n<feed xmlns="http://www.w3.org/2005/Atom"></feed>\n')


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


def urllib_transport(url: str, headers: dict, timeout: float) -> tuple[int, bytes, dict]:
    """One GET (one connection, closed after the response). HTTP errors return their status; a
    network error or a truncated body (``http.client.HTTPException``) raises ``OSError``."""
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https URL
            return r.status, r.read(), dict(r.headers.items())
    except urllib.error.HTTPError as e:
        try:
            body = e.read()
        except (OSError, http.client.HTTPException):
            body = b""
        return e.code, body, dict(e.headers.items()) if e.headers else {}
    except http.client.HTTPException as e:
        raise OSError(f"{type(e).__name__}: {e}") from e


def retry_after(headers: dict | None, wall: float) -> float | None:
    """Seconds asked by a ``Retry-After`` header (delta seconds or an HTTP-date), else None."""
    v = next((val for k, val in (headers or {}).items() if str(k).lower() == "retry-after"), None)
    if not isinstance(v, str) or not v.strip():
        return None
    v = v.strip()
    if v.isdigit():
        return float(v)
    try:
        d = parsedate_to_datetime(v)
    except (TypeError, ValueError, IndexError):
        return None
    if d is None or d.tzinfo is None:
        return None
    return max(0.0, d.timestamp() - wall)


class Fetch(tuple):
    """``(body, error, kind)``; kind ``ok`` | ``rejected`` (HTTP 400, not retried; or a multi-id
    batch answering none of its ids after the retries) | ``failed`` (never cached)."""

    def __new__(cls, body, error, kind):
        return super().__new__(cls, (body, error, kind))

    body = property(lambda self: self[0])
    error = property(lambda self: self[1])
    kind = property(lambda self: self[2])


class Client:
    def __init__(self, transport=urllib_transport, *, clock=time.monotonic, sleep=time.sleep, wall=time.time,
                 api_url: str = API_URL, min_interval_s: float = 3.0, retry_waits_s=(30.0, 60.0, 120.0),
                 timeout_s: float = 60.0, log=None):
        self.transport, self.clock, self.sleep, self.wall = transport, clock, sleep, wall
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

    def fetch(self, ids: list[str], max_results: int) -> Fetch:
        url = self.url(ids, max_results)
        headers = {"User-Agent": USER_AGENT, "Accept": "application/atom+xml"}
        bases = {norm_arxiv(i)[0] for i in ids}
        err = None
        empty = False
        for wait in [*self.retry_waits_s, None]:
            self._pace()
            resp_headers: dict = {}
            empty = False
            try:
                res = self.transport(url, headers, self.timeout_s)
                status, body = res[0], res[1]
                resp_headers = res[2] if len(res) > 2 and isinstance(res[2], dict) else {}
            except OSError as e:
                status, body, err = None, b"", f"{type(e).__name__}: {e}"
            finally:
                self._last_end = self.clock()
                self.requests += 1
            if status == 200:
                try:
                    entries = parse_atom(body)
                except AtomError as e:
                    err = f"HTTP 200 but {e}"
                else:
                    if len(ids) > 1 and not bases & set(entries):
                        err = f"HTTP 200 but none of the {len(ids)} ids answered"
                        empty = True
                    else:
                        return Fetch(body, None, "ok")
            elif status is not None:
                err = f"HTTP {status}"
                if status == 400:
                    return Fetch(None, err, "rejected")
                if status < 400:  # a redirect or other non-200 success: treat as a failure to retry
                    err = f"HTTP {status} (expected 200)"
            if wait is None:
                break
            ra = retry_after(resp_headers, self.wall())
            if ra is not None:
                wait = max(wait, min(ra, RETRY_AFTER_MAX_S))
            self.log(f"{err}; waiting {wait:g} s")
            self.sleep(wait)
        return Fetch(None, err, "rejected" if empty else "failed")


# --- cache --------------------------------------------------------------------------------------

def cache_name(ids: list[str]) -> str:
    """``resp-<first 16 hex of sha256 over the comma-joined ids>``."""
    return "resp-" + hashlib.sha256(",".join(ids).encode("utf-8")).hexdigest()[:16]


class Cache:
    """Raw responses under ``meta/cache``, indexed by the ids they were asked for.

    - ``answered``: ``{id: fields}`` — a response asked for ``id`` holds its entry (first response in
      name order wins);
    - ``asked``: every id some response was asked for;
    - ``negative``: ids asked alone whose single-id response does not hold them (and no response answers).
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.answered: dict[str, dict] = {}
        self.asked: set[str] = set()
        self._neg: set[str] = set()
        self.files = 0
        if self.path.is_dir():
            for f in sorted(self.path.glob("resp-*.ids")):
                try:
                    ids = [x for x in f.read_text(encoding="utf-8").splitlines() if x]
                    body = f.with_suffix(".xml").read_bytes()
                    entries = parse_atom(body)
                except (OSError, AtomError):
                    continue
                self.files += 1
                self._index(ids, entries)

    @property
    def negative(self) -> set[str]:
        return self._neg - set(self.answered)

    def _index(self, ids: list[str], entries: dict) -> None:
        for i in ids:
            self.asked.add(i)
            base = norm_arxiv(i)[0]
            if base in entries:
                self.answered.setdefault(i, entries[base])
            elif len(ids) == 1:
                self._neg.add(i)

    def add(self, ids: list[str], body: bytes) -> None:
        """Store a response (``.xml`` first, ``.ids`` last: the ``.ids`` file marks it complete)."""
        from .layout import write_bytes_atomic, write_text_atomic

        name = cache_name(ids)
        entries = parse_atom(body)
        write_bytes_atomic(self.path / f"{name}.xml", body)
        write_text_atomic(self.path / f"{name}.ids", "".join(i + "\n" for i in ids))
        if len(ids) == 1:  # a fresh single answer replaces an old negative one (--refetch-missing)
            self._neg.discard(ids[0])
        self._index(ids, entries)


def read_records(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]
