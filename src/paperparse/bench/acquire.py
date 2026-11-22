"""Polite, verifying downloader for the benchmark paper set (DESIGN §16.1, §16.2).

For each manifest entry it fetches, into ``papers/<paper_id>/``:

* ``arxiv.pdf``         -- the version-pinned arXiv PDF,
* ``source/``           -- the unpacked arXiv e-print (safe extraction, never executed),
* ``html/index.html``   -- the LaTeXML rendering (arxiv.org/html, else ar5iv),
* ``venue.pdf``         -- the venue camera-ready PDF when ``venue_pdf_url`` is set,
* ``meta.json``         -- ids, version, URLs fetched, sha256s, per-artifact status,
  ``html_source`` / ``html_version``.

Every artifact is verified and gets a status ``ok | unavailable | mismatch | failed``.
Reuse of existing artifacts is keyed (paper, arXiv id, version, sha256) and a paper's
directory is replaced only by a complete, usable acquisition (see ``Acquirer``).
``--all`` also writes the authoritative active set ``bench/active.yaml``.
Downloaded bytes are treated as untrusted data: they are only parsed (XML, PDF
text layer, tar headers, HTML class attributes), never executed.

CLI::

    python -m paperparse.bench.acquire [--paper ID ...] [--all] [--force]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from paperparse.bench.manifest import (
    DEFAULT_MANIFEST,
    ActiveEntry,
    PAPERS_ROOT,
    PROJECT_ROOT,
    Manifest,
    PaperEntry,
    default_active_path,
    load_manifest,
    paper_dir,
    write_active,
)

USER_AGENT = "paperparse-bench/0.1"

DEFAULT_API_BASE = "https://export.arxiv.org/api/query"
DEFAULT_ARXIV_BASE = "https://arxiv.org"
DEFAULT_AR5IV_BASE = "https://ar5iv.labs.arxiv.org"
DEFAULT_STATUS_FILE = PROJECT_ROOT / "bench" / "ACQUIRE-STATUS.md"

MAX_DOWNLOAD_BYTES = 300 * 1024 * 1024
MAX_UNPACKED_BYTES = 1024 * 1024 * 1024
MAX_TAR_MEMBERS = 20_000

# "failed": the artifact was fetched but could not be processed (e.g. an OSError while
# extracting the e-print); the reason is in ``detail``.
Status = Literal["ok", "unavailable", "mismatch", "failed"]
ARTIFACTS = ("arxiv_title", "arxiv_pdf", "source", "html", "venue_pdf")
REQUIRED = ("arxiv_title", "arxiv_pdf", "html", "source")  # a paper is usable iff all ok


# --------------------------------------------------------------------------- utils


def squash(s: str) -> str:
    """NFKC + casefold + keep only alphanumerics (title comparison key)."""
    s = unicodedata.normalize("NFKC", s).casefold()
    return "".join(ch for ch in s if ch.isalnum())


def title_matches(expected: str, text: str) -> bool:
    key = squash(expected)
    return bool(key) and key in squash(text)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _is_arxiv_host(host: str) -> bool:
    host = host.lower()
    return host == "arxiv.org" or host.endswith(".arxiv.org")


# --------------------------------------------------------------------------- HTTP


@dataclass
class HttpResponse:
    status: int  # HTTP status; 0 = network failure
    url: str  # final URL (after followed redirects)
    headers: dict[str, str]
    body: bytes
    error: str | None = None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Surface 3xx responses so every hop is throttled and inspectable."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


class Fetcher:
    """Sequential HTTP GETs with per-host-group throttling and retries.

    All arxiv hosts (``*.arxiv.org``) share one throttle group with
    ``arxiv_interval`` seconds between requests; other hosts get
    ``other_interval``. 429 / 5xx / network errors are retried ``retries`` times
    with exponential backoff (honouring ``Retry-After``).
    """

    def __init__(
        self,
        *,
        arxiv_interval: float = 3.0,
        other_interval: float = 1.0,
        retries: int = 3,
        backoff: float = 5.0,
        timeout: float = 120.0,
        max_bytes: int = MAX_DOWNLOAD_BYTES,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.arxiv_interval = arxiv_interval
        self.other_interval = other_interval
        self.retries = retries
        self.backoff = backoff
        self.timeout = timeout
        self.max_bytes = max_bytes
        self._sleep = sleep
        self._clock = clock
        self._last: dict[str, float] = {}
        self._opener = urllib.request.build_opener(_NoRedirect())
        self._opener.addheaders = [("User-Agent", USER_AGENT)]
        self.log = log or (lambda _m: None)
        self.requests: list[str] = []  # every URL actually requested (incl. retries)

    def _group(self, url: str) -> tuple[str, float]:
        host = (urllib.parse.urlsplit(url).hostname or "").lower()
        if _is_arxiv_host(host):
            return "arxiv", self.arxiv_interval
        return host, self.other_interval

    def _throttle(self, url: str) -> None:
        group, interval = self._group(url)
        last = self._last.get(group)
        if last is not None:
            wait = interval - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last[group] = self._clock()

    def _once(self, url: str) -> HttpResponse:
        self._throttle(url)
        self.requests.append(url)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
        try:
            with self._opener.open(req, timeout=self.timeout) as r:
                body = r.read(self.max_bytes + 1)
                if len(body) > self.max_bytes:
                    return HttpResponse(0, url, {}, b"", error="response too large")
                return HttpResponse(r.status, url, {k.lower(): v for k, v in r.headers.items()}, body)
        except urllib.error.HTTPError as e:
            try:
                body = e.read(1 << 20)
            except Exception:  # noqa: BLE001
                body = b""
            hdrs = {k.lower(): v for k, v in (e.headers or {}).items()}
            return HttpResponse(e.code, url, hdrs, body, error=f"HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return HttpResponse(0, url, {}, b"", error=f"{type(e).__name__}: {e}")

    def _with_retries(self, url: str) -> HttpResponse:
        resp = self._once(url)
        for attempt in range(self.retries):
            if not (resp.status == 0 or resp.status == 429 or resp.status >= 500):
                break
            delay = self.backoff * (2**attempt)
            ra = resp.headers.get("retry-after", "")
            if ra.isdigit():
                delay = max(delay, min(float(ra), 120.0))
            self.log(f"    retry {attempt + 1}/{self.retries} for {url} ({resp.error}); sleeping {delay:.1f}s")
            self._sleep(delay)
            resp = self._once(url)
        return resp

    def get(
        self,
        url: str,
        *,
        max_redirects: int = 5,
        stop_on_redirect: Callable[[str], bool] | None = None,
    ) -> HttpResponse:
        """GET with manual redirect following.

        If ``stop_on_redirect(location)`` is true for a redirect target, the
        redirect is not followed and the 3xx response is returned with
        ``url`` set to the (absolute) location.
        """
        current = url
        for _ in range(max_redirects + 1):
            resp = self._with_retries(current)
            if resp.status in (301, 302, 303, 307, 308) and "location" in resp.headers:
                nxt = urllib.parse.urljoin(current, resp.headers["location"])
                if urllib.parse.urlsplit(nxt).scheme not in ("http", "https"):
                    return HttpResponse(0, nxt, {}, b"", error="bad redirect scheme")
                if stop_on_redirect is not None and stop_on_redirect(nxt):
                    resp.url = nxt
                    return resp
                current = nxt
                continue
            resp.url = current
            return resp
        return HttpResponse(0, current, {}, b"", error="too many redirects")


# --------------------------------------------------------------------------- models


class ArtifactRecord(BaseModel):
    status: Status
    url: str | None = None
    path: str | None = None
    sha256: str | None = None
    bytes: int | None = None
    fetched_at: str | None = None
    detail: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class AcquireResult(BaseModel):
    """Written verbatim to ``papers/<paper_id>/meta.json``."""

    paper_id: str
    arxiv_id: str
    expected_title: str
    style: str
    split: str
    core: bool
    version: int | None = None
    arxiv_title: str | None = None
    # LaTeXML rendering used: "arxiv_html" (arxiv.org/html/<id>v<N>) or "ar5iv"; its
    # version is the one in the fetched URL ("unknown" for ar5iv, which has none). No
    # further check: the body-coverage rule decides whether HTML and PDF belong together.
    html_source: str | None = None
    html_version: int | str | None = None
    artifacts: dict[str, ArtifactRecord]
    created_at: str
    updated_at: str
    # set (never persisted) when a refresh was not committed; see Acquirer
    refresh_error: str | None = None

    @property
    def usable(self) -> bool:
        return all(self.artifacts[a].status == "ok" for a in REQUIRED)

    def status(self, artifact: str) -> Status:
        return self.artifacts[artifact].status


# --------------------------------------------------------------------------- verification helpers


def parse_arxiv_atom(xml_bytes: bytes) -> tuple[str, int] | None:
    """Return (title, latest version) from an arXiv API Atom response, or None."""
    from lxml import etree

    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
    try:
        root = etree.fromstring(xml_bytes, parser=parser)
    except etree.XMLSyntaxError:
        return None
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("a:entry", ns):
        eid = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        title = " ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split())
        m = re.search(r"/abs/(.+?)v(\d+)$", eid)
        if not m or not title:
            continue
        return title, int(m.group(2))
    return None


def pdf_first_page_text(data: bytes) -> str | None:
    """First-page text layer of a PDF, or None if it is not a readable PDF."""
    if b"%PDF-" not in data[:1024]:
        return None
    import pymupdf

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.page_count < 1:
                return None
            return doc[0].get_text()
    except Exception:  # noqa: BLE001 - any parse failure means "not a usable PDF"
        return None


_CLASS_ATTR = re.compile(r"""\bclass\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)


def class_counts(html: str, tokens: tuple[str, ...]) -> dict[str, int]:
    """Count elements whose class attribute contains each token."""
    counts = dict.fromkeys(tokens, 0)
    want = set(tokens)
    for m in _CLASS_ATTR.finditer(html):
        for tok in set((m.group(1) or m.group(2) or "").split()) & want:
            counts[tok] += 1
    return counts


def html_stats(data: bytes) -> dict[str, int]:
    html = data.decode("utf-8", errors="replace")
    c = class_counts(html, ("ltx_document", "ltx_section", "ltx_ERROR"))
    return {"n_document": c["ltx_document"], "n_sections": c["ltx_section"], "n_ltx_error": c["ltx_ERROR"]}


# --------------------------------------------------------------------------- safe source extraction


@dataclass
class ExtractReport:
    files: dict[str, str] = field(default_factory=dict)  # relpath -> sha256
    rejected: list[str] = field(default_factory=list)
    kind: str = ""
    error: str | None = None
    # True when the archive was not read completely without error: a truncated or
    # corrupt gzip/tar stream, a member that could not be read or written, or a size /
    # member-count limit. Partial files are deleted; the source artifact is "failed".
    failed: bool = False


def _bounded_gunzip(data: bytes, limit: int = MAX_UNPACKED_BYTES) -> bytes:
    """Decompress a complete gzip stream (all members), at most `limit` bytes.

    Raises ValueError when the output exceeds `limit`, a member does not reach its end
    (truncated stream) or non-gzip bytes other than NUL padding follow the last member.
    """
    out = bytearray()
    rest = data
    while True:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        out += d.decompress(rest, limit + 1 - len(out))
        if len(out) > limit or d.unconsumed_tail:
            raise ValueError("decompressed e-print exceeds size limit")
        if not d.eof:
            raise ValueError("truncated gzip stream (end of stream not reached)")
        rest = d.unused_data
        if not rest or not rest.strip(b"\0"):
            return bytes(out)
        if rest[:2] != b"\x1f\x8b":
            raise ValueError("trailing data after the gzip stream")


def _safe_relpath(name: str) -> str | None:
    """Normalised relative path for a tar member, or None if it must be rejected."""
    if not name or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        return None
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def _looks_like_tar(data: bytes) -> bool:
    if len(data) >= 262 and data[257:262] == b"ustar":
        return True
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
            return tf.next() is not None
    except (tarfile.TarError, EOFError):
        return False


class _Incomplete(Exception):
    """The archive could not be read completely."""


def _extract_tar(payload: bytes, dest: Path, rep: ExtractReport) -> None:
    root = dest.resolve()
    total = 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as tf:
        for i, m in enumerate(tf):
            if i >= MAX_TAR_MEMBERS:
                raise _Incomplete(f"more than {MAX_TAR_MEMBERS} tar members")
            rel = _safe_relpath(m.name)
            # unsafe members (absolute / '..' paths, links, devices) are refused by
            # policy and reported; they are never written
            if rel is None or not (m.isfile() or m.isdir()):
                rep.rejected.append(m.name)
                continue
            target = (dest / rel).resolve()
            if not target.is_relative_to(root) or target == root:
                rep.rejected.append(m.name)
                continue
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            total += m.size
            if total > MAX_UNPACKED_BYTES:
                raise _Incomplete("unpacked source exceeds size limit")
            src = tf.extractfile(m)
            if src is None:
                raise _Incomplete(f"tar member {m.name!r} could not be read")
            content = src.read()
            if len(content) != m.size:
                raise _Incomplete(f"tar member {m.name!r} is truncated")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            target.chmod(0o644)
            rep.files[rel] = sha256_bytes(content)
        # tarfile ends iteration silently at a truncated header: whatever follows the
        # last complete member must be end-of-archive padding
        if payload[tf.offset:].strip(b"\0"):
            raise _Incomplete("truncated tar archive (partial header after the last member)")


def extract_eprint(data: bytes, dest: Path) -> ExtractReport:
    """Unpack an arXiv e-print payload into ``dest`` (created fresh).

    Handles gzip'd tar, plain tar and single gzip'd (or plain) TeX. Members with
    absolute paths, ``..`` components, links or special types are rejected and
    reported; regular files are written by us (never via ``tar.extract``).

    The extraction is complete only when the gzip stream reaches its end, every safe
    tar member is read in full and written, and no size or count limit is hit;
    otherwise ``failed`` is set and ``dest`` is deleted (no partial source survives).
    """
    rep = ExtractReport()
    if dest.exists():
        shutil.rmtree(dest)
    if data[:5] == b"%PDF-":
        rep.kind, rep.error = "pdf", "e-print is a PDF (no LaTeX source)"
        return rep
    payload = data
    gz = data[:2] == b"\x1f\x8b"
    if gz:
        try:
            payload = _bounded_gunzip(data)
        except (ValueError, zlib.error, EOFError) as e:
            rep.kind, rep.error, rep.failed = "gzip", f"bad gzip: {e}", True
            return rep
    try:
        dest.mkdir(parents=True)
        if _looks_like_tar(payload):
            rep.kind = "tar.gz" if gz else "tar"
            _extract_tar(payload, dest, rep)
        else:
            rep.kind = "gz-single" if gz else "single"
            head = payload[:4096].decode("latin-1")
            name = "main.tex" if ("\\" in head or head.lstrip().startswith("%")) else "source.bin"
            (dest / name).write_bytes(payload)
            rep.files[name] = sha256_bytes(payload)
    except (_Incomplete, tarfile.TarError, EOFError) as e:
        rep.error, rep.failed = f"incomplete extraction: {e}", True
    except OSError as e:  # e.g. member "a" is a file and "a/b.tex" needs a directory
        rep.error, rep.failed = f"extraction failed: {type(e).__name__}: {e}", True
    if rep.failed:
        shutil.rmtree(dest, ignore_errors=True)
        rep.files = {}
    return rep


def source_stats(src_dir: Path) -> dict[str, Any]:
    files = [p for p in src_dir.rglob("*") if p.is_file()] if src_dir.is_dir() else []
    n_tex = sum(1 for p in files if p.suffix.lower() == ".tex")
    has_bbl = any(p.suffix.lower() == ".bbl" for p in files)
    return {"n_files": len(files), "n_tex": n_tex, "has_bbl": has_bbl}


# --------------------------------------------------------------------------- acquirer


def _abs_redirect(location: str) -> bool:
    return bool(re.search(r"/abs/", urllib.parse.urlsplit(location).path))


def _url_version(url: str | None) -> int | None:
    """The arXiv version at the end of a URL path (``.../2101.00001v3``), else None."""
    if not url:
        return None
    m = re.search(r"v(\d+)/?$", urllib.parse.urlsplit(url).path)
    return int(m.group(1)) if m else None


def _file_intact(path: Path, rec: ArtifactRecord | None) -> bool:
    """`path` exists and its sha256 equals the recorded one."""
    return (rec is not None and bool(rec.sha256) and path.is_file()
            and sha256_file(path) == rec.sha256)


def _source_intact(src: Path, rec: ArtifactRecord | None) -> bool:
    """The extracted source tree holds exactly the recorded files with their sha256."""
    if rec is None or rec.status != "ok" or not src.is_dir():
        return False
    files = rec.extra.get("files")
    if not isinstance(files, dict) or not files:
        return False
    on_disk = {p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()}
    if on_disk != set(files):
        return False
    return all(sha256_file(src / rel) == sha for rel, sha in files.items())


class Acquirer:
    """Acquires one paper at a time. Base URLs are overridable for tests.

    **Reuse is keyed.** An existing artifact in ``papers/<paper_id>/`` is reused only if
    its ``meta.json`` records the same ``paper_id``, ``arxiv_id`` and arXiv version as
    the current acquisition and the artifact's sha256 equals the recorded one (for the
    source tree: every recorded file, and nothing else). The cached arXiv metadata is
    reused only if ``paper_id``, ``arxiv_id`` and ``expected_title`` are unchanged and
    the recorded version equals the manifest pin (when one is set). Everything else is
    refetched.

    **Staged commit.** All artifacts are fetched (or copied, when reused) into a fresh
    staging directory next to the target and verified there; the staging directory
    replaces ``papers/<paper_id>/`` only when the paper is usable and no artifact that
    was ``ok`` in the previous acquisition of the same version is now worse. Otherwise
    the previous directory stays untouched and the failure is reported
    (``AcquireResult.refresh_error``). A paper acquired for the first time that is not
    usable gets a directory holding only ``meta.json`` (diagnostics, no artifacts).
    """

    def __init__(
        self,
        *,
        papers_root: str | Path = PAPERS_ROOT,
        api_base: str = DEFAULT_API_BASE,
        arxiv_base: str = DEFAULT_ARXIV_BASE,
        ar5iv_base: str = DEFAULT_AR5IV_BASE,
        fetcher: Fetcher | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.papers_root = Path(papers_root)
        self.api_base = api_base
        self.arxiv_base = arxiv_base.rstrip("/")
        self.ar5iv_base = ar5iv_base.rstrip("/")
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))
        self.fetcher = fetcher or Fetcher(log=self.log)

    # -- helpers -------------------------------------------------------------

    def _dir(self, entry: PaperEntry) -> Path:
        return paper_dir(entry.paper_id, self.papers_root)

    def _load_prev(self, d: Path) -> AcquireResult | None:
        p = d / "meta.json"
        if not p.is_file():
            return None
        try:
            return AcquireResult.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - corrupt meta is simply ignored
            return None

    @staticmethod
    def _prev_art(prev: AcquireResult | None, name: str) -> ArtifactRecord | None:
        return prev.artifacts.get(name) if prev is not None else None

    @staticmethod
    def _same_paper(prev: AcquireResult | None, entry: PaperEntry) -> bool:
        return (prev is not None and prev.paper_id == entry.paper_id
                and prev.arxiv_id == entry.arxiv_id)

    # -- artifacts -----------------------------------------------------------

    def _metadata(self, entry: PaperEntry, prev: AcquireResult | None, force: bool) -> tuple[ArtifactRecord, str | None, int | None]:
        pa = self._prev_art(prev, "arxiv_title")
        if (not force and prev is not None and pa is not None and pa.status == "ok"
                and prev.version and self._same_paper(prev, entry)
                and prev.expected_title == entry.expected_title
                and (entry.arxiv_version is None or prev.version == entry.arxiv_version)):
            return pa, prev.arxiv_title, prev.version
        url = f"{self.api_base}?id_list={urllib.parse.quote(entry.arxiv_id)}"
        resp = self.fetcher.get(url)
        if resp.status != 200:
            return ArtifactRecord(status="unavailable", url=url, fetched_at=_now(), detail=resp.error or f"HTTP {resp.status}"), None, None
        parsed = parse_arxiv_atom(resp.body)
        if parsed is None:
            return ArtifactRecord(status="unavailable", url=url, fetched_at=_now(), detail="no entry in arXiv API response"), None, None
        title, latest = parsed
        version = entry.arxiv_version or latest
        if version > latest:
            return ArtifactRecord(status="unavailable", url=url, fetched_at=_now(), detail=f"pinned version v{version} does not exist (latest v{latest})"), title, None
        status: Status = "ok" if title_matches(entry.expected_title, title) else "mismatch"
        detail = None if status == "ok" else f"API title {title!r} does not contain {entry.expected_title!r}"
        return ArtifactRecord(status=status, url=url, fetched_at=_now(), detail=detail, extra={"latest_version": latest}), title, version

    def _download_pdf(self, url: str, path: Path, expected: str, prev: ArtifactRecord | None, reuse: Path | None, *, delete_on_mismatch: bool) -> ArtifactRecord:
        rel = path.name
        if reuse is not None:
            shutil.copyfile(reuse, path)
            data = path.read_bytes()
            url_used = prev.url if prev and prev.url else url
            fetched_at = prev.fetched_at if prev else None
        else:
            resp = self.fetcher.get(url)
            if resp.status != 200:
                return ArtifactRecord(status="unavailable", url=url, fetched_at=_now(), detail=resp.error or f"HTTP {resp.status}")
            data, url_used, fetched_at = resp.body, resp.url, _now()
            path.write_bytes(data)
        text = pdf_first_page_text(data)
        rec = ArtifactRecord(status="ok", url=url_used, path=rel, sha256=sha256_bytes(data), bytes=len(data), fetched_at=fetched_at)
        if text is None:
            rec.status, rec.detail = "mismatch", "not a readable PDF"
        elif not title_matches(expected, text):
            rec.status, rec.detail = "mismatch", "expected title not found in first-page text layer"
        if rec.status != "ok" and delete_on_mismatch:
            path.unlink(missing_ok=True)
            rec.path = None
            rec.detail = (rec.detail or "") + "; file deleted"
        return rec

    def _source(self, entry: PaperEntry, version: int, stage: Path, prev: ArtifactRecord | None, reuse: Path | None) -> ArtifactRecord:
        src = stage / "source"
        url = f"{self.arxiv_base}/e-print/{entry.arxiv_id}v{version}"
        if reuse is not None and prev is not None:
            shutil.copytree(reuse, src, symlinks=False)
            rec = prev.model_copy(deep=True)
        else:
            resp = self.fetcher.get(url)
            if resp.status != 200:
                return ArtifactRecord(status="unavailable", url=url, fetched_at=_now(), detail=resp.error or f"HTTP {resp.status}")
            rep = extract_eprint(resp.body, src)
            rec = ArtifactRecord(
                status="ok", url=resp.url, path="source/", sha256=sha256_bytes(resp.body), bytes=len(resp.body),
                fetched_at=_now(), detail=rep.error,
                extra={"kind": rep.kind, "files": rep.files, "rejected_members": rep.rejected},
            )
            if rep.rejected:
                self.log(f"    source: rejected {len(rep.rejected)} unsafe tar member(s)")
            if rep.failed:
                self.log(f"    source: {rep.error}")
                rec.status, rec.path = "failed", None
                rec.extra["failed"] = True
                return rec
        st = source_stats(src)
        rec.extra.update({"n_tex": st["n_tex"], "has_bbl": st["has_bbl"], "n_files": st["n_files"]})
        if st["n_tex"] >= 1:
            rec.status = "ok"
        else:
            rec.status = "unavailable"
            rec.detail = rec.detail or "no .tex file in e-print"
        return rec

    def _html(self, entry: PaperEntry, version: int, stage: Path, prev: ArtifactRecord | None, reuse: Path | None) -> ArtifactRecord:
        path = stage / "html" / "index.html"
        if reuse is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(reuse, path)
            data = path.read_bytes()
            rec = prev.model_copy(deep=True) if prev is not None else ArtifactRecord(status="ok", path="html/index.html")
        else:
            tried: list[dict[str, Any]] = []
            chosen: tuple[str, str, bytes] | None = None
            u1 = f"{self.arxiv_base}/html/{entry.arxiv_id}v{version}"
            r1 = self.fetcher.get(u1)
            ok1 = r1.status == 200 and html_stats(r1.body)["n_document"] > 0
            tried.append({"url": u1, "status": r1.status, "ltx_document": ok1})
            if ok1:
                chosen = ("arxiv", r1.url, r1.body)
            else:
                u2 = f"{self.ar5iv_base}/html/{entry.arxiv_id}"
                r2 = self.fetcher.get(u2, stop_on_redirect=_abs_redirect)
                redirected_abs = r2.status in (301, 302, 303, 307, 308)
                ok2 = r2.status == 200 and html_stats(r2.body)["n_document"] > 0
                tried.append({"url": u2, "status": r2.status, "final_url": r2.url, "ltx_document": ok2})
                if ok2:
                    chosen = ("ar5iv", r2.url, r2.body)
                elif redirected_abs:
                    return ArtifactRecord(status="unavailable", url=u2, fetched_at=_now(), detail="ar5iv redirects to abs page (no rendering)", extra={"tried": tried, "html_source": None})
            if chosen is None:
                return ArtifactRecord(status="unavailable", url=None, fetched_at=_now(), detail="no LaTeXML HTML found", extra={"tried": tried, "html_source": None})
            src_name, final_url, data = chosen
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            rec = ArtifactRecord(status="ok", url=final_url, path="html/index.html", fetched_at=_now(), extra={"tried": tried, "html_source": src_name})
        st = html_stats(data)
        rec.sha256, rec.bytes = sha256_bytes(data), len(data)
        rec.extra.update({"n_sections": st["n_sections"], "n_ltx_error": st["n_ltx_error"]})
        if st["n_document"] >= 1 and st["n_sections"] >= 1:
            rec.status, rec.detail = "ok", None
        else:
            rec.status, rec.detail = "mismatch", "HTML lacks ltx_document or ltx_section"
        return rec

    def _venue(self, entry: PaperEntry, d: Path, stage: Path, prev: ArtifactRecord | None, same: bool, force: bool) -> ArtifactRecord:
        if entry.venue_pdf_url is None:
            return ArtifactRecord(status="unavailable", detail="no venue_pdf_url in manifest")
        url = str(entry.venue_pdf_url)
        if not force and same and prev is not None and prev.status == "mismatch" and prev.url == url and not (d / "venue.pdf").exists():
            return prev  # known-bad; do not re-download without --force
        reuse = (d / "venue.pdf" if not force and same and prev is not None and prev.url == url
                 and _file_intact(d / "venue.pdf", prev) else None)
        return self._download_pdf(url, stage / "venue.pdf", entry.expected_title, prev, reuse, delete_on_mismatch=True)

    # -- main ------------------------------------------------------------------

    def _prev_valid(self, prev: AcquireResult | None, entry: PaperEntry) -> bool:
        """`prev` is a usable acquisition of exactly what the manifest asks for now."""
        return (prev is not None and self._same_paper(prev, entry)
                and prev.expected_title == entry.expected_title and prev.usable
                and (entry.arxiv_version is None or prev.version == entry.arxiv_version))

    def acquire(self, entry: PaperEntry, *, force: bool = False) -> AcquireResult:
        d = self._dir(entry)
        self.papers_root.mkdir(parents=True, exist_ok=True)
        prev = self._load_prev(d)
        self.log(f"[{entry.paper_id}] arXiv {entry.arxiv_id}")
        stage = Path(tempfile.mkdtemp(prefix=f".{entry.paper_id}.staging-", dir=self.papers_root))
        try:
            res = self._acquire_into(entry, d, stage, prev, force)
            return self._commit(entry, d, stage, prev, res)
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)

    def _acquire_into(self, entry: PaperEntry, d: Path, stage: Path, prev: AcquireResult | None, force: bool) -> AcquireResult:
        arts: dict[str, ArtifactRecord] = {}
        meta_rec, title, version = self._metadata(entry, prev, force)
        arts["arxiv_title"] = meta_rec
        html_source: str | None = None
        html_version: int | str | None = None
        if meta_rec.status != "ok" or version is None:
            why: Status = meta_rec.status if meta_rec.status != "ok" else "unavailable"
            for a in ARTIFACTS[1:]:
                arts[a] = ArtifactRecord(status=why, detail=f"skipped: arxiv_title {why}")
        else:
            # artifacts of the previous acquisition are reusable only for the same paper
            # and version, and only if their bytes still match the recorded sha256
            same = not force and self._same_paper(prev, entry) and prev is not None and prev.version == version
            p_pdf, p_src, p_html = (self._prev_art(prev, a) for a in ("arxiv_pdf", "source", "html"))
            pdf_url = f"{self.arxiv_base}/pdf/{entry.arxiv_id}v{version}"
            arts["arxiv_pdf"] = self._download_pdf(
                pdf_url, stage / "arxiv.pdf", entry.expected_title, p_pdf,
                d / "arxiv.pdf" if same and _file_intact(d / "arxiv.pdf", p_pdf) else None,
                delete_on_mismatch=False)
            arts["source"] = self._source(
                entry, version, stage, p_src,
                d / "source" if same and _source_intact(d / "source", p_src) else None)
            html_path = d / "html" / "index.html"
            arts["html"] = self._html(
                entry, version, stage, p_html,
                html_path if same and _file_intact(html_path, p_html) else None)
            arts["venue_pdf"] = self._venue(entry, d, stage, self._prev_art(prev, "venue_pdf"),
                                            self._same_paper(prev, entry), force)
            for a in ("arxiv_pdf", "source", "html"):
                arts[a].extra["version"] = version
            hs = arts["html"].extra.get("html_source")  # "arxiv" | "ar5iv" | None
            if arts["html"].status == "ok" and hs:
                html_source = "arxiv_html" if hs == "arxiv" else hs
                html_version = (_url_version(arts["html"].url) or "unknown") if hs == "arxiv" else "unknown"
        now = _now()
        return AcquireResult(
            paper_id=entry.paper_id, arxiv_id=entry.arxiv_id, expected_title=entry.expected_title,
            style=entry.style, split=entry.split, core=entry.core, version=version, arxiv_title=title,
            html_source=html_source, html_version=html_version, artifacts=arts,
            created_at=prev.created_at if prev is not None and self._same_paper(prev, entry) else now,
            updated_at=now,
        )

    def _commit(self, entry: PaperEntry, d: Path, stage: Path, prev: AcquireResult | None, res: AcquireResult) -> AcquireResult:
        prev_valid = self._prev_valid(prev, entry) and prev is not None and prev.version == res.version
        regressed = [a for a in ARTIFACTS if prev_valid and prev is not None
                     and prev.status(a) == "ok" and res.status(a) != "ok"]
        meta = res.model_dump_json(indent=2, exclude={"refresh_error"}) + "\n"
        if res.usable and not regressed:
            (stage / "meta.json").write_text(meta, encoding="utf-8")
            if d.exists():
                old = Path(tempfile.mkdtemp(prefix=f".{entry.paper_id}.old-", dir=self.papers_root))
                old.rmdir()
                d.rename(old)
                try:
                    stage.rename(d)
                except OSError:
                    old.rename(d)
                    raise
                shutil.rmtree(old, ignore_errors=True)
            else:
                stage.rename(d)
            self.log("    " + "  ".join(f"{a}={res.artifacts[a].status}" for a in ARTIFACTS) + "  usable=True")
            return res
        # not committed: the previous directory (if any) stays byte-identical
        why = (f"regressed: {', '.join(f'{a} {res.status(a)}' for a in regressed)}" if regressed
               else "not usable: " + ", ".join(f"{a}={res.status(a)}" for a in REQUIRED if res.status(a) != "ok"))
        self.log("    " + "  ".join(f"{a}={res.artifacts[a].status}" for a in ARTIFACTS)
                 + f"  usable={res.usable}  NOT COMMITTED ({why})")
        if not d.exists():
            # first acquisition and not usable: keep a diagnostic meta.json, no artifacts
            for rec in res.artifacts.values():
                rec.path = None
            d.mkdir(parents=True)
            (d / "meta.json").write_text(res.model_dump_json(indent=2, exclude={"refresh_error"}) + "\n", encoding="utf-8")
            return res
        if prev_valid and prev is not None:
            # the previous acquisition is still what the manifest asks for: keep using it
            return prev.model_copy(update={"refresh_error": f"refresh failed, previous directory kept ({why})"})
        return res.model_copy(update={"refresh_error": f"not committed, previous directory kept ({why})"})


_default: Acquirer | None = None


def acquire(entry: PaperEntry, *, force: bool = False) -> AcquireResult:
    """Acquire one paper with the default (real-network) acquirer."""
    global _default
    if _default is None:
        _default = Acquirer()
    return _default.acquire(entry, force=force)


# --------------------------------------------------------------------------- replacement rule


@dataclass
class Substitution:
    core_id: str
    reserve_id: str | None  # None = reserves exhausted
    attempts: list[str]  # reserve ids tried, in order
    split: str  # inherited from the replaced core paper


def _reserve_group(split: str) -> str:
    """Reserve pool of a split: `gen`, `dev2` and `shadow` have their own reserves; `dev`
    and `test` share one pool."""
    return split if split in ("gen", "dev2", "shadow") else "dev/test"


def _pool(core: PaperEntry, reserves: list[PaperEntry]) -> list[PaperEntry]:
    """Reserves that may replace `core`: gen reserves for gen papers, dev2 reserves for
    dev2 papers, the others for dev/test papers (a generalization paper is never replaced
    by a dev-style reserve; a dev2 paper never by a dev paper, so the folds stay
    disjoint)."""
    return [r for r in reserves if _reserve_group(r.split) == _reserve_group(core.split)]


def select_reserve(core: PaperEntry, reserves: list[PaperEntry], used: set[str]) -> PaperEntry | None:
    """First unused reserve with the same style, else the first unused reserve."""
    free = [r for r in reserves if r.paper_id not in used]
    for r in free:
        if r.style == core.style:
            return r
    return free[0] if free else None


def run_all(
    manifest: Manifest,
    acquire_fn: Callable[[PaperEntry], AcquireResult],
) -> tuple[dict[str, AcquireResult], list[Substitution]]:
    results: dict[str, AcquireResult] = {}
    for e in manifest.core:
        results[e.paper_id] = acquire_fn(e)
    subs: list[Substitution] = []
    used: set[str] = set()
    for e in manifest.core:
        if results[e.paper_id].usable:
            continue
        attempts: list[str] = []
        chosen: str | None = None
        while (r := select_reserve(e, _pool(e, manifest.reserves), used)) is not None:
            used.add(r.paper_id)
            attempts.append(r.paper_id)
            results[r.paper_id] = acquire_fn(r)
            if results[r.paper_id].usable:
                chosen = r.paper_id
                break
        subs.append(Substitution(e.paper_id, chosen, attempts, e.split))
    return results, subs


def active_set(manifest: Manifest, results: dict[str, AcquireResult], subs: list[Substitution]) -> list[ActiveEntry]:
    """Usable core papers with their own split, then substitutes with the split of the
    paper they replace (manifest order)."""
    out = [ActiveEntry(paper_id=e.paper_id, split=e.split, substituted_for=None)
           for e in manifest.core if results[e.paper_id].usable]
    out += [ActiveEntry(paper_id=s.reserve_id, split=s.split, substituted_for=s.core_id)  # type: ignore[arg-type]
            for s in subs if s.reserve_id]
    return out


# --------------------------------------------------------------------------- reporting


def _venue_cell(r: AcquireResult) -> str:
    v = r.artifacts["venue_pdf"]
    if v.status == "unavailable" and v.url is None and (v.detail or "").startswith("no venue_pdf_url"):
        return "—"
    return v.status


def _row(r: AcquireResult, split: str, role: str) -> list[str]:
    a = r.artifacts
    src = a["source"].status + (" (bbl)" if a["source"].extra.get("has_bbl") else "")
    hs = a["html"].extra.get("html_source")
    html = a["html"].status + (f" ({hs}, err={a['html'].extra.get('n_ltx_error', 0)})" if hs else "")
    return [
        r.paper_id, role, r.arxiv_id, f"v{r.version}" if r.version else "?", split,
        a["arxiv_title"].status, a["arxiv_pdf"].status, src, html, _venue_cell(r),
        "yes" if r.usable else "NO",
    ]


HEADER = ["paper_id", "role", "arxiv_id", "ver", "split", "title", "pdf", "source", "html", "venue", "usable"]


def build_table(manifest: Manifest, results: dict[str, AcquireResult], subs: list[Substitution],
                cores: list[PaperEntry] | None = None) -> list[list[str]]:
    cores = manifest.core if cores is None else cores
    ids = {e.paper_id for e in cores}
    rows = [_row(results[e.paper_id], e.split, "core") for e in cores]
    for s in subs:
        if s.core_id not in ids:
            continue
        for rid in s.attempts:
            role = f"sub for {s.core_id}" if rid == s.reserve_id else f"reserve tried for {s.core_id}"
            rows.append(_row(results[rid], s.split, role))
    return rows


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def _text_table(header: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) if rows else len(header[i]) for i in range(len(header))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    return "\n".join([fmt.format(*header), fmt.format(*("-" * w for w in widths))] + [fmt.format(*r) for r in rows])


def _group_lines(title: str, manifest: Manifest, results: dict[str, AcquireResult],
                 subs: list[Substitution], cores: list[PaperEntry], level: str) -> list[str]:
    ids = {e.paper_id for e in cores}
    gsubs = [s for s in subs if s.core_id in ids]
    active = [e.paper_id for e in cores if results[e.paper_id].usable] + [s.reserve_id for s in gsubs if s.reserve_id]
    involved = list(ids) + [rid for s in gsubs for rid in s.attempts]
    n_venue_ok = sum(1 for pid in involved if results[pid].artifacts["venue_pdf"].status == "ok")
    lines = [
        f"{level} {title}", "",
        f"- Usable papers (core + substitutes): **{len(active)}** / {len(cores)}",
        f"- Venue PDFs ok: **{n_venue_ok}**",
        f"- Substitutions: {sum(1 for s in gsubs if s.reserve_id)}; unreplaced: {sum(1 for s in gsubs if not s.reserve_id)}",
        "", f"{level}# Papers", "",
        _md_table(HEADER, build_table(manifest, results, subs, cores)),
        "", f"{level}# Substitutions", "",
    ]
    if gsubs:
        lines.append(_md_table(["core paper", "replaced by", "reserves tried", "split (inherited)"],
                               [[s.core_id, s.reserve_id or "(none — reserves exhausted)", ", ".join(s.attempts) or "-", s.split] for s in gsubs]))
    else:
        lines.append("None — every core paper is usable.")
    notes: list[str] = []
    for pid in involved:
        r = results[pid]
        for a in ARTIFACTS:
            rec = r.artifacts[a]
            if rec.status != "ok" and rec.detail and not rec.detail.startswith("no venue_pdf_url"):
                notes.append(f"- `{pid}` {a}: {rec.status} — {rec.detail}")
        rej = r.artifacts["source"].extra.get("rejected_members") or []
        if rej:
            notes.append(f"- `{pid}` source: {len(rej)} unsafe tar member(s) rejected")
        if r.refresh_error:
            notes.append(f"- `{pid}`: {r.refresh_error}")
    lines += ["", f"{level}# Notes", ""] + (notes or ["None."])
    lines += ["", f"{level}# Active set", "", ", ".join(f"`{p}`" for p in active), ""]
    return lines


def write_status(path: Path, manifest: Manifest, results: dict[str, AcquireResult], subs: list[Substitution]) -> str:
    main_cores = [e for e in manifest.core if e.split in ("dev", "test")]
    dev2_cores = [e for e in manifest.core if e.split == "dev2"]
    gen_cores = [e for e in manifest.core if e.split == "gen"]
    shadow_cores = [e for e in manifest.core if e.split == "shadow"]
    lines = [
        "# Benchmark acquisition status",
        "",
        f"Generated by `python -m paperparse.bench.acquire --all` at {_now()} (PKG-20261116-09-bench-acquire, PKG-20261116-33-bench-genset).",
        "Statuses: `ok | unavailable | mismatch | failed`. A paper is *usable* iff title, pdf, source and html are all `ok`.",
        "`source (bbl)` = e-print has a `.bbl`; `html (src, err=N)` = rendering used and its `ltx_ERROR` count.",
        "The authoritative active set (paper, effective split, substituted_for) is `bench/active.yaml`.",
        "",
    ]
    lines += _group_lines("dev and test", manifest, results, subs, main_cores, "##")
    if dev2_cores:
        lines += _group_lines("dev2", manifest, results, subs, dev2_cores, "##")
    if gen_cores:
        lines += _group_lines("gen", manifest, results, subs, gen_cores, "##")
    if shadow_cores:
        lines += _group_lines("shadow", manifest, results, subs, shadow_cores, "##")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return _text_table(HEADER, build_table(manifest, results, subs))


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse.bench.acquire", description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper", action="append", default=[], metavar="ID", help="paper_id to acquire (repeatable)")
    ap.add_argument("--all", action="store_true", help="acquire all core papers, apply the replacement rule, write the status file and the active set")
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--papers-root", default=str(PAPERS_ROOT))
    ap.add_argument("--status-file", default=str(DEFAULT_STATUS_FILE))
    ap.add_argument("--active-file", default=None, help="active set to write (default: active.yaml next to the manifest)")
    args = ap.parse_args(argv)
    if not args.all and not args.paper:
        ap.error("give --all or at least one --paper ID")
    manifest = load_manifest(args.manifest)
    acq = Acquirer(papers_root=args.papers_root)
    exit_code = 0
    if args.paper:
        for pid in args.paper:
            try:
                entry = manifest.get(pid)
            except KeyError:
                print(f"unknown paper_id: {pid}", file=sys.stderr)
                exit_code = 2
                continue
            r = acq.acquire(entry, force=args.force)
            print(_text_table(HEADER, [_row(r, entry.split, "core" if entry.core else "reserve")]))
            if not r.usable:
                exit_code = max(exit_code, 1)
    if args.all:
        results, subs = run_all(manifest, lambda e: acq.acquire(e, force=args.force))
        print(write_status(Path(args.status_file), manifest, results, subs))
        active_path = Path(args.active_file) if args.active_file else default_active_path(args.manifest)
        write_active(active_path, active_set(manifest, results, subs))
        print(f"\nstatus written to {args.status_file}; active set written to {active_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
