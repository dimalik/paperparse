"""The session corpus ``SIDE`` (PKG-20261128-187, R1): external works found by ``session lookup`` /
``session newer`` and the PDFs ``session fetch`` parsed on the spot. Shared by every session of one
corpus, never part of a release; the main index is never written.

``SIDE`` = ``$PAPERPARSE_SESSION_CORPUS``, else ``<corpus>/sessions/_side/`` (a name ``session.check_sid``
cannot produce). An ordinary corpus directory (``corpus.sqlite``, ``papers/``) plus:

- ``catalog.sqlite``: a ``lit`` catalog (external works and identifiers, the provider cache and usage);
- ``pdfs/<sha256>.pdf``; ``parse/<sha256[:16]>/`` (the parser's output);
- ``fetch.jsonl``: the books — one line per state change ``{work_id, sha256, state: downloaded | parsed
  | added | failed | reset, attempt, error_code, at}`` (``downloaded`` lines also carry ``via``, ``url``,
  ``license``, ``n_pages``), appended and flushed under the fetch lock; a reader skips a torn line;
- ``provider-state.json`` (``lit.transport.ProviderState``), ``merge-candidates.jsonl`` (``lit.guard``),
  ``.fetch.lock`` (``flock``: one fetch at a time).

Every books line is appended under ``flock`` with ``lit.guard.append_line`` (a torn last line is closed
with a newline first). ``fetch_work`` runs one work from its last good state: a held PDF is not downloaded again, a complete
parse directory is not parsed again, a paper already in ``SIDE`` is not added again. Download, parse and
add each get ``ATTEMPTS`` failed attempts per work (counted from the books since the last ``reset``),
then the work fails with ``attempts_exhausted`` until ``--retry`` writes a ``reset`` line. An interrupt
writes nothing for the step it stopped, so a rerun continues. External commands (``paperparse-chandra
status | parse``, ``scripts/chandra-up.sh``) go through an injectable ``runner(argv, timeout) -> (rc,
tail)`` (argv lists, never a shell string; ``rc`` None on a timeout).
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.parse
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["ENV_SIDE", "side_dir", "Side", "ATTEMPTS", "ext_of", "key_map", "default_runner", "Chandra",
           "fetch_work", "scripts_dir", "TITLE_SIM_MIN", "STAGE_OF", "parse_complete"]

ENV_SIDE = "PAPERPARSE_SESSION_CORPUS"
SIDE_NAME = "_side"
ATTEMPTS = 2
TITLE_SIM_MIN = 0.9
PARSE_TIMEOUT_BASE, PARSE_TIMEOUT_PER_PAGE = 120.0, 20.0
STATUS_TIMEOUT, UP_TIMEOUT = 60.0, 600.0
STAGE_OF = {"download_failed": "download", "not_pdf": "download", "too_large": "download",
            "too_many_pages": "download", "parse_failed": "parse", "parse_timeout": "parse",
            "add_failed": "add", "title_mismatch": "add"}  # chandra_unavailable counts against no work


def side_dir(corpus: Path) -> Path:
    env = os.environ.get(ENV_SIDE)
    return Path(env).expanduser() if env else Path(corpus) / "sessions" / SIDE_NAME


def scripts_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "scripts"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Side:
    def __init__(self, corpus: Path, root: Path | None = None):
        self.root = Path(root) if root is not None else side_dir(corpus)
        self._cat = None

    # paths
    @property
    def catalog_path(self) -> Path:
        return self.root / "catalog.sqlite"

    @property
    def state_path(self) -> Path:
        return self.root / "provider-state.json"

    @property
    def merge_path(self) -> Path:
        return self.root / "merge-candidates.jsonl"

    @property
    def books_path(self) -> Path:
        return self.root / "fetch.jsonl"

    def pdf_path(self, sha: str) -> Path:
        return self.root / "pdfs" / f"{sha}.pdf"

    def parse_path(self, sha: str) -> Path:
        return self.root / "parse" / sha[:16]

    # the catalog
    def catalog(self):
        if self._cat is None:
            from ..lit.catalog import open_catalog
            self.root.mkdir(parents=True, exist_ok=True)
            self._cat = open_catalog(self.catalog_path)
        return self._cat

    def close(self) -> None:
        if self._cat is not None:
            self._cat.close()
            self._cat = None

    # the corpus
    def paper_ids(self) -> set:
        db = self.root / "corpus.sqlite"
        if not db.is_file():
            return set()
        try:
            conn = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
            try:
                return {r[0] for r in conn.execute("SELECT paper_id FROM paper")}
            finally:
                conn.close()
        except sqlite3.Error:
            return set()

    def n_papers(self) -> int:
        return len(self.paper_ids())

    def paper_of_work(self, work_id: str, present: set | None = None) -> str | None:
        """The SIDE paper of a work (a version with a ``paper_id`` that is in ``corpus.sqlite``)."""
        if not self.catalog_path.is_file():
            return None
        cat = self.catalog()
        w = cat.get_work(work_id)
        if not w:
            return None
        present = self.paper_ids() if present is None else present
        for v in cat.versions(w["work_id"]):
            if v.get("paper_id") and v["paper_id"] in present:
                return v["paper_id"]
        return None

    def work_of_paper(self, paper_id: str) -> str | None:
        if not self.catalog_path.is_file():
            return None
        cat = self.catalog()
        for v in cat.versions_by_paper_prefix(paper_id):
            if v["paper_id"] == paper_id:
                w = cat.get_work(v["work_id"])
                if w:
                    return w["work_id"]
        return None

    # the lock and the books
    @contextmanager
    def fetch_lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / ".fetch.lock", "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def book(self, work_id: str, state: str, *, sha256: str | None = None, attempt: int | None = None,
             error_code: str | None = None, **extra) -> dict:
        line = {"work_id": work_id, "sha256": sha256, "state": state, "attempt": attempt, "error_code": error_code,
                "at": _now(), **extra}
        from ..lit.guard import append_line

        append_line(self.books_path, (json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        return line

    def books(self) -> list[dict]:
        try:
            raw = self.books_path.read_bytes()
        except OSError:
            return []
        out = []
        for line in raw.split(b"\n"):
            if not line.strip():
                continue
            try:
                r = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue  # a torn line (a crash during a write)
            if isinstance(r, dict) and isinstance(r.get("work_id"), str):
                out.append(r)
        return out

    def work_ids(self, work_id: str, aliases=()) -> set:
        """The live work, the given ids, and every work merged into it (books stay with a merged work)."""
        cat = self.catalog()
        w = cat.get_work(work_id)
        ids = {work_id, *aliases}
        if w:
            ids.add(w["work_id"])
            ids |= {r[0] for r in cat.conn.execute("SELECT work_id FROM work WHERE merged_into = ?",
                                                   (w["work_id"],))}
        return ids

    def work_state(self, work_ids) -> dict:
        """``{held: {sha256, via, url, license, n_pages} | None, failures: {stage: n}}`` over the books
        lines of these work ids (pass ``work_ids()``), failures since the last reset."""
        ids = set(work_ids)
        held, fails = None, {"download": 0, "parse": 0, "add": 0}
        for r in self.books():
            if r["work_id"] not in ids:
                continue
            st = r.get("state")
            if st == "reset":
                fails = {"download": 0, "parse": 0, "add": 0}
            elif st == "downloaded" and isinstance(r.get("sha256"), str):
                held = {k: r.get(k) for k in ("sha256", "via", "url", "license", "n_pages")}
            elif st == "failed":
                stage = STAGE_OF.get(r.get("error_code"))
                if stage:
                    fails[stage] += 1
        return {"held": held, "failures": fails}


def ext_of(cat, work_id: str) -> dict:
    """``{work_id, year, ids}`` of a live SIDE work (first value per scheme; ``sha256`` left out)."""
    w = cat.get_work(work_id)
    ids = {s: v[0] for s, v in cat.idents(w["work_id"]).items() if v and s != "sha256"}
    return {"work_id": w["work_id"], "year": w.get("year") if isinstance(w.get("year"), int) else None, "ids": ids}


def key_map(s: dict, cat) -> dict:
    """``{live work id: key}`` of the session's ``x:`` candidates (R2: the earlier key wins)."""
    from .session import is_ext

    out: dict = {}
    for key, c in sorted(((k, c) for k, c in s["candidates"].items() if is_ext(k)),
                         key=lambda kc: (kc[1]["first_round"], kc[0])):
        w = cat.get_work(c["ext"]["work_id"])
        if w:
            out.setdefault(w["work_id"], key)
    return out


# --- external commands ----------------------------------------------------------------------------

def default_runner(argv: list[str], timeout: float) -> tuple[int | None, str]:
    try:
        p = subprocess.run([str(a) for a in argv], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    except OSError as e:
        return 127, f"{type(e).__name__}: {e}"
    return p.returncode, (p.stderr or "")[-1000:]


class Chandra:
    """R11: the server check, once per command; ``chandra-up.sh`` at most once (it stops the local Qwen
    server and leaves Chandra running). ``chandra-down.sh`` is never run here."""

    def __init__(self, runner):
        self.runner = runner
        self.was_up: bool | None = None
        self.started = False
        self.error: str | None = None

    def ensure(self) -> bool:
        """``status`` exit 0: up; exit 1: down (the one case ``chandra-up.sh`` runs); any other result
        (a timeout, a missing script, a crash) is ``chandra_unavailable`` naming it."""
        if self.was_up is None:
            rc, _ = self.runner([str(scripts_dir() / "paperparse-chandra"), "status"], STATUS_TIMEOUT)
            self.was_up = rc == 0
            if rc not in (0, 1):
                self.error = "status timed out" if rc is None else f"paperparse-chandra status exit {rc}"
            elif not self.was_up:
                rc, tail = self.runner([str(scripts_dir() / "chandra-up.sh")], UP_TIMEOUT)
                if rc == 0:
                    self.started = True
                else:
                    self.error = "timeout" if rc is None else f"chandra-up.sh exit {rc}"
        return bool(self.was_up or self.started)

    def echo(self) -> dict:
        note = None
        if self.started:
            note = ("Chandra was started for parsing (scripts/chandra-up.sh stopped the local Qwen server); it is "
                    "still running: tell the user, and run scripts/chandra-down.sh when the session ends")
        elif self.error:
            note = f"Chandra could not be started ({self.error})"
        return {"was_up": self.was_up, "started": self.started, "note": note}


# --- one work -------------------------------------------------------------------------------------

def parse_complete(d: Path) -> tuple[Path, dict] | None:
    from .bundle import AddError, find_parse_json

    if not d.is_dir():
        return None
    try:
        jpath, doc = find_parse_json(d)
    except AddError:
        return None
    return (jpath, doc) if jpath.with_suffix(".md").is_file() else None


def _store_pdf(side: Side, data: bytes, sha: str) -> Path:
    dest = side.pdf_path(sha)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
        return dest
    tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)
    return dest


def _add_in_process(side: Side, parse: Path) -> tuple[int, dict]:
    from .cli import main

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["--corpus", str(side.root), "add", str(parse), "--no-embed"])
    try:
        out = json.loads(buf.getvalue())
    except ValueError:
        out = {}
    return rc, out if isinstance(out, dict) else {}


def _failed(side: Side, wid: str, code: str, attempt: int | None, sha: str | None = None, **extra) -> dict:
    side.book(wid, "failed", sha256=sha, attempt=attempt, error_code=code)
    return {"status": "failed", "error_code": code, **extra}


def fetch_work(side: Side, work_id: str, *, runner, chandra: Chandra, clients: dict, unpaywall=None,
               force: bool = False, no_parse: bool = False, clock=time, aliases=()) -> dict:
    """Download (R12), parse (R11), check (R13) and add one SIDE work; the caller holds
    ``side.fetch_lock()``. ``aliases``: other ids of the work (e.g. the session's key), so books written
    under a work id that was merged since are still read."""
    from ..index.textmatch import parsed_title_abstract, title_sim
    from ..lit import acquire

    cat = side.catalog()
    work = cat.get_work(work_id)
    wid = work["work_id"]
    present = side.paper_ids()
    have = side.paper_of_work(wid, present)
    if have:
        return {"status": "have", "paper_id": have, "read": {"corpus": str(side.root), "paper_id": have}}
    ws = side.work_state(side.work_ids(work_id, aliases))
    fails = ws["failures"]
    held = ws["held"] if ws["held"] and side.pdf_path(ws["held"]["sha256"]).is_file() else None
    max_pages = acquire.MAX_PAGES_FORCE if force else acquire.MAX_PAGES
    # 1. the PDF
    if held is None:
        if fails["download"] >= ATTEMPTS:
            return {"status": "failed", "error_code": "attempts_exhausted", "stage": "download"}
        got = acquire.get({"ids": cat.idents(wid), "oa": work.get("oa") or []}, clients, unpaywall, max_pages)
        if isinstance(got, acquire.NoOpenPdf):
            if got.tried:
                reasons = {t["reason"] for t in got.tried}
                code = reasons.pop() if len(reasons) == 1 and next(iter(reasons)) in STAGE_OF else "download_failed"
                side.book(wid, "failed", attempt=fails["download"] + 1, error_code=code)
            return {"status": "no_open_pdf", "tried": got.tried, "landing": got.landing}
        _store_pdf(side, got.data, got.sha256)
        held = {"sha256": got.sha256, "via": got.via, "url": got.url, "license": got.license,
                "n_pages": got.n_pages}
        side.book(wid, "downloaded", sha256=got.sha256, attempt=fails["download"] + 1, **{k: held[k] for k in
                                                                                          ("via", "url", "license",
                                                                                           "n_pages")})
    sha = held["sha256"]
    if isinstance(held.get("n_pages"), int) and held["n_pages"] > max_pages:
        return {"status": "failed", "error_code": "too_many_pages", "n_pages": held["n_pages"], "sha256": sha,
                "detail": f"the held PDF has {held['n_pages']} pages (limit {max_pages}; --force: "
                          f"{acquire.MAX_PAGES_FORCE})"}
    host = urllib.parse.urlsplit(held["url"]).hostname if held.get("url") else None
    source = {"host": host, "license": held.get("license"), "via": held.get("via")}
    if no_parse:
        return {"status": "downloaded", "sha256": sha, "n_pages": held.get("n_pages"), "source": source}
    t0 = clock.monotonic()
    pdir = side.parse_path(sha)
    pid = sha[:16]
    # 2. the parse
    parsed = parse_complete(pdir)
    if parsed is None:
        if fails["parse"] >= ATTEMPTS:
            return {"status": "failed", "error_code": "attempts_exhausted", "stage": "parse", "sha256": sha}
        if not chandra.ensure():
            return _failed(side, wid, "chandra_unavailable", None, sha, chandra=chandra.echo())
        if pdir.exists():
            shutil.rmtree(pdir)  # an interrupted parse
        pdir.parent.mkdir(parents=True, exist_ok=True)
        pages = held.get("n_pages") if isinstance(held.get("n_pages"), int) else acquire.MAX_PAGES_FORCE
        rc, tail = runner([str(scripts_dir() / "paperparse-chandra"), "parse", str(side.pdf_path(sha)), "-o",
                           str(pdir)], PARSE_TIMEOUT_BASE + PARSE_TIMEOUT_PER_PAGE * pages)
        parsed = parse_complete(pdir) if rc == 0 else None
        if parsed is None:
            code = "parse_timeout" if rc is None else "parse_failed"
            return _failed(side, wid, code, fails["parse"] + 1, sha, sha256=sha,
                           detail=None if rc is None else f"exit {rc}")
        side.book(wid, "parsed", sha256=sha, attempt=fails["parse"] + 1)
    # 3. R13 for every work (also when another work already added this PDF), then the add
    ptitle, _ = parsed_title_abstract(parsed[1])
    wtitle = work.get("title")
    if wtitle and ptitle:
        sim = title_sim(ptitle, wtitle)
        exact = held.get("via") in ("arxiv", "acl")
        title_check = {"similarity": sim, "parsed_title": ptitle[:300], "work_title": wtitle[:300],
                       "advisory": exact, "ok": sim >= TITLE_SIM_MIN}
        if sim < TITLE_SIM_MIN and not exact:
            if fails["add"] >= ATTEMPTS:
                return {"status": "failed", "error_code": "attempts_exhausted", "stage": "add", "sha256": sha}
            return _failed(side, wid, "title_mismatch", fails["add"] + 1, sha, sha256=sha, title_check=title_check)
    else:
        title_check = {"similarity": None, "parsed_title": (ptitle or None) and ptitle[:300], "work_title": wtitle,
                       "advisory": True, "ok": None}
    if pid not in present:
        if fails["add"] >= ATTEMPTS:
            return {"status": "failed", "error_code": "attempts_exhausted", "stage": "add", "sha256": sha}
        rc, out = _add_in_process(side, pdir)
        added = [x.get("paper_id") for x in out.get("added") or [] if isinstance(x, dict)]
        if rc != 0 or pid not in added:
            errs = out.get("errors") if isinstance(out.get("errors"), list) else []
            return _failed(side, wid, "add_failed", fails["add"] + 1, sha, sha256=sha,
                           detail=str(errs[0].get("error"))[:300] if errs and isinstance(errs[0], dict) else None)
    with cat.transaction():
        cat.add_version(wid, kind="arxiv" if held.get("via") == "arxiv" else "published", pdf_sha256=sha,
                        paper_id=pid, fidelity="chandra", source_url=held.get("url"), license=held.get("license"),
                        n_pages=held.get("n_pages"), fetched_at=_now())
        cat.add_ident("sha256", sha, wid, "fetch")
    side.book(wid, "added", sha256=sha)
    return {"status": "parsed", "paper_id": pid, "n_pages": held.get("n_pages"),
            "seconds": round(clock.monotonic() - t0, 3), "read": {"corpus": str(side.root), "paper_id": pid},
            "source": {"host": host, "license": held.get("license")}, "title_check": title_check}
