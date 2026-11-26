"""Download ``planned`` PDFs into ``<corpus>/pdfs/<sha256>.pdf``, politely and resumably.

One worker thread per host, each strictly sequential (the per-host pace lives in ``net.Client``).
Items run by priority desc, year desc, item_id. Acceptance (D1 §2.7): HTTP 200, starts with
``%PDF``, at most 50 MB, at most 80 pages. Every item transition is one committed transaction, so
the command can be killed and run again; it only touches ``planned`` items.

Host protection: 5 failures in a row pause the host for 900 s (its worker waits, makes no request,
other hosts go on); the third pause halts it until a later run passes ``--resume-host HOST``.
"""

from __future__ import annotations

import itertools
import os
import shutil
import threading
import time
import urllib.parse
from collections import Counter
from pathlib import Path

from ..corpus.bundle import file_sha256, papers_dir
from .net import NetError

__all__ = ["MAX_BYTES", "MAX_PAGES", "FAIL_THRESHOLD", "PAUSE_S", "MAX_PAUSES", "pdfs_dir", "host_of",
           "page_count", "fetch"]

MAX_BYTES = 50 * 1024 * 1024
MAX_PAGES = 80
FAIL_THRESHOLD = 5
PAUSE_S = 900.0
MAX_PAUSES = 3
MAX_ATTEMPTS = 3
GIB = 1024 ** 3


def pdfs_dir(corpus: Path) -> Path:
    return Path(corpus) / "pdfs"


def host_of(url: str | None) -> str:
    return (urllib.parse.urlsplit(url or "").hostname or "").lower()


def page_count(path: Path) -> int | None:
    """PyMuPDF page count; None when the file cannot be opened as a PDF."""
    try:
        import pymupdf
        with pymupdf.open(str(path), filetype="pdf") as doc:
            return doc.page_count
    except Exception:  # noqa: BLE001 - any failure to open is "unreadable"
        return None


class _Run:
    def __init__(self, state, corpus: Path, client, *, limit, max_gb, min_free_gb, stop_event, now, sleep,
                 disk_usage):
        self.state, self.corpus, self.client = state, Path(corpus), client
        self.limit, self.max_gb, self.min_free_gb = limit, max_gb, min_free_gb
        self.stop_event = stop_event or threading.Event()
        self.now, self.sleep, self.disk_usage = now, sleep, disk_usage
        self.lock = threading.Lock()
        self.started = 0
        self.bytes = 0
        self.counts: Counter = Counter()
        self.stopped_because: str | None = None
        self.halted: set[str] = set()
        self.seq = itertools.count(1)

    def _stop(self, why: str) -> None:
        if self.stopped_because is None:
            self.stopped_because = why
        self.stop_event.set()

    def admit(self) -> bool:
        """Checked before every item: signal, limit, size cap, free disk."""
        with self.lock:
            if self.stop_event.is_set():
                if self.stopped_because is None:
                    self.stopped_because = "signal"
                return False
            if self.limit is not None and self.started >= self.limit:
                self._stop("limit")
                return False
            if self.max_gb is not None and self.bytes >= self.max_gb * GIB:
                self._stop("max_gb")
                return False
            if self.min_free_gb is not None and self.disk_usage(self.corpus).free < self.min_free_gb * GIB:
                self._stop("low_disk")
                return False
            self.started += 1
            return True

    def wait_pause(self, host: str) -> bool:
        """Wait out a pause without requests. False when halted or stopped meanwhile."""
        while True:
            h = self.state.host(host)
            if h["halted"]:
                with self.lock:
                    self.halted.add(host)
                return False
            until = h["paused_until"] or 0
            left = until - self.now()
            if left <= 0:
                return True
            if self.stop_event.is_set():
                return False
            self.sleep(min(left, 5.0))

    def fail(self, it: dict, host: str, detail: str) -> None:
        st = self.state.record_failure(it["item_id"], detail, MAX_ATTEMPTS)
        with self.lock:
            self.counts["failed" if st == "failed" else "retry_later"] += 1
        h = self.state.host_failure(host, threshold=FAIL_THRESHOLD, pause_s=PAUSE_S, max_pauses=MAX_PAUSES)
        if h["halted"]:
            with self.lock:
                self.halted.add(host)

    def skip(self, it: dict, host: str, reason: str) -> None:
        self.state.set_skipped(it["item_id"], reason)
        self.state.host_success(host)  # the host answered properly
        with self.lock:
            self.counts[f"skipped:{reason}"] += 1

    def one(self, it: dict, host: str) -> None:
        pdfs = pdfs_dir(self.corpus)
        part = pdfs / f".part-{os.getpid()}-{next(self.seq)}"
        try:
            try:
                status, n = self.client.download(it["pdf_url"], part, MAX_BYTES)
            except NetError as e:
                self.fail(it, host, str(e))
                return
            if status == "too_large":
                self.skip(it, host, "too_large")
                return
            if status in (404, 410):
                self.skip(it, host, "no_pdf")
                return
            if status != 200:
                self.fail(it, host, f"http_{status}")
                return
            with open(part, "rb") as f:
                magic = f.read(4)
            if magic != b"%PDF":
                self.skip(it, host, "not_pdf")
                return
            pages = page_count(part)
            if pages is None:
                self.skip(it, host, "unreadable")
                return
            if pages > MAX_PAGES:
                self.skip(it, host, "too_long")
                return
            sha = file_sha256(part)
            dest = pdfs / f"{sha}.pdf"
            if dest.exists():
                part.unlink()
            else:
                os.replace(part, dest)
            paper_id = sha[:16]
            new_state = "added" if (papers_dir(self.corpus) / paper_id / "paper.json").is_file() else "fetched"
            self.state.set_fetched(it["item_id"], state=new_state, sha256=sha, n_bytes=n, n_pages=pages,
                                   paper_id=paper_id)
            self.state.host_success(host)
            with self.lock:
                self.counts[new_state] += 1
                self.bytes += n
        finally:
            part.unlink(missing_ok=True)

    def worker(self, host: str, items: list[dict]) -> None:
        for it in items:
            if not self.admit():  # stop / limit / disk first: never sit out a pause just to stop
                return
            if not self.wait_pause(host) or self.stop_event.is_set():
                with self.lock:
                    self.started -= 1  # admitted but not attempted
                return
            self.one(it, host)
            if host in self.halted:
                return


def fetch(state, corpus: Path, client, *, rules: list[str] | None = None, limit: int | None = None,
          max_gb: float | None = None, min_free_gb: float | None = 20.0, resume_hosts: list[str] | None = None,
          stop_event: threading.Event | None = None, now=time.time, sleep=time.sleep,
          disk_usage=shutil.disk_usage, join_poll: float = 0.5) -> dict:
    t0 = time.monotonic()
    corpus = Path(corpus)
    pdfs_dir(corpus).mkdir(parents=True, exist_ok=True)
    for h in resume_hosts or []:
        state.resume_host(h.lower())
    run = _Run(state, corpus, client, limit=limit, max_gb=max_gb, min_free_gb=min_free_gb,
               stop_event=stop_event, now=now, sleep=sleep, disk_usage=disk_usage)
    by_host: dict[str, list[dict]] = {}
    no_url = 0
    for it in state.planned(rules):
        h = host_of(it.get("pdf_url"))
        if not h:
            no_url += 1
            continue
        by_host.setdefault(h, []).append(it)
    for h in list(by_host):
        if state.host(h)["halted"]:
            run.halted.add(h)
            del by_host[h]
    threads = [threading.Thread(target=run.worker, args=(h, its), name=f"bulk-fetch-{h}", daemon=True)
               for h, its in sorted(by_host.items())]
    for t in threads:
        t.start()
    for t in threads:
        while t.is_alive():
            t.join(join_poll)
    return {"counts": dict(sorted(run.counts.items())), "attempted": run.started, "bytes": run.bytes,
            "seconds": round(time.monotonic() - t0, 3), "hosts": sorted(by_host),
            "halted_hosts": sorted(run.halted), "no_url": no_url,
            "stopped_because": run.stopped_because or "done"}
