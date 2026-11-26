"""Paced HTTP with an injectable transport. Standard library only.

Pace per host across processes: one stamp file per host (``$PAPERPARSE_PACE_DIR`` or
``~/.cache/paperparse/pace``), ``<host>.stamp``, read and rewritten under ``fcntl.flock`` so that
two commands never hit one host faster than its spacing. Every request (also redirect hops and
retries) goes through the pace.

A transport is ``transport(url, headers) -> (status, headers, chunks)``: it must not follow
redirects; ``headers`` keys are lower-case; ``chunks`` is an iterable of ``bytes``.
"""

from __future__ import annotations

import fcntl
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

__all__ = ["USER_AGENT", "SPACING", "spacing_for", "NetError", "Client", "urllib_transport", "pace_dir"]

USER_AGENT = "paperparse-bulk/0.1"
SPACING = {"arxiv.org": 3.0, "export.arxiv.org": 3.0, "aclanthology.org": 1.0, "api.github.com": 1.0,
           "codeload.github.com": 1.0}
DEFAULT_SPACING = 1.0
MAX_REDIRECTS = 5
TRIES = 3
BACKOFF = (2.0, 4.0, 8.0)
RETRY_AFTER_CAP = 120.0
CHUNK = 1 << 16

Transport = Callable[[str, dict], "tuple[int, dict, Iterable[bytes]]"]


class NetError(Exception):
    """A call that failed: network error, retries exhausted, bad redirect."""


def spacing_for(host: str) -> float:
    host = (host or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return SPACING.get(host, DEFAULT_SPACING)


def pace_dir() -> Path:
    env = os.environ.get("PAPERPARSE_PACE_DIR")
    return Path(env) if env else Path.home() / ".cache/paperparse/pace"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # the client follows redirects itself (scheme check, pace per hop)


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_transport(url: str, headers: dict, timeout: float = 60):
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = _OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        hdrs = {k.lower(): v for k, v in (e.headers or {}).items()}
        try:
            body = e.read()
        except OSError:
            body = b""
        return e.code, hdrs, [body]
    except (urllib.error.URLError, OSError) as e:
        raise NetError(f"network: {e}") from e
    hdrs = {k.lower(): v for k, v in resp.headers.items()}

    def chunks():
        try:
            while True:
                b = resp.read(CHUNK)
                if not b:
                    return
                yield b
        except OSError as e:
            raise NetError(f"network: {e}") from e
        finally:
            resp.close()
    return resp.status, hdrs, chunks()


def _close(chunks) -> None:
    c = getattr(chunks, "close", None)
    if c:
        c()


class Client:
    def __init__(self, transport: Transport | None = None, *, sleep=time.sleep, now=time.time,
                 stamp_dir: Path | None = None, extra_headers: dict | None = None):
        self.transport = transport or urllib_transport
        self.sleep = sleep
        self.now = now
        self.stamp_dir = Path(stamp_dir) if stamp_dir else pace_dir()
        self.headers = {"User-Agent": USER_AGENT, **(extra_headers or {})}

    # ---- pace ---------------------------------------------------------------------------------
    def pace(self, host: str) -> None:
        self.stamp_dir.mkdir(parents=True, exist_ok=True)
        path = self.stamp_dir / f"{host.lower()}.stamp"
        with open(path, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                try:
                    last = float(f.read().strip() or 0)
                except ValueError:
                    last = 0.0
                wait = last + spacing_for(host) - self.now()
                if wait > 0:
                    self.sleep(wait)
                f.seek(0)
                f.truncate()
                f.write(f"{self.now():.6f}")
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    # ---- requests -----------------------------------------------------------------------------
    def _open(self, url: str, headers: dict | None = None):
        """Follow redirects and retry 429 / 5xx. Returns ``(status, headers, chunks, final_url)``."""
        hdrs = {**self.headers, **(headers or {})}
        for attempt in range(TRIES):
            cur = url
            for _ in range(MAX_REDIRECTS + 1):
                p = urllib.parse.urlsplit(cur)
                if p.scheme not in ("http", "https") or not p.hostname:
                    raise NetError(f"bad_url: {cur}")
                self.pace(p.hostname)
                status, rh, chunks = self.transport(cur, hdrs)
                rh = {k.lower(): v for k, v in (rh or {}).items()}
                if status in (301, 302, 303, 307, 308) and rh.get("location"):
                    _close(chunks)
                    cur = urllib.parse.urljoin(cur, rh["location"])
                    continue
                break
            else:
                raise NetError("too_many_redirects")
            if status == 429 or 500 <= status < 600:
                _close(chunks)
                ra = rh.get("retry-after")
                try:
                    wait = min(float(ra), RETRY_AFTER_CAP) if ra is not None else BACKOFF[attempt]
                except ValueError:
                    wait = BACKOFF[attempt]
                self.sleep(max(wait, 0.0))
                continue
            return status, rh, chunks, cur
        raise NetError(f"http_{status}")

    def get(self, url: str, headers: dict | None = None) -> tuple[int, dict, bytes]:
        status, rh, chunks, _ = self._open(url, headers)
        return status, rh, b"".join(chunks)

    def download(self, url: str, dest_part: Path, max_bytes: int,
                 headers: dict | None = None) -> tuple[int | str, int]:
        """Stream a 200 body to ``dest_part``. Returns ``(status, n_bytes)``; status is the string
        ``"too_large"`` (and no file is left) when the body exceeds ``max_bytes``. A non-200
        answer writes no file."""
        dest_part = Path(dest_part)
        status, rh, chunks, _ = self._open(url, headers)
        if status != 200:
            n = 0
            for b in chunks:  # drain a small error body
                n += len(b)
                if n > (1 << 20):
                    break
            _close(chunks)
            return status, 0
        try:
            if int(rh.get("content-length") or 0) > max_bytes:
                _close(chunks)
                return "too_large", 0
        except ValueError:
            pass
        n = 0
        try:
            with open(dest_part, "wb") as f:
                for b in chunks:
                    n += len(b)
                    if n > max_bytes:
                        break
                    f.write(b)
        except BaseException:
            dest_part.unlink(missing_ok=True)
            raise
        finally:
            _close(chunks)
        if n > max_bytes:
            dest_part.unlink(missing_ok=True)
            return "too_large", n
        return 200, n
