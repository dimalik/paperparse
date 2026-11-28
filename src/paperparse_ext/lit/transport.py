"""The one transport for provider traffic and open-access downloads (PKG-20261128-187; ported from the
PKG-156 branch). Named ``transport``, not ``http``: a module may not shadow a stdlib name.

``Client(provider, catalog, state, transport=None, clock=time, credentials=None, fresh=False)``;
providers ``s2``, ``openalex``, ``unpaywall`` (JSON APIs, ``get``) and ``arxiv``, ``acl``, ``download``
(PDF downloads, ``stream``). ``catalog`` is the session corpus's ``lit`` catalog (provider cache and
usage); ``state`` a ``ProviderState`` over ``provider-state.json``.

- **Spacing** (seconds between two requests, across processes: ``provider-state.json`` is read,
  updated and replaced under ``flock``): S2 1.1 with a key, 3.0 without; OpenAlex 0.2; Unpaywall 1.0;
  downloads per host — ``arxiv.org`` 3.0, every other host 1.0.
- **Semantic Scholar auth.** Keyless works. A keyed request answered 429 is re-sent once without the key
  and the key is blocked for ``S2_KEY_BLOCK_S`` (stored in the state); while it is blocked every S2
  request is keyless. ``auth``: ``key`` | ``keyless`` | ``keyless_after_429``.
- **Retries.** 429, 5xx and network errors (``OSError``, ``http.client.HTTPException``) are retried:
  ``TRIES`` tries; ``Retry-After`` is honoured, else 2, 4 s. The sleeps of one command share one
  ``WaitBudget`` (60 s): a ``Retry-After`` beyond what is left is not waited — ``retry_at`` is stored
  and the call raises ``ProviderWaiting``; no later command sends to that provider (or download host)
  before ``retry_at``. A backoff beyond the budget raises ``ProviderDegraded``. Every 429 that carries
  ``Retry-After`` stores ``retry_at`` (also on the last try); a 429 without it on the last try stores a
  ``COOLDOWN_429`` (120 s) cooldown.
- **Cache** (``provider_cache``): key = sha256 of method, URL, sorted parameters and body with every
  credential and the e-mail removed. Only status 200 is cached (TTL by kind: ``search`` 7 d, ``lookup``
  30 d, ``citing`` 7 d); HTTP 400 is negative-cached for 1 day (a repeat returns the same 400 without a
  request); 404, 403 and every other status are never cached. ``fresh`` skips reading.
- **OpenAlex allowance** per UTC day: $0.10 without a key, $1.00 with ``OPENALEX_API_KEY`` (``cap_usd``);
  a call whose estimate would pass ``ALLOWANCE_STOP`` (80 %) of it is not sent (``AllowanceExhausted``).
  A 200 adds its estimate, or the ``x-ratelimit-cost-usd`` header when it is a finite number in 0..1.
  The usage is counted in the catalog the client is given — the session corpus's — so the allowance is
  per session-corpus directory (``$PAPERPARSE_SESSION_CORPUS``), not per machine.
- **API responses**: a redirect is followed only within the same origin (scheme, host, port); any other
  is refused (the 3xx comes back as that status: ``failed: 30x``), so no credential header or parameter
  ever reaches a second host and https is never downgraded; bodies are read up to ``MAX_API_BYTES``.
- **Credentials**: the S2 key only as header ``x-api-key`` to ``api.semanticscholar.org``; the OpenAlex key
  only as parameter ``api_key`` to ``api.openalex.org``; the e-mail only as parameter ``email`` to
  ``api.unpaywall.org``. None is stored in the cache, the state, or any exception text (scrubbed);
  ``repr`` shows presence only. No ``mailto``, no contact detail in the user agent.
- **Downloads** (``stream(url, max_bytes)``): ``http`` / ``https`` only, no user-info in the URL, no
  cookie, no credential; redirects followed by the client itself (at most ``MAX_REDIRECTS``); a host on
  ``SHADOW_HOSTS`` (label prefixes) or one whose resolved address is not global (loopback, private,
  link-local, NAT64 ``64:ff9b::/96``, 6to4, …; v4-mapped addresses unmapped first) is refused before any
  connection, and the connection goes to the vetted address. An unparsable URL is ``bad_url``; an
  https → http redirect is ``downgrade``. Reading stops after ``max_bytes`` + 1 bytes; one ``stream``
  call (all hops and retries) ends at ``DOWNLOAD_DEADLINE``.

A JSON transport is ``(method, url, headers, body | None, timeout) -> (status, headers, body_bytes)``
with lower-case header names; it raises ``OSError`` on a network failure. A download transport is
``(url, headers, timeout, max_bytes, address) -> (status, headers, body_bytes)``.
"""

from __future__ import annotations

import fcntl
import hashlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

__all__ = ["vet_url", "url_ok", "MAX_API_BYTES", "COOLDOWN_429", "DOWNLOAD_DEADLINE", "Client", "Response", "Download", "ProviderError", "ProviderDegraded", "ProviderUnavailable",
           "ProviderWaiting", "AllowanceExhausted", "DownloadRefused", "ProviderState", "WaitBudget",
           "http_transport", "download_transport", "resolve_host", "SPACING", "TTL", "USER_AGENT", "allowance_cap",
           "utc_day", "S2_HOST", "OPENALEX_HOST", "UNPAYWALL_HOST", "SHADOW_HOSTS", "status_text", "PROVIDERS",
           "MAX_WAIT_S", "S2_KEY_BLOCK_S", "host_spacing"]

USER_AGENT = "paperparse-lit/0.1"
S2_HOST = "api.semanticscholar.org"
OPENALEX_HOST = "api.openalex.org"
UNPAYWALL_HOST = "api.unpaywall.org"
API_PROVIDERS = ("s2", "openalex", "unpaywall")
DOWNLOAD_PROVIDERS = ("arxiv", "acl", "download")
PROVIDERS = API_PROVIDERS + DOWNLOAD_PROVIDERS
SPACING = {"s2": 1.1, "s2_keyless": 3.0, "openalex": 0.2, "unpaywall": 1.0, "arxiv": 3.0, "acl": 1.0,
           "download": 1.0}
DAY = 86400.0
TTL = {"search": 7 * DAY, "lookup": 30 * DAY, "citing": 7 * DAY}
NEGATIVE_TTL = DAY  # HTTP 400 only
TRIES = 3
BACKOFF = (2.0, 4.0, 8.0)
MAX_RETRY_AFTER = 600.0
MAX_WAIT_S = 60.0     # one command never sleeps more than this in total on retries
MAX_RETRY_AT = DAY    # a stored retry_at is at most this far ahead
S2_KEY_BLOCK_S = 3600.0
ALLOWANCE_USD = {True: 1.00, False: 0.10}  # OpenAlex daily allowance with / without a key
ALLOWANCE_STOP = 0.8
TIMEOUT = 30.0
DOWNLOAD_TIMEOUT = 120.0
DOWNLOAD_DEADLINE = 300.0
MAX_REDIRECTS = 5
MAX_API_BYTES = 20 * 1024 * 1024
COOLDOWN_429 = 120.0
SHADOW_HOSTS = ("sci-hub", "scihub", "libgen", "z-lib", "zlibrary", "annas-archive")
_NOT_PUBLIC_V6 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"),
                  ipaddress.ip_network("2002::/16"))
_CRED = {"s2": "S2_API_KEY", "openalex": "OPENALEX_API_KEY", "unpaywall": "UNPAYWALL_EMAIL"}
_HOST = {"s2": S2_HOST, "openalex": OPENALEX_HOST, "unpaywall": UNPAYWALL_HOST}
_SECRET_PARAMS = frozenset({"api_key", "email", "mailto"})
_SECRET_HEADERS = frozenset({"x-api-key", "authorization", "cookie"})
_LOCAL = threading.Lock()

Transport = Callable[[str, str, dict, "bytes | None", float], "tuple[int, dict, bytes]"]


class ProviderError(Exception):
    """A provider call that failed in a way a retry does not fix (for example HTTP 400)."""

    def __init__(self, provider: str, status, message: str = ""):
        self.provider, self.status = provider, status
        super().__init__(f"{provider}: {status}{': ' + message if message else ''}")


class ProviderDegraded(ProviderError):
    """429 / 5xx / network failure after all tries (or a backoff beyond the wait budget)."""


class ProviderUnavailable(ProviderError):
    """The provider cannot be used at all (``no_email``)."""


class ProviderWaiting(ProviderError):
    """The provider asked to wait longer than this command may; nothing is sent before ``until``."""

    def __init__(self, provider: str, until: float):
        self.until = until
        super().__init__(provider, "waiting", f"until {_iso(until)}")


class AllowanceExhausted(ProviderError):
    def __init__(self, provider: str, used: float, cap: float):
        self.used, self.cap = used, cap
        super().__init__(provider, "allowance_exhausted", f"used {used:.4f} of {cap:.4f} USD today")


class DownloadRefused(ProviderError):
    """A download URL the client refuses before (or instead of) connecting: ``bad_scheme``,
    ``userinfo``, ``shadow_host``, ``not_public_address``, ``unresolvable``, ``too_many_redirects``."""

    def __init__(self, provider: str, reason: str, host: str | None = None):
        self.reason, self.host = reason, host
        super().__init__(provider, reason, host or "")


@dataclass
class Response:
    status: int
    body: object  # parsed JSON (None when the body is not JSON)
    headers: dict
    cached: bool = False


@dataclass
class Download:
    status: int
    body: bytes
    headers: dict
    url: str          # the final URL (after redirects)
    truncated: bool   # more than max_bytes were offered


def status_text(e: ProviderError) -> str:
    """How a failed source is named in command output: ``allowance_exhausted``, ``waiting_until: <iso>``,
    ``degraded: <status>``, ``failed: <status>``."""
    if isinstance(e, AllowanceExhausted):
        return "allowance_exhausted"
    if isinstance(e, ProviderWaiting):
        return f"waiting_until: {_iso(e.until)}"
    if isinstance(e, ProviderDegraded):
        return f"degraded: {e.status}"
    return f"failed: {e.status}"


def utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _iso_us(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _ts(iso: str | None) -> float | None:
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() if iso else None
    except ValueError:
        return None


def allowance_cap(has_key: bool) -> float:
    """The daily OpenAlex allowance in USD ($1.00 with a key, else $0.10); calls stop at 80 % of it."""
    return ALLOWANCE_USD[bool(has_key)]


def _cost_header(headers: dict) -> float | None:
    """The provider's cost of the call, when it is a finite number in 0..1 (else the estimate is used)."""
    import math
    try:
        v = headers.get("x-ratelimit-cost-usd")
        f = float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return f if f is not None and math.isfinite(f) and 0.0 <= f <= 1.0 else None


def _retry_after(headers: dict) -> float | None:
    try:
        v = float(headers.get("retry-after"))
        return v if v >= 0 else None
    except (TypeError, ValueError):
        return None


def host_spacing(host: str) -> float:
    h = (host or "").lower()
    return SPACING["arxiv"] if h == "arxiv.org" or h.endswith(".arxiv.org") else SPACING["download"]


# --- shared state ---------------------------------------------------------------------------------

class WaitBudget:
    """The seconds one command may still sleep on retries (shared by all its clients)."""

    def __init__(self, total: float = MAX_WAIT_S):
        self.left = float(total)

    def take(self, s: float) -> None:
        self.left = max(0.0, self.left - s)


class ProviderState:
    """``provider-state.json``: ``{slot: {last_request_at, retry_at, s2_key_blocked_until}}`` (epoch
    seconds); a slot is a provider or ``host:<name>`` for downloads. Every change is a read-modify-write
    under ``flock`` on ``<file>.lock`` with an atomic replace. No credential is ever stored."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> dict:
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}

    @contextmanager
    def locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCAL, open(self.path.with_name(self.path.name + ".lock"), "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                d = self.read()
                before = json.dumps(d, sort_keys=True)
                yield d
                if json.dumps(d, sort_keys=True) != before:
                    tmp = self.path.with_name(f".{self.path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(d, f, sort_keys=True, indent=1)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp, self.path)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def slot(self, name: str) -> dict:
        v = self.read().get(name)
        return v if isinstance(v, dict) else {}


# --- real transports ------------------------------------------------------------------------------

def _origin(url: str):
    u = urllib.parse.urlsplit(url)
    return u.scheme, (u.hostname or "").lower(), u.port or (443 if u.scheme == "https" else 80)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only within the same origin (scheme, host and port: so never a downgrade and
    never another host, and a credential header or parameter stays with its own host); any other 3xx
    comes back to the caller as an ``HTTPError`` with its status."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            same = _origin(req.full_url) == _origin(urllib.parse.urljoin(req.full_url, newurl))
        except ValueError:
            same = False
        return super().redirect_request(req, fp, code, msg, headers, newurl) if same else None


_OPENER = urllib.request.build_opener(_NoRedirect())


def http_transport(method: str, url: str, headers: dict, body: bytes | None, timeout: float = TIMEOUT
                   ) -> tuple[int, dict, bytes]:
    """The JSON API transport (standard library; its own opener refuses redirects, so a credential never
    follows one; at most ``MAX_API_BYTES`` + 1 bytes are read; ``HTTPException`` is raised as ``OSError``)."""
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read(MAX_API_BYTES + 1)
    except urllib.error.HTTPError as e:
        try:
            data = e.read(MAX_API_BYTES + 1) or b""
        except (OSError, http.client.HTTPException, AttributeError):
            data = b""
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, data
    except http.client.HTTPException as e:
        raise OSError(f"{type(e).__name__}: {e}") from None


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host, port, address, **kw):
        super().__init__(host, port, **kw)
        self._address = address

    def connect(self):
        sock = socket.create_connection((self._address, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, host, port, address, **kw):
        super().__init__(host, port, **kw)
        self._address = address

    def connect(self):
        self.sock = socket.create_connection((self._address, self.port), self.timeout)


def download_transport(url: str, headers: dict, timeout: float, max_bytes: int, address: str
                       ) -> tuple[int, dict, bytes]:
    """One GET to ``address`` (already vetted) for ``url``'s host: no proxy, no redirect handling, no
    cookie jar; at most ``max_bytes`` + 1 bytes are read."""
    u = urllib.parse.urlsplit(url)
    port = u.port or (443 if u.scheme == "https" else 80)
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    if u.scheme == "https":
        conn = _PinnedHTTPS(u.hostname, port, address, timeout=timeout, context=ssl.create_default_context())
    else:
        conn = _PinnedHTTP(u.hostname, port, address, timeout=timeout)
    end = time.monotonic() + timeout
    try:
        conn.request("GET", path, headers=headers)
        r = conn.getresponse()
        chunks, n = [], 0
        while n <= max_bytes:
            if time.monotonic() > end:
                raise OSError("download deadline passed")
            c = r.read(min(1 << 16, max_bytes + 1 - n))
            if not c:
                break
            chunks.append(c)
            n += len(c)
        return r.status, {k.lower(): v for k, v in r.getheaders()}, b"".join(chunks)
    except http.client.HTTPException as e:
        raise OSError(f"{type(e).__name__}: {e}") from None
    finally:
        conn.close()


def resolve_host(host: str, port: int) -> list[str]:
    try:
        return [ipaddress.ip_address(host).compressed]
    except ValueError:
        pass
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return list(dict.fromkeys(i[4][0] for i in infos))


def _is_public(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif any(ip in n for n in _NOT_PUBLIC_V6):
            return False
    return bool(ip.is_global) and not ip.is_multicast


def _shadow(host: str) -> bool:
    return any(label.startswith(p) for label in host.lower().rstrip(".").split(".") for p in SHADOW_HOSTS)


_HOST_RE = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*\.?")


def vet_url(url) -> tuple[str, str, int, str]:
    """``(scheme, host, port, url)`` of a download URL (``url`` stripped once, the form to request), or
    ``ValueError(reason)``: ``bad_url`` (unparsable, no or malformed host, bad port), ``bad_scheme``,
    ``userinfo``, ``shadow_host``."""
    if not isinstance(url, str):
        raise ValueError("bad_url")
    url = url.strip()
    if not url or any(c.isspace() for c in url):
        raise ValueError("bad_url")
    try:
        u = urllib.parse.urlsplit(url)
        host = (u.hostname or "").lower()
        port = u.port
    except ValueError:
        raise ValueError("bad_url") from None
    if u.scheme not in ("http", "https"):
        raise ValueError("bad_scheme")
    if u.username is not None or u.password is not None or "@" in (u.netloc or ""):
        raise ValueError("userinfo")
    if not host:
        raise ValueError("bad_url")
    if "[" in u.netloc:
        try:
            ipaddress.IPv6Address(host.split("%", 1)[0])
        except ValueError:
            raise ValueError("bad_url") from None
    elif not host.isascii() or not _HOST_RE.fullmatch(host):
        raise ValueError("bad_url")
    if _shadow(host):
        raise ValueError("shadow_host")
    return u.scheme, host, port or (443 if u.scheme == "https" else 80), url


def url_ok(url) -> bool:
    """Would ``stream`` try this URL at all (before resolving it)?"""
    try:
        vet_url(url)
        return True
    except ValueError:
        return False


# --- the client -----------------------------------------------------------------------------------

class Client:
    def __init__(self, provider: str, catalog, state: ProviderState, transport=None, clock=time,
                 credentials=None, fresh: bool = False, tries: int = TRIES, budget: WaitBudget | None = None,
                 resolver=None):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        self.provider = provider
        self.catalog = catalog
        self.state = state
        self._transport = transport
        self.clock = clock
        self.fresh = fresh
        self.tries = max(1, int(tries))
        self.budget = budget if budget is not None else WaitBudget()
        self._resolver = resolver or resolve_host
        name = _CRED.get(provider)
        self._secret = ((credentials.get(name) if credentials is not None and name else None) or None)
        self._all_secrets = [v for v in ((credentials.get(n) if credentials is not None else None)
                                         for n in _CRED.values()) if v]
        self.requests = 0
        self.cached = 0
        self.auth = None
        if provider == "s2":
            self.auth = "keyless" if not self._secret else ("keyless_after_429" if self._key_blocked() else "key")

    def __repr__(self) -> str:  # never show the credential
        return f"Client(provider={self.provider!r}, credential={self._secret is not None})"

    __str__ = __repr__

    @property
    def has_key(self) -> bool:
        return self._secret is not None

    # allowance
    def today(self) -> str:
        return utc_day(self.clock.time())

    def usage_today(self) -> dict:
        return self.catalog.usage(self.provider, self.today())

    def cap_usd(self) -> float | None:
        return allowance_cap(self.has_key) if self.provider == "openalex" else None

    def _scrub(self, text: str) -> str:
        for s in self._all_secrets:
            for v in {s, urllib.parse.quote(s, safe=""), urllib.parse.quote_plus(s), urllib.parse.quote(s)}:
                text = text.replace(v, "***")
        return text

    def _key_blocked(self) -> bool:
        until = self.state.slot("s2").get("s2_key_blocked_until")
        return isinstance(until, (int, float)) and self.clock.time() < until

    # spacing, waiting
    def _check_retry_at(self, slot: str) -> None:
        until = self.state.slot(slot).get("retry_at")
        if isinstance(until, (int, float)) and self.clock.time() < until:
            raise ProviderWaiting(self.provider, until)

    def _space(self, slot: str, spacing: float) -> None:
        with self.state.locked() as d:
            e = d.setdefault(slot, {})
            last = e.get("last_request_at")
            now = self.clock.time()
            if isinstance(last, (int, float)):
                wait = min(last + spacing - now, spacing)  # a clock that moved back never sleeps longer
                if wait > 0:
                    self.clock.sleep(wait)
                    now = self.clock.time()
            e["last_request_at"] = round(now, 6)

    def _last_try(self, slot: str, status, rh: dict, err: str):
        """The error after the last try; a 429 stores ``retry_at`` (its ``Retry-After``, else
        ``COOLDOWN_429``) so the next command does not ask again at once."""
        if status == 429:
            ra = _retry_after(rh)
            wait = min(ra, MAX_RETRY_AT) if ra is not None else COOLDOWN_429
            self._set(slot, retry_at=round(self.clock.time() + wait, 6))
        return ProviderDegraded(self.provider, status, err)

    def _set(self, slot: str, **fields) -> None:
        with self.state.locked() as d:
            d.setdefault(slot, {}).update(fields)

    def _retry_wait(self, slot: str, attempt: int, rh: dict, status) -> None:
        """Sleep before the next try, or raise when the wait does not fit this command's budget."""
        ra = _retry_after(rh)
        if ra is not None:
            ra = min(ra, MAX_RETRY_AT)
            until = self.clock.time() + ra
            if status == 429 or ra > min(self.budget.left, MAX_RETRY_AFTER):
                self._set(slot, retry_at=round(until, 6))
            if ra > min(self.budget.left, MAX_RETRY_AFTER):
                raise ProviderWaiting(self.provider, until)
            self.clock.sleep(ra)
            self.budget.take(ra)
            return
        b = BACKOFF[min(attempt, len(BACKOFF) - 1)]
        if b > self.budget.left:
            raise ProviderDegraded(self.provider, status, "retry budget used up")
        self.clock.sleep(b)
        self.budget.take(b)

    # JSON requests
    def get(self, url: str, params: dict | None = None, headers: dict | None = None, kind: str = "lookup",
            cost_units: float = 0.0) -> Response:
        if self.provider not in API_PROVIDERS:
            raise ValueError(f"{self.provider} is a download client (use stream)")
        if kind not in TTL:
            raise ValueError(f"unknown kind {kind!r}")
        params = {k: str(v) for k, v in (params or {}).items() if v is not None and k not in _SECRET_PARAMS}
        headers = {k: v for k, v in (headers or {}).items() if k.lower() not in _SECRET_HEADERS}
        request = json.dumps({"method": "GET", "url": url, "params": sorted(params.items()), "body": None},
                             sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()
        now = self.clock.time()
        if not self.fresh:
            hit = self.catalog.cache_get(self.provider, key)
            t = _ts(hit["fetched_at"]) if hit else None
            if hit and t is not None:
                if hit["status"] == 200 and now - t < TTL[kind]:
                    self.cached += 1
                    return Response(200, json.loads(hit["body"]), {}, cached=True)
                if hit["status"] == 400 and now - t < NEGATIVE_TTL:
                    self.cached += 1
                    return Response(400, None, {}, cached=True)
        host = urllib.parse.urlsplit(url).hostname or ""
        if self.provider == "unpaywall" and not self._secret:
            raise ProviderUnavailable(self.provider, "no_email")
        if self.provider == "openalex" and cost_units > 0:
            used = self.usage_today()["cost_units"]
            cap = allowance_cap(self.has_key)
            if used + cost_units > cap * ALLOWANCE_STOP + 1e-12:
                raise AllowanceExhausted(self.provider, used, cap)
        slot = self.provider
        self._check_retry_at(slot)
        keyed = bool(self._secret) and host == _HOST[self.provider] and \
            not (self.provider == "s2" and self._key_blocked())
        transport = self._transport or http_transport
        attempt = 0
        while True:
            send_params = dict(params)
            send_headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **headers}
            if keyed and self.provider == "openalex":
                send_params["api_key"] = self._secret
            if keyed and self.provider == "unpaywall":
                send_params["email"] = self._secret
            if keyed and self.provider == "s2":
                send_headers["x-api-key"] = self._secret
            full = url + ("?" + urllib.parse.urlencode(send_params) if send_params else "")
            spacing = SPACING[self.provider]
            if self.provider == "s2" and not keyed:
                spacing = SPACING["s2_keyless"]
            self._space(slot, spacing)
            err = ""
            try:
                status, rh, raw = transport("GET", full, send_headers, None, TIMEOUT)
                rh = {str(k).lower(): v for k, v in (rh or {}).items()}
            except (OSError, http.client.HTTPException) as e:
                status, rh, raw = "network", {}, b""
                err = self._scrub(f"{type(e).__name__}: {e}")
            self.requests += 1
            cost = _cost_header(rh)
            if cost is None:
                cost = cost_units if status == 200 else 0.0
            self.catalog.add_usage(self.provider, utc_day(self.clock.time()), 1, cost)
            if status == 429 and keyed and self.provider == "s2":
                self._set("s2", s2_key_blocked_until=round(self.clock.time() + S2_KEY_BLOCK_S, 6))
                keyed = False
                self.auth = "keyless_after_429"
                continue  # the same request once more, without the key
            if status == "network" or status == 429 or (isinstance(status, int) and status >= 500):
                attempt += 1
                if attempt >= self.tries:
                    raise self._last_try(slot, status, rh, err)
                self._retry_wait(slot, attempt - 1, rh, status)
                self._check_retry_at(slot)
                continue
            break
        if raw and len(raw) > MAX_API_BYTES:
            raise ProviderError(self.provider, "response_too_large", f"more than {MAX_API_BYTES} bytes")
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except (UnicodeDecodeError, ValueError):
            parsed = None
        stamp = _iso_us(self.clock.time())
        if status == 200:
            if parsed is None:
                raise ProviderError(self.provider, 200, "response is not JSON")
            self.catalog.cache_put(self.provider, key, request, 200, json.dumps(parsed, ensure_ascii=False), stamp)
        elif status == 400:
            self.catalog.cache_put(self.provider, key, request, 400, "", stamp)
        return Response(int(status), parsed, rh, cached=False)

    # downloads
    def stream(self, url: str, max_bytes: int) -> Download:
        """GET a document: redirects followed here (at most ``MAX_REDIRECTS``), every hop vetted (scheme,
        user-info, shadow hosts, global address). Raises ``DownloadRefused``, ``ProviderWaiting``,
        ``ProviderDegraded``."""
        if self.provider not in DOWNLOAD_PROVIDERS:
            raise ValueError(f"{self.provider} is an API client (use get)")
        transport = self._transport or download_transport
        deadline = self.clock.monotonic() + DOWNLOAD_DEADLINE
        prev_scheme = None
        for _hop in range(MAX_REDIRECTS + 1):
            try:
                scheme, host, port, url = vet_url(url)
            except ValueError as e:
                raise DownloadRefused(self.provider, str(e), None) from None
            if prev_scheme == "https" and scheme == "http":
                raise DownloadRefused(self.provider, "downgrade", host)
            prev_scheme = scheme
            try:
                addrs = self._resolver(host, port)
            except (OSError, UnicodeError):
                raise DownloadRefused(self.provider, "unresolvable", host) from None
            if not addrs or not all(_is_public(a) for a in addrs):
                raise DownloadRefused(self.provider, "not_public_address", host)
            slot = f"host:{host}"
            self._check_retry_at(slot)
            attempt = 0
            while True:
                self._space(slot, host_spacing(host))
                left = deadline - self.clock.monotonic()
                if left <= 0:
                    raise DownloadRefused(self.provider, "deadline", host)
                err = ""
                try:
                    status, rh, raw = transport(url, {"User-Agent": USER_AGENT, "Accept": "application/pdf, */*"},
                                                min(DOWNLOAD_TIMEOUT, left), int(max_bytes), addrs[0])
                    rh = {str(k).lower(): v for k, v in (rh or {}).items()}
                except (OSError, http.client.HTTPException) as e:
                    status, rh, raw = "network", {}, b""
                    err = self._scrub(f"{type(e).__name__}: {e}")
                self.requests += 1
                self.catalog.add_usage(self.provider, utc_day(self.clock.time()), 1, 0.0)
                if status == "network" or status == 429 or (isinstance(status, int) and status >= 500):
                    attempt += 1
                    if attempt >= self.tries:
                        raise self._last_try(slot, status, rh, err)
                    self._retry_wait(slot, attempt - 1, rh, status)
                    continue
                break
            if status in (301, 302, 303, 307, 308):
                loc = rh.get("location")
                if not loc:
                    return Download(int(status), b"", rh, url, False)
                url = urllib.parse.urljoin(url, loc)
                continue
            raw = raw or b""
            return Download(int(status), raw[:int(max_bytes)], rh, url, len(raw) > int(max_bytes))
        raise DownloadRefused(self.provider, "too_many_redirects", None)
