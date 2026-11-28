"""The one transport for provider traffic and open-access downloads (PKG-20261128-187; ported from the
PKG-156 branch). Named ``transport``, not ``http``: a module may not shadow a stdlib name.

``Client(provider, catalog, state, transport=None, clock=time, credentials=None, fresh=False)``;
providers ``s2``, ``openalex``, ``unpaywall`` (JSON APIs, ``get``) and ``arxiv``, ``acl``, ``download``
(PDF downloads, ``stream``). ``catalog`` is the session corpus's ``lit`` catalog (provider cache and
usage); ``state`` a ``ProviderState`` over ``provider-state.json``.

- **Spacing** (seconds between two requests, across processes: ``provider-state.json`` is read,
  updated and replaced under ``flock``): S2 1.1 with a key, 3.0 without — one slot for every S2 endpoint
  (the keyed limit is 1 rps over all endpoints together); OpenAlex 0.05 with a key (30 rps), 0.12 without
  (10 rps); Unpaywall 1.0; downloads per host — ``arxiv.org`` 3.0, every other host 1.0.
- **Semantic Scholar auth.** Keyless works. A keyed request answered 429 keeps the key and backs off (below);
  there is no keyless fallback after a 429 and no stored key block. Only a 403 to a keyed request (a key
  S2 refuses) re-sends that request without the key, and the rest of the command stays keyless
  (``notes`` says so; the session commands copy it into ``degraded``). ``auth``: ``key`` | ``keyless`` |
  ``keyless_after_403``.
- **Retries.** 429, 5xx and network errors (``OSError``, ``http.client.HTTPException``) are retried.
  ``Retry-After`` is honoured (all providers). Without it: S2 jittered exponential backoff
  ``S2_BACKOFF`` (1, 2, 4, 8, 16 s, each × 1..1.25), each wait capped by what is left of the command's
  wait budget — ``S2_TRIES_KEY`` (6) tries with a key, ``S2_TRIES_KEYLESS`` (5) without; every other
  provider ``TRIES`` (3) tries with 2, 4 s (a backoff beyond the budget raises ``ProviderDegraded``).
  The sleeps of one command share one ``WaitBudget`` (60 s): a ``Retry-After`` beyond what is left is not
  waited — ``retry_at`` is stored and the call raises ``ProviderWaiting``; no later command sends to that
  provider (or download host) before ``retry_at``. Every 429 that carries ``Retry-After`` stores
  ``retry_at`` (also on the last try); a 429 without it on the last try stores a ``COOLDOWN_429`` (120 s)
  cooldown.
- **OpenAlex 429 bodies.** ``reason: daily_budget`` → nothing is retried: ``retry_at`` = now +
  ``X-RateLimit-Reset`` (else the next UTC midnight) with ``retry_reason: daily_budget``, and the call (and
  every later one before ``retry_at``) raises ``AllowanceExhausted``. Every other reason
  (``requests_per_second``, ``broad_boolean_query``, ``wide_or_filter``, ``semantic_search``) is a
  per-second limit: ``Retry-After`` is honoured and the request retried.
- **Cache** (``provider_cache``): key = sha256 of method, URL, sorted parameters and the body's sha256 (POST)
  with every credential and the e-mail removed. Only status 200 is cached (TTL by kind: ``search`` 7 d,
  ``lookup`` 30 d, ``citing`` 7 d); HTTP 400 is negative-cached for 1 day (a repeat returns the same 400
  without a request); 404, 403 and every other status are never cached. ``fresh`` skips reading.
- **OpenAlex allowance.** The server's view wins: after every OpenAlex response ``X-RateLimit-Limit`` and
  ``X-RateLimit-Remaining`` are stored in the state (``openalex.budget``: limit, remaining, unit, UTC day,
  keyed, ``reset_at`` from ``X-RateLimit-Reset``). The unit is detected by comparing Limit with the known
  allowance (``allowance_cap``): Limit / cap ≥ ``OA_CREDITS_RATIO`` → credits (1 credit = ``CREDIT_USD``),
  0.1..10 → USD, anything else (for example a per-second limit) → the headers are not used; the detected
  unit is stored (``openalex.budget_unit``). A paid call (estimate > 0) is not sent when the stored
  snapshot (same UTC day, same auth, before ``reset_at``) says Remaining − estimate < ``OA_BUDGET_STOP``
  (20 %) of Limit (``AllowanceExhausted``). Only without a snapshot the local estimate applies: $0.10 per UTC
  day without a key, $1.00 with ``OPENALEX_API_KEY``, a call whose estimate would pass ``ALLOWANCE_STOP``
  (80 %) is not sent; the usage is counted in the catalog the client is given (per session-corpus
  directory). A 200 adds ``X-RateLimit-Credits-Used`` in USD (converted with the detected unit) when it
  is a finite number in 0..1 USD, else its estimate. ``rate_limit_sync=True``: before the first paid call
  of the client (one command) one free ``GET /rate-limit`` (one try, never cached, failures ignored)
  refreshes the snapshot from its headers (its body is not read). ``allowance()`` → ``{used_usd, cap_usd,
  from: server | estimate, unit}``.
- **API responses**: a redirect is followed only within the same origin (scheme, host, port); any other
  is refused (the 3xx comes back as that status: ``failed: 30x``), so no credential header or parameter
  ever reaches a second host and https is never downgraded; bodies are read up to ``MAX_API_BYTES``.
- **Credentials**: the S2 key only as header ``x-api-key`` to ``api.semanticscholar.org``; the OpenAlex key
  only as header ``Authorization: Bearer`` to ``api.openalex.org``; the e-mail only as parameter ``email`` to
  ``api.unpaywall.org``. None is stored in the cache, the state, or any exception text (scrubbed);
  ``repr`` shows presence only. No ``mailto``, no contact detail in the user agent.
- **Downloads** (``stream(url, max_bytes)``): ``http`` / ``https`` only, no user-info in the URL, no
  cookie, no credential; redirects followed by the client itself (at most ``MAX_REDIRECTS``); a host on
  ``SHADOW_HOSTS`` (label prefixes) or one whose resolved address is not global (loopback, private,
  link-local, NAT64 ``64:ff9b::/96``, 6to4, …; v4-mapped addresses unmapped first) is refused before any
  connection, and the connection goes to the vetted address. An unparsable URL is ``bad_url``; an
  https → http redirect is ``downgrade``. Reading stops after ``max_bytes`` + 1 bytes; one ``stream``
  call (all hops and retries) ends at ``DOWNLOAD_DEADLINE``.

``get(url, params, …)`` and ``post(url, params, json_body, …)`` (POST: the JSON body with
``Content-Type: application/json``; the same opener and redirect rule).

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
import math
import os
import random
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
           "MAX_WAIT_S", "host_spacing", "S2_BACKOFF", "S2_TRIES_KEY", "S2_TRIES_KEYLESS", "OA_BUDGET_STOP",
           "CREDIT_USD", "OA_CREDITS_RATIO", "OPENALEX_RATE_LIMIT", "next_utc_midnight"]

USER_AGENT = "paperparse-lit/0.1"
S2_HOST = "api.semanticscholar.org"
OPENALEX_HOST = "api.openalex.org"
UNPAYWALL_HOST = "api.unpaywall.org"
API_PROVIDERS = ("s2", "openalex", "unpaywall")
DOWNLOAD_PROVIDERS = ("arxiv", "acl", "download")
PROVIDERS = API_PROVIDERS + DOWNLOAD_PROVIDERS
SPACING = {"s2": 1.1, "s2_keyless": 3.0, "openalex": 0.05, "openalex_keyless": 0.12, "unpaywall": 1.0,
           "arxiv": 3.0, "acl": 1.0, "download": 1.0}
DAY = 86400.0
TTL = {"search": 7 * DAY, "lookup": 30 * DAY, "citing": 7 * DAY}
NEGATIVE_TTL = DAY  # HTTP 400 only
TRIES = 3
BACKOFF = (2.0, 4.0, 8.0)
MAX_RETRY_AFTER = 600.0
MAX_WAIT_S = 60.0     # one command never sleeps more than this in total on retries
MAX_RETRY_AT = DAY    # a stored retry_at is at most this far ahead
S2_BACKOFF = (1.0, 2.0, 4.0, 8.0, 16.0)  # jittered (× 1..1.25), each capped by the wait budget left
S2_JITTER = 0.25
S2_TRIES_KEY = 6       # the first send and one per S2_BACKOFF step
S2_TRIES_KEYLESS = 5
OA_BUDGET_STOP = 0.2   # a paid OpenAlex call is not sent when Remaining − estimate < 20 % of Limit
CREDIT_USD = 0.00001   # one OpenAlex credit
OA_CREDITS_RATIO = 1000.0  # Limit / allowance cap at or above this: the headers count credits
OA_USD_RATIO = (0.1, 10.0)  # Limit / allowance cap in this range: the headers count USD
OPENALEX_RATE_LIMIT = "https://api.openalex.org/rate-limit"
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


def _num(headers: dict, name: str) -> float | None:
    """A header as a finite number ≥ 0, else None."""
    try:
        v = headers.get(name)
        f = float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return f if f is not None and math.isfinite(f) and f >= 0.0 else None


def _budget_unit(limit: float | None, has_key: bool) -> str | None:
    """``credits`` | ``usd`` | None: what OpenAlex's ``X-RateLimit-*`` budget headers count, judged by
    comparing Limit with the known daily allowance ($1 = 100 000 credits with a key, $0.10 without)."""
    if limit is None or limit <= 0:
        return None
    ratio = limit / allowance_cap(has_key)
    if ratio >= OA_CREDITS_RATIO:
        return "credits"
    if OA_USD_RATIO[0] <= ratio <= OA_USD_RATIO[1]:
        return "usd"
    return None


def _usd(unit: str) -> float:
    return CREDIT_USD if unit == "credits" else 1.0


def next_utc_midnight(ts: float) -> float:
    d = datetime.fromtimestamp(ts, timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return d.timestamp() + DAY


def _oa_reason(raw: bytes) -> str | None:
    """The ``reason`` of an OpenAlex 429 body, when the body is a JSON object with a string reason."""
    try:
        d = json.loads(raw.decode("utf-8")) if raw else None
    except (UnicodeDecodeError, ValueError):
        return None
    r = d.get("reason") if isinstance(d, dict) else None
    return r if isinstance(r, str) else None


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
    """``provider-state.json``: ``{slot: {last_request_at, retry_at, retry_reason}}`` (epoch seconds; the
    ``openalex`` slot also ``budget`` and ``budget_unit``); a slot is a provider or ``host:<name>`` for
    downloads. Every change is a read-modify-write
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
                 credentials=None, fresh: bool = False, tries: int | None = None, budget: WaitBudget | None = None,
                 resolver=None, rng=None, rate_limit_sync: bool = False):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        self.provider = provider
        self.catalog = catalog
        self.state = state
        self._transport = transport
        self.clock = clock
        self.fresh = fresh
        self._tries = max(1, int(tries)) if tries is not None else None
        self.budget = budget if budget is not None else WaitBudget()
        self._resolver = resolver or resolve_host
        self._rng = rng or random.Random()
        self.rate_limit_sync = bool(rate_limit_sync) and provider == "openalex"
        self._synced = False
        name = _CRED.get(provider)
        self._secret = ((credentials.get(name) if credentials is not None and name else None) or None)
        self._all_secrets = [v for v in ((credentials.get(n) if credentials is not None else None)
                                         for n in _CRED.values()) if v]
        self.requests = 0
        self.cached = 0
        self.notes: list[str] = []
        self._key_refused = False
        self.auth = None
        if provider == "s2":
            self.auth = "key" if self._secret else "keyless"

    def __repr__(self) -> str:  # never show the credential
        return f"Client(provider={self.provider!r}, credential={self._secret is not None})"

    __str__ = __repr__

    @property
    def has_key(self) -> bool:
        return self._secret is not None

    @property
    def tries(self) -> int:
        return self._tries_for(bool(self._secret) and not self._key_refused)

    def _tries_for(self, keyed: bool) -> int:
        if self._tries is not None:
            return self._tries
        if self.provider == "s2":
            return S2_TRIES_KEY if keyed else S2_TRIES_KEYLESS
        return TRIES

    # allowance
    def today(self) -> str:
        return utc_day(self.clock.time())

    def usage_today(self) -> dict:
        return self.catalog.usage(self.provider, self.today())

    def cap_usd(self) -> float | None:
        return self.allowance()["cap_usd"] if self.provider == "openalex" else None

    def _snapshot(self) -> dict | None:
        """The server's budget snapshot when it still holds: same UTC day, same auth, before its reset."""
        b = self.state.slot("openalex").get("budget")
        if not isinstance(b, dict):
            return None
        now = self.clock.time()
        lim, rem, unit = b.get("limit"), b.get("remaining"), b.get("unit")
        if b.get("day") != utc_day(now) or b.get("keyed") is not self.has_key or unit not in ("usd", "credits"):
            return None
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (lim, rem)) or lim <= 0:
            return None
        reset = b.get("reset_at")
        if isinstance(reset, (int, float)) and now >= reset:
            return None
        return b

    def allowance(self) -> dict:
        """``{used_usd, cap_usd, from, unit}``: the server's snapshot (``from: server``) when one holds,
        else the local estimate (``from: estimate``)."""
        snap = self._snapshot() if self.provider == "openalex" else None
        if snap:
            k = _usd(snap["unit"])
            return {"used_usd": round(max(0.0, snap["limit"] - snap["remaining"]) * k, 6),
                    "cap_usd": round(snap["limit"] * k, 6), "from": "server", "unit": snap["unit"]}
        return {"used_usd": round(self.usage_today()["cost_units"], 6), "cap_usd": allowance_cap(self.has_key),
                "from": "estimate", "unit": None}

    def _check_allowance(self, cost_units: float) -> None:
        snap = self._snapshot()
        if snap:
            k = _usd(snap["unit"])
            if snap["remaining"] - cost_units / k < OA_BUDGET_STOP * snap["limit"] - 1e-12:
                a = self.allowance()
                raise AllowanceExhausted(self.provider, a["used_usd"], a["cap_usd"])
            return
        used = self.usage_today()["cost_units"]
        cap = allowance_cap(self.has_key)
        if used + cost_units > cap * ALLOWANCE_STOP + 1e-12:
            raise AllowanceExhausted(self.provider, used, cap)

    def _note_budget(self, rh: dict) -> str | None:
        """Store the server's budget headers (under the state lock); the unit of this response's counts
        (detected now or earlier), or None."""
        lim, rem, reset = _num(rh, "x-ratelimit-limit"), _num(rh, "x-ratelimit-remaining"), \
            _num(rh, "x-ratelimit-reset")
        unit = _budget_unit(lim, self.has_key)
        now = self.clock.time()
        with self.state.locked() as d:
            e = d.setdefault("openalex", {})
            if unit:
                e["budget_unit"] = unit
                if rem is not None and rem <= lim * 1.0001:
                    e["budget"] = {"limit": lim, "remaining": rem, "unit": unit, "day": utc_day(now),
                                   "keyed": self.has_key, "at": round(now, 6),
                                   "reset_at": round(now + reset, 6) if reset is not None and reset <= DAY else None}
            known = e.get("budget_unit")
        return known if known in ("usd", "credits") else None

    def _cost(self, rh: dict, unit: str | None) -> float | None:
        """``X-RateLimit-Credits-Used`` in USD, when the unit is known and the value is in 0..1 USD."""
        v = _num(rh, "x-ratelimit-credits-used")
        if v is None or unit is None:
            return None
        usd = v * _usd(unit)
        return usd if usd <= 1.0 else None

    def sync_rate_limit(self) -> bool:
        """One free ``GET /rate-limit`` (one try, never cached; a 429 without ``Retry-After`` stores no
        cooldown): its headers refresh the budget snapshot. Every failure is ignored (the call that
        needed it runs its own checks)."""
        if self.provider != "openalex":
            return False
        try:
            r = self._request("GET", OPENALEX_RATE_LIMIT, {}, {}, None, "lookup", 0.0, use_cache=False, tries=1)
        except ProviderError:
            return False
        return r.status == 200

    def _scrub(self, text: str) -> str:
        for s in self._all_secrets:
            for v in {s, urllib.parse.quote(s, safe=""), urllib.parse.quote_plus(s), urllib.parse.quote(s)}:
                text = text.replace(v, "***")
        return text

    # spacing, waiting
    def _check_retry_at(self, slot: str) -> None:
        e = self.state.slot(slot)
        until = e.get("retry_at")
        if isinstance(until, (int, float)) and self.clock.time() < until - 1e-3:  # retry_at is rounded to 1 µs
            if e.get("retry_reason") == "daily_budget":
                a = self.allowance()
                raise AllowanceExhausted(self.provider, a["cap_usd"], a["cap_usd"])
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

    def _last_try(self, slot: str, status, rh: dict, err: str, cooldown: bool = True):
        """The error after the last try; a 429 stores ``retry_at`` (its ``Retry-After``, else
        ``COOLDOWN_429`` unless ``cooldown`` is off) so the next command does not ask again at once."""
        if status == 429:
            ra = _retry_after(rh)
            wait = min(ra, MAX_RETRY_AT) if ra is not None else (COOLDOWN_429 if cooldown else None)
            if wait is not None:
                self._set(slot, retry_at=round(self.clock.time() + wait, 6), retry_reason=None)
        return ProviderDegraded(self.provider, status, err)

    def _set(self, slot: str, **fields) -> None:
        with self.state.locked() as d:
            d.setdefault(slot, {}).update(fields)

    def _backoff(self, attempt: int) -> float:
        if self.provider == "s2":
            b = S2_BACKOFF[min(attempt, len(S2_BACKOFF) - 1)]
            return b * (1.0 + S2_JITTER * self._rng.random())
        return BACKOFF[min(attempt, len(BACKOFF) - 1)]

    def _retry_wait(self, slot: str, attempt: int, rh: dict, status) -> None:
        """Sleep before the next try, or raise when the wait does not fit this command's budget."""
        ra = _retry_after(rh)
        if ra is not None:
            ra = min(ra, MAX_RETRY_AT)
            until = self.clock.time() + ra
            if status == 429 or ra > min(self.budget.left, MAX_RETRY_AFTER):
                self._set(slot, retry_at=round(until, 6), retry_reason=None)
            if ra > min(self.budget.left, MAX_RETRY_AFTER):
                raise ProviderWaiting(self.provider, until)
            self.clock.sleep(ra)
            self.budget.take(ra)
            return
        b = self._backoff(attempt)
        if self.provider == "s2":  # capped by what is left of the budget
            if self.budget.left <= 0:
                raise ProviderDegraded(self.provider, status, "retry budget used up")
            b = min(b, self.budget.left)
        elif b > self.budget.left:
            raise ProviderDegraded(self.provider, status, "retry budget used up")
        self.clock.sleep(b)
        self.budget.take(b)

    # JSON requests
    def get(self, url: str, params: dict | None = None, headers: dict | None = None, kind: str = "lookup",
            cost_units: float = 0.0) -> Response:
        return self._request("GET", url, params, headers, None, kind, cost_units)

    def post(self, url: str, params: dict | None = None, json_body=None, headers: dict | None = None,
             kind: str = "lookup", cost_units: float = 0.0) -> Response:
        """POST ``json_body`` (as JSON). The cache key carries the body's sha256."""
        body = json.dumps(json_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return self._request("POST", url, params, headers, body, kind, cost_units)

    def _request(self, method: str, url: str, params: dict | None, headers: dict | None, body: bytes | None,
                 kind: str, cost_units: float, use_cache: bool = True, tries: int | None = None) -> Response:
        if self.provider not in API_PROVIDERS:
            raise ValueError(f"{self.provider} is a download client (use stream)")
        if kind not in TTL:
            raise ValueError(f"unknown kind {kind!r}")
        if method not in ("GET", "POST"):
            raise ValueError(f"unsupported method {method!r}")
        params = {k: str(v) for k, v in (params or {}).items() if v is not None and k not in _SECRET_PARAMS}
        headers = {k: v for k, v in (headers or {}).items() if k.lower() not in _SECRET_HEADERS}
        request = json.dumps({"method": method, "url": url, "params": sorted(params.items()),
                              "body": hashlib.sha256(body).hexdigest() if body is not None else None},
                             sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()
        now = self.clock.time()
        if use_cache and not self.fresh:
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
        slot = self.provider
        if self.provider == "openalex" and cost_units > 0:
            if self.rate_limit_sync and not self._synced:
                self._synced = True
                self.sync_rate_limit()
            self._check_retry_at(slot)
            self._check_allowance(cost_units)
        self._check_retry_at(slot)
        keyed = bool(self._secret) and host == _HOST[self.provider] and \
            not (self.provider == "s2" and self._key_refused)
        transport = self._transport or http_transport
        attempt = 0
        while True:
            send_params = dict(params)
            send_headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **headers}
            if body is not None:
                send_headers["Content-Type"] = "application/json"
            if keyed and self.provider == "openalex":
                send_headers["Authorization"] = f"Bearer {self._secret}"
            if keyed and self.provider == "unpaywall":
                send_params["email"] = self._secret
            if keyed and self.provider == "s2":
                send_headers["x-api-key"] = self._secret
            full = url + ("?" + urllib.parse.urlencode(send_params) if send_params else "")
            if self.provider == "s2":
                spacing = SPACING["s2"] if keyed else SPACING["s2_keyless"]
            elif self.provider == "openalex":
                spacing = SPACING["openalex"] if keyed else SPACING["openalex_keyless"]
            else:
                spacing = SPACING[self.provider]
            self._space(slot, spacing)
            err = ""
            try:
                status, rh, raw = transport(method, full, send_headers, body, TIMEOUT)
                rh = {str(k).lower(): v for k, v in (rh or {}).items()}
            except (OSError, http.client.HTTPException) as e:
                status, rh, raw = "network", {}, b""
                err = self._scrub(f"{type(e).__name__}: {e}")
            self.requests += 1
            cost = None
            if self.provider == "openalex" and status != "network":
                cost = self._cost(rh, self._note_budget(rh))
            if cost is None:
                cost = cost_units if status == 200 else 0.0
            self.catalog.add_usage(self.provider, utc_day(self.clock.time()), 1, cost)
            if status == 403 and keyed and self.provider == "s2":
                keyed = False  # a key S2 refuses: this request and the rest of the command without it
                self._key_refused = True
                self.auth = "keyless_after_403"
                self.notes.append("s2: the API key was refused (403); this command continued without the key")
                continue
            if status == 429 and self.provider == "openalex" and _oa_reason(raw) == "daily_budget":
                reset = _num(rh, "x-ratelimit-reset")
                t = self.clock.time()
                until = t + reset if reset is not None and 0 < reset <= DAY else next_utc_midnight(t)
                self._set(slot, retry_at=round(until, 6), retry_reason="daily_budget")
                a = self.allowance()
                raise AllowanceExhausted(self.provider, a["cap_usd"], a["cap_usd"])
            if status == "network" or status == 429 or (isinstance(status, int) and status >= 500):
                attempt += 1
                if attempt >= (tries if tries is not None else self._tries_for(keyed)):
                    raise self._last_try(slot, status, rh, err, cooldown=use_cache)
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
            if use_cache:
                self.catalog.cache_put(self.provider, key, request, 200, json.dumps(parsed, ensure_ascii=False),
                                       stamp)
        elif status == 400 and use_cache:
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
                    if attempt >= self._tries_for(False):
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
