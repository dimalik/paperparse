"""The one transport for provider traffic (design §2.5): spacing, retries, disk cache, allowance.
Named ``transport``, not ``http``: a module may not shadow a stdlib name (repo invariant).

``Client(provider, catalog, transport=None, clock=time, credentials=None, fresh=False)``:

- spacing per provider: ``s2`` 1.1 s; ``openalex`` 0.2 s, 1.0 s before a ``kind="semantic"`` call;
  one request at a time per provider (a process-wide lock);
- cache in ``provider_cache``: key = sha256 of method, URL, sorted params (credentials never
  included) and body; TTL by ``kind`` (``search``/``semantic`` 7 d, ``lookup`` 30 d, ``citing`` 7 d,
  ``refs`` 90 d); ``fresh`` skips reading but still writes; only status 200 is cached;
- 429, 5xx and network errors: wait ``Retry-After`` seconds if given, else 2 s, then 4 s; three
  tries in all, then ``ProviderDegraded``;
- OpenAlex allowance: a call with ``cost_units > 0`` is refused with ``AllowanceExhausted`` when
  today's ``cost_units`` plus the call would exceed 80 % of the daily allowance ($1.00 with
  ``OPENALEX_API_KEY``, else $0.10). Every request sent adds 1 request; a 200 adds its cost
  estimate, or the ``x-ratelimit-cost-usd`` header when present;
- credentials: the S2 key only as header ``x-api-key`` to ``api.semanticscholar.org``, the OpenAlex
  key only as query parameter ``api_key`` to ``api.openalex.org``. Neither is stored in the cache
  nor appears in an exception message.

A transport is ``(method, url, headers, body_bytes | None, timeout) -> (status, headers, body_bytes)``;
lower-case header names. It raises ``OSError`` on a network failure.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from .catalog import Catalog

__all__ = ["Client", "Response", "ProviderError", "ProviderDegraded", "ProviderUnavailable", "AllowanceExhausted",
           "Transport", "http_transport", "SPACING", "TTL", "USER_AGENT", "allowance_cap", "utc_day",
           "S2_HOST", "OPENALEX_HOST", "status_text"]

USER_AGENT = "paperparse-lit/0.1"
S2_HOST = "api.semanticscholar.org"
OPENALEX_HOST = "api.openalex.org"
SPACING = {"s2": 1.1, "openalex": 0.2}
SEMANTIC_SPACING = 1.0
DAY = 86400.0
TTL = {"search": 7 * DAY, "semantic": 7 * DAY, "lookup": 30 * DAY, "citing": 7 * DAY, "refs": 90 * DAY}
TRIES = 3
BACKOFF = (2.0, 4.0, 8.0)
ALLOWANCE_USD = {True: 1.00, False: 0.10}  # OpenAlex daily allowance with / without a key
ALLOWANCE_STOP = 0.8
TIMEOUT = 30.0

Transport = Callable[[str, str, dict, "bytes | None", float], "tuple[int, dict, bytes]"]

_LOCKS = {p: threading.Lock() for p in ("s2", "openalex")}


class ProviderError(Exception):
    """A provider call that failed in a way a retry does not fix (for example HTTP 400)."""

    def __init__(self, provider: str, status, message: str = ""):
        self.provider, self.status = provider, status
        super().__init__(f"{provider}: {status}{': ' + message if message else ''}")


class ProviderDegraded(ProviderError):
    """429 / 5xx / network failure after all tries."""


class ProviderUnavailable(ProviderError):
    """The provider cannot be used at all (``no_key``)."""


class AllowanceExhausted(ProviderError):
    def __init__(self, provider: str, used: float, cap: float):
        self.used, self.cap = used, cap
        super().__init__(provider, "allowance_exhausted", f"used {used:.4f} of {cap:.4f} USD today")


@dataclass
class Response:
    status: int
    body: object  # parsed JSON (None when the body is not JSON)
    headers: dict
    cached: bool = False


def status_text(e: ProviderError) -> str:
    """How a failed source is named in command output: ``unavailable: no_key``,
    ``allowance_exhausted``, ``degraded: 429``, ``error: 400``."""
    if isinstance(e, ProviderUnavailable):
        return f"unavailable: {e.status}"
    if isinstance(e, AllowanceExhausted):
        return "allowance_exhausted"
    if isinstance(e, ProviderDegraded):
        return f"degraded: {e.status}"
    return f"error: {e.status}"


def http_transport(method: str, url: str, headers: dict, body: bytes | None, timeout: float = TIMEOUT
                   ) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        try:
            data = e.read() or b""
        except OSError:
            data = b""
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, data


def utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _ts(iso: str | None) -> float | None:
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() if iso else None
    except ValueError:
        return None


def allowance_cap(has_key: bool) -> float:
    """The daily USD amount at which paid-class OpenAlex calls stop (80 % of the allowance)."""
    return round(ALLOWANCE_USD[bool(has_key)] * ALLOWANCE_STOP, 6)


def _cost_header(headers: dict) -> float | None:
    try:
        v = headers.get("x-ratelimit-cost-usd")
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _retry_after(headers: dict) -> float | None:
    try:
        v = float(headers.get("retry-after"))
        return v if v >= 0 else None
    except (TypeError, ValueError):
        return None


class Client:
    def __init__(self, provider: str, catalog: Catalog, transport: Transport | None = None, clock=time,
                 credentials=None, fresh: bool = False, tries: int = TRIES):
        if provider not in SPACING:
            raise ValueError(f"unknown provider {provider!r}")
        self.provider = provider
        self.catalog = catalog
        self._transport = transport
        self.clock = clock
        self.fresh = fresh
        self.tries = max(1, int(tries))
        name = "S2_API_KEY" if provider == "s2" else "OPENALEX_API_KEY"
        self._key = (credentials.get(name) if credentials is not None else None) or None
        self._last: float | None = None
        self._lock = _LOCKS[provider]

    def __repr__(self) -> str:  # never show the key
        return f"Client(provider={self.provider!r}, key={self._key is not None})"

    @property
    def has_key(self) -> bool:
        return self._key is not None

    # allowance
    def today(self) -> str:
        return utc_day(self.clock.time())

    def usage_today(self) -> dict:
        return self.catalog.usage(self.provider, self.today())

    def cap_usd(self) -> float | None:
        return allowance_cap(self.has_key) if self.provider == "openalex" else None

    # requests
    def get(self, url: str, params: dict | None = None, headers: dict | None = None, kind: str = "lookup",
            cost_units: float = 0.0) -> Response:
        return self._call("GET", url, params, headers, None, kind, cost_units)

    def post(self, url: str, params: dict | None = None, headers: dict | None = None, kind: str = "lookup",
             cost_units: float = 0.0, body=None) -> Response:
        return self._call("POST", url, params, headers, body, kind, cost_units)

    def _scrub(self, text: str) -> str:
        if self._key:
            for v in {self._key, urllib.parse.quote(self._key, safe=""), urllib.parse.quote_plus(self._key)}:
                text = text.replace(v, "***")
        return text

    def _call(self, method, url, params, headers, body, kind, cost_units) -> Response:
        if kind not in TTL:
            raise ValueError(f"unknown kind {kind!r}")
        params = {k: str(v) for k, v in (params or {}).items() if v is not None and k != "api_key"}
        headers = {k: v for k, v in (headers or {}).items() if k.lower() != "x-api-key"}
        data = None if body is None else json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        request = json.dumps({"method": method, "url": url, "params": sorted(params.items()),
                              "body": None if data is None else data.decode()}, sort_keys=True)
        key = hashlib.sha256(request.encode()).hexdigest()
        now = self.clock.time()
        if not self.fresh:
            hit = self.catalog.cache_get(self.provider, key)
            t = _ts(hit["fetched_at"]) if hit else None
            if hit and hit["status"] == 200 and t is not None and now - t < TTL[kind]:
                return Response(200, json.loads(hit["body"]), {}, cached=True)
        if self.provider == "openalex" and cost_units > 0:
            used = self.usage_today()["cost_units"]
            cap = allowance_cap(self.has_key)
            if used + cost_units > cap + 1e-12:
                raise AllowanceExhausted(self.provider, used, cap)
        host = urllib.parse.urlsplit(url).hostname or ""
        send_params = dict(params)
        send_headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **headers}
        if data is not None:
            send_headers["Content-Type"] = "application/json"
        if self._key and self.provider == "openalex" and host == OPENALEX_HOST:
            send_params["api_key"] = self._key
        if self._key and self.provider == "s2" and host == S2_HOST:
            send_headers["x-api-key"] = self._key
        full = url + ("?" + urllib.parse.urlencode(send_params) if send_params else "")
        spacing = SPACING[self.provider]
        if self.provider == "openalex" and kind == "semantic":
            spacing = SEMANTIC_SPACING
        transport = self._transport or http_transport
        status: object = None
        with self._lock:
            for attempt in range(self.tries):
                if self._last is not None:
                    wait = self._last + spacing - self.clock.monotonic()
                    if wait > 0:
                        self.clock.sleep(wait)
                self._last = self.clock.monotonic()
                try:
                    status, rh, raw = transport(method, full, send_headers, data, TIMEOUT)
                    rh = {str(k).lower(): v for k, v in (rh or {}).items()}
                    err = ""
                except OSError as e:
                    status, rh, raw = "network", {}, b""
                    err = self._scrub(f"{type(e).__name__}: {e}")
                cost = _cost_header(rh)
                if cost is None:
                    cost = cost_units if status == 200 else 0.0
                self.catalog.add_usage(self.provider, utc_day(self.clock.time()), 1, cost)
                if status == "network" or status == 429 or (isinstance(status, int) and status >= 500):
                    if attempt + 1 < self.tries:
                        ra = _retry_after(rh)
                        self.clock.sleep(ra if ra is not None else BACKOFF[min(attempt, len(BACKOFF) - 1)])
                        continue
                    raise ProviderDegraded(self.provider, status, err)
                break
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except (UnicodeDecodeError, ValueError):
            parsed = None
        if status == 200:
            if parsed is None:
                raise ProviderError(self.provider, 200, "response is not JSON")
            self.catalog.cache_put(self.provider, key, request, 200, json.dumps(parsed, ensure_ascii=False),
                                   _iso(self.clock.time()))
        return Response(int(status), parsed, rh, cached=False)
