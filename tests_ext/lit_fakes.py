"""PKG-20261126-156 test doubles: a fake provider transport over the JSON fixtures and a fake clock.

The fake answers only the endpoints the sources use and raises ``AssertionError`` on any other URL,
so no test can reach the network.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

FIX = Path(__file__).resolve().parent / "lit_fixtures" / "providers"
OA = json.loads((FIX / "openalex_works.json").read_text(encoding="utf-8"))
S2P = json.loads((FIX / "s2_papers.json").read_text(encoding="utf-8"))
T0 = 1795694400.0  # 2026-11-26T12:00:00Z


class FakeClock:
    def __init__(self, t: float = T0):
        self.t = t
        self.m = 1000.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.t

    def monotonic(self) -> float:
        return self.m

    def sleep(self, d: float) -> None:
        self.sleeps.append(round(d, 6))
        self.t += d
        self.m += d

    def advance(self, d: float) -> None:
        self.t += d
        self.m += d


def _ok(obj, headers=None):
    return 200, dict(headers or {}), json.dumps(obj).encode()


def _nf():
    return 404, {}, b'{"error": "Not found"}'


class FakeTransport:
    """``calls``: ``[{"method", "host", "path", "params", "headers", "body", "t"}]`` (``t``: the fake
    clock's monotonic time when sent). ``fail``: ``{host: [status, ...]}`` answered first, in order.
    ``match``: paperId the S2 title match returns (None: 404)."""

    def __init__(self, clock: FakeClock | None = None, match: str | None = None, oa_cost: str | None = None):
        self.clock = clock
        self.calls: list[dict] = []
        self.fail: dict[str, list] = {}
        self.match = match
        self.oa_cost = oa_cost

    def urls(self, host: str | None = None) -> list[str]:
        return [c["url"] for c in self.calls if host is None or c["host"] == host]

    def __call__(self, method, url, headers, body, timeout):
        u = urllib.parse.urlsplit(url)
        params = dict(urllib.parse.parse_qsl(u.query, keep_blank_values=True))
        self.calls.append({"method": method, "url": url, "host": u.hostname, "path": urllib.parse.unquote(u.path),
                           "params": params, "headers": dict(headers), "body": body,
                           "t": self.clock.monotonic() if self.clock else None})
        queue = self.fail.get(u.hostname)
        if queue:
            st = queue.pop(0)
            if isinstance(st, tuple):
                return st
            if st == "network":
                raise OSError(f"connection reset while sending {url}")
            return st, {}, b'{"message": "Too Many Requests"}'
        if u.hostname == "api.openalex.org":
            return self._openalex(urllib.parse.unquote(u.path), params)
        if u.hostname == "api.semanticscholar.org":
            return self._s2(method, urllib.parse.unquote(u.path), params, body)
        raise AssertionError(f"unexpected URL {url}")

    def _openalex(self, path, params):
        hdr = {"x-ratelimit-cost-usd": self.oa_cost} if self.oa_cost else {}
        works = OA["works"]
        if path == "/works":
            if "search" in params or "search.semantic" in params:
                return _ok({"meta": {"count": 3}, "results": [works[w] for w in OA["search_order"]]}, hdr)
            if params.get("filter", "").startswith("cites:"):
                return _ok({"meta": {"count": 2}, "results": [works[w] for w in OA["citing_order"]]}, hdr)
            raise AssertionError(f"unexpected OpenAlex list {params}")
        if path.startswith("/works/"):
            ref = path[len("/works/"):]
            if ref.startswith("doi:"):
                doi = ref[4:].lower()
                ref = next((w for w, x in works.items() if (x.get("doi") or "").lower().endswith(doi)), None)
            return _ok(works[ref], hdr) if ref in works else _nf()
        raise AssertionError(f"unexpected OpenAlex path {path}")

    def _paper(self, ref: str):
        papers = S2P["papers"]
        if ref in papers:
            return papers[ref]
        kind, _, v = ref.partition(":")
        key = {"DOI": "DOI", "ARXIV": "ArXiv", "ACL": "ACL"}.get(kind)
        for p in papers.values():
            if key and str((p.get("externalIds") or {}).get(key, "")).lower() == v.lower():
                return p
        return None

    def _s2(self, method, path, params, body):
        papers = S2P["papers"]
        if method == "POST" and path == "/recommendations/v1/papers":
            return _ok({"recommendedPapers": [papers[p] for p in S2P["recommendations"]]})
        base = "/graph/v1/paper"
        if path == base + "/search":
            return _ok({"total": 2, "offset": 0, "data": [papers[p] for p in S2P["search_order"]]})
        if path == base + "/search/match":
            if self.match is None:
                return 404, {}, b'{"error": "Title match not found"}'
            return _ok({"data": [{**papers[self.match], "matchScore": 99.0}]})
        rest = path[len(base) + 1:]
        if rest.endswith("/references") or rest.endswith("/citations"):
            pid, _, what = rest.rpartition("/")
            key = "citedPaper" if what == "references" else "citingPaper"
            rows = [{key: papers[r["paper"]], "isInfluential": r["isInfluential"], "intents": r["intents"],
                     "contexts": r["contexts"]} for r in S2P[what].get(pid, [])]
            return _ok({"offset": 0, "data": rows})
        p = self._paper(rest)
        return _ok(p) if p else _nf()
