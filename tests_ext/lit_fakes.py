"""PKG-20261128-187 test doubles (ported from the PKG-156 branch and extended): a fake provider transport
over the recorded JSON fixtures, a fake download transport, a fake clock, a fake resolver and PDF bytes.

Both transports answer only the endpoints and URLs they know and raise ``AssertionError`` on any other
URL, so no test can reach the network.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

FIX = Path(__file__).resolve().parent / "lit_fixtures" / "providers"
OA = json.loads((FIX / "openalex_works.json").read_text(encoding="utf-8"))
OA_CITING = json.loads((FIX / "openalex_citing.json").read_text(encoding="utf-8"))
S2P = json.loads((FIX / "s2_papers.json").read_text(encoding="utf-8"))
S2C = json.loads((FIX / "s2_citations.json").read_text(encoding="utf-8"))
UPW = json.loads((FIX / "unpaywall.json").read_text(encoding="utf-8"))
T0 = 1795867200.0  # 2026-11-28T12:00:00Z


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
    """The JSON APIs. ``calls``: ``[{method, url, host, path, params, headers, body, t}]`` (``t``: the fake
    clock's wall time when sent; ``body`` the parsed JSON body of a POST). ``fail``: ``{host: [status |
    (status, headers, body) | "network" | exception, ...]}`` answered first, in order. ``oa_search``:
    ``{query: [W-ids]}`` (default ``search_order``); ``s2_search``: ``{query: [paperIds]}``. ``oa_cost``:
    the ``X-RateLimit-Credits-Used`` header; ``oa_headers``: more headers on every OpenAlex answer.
    OpenAlex lists: ``filter=doi:a|b``, ``filter=cites:W1|W2`` (newest first, ``referenced_works`` from
    ``openalex_citing.json``), ``per_page`` and ``cursor`` paging (``meta.count`` / ``next_cursor``);
    ``GET /rate-limit``. S2: ``POST /paper/batch``."""

    def __init__(self, clock: FakeClock | None = None, oa_cost: str | None = None):
        self.clock = clock
        self.calls: list[dict] = []
        self.fail: dict[str, list] = {}
        self.oa_cost = oa_cost
        self.oa_headers: dict = {}
        self.oa_search: dict[str, list] = {}
        self.s2_search: dict[str, list] = {}
        self.works = {**OA["works"], **OA_CITING["works"]}
        self.citing = {k: list(v) for k, v in OA_CITING["citing"].items()}

    def urls(self, host: str | None = None) -> list[str]:
        return [c["url"] for c in self.calls if host is None or c["host"] == host]

    def __call__(self, method, url, headers, body, timeout):
        u = urllib.parse.urlsplit(url)
        params = dict(urllib.parse.parse_qsl(u.query, keep_blank_values=True))
        self.calls.append({"method": method, "url": url, "host": u.hostname, "path": urllib.parse.unquote(u.path),
                           "params": params, "headers": dict(headers),
                           "body": json.loads(body) if body else None, "t": self.clock.time() if self.clock else None})
        queue = self.fail.get(u.hostname)
        if queue:
            st = queue.pop(0)
            if isinstance(st, BaseException):
                raise st
            if isinstance(st, tuple):
                return st
            if st == "network":
                raise OSError(f"connection reset while sending {url}")
            return st, {}, b'{"message": "error"}'
        if u.hostname == "api.openalex.org":
            return self._openalex(urllib.parse.unquote(u.path), params)
        if u.hostname == "api.semanticscholar.org":
            if method == "POST":
                return self._s2_batch(urllib.parse.unquote(u.path), params, json.loads(body))
            return self._s2(urllib.parse.unquote(u.path), params)
        if u.hostname == "api.unpaywall.org":
            doi = urllib.parse.unquote(u.path)[len("/v2/"):].lower()
            body = UPW["dois"].get(doi)
            return _ok(body) if body else _nf()
        raise AssertionError(f"unexpected URL {url}")

    def _work(self, w, refs=False):
        x = dict(self.works[w])
        if refs:
            x["referenced_works"] = [f"https://openalex.org/{c}" for c, citers in self.citing.items() if w in citers]
        return x

    def _page(self, order, params, hdr, refs=False):
        per = int(params.get("per_page", 25))
        cur = params.get("cursor")
        start = 0 if cur in (None, "*") else int(cur)
        page = order[start:start + per]
        meta = {"count": len(order)}
        if cur is not None:
            meta["next_cursor"] = str(start + per) if start + per < len(order) else None
        return _ok({"meta": meta, "results": [self._work(w, refs) for w in page]}, hdr)

    def _openalex(self, path, params):
        hdr = {"x-ratelimit-credits-used": self.oa_cost} if self.oa_cost else {}
        hdr.update(self.oa_headers)
        works = self.works
        if path == "/rate-limit":
            return _ok({"note": "fake"}, hdr)
        if path == "/works":
            if "search" in params:
                order = self.oa_search.get(params["search"], OA["search_order"])
                return _ok({"meta": {"count": len(order)}, "results": [works[w] for w in order]}, hdr)
            f = params.get("filter", "")
            if f.startswith("cites:"):
                wids = f.split(",")[0][len("cites:"):].split("|")
                order = list(dict.fromkeys(c for w in wids for c in self.citing.get(w, [])))
                order.sort(key=lambda c: -(works[c].get("publication_year") or 0))
                return self._page(order, params, hdr, refs="referenced_works" in params.get("select", ""))
            if f.startswith("doi:"):
                want = [v.lower().removeprefix("https://doi.org/") for v in f[len("doi:"):].split("|")]
                order = [w for w, x in works.items()
                         if (x.get("doi") or "").lower().removeprefix("https://doi.org/") in want]
                return self._page(order, params, hdr)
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

    def _s2(self, path, params):
        papers = S2P["papers"]
        base = "/graph/v1/paper"
        if path == base + "/search":
            order = self.s2_search.get(params.get("query"), S2P["search_order"])
            return _ok({"total": len(order), "offset": 0, "data": [papers[p] for p in order]})
        rest = path[len(base) + 1:]
        if rest.endswith("/citations"):
            pid = rest[:-len("/citations")]
            rows = S2C["citations"].get(pid)
            if rows is None and self._paper(pid) is None:
                return _nf()
            if rows is None:  # the same paper under another id form
                me = self._paper(pid)["paperId"]
                rows = next((r for k, r in S2C["citations"].items()
                             if (self._paper(k) or {}).get("paperId") == me), None)
            return _ok({"offset": 0, "data": [{"citingPaper": papers[r["paper"]], "contexts": r["contexts"],
                                               "intents": r["intents"], "isInfluential": r["isInfluential"]}
                                              for r in rows or []]})
        p = self._paper(rest)
        return _ok(p) if p else _nf()


    def _s2_batch(self, path, params, body):
        if path != "/graph/v1/paper/batch":
            raise AssertionError(f"unexpected S2 POST {path}")
        ids = body.get("ids") if isinstance(body, dict) else None
        if not isinstance(ids, list) or len(ids) > 500:
            return 400, {}, b'{"error": "bad ids"}'
        return _ok([self._paper(i) for i in ids])


class FakeDownloads:
    """The download transport: ``routes`` ``{url: (status, headers, body) | exception}``; ``calls``
    lists the URLs requested (with the address the client pinned)."""

    def __init__(self, routes: dict | None = None):
        self.routes = dict(routes or {})
        self.calls: list[dict] = []

    def __call__(self, url, headers, timeout, max_bytes, address):
        self.calls.append({"url": url, "address": address, "headers": dict(headers)})
        if url not in self.routes:
            raise AssertionError(f"unexpected download {url}")
        r = self.routes[url]
        if isinstance(r, BaseException):
            raise r
        status, h, body = r
        return status, h, body[:max_bytes + 1]

    def urls(self) -> list[str]:
        return [c["url"] for c in self.calls]


def fake_resolver(host, port):
    """Every name resolves to a documentation-free global address; IP literals resolve to themselves."""
    import ipaddress
    try:
        return [ipaddress.ip_address(host).compressed]
    except ValueError:
        return ["93.184.215.14"]


def pdf_bytes(pages: int = 2, text: str = "Widgets") -> bytes:
    import pymupdf
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"{text} page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data
