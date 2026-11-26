"""PKG-20261126-156 live smoke: skipped unless ``LIT_LIVE=1``. Needs network; uses the credentials the
CLI finds (``config.credentials()``), never prints them.

At most 12 requests and $0.005 of OpenAlex allowance: OpenAlex search, lookup, citing; with an S2
key S2 search, lookup, references, citations, title match, recommendations. Each test asserts only
that the response parses into at least one normalised record with a title and an identifier. S2
calls are made with one try each; the first S2 answer of 429 skips the remaining S2 tests (no retry
loop). A temporary catalog is used, so the corpus's cache and counters are untouched.

Stop rule: a response that does not fit the parser fails with the endpoint, status and top-level
keys (``ProviderError``), and the parser is not changed by guessing.
"""

from __future__ import annotations

import os
import time

import pytest

from paperparse_ext.lit import transport as http
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.config import credentials
from paperparse_ext.lit.transport import Client, ProviderDegraded
from paperparse_ext.lit.sources import S2, OpenAlex

pytestmark = pytest.mark.skipif(os.environ.get("LIT_LIVE") != "1", reason="live smoke: set LIT_LIVE=1")

MAX_REQUESTS = 12
MAX_USD = 0.005
QUERY = "attention is all you need transformer"
TITLE = "Attention Is All You Need"
ARXIV = "1706.03762"


class _Counting:
    def __init__(self):
        self.n = 0
        self.log: list[tuple[str, str, int]] = []  # (host, path, status); no query strings, no headers

    def __call__(self, method, url, headers, body, timeout):
        self.n += 1
        assert self.n <= MAX_REQUESTS, "live smoke request budget exceeded"
        status, h, raw = http.http_transport(method, url, headers, body, timeout)
        import urllib.parse
        u = urllib.parse.urlsplit(url)
        self.log.append((u.hostname, u.path, status))
        return status, h, raw


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    cat = open_catalog(tmp_path_factory.mktemp("lit-live") / "catalog.sqlite")
    tr = _Counting()
    creds = credentials()
    state = {"cat": cat, "tr": tr,
             "oa": OpenAlex(Client("openalex", cat, tr, time, creds)),
             "s2": S2(Client("s2", cat, tr, time, creds, tries=1)),
             "s2_blocked": None, "w": None, "s2id": None}
    yield state
    used = cat.usage("openalex", http.utc_day(time.time()))["cost_units"]
    print(f"\nlive smoke: {tr.n} requests, OpenAlex cost {used:.4f} USD; "
          + ", ".join(f"{h} {p} -> {s}" for h, p, s in tr.log))
    assert used <= MAX_USD
    cat.close()


def _ok(recs):
    recs = [r for r in (recs if isinstance(recs, list) else [recs]) if r]
    assert recs, "no record parsed"
    assert any((r.get("title") or "").strip() and r["ids"] for r in recs)
    return recs


def test_openalex_search(live):
    recs = _ok(live["oa"].search(QUERY, k=5))
    live["w"] = next(r["ids"]["openalex"] for r in recs if r["ids"].get("openalex"))


def test_openalex_lookup(live):
    _ok(live["oa"].lookup("arxiv", ARXIV) or live["oa"].lookup("openalex", live["w"]))


def test_openalex_citing(live):
    if not live["w"]:
        pytest.skip("no OpenAlex work id from the search")
    _ok(live["oa"].citing(live["w"], limit=5))


def _s2(live, fn):
    if not live["s2"].available:
        pytest.skip("no S2 key")
    if live["s2_blocked"]:
        pytest.skip(f"S2 answered {live['s2_blocked']} earlier; not retried")
    try:
        return fn(live["s2"])
    except ProviderDegraded as e:
        live["s2_blocked"] = e.status
        pytest.skip(f"S2 answered {e.status}")


def test_s2_search(live):
    _ok(_s2(live, lambda s: s.search(QUERY, k=5)))


def test_s2_lookup(live):
    rec = _ok(_s2(live, lambda s: s.lookup("arxiv", ARXIV)))[0]
    live["s2id"] = rec["ids"].get("s2")


def test_s2_references(live):
    _ok(_s2(live, lambda s: s.references(live["s2id"] or f"ARXIV:{ARXIV}", limit=5)))


def test_s2_citations(live):
    _ok(_s2(live, lambda s: s.citing(live["s2id"] or f"ARXIV:{ARXIV}", limit=5)))


def test_s2_title_match(live):
    _ok(_s2(live, lambda s: s.title_match(TITLE)))


def test_s2_recommendations(live):
    if not live["s2id"]:
        _s2(live, lambda s: None)
        pytest.skip("no S2 paper id from the lookup")
    _ok(_s2(live, lambda s: s.recommend([live["s2id"]], [], limit=5)))
