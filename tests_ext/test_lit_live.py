"""PKG-20261128-187 live smoke (ported from PKG-156, reduced): skipped unless ``LIT_LIVE=1``. Needs the
network; reads the credentials the commands use (``lit.config.credentials()``) and never prints them.

At most ``MAX_REQUESTS`` (8) requests and ``MAX_USD`` of OpenAlex allowance, one try each (no retry loop):
OpenAlex search, lookup, citing; Semantic Scholar keyless search and citations; one arXiv PDF (first bytes
``%PDF``); one Unpaywall lookup only when the e-mail is configured. Each test asserts only that the
response parses into at least one normalised record with a title and an identifier. A temporary catalog
and state file are used, so no corpus cache or counter is touched. Phrasings are generic test topics.

Stop rule: a response that does not fit the parser fails with the endpoint, status and top-level keys
(``ProviderError``); the parser is not changed by guessing.
"""

from __future__ import annotations

import os
import time
import urllib.parse

import pytest

from paperparse_ext.lit import transport as T
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.config import Credentials, credentials
from paperparse_ext.lit.sources import S2, OpenAlex, Unpaywall
from paperparse_ext.lit.transport import Client, ProviderDegraded, ProviderState

pytestmark = pytest.mark.skipif(os.environ.get("LIT_LIVE") != "1", reason="live smoke: set LIT_LIVE=1")

MAX_REQUESTS = 8
MAX_USD = 0.005
QUERY = "transformer attention mechanism for sequence modeling"
ARXIV = "1706.03762"
DOI = "10.1038/nature14539"  # a well-known open paper's DOI, for the Unpaywall shape check


class _Counting:
    def __init__(self, inner):
        self.inner = inner
        self.log: list[tuple[str, str, object]] = []  # (host, path, status): no query strings, no headers

    def _count(self, url, status):
        u = urllib.parse.urlsplit(url)
        self.log.append((u.hostname, u.path, status))

    def __call__(self, *args):
        assert len(self.log) < MAX_REQUESTS, "live smoke request budget exceeded"
        url = args[1] if len(args) == 5 and isinstance(args[0], str) and args[0] in ("GET", "POST") else args[0]
        try:
            res = self.inner(*args)
        except OSError:
            self._count(url, "network")
            raise
        self._count(url, res[0])
        return res


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    d = tmp_path_factory.mktemp("lit-live")
    cat = open_catalog(d / "catalog.sqlite")
    st = ProviderState(d / "provider-state.json")
    api = _Counting(T.http_transport)
    dl = _Counting(T.download_transport)
    dl.log = api.log  # one budget for both
    creds = credentials()
    state = {"cat": cat, "log": api.log, "creds": creds,
             "oa": OpenAlex(Client("openalex", cat, st, api, time, creds, tries=1)),
             "s2": S2(Client("s2", cat, st, api, time, Credentials(), tries=1)),  # keyless on purpose
             "up": Unpaywall(Client("unpaywall", cat, st, api, time, creds, tries=1)),
             "arxiv": Client("arxiv", cat, st, dl, time, Credentials(), tries=1), "w": None}
    yield state
    used = cat.usage("openalex", T.utc_day(time.time()))["cost_units"]
    print(f"\nlive smoke: {len(api.log)} requests, OpenAlex cost {used:.4f} USD; "
          + ", ".join(f"{h} {p} -> {s}" for h, p, s in api.log))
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
    rec = _ok(live["oa"].lookup("arxiv", ARXIV))[0]
    live["w"] = rec["ids"]["openalex"]


def test_openalex_citing(live):
    if not live["w"]:
        pytest.skip("no OpenAlex work id")
    _ok(live["oa"].citing(live["w"], limit=5))


def test_s2_keyless_search_and_citations(live):
    try:
        _ok(live["s2"].search(QUERY, k=5))
        _ok(live["s2"].citing("arxiv", ARXIV, limit=5))
    except ProviderDegraded as e:
        pytest.skip(f"S2 keyless answered {e.status} (not retried)")


def test_arxiv_pdf(live):
    d = live["arxiv"].stream(f"https://arxiv.org/pdf/{ARXIV}", 50 * 1024 * 1024)
    assert d.status == 200 and d.body[:4] == b"%PDF" and not d.truncated


def test_unpaywall_lookup(live):
    if not live["creds"].get("UNPAYWALL_EMAIL"):
        pytest.skip("no Unpaywall e-mail configured")
    locs = live["up"].locations(DOI)
    assert isinstance(locs, list)
    assert all(x["url"].startswith("http") and x["source"] == "unpaywall" for x in locs)
