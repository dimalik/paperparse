"""PKG-20261128-187 (ported from PKG-156): OpenAlex, Semantic Scholar and Unpaywall over the fake
transport — record normalisers, request shapes, citing lists, unexpected containers. Offline."""

from __future__ import annotations

import pytest

from lit_fakes import OA, S2P, FakeClock, FakeTransport
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.config import Credentials
from paperparse_ext.lit.sources import S2, OpenAlex, Unpaywall, openalex_abstract, openalex_record, s2_record
from paperparse_ext.lit.transport import Client, ProviderError, ProviderState

A, B, C = ("a" * 40, "b" * 40, "c" * 40)
KEYS = Credentials({"S2_API_KEY": "s2-secret-AAAA1111", "UNPAYWALL_EMAIL": "x@example.invalid"})


@pytest.fixture()
def env(tmp_path):
    cat = open_catalog(tmp_path / "catalog.sqlite")
    clock = FakeClock()
    tr = FakeTransport(clock)
    yield cat, clock, tr, ProviderState(tmp_path / "provider-state.json")
    cat.close()


def oa(env, creds=KEYS):
    cat, clock, tr, st = env
    return OpenAlex(Client("openalex", cat, st, tr, clock, creds))


def s2(env, creds=KEYS):
    cat, clock, tr, st = env
    return S2(Client("s2", cat, st, tr, clock, creds))


def test_openalex_record_fields():
    r = openalex_record(OA["works"]["W100"])
    assert r["ids"] == {"openalex": "W100", "doi": "10.48550/arxiv.2301.01234"}
    assert (r["title"], r["year"], r["venue"], r["type"], r["cited_by_count"]) == \
        ("Widgets from arXiv", 2023, "arXiv (Cornell University)", "preprint", 12)
    assert r["authors"] == ["Ada Lovelace", "Charles Babbage"] and r["abstract"] == "We study widgets."
    assert r["oa"] == [{"url": "https://arxiv.org/pdf/2301.01234", "license": "cc-by", "source": "openalex"},
                       {"url": "https://arxiv.org/abs/2301.01234", "license": None, "source": "openalex"}]
    old = openalex_record(OA["works"]["W300"])
    assert old["oa"] == [{"url": "https://example.org/old.pdf", "license": None, "source": "openalex"}]
    assert openalex_record(OA["works"]["W200"])["oa"] == [] and openalex_abstract(None) is None
    assert openalex_record("not a dict") is None


def test_s2_record_fields():
    r = s2_record(S2P["papers"][A])
    assert r["ids"] == {"s2": A, "doi": "10.1000/widgets", "arxiv": "2301.01234"}
    assert r["type"] == "conference" and r["cited_by_count"] == 15 and r["venue"] == "Widget Conference"
    assert r["oa"] == [{"url": "https://arxiv.org/pdf/2301.01234", "license": None, "source": "s2"}]
    b = s2_record(S2P["papers"][B])
    assert b["ids"] == {"s2": B, "doi": "10.1000/gadget", "acl": "p19-1001"} and b["oa"] == [] and b["venue"] is None
    assert s2_record({"paperId": None, "title": None}) is None


def test_openalex_search_lookup_citing(env):
    _, _, tr, _ = env
    src = oa(env)
    recs = src.search("widgets", k=80, year_from=2019, year_to=2023)
    assert [r["ids"]["openalex"] for r in recs] == ["W100", "W200", "W300"]
    p = tr.calls[0]["params"]
    assert p["search"] == "widgets" and p["per_page"] == "50"
    assert p["filter"] == "from_publication_date:2019-01-01,to_publication_date:2023-12-31"
    assert p["select"].endswith(",best_oa_location") and "relevance_score" not in p["select"]
    assert "referenced_works" not in p["select"] and "topics" not in p["select"]
    assert src.lookup("doi", "10.1000/gadget")["ids"]["openalex"] == "W200"
    assert src.lookup("arxiv", "2301.01234")["ids"]["openalex"] == "W100"
    assert tr.calls[-1]["path"] == "/works/doi:10.48550/arxiv.2301.01234"
    assert src.lookup("openalex", "W999") is None and src.lookup("s2", A) is None
    cit = src.citing("W100", limit=500, year_from=2020)
    p = tr.calls[-1]["params"]
    assert p["filter"] == "cites:W100,from_publication_date:2020-01-01" and p["per_page"] == "100"
    assert p["sort"] == "publication_date:desc" and [r["ids"]["openalex"] for r in cit] == ["W400", "W500"]
    with pytest.raises(ValueError):
        src.citing("not-a-work")


def test_s2_keyless_search_lookup_citations(env):
    _, _, tr, _ = env
    src = s2(env, Credentials())
    recs = src.search("widgets", k=500, year_from=2019, year_to=None)
    assert [r["ids"]["s2"] for r in recs] == [A, B]
    p = tr.calls[0]["params"]
    assert p["limit"] == "100" and p["year"] == "2019-" and p["fields"].endswith(",openAccessPdf")
    assert "x-api-key" not in tr.calls[0]["headers"]
    assert src.lookup("arxiv", "2301.01234")["ids"]["s2"] == A
    assert tr.calls[-1]["path"] == "/graph/v1/paper/ARXIV:2301.01234"
    assert src.lookup("acl", "p19-1001")["ids"]["s2"] == B and src.lookup("doi", "10.1000/none") is None
    cit = src.citing("arxiv", "2402.00001", limit=10)
    assert tr.calls[-1]["path"] == "/graph/v1/paper/ARXIV:2402.00001/citations"
    assert tr.calls[-1]["params"]["fields"].startswith("contexts,paperId,")
    assert "tldr" not in tr.calls[-1]["params"]["fields"] and "intents" not in tr.calls[-1]["params"]["fields"]
    assert cit[0]["ids"]["s2"] == C and cit[0]["edge"]["contexts"] == [
        "Alpha widgets [3] showed that Italian widgets are small."]
    assert src.citing("s2", A)[0]["ids"]["s2"] == C
    assert src.citing("doi", "10.1000/unknown") == []  # 404


def test_long_contexts_cut(env, monkeypatch):
    import lit_fakes
    rows = lit_fakes.S2C["citations"][A]
    monkeypatch.setitem(rows[0], "contexts", ["x" * 1000, "y", "z", "w"])
    cit = s2(env).citing("s2", A)
    assert [len(c) for c in cit[0]["edge"]["contexts"]] == [400, 1, 1]


def test_unpaywall_locations(env):
    cat, clock, tr, st = env
    up = Unpaywall(Client("unpaywall", cat, st, tr, clock, KEYS))
    assert up.locations("10.1000/old") == [
        {"url": "https://repo.example.org/old.pdf", "license": "cc-by", "source": "unpaywall"},
        {"url": "https://mirror.example.net/old-copy.pdf", "license": None, "source": "unpaywall"}]
    assert up.locations("10.1000/odd") == [] and up.locations("10.1000/missing") == []
    assert tr.calls[0]["path"] == "/v2/10.1000/old" and tr.calls[0]["params"]["email"] == "x@example.invalid"
    assert up.locations("not a doi") == []


def test_unexpected_container_is_reported(env):
    _, _, tr, _ = env
    tr.fail["api.openalex.org"] = [(200, {}, b'{"meta": {}, "items": []}')]
    with pytest.raises(ProviderError) as ei:
        oa(env).search("widgets")
    assert ei.value.status == "unexpected_response" and "['items', 'meta']" in str(ei.value)
    tr.fail["api.semanticscholar.org"] = [(400, {}, b'{"error": "Unrecognized or unsupported fields"}')]
    with pytest.raises(ProviderError) as ei:
        s2(env).search("widgets")
    assert ei.value.status == 400
