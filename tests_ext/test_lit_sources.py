"""PKG-20261126-156: OpenAlex and Semantic Scholar sources over the fake transport. Offline."""

from __future__ import annotations

import pytest

from lit_fakes import OA, FakeClock, FakeTransport
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.config import Credentials
from paperparse_ext.lit.transport import Client, ProviderError, ProviderUnavailable
from paperparse_ext.lit.sources import S2, OpenAlex, openalex_abstract, openalex_record, s2_record

A, B, C, D = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
KEYS = Credentials({"S2_API_KEY": "s2-secret-AAAA1111"})


@pytest.fixture()
def env():
    cat = open_catalog(":memory:")
    clock = FakeClock()
    tr = FakeTransport(clock)
    yield cat, clock, tr
    cat.close()


def oa(env, creds=KEYS):
    cat, clock, tr = env
    return OpenAlex(Client("openalex", cat, tr, clock, creds))


def s2(env, creds=KEYS):
    cat, clock, tr = env
    return S2(Client("s2", cat, tr, clock, creds))


def test_openalex_record_fields():
    r = openalex_record(OA["works"]["W100"])
    assert r["ids"] == {"openalex": "W100", "doi": "10.48550/arxiv.2301.01234"}
    assert (r["title"], r["year"], r["venue"], r["type"], r["cited_by_count"]) == \
        ("Widgets from arXiv", 2023, "arXiv (Cornell University)", "preprint", 12)
    assert r["authors"] == ["Ada Lovelace", "Charles Babbage"] and r["abstract"] == "We study widgets."
    assert r["oa"] == [{"url": "https://arxiv.org/pdf/2301.01234", "license": "cc-by", "source": "openalex"},
                       {"url": "https://arxiv.org/abs/2301.01234", "license": None, "source": "openalex"}]
    assert r["referenced_works"] == ["W200", "W300"] and r["related_works"] == ["W200", "W300"]
    old = openalex_record(OA["works"]["W300"])
    assert old["oa"] == [{"url": "https://example.org/old.pdf", "license": None, "source": "openalex"}]
    assert openalex_record(OA["works"]["W200"])["oa"] == [] and openalex_abstract(None) is None


def test_s2_record_fields():
    from lit_fakes import S2P
    r = s2_record(S2P["papers"][A])
    assert r["ids"] == {"s2": A, "doi": "10.1000/widgets", "arxiv": "2301.01234"}
    assert r["type"] == "conference" and r["cited_by_count"] == 15 and r["venue"] == "Widget Conference"
    assert r["oa"] == [{"url": "https://arxiv.org/pdf/2301.01234", "license": None, "source": "s2"}]
    b = s2_record(S2P["papers"][B])
    assert b["ids"] == {"s2": B, "doi": "10.1000/gadget", "acl": "p19-1001"} and b["oa"] == [] and b["venue"] is None
    assert s2_record({"paperId": None, "title": None}) is None


def test_openalex_search_request_shape(env):
    _, _, tr = env
    recs = oa(env).search("widgets", k=80, year_from=2019, year_to=2023)
    assert [r["ids"]["openalex"] for r in recs] == ["W100", "W200", "W300"]
    p = tr.calls[0]["params"]
    assert p["search"] == "widgets" and p["per_page"] == "50"
    assert p["filter"] == "from_publication_date:2019-01-01,to_publication_date:2023-12-31"
    assert p["select"].endswith(",best_oa_location") and "relevance_score" in p["select"]
    oa(env).search("x" * 2500, k=10, semantic=True)
    p = tr.calls[1]["params"]
    assert len(p["search.semantic"]) == 2000 and "search" not in p and "filter" not in p


def test_openalex_lookup_citing_references_recommend(env):
    cat, clock, tr = env
    src = oa(env)
    assert src.lookup("doi", "10.1000/gadget")["ids"]["openalex"] == "W200"
    assert src.lookup("arxiv", "2301.01234")["ids"]["openalex"] == "W100"
    assert src.lookup("openalex", "W999") is None and src.lookup("s2", A) is None
    assert tr.calls[1]["path"] == "/works/doi:10.48550/arxiv.2301.01234"
    assert "relevance_score" not in tr.calls[0]["params"]["select"]
    n = len(tr.calls)
    cit = src.citing("W100", limit=500, sort="year", year_from=2020)
    p = tr.calls[n]["params"]
    assert p["filter"] == "cites:W100,from_publication_date:2020-01-01" and p["per_page"] == "100"
    assert p["sort"] == "publication_date:desc" and [r["ids"]["openalex"] for r in cit] == ["W400", "W500"]
    assert src.citing("W100")[0]["ids"]["openalex"] == "W400"
    assert tr.calls[-1]["params"]["sort"] == "cited_by_count:desc"
    refs = src.references("W100", limit=1)
    assert [r["ids"]["openalex"] for r in refs] == ["W200"]
    rel = src.recommend(["W100"], [], limit=5)
    assert [r["ids"]["openalex"] for r in rel] == ["W200", "W300"]
    with pytest.raises(ProviderUnavailable):
        src.title_match("Widgets")


def test_s2_without_key_sends_nothing(env):
    _, _, tr = env
    src = s2(env, Credentials())
    assert not src.available and src.reason == "no_key"
    for call in (lambda: src.search("q"), lambda: src.lookup("doi", "10.1/x"), lambda: src.citing(A),
                 lambda: src.references(A), lambda: src.recommend([A]), lambda: src.title_match("t")):
        with pytest.raises(ProviderUnavailable) as ei:
            call()
        assert ei.value.status == "no_key"
    assert tr.calls == []


def test_s2_calls(env):
    _, _, tr = env
    src = s2(env)
    recs = src.search("widgets", k=500, year_from=2019, year_to=None)
    assert [r["ids"]["s2"] for r in recs] == [A, B]
    p = tr.calls[0]["params"]
    assert p["limit"] == "100" and p["year"] == "2019-" and p["fields"].endswith(",openAccessPdf")
    assert src.lookup("arxiv", "2301.01234")["ids"]["s2"] == A
    assert tr.calls[-1]["path"] == "/graph/v1/paper/ARXIV:2301.01234"
    assert src.lookup("acl", "p19-1001")["ids"]["s2"] == B
    assert src.lookup("doi", "10.1000/none") is None
    refs = src.references(A, limit=10)
    assert [r["ids"]["s2"] for r in refs] == [B, C]
    assert refs[0]["edge"] == {"is_influential": True, "intents": ["methodology", "background"],
                               "contexts": ["ctx one", "ctx two", "ctx three"]}
    assert tr.calls[-1]["params"]["fields"].startswith("contexts,intents,isInfluential,paperId")
    cit = src.citing(A, limit=10)
    assert cit[0]["ids"]["s2"] == C and cit[0]["edge"]["contexts"] == ["As shown by the widget paper, widgets are small."]
    rec = src.recommend([A], [C], limit=5)
    assert [r["ids"]["s2"] for r in rec] == [B, C]
    post = tr.calls[-1]
    assert post["method"] == "POST" and post["params"]["limit"] == "5"
    assert post["body"] == b'{"negativePaperIds":["' + C.encode() + b'"],"positivePaperIds":["' + A.encode() + b'"]}'
    assert src.title_match("Widgets without identifiers") is None  # 404
    tr.match = D
    assert src.title_match("Widgets without identifiers")["ids"]["s2"] == D


def test_long_contexts_cut(env, monkeypatch):
    import lit_fakes
    rows = lit_fakes.S2P["references"][A]
    monkeypatch.setitem(rows[0], "contexts", ["x" * 1000, "y", "z", "w"])
    refs = s2(env).references(A)
    assert [len(c) for c in refs[0]["edge"]["contexts"]] == [400, 1, 1]


def test_unexpected_container_is_reported(env):
    _, _, tr = env
    tr.fail["api.openalex.org"] = [(200, {}, b'{"meta": {}, "items": []}')]
    with pytest.raises(ProviderError) as ei:
        oa(env).search("widgets")
    assert ei.value.status == "unexpected_response" and "['items', 'meta']" in str(ei.value)
    tr.fail["api.semanticscholar.org"] = [(400, {}, b'{"error": "Unrecognized or unsupported fields"}')]
    with pytest.raises(ProviderError) as ei:
        s2(env).search("widgets")
    assert ei.value.status == 400
