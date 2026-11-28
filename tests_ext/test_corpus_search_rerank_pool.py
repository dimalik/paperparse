"""PKG-179: ``search(..., rerank_pool=N)`` / ``params.rerank_pool`` / ``params.rerank_doc_chars`` on the record
path (PKG-172/174) and on the list path (PKG-178): exactly N documents reach the reranker, the units beyond
it keep their fused order, the knobs are echoed with their effective values, defaults change nothing."""

from __future__ import annotations

import json

import pytest

from lex_helpers import StubEmbedder, fixture_docs

from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search

Q = "attention head token query"


class Spy:
    """Scores by position, reversed (the reranker turns the fused order around); records what it saw."""

    model_id = "spy/rr"

    def __init__(self):
        self.seen: list[list[str]] = []

    def rerank(self, query, docs):
        self.seen.append(list(docs))
        return [float(i) for i in range(len(docs))]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    s = open_db(tmp_path_factory.mktemp("rp") / "c.sqlite")
    for d in fixture_docs(12):
        s.replace_paper(chunk_paper(d))
    emb = StubEmbedder()
    emb.put_all(s)
    yield s, emb
    s.close()


def ids(out):
    return [h["chunk_id"] for h in out["hits"]]


def test_rerank_pool_20_of_50_record_path(built):
    s, emb = built
    fused = search(s, Q, embedder=emb, k=25, pool=50)
    spy = Spy()
    out = search(s, Q, embedder=emb, k=25, pool=50, reranker=spy, rerank_pool=20)
    assert len(spy.seen) == 1 and len(spy.seen[0]) == 20
    assert ids(out)[:20] == ids(fused)[:20][::-1]  # the reranked block
    assert ids(out)[20:] == ids(fused)[20:25]      # hits 21+ keep the fused order
    assert all(h.get("reranked") is False for h in out["hits"][20:])
    assert all("reranked" not in h for h in out["hits"][:20])
    assert out["rerank_pool"] == 20 and out["mode"] == "hybrid+rerank" and "rerank_source" not in out


def test_rerank_pool_20_of_50_list_path(built):
    s, emb = built
    fused = search(s, Q, embedder=emb, k=25, pool=50, lists=["chunk-bm25", "chunk-dense"])
    spy = Spy()
    out = search(s, Q, embedder=emb, k=25, pool=50, lists=["chunk-bm25", "chunk-dense"], reranker=spy,
                 rerank_pool=20)
    assert len(spy.seen[0]) == 20
    assert ids(out)[:20] == ids(fused)[:20][::-1] and ids(out)[20:] == ids(fused)[20:25]
    assert out["params"]["rerank_pool"] == 20 and out["params"]["rerank_doc_chars"] == 2000


def test_default_rerank_pool_is_the_pool(built):
    s, emb = built
    a, b = Spy(), Spy()
    x = search(s, Q, embedder=emb, k=8, pool=30, reranker=a)
    y = search(s, Q, embedder=emb, k=8, pool=30, reranker=b, rerank_pool=None)
    assert x == y and len(a.seen[0]) == 30 and "rerank_pool" not in x
    z = search(s, Q, embedder=emb, k=8, pool=30, reranker=Spy(), rerank_pool=30)  # = pool: same ids
    assert ids(z) == ids(x) and z["rerank_pool"] == 30


def test_no_reranker_rerank_pool_changes_nothing(built):
    s, emb = built
    a = search(s, Q, embedder=emb, k=8)
    assert search(s, Q, embedder=emb, k=8, rerank_pool=None) == a
    assert search(s, Q, embedder=emb, k=8, rerank_pool=20) == a  # R-0 control: no reranker, no effect


def test_a_rerank_pool_above_the_pool_raises_it(built):
    s, emb = built
    spy = Spy()
    out = search(s, Q, embedder=emb, k=5, pool=50, reranker=spy, params={"rerank_pool": 100})
    assert len(spy.seen[0]) == 100
    assert out["params"]["pool"] == 100 and out["params"]["rerank_pool"] == 100


def test_params_and_argument_must_agree(built):
    s, emb = built
    out = search(s, Q, embedder=emb, k=5, reranker=Spy(), rerank_pool=20, params={"rerank_pool": 20})
    assert out["params"]["rerank_pool"] == 20
    with pytest.raises(ValueError, match="disagree"):
        search(s, Q, embedder=emb, k=5, reranker=Spy(), rerank_pool=20, params={"rerank_pool": 30})
    for bad in (0, -1, 1.5, "x", 40_000):
        with pytest.raises(ValueError):
            search(s, Q, embedder=emb, k=5, reranker=Spy(), params={"rerank_pool": bad})
    with pytest.raises(ValueError):
        search(s, Q, embedder=emb, k=5, reranker=Spy(), params={"rerank_doc_chars": 0})


def test_a_smaller_rerank_pool_keeps_more_of_the_fused_order(built):
    """Direction (addendum Part B): rerank_pool = 1 leaves the fused order as it is; the default pool lets a
    reranker that reverses the order put another record first."""
    s, emb = built
    fused = search(s, Q, embedder=emb, k=8)
    assert ids(search(s, Q, embedder=emb, k=8, reranker=Spy(), rerank_pool=1)) == ids(fused)
    assert ids(search(s, Q, embedder=emb, k=8, reranker=Spy()))[0] != ids(fused)[0]


def test_rerank_doc_chars_cuts_the_documents_and_is_echoed(built):
    s, emb = built
    spy = Spy()
    out = search(s, Q, embedder=emb, k=5, reranker=spy, params={"rerank_doc_chars": 40})
    assert max(len(d) for d in spy.seen[0]) <= 40
    assert out["params"]["rerank_doc_chars"] == 40 and out["params"]["rerank_pool"] == 50
    default = Spy()
    search(s, Q, embedder=emb, k=5, reranker=default)
    assert max(len(d) for d in default.seen[0]) > 40  # by default search cuts nothing (the reranker does)


def test_rerank_doc_chars_direction_on_a_constructed_case(built):
    """A reranker that counts a query word: with a short cut, a record whose word occurs only late in its
    text loses its rerank score (the cut removes what the reranker would read)."""
    s, emb = built

    class Count:
        model_id = "count"

        def rerank(self, query, docs):
            return [float(d.lower().count("token")) for d in docs]

    long_ = search(s, Q, embedder=emb, k=8, reranker=Count())
    short = search(s, Q, embedder=emb, k=8, reranker=Count(), params={"rerank_doc_chars": 30})
    assert [h["score"] for h in short["hits"]] != [h["score"] for h in long_["hits"]]
    assert sum(h["score"] for h in short["hits"]) <= sum(h["score"] for h in long_["hits"])


def test_echo_only_with_a_reranker_or_a_rerank_knob(built):
    s, emb = built
    plain = search(s, Q, embedder=emb, k=5, params={})
    assert "rerank_pool" not in plain["params"] and "rerank_doc_chars" not in plain["params"]
    with_rr = search(s, Q, embedder=emb, k=5, params={}, reranker=Spy())
    assert with_rr["params"]["rerank_pool"] == 50 and with_rr["params"]["rerank_doc_chars"] == 2000
    asked = search(s, Q, embedder=emb, k=5, params={"rerank_pool": 20})
    assert asked["params"]["rerank_pool"] == 20 and asked["params"]["requested"] == {"rerank_pool": 20}
    json.dumps(with_rr)


def test_rerank_source_and_fallback_note(built):
    s, emb = built
    spy = Spy()
    spy.source = "local"
    out = search(s, Q, embedder=emb, k=5, reranker=spy)
    assert out["rerank_source"] == "local" and "degraded" not in out
    fb = Spy()
    fb.source = "hosted"
    fb.degraded_note = "rerank: local endpoint unavailable, hosted fallback qwen/qwen3-reranker-8b"
    out = search(s, Q, embedder=emb, k=5, reranker=fb, target="passage")
    assert out["rerank_source"] == "hosted" and out["degraded"] == [fb.degraded_note]
