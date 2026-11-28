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
    assert out["params"]["rerank_pool"] == 20 and out["params"]["rerank_doc_chars"] is None  # the spy has no cut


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
    """Effective values (C-rules PKG-179): nulls when no rerank ran; what was asked stays under requested."""
    s, emb = built
    plain = search(s, Q, embedder=emb, k=5, params={})
    assert not {"rerank_pool", "rerank_doc_chars", "reranked", "pool_raised"} & set(plain["params"])
    with_rr = search(s, Q, embedder=emb, k=5, params={}, reranker=Spy())
    e = with_rr["params"]
    assert (e["reranked"], e["rerank_model"], e["rerank_source"], e["rerank_pool"], e["rerank_docs"],
            e["rerank_doc_chars"], e["pool_raised"]) == (True, "spy/rr", None, 50, 50, None, False)
    asked = search(s, Q, embedder=emb, k=5, params={"rerank_pool": 20, "rerank_doc_chars": 500})
    e = asked["params"]
    assert e["reranked"] is False and e["rerank_pool"] is None and e["rerank_doc_chars"] is None
    assert e["rerank_model"] is None and e["requested"] == {"rerank_pool": 20, "rerank_doc_chars": 500}
    arg = search(s, Q, embedder=emb, k=5, params={}, rerank_pool=20)
    assert arg["params"]["requested"] == {"rerank_pool": 20} and arg["params"]["rerank_pool"] is None

    class Broken:
        model_id = "broken"

        def rerank(self, query, docs):
            raise RuntimeError("down")

    for kw in ({}, {"target": "passage"}):
        failed = search(s, Q, embedder=emb, k=5, params={"rerank_pool": 20}, reranker=Broken(), **kw)
        e = failed["params"]
        assert e["reranked"] is False and e["rerank_pool"] is None and e["rerank_model"] is None, kw
        assert "fused_score" not in failed["hits"][0] and failed["degraded"][0].startswith("rerank unavailable")
    json.dumps(with_rr)


def test_the_reranker_s_own_cut_is_echoed(built):
    from paperparse_ext.corpus.rerank import EndpointReranker

    def fake(url, body, key):
        return 200, {"results": [{"index": i, "relevance_score": float(len(d))} for i, d in enumerate(body["documents"])]}
    rr = EndpointReranker("http://127.0.0.1:8500/v1", "qwen3-reranker-0.6b", transport=fake)
    s, emb = built
    out = search(s, Q, embedder=emb, k=5, params={}, reranker=rr)
    assert out["params"]["rerank_doc_chars"] == 2000 and out["params"]["rerank_source"] == "local"
    out = search(s, Q, embedder=emb, k=5, params={"rerank_doc_chars": 4000}, reranker=rr)
    assert out["params"]["rerank_doc_chars"] == 4000 and rr.doc_chars == 2000  # per call, not stored


def test_pool_raised_is_echoed(built):
    s, emb = built
    out = search(s, Q, embedder=emb, k=5, pool=50, reranker=Spy(), params={"rerank_pool": 100})
    assert out["params"]["pool_raised"] is True and out["params"]["pool"] == 100
    out = search(s, Q, embedder=emb, k=5, pool=100, reranker=Spy(), params={"rerank_pool": 100})
    assert out["params"]["pool_raised"] is False


def test_fused_score_beside_the_rerank_score(built):
    s, emb = built
    fused = search(s, Q, embedder=emb, k=25, pool=50)
    out = search(s, Q, embedder=emb, k=25, pool=50, reranker=Spy(), rerank_pool=20)
    by_id = {h["chunk_id"]: h["score"] for h in fused["hits"]}
    assert all(h["fused_score"] == by_id[h["chunk_id"]] for h in out["hits"])
    assert all(h["score"] == h["fused_score"] for h in out["hits"][20:])  # not reranked: the fused scale
    assert "fused_score" not in fused["hits"][0]


def test_non_finite_rerank_scores_are_refused(built):
    s, emb = built

    class Nan:
        model_id = "nan"

        def rerank(self, query, docs):
            return [float("nan")] + [1.0] * (len(docs) - 1)

    class Inf:
        model_id = "inf"

        def rerank(self, query, docs):
            return [float("-inf")] * len(docs)

    for r in (Nan(), Inf()):
        out = search(s, Q, embedder=emb, k=5, reranker=r)
        assert out["mode"] == "hybrid" and out["degraded"][0].startswith("rerank unavailable: ValueError")


def test_a_rerank_pool_the_candidates_do_not_fill_is_noted(built):
    s, emb = built
    spy = Spy()
    out = search(s, "widgets", mode="bm25", k=5, reranker=spy, rerank_pool=40)
    n = len(spy.seen[0])
    assert n < 40 and f"rerank: {n} of rerank_pool 40 candidates reached the reranker" in out["degraded"]
    assert "degraded" not in search(s, Q, embedder=emb, k=5, reranker=Spy(), rerank_pool=40)


def test_rerank_source_and_fallback_note(built):
    s, emb = built
    spy = Spy()
    spy.source = "local"
    out = search(s, Q, embedder=emb, k=5, reranker=spy)
    assert out["rerank_source"] == "local" and "degraded" not in out
    fb = Spy()
    fb.source = "hosted"
    fb.requested_model = "qwen3-reranker-4b"
    fb.degraded_note = "rerank: no local endpoint for qwen3-reranker-4b; hosted fallback qwen/qwen3-reranker-8b"
    out = search(s, Q, embedder=emb, k=5, reranker=fb, target="passage")
    assert out["rerank_source"] == "hosted" and out["degraded"] == [fb.degraded_note]
    assert out["rerank_requested_model"] == "qwen3-reranker-4b"


# --- the document cut for paper units -----------------------------------------------------------------

@pytest.fixture(scope="module")
def cards_corpus(tmp_path_factory):
    from cards_helpers import build_corpus
    return build_corpus(tmp_path_factory.mktemp("rp-cards"))


@pytest.mark.parametrize("n,card,body", [(1000, 600, 400), (2000, 1200, 800), (4000, 2400, 1600)])
def test_paper_documents_split_the_cut_60_40(cards_corpus, monkeypatch, n, card, body):
    st = open_db(cards_corpus / "corpus.sqlite")
    try:
        long_card, long_body = "C" * 9000, "B" * 9000
        real_cards, real_chunks, real_papers = st.get_cards, st.get_chunks, st.paper_records

        def get_cards(pids, prof):
            return {p: {**v, "text": long_card} for p, v in real_cards(pids, prof).items()}

        def get_chunks(ids):
            return {k: {**v, "header": "H", "body": long_body} for k, v in real_chunks(ids).items()}

        def paper_records(pids):
            return {k: {**v, "header": "H", "body": long_body} for k, v in real_papers(pids).items()}
        import paperparse_ext.corpus.search as search_mod
        real_lexical = search_mod.lexical

        def lexical(*a, **k):  # the lexical rows carry the records' text: make every body long
            rows, info = real_lexical(*a, **k)
            return [{**r, "header": "H", "body": long_body} for r in rows], info
        monkeypatch.setattr(search_mod, "lexical", lexical)
        monkeypatch.setattr(st, "get_cards", get_cards)
        monkeypatch.setattr(st, "get_chunks", get_chunks)
        monkeypatch.setattr(st, "paper_records", paper_records)
        spy = Spy()
        out = search(st, "widgets", target="paper", mode="bm25", reranker=spy, k=4, params={"rerank_doc_chars": n})
        docs = spy.seen[0]
        # card and body parts at 60 % / 40 %; the whole document is then cut at n (the header line counts)
        assert docs and all(d == ("C" * card + "\nH\n" + "B" * body)[:n] for d in docs)
        assert out["params"]["rerank_doc_chars"] == n
        default = Spy()
        search(st, "widgets", target="paper", mode="bm25", reranker=default, k=4)
        assert all(d == "C" * 1200 + "\nH\n" + "B" * 800 for d in default.seen[0])  # today's split
    finally:
        st.close()


def test_group_paper_with_a_rerank_pool(built):
    """Record units grouped by paper: the reranked block of 20, then the fused tail, then the best record per paper."""
    s, emb = built
    fused = search(s, Q, embedder=emb, k=25, pool=50)  # record order
    spy = Spy()
    out = search(s, Q, embedder=emb, k=10, pool=50, group="paper", reranker=spy, rerank_pool=20)
    assert len(spy.seen[0]) == 20 and out["rerank_pool"] == 20 and out["mode"] == "hybrid+rerank"
    order = ids(fused)[:20][::-1] + ids(fused)[20:]
    want, seen = [], set()
    papers = {h["chunk_id"]: h["paper_id"] for h in fused["hits"]}
    for c in order:
        if papers[c] not in seen:
            seen.add(papers[c])
            want.append(c)
    got = ids(out)
    assert got[:len(want)] == want[:len(got)]
    assert len({h["paper_id"] for h in out["hits"]}) == len(out["hits"])
    assert all("paper_hits" in h and "fused_score" in h for h in out["hits"])
