"""PKG-20261127-172: bulk load, vocabulary, planner switch, tokenizer variants."""

from __future__ import annotations

import pytest

from lex_helpers import QUERIES, fixture_docs

from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import TOKENIZERS, open_db
from paperparse_ext.corpus.search import search


def _bulk(path, docs, tokenizer=None):
    s = open_db(path, tokenizer=tokenizer)
    s.bulk_load(chunk_paper(d) for d in docs)
    s.finish_bulk()
    return s


def test_bulk_and_replace_give_identical_bm25_results(tmp_path):
    docs = fixture_docs(10)
    a = open_db(tmp_path / "a.sqlite")
    for d in docs:
        a.replace_paper(chunk_paper(d))
    b = _bulk(tmp_path / "b.sqlite", docs)
    assert len(QUERIES) == 20
    for q in QUERIES:
        for kw in ({}, {"group": "paper", "k": 10}, {"k": 25}):
            assert search(a, q, mode="bm25", **kw) == search(b, q, mode="bm25", **kw), (q, kw)
    ca, cb = a.counts(), b.counts()
    assert ca == cb and cb["vector"] == 0 and cb["chunk_len"] == cb["chunk"]
    a.close()
    b.close()


def test_bulk_load_refuses_a_non_empty_database(tmp_path):
    s = open_db(tmp_path / "c.sqlite")
    s.replace_paper(chunk_paper(fixture_docs(1)[0]))
    with pytest.raises(ValueError, match="fresh database"):
        s.bulk_load([chunk_paper(fixture_docs(2)[1])])
    s.close()


def test_finish_bulk_leaves_delete_journal_vocab_and_meta(tmp_path):
    s = open_db(tmp_path / "c.sqlite")
    s.bulk_load(chunk_paper(d) for d in fixture_docs(3))
    assert s.journal_mode() == "off"
    s.bulk_load(chunk_paper(d) for d in fixture_docs(5)[3:])  # a second batch is allowed
    fin = s.finish_bulk()
    assert s.journal_mode() == "delete" and fin["n_chunks"] == s.counts()["chunk"] == s.n_chunks()
    assert s._meta("bulk_loaded_at") is None  # no wall clock unless asked
    v = s.vocab_summary(5)
    assert v["size"] > 50 and len(v["top"]) == 5 and v["top"][0]["doc"] >= v["top"][-1]["doc"]
    st = s.term_stats(["widgets", "Widgets", "zzzqqq", "café"])
    assert st["widgets"] == st["Widgets"] > 0 and "zzzqqq" not in st
    assert st.get("café") == s.term_stats(["cafe"]).get("cafe")  # diacritics folded like FTS5
    s.close()
    s = open_db(tmp_path / "c.sqlite")  # a later open keeps working and is not in bulk mode
    assert s.journal_mode() == "delete" and s.n_chunks() == fin["n_chunks"]
    s.close()


def test_replace_after_bulk_keeps_meta_counts(tmp_path):
    docs = fixture_docs(4)
    s = _bulk(tmp_path / "c.sqlite", docs[:3])
    n0 = s.n_chunks()
    s.replace_paper(chunk_paper(docs[3]))
    s.replace_paper(chunk_paper(docs[0]))  # re-index: no change
    assert s.n_chunks() == s.counts()["chunk"] > n0
    rows, avg = s.len_stats()
    assert rows == s.counts()["chunk_len"]
    s.delete_paper(chunk_paper(docs[3])["paper"]["paper_id"])
    assert s.n_chunks() == s.counts()["chunk"] == n0
    s.close()


def _set_n(s, n):
    with s.conn:
        s.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('n_chunks', ?)", (str(n),))


def test_planner_auto_switches_at_200k_records(tmp_path):
    s = _bulk(tmp_path / "c.sqlite", fixture_docs(6))
    real = s.n_chunks()
    _set_n(s, 199_999)
    out = search(s, "gradient loss widgets", mode="bm25")
    assert "planner" not in out
    _set_n(s, 200_000)
    out = search(s, "gradient loss widgets zzzunknown", mode="bm25")
    pl = out["planner"]
    assert set(pl) == {"kept", "dropped", "postings"} and pl["kept"]
    assert {"term": "zzzunknown", "doc": 0, "why": "unknown"} in pl["dropped"]
    assert pl["postings"] == sum(s.term_stats(pl["kept"]).values())
    assert "planner" not in search(s, "gradient loss widgets", mode="bm25", planner="off")
    assert "planner" not in search(s, "gradient loss", mode="bm25", params={"planner_budget": "off"})
    # all tokens unknown: no lexical hits, not an error
    out = search(s, "zzzq qqzz", mode="bm25")
    assert out["hits"] == [] and [d["why"] for d in out["planner"]["dropped"]] == ["unknown", "unknown"]
    _set_n(s, real)
    s.close()


def test_planner_knobs_change_the_plan(tmp_path):
    s = _bulk(tmp_path / "c.sqlite", fixture_docs(6))
    q = "widgets gradient loss sentence"
    full = search(s, q, mode="bm25", planner="on", params={"planner_max_df": 1.0})["planner"]
    small = search(s, q, mode="bm25", planner="on", params={"planner_budget": 1, "planner_max_df": 1.0})["planner"]
    assert len(full["kept"]) == 4 and len(small["kept"]) == 2 and small["postings"] < full["postings"]
    one = search(s, q, mode="bm25", planner="on", params={"planner_budget": 1, "planner_min_terms": 1,
                                                         "planner_max_df": 1.0})["planner"]
    assert len(one["kept"]) == 1
    tight = search(s, q, mode="bm25", planner="on", params={"planner_max_df": 0.01})["planner"]
    assert any(d["why"] == "max_df" for d in tight["dropped"])
    low = search(s, q, mode="bm25", params={"planner_min_records": 0})
    assert "planner" in low and low["params"]["planner_min_records"] == 0
    s.close()


def test_tokenizer_variants(tmp_path):
    assert len(TOKENIZERS) == 3
    docs = fixture_docs(3)
    docs[0]["blocks"][5]["md"] = docs[0]["blocks"][5]["text"] = "The runners kept running. A self-zorbing layer."
    base = _bulk(tmp_path / "d.sqlite", docs)
    porter = _bulk(tmp_path / "p.sqlite", docs, tokenizer="porter unicode61 remove_diacritics 2")
    dash = _bulk(tmp_path / "t.sqlite", docs, tokenizer="unicode61 remove_diacritics 2 tokenchars '-_'")
    assert porter.tokenizer.startswith("porter") and porter._meta("fts_tokenizer") == porter.tokenizer
    assert not search(base, "runs", mode="bm25", kinds=["passage"])["hits"]
    assert search(porter, "runs", mode="bm25", kinds=["passage"])["hits"]  # stemming
    assert search(dash, "self-zorbing", mode="bm25", kinds=["passage"])["hits"]
    assert not search(dash, "zorbing", mode="bm25", kinds=["passage"])["hits"]  # one token with "-"
    assert search(base, "zorbing", mode="bm25", kinds=["passage"])["hits"]
    st = porter.term_stats(["running"])
    assert st["running"] == porter.term_stats(["runs"])["runs"]
    with pytest.raises(ValueError, match="built with tokenizer"):
        open_db(tmp_path / "p.sqlite", tokenizer="unicode61 remove_diacritics 2")
    with pytest.raises(ValueError, match="unknown tokenizer"):
        open_db(tmp_path / "x.sqlite", tokenizer="trigram")
    for s in (base, porter, dash):
        s.close()


def test_query_timeout(tmp_path):
    from paperparse_ext.corpus.db import QueryTimeout
    s = _bulk(tmp_path / "c.sqlite", fixture_docs(4))
    s.PROGRESS_OPS = 1
    with pytest.raises(QueryTimeout):
        with s.deadline(-1):
            search(s, "gradient loss widgets", mode="bm25", planner="off")
    assert search(s, "gradient", mode="bm25")["hits"]  # handler removed afterwards
    s.close()
