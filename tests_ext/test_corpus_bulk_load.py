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
    assert ca == cb and cb["vector"] == 0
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
    assert s.fts_totals()[0] == s.counts()["chunk"] and not s._has_df  # first change dropped chunk_df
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


def _copies(docs, n):
    """Each doc ``n`` times under other ids: equal texts, so scores tie across copies."""
    import hashlib
    out = []
    for k in range(n):
        for d in docs:
            ch = chunk_paper(d)
            pid = hashlib.sha256(f"{ch['paper']['paper_id']}|{k}".encode()).hexdigest()[:16]
            ch["paper"] = {**ch["paper"], "paper_id": pid}
            ch["chunks"] = [{**c, "paper_id": pid, "chunk_id": hashlib.sha256(f"{c['chunk_id']}|{k}".encode())
                             .hexdigest()[:24]} for c in ch["chunks"]]
            out.append(ch)
    return out


def test_fast_ranking_equals_the_exact_query_with_ties(tmp_path):
    s = open_db(tmp_path / "c.sqlite")
    s.bulk_load(_copies(fixture_docs(4), 3))
    s.finish_bulk()
    assert s.kinds_present() == {"paper", "passage", "table", "equation", "figure"}
    from paperparse_ext.corpus.chunker import KINDS
    from paperparse_ext.corpus.search import fts_query
    calls = []
    real = s._execute
    s._execute = lambda sql, args: calls.append("WHERE b = ?" in sql) or real(sql, args)
    fast = {}
    for q in QUERIES:
        for limit in (1, 2, 3, 5, 8, 25, 50):
            fast[q, limit] = s.bm25_chunks(fts_query(q), kinds=list(KINDS), paper_id=None, limit=limit)
    assert True in calls  # ties at the cut were resolved by the tie query
    with s.conn:
        s.conn.execute("DELETE FROM meta WHERE key = 'kinds'")  # forces the exact query
    for (q, limit), got in fast.items():
        assert got == s.bm25_chunks(fts_query(q), kinds=list(KINDS), paper_id=None, limit=limit), (q, limit)
    s.close()


def test_kinds_and_df_follow_replace_paper(tmp_path):
    docs = fixture_docs(3)
    s = _bulk(tmp_path / "c.sqlite", docs[:2])
    d = docs[2]
    d["blocks"][5]["md"] = d["blocks"][5]["text"] = "A brandnewterm appears."
    s.replace_paper(chunk_paper(d))
    assert s.term_stats(["brandnewterm"]) == {"brandnewterm": 1}  # not in chunk_df: found in the vocabulary
    with s.conn:
        s.conn.execute("UPDATE meta SET value = '[\"paper\"]' WHERE key = 'kinds'")
    s.replace_paper(chunk_paper(docs[0]))
    assert s.kinds_present() == {"paper", "passage", "table", "equation", "figure"}
    s.close()


def _old_query(s, fts, kinds, paper_id, limit, filters=None):
    """The ranking query before PKG-172's rewrite: join first, order by bm25 then chunk_id."""
    from paperparse_ext.corpus.db import _row_to_chunk
    sql = ("SELECT c.*, p.title AS title, bm25(chunk_fts, 0, 0, 0, 2.0, 2.0, 1.0, 1.0) AS bm25 FROM chunk_fts "
           "JOIN chunk c ON c.chunk_id = chunk_fts.chunk_id JOIN paper p ON p.paper_id = c.paper_id "
           f"WHERE chunk_fts MATCH ? AND chunk_fts.kind IN ({','.join('?' * len(kinds))})")
    args = [fts, *kinds]
    if paper_id is not None:
        sql += " AND chunk_fts.paper_id = ?"
        args.append(paper_id)
    f, fa = s._filter_sql(filters, "chunk_fts.paper_id")
    sql += f + " ORDER BY bm25, c.chunk_id LIMIT ?"
    return [_row_to_chunk(r) for r in s.conn.execute(sql, [*args, *fa, limit])]


def test_fast_path_with_filters_and_paper_id_equals_the_old_query(tmp_path):
    from paperparse_ext.corpus.chunker import KINDS
    from paperparse_ext.corpus.search import fts_query
    s = open_db(tmp_path / "f.sqlite")
    s.bulk_load(_copies(fixture_docs(4), 3))  # ties across copies
    s.finish_bulk()
    pids = [r[0] for r in s.conn.execute("SELECT paper_id FROM paper ORDER BY paper_id")]
    s.set_attrs({"paper_id": p, "year": 2010 + i % 12, "categories": ["cs.CL"] if i % 2 else ["cs.LG"]}
                for i, p in enumerate(pids) if i % 5)
    n = 0
    for q in QUERIES[:10]:
        fts = fts_query(q)
        for kinds in (list(KINDS), ["passage"], ["paper", "table"]):
            for pid in (None, pids[3]):
                for filters in (None, {"year_from": 2015}, {"categories": ["cs.LG"], "year_to": 2018}):
                    for limit in (1, 3, 10, 50):
                        got = s.bm25_chunks(fts, kinds=kinds, paper_id=pid, limit=limit, filters=filters)
                        assert got == _old_query(s, fts, kinds, pid, limit, filters), (q, kinds, pid, filters, limit)
                        n += 1
    assert n == 720
    s.close()
