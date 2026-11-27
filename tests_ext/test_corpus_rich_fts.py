"""PKG-20261127-176: rich records in the SQLite store — ``cite_fts`` / ``row_fts`` and their search
methods, the citation hold-out, deletes, the ``context`` FTS column, older files."""

from __future__ import annotations

import sqlite3

import pytest

from corpus_helpers import make_doc

from paperparse_ext.corpus.chunker import RichConfig, chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import DEFAULT_KINDS, fts_query, search


def _paper(sha_char: str, title: str, paragraph: str, *, table_caption="Table 1: CAPTIONWORD results."):
    d = make_doc()
    d["source"]["sha256"] = sha_char * 16 + "0" * 48
    for b in d["blocks"]:
        if b["role"] == "title":
            b["text"] = b["md"] = title
        if b["id"] == "p000-b005":
            b["text"] = b["md"] = paragraph
        if b["id"] == "p001-b007":
            b["text"] = b["md"] = table_caption
    return d


A, B, C = "a" * 16, "b" * 16, "c" * 16


def _refs(citing: str, block: str, cited: str, *sentences: int) -> dict:
    return {"paper_id": citing, "entries": [{"ordinal": 0, "ref_id": "r001", "status": "in_corpus", "paper_id": cited}],
            "mentions": [{"block_id": block, "ordinal": 0, "sentence_index": i} for i in sentences]}


@pytest.fixture()
def store(tmp_path):
    s = open_db(tmp_path / "c.sqlite")
    docs = {A: _paper("a", "Paper A", "Gizmo methods [1] beat zorbling. Table 1 lists the ZETAWORD scores."),
            B: _paper("b", "Paper B", "We introduce zorbling here."),
            C: _paper("c", "Paper C", "Zorbling [1] is slow according to us.")}
    rich = RichConfig()
    chunked = {A: chunk_paper(docs[A], refs=_refs(A, "p000-b005", B, 0), rich=rich, cited_titles={B: "Paper B"}),
               B: chunk_paper(docs[B], rich=rich),
               C: chunk_paper(docs[C], refs=_refs(C, "p000-b005", B, 0), rich=rich, cited_titles={B: "Paper B"})}
    s.bulk_load(chunked[k] for k in (B, A, C))  # papers first ...
    for k in (A, C):  # ... then the citation contexts (as the lex stage does)
        s.bulk_load_cites(chunked[k]["cite_contexts"])
    s.finish_bulk()
    yield s, chunked
    s.close()


def test_context_and_row_search(store):
    s, chunked = store
    hits = s.context_search(fts_query("zorbling"), limit=10)
    assert {h["paper_id"] for h in hits} == {B} and len(hits) == 2
    assert {h["meta"]["citing_paper_id"] for h in hits} == {A, C} and all(h["title"] == "Paper B" for h in hits)
    assert [h["chunk_id"] for h in hits] == sorted([h["chunk_id"] for h in hits], key=lambda c: (
        next(x["bm25"] for x in hits if x["chunk_id"] == c), c))
    held = s.context_search(fts_query("zorbling"), limit=10, exclude_citing=A)
    assert [h["meta"]["citing_paper_id"] for h in held] == [C]
    assert s.context_search(fts_query("zorbling"), limit=10, exclude_citing=[A, C]) == []
    with pytest.raises(ValueError):
        s.context_search(fts_query("zorbling"), limit=10, exclude_citing=[str(i) for i in range(32_001)])
    rows = s.row_search(fts_query("row17"), limit=5)
    assert rows and all(r["kind"] == "table_row" for r in rows) and {r["paper_id"] for r in rows} == {A, B, C}
    assert s.row_search(fts_query("row17"), limit=5, paper_id=A)[0]["paper_id"] == A
    assert rows[0]["meta"]["table_object_id"] == rows[0]["object_id"] and rows[0]["meta"]["row"] == 18
    c = s.counts()
    n_rows = sum(len([x for x in ch["chunks"] if x["kind"] == "table_row"]) for ch in chunked.values())
    assert c["cite_fts"] == 2 and c["row_fts"] == n_rows == 120
    assert c["chunk_fts"] == c["chunk"] - n_rows - 2 == s.n_chunks()  # meta.n_chunks counts chunk_fts only
    assert s.kinds_present() == set(DEFAULT_KINDS)


def test_own_kinds_stay_out_of_search_and_chunk_fts(store):
    s, _ = store
    out = search(s, "row17", mode="bm25", k=25)
    assert out["hits"] and all(h["kind"] not in ("table_row", "cite_context") for h in out["hits"])
    for k in ("cite_context", "table_row"):
        with pytest.raises(ValueError, match="own FTS"):
            search(s, "zorbling", mode="bm25", kinds=[k])
    sec = search(s, "zorbling", mode="bm25", kinds=["section"])["hits"]
    assert sec and all(h["kind"] == "section" for h in sec)


def test_context_column_is_searchable(store):
    s, chunked = store
    tab = next(c for c in chunked[A]["chunks"] if c["kind"] == "table")
    assert "ZETAWORD" in tab["context"] and "ZETAWORD" not in tab["body"]
    hits = search(s, "ZETAWORD", mode="bm25", kinds=["table"])["hits"]
    assert [h["chunk_id"] for h in hits] == [tab["chunk_id"]]
    assert s.get_chunk(tab["chunk_id"])["context"] == tab["context"]
    zero = search(s, "ZETAWORD", mode="bm25", kinds=["table"], params={"bm25_weights": {"context": 0}})["hits"]
    assert [h["score"] for h in zero] == [0.0] and hits[0]["score"] > 0  # weight 0: the context column adds nothing


def test_delete_removes_contexts_where_cited_or_citing(store):
    s, chunked = store
    s.delete_paper(A)  # A is citing: its context about B goes
    assert [h["meta"]["citing_paper_id"] for h in s.context_search(fts_query("zorbling"), limit=10)] == [C]
    assert s.get_chunk(chunked[A]["cite_contexts"][0]["chunk_id"]) is None
    n = s.n_chunks()
    s.delete_paper(B)  # B is cited: C's context about B goes too
    assert s.context_search(fts_query("zorbling"), limit=10) == []
    assert s.counts()["cite_fts"] == 0 and s.n_chunks() == n - len([x for x in chunked[B]["chunks"]
                                                                     if x["kind"] != "table_row"])


def test_replace_keeps_contexts_about_the_paper_and_replaces_its_own(store):
    s, chunked = store
    s.replace_paper(chunked[B])  # re-index the cited paper: contexts others wrote about it stay
    assert len(s.context_search(fts_query("zorbling"), limit=10)) == 2
    again = dict(chunked[A], cite_contexts=[])
    out = s.replace_paper(again)  # re-index a citing paper without contexts: its old ones go
    assert out["cite_context"] == 0
    assert [h["meta"]["citing_paper_id"] for h in s.context_search(fts_query("zorbling"), limit=10)] == [C]
    s.replace_paper(chunked[A])
    assert len(s.context_search(fts_query("zorbling"), limit=10)) == 2
    orphan = dict(chunked[A], cite_contexts=[dict(chunked[A]["cite_contexts"][0], paper_id="f" * 16,
                                                  chunk_id="x" * 24)])
    assert s.replace_paper(orphan)["cite_context"] == 0  # a cited paper not in the file: not inserted


def test_older_files_open_and_search(tmp_path):
    """A two-column ``chunk_fts`` file without ``chunk.context`` (before PKG-172 / 176)."""
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE chunk(chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, kind TEXT NOT NULL, ordinal INTEGER NOT NULL,
      section_id TEXT, section_path TEXT, page_start INTEGER, page_end INTEGER, bbox TEXT, object_id TEXT,
      block_ids TEXT, header TEXT, body TEXT, text_embed TEXT, text_sha256 TEXT, n_tokens_est INTEGER, meta TEXT);
    CREATE VIRTUAL TABLE chunk_fts USING fts5(chunk_id UNINDEXED, paper_id UNINDEXED, kind UNINDEXED, header, body,
      tokenize='unicode61 remove_diacritics 2');
    CREATE VIRTUAL TABLE reference_fts USING fts5(paper_id UNINDEXED, ref_id UNINDEXED, text,
      tokenize='unicode61 remove_diacritics 2');
    """)
    con.close()
    s = open_db(db)
    assert s.legacy_fts and not s._has_context
    s.replace_paper(chunk_paper(_paper("a", "Paper A", "Gizmo methods. Table 1 lists the ZETAWORD scores."),
                                rich=RichConfig()))
    assert s._has_context  # added on the first write
    assert search(s, "gizmo", mode="bm25")["hits"]
    assert search(s, "ZETAWORD", mode="bm25", kinds=["table"])["hits"] == []  # no context column: no match
    assert s.row_search(fts_query("row17"), limit=3)
    s.close()
    s = open_db(db)
    assert search(s, "gizmo", mode="bm25")["hits"] and s.context_search(fts_query("gizmo"), limit=3) == []
    s.close()


# --- review fixes: indexed ownership, vectors, counts, exact re-scoring with contexts ----------------

def _vec_rows(s, ids, model="m"):
    return [{"chunk_id": c, "paper_id": s.get_chunk(c)["paper_id"], "model_id": model, "dim": 2, "dtype": "float16",
             "text_sha256": s.get_chunk(c)["text_sha256"], "vec": b"\0" * 4} for c in ids]


def test_context_deletes_use_indexes(store):
    s, _ = store
    plans = []
    for sql, args in (("SELECT chunk_id, fts_rowid FROM cite_src WHERE citing_paper_id = ?", (A,)),
                      ("SELECT s.chunk_id, s.fts_rowid FROM chunk k CROSS JOIN cite_src s ON s.chunk_id = k.chunk_id "
                       "WHERE k.paper_id = ? AND k.kind = 'cite_context'", (B,)),
                      ("DELETE FROM cite_fts WHERE rowid IN (?)", (1,)),
                      ("DELETE FROM cite_src WHERE chunk_id IN (?)", ("x",)),
                      ("DELETE FROM vector WHERE chunk_id IN (?)", ("x",))):
        plan = [r[3] for r in s.conn.execute("EXPLAIN QUERY PLAN " + sql, args)]
        plans.append(plan)
        # an FTS5 table always reports SCAN; "INDEX 0:=" is its rowid lookup ("INDEX 0:" = a full scan)
        assert not any(p.startswith("SCAN") and not p.endswith("VIRTUAL TABLE INDEX 0:=") for p in plan), (sql, plan)
    full = [r[3] for r in s.conn.execute("EXPLAIN QUERY PLAN DELETE FROM cite_fts WHERE citing_paper_id = ?", (A,))]
    assert full == ["SCAN cite_fts VIRTUAL TABLE INDEX 0:"]  # what the deletes no longer do
    assert s.counts()["cite_fts"] == s.conn.execute("SELECT count(*) FROM cite_src").fetchone()[0] == 2


def test_context_vectors_follow_their_rows(store):
    s, chunked = store
    ctx_a = chunked[A]["cite_contexts"][0]["chunk_id"]
    ctx_c = chunked[C]["cite_contexts"][0]["chunk_id"]
    s.put_vectors(_vec_rows(s, [ctx_a, ctx_c]))
    s.replace_paper(chunked[B])  # re-index the cited paper: the contexts about it keep their vectors
    assert set(s.vector_models()) == {"m"} and s.vector_models()["m"] == 2
    s.replace_paper(dict(chunked[A], cite_contexts=[]))  # A stops writing its context: row and vector go
    assert [tuple(r) for r in s.conn.execute("SELECT chunk_id FROM vector")] == [(ctx_c,)]
    s.delete_paper(B)  # the cited paper goes: C's context about it and its vector go too
    assert s.vector_models() == {} and s.conn.execute("SELECT count(*) FROM cite_src").fetchone()[0] == 0


def test_laptop_embedding_and_counts_skip_own_kinds(tmp_path):
    s = open_db(tmp_path / "r.sqlite")
    s.replace_paper(chunk_paper(_paper("a", "Paper A", "Some text."), rich=RichConfig()))
    kinds = {r["chunk_id"]: s.get_chunk(r["chunk_id"])["kind"] for r in s.chunks_for_embedding("m")}
    assert kinds and "table_row" not in kinds.values() and "section" in kinds.values()
    assert {s.get_chunk(r["chunk_id"])["kind"] for r in s.chunks_for_embedding("m", kinds=["table_row"])} == {"table_row"}
    assert s._meta("n_chunks") is None  # not bulk-loaded: the count fallback
    assert s.n_chunks() == s.counts()["chunk_fts"] < s.counts()["chunk"]
    s.close()


def test_exact_rescoring_with_a_filled_context_column(store):
    from paperparse_ext.corpus import ftsplan
    s, _ = store
    n_ctx = s.conn.execute("SELECT count(*) FROM chunk_fts WHERE context != ''").fetchone()[0]
    assert n_ctx >= 1
    worst, seen = 0.0, 0
    for terms in (["ZETAWORD"], ["table", "scores"], ["zorbling", "ZETAWORD", "widgets"], ["lists", "results"]):
        toks = ftsplan.query_tokens(" ".join(terms), s.tokenizer)
        rows = s.bm25_chunks(ftsplan.fts_string(toks), kinds=list(DEFAULT_KINDS), paper_id=None, limit=1000,
                             with_fts=True)
        inputs = s.exact_bm25_inputs(rows, toks)
        again = {r["chunk_id"]: r["bm25"] for r in ftsplan.rescore(rows, toks, inputs, k1=1.2, b=0.75,
                                                                     weights=s.column_weights(None))}
        seen += sum(1 for r in rows if r["_fts"].get("context"))
        worst = max([worst] + [abs(again[r["chunk_id"]] - r["bm25"]) for r in rows])
    assert seen >= 1 and worst <= 1e-9
