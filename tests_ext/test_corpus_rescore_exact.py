"""PKG-20261127-172 review (C-rule): BM25 re-scoring at k1 1.2 / b 0.75 reproduces FTS5's built-in
``bm25()`` within 1e-9 for every allowed tokenizer — on edge cases (title + path columns, ``x_i``,
``café`` / ``cafe``, ``runs`` / ``running`` under porter, hyphens) and on the real fold papers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from paperparse_ext.corpus import ftsplan
from paperparse_ext.corpus.chunker import KINDS, chunk_paper, split_sentences
from paperparse_ext.corpus.db import TOKENIZERS, open_db
from paperparse_ext.corpus.search import lexical

FOLD = Path("/home/dimi/dev/paperparse-recovery/findbench/corpus/papers")
TOL = 1e-9


def _paper(i: int, title: str, bodies: list[tuple[str, str]]) -> dict:
    pid = f"{i:016x}"
    chunks = []
    for j, (path, body) in enumerate(bodies):
        cid = f"{pid}{j:08x}"
        chunks.append({"chunk_id": cid, "paper_id": pid, "kind": "passage", "ordinal": j, "section_id": None,
                       "section_path": [path] if path else [], "page_start": 0, "page_end": 0, "bbox": None,
                       "object_id": None, "block_ids": [], "header": " › ".join(x for x in (title, path) if x),
                       "body": body, "text_embed": body, "text_sha256": cid, "n_tokens_est": 1, "meta": {}})
    return {"paper": {"paper_id": pid, "source_sha256": pid * 4, "title": title, "abstract": ""},
            "sections": [], "references": [], "chunks": chunks}


EDGE = [
    _paper(1, "Café Networks for x_i Estimation", [("1 Intro", "We estimate x_i and x_j with a café model."),
                                                   ("2 Method", "The cafe runs while the model is running. " * 3)]),
    _paper(2, "Running Self-Attention", [("Running", "Runs of self-attention; self attention x i."),
                                         ("", "A naïve café, a naive cafe, and **B**old text.")]),
    _paper(3, "Plain Title", [("3.1 Runs", "x_i x_i x_i appears three times; runs runs."),
                              ("Appendix", "Nothing about the query terms here at all.")]),
    _paper(4, "Another Paper on Estimation", [("1 Café", "estimation of the x_i term; running estimation."),
                                              ("2 Self-Attention", "self-attention self-attention layers")]),
]
EDGE_QUERIES = ["café", "cafe", "x_i", "runs", "running", "self-attention", "Café Networks", "x_i café runs",
                "estimation running self attention", "plain title appendix", "naive bold", "x i"]


def _check(s, queries, weights=None) -> tuple[int, int, int]:
    """(rows compared, rows differing, queries with a different top-10 order)."""
    tok = s.tokenizer
    rows_n = bad = order = 0
    for q in queries:
        toks = ftsplan.query_tokens(q, tok)
        if not toks:
            continue
        rows = s.bm25_chunks(ftsplan.fts_string(toks), kinds=list(KINDS), paper_id=None, limit=1000,
                             weights=weights, with_fts=True)
        if not rows:
            continue
        inputs = s.exact_bm25_inputs(rows, toks)
        again = ftsplan.rescore(rows, toks, inputs, k1=1.2, b=0.75, weights=s.column_weights(weights))
        want = {r["chunk_id"]: r["bm25"] for r in rows}
        for r in again:
            rows_n += 1
            bad += abs(r["bm25"] - want[r["chunk_id"]]) > TOL * max(1.0, abs(want[r["chunk_id"]]))
        order += [r["chunk_id"] for r in rows[:10]] != [r["chunk_id"] for r in again[:10]]
    return rows_n, bad, order


@pytest.mark.parametrize("tok", TOKENIZERS)
def test_edge_cases_equal_builtin_bm25(tmp_path, tok):
    s = open_db(tmp_path / "e.sqlite", tokenizer=tok)
    s.bulk_load(EDGE)
    s.finish_bulk()
    n_rows, total = s.fts_totals()
    assert n_rows == s.counts()["chunk"] and total > 0
    for w in (None, {"title": 3.0, "path": 0.5, "body": 1.0, "context": 1.0}):
        rows_n, bad, _ = _check(s, EDGE_QUERIES, weights=w)
        assert rows_n > 20 and bad == 0, (tok, w, bad, rows_n)
    s.close()


@pytest.mark.parametrize("tok", TOKENIZERS)
def test_replace_paper_file_equals_builtin_bm25(tmp_path, tok):
    s = open_db(tmp_path / "r.sqlite", tokenizer=tok)  # no bulk load: no chunk_df, vocabulary only
    for p in EDGE:
        s.replace_paper(p)
    s.delete_paper(EDGE[2]["paper"]["paper_id"])
    rows_n, bad, _ = _check(s, EDGE_QUERIES)
    assert rows_n > 10 and bad == 0
    s.close()


def test_phrase_terms_use_adjacency_and_phrase_df(tmp_path):
    s = open_db(tmp_path / "p.sqlite")
    s.bulk_load(EDGE)
    s.finish_bulk()
    # "x_i" is the phrase "x i" under unicode61. The planner's cost is the postings of both tokens;
    # the exact phrase count (rows where they are adjacent) is what re-scoring uses for IDF.
    st = s.term_stats(["x_i", "x", "i"])
    assert st["x_i"] == st["x"] + st["i"]
    rows = s.bm25_chunks('"x i"', kinds=["passage"], paper_id=None, limit=100, with_fts=True)
    assert s.exact_bm25_inputs(rows, ["x_i"])["df"]["x_i"] == len(rows) <= st["x"]
    s.close()


def test_a_second_connection_survives_chunk_df_dropped_by_another(tmp_path):
    db = tmp_path / "two.sqlite"
    a = open_db(db)
    a.bulk_load(_many(1100))
    a.finish_bulk()
    b = open_db(db)
    assert a._has_df and b._has_df
    assert b.conn.execute("SELECT count(*) FROM chunk_df").fetchone()[0] > 0  # common terms were frozen
    before = b.term_stats(["common"])
    a.delete_paper(f"{0:016x}")  # A changes the file: chunk_df is dropped
    st = b.term_stats(["common", "rare7"])  # B planned on a stale flag: falls back to the vocabulary
    assert not b._has_df and st["common"] == before["common"] - 1 and st["rare7"] == 1
    rows, info = lexical(b, "common rare7", kinds=list(KINDS), paper_id=None, limit=5, planner="on",
                         params={"bm25_b": 0.3, "planner_max_df": 1.0})
    assert info["planner_ran"] and info["rescored"] and rows
    _, bad, _ = _check(b, ["common rare7", "common"])
    assert bad == 0
    assert any(line.startswith('["meta"') for line in b.canonical_lines())  # no stale table read either
    a.close()
    b.close()


def _many(n: int) -> list[dict]:
    """``n`` one-record papers sharing the word ``common`` (above DF_MIN_DOC) plus one rare word each."""
    return [_paper(i, f"Paper {i}", [("", f"common words here and rare{i} too")])
            for i in range(n)]


@pytest.mark.skipif(not FOLD.is_dir(), reason="fold-paper bundles absent")
@pytest.mark.parametrize("tok", TOKENIZERS)
def test_fold_papers_equal_builtin_bm25(tmp_path, tok):
    base = [chunk_paper(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(FOLD.glob("*/paper.json"))]
    s = open_db(tmp_path / "f.sqlite", tokenizer=tok)
    s.bulk_load(base)
    s.finish_bulk()
    rng = random.Random(1)
    passages = [c["body"] for ch in base for c in ch["chunks"] if c["kind"] == "passage" and (c["body"] or "").strip()]
    queries = [ch["paper"]["title"] for ch in base if ch["paper"]["title"]]
    while len(queries) < 80:
        q = " ".join(split_sentences(" ".join(rng.choice(passages).split()))[0].split()[:12])
        if ftsplan.query_tokens(q, tok):
            queries.append(q)
    rows_n, bad, order = _check(s, queries)
    assert rows_n > 10_000 and bad == 0 and order == 0, (tok, rows_n, bad, order)
    s.close()


def test_rescore_after_bulk_load_and_delete_uses_current_statistics(tmp_path):
    s = open_db(tmp_path / "d.sqlite")
    s.bulk_load(EDGE)
    s.finish_bulk()
    assert s._has_df
    s.delete_paper(EDGE[0]["paper"]["paper_id"])
    assert not s._has_df and s.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'chunk_df'").fetchone() is None
    rows_n, bad, _ = _check(s, EDGE_QUERIES)
    assert rows_n > 10 and bad == 0
    rows, info = lexical(s, "x_i café runs", kinds=list(KINDS), paper_id=None, limit=5, params={"bm25_b": 0.3})
    assert info["rescored"] and rows and all("_rid" not in r and "_fts" not in r for r in rows)
    s.close()


def test_idf_and_term_stats_are_clamped(tmp_path):
    assert ftsplan.idf(10, 50) == 1e-6 and ftsplan.idf(10, -3) == ftsplan.idf(10, 0)
    s = open_db(tmp_path / "c.sqlite")
    s.bulk_load(EDGE)
    s.finish_bulk()
    with s.conn:
        s.conn.execute("UPDATE chunk_df SET doc = 1000000000")  # a corrupt frozen count
        s.conn.execute("INSERT OR REPLACE INTO chunk_df VALUES ('cafe', 10000000)")
    assert s.term_stats(["cafe"])["cafe"] <= s.n_chunks()
    s.close()
