"""PKG-20261127-172: query planner, BM25 re-scoring with other k1 / b, and the lexical knobs."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from paperparse_ext.corpus import ftsplan
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.ftsplan import plan, query_tokens
from paperparse_ext.corpus.search import lexical, resolve_params, search

SRC = Path(__file__).resolve().parents[1] / "src" / "paperparse_ext"


# --- planner -------------------------------------------------------------------------------------

def test_tokens_are_todays_fts_query_rule():
    assert query_tokens("A b2 x 7 Café café, self-attention_x a") == ["b2", "7", "café", "self", "attention_x"]
    assert query_tokens("self-attention", "unicode61 remove_diacritics 2 tokenchars '-_'") == ["self-attention"]


def test_budget_respected_and_order_deterministic():
    stats = {"rare": 10, "mid": 300, "common": 5000, "huge": 90_000}
    p = plan("huge common mid rare", stats, 1_000_000, budget=6000)
    assert p.kept == ["common", "mid", "rare"]  # query order, not frequency order
    assert p.postings == 5310 and p.fts == '"common" OR "mid" OR "rare"'
    assert p.dropped == [{"term": "huge", "doc": 90_000, "why": "budget"}]
    assert plan("huge common mid rare", stats, 1_000_000, budget=6000).as_dict() == p.as_dict()


def test_min_terms_kept_even_over_budget():
    p = plan("aa bb cc", {"aa": 700, "bb": 800, "cc": 900}, 10_000_000, budget=100, min_terms=2)
    assert p.kept == ["aa", "bb"] and p.postings == 1500
    assert p.dropped == [{"term": "cc", "doc": 900, "why": "budget"}]


def test_max_df_dropped_when_two_others_exist_and_kept_when_one_of_two():
    n = 1000
    p = plan("the xx yy", {"the": 900, "xx": 5, "yy": 7}, n, max_df_share=0.2)
    assert p.kept == ["xx", "yy"] and p.dropped == [{"term": "the", "doc": 900, "why": "max_df"}]
    p = plan("the xx", {"the": 900, "xx": 5}, n, max_df_share=0.2)
    assert p.kept == ["the", "xx"] and p.dropped == []


def test_unknown_terms_dropped_and_all_unknown_is_empty():
    p = plan("zzq known", {"known": 3}, 100)
    assert p.kept == ["known"] and p.dropped == [{"term": "zzq", "doc": 0, "why": "unknown"}]
    e = plan("zzq qqz", {}, 100)
    assert e.kept == [] and e.fts == "" and e.postings == 0 and [d["why"] for d in e.dropped] == ["unknown"] * 2


def test_ties_broken_by_token():
    p = plan("dd cc bb aa", {"aa": 50, "bb": 50, "cc": 50, "dd": 50}, 10_000, budget=100, min_terms=1)
    assert p.kept == ["bb", "aa"] and [d["term"] for d in p.dropped] == ["cc", "dd"]


# --- re-scoring ----------------------------------------------------------------------------------

def _mini(pid: str, body: str, *, title: str = "", header: str = "") -> dict:
    cid = f"{pid}-c0"
    return {"paper": {"paper_id": pid, "source_sha256": pid * 4, "title": title, "abstract": ""},
            "sections": [], "references": [],
            "chunks": [{"chunk_id": cid, "paper_id": pid, "kind": "passage", "ordinal": 0, "section_id": None,
                        "section_path": [], "page_start": 0, "page_end": 0, "bbox": None, "object_id": None,
                        "block_ids": [], "header": header, "body": body, "text_embed": body, "text_sha256": cid,
                        "n_tokens_est": 1, "meta": {}}]}


@pytest.fixture()
def three(tmp_path):
    s = open_db(tmp_path / "three.sqlite")
    s.replace_paper(_mini("a", "apple pie"))  # rare term once, short row
    s.replace_paper(_mini("b", "cherry cherry cherry " + "filler " * 17))  # other rare term 3x, long row
    s.replace_paper(_mini("c", "banana split"))
    yield s
    s.close()


def _hand(k1, b):
    """BM25 by hand for query 'apple cherry' over the three rows (lengths 2, 20, 2; avgdl 8)."""
    idf = math.log((3 - 1 + 0.5) / (1 + 0.5))
    avgdl = (2 + 20 + 2) / 3
    a = idf * (1 * (k1 + 1)) / (1 + k1 * (1 - b + b * 2 / avgdl))
    c = idf * (3 * (k1 + 1)) / (3 + k1 * (1 - b + b * 20 / avgdl))
    return {"a-c0": a, "b-c0": c}


@pytest.mark.parametrize("k1,b", [(1.2, 0.0), (2.0, 0.9), (0.6, 0.3), (1.6, 1.0)])
def test_rescored_order_equals_hand_computed_bm25(three, k1, b):
    rows, info = lexical(three, "apple cherry", kinds=["passage"], paper_id=None, limit=10,
                         params={"bm25_k1": k1, "bm25_b": b})
    want = _hand(k1, b)
    assert [r["chunk_id"] for r in rows] == sorted(want, key=lambda c: (-want[c], c))
    for r in rows:
        assert -r["bm25"] == pytest.approx(want[r["chunk_id"]], rel=1e-12)
        assert "_fts" not in r and "_len" not in r
    assert info["timings"]["rescore_ms"] >= 0


def test_b_zero_removes_length_normalisation(three):
    order = lambda b: [r["chunk_id"] for r in lexical(three, "apple cherry", kinds=["passage"], paper_id=None,  # noqa
                                                      limit=10, params={"bm25_b": b, "bm25_k1": 1.2})[0]]
    assert order(1.0) == ["a-c0", "b-c0"]  # the long row is penalised
    assert order(0.0) == ["b-c0", "a-c0"]  # no length normalisation: three occurrences win


def test_rescore_formula_matches_fts5_builtin(three):
    rows = three.bm25_chunks('"apple" OR "cherry"', kinds=["passage"], paper_id=None, limit=10, with_fts=True)
    inputs = three.exact_bm25_inputs(rows, ["apple", "cherry"])
    again = ftsplan.rescore(rows, ["apple", "cherry"], inputs, k1=1.2, b=0.75, weights=three.column_weights(None))
    assert {r["chunk_id"]: r["bm25"] for r in again} == pytest.approx({r["chunk_id"]: r["bm25"] for r in rows},
                                                                       rel=1e-12)


def test_default_k1_b_never_rescore(three, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("re-scored at default k1 / b")
    monkeypatch.setattr(ftsplan, "rescore", boom)
    out = search(three, "apple cherry", mode="bm25", params={"bm25_k1": 1.2, "bm25_b": 0.75})
    assert [h["chunk_id"] for h in out["hits"]] and "timings" not in out
    out = search(three, "apple cherry", mode="bm25")
    assert "timings" not in out and "params" not in out


def test_nondefault_k1_reports_timings_and_echo(three):
    out = search(three, "apple cherry", mode="bm25", params={"bm25_b": 0.0})
    assert out["params"]["bm25_b"] == 0.0 and out["params"]["bm25_k1"] == 1.2
    assert out["timings"]["rescore_ms"] >= 0 and out["hits"][0]["chunk_id"] == "b-c0"
    assert out["params"]["bm25_rescored"] is True and out["timings"]["rescore_candidates"] == 2
    assert out["params"]["requested"] == {"bm25_b": 0.0}


def test_echo_is_the_effective_values(three):
    out = search(three, "apple cherry", mode="bm25", params={"pool": 7, "planner_budget": 5})
    p = out["params"]
    assert p["bm25_rescored"] is False and p["planner_ran"] is False and p["pool"] == 7
    assert p["bm25_column_weights"] == {"title": 2.0, "path": 2.0, "body": 1.0, "context": 1.0}

    class NoExact:  # a backend without exact inputs: re-scoring degrades and the echo says so
        def __init__(self, s):
            self.s = s

        def __getattr__(self, name):
            if name == "exact_bm25_inputs":
                raise AttributeError(name)
            return getattr(self.s, name)

    out = search(NoExact(three), "apple cherry", mode="bm25", params={"bm25_b": 0.0})
    assert out["params"]["bm25_rescored"] is False and (out["params"]["bm25_k1"], out["params"]["bm25_b"]) == (1.2, 0.75)
    assert out["params"]["requested"] == {"bm25_b": 0.0} and "re-scoring unavailable" in out["degraded"][0]


def test_planner_and_rescoring_together(tmp_path):
    from lex_helpers import fixture_docs
    from paperparse_ext.corpus.chunker import chunk_paper
    s = open_db(tmp_path / "pr.sqlite")
    s.bulk_load(chunk_paper(d) for d in fixture_docs(6))
    s.finish_bulk()
    q = "widgets gradient loss sentence"
    out = search(s, q, mode="bm25", planner="on", params={"bm25_b": 0.2, "planner_budget": 1, "planner_max_df": 1.0})
    assert out["params"]["planner_ran"] and out["params"]["bm25_rescored"] and len(out["planner"]["kept"]) == 2
    rows, info = lexical(s, q, kinds=["paper", "passage", "table", "equation", "figure"], paper_id=None, limit=8,
                         planner="on", params={"bm25_b": 0.2, "planner_budget": 1, "planner_max_df": 1.0})
    kept = info["planner"]["kept"]
    cand = s.bm25_chunks(ftsplan.fts_string(kept), kinds=["paper", "passage", "table", "equation", "figure"],
                         paper_id=None, limit=1000, with_fts=True)
    want = ftsplan.rescore(cand, kept, s.exact_bm25_inputs(cand, kept), k1=1.2, b=0.2,
                           weights=s.column_weights(None))[:8]
    assert [r["chunk_id"] for r in rows] == [r["chunk_id"] for r in want]  # only the kept terms are scored
    s.close()


# --- column weights ------------------------------------------------------------------------------

def test_title_weight_zero_moves_a_title_match_down(tmp_path):
    s = open_db(tmp_path / "w.sqlite")
    s.replace_paper(_mini("x", "nothing to see here", title="Zebra", header="Zebra"))
    s.replace_paper(_mini("y", "a zebra was seen once here", title="Other", header="Other"))
    q = lambda **p: [h["paper_id"] for h in search(s, "zebra", mode="bm25", params=p or None)["hits"]]  # noqa
    assert q() == ["x", "y"]
    assert q(bm25_weights={"title": 0}) == ["y", "x"]
    assert q(bm25_weights={"title": 2, "path": 2, "body": 1, "context": 1}) == ["x", "y"]
    # the path column has its own weight (header = title › path)
    s.replace_paper(_mini("z", "nothing again here", title="Plain", header="Plain › Zebra"))
    got = search(s, "zebra", mode="bm25", params={"bm25_weights": {"path": 0}})["hits"]
    assert got[-1]["paper_id"] == "z"
    s.close()


def test_legacy_layout_refuses_split_title_path_weights(tmp_path):
    import sqlite3
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE VIRTUAL TABLE chunk_fts USING fts5(chunk_id UNINDEXED, paper_id UNINDEXED, kind UNINDEXED, "
                "header, body, tokenize='unicode61 remove_diacritics 2')")
    con.close()
    s = open_db(db)
    s.replace_paper(_mini("x", "zebra"))
    assert search(s, "zebra", mode="bm25", params={"bm25_weights": {"title": 3, "path": 3}})["hits"]
    with pytest.raises(ValueError, match="two-column"):
        search(s, "zebra", mode="bm25", params={"bm25_weights": {"title": 3}})
    s.close()


def test_params_are_validated():
    assert resolve_params(None)["planner_budget"] == 400_000
    assert resolve_params({"planner_budget": "off"})["planner_budget"] == "off"
    for bad in ({"nope": 1}, {"bm25_b": 2}, {"bm25_weights": {"abstract": 1}}, {"planner_budget": 0},
                {"bm25_rescore_depth": 1.5}, {"bm25_k1": True}, {"bm25_k1": float("nan")},
                {"bm25_k1": float("inf")}, {"bm25_weights": {"body": float("nan")}}, {"bm25_rescore_depth": 32_001},
                {"pool": 40_000}, {"planner_max_df": float("nan")}):
        with pytest.raises(ValueError):
            resolve_params(bad)


def test_no_sql_outside_db():
    for rel in ("corpus/ftsplan.py", "corpus/search.py", "index/stage_lex.py"):
        text = (SRC / rel).read_text(encoding="utf-8")
        assert "SELECT" not in text and "INSERT" not in text, rel


def test_pool_knob_bounds_the_candidate_list(tmp_path):
    from lex_helpers import fixture_docs

    from paperparse_ext.corpus.chunker import chunk_paper
    s = open_db(tmp_path / "p.sqlite")
    for d in fixture_docs(6):
        s.replace_paper(chunk_paper(d))
    q = "gradient loss widgets"
    wide = search(s, q, mode="bm25", group="paper", k=10)
    narrow = search(s, q, mode="bm25", group="paper", k=10, params={"pool": 1})
    assert len(wide["hits"]) > 1 and len(narrow["hits"]) == 1 and narrow["params"]["pool"] == 1
    assert narrow["hits"][0]["chunk_id"] == wide["hits"][0]["chunk_id"]
    s.close()
