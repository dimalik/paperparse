"""PKG-20261127-172: search() at default settings is unchanged (snapshot taken on main before the
package), for the new four-column FTS layout, the old two-column layout, ``replace_paper`` and
``bulk_load`` builds, and with an explicit ``params={}`` (only the ``params`` echo is added)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from lex_helpers import QUERIES, StubEmbedder, fixture_docs, snapshot_runs

from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db

SNAP = Path(__file__).parent / "snapshots" / "lex_search_default.json"
N_DOCS = 12


def _compact(out: dict) -> dict:
    res = {}
    for k, v in out.items():
        canon = json.dumps(v, sort_keys=True, ensure_ascii=False)
        res[k] = {"sha256": hashlib.sha256(canon.encode()).hexdigest(),
                  "ids": [h.get("chunk_id") or h.get("ref_id") for h in v["hits"]],
                  "scores": [h["score"] for h in v["hits"]], "mode": v["mode"]}
    return res


def _assert_snapshot(out: dict) -> None:
    want = json.loads(SNAP.read_text())["runs"]
    got = _compact(out)
    assert set(got) == set(want)
    bad = [k for k in want if got[k] != want[k]]
    assert not bad, f"search() output changed at default settings for {bad[:5]} (first: {got[bad[0]]} != {want[bad[0]]})"


def _legacy_db(path: Path) -> None:
    """A file with the pre-PKG-172 two-column FTS layout (as main's _DDL created it)."""
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE VIRTUAL TABLE chunk_fts USING fts5(chunk_id UNINDEXED, paper_id UNINDEXED, kind UNINDEXED, header, body,
      tokenize='unicode61 remove_diacritics 2');
    CREATE VIRTUAL TABLE reference_fts USING fts5(paper_id UNINDEXED, ref_id UNINDEXED, text,
      tokenize='unicode61 remove_diacritics 2');
    """)
    con.close()


@pytest.mark.parametrize("layout", ["new", "legacy"])
def test_replace_paper_search_matches_snapshot(tmp_path, layout):
    db = tmp_path / "c.sqlite"
    if layout == "legacy":
        _legacy_db(db)
    s = open_db(db)
    assert s.legacy_fts == (layout == "legacy")
    assert s.fts_columns == (("header", "body") if layout == "legacy" else ("title", "path", "body", "context"))
    for d in fixture_docs(N_DOCS):
        s.replace_paper(chunk_paper(d))
    emb = StubEmbedder()
    emb.put_all(s)
    _assert_snapshot(snapshot_runs(s, emb))
    s.close()


def test_bulk_load_search_matches_snapshot(tmp_path):
    s = open_db(tmp_path / "b.sqlite")
    s.bulk_load(chunk_paper(d) for d in fixture_docs(N_DOCS)[:5])
    s.bulk_load(chunk_paper(d) for d in fixture_docs(N_DOCS)[5:])
    s.finish_bulk()
    emb = StubEmbedder()
    emb.put_all(s)
    _assert_snapshot(snapshot_runs(s, emb))
    s.close()


def test_explicit_default_params_only_add_the_echo(tmp_path):
    from paperparse_ext.corpus.search import PARAM_DEFAULTS, search

    s = open_db(tmp_path / "c.sqlite")
    for d in fixture_docs(N_DOCS):
        s.replace_paper(chunk_paper(d))
    for q in QUERIES:
        a = search(s, q, mode="bm25", group="paper", k=10)
        b = search(s, q, mode="bm25", group="paper", k=10, params={})
        echo = b.pop("params")
        assert a == b
        assert echo["bm25_weights"] == PARAM_DEFAULTS["bm25_weights"] == {"title": 2.0, "path": 2.0, "body": 1.0,
                                                                          "context": 1.0}
        assert (echo["bm25_k1"], echo["bm25_b"], echo["planner_budget"], echo["planner_max_df"]) == (1.2, 0.75,
                                                                                                    400_000, 0.2)
        assert echo["pool"] == 50 and echo["tokenizer"] == "unicode61 remove_diacritics 2"
        assert "planner" not in a and "timings" not in a
    s.close()
