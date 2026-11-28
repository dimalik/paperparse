"""PKG-20261127-178: paper cards — the card0 / card1 templates, grounding, fidelity, the card files
(``cards/<profile>/cards.sqlite``), ``card_search`` and the exact dense search over card vectors."""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
import pytest

from cards_helpers import MODEL, PID, StubEmbedder, build_corpus, current
from enrich_helpers import example_record

from paperparse_ext.corpus import cards
from paperparse_ext.corpus.db import card_db_path, card_rows_digest, open_db, read_card_db, write_card_db
from paperparse_ext.corpus.search import fts_query

SRC = Path(__file__).resolve().parents[1] / "src" / "paperparse_ext"


def _grounded_record():
    r = example_record()
    r["keywords"] = [{"term": "GEC", "norm": "gec", "in_text": False},
                     {"term": "grammatical error correction", "norm": "grammatical error correction", "in_text": True},
                     {"term": "Grammatical  Error-Correction", "norm": "grammatical error correction", "in_text": True}]
    m = r["meta"]
    for key in ("tasks", "datasets", "metrics", "languages"):
        for it in m[key]:
            it["grounded"] = True
    m["datasets"].append({"name": "Hidden Set", "evidence": [], "grounded": False})
    m["methods"] = [{"name": "Seq2Seq", "grounded": True}, {"name": "seq2seq", "grounded": True},
                    {"name": "invented", "grounded": False}]
    m["model_families"] = [{"name": "T5", "grounded": True}]
    r["summary"]["tldr"]["grounded"] = True
    return r


PAPER = {"paper_id": PID["A"], "title": "  A   Title ", "abstract": "First para.\n\nSecond  para."}


def test_card0_template_and_arxiv_fallback():
    assert cards.card0(PAPER) == "A Title\nFirst para.\nSecond para."
    assert cards.card0_fidelity(PAPER) == "parse"
    meta = {"title": "ArXiv Title", "abstract": "ArXiv abstract."}
    assert cards.card0(PAPER, meta) == "A Title\nFirst para.\nSecond para."  # parsed parts win
    assert cards.card0({"title": "", "abstract": ""}, meta) == "ArXiv Title\nArXiv abstract."
    assert cards.card0_fidelity({"title": "T", "abstract": None}, meta) == "parse+arxiv"
    assert cards.card0({"title": "T", "abstract": None}) == "T"  # no stray newline
    assert cards.card0({"title": None, "abstract": None}) == ""


def test_card1_template_grounded_only_dedup_and_in_text():
    rec = _grounded_record()
    want = ("A Title\nFirst para.\nSecond para."
            "\nKeywords: GEC; grammatical error correction"
            "\nTasks: grammatical error correction"
            "\nDatasets: WidgetSet"
            "\nMethods: Seq2Seq"
            "\nMetrics: F0.5"
            "\nModels: T5"
            "\nLanguages: Italian"
            "\nSummary: Widgets.")
    assert cards.card1(PAPER, None, rec) == want
    text = cards.card1(PAPER, None, rec, keywords="in_text")
    assert "Keywords: grammatical error correction\n" in text and "GEC" not in text
    assert "Hidden Set" not in want and "invented" not in want
    rec["summary"]["tldr"]["grounded"] = False
    rec["meta"]["model_families"] = []
    t2 = cards.card1(PAPER, None, rec)
    assert "Summary" not in t2 and "Models:" not in t2  # ungrounded summary absent, empty list omitted
    with pytest.raises(ValueError):
        cards.card1(PAPER, None, rec, keywords="some")


def test_build_cards_from_a_corpus_fidelity_and_profiles(tmp_path):
    corpus = build_corpus(tmp_path, cards=False)
    s = open_db(corpus / "corpus.sqlite")
    info: dict = {}
    prof_id, recs = current(corpus, s)
    rows = list(cards.build_cards(corpus, prof_id, papers=s.papers_for_cards(), records=recs, info=info))
    assert [r["profile"] for r in cards.build_cards(corpus, None, papers=s.papers_for_cards())] == ["card0"] * 4
    with pytest.raises(ValueError):
        list(cards.build_cards(corpus, prof_id, papers=s.papers_for_cards()))  # card1 needs the records
    by = {(r["paper_id"], r["profile"]): r for r in rows}
    assert {p for p, prof in by if prof == "card0"} == set(PID.values())
    assert {p for p, prof in by if prof == "card1"} == {p for p, prof in by if prof == "card1-intext"} == set(PID.values())
    prof = info["profile_id"]
    assert all(r["fidelity"] == "parse" for r in rows if r["profile"] == "card0")
    enriched = {r["paper_id"] for r in rows if r["profile"] == "card1" and r["fidelity"] == f"enrich:{prof}"}
    assert enriched == {PID["A"], PID["B"]}
    for p in (PID["C"], PID["D"]):  # no record: the card0 text and fidelity (partial form -> base form)
        assert by[(p, "card1")]["text"] == by[(p, "card0")]["text"] and by[(p, "card1")]["fidelity"] == "parse"
    b1 = by[(PID["B"], "card1")]["text"]
    assert "ZEBRAFINCH" in b1 and "made up method" not in b1  # ungrounded method absent
    assert "Methods: error correction\n" in b1  # "Error-Correction" de-duplicated by norm_term
    assert "ZEBRAFINCH" not in by[(PID["B"], "card1-intext")]["text"]
    assert info["records"] == 2 and info["arxiv_abstract"] == 0
    for r in rows:
        assert r["text_sha256"] == __import__("hashlib").sha256(r["text"].encode()).hexdigest()
    s.close()


def test_card_file_search_digest_and_bytes(tmp_path):
    rows = [cards.card_row("p2", "card0", "speech recognition errors", "parse"),
            cards.card_row("p1", "card0", "grammatical error correction errors", "parse")]
    a, b = tmp_path / "a.sqlite", tmp_path / "b.sqlite"
    ia = write_card_db(a, "card0", rows)
    write_card_db(b, "card0", list(reversed(rows)))
    assert a.read_bytes() == b.read_bytes()  # deterministic bytes
    assert ia == {"n": 2, "digest": card_rows_digest(rows)}
    got = read_card_db(a)
    assert got["fts_rows"] == 2 and [r["paper_id"] for r in got["rows"]] == ["p1", "p2"]
    assert got["meta"]["digest"] == ia["digest"] and got["meta"]["schema"] == "paperparse-cards/1"
    assert got["meta"]["format"] == "2" and "keywords_digest" not in got["meta"]
    with pytest.raises(ValueError):
        write_card_db(a, "card0", rows)


def test_store_card_search_and_put_cards(tmp_path):
    corpus = build_corpus(tmp_path, vectors=False)
    s = open_db(corpus / "corpus.sqlite")
    assert s.card_profiles() == ["card0", "card1", "card1-intext"]
    hits = s.card_search(fts_query("zebrafinch"), profile="card1", limit=5)
    assert [h["paper_id"] for h in hits] == [PID["B"]] and hits[0]["fidelity"].startswith("enrich:")
    assert s.card_search(fts_query("zebrafinch"), profile="card1-intext", limit=5) == []
    assert s.card_search(fts_query("zebrafinch"), profile="card0", limit=5) == []
    digest = s.card_digest("card0")
    assert digest and s.card_digest("nope") is None
    s.put_cards([cards.card_row(PID["C"], "card0", "Gamma Widget Sampling\nnew text QUOKKA", "parse")])
    assert [h["paper_id"] for h in s.card_search(fts_query("quokka"), profile="card0", limit=5)] == [PID["C"]]
    assert s.card_digest("card0") is None  # changed by put_cards: no longer the stage's set
    with pytest.raises(ValueError):
        s.card_search("x", profile="../evil", limit=1)
    assert not (corpus / "corpus.sqlite-journal").exists()
    s.close()


def test_dense_cards_exact_restricted_and_refuses_stale(tmp_path):
    corpus = build_corpus(tmp_path)
    s = open_db(corpus / "corpus.sqlite")
    emb = StubEmbedder()
    vdir = cards.card_vector_dir(corpus, "card1", MODEL)
    q = emb.vec("ZEBRAFINCH widgets")
    got = cards.dense_cards(vdir, q, 5, digest=s.card_digest("card1"))
    texts = s.get_cards(list(PID.values()), "card1")
    exact = {p: float(emb.vec(t["text"]).astype(np.float16).astype(np.float64) @ q.astype(np.float64))
             for p, t in texts.items()}
    assert [p for p, _ in got] == sorted(exact, key=lambda p: (-exact[p], p)) and len(got) == 4
    assert all(abs(sc - exact[p]) < 1e-3 for p, sc in got)
    assert cards.dense_cards(vdir, q, 5, digest=s.card_digest("card1"), keep=lambda p: p != PID["B"]) == \
        [x for x in got if x[0] != PID["B"]]
    with pytest.raises(cards.DenseCardsUnavailable):
        cards.dense_cards(vdir, q, 5, digest="other")
    with pytest.raises(cards.DenseCardsUnavailable):
        cards.dense_cards(cards.card_vector_dir(corpus, "card1", "other/model"), q, 5, digest="x")
    s.close()


def test_sql_only_in_db_and_enrich_store():
    sql = re.compile(r"\b(SELECT|INSERT|DELETE|UPDATE|CREATE TABLE|CREATE VIRTUAL|ATTACH)\b|sqlite3")
    for rel in ("corpus/cards.py", "corpus/facetmatch.py", "corpus/search.py", "index/stage_cards.py"):
        text = (SRC / rel).read_text(encoding="utf-8")
        assert not sql.search(text), rel
