"""PKG-20261127-178: the ``facet`` list — n-grams, aliases, longest match, languages by name only,
boost-only scores over candidates (summed in SQL), in-text keywords, read-only lookups."""

from __future__ import annotations

import math

import pytest

from cards_helpers import PID, build_corpus

from paperparse_ext.corpus import facetmatch
from paperparse_ext.corpus.db import open_db
from paperparse_ext.enrich import store as enrich_store

ALL = sorted(PID.values())


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return build_corpus(tmp_path_factory.mktemp("facet"), vectors=False)


@pytest.fixture()
def s(corpus):
    st = open_db(corpus / "corpus.sqlite")
    yield st
    st.close()


def _rank(s, q, cands=ALL, **kw):
    return facetmatch.rank(s, facetmatch.match(s, q), cands, **kw)


def test_ngrams_longest_first():
    g = facetmatch.ngrams(["a", "b", "c"])
    assert g[0] == (0, 3, "a b c") and g[1:3] == [(0, 2, "a b"), (1, 2, "b c")] and g[-1] == (2, 1, "c")
    assert len(facetmatch.ngrams(list("abcdef"))) == 3 + 4 + 5 + 6  # n ≤ 4


def test_gec_italian_matches_task_alias_and_language_by_name(s):
    m = facetmatch.match(s, "GEC Italian")
    got = {(x["kind"], x["norm"]) for x in m["matches"]}
    assert ("task", "grammatical error correction") in got and ("language", "it") in got
    assert m["n_papers"] == 2
    ranked, notes = facetmatch.rank(s, m, ALL)
    assert ranked[0][0] == PID["A"] and notes == []
    # A holds both values: log(1 + 2/1) (task, df 1) + log(1 + 2/1) (language, df 1)
    assert ranked[0][1] == pytest.approx(2 * math.log(3.0))


@pytest.mark.parametrize("q", ["is it", "how to", "IT systems", "what does it do", "it"])
def test_bare_language_codes_in_free_text_never_match(s, q):
    m = facetmatch.match(s, q)
    assert [x for x in m["matches"] if x["kind"] == "language"] == []


def test_language_name_matches_without_an_alias(tmp_path):
    corpus = build_corpus(tmp_path, cards=False)
    (corpus / "enrich" / "aliases.json").write_text("{}")
    st = open_db(corpus / "corpus.sqlite")
    m = facetmatch.match(st, "Italian")  # the stored name "Italian" -> code it
    assert [(x["kind"], x["norm"]) for x in m["matches"]] == [("language", "it")]
    st.close()


def test_longest_match_consumes_its_words(s):
    m = facetmatch.match(s, "grammatical error correction")
    kinds = {(x["kind"], x["norm"]) for x in m["matches"]}
    assert ("task", "grammatical error correction") in kinds
    assert ("method", "error correction") not in kinds  # inside the longer match: not counted again
    assert [p for p, _, _ in _rank(s, "grammatical error correction")[0]] == [PID["A"]]
    assert [p for p, _, _ in _rank(s, "error correction")[0]] == [PID["B"]]  # alone, B's method matches


def test_scores_order_kind_weights_and_in_text_keywords(s):
    by = {p: sc for p, sc, _ in _rank(s, "Italian error correction widgets")[0]}
    # A: language it (df 1); B: method error correction (df 1) + keyword widgets (df 1, in its text)
    assert by[PID["B"]] > by[PID["A"]]
    cnt = {p: sc for p, sc, _ in _rank(s, "Italian error correction widgets", score="count")[0]}
    assert cnt == {PID["A"]: 1.0, PID["B"]: 2.0}
    kw = {p: sc for p, sc, _ in _rank(s, "Italian error correction widgets", score="idf_kind",
                                       kind_weights={"language": 5.0})[0]}
    assert kw[PID["A"]] == pytest.approx(5 * math.log(3.0)) and kw[PID["A"]] > kw[PID["B"]]
    # ZEBRAFINCH is a keyword the model invented (not in B's text): only with facet_keywords = all
    assert _rank(s, "ZEBRAFINCH")[0] == []
    assert [p for p, _, _ in _rank(s, "ZEBRAFINCH", keywords="all")[0]] == [PID["B"]]
    with pytest.raises(ValueError):
        _rank(s, "gec", score="bm25")


def test_only_candidates_are_scored(s):
    assert _rank(s, "GEC Italian", cands=[PID["B"], PID["C"]])[0] == []
    assert [p for p, _, _ in _rank(s, "GEC Italian", cands=[PID["A"]])[0]] == [PID["A"]]


def test_in_text_keywords_come_from_the_facet_column_without_cards(tmp_path):
    corpus = build_corpus(tmp_path, cards=False)  # no card files: the flag is in enrich.sqlite
    st = open_db(corpus / "corpus.sqlite")
    ranked, notes = _rank(st, "widgets")
    assert [p for p, _, _ in ranked] == [PID["B"]] and notes == []
    assert _rank(st, "ZEBRAFINCH")[0] == []
    st.close()


def test_a_facet_table_without_the_column_leaves_keywords_out_with_a_note(tmp_path):
    import sqlite3
    corpus = build_corpus(tmp_path, cards=False)
    con = sqlite3.connect(corpus / "enrich.sqlite")
    con.execute("ALTER TABLE facet DROP COLUMN in_text")
    con.commit()
    con.close()
    st = open_db(corpus / "corpus.sqlite")
    ranked, notes = _rank(st, "widgets")
    assert ranked == [] and notes and "keywords left out" in notes[0]
    ranked, notes = _rank(st, "widgets", keywords="all")
    assert [p for p, _, _ in ranked] == [PID["B"]] and notes == []
    st.close()


def test_no_facet_table(tmp_path):
    st = open_db(tmp_path / "empty.sqlite")
    assert facetmatch.match(st, "gec") is None
    st.close()


def test_lookups_are_read_only(corpus):
    db = corpus / "enrich.sqlite"
    before = db.read_bytes()
    got = enrich_store.facet_postings(corpus, [("task", "GEC"), ("language", "Italian"), ("task", "nothing"),
                                               ("language", "it")])
    assert set(got["values"]) == {("task", "GEC"), ("language", "Italian")}
    assert got["values"][("task", "GEC")]["df"] == 1
    assert enrich_store.facet_paper_scores(corpus, {("task", "grammatical error correction"): 2.5},
                                           list(PID.values())) == {PID["A"]: 2.5}
    assert enrich_store.facet_rows(corpus) > 0
    assert db.read_bytes() == before
    assert enrich_store.facet_postings(corpus.parent / "nowhere", [("task", "x")]) is None


def test_the_facet_cache_sees_an_in_process_table_change(tmp_path):
    import sqlite3
    corpus = build_corpus(tmp_path, cards=False)
    st = open_db(corpus / "corpus.sqlite")
    assert facetmatch.match(st, "gec")["matches"][0]["df"] == 1  # cached now
    con = sqlite3.connect(corpus / "enrich.sqlite")  # no manifest touched: the file's stat changes
    con.execute("INSERT INTO facet VALUES(?,?,?,?,NULL)", (PID["C"], "task", "grammatical error correction", "GEC"))
    con.commit()
    con.close()
    assert facetmatch.match(st, "gec")["matches"][0]["df"] == 2
    st.close()
