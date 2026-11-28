"""PKG-20261127-178: the ``facet`` list — n-grams, aliases, longest match, scores, read-only lookups."""

from __future__ import annotations

import math

import pytest

from cards_helpers import PID, build_corpus

from paperparse_ext.corpus import facetmatch
from paperparse_ext.corpus.db import open_db
from paperparse_ext.enrich import store as enrich_store


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return build_corpus(tmp_path_factory.mktemp("facet"), cards=False)


def test_ngrams_longest_first():
    g = facetmatch.ngrams(["a", "b", "c"])
    assert g[0] == (0, 3, "a b c") and g[1:3] == [(0, 2, "a b"), (1, 2, "b c")] and g[-1] == (2, 1, "c")
    assert len(facetmatch.ngrams(list("abcdef"))) == 3 + 4 + 5 + 6  # n ≤ 4


def test_gec_italian_matches_task_alias_and_language_code(corpus):
    s = open_db(corpus / "corpus.sqlite")
    m = facetmatch.match(s, "GEC Italian")
    got = {(x["kind"], x["norm"]) for x in m["matches"]}
    assert ("task", "grammatical error correction") in got and ("language", "it") in got
    assert m["n_papers"] == 2
    ranked = facetmatch.rank(m)
    assert ranked[0][0] == PID["A"]
    # A holds both values: log(1 + 2/1) (task, df 1) + log(1 + 2/1) (language, df 1)
    assert ranked[0][1] == pytest.approx(2 * math.log(3.0))
    s.close()


def test_longest_match_consumes_its_words(corpus):
    s = open_db(corpus / "corpus.sqlite")
    m = facetmatch.match(s, "grammatical error correction")
    kinds = {(x["kind"], x["norm"]) for x in m["matches"]}
    assert ("task", "grammatical error correction") in kinds
    assert ("method", "error correction") not in kinds  # inside the longer match: not counted again
    assert [p for p, _, _ in facetmatch.rank(m)] == [PID["A"]]
    m2 = facetmatch.match(s, "error correction")  # alone, B's method matches
    assert [p for p, _, _ in facetmatch.rank(m2)] == [PID["B"]]
    s.close()


def test_scores_order_and_kind_weights(corpus):
    s = open_db(corpus / "corpus.sqlite")
    m = facetmatch.match(s, "Italian error correction widgets")
    by = {p: sc for p, sc, _ in facetmatch.rank(m)}
    # A: language it (df 1); B: method error correction (df 1) + keyword widgets (df 1)
    assert by[PID["B"]] > by[PID["A"]]
    cnt = {p: sc for p, sc, _ in facetmatch.rank(m, score="count")}
    assert cnt == {PID["A"]: 1.0, PID["B"]: 2.0}
    kw = {p: sc for p, sc, _ in facetmatch.rank(m, score="idf_kind", kind_weights={"language": 5.0})}
    assert kw[PID["A"]] == pytest.approx(5 * math.log(3.0)) and kw[PID["A"]] > kw[PID["B"]]
    with pytest.raises(ValueError):
        facetmatch.rank(m, score="bm25")
    s.close()


def test_ties_by_paper_id_and_no_facet_table(tmp_path, corpus):
    m = {"n_papers": 4, "matches": [{"kind": "task", "value": "x", "norm": "x", "name": "x", "df": 2,
                                     "papers": ["p2", "p1"], "span": [0, 1]}]}
    assert [p for p, _, _ in facetmatch.rank(m)] == ["p1", "p2"]
    s = open_db(tmp_path / "empty.sqlite")
    assert facetmatch.match(s, "gec") is None
    s.close()


def test_lookups_are_read_only(corpus):
    db = corpus / "enrich.sqlite"
    before = db.read_bytes()
    got = enrich_store.facet_postings(corpus, [("task", "GEC"), ("language", "Italian"), ("task", "nothing")])
    assert set(got["values"]) == {("task", "GEC"), ("language", "Italian")}
    assert got["values"][("task", "GEC")]["papers"] == [PID["A"]]
    assert enrich_store.facet_rows(corpus) > 0
    assert db.read_bytes() == before
    assert enrich_store.facet_postings(corpus.parent / "nowhere", [("task", "x")]) is None
