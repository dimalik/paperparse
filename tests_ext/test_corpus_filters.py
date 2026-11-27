"""PKG-20261127-172: year and category filters (paper_attr / paper_cat), degraded note, CLI."""

from __future__ import annotations

import json

import pytest

from lex_helpers import StubEmbedder, fixture_docs, write_meta

from paperparse_ext.corpus import cli
from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search

N = 12
Q = "gradient loss sentence widgets"


@pytest.fixture()
def corpus(tmp_path):
    docs = fixture_docs(N)
    s = open_db(tmp_path / "c.sqlite")
    for d in docs:
        s.replace_paper(chunk_paper(d))
    rows = write_meta(tmp_path / "meta.jsonl", docs, skip=N - 1)  # the last paper has no attributes
    attrs = {r["paper_id"]: r for r in rows}
    yield s, attrs, chunk_paper(docs[N - 1])["paper"]["paper_id"], tmp_path / "c.sqlite"
    s.close()


def test_set_attrs_and_reindex_keeps_them(corpus):
    s, attrs, _, _ = corpus
    assert s.set_attrs(attrs.values()) == N - 1
    pid = next(iter(attrs))
    got = s.paper_attrs([pid])[pid]
    assert got["year"] == attrs[pid]["year"] and got["categories"] == attrs[pid]["categories"]
    assert got["version"] == "v1" and got["authors"] == attrs[pid]["authors"]
    n_cat = s.counts()["paper_cat"]
    s.set_attrs([attrs[pid]])  # upsert, no duplicate category rows
    assert s.counts()["paper_cat"] == n_cat
    doc = next(d for d in fixture_docs(N) if chunk_paper(d)["paper"]["paper_id"] == pid)
    s.replace_paper(chunk_paper(doc))  # re-index keeps metadata
    assert s.paper_attrs([pid])
    s.delete_paper(pid)  # delete clears it
    assert not s.paper_attrs([pid]) and s.counts()["paper_cat"] < n_cat


def test_year_range_restricts_hits(corpus):
    s, attrs, _, _ = corpus
    s.set_attrs(attrs.values())
    allowed = {p for p, r in attrs.items() if 2017 <= r["year"] <= 2019}
    out = search(s, Q, mode="bm25", k=25, filters={"year_from": 2017, "year_to": 2019})
    assert out["hits"] and {h["paper_id"] for h in out["hits"]} <= allowed and out["filters"]["year_to"] == 2019
    unfiltered = {h["paper_id"] for h in search(s, Q, mode="bm25", k=25)["hits"]}
    assert unfiltered - allowed
    out = search(s, Q, mode="bm25", k=25, filters={"year_from": 2022})
    assert {h["paper_id"] for h in out["hits"]} <= {p for p, r in attrs.items() if r["year"] >= 2022}


def test_category_restricts_hits_and_unattributed_papers_never_match(corpus):
    s, attrs, bare, _ = corpus
    s.set_attrs(attrs.values())
    astro = {p for p, r in attrs.items() if "astro-ph.GA" in r["categories"]}
    out = search(s, Q, mode="bm25", k=25, filters={"categories": ["astro-ph.GA"]})
    assert out["hits"] and {h["paper_id"] for h in out["hits"]} <= astro
    both = {p for p, r in attrs.items() if {"astro-ph.GA", "cs.LG"} & set(r["categories"])}
    out = search(s, Q, mode="bm25", k=25, group="paper", filters={"categories": ["astro-ph.GA", "cs.LG"]})
    assert {h["paper_id"] for h in out["hits"]} <= both and len(out["hits"]) == len(both)
    for f in ({"year_from": 1900}, {"categories": ["cs.IR", "cs.CL", "astro-ph.GA", "q-bio.BM", "cs.LG"]}):
        assert bare not in {h["paper_id"] for h in search(s, Q, mode="bm25", k=25, filters=f)["hits"]}


def test_empty_paper_attr_degrades_and_ignores_filters(corpus):
    s, _, _, _ = corpus
    a = search(s, Q, mode="bm25", filters={"year_from": 2030})
    b = search(s, Q, mode="bm25")
    assert a["degraded"] == ["filters unavailable: no paper_attr"] and a["hits"] == b["hits"]
    assert "filters" not in a


def test_unknown_filter_keys_and_bad_values_raise(corpus):
    s, _, _, _ = corpus
    for bad in ({"venue": "x"}, {"year_from": "2020"}, {"categories": "cs.IR"}):
        with pytest.raises(ValueError):
            search(s, Q, mode="bm25", filters=bad)
    with pytest.raises(ValueError):
        search(s, Q, kinds=["reference"], filters={"year_from": 2020})


def test_dense_list_is_post_filtered(corpus):
    s, attrs, _, _ = corpus
    s.set_attrs(attrs.values())
    emb = StubEmbedder()
    emb.put_all(s)
    allowed = {p for p, r in attrs.items() if "cs.IR" in r["categories"]}
    for mode in ("dense", "hybrid"):
        out = search(s, Q, mode=mode, embedder=emb, k=25, filters={"categories": ["cs.IR"]})
        assert out["mode"] == mode and out["hits"] and {h["paper_id"] for h in out["hits"]} <= allowed


def test_filter_that_empties_the_dense_list_degrades_and_dense_falls_back(corpus):
    s, attrs, _, _ = corpus
    s.set_attrs(attrs.values())
    emb = StubEmbedder()
    emb.put_all(s)
    f = {"year_from": 2024, "year_to": 2024}
    allowed = {p for p, r in attrs.items() if r["year"] == 2024}
    assert allowed
    for mode in ("dense", "hybrid"):
        out = search(s, Q, mode=mode, embedder=emb, k=5, pool=1, filters=f)  # top-1 dense hit is filtered out
        assert out["mode"] == "bm25" and out["requested_mode"] == mode, out.get("degraded")
        assert "dense unavailable: no dense hit matches the filters" in out["degraded"]
        assert out["hits"] and {h["paper_id"] for h in out["hits"]} <= allowed
    out = search(s, Q, mode="dense", embedder=emb, k=5, filters={"categories": ["nope.XX"]})
    assert out["hits"] == [] and "dense unavailable: no dense hit matches the filters" in out["degraded"]


def _cli(capsys, *args):
    rc = cli.main([str(a) for a in args])
    return rc, json.loads(capsys.readouterr().out)


def test_cli_filters_planner_params(corpus, capsys):
    s, attrs, _, db = corpus
    s.set_attrs(attrs.values())
    rc, out = _cli(capsys, "search", Q, "--db", db, "--mode", "bm25", "-k", 25, "--year-from", 2016,
                   "--year-to", 2018, "--category", "cs.IR", "--category", "astro-ph.GA")
    allowed = {p for p, r in attrs.items() if 2016 <= r["year"] <= 2018
               and {"cs.IR", "astro-ph.GA"} & set(r["categories"])}
    assert rc == 0 and out["hits"] and {h["paper_id"] for h in out["hits"]} <= allowed
    assert out["filters"] == {"year_from": 2016, "year_to": 2018, "categories": ["cs.IR", "astro-ph.GA"]}
    rc, out = _cli(capsys, "search", Q, "--db", db, "--mode", "bm25", "--filters", '{"venue": "NeurIPS"}')
    assert rc == 2 and out["error"]["code"] == "usage" and "venue" in out["error"]["message"]
    rc, out = _cli(capsys, "search", Q, "--db", db, "--mode", "bm25", "--filters", "[1]")
    assert rc == 2
    rc, out = _cli(capsys, "search", Q, "--db", db, "--mode", "bm25", "--planner", "off",
                   "--params", '{"bm25_b": 0.3, "planner_budget": 1000}')
    assert rc == 0 and out["params"]["bm25_b"] == 0.3 and out["params"]["planner"] == "off"
    assert "timings" in out and "planner" not in out
    rc, out = _cli(capsys, "search", Q, "--db", db, "--params", '{"nope": 1}')
    assert rc == 2 and "unknown params" in out["error"]["message"]
    rc, out = _cli(capsys, "search", Q, "--db", db, "--planner", "maybe")
    assert rc == 2
