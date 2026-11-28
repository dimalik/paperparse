"""PKG-20261127-178: search as a fusion of named lists grouped for a target — each list alone, the
targets, ``agg``, ``exclude``, degradation, ``return_pool``, and the fusion knobs (addendum Part B)."""

from __future__ import annotations

import json

import pytest

from cards_helpers import MODEL, PID, StubEmbedder, build_corpus

from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import (FUSION_KEYS, LISTS, PARAM_DEFAULTS, TARGET_KINDS, fuse, resolve_params,
                                          search)

A, B, C, D = PID["A"], PID["B"], PID["C"], PID["D"]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    return build_corpus(tmp_path_factory.mktemp("lists"))


@pytest.fixture()
def s(corpus):
    st = open_db(corpus / "corpus.sqlite")
    yield st
    st.close()


EMB = StubEmbedder()


def _pids(out):
    return [h["paper_id"] for h in out["hits"]]


# --- each list alone ------------------------------------------------------------------------------

def test_card_keyword_only_through_card_lists(s):
    assert search(s, "ZEBRAFINCH", mode="bm25", k=5)["hits"] == []  # not in any record
    out = search(s, "ZEBRAFINCH", target="paper", lists=["card-bm25"], k=5)
    assert _pids(out) == [B] and out["lists"] == {"card-bm25": 1} and out["card_profile"] == "card1"
    h = out["hits"][0]
    assert h["card"]["fidelity"].startswith("enrich:") and "ZEBRAFINCH" in h["card"]["text"]
    assert "ZEBRAFINCH" not in h["text"] and h["kind"] == "paper"  # model text never as paper text
    dense = search(s, "ZEBRAFINCH", target="paper", lists=["card-dense"], embedder=EMB, k=5)
    assert _pids(dense)[0] == B and dense["model"] == MODEL and dense["mode"] == "dense"
    assert search(s, "ZEBRAFINCH", target="paper", lists=["card-bm25"], card_profile="card0", k=5)["hits"] == []
    intext = search(s, "ZEBRAFINCH", target="paper", lists=["card-bm25"], k=5, params={"card_keywords": "in_text"})
    assert intext["hits"] == [] and intext["card_profile"] == "card1-intext"
    assert intext["params"]["card_keywords"] == "in_text"


def test_citing_sentence_only_through_cited_list(s):
    plain = search(s, "QUOKKAWORD", target="paper", lists=["chunk-bm25"], k=5)
    assert _pids(plain) == [A]  # the citing paper's own passage
    out = search(s, "QUOKKAWORD", target="paper", lists=["cited-bm25"], k=5)
    assert _pids(out) == [C]
    h = out["hits"][0]
    assert h["kind"] == "paper" and "QUOKKAWORD" not in h["text"]  # C's own record, not A's sentence
    assert len(h["support"]) == 1 and s.get_chunk(h["support"][0])["kind"] == "cite_context"


def test_table_only_through_a_row(s):
    assert search(s, "WOMBATWORD", target="table", lists=["chunk-bm25"], k=5)["hits"] == []
    out = search(s, "WOMBATWORD", target="table", lists=["row-bm25"], k=5)
    assert len(out["hits"]) == 1
    h = out["hits"][0]
    assert h["paper_id"] == D and h["kind"] == "table" and h["unit"] == "table" and h["table_id"] == h["object_id"]
    assert s.get_chunk(h["support"][0])["kind"] == "table_row"


def test_facet_alias_boosts_and_never_brings_a_paper_in(s):
    assert search(s, "gec", mode="bm25", k=5)["hits"] == []
    alone = search(s, "gec", target="paper", lists=["facet"], k=5)
    assert alone["hits"] == [] and alone["lists"] == {"facet": 0}  # boost-only: no other list, nothing scored
    base = search(s, "gec abstractword", target="paper", lists=["card-bm25"], k=5)
    out = search(s, "gec abstractword", target="paper", lists=["card-bm25", "facet"], k=5)
    assert out["lists"]["facet"] == 1 and _pids(out)[0] == A and set(_pids(out)) == set(_pids(base))
    fm = out["hits"][0]["facets_matched"]
    assert fm[0]["kind"] == "task" and fm[0]["value"] == "grammatical error correction"
    assert fm[0]["fidelity"].startswith("enrich:")


# --- targets ----------------------------------------------------------------------------------------

def test_paper_target_one_hit_per_paper_with_support_and_card(s):
    out = search(s, "widgets table results", target="paper", embedder=EMB, k=10)
    pids = _pids(out)
    assert len(pids) == len(set(pids)) == 4
    for h in out["hits"]:
        assert h["unit"] == "paper" and 0 <= len(h["support"]) <= 3 and h["card"]["fidelity"]
        assert set(h["ranks"]) <= set(LISTS)
    assert set(out["lists"]) >= {"chunk-bm25", "chunk-dense", "card-bm25", "card-dense", "row-bm25", "facet"}


def test_section_target_one_hit_per_section(s):
    out = search(s, "widgets", target="section", mode="bm25", k=25)
    units = [h["unit_id"] for h in out["hits"]]
    assert len(units) == len(set(units)) > 4
    assert all(h["unit_id"] == f"{h['paper_id']}#{h['section_id']}" for h in out["hits"])
    assert all(h["kind"] in TARGET_KINDS["section"] for h in out["hits"])


def test_table_target_merges_a_row_hit_and_the_table_record(s):
    out = search(s, "WOMBATWORD CAPTIONWORD", target="table", k=10)  # bm25 + row-bm25 by default
    d = [h for h in out["hits"] if h["paper_id"] == D]
    assert len(d) == 1
    h = d[0]
    kinds = {s.get_chunk(c)["kind"] for c in h["support"]}
    assert kinds == {"table", "table_row"} and h["kind"] == "table"
    assert set(h["ranks"]) == {"chunk-bm25", "row-bm25"}


def test_agg_sum3_changes_order_in_the_constructed_case():
    ranked = {"chunk-bm25": [("X", 9.0), ("Y", 8.0), ("Y", 7.0), ("Y", 6.0)]}
    best, _ = fuse(ranked, agg="max")
    assert [u for u, _ in best] == ["X", "Y"]
    summed, _ = fuse(ranked, agg="sum3")
    assert [u for u, _ in summed] == ["Y", "X"]
    assert summed[0][1] == pytest.approx(1 / 62 + 1 / 63 + 1 / 64)
    mean, _ = fuse(ranked, agg="mean3")
    assert [u for u, _ in mean] == ["X", "Y"]
    sl, _ = fuse(ranked, agg="sumlog")
    assert sl[0][0] == "Y" and sl[0][1] == pytest.approx(1 / 62 + 1 / 63 / 1.584962500721156 + 1 / 64 / 2)


def test_agg_through_search_and_alias(s):
    a = search(s, "widgets", target="paper", mode="bm25", k=5, agg="sum3")
    b = search(s, "widgets", target="paper", mode="bm25", k=5, params={"agg": "sum3"})
    assert _pids(a) == _pids(b) and a["params"]["agg"] == "sum3"
    assert search(s, "widgets", target="paper", mode="bm25", k=5, agg="best")["params"]["agg"] == "max"
    with pytest.raises(ValueError):
        search(s, "widgets", target="paper", k=5, agg="max", params={"agg": "sum3"})


# --- exclude, degradation, pool ------------------------------------------------------------------------

def test_exclude_citing_removes_those_contexts_and_nothing_else(s):
    base = search(s, "QUOKKAWORD widgets", target="paper", lists=["cited-bm25", "chunk-bm25"], k=10)
    held = search(s, "QUOKKAWORD widgets", target="paper", lists=["cited-bm25", "chunk-bm25"], k=10,
                  exclude={"citing_paper_ids": [A]})
    assert held["lists"]["cited-bm25"] == 0 and base["lists"]["cited-bm25"] == 1
    assert held["lists"]["chunk-bm25"] == base["lists"]["chunk-bm25"]
    assert held["exclude"] == {"paper_ids": 0, "citing_paper_ids": 1}
    other = search(s, "QUOKKAWORD", target="paper", lists=["cited-bm25"], k=5, exclude={"citing_paper_ids": [B]})
    assert _pids(other) == [C]


def test_exclude_papers_from_every_list_before_the_cut(s):
    lists = ["chunk-bm25", "chunk-dense", "card-bm25", "card-dense", "cited-bm25", "row-bm25", "facet"]
    out = search(s, "QUOKKAWORD ZEBRAFINCH WOMBATWORD gec widgets", target="paper", lists=lists, embedder=EMB,
                 k=10, exclude={"paper_ids": [B, C]})
    assert set(_pids(out)) == {A, D}
    for h in out["hits"]:
        assert all(s.get_chunk(c)["paper_id"] not in (B, C) for c in h["support"])
    one = search(s, "widgets", target="paper", lists=["card-bm25"], k=5, params={"list_depth": {"card-bm25": 1}},
                 exclude={"paper_ids": [A]})
    assert one["lists"]["card-bm25"] == 1 and _pids(one) != [A]  # refilled to the depth
    with pytest.raises(ValueError):
        search(s, "x", target="paper", exclude={"papers": []})


def test_a_missing_list_degrades_and_the_others_fuse(s):
    out = search(s, "widgets", target="paper", lists=["card-dense", "card-bm25"], k=5)  # no embedder
    assert out["degraded"] == ["card-dense unavailable: no embedder"] and out["lists"] == {"card-bm25": 4}
    assert len(out["hits"]) == 4 and out["mode"] == "bm25" and out["requested_mode"] == "hybrid"
    rec = search(s, "widgets", lists=["card-bm25", "chunk-bm25"], k=5)  # a paper list with record units
    assert "card-bm25 unavailable: it does not apply to target record" in rec["degraded"]
    dflt = search(s, "widgets", target="paper", mode="bm25", k=5)
    assert "skipped" not in dflt or "card-bm25" not in dflt["skipped"]


def test_return_pool_beyond_k(s):
    out = search(s, "widgets", mode="bm25", k=3, return_pool=True, params={"pool": 10})
    assert len(out["hits"]) == 3 and len(out["pool"]) == 10
    assert [h["chunk_id"] for h in out["hits"]] == out["pool"][:3]
    paper = search(s, "widgets", target="paper", mode="bm25", k=1, return_pool=True)
    assert len(paper["pool"]) == 4 and paper["pool"][0] == paper["hits"][0]["paper_id"]


# --- defaults, knobs, echo ------------------------------------------------------------------------------

def test_list_path_with_the_hybrid_lists_equals_todays_hybrid(s):
    for q in ("widgets", "QUOKKAWORD sampling", "grammatical error correction", "row17 value"):
        a = search(s, q, embedder=EMB, k=8)
        b = search(s, q, embedder=EMB, k=8, lists=["chunk-bm25", "chunk-dense"])
        assert [h["chunk_id"] for h in a["hits"]] == [h["chunk_id"] for h in b["hits"]]
        assert [h["score"] for h in a["hits"]] == [h["score"] for h in b["hits"]]
        c = search(s, q, embedder=EMB, k=8, params={"rrf_k": 60})  # a knob at its default: same order
        assert [h["chunk_id"] for h in c["hits"]] == [h["chunk_id"] for h in a["hits"]]


def test_list_weight_zero_removes_a_list(s):
    full = search(s, "QUOKKAWORD", target="paper", lists=["chunk-bm25", "cited-bm25"], k=5)
    assert set(_pids(full)) == {A, C}
    off = search(s, "QUOKKAWORD", target="paper", lists=["chunk-bm25", "cited-bm25"], k=5,
                 params={"list_weights": {"cited-bm25": 0}})
    assert _pids(off) == [A] and off["lists"]["cited-bm25"] == 0
    assert off["params"]["list_weights"] == {"chunk-bm25": 1.0, "cited-bm25": 0.0}


def test_every_form_follows_the_weights(s):
    q, lists = "QUOKKAWORD", ["chunk-bm25", "cited-bm25"]
    for form in ("rrf", "wrrf", "convex_minmax", "convex_z"):
        up = search(s, q, target="paper", lists=lists, k=5, params={"fusion": form,
                                                                    "list_weights": {"cited-bm25": 3.0}})
        down = search(s, q, target="paper", lists=lists, k=5, params={"fusion": form,
                                                                      "list_weights": {"chunk-bm25": 3.0}})
        assert _pids(up)[0] == C and _pids(down)[0] == A, form
        assert up["params"]["fusion"] == form and up["params"]["list_weights"] == {"chunk-bm25": 1.0, "cited-bm25": 3.0}
    one = fuse({"x": [("P", 1.0)], "y": [("Q", 1.0)]}, weights={"x": 1.0, "y": 1.0})[0]
    assert one == [("P", 1 / 61), ("Q", 1 / 61)]  # weight 1: exactly the unweighted terms


def test_convex_normalisation_single_equal_and_absent():
    one, _ = fuse({"a": [("X", 5.0)], "b": [("Y", 2.0), ("Z", 1.0)]}, form="convex_minmax")
    assert dict(one) == {"X": 1.0, "Y": 1.0, "Z": 0.0}  # one score maps to 1
    assert [u for u, _ in one] == ["X", "Y", "Z"]  # ties by unit id
    flat, _ = fuse({"a": [("X", 0.7), ("Y", 0.7), ("Z", 0.7)], "b": [("Z", 3.0), ("W", 1.0)]}, form="convex_minmax")
    assert dict(flat) == {"Z": 1.0, "W": 0.0, "X": 0.0, "Y": 0.0}  # all equal (> 1 item): 0, no information
    z, _ = fuse({"a": [("X", 5.0)], "b": [("Y", 3.0), ("Z", 1.0)]}, form="convex_z")
    # X is absent from b: it gets b's lowest z (-1), not 0; a list of one item lifts nobody
    assert dict(z) == {"X": 0.0, "Y": 1.0, "Z": -1.0}
    z2, _ = fuse({"a": [("P", 10.0), ("Q", 9.0), ("R", 1.0)], "b": [("P", 5.0), ("Q", 4.0), ("X", 3.0), ("Y", 2.9)]},
                 form="convex_z")
    d = dict(z2)
    assert d["X"] < d["Q"] and d["R"] < d["Q"]  # absent units are not lifted to the list's mean


def test_rrf_k_and_list_depth_change_the_result(s):
    lists = {"x": [("P", 1), ("Q", 1)], "y": [("S", 1), ("Q", 1), ("T", 1), ("P", 1)]}
    a, b = fuse(lists, k=60)[0], fuse(lists, k=1)[0]
    assert a[0][0] == "Q" and b[0][0] == "P"  # small k rewards first places more
    out = search(s, "widgets", mode="bm25", k=10, params={"list_depth": {"chunk-bm25": 3}})
    assert out["lists"] == {"chunk-bm25": 3} and len(out["hits"]) == 3
    assert out["params"]["list_depth"] == {"chunk-bm25": 3}


def test_facet_score_knob_reorders(s):
    q = "Italian error correction widgets"
    lists = ["card-bm25", "facet"]
    w = {"list_weights": {"card-bm25": 0.001}}  # the facet list decides the order
    idf = search(s, q, target="paper", lists=lists, k=5, params=w)
    kind = search(s, q, target="paper", lists=lists, k=5,
                  params={**w, "facet_score": "idf_kind", "facet_kind_weights": {"language": 5}})
    assert _pids(idf)[0] == B and _pids(kind)[0] == A
    assert kind["params"]["facet_kind_weights"]["language"] == 5.0 and kind["params"]["facet_kind_weights"]["task"] == 2.0
    kw = search(s, "ZEBRAFINCH widgets", target="paper", lists=lists, k=5)
    assert all(m["value"] != "zebrafinch" for h in kw["hits"] for m in h.get("facets_matched", []))
    assert kw["params"]["facet_keywords"] == "in_text"
    allk = search(s, "ZEBRAFINCH widgets", target="paper", lists=lists, k=5, params={"facet_keywords": "all"})
    assert any(m["value"] == "zebrafinch" for h in allk["hits"] for m in h.get("facets_matched", []))


def test_params_echo_and_validation(s):
    out = search(s, "widgets", target="paper", mode="bm25", k=3, params={"fusion": "convex_z"})
    p = out["params"]
    for key in FUSION_KEYS:
        assert key in p
    assert p["fusion"] == "convex_z" and p["rrf_k"] == 60 and p["target"] == "paper"
    assert p["requested"] == {"fusion": "convex_z"} and p["card_profile"] == "card1"
    for bad in ({"fusion": "max"}, {"facet_keywords": "some"}, {"list_weights": {"nope": 1}}, {"list_weights": {"facet": -1}},
                {"list_depth": {"facet": 0}}, {"agg": "sum"}, {"facet_score": "x"}, {"card_keywords": "x"},
                {"facet_kind_weights": {"colour": 1}}):
        with pytest.raises(ValueError):
            resolve_params(bad)
    with pytest.raises(ValueError):
        search(s, "x", target="author")
    with pytest.raises(ValueError):
        search(s, "x", lists=["chunk-bm25", "graph"])
    with pytest.raises(ValueError):
        search(s, "x", target="section", group="paper")
    assert all(PARAM_DEFAULTS[key] is not None for key in FUSION_KEYS)


def test_legacy_echo_has_no_fusion_keys(s):
    out = search(s, "widgets", mode="bm25", params={})
    assert not set(FUSION_KEYS) & set(out["params"]) and "lists" not in out


def test_rerank_document_of_a_paper_unit_starts_with_its_card(s):
    seen = []

    class R:
        model_id = "fake/rr"

        def rerank(self, query, docs):
            seen.extend(docs)
            return [-len(d) for d in docs]

    out = search(s, "widgets", target="paper", mode="bm25", reranker=R(), k=4)
    assert out["mode"] == "bm25+rerank" and out["rerank_model"] == "fake/rr"
    cards = s.get_cards([B], "card1")
    doc_b = next(d for d in seen if d.startswith(cards[B]["text"][:40]))
    assert doc_b.startswith(cards[B]["text"] + "\n")
    assert len(doc_b) <= 1200 + 1 + 400 + 1 + 800


def test_target_kinds_mirror_findbench():
    from paperparse_ext.findbench.run import BY_TARGET
    for t in ("paper", "passage", "figure", "equation"):
        assert (list(TARGET_KINDS[t]) if TARGET_KINDS[t] else None) == BY_TARGET[t]
    assert list(TARGET_KINDS["section"]) == BY_TARGET["section"] + ["section"]


def test_output_is_json(s):
    out = search(s, "gec widgets", target="paper", embedder=EMB, k=5, return_pool=True)
    assert json.loads(json.dumps(out)) == out


def _cli(*args):
    import io
    from contextlib import redirect_stderr, redirect_stdout

    from paperparse_ext.corpus import cli
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main([str(x) for x in args])
    return rc, json.loads(out.getvalue())


def test_cli_search_lists_target_and_facets(corpus):
    rc, out = _cli("--corpus", corpus, "search", "gec widgets", "--mode", "bm25", "--target", "paper",
                   "--lists", "card-bm25,chunk-bm25,facet", "-k", "3")
    assert rc == 0 and len(out["hits"]) == 3 and set(out["lists"]) == {"card-bm25", "chunk-bm25", "facet"}
    assert all("fidelity" in h["card"] for h in out["hits"])
    rc, out = _cli("--corpus", corpus, "search", "widgets", "--mode", "bm25", "--target", "paper", "--agg", "sum3",
                   "--card-profile", "card0", "-k", "2")
    assert rc == 0 and out["params"]["agg"] == "sum3" and out["card_profile"] == "card0"
    rc, out = _cli("--corpus", corpus, "search", "widgets", "--lists", "nope")
    assert rc == 2 and out["error"]["code"] == "usage"
    before = (corpus / "enrich.sqlite").read_bytes()
    rc, out = _cli("--corpus", corpus, "facets", "--kind", "task", "--match", "error")
    assert rc == 0 and out["values"] == [{"norm": "grammatical error correction", "name": "grammatical error correction",
                                          "papers": 1}] and out["fidelity"].startswith("enrich:")
    assert (corpus / "enrich.sqlite").read_bytes() == before  # read-only
    rc, out = _cli("--corpus", corpus, "facets", "--kind", "colour")
    assert rc == 2
    rc, out = _cli("--corpus", corpus.parent / "none", "facets", "--kind", "task")
    assert rc == 3 and out["error"]["code"] == "not_found"


def test_filters_apply_before_the_cut_in_every_list(tmp_path):
    corpus = build_corpus(tmp_path, vectors=True)
    st = open_db(corpus / "corpus.sqlite")
    st.set_attrs([{"paper_id": p, "year": 2020 if p in (A, B) else 2024, "categories": ["cs.CL"]} for p in PID.values()])
    f = {"year_from": 2024}
    for lists in (["chunk-dense"], ["chunk-bm25"], ["card-bm25"], ["card-dense"], ["row-bm25"]):
        out = search(st, "widgets row17 WOMBATWORD", target="paper", lists=lists, embedder=EMB, k=5, filters=f,
                     params={"list_depth": {lists[0]: 2}})
        assert out["lists"][lists[0]] == 2 and set(_pids(out)) <= {C, D}, lists  # refilled to the depth
    held = search(st, "QUOKKAWORD", target="paper", lists=["cited-bm25"], k=5, filters={"year_to": 2020})
    assert held["hits"] == [] and held["lists"] == {"cited-bm25": 0}
    fac = search(st, "gec widgets", target="paper", lists=["facet"], k=5, filters=f)
    assert fac["hits"] == []  # A and B hold the facets, both 2020
    st.close()


def test_cited_and_row_dense_with_the_hold_out(tmp_path):
    import numpy as np
    corpus = build_corpus(tmp_path)
    st = open_db(corpus / "corpus.sqlite")
    rows = [{"chunk_id": r["chunk_id"], "paper_id": r["paper_id"], "model_id": MODEL, "dim": EMB.dim,
             "dtype": "float16", "text_sha256": r["text_sha256"], "vec": EMB.vec(r["text_embed"]).astype(np.float16).tobytes()}
            for r in st.chunks_for_embedding(MODEL, kinds=["cite_context", "table_row"])]
    assert st.put_vectors(rows) == 1 + 160 + 8  # one context, the table rows (4 papers)
    out = search(st, "QUOKKAWORD sampling", target="paper", lists=["cited-dense"], embedder=EMB, k=5)
    assert _pids(out) == [C] and out["lists"] == {"cited-dense": 1}
    held = search(st, "QUOKKAWORD sampling", target="paper", lists=["cited-dense"], embedder=EMB, k=5,
                  exclude={"citing_paper_ids": [A]})
    assert held["hits"] == [] and held["lists"] == {"cited-dense": 0} and "degraded" not in held
    tab = search(st, "WOMBATWORD 39", target="table", lists=["row-dense"], embedder=EMB, k=3)
    assert tab["hits"][0]["paper_id"] == D and tab["hits"][0]["unit"] == "table"
    st.close()


# --- review fixes (PKG-178 review) -------------------------------------------------------------------

def _embed_rich(st):
    import numpy as np
    rows = [{"chunk_id": r["chunk_id"], "paper_id": r["paper_id"], "model_id": MODEL, "dim": EMB.dim,
             "dtype": "float16", "text_sha256": r["text_sha256"], "vec": EMB.vec(r["text_embed"]).astype(np.float16).tobytes()}
            for r in st.chunks_for_embedding(MODEL, kinds=["cite_context", "table_row"])]
    return st.put_vectors(rows)


def test_refill_counts_fetched_items_not_survivors():
    from paperparse_ext.corpus.search import _refill
    src = [(f"x{i}", i < 9) for i in range(100)]  # the first 9 are held out by the post-filter
    calls = []

    def fetch(lim):
        calls.append(lim)
        return src[:lim]

    kept, capped = _refill(fetch, lambda x: "p", 10, None, post=lambda raw: [x for x in raw if not x[1]])
    assert len(kept) == 10 and kept[0][0] == "x9" and not capped and calls == [10, 40]


def test_refill_cap_sets_a_degraded_note(s, monkeypatch):
    import paperparse_ext.corpus.search as S
    kept, capped = S._refill(lambda lim: [("x", 1)] * lim, lambda x: "p", 5, lambda pids: set(), post=None)
    assert kept == [] and capped
    monkeypatch.setattr(S, "MAX_ROWS", 4)
    out = search(s, "widgets", target="paper", lists=["card-bm25"], k=5, params={"list_depth": {"card-bm25": 2}},
                 exclude={"paper_ids": [A, B, C]})
    assert any("restrictions left" in d for d in out.get("degraded", []))


def test_cited_dense_refills_past_held_out_top_contexts(tmp_path):
    corpus = build_corpus(tmp_path, citers=("A", "B", "D"))
    st = open_db(corpus / "corpus.sqlite")
    _embed_rich(st)
    q = "QUOKKAWORD sampling"
    full = st.dense_search(MODEL, EMB.vec(q), kinds=["cite_context"], limit=10)
    order = [st.get_chunk(c)["meta"]["citing_paper_id"] for c, _ in full]
    assert len(order) == 3
    for lists in (["cited-dense"], ["cited-bm25"]):
        out = search(st, q, target="paper", lists=lists, embedder=EMB, k=5, params={"list_depth": {lists[0]: 1}},
                     exclude={"citing_paper_ids": order[:2]})
        assert out["lists"] == {lists[0]: 1} and _pids(out) == [C], lists  # the third context, refilled
        h = out["hits"][0]
        assert st.get_chunk(h["support"][0])["meta"]["citing_paper_id"] == order[2] or lists[0] == "cited-bm25"
    gone = search(st, q, target="paper", lists=["cited-dense"], embedder=EMB, k=5, exclude={"citing_paper_ids": order})
    assert gone["lists"] == {"cited-dense": 0} and "degraded" not in gone
    st.close()


def test_facet_ties_share_one_rank_and_boost_only():
    tied = [(f"p{i:04d}", 0.69) for i in range(1000)]  # 85k-style: one common value, every paper tied
    ranked = {"chunk-bm25": [("z1", 9.0), ("z2", 5.0), ("p0999", 1.0)], "facet": tied}
    fused, ranks = fuse(ranked, tied=("facet",))
    assert set(ranks["facet"].values()) == {500.5}
    d = dict(fused)
    assert d["p0000"] == pytest.approx(1 / 560.5) and d["p0999"] == pytest.approx(1 / 63 + 1 / 560.5)
    assert [u for u, _ in fused][:3] == ["p0999", "z1", "z2"]  # a tied facet value adds 1/560.5, not 1/61
    conv, _ = fuse(ranked, form="convex_minmax", tied=("facet",))
    assert dict(conv)["p0000"] == 0.0  # all-equal list: no information


def test_paper_lists_only_return_papers_of_this_file(tmp_path):
    import sqlite3
    corpus = build_corpus(tmp_path)
    ghost = "0" * 16
    con = sqlite3.connect(corpus / "enrich.sqlite")
    con.execute("INSERT INTO facet VALUES(?,?,?,?,NULL)", (ghost, "task", "grammatical error correction", "GEC"))
    con.commit()
    con.close()
    st = open_db(corpus / "corpus.sqlite")
    st.put_cards([__import__("paperparse_ext.corpus.cards", fromlist=["x"]).card_row(ghost, "card0", "ghost widgets GHOSTWORD",
                                                                                     "parse")])
    st.close()
    st = open_db(corpus / "corpus.sqlite")
    for lists, q in ((["card-bm25"], "GHOSTWORD widgets"), (["card-bm25", "facet"], "gec widgets")):
        out = search(st, q, target="paper", lists=lists, k=1, card_profile="card0", return_pool=True)
        assert ghost not in out["pool"] and len(out["hits"]) == 1, lists
    st.close()


def test_weight_zero_list_is_not_in_mode_or_model(s):
    o = search(s, "widgets", embedder=EMB, k=3, lists=["chunk-bm25", "chunk-dense"],
               params={"list_weights": {"chunk-dense": 0}})
    assert o["mode"] == "bm25" and "model" not in o and o["lists"]["chunk-dense"] == 0


def test_card_search_paper_id_and_kinds_restrict_row_lists(s):
    from paperparse_ext.corpus.search import fts_query
    assert [h["paper_id"] for h in s.card_search(fts_query("widgets"), profile="card0", limit=5, paper_id=B)] == [B]
    out = search(s, "WOMBATWORD", target="table", lists=["row-bm25"], kinds=["passage"], k=3)
    assert out["hits"] == [] and any("row-bm25 unavailable" in d for d in out["degraded"])


def test_dense_fallback_excludes_before_the_cut(s):
    out = search(s, "widgets", mode="dense", embedder=None, k=3, exclude={"paper_ids": [A]},
                 params={"pool": 3})
    assert "dense lists returned nothing: lexical lists instead" in out["degraded"]
    assert len(out["hits"]) == 3 and A not in _pids(out)


@pytest.mark.parametrize("bad", ["empty", "garbage", "schema"])
def test_a_damaged_card_file_degrades_and_is_never_written(tmp_path, bad):
    import sqlite3
    from paperparse_ext.corpus.db import card_db_path
    corpus = build_corpus(tmp_path, vectors=False)
    p = card_db_path(corpus, "card1")
    if bad == "empty":
        p.write_bytes(b"")
    elif bad == "garbage":
        p.write_bytes(b"not a database, just garbage" * 200)
    else:
        con = sqlite3.connect(p)
        con.execute("UPDATE card_meta SET value = 'other/9' WHERE key = 'schema'")
        con.commit()
        con.close()
    before = p.read_bytes()
    st = open_db(corpus / "corpus.sqlite")
    out = search(st, "ZEBRAFINCH widgets", target="paper", lists=["card-bm25", "chunk-bm25"], k=5, card_profile="card1")
    assert any(d.startswith("card-bm25 unavailable") for d in out["degraded"]) and "card-bm25" not in out["lists"]
    assert out["hits"] and p.read_bytes() == before
    st.close()


def test_a_read_only_tree_is_searched_without_writes(tmp_path):
    import os
    corpus = build_corpus(tmp_path)
    files = sorted(x for x in corpus.rglob("*") if x.is_file())
    stamp = {x: x.read_bytes() for x in files}
    for x in files:
        os.chmod(x, 0o444)
    for d in sorted({x.parent for x in files}, key=lambda d: -len(d.parts)):
        os.chmod(d, 0o555)
    try:
        st = open_db(corpus / "corpus.sqlite")
        out = search(st, "ZEBRAFINCH gec widgets", target="paper", embedder=EMB, k=5)
        assert out["lists"]["card-bm25"] >= 1 and "card-dense" in out["lists"]
        st.close()
    finally:
        for d in sorted({x.parent for x in files}):
            os.chmod(d, 0o755)
        for x in files:
            os.chmod(x, 0o644)
    assert {x: x.read_bytes() for x in files} == stamp and sorted(x for x in corpus.rglob("*") if x.is_file()) == files
