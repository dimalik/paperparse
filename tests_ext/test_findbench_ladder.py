"""PKG-20261127-181: the ladder's plan, derived vector sets, the v3 runner, timings and the new metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ann_helpers import clustered, records, write_db, write_vectors
from paperparse_ext.corpus import search as search_mod
from paperparse_ext.findbench import ladder
from paperparse_ext.findbench.metrics import compare_units, primary_level, recall_at, unit_components
from paperparse_ext.findbench.run import (CachedEmbedder, QvecCache, check_variant_v3, load_variants, run_variants,
                                          vector_set_of)

A06, A4 = "qwen3-embedding-0.6b", "qwen3-embedding-4b"


class Store:
    """The inventory's view of a store: card profiles, kinds, no facets."""

    def __init__(self, cards=("card0",), kinds=("section", "table_row")):
        self._cards, self._kinds = list(cards), set(kinds)

    def card_profiles(self):
        return self._cards

    def has_kind(self, k):
        return k in self._kinds

    def dense_search(self, model_id, q, *, kinds, limit, params=None, info=None):  # table rows are embedded
        return [("r1", 1.0)] if kinds == ["table_row"] and "table_row" in self._kinds else []


def _fixture(root: Path) -> None:
    for mid, dim in ((A06, 8), (A4, 16)):
        d = root / "vectors" / mid
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"model_id": mid, "dim": dim, "n": 3, "shards": []}))
    for t in ("hnsw", "binary"):
        b = root / "ann" / A06 / t / "k1"
        b.mkdir(parents=True)
        (b / "meta.json").write_text("{}")
    cache = QvecCache(root / ladder.QVECS_DIR)
    for mid, dim in ((A06, 8), (A4, 16)):
        cache.add(mid, {cache.key(cache.text_sent(mid, "q one")): np.ones(dim, np.float32)})


def test_plan_names_per_step_and_skips_missing_inputs(tmp_path):
    _fixture(tmp_path)
    inv = ladder.inventory(tmp_path, Store())
    assert set(inv["arms"]) == {A06, A4} and inv["ann"] == {A06: ["binary", "hnsw"]} and inv["cards"] == ["card0"]
    assert inv["arms"][A06]["dense_kinds"] == {"section": False, "cite_context": False, "table_row": True}
    state = {"chosen": {}}
    names = {}
    notes = {}
    for step in range(1, 11):
        vs, ns = ladder.plan_step(step, inv, state)
        names[step], notes[step] = [v["name"] for v in vs], ns
        if step == 2:  # what step 2's decision would give
            state["chosen"]["arm"] = A06
        if step == 4:
            state["chosen"]["first_stage"] = "binary"
        if step == 5:
            state["chosen"]["lists"] = ["chunk-bm25", "chunk-dense"]
    assert names[1] == ["bm25-raw", "bm25", "bm25@paper"]
    # 4B is stored wider than 1024: the cut form; both arms get the int8 form (no dims change)
    assert names[2] == ["dense-exact-qwen3-embedding-0.6b", "dense-exact-qwen3-embedding-0.6b@int8",
                        "dense-exact-qwen3-embedding-4b", "dense-exact-qwen3-embedding-4b@int8"]
    assert names[3] == ["hdr"] and any("nohdr skipped" in n for n in notes[3])
    assert names[4] == ["dense-exact", "dense-ann-binary", "dense-ann-hnsw"]
    assert names[5] == ["hybrid", "hybrid@paper"]
    assert names[6] == ["base@6", "+section", "+row-bm25", "+row-dense"] and any("+context skipped" in n for n in notes[6])
    assert names[7] == ["base@7", "+card0"] and any("+cited skipped" in n for n in notes[7])
    assert names[8] == [] and any("+card1 skipped" in n for n in notes[8]) and any("+facet skipped" in n for n in notes[8])
    assert names[9] == ["base@9", "agg-sum3"] and any("prior skipped" in n for n in notes[9])
    assert names[10] == [] and notes[10] == ["step 10 skipped: no --rerank-profile given"]
    vs, _ = ladder.plan_step(10, inv, state, rerank_profile="rerank-qwen3-4b")
    assert [v["name"] for v in vs] == ["R-0", "rerank-qwen3-reranker-4b@50", "rerank-qwen3-reranker-4b@100",
                                       "rerank-qwen3-reranker-4b@200"]
    assert {v["pool"] for v in vs} == {200}  # one shared first stage (C-rules PKG-179)
    assert all(v["first_stage"] == "binary" for v in vs if v["embedder"])
    for v in vs:
        check_variant_v3(v)
    # an index without vectors: steps 2-5 skip with a note
    empty = tmp_path / "empty"
    empty.mkdir()
    inv0 = ladder.inventory(empty, Store(cards=(), kinds=()))
    assert ladder.plan_step(2, inv0, {"chosen": {}}) == ([], ["step 2 skipped: no vector set in vectors/ (run embed)"])
    assert ladder.plan_step(5, inv0, {"chosen": {}})[1][0].startswith("step 5 skipped")


def test_hosted_arm_without_query_vectors_is_skipped(tmp_path):
    _fixture(tmp_path)
    d = tmp_path / "vectors" / "openai--text-embedding-3-small@1024"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"model_id": "openai/text-embedding-3-small@1024", "dim": 4, "n": 3}))
    vs, notes = ladder.plan_step(2, ladder.inventory(tmp_path, Store()), {"chosen": {}})
    assert not any("text-embedding" in v["name"] for v in vs)
    assert any("hosted arm: query vectors come from `paperparse-findbench bakeoff`" in n for n in notes)


def test_parse_steps():
    assert ladder.parse_steps("1-3,judge,report") == [1, 2, 3, "judge", "report"]
    assert ladder.parse_steps("qvecs") == ["qvecs"]
    with pytest.raises(ValueError):
        ladder.parse_steps("0-4")
    with pytest.raises(ValueError):
        ladder.parse_steps("bogus")


# --- derived vector sets ---------------------------------------------------------------------------

def _wide_set(root: Path, n=400, d=2048, model="qwen3-embedding-8b"):
    recs = records(n, rows_per_paper=20)
    vecs = clustered(n, d, seed=3, clusters=20)
    write_vectors(root / "vectors" / model, recs, vecs, model_id=model)
    return recs, vecs


def test_truncation_equals_an_endpoint_returning_prefixes(tmp_path):
    from embed_helpers import vec
    recs, _ = _wide_set(tmp_path)
    full = np.stack([vec(r["text_embed"], 2048) for r in recs])  # what a 2048-d endpoint returns
    from paperparse_ext.corpus.vecstore import VecStore
    VecStore(tmp_path / "vectors" / "qwen3-embedding-8b").write_shard("shard-0000", [r["chunk_id"] for r in recs], full)
    name = ladder.derive_vector_set(tmp_path, "qwen3-embedding-8b", dims=1024)
    assert name == "qwen3-embedding-8b@1024"
    ids, got = VecStore(tmp_path / "vectors" / name).open_shard("shard-0000")
    prefix = np.stack([vec(r["text_embed"], 2048)[:1024] for r in recs])  # a fake endpoint: 1024-d prefixes
    want = prefix / np.linalg.norm(prefix, axis=1, keepdims=True)
    want16 = full.astype(np.float16).astype(np.float32)[:, :1024]
    want16 /= np.linalg.norm(want16, axis=1, keepdims=True)
    assert [bytes(i).decode() for i in ids] == [r["chunk_id"] for r in recs]
    assert np.allclose(got.astype(np.float32), want, atol=2e-3)
    assert np.allclose(got.astype(np.float32), want16, atol=1e-3)
    m = json.loads((tmp_path / "vectors" / name / "meta.json").read_text())
    assert m["dim"] == 1024 and m["derived_from"]["set"] == "qwen3-embedding-8b" and m["model_id"] == "qwen3-embedding-8b"
    assert ladder.derive_vector_set(tmp_path, "qwen3-embedding-8b", dims=1024) == name  # idempotent
    # the query side: a cached 2048-d query vector cut to 1024 and renormalised
    cache = QvecCache(tmp_path / "qv")
    q = vec("a query", 2048)
    cache.add("qwen3-embedding-8b", {cache.key(cache.text_sent("qwen3-embedding-8b", "a query")): q})
    e = CachedEmbedder(cache, "qwen3-embedding-8b", dims=1024)
    qq = q[:1024] / np.linalg.norm(q[:1024])
    assert np.allclose(e.embed_query("a query"), qq, atol=1e-6)


def test_int8_scores_correlate_with_float16(tmp_path):
    recs, vecs = _wide_set(tmp_path, n=600, d=256, model="qwen3-embedding-0.6b")
    name = ladder.derive_vector_set(tmp_path, "qwen3-embedding-0.6b", int8=True)
    assert name == "qwen3-embedding-0.6b.i8"
    from paperparse_ext.corpus.vecstore import VecStore
    _, a = VecStore(tmp_path / "vectors" / "qwen3-embedding-0.6b").open_shard("shard-0000")
    _, b = VecStore(tmp_path / "vectors" / name).open_shard("shard-0000")
    qs = clustered(20, 256, seed=9, clusters=20)
    sa = (np.asarray(a, np.float32) @ qs.T).ravel()
    sb = (np.asarray(b, np.float32) @ qs.T).ravel()
    assert np.corrcoef(sa, sb)[0, 1] >= 0.99
    assert (tmp_path / "vectors" / name / "int8-scales.npy").is_file()
    assert vector_set_of({"embedder": "qwen3-embedding-0.6b", "vector_form": {"dims": None, "dtype": "int8"}}) == name


# --- the v3 runner and timings -----------------------------------------------------------------------

def _corpus(root: Path, n=200):
    recs = records(n, rows_per_paper=10)
    for i, r in enumerate(recs):
        r["text_embed"] = f"widget topic{i % 37} alpha{i}"
    s = write_db(root / "corpus.sqlite", recs)
    cols = ("chunk_id", "paper_id", "kind", *s.fts_columns)
    with s.conn:  # the lexical index of these records (``write_db`` fills only ``chunk``)
        s.conn.executemany(f"INSERT INTO chunk_fts({', '.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                           [(r["chunk_id"], r["paper_id"], r["kind"],
                             *[r["text_embed"] if c == "body" else "" for c in s.fts_columns]) for r in recs])
    vecs = clustered(n, 16, seed=1, clusters=10)
    write_vectors(root / "vectors" / "qwen3-embedding-0.6b", recs, vecs, model_id="qwen3-embedding-0.6b")
    return s, recs, vecs


def test_v2_file_still_loads_and_v3_validates(tmp_path):
    p = tmp_path / "v2.json"
    p.write_text(json.dumps({"schema": "findbench-variants/2", "variants": [{"name": "bm25", "mode": "bm25"}]}))
    assert load_variants(p) == [{"name": "bm25", "mode": "bm25"}]
    p3 = tmp_path / "v3.json"
    p3.write_text(json.dumps({"schema": "findbench-variants/3", "variants": [
        {"name": "h", "mode": "hybrid", "lists": ["chunk-bm25", "chunk-dense"], "embedder": A06,
         "params": {"rrf_k": 30}}]}))
    assert load_variants(p3)[0]["params"] == {"rrf_k": 30}
    with pytest.raises(ValueError, match="dense lists need an embedder"):
        check_variant_v3({"name": "x", "mode": "dense", "lists": ["chunk-dense"]})
    with pytest.raises(ValueError, match="unknown field"):
        check_variant_v3({"name": "x", "mode": "bm25", "lists": ["chunk-bm25"], "bogus": 1})


def test_runner_lines_pool_gold_units_and_failed_substitution(tmp_path):
    store, recs, vecs = _corpus(tmp_path)
    qs = [{"qid": f"q{i}", "set": "qs-g", "_sets": ["qs-g"], "type": "T2", "target": "passage",
           "query": recs[i]["text_embed"], "gold": {"chunk_ids": [recs[i]["chunk_id"]], "paper_ids": [recs[i]["paper_id"]],
                                                     "sections": []}} for i in range(0, 50, 7)]
    cache = QvecCache(tmp_path / "qv")
    cache.add(A06, {cache.key(cache.text_sent(A06, q["query"])): vecs[int(q["qid"][1:])] for q in qs})
    vs = [check_variant_v3({"name": "bm25", "mode": "bm25", "lists": ["chunk-bm25"]}),
          check_variant_v3({"name": "dense", "mode": "dense", "lists": ["chunk-dense"], "embedder": A06,
                            "first_stage": "exact"}),
          check_variant_v3({"name": "wrong", "mode": "dense", "lists": ["chunk-dense"], "embedder": A4})]
    embs = {"dense": (CachedEmbedder(cache, A06), ""), "wrong": (CachedEmbedder(cache, A06), "")}
    meta = run_variants(store, qs, vs, tmp_path / "runs", embedders=embs)
    assert meta["bm25"]["status"] == "ok" and meta["dense"]["status"] == "ok"
    assert meta["wrong"]["status"] == "failed" and "no substituted model" in meta["wrong"]["reason"]
    lines = [json.loads(x) for x in (tmp_path / "runs" / "dense.jsonl").read_text().splitlines()]
    assert len(lines) == len(qs)
    bm = [json.loads(x) for x in (tmp_path / "runs" / "bm25.jsonl").read_text().splitlines()]
    assert all(b["hits"] and b["pool"][0] == b["gold_units"][0] for b in bm)
    for ln in lines:
        q = next(q for q in qs if q["qid"] == ln["qid"])
        assert ln["gold_units"] == q["gold"]["chunk_ids"] and ln["pool"][0] == q["gold"]["chunk_ids"][0]
        assert len(ln["hits"]) <= 25 and set(ln["timings"]) >= set(search_mod.TIMING_STAGES) | {"total"}
        assert all("fused_score" in h for h in ln["hits"])
    # resumable: a second run adds nothing
    run_variants(store, qs, vs[:2], tmp_path / "runs", embedders=embs)
    assert len((tmp_path / "runs" / "dense.jsonl").read_text().splitlines()) == len(qs)


def test_timings_sum_to_the_total_with_a_fake_clock(tmp_path, monkeypatch):
    store, recs, vecs = _corpus(tmp_path)
    now = [0.0]

    def clock():
        now[0] += 0.0001  # every reading costs 0.1 ms
        return now[0]

    class SlowStore:
        def __init__(self, s):
            self.s = s

        def __getattr__(self, k):
            a = getattr(self.s, k)
            if k in ("bm25_chunks", "dense_search"):
                def slow(*x, **y):
                    now[0] += 0.010 if k == "bm25_chunks" else 0.020
                    return a(*x, **y)
                return slow
            return a

    class Emb:
        model_id = A06

        def embed_query(self, text):
            now[0] += 0.005
            return vecs[0]

    monkeypatch.setattr(search_mod, "_clock", clock)
    t0 = clock()
    res = search_mod.search(SlowStore(store), "widget topic3", k=10, mode="hybrid", embedder=Emb(),
                            lists=["chunk-bm25", "chunk-dense"], timings=True)
    total = (clock() - t0) * 1000
    t = res["timings"]
    named = sum(t[k] for k in search_mod.TIMING_STAGES)
    assert abs(named - total) <= 0.10 * total and abs(t["total"] - total) <= 0.10 * total
    assert t["fts"] >= 10 and t["embed"] >= 5 and t["dense"] >= 20 and t["dense"] < 25  # embed not counted twice
    # without timings the output has none of them
    assert "timings" not in search_mod.search(store, "widget topic3", k=5, mode="bm25")


# --- metrics --------------------------------------------------------------------------------------

def test_recall_is_symmetric_on_a_duplicated_corpus():
    text = {"a": "x", "a2": "x", "b": "y", "c": "z"}  # a and a2 are the same text
    gold = ["a", "a2", "b"]
    perfect = ["a2", "a", "b", "c"]
    assert recall_at(perfect, gold, 2, key=text.get) == 1.0  # deduped by the same key at the same depth
    assert recall_at(perfect, gold, 10, key=text.get) == 1.0
    assert recall_at(["c", "b"], gold, 1, key=text.get) == 0.0
    assert recall_at(["c", "b"], gold, 2, key=text.get) == 0.5
    assert recall_at([], [], 5) is None


def test_bootstrap_resamples_units_not_queries():
    qs = [{"qid": f"q{i}", "source": {"paper_ids": ["P" if i < 8 else f"R{i}"]}, "gold": {"paper_ids": []}}
          for i in range(10)]
    units = unit_components(qs)
    assert len(set(units.values())) == 3  # eight queries on one paper are one unit
    a = {f"q{i}": {"m": 1.0 if i < 8 else 0.0} for i in range(10)}
    b = {f"q{i}": {"m": 0.0} for i in range(10)}
    by_q = compare_units(a, b, "m", None)
    by_u = compare_units(a, b, "m", units)
    assert by_q["n_units"] == 10 and by_u["n_units"] == 3 and by_u["diff"] == pytest.approx(0.8)
    assert (by_u["hi"] - by_u["lo"]) > (by_q["hi"] - by_q["lo"])  # fewer independent units: a wider interval


def test_primary_level_of_non_t_types_follows_the_target():
    assert primary_level({"type": "known", "target": "paper"}) == "paper"
    assert primary_level({"type": None, "target": "section"}) == "section"
    assert primary_level({"type": "T6", "target": "passage"}) == "paper"


def test_variant_params_reach_search_and_are_echoed(tmp_path):
    store, recs, _ = _corpus(tmp_path)
    qs = [{"qid": "q1", "set": "qs-g", "_sets": ["qs-g"], "type": "T2", "target": "passage", "query": "widget topic3",
           "gold": {"chunk_ids": [recs[3]["chunk_id"]], "paper_ids": [recs[3]["paper_id"]], "sections": []}}]
    vs = [check_variant_v3({"name": "k60", "mode": "bm25", "lists": ["chunk-bm25"]}),
          check_variant_v3({"name": "k5", "mode": "bm25", "lists": ["chunk-bm25"], "params": {"rrf_k": 5}})]
    run_variants(store, qs, vs, tmp_path / "runs")
    a = json.loads((tmp_path / "runs" / "k60.jsonl").read_text())
    b = json.loads((tmp_path / "runs" / "k5.jsonl").read_text())
    assert b["params"] == {"rrf_k": 5} and "params" not in a
    assert a["hits"][0]["score"] == pytest.approx(1 / 61) and b["hits"][0]["score"] == pytest.approx(1 / 6)


def test_sweeps_adopted_params_enter_the_base(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "bench" / "sweeps").mkdir(parents=True)
    (tmp_path / "bench" / "sweeps" / "state.json").write_text(json.dumps({"adopted": {"params": {"rrf_k": 30}}}))
    inv = ladder.inventory(tmp_path, Store())
    vs, _ = ladder.plan_step(6, inv, {"chosen": {"arm": A06}})
    assert vs and all(v["params"] == {"rrf_k": 30} for v in vs)
