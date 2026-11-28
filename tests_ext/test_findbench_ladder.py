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
    for mid, dim in ((A06, 1024), (A4, 2560)):
        d = root / "vectors" / mid
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"model_id": mid, "dim": dim, "n": 3, "shards": []}))
    for t in ("hnsw", "binary"):
        b = root / "ann" / A06 / t / "k1"
        b.mkdir(parents=True)
        (b / "meta.json").write_text("{}")
    cache = QvecCache(root / ladder.QVECS_DIR)
    for mid, dim in ((A06, 1024), (A4, 2560)):
        cache.add(mid, {cache.key_for(mid, "q one"): np.ones(dim, np.float32)})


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
                        "dense-exact-qwen3-embedding-4b", "dense-exact-qwen3-embedding-4b@1024",
                        "dense-exact-qwen3-embedding-4b@int8", "dense-exact-qwen3-embedding-4b@1024@int8"]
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
    cache.add("qwen3-embedding-8b", {cache.key_for("qwen3-embedding-8b", "a query"): q})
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
    vecs = clustered(n, 1024, seed=1, clusters=10)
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
    cache.add(A06, {cache.key_for(A06, q["query"]): vecs[int(q["qid"][1:])] for q in qs})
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


# --- review fixes: errors, fingerprints, block ids, choices per step (C-rules PKG-181) -------------------

def _qs(recs, idx):
    return [{"qid": f"q{i}", "set": "qs-g", "_sets": ["qs-g"], "type": "T2", "target": "passage",
             "query": recs[i]["text_embed"], "source": {"paper_ids": [recs[i]["paper_id"]]},
             "gold": {"chunk_ids": [recs[i]["chunk_id"]], "paper_ids": [recs[i]["paper_id"]], "sections": []}}
            for i in idx]


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.is_file() else []


def test_only_no_searchable_words_is_scored_other_errors_fail_the_arm(tmp_path):
    store, recs, vecs = _corpus(tmp_path)
    qs = _qs(recs, range(0, 40, 7)) + [{"qid": "qz", "set": "qs-g", "_sets": ["qs-g"], "type": "T2",
                                         "target": "passage", "query": "?? !!", "gold": {"chunk_ids": []}}]
    m = run_variants(store, qs, [check_variant_v3({"name": "bm25", "mode": "bm25", "lists": ["chunk-bm25"]})],
                     tmp_path / "runs")
    lines = {x["qid"]: x for x in _lines(tmp_path / "runs" / "bm25.jsonl")}
    assert m["bm25"]["status"] == "ok" and lines["qz"]["error"] == "no searchable words" and lines["qz"]["hits"] == []
    # a bad knob fails the variant before any query; nothing is written
    m = run_variants(store, qs, [check_variant_v3({"name": "bad", "mode": "bm25", "lists": ["chunk-bm25"],
                                                   "params": {"fusion": "bogus"}})], tmp_path / "runs")
    assert m["bad"]["status"] == "failed" and m["bad"]["reason"].startswith("params:")
    assert not (tmp_path / "runs" / "bad.jsonl").exists()
    # a first stage that was never built is refused by the store: the arm fails, no line
    cache = QvecCache(tmp_path / "qv")
    cache.add(A06, {cache.key_for(A06, q["query"]): vecs[int(q["qid"][1:])] for q in qs if q["qid"] != "qz"})
    v = check_variant_v3({"name": "novs", "mode": "dense", "lists": ["chunk-dense"], "embedder": A06,
                          "first_stage": "hnsw"})
    m = run_variants(store, qs[:-1], [v], tmp_path / "runs", embedders={"novs": (CachedEmbedder(cache, A06), "")})
    assert m["novs"]["status"] == "failed" and "DenseRefused" in m["novs"]["reason"]
    assert _lines(tmp_path / "runs" / "novs.jsonl") == []


def test_fingerprints_rerun_a_redefined_variant_and_changed_queries(tmp_path):
    store, recs, vecs = _corpus(tmp_path)
    qs = _qs(recs, range(0, 50, 7))
    v1 = check_variant_v3({"name": "base@6", "mode": "bm25", "lists": ["chunk-bm25"]})
    run_variants(store, qs, [v1], tmp_path / "runs")
    first = _lines(tmp_path / "runs" / "base@6.jsonl")
    assert len(first) == len(qs) and all(x["fp"] for x in first)
    cache = QvecCache(tmp_path / "qv")
    cache.add(A06, {cache.key_for(A06, q["query"]): vecs[int(q["qid"][1:])] for q in qs})
    v2 = check_variant_v3({"name": "base@6", "mode": "dense", "lists": ["chunk-dense"], "embedder": A06,
                           "first_stage": "exact"})
    m = run_variants(store, qs, [v2], tmp_path / "runs", embedders={"base@6": (CachedEmbedder(cache, A06), "")})
    now = _lines(tmp_path / "runs" / "base@6.jsonl")
    assert m["base@6"]["n_done"] == len(qs) and {x["mode"] for x in now} == {"dense"} and len(now) == len(qs)
    assert not {x["fp"] for x in now} & {x["fp"] for x in first}
    # one query's text and another's hold-out change: only those two run again
    qs2 = [dict(q) for q in qs]
    qs2[0]["query"] = recs[1]["text_embed"]
    qs2[1]["exclude"] = {"paper_ids": [recs[0]["paper_id"]], "citing_paper_ids": []}
    calls = []
    import paperparse_ext.corpus.search as S
    orig = S.search

    def spy(*a, **k):
        calls.append(a[1])
        return orig(*a, **k)
    S.search = spy
    try:
        cache.add(A06, {cache.key_for(A06, qs2[0]["query"]): vecs[1]})
        run_variants(store, qs2, [v2], tmp_path / "runs", embedders={"base@6": (CachedEmbedder(cache, A06), "")})
    finally:
        S.search = orig
    assert sorted(calls) == sorted([qs2[0]["query"], qs2[1]["query"]])
    assert len(_lines(tmp_path / "runs" / "base@6.jsonl")) == len(qs)


def test_chunk_variant_arm_is_scored_through_gold_block_ids(tmp_path):
    from paperparse_ext.findbench.report import score_runs_v3
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    store, recs, _ = _corpus(tmp_path / "a")
    for r in recs[:20]:
        store.conn.execute("UPDATE chunk SET block_ids = ? WHERE chunk_id = ?", (json.dumps([f"b{r['chunk_id']}"]),
                                                                              r["chunk_id"]))
    store.conn.commit()
    # the variant chunking: other ids, same parser blocks, other text
    other = [dict(r, chunk_id="v" + r["chunk_id"][1:], text_embed=r["text_embed"] + " extra") for r in recs[:20]]
    vstore = write_db(tmp_path / "b" / "corpus.sqlite", other)
    for r, o in zip(recs[:20], other):
        vstore.conn.execute("UPDATE chunk SET block_ids = ? WHERE chunk_id = ?", (json.dumps([f"b{r['chunk_id']}"]),
                                                                               o["chunk_id"]))
    cols = ("chunk_id", "paper_id", "kind", *vstore.fts_columns)
    vstore.conn.executemany(f"INSERT INTO chunk_fts({', '.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                            [(o["chunk_id"], o["paper_id"], o["kind"],
                              *[o["text_embed"] if c == "body" else "" for c in vstore.fts_columns]) for o in other])
    vstore.conn.commit()
    qs = _qs(recs, [1, 3, 6, 8])
    for q in qs:
        q["gold"]["block_ids"] = [f"b{q['gold']['chunk_ids'][0]}"]
    v = check_variant_v3({"name": "c400", "mode": "bm25", "lists": ["chunk-bm25"], "chunk_variant": "c400"})
    m = run_variants(store, qs, [v], tmp_path / "runs", stores={"chunk:c400": vstore})
    assert m["c400"]["status"] == "ok", m
    lines = {x["qid"]: x for x in _lines(tmp_path / "runs" / "c400.jsonl")}
    for q in qs:
        want = "v" + q["gold"]["chunk_ids"][0][1:]
        assert lines[q["qid"]]["gold_chunk_ids"] == [want] and lines[q["qid"]]["gold_units"] == [want]
        assert lines[q["qid"]]["space"] == "chunk:c400"
    sc = score_runs_v3({"c400": lines}, qs, {})
    assert all(s["primary_hit@1"] == 1.0 for s in sc["c400"].values())  # graded against the mapped gold
    # without block ids the arm is refused
    for q in qs:
        q["gold"].pop("block_ids")
    m = run_variants(store, qs, [dict(v, name="c400b")], tmp_path / "runs", stores={"chunk:c400": vstore})
    assert m["c400b"]["status"] == "failed" and "block_ids" in m["c400b"]["reason"]


def test_cached_embedder_and_qvec_cache_guards(tmp_path):
    cache = QvecCache(tmp_path / "qv")
    v = np.ones(1024, np.float32)
    cache.add(A06, {cache.key_for(A06, "a query"): v})
    e = CachedEmbedder(cache, A06)
    assert e.embed_query("a query").shape == (1024,)
    with pytest.raises(TypeError, match="takes no"):
        e.embed_query("a query", template="none")
    with pytest.raises(ValueError, match="different widths"):
        cache.add(A06, {cache.key_for(A06, "other"): np.ones(16, np.float32)})
    # another weights revision / model tag: the file is not reused
    ids = json.loads((tmp_path / "qv" / f"{A06}.ids.json").read_text())
    ids["tag"] = ids["tag"].replace("max_tokens", "rev-x|max_tokens")
    (tmp_path / "qv" / f"{A06}.ids.json").write_text(json.dumps(ids))
    assert QvecCache(tmp_path / "qv").has(A06) == 0
    assert QvecCache(tmp_path / "qv").get(A06, "a query") is None


def test_choices_are_rebuilt_per_step_and_later_steps_go_stale():
    from paperparse_ext.findbench import gates as G
    qs = [{"qid": f"s{i}", "_sets": ["qs-g"], "type": "T5", "target": "section", "origin": "llm",
           "source": {"paper_ids": [f"P{i}"]}, "gold": {"paper_ids": []}} for i in range(30)]
    flat = {x["qid"]: {G.NDCG: 0.5} for x in qs}
    ev = G.Evidence(scored={"base@6": flat, "+section": flat}, qmap={x["qid"]: x for x in qs},
                    units={x["qid"]: x["qid"] for x in qs}, counts={"qs-g": True},
                    ops={"+section": {"baseline": "base@6"}, "base@6": {}})
    c5: dict = {}  # step 6 was planned on the empty choice set (no earlier step in this state)
    state = {"chosen": {}, "steps": {
        "6": {"variants": [{"name": "base@6"}, {"name": "+section"}], "chosen_in": c5,
              "chosen_after": {**c5, "add_kinds": ["section"]}},  # adopted earlier, on other numbers
        "7": {"variants": [], "chosen_in": {**c5, "add_kinds": ["section"]}, "chosen_after": {**c5, "add_kinds": ["section"]}}}}
    changes, stale = ladder.replay(ev, state, {"arms": {}})
    assert state["steps"]["6"]["chosen_after"] == c5  # the keep rule fails now: the adoption is dropped
    assert stale == [7] and state["steps"]["7"]["stale"] and state["chosen"] == c5
    assert any("step 6: choices" in x for x in changes)
    assert ladder.chosen_before(state, 7) == c5


def test_g_rr_merges_rerank_arms_of_every_profile(tmp_path, monkeypatch):
    store, recs, _ = _corpus(tmp_path)
    qs = _qs(recs, range(0, 60, 3))

    class FakeRR:
        source = "local"

        def __init__(self, model):
            self.model_id = self.requested_model = model

        def rerank(self, query, docs, **kw):
            return [float(len(set(query.split()) & set(d.split()))) for d in docs]

    def fake_rerankers(variants, **kw):
        return {v["name"]: (FakeRR(v["rerank"]["model"]), "local", "") for v in variants if v.get("rerank")}
    monkeypatch.setattr(ladder, "_rerankers", fake_rerankers)
    ladder.run_ladder(tmp_path, store, [10], queries=qs, rerank_profile="rerank-qwen3-0.6b", links=())
    ladder.run_ladder(tmp_path, store, [10], queries=qs, rerank_profile="rerank-qwen3-4b", links=())
    st = ladder.load_state(tmp_path)
    names = [v["name"] for v in st["steps"]["10"]["variants"]]
    assert names[0] == "R-0" and len(names) == 7
    assert {n.rsplit("@", 1)[0] for n in names[1:]} == {"rerank-qwen3-reranker-0.6b", "rerank-qwen3-reranker-4b"}
    rr = next(g for g in st["steps"]["10"]["gates"] if g["gate"] == "G-RR")
    assert len(rr["arms"]) == 6  # decided over every arm that ran against the one shared R-0
    from paperparse_ext.findbench.gates import _rr_cost
    assert _rr_cost("rerank-qwen3-reranker-0.6b@200") < _rr_cost("rerank-qwen3-reranker-4b@50")


# --- delta review: content signature, plan over all queries, empty maps, no words, gold hash ------------

def test_changed_vectors_under_the_same_name_are_rerun(tmp_path):
    from paperparse_ext.corpus import vindex
    store, recs, vecs = _corpus(tmp_path)
    qs = _qs(recs, range(0, 60, 6))
    cache = QvecCache(tmp_path / "qv")
    cache.add(A06, {cache.key_for(A06, q["query"]): vecs[int(q["qid"][1:])] for q in qs})
    v = check_variant_v3({"name": "dense", "mode": "dense", "lists": ["chunk-dense"], "embedder": A06,
                          "first_stage": "exact"})
    emb = {"dense": (CachedEmbedder(cache, A06), "")}
    run_variants(store, qs, [v], tmp_path / "runs", embedders=emb)
    fp0 = {x["fp"] for x in _lines(tmp_path / "runs" / "dense.jsonl")}
    run_variants(store, qs, [v], tmp_path / "runs", embedders=emb)
    assert {x["fp"] for x in _lines(tmp_path / "runs" / "dense.jsonl")} == fp0  # unchanged index: reused
    write_vectors(tmp_path / "vectors" / A06, recs, clustered(len(recs), 1024, seed=99, clusters=10), model_id=A06)
    getattr(vindex, "_CACHE", {}).clear()
    m = run_variants(store, qs, [v], tmp_path / "runs", embedders=emb)
    now = _lines(tmp_path / "runs" / "dense.jsonl")
    assert m["dense"]["status"] == "ok" and len(now) == len(qs) and not {x["fp"] for x in now} & fp0


def test_fingerprint_normalises_params_and_hashes_target_and_gold(tmp_path):
    store, recs, _ = _corpus(tmp_path)
    qs = _qs(recs, range(0, 40, 4))
    base = {"name": "h", "mode": "bm25", "lists": ["chunk-bm25"], "params": {"rrf_k": 60}}
    run_variants(store, qs, [check_variant_v3(base)], tmp_path / "runs")
    h0 = (tmp_path / "runs" / "h.jsonl").read_bytes()
    for same in (dict(base, params={"rrf_k": 60.0}), dict(base, params={}), dict(base, note="x", step=9, sets=None),
                 dict(base, text_form="hdr", pool=100, embedder=None)):
        run_variants(store, qs, [check_variant_v3(same)], tmp_path / "runs")
        assert (tmp_path / "runs" / "h.jsonl").read_bytes() == h0, same
    qs2 = [dict(qs[0], gold=dict(qs[0]["gold"], chunk_ids=[recs[7]["chunk_id"]]))] + qs[1:]
    run_variants(store, qs2, [check_variant_v3(base)], tmp_path / "runs")
    l0 = next(x for x in _lines(tmp_path / "runs" / "h.jsonl") if x["qid"] == qs[0]["qid"])
    assert l0["gold_units"] == [recs[7]["chunk_id"]]  # same text, new gold: re-run


def test_only_qids_keeps_the_other_lines(tmp_path):
    store, recs, _ = _corpus(tmp_path)
    qs = _qs(recs, range(0, 40, 4))
    v = check_variant_v3({"name": "bm", "mode": "bm25", "lists": ["chunk-bm25"]})
    run_variants(store, qs, [v], tmp_path / "runs")
    before = _lines(tmp_path / "runs" / "bm.jsonl")
    new = _qs(recs, [41])
    m = run_variants(store, qs + new, [v], tmp_path / "runs", only_qids={new[0]["qid"]})
    after = _lines(tmp_path / "runs" / "bm.jsonl")
    assert len(after) == len(before) + 1 and after[:len(before)] == before and m["bm"]["n_planned"] == len(qs) + 1


def test_record_gold_with_an_empty_block_mapping_fails_the_arm(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    store, recs, _ = _corpus(tmp_path / "a")
    other = [dict(r, chunk_id="v" + r["chunk_id"][1:]) for r in recs[:20]]
    vstore = write_db(tmp_path / "b" / "corpus.sqlite", other)  # no block_ids: nothing overlaps
    qs = _qs(recs, [1, 3, 6])
    for q in qs:
        q["gold"]["block_ids"] = ["b-nowhere"]
    v = check_variant_v3({"name": "c", "mode": "bm25", "lists": ["chunk-bm25"], "chunk_variant": "c"})
    m = run_variants(store, qs, [v], tmp_path / "runs", stores={"chunk:c": vstore})
    assert m["c"]["status"] == "failed" and m["c"]["reason"].startswith("refused: 3 queries")
    assert _lines(tmp_path / "runs" / "c.jsonl") == []


def test_no_searchable_words_is_the_same_empty_line_for_every_arm(tmp_path):
    store, recs, vecs = _corpus(tmp_path)
    qz = [{"qid": "qz", "set": "qs-g", "_sets": ["qs-g"], "type": "T2", "target": "passage", "query": "?? !!",
           "gold": {"chunk_ids": [recs[0]["chunk_id"]], "paper_ids": [recs[0]["paper_id"]], "sections": []}}]
    cache = QvecCache(tmp_path / "qv")
    cache.add(A06, {cache.key_for(A06, "?? !!"): vecs[0]})
    vs = [check_variant_v3({"name": n, "mode": md, "lists": ls, "embedder": A06 if md != "bm25" else None,
                            "first_stage": "exact" if md != "bm25" else None})
          for n, md, ls in (("b", "bm25", ["chunk-bm25"]), ("d", "dense", ["chunk-dense"]),
                            ("h", "hybrid", ["chunk-bm25", "chunk-dense"]))]
    m = run_variants(store, qz, vs, tmp_path / "runs", embedders={n: (CachedEmbedder(cache, A06), "") for n in "dh"})
    for n in "bdh":
        (ln,) = _lines(tmp_path / "runs" / f"{n}.jsonl")
        assert m[n]["status"] == "ok" and ln["hits"] == [] and ln["error"] == "no searchable words"


def test_a_stale_predecessor_refuses_the_step_and_choices_publish_from_the_last_valid_step(tmp_path):
    store, recs, _ = _corpus(tmp_path)
    qs = _qs(recs, range(0, 20, 4))
    ladder.run_ladder(tmp_path, store, [1], queries=qs, links=())
    st = ladder.load_state(tmp_path)
    st["steps"]["1"]["chosen_after"] = {"arm": "x"}
    st["steps"]["5"] = {"variants": [], "chosen_in": {"arm": "other"}, "chosen_after": {"arm": "other", "lists": ["y"]},
                        "stale": True}
    st["chosen"] = ladder.published_choices(st)
    assert st["chosen"] == {"arm": "x"}
    ladder.save_state(tmp_path, st)
    out = ladder.run_ladder(tmp_path, store, [6], queries=qs, links=())
    assert "refused" in out[6] and "step 5 is stale" in out[6]["refused"]
    assert "6" not in ladder.load_state(tmp_path)["steps"]


def test_judge_reads_a_variant_pool_from_its_own_store(tmp_path):
    from paperparse_ext.findbench.judge import build_pool, judge_pool
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    store, recs, _ = _corpus(tmp_path / "a")
    other = [dict(r, chunk_id="v" + r["chunk_id"][1:]) for r in recs[:20]]
    vstore = write_db(tmp_path / "b" / "corpus.sqlite", other)
    runs = tmp_path / "runs"
    runs.mkdir()
    q = _qs(recs, [1])[0]
    (runs / "c.jsonl").write_text(json.dumps({"qid": "q1", "variant": "c", "space": "chunk:c", "hits": [
        {"rank": 1, "chunk_id": other[1]["chunk_id"], "paper_id": other[1]["paper_id"]}]}) + "\n")
    pool = build_pool(runs, [q], depth=5)
    assert {r.get("space") for r in pool} == {"chunk:c", None}

    class Fake:
        def __call__(self, body):
            return {"choices": [{"message": {"content": json.dumps({"grade": 2})}}]}
    res = judge_pool(pool, store, tmp_path / "j.jsonl", endpoints=["http://127.0.0.1:1/v1/chat/completions"],
                     transport=Fake(), stores={"chunk:c": vstore})
    assert res["judged"] == 2 and res["errors"] == 0
    res = judge_pool(pool, store, tmp_path / "k.jsonl", endpoints=["http://127.0.0.1:1/v1/chat/completions"],
                     transport=Fake())
    assert res["judged"] == 1 and res["errors"] == 1  # without its store the variant record cannot be read
