"""PKG-20261127-174: ``Store.dense_search`` and the dense list of ``search()`` over vector shards.

Restricted searches are checked against an oracle (exact cosine over the eligible rows): equal for
exact paths, recall for first stages. FAISS-free tests do not skip without FAISS."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ann_helpers import MODEL, VecEmbedder, cid, exact_top, make_corpus
from lex_helpers import StubEmbedder, fixture_docs

from paperparse_ext.corpus import vindex
from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search
from paperparse_ext.corpus.store import DenseRefused

N, D = 30_000, 32
ROOT = Path(__file__).resolve().parents[1]
Q = "anything at all"
EXACT_PATHS = ("exact", "exact_paper", "exact_filtered", "exact_masked")


def _q(vecs, row, seed=0):
    rng = np.random.default_rng(seed + row)
    q = vecs[row] + 0.05 * rng.standard_normal(vecs.shape[1]).astype(np.float32)
    return q / np.linalg.norm(q)


def _oracle(recs, vecs, q, k, pred):
    rows = [i for i, r in enumerate(recs) if pred(r)]
    return [recs[i]["chunk_id"] for i, _ in exact_top(vecs, q, k, rows)] if rows else []


def _check(out, want, k):
    """Exact paths: the oracle, in order. First stages: the oracle's count and recall ≥ 0.9."""
    got = [h["chunk_id"] for h in out["hits"]]
    path = out["params"]["dense"]["path"]
    if path in EXACT_PATHS:
        assert got == want, path
    else:
        assert len(got) == min(k, len(want)) and len(set(got) & set(want)) >= 0.9 * len(want), path


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    pytest.importorskip("faiss")
    root = tmp_path_factory.mktemp("dense") / "c"
    s, recs, vecs = make_corpus(root, N, D, attrs=True, shard_rows=7000)
    lone = recs[0]["paper_id"]  # the only paper of 1999: a filter that leaves its 50 rows
    with s.conn:
        s.conn.execute("UPDATE paper_attr SET year = 1999 WHERE paper_id = ?", (lone,))
    di = vindex.open_index(root, MODEL, store=s)
    for t in vindex.TYPES:
        p = vindex._check_build(t, {}, di.shards.n, D)
        vindex.build_first_stage(t, di.shards, vindex.ann_dir(root, "test--syn") / t / vindex.build_key(t, p), p,
                                 seed=3)
    vindex.clear_cache()
    attrs = s.paper_attrs(sorted({r["paper_id"] for r in recs}))
    yield root, s, recs, vecs, lone, attrs
    s.close()


@pytest.fixture()
def small(tmp_path):
    s, recs, vecs = make_corpus(tmp_path / "c", 3000, 16, shard_rows=1000, attrs=True)
    yield tmp_path / "c", s, recs, vecs
    s.close()
    vindex.clear_cache()


def test_a_corpus_without_shards_takes_the_stored_vector_path(tmp_path, monkeypatch):
    import paperparse_ext.corpus.vectors as vectors_mod
    s = open_db(tmp_path / "c.sqlite")
    for d in fixture_docs(6):
        s.replace_paper(chunk_paper(d))
    emb = StubEmbedder()
    emb.put_all(s)
    calls = []
    real = vectors_mod.dense_top
    monkeypatch.setattr(vectors_mod, "dense_top", lambda rows, q, limit: calls.append(len(rows)) or real(rows, q, limit))
    out = search(s, "gradient loss", mode="dense", embedder=emb, k=5, params={})
    assert calls and out["mode"] == "dense" and "degraded" not in out
    assert out["params"]["first_stage"] == "table" and out["params"]["dense"]["exact"] is True
    with pytest.raises(DenseRefused):  # a first stage needs vector shards: refused, never replaced
        search(s, "gradient loss", mode="dense", embedder=emb, params={"first_stage": "hnsw"})
    s.close()


def _script(code: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'tests_ext'}"}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=cwd, env=env, timeout=300)


BLOCK_FAISS = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "faiss" or name.startswith("faiss."):
            raise ImportError("faiss blocked for the test")
sys.meta_path.insert(0, _Block())
"""


def test_50k_rows_without_ann_are_searched_exactly_with_faiss_blocked(tmp_path):
    make_corpus(tmp_path / "c", 50_000, 16, shard_rows=20_000)[0].close()
    code = BLOCK_FAISS + """
import json, sys, numpy as np
from ann_helpers import VecEmbedder, exact_top, cid
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search
s = open_db("c/corpus.sqlite")
vecs = np.concatenate([np.load(f"c/vectors/test--syn/shard-000{i}.f16.npy").astype(np.float32) for i in range(3)])
q = vecs[123] / np.linalg.norm(vecs[123])
out = search(s, "anything", mode="dense", embedder=VecEmbedder(q), k=10, params={})
want = [cid(r) for r, _ in exact_top(vecs, q, 10)]
print(json.dumps({"faiss": "faiss" in sys.modules, "degraded": out.get("degraded"), "mode": out["mode"],
                  "first": out["params"]["first_stage"], "ok": [h["chunk_id"] for h in out["hits"]] == want}))
"""
    r = _script(code, tmp_path)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got == {"faiss": False, "degraded": None, "mode": "dense", "first": "flat", "ok": True}


def test_no_faiss_above_two_million_rows_is_lexical_with_a_note(corpus, tmp_path):
    root = tmp_path / "c"
    shutil.copytree(corpus[0], root)
    vm = root / "vectors" / "test--syn" / "meta.json"
    m = json.loads(vm.read_text())
    m["shards"][0]["n"] += 3_000_000  # the row count faked in meta.json
    vm.write_text(json.dumps(m))
    vindex.write_json(vindex.ann_dir(root, "test--syn") / "meta.json", {"default": {"type": "hnsw", "key": None}})
    code = BLOCK_FAISS + """
import json, numpy as np
from ann_helpers import VecEmbedder
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search
s = open_db("c/corpus.sqlite")
emb = VecEmbedder(np.ones(32, np.float32) / 32 ** 0.5)
res = {m: search(s, "anything", mode=m, embedder=emb, k=5) for m in ("dense", "hybrid")}
print(json.dumps({m: [o["mode"], o.get("degraded")] for m, o in res.items()} | {"calls": emb.calls}))
"""
    r = _script(code, tmp_path)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["dense"] == ["bm25", ["dense unavailable: no first-stage index"]]
    assert got["hybrid"] == ["bm25", ["dense unavailable: no first-stage index"]]
    assert got["calls"] == 0  # the query is never embedded when nothing can be searched


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_the_two_million_boundary_and_restricted_searches_without_a_first_stage(small, monkeypatch, delta):
    """``EXACT_MAX_ROWS`` lowered around a valid 3 000-row set: ≤ → exact; > → only restricted searches."""
    root, s, recs, vecs = small
    monkeypatch.setattr(vindex, "EXACT_MAX_ROWS", 3000 + delta)
    vindex.clear_cache()
    emb = VecEmbedder(_q(vecs, 42))
    out = search(s, Q, mode="dense", embedder=emb, k=5, params={})
    if delta >= 0:
        assert out["mode"] == "dense" and out["params"]["first_stage"] == "flat"
        return
    assert out["mode"] == "bm25" and out["degraded"] == ["dense unavailable: no first-stage index"]
    pid = recs[42]["paper_id"]
    out = search(s, Q, mode="dense", embedder=emb, k=8, paper_id=pid, params={})
    assert out["mode"] == "dense" and out["params"]["first_stage"] == "none"
    _check(out, _oracle(recs, vecs, emb.q, 8, lambda r: r["paper_id"] == pid), 8)
    out = search(s, Q, mode="dense", embedder=emb, k=8, kinds=["table"], params={})  # 600 rows ≤ SMALL_EXACT_ROWS
    assert out["params"]["dense"]["path"] == "exact_masked"
    _check(out, _oracle(recs, vecs, emb.q, 8, lambda r: r["kind"] == "table"), 8)


def test_a_flat_default_set_grown_past_the_bound_stays_exact_with_a_note(small, monkeypatch):
    root, s, recs, vecs = small
    vindex.write_json(vindex.ann_dir(root, "test--syn") / "meta.json", {"default": {"type": "flat", "key": None}})
    monkeypatch.setattr(vindex, "EXACT_MAX_ROWS", 2999)
    vindex.clear_cache()
    out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 1)), k=5, params={})
    assert out["mode"] == "dense" and out["params"]["first_stage"] == "flat"
    assert "run ann --model test/syn" in out["degraded"][0] and "3000 rows" in out["degraded"][0]


def test_faiss_missing_on_a_small_set_falls_back_to_exact_with_a_note(small, monkeypatch):
    root, s, _, vecs = small
    vindex.write_json(vindex.ann_dir(root, "test--syn") / "meta.json", {"default": {"type": "hnsw", "key": None}})
    monkeypatch.setattr(vindex, "faiss_available", lambda: False)
    vindex.clear_cache()
    out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 5)), k=5, params={})
    assert out["mode"] == "dense" and out["params"]["first_stage"] == "flat"
    assert out["degraded"] == ["first stage hnsw is not built; exact shards used"]
    with pytest.raises(DenseRefused):  # asked for explicitly: refused
        search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 5)), params={"first_stage": "hnsw"})
    with pytest.raises(DenseRefused):  # a build key with auto is explicit too
        search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 5)), params={"ann_key": "M32-efc200"})


@pytest.mark.parametrize("kind", ["flat", *vindex.TYPES])
def test_kinds_paper_and_filter_restrictions_against_the_oracle(corpus, kind):
    root, s, recs, vecs, _, attrs = corpus
    p = {"first_stage": kind}
    for row in (10, 777, 20_001):  # queries near rows of another kind: the nearest rows are excluded
        emb = VecEmbedder(_q(vecs, row))
        k10 = lambda r: r["kind"] == "table"  # noqa: E731
        out = search(s, Q, mode="dense", embedder=emb, k=10, kinds=["table"], params=p)
        assert out["params"]["first_stage"] == kind
        _check(out, _oracle(recs, vecs, emb.q, 10, k10), 10)
        pid = recs[row]["paper_id"]
        out = search(s, Q, mode="dense", embedder=emb, k=25, paper_id=pid, params=p)
        assert out["params"]["dense"]["path"] == "exact_paper"
        _check(out, _oracle(recs, vecs, emb.q, 25, lambda r: r["paper_id"] == pid), 25)
        out = search(s, Q, mode="dense", embedder=emb, k=10, paper_id=pid, kinds=["passage"], params=p)
        _check(out, _oracle(recs, vecs, emb.q, 10, lambda r: r["paper_id"] == pid and r["kind"] == "passage"), 10)
        # paper + filter + kinds: the paper's own year passes or excludes it
        year = attrs[pid]["year"]
        for f, keep in (({"year_from": year, "year_to": year}, True), ({"year_from": 1900, "year_to": 1901}, False)):
            out = search(s, Q, mode="dense", embedder=emb, k=10, paper_id=pid, kinds=["passage", "table"], filters=f,
                         params=p)
            want = _oracle(recs, vecs, emb.q, 10, lambda r: keep and r["paper_id"] == pid
                           and r["kind"] in ("passage", "table"))
            assert [h["chunk_id"] for h in out["hits"]] == want
            if not keep:
                assert "dense unavailable: no dense hit matches the filters" in out["degraded"]


@pytest.mark.parametrize("kind", ["flat", *vindex.TYPES])
def test_year_and_category_filters_against_the_oracle(corpus, kind):
    root, s, recs, vecs, lone, attrs = corpus
    p = {"first_stage": kind}
    emb = VecEmbedder(_q(vecs, 4321))
    f = {"categories": ["cs.IR"]}
    out = search(s, Q, mode="dense", embedder=emb, k=20, filters=f, params=p)
    assert out["params"]["dense"]["filtered"] is True and "degraded" not in out
    _check(out, _oracle(recs, vecs, emb.q, 20, lambda r: "cs.IR" in attrs[r["paper_id"]]["categories"]), 20)
    f = {"year_from": 2016, "year_to": 2017, "categories": ["cs.CL"]}
    out = search(s, Q, mode="dense", embedder=emb, k=20, kinds=["passage"], filters=f, params=p)
    _check(out, _oracle(recs, vecs, emb.q, 20, lambda r: r["kind"] == "passage" and 2016 <= attrs[r["paper_id"]]["year"]
                        <= 2017 and "cs.CL" in attrs[r["paper_id"]]["categories"]), 20)
    out = search(s, Q, mode="dense", embedder=emb, k=25, filters={"year_from": 1999, "year_to": 1999}, params=p)
    want = exact_top(vecs, emb.q, 25, [i for i, r in enumerate(recs) if r["paper_id"] == lone])
    assert [h["chunk_id"] for h in out["hits"]] == [recs[i]["chunk_id"] for i, _ in want]  # 50 rows: exact
    assert np.allclose([h["score"] for h in out["hits"]], [x for _, x in want], atol=1e-4)
    out = search(s, Q, mode="dense", embedder=emb, k=5, filters={"categories": ["nope.XX"]}, params=p)
    assert out["hits"] == [] and "dense unavailable: no dense hit matches the filters" in out["degraded"]


@pytest.mark.parametrize("delta", [0, 1])
def test_the_small_exact_boundary(corpus, monkeypatch, delta):
    root, s, recs, vecs, _, _ = corpus
    n_table = sum(r["kind"] == "table" for r in recs)
    monkeypatch.setattr(vindex, "SMALL_EXACT_ROWS", n_table - 1 + delta)
    out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 9)), k=10, kinds=["table"],
                 params={"first_stage": "hnsw"})
    assert out["params"]["dense"]["path"] == ("exact_masked" if delta else "first_stage")


def test_first_stage_reads_at_most_rescore_rows(corpus, monkeypatch):
    root, s, _, vecs, _, _ = corpus
    read = [0]

    class Counting:
        def __init__(self, m):
            self.m, self.shape, self.dtype = m, m.shape, m.dtype

        def __getitem__(self, k):
            a = self.m[k]
            read[0] += a.shape[0]
            return a

    real = vindex._open_vectors
    monkeypatch.setattr(vindex, "_open_vectors", lambda p: Counting(real(p)))
    for kind in vindex.TYPES:
        vindex.clear_cache()
        read[0] = 0
        out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 99)), params={"first_stage": kind})
        # rescoring gathers ≤ rescore rows; the float64 final order reads the ≤ limit (+ ties) kept rows again
        assert out["hits"] and 0 < read[0] <= out["params"]["rescore"] + 60, (kind, read[0])
    vindex.clear_cache()
    read[0] = 0
    out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 99)), params={"first_stage": "flat"})
    assert N <= read[0] <= N + 60 and out["params"]["rescore"] is None  # exact: every row once
    vindex.clear_cache()


def test_stale_rows_are_refilled_before_the_cut_with_a_note(small):
    root, s, recs, vecs = small
    emb = VecEmbedder(_q(vecs, 300))
    before = search(s, Q, mode="dense", embedder=emb, k=10)
    top = [h["chunk_id"] for h in before["hits"]]
    with s.conn:  # the 4 best records were re-parsed after they were embedded
        s.conn.executemany("UPDATE chunk SET text_sha256 = 'deadbeef' || substr(text_sha256, 9) WHERE chunk_id = ?",
                           [(c,) for c in top[:4]])
    out = search(s, Q, mode="dense", embedder=emb, k=10, params={})
    got = [h["chunk_id"] for h in out["hits"]]
    assert len(got) == 10 and not set(got) & set(top[:4]) and got[:6] == top[4:]
    assert out["params"]["dense"]["stale_dropped"] == 4
    assert any(d.startswith("dense: 4 row(s) skipped") for d in out["degraded"]) and out["mode"] == "dense"


def test_params_are_echoed_effective_and_refused_when_impossible(corpus):
    root, s, _, vecs, _, _ = corpus
    emb = VecEmbedder(_q(vecs, 2024))
    a = search(s, Q, mode="dense", embedder=emb, k=8)
    b = search(s, Q, mode="dense", embedder=emb, k=8, params={})
    echo = b.pop("params")
    assert a == b and "params" not in a  # defaults: only the echo is added
    assert echo["first_stage"] == "flat" and echo["dense"]["exact"] and echo["dense"]["rows"] == N
    out = search(s, Q, mode="dense", embedder=emb, k=8, params={"first_stage": "ivfpq", "nprobe": 3, "rescore": 77})
    p = out["params"]
    assert (p["first_stage"], p["nprobe"], p["rescore"], p["ef_search"]) == ("ivfpq", 3, 77, None)
    assert p["ann_key"].startswith("nlist") and p["requested"] == {"first_stage": "ivfpq", "nprobe": 3, "rescore": 77}
    for bad in ({"first_stage": "lsh"}, {"ef_search": 0}, {"rescore": 40_000}, {"ann_key": "../x"}):
        with pytest.raises(ValueError):
            search(s, Q, mode="dense", embedder=emb, params=bad)
    for refused in ({"first_stage": "hnsw", "ann_key": "M8-efc10"}, {"vector_set": "test--syn@16"},
                    {"vector_set": "other"}, {"vector_set": "test--synonyms"}, {"ann_key": "M8-efc10"}):
        with pytest.raises(DenseRefused):
            search(s, Q, mode="dense", embedder=emb, params=refused)


def test_a_warm_cache_sees_changed_inputs(corpus):
    root, s, _, vecs, _, _ = corpus
    emb = VecEmbedder(_q(vecs, 3))
    adir = vindex.ann_dir(root, "test--syn")
    assert search(s, Q, mode="dense", embedder=emb, k=5, params={})["params"]["first_stage"] == "flat"  # warm
    rel = root / "release.json"
    rel.write_text(json.dumps({"defaults": {"first_stage": "binary"}}))
    try:
        out = search(s, Q, mode="dense", embedder=emb, k=5, params={})
        assert out["params"]["first_stage"] == "binary" and out["params"]["rescore"] == 1000
        vindex.write_json(adir / "meta.json", {"default": {"type": "ivfpq", "key": None}})
        assert search(s, Q, mode="dense", embedder=emb, k=5, params={})["params"]["first_stage"] == "binary"
    finally:
        rel.unlink()
    assert search(s, Q, mode="dense", embedder=emb, k=5, params={})["params"]["first_stage"] == "ivfpq"
    (adir / "meta.json").unlink()
    assert search(s, Q, mode="dense", embedder=emb, k=5, params={})["params"]["first_stage"] == "flat"


def test_a_derived_vector_set_is_searched_exactly(corpus):
    from ann_helpers import write_vectors
    root, s, recs, vecs, _, _ = corpus
    cut = vecs[:, :16] / np.linalg.norm(vecs[:, :16], axis=1, keepdims=True)  # a Matryoshka-style @16 set
    write_vectors(root / "vectors" / "test--syn@16", recs, cut, shard_rows=10_000)
    q = cut[77] + 0.01
    q /= np.linalg.norm(q)
    out = search(s, Q, mode="dense", embedder=VecEmbedder(q), k=5, params={"vector_set": "test--syn@16"})
    assert out["params"]["vector_set"] == "test--syn@16" and out["params"]["first_stage"] == "flat"
    assert [h["chunk_id"] for h in out["hits"]] == [recs[i]["chunk_id"] for i, _ in exact_top(cut, q, 5)]
    wide = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 77)), k=5, params={"vector_set": "test--syn@16"})
    assert wide["mode"] == "bm25" and "dimension mismatch" in wide["degraded"][0]  # a 32-wide query: no silent cut


def test_hybrid_over_shards_fuses_and_reports_the_model(small):
    root, s, _, vecs = small
    out = search(s, "text", mode="hybrid", embedder=VecEmbedder(_q(vecs, 1)), k=5)
    assert out["mode"] in ("hybrid", "dense") and out["model"] == MODEL and out["hits"]
    assert cid(1) in {h["chunk_id"] for h in search(s, Q, mode="dense", embedder=VecEmbedder(vecs[1]), k=3)["hits"]}
