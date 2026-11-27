"""PKG-20261127-174: ``Store.dense_search`` and the dense list of ``search()`` over vector shards."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ann_helpers import MODEL, VecEmbedder, exact_top, make_corpus
from lex_helpers import StubEmbedder, fixture_docs

from paperparse_ext.corpus import vindex
from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search
from paperparse_ext.corpus.store import DenseRefused

N, D = 30_000, 32
ROOT = Path(__file__).resolve().parents[1]
Q = "anything at all"


def _q(vecs, row, seed=0):
    rng = np.random.default_rng(seed + row)
    q = vecs[row] + 0.05 * rng.standard_normal(vecs.shape[1]).astype(np.float32)
    return q / np.linalg.norm(q)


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
    yield root, s, recs, vecs, lone
    s.close()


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


def test_50k_rows_without_ann_are_searched_exactly_without_faiss(tmp_path):
    make_corpus(tmp_path / "c", 50_000, 16, shard_rows=20_000)[0].close()
    code = """
import json, sys, numpy as np
from ann_helpers import VecEmbedder, exact_top
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search
s = open_db("c/corpus.sqlite")
vecs = np.concatenate([np.load(f"c/vectors/test--syn/shard-000{i}.f16.npy").astype(np.float32) for i in range(3)])
q = vecs[123] / np.linalg.norm(vecs[123])
out = search(s, "anything", mode="dense", embedder=VecEmbedder(q), k=10, params={})
want = [r for r, _ in exact_top(vecs, q, 10)]
print(json.dumps({"faiss": "faiss" in sys.modules, "degraded": out.get("degraded"), "mode": out["mode"],
                  "rows": [int(h["chunk_id"] != "") for h in out["hits"]], "first": out["params"]["first_stage"],
                  "ids": [h["chunk_id"] for h in out["hits"]], "want": want}))
"""
    r = _script(code, tmp_path)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    from ann_helpers import cid
    assert got["faiss"] is False and got["degraded"] is None and got["mode"] == "dense" and got["first"] == "flat"
    assert got["ids"] == [cid(i) for i in got["want"]]


def test_no_faiss_above_two_million_rows_is_lexical_with_a_note(corpus, tmp_path):
    import shutil
    root = tmp_path / "c"
    src = corpus[0]
    shutil.copytree(src, root)
    vm = root / "vectors" / "test--syn" / "meta.json"
    m = json.loads(vm.read_text())
    m["shards"][0]["n"] += 3_000_000  # the row count faked in meta.json
    vm.write_text(json.dumps(m))
    top = vindex.ann_dir(root, "test--syn") / "meta.json"
    vindex.write_json(top, {"default": {"type": "hnsw", "key": None}})
    for mp in vindex.ann_dir(root, "test--syn").glob("*/*/meta.json"):  # builds consistent with the fake
        bm = json.loads(mp.read_text())
        bm["coverage"][0][2] += 3_000_000
        bm["n"] += 3_000_000
        mp.write_text(json.dumps(bm))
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


def test_faiss_missing_on_a_small_set_falls_back_to_exact_with_a_note(corpus, monkeypatch):
    root, s, _, vecs, _ = corpus
    vindex.write_json(vindex.ann_dir(root, "test--syn") / "meta.json", {"default": {"type": "hnsw", "key": None}})
    monkeypatch.setattr(vindex, "faiss_available", lambda: False)
    vindex.clear_cache()
    try:
        out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 5)), k=5, params={})
        assert out["mode"] == "dense" and out["params"]["first_stage"] == "flat"
        assert out["degraded"] == ["first stage hnsw unavailable (faiss is not importable); exact shards used"]
        with pytest.raises(DenseRefused):  # asked for explicitly: refused
            search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 5)), params={"first_stage": "hnsw"})
    finally:
        (vindex.ann_dir(root, "test--syn") / "meta.json").unlink()
        vindex.clear_cache()


@pytest.mark.parametrize("kind", ["flat", *vindex.TYPES])
def test_kinds_and_paper_restrictions_for_every_type(corpus, kind):
    root, s, recs, vecs, _ = corpus
    by = {r["chunk_id"]: r for r in recs}
    for row in (10, 777, 20_001):
        emb = VecEmbedder(_q(vecs, row))
        out = search(s, Q, mode="dense", embedder=emb, k=10, kinds=["table"], params={"first_stage": kind})
        assert out["hits"] and all(by[h["chunk_id"]]["kind"] == "table" for h in out["hits"])
        assert out["params"]["first_stage"] == kind
        pid = recs[row]["paper_id"]
        out = search(s, Q, mode="dense", embedder=emb, k=25, paper_id=pid, params={"first_stage": kind})
        rows = [i for i, r in enumerate(recs) if r["paper_id"] == pid]
        want = [recs[i]["chunk_id"] for i, _ in exact_top(vecs, emb.q, 25, rows)]
        assert [h["chunk_id"] for h in out["hits"]] == want and out["params"]["dense"]["path"] == "exact_paper"
        out = search(s, Q, mode="dense", embedder=emb, k=10, paper_id=pid, kinds=["passage"],
                     params={"first_stage": kind})
        assert {by[h["chunk_id"]]["kind"] for h in out["hits"]} == {"passage"}
        assert {by[h["chunk_id"]]["paper_id"] for h in out["hits"]} == {pid}


@pytest.mark.parametrize("kind", ["flat", *vindex.TYPES])
def test_year_and_category_filters(corpus, kind):
    root, s, recs, vecs, lone = corpus
    attrs = s.paper_attrs(sorted({r["paper_id"] for r in recs}))
    emb = VecEmbedder(_q(vecs, 4321))
    out = search(s, Q, mode="dense", embedder=emb, k=20, filters={"categories": ["cs.IR"]},
                 params={"first_stage": kind})
    assert out["hits"] and all("cs.IR" in attrs[h["paper_id"]]["categories"] for h in out["hits"])
    assert out["params"]["dense"]["filtered"] is True and "degraded" not in out
    out = search(s, Q, mode="dense", embedder=emb, k=20, filters={"year_from": 2016, "year_to": 2017},
                 params={"first_stage": kind})
    assert out["hits"] and all(2016 <= attrs[h["paper_id"]]["year"] <= 2017 for h in out["hits"])
    # a filter that leaves 50 rows: the result equals exact search over those rows
    out = search(s, Q, mode="dense", embedder=emb, k=25, filters={"year_from": 1999, "year_to": 1999},
                 params={"first_stage": kind})
    rows = [i for i, r in enumerate(recs) if r["paper_id"] == lone]
    assert len(rows) == 50
    want = exact_top(vecs, emb.q, 25, rows)
    assert [h["chunk_id"] for h in out["hits"]] == [recs[i]["chunk_id"] for i, _ in want]
    assert np.allclose([h["score"] for h in out["hits"]], [x for _, x in want], atol=1e-4)
    out = search(s, Q, mode="dense", embedder=emb, k=5, filters={"categories": ["nope.XX"]},
                 params={"first_stage": kind})
    assert out["hits"] == [] and "dense unavailable: no dense hit matches the filters" in out["degraded"]


def test_first_stage_reads_at_most_rescore_rows(corpus, monkeypatch):
    root, s, _, vecs, _ = corpus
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
        assert out["hits"] and 0 < read[0] <= out["params"]["rescore"], (kind, read[0])
    vindex.clear_cache()
    read[0] = 0
    out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 99)), params={"first_stage": "flat"})
    assert read[0] == N and out["params"]["rescore"] is None  # exact: every row, no first stage
    vindex.clear_cache()


def test_params_are_echoed_effective_and_refused_when_impossible(corpus):
    root, s, _, vecs, _ = corpus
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
                    {"vector_set": "other"}, {"vector_set": "test--synonyms"}):
        with pytest.raises(DenseRefused):
            search(s, Q, mode="dense", embedder=emb, params=refused)


def test_hybrid_over_shards_fuses_and_reports_the_model(corpus):
    root, s, _, vecs, _ = corpus
    out = search(s, "text", mode="hybrid", embedder=VecEmbedder(_q(vecs, 1)), k=5)
    assert out["mode"] in ("hybrid", "dense") and out["model"] == MODEL and out["hits"]


def test_release_default_first_stage_is_preferred(corpus):
    root, s, _, vecs, _ = corpus
    rel = root / "release.json"
    rel.write_text(json.dumps({"defaults": {"first_stage": "binary"}}))
    try:
        out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 3)), k=5, params={})
        assert out["params"]["first_stage"] == "binary" and out["params"]["rescore"] == 1000
    finally:
        rel.unlink()
    vindex.clear_cache()
    out = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 3)), k=5, params={})
    assert out["params"]["first_stage"] == "flat"


def test_a_derived_vector_set_is_searched_exactly(corpus):
    from ann_helpers import write_vectors
    root, s, recs, vecs, _ = corpus
    cut = vecs[:, :16] / np.linalg.norm(vecs[:, :16], axis=1, keepdims=True)  # a Matryoshka-style @16 set
    write_vectors(root / "vectors" / "test--syn@16", recs, cut, shard_rows=10_000)
    q = cut[77] + 0.01
    q /= np.linalg.norm(q)
    out = search(s, Q, mode="dense", embedder=VecEmbedder(q), k=5, params={"vector_set": "test--syn@16"})
    assert out["params"]["vector_set"] == "test--syn@16" and out["params"]["first_stage"] == "flat"
    assert [h["chunk_id"] for h in out["hits"]] == [recs[i]["chunk_id"] for i, _ in exact_top(cut, q, 5)]
    wide = search(s, Q, mode="dense", embedder=VecEmbedder(_q(vecs, 77)), k=5, params={"vector_set": "test--syn@16"})
    assert wide["mode"] == "bm25" and "dimension mismatch" in wide["degraded"][0]  # a 32-wide query: no silent cut
