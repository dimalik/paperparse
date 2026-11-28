"""PKG-20261127-186: derived artefacts of the sweeps (built once, reused), the tokenizer variant through the
bulk loader, first-stage grids through the ``ann`` stage, the chunk-variant store convention, and the content
signatures (PKG-181 review nits)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ann_helpers import clustered, records, write_vectors
from paperparse_ext.findbench import sweep_index as SI
from paperparse_ext.findbench.run import (check_variant_v3, content_signature, run_variants, space_db,
                                          vector_content_signature)

M = "qwen3-embedding-0.6b"


def _mtimes(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): p.stat().st_mtime_ns for p in sorted(d.rglob("*")) if p.is_file()}


def test_truncation_int8_and_binary_are_built_once_and_reused(tmp_path):
    recs = records(300, rows_per_paper=30)
    vecs = clustered(300, 1024, seed=5, clusters=12)
    write_vectors(tmp_path / "vectors" / M, recs, vecs, model_id=M)
    name = SI.derive_vectors(tmp_path, M, dims=256)
    from paperparse_ext.corpus.vecstore import VecStore
    _, got = VecStore(tmp_path / "vectors" / name).open_shard(VecStore(tmp_path / "vectors" / name).meta()["shards"][0]["name"])
    want = vecs.astype(np.float16).astype(np.float32)[:, :256]
    want /= np.linalg.norm(want, axis=1, keepdims=True)
    assert name == f"{M}@256" and np.allclose(got.astype(np.float32), want, atol=1e-3)
    assert np.allclose(np.linalg.norm(got.astype(np.float32), axis=1), 1.0, atol=1e-3)
    i8 = SI.derive_vectors(tmp_path, M, dims=256, int8=True)
    assert i8 == f"{M}@256.i8" and (tmp_path / "vectors" / i8 / "int8-scales.npy").is_file()
    b = SI.ensure_binary(tmp_path, name)
    assert b == {"built": True, "key": "sign"} and (tmp_path / "ann" / name / "binary" / "sign" / "meta.json").is_file()
    snap = _mtimes(tmp_path)
    assert SI.derive_vectors(tmp_path, M, dims=256) == name
    assert SI.derive_vectors(tmp_path, M, dims=256, int8=True) == i8
    assert SI.ensure_binary(tmp_path, name)["built"] is False
    assert _mtimes(tmp_path) == snap  # the second run builds nothing


def test_vector_signature_ignores_meta_edits_but_not_content(tmp_path):
    recs = records(40, rows_per_paper=10)
    write_vectors(tmp_path / "v", recs, clustered(40, 64, seed=1, clusters=4), model_id=M)
    s0 = vector_content_signature(tmp_path / "v")
    m = json.loads((tmp_path / "v" / "meta.json").read_text())
    m.update(price_per_token=0.5, query_templates={"x": "{q}"}, profile_note="edited")
    (tmp_path / "v" / "meta.json").write_text(json.dumps(m))
    assert vector_content_signature(tmp_path / "v") == s0
    m["shards"][0]["sha256"] = "0" * 64
    (tmp_path / "v" / "meta.json").write_text(json.dumps(m))
    assert vector_content_signature(tmp_path / "v") != s0


@pytest.fixture
def idx(tmp_path_factory, tmp_path):
    from bench_helpers import bench_index, copy
    return copy(bench_index(tmp_path_factory), tmp_path / "idx")


def test_tokenizer_variant_is_built_through_the_bulk_loader_and_searched(idx):
    tok = "porter unicode61 remove_diacritics 2"
    r = SI.lex_variant(idx, "porter", tok)
    assert r == {"built": True, "db": "corpus.porter.sqlite"} and (idx / "corpus.porter.sqlite").is_file()
    man = json.loads((idx / "state" / "lex.porter.json").read_text())
    assert man["status"] == "done"
    assert json.loads((idx / "index.json").read_text())["lex_variants"]["porter"] == {"tokenizer": tok}
    assert SI.lex_variant(idx, "porter", tok)["built"] is False  # current: nothing built
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.findbench.ladder import load_bench
    from paperparse_ext.findbench.run import open_space_stores
    store = open_db(idx / "corpus.sqlite")
    stores = open_space_stores(idx, {"porter"})
    try:
        assert "porter" in str(stores["porter"].conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'chunk_fts'").fetchone()[0])
        qs, _ = load_bench(idx)
        qs = [q for q in qs if q.get("target") in (None, "passage") and (q.get("gold") or {}).get("block_ids")][:6]
        v = check_variant_v3({"name": "porter", "mode": "bm25", "lists": ["chunk-bm25"], "db": "porter"})
        meta = run_variants(store, qs, [v], idx / "runs", stores=stores)
        assert meta["porter"]["status"] == "ok" and meta["porter"]["n_done"] == len(qs) > 0
        lines = [json.loads(x) for x in (idx / "runs" / "porter.jsonl").read_text().splitlines()]
        assert all(ln["space"] == "porter" for ln in lines)
        # the db-variant arm's signature reads the variant's own manifest (lex.<name>)
        sig = content_signature(stores["porter"], v, None)
        lexman = json.loads((idx / "state" / "lex.porter.json").read_text())
        from paperparse_ext.findbench.run import _sha
        assert sig["lex"] == _sha({k: (x or {}).get("sha256") for k, x in sorted(lexman["shards"].items())})
    finally:
        store.close()
        for s in stores.values():
            s.close()


def test_first_stage_grid_calls_the_ann_stage_with_the_grid(tmp_path):
    from paperparse_ext.index.layout import new_config, write_json_atomic
    write_json_atomic(tmp_path / "index.json", new_config(parsed_roots=[tmp_path]))
    calls = []

    def spy(root, name, *, options=None, variant=None, redo=False):
        calls.append((name, options, json.loads((Path(root) / "index.json").read_text()).get("ann_grid")))
        d = Path(root) / "ann" / M
        d.mkdir(parents=True, exist_ok=True)
        (d / "recall.sn.json").write_text(json.dumps({"rows": [{"type": "hnsw", "key": "M16-efc100"}]}))
        return 0, {}
    grid = {"hnsw": {"M": [16, 32], "efConstruction": [100], "efSearch": [64, 128]}}
    out = SI.ann_grid(tmp_path, M, grid, types=["hnsw"], run_stage=spy)
    # PKG-188 review E12: the grid is the sweep instance's option (ann.<set>+sn); index.json ann_grid is not touched
    assert calls == [("ann", {"model": M, "types": "hnsw", "text_form": None, "variant": None,
                              "sweep_grid": grid}, None)]
    assert out["rows"] == [{"type": "hnsw", "key": "M16-efc100"}] and out["vector_set"] == M


def test_chunk_variant_store_convention_and_build_once(idx):
    assert space_db(idx, None).name == "corpus.sqlite" and space_db(idx, "porter").name == "corpus.porter.sqlite"
    assert space_db(idx, "chunk:c200-o0").name == "corpus.chunks.c200-o0.sqlite"
    with pytest.raises(SI.BuildRefused, match="run chunk --variant"):
        SI.ensure_chunk_db(idx, "c200-o0")
    calls = []

    def spy(root, name, *, options=None, variant=None, redo=False):  # what run chunk --variant writes
        import shutil
        calls.append((name, variant))
        shutil.copytree(Path(root) / "chunks", Path(root) / f"chunks.{variant}")
        man = json.loads((Path(root) / "state" / "chunk.json").read_text())
        (Path(root) / "state" / f"chunk.{variant}.json").write_text(json.dumps(man))
        return 0, {}
    SI.chunk_variant(idx, "c200-o0", 200, 0.0, run_stage=spy)
    assert calls == [("chunk", "c200-o0")]
    assert json.loads((idx / "index.json").read_text())["chunk_variants"]["c200-o0"] == {"max_tokens": 200,
                                                                                          "overlap": 0.0}
    r = SI.ensure_chunk_db(idx, "c200-o0")
    assert r == {"built": True, "db": "corpus.chunks.c200-o0.sqlite"}
    from paperparse_ext.corpus.db import open_db
    a, b = open_db(idx / "corpus.sqlite"), open_db(idx / r["db"])
    try:
        n = "SELECT count(*) FROM chunk"
        assert a.conn.execute(n).fetchone() == b.conn.execute(n).fetchone()
    finally:
        a.close()
        b.close()
    snap = (idx / r["db"]).stat().st_mtime_ns
    assert SI.ensure_chunk_db(idx, "c200-o0")["built"] is False and (idx / r["db"]).stat().st_mtime_ns == snap
    # the judge reads a chunk-variant pool from that file
    from paperparse_ext.findbench.run import open_space_stores
    st = open_space_stores(idx, {"chunk:c200-o0"})
    assert set(st) == {"chunk:c200-o0"}
    for s in st.values():
        s.close()
