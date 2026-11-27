"""PKG-173: ``VecStore`` — round trip, atomic shards, dead temporary files, golden bytes."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from paperparse_ext.corpus.vecstore import VecStore


def _vecs(n, dim=8, seed=0):
    v = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_round_trip_and_meta(tmp_path):
    vs = VecStore(tmp_path / "v", create=True)
    ids = [f"{i:024x}" for i in range(5)]
    v = _vecs(5)
    e = vs.write_shard("shard-0001", ids, v, selected=6, empty=1)
    vs.write_shard("shard-0000", ids[:2], v[:2])
    vs.set_meta(model_id="qwen3-embedding-0.6b", text_form="hdr", vllm_version="0.34.0")
    m = vs.meta()
    assert set(m) >= {"model_id", "dim", "dtype", "n", "shards", "text_form", "vllm_version"}
    assert m["dim"] == 8 and m["dtype"] == "float16" and m["n"] == 7
    assert [s["name"] for s in m["shards"]] == ["shard-0000", "shard-0001"]
    assert e["selected"] == 6 and e["sha256"] == hashlib.sha256(vs.vec_path("shard-0001").read_bytes()).hexdigest()
    got_ids, got = vs.open_shard("shard-0001")
    assert got_ids.dtype == np.dtype("S24") and [i.decode() for i in got_ids] == ids
    assert isinstance(got, np.memmap) and got.dtype == np.float16 and np.allclose(got, v, atol=1e-3)
    # a rewrite of a shard replaces its entry
    vs.write_shard("shard-0000", ids[:3], v[:3])
    assert vs.meta()["n"] == 8 and len(vs.shards()) == 2
    with pytest.raises(ValueError):
        vs.write_shard("shard-0002", ["x" * 25], v[:1])
    with pytest.raises(ValueError):
        vs.write_shard("shard-0002", ids[:2], v[:3])
    with pytest.raises(ValueError):
        vs.write_shard("shard-0002", ids[:1], _vecs(1, dim=4))
    vs.remove_shard("shard-0000")
    assert [s["name"] for s in vs.shards()] == ["shard-0001"] and not vs.vec_path("shard-0000").exists()


def test_empty_shard(tmp_path):
    vs = VecStore(tmp_path / "v", create=True)
    vs.write_shard("shard-0000", ["a" * 24], _vecs(1))
    e = vs.write_shard("shard-0001", [], np.zeros((0, 8), dtype=np.float16))
    ids, v = vs.open_shard("shard-0001")
    assert e["n"] == 0 and ids.shape == (0,) and v.shape == (0, 8)


def test_unlisted_or_half_written_shards_do_not_count(tmp_path):
    vs = VecStore(tmp_path / "v", create=True)
    vs.write_shard("shard-0000", ["a" * 24], _vecs(1))
    (vs.dir / "shard-0001.f16.npy").write_bytes(b"partial")  # renamed, but meta never listed it
    assert [s["name"] for s in vs.shards()] == ["shard-0000"]
    vs.vec_path("shard-0000").unlink()  # a listed shard with a file removed by hand
    assert vs.shards() == [] and vs.shard("shard-0000") is None


def test_partial_temporary_file_of_a_killed_run_is_removed(tmp_path):
    d = tmp_path / "v"
    d.mkdir()
    p = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(p.stdout)
    tmp_dead = d / f".shard-0000.f16.npy.tmp-{dead}"
    tmp_dead.write_bytes(b"\x93NUMPY half")
    tmp_live = d / f".shard-0001.f16.npy.tmp-{os.getpid()}"
    tmp_live.write_bytes(b"in progress")
    vs = VecStore(d)
    assert vs.removed_tmp == 1 and not tmp_dead.exists() and tmp_live.exists()
    assert vs.shards() == []


def test_golden_bytes(tmp_path):
    """Equal input gives equal bytes (no wall clock, fixed npy header); pinned hashes."""
    vs = VecStore(tmp_path / "v", create=True)
    v = (np.arange(12, dtype=np.float32).reshape(3, 4) + 1) / 10
    e = vs.write_shard("shard-0000", ["a" * 24, "b" * 24, "c" * 24], v)
    vs.set_meta(model_id="m", text_form="hdr", vllm_version="0.34.0")
    assert e["sha256"] == hashlib.sha256(vs.vec_path("shard-0000").read_bytes()).hexdigest()
    assert e["sha256"] == GOLDEN_VEC and e["ids_sha256"] == GOLDEN_IDS
    meta = json.loads(vs.meta_path.read_text())
    assert hashlib.sha256(vs.meta_path.read_bytes()).hexdigest() == GOLDEN_META, meta
    vs2 = VecStore(tmp_path / "w", create=True)
    vs2.write_shard("shard-0000", ["a" * 24, "b" * 24, "c" * 24], v)
    vs2.set_meta(model_id="m", text_form="hdr", vllm_version="0.34.0")
    assert vs2.meta_path.read_bytes() == vs.meta_path.read_bytes()


GOLDEN_VEC = "0683a234e9e315cfecd27184a24b545f804e7d50d908cacdfcf211d91e9a0ac2"
GOLDEN_IDS = "8aa91e05a19a086e9a241c333e131d31815c6254e6938176e93378103478c885"
GOLDEN_META = "54f0823e7b2f79d334f5d3b60929dbbb52ecf1c3690a7d70128b0b60edcf5e62"
