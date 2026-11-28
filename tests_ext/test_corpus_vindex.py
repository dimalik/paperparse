"""PKG-20261127-174: exact shards, first stages with exact rescoring, the row map, determinism.

FAISS-free tests run without FAISS; the first-stage tests skip individually (``needs_faiss``)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ann_helpers import MODEL, exact_top, make_corpus, records, write_db, write_vectors

from paperparse_ext.corpus import vindex
from paperparse_ext.corpus.store import DenseRefused
from paperparse_ext.corpus.vecstore import PartMissing, VecStore

N, D = 200_000, 64
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def needs_faiss():
    pytest.importorskip("faiss")


def _queries(vecs, n=100, seed=3):
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(vecs), n, replace=False)
    q = vecs[rows] + 0.3 * rng.standard_normal((n, vecs.shape[1])).astype(np.float32) / 8
    return q / np.linalg.norm(q, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """200 000 × 64 clustered (seeded), every first stage built once."""
    pytest.importorskip("faiss")
    root = tmp_path_factory.mktemp("vindex") / "c"
    s, recs, vecs = make_corpus(root, N, D)
    di = vindex.open_index(root, MODEL, store=s)
    for t in vindex.TYPES:
        p = vindex._check_build(t, {}, di.shards.n, D)
        vindex.build_first_stage(t, di.shards, vindex.ann_dir(root, "test--syn") / t / vindex.build_key(t, p), p,
                                 seed=7)
    vindex.clear_cache()
    yield root, s, recs, vecs
    s.close()


@pytest.fixture()
def small(tmp_path):
    """3 000 × 16, exact only (no FAISS needed)."""
    s, recs, vecs = make_corpus(tmp_path / "c", 3000, 16, shard_rows=1000)
    yield tmp_path / "c", s, recs, vecs
    s.close()
    vindex.clear_cache()


def test_flat_is_exact_and_search_many_agrees(small):
    root, s, _, vecs = small
    di = vindex.open_index(root, MODEL, prefer="flat", store=s)
    assert di.kind == "flat" and not di.notes
    Q = _queries(vecs, 20)
    many = di.flat.search_many(Q, 10)
    for i, q in enumerate(Q):
        want = exact_top(vecs, q, 10)
        got, info = di.search(q, 10)
        assert [r for r, _ in got] == [r for r, _ in want] == [r for r, _ in many[i]]
        assert np.allclose([x for _, x in got], [x for _, x in want], atol=1e-5)
        assert info["exact"] and info["path"] == "exact"


def test_ties_are_ordered_by_row_on_every_path(tmp_path, monkeypatch):
    """60 identical vectors across shards (and a delta) tie at the cut: every path keeps the lowest rows."""
    recs = records(500)
    rng = np.random.default_rng(4)
    vecs = rng.standard_normal((500, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    tie = np.arange(100, 460, 6)  # 60 rows in shards 0..3 and the delta
    vecs[tie] = vecs[tie[0]]
    s = write_db(tmp_path / "corpus.sqlite", recs)
    vs = write_vectors(tmp_path / "vectors" / "test--syn", recs[:450], vecs[:450], shard_rows=100)
    vindex.append_delta(vs, recs[450:], vecs[450:].astype(np.float16), [], info_source=s.iter_chunk_info)
    monkeypatch.setattr(vindex, "SCAN_ROWS", 64)
    monkeypatch.setattr(vindex, "GATHER_ROWS", 7)
    di = vindex.open_index(tmp_path, MODEL, store=s)
    q = vecs[tie[0]]
    for limit in (10, 25, 59):
        want = tie[:limit].tolist()
        assert [r for r, _ in di.search(q, limit)[0]] == want
        assert [r for r, _ in di.flat.search_rows(q, np.arange(500)[::-1], limit)] == want
        assert [r for r, _ in di.flat.search_many(q[None, :], limit)[0]] == want
    s.close()


def test_search_rows_in_bounded_blocks_equals_one_block(small, monkeypatch):
    root, s, _, vecs = small
    di = vindex.open_index(root, MODEL, store=s)
    q = _queries(vecs, 1)[0]
    rows = np.arange(0, 3000, 3)
    one = di.flat.search_rows(q, rows, 30)
    monkeypatch.setattr(vindex, "GATHER_ROWS", 17)
    assert di.flat.search_rows(q, rows, 30) == one


def test_order_is_byte_stable_across_blas_threads_and_matches_a_float64_reference(tmp_path):
    """4 000 × 1024 (near-ties from 40 near-copies): BLAS 1 thread, 4 threads and unset (all cores), scan 1 / 8
    threads give the same bytes, and the order equals an independent float64 reference."""
    rng = np.random.default_rng(11)
    recs = records(4000)
    vecs = rng.standard_normal((4000, 1024)).astype(np.float32)
    vecs[100:140] = vecs[100] + 1e-3 * rng.standard_normal((40, 1024)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    (tmp_path / "c").mkdir()
    write_db(tmp_path / "c" / "corpus.sqlite", recs).close()
    write_vectors(tmp_path / "c" / "vectors" / "test--syn", recs, vecs, shard_rows=1500)
    Q = np.concatenate([vecs[[100, 7, 3999]], rng.standard_normal((5, 1024)).astype(np.float32)])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    np.save(tmp_path / "q.npy", Q)
    code = """
import json, sys, numpy as np
from ann_helpers import MODEL
from paperparse_ext.corpus import vindex
from paperparse_ext.corpus.db import open_db
vindex.SCAN_THREADS = int(sys.argv[1])
s = open_db("c/corpus.sqlite")
di = vindex.open_index("c", MODEL, store=s)
print(json.dumps([di.search(q, 60)[0] for q in np.load("q.npy")]))
"""
    runs = []
    for blas, scan in (("1", "1"), ("4", "8"), (None, "8")):
        env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                "MKL_NUM_THREADS")}
        env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{ROOT / 'tests_ext'}"
        if blas:
            env.update(OPENBLAS_NUM_THREADS=blas, OMP_NUM_THREADS=blas)
        r = subprocess.run([sys.executable, "-c", code, scan], capture_output=True, text=True, cwd=tmp_path, env=env,
                           timeout=300)
        assert r.returncode == 0, r.stderr
        runs.append(r.stdout.strip())
    assert len(set(runs)) == 1
    m = vecs.astype(np.float16).astype(np.float64)  # the stored rows, exactly
    for got, q in zip(json.loads(runs[0]), Q):
        sc = np.einsum("ij,j->i", m, q.astype(np.float64))  # an independent float64 computation
        want = np.lexsort((np.arange(len(sc)), -sc))[:60]
        assert [r for r, _ in got] == want.tolist()
        assert np.allclose([x for _, x in got], sc[want], rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", vindex.TYPES)
def test_each_first_stage_reaches_recall_and_returns_exact_cosines(big, kind):
    root, s, _, vecs = big
    flat = vindex.open_index(root, MODEL, prefer="flat", store=s)
    di = vindex.open_index(root, MODEL, prefer=kind, store=s)
    assert di.kind == kind and di.first.covered == N
    rec = []
    for q in _queries(vecs):
        got, info = di.search(q, 10)
        want, _ = flat.search(q, 10)
        rec.append(len({r for r, _ in got} & {r for r, _ in want}) / 10)
        exact = dict(flat.flat.search_rows(q, [r for r, _ in got], 10))
        assert all(abs(sc - exact[r]) <= 1e-9 for r, sc in got)  # rescored: the same float64 cosines
        assert info["first_stage"] == kind and not info["exact"] and info["rescore"] >= 10
        assert info["candidates"] and info["candidates"] <= info["rescore"]
    assert np.mean(rec) >= 0.97, (kind, np.mean(rec))


def test_rescore_knob_changes_the_result_in_the_expected_direction(big):
    root, s, _, vecs = big
    flat = vindex.open_index(root, MODEL, prefer="flat", store=s)
    di = vindex.open_index(root, MODEL, prefer="binary", store=s)
    Q = _queries(vecs, 60, seed=9)

    def recall(params):
        out = []
        for q in Q:
            got, info = di.search(q, 10, params=params)
            out.append(len({r for r, _ in got} & {r for r, _ in flat.search(q, 10)[0]}) / 10)
        return float(np.mean(out)), info

    low, i_low = recall({"rescore": 10})
    high, i_high = recall({"rescore": 4000})
    assert i_low["rescore"] == 10 and i_high["rescore"] == 4000
    assert low < high


def test_hnsw_ef_search_reaches_faiss_as_given(big):
    root, s, _, vecs = big
    di = vindex.open_index(root, MODEL, prefer="hnsw", store=s)
    seen = []
    real = di.first.index.search

    class Spy:
        def search(self, x, k, params=None):
            seen.append((k, params.efSearch))
            return real(x, k, params=params)

    di.first.index = Spy()
    try:
        q = _queries(vecs, 1)[0]
        _, info = di.search(q, 10, params={"ef_search": 16})
        assert seen[-1] == (200, 16) and info["ef_search"] == 16 and info["rescore"] == 200
        assert 0 < info["candidates"] <= 200  # what FAISS actually returned for efSearch 16 < k
        _, info = di.search(q, 100)
        assert seen[-1] == (400, vindex.DEFAULT_EF_SEARCH) and info["rescore"] == 400
    finally:
        di.first.index = real.__self__


ROWMAP_GOLDEN = "c7f13d781e5f90aa71c98c137f3d60dc6e3108d94192adb089f210ac91d40d43"  # bump with ANN_FORMAT


def _golden_parts(tmp_path):
    recs = records(60, rows_per_paper=7)
    vecs = np.arange(60 * 4, dtype=np.float32).reshape(60, 4) % 7 + 1
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    vs = write_vectors(tmp_path / "v", recs[:50], vecs[:50], shard_rows=20)
    info = [([r["chunk_id"] for r in recs], [r["paper_id"] for r in recs], [r["kind"] for r in recs],
             [r["text_sha256"] for r in recs])]
    vindex.load_rowmap(vs, base_source=lambda: iter(info))
    vindex.append_delta(vs, recs[50:], vecs[50:].astype(np.float16), [3, 7], base_source=lambda: iter(info))
    return vs, recs, info


def test_rowmap_bytes_are_golden_deterministic_and_rebuilt_from_the_parts(tmp_path):
    vs, recs, info = _golden_parts(tmp_path)
    b = (vs.dir / "rowmap.npz").read_bytes()
    assert hashlib.sha256(b).hexdigest() == ROWMAP_GOLDEN
    (vs.dir / "rowmap.npz").unlink()  # rebuilt from the parts: shards from the source, the delta from its rows file
    stale = [(c, p, k, "f" * 64) for c, p, k, _ in zip(*info[0])]  # a source whose text hashes changed since
    vindex.load_rowmap(vs, base_source=lambda: iter(info), info_source=lambda: iter([tuple(map(list, zip(*stale)))]))
    assert (vs.dir / "rowmap.npz").read_bytes() == b  # delta rows never take today's hashes
    rm = vindex.RowMap.load(vs.dir / "rowmap.npz")
    assert rm.n == 60 and rm.chunk_id(55) == recs[55]["chunk_id"] and rm.papers[0] == recs[0]["paper_id"]
    assert int(rm.sha8[55]) == int(recs[55]["text_sha256"][:16], 16)
    assert sorted(rm.paper_rows(recs[10]["paper_id"]).tolist()) == [i for i, r in enumerate(recs)
                                                                    if r["paper_id"] == recs[10]["paper_id"]]
    assert rm.kind_mask(["paper", "passage", "table", "equation", "figure"]) is None
    assert rm.kind_mask(["table"]).sum() == sum(r["kind"] == "table" for r in recs)
    one = vindex.build_rowmap(rm.ids[:50], info, rm.fingerprint[:2])
    rev = [tuple(list(reversed(x)) for x in info[0])]
    assert vindex.build_rowmap(rm.ids[:50], rev, rm.fingerprint[:2]).to_bytes() == one.to_bytes()


def test_unknown_records_never_match(tmp_path):
    recs = records(500)
    vecs = np.random.default_rng(1).standard_normal((500, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    s = write_db(tmp_path / "corpus.sqlite", recs[:400])  # 100 vector rows have no record
    write_vectors(tmp_path / "vectors" / "test--syn", recs, vecs)
    di = vindex.open_index(tmp_path, MODEL, store=s)
    got, _ = di.search(vecs[450], 500)
    assert got and max(r for r, _ in got) < 400
    s.close()


def test_parts_row_order_tombstones_in_meta_and_fail_closed(tmp_path):
    recs = records(30)
    vecs = np.eye(30, 32, dtype=np.float32)
    vs = write_vectors(tmp_path, recs[:20], vecs[:20], shard_rows=10)
    rows = vindex.rows_for_records
    vs.write_part("deltas", vs.next_part_name("deltas"), [r["chunk_id"] for r in recs[20:25]], vecs[20:25],
                  rows(recs[20:25]))
    vs.write_part("deltas", vs.next_part_name("deltas"), [r["chunk_id"] for r in recs[25:]], vecs[25:], rows(recs[25:]),
                  tombstones=[7, 3, 3])
    p = vs.parts()
    assert [(x["group"], x["name"], x["start"]) for x in p] == [("shards", "shard-0000", 0), ("shards", "shard-0001", 10),
                                                                 ("deltas", "delta-0001", 20), ("deltas", "delta-0002", 25)]
    assert vs.rows_total() == 30 and vs.meta()["n"] == 20  # PKG-173's n counts the shards only
    t = vs.meta()["tombstones"]
    assert t["n"] == 2 and t["file"].startswith("tombstones-") and VecStore(tmp_path).tombstones().tolist() == [3, 7]
    old = vs.tombstones_path
    vs.set_tombstones([3, 7, 9])
    assert not old.exists() and vs.tombstones().tolist() == [3, 7, 9]
    vs.tombstones_path.write_bytes(b"x")  # altered: fail closed
    with pytest.raises(PartMissing):
        vs.tombstones()
    vs.set_tombstones([])
    assert "tombstones" not in vs.meta() and vs.tombstones().size == 0
    vs.rows_path("delta-0001").unlink()  # a listed part missing a file: never renumbered around
    with pytest.raises(PartMissing):
        vs.parts()


def test_a_missing_part_makes_dense_unavailable_not_renumbered(small):
    root, s, _, vecs = small
    from paperparse_ext.corpus.search import search
    from ann_helpers import VecEmbedder
    VecStore(root / "vectors" / "test--syn").vec_path("shard-0001").unlink()
    vindex.clear_cache()
    out = search(s, "anything", mode="dense", embedder=VecEmbedder(vecs[5]), k=5)
    assert out["mode"] == "bm25" and "PartMissing" in out["degraded"][0]


def test_damaged_builds_are_refused_or_skipped(big, tmp_path):
    import shutil
    root, s, _, vecs = big
    copy = tmp_path / "c"
    shutil.copytree(root, copy)
    d = vindex.ann_dir(copy, "test--syn") / "hnsw" / "M32-efc200" / "index.faiss"
    d.write_bytes(d.read_bytes()[:-100])  # truncated (a crash between the index file and its meta.json)
    from paperparse_ext.corpus.db import open_db
    s2 = open_db(copy / "corpus.sqlite")
    vindex.clear_cache()
    with pytest.raises(DenseRefused, match="damaged"):
        vindex.open_index(copy, MODEL, prefer="hnsw", store=s2)
    vindex.write_json(vindex.ann_dir(copy, "test--syn") / "meta.json", {"default": {"type": "hnsw", "key": None}})
    di = vindex.open_index(copy, MODEL, store=s2)
    assert di.kind == "flat" and "damaged" in di.notes[0]
    s2.close()


def test_bad_build_parameters_are_refused():
    with pytest.raises(ValueError, match="divide"):
        vindex._check_build("ivfpq", {"m": 48}, 100_000, 64)
    with pytest.raises(ValueError, match="above"):
        vindex._check_build("ivfpq", {"nlist": 4096}, 1000, 64)
    assert vindex.resolve_nlist(200_000) == 2048 and vindex.resolve_nlist(2_000_000) == 16384
    assert vindex.resolve_nlist(1000) == 256 and vindex.default_pq_m(1024) == 128 and vindex.default_pq_m(64) == 32


def test_module_imports_without_faiss():
    code = ("import sys\n"
            "class B:\n"
            "    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'faiss' or n.startswith('faiss.'): raise ImportError('blocked')\n"
            "sys.meta_path.insert(0, B())\n"
            "from paperparse_ext.corpus import vindex\n"
            "from paperparse_ext.index import stage_ann, annrecall\n"
            "print(vindex.faiss_available(), 'faiss' in sys.modules)")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0 and r.stdout.split() == ["False", "False"], r.stderr


def test_json_helpers_are_canonical(tmp_path):
    vindex.write_json(tmp_path / "x.json", {"b": 1, "a": [1, 2]})
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": [1, 2], "b": 1}


def test_rows_facts_longer_than_their_fields_are_refused(tmp_path):
    recs = records(3)
    vecs = np.eye(3, 8, dtype=np.float32)
    vs = write_vectors(tmp_path, recs, vecs)
    bad = [dict(recs[0], kind="k" * 17)]
    with pytest.raises(ValueError, match="longer than 16"):
        vindex.rows_for_records(bad)
    rows = np.zeros(1, dtype=[("sha8", "<u8"), ("kind", "S16"), ("paper", "S80")])
    rows["paper"] = b"p" * 70
    with pytest.raises(ValueError, match="paper longer than 64"):
        vs.write_part("deltas", "delta-0001", [recs[0]["chunk_id"]], vecs[:1], rows)
    assert "deltas" not in vs.meta()


def test_refill_grows_the_depth_fast_when_most_rows_are_stale(small):
    root, s, recs, vecs = small
    q = vecs[50] / np.linalg.norm(vecs[50])
    order = [r for r, _ in vindex.open_index(root, MODEL, store=s).search(q, 400)[0]]
    with s.conn:  # 300 of the nearest 400 rows are stale
        s.conn.executemany("UPDATE chunk SET text_sha256 = 'deadbeef' || substr(text_sha256, 9) WHERE chunk_id = ?",
                           [(recs[r]["chunk_id"],) for r in order[:300]])
    info = {}
    got = s.dense_search(MODEL, q, kinds=None, limit=10, info=info)
    assert info["stale_dropped"] == 300 and info["fetched"] >= 310
    assert [c for c, _ in got] == [recs[r]["chunk_id"] for r in order[300:310]]
