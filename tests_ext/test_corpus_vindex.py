"""PKG-20261127-174: exact shards, first stages with exact rescoring, the row map."""

from __future__ import annotations

import numpy as np
import pytest

from ann_helpers import MODEL, exact_top, make_corpus, records, write_vectors

from paperparse_ext.corpus import vindex
from paperparse_ext.corpus.vecstore import VecStore

pytest.importorskip("faiss")

N, D = 200_000, 64


def _queries(vecs, n=200, seed=3):
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(vecs), n, replace=False)
    q = vecs[rows] + 0.3 * rng.standard_normal((n, vecs.shape[1])).astype(np.float32) / 8
    return q / np.linalg.norm(q, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """200 000 × 64 clustered (seeded), every first stage built once."""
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


def test_flat_is_exact_and_search_many_agrees(big):
    root, s, _, vecs = big
    di = vindex.open_index(root, MODEL, prefer="flat", store=s)
    assert di.kind == "flat" and not di.notes
    Q = _queries(vecs, 20)
    rows, scores = di.flat.search_many(Q, 10)
    for i, q in enumerate(Q):
        want = exact_top(vecs, q, 10)
        got, info = di.search(q, 10)
        assert [r for r, _ in got] == [r for r, _ in want] == rows[i].tolist()
        assert np.allclose([x for _, x in got], [x for _, x in want], atol=1e-5)
        assert info["exact"] and info["path"] == "exact"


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
        assert all(abs(sc - exact[r]) <= 1e-4 for r, sc in got)  # rescored: exact cosines
        assert info["first_stage"] == kind and not info["exact"] and info["rescore"] >= 10
    assert np.mean(rec) >= 0.97, (kind, np.mean(rec))


def test_rescore_knob_changes_the_result_in_the_expected_direction(big):
    root, s, _, vecs = big
    flat = vindex.open_index(root, MODEL, prefer="flat", store=s)
    di = vindex.open_index(root, MODEL, prefer="binary", store=s)
    Q = _queries(vecs, 100, seed=9)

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


def test_hnsw_ef_search_is_used_as_given_and_echoed(big):
    root, s, _, vecs = big
    di = vindex.open_index(root, MODEL, prefer="hnsw", store=s)
    q = _queries(vecs, 1)[0]
    _, info = di.search(q, 10, params={"ef_search": 16})
    assert info["ef_search"] == 16 and info["rescore"] == 200  # FAISS does not raise efSearch to k
    _, info = di.search(q, 100)
    assert info["rescore"] == 400 and info["ef_search"] == vindex.DEFAULT_EF_SEARCH


def test_rowmap_bytes_are_deterministic_and_source_independent(tmp_path):
    recs = records(3000, rows_per_paper=7)
    vecs = np.random.default_rng(0).standard_normal((3000, 8)).astype(np.float32)
    vs = write_vectors(tmp_path / "v", recs, vecs, shard_rows=1000)
    ids = vindex._part_ids(vs, vs.parts())
    fp = vindex.fingerprint(vs.parts())
    one = [([r["chunk_id"] for r in recs], [r["paper_id"] for r in recs], [r["kind"] for r in recs],
            [r["text_sha256"] for r in recs])]
    rev = list(reversed(recs))
    two = [([r["chunk_id"] for r in rev[i:i + 500]], [r["paper_id"] for r in rev[i:i + 500]],
            [r["kind"] for r in rev[i:i + 500]], [r["text_sha256"] for r in rev[i:i + 500]])
           for i in range(0, 3000, 500)]
    a = vindex.build_rowmap(ids, one, fp).to_bytes()
    b = vindex.build_rowmap(ids, two, fp).to_bytes()
    assert a == b
    rm = vindex.RowMap.load(_write(tmp_path / "rm.npz", a))
    assert rm.n == 3000 and rm.papers[0] == recs[0]["paper_id"] and rm.chunk_id(5) == recs[5]["chunk_id"]
    assert sorted(rm.paper_rows(recs[10]["paper_id"]).tolist()) == [i for i, r in enumerate(recs)
                                                                    if r["paper_id"] == recs[10]["paper_id"]]
    assert rm.kind_mask(["paper", "passage", "table", "equation", "figure"]) is None
    assert rm.kind_mask(["table"]).sum() == sum(r["kind"] == "table" for r in recs)


def _write(p, b):
    p.write_bytes(b)
    return p


def test_unknown_records_never_match(tmp_path):
    recs = records(500)
    vecs = np.random.default_rng(1).standard_normal((500, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    from ann_helpers import write_db
    s = write_db(tmp_path / "corpus.sqlite", recs[:400])  # 100 vector rows have no record
    write_vectors(tmp_path / "vectors" / "test--syn", recs, vecs)
    di = vindex.open_index(tmp_path, MODEL, store=s)
    got, _ = di.search(vecs[450], 500)
    assert got and max(r for r, _ in got) < 400


def test_parts_row_order_and_tombstones(tmp_path):
    recs = records(30)
    vecs = np.eye(30, 32, dtype=np.float32)
    vs = write_vectors(tmp_path, recs[:20], vecs[:20], shard_rows=10)
    vs.write_part("deltas", vs.next_part_name("deltas"), [r["chunk_id"] for r in recs[20:25]], vecs[20:25])
    vs.write_part("deltas", vs.next_part_name("deltas"), [r["chunk_id"] for r in recs[25:]], vecs[25:])
    p = vs.parts()
    assert [(x["group"], x["name"], x["start"]) for x in p] == [("shards", "shard-0000", 0), ("shards", "shard-0001", 10),
                                                                 ("deltas", "delta-0001", 20), ("deltas", "delta-0002", 25)]
    assert vs.rows_total() == 30 and vs.meta()["n"] == 20  # PKG-173's n counts the shards only
    assert vs.set_tombstones([7, 3, 3]).tolist() == [3, 7] and VecStore(tmp_path).tombstones().tolist() == [3, 7]
    vs.set_tombstones([])
    assert not vs.tombstones_path.exists()


def test_bad_build_parameters_are_refused():
    with pytest.raises(ValueError, match="divide"):
        vindex._check_build("ivfpq", {"m": 48}, 100_000, 64)
    with pytest.raises(ValueError, match="above"):
        vindex._check_build("ivfpq", {"nlist": 4096}, 1000, 64)
    assert vindex.resolve_nlist(200_000) == 2048 and vindex.resolve_nlist(2_000_000) == 16384
    assert vindex.resolve_nlist(1000) == 256 and vindex.default_pq_m(1024) == 128 and vindex.default_pq_m(64) == 32
