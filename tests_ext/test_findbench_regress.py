"""PKG-20261127-181: the regression pack (design §9.5) passes against its own fresh baseline, fails with the
right message on a degraded slice, a low first-stage recall and a doubled p95, needs no embedder and
refuses a baseline of another build."""

from __future__ import annotations

import json

import pytest

from ann_helpers import clustered, records, write_db, write_vectors
from paperparse_ext.findbench import regress as R
from paperparse_ext.findbench.ladder import QVECS_DIR
from paperparse_ext.findbench.run import QvecCache, check_variant_v3

M = "qwen3-embedding-0.6b"


@pytest.fixture
def index(tmp_path, monkeypatch):
    import paperparse_ext.corpus.embed as embed

    def no_embedder(*a, **k):  # the pack never needs an embedder
        raise AssertionError("regress asked for an embedder")
    monkeypatch.setattr(embed, "query_embedder", no_embedder)
    root = tmp_path / "idx"
    root.mkdir()
    (root / "index.json").write_text(json.dumps({"build_id": "sample-s2"}))
    recs = records(300, rows_per_paper=10)
    for i, r in enumerate(recs):
        r["text_embed"] = f"widget topic{i % 41} alpha{i} beta{i % 7}"
    store = write_db(root / "corpus.sqlite", recs)
    vecs = clustered(300, 16, seed=4, clusters=12)
    write_vectors(root / "vectors" / M, recs, vecs, model_id=M)
    qs = []
    for i in range(0, 300, 5):
        sets = ["qs-g"] if i % 2 else ["qs-g", "core", "G-c"]
        qs.append({"qid": f"q{i:03d}", "set": "qs-g", "_sets": sets, "type": "T2" if i % 3 else "T1",
                   "target": "passage", "query": f"topic{i % 41} beta{i % 7}",
                   "gold": {"chunk_ids": [recs[i]["chunk_id"]], "paper_ids": [recs[i]["paper_id"]], "sections": []},
                   "source": {"paper_ids": [recs[i]["paper_id"]]}})
    cache = QvecCache(root / QVECS_DIR)
    cache.add(M, {cache.key(cache.text_sent(M, q["query"])): vecs[int(q["qid"][1:])] for q in qs})
    variants = [check_variant_v3({"name": "bm25", "mode": "bm25", "lists": ["chunk-bm25"]}),
                check_variant_v3({"name": "dense", "mode": "dense", "lists": ["chunk-dense"], "embedder": M,
                                  "first_stage": "exact"}),
                check_variant_v3({"name": "R-0x", "mode": "bm25", "lists": ["chunk-bm25"],
                                  "rerank": {"model": "qwen3-reranker-4b", "pool": 50}})]
    info = R.freeze_pack(root, qs, variants, n_wider=10)
    assert info["variants"] == ["bm25", "dense"]  # rerank variants never enter the pack
    assert info["core"] == 30 and info["wider"] == 10 and info["qvecs"] == {M: 40}
    return root, store


def _clock(step):
    now = [0.0]

    def clock():
        now[0] += step
        return now[0]
    return clock


def test_fresh_baseline_passes_and_another_build_is_refused(index):
    root, store = index
    assert R.regress(root, store)[0] == 2  # no baseline yet: explicit --update first
    code, rep = R.regress(root, store, update=True, clock=_clock(0.001))
    assert code == 0 and (root / R.PACK / "baseline.json").is_file()
    base = json.loads((root / R.PACK / "baseline.json").read_text())
    assert base["build_id"] == "sample-s2" and base["variants"]["dense"]["pooled_ndcg10"] > 0.9
    assert base["variants"]["dense"]["first_stage_recall100"] is None  # exact: no first stage
    code, rep = R.regress(root, store, clock=_clock(0.001))
    assert code == 0 and rep["failures"] == []
    cfg = json.loads((root / "index.json").read_text())
    cfg["build_id"] = "full-r1"
    (root / "index.json").write_text(json.dumps(cfg))
    code, rep = R.regress(root, store)
    assert code == 2 and "never compared across builds" in rep["error"]


def test_a_slice_degraded_by_five_points_fails(index):
    root, store = index
    R.regress(root, store, update=True, clock=_clock(0.001))
    b = json.loads((root / R.PACK / "baseline.json").read_text())
    sl = b["variants"]["bm25"]["slices"]["G-c/T1"]
    sl["ndcg10"] = min(1.0, sl["ndcg10"]) + 0.05  # now is 5 points below the baseline in this slice only
    (root / R.PACK / "baseline.json").write_text(json.dumps(b))
    code, rep = R.regress(root, store, clock=_clock(0.001))
    assert code == 1 and len(rep["failures"]) == 1
    assert rep["failures"][0].startswith("bm25: slice G-c/T1 nDCG@10 dropped 5.0 points")


def test_first_stage_recall_below_floor_fails(index, monkeypatch):
    root, store = index
    R.regress(root, store, update=True, clock=_clock(0.001))
    monkeypatch.setattr(R, "first_stage_recall", lambda store, v, cache, qs, k=100: 0.9 if v["name"] == "dense" else None)
    code, rep = R.regress(root, store, clock=_clock(0.001))
    assert code == 1 and rep["failures"] == ["dense: first-stage recall@100 0.900 < 0.95"]


def test_doubled_p95_fails(index):
    root, store = index
    R.regress(root, store, update=True, clock=_clock(0.001))
    code, rep = R.regress(root, store, clock=_clock(0.002))
    assert code == 1 and {f.split(":")[0] for f in rep["failures"]} == {"bm25", "dense"}
    assert all("p95 latency" in f and "× 1.5" in f for f in rep["failures"])
