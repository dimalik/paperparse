"""PKG-20261127-174: the ``ann`` stage (builds, recall check, default choice) and ``compact``."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from ann_helpers import ann_index
from index_helpers import run

from paperparse_ext.corpus import vindex
from paperparse_ext.index import annrecall, stage_ann
from paperparse_ext.index.layout import Layout, read_config, write_json_atomic
from paperparse_ext.index.stages import registry, stage_code_sha256

MODEL = "qwen3-embedding-0.6b"
INST = f"ann.{MODEL}"


@pytest.fixture()
def idx(tmp_path, monkeypatch):
    pytest.importorskip("faiss")  # FAISS-free stage behaviour: test_status_and_gate_without_faiss
    monkeypatch.setattr(annrecall, "RECORD_QUERIES", 200)
    index, recs, vecs = ann_index(tmp_path, 20_000, 64)
    yield index
    vindex.clear_cache()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One index with the three types built (the default-choice tests only re-measure)."""
    pytest.importorskip("faiss")
    old = annrecall.RECORD_QUERIES
    annrecall.RECORD_QUERIES = 100
    index, _, _ = ann_index(tmp_path_factory.mktemp("annb"), 20_000, 64)
    rc, out, err = _run_ann(index, "--types", "hnsw,binary,ivfpq")
    assert rc == 0, err
    yield index
    annrecall.RECORD_QUERIES = old
    vindex.clear_cache()


def _run_ann(index, *extra):
    return run("run", "ann", "--index", index, "--model", MODEL, "--force", *extra)


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_three_types_sweep_rerun_redo_and_binary_bytes(idx, monkeypatch):
    rc, out, err = _run_ann(idx, "--types", "hnsw,binary,ivfpq")
    assert rc == 0 and out["gate"] == "pass", err
    adir = idx / "ann" / MODEL
    dirs = sorted(p.parent.relative_to(adir).as_posix() for p in adir.glob("*/*/meta.json"))
    assert dirs == ["binary/sign", "hnsw/M32-efc200", "ivfpq/nlist512-m32"]
    sweep = out["numbers"]["sweep"]
    assert [(r["type"], r["ef_search"] or r["nprobe"] or r["rescore"]) for r in sweep] == (
        [("hnsw", e) for e in (64, 128, 256, 512)] + [("binary", 1000)] + [("ivfpq", n) for n in (16, 32, 64, 128, 256)])
    assert all(r["recall_rule"] == "symmetric, distinct texts, tie-aware" and r["queries"] == 200 for r in sweep)
    assert all(r["open_ms"] >= 0 and "open_rss_mb" in r and r["rank_ms"] >= r["p95_ms"] for r in sweep)
    hn = [r for r in sweep if r["type"] == "hnsw"]
    assert all(0 < r["candidates_mean"] <= r["rescore_effective"] for r in hn)  # what FAISS returned per efSearch
    assert out["numbers"]["rule"] == "p95 + open_ms (one query per process)" and out["numbers"]["queries"]["truth_short"] == 0
    assert out["numbers"]["default"] == {"type": "flat", "key": None}  # 20 000 rows ≤ 2 000 000: exact shards
    assert out["numbers"]["best_first_stage"]["type"] in vindex.TYPES
    md = (idx / "reports" / f"{INST}.md").read_text()
    assert "default: flat (exact shards" in md and "G-ANN: ok" in md and "| hnsw | M32-efc200 |" in md
    assert out["warnings"] == ["ann_queries ≥ 1000: WARN (value 200)"]  # advisory: 200 queries in this test
    codes = adir / "binary" / "sign" / "codes.bin"
    first = _sha(codes)
    rc, again, _ = _run_ann(idx, "--types", "hnsw,binary,ivfpq")
    assert rc == 0 and again["numbers"]["built_now"] == [] and len(again["numbers"]["reused"]) == 3
    rowmap = idx / "vectors" / MODEL / "rowmap.npz"
    rm_bytes = rowmap.read_bytes()
    rc, redo, _ = _run_ann(idx, "--types", "hnsw,binary,ivfpq", "--redo")
    assert rc == 0 and len(redo["numbers"]["built_now"]) == 3 and _sha(codes) == first
    assert rowmap.read_bytes() == rm_bytes  # rebuilt from the parts: the same bytes
    rc, v, _ = run("verify", "--index", idx, "--stage", INST)
    assert rc == 0 and v["shards_ok"] == 3 + 3  # PKG-188: + rowmap.npz, recall.json, meta.json
    rc, st, _ = run("status", "--index", idx)
    assert {r["stage"]: r["status"] for r in st["stages"]}[INST] == "done"
    rc, changed, _ = _run_ann(idx, "--types", "hnsw")  # other types: other inputs
    assert rc == 2 and changed["error"]["code"] == "inputs_changed"


@pytest.mark.parametrize("lat,winner,gate", [
    ({"hnsw": 50.0, "binary": 5.0, "ivfpq": 20.0}, "binary", "ok"),
    ({"hnsw": 50.0, "binary": 200.0, "ivfpq": 20.0}, "ivfpq", "ok"),
    ({"hnsw": 500.0, "binary": 300.0, "ivfpq": 400.0}, None, "fail"),
])
def test_default_is_the_passing_type_with_the_lowest_p95(built, monkeypatch, lat, winner, gate):
    idx = built
    monkeypatch.setattr(vindex, "EXACT_MAX_ROWS", 10_000)  # as if the set were large: the rule decides
    monkeypatch.setattr(annrecall, "LATENCY_HOOK", lambda kind, key, combo, ms: lat[kind])
    monkeypatch.setattr(annrecall, "OPEN_HOOK", lambda kind, key, ms: 0.0)  # wall-clock open cost is load-dependent
    rc, out, err = _run_ann(idx, "--types", "hnsw,binary,ivfpq")
    assert rc == 0 and out["gate"] == "pass", err  # G-ANN is advisory: a failure warns, exit 0
    assert out["numbers"]["built_now"] == []  # measured again (injected timings), nothing rebuilt
    assert all(r["open_ms"] == 0.0 for r in out["numbers"]["sweep"])  # injected: ranking depends only on the injected p95
    d = out["numbers"]["default"]
    top = json.loads((idx / "ann" / MODEL / "meta.json").read_text())
    assert top["gate"]["g_ann"] == gate and top["default"] == d
    if winner:
        assert d["type"] == winner and not [w for w in out["warnings"] if "ann_p95" in w]
    else:  # nobody passes: the best recall is the default, and the report says so
        assert any(w.startswith("ann_p95_ms ≤ 120: WARN") for w in out["warnings"])
        best = max(out["numbers"]["sweep"], key=lambda r: (r["recall_at_100"], r["recall_at_10"], -r["p95_ms"]))
        assert (d["type"], top["best_first_stage"]["recall_at_100"]) == (best["type"], best["recall_at_100"])
        assert "G-ANN: fail (advisory" in (idx / "reports" / f"{INST}.md").read_text()
    vindex.clear_cache()
    di = vindex.open_index(idx, MODEL)  # search uses the chosen default and its tuned parameters
    assert di.kind == d["type"] and di.first.meta.get("tuned")


def test_resident_rule_ranks_by_p95_alone_else_p95_plus_open():
    rows = [{"type": "hnsw", "key": "a", "recall_at_10": 1, "recall_at_100": 1, "p95_ms": 1.0, "open_ms": 900.0,
             "ram_bytes": 9},
            {"type": "ivfpq", "key": "b", "recall_at_10": 1, "recall_at_100": 1, "p95_ms": 15.0, "open_ms": 20.0,
             "ram_bytes": 3}]
    one = annrecall.choose([dict(r) for r in rows])
    res = annrecall.choose([dict(r) for r in rows], resident=True)
    assert one["default"]["type"] == "ivfpq" and one["rule"] == "p95 + open_ms (one query per process)"
    assert res["default"]["type"] == "hnsw" and res["rule"] == "p95 (resident query process)"


def test_resident_config_is_echoed(idx):
    L = Layout(idx)
    cfg = read_config(idx)
    cfg["ann"] = {"resident": True}
    write_json_atomic(L.config, cfg)
    rc, out, err = _run_ann(idx, "--types", "binary")
    assert rc == 0, err
    assert out["params"]["resident"] is True and out["numbers"]["rule"] == "p95 (resident query process)"
    assert "ranking rule: p95 (resident query process)" in (idx / "reports" / f"{INST}.md").read_text()
    cfg["ann"] = {"resident": "yes"}
    write_json_atomic(L.config, cfg)
    assert _run_ann(idx, "--types", "binary")[0] == 2


def test_recall_is_symmetric_exact_search_scores_one_on_a_duplicated_corpus(tmp_path):
    """Every text 4 times (40 % of the rows exact copies of others): the exact pipeline must score 1.0."""
    import numpy as np
    from ann_helpers import clustered, records, write_db, write_vectors
    recs = records(4000)
    base = clustered(1000, 16, seed=2)
    vecs = np.concatenate([base] * 4)
    for i, r in enumerate(recs):
        r["text_sha256"] = recs[i % 1000]["text_sha256"]  # copies share the text hash
    s = write_db(tmp_path / "corpus.sqlite", recs)
    write_vectors(tmp_path / "vectors" / "test--syn", recs, vecs, shard_rows=1500)
    di = vindex.open_index(tmp_path, "test/syn", store=s)
    rows = annrecall.record_queries(di.shards.n, di.live, 60, 1)
    Q = di.shards.gather(rows)
    tr = annrecall.truth(di.flat, Q, rows, di.live, di.rowmap.sha8)
    assert all(40 <= len(t) <= 60 for t in tr)  # 200 rows fetched = about 50 distinct texts: truth is short
    got = annrecall.measure(di, di.flat, [{}], Q, rows, tr)[0]
    assert got["recall_at_10"] == 1.0 and got["recall_at_100"] == 1.0 and got["truth_short"] == len(rows)
    assert annrecall.recall_at(tr[0][:5].tolist(), tr[0], 100) == 5 / len(tr[0])  # missing texts do count
    s.close()


def test_recall_at_hand_computed_ties():
    t = [1.0 - i / 1000 for i in range(9)] + [0.5, 0.5]  # ranks 10 and 11 tie
    assert annrecall.recall_at([1.0 - i / 1000 for i in range(9)] + [0.5], t, 10) == 1.0  # either tied copy counts
    assert annrecall.recall_at([1.0 - i / 1000 for i in range(9)] + [0.49], t, 10) == 0.9
    t100 = [1.0 - i / 10_000 for i in range(99)] + [0.2, 0.2, 0.2]  # a three-way tie at rank 100
    got = [1.0 - i / 10_000 for i in range(99)] + [0.2]
    assert annrecall.recall_at(got, t100, 100) == 1.0 and annrecall.recall_at(got[:-1] + [0.1], t100, 100) == 0.99
    assert annrecall.recall_at([0.9, 0.8], [0.9, 0.8, 0.7], 10) == 2 / 3  # denominator min(k, |truth|)
    assert annrecall.dedupe([(0, 0.9), (1, 0.9), (2, 0.8)], np.array([5, 5, 6], np.uint64), 10) == [0.9, 0.8]


def test_choose_rule_ties_go_to_the_smaller_ram():
    rows = [{"type": "hnsw", "key": "a", "recall_at_10": 1, "recall_at_100": 1, "p95_ms": 10, "ram_bytes": 9},
            {"type": "ivfpq", "key": "b", "recall_at_10": 1, "recall_at_100": 1, "p95_ms": 10, "ram_bytes": 3},
            {"type": "binary", "key": "c", "recall_at_10": 0.9, "recall_at_100": 1, "p95_ms": 1, "ram_bytes": 1}]
    got = annrecall.choose(rows)
    assert got["default"]["type"] == "ivfpq" and got["gate_ok"] and not rows[2]["passes"]
    assert got["per_type"]["binary"]["key"] == "c"


def test_small_set_without_types_builds_nothing(idx):
    rc, out, err = _run_ann(idx)
    assert rc == 0 and out["numbers"]["types"] == [] and out["numbers"]["default"] == {"type": "flat", "key": None}
    top = json.loads((idx / "ann" / MODEL / "meta.json").read_text())  # the decision is recorded
    assert top["default"] == {"type": "flat", "key": None} and top["gate"]["g_ann"] == "n.a."
    assert not [p for p in (idx / "ann" / MODEL).iterdir() if p.is_dir()]
    assert (idx / "vectors" / MODEL / "rowmap.npz").is_file()
    vindex.clear_cache()
    assert vindex.open_index(idx, MODEL).kind == "flat"
    assert {c["name"] for c in out["checks"]} == {"rowmap_file_mismatch", "rowmap_unknown_records",
                                                  "builds_not_covering_a_prefix",
                                                  "builds_damaged_or_row_count_mismatch", "builds_missing"}


def test_grid_knob_and_usage_errors(idx):
    L = Layout(idx)
    cfg = read_config(idx)
    cfg["ann_grid"] = {"hnsw": {"efSearch": [32], "M": [16]}, "rescore": [300]}
    write_json_atomic(L.config, cfg)
    rc, out, err = _run_ann(idx, "--types", "hnsw")
    assert rc == 0, err
    assert [(r["key"], r["ef_search"], r["rescore"], r["rescore_effective"]) for r in out["numbers"]["sweep"]] == [
        ("M16-efc200", 32, 300, 300)]
    assert out["params"]["grid"]["hnsw"]["M"] == [16]
    for bad in ({"hnsw": {"efSearch": []}}, {"hnsw": {"ef": [1]}}, {"ivfpq": {"m": ["x"]}}, {"lsh": {}}):
        cfg["ann_grid"] = bad
        write_json_atomic(L.config, cfg)
        rc, out, _ = _run_ann(idx, "--types", "hnsw")
        assert rc == 2 and out["error"]["code"] == "usage", bad
    cfg.pop("ann_grid")
    write_json_atomic(L.config, cfg)
    rc, out, _ = _run_ann(idx, "--types", "hnsw,lsh")
    assert rc == 2 and "--types" in out["error"]["message"]
    rc, out, _ = run("run", "ann", "--index", idx, "--force")  # no --model, no embedders entry
    assert rc == 2 and "ann needs --model" in out["error"]["message"]


def test_registry_literals_and_code_hash():
    info = next(s for s in registry(reload=True) if s.name == "ann")
    assert (info.order, info.needs, info.instances) == (90, ["embed"], True)
    st = stage_ann.STAGE.instance({"model": MODEL}, {})
    assert st.name == INST and st.format_versions() == {"ANN_FORMAT": 1, "VECTORS_FORMAT": 1}
    assert len(stage_code_sha256(st)) == 64
    assert stage_ann.STAGE.instance({"model": MODEL, "text_form": "card", "variant": "v2"}, {}).name == \
        f"ann.{MODEL}~card+v2"
    assert stage_ann.STAGE.required_instances({"embedders": [MODEL, "qwen3-embedding-4b"]}) == [
        INST, "ann.qwen3-embedding-4b"]


def test_compact_command_on_an_index_without_delta(idx):
    rc, out, _ = _run_ann(idx, "--types", "binary")
    assert rc == 0
    rc, res, err = run("compact", "--index", idx, "--model", MODEL)
    assert rc == 0, err
    assert res["folded_rows"] == 0 and res["builds"][0]["action"] == "current" and res["delta_rows_after"] == 0
    rc, v, _ = run("verify", "--index", idx, "--stage", INST)
    assert rc == 0 and v["shards_ok"] == 1 + 3  # PKG-188: + rowmap.npz, recall.json, meta.json


def test_verify_rehashes_index_files_and_reuse_catches_truncation(idx):
    rc, out, _ = _run_ann(idx, "--types", "hnsw,binary")
    assert rc == 0
    adir = idx / "ann" / MODEL
    for f in (adir / "hnsw" / "M32-efc200" / "index.faiss", adir / "binary" / "sign" / "codes.bin"):
        b = bytearray(f.read_bytes())
        b[len(b) // 2] ^= 0xFF  # same size: only a full re-hash sees it
        f.write_bytes(bytes(b))
    rc, v, _ = run("verify", "--index", idx, "--stage", INST)
    assert rc == 1 and sorted(x["shard"] for x in v["shards_bad"]) == ["binary/sign", "hnsw/M32-efc200"]
    assert all(x["found"].startswith("mismatch:") for x in v["shards_bad"])
    f = adir / "binary" / "sign" / "codes.bin"
    f.write_bytes(f.read_bytes()[:-8])  # truncated: the stage rebuilds it instead of reusing it
    rc, again, _ = _run_ann(idx, "--types", "hnsw,binary")  # the flipped HNSW byte makes FAISS refuse it too
    assert rc == 0 and sorted(again["numbers"]["built_now"]) == ["binary/sign", "hnsw/M32-efc200"]
    rc, v, _ = run("verify", "--index", idx, "--stage", INST)
    assert rc == 0 and v["shards_ok"] == 2 + 3  # PKG-188: + rowmap.npz, recall.json, meta.json


def test_recall_cache_is_keyed_by_content(idx):
    rc, out, _ = _run_ann(idx, "--types", "binary")
    rec = idx / "ann" / MODEL / "recall.json"
    sig = json.loads(rec.read_text())["signature"]
    rc, out, err = _run_ann(idx, "--types", "binary")
    assert "reusing" in err
    from paperparse_ext.corpus.vecstore import VecStore
    VecStore(idx / "vectors" / MODEL).set_tombstones([5, 6])
    rc, out, err = _run_ann(idx, "--types", "binary")
    assert rc == 0 and "reusing" not in err and json.loads(rec.read_text())["signature"]["tombstones"] != sig["tombstones"]
    q = idx / "bench" / "sets" / "qvecs"
    q.mkdir(parents=True)
    np.save(q / f"{MODEL}.npy", np.random.default_rng(0).standard_normal((30, 64)).astype(np.float32))
    rc, out, err = _run_ann(idx, "--types", "binary")
    assert "reusing" not in err
    r = out["numbers"]["sweep"][0]
    assert out["numbers"]["queries"]["real_queries"] == 30 and r["queries_real"] == 30
    assert 0 <= r["recall_at_10_real"] <= 1 and r["queries"] == 230


def test_status_and_gate_without_faiss(tmp_path):
    """The stage registry, status, verify and a small-set ann run work with FAISS blocked."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    idx, _, _ = ann_index(tmp_path, 3000, 16)
    code = ("import sys, json\n"
            "class B:\n"
            "    def find_spec(self, n, p=None, t=None):\n"
            "        if n == 'faiss' or n.startswith('faiss.'): raise ImportError('blocked')\n"
            "sys.meta_path.insert(0, B())\n"
            "from index_helpers import run\n"
            f"i = {str(idx)!r}\n"
            "c = run('run', 'ann', '--index', i, '--model', 'qwen3-embedding-0.6b', '--force', '--types', 'binary')\n"
            "a = run('run', 'ann', '--index', i, '--model', 'qwen3-embedding-0.6b', '--force')\n"
            "b = run('status', '--index', i)\n"
            "print(json.dumps([a[0], b[0], c[0], c[1]['error']['code'], 'faiss' in sys.modules]))")
    env = {**os.environ, "PYTHONPATH": f"{root / 'src'}{os.pathsep}{root / 'tests_ext'}"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip().splitlines()[-1]) == [0, 0, 2, "no_faiss", False]


def test_rowmap_from_rich_chunk_shards_with_cite_contexts(tmp_path):
    """PKG-176 rich records: with cite_context in dense_kinds the vector set has a cite-shard part; the row
    map built from the chunk shards (cite shards included) knows every row, cite rows under the cited paper."""
    from index_helpers import run_stage_offline
    from test_index_chunk import _cfg, _rich_index, _shard_lines
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.corpus.vecstore import VecStore
    idx = _rich_index(tmp_path, stages=("inventory", "bundle", "meta", "identity", "refs", "chunk", "lex"))
    _cfg(idx, dense_kinds=["paper", "passage", "cite_context"])
    rc, out, err = run_stage_offline(idx, "embed")
    assert rc == 0, err
    vs = VecStore(idx / "vectors" / MODEL)
    assert [p["name"] for p in vs.parts()] == ["cite-shard-0000", "shard-0000"]
    rc, out, err = run_stage_offline(idx, "ann")
    assert rc == 0 and out["gate"] == "pass", (out, err)
    assert {c["name"]: c["value"] for c in out["checks"]}["rowmap_unknown_records"] == 0
    rm = vindex.RowMap.load(vs.dir / "rowmap.npz")
    cites = {c["chunk_id"]: c["paper_id"] for line in _shard_lines(idx, "cite-shard-0000") for c in line["chunks"]}
    rows = [r for r in range(rm.n) if rm.chunk_id(r) in cites]
    assert len(rows) == 2 and {rm.kinds[rm.kind[r]] for r in rows} == {"cite_context"}
    assert {rm.papers[rm.paper[r]] for r in rows} == set(cites.values())  # the cited paper, not the citing one
    s = open_db(idx / "corpus.sqlite")
    q = vindex.ShardSet(vs).gather(np.array(rows[:1]))[0]
    info = {}
    got = s.dense_search(MODEL, q, kinds=["cite_context"], limit=5, info=info)
    assert [c for c, _ in got][0] == rm.chunk_id(rows[0]) and {c for c, _ in got} == set(cites)
    assert info["stale_dropped"] == 0
    s.close()
