"""PKG-20261127-174: the ``ann`` stage (builds, recall check, default choice) and ``compact``."""

from __future__ import annotations

import hashlib
import json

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
    pytest.importorskip("faiss")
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
    assert all(r["recall_rule"] == "distinct texts, tie-aware" and r["queries"] == 200 for r in sweep)
    assert out["numbers"]["default"] == {"type": "flat", "key": None}  # 20 000 rows ≤ 2 000 000: exact shards
    assert out["numbers"]["best_first_stage"]["type"] in vindex.TYPES
    md = (idx / "reports" / f"{INST}.md").read_text()
    assert "default: flat (exact shards" in md and "G-ANN: ok" in md and "| hnsw | M32-efc200 |" in md
    assert out["warnings"] == ["ann_queries ≥ 1000: WARN (value 200)"]  # advisory: 200 queries in this test
    codes = adir / "binary" / "sign" / "codes.bin"
    first = _sha(codes)
    rc, again, _ = _run_ann(idx, "--types", "hnsw,binary,ivfpq")
    assert rc == 0 and again["numbers"]["built_now"] == [] and len(again["numbers"]["reused"]) == 3
    rc, redo, _ = _run_ann(idx, "--types", "hnsw,binary,ivfpq", "--redo")
    assert rc == 0 and len(redo["numbers"]["built_now"]) == 3 and _sha(codes) == first
    rc, v, _ = run("verify", "--index", idx, "--stage", INST)
    assert rc == 0 and v["shards_ok"] == 3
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
    rc, out, err = _run_ann(idx, "--types", "hnsw,binary,ivfpq")
    assert rc == 0 and out["gate"] == "pass", err  # G-ANN is advisory: a failure warns, exit 0
    assert out["numbers"]["built_now"] == []  # measured again (injected timings), nothing rebuilt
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
    assert {c["name"] for c in out["checks"]} == {"rowmap_id_mismatch", "rowmap_unknown_records",
                                                  "builds_not_covering_a_prefix", "builds_row_count_mismatch",
                                                  "builds_missing"}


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
    assert rc == 0 and v["shards_ok"] == 1
