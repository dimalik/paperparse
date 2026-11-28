"""PKG-20261127-186: ``configs/sweeps-85k.json`` validates, lists the sweeps of design §15.2 in order with their
grids and defaults, and every parameter is a knob the runner knows (search params resolve, variants validate)."""

from __future__ import annotations

import json

import pytest

from paperparse_ext.findbench import sweep as S
from paperparse_ext.findbench.run import check_variant_v3
from paperparse_ext.index.layout import repo_root

FILE = repo_root() / S.DEFAULT_FILE
ORDER = ["S-E", "S-Q", "S-C", "S-H", "S-T", "S-B1", "S-B2", "S-B3", "S-B4", "S-F1", "S-F2", "S-P", "S-A", "S-K",
         "S-N", "S-R", "S-R2", "S-X", "S-J"]


@pytest.fixture(scope="module")
def cfg():
    return S.load(FILE)


def test_file_validates_in_design_order(cfg):
    assert [s["id"] for s in cfg["sweeps"]] == ORDER
    assert len(cfg["sha256"]) == 64


def test_grids_and_defaults_are_the_design_table(cfg):
    by = {s["id"]: s for s in cfg["sweeps"]}
    assert by["S-E"]["params"]["dims"] == [256, 512, 1024, 2048, "native"] and by["S-E"]["joint"]
    assert by["S-E"]["default"] == {"embedder": "qwen3-embedding-0.6b", "dims": 1024, "precision": "float16"}
    assert all(not S.expand(by["S-E"])[i]["selectable"] for i in range(-3, 0))  # hosted: comparison only
    assert by["S-B2"]["params"] == {"bm25_k1": [0.6, 0.9, 1.2, 1.6, 2.0], "bm25_b": [0.3, 0.5, 0.75, 0.9]}
    assert by["S-B2"]["default"] == {"bm25_k1": 1.2, "bm25_b": 0.75} and by["S-B2"]["max_added_p95_ms"] == 50
    assert by["S-B4"]["params"]["planner_budget"] == [100000, 200000, 400000, 800000, "off"]
    assert by["S-C"]["params"] == {"chunk.max_tokens": [200, 400, 800], "chunk.overlap": [0.0, 0.15]}
    assert by["S-R"]["params"]["rerank_pool"] == [20, 50, 100, 200] and by["S-R"]["min_gain"] == 3
    assert by["S-F1"]["default"] == {"fusion": "rrf", "rrf_k": 60, "list_weights.chunk-dense": 1.0}
    assert by["S-N"]["params"]["ann.hnsw.M"] == [16, 32, 48] and by["S-N"]["default"]["ann.hnsw.M"] == 32
    assert {s["id"] for s in cfg["sweeps"] if s.get("resweep_on_full")} == {"S-B4", "S-P", "S-N"}
    assert {s["id"] for s in cfg["sweeps"] if s.get("recheck")} == {"S-E", "S-F1"}
    assert {s["id"] for s in cfg["sweeps"] if s.get("human_sign")} >= {"S-B1", "S-B2", "S-B3", "S-F1", "S-E"}


def test_every_parameter_is_a_known_knob_and_every_arm_is_a_valid_variant(cfg):
    from paperparse_ext.corpus.search import resolve_params
    base = {"name": "base", "target_from_query": True, "lists": ["chunk-bm25", "chunk-dense"], "mode": "hybrid",
            "embedder": "qwen3-embedding-0.6b", "vector_form": None, "text_form": "hdr", "first_stage": None,
            "card_profile": "card0", "agg": None, "rerank": None, "sets": None, "baseline": None, "pool": 100}
    n = 0
    for s in cfg["sweeps"]:
        assert S.unknown_knobs(s) == [], s["id"]
        if s["kind"] in ("first_stage", "graph", "check"):
            continue
        for a in S.expand(s, {}, base=base):
            v, why = S.make_variant(s, a, base, {"qwen3-embedding-0.6b": 1024, "qwen3-embedding-4b": 2560,
                                                 "qwen3-embedding-8b": 4096})
            if v is None:
                assert "above" in why or "comparison arm" in why, (a["name"], why)
                continue
            check_variant_v3({k: x for k, x in v.items() if k != "step"} | {"step": None})
            resolve_params(v.get("params") or None)
            n += 1
    assert n > 150


def test_a_misspelled_knob_blocks_only_its_sweep():
    bad = {"id": "S-Z", "params": {"bm25_weigths.title": [1, 2]}}
    assert S.unknown_knobs(bad) == ["bm25_weigths.title"]


def test_no_forbidden_versions_in_the_new_files():
    files = ["configs/sweeps-85k.json", "src/paperparse_ext/findbench/sweep.py", "src/paperparse_ext/findbench/sweep_run.py",
             "src/paperparse_ext/findbench/sweep_index.py", "src/paperparse_ext/findbench/sweep_report.py",
             "src/paperparse_ext/findbench/split.py", "src/paperparse_ext/index/stage_sweeps.py"]
    for f in files:
        text = (repo_root() / f).read_text()
        assert "0.17.0" not in text and "env-chandra" not in text and "chandra-up" not in text, f


def test_schema_errors_are_named(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"schema": S.SCHEMA, "sweeps": [{"id": "S-A", "title": "x", "kind": "search",
                                                             "params": {"agg": ["max"]}, "joint": False,
                                                             "default": {"agg": "sum3"}, "sets": {"primary": []},
                                                             "primary_metric": "nope", "secondary": [],
                                                             "min_gain": 2, "tiebreak": [], "needs": "gpu",
                                                             "where": "L", "depends_on": ["S-Q"]}]}))
    with pytest.raises(S.SweepError) as e:
        S.load(p)
    msg = str(e.value)
    assert "not in its grid" in msg and "primary_metric" in msg and "needs" in msg and "depends_on" in msg


def test_runner_modules_import_in_any_order():
    import subprocess
    import sys
    for mod in ("paperparse_ext.findbench.sweep_run", "paperparse_ext.index.stage_sweeps",
                "paperparse_ext.findbench.sweep"):
        r = subprocess.run([sys.executable, "-c", f"import {mod}; import paperparse_ext.findbench.sweep as s; "
                                                  f"assert s.drive and s.Services"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
