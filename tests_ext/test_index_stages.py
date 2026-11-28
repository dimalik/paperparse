"""PKG-20261127-170: stage framework — registry, lock, stale lock, temporary files, checks, reports."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from index_helpers import clean_tree, init, run

from paperparse_ext.index import stages
from paperparse_ext.index.layout import Layout, tmp_path as tmp_name, write_json_atomic
from paperparse_ext.index.stages import Check, Lock, Locked, cleanup_tmp, percentiles

SRC = Path(stages.__file__).resolve().parents[2]


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_registry_order_and_needs():
    reg = stages.registry(reload=True)
    names = [s.name for s in reg]
    assert names[:2] == ["inventory", "bundle"] and "chunk" in names
    by = {s.name: s for s in reg}
    assert by["chunk"].needs == ["bundle"] and by["bundle"].needs == ["inventory"]
    assert by["inventory"].order < by["bundle"].order < by["chunk"].order
    # room for meta, identity, refs (between bundle and chunk) and lex (after chunk)
    assert by["chunk"].order - by["bundle"].order >= 4
    # PKG-188: derive (CPU, per derived vector set) between embed and ann
    assert by["derive"].needs == ["embed"] and by["derive"].instances
    assert by["embed"].order < by["derive"].order < by["ann"].order


def test_unknown_stage_is_usage(tmp_path):
    init(tmp_path / "idx", clean_tree(tmp_path, 1))
    rc, out, _ = run("run", "nosuch", "--index", tmp_path / "idx")
    assert rc == 2 and "unknown stage" in out["error"]["message"]


def test_check_operators():
    assert Check("a", 0.99, 0.99, ">=").ok and not Check("a", 0.98, 0.99, ">=").ok
    assert Check("b", 0, 0, "==").ok and not Check("b", 1, 0, "==").ok
    assert not Check("c", None, 1, "<=").ok
    assert Check("a", 0.5, 0.99, ">=").line() == "a ≥ 0.99: FAIL (value 0.5)"
    with pytest.raises(ValueError):
        Check("x", 1, 1, ">")


def test_percentiles_nearest_rank():
    p = percentiles(list(range(1, 101)))
    assert p == {"mean": 50.5, "p50": 50, "p90": 90, "p99": 99, "max": 100}
    assert percentiles([])["max"] == 0 and percentiles([7])["p99"] == 7


def test_atomic_write_leaves_no_temporary(tmp_path):
    write_json_atomic(tmp_path / "x.json", {"b": 1, "a": 2})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.json"]
    assert (tmp_path / "x.json").read_text() == '{\n "a": 2,\n "b": 1\n}\n'
    assert tmp_name(tmp_path / "x.json").name == f".x.json.tmp-{os.getpid()}"


def test_cleanup_removes_dead_runs_temporaries_only(tmp_path):
    L = Layout(tmp_path)
    L.ensure()
    (L.root / "chunks").mkdir()
    dead = _dead_pid()
    files = [L.root / f".inventory.jsonl.tmp-{dead}", L.root / "chunks" / f".shard-0000.jsonl.gz.tmp-{dead}"]
    for f in files:
        f.write_text("partial")
    (L.root / "papers").mkdir()
    (L.root / "papers" / f".abc.tmp-{dead}").mkdir()
    live = L.root / f".ids.txt.tmp-{os.getpid()}"
    live.write_text("mine")
    keep = L.root / "chunks" / "shard-0000.jsonl.gz"
    keep.write_text("done")
    assert cleanup_tmp(L) == 3
    assert not any(f.exists() for f in files) and not (L.root / "papers" / f".abc.tmp-{dead}").exists()
    assert live.exists() and keep.exists()


def test_lock_held_by_live_process_exits_4(tmp_path):
    root = clean_tree(tmp_path, 1)
    idx = tmp_path / "idx"
    init(idx, root)
    with Lock(Layout(idx), "inventory"):
        info = json.loads((idx / ".lock").read_text())
        assert info["pid"] == os.getpid() and info["stage"] == "inventory" and info["since"]
        env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        p = subprocess.run([sys.executable, "-m", "paperparse_ext.index", "run", "inventory", "--index", str(idx)],
                           capture_output=True, text=True, env=env, timeout=120)
        assert p.returncode == 4, p.stderr
        assert json.loads(p.stdout)["error"]["code"] == "locked"
        with pytest.raises(Locked):
            Lock(Layout(idx), "bundle").acquire()
    assert not (idx / ".lock").exists()


def test_stale_lock_is_taken_over(tmp_path):
    root = clean_tree(tmp_path, 1)
    idx = tmp_path / "idx"
    init(idx, root)
    (idx / ".lock").write_text(json.dumps({"pid": _dead_pid(), "stage": "chunk", "since": "earlier"}))
    rc, out, err = run("run", "inventory", "--index", idx)
    assert rc == 0, err
    assert not (idx / ".lock").exists()


def test_report_files_and_manifest_fields(tmp_path):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    init(idx, root, "--expected", 2)
    rc, out, err = run("run", "inventory", "--index", idx)
    assert rc == 0 and "gate: pass" in err
    rep = json.loads((idx / "reports" / "inventory.json").read_text())
    assert set(rep) >= {"stage", "build_id", "gate", "checks", "numbers", "seconds", "next"}
    assert rep == out and rep["next"].startswith("continue: scripts/paperparse-index run bundle")
    assert set(rep["checks"][0]) == {"name", "value", "threshold", "op", "ok", "advisory"}
    assert rep["params"]["seed"] == 20261127
    md = (idx / "reports" / "inventory.md").read_text()
    assert "gate: pass" in md and "valid_share ≥ 0.99: ok" in md and "count_vs_expected ≤ 0.01: ok" in md
    man = json.loads((idx / "state" / "inventory.json").read_text())
    assert {"stage", "inputs_sha256", "code_sha256", "started", "ended", "status", "shards", "errors_file"} <= set(man)
    assert man["status"] == "done" and set(man["shards"]) == {"inventory.jsonl", "ids.txt"}
    assert all(set(v) == {"status", "sha256", "n"} for v in man["shards"].values())
    assert (idx / "logs" / "inventory.log").read_text().count("[inventory]") >= 2


def test_changed_config_input_needs_redo(tmp_path):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    init(idx, root)
    assert run("run", "inventory", "--index", idx)[0] == 0
    cfg = json.loads((idx / "index.json").read_text())
    cfg["seed"] = 1  # as if index.json were edited by hand
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = run("run", "inventory", "--index", idx)
    assert rc == 2 and out["error"]["changed"] == ["inputs"]
    assert run("run", "inventory", "--index", idx, "--redo")[0] == 0


def test_force_runs_without_passing_needs(tmp_path):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    init(idx, root, "--expected", 100)
    assert run("run", "inventory", "--index", idx)[0] == 1  # count check fails
    assert run("run", "bundle", "--index", idx)[0] == 2
    rc, out, _ = run("run", "bundle", "--index", idx, "--force")
    assert rc == 0 and out["numbers"]["bundles"] == 2
