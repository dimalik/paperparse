"""PKG-20261127-170: index.json, init, preflight, no machine paths in the sources."""

from __future__ import annotations

import json
import shutil
from collections import namedtuple
from pathlib import Path

from index_helpers import clean_tree, run

from paperparse_ext.index import layout

SRC = Path(layout.__file__).resolve().parent
REPO = SRC.parents[2]


def test_init_writes_config_and_is_idempotent(tmp_path):
    root = clean_tree(tmp_path)
    idx = tmp_path / "idx"
    args = ["init", "--index", idx, "--parsed", root, "--expected", 4, "--sample", 3, "--workers", 2]
    rc, out, _ = run(*args)
    assert rc == 0 and out["created"] is True
    cfg = json.loads((idx / "index.json").read_text())
    assert cfg["schema"] == "paperparse-index/1" and cfg["build_id"] == "pilot-3"
    assert cfg["parsed_roots"] == [str(root.resolve())] and cfg["expected_papers"] == 4
    assert cfg["sample"] == 3 and cfg["seed"] == 20261127 and cfg["shard_papers"] == 1000 and cfg["workers"] == 2
    assert cfg["equation_dense"] == "all" and cfg["models"] == {} and cfg["vllm_version"] == ""
    assert isinstance(cfg["git_commit"], str)
    before = (idx / "index.json").read_bytes()
    rc, out, _ = run(*args)
    assert rc == 0 and out["created"] is False
    assert (idx / "index.json").read_bytes() == before


def test_init_with_other_values_refuses_and_prints_the_difference(tmp_path):
    root = clean_tree(tmp_path)
    idx = tmp_path / "idx"
    assert run("init", "--index", idx, "--parsed", root, "--sample", 3, "--workers", 1)[0] == 0
    before = (idx / "index.json").read_bytes()
    rc, out, err = run("init", "--index", idx, "--parsed", root, "--sample", 5, "--workers", 1)
    assert rc == 2
    assert out["error"]["diff"] == {"sample": {"existing": 3, "given": 5}}
    assert "sample" in err and (idx / "index.json").read_bytes() == before


def test_full_build_id_without_sample(tmp_path):
    rc, out, _ = run("init", "--index", tmp_path / "i", "--parsed", tmp_path, "--workers", 1)
    assert rc == 0 and out["config"]["build_id"] == "full" and out["config"]["sample"] is None


Usage = namedtuple("Usage", "total used free")


def test_preflight_passes_then_names_missing_root_and_low_disk(tmp_path, monkeypatch):
    root = clean_tree(tmp_path)
    idx = tmp_path / "idx"
    run("init", "--index", idx, "--parsed", root, "--sample", 3, "--workers", 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, 10**12))
    rc, out, err = run("preflight", "--index", idx)
    assert rc == 0 and out["ok"] and out["failed"] == [], err
    names = {c["name"] for c in out["checks"]}
    assert {"python", "sqlite", "fts5", "numpy", "index_writable", "free_space", "cpu_count", "ram", "gpus"} <= names
    probe = next(c for c in out["checks"] if c["name"].startswith("link_mode"))
    assert probe["mode"] == "hard" and "hard links" in probe["detail"]
    assert not [p for p in idx.iterdir() if ".tmp-" in p.name]  # probes cleaned up
    assert (idx / "reports" / "preflight.json").is_file()

    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**12, 0, 29 * 10**9))
    rc, out, err = run("preflight", "--index", idx)
    assert rc == 2 and out["failed"] == ["free_space"] and "FAIL free_space" in err
    rc, out, _ = run("preflight", "--index", idx, "--min-free-gb", 20)
    assert rc == 0

    shutil.rmtree(root)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, 10**12))
    rc, out, err = run("preflight", "--index", idx)
    assert rc == 2 and out["failed"] == [f"parsed_root {root.resolve()}"] and "FAIL parsed_root" in err


def test_preflight_full_build_threshold_is_300_gb(tmp_path, monkeypatch):
    idx = tmp_path / "idx"
    run("init", "--index", idx, "--parsed", tmp_path, "--workers", 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, 299 * 10**9))
    rc, out, _ = run("preflight", "--index", idx)
    assert rc == 2 and out["failed"] == ["free_space"]


def test_preflight_without_init_is_not_found(tmp_path):
    rc, out, _ = run("preflight", "--index", tmp_path / "nothing")
    assert rc == 3 and out["error"]["code"] == "not_found"


def _new_files() -> list[Path]:
    files = sorted(SRC.glob("*.py")) + [REPO / "scripts" / "paperparse-index"]
    files += sorted((REPO / "tests_ext").glob("test_index_*.py")) + [REPO / "tests_ext" / "index_helpers.py"]
    return files


def test_no_machine_paths_or_banned_strings_in_new_files():
    files = _new_files()
    assert len(files) >= 10
    me = Path(__file__).resolve()
    for f in files:
        text = f.read_text(encoding="utf-8")
        if f.resolve() == me:  # this file names the strings it looks for
            continue
        for bad in ("/home/", "~/", "expanduser", "Path.home", "0.17.0", "env-chandra", "chandra-up.sh",
                    "chandra-down.sh"):
            assert bad not in text, f"{f.name} contains {bad!r}"
