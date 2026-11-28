"""PKG-20261128-188: the ``derive`` stage (A4), ``ann`` on a derived set (A5), the derive checks."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from index_helpers import run
from release_helpers import shared

M = "qwen3-embedding-0.6b"
SET = f"{M}@256.i8"


def _adopt(idx, values):
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg["sweeps_adopted"] = {"values": {"embedder": M, **values}, "params": {}}
    p.write_text(json.dumps(cfg))


def _mtimes(d):
    return {p.name: p.stat().st_mtime_ns for p in d.iterdir()}


@pytest.fixture
def idx(tmp_path_factory, tmp_path):
    root = shutil.copytree(shared(tmp_path_factory, "full"), tmp_path / "idx", symlinks=True)
    _adopt(root, {"dims": 256, "precision": "int8"})
    return root


def test_a4_derive_writes_checks_and_is_seen_by_status_and_verify(idx):
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import stage_current
    rc, out, err = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 0 and out["stage"] == f"derive.{SET}", (out, err[-2000:])
    assert {c["name"]: c["ok"] for c in out["checks"]} == {"shards_id_mismatch": True, "shards_rows_mismatch": True,
                                                           "width_mismatch": True, "max_norm_deviation": True}
    meta = json.loads((idx / "vectors" / SET / "meta.json").read_text())
    assert meta["dim"] == 256 and meta["derived_from"]["int8"] is True
    man = json.loads((idx / "state" / f"derive.{SET}.json").read_text())
    assert man["instance"] == {"model": M, "text_form": "hdr", "dims": 256, "int8": True}
    rc, st, _ = run("status", "--index", idx)
    assert f"derive.{SET}" in {r["stage"] for r in st["stages"]}
    rc, v, _ = run("verify", "--index", idx, "--stage", f"derive.{SET}")
    assert rc == 0 and v["shards_ok"] == len(meta["shards"]) + 2 and not v["shards_bad"]  # + meta.json, int8-scales
    man = json.loads((idx / "state" / f"derive.{SET}.json").read_text())
    assert {"meta.json", "int8-scales.npy"} <= set(man["shards"])
    (idx / "vectors" / SET / "int8-scales.npy").write_bytes(b"x")  # the scales are verified too
    rc, v, _ = run("verify", "--index", idx, "--stage", f"derive.{SET}")
    assert rc == 1 and [b["shard"] for b in v["shards_bad"]] == ["int8-scales.npy"]
    rc, out, _ = run("run", "derive", "--index", idx, "--adopted", "--redo")
    assert rc == 0
    # a second run does no work (same bytes, nothing rewritten)
    before = _mtimes(idx / "vectors" / SET)
    rc, out, _ = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 0 and _mtimes(idx / "vectors" / SET) == before
    # another adopted width: every embed instance stays current (C-173), the old derive instance does not decide
    _adopt(idx, {"dims": 128})
    cfg = read_config(idx)
    for n in [p.stem for p in (idx / "state").glob("embed.*.json")]:
        assert stage_current(Layout(idx), cfg, n)[0], n
    assert stage_current(Layout(idx), cfg, "embed")[0]
    rc, out, _ = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 0 and out["stage"] == f"derive.{M}@128"


def test_a4_a_set_the_sweeps_derived_is_adopted_without_rewriting(idx):
    from paperparse_ext.findbench import sweep_index as SI
    assert SI.derive_vectors(idx, M, dims=256, int8=True) == SET
    before = _mtimes(idx / "vectors" / SET)
    rc, out, err = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 0 and out["numbers"]["adopted_existing"] is True, (out, err[-1500:])
    assert _mtimes(idx / "vectors" / SET) == before


def test_a4_native_float16_is_nothing_to_derive_and_disagreeing_options_refused(idx):
    _adopt(idx, {"dims": 1024, "precision": "float16"})
    rc, out, _ = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 2 and out["error"]["code"] == "nothing_to_do" and "native float16" in out["error"]["message"]
    _adopt(idx, {"dims": 256, "precision": "int8"})
    rc, out, _ = run("run", "derive", "--index", idx, "--adopted", "--dims", "512")
    assert rc == 2 and "disagrees" in out["error"]["message"]
    rc, out, _ = run("run", "ann", "--index", idx, "--adopted", "--model", "qwen3-embedding-4b")
    assert rc == 2 and "disagrees" in out["error"]["message"]


def test_a5_ann_on_the_adopted_set_needs_a_current_derive_and_rebuilds_from_its_manifest(idx):
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import load_stage
    rc, out, _ = run("run", "ann", "--index", idx, "--adopted")
    assert rc == 2 and out["error"]["code"] == "needs" and "derive" in out["error"]["message"]
    rc, out, err = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 0, err[-1500:]
    rc, out, err = run("run", "ann", "--index", idx, "--adopted")
    assert rc == 0 and out["stage"] == f"ann.{SET}", (out, err[-2000:])
    assert (idx / "ann" / SET / "meta.json").is_file() and (idx / "vectors" / SET / "rowmap.npz").is_file()
    man = json.loads((idx / "state" / f"ann.{SET}.json").read_text())
    assert man["instance"]["dims"] == 256 and man["instance"]["int8"] is True and "adopted" not in man["instance"]
    st = load_stage(Layout(idx), read_config(idx), f"ann.{SET}")
    assert st.name == f"ann.{SET}" and st.vecdir == SET and st.config_needs(read_config(idx)) == ["derive"]
    assert st.config_needs({}) == []  # not required by index.json: its own derive is checked in preflight
    rc, out, _ = run("run", "ann", "--index", idx, "--dims", "256", "--int8", "--model", M)
    assert rc == 0 and out["stage"] == f"ann.{SET}"  # the explicit form names the same instance
    # the embedded set changes (a re-embed): derive is not current, so ann refuses until derive runs again
    em = idx / "state" / f"embed.{M}.json"
    m = json.loads(em.read_text())
    first = sorted(m["shards"])[0]
    m["shards"][first]["sha256"] = "0" * 64
    em.write_text(json.dumps(m))
    rc, out, _ = run("run", "ann", "--index", idx, "--adopted")
    assert rc == 2 and out["error"]["code"] == "stale" and "derive" in out["error"]["message"], out


def test_derive_check_fails_on_a_tampered_id_list(idx):
    from paperparse_ext.corpus.vecstore import VecStore
    rc, _, err = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 0, err[-1500:]
    vs = VecStore(idx / "vectors" / SET)
    name = vs.meta()["shards"][0]["name"]
    p = vs.ids_path(name)
    ids = np.load(p)
    assert ids.shape[0] >= 2
    np.save(p, ids[::-1].copy())  # same ids, another order: counts agree, the lists do not
    rc, out, _ = run("run", "derive", "--index", idx, "--adopted")
    assert rc == 1 and out["gate"] == "fail"
    assert next(c for c in out["checks"] if c["name"] == "shards_id_mismatch")["value"] >= 1


def test_redo_of_derive_keeps_the_ann_row_map_and_verify_covers_it(idx):
    """Review ruling: derive's outputs are its own files (``--redo`` keeps ``ann``'s ``rowmap.npz``), and ``ann``
    records the row map, its recall table and its decision file, so ``verify`` sees them."""
    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import stage_current
    assert run("run", "derive", "--index", idx, "--adopted")[0] == 0
    assert run("run", "ann", "--index", idx, "--adopted")[0] == 0
    man = json.loads((idx / "state" / f"ann.{SET}.json").read_text())
    assert {"rowmap.npz", "meta.json"} <= set(man["shards"])  # (no build on 4 papers: no recall table)
    rc, out, _ = run("run", "derive", "--index", idx, "--adopted", "--redo")
    assert rc == 0 and (idx / "vectors" / SET / "rowmap.npz").is_file()
    rc, v, _ = run("verify", "--index", idx, "--stage", f"ann.{SET}")
    assert rc == 0 and not v["shards_bad"]
    assert stage_current(Layout(idx), read_config(idx), f"ann.{SET}")[0]
    (idx / "vectors" / SET / "rowmap.npz").unlink()
    rc, v, _ = run("verify", "--index", idx, "--stage", f"ann.{SET}")
    assert rc == 1 and [b["shard"] for b in v["shards_bad"]] == ["rowmap.npz"]


def test_g2_status_gate_plan_and_the_stage_modules_without_numpy_or_faiss(idx):
    """G2: the new modules import nothing heavy at module level; status, gate and plan run without NumPy / FAISS."""
    import os
    import subprocess
    import sys
    assert run("run", "derive", "--index", idx, "--adopted")[0] == 0
    code = ("import sys, json; sys.modules['numpy'] = None; sys.modules['faiss'] = None\n"
            "import paperparse_ext.index.stage_derive, paperparse_ext.index.adopted, paperparse_ext.index.unsupported\n"
            "from paperparse_ext.index import cli, config\n"
            "for argv in (['status', '--index', sys.argv[1]], ['gate', 'pilot', '--index', sys.argv[1]]):\n"
            "    rc = cli.main(argv)\n"
            "    assert rc in (0, 1), (argv, rc)\n"
            "assert config.main(['plan', '--index', sys.argv[1]]) in (0, 2)\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    r = subprocess.run([sys.executable, "-c", code, str(idx)], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    assert f"derive.{SET}" in r.stdout
