"""PKG-20261127-170 review fixes: stale upstream, flock, hostile JSON, unique-paper count, pool
supervision, updatable keys, inode / link preflight, operator messages, hashing, dedupe preference,
gate overrides, lazy registry, verify cost."""

from __future__ import annotations

import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from collections import namedtuple
from pathlib import Path

import pytest
from corpus_helpers import make_doc
from index_helpers import build, chandra, clean_tree, die_in_worker, init, mixed_tree, run, sha

from paperparse_ext.index import cli, stage_bundle, stage_chunk, stages
from paperparse_ext.index.layout import Layout
from paperparse_ext.index.stages import Context, StageResult, WorkerDied, parallel

SRC = Path(stages.__file__).resolve().parents[2]
ENV = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
Usage = namedtuple("Usage", "total used free")


def _stamped(stamp: str) -> dict:
    d = make_doc()
    d["blocks"].append({"id": "p000-b099", "page": 0, "role": "page_header", "order": None,
                        "text": f"arXiv:{stamp} [cs.CL] 1 Jan 2025", "md": ""})
    return d


def _rows(idx):
    return {r["stem"]: r for r in map(json.loads, (idx / "inventory.jsonl").read_text().splitlines())}


# 1 ------------------------------------------------------------------------------------------------

def test_stale_upstream_is_refused_and_gate_is_no_go(tmp_path):
    root = clean_tree(tmp_path, 3)
    idx = tmp_path / "idx"
    build(idx, root)
    assert run("gate", "pilot", "--index", idx)[1]["decision"] == "GO"
    chandra(root, "2402.00099", sha_=sha("f"))
    assert run("run", "inventory", "--index", idx, "--redo")[0] == 0
    rc, out, err = run("run", "chunk", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "stale" and out["error"]["stale"] == "bundle"
    assert out["error"]["message"] == "bundle is out of date with inventory; run bundle first"
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and out["decision"] == "NO-GO"
    assert {f["stage"]: f["reason"] for f in out["failing"]}["bundle"].startswith("bundle is out of date")
    rc, out, _ = run("run", "chunk", "--index", idx, "--force")  # forced past a stale bundle: coverage catches it
    c = {c["name"]: c for c in out["checks"]}
    assert rc == 1 and c["coverage_missing"]["value"] == 1 and not c["coverage_missing"]["ok"]


def test_chunk_coverage_check():
    ctx = Context(Layout("/nonexistent"), {}, stage_chunk.STAGE, {})
    nums = {"kept_rows": 5, "papers": 3, "errors": 1, "error_share": 0.0, "zero_passage_share": 0.0,
            "empty_title_share": 0.0, "empty_abstract_share": 0.0}
    ctx.result = StageResult(numbers=nums)
    c = {c.name: c for c in stage_chunk.STAGE.checks(ctx)}
    assert c["coverage_missing"].value == 1 and not c["coverage_missing"].ok
    nums["papers"] = 4
    assert {c.name: c.ok for c in stage_chunk.STAGE.checks(ctx)}["coverage_missing"]


# 2 ------------------------------------------------------------------------------------------------

_LOCKER = textwrap.dedent("""
    import json, sys, time
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import Lock, Locked
    idx, start = sys.argv[1], float(sys.argv[2])
    while time.time() < start:
        pass
    try:
        with Lock(Layout(idx), "inventory"):
            info = json.loads(open(idx + "/.lock").read())
            time.sleep(1.5)
            print("got", info["host"] != "", info["pid"])
    except Locked:
        print("locked")
""")


def test_two_processes_starting_together_get_the_lock_once(tmp_path):
    idx = tmp_path / "idx"
    idx.mkdir()
    for _ in range(3):
        start = time.time() + 1.0
        ps = [subprocess.Popen([sys.executable, "-c", _LOCKER, str(idx), str(start)], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=ENV) for _ in range(2)]
        outs = sorted(p.communicate(timeout=60)[0].split()[0] for p in ps)
        assert outs == ["got", "locked"]
        assert not (idx / ".lock").exists()


def test_lock_content_names_host_and_pid(tmp_path):
    L = Layout(tmp_path)
    with stages.Lock(L, "chunk"):
        info = json.loads(L.lock.read_text())
        assert set(info) == {"pid", "host", "stage", "since"} and info["pid"] == os.getpid()
        assert stages.lock_holder(L)["stage"] == "chunk"
    assert stages.lock_holder(L) is None


# 3 ------------------------------------------------------------------------------------------------

def test_hostile_parse_json_rows_are_bad_json_with_reason(tmp_path):
    root = tmp_path / "p"
    deep = chandra(root, "2401.00001", sha_=sha("1"))
    (deep / "2401.00001.json").write_text('{"schema": "paperparse-chandra/1", "x": ' + "[" * 200000
                                          + "]" * 200000 + "}")
    nd = chandra(root, "2401.00002", sha_=sha("2"))
    j = json.loads((nd / "2401.00002.json").read_text())
    j["source"] = "not a dict"
    (nd / "2401.00002.json").write_text(json.dumps(j))
    upper = chandra(root, "2401.00003", sha_=sha("3"))
    j = json.loads((upper / "2401.00003.json").read_text())
    j["source"]["sha256"] = "ABCDEF0123456789" + "0" * 48
    (upper / "2401.00003.json").write_text(json.dumps(j))
    d = make_doc()
    d["source"]["page_count"] = "12"
    chandra(root, "2401.00004", sha_=sha("4"), doc=d)
    d = make_doc()
    d["source"]["page_count"] = True
    chandra(root, "2401.00005", sha_=sha("5"), doc=d)
    d = make_doc()
    d["source"]["page_count"] = "many"
    d["pages"] = "x"
    chandra(root, "2401.00006", sha_=sha("6"), doc=d)
    idx = tmp_path / "idx"
    init(idx, root)
    rc, out, err = run("run", "inventory", "--index", idx)
    r = _rows(idx)
    assert r["2401.00001"]["status"] == "bad_json" and "RecursionError" in r["2401.00001"]["reason"]
    assert r["2401.00002"]["status"] == "bad_json" and "sha256" in r["2401.00002"]["reason"]
    assert r["2401.00003"]["status"] == "bad_json" and "hex" in r["2401.00003"]["reason"]
    assert (r["2401.00004"]["status"], r["2401.00004"]["n_pages"], r["2401.00004"]["reason"]) == ("ok", 12, None)
    assert r["2401.00005"]["n_pages"] == 4  # a boolean is not a page count: falls back to len(pages)
    assert r["2401.00006"]["n_pages"] is None
    assert all("reason" in x for x in r.values())


# 4 ------------------------------------------------------------------------------------------------

def test_count_uses_unique_papers_including_stamp_mismatch(tmp_path):
    root = tmp_path / "p"
    for i in range(100):
        doc = _stamped(f"2501.{i + 1:05d}") if i < 3 else None
        chandra(root, f"2405.{i + 1:05d}", sha_=f"{i:016x}" + "0" * 48, doc=doc)
    idx = tmp_path / "idx"
    init(idx, root, "--expected", 100)
    rc, out, err = run("run", "inventory", "--index", idx)
    assert rc == 0, err
    c = {c["name"]: c for c in out["checks"]}
    assert c["count_vs_expected"]["value"] == 0.0 and c["count_vs_expected"]["ok"]
    assert c["stamp_mismatch_share"]["value"] == 0.03 and c["stamp_mismatch_share"]["ok"]
    assert out["numbers"]["unique_papers"] == 100 and out["numbers"]["by_status"]["ok"] == 97
    assert "count: directories 100; unique papers 100;" in (idx / "reports" / "inventory.md").read_text()


# 5 ------------------------------------------------------------------------------------------------

def test_dead_worker_gives_an_actionable_message():
    with pytest.raises(WorkerDied, match="a worker died, probably out of memory; lower --workers"):
        list(parallel(die_in_worker, [0, 1, 2, 3], 2))


_PATCH = textwrap.dedent("""
    import os, time
    from paperparse_ext.corpus import chunker
    orig = chunker.chunk_paper
    def slow(doc):
        with open(os.environ["PP_TEST_PIDS"], "a") as f:
            f.write(f"{os.getpid()}\\n")
        time.sleep(0.5)
        return orig(doc)
    chunker.chunk_paper = slow
""")
# workers come from a forkserver (stages.parallel): the patch is a module the forkserver preloads
_DRIVER = textwrap.dedent("""
    import multiprocessing as mp, os, sys
    d = os.path.dirname(sys.argv[2])
    with open(os.path.join(d, "slowpatch.py"), "w") as f:
        f.write(os.environ["PP_TEST_PATCH"])
    sys.path.insert(0, d)
    os.environ["PP_TEST_PIDS"] = sys.argv[2]
    mp.set_forkserver_preload(["slowpatch"])
    import slowpatch
    from paperparse_ext.index import cli
    sys.exit(cli.main(["run", "chunk", "--index", sys.argv[1], "--workers", "2"]))
""")


def test_sigkill_of_the_parent_stops_workers_and_the_run_resumes(tmp_path):
    root = clean_tree(tmp_path, 8)
    idx = tmp_path / "idx"
    build(idx, root, "--shard-papers", 1, stages=("inventory", "bundle"))
    pids = tmp_path / "worker-pids.txt"
    p = subprocess.Popen([sys.executable, "-c", _DRIVER, str(idx), str(pids)], env={**ENV, "PP_TEST_PATCH": _PATCH},
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    man = idx / "state" / "chunk.json"
    deadline = time.time() + 60
    done: dict = {}
    while time.time() < deadline:
        try:
            done = json.loads(man.read_text()).get("shards") or {}
        except (OSError, ValueError):
            done = {}
        if done:
            break
        time.sleep(0.05)
    assert done, "no shard finished in time"
    p.send_signal(signal.SIGKILL)
    p.wait(timeout=30)
    workers = {int(x) for x in pids.read_text().split()}
    assert workers and p.pid not in workers
    deadline = time.time() + 15
    while time.time() < deadline and any(stages.pid_alive(w) for w in workers):
        time.sleep(0.1)
    assert not any(stages.pid_alive(w) for w in workers), "workers outlived their parent"
    rc, out, err = run("status", "--index", idx)
    assert {s["stage"]: s["status"] for s in out["stages"]}["chunk"] == "interrupted"
    assert "interrupted" in err
    finished = json.loads(man.read_text())["shards"]
    before = {n: (idx / "chunks" / f"{n}.jsonl.gz").stat().st_mtime_ns for n in finished}
    rc, out, err = run("run", "chunk", "--index", idx)
    assert rc == 0, err
    assert out["numbers"]["papers"] == 8
    assert {n: (idx / "chunks" / f"{n}.jsonl.gz").stat().st_mtime_ns for n in finished} == before
    assert not [x for x in (idx / "chunks").iterdir() if ".tmp-" in x.name]


# 6 ------------------------------------------------------------------------------------------------

def test_workers_and_expected_can_change_without_a_new_index(tmp_path):
    root = clean_tree(tmp_path, 3)
    idx = tmp_path / "idx"
    init(idx, root, "--expected", 3)
    rc, out, err = run("init", "--index", idx, "--parsed", root, "--workers", 4, "--expected", 5)
    assert rc == 0 and out["updated"] == {"workers": {"from": 1, "to": 4}, "expected_papers": {"from": 3, "to": 5}}
    cfg = json.loads((idx / "index.json").read_text())
    assert cfg["workers"] == 4 and cfg["expected_papers"] == 5
    rc, out, _ = run("init", "--index", idx, "--parsed", root, "--sample", 2)
    assert rc == 2 and set(out["error"]["diff"]) == {"sample"}
    a = tmp_path / "a"
    build(a, root, "--shard-papers", 1)
    b = tmp_path / "b"
    init(b, root, "--shard-papers", 1)
    for s in ("inventory", "bundle", "chunk"):
        rc, out, _ = run("run", s, "--index", b, "--workers", 3)
        assert rc == 0 and out["params"]["workers"] == 3
    for n in ("shard-0000", "shard-0001", "shard-0002"):
        assert (a / "chunks" / f"{n}.jsonl.gz").read_bytes() == (b / "chunks" / f"{n}.jsonl.gz").read_bytes()


# 7 ------------------------------------------------------------------------------------------------

def test_preflight_inodes_and_link_probe(tmp_path, monkeypatch):
    root = clean_tree(tmp_path, 1)
    idx = tmp_path / "idx"
    init(idx, root, "--sample", 1000)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, 10**12))
    real = os.statvfs
    vfs = namedtuple("vfs", "f_files f_favail")
    monkeypatch.setattr(os, "statvfs", lambda p: vfs(10**6, 14_000))
    rc, out, err = run("preflight", "--index", idx)
    c = {x["name"]: x for x in out["checks"]}
    assert rc == 0 and c["free_inodes"]["ok"] and "hard links" in c["free_inodes"]["detail"]  # 1000×3 + 10 000

    def refuse(src, dst):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)
    rc, out, err = run("preflight", "--index", idx)
    c = {x["name"]: x for x in out["checks"]}
    probe = next(x for x in out["checks"] if x["name"].startswith("link_mode"))
    assert probe["mode"] == "symlink" and "symbolic links" in probe["detail"]
    assert rc == 2 and out["failed"] == ["free_inodes"] and "symlink links" in c["free_inodes"]["detail"]
    monkeypatch.setattr(os, "statvfs", real)


# 8 ------------------------------------------------------------------------------------------------

def test_operator_messages(tmp_path, monkeypatch):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    init(idx, root)
    rc, out, _ = run("run", "inventory", "--index", idx)
    assert out["next"] == f"continue: scripts/paperparse-index run bundle --index {idx}"
    rc, out, err = run("run", "inventory", "--index", idx)
    assert "reusing inventory from 20" in err and "--redo to rescan" in err
    assert "reusing inventory" in (idx / "logs" / "inventory.log").read_text()
    # an unexpected exception: one JSON object, traceback only in the log
    monkeypatch.setattr(cli, "_status", lambda a: 1 / 0)
    rc, out, err = run("status", "--index", idx)
    assert rc == 1 and out["error"]["code"] == "error" and "ZeroDivisionError" in out["error"]["message"]
    assert "Traceback" not in err and "Traceback" in (idx / "logs" / "cli.log").read_text()
    monkeypatch.undo()
    # interrupted: a manifest left running with no live lock
    man = json.loads((idx / "state" / "inventory.json").read_text())
    man["status"] = "running"
    (idx / "state" / "inventory.json").write_text(json.dumps(man))
    rc, out, _ = run("status", "--index", idx)
    assert out["stages"][0]["status"] == "interrupted"
    # corrupt index.json: 2; no index.json: verify gives 3
    (idx / "index.json").write_text("{ broken")
    for args in (("run", "inventory"), ("status",), ("gate", "pilot"), ("preflight",), ("verify", "--stage", "chunk")):
        rc, out, _ = run(*args, "--index", idx)
        assert rc == 2 and out["error"]["code"] == "bad_config", args
    rc, out, _ = run("verify", "--stage", "inventory", "--index", tmp_path / "nothing")
    assert rc == 3 and out["error"]["code"] == "not_found"


# 9 ------------------------------------------------------------------------------------------------

def test_framework_code_is_hashed_and_manifests_record_git(tmp_path, monkeypatch):
    from paperparse_ext.index import layout

    shared = {"layout.py", "stages.py", "bundle.py", "ids.py", "local.py", "stage_inventory.py"}
    expected = {"inventory": ({"stage_inventory.py"}, ("IDS_FORMAT", "INVENTORY_FORMAT", "SHARD_FORMAT")),
                "bundle": ({"stage_bundle.py"}, ("BUNDLE_FORMAT", "INVENTORY_FORMAT")),
                "chunk": ({"stage_chunk.py", "chunker.py"}, ("INVENTORY_FORMAT", "SHARD_FORMAT", "TABLE_GRID_FORMAT")),
                "meta": ({"stage_meta.py"}, ("ARXIV_META_FORMAT", "IDS_FORMAT", "INVENTORY_FORMAT", "SHARD_FORMAT")),
                "identity": ({"stage_identity.py"},
                             ("CATALOG_FORMAT", "INVENTORY_FORMAT", "QUALITY_FORMAT", "SHARD_FORMAT")),
                "lex": ({"stage_lex.py"}, ("CORPUS_FORMAT",)),
                "embed": ({"stage_embed.py"}, ("EMBED_FORMAT", "VECTORS_FORMAT")),
                "refs": ({"stage_refs.py", "entry.py", "resolve.py", "mentions.py"},
                         ("CATALOG_FORMAT", "IDS_FORMAT", "INVENTORY_FORMAT", "REFS_FORMAT", "SHARD_FORMAT")),
                "ann": ({"stage_ann.py"}, ("ANN_FORMAT", "VECTORS_FORMAT")),
                "derive": ({"stage_derive.py"}, ("DERIVE_FORMAT", "VECTORS_FORMAT")),  # PKG-188: ladder.derive_vector_set
                "enrich": ({"stage_enrich.py"}, ()), "ctx": ({"stage_ctx.py"}, ()),
                "cards": ({"stage_cards.py"}, ("CARDS_FORMAT", "EMBED_FORMAT", "VECTORS_FORMAT")),
                "benchsets": ({"stage_benchsets.py", "sets_llm.py", "set_known.py", "set_citation.py",
                               "set_litsearch.py", "set_generated.py", "set_evidence.py", "set_spiqa.py",
                               "set_results.py", "set_user.py", "set_probe.py", "gold_core.py"},
                              ("QUALITY_FORMAT", "REFS_FORMAT", "SHARD_FORMAT", "TABLE_GRID_FORMAT", "FILTER_FORMAT",
                               "SETS_FORMAT")),  # PKG-180: private builders whole; shared modules via SETS_FORMAT
                "bench": ({"stage_bench.py", "ladder.py", "gates.py", "regress.py", "bakeoff.py", "results_bench.py"},
                          ("FINDBENCH_FORMAT",)),  # PKG-181: private modules whole; shared ones via FINDBENCH_FORMAT
                "sweeps": ({"stage_sweeps.py"}, ()),  # PKG-186: an evaluation stage (state is fingerprinted)
                "results": ({"stage_results.py"}, ("TABLE_GRID_FORMAT",)),
                "release": ({"stage_release.py", "release.py"}, ())}  # PKG-184: its private library whole  # PKG-182: shared enrich code via the profile + FACTS_GROUND_FORMAT
    for s in stages.registry(reload=True):
        st = s.load()
        files = {p.name for p in st.code_files()}
        assert files == expected[s.name][0] and not (files - {f"stage_{s.name}.py"}) & shared
        assert tuple(st.format_versions()) == expected[s.name][1]
    root = clean_tree(tmp_path, 1)
    idx = tmp_path / "idx"
    build(idx, root)
    man = json.loads((idx / "state" / "inventory.json").read_text())
    assert "git_commit" in man and isinstance(man["git_commit"], str)
    # bumping a format constant invalidates exactly the stages that declare it
    monkeypatch.setattr(layout, "BUNDLE_FORMAT", 2)
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and [f["stage"] for f in out["failing"]] == ["bundle"]
    assert "out of date with its code" in out["failing"][0]["reason"]
    rc, out, _ = run("run", "bundle", "--index", idx)
    assert rc == 2 and out["error"]["changed"] == ["code"]
    monkeypatch.setattr(layout, "BUNDLE_FORMAT", 1)
    monkeypatch.setattr(layout, "SHARD_FORMAT", 2)
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert [f["stage"] for f in out["failing"]] == ["inventory", "meta", "identity", "refs", "chunk", "benchsets"]


def test_comment_edits_to_shared_modules_keep_the_build_go(tmp_path):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    build(idx, root)
    copy = tmp_path / "src"
    shutil.copytree(SRC / "paperparse_ext", copy / "paperparse_ext",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for rel in ("index/stages.py", "index/layout.py", "corpus/bundle.py", "lit/ids.py", "lit/local.py"):
        with open(copy / "paperparse_ext" / rel, "a", encoding="utf-8") as f:
            f.write("\n# a comment added by a release\n")
    env = {**os.environ, "PYTHONPATH": str(copy)}
    p = subprocess.run([sys.executable, "-m", "paperparse_ext.index", "gate", "pilot", "--index", str(idx)],
                       capture_output=True, text=True, env=env, timeout=120)
    used = subprocess.run([sys.executable, "-c", "import paperparse_ext.index.stages as s; print(s.__file__)"],
                          capture_output=True, text=True, env=env, timeout=60).stdout.strip()
    assert used.startswith(str(copy)), used  # the edited copy is what ran
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(p.stdout)["decision"] == "GO"


# 10 -----------------------------------------------------------------------------------------------

def test_duplicate_content_prefers_ok_over_stamp_mismatch(tmp_path):
    root = tmp_path / "p"
    chandra(root, "2401.00001", sha_=sha("1"), doc=_stamped("2501.99999"))  # sorts first, but mismatched
    chandra(root, "2401.00009", sha_=sha("1"))
    idx = tmp_path / "idx"
    init(idx, root)
    run("run", "inventory", "--index", idx)
    r = _rows(idx)
    assert r["2401.00009"]["status"] == "ok" and r["2401.00009"]["keep"]
    assert r["2401.00001"]["status"] == "dup_sha" and r["2401.00001"]["reason"] == "same content as 2401.00009"


# 11 -----------------------------------------------------------------------------------------------

def test_gate_thresholds_from_index_json(tmp_path):
    roots, _ = mixed_tree(tmp_path)
    idx = tmp_path / "idx"
    init(idx, roots)
    assert json.loads((idx / "index.json").read_text())["gates"] == {}
    rc, out, _ = run("run", "inventory", "--index", idx)
    assert rc == 1  # valid_share 0.75 < 0.99
    cfg = json.loads((idx / "index.json").read_text())
    cfg["gates"] = {"valid_share": 0.7}
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = run("run", "inventory", "--index", idx)
    c = {c["name"]: c for c in out["checks"]}
    assert rc == 0 and c["valid_share"]["threshold"] == 0.7 and c["stamp_mismatch_share"]["threshold"] == 0.05


# 12 -----------------------------------------------------------------------------------------------

def test_a_stage_with_broken_imports_cannot_break_status_or_gate(tmp_path, monkeypatch):
    import paperparse_ext.index as pkg

    extra = tmp_path / "pkgext"
    extra.mkdir()
    (extra / "stage_heavy.py").write_text(textwrap.dedent("""
        import a_module_that_does_not_exist_here  # noqa: F401
        NAME = "heavy"
        ORDER = 99
        NEEDS = ["chunk"]
    """))
    monkeypatch.setattr(pkg, "__path__", [*pkg.__path__, str(extra)])
    try:
        names = [s.name for s in stages.registry(reload=True)]
        assert names[-1] == "heavy"
        root = clean_tree(tmp_path, 1)
        idx = tmp_path / "idx"
        build(idx, root)
        rc, out, _ = run("status", "--index", idx)
        assert rc == 0 and out["stages"][-1] == {**out["stages"][-1], "stage": "heavy", "status": "not run"}
        rc, out, _ = run("gate", "pilot", "--index", idx)
        assert rc == 1 and [f["stage"] for f in out["failing"]] == ["heavy"]
        (idx / "state" / "heavy.json").write_text(json.dumps({"status": "done", "gate": "pass"}))
        rc, out, _ = run("gate", "pilot", "--index", idx)
        assert rc == 1 and "cannot be loaded" in out["failing"][0]["reason"]
    finally:
        monkeypatch.undo()
        sys.modules.pop("paperparse_ext.index.stage_heavy", None)
        stages.registry(reload=True)


def test_unreadable_stage_modules_are_reported_and_no_go(tmp_path, monkeypatch, capsys):
    import paperparse_ext.index as pkg

    extra = tmp_path / "pkgext"
    extra.mkdir()
    (extra / "stage_broken.py").write_text("NAME = 'broken'\nORDER = = 5\n")
    (extra / "stage_nameless.py").write_text("ORDER = 96\nNEEDS = []\n")
    monkeypatch.setattr(pkg, "__path__", [*pkg.__path__, str(extra)])
    try:
        stages.registry(reload=True)
        err = capsys.readouterr().err
        assert "cannot read stage module stage_broken.py (SyntaxError" in err
        assert "cannot read stage module stage_nameless.py (missing NAME)" in err
        assert [e["module"] for e in stages.registry_errors()] == ["stage_broken", "stage_nameless"]
        root = clean_tree(tmp_path, 1)
        idx = tmp_path / "idx"
        build(idx, root)
        rc, out, _ = run("status", "--index", idx)
        assert rc == 0 and [e["module"] for e in out["unreadable_stages"]] == ["stage_broken", "stage_nameless"]
        rc, out, err = run("gate", "pilot", "--index", idx)
        assert rc == 1 and out["decision"] == "NO-GO"
        assert [f["stage"] for f in out["failing"]] == ["stage_broken", "stage_nameless"]
        assert out["failing"][1]["reason"] == "cannot read stage_nameless.py: missing NAME" and "NO-GO" in err
    finally:
        monkeypatch.undo()
        stages.registry(reload=True)
    assert stages.registry_errors() == []


# 13 -----------------------------------------------------------------------------------------------

def test_verify_bundle_reads_the_inventory_once(tmp_path, monkeypatch):
    root = clean_tree(tmp_path, 4)
    idx = tmp_path / "idx"
    build(idx, root, "--shard-papers", 1, stages=("inventory", "bundle"))
    calls = []
    real = stage_bundle.kept_rows
    monkeypatch.setattr(stage_bundle, "kept_rows", lambda ctx: calls.append(1) or real(ctx))
    rc, out, _ = run("verify", "--stage", "bundle", "--index", idx)
    assert rc == 0 and out["shards_ok"] == 4 and len(calls) == 1
