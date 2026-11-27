"""PKG-20261127-170: S6 chunk — equals chunk_paper, errors, resume, code-hash guard, census, determinism."""

from __future__ import annotations

import gzip
import json
import shutil
import tarfile

from index_helpers import build, chandra, clean_tree, init, raising_doc, run, run_stage_offline, sha

from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.index import stage_chunk


def _shard_lines(idx, name="shard-0000"):
    with gzip.open(idx / "chunks" / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def test_chunk_equals_chunk_paper_and_census(tmp_path):
    root = clean_tree(tmp_path, 4)
    idx = tmp_path / "idx"
    res = build(idx, root)
    out = res["chunk"]
    assert out["gate"] == "pass" and [c["ok"] for c in out["checks"]] == [True] * 5
    assert [c["name"] for c in out["checks"]] == ["error_share", "zero_passage_share", "empty_title_share",
                                                  "empty_abstract_share", "coverage_missing"]
    assert out["params"]["equation_dense"] == {"value": "all", "status": "unused"}
    lines = _shard_lines(idx)
    inv = [json.loads(x) for x in (idx / "inventory.jsonl").read_text().splitlines()]
    assert len(lines) == 4
    for r, got in zip(inv, lines):
        with open(r["json"], encoding="utf-8") as f:
            assert got == chunk_paper(json.load(f))
    n = out["numbers"]
    one = lines[0]["stats"]
    assert n["papers"] == 4 and n["errors"] == 0 and n["error_share"] == 0.0
    assert n["records_total"] == 4 * len(lines[0]["chunks"])
    assert n["records_by_kind"] == {k: 4 * one[k] for k in ("paper", "passage", "table", "equation", "figure")}
    assert n["references"] == 4 and n["equation_share"] == round(one["equation"] / len(lines[0]["chunks"]), 6)
    assert n["tokens_total"] == 4 * sum(c["n_tokens_est"] for c in lines[0]["chunks"])
    assert n["records_per_paper"]["p50"] == len(lines[0]["chunks"]) == n["records_per_paper"]["max"]
    assert n["body_bytes"] == 4 * sum(len(c["body"].encode()) for c in lines[0]["chunks"])
    assert n["projected"]["vectors_bytes"] == n["records_total"] * 2048
    assert n["projected"]["sqlite_bytes"] == int(3.2 * n["body_bytes"])
    assert out["params"]["shard_papers"] == 1000 and len(out["params"]["chunker_sha256"]) == 64
    tsv = (idx / "reports" / "sample-papers.tsv").read_text().splitlines()
    assert tsv[0].split("\t")[:4] == ["arxiv_id", "paper_id", "title", "first_passage"] and len(tsv) == 5
    assert all(row.split("\t")[2] == "Synthetic Paper on Widgets" for row in tsv[1:])
    md = (idx / "reports" / "chunk.md").read_text()
    assert "error_share ≤ 0.005: ok" in md and "census: papers 4; records total" in md
    assert (idx / "chunks" / "errors.jsonl").read_text() == ""


def test_raising_paper_goes_to_errors_and_gate_fails(tmp_path):
    root = clean_tree(tmp_path, 4)
    chandra(root, "2402.00090", sha_=sha("9"), doc=raising_doc())
    idx = tmp_path / "idx"
    init(idx, root)
    assert run("run", "inventory", "--index", idx)[0] == 0
    assert run("run", "bundle", "--index", idx)[0] == 0
    rc, out, err = run("run", "chunk", "--index", idx)
    assert rc == 1, err
    errs = [json.loads(x) for x in (idx / "chunks" / "errors.jsonl").read_text().splitlines()]
    assert len(errs) == 1 and errs[0]["paper_id"] == sha("9")[:16] and errs[0]["error_type"] == "KeyError"
    assert errs[0]["id"] == "2402.00090"
    c = {c["name"]: c for c in out["checks"]}
    assert c["error_share"]["value"] == 0.2 and not c["error_share"]["ok"] and out["gate"] == "fail"
    assert len(_shard_lines(idx)) == 4 and out["numbers"]["papers"] == 4
    man = json.loads((idx / "state" / "chunk.json").read_text())
    assert man["status"] == "done" and man["gate"] == "fail" and man["errors_file"] == "chunks/errors.jsonl"
    rc, out, err = run("gate", "pilot", "--index", idx)
    assert rc == 1 and out["decision"] == "NO-GO" and "NO-GO" in err
    ch = next(f for f in out["failing"] if f["stage"] == "chunk")  # meta / identity were not run here
    assert ch["failed_checks"][0]["name"] == "error_share"


def test_error_share_threshold():
    from paperparse_ext.index.stages import Check
    assert Check("error_share", 0.005, stage_chunk.MAX_ERROR_SHARE, "<=").ok
    assert not Check("error_share", 0.0051, stage_chunk.MAX_ERROR_SHARE, "<=").ok
    n = stage_chunk.census([{"papers": 199, "errors": 1, "records_by_kind": {}, "tokens_by_kind": {},
                             "records_per_paper": [1] * 199}], 200)
    assert n["error_share"] == 0.005


def test_interrupted_run_resumes_without_rewriting_finished_shards(tmp_path, monkeypatch):
    root = clean_tree(tmp_path, 4)
    idx = tmp_path / "idx"
    build(idx, root, "--shard-papers", 2, stages=("inventory", "bundle"))
    real = stage_chunk._finish_gz

    def dies_on_second(shard):
        if "shard-0001" in shard.path.name:
            raise RuntimeError("simulated kill")
        real(shard)

    monkeypatch.setattr(stage_chunk, "_finish_gz", dies_on_second)
    rc, out, _ = run("run", "chunk", "--index", idx)
    assert rc == 1 and out["error"]["code"] == "stage_failed"
    man = json.loads((idx / "state" / "chunk.json").read_text())
    assert man["status"] == "failed" and sorted(man["shards"]) == ["shard-0000"]
    assert not (idx / ".lock").exists()
    first = (idx / "chunks" / "shard-0000.jsonl.gz").stat()
    assert not (idx / "chunks" / "shard-0001.jsonl.gz").exists()
    assert not [p for p in (idx / "chunks").iterdir() if ".tmp-" in p.name]  # partial file removed

    monkeypatch.setattr(stage_chunk, "_finish_gz", real)
    calls = []
    orig_shard = stage_chunk.chunk_shard
    monkeypatch.setattr(stage_chunk, "chunk_shard", lambda a: calls.append(a[0]) or orig_shard(a))
    rc, out, err = run("run", "chunk", "--index", idx)
    assert rc == 0, err
    assert calls == ["shard-0001"]
    again = (idx / "chunks" / "shard-0000.jsonl.gz").stat()
    assert (again.st_ino, again.st_mtime_ns) == (first.st_ino, first.st_mtime_ns)
    assert out["numbers"]["papers"] == 4
    rc, out, _ = run("verify", "--index", idx, "--stage", "chunk")
    assert rc == 0 and out["shards_ok"] == 2
    (idx / "chunks" / "shard-0001.jsonl.gz").write_bytes(b"tampered")
    rc, out, _ = run("verify", "--index", idx, "--stage", "chunk")
    assert rc == 1 and out["shards_bad"][0]["shard"] == "shard-0001"


def test_changed_chunker_needs_redo(tmp_path, monkeypatch):
    root = clean_tree(tmp_path, 2)
    idx = tmp_path / "idx"
    build(idx, root)
    changed = tmp_path / "chunker.py"
    shutil.copyfile(stage_chunk.CHUNKER_PATH, changed)
    with open(changed, "a") as f:
        f.write("\n# changed\n")
    monkeypatch.setattr(stage_chunk, "CHUNKER_PATH", changed)
    rc, out, err = run("run", "chunk", "--index", idx)
    assert rc == 2 and out["error"]["message"] == "inputs changed; run with --redo" and "--redo" in err
    assert out["error"]["changed"] == ["code"]
    rc, out, err = run("run", "chunk", "--index", idx, "--redo")
    assert rc == 0, err
    rc, out, _ = run("run", "chunk", "--index", idx)
    assert rc == 0


def test_changed_upstream_output_needs_redo(tmp_path):
    root = clean_tree(tmp_path, 3)
    idx = tmp_path / "idx"
    build(idx, root)
    assert run("run", "inventory", "--index", idx, "--redo")[0] == 0  # same input: same rows, same hashes
    assert run("run", "bundle", "--index", idx)[0] == 0
    assert run("run", "chunk", "--index", idx)[0] == 0
    chandra(root, "2402.00099", sha_=sha("f"))
    assert run("run", "inventory", "--index", idx, "--redo")[0] == 0
    rc, out, _ = run("run", "bundle", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "inputs_changed" and out["error"]["changed"] == ["inputs"]
    assert run("run", "bundle", "--index", idx, "--redo")[0] == 0
    rc, out, _ = run("run", "chunk", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "inputs_changed"
    rc, out, _ = run("run", "chunk", "--index", idx, "--redo")
    assert rc == 0 and out["numbers"]["papers"] == 4


def test_two_full_runs_are_byte_identical(tmp_path):
    root = clean_tree(tmp_path, 5)
    chandra(root, "2402.00090", sha_=sha("9"), doc=raising_doc())
    a, b = tmp_path / "a", tmp_path / "b"
    for idx, w in ((a, "1"), (b, "3")):
        run("init", "--index", idx, "--parsed", root, "--workers", w, "--shard-papers", 2)
        for s in ("inventory", "bundle", "chunk"):
            rc, out, err = run("run", s, "--index", idx)
            assert rc in (0, 1), err
    for rel in ("inventory.jsonl", "ids.txt", "chunks/shard-0000.jsonl.gz", "chunks/shard-0001.jsonl.gz",
                "chunks/shard-0002.jsonl.gz", "chunks/errors.jsonl", "chunks/shard-0001.stats.json",
                "reports/sample-papers.tsv"):
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    for pid in json.loads((a / "state" / "bundle.json").read_text())["shards"]:
        assert pid.startswith("bundle-")
    assert (json.loads((a / "state" / "chunk.json").read_text())["shards"]
            == json.loads((b / "state" / "chunk.json").read_text())["shards"])


def test_gate_pilot_and_report_tar(tmp_path):
    root = clean_tree(tmp_path, 4)
    idx = tmp_path / "idx"
    init(idx, root, "--sample", 3)
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and out["decision"] == "NO-GO" and len(out["failing"]) == 8
    for s in ("inventory", "bundle"):
        assert run("run", s, "--index", idx)[0] == 0
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and [f["stage"] for f in out["failing"]] == ["meta", "identity", "refs", "chunk", "lex", "embed"]
    for s in ("meta", "identity", "refs", "chunk", "lex", "embed"):
        assert run_stage_offline(idx, s)[0] == 0
    rc, out, err = run("gate", "pilot", "--index", idx)
    assert rc == 0 and out["decision"] == "GO" and err.strip().endswith("GO")
    rc, out, _ = run("status", "--index", idx)
    st = {s["stage"]: s for s in out["stages"]}
    assert st["chunk"]["status"] == "done" and st["chunk"]["gate"] == "pass" and st["chunk"]["shards_done"] == 1
    assert st["chunk"]["shards_total"] == 1 and st["chunk"]["seconds"] is not None
    rc, out, _ = run("report", "--index", idx)
    assert rc == 0 and set(out["reports"]) >= {"inventory", "bundle", "chunk"}
    rc, out, _ = run("report", "--tar", "--index", idx)
    assert rc == 0 and out["tar"].endswith("reports-pilot-3.tar.gz") and out["bytes"] < 2_000_000
    with tarfile.open(out["tar"]) as t:
        names = t.getnames()
    assert "reports-pilot-3/index.json" in names and "reports-pilot-3/reports/chunk.md" in names
    assert "reports-pilot-3/state/chunk.json" in names and "reports-pilot-3/logs/chunk.log" in names
    assert "reports-pilot-3/reports/sample-papers.tsv" in names
    assert not any("/papers/" in n or "/chunks/" in n for n in names)
