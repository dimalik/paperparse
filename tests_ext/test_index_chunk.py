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
        run("init", "--index", idx, "--parsed", root, "--workers", w, "--shard-papers", 2, "--no-rich")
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
    assert rc == 1 and out["decision"] == "NO-GO" and len(out["failing"]) == 13  # PKG-181: + bench
    for s in ("inventory", "bundle"):
        assert run("run", s, "--index", idx)[0] == 0
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and [f["stage"] for f in out["failing"]] == ["meta", "identity", "refs", "chunk", "lex", "embed", "ann",
                                                                "enrich", "benchsets", "cards", "bench"]
    for s in ("meta", "identity", "refs", "chunk", "lex", "embed", "ann", "enrich", "cards"):
        assert run_stage_offline(idx, s)[0] == 0
    assert run_stage_offline(idx, "benchsets")[0] in (0, 1)  # PKG-180: G150 cannot be complete on 3 papers
    assert run_stage_offline(idx, "bench")[0] == 0  # PKG-181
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


# --- PKG-20261127-176: rich records in the stage ---------------------------------------------------

def _cfg(idx, **kv):
    p = idx / "index.json"
    cfg = json.loads(p.read_text())
    cfg.update(kv)
    p.write_text(json.dumps(cfg))


def _citing_doc():
    from corpus_helpers import make_doc
    d = make_doc()
    for b in d["blocks"]:
        if b["id"] == "p000-b005":
            b["text"] = b["md"] = "Widgets are everywhere [1]. INTROWORD widgets matter a lot [1]."
        if b["id"] == "p001-b001":
            b["text"] = b["md"] = "The method has two parts [1]."
    d["references"] = [{"id": "r001", "text": "[1] B. Author. Gadgets of the world. arXiv:2402.00002, 2020.",
                        "block_id": "p003-b001", "page": 3},
                       {"id": "r002", "text": "[2] C. Author. Not in the corpus. arXiv:1901.00001, 2019.",
                        "block_id": "p003-b001", "page": 3}]
    return d


def _rich_tree(base, *, broken_cited=False):
    root = base / "parsed"
    chandra(root, "2402.00001", sha_=sha("1"), doc=_citing_doc())
    chandra(root, "2402.00002", sha_=sha("2"), doc=raising_doc() if broken_cited else None)
    chandra(root, "2402.00003", sha_=sha("3"))
    return root


def test_cite_context_needs_refs(tmp_path):
    idx = tmp_path / "idx"
    build(idx, _rich_tree(tmp_path), stages=("inventory", "bundle"))
    _cfg(idx, rich=True)
    rc, out, err = run("run", "chunk", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "needs" and "refs" in out["error"]["message"]
    assert "refs" in out["error"]["missing"]
    _cfg(idx, rich={"cite_context": False})  # without citation contexts refs is not needed
    rc, out, err = run("run", "chunk", "--index", idx)
    assert rc == 0, err
    assert out["numbers"]["records_by_kind"]["section"] > 0 and "cite_context" not in out["numbers"]["records_by_kind"]
    _cfg(idx, rich={"cite_context": "yes"})
    rc, out, _ = run("run", "chunk", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "usage" and "rich.cite_context" in out["error"]["message"]


def test_rich_build_census_cite_shards_and_lex_counts(tmp_path):
    idx = tmp_path / "idx"
    init(idx, _rich_tree(tmp_path))
    _cfg(idx, rich=True)
    res = {}
    for s in ("inventory", "bundle", "meta", "identity", "refs", "chunk", "lex"):
        rc, res[s], err = run_stage_offline(idx, s)
        assert rc == 0, (s, res[s], err)
    out = res["chunk"]
    n = out["numbers"]
    assert out["checks"][0] == {"name": "refs_lines_missing", "value": 0, "threshold": 0, "op": "==", "ok": True,
                                "advisory": False}
    by = n["records_by_kind"]
    assert list(by) == ["paper", "passage", "table", "equation", "figure", "section", "cite_context", "table_row"]
    assert by["cite_context"] == 2 and n["cited_papers"] == 1 and n["cite_context_dropped"] == 0
    assert by["table_row"] == 3 * 40 and n["records_total"] == sum(by.values())
    assert n["projected"]["dense_rows_by_kind"] == by and n["mention_context"]["tables"] == 3
    assert out["params"]["rich"] == {"section": True, "mention_context": True, "cite_context": True, "table_row": True,
                                     "text_forms": True, "row_max_per_table": 200, "context_chars": 600}
    man = json.loads((idx / "state" / "chunk.json").read_text())
    assert sorted(man["shards"]) == ["cite-shard-0000", "shard-0000"] and man["shards"]["cite-shard-0000"]["n"] == 2
    cites = _shard_lines(idx, "cite-shard-0000")
    assert [c["citing_paper_id"] for c in cites] == [sha("1")[:16]]
    recs = cites[0]["chunks"]
    assert {c["paper_id"] for c in recs} == {sha("2")[:16]} and {c["kind"] for c in recs} == {"cite_context"}
    assert recs[0]["body"] == "Widgets are everywhere [1]. INTROWORD widgets matter a lot [1]."
    assert all("cite_contexts" not in line for line in _shard_lines(idx))
    md = (idx / "reports" / "chunk.md").read_text()
    for line in ("census section:", "census cite_context: 2", "census table_row: 120",
                 "projected dense rows per kind:", "table_row total 120"):
        assert line in md, line
    tsv = (idx / "reports" / "sample-papers.tsv").read_text().splitlines()[0].split("\t")
    assert tsv[-3:] == ["n_section", "n_cite_context", "n_table_row"]
    lx = res["lex"]["numbers"]
    assert lx["counts"] == lx["census"] and lx["counts"]["cite_fts"] == 2 and lx["counts"]["row_fts"] == 120
    assert lx["counts"]["chunk_fts"] == n["records_total"] - 122 and lx["cite_context_dropped"] == 0
    rc, v, _ = run("verify", "--index", idx, "--stage", "chunk")
    assert rc == 0 and v["shards_ok"] == 2
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.corpus.search import fts_query
    s = open_db(idx / "corpus.sqlite")
    hits = s.context_search(fts_query("INTROWORD"), limit=5)
    assert [h["paper_id"] for h in hits] == [sha("2")[:16]] and hits[0]["meta"]["citing_paper_id"] == sha("1")[:16]
    assert s.context_search(fts_query("INTROWORD"), limit=5, exclude_citing=sha("1")[:16]) == []
    s.close()
    # the refs shards are an input: a changed refs output makes chunk out of date
    assert run("run", "refs", "--index", idx, "--redo")[0] == 0
    ok, why = __import__("paperparse_ext.index.stages", fromlist=["x"]).stage_current(
        __import__("paperparse_ext.index.layout", fromlist=["x"]).Layout(idx), json.loads((idx / "index.json").read_text()),
        "chunk")
    assert ok  # same refs bytes: still current
    _cfg(idx, rich={"table_row": False})
    rc, out, _ = run("run", "chunk", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "inputs_changed"  # the effective rich config is an input


def test_context_of_a_cited_chunk_error_is_dropped_and_counted(tmp_path):
    idx = tmp_path / "idx"
    init(idx, _rich_tree(tmp_path, broken_cited=True))
    _cfg(idx, rich=True, gates={"error_share": 0.5})
    for s in ("inventory", "bundle", "meta", "identity", "refs", "chunk", "lex"):
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err)
        if s == "chunk":
            n = out["numbers"]
            assert n["errors"] == 1 and n["cite_context_written"] == 2 and n["cite_context_dropped"] == 2
            assert n["records_by_kind"]["cite_context"] == 0
    assert out["numbers"]["counts"]["cite_fts"] == 0 and out["numbers"]["cite_context_dropped"] == 2


def test_rich_runs_are_byte_identical_across_workers(tmp_path):
    root = _rich_tree(tmp_path)
    for i in range(4):
        chandra(root, f"2402.0001{i}", sha_=sha("456789"[i]))
    a, b = tmp_path / "a", tmp_path / "b"
    for idx, w in ((a, "1"), (b, "3")):
        run("init", "--index", idx, "--parsed", root, "--workers", w, "--shard-papers", 2, "--no-rich")
        _cfg(idx, rich=True)
        for s in ("inventory", "bundle", "meta", "identity", "refs", "chunk"):
            rc, out, err = run_stage_offline(idx, s)
            assert rc == 0, (s, out, err)
    names = sorted(p.name for p in (a / "chunks").iterdir())
    assert "cite-shard-0000.jsonl.gz" in names and "shard-0003.jsonl.gz" in names
    for name in names:
        assert (a / "chunks" / name).read_bytes() == (b / "chunks" / name).read_bytes(), name
    assert (json.loads((a / "state" / "chunk.json").read_text())["shards"]
            == json.loads((b / "state" / "chunk.json").read_text())["shards"])


def test_chunk_variant_writes_its_own_set(tmp_path):
    root = clean_tree(tmp_path, 3)
    idx = tmp_path / "idx"
    build(idx, root, stages=("inventory", "bundle", "chunk"))
    _cfg(idx, chunk_variants={"small": {"max_tokens": 200, "overlap": 0.15}, "bad": {"max_tokens": 5}})
    rc, out, err = run("run", "chunk", "--index", idx, "--variant", "small")
    assert rc == 0, err
    assert out["stage"] == "chunk.small" and out["params"]["chunking"] == {"max_tokens": 200, "split_tokens": 1200,
                                                                          "overlap": 0.15}
    assert out["params"]["chunk_dir"] == "chunks.small"
    small = [json.loads(x) for x in gzip.open(idx / "chunks.small" / "shard-0000.jsonl.gz", "rt")]
    base = _shard_lines(idx)
    n_small = sum(1 for c in small[0]["chunks"] if c["kind"] == "passage")
    n_base = sum(1 for c in base[0]["chunks"] if c["kind"] == "passage")
    assert n_small > n_base and any("overlap_chars" in c["meta"] for c in small[0]["chunks"])
    assert (idx / "reports" / "sample-papers.small.tsv").is_file() and (idx / "state" / "chunk.small.json").is_file()
    rc, v, _ = run("verify", "--index", idx, "--stage", "chunk.small")
    assert rc == 0 and v["shards_ok"] == 1
    rc, st, _ = run("status", "--index", idx)
    assert any(r["stage"] == "chunk.small" and r.get("variant_of") == "chunk" for r in st["stages"])
    for v_, msg in (("bad", "max_tokens"), ("nope", "not in index.json chunk_variants"), ("Bad Name", "bad variant")):
        rc, out, _ = run("run", "chunk", "--index", idx, "--variant", v_)
        assert rc == 2 and msg in out["error"]["message"], v_
    assert _shard_lines(idx) == base  # the base set is untouched


# --- PKG-176 review fixes -------------------------------------------------------------------------

def _rich_index(tmp_path, *, broken_cited=False, stages=("inventory", "bundle", "meta", "identity", "refs", "chunk")):
    idx = tmp_path / "idx"
    init(idx, _rich_tree(tmp_path, broken_cited=broken_cited), rich=True)
    if broken_cited:
        _cfg(idx, gates={"error_share": 0.5})
    for s in stages:
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err)
    return idx


def _current(idx, name):
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import stage_current
    return stage_current(Layout(idx), json.loads((idx / "index.json").read_text()), name)


def _touch_cite_shard(idx, fill="0"):
    man_p = idx / "state" / "chunk.json"
    man = json.loads(man_p.read_text())
    man["shards"]["cite-shard-0000"]["sha256"] = fill * 64  # as if chunk had written other contexts
    man_p.write_text(json.dumps(man))


def test_init_turns_rich_on_unless_no_rich(tmp_path):
    root = clean_tree(tmp_path, 1)
    assert run("init", "--index", tmp_path / "a", "--parsed", root)[1]["config"]["rich"] is True
    assert run("init", "--index", tmp_path / "b", "--parsed", root, "--no-rich")[1]["config"]["rich"] is False


def test_embed_reads_cite_shards_only_when_selected(tmp_path):
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stage_embed import STAGE as EMBED
    from paperparse_ext.index.stages import load_manifest
    idx = _rich_index(tmp_path)
    rc, out, err = run_stage_offline(idx, "embed")
    assert rc == 0, err
    name = out["stage"]
    assert sorted(load_manifest(Layout(idx), name)["shards"]) == ["shard-0000"]
    _touch_cite_shard(idx)
    assert _current(idx, name) == (True, "")  # default dense_kinds: the cite shard is no input
    _cfg(idx, dense_kinds=["paper", "passage", "cite_context"])
    rc, out, err = run_stage_offline(idx, "embed", "--model", "qwen3-embedding-0.6b", "--endpoint",
                                     "http://fake-embed/v1", "--redo")
    assert rc == 0, err
    assert sorted(load_manifest(Layout(idx), name)["shards"]) == ["cite-shard-0000", "shard-0000"]
    assert load_manifest(Layout(idx), name)["shards"]["cite-shard-0000"]["n"] == 2
    _touch_cite_shard(idx, "1")
    ok, why = _current(idx, name)
    assert not ok and "out of date" in why  # selected: the cite shard is an input
    assert EMBED  # imported lazily above: the module loads without the endpoint


def test_embed_skips_contexts_of_unloadable_papers(tmp_path):
    idx = _rich_index(tmp_path, broken_cited=True)
    _cfg(idx, dense_kinds=["paper", "cite_context"])
    rc, out, err = run_stage_offline(idx, "embed")
    assert rc == 0 and out["gate"] == "pass", (out, err)
    assert out["numbers"]["vectors"] == 2  # two papers chunked; the 2 contexts about the broken one: skipped


def test_hdr_ctx_falls_back_to_hdr(tmp_path):
    from paperparse_ext.index.stage_embed import _text
    assert _text({"text_embed": "T\nbody"}, "hdr_ctx") == "T\nbody"
    assert _text({"text_embed": "T", "text_forms": {"hdr_ctx": "T\nMentioned: x"}}, "hdr_ctx") == "T\nMentioned: x"
    assert _text({"text_embed": "T", "text_forms": {}}, "nohdr") == ""
    idx = _rich_index(tmp_path)
    counts = {}
    for form in ("hdr", "hdr_ctx"):
        rc, out, err = run_stage_offline(idx, "embed", "--model", "qwen3-embedding-0.6b", "--endpoint",
                                         "http://fake-embed/v1", "--text-form", form)
        assert rc == 0, err
        counts[form] = out["numbers"]["vectors"]
    assert counts["hdr_ctx"] == counts["hdr"] > 0  # a complete set, comparable to hdr


def test_stale_refs_stops_lex_and_embed_by_name(tmp_path):
    idx = _rich_index(tmp_path)
    p = idx / "state" / "refs.json"
    man = json.loads(p.read_text())
    man["inputs_sha256"] = "0" * 64  # refs out of date
    p.write_text(json.dumps(man))
    for stage in ("lex", "embed"):
        rc, out, err = run_stage_offline(idx, stage)
        assert rc == 2 and out["error"]["code"] == "stale" and out["error"]["stale"] == "refs", (stage, out)
        assert "refs is out of date" in out["error"]["message"]
    man["inputs_sha256"], man["gate"] = "x", "fail"
    p.write_text(json.dumps(man))
    rc, out, _ = run_stage_offline(idx, "lex")
    assert rc == 2 and out["error"]["code"] == "needs" and out["error"]["missing"] == ["refs"]
    _cfg(idx, rich={"cite_context": False})  # without citation contexts refs is no longer needed upstream
    from paperparse_ext.index import stages
    from paperparse_ext.index.layout import Layout
    assert "refs" not in stages.upstream(json.loads((idx / "index.json").read_text()), stages.get_stage("lex"))
    assert Layout(idx)


def test_table_size_error_is_a_per_paper_error(tmp_path):
    from corpus_helpers import make_doc
    d = make_doc()
    d["tables"][0]["html"] = '<table><tr><td rowspan="3000" colspan="3000">1</td></tr></table>'
    root = tmp_path / "parsed"
    chandra(root, "2402.00001", sha_=sha("1"), doc=d)
    chandra(root, "2402.00002", sha_=sha("2"))
    idx = tmp_path / "idx"
    init(idx, root)
    _cfg(idx, rich={"cite_context": False}, gates={"error_share": 0.5})
    for s in ("inventory", "bundle", "chunk"):
        rc, out, err = run(*("run", s, "--index", idx))
        assert rc == 0, (s, out, err)
    errs = [json.loads(x) for x in (idx / "chunks" / "errors.jsonl").read_text().splitlines()]
    assert [e["paper_id"] for e in errs] == [sha("1")[:16]] and "200000 cells" in errs[0]["message"]
    assert out["numbers"]["papers"] == 1 and out["numbers"]["table_header"]["thead"] + \
        out["numbers"]["table_header"]["inferred"] + out["numbers"]["table_header"]["separator"] >= 1
