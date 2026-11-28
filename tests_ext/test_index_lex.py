"""PKG-20261127-172: S7 ``lex`` — bulk load from chunk shards, attributes, G-LEX checks, count
guard, variants, golden bytes."""

from __future__ import annotations

import hashlib
import json

import pytest

from index_helpers import chandra, init, run
from lex_helpers import fixture_doc, write_meta

from paperparse_ext.corpus.db import open_db
from paperparse_ext.index import layout

N = 30
# sha256 over SqliteStore.canonical_lines() of the 30-paper fixture build with metadata.
GOLDEN = {3: "10db801c643951ee90bc187a18703b0b3d2348f34423ab64a38e92660abf82d0"}
GOLDEN_NO_META = {3: "e23baf417f4f68eb93b41415cf708650c04968232e31c298f28b21c3f7242a31"}
CHECKS = ["counts_mismatched_tables", "coverage_missing", "vector_rows", "known_item_hit_at_1",
          "known_item_hit_at_10", "planner_recall_at_50", "planner_source_loss", "latency_p50_ms", "latency_p95_ms",
          "unplanned_timeout_share"]


def _tree(base, n=N):
    root = base / "parsed"
    docs = []
    for i in range(n):
        d = fixture_doc(i)
        docs.append(d)
        chandra(root / ("a" if i % 2 else "b"), f"2403.{i + 1:05d}", sha_=d["source"]["sha256"], doc=d)
    return root, docs


def _index(tmp_path, *, meta=True, shard_papers=None, name="idx"):
    root, docs = _tree(tmp_path / name)
    idx = tmp_path / name / "index"
    init(idx, root, *(["--shard-papers", shard_papers] if shard_papers else []))
    for s in ("inventory", "bundle", "chunk"):
        rc, out, err = run("run", s, "--index", idx)
        assert rc == 0, (s, out, err)
    if meta:
        write_meta(idx / "meta" / "arxiv-meta.jsonl", docs)
    return idx, docs


def _digest(db) -> str:
    s = open_db(db)
    try:
        h = hashlib.sha256()
        for line in s.canonical_lines():
            h.update(line.encode("utf-8") + b"\n")
        return h.hexdigest()
    finally:
        s.close()


def test_lex_builds_corpus_and_computes_every_check(tmp_path):
    idx, _ = _index(tmp_path)
    rc, out, err = run("run", "lex", "--index", idx)
    assert rc == 0, (out, err)
    assert [c["name"] for c in out["checks"]] == CHECKS and all(c["ok"] for c in out["checks"])
    assert all(c["value"] is not None for c in out["checks"])
    from paperparse_ext.index import stage_lex
    from paperparse_ext.index.stages import Context

    ctx = Context(layout.Layout(idx), json.loads((idx / "index.json").read_text()), stage_lex.STAGE, {})
    ctx.result = type("R", (), {"numbers": out["numbers"]})()
    adv = {c.name: getattr(c, "advisory", False) for c in stage_lex.STAGE.checks(ctx)}
    assert [k for k, v in adv.items() if not v] == CHECKS[:3]  # correctness checks block; measurements advise
    n = out["numbers"]
    assert n["counts"] == n["census"] and n["counts"]["paper"] == N and n["paper_attr_rows"] == N
    assert n["known_item"]["n"] == N and not n["known_item"]["weak"] and n["known_item"]["hit_at_1"] >= 0.95
    assert n["planner_loss"]["n"] == N and n["latency_ms"]["n"] == 2 * N and n["latency_ms"]["unplanned_n"] == 2 * N
    assert set(n["latency_ms"]["planned"]) >= {"p50", "p95"} and n["vocabulary_size"] > 0
    assert len(n["top_terms"]) == 20 and n["file_bytes"] > 0 and n["rows_per_second"] > 0
    assert n["vector_rows"] == 0 and n["warnings"] == []
    assert out["params"]["tokenizer"] == "unicode61 remove_diacritics 2"
    assert out["params"]["search_params"]["planner_budget"] == 400_000
    db = idx / "corpus.sqlite"
    assert db.is_file() and not (idx / "corpus.sqlite.tmp").exists()
    s = open_db(db)
    assert s.counts()["vector"] == 0 and s.journal_mode() == "delete" and s.has_attrs()
    s.close()
    md = (idx / "reports" / "lex.md").read_text()
    for line in ("counts equal: ok", "known-item hit@1 ≥ 0.95: ok", "planner loss: ok",
                 "latency p50 ≤ 300 ms, p95 ≤ 1500 ms: ok"):
        assert line in md, line
    assert json.loads((idx / "reports" / "lex.json").read_text())["gate"] == "pass"
    assert "wrote corpus.sqlite" in (idx / "logs" / "lex.log").read_text()
    man = json.loads((idx / "state" / "lex.json").read_text())
    assert man["shards"]["corpus.sqlite"]["n"] == n["counts"]["chunk"]
    rc, out, _ = run("verify", "--stage", "lex", "--index", idx)
    assert rc == 0 and out["shards_ok"] == 1  # opening and searching left the bytes alone
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "lex" not in [f["stage"] for f in out["failing"]]  # meta / identity are not run here
    # the operator's smoke search
    from paperparse_ext.corpus import cli
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli.main(["search", fixture_doc(4)["blocks"][1]["md"], "--corpus", str(idx), "--mode", "bm25",
                         "-k", "3"]) == 0
    assert len(json.loads(buf.getvalue())["hits"]) == 3


def test_metadata_change_makes_lex_stale(tmp_path):
    idx, docs = _index(tmp_path)
    assert run("run", "lex", "--index", idx)[0] == 0
    write_meta(idx / "meta" / "arxiv-meta.jsonl", docs, skip=3)
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and [f["stage"] for f in out["failing"] if f["stage"] not in ("meta", "identity", "refs",
                                                                      "embed", "ann", "enrich", "benchsets",
                                                                      "cards", "bench")] == ["lex"]
    rc, out, _ = run("run", "lex", "--index", idx)
    assert rc == 2 and out["error"]["changed"] == ["inputs"]


def test_without_metadata_the_known_item_check_is_weak(tmp_path):
    idx, _ = _index(tmp_path, meta=False)
    rc, out, _ = run("run", "lex", "--index", idx)
    assert rc == 0
    n = out["numbers"]
    assert n["known_item"]["weak"] and n["known_item"]["query_source"] == "parsed title"
    assert n["paper_attr_rows"] == 0 and n["meta_present"] is False and "filters unavailable" in n["warnings"][0]
    assert "weak" in (idx / "reports" / "lex.md").read_text()


def test_count_mismatch_leaves_no_corpus_and_exits_1(tmp_path):
    idx, _ = _index(tmp_path, shard_papers=10)
    (idx / "chunks" / "shard-0001.jsonl.gz").unlink()  # after the census
    (idx / "corpus.sqlite.tmp").write_bytes(b"left by a dead run")
    rc, out, err = run("run", "lex", "--index", idx)
    assert rc == 1 and out["gate"] == "fail"
    c = {c["name"]: c for c in out["checks"]}
    assert c["counts_mismatched_tables"]["value"] == 4 and not c["counts_mismatched_tables"]["ok"]
    assert c["coverage_missing"]["value"] == 10
    assert not (idx / "corpus.sqlite").exists() and not (idx / "corpus.sqlite.tmp").exists()
    assert "counts equal: FAIL" in (idx / "reports" / "lex.md").read_text()
    assert "removing leftover corpus.sqlite.tmp" in (idx / "logs" / "lex.log").read_text()


def test_variant_builds_its_own_file(tmp_path):
    idx, _ = _index(tmp_path)
    cfg = json.loads((idx / "index.json").read_text())
    cfg["lex_variants"] = {"porter": {"tokenizer": "porter unicode61 remove_diacritics 2"},
                           "bad": {"tokenizer": "trigram"}}
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, err = run("run", "lex", "--index", idx, "--variant", "porter")
    assert rc == 0, (out, err)
    assert out["stage"] == "lex.porter" and out["params"]["db"] == "corpus.porter.sqlite"
    assert (idx / "corpus.porter.sqlite").is_file() and not (idx / "corpus.sqlite").exists()
    assert (idx / "state" / "lex.porter.json").is_file() and (idx / "reports" / "lex.porter.md").is_file()
    s = open_db(idx / "corpus.porter.sqlite")
    assert s.tokenizer.startswith("porter")
    s.close()
    for v, code in (("bad", 2), ("missing", 2), ("Bad Name", 2)):
        rc, out, _ = run("run", "lex", "--index", idx, "--variant", v)
        assert rc == code and out["error"]["code"] == "usage", v
    rc, out, _ = run("run", "chunk", "--index", idx, "--variant", "porter")
    assert rc == 2 and "not in index.json chunk_variants" in out["error"]["message"]
    # variants are visible to verify and status, and checked for currency
    rc, out, _ = run("verify", "--stage", "lex.porter", "--index", idx)
    assert rc == 0 and out["shards_ok"] == 1 and out["status"] == "done"
    rc, out, _ = run("status", "--index", idx)
    row = {r["stage"]: r for r in out["stages"]}["lex.porter"]
    assert row["variant_of"] == "lex" and row["current"] is True and row["gate"] == "pass"
    cfg["lex_variants"]["porter"] = {"tokenizer": "unicode61 remove_diacritics 2 tokenchars '-_'"}
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = run("status", "--index", idx)
    row = {r["stage"]: r for r in out["stages"]}["lex.porter"]
    assert row["current"] is False and "out of date" in row["why"]
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert {"stage": "lex.porter", "warnings": [f"variant not current: {row['why']}"]} in out["warnings"]
    assert "lex.porter" not in [f["stage"] for f in out["failing"]]  # never blocks
    (idx / "corpus.porter.sqlite").write_bytes(b"changed")
    rc, out, _ = run("verify", "--stage", "lex.porter", "--index", idx)
    assert rc == 1 and out["shards_bad"][0]["shard"] == "corpus.porter.sqlite"


def test_planner_on_in_the_stage(tmp_path, monkeypatch):
    from paperparse_ext.corpus import search as search_mod
    monkeypatch.setitem(search_mod.PARAM_DEFAULTS, "planner_min_records", 0)  # auto = on at this size
    idx, _ = _index(tmp_path)
    rc, out, err = run("run", "lex", "--index", idx)
    assert rc == 0, (out, err)
    pl = out["numbers"]["planner_loss"]
    assert pl["planner_ran"] == pl["n"] == N and pl["compared_by"].startswith("text_sha256")
    assert pl["recall_at_50_mean"] is not None and 0 < pl["recall_at_50_mean"] <= 1
    assert out["numbers"]["latency_ms"]["unplanned_timeout_share"] == 0.0
    assert {c["name"]: c for c in out["checks"]}["unplanned_timeout_share"]["advisory"] is True


def test_mismatch_after_a_pass_clears_the_manifest_entry(tmp_path):
    idx, _ = _index(tmp_path, shard_papers=10)
    assert run("run", "lex", "--index", idx)[0] == 0
    assert "corpus.sqlite" in json.loads((idx / "state" / "lex.json").read_text())["shards"]
    (idx / "chunks" / "shard-0002.jsonl.gz").unlink()
    rc, out, _ = run("run", "lex", "--index", idx)
    assert rc == 1 and not (idx / "corpus.sqlite").exists()
    assert "corpus.sqlite" not in json.loads((idx / "state" / "lex.json").read_text())["shards"]
    assert len(out["numbers"]["coverage_missing_ids"]) == 10 and out["numbers"]["coverage_extra_ids"] == []


def test_golden_bytes(tmp_path):
    """The stage's output content for a fixed input. A change here is a change of output bytes."""
    msg = "output bytes changed: bump CORPUS_FORMAT or the stage's own code (then record the new digest here)"
    idx, _ = _index(tmp_path, name="g1")
    assert run("run", "lex", "--index", idx)[0] == 0
    assert _digest(idx / "corpus.sqlite") == GOLDEN.get(layout.CORPUS_FORMAT), msg
    idx2, _ = _index(tmp_path, meta=False, name="g2")
    assert run("run", "lex", "--index", idx2)[0] == 0
    assert _digest(idx2 / "corpus.sqlite") == GOLDEN_NO_META.get(layout.CORPUS_FORMAT), msg


def test_two_builds_give_identical_files(tmp_path):
    a, _ = _index(tmp_path, name="a")
    b, _ = _index(tmp_path, name="b")
    for idx in (a, b):
        assert run("run", "lex", "--index", idx)[0] == 0
    assert (a / "corpus.sqlite").read_bytes() == (b / "corpus.sqlite").read_bytes()
    ma = json.loads((a / "state" / "lex.json").read_text())["shards"]
    mb = json.loads((b / "state" / "lex.json").read_text())["shards"]
    assert ma == mb


@pytest.mark.parametrize("stage", ["lex"])
def test_stage_module_declares_literals_and_imports_lazily(stage):
    import ast
    from pathlib import Path
    src = (Path(layout.__file__).parent / f"stage_{stage}.py").read_text()
    tree = ast.parse(src)
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any("corpus" in (getattr(n, "module", "") or "") for n in top)  # corpus is imported lazily


def test_failed_measurement_warns_but_does_not_block(tmp_path):
    idx, _ = _index(tmp_path)
    cfg = json.loads((idx / "index.json").read_text())
    cfg["gates"] = {"latency_p50_ms": 0}
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, err = run("run", "lex", "--index", idx)
    assert rc == 0 and out["gate"] == "pass" and (idx / "corpus.sqlite").is_file()
    assert out["warnings"] and out["warnings"][0].startswith("latency_p50_ms ≤ 0: WARN")
