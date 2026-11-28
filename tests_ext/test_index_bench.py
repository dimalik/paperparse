"""PKG-20261127-181: the ``bench`` stage — runs with every published set and QS-U absent (exit 0, named as
skipped), judges through a fake local LLM, writes the gate table first, the audit sheets and the regression
pack; exit 5 when the judge server is down."""

from __future__ import annotations

import json

import pytest

from bench_helpers import bench_index, copy
from index_helpers import run, run_stage_offline


@pytest.fixture
def idx(tmp_path_factory, tmp_path):
    return copy(bench_index(tmp_path_factory), tmp_path / "idx")


def test_stage_runs_without_published_sets_or_qs_u(idx):
    rc, out, err = run("run", "bench", "--index", idx)
    assert rc == 0, (out, err[-3000:])
    assert out["gate"] == "pass"
    md = (idx / "reports" / "bench.md").read_text()
    head = md.split("\n")
    assert head[0].startswith("# Stage `bench`") and "## Gates (unreviewed)" in head[4]
    for gate in ("G0", "G1", "G2", "G4", "G-ANN2", "G-RR"):
        assert f"| {gate} |" in md
    table = md.split("## Gates (unreviewed)", 1)[1].lstrip("\n").split("\n\n", 1)[0].splitlines()[2:]
    assert len(table) >= 18 and all(line.count("| unreviewed |") == 1 for line in table)
    for name in ("qs-u", "qs-l", "qs-q", "qs-s"):
        assert f"| {name} | 0 | skipped | absent (no queries) |" in md
    n = out["numbers"]
    assert n["skipped_sets"]["qs-u"] == "absent (no queries)" and "qs-c" in n["sets"]
    assert any("step 2 skipped: no vector set" in x for x in n["ladder"]["2"]["notes"])
    st = json.loads((idx / "bench" / "ladder.json").read_text())
    assert [v["name"] for v in st["steps"]["1"]["variants"]] == ["bm25-raw", "bm25", "bm25@paper"]
    assert (idx / "bench" / "runs" / "bm25.jsonl").is_file()
    assert (idx / "bench" / "regress" / "queries.jsonl").is_file() and (idx / "bench" / "regress" / "variants.json").is_file()
    assert (idx / "reports" / "bench-ladder.json").is_file()
    c = {x["name"]: x for x in out["checks"]}
    assert c["run_lines_unaccounted"]["ok"] and c["run_lines_unaccounted"]["value"] == 0
    rc, v, _ = run("verify", "--index", idx, "--stage", "bench")  # every run file and book is hashed
    assert rc == 0 and v["shards_ok"] >= 10 and not v["shards_bad"]
    with (idx / "bench" / "runs" / "bm25.jsonl").open("a") as f:
        f.write("{}\n")
    rc, v, _ = run("verify", "--index", idx, "--stage", "bench")
    assert rc == 1 and [b["shard"] for b in v["shards_bad"]] == ["bench/runs/bm25.jsonl"]
    lines = (idx / "bench" / "runs" / "bm25.jsonl").read_text().splitlines()[:-1]
    (idx / "bench" / "runs" / "bm25.jsonl").write_text("\n".join(lines) + "\n")
    # a second run resumes: no new lines
    before = (idx / "bench" / "runs" / "bm25.jsonl").read_text()
    assert run("run", "bench", "--index", idx, "--steps", "1")[0] == 0
    assert (idx / "bench" / "runs" / "bm25.jsonl").read_text() == before


def test_judge_step_with_a_fake_local_llm_and_audit_sheets(idx, monkeypatch):
    from paperparse_ext.findbench import judge
    calls = []

    def fake(body, url=judge.QWEN_URL, timeout=120):
        calls.append(url)
        if body.get("max_tokens") == 1:
            return {"choices": [{"message": {"content": "ok"}}]}
        g = 2 if "widget" in body["messages"][0]["content"].split("Record", 1)[1][:400].lower() else 0
        return {"choices": [{"message": {"content": json.dumps({"grade": g})}}]}

    monkeypatch.setattr(judge, "http_transport", fake)
    assert run("run", "bench", "--index", idx, "--steps", "1")[0] == 0
    rc, out, err = run("run", "bench", "--index", idx, "--steps", "judge,report", "--endpoint", "http://127.0.0.1:9931/v1",
                       "--endpoint", "http://127.0.0.1:9932/v1")
    assert rc == 0, (out, err[-3000:])
    j = out["numbers"]["judge"]
    assert j["judged"] > 0 and j["errors"] == 0 and j["endpoints"] == 2
    assert {u for u in calls if u.endswith("/chat/completions")} >= {"http://127.0.0.1:9931/v1/chat/completions"}
    lines = (idx / "bench" / "judgments.jsonl").read_text().splitlines()
    assert len(lines) == j["judged"]
    gdir = idx / "bench" / "gold"
    pools = (gdir / "audit-pools.tsv").read_text().splitlines()
    agree = (gdir / "agreement.tsv").read_text().splitlines()
    assert pools[0].split("\t") == ["qid", "query_sha256", "chunk_id", "query", "text", "human_grade"]
    assert 1 < len(agree) <= 31
    # a filled sheet is never overwritten
    filled = agree[:1] + [agree[1].rstrip("\t") + "\t2" if agree[1].endswith("\t") else agree[1]] + agree[2:]
    (gdir / "agreement.tsv").write_text("\n".join(filled) + "\n")
    assert run("run", "bench", "--index", idx, "--steps", "report")[0] == 0
    assert (gdir / "agreement.tsv").read_text() == "\n".join(filled) + "\n"
    assert (gdir / "agreement.new.tsv").is_file()


def test_judge_server_down_is_exit_5(idx):
    assert run("run", "bench", "--index", idx, "--steps", "1")[0] == 0
    rc, out, err = run("run", "bench", "--index", idx, "--steps", "judge", "--endpoint", "http://127.0.0.1:9/v1")
    assert rc == 5 and out["error"]["code"] == "service"


def test_qvecs_refuses_a_hosted_arm_and_needs_a_model(idx):
    rc, out, _ = run("run", "bench", "--index", idx, "--steps", "qvecs")
    assert rc == 2 and "--model" in out["error"]["message"]
    rc, out, _ = run("run", "bench", "--index", idx, "--steps", "qvecs", "--model", "openai/text-embedding-3-small@1024")
    assert rc == 2 and "hosted arm" in out["error"]["message"]


def test_split_json_gives_held_out_numbers_in_the_summary(idx):
    assert run("run", "bench", "--index", idx, "--steps", "1")[0] == 0
    md0 = run("run", "bench", "--index", idx, "--steps", "report")[1]
    assert md0["gate"] == "pass"
    assert "No `bench/sets/split.json`" in (idx / "reports" / "bench.md").read_text()
    preview = json.loads((idx / "bench" / "sets" / "split-preview.json").read_text())
    (idx / "bench" / "sets" / "split.json").write_text(json.dumps(preview))  # what PKG-186 writes
    # the split is an input of benchsets (its prior), and the sets are an input of bench: both rerun
    assert run("run", "bench", "--index", idx, "--steps", "report")[0] == 2
    assert run_stage_offline(idx, "benchsets", "--redo")[0] in (0, 1)
    rc, out, _ = run("run", "bench", "--index", idx, "--steps", "report")
    assert rc == 2 and out["error"]["code"] == "inputs_changed"
    before = (idx / "bench" / "runs" / "bm25.jsonl").read_bytes()
    assert run("run", "bench", "--index", idx, "--steps", "1,report", "--redo")[0] == 0
    assert (idx / "bench" / "runs" / "bm25.jsonl").read_bytes() == before  # same sets: every line reused
    md = (idx / "reports" / "bench.md").read_text()
    assert "## Summary: held-out numbers (unreviewed)" in md and "| bm25 |" in md.split("## Summary", 1)[1]
    rep = json.loads((idx / "reports" / "bench-ladder.json").read_text())
    assert rep["split"] == "bench/sets/split.json" and "tuning" in rep["held_out"]


def test_judge_workers_retire_requeue_and_stop(tmp_path):
    from paperparse_ext.findbench import judge as J
    from paperparse_ext.corpus.db import open_db
    from ann_helpers import records, write_db
    recs = records(30, rows_per_paper=10)
    store = write_db(tmp_path / "c.sqlite", recs)
    pool = [{"qid": f"q{i}", "chunk_id": r["chunk_id"], "query": f"query {i}"} for i, r in enumerate(recs)]

    class Fake:
        takes_url = True

        def __init__(self, bad=(), msg=None):
            self.bad, self.msg, self.calls = set(bad), msg, []

        def __call__(self, body, url):
            self.calls.append(url)
            if url in self.bad or self.msg:
                raise OSError(self.msg or f"down {len(self.calls)}")
            return {"model": "Qwen/Qwen3.8-27B", "choices": [{"message": {"content": json.dumps({"grade": 1})}}]}

    f = Fake(bad={"http://a"})
    out = tmp_path / "j.jsonl"
    res = J.judge_pool(pool, store, out, endpoints=["http://a", "http://b"], transport=f)
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert res["judged"] == 30 and res["retired"] == ["http://a"] and res["failed_items"] == 0
    assert {x["endpoint"] for x in lines} == {"http://b"} and {x["judge"] for x in lines} == {"Qwen/Qwen3.8-27B"}
    assert f.calls.count("http://a") == J.RETIRE_AFTER
    # same prompt: reused; another prompt: asked again
    assert J.judge_pool(pool, store, out, endpoints=["http://b"], transport=f)["judged"] == 0
    assert J.judge_pool(pool[:3], store, out, endpoints=["http://b"], transport=f,
                        prompt=J.JUDGE_PROMPT + "\nBe strict.")["judged"] == 3
    # every answer the same error: a configuration problem
    with pytest.raises(J.JudgeSystematic):
        J.judge_pool(pool, store, tmp_path / "k.jsonl", endpoints=["http://b"], transport=Fake(msg="HTTP 400"))
    # every worker retired with pairs left: the servers are down
    with pytest.raises(J.JudgeDown):
        J.judge_pool(pool, store, tmp_path / "m.jsonl", endpoints=["http://a", "http://c"],
                     transport=Fake(bad={"http://a", "http://c"}))
    store.close()
    del open_db


def test_endpoint_kinds_must_not_mix(idx):
    rc, out, _ = run("run", "bench", "--index", idx, "--steps", "judge,10", "--endpoint", "http://127.0.0.1:1/v1",
                     "--rerank-profile", "rerank-qwen3-4b")
    assert rc == 2 and "ambiguous" in out["error"]["message"]


def test_verify_covers_every_ladder_file(idx):
    from paperparse_ext.findbench.run import QvecCache
    import numpy as np
    QvecCache(idx / "bench" / "sets" / "qvecs").add("qwen3-embedding-0.6b", {"k": np.ones(1024, np.float32)})
    assert run("run", "bench", "--index", idx, "--steps", "1,report")[0] == 0
    man = json.loads((idx / "state" / "bench.json").read_text())["shards"]
    for rel in ("bench/sets/qvecs/qwen3-embedding-0.6b.npy", "bench/regress/queries.jsonl", "bench/gold/agreement.tsv",
                "bench/ladder.json", "bench/runs/bm25.jsonl"):
        assert rel in man, rel
    (idx / "bench" / "regress" / "queries.jsonl").write_text("")
    rc, v, _ = run("verify", "--index", idx, "--stage", "bench")
    assert rc == 1 and [b["shard"] for b in v["shards_bad"]] == ["bench/regress/queries.jsonl"]


def test_redo_keeps_fingerprinted_runs(idx, monkeypatch):
    import paperparse_ext.corpus.search as S
    assert run("run", "bench", "--index", idx, "--steps", "1")[0] == 0
    calls = []
    orig = S.search
    monkeypatch.setattr(S, "search", lambda *a, **k: calls.append(1) or orig(*a, **k))
    assert run("run", "bench", "--index", idx, "--steps", "1", "--redo")[0] == 0
    assert calls == [] and (idx / "bench" / "runs" / "bm25.jsonl").read_text()


def test_report_is_stable_and_names_stale_steps(idx):
    import hashlib
    assert run("run", "bench", "--index", idx)[0] == 0
    h = lambda p: hashlib.sha256((idx / p).read_bytes()).hexdigest()  # noqa: E731
    a = [h("bench/ladder.json"), h("bench/regress/variants.json"), h("bench/regress/queries.jsonl")]
    assert run("run", "bench", "--index", idx, "--steps", "report")[0] == 0
    assert [h("bench/ladder.json"), h("bench/regress/variants.json"), h("bench/regress/queries.jsonl")] == a
    st = json.loads((idx / "bench" / "ladder.json").read_text())
    k = sorted(st["steps"], key=int)[-1]
    st["steps"][k]["chosen_in"] = {"arm": "other"}
    (idx / "bench" / "ladder.json").write_text(json.dumps(st))
    rc, out, _ = run("run", "bench", "--index", idx, "--steps", "report")
    assert rc == 0 and out["numbers"]["stale_steps"] == [int(k)]
    assert any(w.startswith("stale_steps") for w in out["warnings"])
    assert "**Stale steps**" in (idx / "reports" / "bench.md").read_text()
    st = json.loads((idx / "bench" / "ladder.json").read_text())
    assert st["chosen"] == st["steps"][sorted((x for x in st["steps"] if x != k), key=int)[-1]]["chosen_after"]
