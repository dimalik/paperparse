"""PKG-182: stage ``results`` (S12, G-RES1) with a fake local chat endpoint. No network, no GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from enrich_helpers import make_enrich_doc
from index_helpers import chandra, init, run, run_stage_offline
from llm_helpers import URL, FakeChat, fake_llm
from results_helpers import facts_answer

from paperparse_ext.enrich import llm

PROF = "facts-v1__qwen-qwen3.8-27b"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def _index(tmp_path, n, *extra) -> Path:
    root = tmp_path / "parsed"
    for i in range(n):
        sha = f"{i + 1:016x}" + "0" * 48
        chandra(root, f"2404.{i + 1:05d}", sha_=sha, doc=make_enrich_doc(sha))
    idx = tmp_path / "idx"
    init(idx, root, *extra)
    for s in ("inventory", "bundle"):
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err)
    return idx


def _results(idx, fake, *extra):
    with fake_llm(fake):
        return run("run", "results", "--index", idx, "--endpoint", URL, *extra)


def _snap(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_results_stage_pilot_passes_reports_and_resumes(tmp_path):
    idx = _index(tmp_path, 3, "--sample", "3")
    before = _snap(idx / "papers")
    fake = FakeChat(answer=lambda user, attempt: facts_answer(user))
    rc, out, err = _results(idx, fake)
    assert rc == 0, (out, err)
    assert _snap(idx / "papers") == before
    n = out["numbers"]
    assert n["records"] == 3 and n["tables_processed"] == 6 and n["tables_selected"] == 6
    assert n["grounded_share"] == 1.0 and n["schema_valid_share"] == 1.0 and n["facts_table_mismatch"] == 0
    assert n["tuples_per_table"]["mean"] == 24.0 and n["top"]["metric"][0] == ["value", 120]
    assert n["tables_per_minute"] and n["sample_rows"] == 60
    c = {x["name"]: x for x in out["checks"]}
    assert not c["grounded_share"]["advisory"] and c["negative_probe_grounded_share"]["advisory"]
    md = (idx / "reports" / "results.md").read_text()
    assert "schema-valid ≥ 99 %: ok" in md and "grounded share ≥ 90 %: ok" in md and "tables per minute" in md
    tsv = (idx / "reports" / "results-sample.tsv").read_text().splitlines()
    assert tsv[0].startswith("# result tuples") and len(tsv) == 62
    head = tsv[1].split("\t")
    tabs = [tuple(r.split("\t")[i] for i in (head.index("paper_id"), head.index("table_id"))) for r in tsv[2:]]
    # round-robin over the 6 tables: the 8-tuple tables give all 8, the 40-tuple tables share the rest evenly
    assert sorted(tabs.count(t) for t in set(tabs)) == [8, 8, 8, 12, 12, 12]
    assert "is_own (unverified)" in head  # sampled by table: every table, evenly
    man = json.loads((idx / "state" / "results.json").read_text())
    assert "results-sqlite" in man["shards"] and "results-0000" in man["shards"]
    rc, out, _ = run("verify", "--index", idx, "--stage", "results")
    assert rc == 0, out
    assert "reports/results-sample.tsv" in man["shards"] and f"enrich/failed-{PROF}.jsonl" in man["shards"]
    sample = idx / "reports" / "results-sample.tsv"
    keep = sample.read_bytes()
    sample.write_bytes(keep + b"x\n")
    assert run("verify", "--index", idx, "--stage", "results")[0] != 0
    sample.write_bytes(keep)
    db = idx / "enrich.sqlite"  # an edited tuple table is seen by verify
    import sqlite3
    con = sqlite3.connect(db)
    con.execute("UPDATE fact SET value = '99.9' WHERE rowid = 1")
    con.commit()
    con.close()
    rc, out, _ = run("verify", "--index", idx, "--stage", "results")
    assert rc != 0
    fake2 = FakeChat(answer=lambda user, attempt: facts_answer(user))
    rc, out, _ = _results(idx, fake2, "--redo")
    assert rc == 0 and fake2.chat_calls == []  # records are reused: zero requests
    assert out["numbers"]["facts_table_mismatch"] == 0


def test_grounded_share_below_090_fails_the_gate(tmp_path):
    idx = _index(tmp_path, 2, "--sample", "2")
    fake = FakeChat(answer=lambda user, attempt: facts_answer(user, wrong_value=True))
    rc, out, _ = _results(idx, fake)
    assert rc == 1 and out["gate"] == "fail"
    c = {x["name"]: x for x in out["checks"]}
    assert c["grounded_share"]["value"] == 0.0 and not c["grounded_share"]["ok"]


def test_full_index_needs_the_committed_decision(tmp_path):
    idx = _index(tmp_path, 2)
    fake = FakeChat(answer=lambda user, attempt: facts_answer(user))
    rc, out, _ = _results(idx, fake)
    assert rc == 2 and "results.mode" in out["error"]["message"] and fake.chat_calls == []
    cfg = json.loads((idx / "index.json").read_text())
    cfg["results"] = {"mode": "tuples"}
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = _results(idx, fake)
    assert rc == 0 and out["numbers"]["records"] == 2


def test_smoke_asks_at_most_ten_tables(tmp_path):
    idx = _index(tmp_path, 8)  # a full index: the smoke may run without the decision
    fake = FakeChat(answer=lambda user, attempt: facts_answer(user))
    with fake_llm(fake):
        rc, out, err = run("run", "results", "--index", idx, "--endpoint", URL, "--smoke")
    assert rc == 0, (out, err)
    assert out["tables_requested"] == 10 and len(fake.chat_calls) == 10 and out["grounded_share"] == 1.0
    assert "grounded share" in err
    assert not (idx / "state" / "results.json").exists()


def test_status_lists_results_as_optional_and_gate_ignores_it(tmp_path):
    idx = _index(tmp_path, 2, "--sample", "2")
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "results" not in [f["stage"] for f in out["failing"]]
    rc, out, _ = run("status", "--index", idx)
    assert "results" in [s["stage"] for s in out["stages"]]


def test_tables_per_paper_setting_and_zero_request_rerun(tmp_path):
    """B5: results.tables_per_paper goes into the profile; the rerun asks nothing."""
    idx = _index(tmp_path, 3, "--sample", "3")
    cfg = json.loads((idx / "index.json").read_text())
    cfg["results"] = {"tables_per_paper": 1}
    (idx / "index.json").write_text(json.dumps(cfg))
    fake = FakeChat(answer=lambda user, attempt: facts_answer(user))
    rc, out, err = _results(idx, fake)
    assert rc == 0, (out, err)
    assert len(fake.chat_calls) == 3 and out["numbers"]["tables_selected"] == 3 and out["numbers"]["missing"] == []
    assert out["params"]["tables_per_paper"] == 1
    rec = json.loads(next((idx / "enrich").glob(f"*/{PROF}.json")).read_text())
    assert rec["profile"]["params"]["tables_per_paper"] == 1
    fake2 = FakeChat(answer=lambda user, attempt: facts_answer(user))
    rc, out, _ = _results(idx, fake2, "--redo")
    assert rc == 0 and fake2.chat_calls == [] and out["numbers"]["records"] == 3
