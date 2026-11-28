"""PKG-182: the facts pass (fake local endpoint): resume per table, local only, profiles, failures."""

import json

import pytest
from enrich_helpers import PID_A, PID_B, RESULTS, SHA_A, SHA_B, example_record, make_corpus
from llm_helpers import URL, FakeChat
from results_helpers import facts_answer

from paperparse_ext.enrich import llm, store
from paperparse_ext.enrich.run import (current_records, facts_table_digest, facts_table_mismatch, measure_facts,
                                       parts_path, run_facts, table_digest)

MODEL = "Qwen/Qwen3.8-27B"
PROF = "facts-v1__qwen-qwen3.8-27b"


def fake(**kw):
    return FakeChat(answer=lambda user, attempt: facts_answer(user), **kw)


def go(corpus, f, **kw):
    return run_facts(corpus, endpoints=[URL], model_name=MODEL, workers=2, transport=f, **kw)


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def test_pass_writes_records_resumes_and_keeps_meta_and_bundles(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A, SHA_B))
    meta = example_record(PID_A)
    meta["facts"] = []
    store.put(corpus, meta)  # a meta profile record (facets)
    meta_file = corpus / "enrich" / PID_A / "enrich-v1__hosted-openrouter-test-model-a.json"
    before_meta, before_papers = meta_file.read_bytes(), snapshot(corpus / "papers")
    before_digest = table_digest(corpus)["sha256"]
    f = fake()
    out = go(corpus, f)
    assert out["tables_requested"] == 4 and out["tables_ok"] == 4 and out["records_written"] == 2
    assert len(f.chat_calls) == 4
    assert meta_file.read_bytes() == before_meta and snapshot(corpus / "papers") == before_papers
    assert table_digest(corpus)["sha256"] == before_digest  # the meta profile's rows are unchanged
    prof = json.loads((corpus / "enrich" / "profile.json").read_text())
    assert prof == {"current": "enrich-v1__hosted-openrouter-test-model-a", "current_facts": PROF}
    rec = json.loads((corpus / "enrich" / PID_A / f"{PROF}.json").read_text())
    assert rec["stats"]["facts"] == 48 and rec["stats"]["facts_grounded"] == 48
    assert [t["object_id"] for t in rec["profile"]["params"]["run"]["tables"]] == ["p001-b008", RESULTS]
    assert not parts_path(corpus, PID_A, PROF).exists()
    # facets from the meta profile, tuples from the facts profile
    assert store.facets(corpus, "dataset") == [{"norm": "widgetset", "name": "WidgetSet", "papers": 1}]
    assert len(store.facts(corpus, metric="F0.5", limit=100)) == 8 and len(store.facts(corpus, metric="P")) == 8
    f2 = fake()
    out2 = go(corpus, f2)
    assert out2["tables_requested"] == 0 and f2.chat_calls == []  # resumed: zero requests
    recs = current_records(corpus, out["profile"], [PID_A, PID_B])
    assert facts_table_mismatch(corpus, recs) == 0 and facts_table_digest(corpus)["rows"] == 96 * 2 + 2  # fact + fts


def test_a_failed_table_does_not_block_the_others_and_resumes(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    f = fake(fail_if=lambda user: "Results on WidgetSet" in user)
    out = go(corpus, f)
    assert out["tables_ok"] == 1 and out["tables_failed"] == 1 and out["records_written"] == 1
    rec = json.loads((corpus / "enrich" / PID_A / f"{PROF}.json").read_text())
    assert rec["profile"]["params"]["run"]["tables_failed"] == {RESULTS: "endpoint_error"}
    assert rec["stats"]["facts_grounded"] == 40  # the other table's tuples are stored and searchable
    assert len(store.facts(corpus, metric="value", limit=100)) == 40
    assert (corpus / "enrich" / f"failed-{PROF}.jsonl").read_text() == ""  # a record, not a failed paper
    m = measure_facts(corpus, out["profile"], [PID_A])
    assert m["tables_failed_by_code"] == {"endpoint_error": 1} and m["both"] == [] and m["missing"] == []
    assert parts_path(corpus, PID_A, PROF).is_file()
    f2 = fake()
    out2 = go(corpus, f2)
    assert len(f2.chat_calls) == 1 and "Results on WidgetSet" in f2.chat_calls[0][1]["messages"][1]["content"]
    assert out2["records_written"] == 1 and not parts_path(corpus, PID_A, PROF).exists()
    rec = json.loads((corpus / "enrich" / PID_A / f"{PROF}.json").read_text())
    assert "tables_failed" not in rec["profile"]["params"]["run"] and rec["stats"]["facts_grounded"] == 48
    assert go(corpus, fake())["tables_requested"] == 0


def test_parts_with_other_provenance_are_asked_again(tmp_path):
    """M6: a part made under another required provenance (weights revision) is dropped, not reused."""
    corpus = make_corpus(tmp_path, (SHA_A,))
    req_a = {"backend": "vllm", "weights_revision": "rev-a"}
    f = fake(fail_if=lambda user: "Results on WidgetSet" in user)
    go(corpus, f, provenance=req_a, require=req_a)
    assert len(read_parts(corpus)) == 1
    req_b = {"backend": "vllm", "weights_revision": "rev-b"}
    f2 = fake()
    out = go(corpus, f2, provenance=req_b, require=req_b)
    assert len(f2.chat_calls) == 2  # both tables asked again under rev-b
    rec = json.loads((corpus / "enrich" / PID_A / f"{PROF}.json").read_text())
    assert rec["profile"]["params"]["run"]["weights_revision"] == "rev-b" and out["records_written"] == 1


def read_parts(corpus):
    from paperparse_ext.enrich.run import read_jsonl
    return read_jsonl(parts_path(corpus, PID_A, PROF))


def test_facts_ground_format_change_regrounds_with_zero_requests(tmp_path, monkeypatch):
    from paperparse_ext.enrich import run as runmod
    corpus = make_corpus(tmp_path, (SHA_A,))
    go(corpus, fake())
    monkeypatch.setattr(runmod, "FACTS_GROUND_FORMAT", [runmod.GROUND_FORMAT, 999])
    f = FakeChat(answer=lambda user, attempt: (_ for _ in ()).throw(AssertionError("no request")))
    out = go(corpus, f)
    assert out["regrounded"] == 1 and f.chat_calls == [] and out["tables_requested"] == 0
    rec = json.loads((corpus / "enrich" / PID_A / f"{PROF}.json").read_text())
    assert rec["profile"]["params"]["run"]["ground_format"] == [runmod.GROUND_FORMAT, 999]


def test_tables_per_paper_is_a_profile_parameter(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    out = go(corpus, fake(), tables_per_paper=1)
    rec = json.loads((corpus / "enrich" / PID_A / f"{PROF}.json").read_text())
    assert out["tables_requested"] == 1 and rec["profile"]["params"]["tables_per_paper"] == 1
    assert go(corpus, fake(), tables_per_paper=1)["tables_requested"] == 0
    assert go(corpus, fake())["tables_requested"] == 2  # another profile value: another record identity


def test_torn_parts_line_is_asked_again(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    go(corpus, fake(fail_if=lambda user: "Results on WidgetSet" in user))
    p = parts_path(corpus, PID_A, PROF)
    p.write_text(p.read_text()[:-40], encoding="utf-8")  # the only line is torn
    f = fake()
    out = go(corpus, f)
    assert len(f.chat_calls) == 2 and out["records_written"] == 1


def test_max_tables_and_refuses_non_local(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A, SHA_B))
    f = fake()
    out = go(corpus, f, max_tables=2)
    assert out["tables_requested"] == 2 and out["records_written"] == 1
    with pytest.raises(llm.NotLocal):
        run_facts(corpus, endpoints=["https://api.example.com/v1"], model_name=MODEL, transport=f)
    m = measure_facts(corpus, out["profile"], [PID_A, PID_B])
    assert m["records"] == 1 and m["missing"] == [PID_B] and m["tables_processed"] == 2


def test_invalid_answer_retried_then_failed_and_measured(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    f = FakeChat(answer=lambda user, attempt: {"rows": []} if "Results on" in user else facts_answer(user))
    out = go(corpus, f)
    assert out["failed_by_code"] == {"invalid": 1}
    m = measure_facts(corpus, out["profile"], [PID_A])
    assert m["records"] == 1 and m["tables_failed_by_code"] == {"invalid": 1} and m["schema_valid_share"] == 0.5


def test_wrong_values_measured_as_ungrounded(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    f = FakeChat(answer=lambda user, attempt: facts_answer(user, wrong_value=True))
    out = go(corpus, f)
    m = measure_facts(corpus, out["profile"], [PID_A])
    assert m["tuples_emitted"] == 48 and m["grounded_share"] == 0.0 and store.facts(corpus, metric="F0.5") == []


def test_old_single_key_profile_and_meta_rebuild_keep_tuples(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    store.put(corpus, example_record(PID_A))  # old style: facts in the meta record, single-key profile.json
    assert json.loads((corpus / "enrich" / "profile.json").read_text()) == {
        "current": "enrich-v1__hosted-openrouter-test-model-a"}
    assert [x["source"] for x in store.facts(corpus)] == [None]
    go(corpus, fake())
    got = store.facts(corpus, limit=100)
    assert got and {x["source"] for x in got} == {"facts"}  # the facts profile's tuples replace them
    n = len(got)
    out = store.rebuild(corpus)
    assert out["facts_indexed"] == 1 and len(store.facts(corpus, limit=100)) == n
    assert store.facets(corpus, "language")[0]["norm"] == "it"
    assert store.status(corpus)["facts_profile_id"] == PROF


def test_meta_rebuild_keeps_the_tuple_rows_exactly(tmp_path):
    from paperparse_ext.enrich.run import rebuild_exact
    corpus = make_corpus(tmp_path, (SHA_A, SHA_B))
    meta = example_record(PID_A)
    meta["facts"] = []
    store.put(corpus, meta)
    go(corpus, fake())
    before_f, before_m = facts_table_digest(corpus), table_digest(corpus)
    out = rebuild_exact(corpus, meta["profile"], [PID_A, PID_B])
    assert out["indexed"] == 1 and facts_table_digest(corpus) == before_f and table_digest(corpus) == before_m
    assert len(store.facts(corpus, metric="F0.5", limit=100)) == 8


def test_tuple_digest_covers_fts_legacy_rows_and_the_committed_profile(tmp_path):
    import sqlite3
    corpus = make_corpus(tmp_path, (SHA_A,))
    out = go(corpus, fake())
    recs = current_records(corpus, out["profile"], [PID_A])
    assert facts_table_mismatch(corpus, recs) == 0 and store.db_facts_profile(corpus) == PROF
    con = sqlite3.connect(corpus / "enrich.sqlite")
    con.execute("UPDATE fact_fts SET quote = 'tampered' WHERE rowid = (SELECT min(rowid) FROM fact_fts)")
    con.commit()
    assert facts_table_mismatch(corpus, recs) == 2  # the FTS projection is checked
    con.execute("UPDATE fact_fts SET quote = (SELECT quote FROM fact WHERE fact.fact_id = fact_fts.fact_id)")
    con.execute("INSERT INTO fact(fact_id, paper_id, metric, value, quote) VALUES('x:f1', 'x', 'm', '1', '1')")
    con.commit()
    con.close()
    assert facts_table_mismatch(corpus, recs) == 1  # an extra row of another source is a mismatch


def test_rebuild_skips_a_stale_facts_record(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A, SHA_B))
    go(corpus, fake())
    p = corpus / "enrich" / PID_B / f"{PROF}.json"
    rec = json.loads(p.read_text())
    rec["bundle_sha256"] = "0" * 64  # made from another paper.json
    p.write_text(json.dumps(rec))
    out = store.rebuild(corpus)
    assert out["facts_indexed"] == 1 and out["facts_skipped_stale"] == 1
    assert {f["paper_id"] for f in store.facts(corpus, limit=200)} == {PID_A}
    assert store.use(corpus, PROF)["facts_skipped_stale"] == 1


def test_meta_rebuild_stamps_restored_rows_with_the_old_database_profile(tmp_path):
    from paperparse_ext.enrich.run import rebuild_exact
    corpus = make_corpus(tmp_path, (SHA_A,))
    meta = example_record(PID_A)
    meta["facts"] = []
    store.put(corpus, meta)
    go(corpus, fake())
    p = corpus / "enrich" / "profile.json"
    d = json.loads(p.read_text())
    p.write_text(json.dumps({**d, "current_facts": "facts-v1__published-not-committed"}))
    rebuild_exact(corpus, meta["profile"], [PID_A])
    assert store.db_facts_profile(corpus) == PROF  # the rows' own profile, not profile.json's
