"""PKG-177: stages ``enrich`` (S10, G-KW1) and ``ctx`` (C31) with a fake local chat endpoint, and the
embed form ``hdr_llm`` that reads the context sentences. No network, no GPU."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pytest
from corpus_helpers import make_doc
from embed_helpers import FakeEndpoint, fake_embed_env
from index_helpers import FAKE_EMBED_URL, chandra, init, run, run_stage_offline
from llm_helpers import LOCK_VERSION, SERVED, URL, FakeChat, fake_llm

from paperparse_ext.enrich import llm
from paperparse_ext.index.layout import Layout


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def _doc(i: int) -> dict:
    d = make_doc()
    for b in d["blocks"]:
        if b["role"] == "title":
            b["md"] = b["text"] = f"Widget Paper Number {i}"
        if b["role"] == "abstract":
            b["md"] = b["text"] = f"We study widget family {i % 7}. They are small."
    return d


def _index(tmp_path, n, *extra, name="idx", stages=("inventory", "bundle")) -> Path:
    root = tmp_path / f"parsed-{name}"
    for i in range(n):
        chandra(root, f"2404.{i + 1:05d}", sha_=f"{i + 1:016x}" + "0" * 48, doc=_doc(i))
    idx = tmp_path / name
    init(idx, root, *extra)
    for s in stages:
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err)
    return idx


def _papers_snapshot(idx: Path) -> dict:
    root = idx / "papers"
    return {str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*")}


def _enrich(idx, fake, *extra):
    with fake_llm(fake):
        return run("run", "enrich", "--index", idx, "--endpoint", URL, *extra)


def _numbered(*nums):
    pat = re.compile(r"^\[b:[^\]]+\] # Widget Paper Number (" + "|".join(map(str, nums)) + r")$", re.M)
    return lambda user: bool(pat.search(user))


def test_enrich_writes_records_reports_and_never_touches_papers(tmp_path):
    idx = _index(tmp_path, 6, "--shard-papers", "4")
    before = _papers_snapshot(idx)
    fake = FakeChat()
    rc, out, err = _enrich(idx, fake)
    assert rc == 0, (out, err)
    assert _papers_snapshot(idx) == before  # no file under papers/ created or modified
    n = out["numbers"]
    assert n["records"] == 6 and n["failed"] == 0 and n["valid_share"] == 1.0 and n["meta_grounded_share"] == 1.0
    assert n["run"]["requested"] == 6 and n["served_model"] == SERVED and n["profile_id"] == "meta-v1__qwen-qwen3.8-27b"
    assert set(n["papers_per_minute"]) == {URL}
    assert out["params"]["max_chars"] == 24000 and out["params"]["threads_per_endpoint"] == 24
    assert out["params"]["temperature"] == 0.0 and out["params"]["seed"] == 20261127
    c = {x["name"]: x for x in out["checks"]}
    assert c["meta_grounded_share"]["advisory"] and not c["failed_share"]["advisory"]
    assert c["records_vllm_version_not_lock"]["value"] == 0 and c["coverage_id_mismatch"]["value"] == 0
    assert c["facet_table_mismatch"]["value"] == 0 and not c["facet_table_mismatch"]["advisory"]
    L = Layout(idx)
    for f in ("enrich.json", "enrich.md", "enrich-sample.tsv", "facet-check.jsonl"):
        assert (L.reports / f).is_file(), f
    md = (L.reports / "enrich.md").read_text()
    assert "failed_share ≤ 0.01: ok" in md and "meta_grounded_share ≥ 0.9: ok" in md and "papers per minute" in md
    tsv = (L.reports / "enrich-sample.tsv").read_text().splitlines()
    assert tsv[0].startswith("# model-written") and "[ungrounded]" in tsv[0]
    tsv = tsv[1:]
    assert tsv[0].split("\t") == ["arxiv_id", "paper_id", "title", "keywords", "tasks", "datasets", "methods",
                                  "languages", "tldr"] and len(tsv) == 7
    fc = [json.loads(x) for x in (L.reports / "facet-check.jsonl").read_text().splitlines()]
    assert len(fc) == 6 and fc[0]["items"][0]["evidence"][0]["found"] is True and "not paper text" in fc[0]["layer"]
    man = json.loads((L.state / "enrich.json").read_text())
    assert sorted(man["shards"]) == ["enrich-0000", "enrich-0001", "enrich-sqlite"]
    assert man["shards"]["enrich-0001"]["n"] == 2 and man["ground_format"] == 4
    rec = json.loads(next((idx / "enrich").glob("*/meta-v1__qwen-qwen3.8-27b.json")).read_text())
    assert rec["profile"]["params"]["run"] == {"backend": "vllm", "vllm_version": LOCK_VERSION, "ground_format": 4,
                                              "weights_revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
                                              "sampling": {"name": "greedy", "seed": 20261127}}
    assert (idx / "enrich.sqlite").is_file() and json.loads((idx / "enrich" / "profile.json").read_text()) == {
        "current": "meta-v1__qwen-qwen3.8-27b"}
    rc, v, _ = run("verify", "--stage", "enrich", "--index", idx)
    assert rc == 0 and v["shards_ok"] == 3 and v["shards_bad"] == []
    # a second run asks nothing; a --redo reuses every record (they are keyed by bundle + profile)
    fake = FakeChat()
    rc, out, _ = _enrich(idx, fake)
    assert rc == 0 and fake.calls == [] and out["numbers"]["run"] is None
    rc, out, _ = _enrich(idx, fake, "--redo")
    assert rc == 0 and fake.calls == [] and out["numbers"]["records"] == 6


def test_gate_fails_above_one_percent_failed(tmp_path):
    idx = _index(tmp_path, 100, "--shard-papers", "50")
    rc, out, err = _enrich(idx, FakeChat(garbage_if=_numbered(7, 13)))
    assert rc == 1, err
    c = {x["name"]: x for x in out["checks"]}
    assert c["failed_share"]["value"] == 0.02 and not c["failed_share"]["ok"]
    assert c["coverage_id_mismatch"]["value"] == 0  # failed papers are accounted for
    assert out["numbers"]["run"]["failed"] == 2 and out["numbers"]["records"] == 98
    failed = [json.loads(x) for x in (idx / "enrich" / "failed-meta-v1__qwen-qwen3.8-27b.jsonl").read_text().splitlines()]
    assert len(failed) == 2 and all(f["error"] == "invalid" for f in failed)
    # rerun: only the two failed papers are asked again; one now answers -> 1 % passes
    fake = FakeChat(garbage_if=_numbered(7))
    rc, out, err = _enrich(idx, fake, "--redo")
    assert rc == 0, err
    assert len(fake.chat_calls) == 3  # paper 7 twice (one retry), paper 13 once
    assert out["numbers"]["failed_share"] == 0.01


def test_preflight_version_model_and_hosted_url(tmp_path):
    idx = _index(tmp_path, 3)
    for fake, code in ((FakeChat(version="0.1.0"), "version"), (FakeChat(version=None), "version"),
                       (FakeChat(served="some/other-model"), "model")):
        rc, out, _ = _enrich(idx, fake)
        assert rc == 5 and out["error"]["code"] == code and fake.chat_calls == []
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, _ = run("run", "enrich", "--index", idx, "--endpoint", "https://openrouter.ai/api/v1")
    assert rc == 2 and fake.calls == [] and "not resolved" in out["error"]["message"]
    assert not (idx / "enrich").exists()


def test_bad_settings_are_usage_errors(tmp_path):
    idx = _index(tmp_path, 2)
    cfg = json.loads((idx / "index.json").read_text())
    for bad in ({"max_chars": 10}, {"temperature": 1}, {"serve_profile": "embed-qwen3-0.6b"}, {"model": "x/y"}):
        cfg["enrich"] = bad
        (idx / "index.json").write_text(json.dumps(cfg))
        rc, out, _ = _enrich(idx, FakeChat())
        assert rc == 2 and out["error"]["code"] == "usage", bad


def test_endpoint_down_exits_5_and_resumes(tmp_path):
    idx = _index(tmp_path, 4)
    rc, out, _ = _enrich(idx, FakeChat(status=503))  # every request fails: the service is down
    assert rc == 5 and out["error"]["code"] == "service"
    rc, out, _ = _enrich(idx, FakeChat(fail_if=_numbered(2)))  # one poisoned paper: a bounded per-paper failure
    assert rc == 1 and out["numbers"]["failed_by_code"] == {"endpoint_error": 1}
    fake = FakeChat()
    rc, out, _ = _enrich(idx, fake)
    assert rc == 0 and out["numbers"]["records"] == 4 and len(fake.chat_calls) < 4


def test_smoke_runs_five_papers_without_a_manifest(tmp_path):
    idx = _index(tmp_path, 7)
    with fake_llm(FakeChat()):
        rc, out, err = run("run", "enrich", "--index", idx, "--endpoint", URL, "--smoke")
    assert rc == 0, err
    assert out == {**out, "smoke": "enrich", "papers": 5, "valid_records": 5, "ok": True}
    assert not (idx / "state" / "enrich.json").exists()
    fake = FakeChat()
    rc, out, _ = _enrich(idx, fake)
    assert rc == 0 and len(fake.chat_calls) == 2  # the smoke's records are reused


def test_gate_pilot_enrich_failure_warns_and_ctx_is_optional(tmp_path):
    idx = _index(tmp_path, 3, "--sample", "3", stages=("inventory", "bundle", "meta", "identity", "refs", "chunk",
                                                       "lex", "embed", "ann"))
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and [f["stage"] for f in out["failing"]] == ["enrich", "benchsets", "cards", "bench"]
    cfg = json.loads((idx / "index.json").read_text())
    cfg["gates"] = {}
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = _enrich(idx, FakeChat(garbage_if=_numbered(0)))  # 1 of 3 failed: gate fails
    assert rc == 1
    assert run_stage_offline(idx, "cards")[0] == 0  # PKG-178: cards use the finished (failed-gate) enrich
    assert run_stage_offline(idx, "benchsets")[0] in (0, 1)  # PKG-180: ran (G150 incomplete on 3 papers warns)
    rcb, outb, errb = run_stage_offline(idx, "bench")
    assert rcb == 0, (outb, errb)  # PKG-181: the ladder ran (gates choose; they never block)
    rc, out, err = run("gate", "pilot", "--index", idx)
    assert rc == 0 and out["decision"] == "GO", (out, err)
    assert any(w["stage"] == "enrich" for w in out["warnings"])
    # with hdr_llm requested on a pilot, ctx must have run
    cfg["text_forms"] = ["hdr", "hdr_llm"]
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 1 and [f["stage"] for f in out["failing"]] == ["ctx"]
    rc, out, err = run_stage_offline(idx, "ctx")
    assert rc == 0, err
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert rc == 0 and out["decision"] == "GO"


# --- ctx ----------------------------------------------------------------------------------------

def _set(idx, **kw):
    cfg = json.loads((idx / "index.json").read_text())
    cfg.update(kw)
    (idx / "index.json").write_text(json.dumps(cfg))


def _base_records(idx, name="shard-0000"):
    with gzip.open(idx / "chunks" / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [c for line in f for c in json.loads(line)["chunks"]
                if c["kind"] in ("paper", "passage", "table", "equation", "figure")]


def _ctx_lines(idx, name="ctx-shard-0000"):
    with gzip.open(idx / "chunks" / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def test_ctx_refuses_without_hdr_llm_or_sample(tmp_path):
    idx = _index(tmp_path, 2, stages=("inventory", "bundle", "chunk"))
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, _ = run("run", "ctx", "--index", idx, "--endpoint", URL)
        assert rc == 2 and "text_forms" in out["error"]["message"]
        _set(idx, text_forms=["hdr_llm"])
        rc, out, _ = run("run", "ctx", "--index", idx, "--endpoint", URL)
        assert rc == 2 and "pilot-only" in out["error"]["message"]
        assert fake.calls == []
        rc, out, err = run("run", "ctx", "--index", idx, "--endpoint", URL, "--allow-full")
    assert rc == 0, err
    assert out["params"]["allow_full"] is True and out["numbers"]["sentences"] == len(_base_records(idx))


def test_ctx_one_sentence_per_base_record_resume_by_key_and_hdr_llm_embedding(tmp_path):
    idx = _index(tmp_path, 3, "--sample", "3", stages=("inventory", "bundle", "chunk"))
    _set(idx, text_forms=["hdr", "hdr_llm"])
    before = _papers_snapshot(idx)
    chunk_before = (idx / "chunks" / "shard-0000.jsonl.gz").read_bytes()
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, err = run("run", "ctx", "--index", idx, "--endpoint", URL)
    assert rc == 0, err
    recs = _base_records(idx)
    lines = _ctx_lines(idx)
    assert [(x["chunk_id"], x["text_sha256"]) for x in lines] == [(c["chunk_id"], c["text_sha256"]) for c in recs]
    assert len(fake.chat_calls) == len(recs) and out["numbers"]["failed"] == 0 and out["numbers"]["mean_words"] > 3
    assert all(len(x["sentence"].split()) <= 40 for x in lines)
    assert (idx / "chunks" / "shard-0000.jsonl.gz").read_bytes() == chunk_before  # chunk records untouched
    assert _papers_snapshot(idx) == before
    c = {x["name"]: x for x in out["checks"]}
    assert c["coverage_id_mismatch"]["value"] == 0 and c["lines_not_required"]["value"] == 0
    first = (idx / "chunks" / "ctx-shard-0000.jsonl.gz").read_bytes()
    # resume by key: drop three sentences (an interrupted run) -> exactly those are asked again
    keep = lines[3:]
    with gzip.open(idx / "chunks" / "ctx-shard-0000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(x) + "\n" for x in keep))
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, _ = run("run", "ctx", "--index", idx, "--endpoint", URL)
    assert rc == 0 and len(fake.chat_calls) == 3
    assert (idx / "chunks" / "ctx-shard-0000.jsonl.gz").read_bytes() == first  # same bytes again
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, _ = run("run", "ctx", "--index", idx, "--endpoint", URL, "--redo")
    assert rc == 0 and fake.calls == []  # nothing to ask: no endpoint needed at all
    # embed --text-form hdr_llm: header + sentence + body; a record without a sentence falls back
    sent = {x["chunk_id"]: x["sentence"] for x in lines}
    gone = recs[0]["chunk_id"]
    with gzip.open(idx / "chunks" / "ctx-shard-0000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(x) + "\n" for x in lines if x["chunk_id"] != gone))
    emb = FakeEndpoint()
    with fake_embed_env(emb, idx.parent / "refvec"):
        rc, out, err = run("run", "embed", "--index", idx, "--model", "qwen3-embedding-0.6b", "--endpoint",
                           FAKE_EMBED_URL, "--text-form", "hdr_llm")
    assert rc == 0, err
    assert out["stage"] == "embed.qwen3-embedding-0.6b~hdr_llm"
    texts = set(emb.texts())
    p = next(c for c in recs if c["kind"] == "passage" and c["chunk_id"] != gone)
    head, _, body = p["text_embed"].partition("\n")  # --no-rich: no text_forms.nohdr, the first line is the header
    assert head == p["header"] and f"{head}\n{sent[p['chunk_id']]}\n{body}" in texts
    assert recs[0]["text_embed"] in texts  # fallback to hdr: the set stays complete
    assert out["numbers"]["vectors"] == sum(1 for c in recs if c["text_embed"].strip())


def test_embed_hdr_llm_needs_a_current_ctx(tmp_path):
    idx = _index(tmp_path, 2, "--sample", "2", stages=("inventory", "bundle", "chunk"))
    _set(idx, text_forms=["hdr_llm"])
    with fake_embed_env(FakeEndpoint(), idx.parent / "refvec"):
        rc, out, _ = run("run", "embed", "--index", idx, "--model", "qwen3-embedding-0.6b", "--endpoint",
                         FAKE_EMBED_URL, "--text-form", "hdr_llm")
        assert rc == 2 and "ctx" in out["error"]["message"]
        rc, out, _ = run("run", "embed", "--index", idx, "--model", "qwen3-embedding-0.6b", "--endpoint",
                         FAKE_EMBED_URL, "--text-form", "hdr_llm", "--variant", "small")
        assert rc == 2 and "no chunk variant" in out["error"]["message"]


def test_hdr_llm_text_uses_the_nohdr_body_and_falls_back():
    from paperparse_ext.index.stage_embed import _text
    c = {"chunk_id": "c1", "text_sha256": "s1", "header": "T › 2 Method", "text_embed": "T › 2 Method\nBody line\nmore",
         "text_forms": {"nohdr": "Body line\nmore"}}
    assert _text(c, "hdr_llm", {"c1": ("s1", "It describes the method.")}) == \
        "T › 2 Method\nIt describes the method.\nBody line\nmore"
    assert _text(c, "hdr_llm", {"c1": ("stale", "Old.")}) == c["text_embed"]  # text changed: no sentence
    assert _text(c, "hdr_llm", {}) == c["text_embed"] and _text(c, "hdr_llm", None) == c["text_embed"]
    assert _text(c, "hdr") == c["text_embed"]


# --- PKG-177 review: recoverable states, exact table, CLI on an index, ctx profile changes ----------

PROFILE_ID = "meta-v1__qwen-qwen3.8-27b"


def _facet_papers(idx):
    import sqlite3
    con = sqlite3.connect(idx / "enrich.sqlite")
    try:
        return {p for (p,) in con.execute("SELECT DISTINCT paper_id FROM facet")}
    finally:
        con.close()


def test_lost_or_torn_runs_log_never_blocks(tmp_path):
    idx = _index(tmp_path, 4)
    assert _enrich(idx, FakeChat())[0] == 0
    (idx / "enrich" / f"runs-{PROFILE_ID}.jsonl").unlink()  # = a kill before any book was written
    for extra in ((), ("--redo",)):
        fake = FakeChat()
        rc, out, err = _enrich(idx, fake, *extra)
        assert rc == 0 and fake.chat_calls == [], (extra, out, err)
    p = idx / "enrich" / f"runs-{PROFILE_ID}.jsonl"
    p.write_text('{"paper_id": "abc", "ok": tr')
    q = idx / "enrich" / f"failed-{PROFILE_ID}.jsonl"
    q.write_text('{"paper_id": "x"\n')
    rc, out, err = _enrich(idx, FakeChat())
    assert rc == 0, err


def test_a_record_of_another_vllm_version_is_asked_again(tmp_path):
    idx = _index(tmp_path, 3)
    assert _enrich(idx, FakeChat())[0] == 0
    f = sorted((idx / "enrich").glob(f"*/{PROFILE_ID}.json"))[0]
    rec = json.loads(f.read_text())
    rec["profile"]["params"]["run"]["vllm_version"] = "0.33.0"
    f.write_text(json.dumps(rec))
    fake = FakeChat()
    rc, out, _ = _enrich(idx, fake)
    assert rc == 0 and len(fake.chat_calls) == 1 and out["numbers"]["records"] == 3


def test_cli_on_an_index_takes_the_lock_and_preflight_then_the_stage_reuses(tmp_path, capsys):
    from paperparse_ext.enrich.cli import main
    idx = _index(tmp_path, 3)
    with fake_llm(FakeChat(version="0.1.0")):  # the stage's preflight runs: a wrong vLLM is refused
        code = main(["--corpus", str(idx), "run-meta", "--endpoint", URL, "--workers", "1"])
    assert code == 5 and json.loads(capsys.readouterr().out)["error"]["code"] == "version"
    with fake_llm(FakeChat()):
        code = main(["--corpus", str(idx), "run-meta", "--endpoint", URL, "--model", "other/model"])
        assert code == 2 and "is an index" in json.loads(capsys.readouterr().out)["error"]["message"]
        code = main(["--corpus", str(idx), "run-meta", "--endpoint", URL, "--workers", "1"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["ok"] == 3 and out["run_facts"]["backend"] == "vllm"
    assert not (idx / ".lock").exists()  # released
    fake = FakeChat()
    rc, out, err = _enrich(idx, fake)
    assert rc == 0 and fake.chat_calls == [], err
    from paperparse_ext.index.stages import Lock  # a held index lock refuses the CLI
    with Lock(Layout(idx), "enrich"), fake_llm(FakeChat()):
        code = main(["--corpus", str(idx), "run-meta", "--endpoint", URL])
    assert code == 4 and json.loads(capsys.readouterr().out)["error"]["code"] == "locked"


def test_tables_emptied_by_hand_are_seen_by_verify_and_rebuilt(tmp_path):
    import sqlite3
    idx = _index(tmp_path, 4)
    assert _enrich(idx, FakeChat())[0] == 0
    con = sqlite3.connect(idx / "enrich.sqlite")
    con.execute("DELETE FROM facet")
    con.execute("DELETE FROM enrichment")
    con.commit()
    con.close()
    rc, v, _ = run("verify", "--stage", "enrich", "--index", idx)
    assert [b["shard"] for b in v["shards_bad"]] == ["enrich-sqlite"]
    fake = FakeChat()
    rc, out, _ = _enrich(idx, fake)  # no --redo needed: every run rebuilds the table
    assert rc == 0 and fake.chat_calls == [] and len(_facet_papers(idx)) == 4
    assert {c["name"]: c["value"] for c in out["checks"]}["facet_table_mismatch"] == 0
    rc, v, _ = run("verify", "--stage", "enrich", "--index", idx)
    assert v["shards_bad"] == []


def test_a_dropped_paper_leaves_the_facet_table(tmp_path):
    import shutil
    idx = _index(tmp_path, 4)
    assert _enrich(idx, FakeChat())[0] == 0
    assert len(_facet_papers(idx)) == 4
    shutil.rmtree(next((tmp_path / "parsed-idx").rglob("2404.00004.chandra")))
    for s in ("inventory", "bundle"):
        assert run_stage_offline(idx, s, "--redo")[0] == 0
    fake = FakeChat()
    rc, out, err = _enrich(idx, fake, "--redo")
    assert rc == 0 and fake.chat_calls == [] and out["numbers"]["papers"] == 3, err
    assert len(_facet_papers(idx)) == 3


def test_ground_format_is_hashed_and_recorded(tmp_path, monkeypatch):
    from paperparse_ext.enrich import ground, run as erun
    idx = _index(tmp_path, 3)
    assert _enrich(idx, FakeChat())[0] == 0
    monkeypatch.setattr(erun, "GROUND_FORMAT", erun.GROUND_FORMAT + 1)
    monkeypatch.setattr(ground, "fold", lambda s: "")
    rc, out, _ = _enrich(idx, FakeChat())
    assert rc == 2 and out["error"]["code"] == "inputs_changed"
    fake = FakeChat()
    rc, out, _ = _enrich(idx, fake, "--redo")
    assert fake.chat_calls == [] and out["numbers"]["run"]["regrounded"] == 3
    assert out["numbers"]["meta_grounded"] == 0 and out["params"]["ground_format"] == 5
    assert json.loads((idx / "state" / "enrich.json").read_text())["ground_format"] == 5


def test_projection_and_negative_probes_in_the_report(tmp_path):
    idx = _index(tmp_path, 4)
    rc, out, _ = _enrich(idx, FakeChat())
    pj = out["numbers"]["projection"]
    assert pj["full_papers"] == 85000 and pj["gpu_hours_full"] > 0 and pj["papers_per_minute_per_endpoint"] > 0
    assert set(out["numbers"]["negative_probes"]) == {"papers", "other_bundle_grounded_share", "short_quote_share",
                                                      "name_unsupported_share"}
    c = {x["name"]: x for x in out["checks"]}
    assert c["cut_share"]["advisory"] and c["backends"]["advisory"] and c["backends"]["value"] == 1


def test_ctx_order_is_before_embed():
    from paperparse_ext.index import stages
    order = {s.name: s.order for s in stages.registry(reload=True)}
    assert order["lex"] < order["ctx"] < order["embed"] < order["enrich"]


def test_ctx_profile_change_sets_old_sentences_aside_until_done(tmp_path):
    idx = _index(tmp_path, 3, "--sample", "3", stages=("inventory", "bundle", "chunk"))
    _set(idx, text_forms=["hdr", "hdr_llm"])
    with fake_llm(FakeChat()):
        assert run("run", "ctx", "--index", idx, "--endpoint", URL)[0] == 0
    old = (idx / "chunks" / "ctx-shard-0000.jsonl.gz").read_bytes()
    n = len(_ctx_lines(idx))
    _set(idx, enrich={"ctx_max_tokens": 150})
    with fake_llm(FakeChat(status=503)):
        rc, out, _ = run("run", "ctx", "--index", idx, "--endpoint", URL, "--redo")
    assert rc == 5 and "set aside" in out["error"]["message"]
    aside = list((idx / "chunks" / ".ctx-profiles").iterdir())
    assert len(aside) == 1 and (aside[0] / "ctx-shard-0000.jsonl.gz").read_bytes() == old  # nothing deleted
    # back to the old profile: the sentences come back, nothing is asked
    _set(idx, enrich={})
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, err = run("run", "ctx", "--index", idx, "--endpoint", URL, "--redo")
    assert rc == 0 and fake.calls == [] and out["numbers"]["sentences"] == n, err
    # the new profile, finished: then the set-aside copy is deleted
    _set(idx, enrich={"ctx_max_tokens": 150})
    with fake_llm(FakeChat()):
        rc, out, err = run("run", "ctx", "--index", idx, "--endpoint", URL, "--redo")
    assert rc == 0, err
    assert not (idx / "chunks" / ".ctx-profiles").exists()


def test_ctx_sentence_of_another_vllm_version_is_asked_again(tmp_path):
    idx = _index(tmp_path, 2, "--sample", "2", stages=("inventory", "bundle", "chunk"))
    _set(idx, text_forms=["hdr_llm"])
    with fake_llm(FakeChat()):
        assert run("run", "ctx", "--index", idx, "--endpoint", URL)[0] == 0
    lines = _ctx_lines(idx)
    lines[0]["run"]["vllm_version"] = "0.33.0"
    lines[1]["profile_sha256"] = "0" * 64
    with gzip.open(idx / "chunks" / "ctx-shard-0000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(x) + "\n" for x in lines))
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, _ = run("run", "ctx", "--index", idx, "--endpoint", URL, "--redo")
    assert rc == 0 and len(fake.chat_calls) == 2
    assert {c["name"]: c["value"] for c in out["checks"]}["lines_not_required"] == 0


# --- PKG-177 delta review: poisoned papers, set-aside sentences, stale records ------------------

URL2 = "http://127.0.0.1:8401/v1"


def test_poisoned_papers_end_as_endpoint_errors_and_a_dead_endpoint_exits_5(tmp_path):
    idx = _index(tmp_path, 40)
    poison = _numbered(3, 17, 29, 33)  # always 503, the endpoint itself is fine
    for extra in ((), (), ("--redo",)):
        rc, out, err = _enrich(idx, FakeChat(fail_if=poison), *extra)
        assert rc == 1 and "error" not in out, err  # the gate (4 / 40 failed > 1 %), not the service
        assert out["numbers"]["failed_by_code"] == {"endpoint_error": 4} and out["numbers"]["records"] == 36
    # truly dead (GET /models answers, chat never does): the 4 failed papers are asked again, the probe fails
    rc, out, _ = _enrich(idx, FakeChat(status=503))
    assert rc == 5 and out["error"]["code"] == "service"
    idx2 = _index(tmp_path, 40, name="idx2")
    rc, out, _ = _enrich(idx2, FakeChat(status=503))
    assert rc == 5 and out["error"]["code"] == "service"


def test_poisoned_papers_on_four_endpoints_with_four_threads(tmp_path):
    idx = _index(tmp_path, 200)
    _set(idx, enrich={"threads": 4})
    urls = [f"http://127.0.0.1:{8400 + i}/v1" for i in range(4)]
    args = [x for u in urls for x in ("--endpoint", u)]
    for _ in range(2):
        with fake_llm(FakeChat(fail_if=_numbered(*range(3, 200, 13)))):  # 16 papers
            rc, out, err = run("run", "enrich", "--index", idx, *args)
        assert rc == 1 and "error" not in out, err
        assert out["numbers"]["failed_by_code"] == {"endpoint_error": 16} and out["numbers"]["records"] == 184


def test_config_error_with_two_endpoints_both_passes(tmp_path):
    import time
    fake = FakeChat(reject_if=lambda u: True, reject_message="json schema not supported")

    def slow(url, body, key):
        if body is not None:
            time.sleep(0.01)
        return fake(url, body, key)

    idx = _index(tmp_path, 30, "--sample", "30", stages=("inventory", "bundle", "chunk"))
    _set(idx, text_forms=["hdr", "hdr_llm"], enrich={"threads": 4})
    for stage in ("enrich", "ctx"):
        fake.calls.clear()
        with fake_llm(slow):
            rc, out, err = run("run", stage, "--index", idx, "--endpoint", URL, "--endpoint", URL2)
        assert rc == 2 and out["error"]["code"] == "config_error", (stage, err)
        assert {c[0].rsplit("/", 2)[0] for c in fake.chat_calls} == {URL, URL2}  # both endpoints answered


def test_ctx_set_aside_sentences_survive_a_failed_redo(tmp_path):
    idx = _index(tmp_path, 3, "--sample", "3", stages=("inventory", "bundle", "chunk"))
    _set(idx, text_forms=["hdr", "hdr_llm"])
    with fake_llm(FakeChat()):
        assert run("run", "ctx", "--index", idx, "--endpoint", URL)[0] == 0
    old = (idx / "chunks" / "ctx-shard-0000.jsonl.gz").read_bytes()
    n = len(_ctx_lines(idx))
    _set(idx, enrich={"ctx_max_tokens": 150})

    class Leak(FakeChat):  # thinking mode leaks: every sentence is invalid
        def __call__(self, url, body, key):
            st, r = super().__call__(url, body, key)
            if body is not None and st == 200:
                r["choices"][0]["message"]["content"] = "<think> hmm"
            return st, r

    with fake_llm(Leak()):
        rc, out, _ = run("run", "ctx", "--index", idx, "--endpoint", URL, "--redo")
    assert rc == 1 and out["numbers"]["failed_by_code"] == {"invalid": n}
    aside = list((idx / "chunks" / ".ctx-profiles").iterdir())
    assert len(aside) == 1 and (aside[0] / "ctx-shard-0000.jsonl.gz").read_bytes() == old  # kept
    _set(idx, enrich={})  # back: they come back without a request
    fake = FakeChat()
    with fake_llm(fake):
        rc, out, err = run("run", "ctx", "--index", idx, "--endpoint", URL, "--redo")
    assert rc == 0 and fake.calls == [] and out["numbers"]["sentences"] == n, err


def test_reground_of_a_record_that_no_longer_validates_asks_again(tmp_path):
    from paperparse_ext.enrich import run as runmod
    idx = _index(tmp_path, 3)
    assert _enrich(idx, FakeChat())[0] == 0
    recs = sorted((idx / "enrich").glob("*/meta-v1__*.json"))
    d = json.loads(recs[0].read_text())
    d["bogus_key"] = 1
    d["profile"]["params"]["run"]["ground_format"] = 0  # to be grounded again: no longer validates
    recs[0].write_text(json.dumps(d))
    fake = FakeChat()
    rc, out, err = _enrich(idx, fake, "--redo")
    assert rc == 0 and len(fake.chat_calls) == 1, err
    d = json.loads(recs[0].read_text())
    assert "bogus_key" not in d and d["profile"]["params"]["run"]["ground_format"] == runmod.GROUND_FORMAT
    assert out["numbers"]["records"] == 3


def test_an_invalid_record_with_a_failing_reask_is_a_failed_paper_without_a_record(tmp_path):
    from paperparse_ext.enrich import run as runmod
    idx = _index(tmp_path, 3)
    assert _enrich(idx, FakeChat())[0] == 0
    rec_path = sorted((idx / "enrich").glob("*/meta-v1__*.json"))[0]
    d = json.loads(rec_path.read_text())
    pid = d["paper_id"]
    d["bogus_key"] = 1
    d["profile"]["params"]["run"]["ground_format"] = 0
    rec_path.write_text(json.dumps(d))
    rc, out, err = _enrich(idx, FakeChat(reject_if=lambda u: True), "--redo")
    assert rc == 1 and "error" not in out, err  # the gate: 1 / 3 failed
    n = out["numbers"]
    assert n["records"] == 2 and n["failed_by_code"] == {"input_rejected": 1} and n["both"] == []
    assert not rec_path.exists() and rec_path.with_name(rec_path.name + ".invalid").is_file()
    assert {c["name"]: c["value"] for c in out["checks"]}["facet_table_mismatch"] == 0
    assert pid not in _facet_papers(idx)
    import sqlite3
    con = sqlite3.connect(idx / "enrich.sqlite")
    try:
        assert con.execute("SELECT COUNT(*) FROM facet WHERE paper_id = ?", (pid,)).fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM enrichment WHERE paper_id = ?", (pid,)).fetchone()[0] == 0
    finally:
        con.close()
    assert runmod.GROUND_FORMAT == 4  # PKG-182: header_path rule (structure first, group headings)
