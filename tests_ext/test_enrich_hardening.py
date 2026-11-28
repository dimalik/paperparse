"""PKG-177 review: ``enrich.run`` crash safety, bounded per-paper failures, the exact facet table,
re-grounding without model calls, cut retries, negative probes. Fake local endpoint, no network."""

from __future__ import annotations

import json
import sqlite3

import pytest
from enrich_helpers import PID_A, PID_B, PID_C, SHA_A, SHA_B, SHA_C, make_corpus
from llm_helpers import SERVED, URL, FakeChat, good_meta

from paperparse_ext.enrich import ground, llm, prompt_meta, run, store
from paperparse_ext.enrich.run import failed_path, measure, run_meta, runs_path
from paperparse_ext.enrich.schema import profile_id

PROF = prompt_meta.profile(SERVED)
PROF_ID = profile_id(PROF)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


@pytest.fixture
def corpus(tmp_path):
    c = make_corpus(tmp_path, (SHA_A, SHA_B, SHA_C))
    p = c / "papers" / PID_B / "paper.json"  # paper B is recognised by a word in its abstract
    d = json.loads(p.read_text())
    for b in d["blocks"]:
        if b["role"] == "abstract":
            b["md"] = b["text"] = b["md"] + " PAPERBWORD."
    p.unlink()
    p.write_text(json.dumps(d))
    return c


def is_b(user: str) -> bool:
    return "PAPERBWORD" in user


def _run(corpus, fake, **kw):
    kw.setdefault("workers", 1)
    return run_meta(corpus, endpoints=[URL], model_name=SERVED, transport=fake, **kw)


def _failed(corpus):
    return {r["paper_id"]: r for r in run.read_jsonl(failed_path(corpus, PROF_ID))}


def _facet_papers(corpus):
    con = sqlite3.connect(corpus / "enrich.sqlite")
    try:
        return {p for (p,) in con.execute("SELECT DISTINCT paper_id FROM facet")}
    finally:
        con.close()


# --- 1. crash-safe books -------------------------------------------------------------------------

class Kill(BaseException):
    pass


def test_a_kill_mid_run_leaves_consistent_books_and_resumes(corpus):
    calls = {"n": 0}

    def during(user, body):
        calls["n"] += 1
        if calls["n"] == 2:
            raise Kill("the process is killed")

    with pytest.raises(Kill):
        _run(corpus, FakeChat(during=during))
    recs = [p for p in (PID_A, PID_B, PID_C) if store.record_path(corpus, p, PROF_ID).exists()]
    lines = run.read_jsonl(runs_path(corpus, PROF_ID))
    assert recs == [PID_A] and [r["paper_id"] for r in lines] == [PID_A]  # record and runs line together
    fake = FakeChat()
    out = _run(corpus, fake)
    assert out["requested"] == 2 and out["ok"] == 2 and len(fake.chat_calls) == 2
    assert _facet_papers(corpus) == {PID_A, PID_B, PID_C}


def test_torn_lines_are_skipped(corpus):
    _run(corpus, FakeChat(reject_if=is_b))
    for p in (runs_path(corpus, PROF_ID), failed_path(corpus, PROF_ID)):
        p.write_text(p.read_text() + '{"paper_id": "abc", "ok": tr')
    assert set(_failed(corpus)) == {PID_B}
    out = _run(corpus, FakeChat())
    assert out["requested"] == 1 and _failed(corpus) == {}


def test_runs_log_is_information_only(corpus):
    _run(corpus, FakeChat())
    runs_path(corpus, PROF_ID).unlink()
    fake = FakeChat()
    out = _run(corpus, fake)
    assert fake.chat_calls == [] and out["skipped_current"] == 3


def test_a_record_of_another_backend_or_version_is_asked_again(corpus):
    _run(corpus, FakeChat(), provenance={"backend": "cli", "vllm_version": None})
    req = {"backend": "vllm", "vllm_version": "0.34.0"}
    fake = FakeChat()
    out = _run(corpus, fake, provenance={"backend": "vllm", "vllm_version": "0.34.0"}, require=req)
    assert out["requested"] == 3 and len(fake.chat_calls) == 3
    fake = FakeChat()
    _run(corpus, fake, provenance={"backend": "vllm", "vllm_version": "0.34.0"}, require=req)
    assert fake.chat_calls == []


# --- 2. the exact facet table ------------------------------------------------------------------

def test_stale_bundle_with_a_failed_re_ask_leaves_the_table(corpus):
    _run(corpus, FakeChat())
    assert _facet_papers(corpus) == {PID_A, PID_B, PID_C}
    p = corpus / "papers" / PID_C / "paper.json"
    d = json.loads(p.read_text())
    for b in d["blocks"]:
        if b["role"] == "abstract":
            b["md"] = b["text"] = "Totally different CHANGEDWORD abstract now."
    p.unlink()
    p.write_text(json.dumps(d))
    out = _run(corpus, FakeChat(garbage_if=lambda u: "CHANGEDWORD" in u))
    assert out["failed"] == 1 and store.record_path(corpus, PID_C, PROF_ID).exists()  # the old file stays
    assert _facet_papers(corpus) == {PID_A, PID_B}  # but it is not current: not indexed
    m = measure(corpus, PROF, [PID_A, PID_B, PID_C])
    assert m["records"] == 2 and m["failed"] == 1 and m["both"] == [] and m["missing"] == []
    loaded = run.current_records(corpus, PROF, [PID_A, PID_B, PID_C])
    assert run.table_mismatch(corpus, loaded) == 0


def test_a_dropped_paper_leaves_the_table(corpus):
    _run(corpus, FakeChat())
    out = run.rebuild_exact(corpus, PROF, [PID_A, PID_B])  # the universe without C
    assert out["indexed"] == 2 and _facet_papers(corpus) == {PID_A, PID_B}


def test_table_mismatch_and_digest_see_hand_edits(corpus):
    _run(corpus, FakeChat())
    loaded = run.current_records(corpus, PROF, [PID_A, PID_B, PID_C])
    d0 = run.table_digest(corpus)
    con = sqlite3.connect(corpus / "enrich.sqlite")
    con.execute("DELETE FROM facet")
    con.commit()
    con.close()
    assert run.table_mismatch(corpus, loaded) > 0 and run.table_digest(corpus) != d0
    run.rebuild_exact(corpus, PROF, [PID_A, PID_B, PID_C])
    assert run.table_mismatch(corpus, loaded) == 0 and run.table_digest(corpus) == d0
    con = sqlite3.connect(corpus / "enrich.sqlite")
    con.execute("INSERT INTO facet VALUES('ffffffffffffffff', 'task', 'rogue', 'Rogue', NULL)")
    con.commit()
    con.close()
    assert run.table_mismatch(corpus, loaded) == 1


# --- 3. per-paper failures ----------------------------------------------------------------------

def test_lone_surrogate_is_an_invalid_answer_not_a_crash(corpus):
    def answer(user, attempt):
        return json.dumps(good_meta(user)).replace('"WA"', '"W\\ud83dA"') if is_b(user) else good_meta(user)

    out = _run(corpus, FakeChat(answer=answer))
    assert out["ok"] == 2 and _failed(corpus)[PID_B]["error"] == "invalid"
    assert any("lone surrogate" in e for e in _failed(corpus)[PID_B]["errors"])


def test_render_and_grounding_exceptions_are_internal_failures(corpus, monkeypatch):
    real_render = prompt_meta.render_meta_input

    def render(doc, max_chars=24000):
        if any("PAPERBWORD" in (b.get("md") or "") for b in doc["blocks"]):
            raise KeyError("broken block")
        return real_render(doc, max_chars)

    monkeypatch.setattr(prompt_meta, "render_meta_input", render)
    out = _run(corpus, FakeChat())
    f = _failed(corpus)[PID_B]
    assert out["ok"] == 2 and f["error"] == "internal" and f["errors"][0].startswith("KeyError")
    monkeypatch.setattr(prompt_meta, "render_meta_input", real_render)
    real_compute = store.compute

    def compute(corpus_, rec):
        if rec["paper_id"] == PID_B:
            raise ZeroDivisionError("grounding bug")
        return real_compute(corpus_, rec)

    monkeypatch.setattr(store, "compute", compute)
    _run(corpus, FakeChat())
    f = _failed(corpus)[PID_B]
    assert f["error"] == "internal" and f["errors"][0].startswith("ZeroDivisionError")


def test_context_overflow_and_config_error(tmp_path):
    shas = [f"{i:02x}" * 32 for i in range(1, 22)]
    c = make_corpus(tmp_path, shas)
    fake = FakeChat(reject_if=lambda u: True, reject_message="This model's maximum context length is 16384 tokens")
    with pytest.raises(llm.ConfigError):
        run_meta(c, endpoints=[URL], model_name=SERVED, transport=fake, workers=1)
    assert len(fake.chat_calls) == run.CONFIG_K
    failed = run.read_jsonl(failed_path(c, PROF_ID))
    assert len(failed) == run.CONFIG_K and {f["error"] for f in failed} == {"context_overflow"}


def test_config_error_with_two_endpoints_interleaved(tmp_path):
    """The same server message from two endpoints is the same refusal (the URL is not compared)."""
    import time
    c = make_corpus(tmp_path, [f"{i:02x}" * 32 for i in range(1, 61)])
    fake = FakeChat(reject_if=lambda u: True, reject_message="json schema not supported")

    def slow(url, body, key):
        if body is not None:
            time.sleep(0.02)
        return fake(url, body, key)

    with pytest.raises(llm.ConfigError, match="json schema not supported"):
        run_meta(c, endpoints=[URL, "http://127.0.0.1:8401/v1"], model_name=SERVED, transport=slow, workers=4)
    assert len({u.rsplit("/", 2)[0] for u, _, _ in fake.chat_calls}) == 2 and len(fake.chat_calls) < 60
    failed = run.read_jsonl(failed_path(c, PROF_ID))
    assert {f["error"] for f in failed} == {"input_rejected"} and "rejected" not in failed[0]


def test_two_different_400s_are_input_errors_not_config(tmp_path):
    shas = [f"{i:02x}" * 32 for i in range(1, 22)]
    c = make_corpus(tmp_path, shas)
    out = run_meta(c, endpoints=[URL], model_name=SERVED, transport=FakeChat(reject_if=lambda u: True), workers=1,
                   max_papers=5)
    assert out["failed_by_code"] == {"input_rejected": 5}


def test_retry_that_cannot_fit_the_model_length_is_context_overflow(corpus):
    def answer(user, attempt):
        a = good_meta(user)
        a["oops"] = 1  # invalid: needs the retry with the error list
        return a

    out = _run(corpus, FakeChat(answer=answer), max_model_len=600, max_papers=1)
    assert out["failed_by_code"] == {"context_overflow": 1}


def test_bundle_changed_while_asked_is_not_stored(corpus):
    p = corpus / "papers" / PID_B / "paper.json"

    def during(user, body):
        if is_b(user):
            d = json.loads(p.read_text())
            d["blocks"][1]["md"] += " (edited meanwhile)"
            p.unlink()
            p.write_text(json.dumps(d))

    _run(corpus, FakeChat(during=during))
    assert _failed(corpus)[PID_B]["error"] == "bundle_changed"
    assert not store.record_path(corpus, PID_B, PROF_ID).exists()


def test_a_cut_answer_is_asked_again_with_other_sampling(corpus):
    fake = FakeChat(cut_if=lambda u, b: is_b(u) and b["temperature"] == 0.0)
    out = _run(corpus, fake)
    assert out["ok"] == 3 and out["cut_at_max_tokens"] == 1 and out["ok_after_cut"] == 1
    b_bodies = [c[1] for c in fake.chat_calls if is_b(c[1]["messages"][1]["content"])]
    assert len(b_bodies) == 2 and len(b_bodies[1]["messages"]) == 2  # the same question, not the cut answer
    second = b_bodies[1]
    assert (second["temperature"], second["top_p"], second["top_k"], second["seed"]) == (0.7, 0.8, 20, 20261128)
    assert "presence_penalty" not in second
    rec = json.loads(store.record_path(corpus, PID_B, PROF_ID).read_text())
    assert rec["profile"]["params"]["run"]["sampling"] == {"name": "cut_retry", "seed": 20261128}
    assert measure(corpus, PROF, [PID_A, PID_B, PID_C])["cut_share"] == round(1 / 3, 6)
    fake = FakeChat(cut_if=lambda u, b: is_b(u))  # cut twice (another max_chars: asked again): failed, code cut
    out = _run(corpus, fake, max_chars=20000)
    assert out["failed_by_code"] == {"cut": 1} and _failed(corpus)[PID_B]["error"] == "cut"


def test_think_tag_answer_is_retried(corpus):
    fake = FakeChat(answer=lambda u, n: ("<think>x</think>" + json.dumps(good_meta(u))) if n == 1 else good_meta(u))
    out = _run(corpus, fake)
    assert out["ok"] == 3 and out["ok_after_retry"] == 3


# --- 5. re-grounding without model calls --------------------------------------------------------

def test_ground_format_change_regrounds_without_requests(corpus, monkeypatch):
    _run(corpus, FakeChat())
    rec = json.loads(store.record_path(corpus, PID_A, PROF_ID).read_text())
    assert rec["meta"]["tasks"][0]["grounded"] is True
    monkeypatch.setattr(ground, "fold", lambda s: "")  # a changed fold rule: nothing grounds any more
    monkeypatch.setattr(run, "GROUND_FORMAT", run.GROUND_FORMAT + 1)
    fake = FakeChat()
    out = _run(corpus, fake)
    assert fake.chat_calls == [] and out["regrounded"] == 3
    rec = json.loads(store.record_path(corpus, PID_A, PROF_ID).read_text())
    assert rec["meta"]["tasks"][0]["grounded"] is False and rec["profile"]["params"]["run"]["ground_format"] == run.GROUND_FORMAT
    assert _facet_papers(corpus) == {PID_A, PID_B, PID_C} and "task" not in {
        k for (k,) in sqlite3.connect(corpus / "enrich.sqlite").execute("SELECT kind FROM facet")}


# --- 9. negative probes -------------------------------------------------------------------------

def test_negative_probes_are_numbers(corpus):
    def answer(user, attempt):
        a = good_meta(user)
        ev = a["summary"]["tldr"]["evidence"]
        a["meta"]["datasets"] = [{"name": "ImageNet-21k", "evidence": [{"id": ev[0]["id"], "quote": "We study"}]}]
        return a

    _run(corpus, FakeChat(answer=answer))
    loaded = run.current_records(corpus, PROF, [PID_A, PID_B, PID_C])
    p = run.negative_probes(corpus, loaded)
    assert p["papers"] == 3 and p["short_quote_share"] > 0 and p["name_unsupported_share"] > 0
    assert 0 <= p["other_bundle_grounded_share"] <= 1


def test_keyword_in_text_is_a_facet_column_in_the_digest(corpus):
    def answer(user, attempt):
        a = good_meta(user)
        a["keywords"] = [{"term": "widgets"}, {"term": "Widget Analysis Toolkit Extra"}]  # in text / not in text
        return a

    _run(corpus, FakeChat(answer=answer))
    con = sqlite3.connect(corpus / "enrich.sqlite")
    rows = {(n, t) for n, t in con.execute("SELECT norm, in_text FROM facet WHERE kind='keyword' AND paper_id=?",
                                           (PID_A,))}
    others = {t for (t,) in con.execute("SELECT in_text FROM facet WHERE kind != 'keyword'")}
    con.close()
    assert rows == {("widgets", 1), ("widget analysis toolkit extra", 0)} and others == {None}
    loaded = run.current_records(corpus, PROF, [PID_A, PID_B, PID_C])
    d0 = run.table_digest(corpus)
    con = sqlite3.connect(corpus / "enrich.sqlite")
    con.execute("UPDATE facet SET in_text = 1 - in_text WHERE kind='keyword' AND paper_id=?", (PID_A,))
    con.commit()
    con.close()
    assert run.table_digest(corpus) != d0 and run.table_mismatch(corpus, loaded) > 0  # the flag is checked
    # readers that select the old columns keep working; a file from before gets the column on open
    assert store.facets(corpus, "keyword")
    old = corpus / "old"
    old.mkdir()
    con = sqlite3.connect(old / "enrich.sqlite")
    con.execute("CREATE TABLE facet(paper_id TEXT NOT NULL, kind TEXT NOT NULL, norm TEXT NOT NULL, name TEXT)")
    con.commit()
    con.close()
    store._open(old).close()
    con = sqlite3.connect(old / "enrich.sqlite")
    assert "in_text" in {r[1] for r in con.execute("PRAGMA table_info(facet)")}
    con.close()
