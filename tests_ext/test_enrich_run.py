"""PKG-177: ``enrich.run.run_meta`` on a three-paper corpus with a fake local endpoint — records,
grounding by ``store.put``, retry and failed list, resume, input errors, bundles untouched."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest
from enrich_helpers import PID_A, PID_B, PID_C, SHA_A, SHA_B, SHA_C, make_corpus
from llm_helpers import SERVED, URL, FakeChat, good_meta

from paperparse_ext.enrich import llm, prompt_meta, store
from paperparse_ext.enrich.run import failed_path, measure, run_meta, runs_path
from paperparse_ext.enrich.schema import profile_id, validate

PROF = prompt_meta.profile(SERVED)
PROF_ID = profile_id(PROF)


@pytest.fixture
def corpus(tmp_path):
    return make_corpus(tmp_path, (SHA_A, SHA_B, SHA_C))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


def _snapshot(corpus):
    root = corpus / "papers"
    return {str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size)
            for p in root.rglob("*") if p.is_file()}


def _run(corpus, fake, **kw):
    kw.setdefault("workers", 2)
    return run_meta(corpus, endpoints=[URL], model_name=SERVED, transport=fake, **kw)


def _rec(corpus, pid):
    return json.loads(store.record_path(corpus, pid, PROF_ID).read_text())


def test_records_grounded_stored_indexed_and_bundles_untouched(corpus):
    before = _snapshot(corpus)
    fake = FakeChat()
    out = _run(corpus, fake)
    assert out["ok"] == 3 and out["failed"] == 0 and out["ok_first_try"] == 3 and len(fake.chat_calls) == 3
    assert _snapshot(corpus) == before  # nothing under papers/ created or modified
    for pid in (PID_A, PID_B, PID_C):
        rec = _rec(corpus, pid)
        assert validate(rec) == [] and prompt_meta.base_profile(rec["profile"]) == PROF and rec["facts"] == []
        assert rec["profile"]["params"]["run"] == {"ground_format": 3, "sampling": {"name": "greedy", "seed": 20261127}}
        assert rec["usage"]["cost_usd"] == 0 and rec["usage"]["tokens_in"] > 0 and "created" not in rec
        assert rec["stats"]["meta_items"] == 2 and rec["stats"]["meta_grounded"] == 2
        assert rec["summary"]["tldr"]["grounded"] is True
    assert store.current_profile(corpus) == PROF_ID
    assert failed_path(corpus, PROF_ID).read_text() == ""
    assert len(runs_path(corpus, PROF_ID).read_text().splitlines()) == 3
    m = measure(corpus, PROF, [PID_A, PID_B, PID_C])
    assert m["records"] == 3 and m["valid_share"] == 1.0 and m["meta_grounded_share"] == 1.0
    assert m["keywords_per_paper"] == {"mean": 3.0, "min": 3, "max": 3}
    assert m["facets_top"]["task"] == [["widget study", 3]] and m["missing"] == [] and m["both"] == []


def test_records_are_byte_identical_for_equal_answers(tmp_path):
    a = make_corpus(tmp_path / "a", (SHA_A,))
    b = make_corpus(tmp_path / "b", (SHA_A,))
    _run(a, FakeChat())
    _run(b, FakeChat(), workers=5)
    assert store.record_path(a, PID_A, PROF_ID).read_bytes() == store.record_path(b, PID_A, PROF_ID).read_bytes()


def test_ungrounded_item_kept_flagged_and_not_in_the_facet_table(corpus):
    def answer(user, attempt):
        a = good_meta(user)
        a["meta"]["datasets"] = [{"name": "PhantomSet", "evidence": [{"id": "b:p000-b003", "quote": "not in it"}]}]
        return a

    _run(corpus, FakeChat(answer=answer), max_papers=1)
    rec = _rec(corpus, PID_A)
    ds = rec["meta"]["datasets"][0]
    assert ds["grounded"] is False and ds["evidence"][0]["found"] is False
    con = sqlite3.connect(corpus / "enrich.sqlite")
    kinds = {k for (k,) in con.execute("SELECT kind FROM facet WHERE paper_id=?", (PID_A,))}
    names = {n for (n,) in con.execute("SELECT norm FROM facet WHERE kind='dataset'")}
    con.close()
    assert "task" in kinds and "phantomset" not in names


@pytest.mark.parametrize("bad", ["unknown_key", "no_keywords"])
def test_invalid_answer_retried_once_then_listed_as_failed(corpus, bad):
    def answer(user, attempt):
        a = good_meta(user)
        if _is_b(user):  # paper B always answers wrongly
            if bad == "unknown_key":
                a["confidence"] = 0.9
            else:
                del a["keywords"]
        return a

    fake = FakeChat(answer=answer)
    out = _run(corpus, fake)
    assert out["ok"] == 2 and out["failed"] == 1
    b_calls = [c for c in fake.chat_calls if _is_b(c[1]["messages"][1]["content"])]
    assert len(b_calls) == 2  # one retry, with the error list
    retry = b_calls[1][1]["messages"]
    assert retry[-1]["role"] == "user" and "rejected" in retry[-1]["content"]
    assert ("confidence: unknown key" if bad == "unknown_key" else "keywords: required list") in retry[-1]["content"]
    failed = [json.loads(x) for x in failed_path(corpus, PROF_ID).read_text().splitlines()]
    assert [f["paper_id"] for f in failed] == [PID_B] and failed[0]["error"] == "invalid"
    assert not store.record_path(corpus, PID_B, PROF_ID).exists()


_B_MARK = {"value": None}


def _is_b(user: str) -> bool:
    return _B_MARK["value"] is not None and _B_MARK["value"] in user


@pytest.fixture(autouse=True)
def mark_b(corpus):
    """Paper B's input is recognised by a word written into its abstract."""
    p = corpus / "papers" / PID_B / "paper.json"
    d = json.loads(p.read_text())
    for blk in d["blocks"]:
        if blk["role"] == "abstract":
            blk["md"] = blk["text"] = blk["md"] + " PAPERBWORD."
    p.unlink()  # break a possible hard link before writing
    p.write_text(json.dumps(d))
    _B_MARK["value"] = "PAPERBWORD"
    yield
    _B_MARK["value"] = None


def test_a_good_second_answer_is_stored(corpus):
    fake = FakeChat(answer=lambda u, n: "garbage" if (_is_b(u) and n == 1) else good_meta(u))
    out = _run(corpus, fake)
    assert out["ok"] == 3 and out["ok_after_retry"] == 1 and out["failed"] == 0
    assert _rec(corpus, PID_B)["usage"]["tokens_in"] > _rec(corpus, PID_A)["usage"]["tokens_in"]  # both attempts


def test_resume_makes_no_request_and_a_changed_bundle_runs_again(corpus):
    _run(corpus, FakeChat())
    fake = FakeChat()
    out = _run(corpus, fake)
    assert fake.chat_calls == [] and out["skipped_current"] == 3 and out["requested"] == 0
    p = corpus / "papers" / PID_C / "paper.json"
    d = json.loads(p.read_text())
    d["blocks"][1]["md"] += " (revised)"
    p.unlink()
    p.write_text(json.dumps(d))
    fake = FakeChat()
    out = _run(corpus, fake)
    assert len(fake.chat_calls) == 1 and out["requested"] == 1 and "(revised)" in fake.chat_calls[0][1]["messages"][1]["content"]
    # other parameters = another profile's records: every paper again
    fake = FakeChat()
    out = _run(corpus, fake, max_chars=5000)
    assert len(fake.chat_calls) == 3


def test_input_rejected_is_a_paper_failure_not_an_endpoint_failure(corpus):
    fake = FakeChat(reject_if=_is_b)
    out = _run(corpus, fake, workers=1)
    assert out["ok"] == 2 and out["input_rejected"] == 1 and out["endpoints"][0]["dropped"] is False
    failed = [json.loads(x) for x in failed_path(corpus, PROF_ID).read_text().splitlines()]
    assert failed[0]["paper_id"] == PID_B and failed[0]["error"] == "input_rejected"
    assert sum(_is_b(c[1]["messages"][1]["content"]) for c in fake.chat_calls) == 1  # never retried
    # the next run asks again only for the failed paper, and a success clears the list
    fake = FakeChat()
    _run(corpus, fake)
    assert len(fake.chat_calls) == 1 and failed_path(corpus, PROF_ID).read_text() == ""


def test_a_poisoned_paper_is_a_bounded_failure_not_a_pool_death(corpus):
    """One paper whose request always fails (HTTP 503): 3 attempts, then ``endpoint_error``; the endpoint
    is not dropped and the others finish."""
    fake = FakeChat(fail_if=_is_b)
    out = _run(corpus, fake, workers=1)
    assert out["ok"] == 2 and out["failed_by_code"] == {"endpoint_error": 1}
    assert out["endpoints"][0]["dropped"] is False
    assert sum(_is_b(c[1]["messages"][1]["content"]) for c in fake.chat_calls) == 3 * 3  # 3 attempts × (1 + 2 retries)
    failed = [json.loads(x) for x in failed_path(corpus, PROF_ID).read_text().splitlines()]
    assert [(f["paper_id"], f["error"]) for f in failed] == [(PID_B, "endpoint_error")]


def test_endpoint_down_is_service_down_and_resumes(corpus):
    """Three distinct papers fail in a row: the endpoint is down (not three poisoned papers)."""
    with pytest.raises(llm.ServiceDown):
        _run(corpus, FakeChat(status=503), workers=1)
    assert not store.record_path(corpus, PID_A, PROF_ID).exists()
    assert failed_path(corpus, PROF_ID).read_text() == ""  # the books are written; nothing failed per paper
    out = _run(corpus, FakeChat())
    assert out["requested"] == 3 and out["ok"] == 3


def test_hosted_url_is_refused_before_any_request(corpus):
    fake = FakeChat()
    with pytest.raises(llm.NotLocal):
        run_meta(corpus, endpoints=["https://openrouter.ai/api/v1"], model_name=SERVED, transport=fake)
    assert fake.calls == [] and not (corpus / "enrich").exists()


def test_paper_selection_and_cli(corpus, capsys):
    from paperparse_ext.enrich.cli import main
    old = llm.TRANSPORT
    llm.TRANSPORT = FakeChat()
    try:
        code = main(["--corpus", str(corpus), "run-meta", "--endpoint", URL, "--paper", PID_C[:6], "--workers", "1"])
        out = json.loads(capsys.readouterr().out)
        assert code == 0 and out["requested"] == 1 and out["profile"]["model"] == SERVED  # from GET /models
        assert out["measure"]["records"] == 1 and out["measure"]["meta_grounded_share"] == 1.0
        code = main(["--corpus", str(corpus), "run-meta", "--endpoint", "https://api.openai.com/v1"])
        assert code == 2 and json.loads(capsys.readouterr().out)["error"]["code"] == "not_local"
    finally:
        llm.TRANSPORT = old
    assert os.listdir(corpus / "enrich")
