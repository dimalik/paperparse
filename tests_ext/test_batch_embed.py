"""PKG-191: provider batch embeddings with fake OpenAI / Gemini transports (no network, no spend): upload / create /
poll for succeeded, failed, expired and partial jobs (error file), download and parse by custom_id / key / order,
vector validation, file deletion, kill and resume (create called once), committed reservations in the ledger,
waves under the enqueued-token budget, the direct interactive clients and the parity check."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from batch_fakes import FakeGemini, FakeOpenAI, Killed, unit
from paperparse_ext.corpus import batch_embed as B
from paperparse_ext.corpus import models
from paperparse_ext.corpus.spend import BULK_CEILING, Budget, CapExceeded, bulk_spent, month_spent, \
    pending_reservations

SMALL = "openai/text-embedding-3-small@1024"
GEM = "google/gemini-embedding-001@1536"


def _items(n, tag="t"):
    texts = [f"{tag} text number {i} about widgets" for i in range(n)]
    return [(hashlib.sha256(t.encode()).hexdigest(), t) for t in texts]


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "ledger.jsonl"


class Sink:
    def __init__(self):
        self.v = {}

    def have(self, shas):
        return set(shas) & set(self.v)

    def put(self, d):
        self.v.update(d)


def _run(client, items, tmp_path, ledger, sink=None, **kw):
    sink = sink or Sink()
    budget = Budget(ledger, scope="bulk", command_cap=kw.pop("cap", 1.0))
    st = B.run_batches(client, items, state=B.WaveState(tmp_path / "state" / "x.batch.jsonl"), budget=budget,
                       have=sink.have, put=sink.put, price=kw.pop("price", 1e-6), sleep=lambda s: None, poll_s=0,
                       **kw)
    return st, sink, budget


def _openai(monkeypatch, **kw):
    fake = FakeOpenAI(1024, **kw)
    monkeypatch.setenv("OPENAI_API_KEY", fake.key)
    monkeypatch.setenv("OPENAI_BASE_URL", fake.base)
    return fake, B.batch_client(models.spec(SMALL), fake)


def _gemini(monkeypatch, **kw):
    fake = FakeGemini(1536, **kw)
    monkeypatch.setenv("GEMINI_API_KEY", fake.key)
    monkeypatch.setenv("GEMINI_BASE_URL", fake.base)
    return fake, B.batch_client(models.spec(GEM), fake)


def _check_vectors(sink, items, dim):
    assert set(sink.v) == {s for s, _ in items}
    for s, t in items:
        v = sink.v[s]
        assert v.shape == (dim,) and abs(np.linalg.norm(v) - 1) < 1e-5
        assert np.allclose(v, unit(t, dim), atol=1e-5)  # mapped to the right text (output order reversed)


# --- OpenAI ------------------------------------------------------------------------------------------------------

def test_openai_succeeded_maps_by_custom_id_settles_and_deletes(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch)
    items = _items(12)
    st, sink, budget = _run(client, items, tmp_path, ledger)
    _check_vectors(sink, items, 1024)
    assert fake.creates == 1 and st["jobs_created"] == 1 and st["embedded"] == 12
    line = json.loads(fake.files["file-in1"].decode().splitlines()[0])
    assert line["custom_id"] == items[0][0] and line["body"] == {"model": "text-embedding-3-small",
                                                                 "input": items[0][1], "encoding_format": "float",
                                                                 "dimensions": 1024}
    assert sorted(fake.deleted) == sorted(fake.files) and not fake.files_left()  # input and output deleted
    lines = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert lines[0]["status"] == "pending" and lines[0]["reserved_usd"] > 0 and lines[1]["settles"] == \
        lines[0]["reservation_id"]
    assert lines[1]["cost_usd"] == pytest.approx(12 * 7 * 1e-6)  # usage tokens × price
    assert bulk_spent(ledger) == pytest.approx(12 * 7 * 1e-6) and not pending_reservations(ledger)
    assert budget.spent == pytest.approx(12 * 7 * 1e-6) and budget.committed == 0
    assert month_spent(ledger) == 0.0


def test_openai_partial_with_error_file_resubmits_the_failed_lines(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch, outcomes=("partial", "completed"), bad=lambda t: t.endswith("3 about widgets"))
    items = _items(8)
    st, sink, _ = _run(client, items, tmp_path, ledger)
    _check_vectors(sink, items, 1024)
    assert fake.creates == 2 and st["failed_lines"] == 1
    second = [json.loads(x) for f in fake.files if f.startswith("file-in") and f != "file-in1"
              for x in fake.files[f].decode().splitlines()]
    assert [x["body"]["input"] for x in second] == ["t text number 3 about widgets"]
    assert not fake.files_left()  # the error file is deleted too
    ev = [json.loads(x) for x in (tmp_path / "state" / "x.batch.jsonl").read_text().splitlines()]
    assert [e["ev"] for e in ev] == ["wave", "uploaded", "submitted", "done", "wave", "uploaded", "submitted", "done"]
    assert ev[3]["failed"] == 1 and "input rejected" in ev[3]["failed_sample"][0]


def test_openai_failed_job_stops_settles_and_deletes(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch, outcomes=("failed",))
    with pytest.raises(B.BatchError, match="failed: input file failed validation"):
        _run(client, _items(4), tmp_path, ledger)
    assert not pending_reservations(ledger) and bulk_spent(ledger) == 0.0
    assert not fake.files_left()


def test_openai_expired_job_keeps_its_partial_output_and_resubmits_the_rest(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch, outcomes=("expired", "completed"))
    items = _items(10)
    st, sink, _ = _run(client, items, tmp_path, ledger)
    _check_vectors(sink, items, 1024)
    assert fake.creates == 2 and st["embedded"] == 10
    second = [f for f in fake.files if f.startswith("file-in") and f != "file-in1"]
    assert len(fake.files[second[0]].decode().splitlines()) == 5


@pytest.mark.parametrize("kind", ["nan", "narrow"])
def test_every_vector_is_validated(monkeypatch, tmp_path, ledger, kind):
    fake, client = _openai(monkeypatch, outcomes=(kind,))
    items = _items(3)
    with pytest.raises(B.BatchError, match="failed in 3 batch attempts"):
        _run(client, items, tmp_path, ledger)
    assert fake.creates == 3  # the bad line went again twice, then the run stops


def test_kill_while_polling_then_resume_creates_the_job_once(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch, polls=2, kill_on_poll=1)
    items = _items(6)
    sink = Sink()
    with pytest.raises(Killed):
        _run(client, items, tmp_path, ledger, sink=sink)
    ev = [json.loads(x) for x in (tmp_path / "state" / "x.batch.jsonl").read_text().splitlines()]
    assert [e["ev"] for e in ev] == ["wave", "uploaded", "submitted"]  # the job id is recorded before any poll
    assert fake.creates == 1 and len(pending_reservations(ledger)) == 1
    pending = bulk_spent(ledger)
    assert pending > 0  # the reservation counts while the job runs
    st, sink, budget = _run(client, items, tmp_path, ledger, sink=sink)
    assert fake.creates == 1 and st["jobs_created"] == 0 and st["waves_resumed"] == 1
    _check_vectors(sink, items, 1024)
    assert not pending_reservations(ledger) and bulk_spent(ledger) == pytest.approx(6 * 7 * 1e-6)
    assert budget.spent == 0.0  # an earlier command's reservation: not this command's spend


def test_a_create_whose_answer_was_lost_is_found_not_repeated(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch)
    items = _items(4)
    real = B.WaveState.append

    def lose_submitted(self, ev):
        if ev.get("ev") == "submitted":
            raise Killed("killed between create and the state line")
        real(self, ev)
    monkeypatch.setattr(B.WaveState, "append", lose_submitted)
    with pytest.raises(Killed):
        _run(client, items, tmp_path, ledger)
    monkeypatch.setattr(B.WaveState, "append", real)
    st, sink, _ = _run(client, items, tmp_path, ledger)
    assert fake.creates == 1 and fake.uploads == 1
    _check_vectors(sink, items, 1024)


def test_waves_follow_the_enqueued_token_budget(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch)
    items = _items(10)
    per = B._est_tokens(items[0][1])
    st, sink, _ = _run(client, items, tmp_path, ledger, wave_tokens=per * 3)
    assert st["waves_submitted"] == 4 and fake.creates == 4  # 3 + 3 + 3 + 1
    _check_vectors(sink, items, 1024)
    ev = [json.loads(x) for x in (tmp_path / "state" / "x.batch.jsonl").read_text().splitlines() if '"wave"' in x]
    assert all(e["tokens_est"] <= per * 3 for e in ev if e["ev"] == "wave")


def test_a_job_still_running_is_pending_and_resumes(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch, polls=5)
    items = _items(3)
    clock = iter(range(0, 10_000, 100))
    with pytest.raises(B.BatchPending, match="rerun the same command"):
        _run(client, items, tmp_path, ledger, max_wait_s=150, clock=lambda: next(clock))
    st, sink, _ = _run(client, items, tmp_path, ledger)
    assert fake.creates == 1
    _check_vectors(sink, items, 1024)


def test_a_cap_stops_before_the_wave_is_submitted(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch)
    with pytest.raises(CapExceeded):
        _run(client, _items(50), tmp_path, ledger, cap=1e-5, price=1e-6)
    assert fake.creates == 0 and fake.uploads == 0 and not ledger.exists()


# --- Gemini ------------------------------------------------------------------------------------------------------

def test_gemini_succeeded_task_type_width_and_renormalised(monkeypatch, tmp_path, ledger):
    fake, client = _gemini(monkeypatch)
    items = _items(5, "g")
    st, sink, _ = _run(client, items, tmp_path, ledger)
    _check_vectors(sink, items, 1536)
    r = fake.seen_lines[0]
    assert r["key"] == items[0][0]
    assert r["request"][B.GEMINI_TASK_FIELD] == "RETRIEVAL_DOCUMENT" and r["request"][B.GEMINI_DIM_FIELD] == 1536
    assert r["request"][B.GEMINI_TRUNCATE_FIELD] is True
    assert all(c[2].get("x-goog-api-key") == fake.key for c in fake.calls if "upload_id" not in c[1])
    assert not fake.files_left() and fake.creates == 1


def test_gemini_results_without_key_are_mapped_by_input_order(monkeypatch, tmp_path, ledger):
    fake, client = _gemini(monkeypatch, keyless=True)
    items = _items(4, "o")
    _, sink, _ = _run(client, items, tmp_path, ledger)
    _check_vectors(sink, items, 1536)


def test_gemini_failed_expired_and_partial(monkeypatch, tmp_path, ledger):
    fake, client = _gemini(monkeypatch, outcomes=("failed",))
    with pytest.raises(B.BatchError, match="failed"):
        _run(client, _items(2, "f"), tmp_path / "a", ledger)
    fake, client = _gemini(monkeypatch, outcomes=("expired", "completed"))
    items = _items(3, "e")
    st, sink, _ = _run(client, items, tmp_path / "b", ledger)
    assert fake.creates == 2 and st["embedded"] == 3  # an expired job has no results: everything again
    _check_vectors(sink, items, 1536)
    fake, client = _gemini(monkeypatch, outcomes=("partial", "completed"), bad=lambda t: t.startswith("p text number 1 "))
    items = _items(3, "p")
    st, sink, _ = _run(client, items, tmp_path / "c", ledger)
    assert fake.creates == 2 and st["failed_lines"] == 1
    _check_vectors(sink, items, 1536)


def test_gemini_kill_and_resume_create_once(monkeypatch, tmp_path, ledger):
    fake, client = _gemini(monkeypatch, polls=1, kill_on_poll=1)
    items = _items(3, "k")
    sink = Sink()
    with pytest.raises(Killed):
        _run(client, items, tmp_path, ledger, sink=sink)
    _run(client, items, tmp_path, ledger, sink=sink)
    assert fake.creates == 1
    _check_vectors(sink, items, 1536)


# --- ledger semantics ----------------------------------------------------------------------------------------------

def test_committed_reservations_count_until_settled_across_commands(ledger):
    a = Budget(ledger, scope="bulk", command_cap=10.0)
    rid = a.commit(3.0, kind="embed-batch")
    assert bulk_spent(ledger) == 3.0 and a.bulk_total() == pytest.approx(3.0)
    with pytest.raises(CapExceeded, match="per-command"):
        a.commit(7.5)  # 3 pending + 7.5 > the command cap 10
    b = Budget(ledger, scope="bulk", command_cap=BULK_CEILING)  # another command sees the pending line
    with pytest.raises(CapExceeded, match="bulk ceiling"):
        b.reserve(BULK_CEILING - 2.0)
    b.settle(rid, 0.5)  # settled by the other command (a resumed job): not its own spend
    assert b.spent == 0.0 and bulk_spent(ledger) == pytest.approx(0.5) and not pending_reservations(ledger)
    b.reserve(BULK_CEILING - 1.0)  # room again
    assert month_spent(ledger) == 0.0  # bulk lines never count in the everyday month
    e = Budget(ledger, month_cap=2.0, command_cap=1.0)  # everyday: pending lines count in the month too
    e.commit(0.4)
    assert month_spent(ledger) == pytest.approx(0.4)
    with pytest.raises(CapExceeded, match="per-command"):
        e.reserve(0.7)


def test_an_unsettled_reservation_keeps_counting(ledger):
    Budget(ledger, scope="bulk", command_cap=5.0).commit(4.0)
    assert bulk_spent(ledger) == 4.0
    assert Budget(ledger, scope="bulk", command_cap=5.0).bulk_total() == 4.0


# --- direct interactive and parity ----------------------------------------------------------------------------------

def test_direct_clients_and_parity(monkeypatch, tmp_path, ledger):
    from paperparse_ext.corpus.spend import Budget as Bu
    fake, client = _openai(monkeypatch)
    budget = Bu(ledger, scope="bulk", command_cap=0.01)
    emb = B.direct_embedder(SMALL, budget, transport=fake)
    texts = [f"parity text {i}" for i in range(20)]
    out = B.parity(models.spec(SMALL), texts, batch=client, interactive=emb,
                   state=B.WaveState(tmp_path / "p.jsonl"), budget=budget, sleep=lambda s: None, poll_s=0)
    assert out["ok"] and out["n"] == 20 and out["min_cosine"] >= 0.999 and fake.direct_calls == 1
    assert budget.spent < 0.01
    g, gclient = _gemini(monkeypatch)
    gemb = B.direct_embedder(GEM, budget, transport=g)
    out = B.parity(models.spec(GEM), texts[:5], batch=gclient, interactive=gemb,
                   state=B.WaveState(tmp_path / "g.jsonl"), budget=budget, sleep=lambda s: None, poll_s=0)
    assert out["ok"]
    r = g.direct_bodies[0]["requests"][0]
    assert r["taskType"] == "RETRIEVAL_DOCUMENT" and r["outputDimensionality"] == 1536
    q = B.direct_embedder(GEM, budget, purpose="query", transport=g)
    q.embed_query("what is a widget")
    assert g.direct_bodies[-1]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"


def test_query_embedder_routes_task_type_arms_direct(monkeypatch):
    from paperparse_ext.corpus.embed import query_embedder
    qe = query_embedder(GEM)
    assert qe.embedder is None and "GEMINI_API_KEY" in qe.detail
    g = FakeGemini(1536)
    monkeypatch.setenv("GEMINI_API_KEY", g.key)
    monkeypatch.setenv("GEMINI_BASE_URL", g.base)
    qe = query_embedder(GEM, direct_transport=g)
    assert qe.source == "hosted" and qe.embedder.model_id == GEM
    v = qe.embedder.embed_query("q")
    assert v.shape == (1536,) and g.direct_bodies[-1]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    # OpenAI arms keep OpenRouter unless asked (no key here: the reason names OpenRouter)
    assert "OpenRouter" in query_embedder(SMALL).detail


def test_no_key_in_reprs_or_errors(monkeypatch, tmp_path, ledger):
    fake, client = _openai(monkeypatch)
    assert fake.key not in repr(client) and fake.key not in repr(client.http)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-wrong-key-zzzzzzzzzz")
    bad = B.batch_client(models.spec(SMALL), fake)
    with pytest.raises(B.BatchError) as e:
        _run(bad, _items(1), tmp_path, ledger)
    assert "sk-wrong" not in str(e.value) and fake.key not in str(e.value)


def test_key_goes_only_to_the_configured_base(monkeypatch):
    seen = []

    def t(method, url, headers, data):
        seen.append((url, dict(headers)))
        return 200, {}, b"{}"
    h = B._Http("gemini", "sk-k", "https://a.test", t)
    h.request("GET", "https://a.test/v1beta/x")
    h.request("POST", "https://elsewhere.test/upload?id=1")
    assert seen[0][1].get("x-goog-api-key") == "sk-k" and "x-goog-api-key" not in seen[1][1]
