"""PKG-191: the embed stage's hosted arms with ``--mode batch|auto|interactive``, ``--papers`` (the hosted subset)
and only the chunk-dense kinds, against fake provider transports: exactly the chunk-dense records of H, kill and
resume through the stage (create once), mode resolution and refusals, the subset's digest in the input hash (the
mode only in meta), the batch-parity command, and no key anywhere in logs, reports, state, ledger or output."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from batch_fakes import FakeGemini, FakeOpenAI, Killed
from embed_helpers import FakeEndpoint, fake_embed_env
from index_helpers import run
from paperparse_ext.corpus import models
from paperparse_ext.corpus.search import DEFAULT_KINDS
from paperparse_ext.corpus.spend import bulk_spent, pending_reservations
from paperparse_ext.corpus.vecstore import VecStore
from paperparse_ext.corpus.vectors import slug
from paperparse_ext.findbench.hosted_subset import SCHEMA, ids_sha256, write_subset
from paperparse_ext.index import batch_parity, stage_embed
from test_index_embed import _index

SMALL = "openai/text-embedding-3-small@1024"
GEM = "google/gemini-embedding-001@1536"


@pytest.fixture
def sidx(tmp_path, monkeypatch):
    monkeypatch.setattr(stage_embed, "BATCH_POLL_S", 0)
    monkeypatch.setattr(stage_embed, "_sleep", lambda s: None)
    monkeypatch.setattr(batch_parity, "POLL_S", 0)
    monkeypatch.setattr(batch_parity, "_sleep", lambda s: None)
    idx = _index(tmp_path, 30, "--sample", "30", name="sidx")
    cfg = json.loads((idx / "index.json").read_text())
    cfg["dense_kinds"] = ["paper", "passage", "table", "equation", "figure", "section", "table_row", "cite_context"]
    (idx / "index.json").write_text(json.dumps(cfg))
    return idx


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    p = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(p))
    return p


def _records(idx):
    out = []
    for p in sorted((idx / "chunks").glob("shard-*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                out += [(p.name.split(".")[0], c) for c in json.loads(line)["chunks"]]
    return out


def _subset(idx, n=12) -> Path:
    pids = sorted({c["paper_id"] for _, c in _records(idx)})[::2][:n]
    rec = {"schema": SCHEMA, "rule": "test", "subset_min": n, "seed": 0, "build_id": None, "sets": [],
           "counts": {"gold": 0, "total": len(pids)}, "gold_sha256": ids_sha256([]), "paper_ids": pids,
           "sha256": ids_sha256(pids)}
    return write_subset(idx, rec)


def _openai(monkeypatch, **kw):
    fake = FakeOpenAI(1024, **kw)
    monkeypatch.setenv("OPENAI_API_KEY", fake.key)
    monkeypatch.setenv("OPENAI_BASE_URL", fake.base)
    monkeypatch.setattr(stage_embed, "BATCH_TRANSPORT", fake)
    monkeypatch.setattr(batch_parity, "TRANSPORT", fake)
    return fake


def _run(idx, model, *extra, router=None):
    router = router or FakeEndpoint(1536)
    with fake_embed_env(router, idx.parent / "refvec"):
        return run("run", "embed", "--index", idx, "--model", model, *extra)


def test_batch_embeds_exactly_the_chunk_dense_records_of_the_subset(sidx, monkeypatch, ledger):
    fake = _openai(monkeypatch)
    sub = _subset(sidx)
    pids = set(json.loads(sub.read_text())["paper_ids"])
    router = FakeEndpoint(1536)
    rc, out, err = _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2", router=router)
    assert rc == 0, (out, err)
    assert router.calls == []  # nothing through OpenRouter
    n = out["numbers"]
    assert n["mode"] == "batch" and n["mode_requested"] == "batch" and n["batch"]["jobs_created"] == 1
    assert n["kinds"] == [k for k in json.loads((sidx / "index.json").read_text())["dense_kinds"] if k in DEFAULT_KINDS]
    assert "table_row" not in n["kinds"] and "cite_context" not in n["kinds"]
    assert n["papers"] == {"file": "bench/hosted-subset.json", "sha256": ids_sha256(pids), "n": len(pids)}
    vs = VecStore(sidx / "vectors" / slug(SMALL))
    want: dict = {}
    for shard, c in _records(sidx):
        if c["kind"] in DEFAULT_KINDS and c["paper_id"] in pids and (c.get("text_embed") or "").strip():
            want.setdefault(shard, []).append(c["chunk_id"])
    for shard, ids in want.items():
        got, vecs = vs.open_shard(shard)
        assert [i.decode() for i in got.tolist()] == ids and vecs.shape[1] == 1024
    assert sum(len(v) for v in want.values()) == n["vectors"]
    checks = {c["name"]: c for c in out["checks"]}
    assert checks["coverage_id_mismatch"]["value"] == 0 and out["gate"] == "pass"
    meta = vs.meta()
    assert meta["mode"] == "batch" and meta["papers"]["sha256"] == ids_sha256(pids)
    man = json.loads((sidx / "state" / f"embed.{slug(SMALL)}.json").read_text())
    assert man["instance"]["papers"] == "bench/hosted-subset.json"  # relative: portable to the sample copy
    assert not pending_reservations(ledger) and bulk_spent(ledger) > 0 and not fake.files_left()
    # a rerun is current (the cache and the manifest): no new job
    rc, out, _ = _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    assert rc == 0 and fake.creates == 1
    # status rebuilds the instance from its manifest (papers included) and finds it current
    rc, st, _ = run("status", "--index", sidx)
    assert rc == 0


def test_the_mode_is_meta_only_the_subset_digest_is_hashed(sidx, monkeypatch, ledger):
    fake = _openai(monkeypatch)
    sub = _subset(sidx)
    rc, _, err = _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    assert rc == 0, err
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-router-key")
    router = FakeEndpoint(1536)
    rc, out, _ = _run(sidx, SMALL, "--mode", "interactive", "--papers", sub, "--max-usd", "2", router=router)
    assert rc == 0 and router.embed_calls == []  # another mode: the same input hash, nothing to do
    _subset(sidx, n=8)  # another subset: another input
    rc, out, _ = _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    assert rc == 2 and out["error"]["code"] == "inputs_changed"


def test_kill_during_the_stage_then_resume_creates_once(sidx, monkeypatch, ledger):
    fake = _openai(monkeypatch, polls=2, kill_on_poll=1)
    sub = _subset(sidx)
    with pytest.raises(Killed):
        _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    assert fake.creates == 1 and len(pending_reservations(ledger)) == 1
    ev = [json.loads(x) for x in (sidx / "state" / f"embed.{slug(SMALL)}.batch.jsonl").read_text().splitlines()]
    assert ev[-1]["ev"] == "submitted"
    rc, out, err = _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    assert rc == 0, (out, err)
    assert fake.creates == 1 and out["numbers"]["batch"]["waves_resumed"] == 1
    assert not pending_reservations(ledger)


def test_mode_resolution_and_refusals(sidx, monkeypatch, ledger):
    sub = _subset(sidx)
    rc, out, _ = _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    assert rc == 2 and "OPENAI_API_KEY" in out["error"]["message"]
    rc, out, _ = _run(sidx, SMALL, "--papers", sub, "--max-usd", "2")  # auto, no key at all
    assert rc == 2 and "key" in out["error"]["message"]
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-router-key")
    rc, out, _ = _run(sidx, GEM, "--mode", "interactive", "--max-usd", "2")
    assert rc == 2 and "task types" in out["error"]["message"] and "GEMINI_API_KEY" in out["error"]["message"]
    router = FakeEndpoint(1536)
    rc, out, err = _run(sidx, SMALL, "--papers", sub, "--max-usd", "2", router=router)  # auto → OpenRouter, degraded
    assert rc == 0, (out, err)
    assert out["numbers"]["mode"] == "interactive (OpenRouter)" and "OpenRouter interactive" in out["numbers"]["degraded"][0]
    assert router.embed_calls and "degraded" in (sidx / "logs" / f"embed.{slug(SMALL)}.log").read_text()
    rc, out, _ = run("run", "embed", "--index", sidx, "--model", "qwen3-embedding-0.6b", "--mode", "batch")
    assert rc == 2 and "hosted comparison arms" in out["error"]["message"]
    cfg = json.loads((sidx / "index.json").read_text())
    cfg["hosted"] = {"mode": "sometimes"}
    (sidx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = _run(sidx, SMALL, "--max-usd", "2")
    assert rc == 2 and "hosted.mode" in out["error"]["message"]


def test_gemini_batch_with_task_types(sidx, monkeypatch, ledger):
    g = FakeGemini(1536)
    monkeypatch.setenv("GEMINI_API_KEY", g.key)
    monkeypatch.setenv("GEMINI_BASE_URL", g.base)
    monkeypatch.setattr(stage_embed, "BATCH_TRANSPORT", g)
    sub = _subset(sidx, n=4)
    rc, out, err = _run(sidx, GEM, "--papers", sub, "--max-usd", "2")  # auto with the key: batch
    assert rc == 0, (out, err)
    assert out["numbers"]["mode"] == "batch" and g.creates == 1
    assert all(ln["request"]["task_type"] == "RETRIEVAL_DOCUMENT" for ln in g.seen_lines)
    st = stage_embed.STAGE.instance({"model": GEM}, {})
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import Context, load_config
    L = Layout(sidx)
    ins = st.inputs(Context(L, load_config(L), st, {}))
    assert ins["instance"]["model"]["doc_task_type"] == "RETRIEVAL_DOCUMENT"
    loc = stage_embed.STAGE.instance({"model": "qwen3-embedding-0.6b"}, {})
    lins = loc.inputs(Context(L, load_config(L), loc, {}))
    assert "doc_task_type" not in lins["instance"]["model"] and "kinds" not in lins["instance"]  # local: as before
    assert models.spec(GEM).cache_id.endswith("#RETRIEVAL_DOCUMENT")


def test_batch_parity_command(sidx, monkeypatch, ledger):
    rc, out, _ = run("batch-parity", "--index", sidx, "--model", SMALL, "--n", "20")
    assert rc == 2 and out["error"]["code"] == "no_key"
    fake = _openai(monkeypatch)
    _subset(sidx)
    rc, out, err = run("batch-parity", "--index", sidx, "--model", SMALL, "--n", "20")
    assert rc == 0, (out, err)
    assert out["ok"] and out["n"] == 20 and out["min_cosine"] >= 0.999 and out["spent_usd"] < 0.01
    assert (sidx / "reports" / f"batch-parity.{slug(SMALL)}.json").is_file()
    assert fake.creates == 1 and fake.direct_calls >= 1
    rc, out, _ = run("batch-parity", "--index", sidx, "--model", "qwen3-embedding-0.6b")
    assert rc == 2


def test_no_key_in_logs_reports_state_ledger_or_output(sidx, monkeypatch, ledger):
    fake = _openai(monkeypatch)
    g = FakeGemini(1536)
    g.key = "AIza-test-SECRET-gemini-0987654321"
    monkeypatch.setenv("GEMINI_API_KEY", g.key)
    monkeypatch.setenv("GEMINI_BASE_URL", g.base)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-SECRET-router-1111")
    sub = _subset(sidx)
    outs = []
    rc, out, err = _run(sidx, SMALL, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    outs += [json.dumps(out), err]
    assert rc == 0, err
    monkeypatch.setattr(stage_embed, "BATCH_TRANSPORT", g)
    rc, out, err = _run(sidx, GEM, "--mode", "batch", "--papers", sub, "--max-usd", "2")
    outs += [json.dumps(out), err]
    assert rc == 0, err
    rc, out, err = run("batch-parity", "--index", sidx, "--model", SMALL, "--n", "10")
    outs += [json.dumps(out), err]
    failing = FakeOpenAI(1024, outcomes=("failed",))  # an error path too
    monkeypatch.setattr(stage_embed, "BATCH_TRANSPORT", failing)
    rc, out, err = _run(sidx, "openai/text-embedding-3-large@1024", "--mode", "batch", "--papers", sub, "--max-usd", "2")
    outs += [json.dumps(out), err]
    assert rc == 1 and out["error"]["code"] == "batch"
    keys = [fake.key, g.key, "sk-or-test-SECRET-router-1111"]
    files = [p for p in sidx.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".log", ".shas")]
    files.append(ledger)
    assert any(p.name.endswith(".batch.jsonl") for p in files) and any(p.suffix == ".log" for p in files)
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        for k in keys:
            assert k not in text, (p, k[:6])
    for o in outs:
        for k in keys:
            assert k not in o
