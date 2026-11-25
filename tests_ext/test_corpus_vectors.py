"""Phase I2: embeddings (mocked OpenRouter), caps + ledger, dense/hybrid/RRF search, rerank,
paper grouping, bundle vectors, and the emphasis-free index copy. No network."""

from __future__ import annotations

import hashlib
import io
import json
import re
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from corpus_helpers import SHA, make_doc, write_parse_dir
from paperparse_ext.corpus import cli
from paperparse_ext.corpus import embed as embed_mod
from paperparse_ext.corpus.chunker import chunk_paper, index_text
from paperparse_ext.corpus.db import EmbedCache, open_db
from paperparse_ext.corpus.embed import EmbedConfig, Embedder, EmbedError, OpenRouterClient, embed_store
from paperparse_ext.corpus.rerank import OpenRouterReranker
from paperparse_ext.corpus.search import rrf, search
from paperparse_ext.corpus.spend import Budget, CapExceeded, month_spent

PID = SHA[:16]
DIM = 16


def bow(text: str, dim: int = DIM) -> list[float]:
    """Deterministic bag-of-words vector: texts sharing words are close."""
    v = np.zeros(dim)
    for w in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    v[0] += 1e-3
    return list(v)


class FakeOR:
    """Mock OpenRouter transport: /embeddings (bag of words) and /rerank."""

    def __init__(self, *, status: int = 200, rerank_status: int = 200):
        self.calls: list[tuple[str, dict]] = []
        self.status = status
        self.rerank_status = rerank_status

    def __call__(self, url, body, key):
        assert key == "test-key"
        self.calls.append((url, body))
        if url.endswith("/embeddings"):
            if self.status != 200:
                return self.status, {"error": {"message": "nope"}}
            dim = body.get("dimensions", DIM)
            data = [{"index": i, "embedding": bow(t, dim)} for i, t in enumerate(body["input"])]
            n_tok = sum(len(t.split()) for t in body["input"])
            return 200, {"data": data, "usage": {"prompt_tokens": n_tok, "cost": n_tok * 1e-8}}
        if url.endswith("/rerank"):
            if self.rerank_status != 200:
                return self.rerank_status, {"error": {"message": "down"}}
            q = body["query"].lower()
            res = [{"index": i, "relevance_score": float(q.split()[0] in d.lower()) - i * 1e-3}
                   for i, d in enumerate(body["documents"])]
            return 200, {"results": sorted(res, key=lambda r: -r["relevance_score"]), "usage": {"cost": 0.001}}
        return 404, {}

    def n(self, path):
        return sum(1 for u, _ in self.calls if u.endswith(path))


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "ledger.jsonl"


def make_embedder(tmp_path, fake, ledger, *, cfg=EmbedConfig("openai/text-embedding-3-small", DIM), **kw):
    return Embedder(cfg, OpenRouterClient("test-key", transport=fake), Budget(ledger),
                    EmbedCache(tmp_path / "cache.sqlite"), **kw)


@pytest.fixture
def store(tmp_path):
    s = open_db(tmp_path / "c.sqlite")
    s.replace_paper(chunk_paper(make_doc()))
    yield s
    s.close()


# ------------------------------------------------------------------ index copy (emphasis stripped)

def test_index_text_strips_emphasis_only():
    assert index_text("**B**idirectional **E**ncoder _x_ *y*") == "Bidirectional Encoder x y"
    assert index_text("$a_i * b_j$ and $$x^*_{k}$$") == "$a_i * b_j$ and $$x^*_{k}$$"
    assert index_text("2 * 3 * 4") == "2 * 3 * 4"


def test_fts_and_embed_copy_stripped_body_untouched(tmp_path):
    doc = make_doc()
    b = next(x for x in doc["blocks"] if x["id"] == "p000-b005")
    b["md"] = b["text"] = "**B**idirectional widgets are everywhere."
    ch = chunk_paper(doc)
    p = next(c for c in ch["chunks"] if "p000-b005" in c["block_ids"])
    assert "**B**idirectional" in p["body"] and "Bidirectional" in p["text_embed"]
    assert "**" not in p["text_embed"]
    s = open_db(tmp_path / "c.sqlite")
    s.replace_paper(ch)
    res = search(s, "bidirectional", mode="bm25")
    assert res["hits"] and res["hits"][0]["text"].startswith("**B**idirectional")
    s.close()


# ------------------------------------------------------------------ embedder: batching, cache, ledger

def test_embed_batches_cache_and_ledger(tmp_path, ledger):
    fake = FakeOR()
    emb = make_embedder(tmp_path, fake, ledger, batch_size=2)
    items = [(f"sha{i}", f"text number {i}") for i in range(5)]
    out = emb.embed(items)
    assert fake.n("/embeddings") == 3 and set(out) == {s for s, _ in items}
    v = out["sha0"]
    assert v.dtype == np.float16 and abs(float(np.linalg.norm(v.astype(np.float32))) - 1) < 1e-2
    body = fake.calls[0][1]
    assert body["model"] == "openai/text-embedding-3-small" and body["dimensions"] == DIM
    lines = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(lines) == 3 and all(e["kind"] == "embed" and e["cost_usd"] > 0 for e in lines)
    assert emb.model_id == f"openai/text-embedding-3-small@{DIM}"
    emb2 = make_embedder(tmp_path, fake, ledger)  # same cache file, new process-like object
    emb2.embed(items)
    assert fake.n("/embeddings") == 3 and emb2.stats["cached"] == 5


def test_command_and_month_caps_block_before_the_call(tmp_path, ledger):
    fake = FakeOR()
    emb = Embedder(EmbedConfig("openai/text-embedding-3-large", DIM), OpenRouterClient("test-key", transport=fake),
                   Budget(ledger, command_cap=1e-6), None)
    with pytest.raises(CapExceeded, match="per-command"):
        emb.embed([("a", "word " * 1000)])
    assert fake.calls == []
    ledger.write_text(json.dumps({"month": __import__("time").strftime("%Y-%m", __import__("time").gmtime()),
                                  "cost_usd": 1.9999}) + "\n")
    assert month_spent(ledger) == pytest.approx(1.9999)
    emb = Embedder(EmbedConfig("openai/text-embedding-3-large", DIM), OpenRouterClient("test-key", transport=fake),
                   Budget(ledger), None)
    with pytest.raises(CapExceeded, match="monthly"):
        emb.embed([("a", "word " * 5000)])
    assert fake.calls == []


def test_http_402_raises_and_nothing_is_booked(tmp_path, ledger):
    emb = make_embedder(tmp_path, FakeOR(status=402), ledger)
    with pytest.raises(EmbedError, match="402"):
        emb.embed([("a", "x")])
    assert not ledger.exists() or ledger.read_text() == ""


def test_load_key_from_file_into_env(tmp_path, monkeypatch):
    f = tmp_path / "k.env"
    f.write_text("export OPENROUTER_API_KEY='sk-abc'\n")
    assert embed_mod.load_key(f) == "sk-abc"
    import os
    assert os.environ["OPENROUTER_API_KEY"] == "sk-abc"
    assert "sk-abc" not in repr(OpenRouterClient("sk-abc"))


# ------------------------------------------------------------------ store vectors + search modes

def test_embed_store_and_replace_keeps_only_current_vectors(tmp_path, store, ledger):
    emb = make_embedder(tmp_path, FakeOR(), ledger)
    r = embed_store(store, emb)
    n = store.counts()["chunk"]
    assert r["stored"] == n and r["error"] is None and store.vector_models() == {emb.model_id: n}
    assert embed_store(store, emb)["missing"] == 0
    doc = make_doc()
    b = next(x for x in doc["blocks"] if x["id"] == "p001-b001")
    b["md"] = b["text"] = "The method has three parts now."
    store.replace_paper(chunk_paper(doc))
    assert store.vector_models()[emb.model_id] == n - 1  # only the changed passage lost its vector
    assert len(store.chunks_for_embedding(emb.model_id)) == 1


def test_rrf():
    fused = rrf([["a", "b", "c"], ["c", "a"]], k=60)
    assert [c for c, _ in fused] == ["a", "c", "b"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_search_modes_and_degradation(tmp_path, store, ledger):
    emb = make_embedder(tmp_path, FakeOR(), ledger)
    embed_store(store, emb)
    res = search(store, "LONGWORD sentence detail", mode="hybrid", embedder=emb)
    assert res["mode"] == "hybrid" and "degraded" not in res and res["model"] == emb.model_id
    assert res["hits"] and "ranks" in res["hits"][0]
    res = search(store, "LONGWORD sentence detail", mode="dense", embedder=emb)
    assert res["mode"] == "dense" and -1.0 <= res["hits"][0]["score"] <= 1.0001
    res = search(store, "LONGWORD", embedder=None, embedder_error="no OpenRouter key")
    assert res["mode"] == "bm25" and res["requested_mode"] == "hybrid"
    assert res["degraded"] == ["dense unavailable: no OpenRouter key"]
    other = make_embedder(tmp_path, FakeOR(), ledger, cfg=EmbedConfig("openai/text-embedding-3-large", 8))
    res = search(store, "LONGWORD", embedder=other)
    assert res["mode"] == "bm25" and "no vectors for openai/text-embedding-3-large@8" in res["degraded"][0]
    broken = make_embedder(tmp_path, FakeOR(status=402), ledger)
    res = search(store, "a brand new query", mode="dense", embedder=broken)
    assert res["mode"] == "bm25" and "402" in res["degraded"][0]


def test_group_by_paper(tmp_path, ledger):
    s = open_db(tmp_path / "two.sqlite")
    for sha in (SHA, "f" * 64):
        doc = make_doc()
        doc["source"]["sha256"] = sha
        s.replace_paper(chunk_paper(doc))
    emb = make_embedder(tmp_path, FakeOR(), ledger)
    embed_store(s, emb)
    res = search(s, "widgets", embedder=emb, group="paper", k=5)
    assert len(res["hits"]) == 2 and len({h["paper_id"] for h in res["hits"]}) == 2
    assert all(h["paper_hits"] >= 1 for h in res["hits"]) and res["group"] == "paper"
    s.close()


def test_rerank_reorders_and_failure_degrades(tmp_path, store, ledger):
    fake = FakeOR()
    emb = make_embedder(tmp_path, fake, ledger)
    embed_store(store, emb)
    budget = Budget(ledger)
    rr = OpenRouterReranker(OpenRouterClient("test-key", transport=fake), budget, "cohere/rerank-v3.5")
    res = search(store, "gadgets widgets", embedder=emb, reranker=rr, k=3)
    assert res["mode"] == "hybrid+rerank" and res["rerank_model"] == "cohere/rerank-v3.5"
    assert "gadgets" in res["hits"][0]["text"].lower()
    sent = [b for u, b in fake.calls if u.endswith("/rerank")][0]
    assert sent["top_n"] == len(sent["documents"]) and len(sent["documents"]) <= 50
    assert budget.spent == pytest.approx(0.001)
    down = OpenRouterReranker(OpenRouterClient("test-key", transport=FakeOR(rerank_status=503)), Budget(ledger))
    res = search(store, "gadgets widgets", embedder=emb, reranker=down, k=3)
    assert res["mode"] == "hybrid" and res["degraded"][0].startswith("rerank unavailable")


# ------------------------------------------------------------------ CLI + bundles

def run(*args) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(buf.getvalue())


def test_cli_add_embeds_bundle_vectors_and_rebuild_reuses_them(tmp_path, monkeypatch):
    fake = FakeOR()
    monkeypatch.setattr(embed_mod, "_http_transport", fake)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    corpus = tmp_path / "corpus"
    rc, out = run("add", write_parse_dir(tmp_path / "out"), "--corpus", corpus, "--dimensions", DIM)
    assert rc == 0 and out["embed"]["error"] is None and out["embed"]["stored"] > 0
    assert out["embed"]["bundles_written"] == 1
    mid = f"openai/text-embedding-3-small@{DIM}"
    b = corpus / "papers" / PID
    man = json.loads((b / "manifest.json").read_text())
    f = man["vectors"][mid]["file"]
    assert man["files"][f]["sha256"] == hashlib.sha256((b / f).read_bytes()).hexdigest()
    arr = np.load(b / f)
    assert arr.dtype == np.float16 and arr.shape == (out["embed"]["stored"], DIM)
    calls = len(fake.calls)

    rc, out = run("rebuild", "--corpus", corpus)
    assert rc == 0 and out["counts"]["vector"] == arr.shape[0] and len(fake.calls) == calls
    rc, res = run("search", "LONGWORD widgets", "--corpus", corpus)
    assert rc == 0 and res["mode"] == "hybrid" and res["model"] == mid  # corpus's only model is used

    rc, out = run("add", write_parse_dir(tmp_path / "out"), "--corpus", corpus, "--no-embed")
    assert rc == 0 and "embed" not in out and (b / f).is_file()
    assert counts_vectors(corpus) == arr.shape[0]  # re-add keeps vectors (texts unchanged)


def counts_vectors(corpus: Path) -> int:
    s = open_db(corpus / "corpus.sqlite")
    try:
        return s.counts()["vector"]
    finally:
        s.close()


def test_cli_without_key_degrades_and_reports(tmp_path):
    corpus = tmp_path / "corpus"
    rc, out = run("add", write_parse_dir(tmp_path / "out"), "--corpus", corpus)
    assert rc == 0 and out["embed"]["skipped"].startswith("no OpenRouter key")
    rc, res = run("search", "LONGWORD", "--corpus", corpus, "--rerank")
    assert rc == 0 and res["mode"] == "bm25"
    assert any(d.startswith("dense unavailable: no OpenRouter key") for d in res["degraded"])
    assert any(d.startswith("rerank unavailable") for d in res["degraded"])
    rc, res = run("embed", "--corpus", corpus, "--dry-run")
    assert rc == 0 and res["missing"] > 0 and res["est_cost_usd"] > 0
    rc, res = run("embed", "--corpus", corpus)
    assert rc == 1 and res["error"]["code"] == "no_key"
    rc, res = run("spend")
    assert rc == 0 and res["month_cap_usd"] == 2.0 and res["command_cap_usd"] == 0.5
