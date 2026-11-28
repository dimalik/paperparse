"""PKG-179: ``query_reranker`` (local → hosted fallback → none, each visible), the ``search --rerank`` CLI,
``rerank-parity``, ``paperparse-index rerank-smoke`` (real loopback server), the rerank serve profiles and
``serve-model.sh`` (unsupported profiles, the composite ``query`` profile with a reranker). No GPU, no network."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import threading
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from lex_helpers import fixture_docs

import paperparse_ext.corpus.embed as embed_mod
from paperparse_ext.corpus import cli as corpus_cli
from paperparse_ext.corpus import rerank as rr_mod
from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.rerank import (RERANK_MODELS, EndpointReranker, OpenRouterReranker,
                                          default_query_reranker, query_reranker)
from paperparse_ext.corpus.search import search
from paperparse_ext.index import cli as index_cli

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "serve" / "profiles.json"
LOCK = REPO / "serve" / "vllm.lock"
SMOKE = REPO / "serve" / "rerank-smoke.json"
URL = "http://127.0.0.1:8500/v1"


class FakeOR:
    """OpenRouter ``/rerank``: score = document length; records calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, url, body, key):
        self.calls.append((url, body, key))
        assert key == "test-key"
        return 200, {"results": [{"index": i, "relevance_score": float(len(d))}
                                 for i, d in enumerate(body["documents"])], "usage": {"cost": 0.0}}


def no_status(profile):
    return []


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "c.sqlite"
    s = open_db(p)
    for d in fixture_docs(6):
        s.replace_paper(chunk_paper(d))
    s.close()
    return p


# --- resolution -----------------------------------------------------------------------------------

def test_local_endpoint_present_gives_local(monkeypatch):
    r, src, why = query_reranker("qwen3-reranker-4b", status_fn=lambda p: [{"up": True, "port": 8600,
                                                                           "url": "http://127.0.0.1:8600/v1"}])
    assert isinstance(r, EndpointReranker) and src == "local" and r.source == "local"
    assert r.bases == ["http://127.0.0.1:8600/v1"] and r.model_id == "qwen3-reranker-4b" and "8600" in why
    seen = []
    r, src, _ = query_reranker("qwen3-reranker-4b", status_fn=lambda p: seen.append(p) or [])
    assert seen == ["rerank-qwen3-4b"] and r is None
    monkeypatch.setenv("PAPERPARSE_RERANK_ENDPOINT", "http://127.0.0.1:8601/v1, http://127.0.0.1:8602/v1")
    r, src, _ = query_reranker("qwen3-reranker-4b", status_fn=no_status)
    assert src == "local" and r.bases == ["http://127.0.0.1:8601/v1", "http://127.0.0.1:8602/v1"]
    r, src, _ = query_reranker("qwen3-reranker-4b", endpoints=["http://127.0.0.1:8603/v1"])  # explicit first
    assert r.bases == ["http://127.0.0.1:8603/v1"]
    with pytest.raises(ValueError):
        query_reranker("qwen3-reranker-4b", endpoints=["http://example.org/v1"])
    r, _, _ = query_reranker("nemotron-3.5-rerank-8b", endpoints=[URL])
    assert r.api == "classify" and r.path == "/classify"


def test_absent_with_a_key_gives_the_hosted_fallback_and_search_says_so(monkeypatch, db):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake = FakeOR()
    r, src, why = query_reranker("qwen3-reranker-8b", status_fn=no_status, transport=fake)
    assert isinstance(r, OpenRouterReranker) and src == "hosted" and r.model_id == "qwen/qwen3-reranker-8b"
    assert "hosted fallback qwen/qwen3-reranker-8b" in why
    s = open_db(db)
    try:
        out = search(s, "widgets", mode="bm25", reranker=r, k=3)
    finally:
        s.close()
    assert out["mode"] == "bm25+rerank" and out["rerank_source"] == "hosted"
    assert out["degraded"] == ["rerank: no local endpoint for qwen3-reranker-8b; hosted fallback qwen/qwen3-reranker-8b"]
    assert out["rerank_requested_model"] == "qwen3-reranker-8b" and out["rerank_model"] == "qwen/qwen3-reranker-8b"
    assert fake.calls and fake.calls[0][0].endswith("/rerank")
    r, src, _ = query_reranker("nemotron-3.5-rerank-8b", status_fn=no_status, transport=fake)
    assert r.model_id == "nvidia/nemotron-3.5-rerank-8b:free" and "different model" not in r.degraded_note
    r, src, _ = query_reranker("qwen3-reranker-0.6b", status_fn=no_status, transport=fake)  # the family's 8B
    assert r.degraded_note == ("rerank: no local endpoint for qwen3-reranker-0.6b; hosted fallback "
                               "qwen/qwen3-reranker-8b (a different model than the requested qwen3-reranker-0.6b)")


def test_the_fallback_can_be_refused(monkeypatch, db):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake = FakeOR()
    monkeypatch.setattr(embed_mod, "_http_transport", fake)
    r, src, why = query_reranker("qwen3-reranker-4b", status_fn=no_status, transport=fake, allow_fallback=False)
    assert (r, src) == (None, None) and "not allowed" in why
    monkeypatch.setattr(rr_mod, "serve_status", lambda *a, **k: [])
    rc, out = run_corpus("search", "widgets", "--db", db, "--mode", "bm25", "--rerank", "qwen3-reranker-4b",
                         "--no-rerank-fallback")
    assert rc == 0 and out["mode"] == "bm25" and not fake.calls
    assert out["rerank_requested_model"] == "qwen3-reranker-4b"
    assert any(d.startswith("rerank unavailable: no local endpoint for qwen3-reranker-4b") and "not allowed" in d
               for d in out["degraded"])
    rc, out = run_corpus("search", "widgets", "--db", db, "--mode", "bm25", "--rerank", "qwen3-reranker-4b")
    assert out["mode"] == "bm25+rerank" and out["rerank_source"] == "hosted" and len(fake.calls) == 1
    assert out["rerank_requested_model"] == "qwen3-reranker-4b" and "different model" in out["degraded"][0]


def test_absent_without_a_key_gives_none_and_the_cli_says_rerank_unavailable(db):
    r, src, why = query_reranker("qwen3-reranker-0.6b", status_fn=no_status)
    assert r is None and src is None and "no local endpoint" in why and "no OpenRouter key" in why
    rc, out = run_corpus("search", "widgets", "--db", db, "--mode", "bm25", "--rerank", "qwen3-reranker-0.6b")
    assert rc == 0 and out["mode"] == "bm25"
    assert [d for d in out["degraded"] if d.startswith("rerank unavailable: no local endpoint for qwen3-reranker-0.6b")]


def test_an_explicit_hosted_id_behaves_as_before(monkeypatch, db):
    rc, out = run_corpus("search", "widgets", "--db", db, "--mode", "bm25", "--rerank", "cohere/rerank-v3.5")
    assert out["degraded"] == ["rerank unavailable: no OpenRouter key"]  # today's wording, exactly
    rc, out = run_corpus("search", "widgets", "--db", db, "--mode", "bm25", "--rerank", "cohere/rerank-v3.5",
                         "--rerank-endpoint", URL)
    assert rc == 2 and out["error"]["code"] == "usage"
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake = FakeOR()
    monkeypatch.setattr(embed_mod, "_http_transport", fake)
    rc, out = run_corpus("search", "widgets", "--db", db, "--mode", "bm25", "--rerank", "cohere/rerank-v3.5")
    assert out["mode"] == "bm25+rerank" and out["rerank_model"] == "cohere/rerank-v3.5"
    assert "rerank_source" not in out and "degraded" not in out
    r, src, _ = query_reranker("cohere/rerank-v3.5", transport=fake)
    assert src == "hosted" and not hasattr(r, "degraded_note")


def test_default_model_follows_env_then_release_then_index(monkeypatch, tmp_path):
    assert default_query_reranker() == "qwen3-reranker-0.6b"
    (tmp_path / "index.json").write_text(json.dumps({"reranker": "qwen3-reranker-8b"}))
    assert default_query_reranker(tmp_path) == "qwen3-reranker-8b"
    (tmp_path / "release.json").write_text(json.dumps({"defaults": {"reranker": "qwen3-reranker-4b"}}))
    assert default_query_reranker(tmp_path) == "qwen3-reranker-4b"
    monkeypatch.setenv("PAPERPARSE_RERANK_MODEL", "nemotron-3.5-rerank-8b")
    assert default_query_reranker(tmp_path) == "nemotron-3.5-rerank-8b"


# --- the CLI with a real loopback server --------------------------------------------------------------

def run_corpus(*args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = corpus_cli.main([str(a) for a in args])
    return rc, json.loads(buf.getvalue())


def run_index(*args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = index_cli.main([str(a) for a in args])
    return rc, json.loads(buf.getvalue())


class _H(BaseHTTPRequestHandler):
    scorer = staticmethod(lambda q, d: float(len(d)))

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, body))
        if self.path == "/classify":
            q, d = (m["content"][0]["text"] for m in body["messages"])
            out = json.dumps({"data": [{"index": 0, "probs": [type(self).scorer(q, d)]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        out = json.dumps({"results": [{"index": i, "relevance_score": type(self).scorer(body["query"], d)}
                                      for i, d in enumerate(body["documents"])][::-1]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture
def server():
    _H.seen = []
    _H.scorer = staticmethod(lambda q, d: float(len(d)))
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()
    srv.server_close()


def test_cli_search_with_a_local_endpoint(server, db):
    rc, out = run_corpus("search", "widgets", "--db", db, "--mode", "bm25", "--rerank", "--rerank-endpoint", server,
                         "--rerank-pool", "2", "-k", "4")
    assert rc == 0 and out["mode"] == "bm25+rerank" and out["rerank_source"] == "local"
    assert out["rerank_model"] == "qwen3-reranker-0.6b" and out["rerank_pool"] == 2
    assert len(_H.seen) == 1 and len(_H.seen[0][1]["documents"]) == 2 and _H.seen[0][0] == "/v1/rerank"
    rc, out = run_corpus("search", "widgets", "--db", db, "--rerank", "--rerank-endpoint", "http://example.org/v1")
    assert rc == 2 and out["error"]["code"] == "usage"


def _smoke_copy(tmp_path, monkeypatch, reference: bool) -> dict:
    d = json.loads(SMOKE.read_text())
    if not reference:
        d["reference"] = {}
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(d))
    monkeypatch.setenv("PAPERPARSE_RERANK_SMOKE", str(p))
    return d


def test_rerank_smoke_fails_closed_without_a_reference(server, tmp_path, monkeypatch):
    _smoke_copy(tmp_path, monkeypatch, reference=False)
    _H.scorer = staticmethod(lambda q, doc: 0.5)
    for prof in ("rerank-qwen3-0.6b", "rerank-qwen3-4b", "rerank-qwen3-8b"):
        rc, out = run_index("rerank-smoke", "--profile", prof, "--endpoint", server)
        assert rc == 2 and out["error"]["code"] == "no_reference" and "--make-reference" in out["error"]["message"]
    assert not _H.seen  # refused before any request


def test_order_only_smoke_for_nemotron_is_labelled_and_exits_5_on_a_wrong_order(server, tmp_path, monkeypatch):
    d = _smoke_copy(tmp_path, monkeypatch, reference=True)
    rel = {(t["query"], t["relevant"]["text"]) for t in d["triples"]}
    _H.scorer = staticmethod(lambda q, doc: 2.5 if (q, doc) in rel else -3.0)  # raw logits
    rc, out = run_index("rerank-smoke", "--profile", "rerank-nemotron-8b", "--endpoint", server)
    assert rc == 0 and out["ok"] and out["order_ok"] == 6 and out["reference"] is None
    assert out["check"].startswith("order-only") and {p for p, _ in _H.seen} == {"/classify"}
    bad = d["triples"][2]
    _H.scorer = staticmethod(lambda q, doc: 2.5 if ((q, doc) in rel) != (q == bad["query"]) else -3.0)
    rc, out = run_index("rerank-smoke", "--profile", "rerank-nemotron-8b", "--endpoint", server)
    assert rc == 5 and not out["ok"] and out["order_ok"] == 5
    assert [t["id"] for t in out["triples"] if not t["order_ok"]] == [bad["id"]]


def test_rerank_smoke_checks_the_model_card_reference(server, tmp_path, monkeypatch):
    d = _smoke_copy(tmp_path, monkeypatch, reference=True)
    ref = d["reference"]["qwen3-reranker-0.6b"]["scores"]
    table = {}
    for t, (a, b) in zip(d["triples"], ref):
        table[(t["query"], t["relevant"]["text"])] = a
        table[(t["query"], t["irrelevant"]["text"])] = b
    _H.scorer = staticmethod(lambda q, doc: table[(q, doc)])
    rc, out = run_index("rerank-smoke", "--profile", "rerank-qwen3-0.6b", "--endpoint", server)
    assert rc == 0 and out["reference"]["ok"] and out["reference"]["max_abs_diff"] == 0
    # the right order, but not the model of the reference (e.g. a wrong prompt): 0.6 / 0.4 everywhere
    _H.scorer = staticmethod(lambda q, doc: 0.6 if table[(q, doc)] > 0.5 else 0.4)
    rc, out = run_index("rerank-smoke", "--profile", "rerank-qwen3-0.6b", "--endpoint", server)
    assert rc == 5 and out["order_ok"] == 6 and not out["reference"]["ok"]
    # within 0.05 in probability but far off as a logit (near 0 a wrong prompt hides in probability)
    _H.scorer = staticmethod(lambda q, doc: table[(q, doc)] if table[(q, doc)] > 0.5 else table[(q, doc)] * 8)
    rc, out = run_index("rerank-smoke", "--profile", "rerank-qwen3-0.6b", "--endpoint", server)
    assert rc == 5 and out["reference"]["max_abs_diff"] <= 0.25 and out["reference"]["max_logit_diff"] > 0.25
    # saturated: 1 / 0 for every pair (right order, every |diff| < 0.05) against interior references
    _H.scorer = staticmethod(lambda q, doc: 1.0 if table[(q, doc)] > 0.5 else 0.0)
    rc, out = run_index("rerank-smoke", "--profile", "rerank-qwen3-0.6b", "--endpoint", server)
    assert rc == 5 and out["order_ok"] == 6 and out["reference"]["max_abs_diff"] < 0.05
    assert out["reference"]["boundary_values"] and not out["reference"]["ok"]


def test_smoke_logit_check_uses_the_stored_reference_logit():
    """N2: a reference probability that rounds to 1.0 / 0.0 is checked through its stored yes - no logit; a
    served 1.0 / 0.0 against it fails (no logit to compare), a served value near the logit passes."""
    import math
    from paperparse_ext.index.rerank_smoke import smoke

    d = json.loads(SMOKE.read_text())
    assert d["reference"]["qwen3-reranker-0.6b"]["logits"]  # the committed 0.6B reference stores them
    d["reference"] = {"qwen3-reranker-0.6b": {"scores": [[1.0, 0.0]] * 6, "logits": [[16.0, -14.0]] * 6}}

    class T:
        def __init__(self, pair):
            self.pair = pair

        def rerank(self, q, docs):
            return list(self.pair)

    sig = lambda x: 1.0 / (1.0 + math.exp(-x))  # noqa: E731
    good = smoke(T([sig(16.1), sig(-14.1)]), d, "qwen3-reranker-0.6b")
    assert good["ok"] and good["reference"]["max_logit_diff"] <= 0.11
    off = smoke(T([sig(13.0), sig(-14.0)]), d, "qwen3-reranker-0.6b")  # 3 logits off, |diff| in p tiny
    assert not off["ok"] and off["reference"]["max_abs_diff"] < 0.05 and off["reference"]["max_logit_diff"] > 2.9
    sat = smoke(T([1.0, 0.0]), d, "qwen3-reranker-0.6b")
    assert not sat["ok"] and sat["reference"]["boundary_values"]


def test_rerank_smoke_usage(tmp_path):
    rc, out = run_index("rerank-smoke", "--profile", "embed-qwen3-0.6b", "--endpoint", URL)
    assert rc == 2 and "not rerank" in out["error"]["message"]
    rc, out = run_index("rerank-smoke", "--profile", "rerank-qwen3-4b")
    assert rc == 2 and out["error"]["code"] == "no_endpoint"
    rc, out = run_index("rerank-smoke", "--profile", "rerank-qwen3-0.6b", "--endpoint", "http://127.0.0.1:1/v1")
    assert rc == 5 and out["error"]["code"] == "rerank_error"  # nothing listens there


def _scores_file(path, docs, sign=1.0, n=3, doc_chars=None):
    lines = []
    for i in range(n):
        row = {"qid": f"q{i}", "items": [{"id": f"d{j}", "score": sign * len(d), "doc": d} for j, d in enumerate(docs)]}
        if doc_chars is not None:
            row["doc_chars"] = doc_chars
        lines.append(json.dumps(row) + "\n")
    path.write_text("".join(lines))
    return path


def test_rerank_parity_cli(monkeypatch, tmp_path, db):
    qs = tmp_path / "q.jsonl"
    qs.write_text("".join(json.dumps({"qid": f"q{i}", "query": f"query {i}"}) + "\n" for i in range(3)))
    docs = [f"doc {'x' * i}" for i in range(30)]
    same = _scores_file(tmp_path / "same.jsonl", docs)  # local scores agree with the hosted fake (length)
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", same, "--hosted", "x/y", "--db", db)
    assert rc == 4 and out["error"]["code"] == "no_key"  # not the exit of a failed rule
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake = FakeOR()
    monkeypatch.setattr(embed_mod, "_http_transport", fake)
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", same, "--hosted",
                         "nvidia/nemotron-3.5-rerank-8b:free", "--n", "2", "--depth", "11", "--db", db)
    assert rc == 0 and out["pass"] and out["mean_kendall_tau"] == 1.0 and out["mean_top10_overlap"] == 1.0
    assert len(fake.calls) == 2 and all(len(b["documents"]) == 11 for _, b, _ in fake.calls)  # --n, --depth
    rev = _scores_file(tmp_path / "rev.jsonl", docs, sign=-1.0)
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", rev, "--hosted",
                         "nvidia/nemotron-3.5-rerank-8b:free", "--db", db)
    assert rc == 1 and not out["pass"] and out["mean_kendall_tau"] < 0
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", rev, "--hosted", "a/b", "--depth", "10",
                         "--db", db)
    assert rc == 2  # depth must exceed k = 10
    short = _scores_file(tmp_path / "short.jsonl", docs[:10])
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", short, "--hosted", "a/b", "--db", db)
    assert rc == 3  # 10 documents: overlap at 10 says nothing


@pytest.mark.parametrize("answer", ["constant", "missing"])
def test_rerank_parity_refuses_unusable_hosted_scores(monkeypatch, tmp_path, db, answer):
    qs = tmp_path / "q.jsonl"
    qs.write_text(json.dumps({"qid": "q0", "query": "q"}) + "\n")
    f = _scores_file(tmp_path / "s.jsonl", [f"d{'x' * i}" for i in range(20)], n=1)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def hosted(url, body, key):
        n = len(body["documents"])
        rows = [{"index": i, "relevance_score": 0.5} for i in range(n)]
        return 200, {"results": rows if answer == "constant" else rows[:5], "usage": {"cost": 0.0}}
    monkeypatch.setattr(embed_mod, "_http_transport", hosted)
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", f, "--hosted", "a/b", "--db", db)
    assert rc == 5 and out["error"]["code"] == "hosted_scores"


def test_rerank_parity_uses_the_local_cut(monkeypatch, tmp_path, db):
    qs = tmp_path / "q.jsonl"
    qs.write_text(json.dumps({"qid": "q0", "query": "q"}) + "\n")
    docs = ["y" * (3000 + 37 * i) for i in range(12)]
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake = FakeOR()
    monkeypatch.setattr(embed_mod, "_http_transport", fake)
    reserved = []
    real = rr_mod.Budget.reserve
    monkeypatch.setattr(rr_mod.Budget, "reserve", lambda self, w: (reserved.append(w), real(self, w))[1])
    f = _scores_file(tmp_path / "s.jsonl", docs, n=1, doc_chars=4000)
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", f, "--hosted", "qwen/qwen3-reranker-8b",
                         "--db", db)
    assert rc == 0 and out["doc_chars"] == 4000
    assert max(len(d) for d in fake.calls[0][1]["documents"]) > 2000  # not the default 2 000 cut
    assert reserved == [rr_mod.RERANK_WORST["qwen/qwen3-reranker-8b"] * 2]  # the worst case scales with the cut
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", f, "--hosted", "a/b", "--doc-chars", "1000",
                         "--db", db)
    assert rc == 2 and "differs" in out["error"]["message"]
    plain = _scores_file(tmp_path / "p.jsonl", ["y" * (950 + 10 * i) for i in range(12)], n=1)  # 950 … 1060
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", plain, "--hosted", "a/b", "--doc-chars",
                         "1000", "--db", db)
    assert rc == 0 and out["doc_chars"] == 1000 and max(len(d) for d in fake.calls[-1][1]["documents"]) == 1000


def test_rerank_parity_reads_records_from_the_corpus(monkeypatch, tmp_path, db):
    qs = tmp_path / "q.jsonl"
    qs.write_text(json.dumps({"qid": "q0", "query": "q"}) + "\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(embed_mod, "_http_transport", FakeOR())
    s = open_db(db)
    cids = [r["chunk_id"] for r in s.chunks_for_embedding("m")][:12]
    s.close()
    ids = tmp_path / "ids.jsonl"
    ids.write_text(json.dumps({"qid": "q0", "items": [{"id": c, "score": float(i)} for i, c in enumerate(cids)]}) + "\n")
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", ids, "--hosted", "a/b", "--db", db)
    assert rc in (0, 1) and out["queries"] == 1
    ids.write_text(json.dumps({"qid": "q0", "items": [{"id": f"nope{i}", "score": float(i)} for i in range(12)]}) + "\n")
    rc, out = run_corpus("rerank-parity", "--queries", qs, "--local-scores", ids, "--hosted", "a/b", "--db", db)
    assert rc == 3


# --- profiles and serve-model.sh ------------------------------------------------------------------

def test_rerank_profiles_match_the_registry():
    prof = json.loads(PROFILES.read_text())["profiles"]
    lock = json.loads(LOCK.read_text())
    for mid, spec in RERANK_MODELS.items():
        p = prof[spec.serve_profile]
        assert p["role"] == "rerank" and p["model_id"] == mid and p["hf_id"] == spec.hf_id
        assert p["served_model_name"] == spec.served_model_name and p["api"] == spec.api
        assert len(p["revision"]) == 40 and "{model_path}/chat_template.jinja" in p["args"]
        assert spec.serve_profile in lock["verified"] or spec.serve_profile in lock["unverified"]
    assert lock["verified"]["rerank-qwen3-0.6b"]["args"] == prof["rerank-qwen3-0.6b"]["args"]
    q = prof["query"]
    assert set(q["rerank_profiles"]) == set(RERANK_MODELS) and set(q["mem_fractions"]) == {"embed", "rerank"}
    assert sum(q["mem_fractions"].values()) <= 0.9
    for f in (PROFILES, LOCK, SMOKE, REPO / "src/paperparse_ext/corpus/rerank.py",
              REPO / "src/paperparse_ext/index/rerank_smoke.py"):
        t = f.read_text()
        assert "0.17" + ".0" not in t and "env-" + "chandra" not in t and "/home/" not in t, f


def _run(script, *args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("PP_") and k != "PAPERPARSE_SERVE_DIR"}
    e.update(env or {})
    return subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=e, timeout=60)


def _stub_vllm(tmp_path: Path) -> Path:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    exe = venv / "bin" / "vllm"
    exe.write_text(f"#!/usr/bin/env bash\nif [ \"$1\" = --version ]; then echo {json.loads(LOCK.read_text())['vllm']}; "
                   f"exit 0; fi\nexit 9\n")
    exe.chmod(0o755)
    return venv


def test_an_unsupported_profile_is_refused(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "serve").mkdir()
    shutil.copy(REPO / "scripts" / "serve-model.sh", repo / "scripts" / "serve-model.sh")
    shutil.copy(LOCK, repo / "serve" / "vllm.lock")
    d = json.loads(PROFILES.read_text())
    d["profiles"]["rerank-nemotron-8b"]["status"] = "unsupported-vllm-0.34.0"
    d["profiles"]["rerank-nemotron-8b"]["status_note"] = "Mistral3ForSequenceClassification did not load"
    (repo / "serve" / "profiles.json").write_text(json.dumps(d))
    env = {"PP_INDEX": str(tmp_path / "i"), "PP_VLLM": str(_stub_vllm(tmp_path)), "PP_MODELS": str(tmp_path / "w"),
           "PP_GPUS": "0"}
    r = _run(repo / "scripts" / "serve-model.sh", "rerank-nemotron-8b", "start", "--print-cmd", env=env)
    assert r.returncode == 1 and r.stdout == ""
    assert "rerank-nemotron-8b is marked unsupported-vllm-0.34.0" in r.stderr and "did not load" in r.stderr
    r = _run(repo / "scripts" / "serve-model.sh", "rerank-nemotron-8b", "status", env=env)  # status still works
    assert r.returncode == 0 and json.loads(r.stdout) == []
    r = _run(REPO / "scripts" / "serve-model.sh", "rerank-nemotron-8b", "start", "--print-cmd", env=env)
    assert r.returncode == 0 and "--port 8800" in r.stdout  # the shipped profile is only unverified


def test_model_path_placeholder_and_query_profile_with_a_reranker(tmp_path):
    env = {"PP_VLLM": str(_stub_vllm(tmp_path)), "PP_MODELS": str(tmp_path / "w"), "PP_GPUS": "0"}
    script = REPO / "scripts" / "serve-model.sh"
    r = _run(script, "rerank-qwen3-4b", "start", "--print-cmd", env={**env, "PP_INDEX": str(tmp_path / "i")})
    assert r.returncode == 0 and f"--chat-template {tmp_path}/w/Qwen3-Reranker-4B/chat_template.jinja" in r.stdout
    assert "--port 8600" in r.stdout and "is_original_qwen3_reranker" in r.stdout
    idx = tmp_path / "idx"
    idx.mkdir()
    (idx / "index.json").write_text(json.dumps({"embedders": ["qwen3-embedding-0.6b"]}))
    r = _run(script, "query", "start", "--print-cmd", env={**env, "PP_INDEX": str(idx)})
    assert r.returncode == 0 and len(r.stdout.strip().splitlines()) == 1  # no reranker named: the embedder alone
    assert "--gpu-memory-utilization 0.9 " in r.stdout
    (idx / "release.json").write_text(json.dumps({"defaults": {"embedder": "qwen3-embedding-4b",
                                                               "reranker": "qwen3-reranker-4b"}}))
    r = _run(script, "query", "start", "--print-cmd", env={**env, "PP_INDEX": str(idx)})
    lines = r.stdout.strip().splitlines()
    assert r.returncode == 0 and len(lines) == 2
    assert "Qwen3-Embedding-4B" in lines[0] and "--gpu-memory-utilization 0.35 " in lines[0]
    assert "Qwen3-Reranker-4B" in lines[1] and "--gpu-memory-utilization 0.5 " in lines[1]
    # only the per-role variables and the profile's shares; PP_MEM_FRACTION is ignored (with a warning)
    r = _run(script, "query", "start", "--print-cmd", env={**env, "PP_INDEX": str(idx), "PP_MEM_FRACTION_RERANK": "0.15",
                                                           "PP_MEM_FRACTION": "0.12"})
    lines = r.stdout.strip().splitlines()
    assert "--gpu-memory-utilization 0.35 " in lines[0] and "--gpu-memory-utilization 0.15 " in lines[1]
    assert "PP_MEM_FRACTION is ignored" in r.stderr
    r = _run(script, "query", "start", "--print-cmd", env={**env, "PP_INDEX": str(idx), "PP_MEM_FRACTION_EMBED": "0.5"})
    assert r.returncode == 2 and "sum to 1.00" in r.stderr and r.stdout == ""  # 0.5 + 0.5 > 0.95
    r = _run(script, "query", "status", env={"PP_INDEX": str(idx)})
    assert r.returncode == 0 and json.loads(r.stdout) == []


def test_query_profile_skips_a_reranker_without_a_profile_and_stops_only_its_members(tmp_path):
    env = {"PP_VLLM": str(_stub_vllm(tmp_path)), "PP_MODELS": str(tmp_path / "w"), "PP_GPUS": "0"}
    script = REPO / "scripts" / "serve-model.sh"
    idx = tmp_path / "idx"
    idx.mkdir()
    (idx / "release.json").write_text(json.dumps({"defaults": {"embedder": "qwen3-embedding-0.6b",
                                                               "reranker": "cohere/rerank-v3.5"}}))
    r = _run(script, "query", "start", "--print-cmd", env={**env, "PP_INDEX": str(idx)})
    assert r.returncode == 0 and len(r.stdout.strip().splitlines()) == 1 and "Qwen3-Embedding-0.6B" in r.stdout
    assert "cohere/rerank-v3.5 has no serve profile" in r.stderr
    assert not (idx / "run" / "query.members").exists()  # --print-cmd records nothing
    run = idx / "run"
    run.mkdir()
    mine = run / "rerank-qwen3-0.6b-gpu0.pid"  # started by the composite earlier (the index names another now)
    other = run / "embed-qwen3-4b-gpu0.pid"    # started by hand: not the composite's
    (run / "query.members").write_text("rerank-qwen3-0.6b\n")
    for f in (mine, other):
        f.write_text("999999999 5\n")  # no such process
    r = _run(script, "query", "status", env={"PP_INDEX": str(idx)})
    assert r.returncode == 0 and json.loads(r.stdout) == [] and other.exists()
    mine.write_text("999999999 5\n")
    r = _run(script, "query", "stop", env={"PP_INDEX": str(idx)})
    assert r.returncode == 0 and '"profile": "rerank-qwen3-0.6b"' in r.stdout and "embed-qwen3-4b" not in r.stdout
    assert not mine.exists() and other.exists() and not (run / "query.members").exists()


def test_query_start_records_its_members(tmp_path):
    env = {"PP_VLLM": str(_stub_vllm(tmp_path)), "PP_MODELS": str(tmp_path / "w"), "PP_GPUS": "0",
           "PP_SERVE_TIMEOUT": "3"}
    idx = tmp_path / "idx"
    idx.mkdir()
    (idx / "release.json").write_text(json.dumps({"defaults": {"embedder": "qwen3-embedding-0.6b",
                                                               "reranker": "qwen3-reranker-0.6b"}}))
    r = _run(REPO / "scripts" / "serve-model.sh", "query", "start", env={**env, "PP_INDEX": str(idx)})
    assert r.returncode != 0 and "no weights" in r.stderr  # nothing can start here, but the record is written first
    assert (idx / "run" / "query.members").read_text().split() == ["embed-qwen3-0.6b", "rerank-qwen3-0.6b"]


def test_local_rerank_endpoints_from_serve_status(monkeypatch, tmp_path):
    monkeypatch.setenv("PAPERPARSE_SERVE_DIR", str(tmp_path))
    assert rr_mod.local_rerank_endpoints("rerank-qwen3-0.6b") == []  # nothing runs: the script says []
