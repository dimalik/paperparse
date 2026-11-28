"""PKG-173: embedder registry, registry-driven request bodies, local endpoints (no key, no spend),
width fitting, query templates, ``query_embedder`` resolution and the bulk spend scope. No network."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from embed_helpers import FakeEndpoint
from paperparse_ext.corpus import embed as embed_mod
from paperparse_ext.corpus import models
from paperparse_ext.corpus.embed import (EmbedConfig, Embedder, EmbedError, EndpointClient, OpenRouterClient,
                                         query_embedder)
from paperparse_ext.corpus.spend import BULK_CEILING, Budget, CapExceeded, bulk_spent, month_spent


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "ledger.jsonl"


# --- registry -----------------------------------------------------------------------------------

def test_six_arms_and_default_resolve():
    assert len(models.ARMS) == 6
    want = {"qwen3-embedding-0.6b": ("local", 1024, None), "qwen3-embedding-4b": ("local", 2560, None),
            "qwen3-embedding-8b": ("local", 4096, None),
            "openai/text-embedding-3-small@1024": ("openrouter", 1536, 1024),
            "openai/text-embedding-3-large@1024": ("openrouter", 3072, 1024),
            "google/gemini-embedding-001@1536": ("openrouter", 3072, 1536)}
    for arm in models.ARMS:
        s = models.spec(arm)
        assert s.known and (s.provider, s.native_dim, s.dims) == want[arm]
        assert s.model_id == arm  # local arms keep native width under their bare name
    d = models.spec(models.DEFAULT_MODEL_ID)
    assert d.known and d.dims is None and d.model_id == "openai/text-embedding-3-small" and d.max_chars == 16_000
    assert models.spec("qwen3-embedding-8b@2048").model_id == "qwen3-embedding-8b@2048"
    assert models.spec("qwen3-embedding-8b@4096").model_id == "qwen3-embedding-8b"
    assert models.spec("google/gemini-embedding-001").max_chars == 2048 * 3
    for arm in models.LOCAL_ARMS:
        s = models.spec(arm)
        assert s.price_per_token == 0.0 and s.serve_profile and s.query_template == "paper"
        assert set(s.query_templates) == set(models.QUERY_TEMPLATE_NAMES)
    with pytest.raises(ValueError):
        models.spec("qwen3-embedding-0.6b@2048")  # above native
    with pytest.raises(ValueError):
        models.split_id("x@abc")
    for bad in (0, -5):
        with pytest.raises(ValueError):
            models.spec("qwen3-embedding-4b", bad)
    with pytest.raises(ValueError):
        models.split_id("qwen3-embedding-4b@-5")


def test_unknown_id_falls_back_to_todays_behaviour():
    s = models.spec("some/other-model@64")
    assert not s.known and s.provider == "openrouter" and s.api_model == "some/other-model"
    assert s.price_per_token == embed_mod.UNKNOWN_PRICE and s.max_chars == 16_000 and s.query_text("q") == "q"
    assert EmbedConfig("some/other-model", 64).model_id == "some/other-model@64"


# --- request bodies -----------------------------------------------------------------------------

def _embedder(fake, cfg, ledger, key="test-key"):
    client = OpenRouterClient(key, transport=fake) if key else EndpointClient("http://local/v1", None, fake)
    return Embedder(cfg, client, Budget(ledger) if key else None)


def test_default_model_request_body_and_id_are_byte_identical(ledger):
    fake = FakeEndpoint(1536)
    emb = _embedder(fake, EmbedConfig(), ledger)
    assert emb.model_id == "openai/text-embedding-3-small"
    emb.embed([("s1", "x" * 20_000), ("s2", "short text")])
    url, body, key = fake.embed_calls[0]
    assert url == "https://openrouter.ai/api/v1/embeddings" and key == "test-key"
    # exactly today's body: model, input (cut at 16 000 characters), encoding_format; no dimensions
    assert json.dumps(body) == json.dumps({"model": "openai/text-embedding-3-small",
                                           "input": ["x" * 16_000, "short text"], "encoding_format": "float"})
    q = emb.embed_query("what is a widget")
    assert fake.embed_calls[-1][1]["input"] == ["what is a widget"] and abs(np.linalg.norm(q) - 1) < 1e-5


def test_qwen3_query_template_and_plain_documents(ledger):
    fake = FakeEndpoint(1024)
    emb = _embedder(fake, EmbedConfig("qwen3-embedding-0.6b"), ledger, key=None)
    emb.embed_query("error threshold of the surface code")
    body = fake.embed_calls[-1][1]
    # the model card's form: no space after "Query:"
    assert body["input"] == ["Instruct: " + models.PAPER_TASK + "\nQuery:error threshold of the surface code"]
    assert body["model"] == "Qwen/Qwen3-Embedding-0.6B" and body["truncate_prompt_tokens"] == 8192
    assert "dimensions" not in body
    emb.embed_texts(["A document stays as it is."])
    assert fake.embed_calls[-1][1]["input"] == ["A document stays as it is."]


def test_query_template_knob_changes_the_query_text(ledger):
    """Addendum B: ``query_template`` is a named knob; default ``paper``, ``none`` sends the raw query."""
    fake = FakeEndpoint(1024)
    emb = _embedder(fake, EmbedConfig("qwen3-embedding-0.6b"), ledger, key=None)
    a = emb.embed_query("surface code")
    b = emb.embed_query("surface code", template="none")
    c = Embedder(EmbedConfig("qwen3-embedding-0.6b", None, "nemo"), emb.client, None).embed_query("surface code")
    sent = [x[1]["input"][0] for x in fake.embed_calls]
    assert sent[0].startswith("Instruct: Given a question about scientific papers") and sent[1] == "surface code"
    assert sent[2].startswith("Instruct: Given a research topic, retrieve academic papers")
    assert float(a @ b) < 0.99 and float(a @ c) < 0.99
    t = models.spec("qwen3-embedding-0.6b").query_text("q", "per_target", "table")
    assert t == "Instruct: " + models.TARGET_TASKS["table"] + "\nQuery:q"
    sp = models.spec("qwen3-embedding-0.6b")
    assert sp.query_text("q", "paper_sp") == sp.query_text("q").replace("Query:q", "Query: q")
    with pytest.raises(ValueError):
        models.spec("openai/text-embedding-3-small@1024").query_text("q", "paper")


def test_openai_document_request_carries_dimensions(ledger):
    fake = FakeEndpoint(1536)
    emb = _embedder(fake, EmbedConfig("openai/text-embedding-3-large", 1024), ledger)
    m = emb.embed_texts(["doc"])
    body = fake.embed_calls[0][1]
    assert body["dimensions"] == 1024 and body["model"] == "openai/text-embedding-3-large" and m.shape == (1, 1024)
    assert "truncate_prompt_tokens" not in body


def test_local_arm_is_cut_to_its_width_and_renormalised(ledger):
    fake = FakeEndpoint(4096)  # the server returns the 8B's native 4 096
    emb = _embedder(fake, EmbedConfig("qwen3-embedding-8b", 2048), ledger, key=None)
    assert emb.model_id == "qwen3-embedding-8b@2048"
    m = emb.embed_texts(["matryoshka"])
    raw = np.asarray(fake._vec("matryoshka", 4096), dtype=np.float32)
    want = raw[:2048] / np.linalg.norm(raw[:2048])
    assert m.shape == (1, 2048) and np.allclose(m[0], want, atol=1e-6) and abs(np.linalg.norm(m[0]) - 1) < 1e-6
    assert "dimensions" not in fake.embed_calls[0][1]
    # a narrower answer than the stored width is an error, never padded
    with pytest.raises(EmbedError):
        _embedder(FakeEndpoint(1024), EmbedConfig("qwen3-embedding-8b", 2048), ledger, key=None).embed_texts(["x"])
    # gemini: the endpoint may ignore ``dimensions``; a 3 072 answer is cut to 1 536 here
    g = _embedder(FakeEndpoint(3072), EmbedConfig("google/gemini-embedding-001", 1536), ledger)
    g.client._transport.dim = 3072
    assert g.embed_texts(["x"]).shape == (1, 1536)


def test_local_endpoint_books_nothing(ledger):
    fake = FakeEndpoint(1024)
    emb = _embedder(fake, EmbedConfig("qwen3-embedding-0.6b"), ledger, key=None)
    emb.embed([("a", "one"), ("b", "two")])
    emb.embed_query("three")
    assert not ledger.exists() and emb.stats["cost_usd"] == 0.0 and emb.local
    assert all(k is None for _, _, k in fake.calls)


class _Capture(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n))
        _Capture.seen.append(dict(self.headers))
        out = json.dumps({"data": [{"index": i, "embedding": [1.0] + [0.0] * 1023} for i, _ in enumerate(body["input"])],
                          "usage": {"prompt_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_local_base_url_sends_no_authorization_header_over_http(ledger, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-should-not-leak")
    srv = HTTPServer(("127.0.0.1", 0), _Capture)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        emb = Embedder(EmbedConfig("qwen3-embedding-0.6b"), EndpointClient(url), None)
        assert emb.embed_texts(["x"]).shape == (1, 1024)
    finally:
        srv.shutdown()
    assert _Capture.seen and not any(k.lower() == "authorization" for k in _Capture.seen[-1])
    assert "sk-should-not-leak" not in repr(emb.client)


# --- query_embedder -----------------------------------------------------------------------------

def test_query_embedder_local_first_and_no_ledger(ledger, monkeypatch):
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(ledger))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv(embed_mod.ENDPOINT_ENV, "http://127.0.0.1:8100/v1")
    fake = FakeEndpoint(2560)
    q = query_embedder("qwen3-embedding-4b", transport=fake)
    assert q.source == "local" and q.detail == "http://127.0.0.1:8100/v1" and q.embedder.local
    v = q.embedder.embed_query("a question")
    assert v.shape == (2560,) and fake.embed_calls[0][2] is None and not ledger.exists()


def test_query_embedder_serve_status_is_used(monkeypatch):
    rows = [{"gpu": 0, "port": 8100, "up": False}, {"gpu": 1, "port": 8101, "up": True,
                                                    "url": "http://127.0.0.1:8101/v1"}]
    q = query_embedder("qwen3-embedding-0.6b", status_fn=lambda p: rows if p == "embed-qwen3-0.6b" else [])
    assert q.source == "local" and q.detail == "http://127.0.0.1:8101/v1"


def test_query_embedder_hosted_fallback_then_reason(ledger, monkeypatch):
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(ledger))
    none = lambda p: []  # noqa: E731
    q = query_embedder("qwen3-embedding-8b", status_fn=none)
    assert q.embedder is None and q.source is None and "no local endpoint" in q.detail and "key" in q.detail
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake = FakeEndpoint(4096)
    q = query_embedder("qwen3-embedding-8b", status_fn=none, transport=fake)
    assert q.source == "hosted_fallback" and q.detail == "qwen/qwen3-embedding-8b"
    assert q.embedder.source == "hosted fallback qwen/qwen3-embedding-8b"
    q.embedder.embed_query("x")
    url, body, key = fake.embed_calls[0]
    assert url.startswith("https://openrouter.ai/") and body["model"] == "qwen/qwen3-embedding-8b"
    assert body["input"][0].startswith("Instruct: ") and key == "test-key"
    assert json.loads(ledger.read_text().splitlines()[0])["purpose"] == "query"
    q = query_embedder("qwen3-embedding-0.6b", status_fn=none)  # no hosted copy of the 0.6B
    assert q.embedder is None and "no hosted fallback" in q.detail


def test_query_embedder_for_a_hosted_model(monkeypatch):
    q = query_embedder("openai/text-embedding-3-small")
    assert q.embedder is None and "no OpenRouter key" in q.detail
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    q = query_embedder("openai/text-embedding-3-small@1024")
    assert q.source == "hosted" and q.embedder.model_id == "openai/text-embedding-3-small@1024"


# --- bulk budget --------------------------------------------------------------------------------

def test_bulk_budget_scope(ledger):
    Budget(ledger).record(0.0, 0.10, kind="embed", model="m")
    with pytest.raises(ValueError):
        Budget(ledger, scope="bulk")  # an explicit cap is required
    with pytest.raises(ValueError):
        Budget(ledger, scope="weekly")
    b = Budget(ledger, scope="bulk", command_cap=3.0)
    b.reserve(2.5)  # above the $2 month cap and the $0.50 everyday command cap: allowed in bulk
    b.record(2.5, 2.5, kind="embed", model="openai/text-embedding-3-large@1024")
    lines = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert lines[1]["scope"] == "bulk" and "scope" not in lines[0]
    assert month_spent(ledger) == pytest.approx(0.10) and bulk_spent(ledger) == pytest.approx(2.5)
    assert b.month_total() == pytest.approx(0.10) and b.bulk_total() == pytest.approx(2.5)
    with pytest.raises(CapExceeded):
        b.reserve(0.6)  # command cap 3.0
    big = Budget(ledger, scope="bulk", command_cap=BULK_CEILING)
    with pytest.raises(CapExceeded, match="bulk ceiling"):
        big.reserve(BULK_CEILING - 2.0)  # 2.5 already booked
    assert Budget(ledger).month_total() == pytest.approx(0.10)


def test_template_matches_the_model_card_config():
    """Card facts (addendum C): the sentence-transformers query prompt equals our default template."""
    cfg = {"query": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"}
    sp = models.spec("qwen3-embedding-0.6b")
    assert sp.query_text("x", "generic") == cfg["query"] + "x"


# --- response validation ------------------------------------------------------------------------

def _local(transport, model="qwen3-embedding-4b"):
    return Embedder(EmbedConfig(model), EndpointClient("http://l/v1", None, transport), None)


@pytest.mark.parametrize("resp", [
    {"data": [{"index": 0}]},                                     # no embedding
    {"data": [{"index": 1, "embedding": [1.0] * 2560}]},          # index not 0..n-1
    {"data": [{"index": 0, "embedding": ["a"] * 2560}]},          # not numbers
    {"data": [{"index": 0, "embedding": [float("nan")] * 2560}]},  # not finite
    {"data": "x"}, {"nodata": 1}, [1, 2],
])
def test_malformed_200_is_an_embed_error(resp):
    with pytest.raises(EmbedError):
        _local(lambda u, b, k: (200, resp)).embed_texts(["x"])


def test_indices_must_be_exactly_range_n():
    two = {"data": [{"index": 0, "embedding": [1.0] * 2560}, {"index": 0, "embedding": [1.0] * 2560}]}
    with pytest.raises(EmbedError, match="indices"):
        _local(lambda u, b, k: (200, two)).embed_texts(["x", "y"])


def test_width_must_be_native_before_cutting():
    # an 8B (4 096) answering on the 4B's port must not be cut to 2 560
    with pytest.raises(EmbedError, match="native dimension 2560"):
        _local(FakeEndpoint(4096)).embed_texts(["x"])
    with pytest.raises(EmbedError, match="native"):
        _local(FakeEndpoint(4096), "qwen3-embedding-4b@1024").embed_texts(["x"])
    assert _local(FakeEndpoint(2560), "qwen3-embedding-4b@1024").embed_texts(["x"]).shape == (1, 1024)


def test_incomplete_read_is_an_embed_error(monkeypatch):
    import http.client

    def boom(*a, **k):
        raise http.client.IncompleteRead(b"x")
    monkeypatch.setattr(embed_mod._LOCAL_OPENER, "open", boom)  # local endpoints: no-proxy, no-redirect opener
    with pytest.raises(EmbedError, match="IncompleteRead"):
        Embedder(EmbedConfig("qwen3-embedding-0.6b"), EndpointClient("http://127.0.0.1:9/v1"), None).embed_texts(["x"])
    with pytest.raises(OSError):
        embed_mod._http_transport("http://127.0.0.1:9/v1/embeddings", {"input": []}, None)


def test_retry_after_and_timeouts(monkeypatch):
    import io
    import urllib.error
    hdr = {"Retry-After": "7"}

    def r429(req, timeout):
        assert timeout == embed_mod.LOCAL_TIMEOUT  # local: 600 s
        raise urllib.error.HTTPError(req.full_url, 429, "slow down", hdr, io.BytesIO(b"{}"))
    monkeypatch.setattr(embed_mod._LOCAL_OPENER, "open", r429)  # local endpoints: no-proxy, no-redirect opener
    with pytest.raises(EmbedError) as ei:
        Embedder(EmbedConfig("qwen3-embedding-0.6b"), EndpointClient("http://127.0.0.1:9/v1"), None).embed_texts(["x"])
    assert ei.value.status == 429 and ei.value.retry_after == 7.0
    hdr["Retry-After"] = "99999"
    with pytest.raises(EmbedError) as ei:
        Embedder(EmbedConfig("qwen3-embedding-0.6b"), EndpointClient("http://127.0.0.1:9/v1"), None).embed_texts(["x"])
    assert ei.value.retry_after == 600.0
    assert OpenRouterClient("k").timeout == embed_mod.HOSTED_TIMEOUT


def test_hosted_malformed_200_books_the_worst_case(ledger):
    emb = Embedder(EmbedConfig("openai/text-embedding-3-small", 1024),
                   OpenRouterClient("k", transport=lambda u, b, k: (200, {"data": [{"index": 0}]})), Budget(ledger))
    with pytest.raises(EmbedError):
        emb.embed_texts(["x" * 300])
    e = json.loads(ledger.read_text().splitlines()[0])
    assert e["cost_usd"] > 0 and "worst case" in e["note"]


def test_hosted_single_400_retries_once_with_half_the_cut(ledger):
    sent = []

    def tr(u, b, k):
        sent.append(len(b["input"][0]))
        if len(sent) == 1:
            return 400, {"error": {"message": "too many tokens"}}
        return FakeEndpoint(1536)(u, b, k)
    emb = Embedder(EmbedConfig("openai/text-embedding-3-small", 1024), OpenRouterClient("k", transport=tr),
                   Budget(ledger))
    assert emb.embed_texts(["y" * 10_000]).shape == (1, 1024)
    assert sent == [10_000, 5_000] and emb.stats["cut"] == 1
    sent.clear()
    always = lambda u, b, k: (sent.append(1), (400, {}))[1]  # noqa: E731
    emb = Embedder(EmbedConfig("openai/text-embedding-3-small", 1024), OpenRouterClient("k", transport=always),
                   Budget(ledger))
    with pytest.raises(EmbedError) as ei:
        emb.embed_texts(["y" * 100])
    assert ei.value.status == 400 and len(sent) == 2
