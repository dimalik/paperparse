"""PKG-20261127-184: ``search`` on a release uses ``release.json: defaults``; explicit options override; a corpus
without ``release.json`` behaves as today; query-model resolution (local first; the release's hosted fallback named
in ``degraded``; ``hosted_fallback = null`` → lexical, no hosted call)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from corpus_helpers import write_parse_dir
from index_helpers import run
from release_helpers import copy, corpus_cli, fake_embedder, shared

from paperparse_ext.corpus import embed as E
from paperparse_ext.corpus.cli import NO_LOCAL_QE


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return shared(tmp_path_factory, "sample")


@pytest.fixture()
def idx(sample, tmp_path):
    return copy(sample, tmp_path / "idx")


def _set(idx, key, value):
    rc, out, err = run("defaults", "set", key, json.dumps(value), "--index", idx)
    assert rc == 0, out


class Recording:
    """A query embedder that records every call (a hosted one must never be called)."""
    model_id = "qwen3-embedding-0.6b"

    def __init__(self):
        self.calls = []

    def embed_query(self, text, **kw):
        self.calls.append(text)
        return np.ones(1024, dtype=np.float32) / 32.0


def test_search_without_options_uses_release_defaults(idx):
    _set(idx, "lists.paper", ["card-bm25"])
    _set(idx, "card_profile", "card0")
    _set(idx, "params", {"rrf_k": 30})
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--target", "paper", "--mode", "bm25")
    assert rc == 0, res
    assert res["release_defaults"]["applied"] == {"lists": ["card-bm25"], "card_profile": "card0",
                                                  "params": {"rrf_k": 30}}
    assert list(res["lists"]) == ["card-bm25"] and res["params"]["rrf_k"] == 30 and res["card_profile"] == "card0"
    # explicit options override
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--target", "paper", "--mode", "bm25", "--lists",
                         "chunk-bm25", "--params", '{"rrf_k": 61}')
    assert rc == 0 and list(res["lists"]) == ["chunk-bm25"] and res["params"]["rrf_k"] == 61
    assert set(res["release_defaults"]["applied"]) == {"card_profile"}


def test_defaults_rerank_is_applied_and_resolved(idx, monkeypatch):
    _set(idx, "rerank", {"model": "qwen3-reranker-0.6b", "pool": 20})
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25", "--no-rerank-fallback")
    assert rc == 0
    assert res["release_defaults"]["applied"]["rerank"] == "qwen3-reranker-0.6b"
    assert res["release_defaults"]["applied"]["rerank_pool"] == 20
    assert any(d.startswith("rerank unavailable") for d in res["degraded"])
    assert res["rerank_requested_model"] == "qwen3-reranker-0.6b"


def test_a_corpus_without_release_json_behaves_as_today(tmp_path):
    """Snapshot: a plain corpus (no index.json, no release.json, no vector shards) gives exactly the output of
    ``search()`` as before PKG-184 (hybrid asked, no key: bm25 with today's note; no new keys)."""
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.corpus.search import search
    c = tmp_path / "c"
    rc, out = corpus_cli("add", write_parse_dir(tmp_path / "p"), "--corpus", c, "--no-embed")
    assert rc == 0
    for args, kw in (([], {"mode": "hybrid", "embedder_error": None}), (["--mode", "bm25"], {"mode": "bm25"})):
        rc, res = corpus_cli("search", "widgets", "--corpus", c, *args)
        assert rc == 0 and "release_defaults" not in res and "query_embedder" not in res
        store = open_db(c / "corpus.sqlite")
        try:
            if kw["mode"] == "hybrid":
                kw["embedder_error"] = ("no OpenRouter key (OPENROUTER_API_KEY or "
                                        "~/.config/paperparse/openrouter.env)")
            want = search(store, "widgets", k=8, pool=50, **kw)
        finally:
            store.close()
        assert res == json.loads(json.dumps(want))


def test_index_without_release_bm25_is_unchanged_by_the_defaults_layer(idx):
    rc, with_rel = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25")
    (idx / "release.json").unlink()
    rc2, without = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25")
    assert rc == rc2 == 0 and with_rel.pop("release_defaults")["applied"] == {} and with_rel == without


def test_local_endpoint_is_used(idx, monkeypatch):
    monkeypatch.setattr(E, "query_embedder", lambda model, **kw: E.QueryEmbedder(fake_embedder(), "local",
                                                                                  "http://fake-embed/v1"))
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and res["mode"] == "hybrid", res
    assert res["query_embedder"] == {"policy": "release", "model": "qwen3-embedding-0.6b", "source": "local",
                                     "detail": "http://fake-embed/v1", "ran": True, "hosted_fallback_allowed": False}
    assert not any("hosted" in d for d in res.get("degraded") or [])


def test_no_local_endpoint_hosted_fallback_is_named_in_degraded(idx, monkeypatch):
    _set(idx, "hosted_fallback", "qwen/qwen3-embedding-0.6b")
    emb = Recording()
    monkeypatch.setattr(E, "query_embedder", lambda model, **kw: E.QueryEmbedder(emb, "hosted_fallback",
                                                                                  "qwen/qwen3-embedding-0.6b"))
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and res["query_embedder"]["source"] == "hosted_fallback" and res["query_embedder"]["ran"]
    assert any(d.startswith("hosted query embedder") for d in res["degraded"]) and emb.calls == ["widgets"]


def test_hosted_fallback_null_gives_lexical_and_never_calls(idx, monkeypatch):
    _set(idx, "hosted_fallback", None)
    emb = Recording()
    monkeypatch.setattr(E, "query_embedder", lambda model, **kw: E.QueryEmbedder(emb, "hosted_fallback", "qwen/x"))
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and res["mode"] == "bm25" and NO_LOCAL_QE in res["degraded"] and emb.calls == []
    assert "refused" in res["query_embedder"]["source"]


def test_index_directory_never_pays_a_hosted_query_silently(idx, monkeypatch):
    """PKG-174 follow-up: an index directory (no release) resolves local first; hosted only with the flag."""
    (idx / "release.json").unlink()
    emb = Recording()
    monkeypatch.setattr(E, "query_embedder", lambda model, **kw: E.QueryEmbedder(emb, "hosted_fallback", "qwen/x"))
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and res["mode"] == "bm25" and emb.calls == [] and res["query_embedder"]["policy"] == "local"
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--query-embedder", "allow-hosted")
    assert rc == 0 and emb.calls == ["widgets"] and any("hosted" in d for d in res["degraded"])


def test_add_into_an_index_directory_does_not_embed_hosted(idx, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-never-used")

    def boom(*a, **k):
        raise AssertionError("hosted embedder built")

    import paperparse_ext.corpus.cli as C
    monkeypatch.setattr(C, "_embedder", boom)
    rc, out = corpus_cli("add", write_parse_dir(tmp_path / "new", sha="9" * 64), "--corpus", idx)
    assert rc == 0 and "embed" in out["embed"]["skipped"]
