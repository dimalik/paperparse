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


# --- consent: deny by default (PKG-184 review) ----------------------------------------------------------

@pytest.fixture()
def no_servers_and_a_key(monkeypatch):
    """A key exists, no local server answers, and the network raises: any hosted call is a test failure."""
    import paperparse_ext.corpus.rerank as RR
    calls = []

    def transport(url, body, key, **kw):
        calls.append(url)
        raise AssertionError(f"hosted call to {url}")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-never-sent")
    monkeypatch.setattr(E, "_http_transport", transport)
    monkeypatch.setattr(E, "serve_status", lambda *a, **k: [])
    monkeypatch.setattr(RR, "serve_status", lambda *a, **k: [])
    return calls


def _fresh_4b_release(sample, tmp_path):
    """A release made now whose default embedder (qwen3-embedding-4b) and reranker have hosted fallbacks."""
    from paperparse_ext.index.layout import write_json_atomic
    idx = copy(sample, tmp_path / "idx4b")
    cfg = json.loads((idx / "index.json").read_text())
    cfg["embedders"] = ["qwen3-embedding-4b"]
    (idx / "index.json").write_text(json.dumps(cfg))
    write_json_atomic(idx / "reports" / "bench.json", {"numbers": {"chosen": {"rerank": "rerank-qwen3-reranker-4b@20"}}})
    rc, out, err = run("run", "release", "--index", idx, "--allow-incomplete-sweeps", "--redo")
    assert rc == 0, (out, err[-2000:])
    d = json.loads((idx / "release.json").read_text())["defaults"]
    assert d["embedder"] == "qwen3-embedding-4b" and d["hosted_fallback"] is None
    assert d["hosted_fallback_candidate"] == "qwen/qwen3-embedding-4b"
    assert d["rerank"] == {"model": "qwen3-reranker-4b", "pool": 20} and d["rerank_hosted_fallback"] is None
    assert d["rerank_hosted_fallback_candidate"]
    return idx


def test_fresh_release_with_a_key_makes_no_hosted_call(sample, tmp_path, no_servers_and_a_key):
    idx = _fresh_4b_release(sample, tmp_path)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and no_servers_and_a_key == []
    assert res["mode"] == "bm25" and NO_LOCAL_QE in res["degraded"]
    assert res["query_embedder"]["source"].startswith("hosted_fallback (refused")
    assert res["release_defaults"]["applied"]["rerank"] == "qwen3-reranker-4b"
    assert any(x.startswith("rerank unavailable") and "not allowed" in x for x in res["degraded"])
    # a missing field means deny too
    rel = json.loads((idx / "release.json").read_text())
    for k in ("hosted_fallback", "rerank_hosted_fallback"):
        del rel["defaults"][k]
    (idx / "release.json").write_text(json.dumps(rel))
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and no_servers_and_a_key == [] and res["mode"] == "bm25"


def test_hosted_calls_need_a_per_call_flag_or_a_human_setting(sample, tmp_path, no_servers_and_a_key):
    idx = _fresh_4b_release(sample, tmp_path)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--query-embedder", "allow-hosted", "--no-rerank")
    # the flag accepts the hosted fallback (this fixture has no 4b vectors, so no query is embedded)
    assert rc == 0 and res["query_embedder"]["source"] == "hosted_fallback"
    assert "rerank" not in res["release_defaults"]["applied"]
    no_servers_and_a_key.clear()
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25", "--rerank-fallback", "allow-hosted")
    assert rc == 0 and no_servers_and_a_key  # the hosted reranker was tried for this call
    no_servers_and_a_key.clear()
    rc, out, _ = run("defaults", "set", "rerank_hosted_fallback", "qwen/qwen3-reranker-8b", "--index", idx)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25")
    assert rc == 0 and no_servers_and_a_key  # a human set it on this copy
    no_servers_and_a_key.clear()
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25", "--no-rerank")
    assert rc == 0 and no_servers_and_a_key == [] and "rerank_model" not in res
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25", "--no-rerank", "--rerank")
    assert rc == 2


def test_first_stage_default_goes_into_params_unless_given(idx, monkeypatch):
    _set(idx, "first_stage", "flat")
    monkeypatch.setattr(E, "query_embedder", lambda model, **kw: E.QueryEmbedder(fake_embedder(), "local", "x"))
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert rc == 0 and res["release_defaults"]["applied"]["first_stage"] == "flat"
    assert res["params"]["first_stage"] == "flat"
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--params", '{"first_stage": "auto"}')
    assert rc == 0 and "first_stage" not in res["release_defaults"]["applied"]


def test_explicit_dimensions_beat_the_vector_set_default(idx, monkeypatch):
    _set(idx, "vector_form", {"dims": 256, "dtype": "float16"})
    import shutil
    shutil.copytree(idx / "vectors" / "qwen3-embedding-0.6b", idx / "vectors" / "qwen3-embedding-0.6b@256")
    seen = []

    def qe(model, **kw):
        seen.append(model)
        return E.QueryEmbedder(None, None, "none")

    monkeypatch.setattr(E, "query_embedder", qe)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx)
    assert res["release_defaults"]["applied"]["vector_set"] == "qwen3-embedding-0.6b@256"
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--dimensions", "512")
    assert "vector_set" not in res["release_defaults"]["applied"] and "embedder" not in res["release_defaults"]["applied"]


def test_find_results_honours_the_release_results_default(idx):
    _set(idx, "results", "rows")
    rc, res = corpus_cli("find-results", "--task", "widgets", "--corpus", idx)
    assert rc == 0 and res["results"] == "rows" and res["path"] == "rows" and "skipped" in res["tuples"]
    assert res["release_defaults"]["applied"] == {"results": "rows"}
    rc, res = corpus_cli("find-results", "--task", "widgets", "--corpus", idx, "--results", "tuples")
    assert rc == 0 and res["results"] == "tuples" and res["release_defaults"]["applied"] == {}


def test_db_option_inside_an_index_or_release_keeps_the_consent_rule(sample, tmp_path, no_servers_and_a_key):
    idx = _fresh_4b_release(sample, tmp_path)
    for corpus in (idx, tmp_path / "elsewhere"):  # --corpus the release itself, or somewhere else
        rc, res = corpus_cli("search", "widgets", "--corpus", corpus, "--db", idx / "corpus.sqlite", "--model",
                             "qwen3-embedding-4b")
        assert rc == 0 and no_servers_and_a_key == [] and res["mode"] == "bm25", res
        assert res["query_embedder"]["policy"] in ("local", "release") and NO_LOCAL_QE in res["degraded"]
    rc, res = corpus_cli("search", "widgets", "--db", idx / "corpus.sqlite", "--model", "qwen3-embedding-4b",
                         "--corpus", tmp_path / "elsewhere", "--query-embedder", "allow-hosted")
    assert rc == 0 and res["query_embedder"]["source"] == "hosted_fallback"  # the per-call flag
