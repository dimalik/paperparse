"""PKG-20261127-184: G-PAR (serving parity, hosted fallback) and G-REL (latency) on constructed vectors and injected
timings; fake embedders only, no network."""

from __future__ import annotations

import numpy as np
import pytest
from index_helpers import run
from release_helpers import copy, fake_embedder, release, shared, write_regress_pack

from paperparse_ext.index import parity as PA
from paperparse_ext.index import release_cli as RC

QUERIES = ["widgets everywhere", "the method has two parts", "gadgets in the introduction", "small widgets"]


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    return shared(tmp_path_factory, "sample")


def _unit(rng, n, d):
    m = rng.standard_normal((n, d))
    return m / np.linalg.norm(m, axis=1, keepdims=True)


@pytest.mark.parametrize("kind,noise,ok", [("full", 0.0, True), ("full", 0.1, False), ("sample", 0.1, True),
                                           ("sample", 0.3, False)])
def test_cosine_math_on_constructed_vectors(kind, noise, ok):
    rng = np.random.default_rng(1)
    stored = _unit(rng, 200, 64)
    fresh = stored + noise * rng.standard_normal(stored.shape) / 8
    cos = PA.cosine_stats(fresh, stored)
    res = PA.decide(kind, cos, 1.0 if kind == "sample" else None)
    assert res["ok"] is ok and res["thresholds"] == PA.THRESHOLDS[kind]
    names = {c["name"] for c in res["checks"]}
    assert names == ({"cosine_median", "cosine_min"} if kind == "full" else
                     {"cosine_median", "cosine_p5", "top10_overlap"})


def test_thresholds_by_kind_edges():
    assert PA.decide("full", {"median": 0.999, "min": 0.995}, None)["ok"]
    assert not PA.decide("full", {"median": 0.9989, "min": 0.999}, None)["ok"]
    assert not PA.decide("full", {"median": 0.9995, "min": 0.994}, None)["ok"]
    assert PA.decide("sample", {"median": 0.99, "p5": 0.98, "min": 0.5}, 0.9)["ok"]  # min is not a sample check
    assert not PA.decide("sample", {"median": 0.99, "p5": 0.979}, 0.95)["ok"]
    assert not PA.decide("sample", {"median": 0.995, "p5": 0.99}, 0.89)["ok"]
    assert not PA.decide("sample", {"median": 0.995, "p5": 0.99}, None)["ok"]  # overlap not measured
    # wider fresh vectors are cut to the stored width (Matryoshka)
    rng = np.random.default_rng(2)
    full = _unit(rng, 10, 32)
    assert PA.cosine_stats(full, full[:, :16])["min"] > 0.999


def test_serving_parity_on_the_sample_release(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, QUERIES)
    good = PA.serving_parity(idx, fake_embedder(), kind="sample", n=50)
    assert good["ok"], good
    assert good["cosine"]["median"] > 0.999 and good["overlap"] == 1.0 and good["n_queries"] == len(QUERIES)
    assert good["rerank_smoke"] == "not run: no local reranker"
    bad = PA.serving_parity(idx, fake_embedder(rotate=True), kind="sample", n=50)  # another model
    assert not bad["ok"] and bad["cosine"]["median"] < 0.5
    # the same release judged as a full one: cosine thresholds only
    assert PA.serving_parity(idx, fake_embedder(), kind="full", n=50)["ok"]


def test_cli_serving_needs_a_local_embedder_and_records_the_gate(sample, tmp_path, monkeypatch):
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, QUERIES)
    monkeypatch.setattr(RC, "resolve_local_embedder", lambda root, model: (None, "no endpoint"))
    rc, out, _ = run("parity", "--index", idx, "--serving")
    assert rc == 5 and out["error"]["code"] == "no_local_embedder"
    monkeypatch.setattr(RC, "resolve_local_embedder", lambda root, model: (fake_embedder(), "local"))
    monkeypatch.setattr(RC, "resolve_local_reranker", lambda root: None)
    rc, out, _ = run("parity", "--index", idx, "--serving", "--n", "40")
    assert rc == 0 and out["ok"]
    g = release(idx)["gates"]["G-PAR"]
    assert g["where"] == "laptop" and g["ok"] and release(idx)["release_sha256"] == release(sample)["release_sha256"]


def test_cli_hosted_fallback_failure_removes_it(sample, tmp_path, monkeypatch):
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, QUERIES)
    rc, out, _ = run("defaults", "set", "hosted_fallback", "qwen/qwen3-embedding-0.6b", "--index", idx)
    monkeypatch.setattr(RC, "resolve_hosted_fallback",
                        lambda root, model: (fake_embedder(), "qwen/qwen3-embedding-0.6b", "hosted"))
    rc, out, _ = run("parity", "--index", idx, "--hosted-fallback", "--n", "40")
    assert rc == 0 and out["fallback_ok"] is True
    assert release(idx)["defaults"]["hosted_fallback"] == "qwen/qwen3-embedding-0.6b"
    monkeypatch.setattr(RC, "resolve_hosted_fallback",
                        lambda root, model: (fake_embedder(rotate=True), "qwen/qwen3-embedding-0.6b", "hosted"))
    rc, out, _ = run("parity", "--index", idx, "--hosted-fallback", "--n", "40")
    assert rc == 1 and out["fallback_ok"] is False and out["removed_from_resolution"]
    rel = release(idx)
    assert rel["defaults"]["hosted_fallback"] is None and rel["gates"]["G-PAR-fallback"]["fallback_ok"] is False
    assert rel["release_sha256"] == release(sample)["release_sha256"]


def test_hosted_fallback_without_key_or_registry_entry(sample, tmp_path, monkeypatch):
    idx = copy(sample, tmp_path / "idx")
    rc, out, _ = run("parity", "--index", idx, "--hosted-fallback")  # 0.6b has no hosted fallback in the registry
    assert rc == 1 and out["fallback_ok"] is False and release(idx)["defaults"]["hosted_fallback"] is None
    monkeypatch.setattr(RC, "resolve_hosted_fallback", lambda root, model: (None, "x/y", "no OpenRouter key"))
    rc, out, _ = run("parity", "--index", idx, "--hosted-fallback")
    assert rc == 5 and out["error"]["code"] == "no_key"


@pytest.mark.parametrize("kind,secs,ok", [("sample", [0.5] * 9 + [1.9], True), ("sample", [1.1] * 10, False),
                                          ("sample", [0.5] * 9 + [2.1], False), ("full", [1.1] * 10, True),
                                          ("full", [1.0] * 9 + [3.5], False)])
def test_latency_gate_from_injected_timings(kind, secs, ok, sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, [f"query {i}" for i in range(10)])
    it = iter(secs)
    seen = []

    def timer(argv):
        seen.append(argv)
        return next(it)

    res = PA.latency(idx, kind=kind, local_qe=True, timer=timer)
    assert res["ok"] is ok and res["n"] == 10 and res["thresholds_s"] == PA.LATENCY[kind]
    assert res["dense"] == "ran" and res["rerank"] == "not run: no local reranker"
    assert seen[0][1:3] == ["search", "query 0"] and "--query-embedder" in seen[0] and "--mode" not in seen[0]
    assert "--no-rerank" in seen[0] and "--no-rerank-fallback" in seen[0]


def test_latency_without_local_embedder_reports_dense_not_run_and_exits_0(sample, tmp_path, monkeypatch):
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, [f"query {i}" for i in range(5)])
    monkeypatch.setattr(RC, "resolve_local_embedder", lambda root, model: (None, "down"))
    seen = []
    monkeypatch.setattr(PA, "_timer", lambda argv: seen.append(argv) or 5.0)  # slow, but not gated
    rc, out, _ = run("latency", "--index", idx)
    assert rc == 0 and out["dense"] == PA.NO_LOCAL_QE and out["gated"] is False and out["ok"] is False
    assert all(a[a.index("--mode"):a.index("--mode") + 2] == ["--mode", "bm25"] for a in seen) and len(seen) == 5
    assert all("--no-rerank" in a and "--no-rerank-fallback" in a for a in seen)
    assert release(idx)["gates"]["G-REL"]["dense"] == PA.NO_LOCAL_QE


def test_latency_with_rerank_is_reported_not_gated(sample, tmp_path):
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, [f"query {i}" for i in range(4)])
    res = PA.latency(idx, kind="sample", local_qe=True, rerank_local=True,
                     timer=lambda argv: 9.0 if "--rerank" in argv else 0.2)
    assert res["ok"] and res["rerank"]["p95_s"] == 9.0 and res["rerank"]["gated"] is False


def test_rerank_fallback_parity_from_bench_runs_and_its_removal(sample, tmp_path, monkeypatch):
    """PKG-179's rerank-parity wired into the release checks: inputs from bench/runs of the adopted rerank variant;
    a failure sets defaults.rerank_hosted_fallback = null and search then never substitutes the hosted reranker."""
    import json as _j

    from release_helpers import corpus_cli
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, QUERIES)
    run("defaults", "set", "rerank", '{"model": "qwen3-reranker-0.6b", "pool": 20}', "--index", idx)
    import sqlite3
    con = sqlite3.connect(idx / "corpus.sqlite")
    cids = [r[0] for r in con.execute("SELECT chunk_id FROM chunk ORDER BY chunk_id LIMIT 12")]
    con.close()
    runs = idx / "bench" / "runs"
    runs.mkdir(parents=True)
    lines = [{"qid": "q000", "hits": [{"chunk_id": c, "score": 1.0 - i / 20} for i, c in enumerate(cids)]},
             {"qid": "q001", "hits": [{"chunk_id": c, "unit_id": "p", "score": 0.5} for c in cids]},  # paper units
             {"qid": "q002", "hits": [{"chunk_id": cids[0], "score": 0.5}]}]  # too few
    (runs / "rerank-qwen3-reranker-0.6b@20.jsonl").write_text("".join(_j.dumps(x) + "\n" for x in lines))
    got = {}

    def fake(root, files, hosted, n):
        got.update(hosted=hosted, n=n, queries=open(files["queries"]).read(), local=open(files["local_scores"]).read())
        return 1, {"pass": False, "queries": 1, "mean_top10_overlap": 0.4, "pass_rule": "x", "cost_usd": 0.001}

    monkeypatch.setattr(RC, "run_rerank_parity", fake)
    rc, out, _ = run("parity", "--index", idx, "--rerank-fallback")
    assert rc == 1 and out["fallback_ok"] is False and out["removed_from_resolution"]
    assert got["hosted"] == "qwen/qwen3-reranker-8b" and got["n"] == RC.RERANK_PARITY_MAX_CALLS
    assert [x["qid"] for x in map(_j.loads, got["queries"].splitlines())] == ["q000"]
    assert len(_j.loads(got["local"].splitlines()[0])["items"]) == 12
    rel = release(idx)
    assert rel["defaults"]["rerank_hosted_fallback"] is None and rel["gates"]["G-PAR-rerank-fallback"]["ok"] is False
    seen = {}
    import paperparse_ext.corpus.rerank as RR

    def qr(model, **kw):
        seen.update(model=model, allow_fallback=kw.get("allow_fallback"))
        return None, None, "no local endpoint"

    monkeypatch.setattr(RR, "query_reranker", qr)
    rc, res = corpus_cli("search", "widgets", "--corpus", idx, "--mode", "bm25")
    assert rc == 0 and seen == {"model": "qwen3-reranker-0.6b", "allow_fallback": False}


def test_latency_through_the_real_cli_with_a_default_rerank(sample, tmp_path, monkeypatch):
    """Review item 2: the gated baseline runs without the release's default reranker; both passes refuse a hosted
    rerank fallback (the CLI path itself, not argv only)."""
    import paperparse_ext.corpus.rerank as RR
    from release_helpers import corpus_cli
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, [f"widgets {i}" for i in range(3)])
    run("defaults", "set", "rerank", '{"model": "qwen3-reranker-0.6b", "pool": 20}', "--index", idx)
    calls = []

    def qr(model, **kw):
        calls.append((model, kw.get("allow_fallback")))
        return None, None, "no local endpoint"

    monkeypatch.setattr(RR, "query_reranker", qr)
    outs = []

    def timer(argv):
        rc, res = corpus_cli(*argv[1:])
        assert rc == 0, res
        outs.append(res)
        return 0.1

    res = PA.latency(idx, kind="sample", local_qe=True, rerank_local=True, timer=timer)
    assert res["ok"] and res["n"] == 3 and res["rerank"]["n"] == 3
    assert len(calls) == 3 and all(c == ("qwen3-reranker-0.6b", False) for c in calls)  # rerank pass only, no fallback
    assert all("rerank" not in o["release_defaults"]["applied"] for o in outs[:3])


def test_rerank_parity_service_failure_nulls_the_fallback(sample, tmp_path, monkeypatch):
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, QUERIES)
    run("defaults", "set", "rerank", '{"model": "qwen3-reranker-0.6b", "pool": 20}', "--index", idx)
    run("defaults", "set", "rerank_hosted_fallback", "qwen/qwen3-reranker-8b", "--index", idx)
    import json as _j
    import sqlite3
    con = sqlite3.connect(idx / "corpus.sqlite")
    cids = [r[0] for r in con.execute("SELECT chunk_id FROM chunk ORDER BY chunk_id LIMIT 12")]
    con.close()
    (idx / "bench" / "runs").mkdir(parents=True)
    (idx / "bench" / "runs" / "rerank-qwen3-reranker-0.6b@20.jsonl").write_text(_j.dumps(
        {"qid": "q000", "hits": [{"chunk_id": c, "score": 1 - i / 20} for i, c in enumerate(cids)]}) + "\n")
    for code in (4, 5):
        monkeypatch.setattr(RC, "run_rerank_parity", lambda *a, code=code: (code, {"error": {"code": "hosted_failed",
                                                                                              "message": "HTTP 503"}}))
        rc, out, _ = run("parity", "--index", idx, "--rerank-fallback")
        assert rc == 5 and out["error"]["code"] == "hosted_failed"
        rel = release(idx)
        assert rel["defaults"]["rerank_hosted_fallback"] is None
        assert rel["gates"]["G-PAR-rerank-fallback"]["fallback_ok"] is False
        run("defaults", "set", "rerank_hosted_fallback", "qwen/qwen3-reranker-8b", "--index", idx)


def test_rerank_parity_inputs_read_only_the_regression_queries(sample, tmp_path):
    import json as _j
    idx = copy(sample, tmp_path / "idx")
    write_regress_pack(idx, ["widgets everywhere"])
    sets = idx / "bench" / "sets"
    sets.mkdir(parents=True)
    (sets / "qs-heldout.jsonl").write_text(_j.dumps({"qid": "h1", "query": "held-out text"}) + "\n")
    (idx / "bench" / "runs").mkdir(parents=True)
    hits = [{"chunk_id": f"c{i}", "score": 1 - i / 20} for i in range(12)]
    (idx / "bench" / "runs" / "rerank-m@20.jsonl").write_text(
        "".join(_j.dumps({"qid": q, "hits": hits}) + "\n" for q in ("q000", "h1")))
    got = PA.rerank_parity_inputs(idx, "m", 20, tmp_path / "out")
    assert got["n"] == 1 and "held-out" not in (tmp_path / "out" / "queries.jsonl").read_text()
