"""PKG-173: S8 ``embed`` on a 30-paper fixture with fake endpoints — shards, order, de-duplication,
resume, smoke, hosted arms (caps, sample rule, bulk ledger), endpoint failures, instances in
status / gate / verify, currency. No network."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from corpus_helpers import make_doc
from embed_helpers import FakeEndpoint, fake_embed_env
from index_helpers import FAKE_EMBED_URL, chandra, init, run, run_stage_offline
from paperparse_ext.corpus import models
from paperparse_ext.corpus.spend import month_spent
from paperparse_ext.corpus.vecstore import VecStore
from paperparse_ext.index import refvec, stage_embed
from paperparse_ext.index.layout import Layout

MODEL = "qwen3-embedding-0.6b"
VDIR = "qwen3-embedding-0.6b"
SMOKE = len(refvec.TEXTS) + len(refvec.QUERIES)  # texts the smoke sends per endpoint


def _doc(i: int) -> dict:
    d = make_doc()
    for b in d["blocks"]:
        if b["role"] == "title":
            b["md"] = b["text"] = f"Widget Paper Number {i}"
        if b["role"] == "abstract":
            b["md"] = b["text"] = f"We study widget family {i % 7}. They are small."
    return d


def _tree(base: Path, n: int = 30) -> Path:
    root = base / "parsed"
    for i in range(n):
        chandra(root, f"2403.{i + 1:05d}", sha_=f"{i + 1:016x}" + "0" * 48, doc=_doc(i))
    return root


def _index(tmp_path, n=30, *extra, name="idx") -> Path:
    idx = tmp_path / name
    init(idx, _tree(tmp_path, n), "--shard-papers", "10", *extra)
    for s in ("inventory", "bundle", "chunk"):
        rc, out, err = run_stage_offline(idx, s)
        assert rc == 0, (s, out, err)
    return idx


def _records(idx, name):
    with gzip.open(idx / "chunks" / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [c for line in f for c in json.loads(line)["chunks"]]


def _embed(idx, fake, *extra, refdir=None):
    with fake_embed_env(fake, refdir or idx.parent / "refvec"):
        return run("run", "embed", "--index", idx, "--model", MODEL, "--endpoint", FAKE_EMBED_URL, *extra)


@pytest.fixture
def idx(tmp_path):
    return _index(tmp_path)


def test_shards_order_dedup_and_vectors(idx):
    fake = FakeEndpoint()
    rc, out, err = _embed(idx, fake)
    assert rc == 0 and out["gate"] == "pass", err
    assert out["stage"] == f"embed.{VDIR}"
    vs = VecStore(idx / "vectors" / VDIR)
    names = sorted(json.loads((idx / "state" / "chunk.json").read_text())["shards"])
    assert [s["name"] for s in vs.shards()] == names == ["shard-0000", "shard-0001", "shard-0002"]
    requested = fake.texts()
    smoke = SMOKE
    for name in names:
        recs = _records(idx, name)
        ids, v = vs.open_shard(name)
        assert [i.decode() for i in ids] == [c["chunk_id"] for c in recs]  # input order kept
        for row, c in enumerate(recs):
            assert np.allclose(v[row], fake._vec(c["text_embed"], 1024) / np.linalg.norm(
                fake._vec(c["text_embed"], 1024)), atol=2e-3)
    per_shard = [len({c["text_sha256"] for c in _records(idx, n)}) for n in names]
    assert len(requested) == smoke + sum(per_shard)  # each distinct text once per shard
    body = fake.embed_calls[-1][1]
    assert len(body["input"]) <= 64 and body["truncate_prompt_tokens"] == 8192
    n = out["numbers"]
    assert n["vectors"] == sum(len(_records(idx, x)) for x in names) and n["empty_texts"] == 0
    assert n["unique_texts"] == sum(per_shard) and n["smoke_min_cosine"] >= 0.99
    assert n["vllm_versions"] == [n["lock_vllm_version"]] and n["endpoints"][0]["texts_per_second"] > 0
    checks = {c["name"]: c for c in out["checks"]}
    assert all(c["ok"] for c in out["checks"]) and checks["duplicate_min_cosine"]["advisory"]
    assert set(checks) == {"coverage_id_mismatch", "shards_out_of_order", "max_norm_deviation", "nonfinite_vectors",
                           "duplicate_min_cosine", "smoke_min_cosine", "shards_vllm_version_not_lock", "provenance_current"}
    meta = vs.meta()
    assert meta["model_id"] == MODEL and meta["dim"] == 1024 and meta["vllm_version"] == n["lock_vllm_version"]
    md = (idx / "reports" / f"embed.{VDIR}.md").read_text()
    assert "smoke_min_cosine ≥ 0.99: ok" in md and "shards_vllm_version_not_lock = 0: ok" in md
    assert all(k is None for _, _, k in fake.calls)  # local: no key ever sent


def test_second_run_makes_no_request_and_a_removed_shard_is_redone(idx):
    rc, out, _ = _embed(idx, FakeEndpoint())
    assert rc == 0
    vs = VecStore(idx / "vectors" / VDIR)
    before = {n: vs.vec_path(n).read_bytes() for n in ("shard-0000", "shard-0001", "shard-0002")}
    fake = FakeEndpoint()
    rc, out, _ = _embed(idx, fake)
    assert rc == 0 and fake.calls == [] and out["numbers"]["shards_done_now"] == 0
    assert out["numbers"]["smoke_min_cosine"] >= 0.99  # carried from the run that embedded
    vs.vec_path("shard-0001").unlink()
    fake = FakeEndpoint()
    rc, out, _ = _embed(idx, fake)
    assert rc == 0 and out["numbers"]["shards_done_now"] == 1
    ids1 = {c["chunk_id"] for c in _records(idx, "shard-0001")}
    assert len(fake.texts()) == SMOKE + len({c["text_sha256"] for c in _records(idx, "shard-0001")})
    assert {n: vs.vec_path(n).read_bytes() for n in before} == before  # same bytes again
    assert {i.decode() for i in vs.open_shard("shard-0001")[0]} == ids1
    rc, out, _ = run("verify", "--index", idx, "--stage", f"embed.{VDIR}")
    assert rc == 0 and out["shards_ok"] == 3
    vs.vec_path("shard-0002").write_bytes(vs.vec_path("shard-0000").read_bytes())
    rc, out, _ = run("verify", "--index", idx, "--stage", f"embed.{VDIR}")
    assert rc == 1 and [b["shard"] for b in out["shards_bad"]] == ["shard-0002"]


def test_rotated_vectors_fail_the_smoke_before_any_shard(idx):
    rc, out, err = _embed(idx, FakeEndpoint(rotate=True))
    assert rc == 5 and out["error"]["code"] == "smoke" and out["error"]["smoke_min_cosine"] < 0.99
    assert "min cosine" in out["error"]["message"]
    assert VecStore(idx / "vectors" / VDIR).shards() == []
    assert not list((idx / "vectors" / VDIR).glob("shard-*"))
    man = json.loads((idx / "state" / f"embed.{VDIR}.json").read_text())
    assert man["status"] == "failed" and man["shards"] == {}


def test_version_lock_is_checked_before_the_first_shard(idx):
    for v in ("0.1.0", None):  # another version, or no /version at all
        fake = FakeEndpoint(version=v)
        rc, out, _ = _embed(idx, fake)
        assert rc == 5 and out["error"]["code"] == "version" and fake.embed_calls == []
        assert VecStore(idx / "vectors" / VDIR).shards() == []


def test_empty_texts_skipped_and_counted_with_a_text_form(idx):
    """``--text-form ctx`` reads ``text_forms.ctx``; records without it are empty: skipped, counted."""
    L = Layout(idx)
    for name in ("shard-0000", "shard-0001", "shard-0002"):
        p = L.chunks / f"{name}.jsonl.gz"
        with gzip.open(p, "rt", encoding="utf-8") as f:
            lines = [json.loads(x) for x in f]
        for ln in lines:
            for c in ln["chunks"]:
                if c["kind"] == "passage":
                    c["text_forms"] = {"ctx": "context: " + c["text_embed"]}
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write("".join(json.dumps(x) + "\n" for x in lines))
    fake = FakeEndpoint()
    rc, out, err = _embed(idx, fake, "--text-form", "ctx")
    assert rc == 0, err
    assert out["stage"] == f"embed.{VDIR}~ctx"
    n = out["numbers"]
    recs = [c for s in ("shard-0000", "shard-0001", "shard-0002") for c in _records(idx, s)]
    passages = [c for c in recs if c["kind"] == "passage"]
    assert n["vectors"] == len(passages) and n["empty_texts"] == len(recs) - len(passages)
    assert all(t.startswith("context: ") for t in fake.texts()[SMOKE:])
    assert (idx / "vectors" / f"{VDIR}~ctx" / "meta.json").is_file()


def test_dense_kinds_and_equation_dense_select_records(tmp_path):
    idx = _index(tmp_path, 10)
    cfg = json.loads((idx / "index.json").read_text())
    cfg.update(dense_kinds=["passage", "equation"], equation_dense="none")
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = _embed(idx, FakeEndpoint())
    assert rc == 0
    recs = _records(idx, "shard-0000")
    assert out["numbers"]["vectors"] == sum(c["kind"] == "passage" for c in recs)
    assert out["params"]["dense_kinds"] == ["passage", "equation"] and out["params"]["equation_dense"] == "none"
    cfg["equation_dense"] = "all"  # a changed selection refuses to mix old and new shards
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = _embed(idx, FakeEndpoint())
    assert rc == 2 and out["error"]["code"] == "inputs_changed"
    rc, out, _ = _embed(idx, FakeEndpoint(), "--redo")
    assert rc == 0 and out["numbers"]["vectors"] == sum(c["kind"] in ("passage", "equation") for c in recs)


def test_endpoint_dropped_after_three_failures_and_none_left_is_exit_5(idx):
    import re
    second = re.compile(r"Number 1\d\b")  # the papers of shard-0001: every record's header names them
    fake = FakeEndpoint(fail_if=lambda t: bool(second.search(t)))
    rc, out, err = _embed(idx, fake)
    assert rc == 5 and out["error"]["code"] == "service" and "rerun the same command" in out["error"]["message"]
    man = json.loads((idx / "state" / f"embed.{VDIR}.json").read_text())
    assert sorted(man["shards"]) == ["shard-0000"] == [s["name"] for s in VecStore(idx / "vectors" / VDIR).shards()]
    assert "dropped after 3 failed requests" in (idx / "logs" / f"embed.{VDIR}.log").read_text()
    fake = FakeEndpoint()
    rc, out, _ = _embed(idx, fake)  # the server is back: only the rest is done
    assert rc == 0 and out["numbers"]["shards_done_now"] == 2
    assert not any("Number 0" in t or "Number 5 " in t for t in fake.texts()[SMOKE:])


def test_a_second_endpoint_takes_over(idx):
    class Two:
        def __init__(self):
            self.good, self.bad = FakeEndpoint(), FakeEndpoint(fail_if=lambda t: "Widget" in t)

        def __call__(self, url, body, key):
            return (self.bad if "//bad" in url else self.good)(url, body, key)

    t = Two()
    with fake_embed_env(t, idx.parent / "refvec"):
        rc, out, err = run("run", "embed", "--index", idx, "--model", MODEL, "--endpoint", "http://bad/v1",
                           "--endpoint", "http://good/v1")
    assert rc == 0, err
    eps = {e["url"]: e for e in out["numbers"]["endpoints"]}
    assert eps["http://bad/v1"]["dropped"] and eps["http://bad/v1"]["texts"] == 0
    assert eps["http://good/v1"]["texts"] == out["numbers"]["unique_texts"]


def test_no_endpoint_is_exit_5(idx, monkeypatch):
    monkeypatch.setattr("paperparse_ext.corpus.embed.serve_status", lambda profile, **k: [])
    with fake_embed_env(FakeEndpoint(), idx.parent / "refvec"):
        rc, out, _ = run("run", "embed", "--index", idx, "--model", MODEL)
    assert rc == 5 and "serve-model.sh embed-qwen3-0.6b start" in out["error"]["message"]


def test_usage_errors(idx, tmp_path):
    rc, out, _ = run("run", "embed", "--index", idx)
    assert rc == 2 and "--model" in out["error"]["message"]
    rc, out, _ = run("run", "embed", "--index", idx, "--model", "no/such-model")
    assert rc == 2 and "not in the registry" in out["error"]["message"]
    rc, out, _ = run("run", "embed", "--index", idx, "--model", MODEL, "--max-usd", "1")
    assert rc == 2
    rc, out, _ = run("run", "embed", "--index", idx, "--model", MODEL, "--variant", "Bad Name")
    assert rc == 2
    with fake_embed_env(FakeEndpoint(), idx.parent / "refvec"):
        rc, out, _ = run("run", "embed", "--index", idx, "--model", MODEL, "--endpoint", FAKE_EMBED_URL,
                         "--variant", "small")
    assert rc == 2 and "chunk variant small" in out["error"]["message"]
    rc, out, _ = run("run", "chunk", "--index", idx, "--model", MODEL)
    assert rc == 2 and "does not take --model" in out["error"]["message"]


def test_missing_reference_vectors_is_exit_2(idx, tmp_path):
    from paperparse_ext.index import refvec
    with fake_embed_env(FakeEndpoint(), tmp_path / "refs"):
        refvec.refvec_path(MODEL).unlink()
        rc, out, _ = run("run", "embed", "--index", idx, "--model", MODEL, "--endpoint", FAKE_EMBED_URL)
    assert rc == 2 and out["error"]["code"] == "no_refvec" and "refvec make" in out["error"]["message"]


def test_vector_dir_names():
    assert stage_embed.vector_dir_name("openai/text-embedding-3-small@1024") == "openai--text-embedding-3-small@1024"
    assert stage_embed.vector_dir_name(MODEL, "hdr_llm") == f"{VDIR}~hdr_llm"
    assert stage_embed.vector_dir_name(MODEL, "hdr", "small") == f"{VDIR}+small"
    from paperparse_ext.corpus.vectors import slug
    for m in models.ARMS:
        assert stage_embed.vector_dir_name(m) == slug(m)


# --- instances: status, gate, needs -------------------------------------------------------------

def test_status_and_gate_see_instances(idx):
    rc, out, _ = run("status", "--index", idx)
    st = {s["stage"]: s for s in out["stages"]}
    assert st["embed"]["status"] == "not run" and st["embed"]["instances"] == []
    rc, out, _ = _embed(idx, FakeEndpoint())
    assert rc == 0
    rc, out, err = run("status", "--index", idx)
    st = {s["stage"]: s for s in out["stages"]}
    assert st["embed"]["status"] == "done" and st["embed"]["instances"] == [f"embed.{VDIR}"]
    assert st[f"embed.{VDIR}"]["gate"] == "pass" and st[f"embed.{VDIR}"]["instance_of"] == "embed"
    assert st[f"embed.{VDIR}"]["shards_done"] == 3
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "embed" not in [f["stage"] for f in out["failing"]]
    cfg = json.loads((idx / "index.json").read_text())
    cfg["embedders"] = [MODEL, "qwen3-embedding-4b"]
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = run("gate", "pilot", "--index", idx)
    f = {x["stage"]: x for x in out["failing"]}
    assert "embed.qwen3-embedding-4b" in f["embed"]["reason"]


def test_changed_chunk_shards_make_embed_stale(idx):
    rc, out, _ = _embed(idx, FakeEndpoint())
    assert rc == 0
    assert run("run", "chunk", "--index", idx, "--redo")[0] == 0  # same bytes again: still current
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "embed" not in [f["stage"] for f in out["failing"]]
    man = json.loads((idx / "state" / "chunk.json").read_text())
    man["shards"]["shard-0000"]["sha256"] = "0" * 64  # a chunk shard that changed
    (idx / "state" / "chunk.json").write_text(json.dumps(man))
    rc, out, _ = run("gate", "pilot", "--index", idx)
    f = {x["stage"]: x for x in out["failing"]}
    assert "out of date" in f["embed"]["reason"]


def test_embed_code_hash_and_formats():
    st = stage_embed.STAGE
    assert {p.name for p in st.code_files()} == {"stage_embed.py"}
    assert st.format_versions() == {"EMBED_FORMAT": 1, "VECTORS_FORMAT": 1}
    src = Path(stage_embed.__file__).read_text()
    head = src.split("def ", 1)[0]
    assert "import numpy" not in head and "from ..corpus" not in head  # heavy imports are lazy


# --- hosted comparison arms ---------------------------------------------------------------------

HOSTED = "openai/text-embedding-3-small@1024"
HDIR = "openai--text-embedding-3-small@1024"


def _hosted(idx, fake, *extra):
    with fake_embed_env(fake, idx.parent / "refvec"):
        return run("run", "embed", "--index", idx, "--model", HOSTED, *extra)


@pytest.fixture
def sample_idx(tmp_path):
    return _index(tmp_path, 30, "--sample", "30", name="sample-idx")


def test_hosted_needs_max_usd_sample_and_key(idx, sample_idx, monkeypatch):
    rc, out, _ = _hosted(sample_idx, FakeEndpoint(1536), "--max-usd", "1")
    assert rc == 2 and "key" in out["error"]["message"]
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    rc, out, _ = _hosted(sample_idx, FakeEndpoint(1536))
    assert rc == 2 and "--max-usd" in out["error"]["message"]
    rc, out, _ = _hosted(idx, FakeEndpoint(1536), "--max-usd", "1")  # not a sample index
    assert rc == 2 and "sample" in out["error"]["message"]
    rc, out, _ = _hosted(sample_idx, FakeEndpoint(1536), "--max-usd", "5")  # above the approved $4
    assert rc == 2 and "approved cap" in out["error"]["message"]
    rc, out, _ = _hosted(sample_idx, FakeEndpoint(1536), "--max-usd", "1", "--endpoint", "http://x/v1")
    assert rc == 2
    with fake_embed_env(FakeEndpoint(1536), sample_idx.parent / "refvec"):
        rc, out, _ = run("run", "embed", "--index", sample_idx, "--model", "qwen/qwen3-embedding-8b", "--max-usd", "1")
    assert rc == 2 and "not a hosted comparison arm" in out["error"]["message"]


def test_hosted_run_books_bulk_and_leaves_month_spent(sample_idx, monkeypatch, tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(ledger))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    month0 = month_spent(ledger)
    fake = FakeEndpoint(1536)
    rc, out, err = _hosted(sample_idx, fake, "--max-usd", "1")
    assert rc == 0, err
    lines = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert lines and all(e["scope"] == "bulk" and e["model"] == HOSTED for e in lines)
    assert month_spent(ledger) == month0 == 0.0
    n = out["numbers"]
    assert n["live_price_per_mtok"] == 0.02 and n["estimate_usd"] <= 1 and n["spent_usd"] > 0
    assert "smoke_min_cosine" not in {c["name"] for c in out["checks"]}
    assert all(c[1]["dimensions"] == 1024 for c in fake.embed_calls)
    assert all(k == "test-key" for u, b, k in fake.calls) and fake.calls[0][0].endswith("/embeddings/models")
    assert VecStore(sample_idx / "vectors" / HDIR).meta()["dim"] == 1024
    assert "test-key" not in (sample_idx / "logs" / f"embed.{HDIR}.log").read_text()
    assert "test-key" not in json.dumps(out)


def test_hosted_live_price_and_estimate_guards(sample_idx, monkeypatch, tmp_path):
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(tmp_path / "l.jsonl"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    fake = FakeEndpoint(1536, prices={"openai/text-embedding-3-small": "0.00000003"})  # +50 %
    rc, out, _ = _hosted(sample_idx, fake, "--max-usd", "1")
    assert rc == 2 and out["error"]["code"] == "price" and fake.embed_calls == []
    fake = FakeEndpoint(1536, prices={})
    rc, out, _ = _hosted(sample_idx, fake, "--max-usd", "1")
    assert rc == 2 and out["error"]["code"] == "price"
    fake = FakeEndpoint(1536)
    rc, out, _ = _hosted(sample_idx, fake, "--max-usd", "0.000001")
    assert rc == 2 and out["error"]["code"] == "estimate" and fake.embed_calls == []
    assert not (tmp_path / "l.jsonl").exists()


def test_hosted_cap_stops_the_stage_and_keeps_finished_shards(sample_idx, monkeypatch, tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(ledger))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    # the estimate (characters / 3) is under the cap, but the provider bills far more per call
    fake = FakeEndpoint(1536, prices={"openai/text-embedding-3-small": "0.00000002"})
    real_call = fake.__call__

    def billed(url, body, key):
        st, resp = real_call(url, body, key)
        if body is not None and "usage" in resp:
            resp["usage"]["cost"] = 0.004
        return st, resp

    rc, out, err = _hosted(sample_idx, billed, "--max-usd", "0.01")
    assert rc == 2 and out["error"]["code"] == "cap", err
    man = json.loads((sample_idx / "state" / f"embed.{HDIR}.json").read_text())
    kept = sorted(man["shards"])
    assert man["status"] == "failed" and kept == [s["name"] for s in VecStore(sample_idx / "vectors" / HDIR).shards()]
    total = sum(json.loads(x)["cost_usd"] for x in ledger.read_text().splitlines())
    # the cap is enforced before each call with its worst-case estimate; a provider that bills more
    # than that can overshoot by the calls in flight (one here: workers 1)
    assert total <= 0.01 + 0.004 + 1e-9 and month_spent(ledger) == 0.0


# --- review fixes (PKG-173 review) --------------------------------------------------------------

def _pool_with(transport, n_threads=4):
    from paperparse_ext.corpus.embed import EmbedConfig, Embedder, EndpointClient
    ep = stage_embed._Endpoint("http://x/v1", Embedder(EmbedConfig(MODEL), EndpointClient("http://x/v1", None, transport),
                                                       None))
    batches = [[(f"s{i}", f"text {i}")] for i in range(6)] + [[("sb", "bad text")]]
    res: dict = {}

    def go():
        try:
            res["out"] = stage_embed._run_pool([ep], batches, n_threads, lambda m: None)
        except BaseException as e:  # noqa: BLE001
            res["err"] = e
    import threading
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(15)
    assert not t.is_alive(), "the pool hangs"
    return res, ep


@pytest.mark.parametrize("kind", ["incomplete", "malformed", "raises"])
def test_pool_never_hangs(kind, monkeypatch):
    import http.client
    monkeypatch.setattr(stage_embed, "_sleep", lambda s: None)
    fake = FakeEndpoint()

    def tr(url, body, key):
        if body is not None and any("bad" in t for t in body["input"]):
            if kind == "incomplete":
                raise http.client.IncompleteRead(b"x")
            if kind == "malformed":
                return 200, {"data": [{"index": i} for i in range(len(body["input"]))]}
            raise KeyboardInterrupt  # anything at all: recorded, the pool stops, re-raised here
        return fake(url, body, key)
    res, ep = _pool_with(tr)
    if kind == "raises":
        assert isinstance(res["err"], KeyboardInterrupt)
    else:  # retried, the endpoint dropped after 3 failures: exit 5
        assert getattr(res["err"], "exit_code", None) == 5 and ep.dropped


def test_single_400_is_an_input_error_not_an_endpoint_failure(monkeypatch):
    fake = FakeEndpoint()

    def tr(url, body, key):
        if body is not None and any("bad" in t for t in body["input"]):
            return 400, {"error": {"message": "bad input"}}
        return fake(url, body, key)
    res, ep = _pool_with(tr)
    assert isinstance(res["err"], stage_embed.InputRejected) and res["err"].sha == "sb"
    assert ep.fails == 0 and not ep.dropped


def test_input_rejected_names_the_chunk_and_is_not_exit_5(idx):
    target = _records(idx, "shard-0001")[3]

    class Refuse(FakeEndpoint):
        def __call__(self, url, body, key):
            if body is not None and target["text_embed"] in body["input"]:
                return 400, {"error": {"message": "input rejected"}}
            return super().__call__(url, body, key)
    rc, out, _ = _embed(idx, Refuse())
    assert rc == 1 and out["error"]["code"] == "input_rejected"
    assert target["chunk_id"] in out["error"]["chunk_ids"] and out["error"]["shard"] == "shard-0001"
    assert [s["name"] for s in VecStore(idx / "vectors" / VDIR).shards()] == ["shard-0000"]


def test_429_honours_retry_after(idx, monkeypatch):
    waits = []
    monkeypatch.setattr(stage_embed, "_sleep", waits.append)
    n = [0]

    class Busy(FakeEndpoint):
        def __call__(self, url, body, key):
            if body is not None and url.endswith("/embeddings") and len(self.embed_calls) >= 2:  # after the 2 smoke requests
                n[0] += 1
                if n[0] <= 2:
                    return 429, {"_retry_after": "7" if n[0] == 1 else "99999"}
            return super().__call__(url, body, key)
    rc, out, _ = _embed(idx, Busy())
    assert rc == 0 and waits[:2] == [7.0, 600.0]


def test_text_form_and_variant_dirs_never_collide():
    assert stage_embed.vector_dir_name(MODEL, "ctx", None) != stage_embed.vector_dir_name(MODEL, "hdr", "ctx")
    assert stage_embed.vector_dir_name(MODEL, "ctx", "small") == f"{VDIR}~ctx+small"


def test_query_template_or_price_edit_keeps_the_instance_current(idx, monkeypatch):
    rc, _, _ = _embed(idx, FakeEndpoint())
    assert rc == 0
    from dataclasses import replace
    sp = models.MODELS[MODEL]
    monkeypatch.setitem(models.MODELS, MODEL, replace(
        sp, query_template="nemo", price_per_token=1e-6, serve_profile="other",
        query_templates={**sp.query_templates, "paper": "changed {q}"}))
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "embed" not in [f["stage"] for f in out["failing"]]
    monkeypatch.setitem(models.MODELS, MODEL, replace(sp, max_tokens=4096))  # changes stored bytes
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "out of date" in {f["stage"]: f for f in out["failing"]}["embed"]["reason"]


def test_meta_records_query_time_information(idx):
    rc, out, _ = _embed(idx, FakeEndpoint())
    meta = VecStore(idx / "vectors" / VDIR).meta()
    assert meta["query_templates"]["paper"].endswith("\nQuery:{q}") and meta["query_template"] == "paper"
    assert meta["api_model"] == "Qwen/Qwen3-Embedding-0.6B" and meta["native_dim"] == 1024
    assert meta["doc_template"] == "{d}" and "truncate_prompt_tokens" in meta["truncation"]
    assert meta["weights_revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    for s in meta["shards"]:
        assert s["vllm_version"] == s["lock_version"] and s["smoke_min_cosine"] >= 0.99
    assert out["params"]["threads_per_endpoint"] == 1 and "cut_inputs_estimated" in out["numbers"]


def test_provenance_change_warns_and_resmokes_without_reembedding(idx, tmp_path):
    rc, out, _ = _embed(idx, FakeEndpoint())
    man = json.loads((idx / "state" / f"embed.{VDIR}.json").read_text())
    ref = [f for f in man["provenance"] if f.endswith(f"{VDIR}.json")][0]
    before = VecStore(idx / "vectors" / VDIR).vec_path("shard-0000").read_bytes()
    p = Path(ref)
    d = json.loads(p.read_text())
    d["made_with"]["note"] = "remade"
    p.write_text(json.dumps(d))
    rc, out, err = run("status", "--index", idx)
    row = {s["stage"]: s for s in out["stages"]}[f"embed.{VDIR}"]
    assert any("provenance changed" in w for w in row["warnings"])
    fake = FakeEndpoint()
    rc, out, _ = _embed(idx, fake)
    assert rc == 0 and out["numbers"]["resmoked"] and out["numbers"]["shards_done_now"] == 0
    assert len(fake.texts()) == SMOKE  # the smoke only
    assert VecStore(idx / "vectors" / VDIR).vec_path("shard-0000").read_bytes() == before
    rc, out, _ = run("status", "--index", idx)
    assert {s["stage"]: s for s in out["stages"]}[f"embed.{VDIR}"]["warnings"] == []


def test_dense_kinds_must_be_known_and_non_empty(idx):
    cfg = json.loads((idx / "index.json").read_text())
    for bad in ([], ["passage", "nonsense"]):
        cfg["dense_kinds"] = bad
        (idx / "index.json").write_text(json.dumps(cfg))
        rc, out, _ = _embed(idx, FakeEndpoint())
        assert rc == 2 and "dense_kinds" in out["error"]["message"]


def test_only_required_instances_decide_the_gate(idx):
    assert _embed(idx, FakeEndpoint())[0] == 0
    with fake_embed_env(FakeEndpoint(rotate=True), idx.parent / "refvec"):  # an extra form that fails
        rc, _, _ = run("run", "embed", "--index", idx, "--model", MODEL, "--endpoint", FAKE_EMBED_URL,
                       "--text-form", "ctx")
    assert rc == 5
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "embed" in [f["stage"] for f in out["failing"]]  # no embedders set: every instance decides
    cfg = json.loads((idx / "index.json").read_text())
    cfg["embedders"] = [MODEL]
    (idx / "index.json").write_text(json.dumps(cfg))
    rc, out, _ = run("gate", "pilot", "--index", idx)
    assert "embed" not in [f["stage"] for f in out["failing"]]
    w = {x["stage"]: x for x in out["warnings"]}["embed"]["warnings"]
    assert any(f"embed.{VDIR}~ctx (not required" in x for x in w)


def test_hosted_rerun_uses_the_cache_and_needs_a_positive_price(sample_idx, monkeypatch, tmp_path):
    monkeypatch.setenv("PAPERPARSE_SPEND_LEDGER", str(tmp_path / "l.jsonl"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    rc, out, _ = _hosted(sample_idx, FakeEndpoint(1536, prices={"openai/text-embedding-3-small": "0"}),
                         "--max-usd", "1")
    assert rc == 2 and out["error"]["code"] == "price"
    rc, out, _ = _hosted(sample_idx, FakeEndpoint(1536), "--max-usd", "1")
    assert rc == 0
    fake = FakeEndpoint(1536)
    rc, out, _ = _hosted(sample_idx, fake, "--max-usd", "1", "--redo")
    assert rc == 0 and fake.embed_calls == [] and out["numbers"]["endpoints"][0]["cached"] > 0


def test_variants_and_instances_share_status_and_verify(idx):
    """172's lex variants (with_variant) and embed instances (manifest options) both resolve."""
    from paperparse_ext.index import stages
    from paperparse_ext.index.layout import Layout, read_config
    assert _embed(idx, FakeEndpoint())[0] == 0
    L = Layout(idx)
    st = stages.load_stage(L, read_config(idx), f"embed.{VDIR}")
    assert st.name == f"embed.{VDIR}" and st.variant_of == "embed"
    assert stages.instance_names(L, "embed") == stages.variant_names(L, "embed") == [f"embed.{VDIR}"]
    with pytest.raises(stages.StageError, match="not in index.json chunk_variants"):  # PKG-176: chunk has variants
        stages.load_stage(L, read_config(idx), "chunk.small")
    rc, out, _ = run("run", "chunk", "--index", idx, "--variant", "small")  # --variant routed to with_variant
    assert rc == 2 and "not in index.json chunk_variants" in out["error"]["message"]
    cfg = json.loads((idx / "index.json").read_text())
    cfg["chunk_variants"] = {"small": {"max_tokens": 200}}
    (idx / "index.json").write_text(json.dumps(cfg))
    assert run("run", "chunk", "--index", idx, "--variant", "small")[0] == 0
    rc, out, err = _embed(idx, FakeEndpoint(), "--variant", "small")  # embed reads chunks.small/
    assert rc == 0, err
    assert out["stage"] == f"embed.{VDIR}+small" and (idx / "vectors" / f"{VDIR}+small").is_dir()


def test_crash_between_write_shard_and_record_shard_rewrites_the_shard(idx, monkeypatch):
    """A shard written to the vector store but not recorded in the manifest is written again."""
    from paperparse_ext.index.stages import Context
    real = Context.record_shard

    def crash(self, name, sha, n):
        if name == "shard-0001":
            raise RuntimeError("killed here")
        return real(self, name, sha, n)
    monkeypatch.setattr(Context, "record_shard", crash)
    rc, out, _ = _embed(idx, FakeEndpoint())
    assert rc == 1 and out["error"]["code"] == "stage_failed"
    vs = VecStore(idx / "vectors" / VDIR)
    assert [s["name"] for s in vs.shards()] == ["shard-0000", "shard-0001"]  # listed, not recorded
    assert sorted(json.loads((idx / "state" / f"embed.{VDIR}.json").read_text())["shards"]) == ["shard-0000"]
    monkeypatch.setattr(Context, "record_shard", real)
    fake = FakeEndpoint()
    rc, out, _ = _embed(idx, fake)
    assert rc == 0 and out["numbers"]["shards_done_now"] == 2
    one = {c["text_embed"] for c in _records(idx, "shard-0001")}
    assert one <= set(fake.texts()) and len(fake.texts()) == SMOKE + sum(
        len({c["text_sha256"] for c in _records(idx, s)}) for s in ("shard-0001", "shard-0002"))
    rc, out, _ = run("verify", "--index", idx, "--stage", f"embed.{VDIR}")
    assert rc == 0 and out["shards_ok"] == 3


# --- MRL width cut: the reference is the base model's file cut and re-normalised -----------------

CUT = "qwen3-embedding-0.6b@512"
CUT_VDIR = stage_embed.vector_dir_name(CUT)


def test_width_cut_smokes_against_the_derived_base_reference(idx, tmp_path):
    refs = tmp_path / "refs-cut"
    with fake_embed_env(FakeEndpoint(), refs):  # makes only the base model's file
        assert not refvec.refvec_path(CUT).exists() and refvec.refvec_path(MODEL).exists()
        rc, out, err = run("run", "embed", "--index", idx, "--model", CUT, "--endpoint", FAKE_EMBED_URL)
    assert rc == 0, (out, err)
    marker = {"file": f"{VDIR}.json", "derived_dims": 512}
    assert out["numbers"]["refvec"] == marker and out["numbers"]["smoke_min_cosine"] >= 0.99
    meta = VecStore(idx / "vectors" / CUT_VDIR).meta()
    assert meta["refvec"] == marker and meta["dim"] == 512
    man = json.loads((idx / "state" / f"embed.{CUT_VDIR}.json").read_text())
    assert man["refvec"] == marker
    assert any(f.endswith(f"{VDIR}.json") for f in man["provenance"])  # the base file is the provenance


def test_width_cut_with_a_wrong_model_still_fails_the_smoke(idx, tmp_path):
    with fake_embed_env(FakeEndpoint(rotate=True), tmp_path / "refs-cut"):
        rc, out, _ = run("run", "embed", "--index", idx, "--model", CUT, "--endpoint", FAKE_EMBED_URL)
    assert rc == 5 and out["error"]["code"] == "smoke" and out["error"]["smoke_min_cosine"] < 0.99
    assert f"{VDIR}.json cut to 512" in out["error"]["message"]


def test_width_cut_without_the_base_file_is_no_refvec(idx, tmp_path):
    with fake_embed_env(FakeEndpoint(), tmp_path / "refs-cut"):
        refvec.refvec_path(MODEL).unlink()
        rc, out, _ = run("run", "embed", "--index", idx, "--model", CUT, "--endpoint", FAKE_EMBED_URL)
    assert rc == 2 and out["error"]["code"] == "no_refvec" and f"--model {MODEL} " in out["error"]["message"]


def test_derived_reference_only_for_mrl_width_cuts(tmp_path, monkeypatch):
    monkeypatch.setenv(refvec.REFVEC_ENV, str(tmp_path))
    assert refvec.mrl_cut_ok(CUT) == (MODEL, 512)
    for bad in ("qwen3-embedding-0.6b@int8", "qwen3-embedding-0.6b@1024", MODEL,
                "openai/text-embedding-3-small@1024", "qwen/qwen3-embedding-4b@1024", "google/gemini-embedding-001@768"):
        assert refvec.mrl_cut_ok(bad) is None, bad
        with pytest.raises(refvec.RefvecMissing):
            refvec.load_refvec(bad)
    # the model's own file wins over the derivation
    with fake_embed_env(FakeEndpoint(), tmp_path):
        refvec.make_refvec(CUT, "http://fake-embed/v1", transport=FakeEndpoint())
        own = refvec.load_refvec(CUT)
        assert "derived_dims" not in own and own["dim"] == 512
        refvec.refvec_path(CUT).unlink()
        der = refvec.load_refvec(CUT)
    assert der["derived_dims"] == 512 and der["model_id"] == CUT and der["dim"] == 512
    m = np.asarray(der["vectors"])
    assert m.shape[1] == 512 and np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-5)
    assert np.allclose(m, np.asarray(own["vectors"]), atol=1e-5)  # the same cut as the endpoint's
