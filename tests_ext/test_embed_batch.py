"""PKG-191: ``embed-batch prepare / ingest`` — provider-ready request files for the server's harness skill and the
ingest of its result files (offline, fake result files): the happy path for OpenAI and Gemini (exactly the
chunk-dense records of the subset, query vectors, the embed stage from the cache, provenance batch-external), a partial
result with error lines (retry file, then complete), wrong ids, a wrong width, re-ingest idempotence, the ledger
(pending at prepare, settled once at ingest), caps, the advisory parity sample and no key anywhere."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from embed_helpers import FakeEndpoint, fake_embed_env, vec
from index_helpers import run
from paperparse_ext.corpus import batch_embed as F
from paperparse_ext.corpus import models
from paperparse_ext.corpus.db import EmbedCache
from paperparse_ext.corpus.embed import default_cache_path
from paperparse_ext.corpus.search import DEFAULT_KINDS
from paperparse_ext.corpus.spend import bulk_spent, pending_reservations
from paperparse_ext.corpus.vecstore import VecStore
from paperparse_ext.corpus.vectors import slug
from paperparse_ext.findbench.hosted_subset import SCHEMA, ids_sha256, write_subset
from test_index_embed import _index

SMALL = "openai/text-embedding-3-small@1024"
GEM = "google/gemini-embedding-001@1536"


@pytest.fixture
def sidx(tmp_path):
    idx = _index(tmp_path, 30, "--sample", "30", name="sidx")
    cfg = json.loads((idx / "index.json").read_text())
    cfg["dense_kinds"] = ["paper", "passage", "table", "equation", "figure", "section", "table_row", "cite_context"]
    (idx / "index.json").write_text(json.dumps(cfg))
    sdir = idx / "bench" / "sets"
    sdir.mkdir(parents=True)
    qs = [{"qid": f"g{i}", "set": "qs-g", "type": "T2", "target": "passage", "origin": "llm", "query": f"widget {i}",
           "gold": {"paper_ids": [], "chunk_ids": [], "sections": []}} for i in range(3)]
    (sdir / "qs-g.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    (sdir / "manifest.json").write_text(json.dumps({"sets": {"qs-g": {"n": 3, "counts": True}}}))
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
    return write_subset(idx, {"schema": SCHEMA, "paper_ids": pids, "sha256": ids_sha256(pids)})


def _bdir(idx, model):
    return idx / "batch" / slug(model)


def _prepare(idx, model, usd="2", n=12):
    sub = idx / "bench" / "hosted-subset.json"
    if not sub.is_file():
        _subset(idx, n)
    return run("embed-batch", "prepare", "--index", idx, "--model", model, "--papers", sub, "--max-usd", usd)


def _ingest(idx, model, router=None, *extra):
    with fake_embed_env(router or FakeEndpoint(1024), idx.parent / "refvec"):
        return run("embed-batch", "ingest", "--index", idx, "--model", model, *extra)


def harness(bdir: Path, *, pattern="requests-*.jsonl", src=None, bad=(), width=None, extra_id=False, usage=7,
            name_suffix="", keyless=False, scale=3.0):
    """The fake harness skill: reads the request files, writes the provider's result files into results/."""
    src = src or bdir
    res = bdir / "results"
    res.mkdir(exist_ok=True)
    for f in sorted(src.glob(pattern)) + (sorted(src.glob("queries-*.jsonl")) if pattern == "requests-*.jsonl" else []):
        out, err = [], []
        for ln in [json.loads(x) for x in f.read_text().splitlines()]:
            i, text = F.line_id(ln), F.line_text(ln)
            if "custom_id" in ln:  # OpenAI
                d = ln["body"].get("dimensions")
                if i in bad:
                    err.append({"id": "r", "custom_id": i, "response": {"status_code": 400, "body": {
                        "error": {"message": "input rejected"}}}, "error": None})
                    continue
                v = (scale * vec(text, width or d)).tolist()
                out.append({"id": "r", "custom_id": i, "response": {"status_code": 200, "body": {
                    "data": [{"index": 0, "embedding": v}], "usage": {"prompt_tokens": usage}}}, "error": None})
            else:  # Gemini
                d = ln["request"].get(F.GEMINI_DIM_FIELD)
                rec = {} if keyless else {"key": i}
                if i in bad:
                    out.append({**rec, "error": {"code": 400, "message": "input rejected"}})
                    continue
                out.append({**rec, "response": {"embedding": {"values": (scale * vec(text, width or d)).tolist()}}})
        if extra_id:
            out.append({"custom_id": "0" * 64, "response": {"status_code": 200, "body": {
                "data": [{"embedding": [1.0] * 1024}]}}})
        out.reverse()  # output order is not the input order
        (res / f"{f.stem}{name_suffix}.output.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
        if err:
            (res / f"{f.stem}{name_suffix}.errors.jsonl").write_text("".join(json.dumps(x) + "\n" for x in err))


def _want(idx, sub):
    pids = set(json.loads(sub.read_text())["paper_ids"])
    want: dict = {}
    for shard, c in _records(idx):
        if c["kind"] in DEFAULT_KINDS and c["paper_id"] in pids and (c.get("text_embed") or "").strip():
            want.setdefault(shard, []).append(c["chunk_id"])
    return want


def test_openai_happy_path(sidx, ledger):
    rc, man, err = _prepare(sidx, SMALL)
    assert rc == 0, (man, err)
    b = _bdir(sidx, SMALL)
    assert {"manifest.json", "README.md", "results"} <= {p.name for p in b.iterdir()}
    assert man["provider"] == "openai" and man["dims"] == 1024 and man["counts"]["queries_requested"] == 3
    assert man["kinds"] == [k for k in json.loads((sidx / "index.json").read_text())["dense_kinds"] if k in DEFAULT_KINDS]
    line = json.loads((b / "requests-0001.jsonl").read_text().splitlines()[0])
    assert line["url"] == "/v1/embeddings" and line["body"]["model"] == "text-embedding-3-small"
    assert line["body"]["dimensions"] == 1024 and len(line["custom_id"]) == 64
    assert all(e["sha256"] for e in man["files"]) and man["estimate_usd"] <= 2
    pend = pending_reservations(ledger)
    assert list(pend) == [man["reservation_id"]] and bulk_spent(ledger) == pytest.approx(man["worst_usd"])
    harness(b)
    rc, out, err = _ingest(sidx, SMALL)
    assert rc == 0, (out, err)
    assert out["missing"] == 0 and out["stage"]["gate"] == "pass" and out["wrong_ids"] == 0
    vs = VecStore(sidx / "vectors" / slug(SMALL))
    want = _want(sidx, sidx / "bench" / "hosted-subset.json")
    for shard, ids in want.items():
        got, vecs = vs.open_shard(shard)
        assert [i.decode() for i in got.tolist()] == ids
        assert np.allclose(np.linalg.norm(np.asarray(vecs, dtype=np.float32), axis=1), 1, atol=1e-3)
    assert vs.meta()["mode"] == "batch-external"
    lines = man["counts"]["lines"]
    assert not pending_reservations(ledger) and bulk_spent(ledger) == pytest.approx(lines * 7 * man["price_per_token"])
    from paperparse_ext.findbench.ladder import QVECS_DIR
    from paperparse_ext.findbench.run import QvecCache
    assert len(QvecCache(sidx / QVECS_DIR).load(SMALL)[0]) == 3
    assert out["parity"]["status"] == "not run: off (--parity)"
    assert (sidx / "reports" / f"embed-batch.{slug(SMALL)}.json").is_file()


def test_partial_results_with_error_lines_then_retry(sidx, ledger):
    rc, man, _ = _prepare(sidx, SMALL)
    b = _bdir(sidx, SMALL)
    ids = [json.loads(x)["custom_id"] for x in (b / "requests-0001.jsonl").read_text().splitlines()]
    bad = set(ids[:4])
    harness(b, bad=bad)
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and out["error"]["code"] == "partial" and out["error"]["missing"] == 4
    retry = [json.loads(x) for x in (b / "retry" / "round-02" / "requests-retry-0001.jsonl").read_text().splitlines()]
    assert {F.line_id(x) for x in retry} == bad
    assert man["reservation_id"] in pending_reservations(ledger)  # not settled while incomplete
    harness(b, pattern="requests-retry-*.jsonl", src=b / "retry" / "round-02", name_suffix="-r2")
    rc, out, err = _ingest(sidx, SMALL)
    assert rc == 0, (out, err)
    assert out["missing"] == 0 and not pending_reservations(ledger) and out["cut_inputs"] == 4


def test_wrong_ids_store_nothing(sidx, ledger):
    _prepare(sidx, SMALL)
    b = _bdir(sidx, SMALL)
    harness(b, extra_id=True)
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and out["error"]["code"] == "wrong_ids" and out["error"]["wrong_ids"] == 2  # one per result file
    c = EmbedCache(default_cache_path())
    try:
        assert c.has_many(models.spec(SMALL).cache_id, [x for x in (out["error"].get("wrong_sample") or [])]) == set()
        mine = [json.loads(x)["custom_id"] for x in (b / "requests-0001.jsonl").read_text().splitlines()]
        assert c.has_many(models.spec(SMALL).cache_id, mine) == set()
    finally:
        c.close()
    assert not (sidx / "vectors" / slug(SMALL)).exists()


def test_a_wrong_width_is_refused(sidx, ledger):
    _prepare(sidx, SMALL)
    harness(_bdir(sidx, SMALL), width=10)
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and out["error"]["code"] == "partial"
    assert "width 10 instead of 1024" in out["error"]["errors_sample"][0]


def test_reingest_is_idempotent_and_settles_once(sidx, ledger):
    _prepare(sidx, SMALL)
    harness(_bdir(sidx, SMALL))
    assert _ingest(sidx, SMALL)[0] == 0
    total = bulk_spent(ledger)
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 0 and out["stage"]["gate"] == "pass"
    settles = [json.loads(x) for x in ledger.read_text().splitlines() if '"settles"' in x]
    assert len(settles) == 1 and bulk_spent(ledger) == pytest.approx(total)
    # prepare again with the same inputs: a no-op, no new reservation
    rc, man, _ = _prepare(sidx, SMALL)
    assert rc == 0 and man.get("note") == "already prepared"
    assert len([x for x in ledger.read_text().splitlines() if '"reservation_id"' in x]) == 1


def test_gemini_task_types_width_and_renormalisation(sidx, ledger):
    rc, man, err = _prepare(sidx, GEM, usd="11")
    assert rc == 0, err
    b = _bdir(sidx, GEM)
    r = json.loads((b / "requests-0001.jsonl").read_text().splitlines()[0])
    assert set(r) == {"key", "request"} and r["request"]["task_type"] == "RETRIEVAL_DOCUMENT"
    assert r["request"]["output_dimensionality"] == 1536
    q = json.loads((b / "queries-0001.jsonl").read_text().splitlines()[0])
    assert q["request"]["task_type"] == "RETRIEVAL_QUERY"
    assert "RETRIEVAL_DOCUMENT" in (b / "README.md").read_text()
    harness(b, scale=5.0)
    rc, out, err = _ingest(sidx, GEM, None, "--parity")
    assert rc == 0, (out, err)
    assert out["parity"]["status"].startswith("not run: OpenRouter cannot send")
    vs = VecStore(sidx / "vectors" / slug(GEM))
    _, vecs = vs.open_shard("shard-0000")
    assert vecs.shape[1] == 1536 and np.allclose(np.linalg.norm(np.asarray(vecs, dtype=np.float32), axis=1), 1,
                                                  atol=1e-3)
    # a native 3 072 answer is cut and renormalised; keyless lines cannot be mapped
    v = F.validate_vector([3.0] * 3072, models.spec(GEM))
    assert v.shape == (1536,) and abs(np.linalg.norm(v) - 1) < 1e-6
    assert F.parse_line({"response": {"embedding": {"values": [1.0]}}})[0] is None
    # Gemini has no interactive path
    rc, o, _ = run("run", "embed", "--index", sidx, "--model", GEM, "--max-usd", "1")
    assert rc == 2 and "embed-batch" in o["error"]["message"]


def test_prepare_guards(sidx, ledger):
    rc, out, _ = _prepare(sidx, SMALL, usd="5")  # above the approved $4
    assert rc == 2 and "approved cap" in out["error"]["message"]
    rc, out, _ = _prepare(sidx, SMALL, usd="0.0000001")
    assert rc == 2 and out["error"]["code"] == "estimate" and not ledger.exists()
    rc, out, _ = _prepare(sidx, "qwen3-embedding-0.6b")
    assert rc == 2
    assert _prepare(sidx, SMALL)[0] == 0
    _subset(sidx, n=6)  # other inputs while the directory holds a batch
    rc, out, _ = _prepare(sidx, SMALL)
    assert rc == 2 and out["error"]["code"] == "prepared"
    rc, out, _ = run("embed-batch", "ingest", "--index", sidx, "--model", GEM)
    assert rc == 3


def test_parity_sample_through_openrouter_is_advisory(sidx, ledger, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-SECRET-router-1111")
    _prepare(sidx, SMALL)
    harness(_bdir(sidx, SMALL))
    router = FakeEndpoint(1024)
    rc, out, err = _ingest(sidx, SMALL, router, "--parity")
    assert rc == 0, err
    p = out["parity"]
    assert p["advisory"] and p["status"] == "ran" and p["ok"] and p["n"] > 0 and p["cost_usd"] < 0.01
    assert router.embed_calls
    keys = ["sk-or-test-SECRET-router-1111"]
    files = [x for x in sidx.rglob("*") if x.is_file() and x.suffix in (".json", ".jsonl", ".md", ".log")] + [ledger]
    for f in files:
        t = f.read_text(encoding="utf-8", errors="replace")
        assert not any(k in t for k in keys), f
    assert not any(k in json.dumps(out) + err for k in keys)


# --- PKG-191 review --------------------------------------------------------------------------------------------

def _round(b, n):
    return b / "retry" / f"round-{n:02d}"


def test_a_permanently_refused_input_is_retried_with_half_the_cut_then_rejected(sidx, ledger):
    _prepare(sidx, SMALL)
    b = _bdir(sidx, SMALL)
    first = json.loads((b / "requests-0001.jsonl").read_text().splitlines()[0])
    bad = {first["custom_id"]}
    orig = F.line_text(first)
    harness(b, bad=bad)
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and out["error"]["code"] == "partial"
    r2 = [json.loads(x) for x in (_round(b, 2) / "requests-retry-0001.jsonl").read_text().splitlines()]
    assert [F.line_id(x) for x in r2] == [first["custom_id"]] and F.line_text(r2[0]) == orig[:len(orig) // 2]
    harness(b, pattern="*.jsonl", src=_round(b, 2), bad=bad, name_suffix="-r2")
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and out["error"]["code"] == "partial"
    r3 = json.loads((_round(b, 3) / "requests-retry-0001.jsonl").read_text().splitlines()[0])
    assert F.line_text(r3) == orig[:len(orig) // 2][:len(orig) // 4]
    harness(b, pattern="*.jsonl", src=_round(b, 3), bad=bad, name_suffix="-r3")
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and out["error"]["code"] == "input_rejected"  # three submissions: stop, never partial again
    item = out["error"]["rejected"][0]
    assert item["text_sha256"] == first["custom_id"] and item["attempts"] == 3 and item["chunk_ids"]
    assert item["last_error"] == "input rejected"
    rc, out, _ = _ingest(sidx, SMALL)  # idempotent: still rejected, no new round
    assert out["error"]["code"] == "input_rejected" and not _round(b, 4).exists()


def test_a_refused_input_that_fits_after_the_cut_is_counted_as_cut(sidx, ledger):
    _prepare(sidx, SMALL)
    b = _bdir(sidx, SMALL)
    first = json.loads((b / "requests-0001.jsonl").read_text().splitlines()[0])
    harness(b, bad={first["custom_id"]})
    assert _ingest(sidx, SMALL)[0] == 1
    harness(b, pattern="*.jsonl", src=_round(b, 2), name_suffix="-r2")
    rc, out, err = _ingest(sidx, SMALL)
    assert rc == 0, (out, err)
    assert out["cut_inputs"] == 1 and out["cut_ids"] == [first["custom_id"]]


def test_settle_happens_once_even_without_ingest_json(sidx, ledger):
    _prepare(sidx, SMALL)
    b = _bdir(sidx, SMALL)
    harness(b)
    assert _ingest(sidx, SMALL)[0] == 0
    (b / "ingest.json").unlink()
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 0
    assert len([x for x in ledger.read_text().splitlines() if '"settles"' in x]) == 1
    from paperparse_ext.corpus.spend import Budget
    assert Budget(ledger, scope="bulk", command_cap=1.0).settle(out["settled"], 5.0) is False  # no-op


@pytest.mark.parametrize("usage,source,warn", [
    ({"cost_usd": -1}, "result usage tokens", "not a finite amount"),
    ({"cost_usd": "nan"}, "result usage tokens", "not a finite amount"),
    ({"cost_usd": 99.0}, "usage.json", "exceeds the prepared --max-usd"),
    ({"cost_usd": 0.001}, "usage.json", None),
])
def test_usage_json_is_checked(sidx, ledger, usage, source, warn):
    _prepare(sidx, SMALL)
    b = _bdir(sidx, SMALL)
    harness(b)
    (b / "results" / "usage.json").write_text(json.dumps(usage))
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 0 and out["cost_source"].startswith(source)
    if warn:
        assert any(warn in w for w in out["warnings"])
    else:
        assert out["warnings"] == [] and out["cost_usd"] == 0.001


def test_a_crash_after_booking_reuses_the_pending_reservation(sidx, ledger, monkeypatch):
    from paperparse_ext.index import embed_batch as EB
    real = EB._readme

    def crash(m):
        raise RuntimeError("killed after booking")
    monkeypatch.setattr(EB, "_readme", crash)
    rc, out, _ = _prepare(sidx, SMALL)
    assert rc != 0
    monkeypatch.setattr(EB, "_readme", real)
    (_bdir(sidx, SMALL) / "manifest.json").unlink(missing_ok=True)
    rc, man, _ = _prepare(sidx, SMALL)
    assert rc == 0
    books = [json.loads(x) for x in ledger.read_text().splitlines() if '"reservation_id"' in x]
    assert len(books) == 1 and books[0]["reservation_id"] == man["reservation_id"]
    assert books[0]["inputs_digest"] == man["inputs_digest"]


def test_refused_vectors_are_billed_and_another_model_is_refused(sidx, ledger):
    rc, man, _ = _prepare(sidx, SMALL)
    b = _bdir(sidx, SMALL)
    harness(b, width=10)
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and out["error"]["lines_billed"] == man["counts"]["lines"]
    for f in (b / "results").glob("*.jsonl"):
        f.unlink()
    harness(b)
    for f in (b / "results").glob("*.jsonl"):
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        for r in rows:
            r["response"]["body"]["model"] = "text-embedding-3-large"
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rc, out, _ = _ingest(sidx, SMALL)
    assert rc == 1 and "answered by model 'text-embedding-3-large'" in out["error"]["errors_sample"][0]


def test_a_limited_test_batch_stores_and_settles_without_the_stage(sidx, ledger):
    _subset(sidx)
    rc, man, err = run("embed-batch", "prepare", "--index", sidx, "--model", GEM, "--papers",
                       sidx / "bench" / "hosted-subset.json", "--out", sidx / "batch" / "gemini-test", "--limit", "20",
                       "--max-usd", "0.01")
    assert rc == 0, err
    assert man["counts"]["lines"] == 20 and man["limit"] == 20 and man["counts"]["queries_requested"] == 0
    harness(sidx / "batch" / "gemini-test")
    rc, out, err = _ingest(sidx, GEM) if False else run("embed-batch", "ingest", "--index", sidx, "--model", GEM,
                                                         "--results", sidx / "batch" / "gemini-test")
    assert rc == 0, (out, err)
    assert out["stage"]["note"].startswith("test batch") and not (sidx / "vectors" / slug(GEM)).exists()
    assert not pending_reservations(ledger)


def test_query_task_type_is_in_the_qvec_tag_not_the_embed_hash(sidx):
    from paperparse_ext.findbench.run import _model_tag
    from paperparse_ext.index import stage_embed
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import Context, load_config
    L = Layout(sidx)
    st = stage_embed.STAGE.instance({"model": GEM}, {})
    model = st.inputs(Context(L, load_config(L), st, {}))["instance"]["model"]
    assert model["doc_task_type"] == "RETRIEVAL_DOCUMENT" and "query_task_type" not in model
    assert _model_tag(GEM).endswith("|query_task=RETRIEVAL_QUERY") and "query_task" not in _model_tag(SMALL)


def test_tests_never_reach_the_home_cache(monkeypatch):
    from paperparse_ext.corpus.spend import default_ledger
    monkeypatch.delenv("PAPERPARSE_EMBED_CACHE")
    monkeypatch.delenv("PAPERPARSE_SPEND_LEDGER")
    with pytest.raises(RuntimeError, match="under pytest"):
        default_cache_path()
    with pytest.raises(RuntimeError, match="under pytest"):
        default_ledger()


def test_parity_off_by_default_makes_no_openrouter_call(sidx, ledger, monkeypatch):
    """The server has no OpenRouter key: a plain ingest never calls OpenRouter, even when a key is present."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-SECRET-router-2222")
    _prepare(sidx, SMALL)
    harness(_bdir(sidx, SMALL))
    router = FakeEndpoint(1024)
    rc, out, err = _ingest(sidx, SMALL, router)
    assert rc == 0, err
    assert out["parity"] == {"advisory": True, "status": "not run: off (--parity)"}
    assert not router.embed_calls
    rc, out, err = _ingest(sidx, SMALL, router, "--parity")   # opting in afterwards runs it once
    assert rc == 0, err
    assert out["parity"]["status"] == "ran" and router.embed_calls
