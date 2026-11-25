"""findbench runner, reranker-input wrapper, pooled judging and report (PKG-152). Offline: a fake
OpenRouter transport serves embeddings and rerank, a fake Qwen transport serves the judge, and
every Budget writes to a temporary ledger."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from corpus_helpers import make_doc
from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.embed import EmbedConfig, Embedder, OpenRouterClient, embed_store
from paperparse_ext.corpus.spend import Budget
from paperparse_ext.findbench import run as run_mod
from paperparse_ext.findbench.eval_cli import main as cli_main
from paperparse_ext.findbench.judge import JUDGE_PROMPT, build_pool, judge_pool, load_judgments, load_runs
from paperparse_ext.findbench.report import build_report, derive_rerank, render_md, write_report
from paperparse_ext.findbench.rerank_input import DOCUMENT_SUFFIX, QUERY_PREFIX, InputFormReranker

ROOT = Path(__file__).resolve().parents[1]
DIM = 16
NEMO_M = "nvidia/nemotron-3.5-rerank-8b:free"


def bow(text: str, dim: int = DIM) -> list[float]:
    v = np.zeros(dim)
    for w in re.findall(r"[a-z]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    v[0] += 1e-3
    return list(v)


class FakeOR:
    """Embeddings (bag of words) and rerank; rerank answers 429 from call ``fail_from`` on."""

    def __init__(self, fail_from: int | None = None):
        self.calls: list[tuple[str, dict]] = []
        self.fail_from = fail_from
        self.n_rerank = 0

    def __call__(self, url, body, key):
        assert key == "test-key"
        self.calls.append((url, body))
        if url.endswith("/embeddings"):
            data = [{"index": i, "embedding": bow(t, body.get("dimensions", DIM))} for i, t in enumerate(body["input"])]
            n = sum(len(t.split()) for t in body["input"])
            return 200, {"data": data, "usage": {"prompt_tokens": n, "cost": n * 1e-8}}
        if url.endswith("/rerank"):
            self.n_rerank += 1
            if self.fail_from is not None and self.n_rerank >= self.fail_from:
                return 429, {"error": {"message": "rate limited"}}
            q = set(re.findall(r"[a-z]+", body["query"].lower()))
            res = [{"index": i, "relevance_score": len(q & set(re.findall(r"[a-z]+", d.lower()))) - i * 1e-3}
                   for i, d in enumerate(body["documents"])]
            return 200, {"results": res, "usage": {"cost": 0.0}}
        return 404, {}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "c.sqlite"
    s = open_db(path)
    s.replace_paper(chunk_paper(make_doc()))
    emb = Embedder(EmbedConfig("openai/text-embedding-3-small", DIM), OpenRouterClient("test-key", transport=FakeOR()),
                   Budget(tmp_path / "embed-ledger.jsonl"), None)
    embed_store(s, emb)
    s.close()
    return path


def _chunks(db) -> dict[str, dict]:
    s = open_db(db)
    rows = {r["chunk_id"]: dict(r) for r in s.conn.execute("SELECT chunk_id, kind, section_id, paper_id, body FROM chunk")}
    s.close()
    return rows


def _find(ch, kind, word):
    return next(c for c in ch.values() if c["kind"] == kind and word in c["body"])


def make_queries(db, path: Path, extra: list[dict] | None = None) -> list[dict]:
    ch = _chunks(db)
    intro = _find(ch, "passage", "INTROWORD")
    light = _find(ch, "passage", "LIGHTWORD")
    table = _find(ch, "table", "CAPTIONWORD")
    fig = _find(ch, "figure", "FIGCAPWORD")
    eq = _find(ch, "equation", "energy")
    pid = intro["paper_id"]

    def q(qid, typ, target, text, c, **kw):
        d = {"qid": qid, "type": typ, "target": target, "aspect": None, "query": text, "variants": {},
             "paired_qid": None, "seed_qid": None,
             "gold": {"paper_ids": [pid], "sections": [[pid, c["section_id"]]] if c["section_id"] else [],
                      "chunk_ids": [c["chunk_id"]], "object_id": None, "values": [], "cell": None},
             "source": {"chunk_id": c["chunk_id"]}, "overlap": 0.3, "status": "auto"}
        d.update(kw)
        return d
    qs = [q("t2-0001", "T2", "passage", "why do intro widgets matter", intro),
          q("t2-0002", "T2", "passage", "what is the light speed symbol", light),
          q("t3-0001", "T3", "result", "results for caption widgets", table,
            gold={"paper_ids": [pid], "sections": [[pid, table["section_id"]]], "chunk_ids": [table["chunk_id"]],
                  "values": ["39"]}),
          q("t4-0001", "T4", "figure", "overview figure of widgets", fig),
          q("t7-0001", "T7", "equation", "equation defining the energy", eq),
          q("t8-0001", "T8", "passage", "intro widgets", intro,
            variants={"raw_tail": "we were talking and then intro widgets came up",
                      "distilled_qwen": "intro widgets", "oracle": "why do intro widgets matter"}),
          q("t2-0003", "T2", "passage", "dropped query widgets", intro, status="dropped")]
    qs += extra or []
    path.write_text("".join(json.dumps(x) + "\n" for x in qs))
    return qs


VARIANTS = [
    {"name": "bm25", "mode": "bm25", "rerank": None, "pool": 50, "kinds": "all", "query_field": "query", "types": None},
    {"name": "hybrid", "mode": "hybrid", "rerank": None, "pool": 50, "kinds": "all", "query_field": "query",
     "types": None},
    {"name": "hybrid-by-target", "mode": "hybrid", "rerank": None, "pool": 50, "kinds": "by_target",
     "query_field": "query", "types": None},
    {"name": "hybrid-t8-oracle", "mode": "hybrid", "rerank": None, "pool": 50, "kinds": "all",
     "query_field": "variants.oracle", "types": ["T8"]},
    {"name": "hybrid-rerank", "mode": "hybrid", "rerank": {"model": NEMO_M, "input": "plain"}, "pool": 50,
     "kinds": "all", "query_field": "query", "types": None},
    {"name": "hybrid-rerank-alex", "mode": "hybrid", "rerank": {"model": NEMO_M, "input": "alex"}, "pool": 50,
     "kinds": "all", "query_field": "query", "types": None},
]


@pytest.fixture
def setup(tmp_path, db, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    qpath = tmp_path / "queries.jsonl"
    qs = make_queries(db, qpath)
    vpath = tmp_path / "variants.json"
    vpath.write_text(json.dumps({"schema": "findbench-variants/2", "variants": VARIANTS}))
    sleeps: list[float] = []
    monkeypatch.setattr(run_mod, "_sleep", sleeps.append)
    return {"db": db, "queries": qpath, "variants": vpath, "qs": qs, "sleeps": sleeps,
            "ledger": tmp_path / "run-ledger.jsonl", "out": tmp_path / "runs"}


def do_run(st, transport, **kw):
    return run_mod.run(db=st["db"], queries=st["queries"], variants=st["variants"], out=st["out"],
                       transport=transport, ledger=st["ledger"], **kw)


def _lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------ run

def test_run_writes_every_variant_in_the_same_seeded_order(setup):
    fake = FakeOR()
    assert do_run(setup, fake) == 0
    out = setup["out"]
    keep = [q["qid"] for q in run_mod.query_order(setup["qs"], 20261125)]
    assert "t2-0003" not in keep and len(keep) == 6
    assert keep != sorted(keep)  # shuffled, not file order
    for v in ("bm25", "hybrid", "hybrid-by-target", "hybrid-rerank", "hybrid-rerank-alex"):
        lines = _lines(out / f"{v}.jsonl")
        assert [x["qid"] for x in lines] == keep, v
        for x in lines:
            assert x["variant"] == v and x["latency_ms"] >= 0
            assert x["mode"] == ("hybrid+rerank" if "rerank" in v else v.split("-")[0])
            for i, hh in enumerate(x["hits"], 1):
                assert hh["rank"] == i and set(hh) == {"rank", "chunk_id", "paper_id", "section_id", "kind",
                                                       "object_id", "score", "text"}
    assert [x["qid"] for x in _lines(out / "hybrid-t8-oracle.jsonl")] == ["t8-0001"]
    meta = json.loads((out / "run-meta.json").read_text())
    assert meta["queries_sha256"] == hashlib.sha256(setup["queries"].read_bytes()).hexdigest()
    assert meta["counts"]["chunk"] > 0 and meta["deep"] == 25
    assert all(m["status"] == "ok" for m in meta["variants"].values())
    assert meta["variants"]["hybrid-rerank"]["rerank_model"] == NEMO_M
    assert meta["variants"]["hybrid-rerank-alex"]["input"] == "alex"
    # section ids enriched from the store
    ch = _chunks(setup["db"])
    for x in _lines(out / "bm25.jsonl"):
        for hh in x["hits"]:
            assert hh["section_id"] == ch[hh["chunk_id"]]["section_id"]
    # the alex reranker really sent alexandria's template
    alex = [b for u, b in fake.calls if u.endswith("/rerank") and b["query"].startswith(QUERY_PREFIX.split("{")[0])]
    assert alex and all(d.endswith(DOCUMENT_SUFFIX) for d in alex[0]["documents"])
    # ledger: the temporary one only
    assert setup["ledger"].is_file()
    # resumable: a second run adds nothing
    n_calls = len(fake.calls)
    assert do_run(setup, fake) == 0
    assert [x["qid"] for x in _lines(out / "bm25.jsonl")] == keep
    assert len(fake.calls) == n_calls


def test_missing_gold_chunk_exits_2(setup, tmp_path):
    bad = dict(setup["qs"][0], qid="t2-9999")
    bad["gold"] = dict(bad["gold"], chunk_ids=["f" * 24])
    make_queries(setup["db"], setup["queries"], extra=[bad])
    assert do_run(setup, FakeOR()) == 2
    assert not (setup["out"] / "bm25.jsonl").exists()


def test_no_key_leaves_bm25_ok_and_the_rest_unavailable(setup, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    fake = FakeOR()
    assert do_run(setup, fake) == 0
    meta = json.loads((setup["out"] / "run-meta.json").read_text())
    assert meta["variants"]["bm25"]["status"] == "ok" and meta["variants"]["bm25"]["n_done"] == 6
    for v in ("hybrid", "hybrid-by-target", "hybrid-t8-oracle", "hybrid-rerank", "hybrid-rerank-alex"):
        assert meta["variants"][v]["status"] == "unavailable" and meta["variants"][v]["reason"] == "no key"
        assert not (setup["out"] / f"{v}.jsonl").exists()
    assert fake.calls == []


def test_rate_limited_rerank_goes_partial(setup):
    fake = FakeOR(fail_from=4)
    assert do_run(setup, fake, only=["hybrid", "hybrid-rerank"]) == 0
    meta = json.loads((setup["out"] / "run-meta.json").read_text())
    rr = meta["variants"]["hybrid-rerank"]
    assert rr["status"] == "partial" and rr["n_done"] == 3 and "rerank unavailable" in rr["reason"]
    assert meta["variants"]["hybrid"]["status"] == "ok" and meta["variants"]["hybrid"]["n_done"] == 6
    assert len(_lines(setup["out"] / "hybrid-rerank.jsonl")) == 3
    assert setup["sleeps"] == [run_mod.RETRY_PAUSE_S] * run_mod.RETRIES
    assert fake.n_rerank == 3 + 1 + run_mod.RETRIES


def test_by_target_passes_the_mapped_kinds(setup, monkeypatch):
    import paperparse_ext.corpus.search as search_mod
    real = search_mod.search
    seen: list[tuple[str, object]] = []

    def spy(store, query, **kw):
        seen.append((query, kw.get("kinds")))
        return real(store, query, **kw)
    monkeypatch.setattr(search_mod, "search", spy)
    assert do_run(setup, FakeOR(), only=["hybrid-by-target", "bm25"]) == 0
    by_q = {q["query"]: q["target"] for q in setup["qs"]}
    assert len(seen) == 12  # variants run in file order: bm25 (kinds "all") first, then by_target
    assert all(k is None for _, k in seen[:6])
    got = {by_q[t]: k for t, k in seen[6:]}
    want = {"passage": None, "result": ["table", "passage"], "figure": ["figure"], "equation": ["equation"]}
    assert got == want
    assert run_mod.kinds_for({"kinds": "by_target"}, {"target": "section"}) == ["passage", "table", "equation", "figure"]
    assert run_mod.kinds_for({"kinds": "by_target"}, {"target": "paper"}) == ["paper", "passage", "table", "figure"]


def test_variants_file_has_the_eleven_rows():
    from paperparse_ext.findbench.run import load_variants
    rows = load_variants(ROOT / "findbench/v0/variants.json")
    want = {
        "bm25": ("bm25", None, None, "all", "query", None),
        "bm25-by-target": ("bm25", None, None, "by_target", "query", None),
        "dense": ("dense", None, None, "all", "query", None),
        "hybrid": ("hybrid", None, None, "all", "query", None),
        "hybrid-by-target": ("hybrid", None, None, "by_target", "query", None),
        "hybrid-t8-raw": ("hybrid", None, None, "all", "variants.raw_tail", ["T8"]),
        "hybrid-t8-oracle": ("hybrid", None, None, "all", "variants.oracle", ["T8"]),
        "hybrid-rerank": ("hybrid", NEMO_M, "plain", "all", "query", None),
        "hybrid-rerank-labelled": ("hybrid", NEMO_M, "labelled", "all", "query", None),
        "hybrid-rerank-alex": ("hybrid", NEMO_M, "alex", "all", "query", None),
        "hybrid-rerank-cohere": ("hybrid", "cohere/rerank-v3.5", "plain", "all", "query", None),
    }
    got = {r["name"]: (r["mode"], (r["rerank"] or {}).get("model"), (r["rerank"] or {}).get("input"), r["kinds"],
                       r["query_field"], r["types"]) for r in rows}
    assert got == want and len(rows) == 11 and all(r["pool"] == 50 for r in rows)


# ------------------------------------------------------------------ InputFormReranker

class SpyRR:
    model_id = "spy/model"

    def __init__(self):
        self.sent = None

    def rerank(self, query, docs):
        self.sent = (query, list(docs))
        return [float(len(docs) - i) for i in range(len(docs))]


def test_input_forms():
    docs = ["T › S1 › S2\nbody", "OnlyTitle\nbody2", "no newline body"]
    spy = SpyRR()
    p = InputFormReranker(spy, "plain")
    assert p.model_id == "spy/model"
    assert p.rerank("  the  query ", docs) == [3.0, 2.0, 1.0]
    assert spy.sent == ("  the  query ", docs)
    InputFormReranker(spy, "labelled").rerank("q", docs)
    assert spy.sent == ("q", ["Title: T\nSection: S1 › S2\nbody", "Title: OnlyTitle\nbody2", "no newline body"])
    long_docs = ["T › S1\n" + "x" * 5000, "T › S1 › S2\nbody"]
    InputFormReranker(spy, "alex").rerank("  the \n query ", long_docs)
    q, sent = spy.sent
    assert q == QUERY_PREFIX.format(query="the query") and q.startswith(QUERY_PREFIX.split("{")[0])
    assert all(d.endswith(DOCUMENT_SUFFIX) and len(d) <= 2000 for d in sent)
    assert len(sent[0]) == 2000 and sent[1] == "Title: T\nSection: S1 › S2\nbody" + DOCUMENT_SUFFIX
    with pytest.raises(ValueError):
        InputFormReranker(spy, "fancy")


def test_alexandria_constants_are_verbatim():
    src = Path("/home/dimi/dev/alexandria/src/alexandria/tools/paper_retrieval/rerank.py")
    if not src.is_file():
        pytest.skip("alexandria not present")
    ns: dict = {}
    text = src.read_text()
    for name in ("_QUERY_PREFIX", "_DOCUMENT_SUFFIX"):
        m = re.search(rf'^{name} = """(.*?)"""', text, re.S | re.M)
        ns[name] = m.group(1)
    assert ns["_QUERY_PREFIX"] == QUERY_PREFIX and ns["_DOCUMENT_SUFFIX"] == DOCUMENT_SUFFIX


# ------------------------------------------------------------------ pool + judge

class FakeQwen:
    def __init__(self, gold: set[str]):
        self.gold = gold
        self.bodies: list[dict] = []

    def __call__(self, body):
        self.bodies.append(body)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["response_format"]["type"] == "json_schema"
        text = body["messages"][0]["content"]
        grade = 0 if any(g in text for g in self.gold) else 1
        return {"choices": [{"message": {"content": json.dumps({"grade": grade})}}]}


def test_pool_and_judge_resumable_with_flags(setup, tmp_path):
    assert do_run(setup, FakeOR(), only=["bm25", "hybrid"]) == 0
    qs = setup["qs"]
    pool = build_pool(setup["out"], qs, depth=5)
    pairs = {(r["qid"], r["chunk_id"]) for r in pool}
    assert len(pairs) == len(pool)
    for q in qs:
        if q["status"] != "dropped":
            assert (q["qid"], q["gold"]["chunk_ids"][0]) in pairs
    assert all(r["qid"] != "t2-0003" for r in pool)
    t8 = [r for r in pool if r["qid"] == "t8-0001"]
    assert t8 and all(r["query"] == "why do intro widgets matter" for r in t8)
    # the fake judge grades the INTROWORD passage 0 -> its gold queries are flagged
    fake = FakeQwen({"INTROWORD"})
    jpath = tmp_path / "judge" / "judgments.jsonl"
    store = open_db(setup["db"])
    res = judge_pool(pool, store, jpath, transport=fake, max_pairs=3)
    assert res["judged"] == 3 and len(fake.bodies) == 3
    res = judge_pool(pool, store, jpath, transport=fake)
    assert res["judged"] == len(pool) - 3 and len(fake.bodies) == len(pool)
    res = judge_pool(pool, store, jpath, transport=fake)
    assert res["judged"] == 0 and len(fake.bodies) == len(pool)
    store.close()
    js = _lines(jpath)
    assert {(j["qid"], j["chunk_id"]) for j in js} == pairs and len(js) == len(pool)
    assert all(set(j) >= {"qid", "chunk_id", "grade", "judge", "prompt_sha256"} for j in js)
    flags = (jpath.parent / "flags.tsv").read_text().splitlines()
    intro = _find(_chunks(setup["db"]), "passage", "INTROWORD")["chunk_id"]
    assert any(l.startswith("suspect_gold\tt2-0001\t" + intro) for l in flags)
    # re-pooling leaves judged pairs out
    assert build_pool(setup["out"], qs, depth=5, judgments=jpath) == []
    assert (ROOT / "findbench/v0/prompts/judge.txt").read_text() == JUDGE_PROMPT


def test_cli_pool_sample_agreement_and_kappa(setup, tmp_path, capsys):
    assert do_run(setup, FakeOR(), only=["bm25"]) == 0
    pool_p = tmp_path / "pool.jsonl"
    assert cli_main(["pool", "--runs", str(setup["out"]), "--depth", "3", "--out", str(pool_p)]) == 0
    pool = _lines(pool_p)
    jpath = tmp_path / "judgments.jsonl"
    store = open_db(setup["db"])
    judge_pool(pool, store, jpath, transport=FakeQwen({"INTROWORD"}))
    store.close()
    sheet = tmp_path / "agreement.tsv"
    assert cli_main(["judge", "--db", str(setup["db"]), "--sample-agreement", "5", "--judgments", str(jpath),
                     "--runs", str(setup["out"]), "--out", str(sheet)]) == 0
    rows = sheet.read_text().splitlines()
    assert rows[0] == "qid\tchunk_id\tquery\ttext\thuman_grade" and len(rows) == 6
    again = tmp_path / "again.tsv"
    cli_main(["judge", "--db", str(setup["db"]), "--sample-agreement", "5", "--judgments", str(jpath),
              "--runs", str(setup["out"]), "--out", str(again)])
    assert again.read_text() == sheet.read_text()  # seeded
    judged = load_judgments(jpath)
    filled = [rows[0]] + [r + str(judged[r.split("\t")[0]][r.split("\t")[1]]) for r in rows[1:]]
    sheet.write_text("\n".join(filled) + "\n")
    capsys.readouterr()
    assert cli_main(["score", "--runs", str(setup["out"]), "--judgments", str(jpath), "--agreement", str(sheet),
                     "--out", str(tmp_path / "scores.jsonl")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["agreement"] == {"n": 5, "kappa": 1.0}  # human column copied from the judge
    assert out["means"]["bm25"]["pooled"]["n"] == 6
    assert len(_lines(tmp_path / "scores.jsonl")) == 6


# ------------------------------------------------------------------ report

def test_report_bm25_only_gates_na_and_unreviewed(setup, tmp_path):
    assert do_run(setup, FakeOR(), only=["bm25"]) == 0
    label_dir = tmp_path / "reports" / "fixture"
    rc = cli_main(["report", "--runs", str(setup["out"]), "--out", str(label_dir)])
    assert rc == 0
    md = (label_dir / "fixture.md").read_text()
    rep = json.loads((label_dir / "fixture.json").read_text())
    assert rep["gates"]["G2"]["result"] == "n.a."
    assert rep["gates"]["G3-nemotron"]["result"] == "n.a." and rep["gates"]["G3-cohere"]["result"] == "n.a."
    assert rep["gates"]["G0"]["result"] in ("pass", "fail")
    assert rep["rerank"]["default"] == "none" and rep["rerank"]["input_form"] == "plain"
    assert "unreviewed" in md and "## Gates" in md
    assert rep["ops"]["bm25"]["n_scored"] == 6
    assert rep["tables"]["primary_hit@5"]["bm25"]["T3_number"]["body"] is not None


def _synthetic(ranks: dict[str, int], *, n=8, latency=None):
    """Runs where every query's gold chunk sits at ``ranks[variant]`` (0 = absent)."""
    qs = [{"qid": f"q{i}", "type": "T2", "target": "passage", "status": "auto", "overlap": 0.1,
           "gold": {"paper_ids": ["P"], "sections": [["P", "s1"]], "chunk_ids": [f"g{i}"]}} for i in range(n)]
    runs: dict = {}
    meta = {"variants": {}}
    for v, r in ranks.items():
        runs[v] = {}
        for q in qs:
            ids = [f"o{j}-{q['qid']}" for j in range(5)]
            if r:
                ids.insert(r - 1, q["gold"]["chunk_ids"][0])
            hits = [{"rank": i, "chunk_id": c, "paper_id": "P", "section_id": "s9", "kind": "passage",
                     "object_id": None, "score": 0.0, "text": ""} for i, c in enumerate(ids[:5], 1)]
            runs[v][q["qid"]] = {"qid": q["qid"], "variant": v, "mode": "hybrid", "latency_ms": (latency or {}).get(v, 100.0),
                                 "hits": hits}
        meta["variants"][v] = {"status": "ok", "n_done": n, "cost_usd": 0.0}
    return runs, qs, meta


@pytest.mark.parametrize("ranks,default,fallback,form", [
    # Nemotron passes; Cohere not below hybrid -> fallback cohere; labelled gains -> labelled
    ({"hybrid": 3, "hybrid-rerank": 1, "hybrid-rerank-cohere": 3, "hybrid-rerank-labelled": 1,
      "hybrid-rerank-alex": 1}, "nemotron", "cohere", "plain"),
    ({"hybrid": 3, "hybrid-rerank": 2, "hybrid-rerank-cohere": 4, "hybrid-rerank-labelled": 1,
      "hybrid-rerank-alex": 2}, "nemotron", "none", "labelled"),
    # only Cohere passes
    ({"hybrid": 3, "hybrid-rerank": 3, "hybrid-rerank-cohere": 1, "hybrid-rerank-labelled": 3,
      "hybrid-rerank-alex": 1}, "cohere", "nemotron", "alex"),
    # none passes
    ({"hybrid": 1, "hybrid-rerank": 2, "hybrid-rerank-cohere": 3, "hybrid-rerank-labelled": 2,
      "hybrid-rerank-alex": 2}, "none", "none", "plain"),
])
def test_rerank_derived_lines(ranks, default, fallback, form, tmp_path):
    runs, qs, meta = _synthetic(ranks)
    rep = build_report(runs, qs, {}, meta=meta, label="syn")
    rr = rep["rerank"]
    assert (rr["default"], rr["fallback"], rr["input_form"]) == (default, fallback, form)
    md = render_md(rep)
    assert f"**default**: {default}" in md and "unreviewed" in md
    md_path, js_path = write_report(rep, tmp_path / "syn")
    assert md_path.is_file() and js_path.is_file()


def test_g3_latency_and_partial_note():
    runs, qs, meta = _synthetic({"hybrid": 3, "hybrid-rerank": 1, "hybrid-rerank-cohere": 1},
                                latency={"hybrid-rerank": 2500.0})
    meta["variants"]["hybrid-rerank-cohere"]["status"] = "partial"
    del runs["hybrid-rerank-cohere"]["q7"]
    rep = build_report(runs, qs, {}, meta=meta)
    assert rep["gates"]["G3-nemotron"]["result"] == "fail"  # median latency 2.5 s
    g = rep["gates"]["G3-cohere"]
    assert g["result"] == "pass" and g["note"] == "partial, n = 7"
    assert rep["rerank"]["default"] == "cohere"
    # unavailable variant -> n.a.
    meta["variants"]["hybrid-rerank-cohere"]["status"] = "unavailable"
    assert build_report(runs, qs, {}, meta=meta)["gates"]["G3-cohere"]["result"] == "n.a."


def test_derive_rules_direct():
    p = {"result": "pass"}
    f = {"result": "fail"}
    up = {"diff": 0.05, "lo": 0.02, "hi": 0.08, "n": 10, "excludes_zero": True}
    down = {"diff": -0.05, "lo": -0.08, "hi": -0.01, "n": 10, "excludes_zero": True}
    assert derive_rerank({"G3-nemotron": p, "G3-cohere": f}, {"hybrid-rerank-cohere": down}, {})["fallback"] == "none"
    d = derive_rerank({"G3-nemotron": f, "G3-cohere": f}, {}, {"labelled": up, "alex": dict(up, diff=0.06)})
    assert (d["default"], d["fallback"], d["input_form"]) == ("none", "none", "alex")


def test_corpus_package_untouched():
    import subprocess
    r = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src/paperparse_ext/corpus"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    assert r.stdout.strip() == ""
