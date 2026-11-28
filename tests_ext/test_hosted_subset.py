"""PKG-191: the hosted subset H (deterministic, nested, every gold paper of the read sets), the ``paper_subset``
variant field (exact search restricted before the cut: equal to a brute-force ranking over H), the bake-off's
calibration verdict and hosted lead on H, S-E's comparison arms on H, the hosted estimate (subset, chunk-dense kinds,
mode price) and the ``hosted`` config key."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ann_helpers import MODEL, VecEmbedder, exact_top, make_corpus
from paperparse_ext.findbench import gates as G
from paperparse_ext.findbench import hosted_subset as HS
from paperparse_ext.findbench.bakeoff import NOT_COMPARABLE, bakeoff_report, calibration
from paperparse_ext.findbench.run import check_variant_v3, run_variants
from paperparse_ext.index.stage_inventory import kept_rows, sample_key
from test_index_embed import _index

SMALL = "openai/text-embedding-3-small@1024"


# --- the subset ------------------------------------------------------------------------------------------------

def _bench(idx, gold_read, gold_unread, core_gold):
    sdir = idx / "bench" / "sets"
    sdir.mkdir(parents=True, exist_ok=True)

    def q(qid, s, p):
        return {"qid": qid, "set": s, "type": "T2", "target": "paper", "origin": "llm", "query": f"q {qid}",
                "gold": {"paper_ids": [p], "chunk_ids": [], "sections": []}}
    (sdir / "qs-g.jsonl").write_text("".join(json.dumps(q(f"g{i}", "qs-g", p)) + "\n" for i, p in enumerate(gold_read)))
    (sdir / "qs-k.jsonl").write_text("".join(json.dumps(q(f"k{i}", "qs-k", p)) + "\n" for i, p in enumerate(gold_unread)))
    (sdir / "manifest.json").write_text(json.dumps({"sets": {"qs-g": {"n": len(gold_read), "counts": True},
                                                            "qs-k": {"n": len(gold_unread), "counts": True}}}))
    gdir = idx / "bench" / "gold"
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "core.jsonl").write_text("".join(json.dumps({**q(f"c{i}", "qs-q", p), "bucket": "G-a",
                                                         "gold": {"paper_ids": [], "chunk_ids": [],
                                                                  "sections": [[p, "s1"]]}}) + "\n"
                                             for i, p in enumerate(core_gold)))


@pytest.fixture(scope="module")
def sub_idx(tmp_path_factory):
    idx = _index(tmp_path_factory.mktemp("hs"), 30, "--sample", "30", name="hs")
    pids = [r["paper_id"] for r in kept_rows(idx)]
    _bench(idx, pids[:4], pids[10:12], pids[20:21])
    return idx, pids


def test_the_subset_holds_every_gold_paper_and_is_deterministic_and_nested(sub_idx):
    idx, pids = sub_idx
    a = HS.build_subset(idx, subset_min=10)
    b = HS.build_subset(idx, subset_min=10)
    assert a == b and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    gold = set(pids[:4]) | {pids[20]}
    assert gold <= set(a["paper_ids"]) and a["counts"]["gold"] == 5
    assert a["counts"]["total"] == 10 == max(10, math.ceil(1.6 * 5)) and a["counts"]["pilot"] == 30
    seed = json.loads((idx / "index.json").read_text())["seed"]
    order = sorted((p for p in pids if p not in gold), key=lambda p: (sample_key(seed, p), p))
    assert set(a["paper_ids"]) - gold == set(order[:5])  # distractors in sample_key order
    big = HS.build_subset(idx, subset_min=20)
    assert set(a["paper_ids"]) <= set(big["paper_ids"]) and len(big["paper_ids"]) == 20  # nested
    assert HS.build_subset(idx, subset_min=100)["counts"]["total"] == 30  # never above the pilot
    p = HS.write_subset(idx, a, idx / "tmp-subset.json")
    assert HS.load_subset(p)["sha256"] == HS.ids_sha256(a["paper_ids"])
    rec = json.loads(p.read_text())
    rec["paper_ids"] = rec["paper_ids"][1:]
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="sha256"):
        HS.load_subset(p)


def test_the_hosted_subset_command(sub_idx, capsys):
    from paperparse_ext.findbench import eval_cli
    idx, pids = sub_idx
    cfg = json.loads((idx / "index.json").read_text())
    cfg["hosted"] = {"subset_min": 12, "mode": "batch"}
    (idx / "index.json").write_text(json.dumps(cfg))
    try:
        assert eval_cli.main(["hosted-subset", "--index", str(idx)]) == 0
        out = json.loads(capsys.readouterr().out)
        rec = HS.load_subset(idx / HS.SUBSET_FILE)
        assert out["counts"]["total"] == 12 == len(rec["paper_ids"]) and out["sha256"] == rec["sha256"]
        first = (idx / HS.SUBSET_FILE).read_bytes()
        assert eval_cli.main(["hosted-subset", "--index", str(idx)]) == 0
        assert (idx / HS.SUBSET_FILE).read_bytes() == first  # byte-identical
    finally:
        cfg.pop("hosted")
        (idx / "index.json").write_text(json.dumps(cfg))
        (idx / HS.SUBSET_FILE).unlink(missing_ok=True)


def test_hosted_config_validation():
    from paperparse_ext.index.config import ConfigError, validate_config
    assert HS.hosted_config({}) == {"subset_min": 2000, "mode": "batch"}
    validate_config({"hosted": {"subset_min": 2000, "mode": "interactive"}})
    for bad in ({"mode": "auto"}, {"subset_min": 0}, {"subset_min": True}, {"extra": 1}, "batch"):
        with pytest.raises(ConfigError):
            validate_config({"hosted": bad})


# --- paper_subset: exact search restricted before the cut ---------------------------------------------------------

def test_paper_subset_is_the_exact_ranking_over_the_subset(tmp_path):
    root = tmp_path / "c"
    store, recs, vecs = make_corpus(root, 400, 32, rows_per_paper=10)
    try:
        papers = sorted({r["paper_id"] for r in recs})
        sub = papers[::3]  # 14 of 40 papers
        HS.write_subset(root, {"schema": HS.SCHEMA, "paper_ids": sorted(sub), "sha256": HS.ids_sha256(sub)})
        inside = [i for i, r in enumerate(recs) if r["paper_id"] in sub]
        outside_row = next(i for i, r in enumerate(recs) if r["paper_id"] not in sub)
        q = vecs[outside_row]  # the global best records are outside H
        gold_row = inside[0]
        qd = {"qid": "q1", "set": "qs-g", "_sets": ["qs-g"], "target": "passage", "query": "text one",
              "gold": {"paper_ids": [recs[gold_row]["paper_id"]], "chunk_ids": [recs[gold_row]["chunk_id"]]}}
        qo = dict(qd, qid="q2", query="text two", gold={"paper_ids": [recs[outside_row]["paper_id"]],
                                                         "chunk_ids": [recs[outside_row]["chunk_id"]]})
        base = {"name": "d", "mode": "dense", "lists": ["chunk-dense"], "embedder": MODEL, "first_stage": "exact",
                "pool": 50}
        vh = check_variant_v3(dict(base, name="d@H", paper_subset=HS.SUBSET_FILE))
        vf = check_variant_v3(base)
        emb = VecEmbedder(q)
        meta = run_variants(store, [qd, qo], [vf, vh], tmp_path / "runs", embedders={"d": (emb, ""), "d@H": (emb, "")})
        assert meta["d@H"]["status"] == "ok" and meta["d@H"]["subset_skipped"] == 1 and meta["d@H"]["n_done"] == 1
        line = json.loads((tmp_path / "runs" / "d@H.jsonl").read_text().splitlines()[0])
        want = [recs[i]["chunk_id"] for i, _ in exact_top(vecs, q, 25, rows=inside)]
        assert [h["chunk_id"] for h in line["hits"]] == want
        owner = {r["chunk_id"]: r["paper_id"] for r in recs}
        assert {h["paper_id"] for h in line["hits"]} <= set(sub) and all(owner[u] in sub for u in line["pool"])
        full = [json.loads(x) for x in (tmp_path / "runs" / "d.jsonl").read_text().splitlines()]
        assert any(h["paper_id"] not in sub for ln in full for h in ln["hits"])  # without the subset: outside papers
        with pytest.raises(ValueError, match="exact first stage"):
            check_variant_v3(dict(base, first_stage="hnsw", paper_subset=HS.SUBSET_FILE))
    finally:
        store.close()


# --- the bake-off on H ------------------------------------------------------------------------------------------

S, L, Hh = "dense-exact-qwen3-embedding-0.6b", "dense-exact-qwen3-embedding-4b", "dense-exact-text-embedding-3-large@1024@H"
SUB = {"paper_ids": [f"p{i}" for i in range(20)], "sha256": "ab" * 32, "counts": {"gold": 8}}


def _ev(full: dict, on_h: dict, hosted: float, n=40):
    qs = {}
    for i in range(n):
        qs[f"q{i}"] = {"qid": f"q{i}", "_sets": ["qs-g"], "origin": "llm", "type": "T2"}
    for i in range(n, n + 20):
        qs[f"q{i}"] = {"qid": f"q{i}", "_sets": ["qs-q"], "origin": "human", "type": "T2"}

    def sc(g):
        return {k: {G.NDCG: g} for k in qs}
    scored = {a: sc(m) for a, m in full.items()}
    scored.update({a + "@H": sc(m) for a, m in on_h.items()})
    scored[Hh] = sc(hosted)
    return G.Evidence(scored=scored, qmap=qs, units={k: k for k in qs}, counts={"qs-g": True, "qs-q": True})


def _rep(full, on_h, hosted):
    return bakeoff_report(_ev(full, on_h, hosted), [S, L], [Hh], subset=SUB,
                          local_on_h={S: S + "@H", L: L + "@H"})


def test_calibration_comparable_and_the_hosted_lead_on_h():
    r = _rep({S: 0.50, L: 0.53}, {S: 0.52, L: 0.55}, 0.62)
    assert r["calibration"]["verdict"] == "comparable" and r["choice"] == S
    assert r["first_line"] == f"hosted arm {Hh} leads the best local arm ({S}) by 10 points on the hosted subset (20 papers)"
    lead = r["g4"]["hosted_lead"][0]
    assert lead["against"] == S + "@H" and r["g4"]["hosted_lead_on"] == "hosted subset"
    rows = {x["arm"]: x for x in r["arms"]}
    assert rows[S + "@H"]["kind"] == "local (re-scored on H)" and rows[Hh]["kind"] == "hosted (comparison, on H)"
    assert all(x["n"] == 60 and x["n_units"] == 60 for x in rows.values())
    assert "calibration: **comparable**" in r["table_md"] and "units 60" in r["table_md"]


@pytest.mark.parametrize("on_h,verdict", [
    ({S: 0.55, L: 0.52}, NOT_COMPARABLE),       # the order flips
    ({S: 0.50, L: 0.55}, NOT_COMPARABLE),       # full gap 10, H gap 5: neither ±2 nor ≥ 0.7 ×
    ({S: 0.50, L: 0.575}, "comparable"),        # 7.5 ≥ 0.7 × 10
    ({S: 0.50, L: 0.585}, "comparable"),        # within 2 points
])
def test_calibration_verdicts(on_h, verdict):
    r = _rep({S: 0.50, L: 0.60}, on_h, 0.70)
    assert r["calibration"]["verdict"] == verdict
    if verdict == NOT_COMPARABLE:
        assert r["first_line"] is None or r["first_line"].endswith(f"— {NOT_COMPARABLE}")


def test_a_lead_on_a_non_comparable_subset_is_labelled():
    r = _rep({S: 0.50, L: 0.53}, {S: 0.56, L: 0.52}, 0.70)
    assert r["calibration"]["verdict"] == NOT_COMPARABLE
    assert r["first_line"].endswith(f"on the hosted subset (20 papers) — {NOT_COMPARABLE}")


def test_calibration_needs_two_local_arms():
    ev = _ev({S: 0.5}, {S: 0.5}, 0.6)
    assert calibration(ev, [S], {S: S + "@H"})["verdict"].startswith("not checked")


def test_without_a_subset_the_report_is_unchanged():
    ev = _ev({S: 0.50, L: 0.52}, {}, 0.60)
    ev.scored["dense-exact-text-embedding-3-large@1024"] = ev.scored.pop(Hh)
    r = bakeoff_report(ev, [S, L], ["dense-exact-text-embedding-3-large@1024"])
    assert "calibration" not in r and r["first_line"].endswith("by 10 points")


# --- S-E on H, the estimate ---------------------------------------------------------------------------------------

def test_s_e_comparison_arms_run_on_h_with_the_default_beside_them(tmp_path):
    from types import SimpleNamespace

    from paperparse_ext.findbench.sweep_run import _subset_arms
    HS.write_subset(tmp_path, {"schema": HS.SCHEMA, "paper_ids": ["a", "b"], "sha256": HS.ids_sha256(["a", "b"])})
    d = {"name": "S-E:embedder=x", "values": {"embedder": "x"}, "default": True, "selectable": True,
         "variant": {"name": "S-E:embedder=x", "first_stage": "exact", "lists": ["chunk-dense"]}}
    c = {"name": "S-E:embedder=h", "values": {"embedder": "h"}, "default": False, "selectable": False,
         "comparison": True, "variant": {"name": "S-E:embedder=h", "first_stage": "exact", "lists": ["chunk-dense"]}}
    kept, variants = [d, c], [d["variant"], c["variant"]]
    ctx = SimpleNamespace(root=tmp_path, services=SimpleNamespace(say=lambda m: None))
    info = _subset_arms(ctx, kept, variants)
    assert c["variant"]["paper_subset"] == HS.SUBSET_FILE and "paper_subset" not in d["variant"]
    assert kept[-1]["name"] == "S-E:embedder=x@H" and not kept[-1]["selectable"] and variants[-1]["paper_subset"]
    assert info["default_on_subset"] == "S-E:embedder=x@H" and info["n"] == 2
    assert _subset_arms(SimpleNamespace(root=tmp_path / "none", services=ctx.services), [d], [d["variant"]]) is None


def test_hosted_estimate_counts_the_subset_chunk_dense_kinds_at_the_mode_price(tmp_path, monkeypatch):
    from ann_helpers import records, write_db
    from paperparse_ext.corpus import models
    from paperparse_ext.findbench.sweep_run import hosted_estimate
    recs = records(100, rows_per_paper=10)
    recs += [dict(r, chunk_id=r["chunk_id"] + "r", kind="table_row") for r in recs[:20]]
    write_db(tmp_path / "corpus.sqlite", recs).close()
    cfg = {"sweeps": [{"id": "S-E", "comparison": [{"embedder": SMALL}]}]}

    def chars(rs):
        return sum(len(f"Paper {r['paper_id']}") + len(r["text_embed"]) for r in rs)
    base = [r for r in recs if r["kind"] != "table_row"]
    (tmp_path / "index.json").write_text(json.dumps({"hosted": {"mode": "interactive"}}))
    e = hosted_estimate(tmp_path, cfg)
    assert e["corpus_chars"] == chars(base) and e["arms"][SMALL]["mode"] == "interactive"
    std = models.spec(SMALL).price_per_token
    assert e["arms"][SMALL]["usd"] == pytest.approx(round(chars(base) / 4 * std * 1.25, 4))
    assert "run embed" in e["arms"][SMALL]["command"]
    sub = ["p0000000", "p0000003"]
    HS.write_subset(tmp_path, {"schema": HS.SCHEMA, "paper_ids": sub, "sha256": HS.ids_sha256(sub)})
    (tmp_path / "index.json").unlink()  # the default mode: batch (the harness skill)
    e = hosted_estimate(tmp_path, cfg)
    assert e["corpus_chars"] == chars([r for r in base if r["paper_id"] in sub]) and e["subset_papers"] == 2
    assert e["arms"][SMALL]["mode"] == "batch" and e["arms"][SMALL]["price_per_token"] == \
        models.spec(SMALL).batch_price_per_token
    assert "embed-batch prepare" in e["arms"][SMALL]["command"] and "--papers" in e["arms"][SMALL]["command"]


def _bakeoff_index(tmp_path, sub_n=5, hosted_sha=None):
    from ann_helpers import clustered, records, write_db, write_vectors
    from paperparse_ext.findbench.ladder import QVECS_DIR
    from paperparse_ext.findbench.run import QvecCache
    root = tmp_path / "idx"
    root.mkdir()
    recs = records(100, rows_per_paper=10)
    store = write_db(root / "corpus.sqlite", recs)
    sub = sorted({r["paper_id"] for r in recs})[:sub_n]
    hrecs = [r for r in recs if r["paper_id"] in sub]
    for name, mid, rs, seed, dim, extra in (
            ("qwen3-embedding-0.6b", "qwen3-embedding-0.6b", recs, 1, 1024, {}),
            ("qwen3-embedding-4b", "qwen3-embedding-4b", recs, 3, 2560, {}),
            ("openai--text-embedding-3-large@1024", "openai/text-embedding-3-large@1024", hrecs, 2, 1024,
             {"papers": {"sha256": hosted_sha or HS.ids_sha256(sub), "n": sub_n}})):
        write_vectors(root / "vectors" / name, rs, clustered(len(rs), dim, seed=seed), model_id=mid, **extra)
    sdir = root / "bench" / "sets"
    sdir.mkdir(parents=True)
    qs = [{"qid": f"g{i}", "set": "qs-g", "type": "T2", "target": "passage", "origin": "llm", "query": f"text {i}",
           "gold": {"chunk_ids": [recs[i]["chunk_id"]], "paper_ids": [recs[i]["paper_id"]], "sections": []}}
          for i in range(0, 100, 4)]
    (sdir / "qs-g.jsonl").write_text("".join(json.dumps(x) + "\n" for x in qs))
    (sdir / "manifest.json").write_text(json.dumps({"sets": {"qs-g": {"n": len(qs), "counts": True, "minimum": 1}}}))
    cache = QvecCache(root / QVECS_DIR)
    rng = np.random.default_rng(0)
    for mid, dim in (("qwen3-embedding-0.6b", 1024), ("qwen3-embedding-4b", 2560)):
        cache.add(mid, {cache.key_for(mid, x["query"]): rng.standard_normal(dim) for x in qs})
    return root, store, recs, sub, qs


def test_offline_bakeoff_on_the_hosted_subset(tmp_path, monkeypatch):
    """The bake-off's run with a subset: hosted arms only on H (vectors of H only), local arms on both; H misses gold
    papers of the read sets, so the calibration is labelled stale."""
    from embed_helpers import FakeEndpoint
    from paperparse_ext.findbench.bakeoff import bakeoff
    from paperparse_ext.findbench.ladder import inventory, plan_step
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    root, store, recs, sub, qs = _bakeoff_index(tmp_path)
    vs, notes = plan_step(2, inventory(root, store), {"chosen": {}})
    assert not any("text-embedding-3-large" in v["name"] for v in vs) and any("hosted subset only" in n for n in notes)
    code, rep = bakeoff(root, store, max_usd=1.0, ledger=tmp_path / "l.jsonl", transport=FakeEndpoint(1024))
    assert code == 2 and "hosted subset only" in rep["error"]  # no subset file
    HS.write_subset(root, {"schema": HS.SCHEMA, "paper_ids": sub, "sha256": HS.ids_sha256(sub), "counts": {"gold": 5}})
    code, rep = bakeoff(root, store, max_usd=1.0, ledger=tmp_path / "l.jsonl", transport=FakeEndpoint(1024))
    assert code == 0, rep
    arms = {a["arm"]: a for a in rep["arms"]}
    hosted = "dense-exact-text-embedding-3-large@1024@H"
    assert arms[hosted]["kind"] == "hosted (comparison, on H)" and "dense-exact-text-embedding-3-large@1024" not in arms
    assert arms["dense-exact-qwen3-embedding-0.6b@H"]["kind"] == "local (re-scored on H)"
    assert arms[hosted]["n"] == sum(q["gold"]["paper_ids"][0] in sub for q in qs) == 13
    assert arms["dense-exact-qwen3-embedding-0.6b"]["n"] == len(qs)
    cal = rep["calibration"]
    assert cal["verdict"] == HS.STALE and any("not in H" in r for r in cal["stale"])
    assert any("skipped on H" in r for r in cal["stale"])
    # calibration means use the queries both sides scored (13), never the 25 of the full pilot alone
    m = next(iter(cal["metrics"].values()))
    assert all(x["n"] == 13 for x in m["full"].values())
    store.close()


def test_a_hosted_arm_with_vectors_of_another_subset_fails(tmp_path, monkeypatch):
    from embed_helpers import FakeEndpoint
    from paperparse_ext.findbench.bakeoff import bakeoff
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    root, store, recs, sub, qs = _bakeoff_index(tmp_path, hosted_sha="f" * 64)
    HS.write_subset(root, {"schema": HS.SCHEMA, "paper_ids": sub, "sha256": HS.ids_sha256(sub), "counts": {"gold": 5}})
    code, rep = bakeoff(root, store, max_usd=1.0, ledger=tmp_path / "l.jsonl", transport=FakeEndpoint(1024))
    hosted = "dense-exact-text-embedding-3-large@1024@H"
    row = next(a for a in rep["arms"] if a["arm"] == hosted)
    assert row["status"] == "failed"
    meta = json.loads((root / "bench" / "runs" / "run-meta.json").read_text())
    assert "another subset" in meta["variants"][hosted]["reason"]
    store.close()


def test_record_gold_without_a_store_refuses_the_subset(sub_idx):
    idx, pids = sub_idx
    q = {"qid": "x", "set": "qs-g", "_sets": ["qs-g"], "gold": {"paper_ids": [pids[0]], "chunk_ids": ["c1"]}}
    with pytest.raises(ValueError, match="record gold"):
        HS.build_subset(idx, subset_min=10, queries=[q])


def test_sweeps_md_renders_the_subset_table_and_tags_on_h_rows():
    from paperparse_ext.findbench import sweep as S
    from paperparse_ext.findbench.sweep_report import build, render_md
    from paperparse_ext.index.layout import repo_root
    cfg = S.load(repo_root() / S.DEFAULT_FILE)
    sid = next(s["id"] for s in cfg["sweeps"] if s.get("comparison"))
    rows = [{"arm": f"{sid}:default", "default": True, "mean": 0.5, "status": "ok", "vs_default": None},
            {"arm": f"{sid}:hosted", "comparison": True, "on_subset": True, "mean": 0.6, "status": "ok",
             "vs_default": None}]
    hs = {"file": HS.SUBSET_FILE, "sha256": "ab" * 32, "n": 2000, "metric": "primary_ndcg@10",
          "default_on_subset": f"{sid}:default@H", "stale": [],
          "rows": {f"{sid}:hosted": {"mean": 0.6, "n": 40, "n_units": 30,
                                     "vs_default_on_subset": {"diff": 0.07, "interval": [0.02, 0.11]}},
                   f"{sid}:default@H": {"mean": 0.53, "n": 40, "n_units": 30}}}
    state = {"sweeps": {sid: {"status": "default kept", "why": "x", "selection": {"table": rows, "metric": "m"},
                              "hosted_subset": hs}}}
    md = render_md(build(cfg, state))
    assert f"| {sid}:hosted (comparison, never selected) (on H) " in md
    assert "### Hosted comparison on the subset H (2000 papers" in md
    assert f"| {sid}:hosted | 0.6000 | 40 | 30 | 0.0700 | [+0.0200, +0.1100] |" in md
    assert f"| {sid}:default@H | 0.5300 | 40 | 30 | (reference) |" in md
    hs["stale"] = ["3 gold paper(s) of the read sets are not in H"]
    assert "**not comparable: subset stale**" in render_md(build(cfg, state))


def test_an_on_h_row_has_no_full_default_comparison():
    from paperparse_ext.findbench.sweep import _row
    qs = {f"q{i}": {"qid": f"q{i}", "_sets": ["qs-g"]} for i in range(10)}
    ev = G.Evidence(scored={"d": {k: {G.NDCG: 0.5} for k in qs}, "h": {k: {G.NDCG: 0.6} for k in qs}}, qmap=qs,
                    units={k: k for k in qs}, counts={"qs-g": True})
    sw = {"id": "S-E", "secondary": []}
    r = _row(ev, sw, {"name": "h", "values": {}, "comparison": True, "variant": {"paper_subset": HS.SUBSET_FILE}},
             "d", G.NDCG, set(qs))
    assert r["vs_default"] is None and r["on_subset"] is True
    assert _row(ev, sw, {"name": "h", "values": {}}, "d", G.NDCG, set(qs))["vs_default"]["diff"] == pytest.approx(0.1)
