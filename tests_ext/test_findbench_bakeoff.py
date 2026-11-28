"""PKG-20261127-181: the bake-off's selection (local arms only, ≥ 5 points with an interval excluding 0) and
the hosted-arm first line; one offline run with a fake hosted endpoint and a temporary ledger."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from paperparse_ext.findbench import gates as G
from paperparse_ext.findbench.bakeoff import bakeoff, bakeoff_report

S, L, H = "dense-exact-qwen3-embedding-0.6b", "dense-exact-qwen3-embedding-4b", "dense-exact-text-embedding-3-large@1024"


def _ev(gain_large: float, gain_hosted: float, n=40, noise=0.0):
    qs = {}
    for i in range(n):
        qs[f"q{i}"] = {"qid": f"q{i}", "_sets": ["qs-g"], "origin": "llm", "type": "T2"}
    for i in range(n, n + 20):
        qs[f"q{i}"] = {"qid": f"q{i}", "_sets": ["qs-q"], "origin": "human", "type": "T2"}

    def sc(g, z=0.0):
        return {k: {G.NDCG: 0.5 + g + (z if j % 2 else -z)} for j, k in enumerate(qs)}
    return G.Evidence(scored={S: sc(0.0), L: sc(gain_large, noise), H: sc(gain_hosted)}, qmap=qs, units={k: k for k in qs},
                      counts={"qs-g": True, "qs-q": True})


def test_smaller_local_arm_wins_below_five_points():
    r = bakeoff_report(_ev(0.04, 0.0), [S, L], [H])
    assert r["choice"] == S and r["first_line"] is None


def test_larger_local_arm_wins_at_five_points_with_interval_excluding_zero():
    r = bakeoff_report(_ev(0.06, 0.0), [S, L], [H])
    assert r["choice"] == L
    c = r["g4"]["comparisons"][0]["record_ndcg10"]
    assert c["lo"] > 0 and c["diff"] == pytest.approx(0.06)


def test_a_noisy_six_point_gain_does_not_replace():
    r = bakeoff_report(_ev(0.06, 0.0, noise=0.9), [S, L], [H])
    assert r["choice"] == S


def test_hosted_arm_ahead_by_eight_points_is_the_first_line_and_changes_nothing():
    r = bakeoff_report(_ev(0.02, 0.10), [S, L], [H])
    assert r["choice"] == S
    assert r["first_line"] == f"hosted arm {H} leads the best local arm ({S}) by 10 points"
    r = bakeoff_report(_ev(0.02, 0.08), [S, L], [H])
    assert r["choice"] == S and re.search(r"by 8(\.0)? points", r["first_line"])


def test_offline_bakeoff_run_embeds_hosted_queries_under_the_cap(tmp_path, monkeypatch):
    """A synthetic index with a local arm (cached query vectors) and a hosted arm (query vectors through a
    fake OpenRouter endpoint, booked to a temporary ledger)."""
    from ann_helpers import clustered, records, write_db, write_vectors
    from embed_helpers import FakeEndpoint
    from paperparse_ext.findbench.ladder import QVECS_DIR
    from paperparse_ext.findbench.run import QvecCache
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    root = tmp_path / "idx"
    root.mkdir()
    recs = records(100, rows_per_paper=10)
    store = write_db(root / "corpus.sqlite", recs)
    write_vectors(root / "vectors" / "qwen3-embedding-0.6b", recs, clustered(100, 16, seed=1),
                  model_id="qwen3-embedding-0.6b")
    write_vectors(root / "vectors" / "openai--text-embedding-3-large@1024", recs, clustered(100, 1024, seed=2),
                  model_id="openai/text-embedding-3-large@1024")
    sdir = root / "bench" / "sets"
    sdir.mkdir(parents=True)
    qs = [{"qid": f"g{i}", "set": "qs-g", "type": "T2", "target": "passage", "origin": "llm", "query": f"text {i}",
           "gold": {"chunk_ids": [recs[i]["chunk_id"]], "paper_ids": [recs[i]["paper_id"]], "sections": []},
           "source": {"paper_ids": [recs[i]["paper_id"]]}} for i in range(0, 60, 3)]
    (sdir / "qs-g.jsonl").write_text("".join(json.dumps(x) + "\n" for x in qs))
    (sdir / "manifest.json").write_text(json.dumps({"sets": {"qs-g": {"n": len(qs), "counts": True, "minimum": 1}}}))
    cache = QvecCache(root / QVECS_DIR)
    rng = np.random.default_rng(0)
    cache.add("qwen3-embedding-0.6b", {cache.key(cache.text_sent("qwen3-embedding-0.6b", x["query"])):
                                       rng.standard_normal(16) for x in qs})
    fake = FakeEndpoint(1024)
    code, rep = bakeoff(root, store, max_usd=1.0, ledger=tmp_path / "ledger.jsonl", transport=fake)
    assert code == 0, rep
    assert {a["arm"] for a in rep["arms"]} == {S, H}
    assert rep["choice"] == S and 0 < rep["cost_usd"] < 0.01
    assert (tmp_path / "ledger.jsonl").is_file() and (root / "reports" / "bakeoff.md").is_file()
    assert len(fake.texts()) == len(qs)
    # a second run embeds nothing again (cached by content)
    code, rep = bakeoff(root, store, max_usd=1.0, ledger=tmp_path / "ledger.jsonl", transport=fake)
    assert code == 0 and rep["cost_usd"] == 0 and len(fake.texts()) == len(qs)
