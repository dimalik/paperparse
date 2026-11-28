"""PKG-20261127-183: ``paperparse-findbench agent-score`` reproduces hand-computed recall@50 and
precision@20 for find sessions and run files, the G-AG gate, and the blind-path guard."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout

import pytest

from paperparse_ext.corpus import session as S
from paperparse_ext.findbench import agentbench as AB
from paperparse_ext.findbench.sets_cli import main

CRIT = [{"id": "a", "text": "topic", "must": True}, {"id": "b", "text": "evaluation"}]


def _lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def bench(tmp_path):
    q = _lines(tmp_path / "queries.jsonl", [
        {"qid": "q1", "query": "x", "target": "paper", "gold": {"paper_ids": ["g1", "g2"]}},
        {"qid": "q2", "query": "y", "target": "paper", "gold": {"paper_ids": ["h1"]}},
        {"qid": "q3", "query": "z", "target": "paper", "gold": {"paper_ids": []}},
    ])
    j = _lines(tmp_path / "judgments.jsonl", [
        {"qid": "q1", "paper_id": "p3", "grade": 2},
        {"qid": "q1", "paper_id": "p4", "grade": 1},       # below --min-grade 2
        {"qid": "q1", "paper_id": "g2", "grade": 0},       # judgments add to gold, never remove it
        {"qid": "q2", "paper_id": "h2", "relevant": True},
        {"qid": "q2", "paper_id": "h2", "relevant": False},  # the last line wins
        {"qid": "q9", "paper_id": "zz", "grade": 2},       # not a query of the file
    ])
    corpus = tmp_path / "corpus"
    S.start(corpus, "need", CRIT, "q1")
    S.add_candidates(corpus, "q1", [{"paper_id": p} for p in ("x1", "p3", "g1", "p4", "g2")], source="search",
                     queries=["x"])
    S.judge(corpus, "q1", [{"paper_id": "g1", "judgments": {"a": 2, "b": 2}},
                           {"paper_id": "p3", "judgments": {"a": 2, "b": 1}},
                           {"paper_id": "x1", "judgments": {"a": 0, "b": 1}},
                           {"paper_id": "p4", "judgments": {"a": 0, "b": 0}}])
    S.start(corpus, "need", CRIT, "extra")  # a session for no query of the file
    base = _lines(tmp_path / "base.jsonl", [
        {"qid": "q1", "hits": [{"rank": 2, "paper_id": "g1"}, {"rank": 1, "paper_id": "x1"},
                               {"rank": 3, "paper_id": "g1"}, {"rank": 4, "paper_id": "g2"}]},
        {"qid": "q2", "hits": [{"rank": 1, "paper_id": "h1"}]},
    ])
    return {"q": q, "j": j, "sessions": corpus / "sessions", "base": base, "tmp": tmp_path}


def test_hand_computed_scores(bench):
    res = AB.agent_score(queries_path=bench["q"], judgments_path=bench["j"], sessions_dir=bench["sessions"])
    assert res["scored"] == 2 and res["no_truth"] == ["q3"] and res["unused"] == ["extra"]
    r = res["result"]
    q1 = r["per_query"][0]
    # q1: truth {g1, g2, p3}; ranking: relevant g1 (mean 2), p3 (1.5), then partial x1; p4 out, g2 unjudged.
    assert AB.session_ranking(S.load(bench["sessions"].parent, "q1")) == ["g1", "p3", "x1"]
    assert q1["truth"] == 3 and q1["recall@50"] == pytest.approx(2 / 3) and q1["precision@20"] == pytest.approx(0.1)
    assert q1["precision@20_returned"] == pytest.approx(2 / 3) and q1["rounds"] == 1 and q1["judged"] == 4
    # q2: no session -> 0, listed as missing.
    assert r["missing"] == ["q2"] and r["per_query"][1]["recall@50"] == 0
    assert r["recall@50"] == pytest.approx((2 / 3 + 0) / 2, abs=1e-6)
    assert r["precision@20"] == pytest.approx(0.05, abs=1e-6)


def test_run_arm_and_gate(bench):
    res = AB.agent_score(queries_path=bench["q"], judgments_path=bench["j"], run_path=bench["base"])
    r = res["result"]
    # q1 run in rank order, deduped: x1, g1, g2 -> recall 2/3, P@20 2/20; q2: h1 -> recall 1, P@20 1/20.
    assert r["recall@50"] == pytest.approx((2 / 3 + 1) / 2, abs=1e-6)
    assert r["precision@20"] == pytest.approx((0.1 + 0.05) / 2, abs=1e-6) and r["missing"] == []
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(["agent-score", "--sessions", str(bench["sessions"]), "--queries", str(bench["q"]),
                   "--judgments", str(bench["j"]), "--baseline-run", str(bench["base"])])
    o = json.loads(out.getvalue())
    assert rc == 1 and o["gate"]["pass"] is False
    assert o["gate"]["recall_delta"] == pytest.approx(1 / 3 - 5 / 6, abs=1e-6)
    assert o["gate"]["precision_delta"] == pytest.approx(0.05 - 0.075, abs=1e-6)
    with redirect_stdout(io.StringIO()) as out2:
        rc = main(["agent-score", "--run", str(bench["base"]), "--queries", str(bench["q"]),
                   "--judgments", str(bench["j"]), "--baseline-run", str(bench["base"])])
    assert rc == 1 and json.loads(out2.getvalue())["gate"]["recall_delta"] == 0  # equal arms: +0 < +10 points


def test_min_grade_and_perfect_system():
    truth = {f"p{i}" for i in range(60)}
    assert AB.score_lists(sorted(truth) * 2, truth)["recall@50"] == 1.0  # denominator min(50, |truth|)
    assert AB.score_lists(["p1"], truth)["precision@20"] == 0.05
    t = AB.load_truth([{"qid": "q", "gold": {"paper_ids": []}}], [{"qid": "q", "paper_id": "a", "grade": 1}], 1)
    assert t == {"q": {"a"}}


def test_cli_errors_and_blind_guard(bench):
    def run(*args):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            rc = main(list(map(str, args)))
        return rc, json.loads(out.getvalue())

    rc, o = run("agent-score", "--sessions", bench["tmp"] / "nope", "--queries", bench["q"], "--judgments", bench["j"])
    assert rc == 3 and o["error"]["code"] == "not_found"
    blind = bench["tmp"] / "gold_gen"
    blind.mkdir()
    bq = blind / "queries.jsonl"
    bq.write_text(bench["q"].read_text())
    rc, o = run("agent-score", "--sessions", bench["sessions"], "--queries", bq, "--judgments", bench["j"])
    assert rc == 2 and o["error"]["code"] == "blind_path"
    with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as e:
        main(["agent-score", "--queries", str(bench["q"]), "--judgments", str(bench["j"])])
    assert e.value.code == 2  # neither --sessions nor --run
