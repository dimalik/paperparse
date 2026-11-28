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


def _run(*args):
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(io.StringIO()):
        rc = main(list(map(str, args)))
    return rc, json.loads(out.getvalue())


def test_run_arm_scores(bench):
    res = AB.agent_score(queries_path=bench["q"], judgments_path=bench["j"], run_path=bench["base"])
    r = res["result"]
    # q1 run in rank order, deduped: x1, g1, g2 -> recall 2/3, P@20 2/20; q2: h1 -> recall 1, P@20 1/20.
    assert r["recall@50"] == pytest.approx((2 / 3 + 1) / 2, abs=1e-6)
    assert r["precision@20"] == pytest.approx((0.1 + 0.05) / 2, abs=1e-6) and r["missing"] == []
    # judged pool = gold ∪ judgment pairs: x1 (q1) was never judged
    assert [x["unjudged@20"] for x in r["per_query"]] == [1, 0] and r["unjudged@50"] == 0.5


def test_gate_invalid_when_an_arm_misses_queries(bench):
    # arm B (sessions) has no session for q2: the gate cannot be decided
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--baseline-run", bench["base"])
    assert rc == 2 and "--judged" in o["error"]["message"]  # a gate needs the pool
    pool = bench["tmp"] / "pool-all.jsonl"
    pool.write_text("".join(json.dumps({"qid": q, "paper_id": p}) + "\n" for q, p in
                            [("q1", "x1"), ("q1", "g1"), ("q1", "g2"), ("q2", "h1")]))
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--judged", pool, "--baseline-run", bench["base"])
    assert rc == 4 and o["error"]["code"] == "gate_invalid"
    assert o["gate"]["pass"] is False and o["gate"]["invalid"] == "missing: A 0, B 1"
    empty = bench["tmp"] / "empty.jsonl"
    empty.write_text("")
    rc, o = _run("agent-score", "--run", bench["base"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--judged", pool, "--baseline-run", empty)
    assert rc == 4 and o["gate"]["invalid"] == "missing: A 2, B 0" and o["gate"]["pass"] is False
    partial = bench["tmp"] / "partial.jsonl"
    partial.write_text(json.dumps({"qid": "q1", "hits": [{"paper_id": "g1"}]}) + "\n")
    rc, o = _run("agent-score", "--run", bench["base"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--judged", pool, "--baseline-run", partial)
    assert rc == 4 and o["gate"]["invalid"] == "missing: A 1, B 0"


def _complete_bench(bench):
    corpus = bench["sessions"].parent
    S.start(corpus, "need", CRIT, "q2")
    S.add_candidates(corpus, "q2", [{"paper_id": "h1"}, {"paper_id": "h3"}], source="search", queries=["y"])
    S.judge(corpus, "q2", [{"paper_id": "h1", "judgments": {"a": 2, "b": 2}},
                           {"paper_id": "h3", "judgments": {"a": 0, "b": 0}}])
    weak = bench["tmp"] / "weak.jsonl"
    weak.write_text(json.dumps({"qid": "q1", "hits": [{"paper_id": "x1"}]}) + "\n"
                    + json.dumps({"qid": "q2", "hits": [{"paper_id": "h9"}]}) + "\n")
    return weak


def test_gate_passes_and_judged_pool_is_enforced(bench):
    weak = _complete_bench(bench)
    # B: q1 recall 2/3, q2 recall 1 -> 5/6; A (weak): 0, 0. P@20: B (0.1 + 0.05)/2, A 0.
    pool = bench["tmp"] / "pool.jsonl"
    pool.write_text("".join(json.dumps(x) + "\n" for x in [{"qid": "q1", "paper_id": "x1"},
                                                              {"qid": "q2", "paper_id": "h9"}]))
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--judged", pool, "--baseline-run", weak)
    assert rc == 0 and o["gate"]["pass"] is True and o["gate"]["invalid"] is None and o["judged_pool"] is True
    assert o["gate"]["recall_delta"] == pytest.approx(5 / 6, abs=1e-6)
    assert o["gate"]["precision_delta"] == pytest.approx(0.075, abs=1e-6)
    pool.write_text(json.dumps({"qid": "q1", "paper_id": "x1"}) + "\n")  # h9 (arm A, q2) never judged
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--judged", pool, "--baseline-run", weak)
    assert rc == 4 and o["gate"]["invalid"] == "unjudged: A 1, B 0" and o["error"]["code"] == "gate_invalid"


def test_truth_input_is_strict(bench, tmp_path):
    with pytest.raises(ValueError, match="relevant must be true or false"):
        AB.load_truth([{"qid": "q", "gold": {"paper_ids": []}}], [{"qid": "q", "paper_id": "a", "relevant": "false"}])
    with pytest.raises(ValueError, match="grade must be 0, 1 or 2"):
        AB.load_truth([{"qid": "q", "gold": {"paper_ids": []}}], [{"qid": "q", "paper_id": "a", "grade": True}])
    with pytest.raises(ValueError, match="grade must be 0, 1 or 2"):
        AB.load_truth([{"qid": "q", "gold": {"paper_ids": []}}], [{"qid": "q", "paper_id": "a", "grade": "2"}])
    with pytest.raises(ValueError, match="twice"):
        AB.load_truth([{"qid": "q", "gold": {"paper_ids": ["g"]}}] * 2, [])
    dup = tmp_path / "dup.jsonl"
    dup.write_text("".join(json.dumps({"qid": "q0", "gold": {"paper_ids": ["g"]}}) + "\n" for _ in range(3)))
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", dup, "--judgments", bench["j"])
    assert rc == 2 and "twice" in o["error"]["message"]
    torn = tmp_path / "torn.jsonl"
    torn.write_text(bench["j"].read_text() + '{"qid": "q1", "paper_id"')
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", torn)
    assert rc == 2  # a torn judgment line is an error, never skipped
    junk = tmp_path / "junk.jsonl"
    junk.write_text('["not an object"]\n')
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", junk)
    assert rc == 2
    bad = bench["sessions"] / "q1" / "find.json"
    s = json.loads(bad.read_text())
    s["candidates"]["g1"]["verdict"] = "out"
    bad.write_text(json.dumps(s))
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"])
    assert rc == 2 and "candidates.g1.verdict" in o["error"]["message"]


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
    rc, o = run("agent-score", "--sessions", blind, "--queries", bench["q"], "--judgments", bench["j"])
    assert rc == 2 and o["error"]["code"] == "blind_path"  # the sessions directory is guarded too
    bq = blind / "queries.jsonl"
    bq.write_text(bench["q"].read_text())
    rc, o = run("agent-score", "--sessions", bench["sessions"], "--queries", bq, "--judgments", bench["j"])
    assert rc == 2 and o["error"]["code"] == "blind_path"
    with redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as e:
        main(["agent-score", "--queries", str(bench["q"]), "--judgments", str(bench["j"])])
    assert e.value.code == 2  # neither --sessions nor --run


# --- PKG-20261128-187: external candidates, by_source, G-AG-X ------------------------------------

def _x(i, ids, sources=("s2",)):
    wid = f"w{i:012x}"
    return {"paper_id": f"x:{wid}", "sources": list(sources), "ext": {"work_id": wid, "year": 2025, "ids": ids}}


GOOD = {"a": 2, "b": 2}


def test_external_candidates_match_by_any_identifier(tmp_path):
    corpus = tmp_path / "c"
    q = _lines(tmp_path / "q.jsonl", [
        {"qid": "e1", "gold": {"paper_ids": [], "ext_ids": ["arxiv:2501.00001"]}},
        {"qid": "e2", "gold": {"paper_ids": ["g9"]}},
    ])
    j = _lines(tmp_path / "j.jsonl", [{"qid": "e2", "paper_id": "doi:10.1000/WIDGET", "grade": 2}])
    for sid in ("e1", "e2"):
        S.start(corpus, "need", CRIT, sid)
        S.add_candidates(corpus, sid, [_x(1, {"arxiv": "2501.00001", "doi": "10.1000/widget"})], queries=["q"],
                         kind="lookup")
        S.judge(corpus, sid, [{"paper_id": "x:w000000000001", "judgments": GOOD}])
    res = AB.agent_score(queries_path=q, judgments_path=j, sessions_dir=corpus / "sessions")
    per = {r["qid"]: r for r in res["result"]["per_query"]}
    assert per["e1"]["recall@50"] == 1.0 and per["e1"]["unjudged_all"] == 0  # the gold arXiv token
    assert per["e2"]["recall@50"] == 0.5  # truth {g9, doi:10.1000/widget}; found by its DOI
    assert per["e2"]["by_source"] == {"local": 0, "external": 1, "both": 0}
    bad = _lines(tmp_path / "bad.jsonl", [{"qid": "e2", "paper_id": "isbn:12345", "grade": 2}])
    with pytest.raises(ValueError, match="judgment line 1: unknown identifier scheme 'isbn'"):
        AB.agent_score(queries_path=q, judgments_path=bad, sessions_dir=corpus / "sessions")
    bad = _lines(tmp_path / "bad2.jsonl", [{"qid": "e2", "paper_id": "x:w000000000001", "grade": 2}])
    with pytest.raises(ValueError, match="unknown identifier scheme 'x'"):
        AB.agent_score(queries_path=q, judgments_path=bad, sessions_dir=corpus / "sessions")
    bq = _lines(tmp_path / "bq.jsonl", [{"qid": "e1", "gold": {"paper_ids": [], "ext_ids": ["arxiv:nonsense"]}}])
    with pytest.raises(ValueError, match="gold.ext_ids"):
        AB.agent_score(queries_path=bq, judgments_path=j, sessions_dir=corpus / "sessions")


def test_by_source_hand_computed(tmp_path):
    corpus = tmp_path / "c"
    q = _lines(tmp_path / "q.jsonl", [{"qid": "s1", "gold": {"paper_ids": ["g", "p"], "ext_ids": ["doi:10.1000/x"]}},
                                      {"qid": "s2", "gold": {"paper_ids": ["h"]}}])
    j = _lines(tmp_path / "j.jsonl", [])
    S.start(corpus, "need", CRIT, "s1")
    S.add_candidates(corpus, "s1", [{"paper_id": "g"}, {"paper_id": "p"}, {"paper_id": "n"}], source="search",
                     queries=["q"])
    S.add_candidates(corpus, "s1", [_x(1, {"doi": "10.1000/x"}, ("s2", "openalex")), {"paper_id": "p", "sources": ["s2"]}],
                     queries=["q"], kind="lookup")
    S.judge(corpus, "s1", [{"paper_id": k, "judgments": GOOD} for k in ("g", "p", "x:w000000000001")]
            + [{"paper_id": "n", "judgments": {"a": 0, "b": 0}}])
    res = AB.agent_score(queries_path=q, judgments_path=j, sessions_dir=corpus / "sessions")
    r = res["result"]
    s1 = r["per_query"][0]
    assert s1["by_source"] == {"local": 1, "external": 1, "both": 1} and s1["recall@50"] == 1.0
    assert s1["external_only_recall@50"] == pytest.approx(1 / 3)
    assert r["by_source"] == {"local": 1, "external": 1, "both": 1}
    assert r["external_only_recall@50"] == pytest.approx((1 / 3 + 0) / 2, abs=1e-6)  # s2 has no session: 0


def _arms(tmp_path, n, c_finds_ext=True, extra_c=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    qs = [{"qid": f"q{i:02d}", "gold": {"paper_ids": [f"g{i}"], "ext_ids": [f"arxiv:2501.{10000 + i}"]}}
          for i in range(n)]
    q = _lines(tmp_path / "q.jsonl", qs)
    j = _lines(tmp_path / "j.jsonl", [])
    pool = _lines(tmp_path / "pool.jsonl", [])
    for arm in ("B", "C"):
        corpus = tmp_path / arm
        for i in range(n):
            qid = f"q{i:02d}"
            S.start(corpus, "need", CRIT, qid)
            items = [{"paper_id": f"g{i}", "sources": ["search"]}] if arm == "C" or i < n // 2 else \
                [{"paper_id": f"o{i}", "sources": ["search"]}]
            S.add_candidates(corpus, qid, items, queries=["q"], kind="search")
            grades = [{"paper_id": items[0]["paper_id"], "judgments": GOOD if items[0]["paper_id"].startswith("g")
                       else {"a": 0, "b": 0}}]
            if arm == "C" and c_finds_ext:
                S.add_candidates(corpus, qid, [_x(i + 1, {"arxiv": f"2501.{10000 + i}"})], queries=["q"], kind="lookup")
                grades.append({"paper_id": f"x:w{i + 1:012x}", "judgments": GOOD})
            if arm == "C" and extra_c and i == 0:
                S.add_candidates(corpus, qid, [{"paper_id": "unpooled", "sources": ["s2"]}], queries=["q2"],
                                 kind="lookup")
                grades.append({"paper_id": "unpooled", "judgments": {"a": 1, "b": 0}})
            S.judge(corpus, qid, grades)
    return ["--sessions", tmp_path / "C" / "sessions", "--baseline-sessions", tmp_path / "B" / "sessions",
            "--queries", q, "--judgments", j, "--judged", pool]


def test_gate_x_not_decided_below_20(tmp_path):
    rc, o = _run("agent-score", *_arms(tmp_path, 19))
    g = o["gate"]
    assert rc == 0 and g["name"] == "G-AG-X" and g["decided"] is False and g["pass"] is False and g["n"] == 19
    assert o["warnings"] == ["G-AG-X not decided: 19 scored queries (< 20)"]
    rc, o = _run("agent-score", *_arms(tmp_path / "again", 19), "--gate")
    assert rc == 4 and o["error"]["code"] == "gate_not_decided"


def test_gate_x_passes_and_fails_at_20(tmp_path):
    args = _arms(tmp_path / "pass", 20)
    rc, o = _run("agent-score", *args)
    g = o["gate"]
    # B: half the queries find g_i (recall 1/2 each) -> 0.25; C: g_i and the arXiv token -> 1.0
    assert rc == 0 and g["pass"] is True and g["decided"] is True and g["recall_delta"] == pytest.approx(0.75)
    assert g["precision_delta"] == pytest.approx(0.1 - 0.025) and "warnings" not in o
    assert o["result"]["external_only_recall@50"] == pytest.approx(0.5)
    assert o["baseline"]["by_source"] == {"local": 10, "external": 0, "both": 0}
    rc, o = _run("agent-score", *args, "--gate")
    assert rc == 0
    same = _arms(tmp_path / "same", 20, c_finds_ext=False)
    # make arm C equal to arm B: score B against itself
    same[1] = same[3]
    rc, o = _run("agent-score", *same)
    assert rc == 0 and o["gate"]["pass"] is False and o["gate"]["recall_delta"] == 0
    assert o["warnings"][0].startswith("G-AG-X failed")
    rc, o = _run("agent-score", *same, "--gate")
    assert rc == 1 and "error" not in o


def test_gate_x_invalid_on_an_incomplete_pool_or_missing_session(tmp_path):
    args = _arms(tmp_path / "pool", 20, extra_c=True)
    rc, o = _run("agent-score", *args)
    assert rc == 0 and o["gate"]["invalid"] == "unjudged: B 0, C 1" and o["gate"]["decided"] is False
    assert o["warnings"] == ["G-AG-X invalid: unjudged: B 0, C 1"]
    rc, o = _run("agent-score", *args, "--gate")
    assert rc == 4 and o["error"]["code"] == "gate_invalid"
    args = _arms(tmp_path / "miss", 20)
    import shutil
    shutil.rmtree(tmp_path / "miss" / "B" / "sessions" / "q03")
    rc, o = _run("agent-score", *args, "--gate")
    assert rc == 4 and o["gate"]["invalid"] == "missing: B 1, C 0"


def test_gate_x_options_are_checked(bench, tmp_path):
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--baseline-sessions", bench["sessions"])
    assert rc == 2 and "--judged" in o["error"]["message"]
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--gate")
    assert rc == 2 and "--baseline-sessions" in o["error"]["message"]
    with redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
        main(["agent-score", "--sessions", str(bench["sessions"]), "--queries", str(bench["q"]), "--judgments",
              str(bench["j"]), "--baseline-run", str(bench["base"]), "--baseline-sessions", str(bench["sessions"])])


def test_g_ag_output_keys_unchanged(bench):
    weak = _complete_bench(bench)
    pool = bench["tmp"] / "pool.jsonl"
    pool.write_text("".join(json.dumps(x) + "\n" for x in [{"qid": "q1", "paper_id": "x1"},
                                                              {"qid": "q2", "paper_id": "h9"}]))
    rc, o = _run("agent-score", "--sessions", bench["sessions"], "--queries", bench["q"], "--judgments", bench["j"],
                 "--judged", pool, "--baseline-run", weak)
    assert set(o["gate"]) == {"name", "recall_delta", "precision_delta", "rule", "pass", "invalid"}
    assert o["gate"]["name"] == "G-AG" and "warnings" not in o


def test_alias_classes_a_perfect_system_scores_one(tmp_path):
    c, b = tmp_path / "C", tmp_path / "B"
    for d in (c, b):
        S.start(d, "need", CRIT, "q1")
    ext = {"work_id": "w00000000000a", "year": 2024, "ids": {"arxiv": "2401.00001", "doi": "10.1000/pub"}}
    S.add_candidates(c, "q1", [{"paper_id": "x:w00000000000a", "ext": ext, "sources": ["s2"]}], queries=["q"],
                     kind="lookup")
    S.judge(c, "q1", [{"paper_id": "x:w00000000000a", "judgments": GOOD}])
    S.add_candidates(b, "q1", [{"paper_id": "aaaaaaaaaaaaaaaa"}], source="search", queries=["q"])
    S.judge(b, "q1", [{"paper_id": "aaaaaaaaaaaaaaaa", "judgments": {"a": 0, "b": 0}}])
    q = _lines(tmp_path / "q.jsonl", [{"qid": "q1", "gold": {"paper_ids": [], "ext_ids": ["arxiv:2401.00001"]}}])
    j = _lines(tmp_path / "j.jsonl", [{"qid": "q1", "paper_id": "doi:10.1000/PUB", "relevant": True}])
    p = _lines(tmp_path / "p.jsonl", [{"qid": "q1", "paper_id": "aaaaaaaaaaaaaaaa"}])
    r = AB.agent_score(queries_path=q, judgments_path=j, sessions_dir=c / "sessions",
                       baseline_sessions_dir=b / "sessions", judged_path=p)
    row = r["result"]["per_query"][0]
    assert row["truth"] == 1 and row["recall@50"] == 1.0 and row["unjudged_all"] == 0  # one paper, two tokens
    assert r["gate"]["unit"] == "query" and r["gate"]["n_units"] == 1
    assert AB.alias_map({"q1": S.load(c, "q1")}) == {"arxiv:2401.00001": "arxiv:2401.00001",
                                                     "doi:10.1000/pub": "arxiv:2401.00001"}


def test_gate_x_invalid_when_arm_b_used_external_candidates(tmp_path):
    args = _arms(tmp_path / "ext", 20)
    corpus = tmp_path / "ext" / "B"
    S.add_candidates(corpus, "q05", [_x(99, {"arxiv": "2501.99999"})], queries=["q"], kind="lookup")
    S.judge(corpus, "q05", [{"paper_id": "x:w000000000063", "judgments": {"a": 0, "b": 0}}])
    rc, o = _run("agent-score", *args)
    assert rc == 0 and o["gate"]["invalid"] == "arm B used external candidates in 1 sessions (q05)"
    rc, o = _run("agent-score", *args, "--gate")
    assert rc == 4 and o["error"]["code"] == "gate_invalid"
