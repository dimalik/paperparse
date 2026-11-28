"""PKG-20261127-183: the find-session file (schema, round trip, atomic concurrent writes), the verdict
rule and the stop rule. No search, no network."""

from __future__ import annotations

import json
import multiprocessing as mp
import threading

import pytest

from paperparse_ext.corpus import session as S

CRIT = [{"id": "topic", "text": "is about grammatical error correction", "must": True},
        {"id": "lang", "text": "evaluates on a language other than English", "must": True},
        {"id": "data", "text": "releases a dataset"}]


def _start(tmp_path, sid="s1", criteria=CRIT):
    return S.start(tmp_path, "GEC for non-English languages", criteria, sid)


def _items(*pids):
    return [{"paper_id": p, "rrf": 1.0 / (60 + i), "title": f"T {p}"} for i, p in enumerate(pids, 1)]


def test_round_trip_and_exact_field_set(tmp_path):
    res = _start(tmp_path)
    assert res["session"] == "s1" and (tmp_path / "sessions" / "s1" / "find.json").is_file()
    s = S.load(tmp_path, "s1")
    assert set(s) == {"schema", "need", "criteria", "rounds", "candidates", "stopped", "seeds_tried", "newer_tried",
                      "fetched"}
    assert s["newer_tried"] == [] and s["fetched"] == []
    assert s["schema"] == "paperparse-find-session/1" and s["stopped"] is None
    assert [set(c) for c in s["criteria"]] == [{"id", "text", "must"}] * 3 and s["criteria"][2]["must"] is False
    rec = S.add_candidates(tmp_path, "s1", _items("p1", "p2"), source="search", queries=["q one", "q two"])
    assert rec == {"round": 1, "new": ["p1", "p2"], "returned": ["p1", "p2"]}
    s = S.load(tmp_path, "s1")
    assert s["rounds"] == [{"n": 1, "kind": "search", "queries": ["q one", "q two"], "new_candidates": ["p1", "p2"],
                            "seeds": []}]
    c = s["candidates"]["p1"]
    assert set(c) == {"first_round", "sources", "rrf", "judgments", "verdict", "title"}
    assert c["first_round"] == 1 and c["sources"] == ["search"] and c["judgments"] == {} and c["verdict"] is None
    S.add_candidates(tmp_path, "s1", [{"paper_id": "p3", "linked_by": [{"seed": "p1", "direction": "cites"}]},
                                      {"paper_id": "p2", "linked_by": [{"seed": "p1", "direction": "cited-by"}]}],
                     source="expand", queries=[], seeds=["p1"])
    s = S.load(tmp_path, "s1")
    assert s["candidates"]["p3"]["sources"] == ["expand"] and s["candidates"]["p3"]["rrf"] is None
    assert s["candidates"]["p3"]["linked_by"] == [{"seed": "p1", "direction": "cites"}]
    assert s["candidates"]["p2"]["sources"] == ["search", "expand"] and s["candidates"]["p2"]["first_round"] == 1
    assert s["rounds"][1] == {"n": 2, "kind": "expand", "queries": [], "new_candidates": ["p3"], "seeds": ["p1"]}
    rec = S.add_candidates(tmp_path, "s1", [], source="expand", queries=[], seeds=["p2"])
    assert rec == {"round": None, "new": [], "returned": []} and len(S.load(tmp_path, "s1")["rounds"]) == 2
    rec = S.add_candidates(tmp_path, "s1", _items("p2"), source="search", queries=["again"])
    assert rec == {"round": None, "new": [], "returned": ["p2"]}  # re-shown, nothing new: no round
    s = S.load(tmp_path, "s1")
    assert len(s["rounds"]) == 2 and s["seeds_tried"] == ["p1", "p2"]
    assert json.loads((tmp_path / "sessions" / "s1" / "find.json").read_text()) == s
    assert not [p for p in (tmp_path / "sessions" / "s1").iterdir() if ".tmp-" in p.name]


def test_start_validation(tmp_path):
    with pytest.raises(S.BadInput) as e:
        S.start(tmp_path, "x", [{"text": "a"}], "a")
    assert e.value.extra["field"] == "criteria"  # no must
    with pytest.raises(S.BadInput) as e:
        S.start(tmp_path, "x", [{"text": f"c{i}", "must": True} for i in range(7)], "a")
    assert e.value.extra["field"] == "criteria"
    with pytest.raises(S.BadInput) as e:
        S.start(tmp_path, "x", [{"text": "a", "must": "yes"}], "a")
    assert e.value.extra["field"] == "criteria[0].must"
    with pytest.raises(S.BadInput) as e:
        S.start(tmp_path, "x", [{"id": "a", "text": "a", "must": True}, {"id": "a", "text": "b"}], "a")
    assert e.value.extra["field"] == "criteria[1].id"
    with pytest.raises(S.BadInput) as e:
        S.start(tmp_path, "", CRIT, "a")
    assert e.value.extra["field"] == "need"
    for bad in ("../evil", "ok\n", "-x", ".hidden", ""):
        with pytest.raises(S.BadInput):
            S.start(tmp_path, "x", CRIT, bad)
    with pytest.raises(S.BadInput) as e:
        S.start(tmp_path, "x", [{"id": "c1\n", "text": "a", "must": True}], "a")
    assert e.value.extra["field"] == "criteria[0].id"
    _start(tmp_path, "dup")
    with pytest.raises(S.SessionError) as e:
        _start(tmp_path, "dup")
    assert e.value.exit_code == 2
    with pytest.raises(S.SessionNotFound) as e:
        S.load(tmp_path, "nope")
    assert e.value.exit_code == 3 and not (tmp_path / "sessions" / "nope").exists()
    auto = S.start(tmp_path, "x", [{"text": "a", "must": True}, "a plain string criterion"])
    assert auto["session"].startswith("f-") and auto["criteria"][0]["id"] == "c1"


def _add_one(args):
    corpus, i = args
    S.add_candidates(corpus, "c", [{"paper_id": f"p{i:03d}"}], source="search", queries=[f"q{i}"])


def test_concurrent_writers_lose_nothing(tmp_path):
    _start(tmp_path, "c")
    ts = [threading.Thread(target=_add_one, args=((tmp_path, i),)) for i in range(20)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    ctx = mp.get_context("spawn")
    with ctx.Pool(4) as pool:
        pool.map(_add_one, [(tmp_path, i) for i in range(20, 40)])
    s = S.load(tmp_path, "c")
    assert len(s["candidates"]) == 40 and sorted(r["n"] for r in s["rounds"]) == list(range(1, 41))
    assert sorted(x for r in s["rounds"] for x in r["new_candidates"]) == [f"p{i:03d}" for i in range(40)]


@pytest.mark.parametrize("grades, want", [
    ({"topic": 2, "lang": 1, "data": 0}, "relevant"),       # musts ≥ 1, mean 1.0
    ({"topic": 1, "lang": 1, "data": 0}, "partial"),        # musts ≥ 1, mean 0.67
    ({"topic": 2, "lang": 0, "data": 2}, "partial"),        # a failed must: never relevant (mean 1.33)
    ({"topic": 0, "lang": 0, "data": 1}, "partial"),
    ({"topic": 0, "lang": 0, "data": 0}, "out"),
    ({"topic": 2, "lang": 2, "data": 2}, "relevant"),
])
def test_verdict_rule(grades, want):
    crit = S._check_criteria(CRIT)
    assert S.verdict(crit, grades) == want
    assert S.verdict(crit, {"topic": 2}) is None


def test_judge_records_and_validates(tmp_path):
    _start(tmp_path)
    S.add_candidates(tmp_path, "s1", _items("p1", "p2"), source="search", queries=["q"])
    got = S.judge(tmp_path, "s1", [{"paper_id": "p1", "judgments": {"topic": 2, "lang": 2, "data": 0}},
                                   {"paper_id": "p2", "judgments": {"topic": 2, "lang": 0, "data": 2}}])
    assert got == [{"paper_id": "p1", "verdict": "relevant", "mean": 1.3333},
                   {"paper_id": "p2", "verdict": "partial", "mean": 1.3333}]
    s = S.load(tmp_path, "s1")
    assert S.relevant(s) == ["p1"] and S.pending(s) == [] and S.judged(s) == ["p1", "p2"]
    bad = [
        ({"paper_id": "p1"}, "[0].judgments"),
        ([{"paper_id": "zz", "judgments": {}}], "[0].paper_id"),
        ([{"paper_id": "p1", "judgments": {"topic": 3, "lang": 1, "data": 1}}], "[0].judgments.topic"),
        ([{"paper_id": "p1", "judgments": {"topic": True, "lang": 1, "data": 1}}], "[0].judgments.topic"),
        ([{"paper_id": "p1", "judgments": {"topic": 1, "data": 1}}], "[0].judgments.lang"),
        ([{"paper_id": "p1", "judgments": {"topic": 1, "lang": 1, "data": 1, "x": 0}}], "[0].judgments.x"),
        ([{"paper_id": "p1", "judgments": {"topic": 1, "lang": 1, "data": 1}, "grade": 2}], "[0].grade"),
        ([], "input"),
    ]
    for rows, field in bad:
        with pytest.raises(S.BadInput) as e:
            S.judge(tmp_path, "s1", rows if isinstance(rows, list) else [rows])
        assert e.value.extra["field"] == field and e.value.exit_code == 2, (rows, e.value)
    assert S.load(tmp_path, "s1") == s  # a refused judgment changes nothing


def _judge_all(tmp_path, sid, pids, grades):
    S.judge(tmp_path, sid, [{"paper_id": p, "judgments": grades} for p in pids])


REL = {"topic": 2, "lang": 2, "data": 1}
OUT = {"topic": 0, "lang": 0, "data": 0}


def test_suggest_stop_last_round_without_relevant(tmp_path):
    _start(tmp_path)
    assert S.stop_state(S.load(tmp_path, "s1"))["suggest_stop"] is False  # nothing done yet
    S.add_candidates(tmp_path, "s1", _items("a", "b"), source="search", queries=["q"])
    assert S.stop_state(S.load(tmp_path, "s1"))["suggest_stop"] is False  # round 1 not judged yet
    _judge_all(tmp_path, "s1", ["a"], REL)
    _judge_all(tmp_path, "s1", ["b"], OUT)
    assert S.stop_state(S.load(tmp_path, "s1"))["suggest_stop"] is False  # round 1 found a relevant paper
    S.add_candidates(tmp_path, "s1", _items("c", "d"), source="expand", queries=[], seeds=["a"])
    _judge_all(tmp_path, "s1", ["c"], OUT)
    assert S.stop_state(S.load(tmp_path, "s1"))["suggest_stop"] is False  # d pending
    _judge_all(tmp_path, "s1", ["d"], {"topic": 1, "lang": 0, "data": 0})
    st = S.stop_state(S.load(tmp_path, "s1"))
    assert st == {"suggest_stop": True, "stop_reasons": ["last_round_no_relevant"], "last_round_complete": True}


def test_stop_rule_uses_the_last_round_with_new_candidates_and_waits_for_pending(tmp_path):
    _start(tmp_path)
    S.add_candidates(tmp_path, "s1", _items("a", "b"), source="search", queries=["q"])
    _judge_all(tmp_path, "s1", ["a"], REL)
    _judge_all(tmp_path, "s1", ["b"], OUT)
    # a search round that only re-shows nothing new does not decide: the last round with new candidates
    # (round 1) found a relevant paper
    S.add_candidates(tmp_path, "s1", [], source="search", queries=["nothing new"])
    st = S.stop_state(S.load(tmp_path, "s1"))
    assert st["suggest_stop"] is False and st["stop_reasons"] == []
    # anything pending (even from an older round) suppresses last_round_no_relevant
    S.add_candidates(tmp_path, "s1", _items("c"), source="search", queries=["q3"])
    S.add_candidates(tmp_path, "s1", _items("d"), source="search", queries=["q4"])
    _judge_all(tmp_path, "s1", ["d"], OUT)
    assert S.stop_state(S.load(tmp_path, "s1"))["stop_reasons"] == []  # c (round 3) pending
    _judge_all(tmp_path, "s1", ["c"], REL)
    assert S.stop_state(S.load(tmp_path, "s1"))["stop_reasons"] == ["last_round_no_relevant"]  # round 4: d out


def test_seeds_prefer_unexpanded_and_pending_view(tmp_path):
    _start(tmp_path)
    S.add_candidates(tmp_path, "s1", _items("a", "b", "c"), source="search", queries=["q"])
    _judge_all(tmp_path, "s1", ["a"], REL)
    _judge_all(tmp_path, "s1", ["b"], {"topic": 2, "lang": 2, "data": 2})
    s = S.load(tmp_path, "s1")
    assert S.choose_seeds(s) == ["b", "a"]
    S.add_candidates(tmp_path, "s1", [{"paper_id": "d", "title": "D", "linked_by": [{"seed": "b", "direction": "cites"}]}],
                     source="expand", queries=[], seeds=["b"])
    _judge_all(tmp_path, "s1", ["c"], REL)
    s = S.load(tmp_path, "s1")
    assert S.choose_seeds(s) == ["a", "c", "b"] and S.choose_seeds(s, 2) == ["a", "c"]  # b already expanded
    assert S.pending_view(s) == [{"paper_id": "d", "title": "D", "round": 2, "sources": ["expand"],
                                  "linked_by": [{"seed": "b", "direction": "cites"}]}]


def _broken(tmp_path, mutate):
    _start(tmp_path, "v")
    S.add_candidates(tmp_path, "v", _items("a", "b"), source="search", queries=["q"])
    _judge_all(tmp_path, "v", ["a"], REL)
    p = S.session_path(tmp_path, "v")
    s = json.loads(p.read_text())
    mutate(s)
    p.write_text(json.dumps(s))
    with pytest.raises(S.BadSession) as e:
        S.load(tmp_path, "v")
    assert e.value.exit_code == 2
    return e.value.extra["field"]


@pytest.mark.parametrize("mutate, field", [
    (lambda s: s.pop("need"), "need"),
    (lambda s: s.update(extra=1), "extra"),
    (lambda s: s.update(schema="x/1"), "schema"),
    (lambda s: s.update(criteria=[]), "criteria"),
    (lambda s: s["criteria"][0].update(must="yes"), "criteria[0].must"),
    (lambda s: s["rounds"][0].update(n=2), "rounds[0].n"),
    (lambda s: s["rounds"][0].update(seeds="a"), "rounds[0].seeds"),
    (lambda s: s.update(seeds_tried=[1]), "seeds_tried"),
    (lambda s: s["rounds"][0]["new_candidates"].append("zz"), "rounds[0].new_candidates"),
    (lambda s: s["candidates"]["a"].update(first_round=3), "candidates.a.first_round"),
    (lambda s: s["candidates"]["a"].update(verdict="maybe"), "candidates.a.verdict"),
    (lambda s: s["candidates"]["a"].update(verdict="out"), "candidates.a.verdict"),
    (lambda s: s["candidates"]["a"]["judgments"].update(topic=7), "candidates.a.judgments"),
    (lambda s: s["candidates"]["b"].update(sources=["web"]), "candidates.b.sources"),
    (lambda s: s["candidates"]["b"].update(rrf="x"), "candidates.b.rrf"),
    (lambda s: s.update(rounds={}), "rounds"),
])
def test_validate_names_the_broken_field(tmp_path, mutate, field):
    assert _broken(tmp_path, mutate) == field


def test_non_utf8_session_file(tmp_path):
    _start(tmp_path, "u")
    S.session_path(tmp_path, "u").write_bytes(b"\xff\xfe{")
    with pytest.raises(S.BadSession) as e:
        S.load(tmp_path, "u")
    assert e.value.extra["field"] == "file"


def test_suggest_stop_after_five_rounds(tmp_path):
    _start(tmp_path)
    for r in range(5):
        S.add_candidates(tmp_path, "s1", _items(f"r{r}"), source="search", queries=[f"q{r}"])
        _judge_all(tmp_path, "s1", [f"r{r}"], REL)
        st = S.stop_state(S.load(tmp_path, "s1"))
        assert st["suggest_stop"] is (r == 4) and st["stop_reasons"] == (["max_rounds"] if r == 4 else [])


def test_suggest_stop_after_150_judged(tmp_path):
    _start(tmp_path)
    pids = [f"p{i:03d}" for i in range(150)]
    S.add_candidates(tmp_path, "s1", _items(*pids), source="search", queries=["q"])
    S.add_candidates(tmp_path, "s1", _items("late"), source="search", queries=["q2"])
    _judge_all(tmp_path, "s1", pids[:149], REL)
    assert S.stop_state(S.load(tmp_path, "s1"))["suggest_stop"] is False
    _judge_all(tmp_path, "s1", pids[149:], REL)
    st = S.stop_state(S.load(tmp_path, "s1"))
    assert st["suggest_stop"] is True and st["stop_reasons"] == ["max_judged"]  # round 2 still pending


def test_judged_candidate_is_not_returned_again_by_add(tmp_path):
    _start(tmp_path)
    S.add_candidates(tmp_path, "s1", _items("a", "b"), source="search", queries=["q"])
    _judge_all(tmp_path, "s1", ["a"], REL)
    rec = S.add_candidates(tmp_path, "s1", _items("a", "b", "c"), source="search", queries=["q2"])
    assert rec == {"round": 2, "new": ["c"], "returned": ["b", "c"]}


def test_summary_and_report(tmp_path):
    _start(tmp_path)
    S.add_candidates(tmp_path, "s1", _items("a", "b", "c"), source="search", queries=["q"])
    _judge_all(tmp_path, "s1", ["a"], REL)
    _judge_all(tmp_path, "s1", ["b"], {"topic": 2, "lang": 1, "data": 0})
    _judge_all(tmp_path, "s1", ["c"], {"topic": 1, "lang": 0, "data": 0})
    S.add_candidates(tmp_path, "s1", [{"paper_id": "d", "linked_by": [{"seed": "a", "direction": "cites"}]}],
                     source="expand", queries=[], seeds=["a"])
    _judge_all(tmp_path, "s1", ["d"], REL)
    s = S.load(tmp_path, "s1")
    sm = S.summary(s, "s1")
    assert (sm["relevant"], sm["partial"], sm["out"], sm["pending"], sm["rounds"]) == (3, 1, 0, 0, 2)
    assert sm["suggest_stop"] is False
    S.mark_stopped(tmp_path, "s1")
    rep = S.report(S.load(tmp_path, "s1"), "s1")
    assert [r["paper_id"] for r in rep["relevant"]] == ["a", "d", "b"]  # mean 1.67, 1.67 (round 2), 1.0
    assert rep["relevant"][1]["found_by"] == {"round": 2, "sources": ["expand"],
                                              "linked_by": [{"seed": "a", "direction": "cites"}]}
    assert rep["relevant"][0]["found_by"]["queries"] == ["q"] and rep["relevant"][0]["grades"] == REL
    assert [r["paper_id"] for r in rep["partial"]] == ["c"]
    assert rep["rounds"] == [{"n": 1, "kind": "search", "queries": ["q"], "seeds": [], "new_candidates": 3,
                              "relevant": 2},
                             {"n": 2, "kind": "expand", "queries": [], "seeds": ["a"], "new_candidates": 1,
                              "relevant": 1}]
    assert rep["stopped"] == {"reasons": ["agent"], "round": 2, "judged": 4}
    S.add_candidates(tmp_path, "s1", _items("e"), source="search", queries=["again"])
    assert S.load(tmp_path, "s1")["stopped"] is None  # a new round re-opens the session


def test_files_without_seeds_are_migrated_on_read(tmp_path):
    from pathlib import Path

    src = Path(__file__).parent / "session_fixtures" / "find-no-seeds.json"  # the fold demo, before seeds
    raw = json.loads(src.read_text())
    assert "seeds_tried" not in raw and all("seeds" not in r for r in raw["rounds"])
    p = S.session_path(tmp_path, "old")
    p.parent.mkdir(parents=True)
    p.write_text(src.read_text())
    s = S.load(tmp_path, "old")
    assert s["seeds_tried"] == [] and [r["seeds"] for r in s["rounds"]] == [[], []]
    assert S.summary(s, "old")["relevant"] == 5
    S.add_candidates(tmp_path, "old", _items("newpaper"), source="search", queries=["q"])
    s2 = json.loads(p.read_text())  # the first write stores the migrated shape
    assert s2["seeds_tried"] == [] and [r["seeds"] for r in s2["rounds"]] == [[], [], []]


def test_dry_expansions_rotate_through_more_than_20_relevant(tmp_path):
    _start(tmp_path)
    pids = [f"r{i:02d}" for i in range(25)]
    S.add_candidates(tmp_path, "s1", _items(*pids), source="search", queries=["q"])
    _judge_all(tmp_path, "s1", pids, REL)
    first = S.choose_seeds(S.load(tmp_path, "s1"))
    assert len(first) == 20
    rec = S.add_candidates(tmp_path, "s1", [], source="expand", queries=[], seeds=first)  # a dry batch
    assert rec["round"] is None
    s = S.load(tmp_path, "s1")
    assert len(s["rounds"]) == 1 and s["seeds_tried"] == first
    second = S.choose_seeds(s)
    assert second[:5] == sorted(set(pids) - set(first), key=lambda p: S._rank_key(s, p))  # the untried 5 first
    assert len(second) == 20 and set(second[5:]) <= set(first)
    S.note_seeds(tmp_path, "s1", second[:5])  # e.g. a graph that knows none of them
    assert S.load(tmp_path, "s1")["seeds_tried"] == first + second[:5]


# --- PKG-20261128-187: external candidates, round kinds, migration -------------------------------

def _ext(i, ids=None):
    wid = f"w{i:012x}"
    return {"paper_id": f"x:{wid}", "title": f"External {i}", "ext": {"work_id": wid, "year": 2025, "ids": ids or {}}}


def test_pkg183_files_load_with_kind_newer_tried_fetched(tmp_path):
    from pathlib import Path

    src = Path(__file__).parent / "session_fixtures" / "find-no-seeds.json"
    p = S.session_path(tmp_path, "old183")
    p.parent.mkdir(parents=True)
    p.write_text(src.read_text())
    s = S.load(tmp_path, "old183")
    assert [r["kind"] for r in s["rounds"]] == ["search", "expand"]
    assert s["newer_tried"] == [] and s["fetched"] == []
    assert S.report(s, "old183")["rounds"][1]["kind"] == "expand"
    S.add_candidates(tmp_path, "old183", [_ext(1)], source="openalex", queries=["q"], kind="lookup")
    s2 = json.loads(p.read_text())
    assert [r["kind"] for r in s2["rounds"]] == ["search", "expand", "lookup"] and s2["fetched"] == []


def test_lookup_and_newer_rounds_do_not_count_for_max_rounds(tmp_path):
    _start(tmp_path)
    for r in range(5):
        kind = "lookup" if r % 2 == 0 else "newer"
        S.add_candidates(tmp_path, "s1", [{**_ext(r + 1), "sources": ["s2"]}], queries=[f"q{r}"] if kind == "lookup"
                         else [], seeds=[], kind=kind)
        _judge_all(tmp_path, "s1", [f"x:w{r + 1:012x}"], REL)
    st = S.stop_state(S.load(tmp_path, "s1"))
    assert st["suggest_stop"] is False and "max_rounds" not in st["stop_reasons"]
    S.add_candidates(tmp_path, "s1", _items("late"), source="search", queries=["q"])
    _judge_all(tmp_path, "s1", ["late"], {"topic": 0, "lang": 0, "data": 0})
    st = S.stop_state(S.load(tmp_path, "s1"))
    assert st["stop_reasons"] == ["last_round_no_relevant"]  # applies to every kind
    sm = S.summary(S.load(tmp_path, "s1"), "s1")
    assert sm["external"] == {"lookup_rounds": 3, "newer_rounds": 2, "fetched": 0}


@pytest.mark.parametrize("mutate, field", [
    (lambda s: s["candidates"]["a"].update(ext={"work_id": "w000000000001", "year": None, "ids": {}}),
     "candidates.a.ext"),
    (lambda s: s["candidates"]["x:w000000000001"].pop("ext"), "candidates.x:w000000000001.ext"),
    (lambda s: s["candidates"]["x:w000000000001"]["ext"].update(work_id="w000000000002"),
     "candidates.x:w000000000001.ext.work_id"),
    (lambda s: s["candidates"]["x:w000000000001"]["ext"].update(ids={"doi": 5}), "candidates.x:w000000000001.ext.ids"),
    (lambda s: s["rounds"][0].update(kind="web"), "rounds[0].kind"),
    (lambda s: s.update(fetched=["nope"]), "fetched"),
    (lambda s: s.update(newer_tried=[3]), "newer_tried"),
])
def test_validate_external_fields(tmp_path, mutate, field):
    _start(tmp_path, "v")
    S.add_candidates(tmp_path, "v", _items("a"), source="search", queries=["q"])
    S.add_candidates(tmp_path, "v", [{**_ext(1), "sources": ["openalex"]}], queries=["q"], kind="lookup")
    p = S.session_path(tmp_path, "v")
    s = json.loads(p.read_text())
    mutate(s)
    p.write_text(json.dumps(s))
    with pytest.raises(S.BadSession) as e:
        S.load(tmp_path, "v")
    assert e.value.extra["field"] == field


def test_add_candidates_external_items_and_report_ref(tmp_path):
    _start(tmp_path)
    with pytest.raises(ValueError):
        S.add_candidates(tmp_path, "s1", [{"paper_id": "x:w000000000001"}], source="s2", queries=["q"], kind="lookup")
    with pytest.raises(ValueError):
        S.add_candidates(tmp_path, "s1", [{"paper_id": "p", "sources": ["web"]}], queries=["q"], kind="lookup")
    one = _ext(1, {"doi": "10.1000/X", "s2": "a" * 40})
    S.add_candidates(tmp_path, "s1", [{**one, "sources": ["s2", "openalex"]}, {**_ext(2), "sources": ["s2"]}],
                     queries=["q"], kind="lookup")
    later = {**_ext(1, {"arxiv": "2501.00001"}), "sources": ["openalex"]}
    S.add_candidates(tmp_path, "s1", [later], queries=[], seeds=["x:w000000000001"], kind="newer")
    s = S.load(tmp_path, "s1")
    c = s["candidates"]["x:w000000000001"]
    assert c["sources"] == ["s2", "openalex"] and c["ext"]["ids"] == {"doi": "10.1000/X", "s2": "a" * 40,
                                                                      "arxiv": "2501.00001"}
    assert s["newer_tried"] == ["x:w000000000001"] and s["seeds_tried"] == []
    assert S.ext_ref("x:w000000000001", c) == "arxiv:2501.00001"
    assert S.ext_ref("x:w000000000002", s["candidates"]["x:w000000000002"]) == "x:w000000000002"
    _judge_all(tmp_path, "s1", ["x:w000000000001"], REL)
    rep = S.report(S.load(tmp_path, "s1"), "s1")
    row = rep["relevant"][0]
    assert row["ref"] == "arxiv:2501.00001" and row["ids"]["doi"] == "10.1000/X"
    assert [r["kind"] for r in rep["rounds"]] == ["lookup"]
    S.add_fetched(tmp_path, "s1", "x:w000000000001")
    with pytest.raises(S.BadInput):
        S.add_fetched(tmp_path, "s1", "x:w0000000000ff")
    assert S.load(tmp_path, "s1")["fetched"] == ["x:w000000000001"]
