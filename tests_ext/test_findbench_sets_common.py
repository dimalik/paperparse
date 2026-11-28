"""PKG-20261127-180: shared helpers of the query sets — seeded orders, caps, files, the split by
source paper, the decision log, the blind-path guard."""

from __future__ import annotations

import json

import pytest

from paperparse_ext.findbench import sets_common as sc


def _q(qid, set_, papers, type_="T2"):
    return sc.make_record(qid=qid, set_=set_, type_=type_, target="passage", query=f"query {qid}", origin="llm",
                          source={"paper_ids": papers}, paper_ids=papers[:1])


def test_seeded_is_independent_of_input_order_and_seed_changes_it():
    items = [f"p{i}" for i in range(50)]
    a = sc.seeded(items, 1, "x")
    assert a == sc.seeded(list(reversed(items)), 1, "x")
    assert a != sc.seeded(items, 2, "x") and sorted(a) == sorted(items)


def test_stratified_interleaves_in_proportion_and_cap_per():
    items = [("a", i) for i in range(30)] + [("b", i) for i in range(10)]
    order = sc.stratified(items, 7, "s", group=lambda x: x[0], key=lambda x: f"{x[0]}{x[1]}")
    first8 = [g for g, _ in order[:8]]
    assert first8.count("a") == 6 and first8.count("b") == 2
    capped = sc.cap_per([("p1", 1), ("p1", 2), ("p1", 3), ("p1", 4), ("p2", 1)], lambda x: [x[0]], 3)
    assert capped == [("p1", 1), ("p1", 2), ("p1", 3), ("p2", 1)]


def test_write_set_is_canonical_and_refuses_duplicate_qids(tmp_path):
    recs = [_q("a-1", "qs-g", ["p1"]), _q("a-2", "qs-g", ["p2"])]
    d1 = sc.write_set(tmp_path / "x.jsonl", recs)
    b1 = (tmp_path / "x.jsonl").read_bytes()
    d2 = sc.write_set(tmp_path / "y.jsonl", json.loads(json.dumps(recs)))
    assert b1 == (tmp_path / "y.jsonl").read_bytes() and d1 == d2 and d1["n"] == 2
    assert sc.read_set(tmp_path / "x.jsonl") == recs
    with pytest.raises(ValueError, match="duplicate"):
        sc.write_set(tmp_path / "z.jsonl", recs + recs[:1])


def test_split_by_source_paper_is_deterministic_leak_free_and_holds_out_core():
    g = [_q(f"g{i}", "qs-g", [f"p{i % 20}"], type_="T2" if i % 2 else "T4") for i in range(80)]
    c = [_q(f"c{i}", "qs-c", [f"p{i}"], type_="T6") for i in range(20)]
    multi = [_q("m1", "qs-l", ["p3", "p17"], type_="T6")]  # joins p3 and p17
    core = [_q("k1", "core", ["p5"]), _q("k2", "core", ["p6"])]
    user = [sc.make_record(qid="u1", set_="qs-u", type_="T2", target="passage", query="mine", origin="human",
                           source={"paper_ids": []}, paper_ids=[])]
    sets = {"qs-g": g, "qs-c": c, "qs-l": multi, "core": core, "qs-u": user}
    s1 = sc.split_queries(sets, 20261127)
    s2 = sc.split_queries({k: list(reversed(v)) for k, v in reversed(list(sets.items()))}, 20261127)
    assert s1 == s2
    chk = sc.check_split(sets, s1)
    assert chk["papers_on_both_sides"] == 0 and chk["held_out_only_in_tuning"] == 0 and chk["unassigned"] == 0
    assert s1["papers"]["p5"] == s1["papers"]["p6"] == "held_out" and s1["queries"]["qs-u"]["u1"] == "held_out"
    assert s1["papers"]["p3"] == s1["papers"]["p17"]
    t = chk["per_set"]["qs-g"]
    assert abs(t["tuning"] - t["held_out"]) <= 12  # 4 queries per paper: close to 50 / 50
    # a hand-made leaking split is caught
    bad = json.loads(json.dumps(s1))
    bad["queries"]["qs-g"]["g0"] = "tuning" if s1["queries"]["qs-g"]["g0"] == "held_out" else "held_out"
    assert sc.check_split(sets, bad)["papers_on_both_sides"] == 1
    bad["queries"]["core"]["k1"] = "tuning"
    assert sc.check_split(sets, bad)["held_out_only_in_tuning"] == 1


def test_decision_log_skips_a_torn_line_and_keys_by_profile(tmp_path):
    p = tmp_path / "d.jsonl"
    log = sc.DecisionLog(p)
    log.put({"key": "a", "profile": "P1", "outcome": "accepted"})
    with open(p, "a") as f:
        f.write('{"key": "b", "prof')  # a torn append
    log2 = sc.DecisionLog(p)
    assert log2.get("a", "P1")["outcome"] == "accepted" and log2.get("a", "P2") is None and log2.get("b", "P1") is None
    log2.put({"key": "b", "profile": "P1", "outcome": "dropped"})
    assert [json.loads(x)["key"] for x in p.read_text().splitlines()] == ["a", "b"]


@pytest.mark.parametrize("path", ["/x/bench/gold_gen/q.jsonl", "/x/gold_shadow/a", "/w/folds/C/test.json",
                                  "/w/pkg114-work/folds/pairs.json", "/w/fold_c/x"])
def test_guard_refuses_blind_paths(path):
    with pytest.raises(sc.BlindPath):
        sc.guard_path(path)


def test_title_leak_and_overlap():
    assert sc.title_leak("Find the paper Attention Is All You Need, please", "Attention is all you need")
    assert not sc.title_leak("attention for translation", "Attention is all you need")
    assert sc.overlap("widget latency scheduler", "the widget scheduler latency") == 1.0
