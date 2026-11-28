"""PKG-20261127-180: shared helpers of the query sets — seeded orders, caps, files, the split by component
(source ∪ gold ∪ citing papers ∪ links; incremental), lexical-ease measures and the copy filter, the
decision log, the blind-path guard (real paths, symlinks), the cache digest memo."""

from __future__ import annotations

import json
import os

import pytest

from paperparse_ext.findbench import sets_common as sc


def _q(qid, set_, src, gold=None, type_="T2", citing=()):
    return sc.make_record(qid=qid, set_=set_, type_=type_, target="passage", query=f"query {qid}", origin="llm",
                          source={"paper_ids": list(src)}, paper_ids=list(gold if gold is not None else src[:1]),
                          exclude={"paper_ids": list(citing), "citing_paper_ids": list(citing)})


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
    d2 = sc.write_set(tmp_path / "y.jsonl", json.loads(json.dumps(recs)))
    assert (tmp_path / "x.jsonl").read_bytes() == (tmp_path / "y.jsonl").read_bytes() and d1 == d2
    assert sc.read_set(tmp_path / "x.jsonl") == recs
    with pytest.raises(ValueError, match="duplicate"):
        sc.write_set(tmp_path / "z.jsonl", recs + recs[:1])


def test_qids_hash_source_keys_and_query_sha_binds_gold():
    assert sc.make_qid("qsr", "chunk", 3, 1) == sc.make_qid("qsr", "chunk", 3, 1) != sc.make_qid("qsr", "chunk", 3, 2)
    a, b = _q("x", "qs-g", ["p1"]), _q("x", "qs-g", ["p1"], gold=["p2"])
    assert sc.query_sha256(a) != sc.query_sha256(b) and sc.query_sha256(a) == sc.query_sha256(json.loads(json.dumps(a)))


# --- split ---------------------------------------------------------------------------------------

def test_citation_gold_joins_the_unit_of_queries_about_it():
    """A cites B (query drawn from A, gold B); independent queries are drawn from B. All on one side."""
    cit = [_q("c1", "qs-c", ["A"], gold=["B"], type_="T6", citing=["A"])]
    gen = [_q(f"g{i}", "qs-g", ["B"]) for i in range(4)] + [_q(f"h{i}", "qs-g", [f"X{i}"]) for i in range(40)]
    sets = {"qs-c": cit, "qs-g": gen}
    sp = sc.split_queries(sets, 20261127)
    sides = {sp["queries"]["qs-c"]["c1"]} | {sp["queries"]["qs-g"][f"g{i}"] for i in range(4)}
    assert len(sides) == 1 and sp["papers"]["A"] == sp["papers"]["B"]
    chk = sc.check_split(sets, sp)
    assert chk["components_on_both_sides"] == 0 and chk["unassigned"] == 0
    # the old unit (source papers only) would put g0 on the other side: the checker catches that
    bad = json.loads(json.dumps(sp))
    bad["queries"]["qs-g"]["g0"] = "tuning" if bad["queries"]["qs-g"]["g0"] == "held_out" else "held_out"
    chk = sc.check_split(sets, bad)
    assert chk["components_on_both_sides"] == 1 and set(chk["examples"]) == {"A", "B"}
    # core gold B: the citation query and every query about B are held out
    sp2 = sc.split_queries({**sets, "core": [_q("k1", "core", ["A"], gold=["B"], type_="T6", citing=["A"])]}, 20261127)
    assert {sp2["queries"]["qs-g"][f"g{i}"] for i in range(4)} == {"held_out"}


def test_links_join_merge_candidates_and_equal_titles():
    sets = {"qs-g": [_q("a", "qs-g", ["P"]), _q("b", "qs-g", ["Q"])] + [_q(f"x{i}", "qs-g", [f"X{i}"]) for i in range(30)]}
    sp = sc.split_queries(sets, 1, links=[("P", "Q")])
    assert sp["queries"]["qs-g"]["a"] == sp["queries"]["qs-g"]["b"]
    bad = json.loads(json.dumps(sp))
    bad["queries"]["qs-g"]["a"] = "tuning" if sp["queries"]["qs-g"]["a"] == "held_out" else "held_out"
    assert sc.check_split(sets, bad, links=[("P", "Q")])["components_on_both_sides"] == 1
    assert sc.check_split(sets, bad)["components_on_both_sides"] == 0  # without the link: two units


def test_split_is_order_independent_balanced_and_reports_components():
    g = [_q(f"g{i}", "qs-g", [f"p{i % 20}"], type_="T2" if i % 2 else "T4") for i in range(80)]
    sets = {"qs-g": g, "core": [_q("k1", "core", ["p5"])],
            "qs-u": [sc.make_record(qid="u1", set_="qs-u", type_="T2", target="passage", query="mine", origin="human",
                                    source={"paper_ids": []}, paper_ids=[])]}
    s1 = sc.split_queries(sets, 20261127)
    assert s1 == sc.split_queries({k: list(reversed(v)) for k, v in reversed(list(sets.items()))}, 20261127)
    assert s1["queries"]["qs-u"]["u1"] == "held_out" and s1["papers"]["p5"] == "held_out"
    chk = sc.check_split(sets, s1)
    t = chk["per_set"]["qs-g"]
    assert abs(t["tuning"] - t["held_out"]) <= 8 and chk["held_out_only_in_tuning"] == 0
    assert s1["components"] == 20 and s1["largest_component_share"] == pytest.approx(5 / 81, abs=1e-3)
    missing = json.loads(json.dumps(s1))
    del missing["queries"]["qs-g"]["g3"]
    assert sc.check_split(sets, missing)["unassigned"] == 1


def test_extension_keeps_prior_sides_and_excludes_bridges():
    base = {"qs-g": [_q(f"g{i}", "qs-g", [f"p{i % 40}"]) for i in range(120)],
            "qs-c": [_q(f"c{i}", "qs-c", [f"p{i}"], type_="T6") for i in range(40)]}
    s1 = sc.split_queries(base, 20261127)
    tun = sorted(p for p, s in s1["papers"].items() if s == "tuning")
    hold = sorted(p for p, s in s1["papers"].items() if s == "held_out")
    ext = {**base, "qs-s": [_q(f"s{i}", "qs-s", [f"p{i}"], type_="T4") for i in range(0, 40, 3)]
           + [_q("new1", "qs-s", ["n1"], type_="T4"), _q("bridge", "qs-s", [tun[0], hold[0]], type_="T4")],
           "core": [_q("k1", "core", [tun[1]])]}
    s2 = sc.split_queries(ext, 20261127, prior=s1)
    assert all(s2["papers"][p] == s for p, s in s1["papers"].items())  # nothing moved
    assert s2["queries"]["qs-s"]["bridge"] == "excluded" and s2["queries"]["core"]["k1"] == "excluded"
    assert {e["qid"] for e in s2["excluded"]} == {"bridge", "k1"}
    assert s2["queries"]["qs-s"]["new1"] in ("tuning", "held_out")
    chk = sc.check_split(ext, s2)
    assert chk["components_on_both_sides"] == 0 and chk["excluded"] == 2 and chk["held_out_only_in_tuning"] == 0
    # without prior, adding sets may move papers; with prior it never does
    s3 = sc.split_queries(ext, 20261127, prior=s2)
    assert s3["papers"] == s2["papers"]


# --- ease and copying ----------------------------------------------------------------------------

LONG = ("The proposed scheduler partitions incoming widget requests into shards, assigns each shard to the least "
        "loaded worker, and rebalances whenever queue lengths diverge by more than a configurable margin. In our "
        "deployment on three clusters the rebalancing threshold was tuned on a held-out week of traffic, and the "
        "resulting latency distribution showed a markedly shorter tail than round-robin assignment. Memory "
        "pressure, garbage collection pauses and network jitter were logged separately so that their contribution "
        "to the tail could be attributed. Finally, an ablation removed the rebalancer entirely, which doubled the "
        "ninety-ninth percentile latency while leaving the median almost unchanged.")


def test_copy_filter_at_production_thresholds():
    verbatim = "the resulting latency distribution showed a markedly shorter tail than round-robin assignment"
    assert sc.overlap(verbatim, LONG) == 1.0 and sc.longest_ngram(verbatim, LONG) >= 12
    assert "copies a run" in sc.copy_reason(verbatim, LONG, "T2")
    short = "latency tail shorter than round-robin assignment"  # no long run, but all source words
    assert sc.longest_ngram(short, LONG) < sc.NGRAM_MAX and "reuses the text's words" in sc.copy_reason(short, LONG, "T2")
    para = "how does rebalancing work queues across workers affect the slowest requests?"
    assert sc.copy_reason(para, LONG, "T2") is None
    assert sc.copy_reason(short, LONG, "T1") is None  # keywords may reuse words
    e = sc.ease(para, LONG, "Tail-aware widget scheduling")
    assert set(e) == {"containment", "longest_ngram", "title_share"} and 0 <= e["containment"] <= 1


def test_title_leak_and_title_share():
    assert sc.title_leak("Find the paper Attention Is All You Need, please", "Attention is all you need")
    assert not sc.title_leak("attention for translation", "Attention is all you need")
    assert sc.title_share("papers about tail-aware widget scheduling", "Tail-aware widget scheduling") == 1.0


# --- log, guard, digest --------------------------------------------------------------------------

def test_decision_log_torn_line_profile_and_run_facts(tmp_path):
    p = tmp_path / "d.jsonl"
    log = sc.DecisionLog(p, require={"backend": "vllm", "vllm_version": "1.0"})
    log.put({"key": "a", "profile": "P1", "outcome": "accepted"})
    with open(p, "a") as f:
        f.write('{"key": "b", "prof')  # a torn append
    log2 = sc.DecisionLog(p, require={"backend": "vllm", "vllm_version": "1.0"})
    assert log2.get("a", "P1")["outcome"] == "accepted" and log2.get("a", "P2") is None and log2.get("b", "P1") is None
    log2.put({"key": "b", "profile": "P1", "outcome": "dropped"})
    assert [json.loads(x)["key"] for x in p.read_text().splitlines()] == ["a", "b"]
    assert sc.DecisionLog(p, require={"backend": "vllm", "vllm_version": "2.0"}).get("a", "P1") is None


@pytest.mark.parametrize("path", ["/x/bench/gold_gen/q.jsonl", "/x/bench/GOLD_SHADOW/a", "/w/folds/C/test.json",
                                  "/w/pkg114-work/folds/pairs.json", "/w/fold_c/x", "/w/fold C/x", "/w/folds/gen/x",
                                  "/w/folds/test"])
def test_guard_refuses_blind_components(path):
    with pytest.raises(sc.BlindPath):
        sc.guard_path(path)


def test_guard_refuses_relative_paths_and_symlink_aliases(tmp_path, monkeypatch):
    fake = tmp_path / "fake_blind" / "gold_shadow"  # a fake directory only: nothing real is ever opened
    fake.mkdir(parents=True)
    (fake / "x.jsonl").write_text('{"a": 1}\n')
    alias = tmp_path / "cache_alias"
    os.symlink(fake, alias)
    with pytest.raises(sc.BlindPath):
        sc.read_jsonl(alias / "x.jsonl")
    with pytest.raises(sc.BlindPath):
        sc.read_text(alias / "x.jsonl")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folds" / "C").mkdir(parents=True)
    with pytest.raises(sc.BlindPath):
        sc.guard_path("folds/C/test.json")
    with pytest.raises(sc.BlindPath):
        sc.guard_path("x/../folds/c/test.json")
    assert sc.guard_path("splits/gen/x.json") and sc.guard_path(tmp_path / "bench" / "sets" / "q.jsonl")


def test_dir_digest_memo_skips_unchanged_files(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    (d / "a").mkdir(parents=True)
    (d / "a" / "x.json").write_text("{}")
    (d / "a" / "y.png").write_bytes(b"img")
    memo = tmp_path / "memo.json"
    first = sc.dir_digest(d, suffixes=(".json",), memo=memo, write_memo=True)
    assert list(first) == ["a/x.json"]
    calls = []
    real = sc.file_sha256
    monkeypatch.setattr(sc, "file_sha256", lambda p: calls.append(p) or real(p))
    assert sc.dir_digest(d, suffixes=(".json",), memo=memo) == first and calls == []
    (d / "a" / "x.json").write_text('{"changed": 1}')
    assert sc.dir_digest(d, suffixes=(".json",), memo=memo) != first and len(calls) == 1
