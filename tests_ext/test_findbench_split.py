"""PKG-20261127-186: the tuning / held-out split (by connected unit, seed 20261127, G150 and QS-U held out)."""

from __future__ import annotations

import json
import random

from paperparse_ext.findbench import split as SP

TYPES = ("T1", "T2", "T3", "T5")


def _queries(n=400, seed=3):
    """``n`` queries over 4 sets × 4 types; up to 3 queries per source paper; G150 and QS-U queries."""
    rng = random.Random(seed)
    out = []
    sets = ("qs-g", "qs-q", "qs-c", "qs-r")
    for i in range(n):
        s = sets[i % 4]
        paper = f"P{s}{i // 3 % 70}"  # several queries per paper
        q = {"qid": f"{s}-{i:04d}", "set": s, "_sets": [s], "type": TYPES[(i // 4) % 4], "query": f"q {i}",
             "source": {"paper_ids": [paper]}, "gold": {"paper_ids": [paper]}}
        if rng.random() < 0.05:
            q["gold"]["paper_ids"].append(f"P{s}{rng.randrange(70)}")  # bridges two papers into one unit
        out.append(q)
    for i in range(30):
        out.append({"qid": f"core-{i}", "set": "qs-g", "_sets": ["qs-g", "core", "G-c"], "type": "T2",
                    "query": f"c {i}", "source": {"paper_ids": [f"PC{i}"]}, "gold": {"paper_ids": [f"PC{i}"]}})
    for i in range(10):
        out.append({"qid": f"user-{i}", "set": "qs-u", "_sets": ["qs-u"], "type": "T6", "query": f"u {i}",
                    "source": {"paper_ids": [f"PU{i}"]}, "gold": {"paper_ids": [f"PU{i}"]}})
    return out


INFO = {"sets": {"G-c": {"held_out_only": True}, "qs-g": {}, "qs-q": {}, "qs-c": {}, "qs-r": {}, "qs-u": {}}}


def _side(doc, qid):
    return SP.assign(doc, {"qid": qid})


def test_split_is_deterministic_by_unit_and_holds_out_g150_and_user_sets():
    qs = _queries()
    a = SP.split_of(qs, INFO)
    b = SP.split_of(list(reversed(qs)), INFO)
    assert a["queries"] == b["queries"] and a["sha256"] == b["sha256"]
    # one source paper never straddles the two sides
    by_paper: dict = {}
    for q in qs:
        s = _side(a, q["qid"])
        if s == "excluded":
            continue
        for p in q["source"]["paper_ids"] + q["gold"]["paper_ids"]:
            by_paper.setdefault(p, set()).add(s)
    assert all(len(v) == 1 for v in by_paper.values())
    assert all(_side(a, q["qid"]) == "held_out" for q in qs if q["qid"].startswith(("core-", "user-")))
    assert a["check"]["components_on_both_sides"] == 0 and a["check"]["held_out_only_in_tuning"] == 0
    # stratified: per set and type the tuning share is within 40-60 %
    judged = {k: v for k, v in a["strata"].items() if v["judged"]}
    assert len(judged) == 16 and all(v["in_band"] for v in judged.values()), a["strata"]
    # units are the bootstrap's resampling units: every query of a paper shares one
    assert a["units"]["qs-g-0000"] == a["units"]["qs-g-0212"]  # paper Pqs-g0 twice


def test_split_is_incremental_and_written_once(tmp_path):
    qs = _queries()
    doc = SP.build(tmp_path, queries=qs, info=INFO, links=[])
    p = tmp_path / SP.SPLIT_FILE
    assert p.is_file() and json.loads(p.read_text())["sha256"] == doc["sha256"]
    mtime = p.stat().st_mtime_ns
    again = SP.build(tmp_path, queries=qs, info=INFO, links=[])
    assert again["sha256"] == doc["sha256"] and p.stat().st_mtime_ns == mtime  # unchanged: not rewritten
    # a new query on an existing paper takes that paper's side; one bridging both sides is excluded
    t_paper = next(pp for pp, s in doc["papers"].items() if s == "tuning")
    h_paper = next(pp for pp, s in doc["papers"].items() if s == "held_out" and pp.startswith("Pqs"))
    new = qs + [{"qid": "qs-g-new1", "set": "qs-g", "_sets": ["qs-g"], "type": "T1", "query": "n1",
                 "source": {"paper_ids": [t_paper]}, "gold": {"paper_ids": [t_paper]}},
                {"qid": "qs-g-new2", "set": "qs-g", "_sets": ["qs-g"], "type": "T1", "query": "n2",
                 "source": {"paper_ids": [t_paper]}, "gold": {"paper_ids": [h_paper]}}]
    d2 = SP.build(tmp_path, queries=new, info=INFO, links=[])
    assert _side(d2, "qs-g-new1") == "tuning" and _side(d2, "qs-g-new2") == "excluded"
    assert all(_side(d2, q["qid"]) == _side(doc, q["qid"]) for q in qs)  # nobody re-sided


def test_writing_split_json_leaves_benchsets_current_and_an_unchanged_split_is_a_no_op(tmp_path_factory, tmp_path):
    """Orchestrator ruling 2026-11-28: split.json has one writer (findbench.split); benchsets reads it as
    information only, never as an input."""
    from bench_helpers import bench_index, copy

    from paperparse_ext.index.layout import Layout, read_config
    from paperparse_ext.index.stages import stage_current
    idx = copy(bench_index(tmp_path_factory), tmp_path / "idx")

    def current():
        return stage_current(Layout(idx), read_config(idx), "benchsets")

    assert current() == (True, "")
    doc = SP.build(idx)
    p = idx / SP.SPLIT_FILE
    assert p.is_file() and current() == (True, "")
    before = (p.stat().st_mtime_ns, p.read_bytes())
    again = SP.build(idx)
    assert again["sha256"] == doc["sha256"] and (p.stat().st_mtime_ns, p.read_bytes()) == before
    assert current() == (True, "")
