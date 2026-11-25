"""findbench metrics (PKG-152 notes 4/5): exact per-query scores on a hand-made fixture, number
matching, aggregation, paired bootstrap, kappa. Pure functions, no db, no network."""

from __future__ import annotations

import pytest

from paperparse_ext.findbench.metrics import (aggregate, cohen_kappa, compare, norm_text, overlap_band,
                                              primary_level, score_query, value_in)

Q1 = {"qid": "q1", "type": "T2", "target": "passage",
      "gold": {"paper_ids": ["P1"], "sections": [["P1", "s1"]], "chunk_ids": ["c1"]}}
Q2 = {"qid": "q2", "type": "T6", "target": "paper",
      "gold": {"paper_ids": ["P2"], "sections": [], "chunk_ids": ["c9"]}}
Q3 = {"qid": "q3", "type": "T3", "target": "result",
      "gold": {"paper_ids": ["P1"], "sections": [["P1", "s3"]], "chunk_ids": ["t1"], "values": ["74.3"]}}


def h(rank, cid, pid, sid=None, text=""):
    return {"rank": rank, "chunk_id": cid, "paper_id": pid, "section_id": sid, "kind": "passage",
            "object_id": None, "score": 1.0 / rank, "text": text}


# variant A
A1 = [h(1, "x1", "P1", "s1"), h(2, "c1", "P1", "s1"), h(3, "y", "P3", "s2")]
A2 = [h(1, "a", "P3"), h(2, "b", "P2"), h(3, "c", "P2"), h(4, "d", "P1")]
A3 = [h(1, "t1", "P1", "s3", text="Table 1: results (cut)")]
# variant B
B1 = [h(1, "y", "P3", "s2"), h(2, "z", "P3", "s2")]
B2 = [h(1, "b", "P2"), h(2, "a", "P3")]
B3 = [h(1, "u", "P1", "s9", text="we reach 74.3% on it"), h(2, "t1", "P1", "s3", text="Table 1")]
BODIES = {"t1": "| method | acc |\n| ours | **74.3** |", "u": "we reach 74.3% on it"}


def test_chunk_and_section_levels_exact():
    s = score_query(Q1, A1)
    assert s["level"] == "chunk"
    assert (s["chunk_hit@1"], s["chunk_hit@5"], s["chunk_mrr"]) == (0.0, 1.0, 0.5)
    assert (s["section_hit@1"], s["section_mrr"]) == (1.0, 1.0)
    assert (s["primary_hit@1"], s["primary_hit@5"], s["primary_mrr"]) == (0.0, 1.0, 0.5)
    # grades [1, 2, 0]; ideal from gold (c1: 2) and the list (x1: 1)
    assert s["ndcg@10"] == pytest.approx(0.7967075809905066, abs=1e-6)
    assert s["primary_ndcg@10"] == s["ndcg@10"]
    assert s["recall_deep"] == 1.0 and s["judged_hit@5"] == 1.0


def test_judged_grades_raise_and_enter_ideal():
    s = score_query(Q1, A1, {"y": 2})
    # grades [1, 2, 2]; ideal [2, 2, 1]
    assert s["ndcg@10"] == pytest.approx(0.8145672023038535, abs=1e-6)
    b = score_query(Q1, B1, {"y": 2})
    assert b["chunk_hit@5"] == 0.0 and b["section_hit@5"] == 0.0 and b["chunk_mrr"] == 0.0
    assert b["judged_hit@5"] == 1.0
    # grades [2, 0]; ideal [2 (c1), 2 (y)]
    assert b["ndcg@10"] == pytest.approx(0.6131471927654584, abs=1e-6)
    nb = score_query(Q1, B1)
    assert nb["judged_hit@5"] == 0.0 and nb["ndcg@10"] == 0.0 and nb["recall_deep"] == 0.0


def test_paper_collapse():
    s = score_query(Q2, A2)
    assert s["level"] == "paper"
    # collapsed: P3, P2, P1
    assert (s["paper_hit@1"], s["paper_hit@3"], s["paper_mrr"]) == (0.0, 1.0, 0.5)
    assert s["primary_ndcg@10"] == pytest.approx(0.6309297535714574, abs=1e-6)
    assert s["recall_deep"] == 1.0 and s["chunk_hit@25"] == 0.0
    b = score_query(Q2, B2)
    assert (b["primary_hit@1"], b["primary_mrr"], b["primary_ndcg@10"]) == (1.0, 1.0, 1.0)
    # a judged record lifts its paper's grade
    j = score_query(Q2, A2, {"a": 2})
    assert j["judged_hit@5"] == 1.0


def test_number_hit_shown_vs_body():
    a = score_query(Q3, A3, body_of=BODIES.get)
    assert a["chunk_hit@1"] == 1.0
    assert a["number_hit@5_shown"] == 0.0 and a["number_hit@5_body"] == 1.0
    b = score_query(Q3, B3, body_of=BODIES.get)
    assert b["number_hit@5_shown"] == 1.0 and b["number_hit@5_body"] == 1.0
    assert (b["chunk_hit@1"], b["chunk_hit@5"], b["chunk_mrr"]) == (0.0, 1.0, 0.5)
    assert "number_hit@5_shown" not in score_query(Q1, A1)


def test_primary_level_by_type_and_t8_target():
    assert primary_level({"type": "T5"}) == "section"
    assert primary_level({"type": "T6"}) == "paper"
    assert primary_level({"type": "T4"}) == "chunk"
    assert primary_level({"type": "T8", "target": "section"}) == "section"
    assert primary_level({"type": "T8", "target": "paper"}) == "paper"
    assert primary_level({"type": "T8", "target": "result"}) == "chunk"


@pytest.mark.parametrize("text", ["**74.3**", "74.3%", r"$\mathbf{74.3}$", r"\textbf{74.3} on X", "_74.3_",
                                  "| a | 74.3 |"])
def test_value_matches(text):
    assert value_in("74.3", text)


@pytest.mark.parametrize("text", ["174.3", "74.35", "0.74.3", "1,74.3"])
def test_value_does_not_match(text):
    assert not value_in("74.3", text)


def test_unicode_minus_and_norm_text():
    assert value_in("-0.912", "score −0.912 overall")
    assert norm_text(r"$\mathbf{\textbf{1}}$ 5% \bf x **y**") == "1 5  x y"


def test_aggregate_per_type_and_pooled():
    sa = [score_query(Q1, A1), score_query(Q2, A2), score_query(Q3, A3, body_of=BODIES.get)]
    agg = aggregate(sa)
    assert agg["pooled"]["n"] == 3 and agg["T2"]["n"] == 1
    assert agg["pooled"]["primary_hit@5"] == pytest.approx(1.0)
    assert agg["pooled"]["primary_hit@1"] == pytest.approx(1 / 3)
    assert agg["T3"]["number_hit@5_body"] == 1.0


def test_bootstrap_deterministic_and_zero_for_identical():
    a = {f"q{i}": {"m": float(i % 3) / 2} for i in range(30)}
    b = {f"q{i}": {"m": float(i % 2) / 2} for i in range(30)}
    c1, c2 = compare(a, b, "m"), compare(a, b, "m")
    assert c1 == c2 and c1["n"] == 30 and c1["lo"] <= c1["diff"] <= c1["hi"]
    z = compare(a, dict(a), "m")
    assert z["diff"] == 0.0 and z["lo"] == 0.0 and z["hi"] == 0.0 and not z["excludes_zero"]
    # only shared queries are compared
    part = {k: v for k, v in list(b.items())[:10]}
    assert compare(a, part, "m")["n"] == 10
    const = compare({"x": {"m": 1.0}, "y": {"m": 1.0}}, {"x": {"m": 0.5}, "y": {"m": 0.5}}, "m")
    assert const["diff"] == 0.5 and const["excludes_zero"]
    assert compare({}, b, "m")["n"] == 0


def test_kappa_and_bands():
    assert cohen_kappa([2, 0, 1, 0], [1, 0, 2, 0]) == 1.0
    assert cohen_kappa([2, 2, 0, 0], [0, 0, 2, 2]) == -1.0
    assert cohen_kappa([], []) is None
    assert [overlap_band(x) for x in (0.1, 0.2, 0.4, 0.41, None)] == ["<0.2", "0.2-0.4", "0.2-0.4", ">0.4", None]
