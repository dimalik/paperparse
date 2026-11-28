"""PKG-20261127-180: QS-Q — QASPER / QASA evidence mapped by token F1: an exact and a re-flowed
paragraph map, an unrelated one does not; float evidence maps to the table record."""

from __future__ import annotations

import sets_helpers as sh

from paperparse_ext.findbench import set_evidence as se
from paperparse_ext.findbench import sets_sources


def test_evidence_mapping_keeps_exact_and_reflowed_drops_unrelated(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    src = {"qasper": sets_sources.qasper(sh.FIXTURES), "qasa": sets_sources.qasa(sh.FIXTURES)}
    recs, st = se.build(c, src)
    by = {q["source"]["question_id"]: q for q in recs}
    assert set(by) == {"q-exact", "q-reflow", "q-float", "paper-003#1"}
    assert st["qasper"]["dropped_unmapped"] == 1 and st["qasper"]["dropped_no_evidence"] == 1
    assert st["qasper"]["paper_not_in_corpus"] == 1
    loaded = c.load([sh.pid(1)])[sh.pid(1)]["chunks"]
    kinds = {x["chunk_id"]: x["kind"] for x in loaded}
    assert by["q-exact"]["gold"]["chunk_ids"] == by["q-reflow"]["gold"]["chunk_ids"]
    assert kinds[by["q-exact"]["gold"]["chunk_ids"][0]] == "passage"
    assert 0.8 <= by["q-reflow"]["source"]["evidence_f1"][0] < 1.0
    assert by["q-float"]["target"] == "table" and kinds[by["q-float"]["gold"]["chunk_ids"][0]] == "table"
    assert by["paper-003#1"]["gold"]["paper_ids"] == [sh.pid(3)] and by["paper-003#1"]["source"]["family"] == "qasa"
    for q in recs:
        assert q["origin"] == "human" and q["type"] == "T2" and q["source"]["paper_ids"] == q["gold"]["paper_ids"]
    assert recs == se.build(c, src)[0]
    assert "p000-b006" in by["q-exact"]["gold"]["block_ids"]  # the parser block of para(1), chunker-independent
    assert by["q-exact"]["ease"]["containment"] > 0.5
    assert {tuple(q["scopes"]) for q in recs} == {("in_paper",)}  # the whole QASPER / QASA family
    assert by["q-exact"]["source"]["context_dependent"] is False  # information only
    assert st["negative_probe"]["false_maps"] == 0


def test_absent_sources_give_nothing(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    recs, st = se.build(c, {"qasper": sets_sources.qasper(tmp_path), "qasa": None})
    assert recs == [] and st["qasper"] == {"present": False}


def test_context_dependent_is_information_only():
    assert se.context_dependent("What dataset do they use?") and se.context_dependent("How big is the proposed model?")
    assert not se.context_dependent("How does widget latency grow with batch size?")
