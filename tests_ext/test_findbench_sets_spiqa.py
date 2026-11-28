"""PKG-20261127-180: QS-S — SPIQA test-A references mapped by caption similarity (≥ 0.85), kind
checked, unmatched dropped."""

from __future__ import annotations

import sets_helpers as sh

from paperparse_ext.findbench import set_spiqa, sets_sources


def test_spiqa_caption_mapping(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    rows = sets_sources.spiqa(sh.FIXTURES)
    assert {r["arxiv_id"] for r in rows} == {"2405.00002"}
    recs, st = set_spiqa.build(c, rows)
    assert sorted(q["target"] for q in recs) == ["figure", "table"]
    assert st["dropped_no_caption_match"] == 1 and st["dropped_kind_mismatch"] == 1
    loaded = {x["chunk_id"]: x for x in c.load([sh.pid(2)])[sh.pid(2)]["chunks"]}
    for q in recs:
        assert loaded[q["gold"]["chunk_ids"][0]]["kind"] == q["target"] and q["type"] == "T4"
        assert q["origin"] == "human" and q["gold"]["paper_ids"] == [sh.pid(2)]
    assert set_spiqa.build(c, None) == ([], {"present": False})
