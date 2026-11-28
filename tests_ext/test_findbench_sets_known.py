"""PKG-20261127-180: QS-K — known-item queries from arXiv titles."""

from __future__ import annotations

import sets_helpers as sh

from paperparse_ext.findbench import set_known


def test_known_items_title_gold_origin_and_seed(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    a = set_known.build(c, 20261127, 5)
    assert [q["qid"] for q in a] == [f"qsk-{i:04d}" for i in range(1, 6)]
    for q in a:
        pid = q["gold"]["paper_ids"][0]
        assert q["query"] == c.papers[pid]["title"] and q["origin"] == "human" and q["target"] == "paper"
        assert q["source"]["paper_ids"] == [pid] and q["exclude"] == {"paper_ids": [], "citing_paper_ids": []}
    assert a == set_known.build(c, 20261127, 5)
    assert [q["gold"] for q in a] != [q["gold"] for q in set_known.build(c, 1, 5)]
    assert len(set_known.build(c, 1, 1000)) == sh.N
