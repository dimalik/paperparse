"""PKG-20261127-180: QS-K — known-item queries from arXiv titles."""

from __future__ import annotations

import sets_helpers as sh

from paperparse_ext.findbench import set_known


def test_known_items_title_gold_origin_and_seed(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    a = set_known.build(c, 20261127, 5)
    from paperparse_ext.findbench.sets_common import make_qid
    assert [q["qid"] for q in a] == [make_qid("qsk", q["gold"]["paper_ids"][0]) for q in a]
    assert all(q["ease"]["title_share"] == 1.0 and q["gold"]["block_ids"] == [] for q in a)
    for q in a:
        pid = q["gold"]["paper_ids"][0]
        assert q["query"] == c.papers[pid]["title"] and q["origin"] == "human" and q["target"] == "paper"
        assert q["source"]["paper_ids"] == [pid] and q["exclude"] == {"paper_ids": [], "citing_paper_ids": []}
    assert a == set_known.build(c, 20261127, 5)
    assert [q["gold"] for q in a] != [q["gold"] for q in set_known.build(c, 1, 5)]
    assert len(set_known.build(c, 1, 1000)) == sh.N
