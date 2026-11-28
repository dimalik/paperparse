"""PKG-20261127-180: LitSearch — title-key mapping (precision first), QS-L / QS-L (any) / QS-L′, the
corpus export, counts by LitSearch's categories; the loader names a missing field."""

from __future__ import annotations

import gzip
import json

import pytest
import sets_helpers as sh

from paperparse_ext.findbench import set_litsearch as sl
from paperparse_ext.findbench import sets_sources
from paperparse_ext.findbench.sets_common import SourceFormatError


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    data = sets_sources.litsearch(sh.FIXTURES)
    return c, data, sl.build(c, data)


def test_mapping_case_punctuation_ambiguity_and_abstract_guard(built):
    c, data, _ = built
    m, counts = sl.map_corpus(c, data["corpus"])
    assert m[101] == sh.pid(1)  # differs only in case and punctuation
    assert m[102] == sh.pid(2)
    assert 103 not in m  # two index papers share the key
    assert 104 not in m and 105 not in m  # two LitSearch papers share the key
    assert 107 not in m and counts["abstract_disagree"] == 1  # same title, unrelated abstract: refused
    assert counts["ambiguous"] == 3 and counts["not_in_corpus"] == 1 and counts["mapped"] == 2


def test_qs_l_only_fully_mapped_queries(built):
    _, data, (sets, stats, export) = built
    from paperparse_ext.findbench.sets_common import make_qid
    rows = data["queries"]
    assert [q["source"]["litsearch_row"] for q in sets["qs-l"]] == [0, 1]
    assert [q["qid"] for q in sets["qs-l"]] == [make_qid("qsl", r["query"], tuple(sorted(r["corpusids"]))) for r in rows[:2]]
    assert sorted(q["source"]["litsearch_row"] for q in sets["qs-l-any"]) == [0, 1, 2]
    q2 = next(q for q in sets["qs-l-any"] if q["source"]["litsearch_row"] == 2)
    assert q2["gold"]["paper_ids"] == [sh.pid(2)] and q2["source"]["n_gold_total"] == 2
    for q in sets["qs-l"]:
        assert q["origin"] == "human" and q["target"] == "paper" and q["source"]["paper_ids"] == q["gold"]["paper_ids"]
    assert stats["by_category"]["qs-l"]["query_set"] == {"inline_acl": 1, "manual_acl": 1}
    assert len(sets["qs-l-prime"]) == len(data["queries"])  # published unchanged, nothing dropped
    assert [q["query"] for q in sets["qs-l-prime"]] == [r["query"] for r in data["queries"]]
    assert sets == sl.build(built[0], data)[0]


def test_corpus_export_is_chunk_shard_shaped_and_deterministic(built, tmp_path):
    _, data, (sets, _, export) = built
    a = sl.export_corpus(export, tmp_path / "a")
    b = sl.export_corpus(sl.export_lines(data["corpus"]), tmp_path / "b")
    assert a == b and list(a) == ["shard-0000.jsonl.gz"]
    lines = [json.loads(x) for x in gzip.open(tmp_path / "a" / "shard-0000.jsonl.gz", "rt")]
    assert len(lines) == len(data["corpus"])
    ch = lines[0]["chunks"][0]
    assert ch["kind"] == "paper" and ch["paper_id"] == lines[0]["paper"]["paper_id"] and len(ch["chunk_id"]) == 24
    gold = {x for q in sets["qs-l-prime"] for x in q["gold"]["chunk_ids"]}
    assert gold <= {ln["chunks"][0]["chunk_id"] for ln in lines}


def test_missing_field_is_named(tmp_path):
    d = tmp_path / "litsearch"
    d.mkdir()
    (d / "query.jsonl").write_text(json.dumps({"query": "x"}) + "\n")
    (d / "corpus_clean.jsonl").write_text(json.dumps({"corpusid": 1, "title": "t", "abstract": "a"}) + "\n")
    with pytest.raises(SourceFormatError, match="corpusids"):
        sets_sources.litsearch(tmp_path)
    assert sets_sources.litsearch(tmp_path / "nothing") is None
