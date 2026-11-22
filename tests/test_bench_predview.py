"""Tests for paperparse.bench.predview."""

from __future__ import annotations

import random

from test_bench_score import mk_doc, sec, table, cell, figure

from paperparse.bench.predview import (
    PredView, fuzzy_find_ends, lenient_eq, norm_label, norm_url,
)
from paperparse.model import CitationMention, Link


def test_flow_squash_concatenates_in_order_without_separator():
    doc = mk_doc([("Second  block.", "paragraph", 1), ("First block", "paragraph", 0),
                  ("Header", "page_header", None)])
    v = PredView(doc)
    assert [b.id for b in v.flow] == ["p000-b001", "p000-b000"]
    assert v.flow_squash == "firstblocksecondblock."


def test_find_maps_back_to_block_offsets():
    doc = mk_doc([("Intro: the model is", "paragraph", 0), ("very good indeed.", "paragraph", 1)])
    v = PredView(doc)
    hits = v.find("model is very good")
    assert len(hits) == 1
    h = hits[0]
    assert h.block_id == "p000-b000" and h.block_offset == doc.blocks[0].text.index("model")
    assert h.end_block_id == "p000-b001" and h.end_offset == len("very good")
    assert v.flow_squash[h.flow_offset:].startswith("modelisverygood")


def test_find_multiple_and_empty():
    v = PredView(mk_doc([("ab ab", "paragraph", 0)]))
    assert [h.block_offset for h in v.find("ab")] == [0, 3]
    assert v.find("") == []
    assert v.find("zz") == []


def test_find_handles_ligatures_and_dashes():
    v = PredView(mk_doc([("The ﬁnal result—good", "paragraph", 0)]))
    hits = v.find("final result - good")
    assert len(hits) == 1 and hits[0].block_offset == 4


def test_block_section_titles_with_ancestors():
    doc = mk_doc([("Some text", "paragraph", 0)],
                 sections=[sec("s1", "Method"), sec("s2", "Data", 2, parent="s1",
                                                    block_ids=["p000-b000"])])
    v = PredView(doc)
    assert v.block_section_titles("p000-b000") == ["Data", "Method"]
    assert v.block_section_titles("nope") == []


def test_tables_figures_citations_urls_indexed():
    doc = mk_doc(
        [("t", "paragraph", 0)],
        tables=[table("TABLE 2.", [cell(0, 0, "x")], 1, 1)],
        figures=[figure("Fig. 3", 0, "cap")],
        citations=[CitationMention(id=f"c{i}", block_id="p000-b000", start=s, end=s + 1,
                                   text="x", style="numeric", ref_ids=[],
                                   source="marker_match", resolved=False)
                   for i, s in enumerate([9, 2])],
        links=[Link(url="HTTPS://www.example.com/a/", page=0, bbox=None, block_id=None,
                    start=None, end=None, source="text")])
    v = PredView(doc)
    assert "table 2" in v.tables and "figure 3" in v.figures
    assert [c.start for c in v.citations["p000-b000"]] == [2, 9]
    assert v.urls == {"example.com/a"}


def test_norm_helpers():
    assert norm_label("Table 2:") == "table 2"
    assert norm_label("Tab. 2") == "table 2"
    assert norm_label("Figure2") == "figure 2"
    assert norm_label("FIG. 10.") == "figure 10"
    assert norm_url("http://www.Foo.org/x).") == "foo.org/x"
    assert norm_url("github.com/a/b") == "github.com/a/b"
    assert lenient_eq("“Quoted” — text", '"quoted" - TEXT')
    assert not lenient_eq(None, "x")


def test_has_usable_bboxes():
    zero = mk_doc([{"text": "a", "role": "paragraph", "order": 0, "bbox": (0, 0, 0, 0)}])
    assert PredView(zero).has_usable_bboxes() is False
    assert PredView(mk_doc([("a", "paragraph", 0)])).has_usable_bboxes() is True


def _brute(p: str, t: str) -> list[int]:
    col = list(range(len(p) + 1))
    out = []
    for ch in t:
        new = [0]
        for i in range(1, len(p) + 1):
            new.append(min(col[i] + 1, new[i - 1] + 1, col[i - 1] + (p[i - 1] != ch)))
        col = new
        out.append(col[-1])
    return out


def test_fuzzy_find_matches_bruteforce():
    rng = random.Random(7)
    for _ in range(400):
        p = "".join(rng.choice("abc") for _ in range(rng.randint(1, 80)))
        t = "".join(rng.choice("abc") for _ in range(rng.randint(0, 100)))
        k = rng.randint(0, 4)
        d = _brute(p, t)
        best, ends = fuzzy_find_ends(p, t, k)
        assert ends == [j + 1 for j, x in enumerate(d) if x <= k]
        assert best == min(d + [len(p)])


def test_find_fuzzy_hits():
    v = PredView(mk_doc([("the transformer architecture", "paragraph", 0)]))
    dist, hits = v.find_fuzzy("transfromer", 2)
    assert dist == 2 and hits and hits[0].block_id == "p000-b000"
    dist, hits = v.find_fuzzy("transformer", 2)
    assert dist == 0 and len(hits) == 1
