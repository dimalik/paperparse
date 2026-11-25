"""PKG-20261124-148: chunk_paper on a synthetic paperparse-chandra/1 document."""

from __future__ import annotations

import copy
import sqlite3

import pytest

from corpus_helpers import TITLE, make_doc
from paperparse_ext.corpus.chunker import chunk_paper, est_tokens

FORBIDDEN = {"p000-b000", "p000-b006", "p001-b007", "p001-b010", "p000-b002", "p003-b001"}


def test_fts5_available():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")


@pytest.fixture(scope="module")
def out():
    return chunk_paper(make_doc())


def kind(out, k):
    return [c for c in out["chunks"] if c["kind"] == k]


def test_kinds_and_determinism(out):
    assert len(kind(out, "paper")) == 1
    for k in ("passage", "table", "equation", "figure"):
        assert kind(out, k), k
    assert chunk_paper(make_doc()) == out
    assert out["paper"]["paper_id"] == "abcdef0123456789"
    assert out["paper"]["parser_name"] == "paperparse-chandra" and out["paper"]["parser_version"] == "1.0.0"


def test_rejects_other_schema():
    d = make_doc()
    d["schema"] = "other/1"
    with pytest.raises(ValueError):
        chunk_paper(d)


def test_passages_single_section_and_clean(out):
    blocks = {b["id"]: b for b in make_doc()["blocks"]}
    body_text = "\n".join(c["body"] for c in kind(out, "passage"))
    for w in ("FURNITUREWORD", "MERGEDWORD", "CAPTIONWORD", "FIGCAPWORD", "AUTHORWORD", "REFWORD"):
        assert w not in body_text, w
    for c in kind(out, "passage"):
        assert not FORBIDDEN & set(c["block_ids"])
        secs = {c["section_id"]}
        assert len(secs) == 1
        # every block of the passage sits under the same last heading
        heads = set()
        for bid in c["block_ids"]:
            if bid not in blocks:  # footnotes
                continue
            heads.add(_last_heading(blocks, bid))
        assert len(heads) <= 1


def _last_heading(blocks, bid):
    flow = sorted((b for b in blocks.values() if b["order"] is not None), key=lambda b: b["order"])
    last = None
    for b in flow:
        if b["role"] == "heading":
            last = b["id"]
        if b["id"] == bid:
            return last


def test_subsection_path_and_header(out):
    p = next(c for c in kind(out, "passage") if "p001-b003" in c["block_ids"])
    assert p["section_path"] == ["3 Method", "3.1 Details"]
    assert p["header"] == f"{TITLE} › 3 Method › 3.1 Details"
    assert p["text_embed"].startswith(p["header"] + "\n")
    # an equation with LaTeX inside the run is written as $$...$$
    assert "$$E = m c^2$$" in p["body"]
    # "4 Long" after "3.1" closes both
    long = next(c for c in kind(out, "passage") if "LONGWORD" in c["body"])
    assert long["section_path"] == ["4 Long"]


def test_abstract_only_in_paper_record(out):
    paper = kind(out, "paper")[0]
    assert "ABSTRACTWORD" in paper["body"] and paper["header"] == TITLE
    assert out["paper"]["abstract"] == paper["body"]
    assert not any("ABSTRACTWORD" in c["body"] for c in kind(out, "passage"))


def test_abstract_fallback_heading():
    d = make_doc()
    for b in d["blocks"]:
        if b["role"] == "abstract":
            b["role"] = "paragraph"
    # insert an "Abstract" heading before it
    ab = next(b for b in d["blocks"] if b["id"] == "p000-b003")
    d["blocks"].insert(d["blocks"].index(ab), {**copy.deepcopy(ab), "id": "p000-b099", "role": "heading",
                                                "text": "Abstract", "md": "Abstract", "level": 2,
                                                "order": ab["order"] - 0.5})
    o = chunk_paper(d)
    assert "ABSTRACTWORD" in o["paper"]["abstract"]
    assert not any("ABSTRACTWORD" in c["body"] for c in o["chunks"] if c["kind"] == "passage")


def test_long_block_split_and_short_packed(out):
    longs = [c for c in kind(out, "passage") if "LONGWORD" in c["body"]]
    assert len(longs) >= 7
    assert all(est_tokens(c["body"]) <= 400 for c in longs)
    shorts = [c for c in kind(out, "passage") if c["section_path"] == ["5 Short"]]
    assert 1 < len(shorts) < 30
    assert all(est_tokens(c["body"]) <= 400 for c in shorts)
    assert sum(len(c["block_ids"]) for c in shorts) == 30


def test_table_rows(out):
    t = kind(out, "table")[0]
    data_rows = lambda s: [ln for ln in s.splitlines() if ln.startswith("| row")]
    assert len(data_rows(t["body"])) == 40
    assert len(data_rows(t["text_embed"])) == 30
    assert t["meta"] == {"n_rows_total": 40, "rows_truncated": True}
    assert "CAPTIONWORD" in t["body"] and t["header"].endswith(" › Table")
    assert t["object_id"] == "p001-b008"


def test_equation_record(out):
    eqs = kind(out, "equation")
    assert [e["object_id"] for e in eqs] == ["p001-b004"]  # the LaTeX-less one yields nothing
    assert "$$E = m c^2$$" in eqs[0]["body"]
    assert "The energy is defined as follows." in eqs[0]["body"]
    assert "Here m is mass" in eqs[0]["body"]


def test_figure_and_footnote_and_refs(out):
    f = kind(out, "figure")[0]
    assert f["body"].splitlines() == ["Figure 1: Widget FIGCAPWORD overview.", "(a) left",
                                      "A diagram of FIGALTWORD widgets."]
    assert f["meta"]["image"] == "figures/p001-b009.png"
    fn = [c for c in kind(out, "passage") if c["section_path"] == ["Footnotes"]]
    assert len(fn) == 1 and fn[0]["section_id"] is None and "FOOTWORD" in fn[0]["body"]
    assert out["references"][0]["ref_id"] == "r001"
    ords = [c["ordinal"] for c in kind(out, "passage")]
    assert ords == list(range(len(ords)))
    assert len({c["chunk_id"] for c in out["chunks"]}) == len(out["chunks"])
