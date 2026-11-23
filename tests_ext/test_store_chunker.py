import hashlib
import re

import pytest
from ext_factories import make_document

from paperparse.model import Block, Cell, InlineAnn, InlineMathInfo, Table
from paperparse_ext.store import (
    CHUNK_KINDS, ChunkConfig, ChunkOverride, ChunkSet, chunk_document,
)
from paperparse_ext.store.chunker import est_tokens, inline_latex_form

TITLE = "A Synthetic Study of Widget Alignment"


@pytest.fixture
def doc():
    return make_document(hard=True)


@pytest.fixture
def cs(doc) -> ChunkSet:
    return chunk_document(doc)


def _by_kind(cs, kind):
    return [c for c in cs.chunks if c.kind == kind]


def _obj(cs, object_id):
    (c,) = [c for c in cs.chunks if c.object_id == object_id]
    return c


def _passage_of(cs, section_id):
    ps = [c for c in cs.chunks if c.kind == "passage" and c.section_id == section_id]
    assert len(ps) == 1
    return ps[0]


def _add_block(doc, bid, page, text, section_id, role="paragraph"):
    tmpl = doc.blocks[0]
    b = Block(id=bid, page=page, bbox=(72.0, 700.0, 540.0, 740.0), role=role, text=text,
              raw_lines=[text], line_ids=[f"{bid}-l0"], line_starts=[0], font=tmpl.font,
              section_id=section_id, provenance=tmpl.provenance)
    doc.blocks.append(b)
    doc.blocks.sort(key=lambda x: x.id)
    return b


# ---------------------------------------------------------------- factory document

def test_kinds_and_ordinals(cs):
    kinds = [c.kind for c in cs.chunks]
    assert kinds == (["paper"] + ["insight"] * 2 + ["passage"] * 4 + ["table"]
                     + ["equation"] * 3 + ["figure", "citation_context"] + ["reference"] * 2)
    assert [c.ordinal for c in cs.chunks] == list(range(15))
    for k in CHUNK_KINDS:
        assert cs.stats[f"chunks_{k}"] == kinds.count(k)
    assert cs.stats["equations_skipped_no_latex"] == 0
    assert cs.stats["citations_skipped_unresolved"] == 0
    assert len({c.chunk_id for c in cs.chunks}) == 15
    assert all(len(c.chunk_id) == 24 for c in cs.chunks)


def test_paper_record(doc, cs):
    p = cs.paper
    assert p.paper_id == doc.source.sha256[:16]
    assert p.title == TITLE
    assert p.authors == ["Ada Example"]
    assert p.abstract == ("We study widget alignment. Our method improves accuracy on the "
                          "test set.")
    assert p.n_pages == 3 and p.model_tag == "qwen3.8-27b-q4kxl"
    pc = cs.chunks[0]
    assert pc.body == p.abstract and pc.header == TITLE
    assert pc.block_ids == ["p000-b002"] and pc.page_start == pc.page_end == 0
    assert all(c.paper_id == p.paper_id for c in cs.chunks)


def test_passages(doc, cs):
    ps = _by_kind(cs, "passage")
    assert [p.section_id for p in ps] == ["sec-0001", "sec-0002", "sec-0003", "sec-0005"]
    sec_of = {b.id: b.section_id for b in doc.blocks}
    for p in ps:
        assert {sec_of[b] for b in p.block_ids} == {p.section_id}
    p2 = _passage_of(cs, "sec-0002")
    assert p2.body == ("We define the alignment energy as follows.\n\n$$E = mc^2$$\n\n"
                       "The normaliser sums over all widgets.\n\n$$Z = \\sum_i x_i$$")
    assert p2.header == f"{TITLE} › 2 Method"
    assert p2.section_path == ["2 Method"]
    assert p2.block_ids == ["p001-b001", "p001-b002", "p001-b003", "p001-b004"]
    assert p2.page_start == p2.page_end == 1
    assert p2.bbox == doc.block("p001-b001").bbox
    assert p2.meta == {}
    assert _passage_of(cs, "sec-0005").header == f"{TITLE} › A Extra Derivation"


def test_table_chunk(cs):
    t = _obj(cs, "tbl-01")
    assert t.body == ("Table 1: Results on the test set.\n| Model | Accuracy | Speed |\n"
                      "| --- | --- | --- |\n| Base | 85.0 | 1.0 |\n| Ours | 91.2 | 0.9 |")
    assert t.header == f"{TITLE} › Table 1"
    assert t.needs_image_vector
    assert t.meta["ungrounded_cells"] == 1
    assert t.meta["n_rows"] == 3 and t.meta["n_cols"] == 3
    assert t.meta["flags"] == ["inconsistent", "ungrounded_cells:1"]
    assert t.block_ids == ["p001-b005", "p001-b006"]
    assert t.content_source == "local"


def test_equation_chunks(cs):
    e1, e2, e3 = (_obj(cs, i) for i in ("eq-001", "eq-002", "eq-003"))
    assert e1.body == ("We define the alignment energy as follows.\n$$E = mc^2$$ (1)\n"
                       "The normaliser sums over all widgets.")
    assert e1.header.endswith("› 2 Method › Eq. (1)")
    assert e1.meta == {"validated": True, "validation_score": 0.95, "number": "1"}
    assert e2.body.split("\n") == ["The normaliser sums over all widgets.",
                                   "$$Z = \\sum_i x_i$$"]
    assert e2.meta["validated"] is False
    assert e3.header.endswith("› A Extra Derivation › Equation")
    assert e3.block_ids == ["p002-b008"]


def test_citation_reference_figure(cs):
    (cc,) = _by_kind(cs, "citation_context")
    assert cc.body == "Widget alignment was introduced in prior work [1].\nCites: Prior Widget Work"
    assert cc.meta == {"ref_ids": ["ref-001"], "mention": "[1]"}
    assert cc.section_id == "sec-0001"
    r1 = _obj(cs, "ref-001")
    assert r1.body == "B. Sample. Prior Widget Work. Journal of Widgets. 2020"
    assert r1.header == f"{TITLE} › References"
    assert r1.meta == {"doi": None, "arxiv_id": None, "index": 0}
    f = _obj(cs, "fig-01")
    assert f.body == "Figure 1: Overview of the method."
    assert f.header == f"{TITLE} › Figure 1"
    assert f.needs_image_vector


def test_generated_flag(cs):
    for c in cs.chunks:
        assert c.generated is (c.kind == "insight")
    ins = _by_kind(cs, "insight")
    assert ins[0].header == f"{TITLE} › LLM summary"
    assert ins[0].meta == {"field": "tldr", "supported": True}
    assert ins[0].block_ids == ["p000-b002"]
    assert ins[1].meta["field"] == "results" and ins[1].block_ids == []


def test_edges(cs):
    assert [(e.ref_id, e.n_mentions) for e in cs.edges] == [("ref-001", 1), ("ref-002", 0)]
    assert cs.edges[0].title == "Prior Widget Work" and cs.edges[1].ref_index == 1


def test_text_embed_and_hash(cs):
    for c in cs.chunks:
        assert c.text_embed == c.header + "\n" + c.body
        assert c.text_sha256 == hashlib.sha256(c.text_embed.encode("utf-8")).hexdigest()
        assert c.n_tokens_est == -(-len(c.text_embed) // 4)


# ---------------------------------------------------------------- further cases

def test_determinism_and_no_mutation(doc):
    before = doc.model_copy(deep=True)
    a = chunk_document(doc)
    b = chunk_document(doc)
    assert a == b
    assert doc == before


def test_equation_override(doc):
    base = chunk_document(doc)
    ov = {"eq-002": ChunkOverride(value={"latex": "Z = \\sum_{i} x_i", "number": None},
                                  source="escalated:mock/mock-1")}
    got = chunk_document(doc, overrides=ov)
    assert [c.chunk_id for c in got.chunks] == [c.chunk_id for c in base.chunks]
    e2 = _obj(got, "eq-002")
    assert "$$Z = \\sum_{i} x_i$$" in e2.body
    assert e2.content_source == "escalated:mock/mock-1"
    p2 = _passage_of(got, "sec-0002")
    assert p2.body.endswith("$$Z = \\sum_{i} x_i$$")
    assert p2.meta == {"overridden_equations": ["eq-002"]}
    changed = {e2.chunk_id, p2.chunk_id}
    for b, g in zip(base.chunks, got.chunks):
        if g.chunk_id not in changed:
            assert b.model_dump_json() == g.model_dump_json()


def test_table_override(doc):
    cells = [{"r": 0, "c": 0, "rs": 1, "cs": 1, "text": "A"},
             {"r": 0, "c": 1, "rs": 1, "cs": 1, "text": "B"},
             {"r": 1, "c": 0, "rs": 1, "cs": 1, "text": "1"},
             {"r": 1, "c": 1, "rs": 1, "cs": 1, "text": "2"}]
    ov = {"tbl-01": ChunkOverride(value={"n_rows": 2, "n_cols": 2, "header_rows": 1,
                                         "cells": cells}, source="escalated:mock/mock-1")}
    t = _obj(chunk_document(doc, overrides=ov), "tbl-01")
    assert t.body == "Table 1: Results on the test set.\n| A | B |\n| --- | --- |\n| 1 | 2 |"
    assert t.content_source == "escalated:mock/mock-1"
    assert t.meta["ungrounded_cells"] == 0 and t.meta["n_rows"] == 2


def test_unknown_override_raises(doc):
    with pytest.raises(ValueError):
        chunk_document(doc, overrides={"eq-999": ChunkOverride(value={"latex": "x"},
                                                               source="escalated:m/m")})


def test_equation_without_latex_skipped(doc):
    doc.equations[2].latex = None
    cs = chunk_document(doc)
    assert all(c.object_id != "eq-003" for c in cs.chunks)
    assert cs.stats["equations_skipped_no_latex"] == 1
    assert cs.stats["chunks_equation"] == 2
    p5 = _passage_of(cs, "sec-0005")
    assert p5.block_ids == ["p002-b007"] and p5.body == "The bound follows directly."


def test_packing_small_max_tokens(doc):
    cs = chunk_document(doc, ChunkConfig(max_tokens=20))
    ps = [c for c in cs.chunks if c.kind == "passage" and c.section_id == "sec-0001"]
    assert [p.block_ids for p in ps] == [["p000-b004"], ["p000-b005"]]


def test_split_long_paragraph(doc):
    words = [f"word{i % 97}{'x' * (i % 7)}" for i in range(2000)]
    text = ""
    for i, w in enumerate(words):
        text += w + ("  " if i % 5 == 0 else " ")
        if len(text) >= 6000:
            break
    text = text[:6000].rstrip()
    doc.block("p002-b001").text = text
    cs = chunk_document(doc)
    ps = [c for c in cs.chunks if c.kind == "passage" and c.section_id == "sec-0003"]
    assert len(ps) > 1
    assert all(len(p.body) <= 1600 for p in ps)
    assert len({p.chunk_id for p in ps}) == len(ps)
    collapsed = re.sub(r"\s+", " ", text).strip()
    assert " ".join(p.body for p in ps) == collapsed
    words_in = set(collapsed.split())
    for p in ps:
        assert set(p.body.split()) <= words_in  # never split inside a word
        assert p.block_ids == ["p002-b001"]


def test_continues_to(doc):
    doc.block("p000-b004").continues_to = "p000-b005"
    cs = chunk_document(doc, ChunkConfig(max_tokens=20))
    ps = [c for c in cs.chunks if c.kind == "passage" and c.section_id == "sec-0001"]
    assert len(ps) == 1
    assert ps[0].block_ids == ["p000-b004", "p000-b005"]
    assert ps[0].body == doc.block("p000-b004").text + " " + doc.block("p000-b005").text


def _table(n_rows, n_cols, header_rows, cells):
    return Table(id="tbl-02", label=None, number=None, page=0, bbox=(0, 0, 0, 0),
                 caption_block_ids=[], caption_text="", body_block_ids=[], n_rows=n_rows,
                 n_cols=n_cols, header_rows=header_rows, cells=cells, structure_source="vlm")


def _cell(r, c, text, cs=1):
    return Cell(r=r, c=c, cs=cs, text=text, bbox=None)


def test_table_truncation_escape_span(doc):
    cells = [_cell(0, 0, "h|x"), _cell(0, 1, "h2")]
    cells += [_cell(r, 0, f"r{r}  a\nb") for r in range(1, 41)]
    cells += [_cell(1, 0, "span", cs=2), _cell(99, 0, "outside")]
    cells = [c for c in cells if not (c.r == 1 and c.text != "span")]
    doc.tables.append(_table(41, 2, 1, cells))
    t = _obj(chunk_document(doc, ChunkConfig(table_max_rows=30)), "tbl-02")
    lines = t.body.split("\n")
    assert lines[0] == "| h\\|x | h2 |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| span |  |"
    assert lines[3] == "| r2 a b |  |"
    assert len(lines) == 2 + 30 + 1
    assert lines[-1] == "… (10 more rows)"
    assert t.header == f"{TITLE} › Table" and t.bbox is None and t.section_id is None
    assert "outside" not in t.body


def test_no_insights_and_unresolved_citation(doc):
    doc.insights = None
    doc.citations.append(doc.citations[0].model_copy(
        update={"id": "cit-002", "resolved": False, "ref_ids": []}))
    cs = chunk_document(doc)
    assert cs.stats["chunks_insight"] == 0
    assert cs.stats["chunks_citation_context"] == 1
    assert cs.stats["citations_skipped_unresolved"] == 1
    assert [c.kind for c in cs.chunks][:2] == ["paper", "passage"]


def test_insert_paragraph_keeps_other_ids(doc):
    base = chunk_document(doc)
    _add_block(doc, "p000-b006", 0, "An inserted paragraph.", "sec-0001")
    doc.sections[1].block_ids.insert(0, "p000-b006")
    got = chunk_document(doc)
    base_ids = {c.chunk_id for c in base.chunks if c.section_id != "sec-0001"
                or c.kind != "passage"}
    got_ids = {c.chunk_id for c in got.chunks}
    assert base_ids <= got_ids
    for b in base.chunks:
        if b.kind != "passage":
            (g,) = [c for c in got.chunks if c.chunk_id == b.chunk_id]
            assert g.kind == b.kind


# ---------------------------------------------------------- PKG-129: inline LaTeX in text_embed

LATEX_INFO = InlineMathInfo(model="chandra-2", license_name="Test Licence",
                            license_url="https://example.org/licence", n_latex=10)


def _ann(text, frag, latex, kind="math"):
    s = text.index(frag)
    return InlineAnn(start=s, end=s + len(frag), kind=kind, latex=latex)


def _set_text(doc, bid, text, anns):
    b = doc.block(bid)
    b.text, b.raw_lines, b.anns = text, [text], list(anns)


def _latex_doc(*, info=LATEX_INFO):
    """The factory document with guard-style `math` annotations carrying `latex`."""
    doc = make_document(hard=True)
    doc.pipeline.inline_math = info
    t = "We study widget alignment in Rd. Our method improves accuracy on the test set."
    _set_text(doc, "p000-b002", t, [_ann(t, "Rd", "\\mathbb{R}^d")])
    # text appended after the citation mention, so its offsets stay valid
    t = ("Widget alignment was introduced in prior work [1]. Our main results are in Table 1. "
         "They hold across 5 seeds with loss L2.")
    _set_text(doc, "p000-b004", t, [_ann(t, "L2", "L_2")])
    doc.block("p000-b004").continues_to = "p000-b005"
    t = "The objective is defined in Eq. (1). It is minimised by gradient descent on bx."
    _set_text(doc, "p000-b005", t, [_ann(t, "bx", "\\hat{x}")])
    t = "We define the alignment energy of bx over P i as follows."
    _set_text(doc, "p001-b001", t, [
        _ann(t, "P i", "\\sum_i"),             # listed first, starts later: sorted by start
        _ann(t, "bx", "\\hat{x}"),
        _ann(t, "x over", "x"),                # overlaps the taken "bx": skipped
        _ann(t, "energy", None),               # math without latex: ignored
        _ann(t, "follows", "zz", kind="sup"),  # not a math annotation: ignored
    ])
    t = "The normaliser sums over all widgets wi."
    _set_text(doc, "p001-b003", t, [_ann(t, "wi", "w$"),         # not renderable
                                    _ann(t, "all", " all")])     # not renderable
    t = "Table 1: Results on the test set."
    _set_text(doc, "p001-b005", t, [_ann(t, "1", "1")])          # table caption: unchanged
    t = "Figure 1: Overview of the method."
    _set_text(doc, "p002-b002", t, [_ann(t, "1", "1")])          # figure caption: unchanged
    return doc


def _long_latex_doc():
    doc = _latex_doc()
    words = " ".join(f"word{i % 97}" for i in range(900))
    t = "Our model reaches a2 accuracy. " + words + " The baseline reaches b2."
    _set_text(doc, "p002-b001", t, [_ann(t, "a2", "a^2"), _ann(t, "b2", "b^2")])
    return doc


TEXT = ChunkConfig(inline_math="text")
# sha256 of `ChunkSet.model_dump_json()` from the pre-PKG-129 chunker (default config, and
# max_tokens=20), recorded before the change
PRE_PKG129_JSON_SHA = {
    ("factory", 400): "8722b3e55dcd10add3d7d8e4449f317ae6c5a78f8e624250b0725bfed1925118",
    ("factory", 20): "a69b9d4913773a74f64facf6497fca062cc5b2f0ef865dbaefd36952881d2005",
    ("latex", 400): "63ea3c4f980304911714c66b9dcf221a8f7307811e247edefaf2d12a31fce449",
    ("latex", 20): "7ff1191013e2a5c7f06bd065a93b42bcac222fbde2b6463428e43f1a84929204",
    ("long", 400): "c7eb838e73c9f15bac96a56bb8545090a81fc06502876d528bdbed21a3939b96",
}
_BUILD = {"factory": lambda: make_document(hard=True), "latex": _latex_doc,
          "long": _long_latex_doc}
LX = {"inline_latex": {"n": 1, "model": "chandra-2"}}


def _json_sha(cs):
    return hashlib.sha256(cs.model_dump_json().encode("utf-8")).hexdigest()


def _same_but_embed(a, b):
    assert len(a.chunks) == len(b.chunks)
    for x, y in zip(a.chunks, b.chunks):
        for f in ("chunk_id", "ordinal", "kind", "header", "body", "block_ids"):
            assert getattr(x, f) == getattr(y, f), f


def test_inline_math_default_is_latex():
    assert ChunkConfig().inline_math == "latex"
    with pytest.raises(ValueError):
        ChunkConfig(inline_math="unicode")


@pytest.mark.parametrize("name,max_tokens", sorted(PRE_PKG129_JSON_SHA))
def test_text_is_byte_identical_to_pre_pkg129(name, max_tokens):
    cs = chunk_document(_BUILD[name](), ChunkConfig(max_tokens=max_tokens, inline_math="text"))
    assert _json_sha(cs) == PRE_PKG129_JSON_SHA[(name, max_tokens)]
    assert not any(k.startswith("inline_latex") for k in cs.stats)


def test_latex_on_factory_document_changes_only_stats():
    a = chunk_document(make_document(hard=True), TEXT)
    b = chunk_document(make_document(hard=True))
    assert a.chunks == b.chunks and a.paper == b.paper and a.edges == b.edges
    assert b.stats == {**a.stats, "inline_latex_chunks": 0, "inline_latex_strings": 0,
                       "inline_latex_skipped_long": 0}


def test_latex_embed_forms():
    a = chunk_document(_latex_doc(), TEXT)
    b = chunk_document(_latex_doc())
    _same_but_embed(a, b)
    assert a.paper == b.paper and a.edges == b.edges
    p = _passage_of(b, "sec-0001")
    m = _passage_of(b, "sec-0002")
    expected = {
        b.chunks[0].chunk_id: (
            f"{TITLE}\nWe study widget alignment in $\\mathbb{{R}}^d$. Our method improves "
            "accuracy on the test set.", 1),
        # continuation join p000-b004 -> p000-b005, both forms built block by block
        p.chunk_id: (
            f"{TITLE} › 1 Introduction\nWidget alignment was introduced in prior work [1]. "
            "Our main results are in Table 1. They hold across 5 seeds with loss $L_2$. "
            "The objective is defined in Eq. (1). It is minimised by gradient descent on "
            "$\\hat{x}$.", 2),
        # two ranges in one block (listed out of order), an overlapping one skipped, a math
        # annotation without latex and a sup with latex ignored; unrenderable strings stay text
        m.chunk_id: (
            f"{TITLE} › 2 Method\nWe define the alignment energy of $\\hat{{x}}$ over "
            "$\\sum_i$ as follows.\n\n$$E = mc^2$$\n\nThe normaliser sums over all widgets wi."
            "\n\n$$Z = \\sum_i x_i$$", 2),
    }
    assert p.block_ids == ["p000-b004", "p000-b005"]
    for x, y in zip(a.chunks, b.chunks):
        if y.chunk_id in expected:
            text_embed, n = expected[y.chunk_id]
            assert y.text_embed == text_embed
            assert y.meta == {**x.meta, "inline_latex": {"n": n, "model": "chandra-2"}}
            assert y.text_sha256 == hashlib.sha256(text_embed.encode("utf-8")).hexdigest()
            assert y.n_tokens_est == -(-len(text_embed) // 4)
            assert x.text_embed == x.header + "\n" + x.body
        else:  # equation context, table / figure captions, citation sentence: unchanged
            assert x.model_dump_json() == y.model_dump_json()
    assert b.paper.abstract == ("We study widget alignment in Rd. Our method improves "
                                "accuracy on the test set.")
    assert b.stats == {**a.stats, "inline_latex_chunks": 3, "inline_latex_strings": 5,
                       "inline_latex_skipped_long": 0}


def test_latex_keeps_overridden_equation_meta():
    ov = {"eq-002": ChunkOverride(value={"latex": "Z = \\sum_{i} x_i"},
                                  source="escalated:mock/mock-1")}
    m = _passage_of(chunk_document(_latex_doc(), overrides=ov), "sec-0002")
    assert m.meta == {"overridden_equations": ["eq-002"],
                      "inline_latex": {"n": 2, "model": "chandra-2"}}
    assert m.text_embed.endswith("$$Z = \\sum_{i} x_i$$")


def test_latex_packing_is_decided_on_exact_text():
    a = chunk_document(_latex_doc(), ChunkConfig(max_tokens=20, inline_math="text"))
    b = chunk_document(_latex_doc(), ChunkConfig(max_tokens=20))
    _same_but_embed(a, b)
    assert [c.chunk_id for c in b.chunks if c.text_embed != c.header + "\n" + c.body]



def test_latex_hard_split_is_decided_on_exact_text():
    # pre-commit review, PKG-129 gap: a unit whose exact text is at hard_max_tokens and whose
    # LaTeX form is over it is not split, under either value
    doc = _latex_doc()
    exact = doc.block("p001-b001").text
    embed, n = inline_latex_form(exact, doc.block("p001-b001").anns)
    hard = est_tokens(exact)
    assert n == 2 and est_tokens(embed) > hard  # the precondition of the test
    a = chunk_document(_latex_doc(), ChunkConfig(hard_max_tokens=hard, inline_math="text"))
    b = chunk_document(_latex_doc(), ChunkConfig(hard_max_tokens=hard))
    _same_but_embed(a, b)
    (m,) = [c for c in b.chunks if "p001-b001" in c.block_ids]
    assert m.block_ids[0] == "p001-b001" and len(m.block_ids) > 1  # packed, not split off
    assert m.text_embed.startswith(m.header + "\n" + embed + "\n\n")
    assert m.meta["inline_latex"]["n"] == 2


@pytest.mark.parametrize("info", [
    None,
    LATEX_INFO.model_copy(update={"license_url": "  "}),
    LATEX_INFO.model_copy(update={"model": ""}),
])
def test_unattributed_document_gets_no_substitution(info):
    a = chunk_document(_latex_doc(info=info), TEXT)
    b = chunk_document(_latex_doc(info=info))
    assert a.chunks == b.chunks
    assert b.stats["inline_latex_chunks"] == b.stats["inline_latex_strings"] == 0


def test_unrenderable_latex_is_not_substituted():
    doc = _latex_doc()
    t = doc.block("p000-b002").text
    doc.block("p000-b002").anns = [_ann(t, "Rd", bad) for bad in
                                   ("", "R\\", "R`d", "R\nd", "R^d ", "R$d")]
    c = chunk_document(doc).chunks[0]
    assert c.text_embed == c.header + "\n" + c.body and c.meta == {}


def test_long_split_unit_keeps_exact_text():
    a = chunk_document(_long_latex_doc(), TEXT)
    b = chunk_document(_long_latex_doc())
    _same_but_embed(a, b)
    ps = [c for c in b.chunks if c.kind == "passage" and c.section_id == "sec-0003"]
    assert len(ps) > 1
    for c in ps:
        assert c.text_embed == c.header + "\n" + c.body and "inline_latex" not in c.meta
    assert b.stats["inline_latex_skipped_long"] == 2
    assert b.stats["inline_latex_strings"] == 5 and b.stats["inline_latex_chunks"] == 3


def test_inline_latex_form_pure():
    t = "a x2 b bx c"
    anns = [InlineAnn(start=7, end=9, kind="math", latex="\\hat{x}"),
            InlineAnn(start=2, end=4, kind="math", latex="x^2"),
            InlineAnn(start=3, end=8, kind="math", latex="q"),     # overlaps: skipped
            InlineAnn(start=9, end=99, kind="math", latex="r")]    # out of range: skipped
    assert inline_latex_form(t, anns) == ("a $x^2$ b $\\hat{x}$ c", 2)
    assert inline_latex_form(t, []) == (t, 0)
