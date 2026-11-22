"""Tests for paperparse.bench.score: one passing and one failing case per test type."""

from __future__ import annotations

import json
from typing import Any

import pytest

from paperparse.bench.predview import PredView
from paperparse.bench.schema import TEST_TYPES, BenchTest
from paperparse.bench.score import latex_sim, latex_tokens, main, score_document, score_test
from paperparse.model import (
    Author, Block, Cell, CitationMention, Document, Equation, Figure, FontSummary, Footnote,
    Link, Metadata, PipelineInfo, Provenance, RefFields, Reference, Resource, Section,
    Site, SourceInfo, Table,
)

# ---------------------------------------------------------------- helpers


def mk_doc(blocks: list[Any] = (), **kw: Any) -> Document:
    """Build a small Document.

    `blocks`: tuples ``(text, role, order)`` or dicts with Block fields (``text``,
    ``role``, ``order`` plus optional ``page``, ``bbox``, ``id``, ``section_id``).
    Blocks get ids ``p{page:03d}-b{i:03d}`` and stacked non-zero bboxes by default.
    Other keyword args are Document fields (lists of model objects) or
    ``llm_stats`` (PipelineInfo.llm_stats).
    """
    bl: list[Block] = []
    for i, b in enumerate(blocks):
        d = dict(zip(("text", "role", "order"), b)) if isinstance(b, tuple) else dict(b)
        page = d.pop("page", 0)
        bl.append(Block(
            id=d.pop("id", f"p{page:03d}-b{i:03d}"), page=page,
            bbox=d.pop("bbox", (50.0, 50.0 + 30 * i, 300.0, 70.0 + 30 * i)),
            text=d["text"], role=d.get("role", "paragraph"), order=d.get("order"),
            raw_lines=[d["text"]], line_ids=[f"p{page:03d}-l{i:04d}"], line_starts=[0],
            font=FontSummary(name="Times", size=10.0, bold=False, italic=False),
            provenance=Provenance(source="text_layer", verified=d.get("verified", False)),
            section_id=d.get("section_id"),
        ))
    llm_stats = kw.pop("llm_stats", {})
    doc = Document.empty(
        SourceInfo(path="x.pdf", sha256="0" * 64, n_pages=1, pdf_metadata={},
                   has_text_layer=True),
        PipelineInfo(version="test", model_tag=None, config_hash="h", prompt_versions={},
                     stage_methods={}, llm_stats=llm_stats),
    )
    return doc.model_copy(update={"blocks": bl, **kw})


def T(type: str, page: int | None = None, verified: bool = False, max_diffs: int = 0,
      tags: list[str] = (), paper_id: str = "p1", **params: Any) -> BenchTest:
    if type == "region_not_flow" and page is not None:
        params = {"page": page, **params}  # region_not_flow carries its page in params
    return BenchTest.make(type, params, paper_id=paper_id, pdf_id="arxiv", page=page,
                          verified=verified, max_diffs=max_diffs, tags=tags)


def run(t: BenchTest, doc: Document):
    return score_test(t, PredView(doc))


def sec(id: str, title: str, level: int = 1, number: str | None = None,
        parent: str | None = None, block_ids: list[str] = (), heading: str | None = None
        ) -> Section:
    return Section(id=id, level=level, number=number, title=title, kind="body",
                   heading_block_id=heading,
                   heading_block_ids=[heading] if heading is not None else [],
                   block_ids=list(block_ids), children=[],
                   parent=parent, page_start=0, toc_match=None)


def cell(r: int, c: int, text: str, rs: int = 1, cs: int = 1, hdr: bool = False) -> Cell:
    return Cell(r=r, c=c, rs=rs, cs=cs, text=text, bbox=None, is_header=hdr)


def table(label: str, cells: list[Cell], n_rows: int, n_cols: int, header_rows: int = 1,
          id: str = "tbl-01") -> Table:
    return Table(id=id, label=label, number=None, page=0, bbox=(0, 0, 100, 100),
                 caption_block_ids=[], caption_text="", body_block_ids=[], n_rows=n_rows,
                 n_cols=n_cols, header_rows=header_rows, cells=cells, structure_source="vlm")


def ref(id: str, index: int, raw: str, title: str | None = None, year: str | None = None,
        authors: list[str] = ()) -> Reference:
    return Reference(id=id, index=index, label=None, block_ids=[], raw=raw,
                     fields=RefFields(title=title, year=year, authors=list(authors)),
                     field_spans={}, parse_source="regex")


def figure(label: str, page: int, caption: str, bbox=(100, 100, 300, 300)) -> Figure:
    return Figure(id="fig-01", label=label, number=None, page=page, bbox=bbox,
                  bbox_source="image", caption_block_ids=[], caption_text=caption,
                  text_block_ids=[])


# ---------------------------------------------------------------- text_present / absent

def test_text_present_pass_and_fail():
    doc = mk_doc([("The quick brown fox jumps.", "paragraph", 0)])
    assert run(T("text_present", text="quick  brown FOX"), doc).passed is True
    assert run(T("text_present", text="lazy dog"), doc).passed is False


def test_text_present_across_adjacent_blocks_with_hyphen():
    doc = mk_doc([("We propose a novel archi-", "paragraph", 0),
                  ("tecture for parsing.", "paragraph", 1)])
    assert run(T("text_present", text="a novel architecture for parsing"), doc).passed is True


def test_text_present_fails_with_block_between():
    doc = mk_doc([("We propose a novel archi-", "paragraph", 0),
                  ("tecture for parsing.", "paragraph", 2),
                  ("Figure text in between.", "paragraph", 1)])
    assert run(T("text_present", text="a novel architecture for parsing"), doc).passed is False


def test_text_present_ignores_non_flow_blocks():
    doc = mk_doc([("Body text here.", "paragraph", 0),
                  ("Header string", "page_header", None)])
    assert run(T("text_present", text="Header string"), doc).passed is False


def test_text_present_fuzzy_max_diffs():
    doc = mk_doc([("The transformer architecture is great.", "paragraph", 0)])
    t0 = T("text_present", text="transfromer architecture")
    t2 = T("text_present", text="transfromer architecture", max_diffs=2)
    t1 = T("text_present", text="transfxxxer architecture", max_diffs=2)
    assert run(t0, doc).passed is False
    assert run(t2, doc).passed is True
    assert run(t1, doc).passed is False


def test_text_absent_fails_in_flow_passes_in_header():
    flow = mk_doc([("arXiv:1706.03762v7 [cs.CL] 6 Dec 2017 some text", "paragraph", 0)])
    hdr = mk_doc([("Body.", "paragraph", 0),
                  ("arXiv:1706.03762v7 [cs.CL] 6 Dec 2017", "page_header", None)])
    t = T("text_absent", text="arXiv:1706.03762v7 [cs.CL] 6 Dec 2017")
    assert run(t, flow).passed is False
    assert run(t, hdr).passed is True


# ---------------------------------------------------------------- region_not_flow

def test_region_not_flow_pass_fail_na():
    region = [50.0, 10.0, 300.0, 25.0]
    ok = mk_doc([{"text": "Body", "role": "paragraph", "order": 0, "bbox": (50, 100, 300, 200)},
                 {"text": "Running head", "role": "page_header", "order": None,
                  "bbox": (50, 10, 300, 25)}])
    bad = mk_doc([{"text": "Running head", "role": "paragraph", "order": 0,
                   "bbox": (50, 10, 300, 25)}])
    na = mk_doc([{"text": "Running head", "role": "paragraph", "order": 0,
                  "bbox": (0, 0, 0, 0)},
                 {"text": "Other", "role": "paragraph", "order": 1, "bbox": (5, 5, 5, 9)}])
    t = T("region_not_flow", page=0, bbox=region)
    assert run(t, ok).passed is True
    assert run(t, bad).passed is False
    r = run(t, na)
    assert r.passed is None and "n/a" in r.detail


def test_region_not_flow_ignores_other_pages():
    doc = mk_doc([{"text": "Running head", "role": "paragraph", "order": 0, "page": 1,
                   "bbox": (50, 10, 300, 25)}])
    assert run(T("region_not_flow", page=0, bbox=[50, 10, 300, 25]), doc).passed is True


def test_region_not_flow_page_from_params():
    # the same body block overlaps the box on page 1 but not on page 0
    doc = mk_doc([{"text": "Body", "role": "paragraph", "order": 0, "page": 0,
                   "bbox": (50, 100, 300, 200)},
                  {"text": "Body two", "role": "paragraph", "order": 1, "page": 1,
                   "bbox": (40, 5, 320, 300)}])
    box = [50.0, 10.0, 300.0, 25.0]
    assert run(T("region_not_flow", page=0, bbox=box), doc).passed is True
    assert run(T("region_not_flow", page=1, bbox=box), doc).passed is False
    # the scorer reads params["page"], not the top-level page
    t = BenchTest.make("region_not_flow", {"page": 1, "bbox": box}, paper_id="p1",
                       pdf_id="arxiv", page=None)
    assert run(t, doc).passed is False


# ---------------------------------------------------------------- order

def test_order_pass_fail_missing():
    doc = mk_doc([("Alpha comes first.", "paragraph", 0), ("Beta comes later.", "paragraph", 1)])
    assert run(T("order", before="Alpha comes", after="Beta comes"), doc).passed is True
    r = run(T("order", before="Beta comes", after="Alpha comes"), doc)
    assert r.passed is False
    r = run(T("order", before="Alpha comes", after="Gamma"), doc)
    assert r.passed is False and r.subchecks["after_found"] is False


def test_order_uses_first_before_and_any_after():
    doc = mk_doc([("x repeated y", "paragraph", 0), ("target", "paragraph", 1),
                  ("x repeated y", "paragraph", 2)])
    # first 'before' hit precedes some 'after' hit
    assert run(T("order", before="x repeated", after="target"), doc).passed is True
    assert run(T("order", before="target", after="x repeated"), doc).passed is True


# ---------------------------------------------------------------- heading / in_section

def _sec_doc() -> Document:
    return mk_doc(
        [("1 Introduction", "heading", 0), ("Intro text about parsing.", "paragraph", 1),
         ("2.1 Data", "heading", 2), ("We use a corpus of papers.", "paragraph", 3),
         ("Unsectioned text here.", "paragraph", 4)],
        sections=[sec("sec-1", "Introduction", 1, "1", block_ids=["p000-b001"],
                      heading="p000-b000"),
                  sec("sec-2", "Method", 1, "2"),
                  sec("sec-3", "Data", 2, "2.1", parent="sec-2", block_ids=["p000-b003"],
                      heading="p000-b002")])


def test_heading_pass_with_subchecks():
    r = run(T("heading", title="Data", level=2, number="2.1", parent_title="Method"), _sec_doc())
    assert r.passed is True
    assert r.subchecks == {"level": True, "number": True, "parent": True, "depth": None}


def test_heading_subchecks_false_and_none():
    r = run(T("heading", title="DATA", level=1, number="3", parent_title=None), _sec_doc())
    assert r.passed is True
    assert r.subchecks == {"level": False, "number": False, "parent": None, "depth": None}


def test_heading_fail():
    r = run(T("heading", title="Related Work", level=1, number="2", parent_title=None),
            _sec_doc())
    assert r.passed is False
    assert set(r.subchecks) == {"level", "number", "parent", "depth"}


# ---------------------------------------------------------------- PKG-75 heading depth

def test_heading_depth_rank_skip_paragraph_under_section():
    """A \\paragraph directly under a \\section: gold level 4 (rank), depth 2 (nesting)."""
    doc = _sec_doc()
    doc.sections.append(sec("sec-4", "Notes", 2, None, parent="sec-2"))
    r = run(T("heading", title="Notes", level=4, number=None, parent_title="Method",
              depth=2), doc)
    assert r.passed is True
    assert r.subchecks == {"level": False, "number": None, "parent": True, "depth": True}


def test_heading_depth_subsection_level_and_depth_agree():
    r = run(T("heading", title="Data", level=2, number="2.1", parent_title="Method",
              depth=2), _sec_doc())
    assert r.subchecks == {"level": True, "number": True, "parent": True, "depth": True}
    r = run(T("heading", title="Data", level=2, number="2.1", parent_title="Method",
              depth=3), _sec_doc())
    assert r.subchecks["level"] is True and r.subchecks["depth"] is False


def test_heading_without_depth_param_gives_none():
    """A test file generated before PKG-75 has no `depth`: the sub-check is None."""
    r = run(T("heading", title="Data", level=2, number="2.1", parent_title="Method"),
            _sec_doc())
    assert r.subchecks["depth"] is None
    assert run(T("heading", title="Nope", level=1, depth=1), _sec_doc()).subchecks == {
        "level": None, "number": None, "parent": None, "depth": None}


def test_heading_candidate_choice_ignores_depth():
    """Two sections share the title; level/number/parent tie (1 each), only `depth`
    would favour the second: the first is still chosen, as before PKG-75."""
    doc = _sec_doc()
    doc.sections.append(sec("sec-a", "Twin", 4, None))
    doc.sections.append(sec("sec-b", "Twin", 2, None, parent="sec-2"))
    r = run(T("heading", title="Twin", level=4, number=None, parent_title="Method",
              depth=2), doc)
    assert r.detail == "section sec-a"
    assert r.subchecks == {"level": True, "number": None, "parent": False, "depth": False}
    r0 = run(T("heading", title="Twin", level=4, number=None, parent_title="Method"), doc)
    assert r0.detail == r.detail
    assert {k: v for k, v in r.subchecks.items() if k != "depth"} == {
        k: v for k, v in r0.subchecks.items() if k != "depth"}


def test_in_section_direct_ancestor_and_fail():
    doc = _sec_doc()
    assert run(T("in_section", text="corpus of papers", section_title="Data"), doc).passed
    assert run(T("in_section", text="corpus of papers", section_title="Method"), doc).passed
    assert run(T("in_section", text="corpus of papers", section_title="Introduction"),
               doc).passed is False
    assert run(T("in_section", text="Unsectioned text", section_title="Data"),
               doc).passed is False
    assert run(T("in_section", text="not there", section_title="Data"), doc).passed is False


def test_in_section_uses_block_section_id():
    doc = mk_doc([{"text": "Some text", "role": "paragraph", "order": 0,
                   "section_id": "sec-9"}], sections=[sec("sec-9", "Results")])
    assert run(T("in_section", text="Some text", section_title="results"), doc).passed


# ---------------------------------------------------------------- tables

def _tbl_doc() -> Document:
    # | (empty) |   Accuracy (cs=2)   |
    # |  Model  |  dev    |  test     |
    # | Ours    |  91.2   |  90.1     |   'Ours' rs=2
    # |         |  89.0   |  88.8     |
    cells = [cell(0, 1, "Accuracy", cs=2, hdr=True), cell(0, 0, ""),
             cell(1, 0, "Model", hdr=True), cell(1, 1, "dev", hdr=True),
             cell(1, 2, "test", hdr=True),
             cell(2, 0, "Ours", rs=2), cell(2, 1, "91.2"), cell(2, 2, "90.1"),
             cell(3, 1, "89.0"), cell(3, 2, "88.8")]
    return mk_doc([("x", "paragraph", 0)], tables=[table("Table 2", cells, 4, 3, header_rows=2)])


def test_table_shape_pass_fail():
    doc = _tbl_doc()
    assert run(T("table_shape", label="TABLE 2:", n_rows=4, n_cols=3), doc).passed is True
    r = run(T("table_shape", label="Table 2", n_rows=5, n_cols=3), doc)
    assert r.passed is False and r.subchecks == {"n_rows": False, "n_cols": True}
    assert run(T("table_shape", label="Table 3", n_rows=4, n_cols=3), doc).passed is False


def test_table_cell_relations_pass():
    doc = _tbl_doc()
    r = run(T("table_cell", label="Table 2", cell="91.2", left="Ours", right="90.1",
              up="dev", down="89.0", top_heading="Accuracy", left_heading="Ours"), doc)
    assert r.passed is True, r.detail
    assert all(r.subchecks[k] is True for k in ("left", "right", "up", "down",
                                                 "top_heading", "left_heading"))


def test_table_cell_fail_relation_and_missing_cell():
    doc = _tbl_doc()
    r = run(T("table_cell", label="Table 2", cell="91.2", right="88.8"), doc)
    assert r.passed is False and r.subchecks["right"] is False
    assert run(T("table_cell", label="Table 2", cell="77.7"), doc).passed is False


def test_table_cell_colspan_header_is_top_heading_for_both_columns():
    doc = _tbl_doc()
    for c in ("91.2", "90.1", "89.0", "88.8"):
        assert run(T("table_cell", label="Table 2", cell=c, top_heading="Accuracy"),
                   doc).passed, c


def test_table_cell_rowspan_first_column_is_left_heading_for_both_rows():
    doc = _tbl_doc()
    for c in ("91.2", "90.1", "89.0", "88.8"):
        assert run(T("table_cell", label="Table 2", cell=c, left_heading="Ours"),
                   doc).passed, c
    # ... and the left neighbour of row 3's first value cell is the rs=2 cell
    assert run(T("table_cell", label="Table 2", cell="89.0", left="Ours"), doc).passed
    assert run(T("table_cell", label="Table 2", cell="dev", up="Accuracy"), doc).passed
    assert run(T("table_cell", label="Table 2", cell="test", up="Accuracy"), doc).passed


def test_table_cell_skips_empty_neighbours():
    cells = [cell(0, 0, "a"), cell(0, 1, ""), cell(0, 2, "c")]
    doc = mk_doc([], tables=[table("Table 1", cells, 1, 3, header_rows=0)])
    assert run(T("table_cell", label="Table 1", cell="a", right="c"), doc).passed
    assert run(T("table_cell", label="Table 1", cell="c", left="a"), doc).passed


# ---------------------------------------------------------------- footnotes

def _fn_doc(fn_order: int | None = None) -> Document:
    return mk_doc(
        [("Our code is publicly available1 for everyone.", "paragraph", 0),
         ("1 https://github.com/x/y and more details here.", "footnote", fn_order)],
        footnotes=[Footnote(id="fn-01", page=0, marker="1", block_ids=["p000-b001"],
                            text="1 https://github.com/x/y and more details here.",
                            kind="body", ref_sites=[Site(block_id="p000-b000", start=31,
                                                         end=32)])])


def test_footnote_pass_with_ref_site():
    r = run(T("footnote", marker="1", text_start="https://github.com/x/y and more",
              context_before="Our code is publicly available"), _fn_doc())
    assert r.passed is True
    assert r.subchecks["ref_site"] is True and r.subchecks["not_in_flow"] is True


def test_footnote_ref_site_none_without_context():
    r = run(T("footnote", marker="1", text_start="https://github.com/x/y"), _fn_doc())
    assert r.passed is True and r.subchecks["ref_site"] is None


def test_footnote_fail_missing_or_in_flow():
    assert run(T("footnote", marker="2", text_start="Another note"), _fn_doc()).passed is False
    r = run(T("footnote", marker="1", text_start="https://github.com/x/y"), _fn_doc(1))
    assert r.passed is False and r.subchecks["not_in_flow"] is False


# ---------------------------------------------------------------- references

def _ref_doc() -> Document:
    return mk_doc([("Body", "paragraph", 0)], references=[
        ref("ref-000", 0, "[1] A. Vaswani et al. Attention is all you need. NeurIPS, 2017.",
            title="Attention is all you need", year="2017", authors=["Ashish Vaswani"]),
        ref("ref-001", 1, "[2] K. He et al. Deep residual learning for image recognition. 2016.",
            title=None, year="2015", authors=[]),
    ])


def test_ref_count_pass_fail():
    assert run(T("ref_count", n=2), _ref_doc()).passed is True
    assert run(T("ref_count", n=3), _ref_doc()).passed is False


def test_reference_pass_all_subchecks():
    r = run(T("reference", title="Attention Is All You Need", index=0, year="2017",
              first_author_surname="Vaswani"), _ref_doc())
    assert r.passed is True
    assert r.subchecks == {"index": True, "title_field": True, "year": True,
                           "first_author": True}


def test_reference_subchecks_false_and_none():
    r = run(T("reference", title="Deep residual learning for image recognition", index=3,
              year="2016", first_author_surname=None), _ref_doc())
    assert r.passed is True
    assert r.subchecks == {"index": False, "title_field": False, "year": False,
                           "first_author": None}


def test_reference_fail():
    assert run(T("reference", title="BERT: Pre-training"), _ref_doc()).passed is False


# ---------------------------------------------------------------- citations

def _cite_doc(start: int = 31, ref_ids: list[str] = ("ref-000",)) -> Document:
    d = _ref_doc()
    text = "We build on the Transformer model [1] for our encoder."
    return d.model_copy(update={
        "blocks": mk_doc([(text, "paragraph", 0)]).blocks,
        "citations": [CitationMention(id="cit-1", block_id="p000-b000", start=start,
                                      end=start + 3, text="[1]", style="numeric",
                                      ref_ids=list(ref_ids), source="marker_match",
                                      resolved=True)]})


def test_citation_pass():
    r = run(T("citation", context_before="build on the Transformer",
              ref_titles=["Attention is all you need"]), _cite_doc(start=34))
    assert r.passed is True, r.detail


def test_citation_fail_wrong_ref_or_too_far():
    t = T("citation", context_before="build on the Transformer",
          ref_titles=["Attention is all you need"])
    r = run(t, _cite_doc(start=34, ref_ids=["ref-001"]))
    assert r.passed is False and r.subchecks["refs"] is False
    assert run(t, _cite_doc(start=0)).passed is False  # before the context
    t2 = T("citation", context_before="Something absent",
           ref_titles=["Attention is all you need"])
    assert run(t2, _cite_doc()).passed is False


# ---------------------------------------------------------------- equations

def _eq_doc(latex: str | None = r"E = m c^{2}") -> Document:
    return mk_doc([("E = mc2 (1)", "equation", 0)], equations=[
        Equation(id="eq-001", page=0, bbox=(0, 0, 1, 1), block_id="p000-b000", number="(1)",
                 glyphs="E = mc2", latex=latex, latex_source="vlm", validation_score=None)])


def test_equation_pass_and_latex_sim():
    r = run(T("equation", number="1", latex=r"E=mc^{2}"), _eq_doc())
    assert r.passed is True and r.subchecks["latex_sim"] == pytest.approx(1.0)
    r = run(T("equation", number="1", latex=r"E=mc^{3}"), _eq_doc())
    assert r.passed is True and 0 < r.subchecks["latex_sim"] < 1


def test_equation_fail_and_none_latex():
    assert run(T("equation", number="2", latex="x"), _eq_doc()).passed is False
    r = run(T("equation", number="(1)", latex=None), _eq_doc())
    assert r.passed is True and r.subchecks["latex_sim"] is None


# PKG-111: `display` / `display_numbered` say how an equation test fails

def _eq(i: int, number: str | None, latex: str | None) -> Equation:
    return Equation(id=f"eq-{i:03d}", page=0, bbox=(0, 0, 1, 1), block_id=f"p000-b{i:03d}",
                    number=number, glyphs="g", latex=latex, latex_source="vlm",
                    validation_score=None)


_GOLD = r"a_{k}+b_{k}=\sum_{j}w_{j}x_{j}"


def _eqs_doc(*eqs: Equation) -> Document:
    return mk_doc([], equations=list(eqs))


def test_equation_display_right_number_passes_both_true():
    r = run(T("equation", number="4", latex=_GOLD),
            _eqs_doc(_eq(1, "(3)", r"y=0"), _eq(2, "(4)", _GOLD)))
    assert r.passed is True
    assert r.subchecks["display"] is True and r.subchecks["display_numbered"] is True


def test_equation_display_without_number_is_f2():
    r = run(T("equation", number="4", latex=_GOLD),
            _eqs_doc(_eq(1, "(3)", r"y=0"), _eq(2, None, _GOLD)))
    assert r.passed is False
    assert r.subchecks["display"] is True and r.subchecks["display_numbered"] is False


def test_equation_display_with_other_number_is_f3():
    r = run(T("equation", number="4", latex=_GOLD),
            _eqs_doc(_eq(1, "(5)", _GOLD)))
    assert r.passed is False
    assert r.subchecks["display"] is True and r.subchecks["display_numbered"] is True


def test_equation_no_similar_display_is_f1():
    r = run(T("equation", number="4", latex=_GOLD),
            _eqs_doc(_eq(1, "(3)", r"\int_{0}^{1}f(t)\,dt=F"), _eq(2, None, None)))
    assert r.passed is False
    assert r.subchecks["display"] is False and "display_numbered" not in r.subchecks
    r = run(T("equation", number="4", latex=_GOLD), _eqs_doc())
    assert r.passed is False and r.subchecks == {"latex_sim": None, "display": False}


def test_equation_display_threshold_is_inclusive():
    from paperparse.bench.score import DISPLAY_SIM
    assert DISPLAY_SIM == 0.70
    gold = "abcdefghij"  # 10 tokens; 3 substitutions -> similarity exactly 0.70
    pred = "abcdefgXYZ"
    assert latex_sim(pred, gold) == pytest.approx(0.70)
    r = run(T("equation", number="9", latex=gold), _eqs_doc(_eq(1, None, pred)))
    assert r.subchecks["display"] is True
    r = run(T("equation", number="9", latex=gold), _eqs_doc(_eq(1, None, "abcdeVWXYZ")))
    assert r.subchecks["display"] is False


def test_equation_display_subchecks_absent_without_gold_latex():
    for doc in (_eqs_doc(_eq(1, "(4)", _GOLD)), _eqs_doc(_eq(1, None, _GOLD)), _eqs_doc()):
        r = run(T("equation", number="4", latex=None), doc)
        assert "display" not in r.subchecks and "display_numbered" not in r.subchecks
    r = run(T("equation", number="4"), _eqs_doc(_eq(1, "(4)", _GOLD)))
    assert r.passed is True and r.subchecks == {"latex_sim": None}


def test_equation_display_tie_takes_first_in_document_order():
    # equal similarity: the first equation in document order decides display_numbered
    r = run(T("equation", number="4", latex=_GOLD),
            _eqs_doc(_eq(1, None, _GOLD), _eq(2, "(7)", _GOLD)))
    assert r.passed is False and r.subchecks["display_numbered"] is False
    r = run(T("equation", number="4", latex=_GOLD),
            _eqs_doc(_eq(1, "(7)", _GOLD), _eq(2, None, _GOLD)))
    assert r.passed is False and r.subchecks["display_numbered"] is True


def test_equation_display_takes_highest_similarity_not_first_above_threshold():
    near = r"a_{k}+b_{k}=\sum_{j}w_{j}x_{i}"  # one token off: above 0.70, below 1.0
    assert DISPLAY_SIM_OK(near)
    r = run(T("equation", number="4", latex=_GOLD),
            _eqs_doc(_eq(1, "(8)", near), _eq(2, None, _GOLD)))
    assert r.subchecks["display"] is True and r.subchecks["display_numbered"] is False


def DISPLAY_SIM_OK(s: str) -> bool:  # noqa: N802 - helper for the test above
    return 0.70 <= latex_sim(s, _GOLD) < 1.0


def test_equation_display_counts_in_report_subchecks():
    from paperparse.bench.report import aggregate
    tests = [T("equation", number="4", latex=_GOLD), T("equation", number="5", latex=_GOLD),
             T("equation", number="6", latex=None)]
    doc = _eqs_doc(_eq(1, "(4)", _GOLD))
    res = score_document(doc, tests)
    sub = aggregate(res, tests)["all"]["subchecks"]["equation"]
    assert sub["display"] == {"n": 2, "true": 2, "rate": 1.0}
    assert sub["display_numbered"] == {"n": 2, "true": 2, "rate": 1.0}


def test_latex_normalization():
    assert latex_tokens(r"\left( x \right)") == ["(", "x", ")"]
    assert latex_tokens(r"\leftarrow") == [r"\leftarrow"]
    assert latex_sim(r"\text{max}\,x", r"\mathrm{max} x") == 1.0
    assert latex_sim(r"\operatorname{softmax}(x)", r"\mathrm{softmax}\!(x)") == 1.0
    assert latex_sim(None, "x") == 0.0


# ---------------------------------------------------------------- figures

def test_figure_pass_label_page_caption():
    doc = mk_doc([], figures=[figure("Figure 1", 2, "Figure 1: The Transformer model.")])
    t = T("figure", page=2, verified=True, label="Figure 1", caption_start="The Transformer")
    r = run(t, doc)
    assert r.passed is True
    assert r.subchecks == {"page": True, "caption": True}


def test_figure_box_is_ignored():
    """A Figure without a usable box (0,0,0,0) passes: boxes are not scored (§27.2)."""
    doc = mk_doc([], figures=[figure("Fig. 1", 2, "Figure 1: The Transformer model.",
                                     bbox=(0, 0, 0, 0))])
    t = T("figure", page=2, label="Figure 1", caption_start="Figure 1: The Transformer")
    r = run(t, doc)
    assert r.passed is True and set(r.subchecks) == {"page", "caption"}


def test_figure_caption_compares_first_40_squash_chars():
    cap = "Figure 1: " + "abcdefghij " * 4 + "tail differs here"
    doc = mk_doc([], figures=[figure("Figure 1", 0, cap)])
    start = "abcdefghij " * 4 + "SOMETHING ELSE"  # first 40 squash chars equal
    assert run(T("figure", page=0, label="Figure 1", caption_start=start), doc).passed is True
    start2 = "abcdefghij " * 3 + "abcdefghiX"
    assert run(T("figure", page=0, label="Figure 1", caption_start=start2), doc).passed is False


def test_figure_fail_page_caption_label():
    doc = mk_doc([], figures=[figure("Figure 1", 2, "Figure 1: The Transformer model.")])
    assert run(T("figure", page=3, label="Figure 1", caption_start="The Transformer"),
               doc).passed is False
    assert run(T("figure", page=2, label="Figure 1", caption_start="Something else"),
               doc).passed is False
    assert run(T("figure", page=2, label="Figure 2", caption_start="The"),
               doc).passed is False


# ---------------------------------------------------------------- url / metadata

def test_url_pass_fail():
    doc = mk_doc([], links=[Link(url="https://www.GitHub.com/x/y/", page=0, bbox=None,
                                 block_id=None, start=None, end=None, source="annotation")],
                 resources=[Resource(kind="dataset", url="http://data.org/set.", host="data.org",
                                     block_ids=[], in_footnote=False, own=None)])
    assert run(T("url", url="github.com/x/y"), doc).passed is True
    assert run(T("url", url="https://data.org/set"), doc).passed is True
    assert run(T("url", url="https://github.com/x/z"), doc).passed is False


def _meta_doc() -> Document:
    return mk_doc([], metadata=Metadata(
        title="Attention Is All You Need",
        authors=[Author(name="Ashish Vaswani", email="avaswani@google.com", spans={}),
                 Author(name="Noam Shazeer", email=None, spans={})]))


def test_metadata_title():
    assert run(T("metadata_title", title="attention is all  you need"), _meta_doc()).passed
    assert run(T("metadata_title", title="Attention"), _meta_doc()).passed is False
    assert run(T("metadata_title", title="x"), mk_doc([])).passed is False


def test_metadata_authors():
    assert run(T("metadata_authors", names=["Ashish Vaswani", "noam shazeer"]),
               _meta_doc()).passed
    assert run(T("metadata_authors", names=["Noam Shazeer", "Ashish Vaswani"]),
               _meta_doc()).passed is False
    assert run(T("metadata_authors", names=["Ashish Vaswani"]), _meta_doc()).passed is False


def test_metadata_email():
    assert run(T("metadata_email", email="avaswani@google.com"), _meta_doc()).passed
    assert run(T("metadata_email", email="noam@google.com"), _meta_doc()).passed is False


# ---------------------------------------------------------------- dispatch, CLI

def test_every_type_has_a_scorer():
    from paperparse.bench.score import SCORERS
    assert set(SCORERS) == set(TEST_TYPES) and len(TEST_TYPES) == 18


def test_score_document_and_cli(tmp_path, capsys):
    doc = mk_doc([("Hello world text.", "paragraph", 0)])
    tests = [T("text_present", text="hello world"), T("text_present", text="missing")]
    res = score_document(doc, tests)
    assert [r.passed for r in res] == [True, False]
    (tmp_path / "d.json").write_text(doc.to_json(), encoding="utf-8")
    (tmp_path / "t.jsonl").write_text(
        "".join(json.dumps(t.model_dump(mode="json")) + "\n" for t in tests), encoding="utf-8")
    out = tmp_path / "r.json"
    assert main(["--doc", str(tmp_path / "d.json"), "--tests", str(tmp_path / "t.jsonl"),
                 "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert [r["passed"] for r in data["results"]] == [True, False]
    assert data["aggregates"]["all"]["by_type"]["text_present"]["rate"] == 0.5
    assert "text_present" in capsys.readouterr().out


# ---------------------------------------------------------------- PKG-20261116-39

def test_order_repeated_occurrences_and_ambiguous_flag():
    doc = mk_doc([("x repeated y", "paragraph", 0), ("target", "paragraph", 1),
                  ("x repeated y", "paragraph", 2)])
    r = run(T("order", before="target", after="x repeated"), doc)
    assert r.passed is True and r.subchecks["ambiguous"] is True
    # every occurrence of 'after' precedes every occurrence of 'before' -> fails
    doc2 = mk_doc([("aa bb", "paragraph", 0), ("aa bb", "paragraph", 1),
                   ("cc dd", "paragraph", 2)])
    r = run(T("order", before="cc dd", after="aa bb"), doc2)
    assert r.passed is False and r.subchecks["ambiguous"] is True
    r = run(T("order", before="aa bb", after="cc dd"), doc2)
    assert r.passed is True
    doc3 = mk_doc([("Alpha comes first.", "paragraph", 0), ("Beta later.", "paragraph", 1)])
    assert run(T("order", before="Alpha", after="Beta"), doc3).subchecks["ambiguous"] is False


def test_table_cell_neighbour_is_the_shared_tablegrid_rule():
    # 'Ours' spans rows 2-3; its right neighbour is the lowest-row cell at the first
    # column holding one ('91.2'), not '89.0'
    doc = _tbl_doc()
    assert run(T("table_cell", label="Table 2", cell="Ours", right="91.2"), doc).passed
    r = run(T("table_cell", label="Table 2", cell="Ours", right="89.0"), doc)
    assert r.passed is False and r.subchecks["right"] is False


# ---------------------------------------------------------------- PKG-20261117-63

@pytest.mark.parametrize("pred", [
    "Appendix A: Proofs", "Appendix A. Proofs", "APPENDIX B PROOFS", "Appendix: Proofs",
    "Appendix II – Proofs", "Appendix A.1: Proofs", "appendix 3 Proofs",
])
def test_title_eq_strips_appendix_label(pred):
    """The gold keeps label and title apart; a section that keeps the printed appendix
    label in its title has been found (either side may carry the label)."""
    from paperparse.bench.score import _title_eq
    assert _title_eq(pred, "Proofs")
    assert _title_eq("Proofs", pred)


@pytest.mark.parametrize("pred", ["1) Setup", "a) Setup", "B) Setup"])
def test_title_eq_strips_parenthesis_enumerator(pred):
    from paperparse.bench.score import _title_eq
    assert _title_eq(pred, "Setup")


@pytest.mark.parametrize("pred,want", [
    ("Appendix Proofs", "Proofs"),      # title words follow "Appendix": not a label
    ("Appendix A", "Proofs"),           # label without a remainder
    ("Appendix", "Proofs"),
    ("Further Proofs", "Proofs"),       # shares only its tail
    ("Appendix A: Proofs", "Lemmas"),
    ("1)Setup", "Setup"),               # label must be followed by whitespace
])
def test_title_eq_label_negatives(pred, want):
    from paperparse.bench.score import _title_eq
    assert not _title_eq(pred, want)


@pytest.mark.parametrize("pred,want,eq", [
    ("3 Data", "Data", True), ("3.1. Data", "Data", True), ("A.1 Data", "Data", True),
    ("A. Data", "Data", True), ("IV. DATA", "Data", True), ("Data", "data", True),
    ("A Data", "Data", False), ("IV DATA", "Data", False), ("3 Data", "Method", False),
])
def test_title_eq_existing_numeric_cases_unchanged(pred, want, eq):
    from paperparse.bench.score import _title_eq
    assert _title_eq(pred, want) is eq


def test_heading_and_in_section_through_appendix_label_title():
    doc = mk_doc([{"text": "Appendix B: Proofs", "role": "heading", "order": 0,
                   "section_id": "sec-a"},
                  {"text": "The bound follows from the lemma.", "role": "paragraph",
                   "order": 1, "section_id": "sec-a"}],
                 sections=[sec("sec-a", "Appendix B: Proofs", heading="p000-b000",
                               block_ids=["p000-b000", "p000-b001"])])
    assert run(T("heading", title="Proofs", level=1, number="Appendix B",
                 parent_title=None), doc).passed
    assert run(T("in_section", text="The bound follows from the lemma.",
                 section_title="Proofs"), doc).passed
    assert run(T("in_section", text="The bound follows from the lemma.",
                 section_title="Lemmas"), doc).passed is False


# ---------------------------------------------------------------- PKG-112 closing punctuation

@pytest.mark.parametrize("pred,want", [
    ("Encoder:", "Encoder"), ("Encoder", "Encoder:"), ("Trust.", "Trust"),
    ("Trust", "Trust."), ("Trust.", "Trust:"), ("Trust .  ", "Trust"),
    ("Trust", "Trust: "), ("3.2 Encoder:", "Encoder"), ("Appendix A: Proofs.", "Proofs"),
    ("IV. DATA.", "Data"),
])
def test_title_eq_ignores_one_closing_period_or_colon(pred, want):
    """Form H: one trailing "." or ":" (around trailing white space) is dropped on both
    sides before the comparison."""
    from paperparse.bench.score import _title_eq
    assert _title_eq(pred, want)
    assert _title_eq(want, pred)


@pytest.mark.parametrize("pred,want", [
    ("Trust..", "Trust"),       # only ONE closing mark is dropped
    ("Trust.:", "Trust"),
    ("Trust;", "Trust"),        # other marks are not dropped
    ("Trust,", "Trust"),
    ("Trust!", "Trust"),
    ("Trust?", "Trust"),
    ("Tru.st", "Trust"),        # only at the end
    (":Trust", "Trust"),
])
def test_title_eq_closing_punctuation_negatives(pred, want):
    from paperparse.bench.score import _title_eq
    assert not _title_eq(pred, want)


def test_strip_closing_punct():
    from paperparse.bench.score import _strip_closing_punct as f
    assert f("Encoder: ") == "Encoder"
    assert f("Encoder .") == "Encoder"
    assert f("Trust..") == "Trust."
    assert f("Trust") == "Trust"
    assert f("") == ""
    assert f(None) is None


def _punct_doc() -> Document:
    return mk_doc([{"text": "Background.", "role": "heading", "order": 0,
                    "section_id": "sec-1"},
                   {"text": "Encoder:", "role": "heading", "order": 1,
                    "section_id": "sec-2"},
                   {"text": "The encoder maps tokens to vectors.", "role": "paragraph",
                    "order": 2, "section_id": "sec-2"}],
                  sections=[sec("sec-1", "Background.", 1, heading="p000-b000",
                                block_ids=["p000-b000"]),
                            sec("sec-2", "Encoder:", 2, parent="sec-1",
                                heading="p000-b001", block_ids=["p000-b001", "p000-b002"])])


def test_heading_parent_and_in_section_ignore_closing_punctuation():
    """heading, its parent sub-check and the in_section lookup all go through form H,
    on the predicted and on the gold side."""
    doc = _punct_doc()
    r = run(T("heading", title="Encoder", level=2, parent_title="Background"), doc)
    assert r.passed is True and r.subchecks["parent"] is True and r.subchecks["level"]
    r = run(T("heading", title="Encoder.", level=2, parent_title="Background:"), doc)
    assert r.passed is True and r.subchecks["parent"] is True
    assert run(T("in_section", text="The encoder maps tokens to vectors.",
                 section_title="Encoder"), doc).passed is True
    assert run(T("in_section", text="The encoder maps tokens to vectors.",
                 section_title="Encoder;"), doc).passed is False
    assert run(T("heading", title="Encoder;", level=2), doc).passed is False


def test_closing_punctuation_not_applied_to_other_strings():
    """Form H is for section titles only: a text search keeps its closing period."""
    doc = _punct_doc()
    assert run(T("text_present", text="The encoder maps tokens to vectors"), doc).passed
    assert run(T("text_present", text="Background:"), doc).passed is False


# ---------------------------------------------------------------- PKG-89 number vs printed label

def _num_doc(number: str | None, title: str = "Data") -> Document:
    return mk_doc([("Data", "heading", 0), ("We use a corpus of papers.", "paragraph", 1)],
                  sections=[sec("sec-1", title, 2, number, block_ids=["p000-b001"],
                                heading="p000-b000")])


def _num(pred: str | None, gold: str | None, **printed: Any) -> Any:
    return run(T("heading", title="Data", level=2, number=gold, **printed),
               _num_doc(pred)).subchecks["number"]


def test_heading_number_printed_ieee_composite():
    """Gold LaTeX tag "II-A", printed "A.": the printed label and the gold tag both count."""
    assert _num("A", "II-A", number_printed="A.") is True
    assert _num("II-A", "II-A", number_printed="A.") is True
    assert _num("A.", "II-A", number_printed="A.") is True
    assert _num("B", "II-A", number_printed="A.") is False
    assert _num(None, "II-A", number_printed="A.") is False


def test_heading_number_appendix_word_either_side():
    """Gold "Appendix B", printed "B": "B", "Appendix B" and "B." count; the Appendix word
    is also dropped on the prediction side ("Appendix B" vs printed "B")."""
    assert _num("B", "Appendix B", number_printed="B") is True
    assert _num("Appendix B", "Appendix B", number_printed="B") is True
    assert _num("appendix b.", "Appendix B", number_printed="B") is True
    assert _num("C", "Appendix B", number_printed="B") is False
    # without number_printed (tests from before PKG-89): today's comparison, no stripping
    assert _num("B", "Appendix B") is False
    assert _num("Appendix B", "Appendix B") is True
    # with it, the Appendix word is removed from either side of the gold comparison too
    assert _num("Appendix C", "C", number_printed="") is True
    assert _num("Appendix C", "B", number_printed="") is False


def test_heading_number_printed_empty():
    """A heading printed without a label (""): no predicted number counts, a number does
    not (unless it equals the gold tag)."""
    assert _num(None, "3", number_printed="") is True
    assert _num("3", "4", number_printed="") is False
    assert _num("3", "3", number_printed="") is True


def test_heading_number_without_printed_param_is_todays_result():
    """Tests generated before PKG-89 carry no `number_printed`: today's comparison."""
    assert _num("A", "II-A") is False
    assert _num(None, "3") is False
    assert _num("2.1", "2.1") is True
    assert _num(None, None, number_printed="") is None  # gold number absent: None
    assert _num("A", None, number_printed="A.") is None


def test_heading_number_printed_drives_candidate_choice():
    """Two same-title sections, level ties: the one whose number matches the printed label
    is chosen; the pass state does not depend on it."""
    doc = _sec_doc()
    doc.sections.append(sec("sec-x", "Twin", 2, "B"))
    doc.sections.append(sec("sec-y", "Twin", 2, "A"))
    r = run(T("heading", title="Twin", level=2, number="II-A", number_printed="A."), doc)
    assert r.passed is True and r.detail == "section sec-y"
    assert r.subchecks["number"] is True
    r0 = run(T("heading", title="Twin", level=2, number="II-A"), doc)
    assert r0.passed is True and r0.detail == "section sec-x"
    assert r0.subchecks["number"] is False
