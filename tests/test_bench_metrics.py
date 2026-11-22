"""Tests for paperparse.bench.metrics."""

from __future__ import annotations

import pytest
from test_bench_score import T, cell, figure, mk_doc, ref, sec, table

from paperparse.bench.metrics import METRIC_KEYS, count_inversions, document_metrics
from paperparse.bench.schema import (
    GoldCell, GoldCitation, GoldDoc, GoldElement, GoldEquation, GoldFigure, GoldFootnote,
    GoldReference, GoldTable,
)
from paperparse.model import (
    CitationMention, Claim, Diagnostic, Equation, Evidence, Footnote, Insights,
)

P1 = "The first paragraph describes the problem of parsing academic papers."
P2 = "The second paragraph explains our hybrid method in some detail."
P3 = "The third paragraph reports results on a new benchmark suite."


def _frags(text: str) -> list[str]:
    return [text.rstrip(".")]


def gold_doc(**kw) -> GoldDoc:
    els = [
        GoldElement(id="e0", kind="heading", section_path=["Introduction"], level=1,
                    number="1", text="Introduction", fragments=[], in_appendix=False),
        *[GoldElement(id=f"e{i + 1}", kind="paragraph", section_path=["Introduction"],
                      level=None, number=None, text=t, fragments=_frags(t), in_appendix=False)
          for i, t in enumerate([P1, P2, P3])],
    ]
    cells = [GoldCell(r=0, c=0, rs=1, cs=1, text="Model", has_math=False, is_header=True),
             GoldCell(r=0, c=1, rs=1, cs=1, text="Acc", has_math=False, is_header=True),
             GoldCell(r=1, c=0, rs=1, cs=1, text="Ours", has_math=False, is_header=False),
             GoldCell(r=1, c=1, rs=1, cs=1, text="91.2", has_math=False, is_header=False)]
    base = dict(
        paper_id="p1", arxiv_id="0000.00000", html_source_url="u", title="T", authors=[],
        elements=els,
        tables=[GoldTable(id="t1", label="Table 1", caption="c", n_rows=2, n_cols=2,
                          header_rows=1, cells=cells, in_appendix=False, nested=False)],
        figures=[], footnotes=[], equations=[], references=[], citations=[], urls=[],
        conversion_errors=0)
    base.update(kw)
    return GoldDoc(**base)


def pred_doc(order=(0, 1, 2), cells=None, **kw):
    blocks = [("1 Introduction", "heading", 0)] + [
        (t, "paragraph", 1 + o) for t, o in zip([P1, P2, P3], order)]
    cells = cells if cells is not None else [cell(0, 0, "Model", hdr=True),
                                             cell(0, 1, "Acc", hdr=True),
                                             cell(1, 0, "Ours"), cell(1, 1, "91.2")]
    return mk_doc(blocks, sections=[sec("s1", "Introduction", 1, "1")],
                  tables=[table("Table 1", cells, 2, 2)], **kw)


def test_identical_pair():
    m = document_metrics(pred_doc(), gold_doc())
    assert m["text_sim"] == pytest.approx(1.0)
    assert m["order_concordance"] == 1.0 and m["order_n"] == 3
    assert m["table_cell_f1"] == 1.0 and m["table_adj_f1"] == 1.0
    assert m["heading_f1"] == 1.0 and m["heading_level_acc"] == 1.0
    assert m["text_sim_truncated"] is False
    assert set(METRIC_KEYS) <= set(m)


def test_swapped_paragraphs_lower_order_concordance():
    m = document_metrics(pred_doc(order=(1, 0, 2)), gold_doc())
    assert m["order_concordance"] < 1.0
    assert m["order_concordance"] == pytest.approx(1 - 1 / 3)


def test_order_concordance_uses_alignment_located_fragments():
    al = {"fragments": {"e1": [None], "e2": [{"page": 0}], "e3": [{"page": 0}]}}
    m = document_metrics(pred_doc(order=(1, 0, 2)), gold_doc(), al)
    assert m["order_concordance"] == 1.0 and m["order_n"] == 2


def test_table_cell_f1_partial_and_missing_table():
    bad = [cell(0, 0, "Model"), cell(0, 1, "Acc"), cell(1, 0, "Ours"), cell(1, 1, "91.3")]
    m = document_metrics(pred_doc(cells=bad), gold_doc())
    assert m["table_cell_f1"] == pytest.approx(0.75)
    assert m["table_adj_f1"] < 1.0
    m = document_metrics(pred_doc().model_copy(update={"tables": []}), gold_doc())
    assert m["table_cell_f1"] == 0.0


def test_missing_inputs_are_none():
    g = gold_doc(tables=[], elements=[])
    m = document_metrics(mk_doc([]), g)
    for k in ("text_sim", "order_concordance", "heading_f1", "table_cell_f1", "footnote_recall",
              "ref_field_acc", "cite_link_precision", "figure_recall", "equation_latex_sim",
              "table_cells_grounded_rate"):
        assert m[k] is None, k
    assert m["ref_count_err"] == 0
    m = document_metrics(mk_doc([]), None)
    assert m["text_sim"] is None and m["ref_count_err"] is None


def test_text_sim_excludes_references_and_placeholders():
    g = gold_doc(elements=[GoldElement(
        id="e1", kind="paragraph", section_path=[], level=None, number=None,
        text="We use ￼ and cite ￻[3]￻ here.", fragments=[], in_appendix=False)])
    d = mk_doc([("We use and cite [3] here.", "paragraph", 0),
                ("[3] Some reference.", "reference_entry", 1)])
    assert document_metrics(d, g)["text_sim"] == pytest.approx(1.0)


def test_count_inversions():
    assert count_inversions([]) == 0
    assert count_inversions([1, 2, 3]) == 0
    assert count_inversions([3, 2, 1]) == 3
    assert count_inversions([2, 2, 1]) == 2


def test_footnotes_refs_citations_equations():
    g = gold_doc(
        footnotes=[GoldFootnote(id="f1", mark="1", text="Code at github.", context_before="x",
                                **{"in": "body"}),
                   GoldFootnote(id="f2", mark="2", text="Never predicted.", context_before="y",
                                **{"in": "body"})],
        references=[GoldReference(id="bib.bib1", index=0, label="[1]",
                                  raw="A. Vaswani. Attention is all you need. 2017.",
                                  title="Attention is all you need", year="2017",
                                  first_author_surname="Vaswani", fields_source="bbl")],
        citations=[GoldCitation(id="c1", context_before="The first paragraph describes",
                                ref_ids=["bib.bib1"], element_id="e1")],
        equations=[GoldEquation(id="q1", number="1", latex="x^2"),
                   GoldEquation(id="q2", number=None, latex="y")])
    d = pred_doc(
        footnotes=[Footnote(id="fn-1", page=0, marker="1", block_ids=[], text="1 Code at github.",
                            kind="body", ref_sites=[])],
        references=[ref("ref-0", 0, "[1] A. Vaswani. Attention is all you need. 2017.",
                        title="Attention is all you need", year="2018", authors=["A. Vaswani"])],
        citations=[CitationMention(id="m1", block_id="p000-b001", start=30, end=33, text="[1]",
                                   style="numeric", ref_ids=["ref-0"], source="marker_match",
                                   resolved=True)],
        equations=[Equation(id="eq-1", page=0, bbox=(0, 0, 1, 1), block_id="x", number="(1)",
                            glyphs="x2", latex="x^{2}", latex_source="vlm",
                            validation_score=None)])
    m = document_metrics(d, g)
    assert m["footnote_recall"] == 0.5
    assert m["ref_count_err"] == 0
    assert m["ref_field_acc"] == pytest.approx(2 / 3)
    assert m["cite_link_precision"] == 1.0 and m["cite_link_recall"] == 1.0
    assert 0 < m["equation_latex_sim"] < 1


def _loc(page: int) -> dict:
    return {"page": page, "bbox": [0, 0, 1, 1], "line_ids": ["l"], "column": None,
            "cross_block": False}


def test_figure_recall_label_and_page():
    g = gold_doc(figures=[
        GoldFigure(id="F1", label="Figure 1", caption="c", in_appendix=False),
        GoldFigure(id="F2", label="Figure 2", caption="c", in_appendix=False),
        GoldFigure(id="F3", label="Figure 3", caption="c", in_appendix=False),  # unlocated
        GoldFigure(id="F4", label="FIGURE IV", caption="c", in_appendix=False)])
    al = {"fragments": {}, "captions": {"F1": _loc(0), "F2": _loc(1), "F3": None,
                                        "F4": _loc(2)},
          "caption_labels": {"F4": "Figure 4"}}
    d = mk_doc([], figures=[figure("Fig. 1", 0, "cap", bbox=(0, 0, 0, 0)),
                            figure("Figure 2", 0, "cap"),  # wrong page
                            figure("Figure 4", 2, "cap")])
    m = document_metrics(d, g, al)
    assert m["figure_recall"] == pytest.approx(2 / 3)
    assert "figure_iou_mean" not in m and "figure_recall@0.5" not in m
    assert document_metrics(d, g)["figure_recall"] is None  # no alignment
    assert document_metrics(d, gold_doc(), al)["figure_recall"] is None  # no gold figures


def test_table_cells_grounded_rate():
    c1, c2, c3 = cell(0, 0, "a"), cell(0, 1, "b"), cell(1, 0, " ")
    c2 = c2.model_copy(update={"grounded": False})
    c3 = c3.model_copy(update={"grounded": False})  # empty: not counted
    d = mk_doc([], tables=[table("Table 1", [c1, c2, c3], 2, 2)])
    assert document_metrics(d, None)["table_cells_grounded_rate"] == 0.5
    assert document_metrics(mk_doc([]), None)["table_cells_grounded_rate"] is None


def test_integrity_and_cost():
    ev = Evidence(block_id=None, table_id=None, quote="q", start=None, end=None, grounded=True)
    ev2 = ev.model_copy(update={"grounded": False})
    d = mk_doc([("a", "paragraph", 0), {"text": "b", "role": "paragraph", "order": 1,
                                         "verified": True}],
               diagnostics=[Diagnostic(severity="error", code="I1", stage="verify", message="m",
                                       page=None, block_id=None),
                            Diagnostic(severity="warn", code="w", stage="x", message="m",
                                       page=None, block_id=None)],
               insights=Insights(tldr=Claim(statement="s", evidence=[ev, ev2], supported=True,
                                            provenance="llm_generated")),
               llm_stats={"layout": {"calls": 3, "cached": 1, "prompt_tokens": 100,
                                     "completion_tokens": 20, "secs": 1.5}})
    m = document_metrics(d, None)
    assert m["diag_errors"] == 1 and m["verify_errors"] == 1 and m["diag_warnings"] == 1
    assert m["unverified_block_share"] == 0.5
    assert m["insight_grounding_rate"] == 0.5
    assert m["llm_calls"] == 3 and m["prompt_tokens"] == 100 and m["llm_secs"] == 1.5


# ---------------------------------------------------------------- PKG-20261116-39

def test_order_concordance_reversed_and_repeated():
    from paperparse.bench.metrics import concordance

    assert concordance([1, 2, 3]) == 1.0 and concordance([3, 2, 1]) == 0.0
    assert concordance([1, 1]) == 0.0  # ties are discordant
    assert concordance([5]) is None
    m = document_metrics(pred_doc(order=(2, 1, 0)), gold_doc())
    assert m["order_concordance"] == 0.0 and m["order_n"] == 3
    # a fragment repeated in the gold is excluded
    rep = GoldElement(id="e9", kind="paragraph", section_path=[], level=None, number=None,
                      text=P1, fragments=_frags(P1), in_appendix=False)
    g = gold_doc()
    g = g.model_copy(update={"elements": [*g.elements, rep]})
    m = document_metrics(pred_doc(), g)
    assert m["order_n"] == 2 and m["order_concordance"] == 1.0
    # ... and so is one repeated in the prediction
    d = pred_doc()
    extra = d.blocks[1].model_copy(update={"id": "p000-b009", "order": 9})
    m = document_metrics(d.model_copy(update={"blocks": [*d.blocks, extra]}), gold_doc())
    assert m["order_n"] == 2


def _gt(id: str, label: str, cells: list[GoldCell]) -> GoldTable:
    return GoldTable(id=id, label=label, caption="c", n_rows=2, n_cols=2, header_rows=1,
                     cells=cells, in_appendix=False, nested=False)


def test_tables_matched_once_by_printed_label():
    gcells = gold_doc().tables[0].cells
    g = gold_doc(tables=[_gt("t4", "TABLE IV", gcells)])
    pc = [cell(0, 0, "Model"), cell(0, 1, "Acc"), cell(1, 0, "Ours"), cell(1, 1, "91.2")]
    d = mk_doc([], tables=[table("Table 4", pc, 2, 2)])
    al = {"fragments": {}, "caption_labels": {"t4": "Table 4"}}
    m = document_metrics(d, g, al)
    assert m["table_cell_f1"] == 1.0 and m["table_adj_f1"] == 1.0
    assert m["table_extra_pred"] == 0
    assert document_metrics(d, g)["table_cell_f1"] == 0.0  # no alignment: gold label only
    # two predicted "Table 4": only one is credited, the other is an extra prediction
    d2 = mk_doc([], tables=[table("Table 4", pc, 2, 2, id="a"),
                            table("Table 4", pc, 2, 2, id="b")])
    g2 = gold_doc(tables=[_gt("t4", "TABLE IV", gcells), _gt("t5", "Table 5", gcells)])
    m = document_metrics(d2, g2, al)
    assert m["table_cell_f1"] == 0.5 and m["table_adj_f1"] == 0.5
    assert m["table_extra_pred"] == 1


def test_cite_link_precision_counts_spurious_mentions():
    g = gold_doc(
        references=[GoldReference(id="bib.bib1", index=0, label="[1]",
                                  raw="A. Vaswani. Attention is all you need. 2017.",
                                  title="Attention is all you need", year="2017",
                                  first_author_surname="Vaswani", fields_source="bbl")],
        citations=[GoldCitation(id="c1", context_before="The first paragraph describes",
                                ref_ids=["bib.bib1"], element_id="e1")])

    def m(id: str, block: str, start: int) -> CitationMention:
        return CitationMention(id=id, block_id=block, start=start, end=start + 3, text="[1]",
                               style="numeric", ref_ids=["ref-0"], source="marker_match",
                               resolved=True)
    d = pred_doc(
        references=[ref("ref-0", 0, "[1] A. Vaswani. Attention is all you need. 2017.")],
        citations=[m("m1", "p000-b001", 30), m("m2", "p000-b002", 5),
                   m("m3", "p000-b002", 20), m("m4", "p000-b003", 5)])
    out = document_metrics(d, g)
    assert out["cite_link_precision"] == 0.25 and out["cite_link_recall"] == 1.0
    # a predicted mention is used at most once: two identical gold citations, one mention
    g2 = g.model_copy(update={"citations": [*g.citations, g.citations[0].model_copy(
        update={"id": "c2"})]})
    d2 = d.model_copy(update={"citations": d.citations[:1]})
    out = document_metrics(d2, g2)
    assert out["cite_link_recall"] == 0.5 and out["cite_link_precision"] == 1.0


def test_cost_reports_attempts_and_failed_attempts():
    d = mk_doc([("a", "paragraph", 0)],
               llm_stats={"layout": {"calls": 2, "cached": 0, "attempts": 4,
                                     "failed_attempts": 2, "prompt_tokens": 10,
                                     "completion_tokens": 5, "secs": 1.0},
                          "tables": {"calls": 0, "attempts": 1, "failed_attempts": 1}})
    m = document_metrics(d, None)
    assert m["llm_calls"] == 2 and m["llm_attempts"] == 5 and m["llm_failed_attempts"] == 3
    legacy = document_metrics(mk_doc([("a", "paragraph", 0)],
                                     llm_stats={"x": {"calls": 1}}), None)
    assert legacy["llm_attempts"] == 0 and legacy["llm_failed_attempts"] == 0
