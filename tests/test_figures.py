"""Unit tests for stage `figures` (PKG-19, DESIGN §23.1) — no network, no LLM server."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from paperparse import pipeline
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.layout.regions import Region
from paperparse.llm import FakeLLM
from paperparse.model import FLOW_ROLES, Panel
from paperparse.stages import figures as fig
from paperparse.stages import page_layout as pl
from test_page_layout import B, by_page, check_invariants, fresh, rule_answer, run_with

SRC = Path(__file__).resolve().parents[1] / "src" / "paperparse" / "stages" / "figures.py"
CAP = B(1, "b004")  # "Figure 1: ..." on page 1 of synth_two_col (figure_caption)
ZERO = (0.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------- helpers

@pytest.fixture(scope="module")
def two(synth_two_col):
    return synth_two_col


def no_llm(pdf: Path, **cfg) -> ParseContext:
    """Pipeline up to `page_layout` without an LLM (one region per caption block)."""
    ctx = fresh(pdf, **cfg)
    pl.run(ctx)
    return ctx


def region(page: int = 1, *, caps=(), content=(), label=None, panels=(), bbox=None) -> Region:
    return Region(kind="figure", label=label, page=page, bbox_vlm=bbox,
                  caption_ids=list(caps), content_ids=list(content), panels=list(panels))


def diags(ctx: ParseContext, code: str) -> list:
    return [d for d in ctx.doc.diagnostics if d.code == code]


# ---------------------------------------------------------------- caption_label

@pytest.mark.parametrize("text,expect", [
    ("Figure 3: Results on the dev set.", ("Figure 3", "3")),
    ("Fig. 2. Overview", ("Figure 2", "2")),
    ("FIGURE 4 COMPARISON", ("Figure 4", "4")),
    ("Table A.1: Hyper-parameters", ("Table A.1", "A.1")),
    ("Figure IV: x", ("Figure IV", "IV")),
    ("Figure shows the results", None),
    ("As shown in Figure 3: no", None),
    ("", None),
])
def test_caption_label(text, expect):
    assert fig.caption_label(text) == expect


# ---------------------------------------------------------------- acceptance cases

def test_region_with_caption_and_content(two):
    pdf, spec = two
    ctx = no_llm(pdf)
    para = B(1, "b003")
    assert ctx.doc.block(para).role == "paragraph" and para in ctx.page_order[1]
    ctx.regions[1] = [region(caps=[CAP], content=[para])]
    fig.run(ctx)
    (f,) = ctx.doc.figures
    assert (f.id, f.label, f.number, f.page) == ("fig-01", "Figure 1", "1", 1)
    assert f.caption_text == spec.figure_caption
    assert f.caption_block_ids == [CAP] and f.text_block_ids == [para]
    b = ctx.doc.block(para)
    assert (b.role, b.role_source, b.role_alt) == ("figure_text", "merged", "paragraph")
    assert para not in ctx.page_order[1]
    assert f.bbox_source == "vlm" and f.bbox == ZERO and f.panels == []
    assert ctx.stage_methods["figures"] == "vlm"
    check_invariants(ctx)


def test_region_with_panels_and_no_box(two):
    ctx = no_llm(two[0])
    ctx.regions[1] = [region(caps=[CAP], panels=["a", "b"])]
    fig.run(ctx)
    (f,) = ctx.doc.figures
    assert f.panels == [Panel(label="a", bbox=ZERO), Panel(label="b", bbox=ZERO)]
    assert f.bbox == ZERO and f.bbox_source == "vlm"
    assert ctx.stage_methods["figures"] == "vlm"


def test_region_box_is_copied_as_metadata(two):
    ctx = no_llm(two[0])
    ctx.regions[1] = [region(caps=[CAP], bbox=(10.0, 20.0, 300.0, 400.0))]
    fig.run(ctx)
    assert ctx.doc.figures[0].bbox == (10.0, 20.0, 300.0, 400.0)
    assert ctx.stage_methods["figures"] == "rules"   # no content, no panels


def test_caption_without_region(two):
    pdf, spec = two
    ctx = no_llm(pdf)
    ctx.regions = {}
    fig.run(ctx)
    (f,) = ctx.doc.figures
    assert (f.label, f.number, f.page) == ("Figure 1", "1", 1)
    assert f.caption_block_ids == [CAP] and f.caption_text == spec.figure_caption
    assert f.text_block_ids == [] and f.bbox == ZERO
    assert ctx.stage_methods["figures"] == "rules"


def test_no_llm_fallback_regions_yield_figures(two):
    ctx = no_llm(two[0])
    assert [r.kind for r in ctx.regions[1]] == ["figure", "table"]
    fig.run(ctx)
    (f,) = ctx.doc.figures          # the table region is ignored here
    assert f.label == "Figure 1" and f.caption_block_ids == [CAP]
    assert not diags(ctx, "float_dropped")


def test_duplicate_label_merged(two):
    ctx = no_llm(two[0])
    p2, p3 = B(1, "b002"), B(1, "b003")
    ctx.regions[1] = [region(caps=[CAP], content=[p2], label="Figure 1"),
                      region(content=[p3], label="Figure 1")]
    fig.run(ctx)
    (f,) = ctx.doc.figures
    assert f.label == "Figure 1" and f.text_block_ids == [p2, p3]
    assert len(diags(ctx, "figure_duplicate_label")) == 1
    assert diags(ctx, "figure_duplicate_label")[0].severity == "info"
    assert p3 not in ctx.page_order[1]


def test_same_label_on_different_pages_kept(two):
    ctx = no_llm(two[0])
    ctx.regions[0] = [region(page=0, content=[B(0, "b013")], label="Figure 1")]
    fig.run(ctx)
    assert [(f.id, f.page, f.label) for f in ctx.doc.figures] == [
        ("fig-01", 0, "Figure 1"), ("fig-02", 1, "Figure 1")]
    assert not diags(ctx, "figure_duplicate_label")


def test_empty_region_dropped(two):
    ctx = no_llm(two[0])
    ctx.regions[1] = [region(), region(panels=["a"])]
    fig.run(ctx)
    (f,) = ctx.doc.figures          # only the unclaimed caption remains
    assert f.caption_block_ids == [CAP] and f.panels == []
    ds = diags(ctx, "float_dropped")
    assert len(ds) == 2 and all(d.severity == "info" and d.page == 1 for d in ds)


def test_region_label_used_without_caption_block(two):
    ctx = no_llm(two[0])
    para = B(1, "b003")
    ctx.regions[1] = [region(caps=[B(1, "b002")], content=[para], label="Fig. 7")]
    fig.run(ctx)
    f = ctx.doc.figures[0]
    # b002 is a paragraph, not a figure_caption: not a caption block of the figure
    assert f.caption_block_ids == [] and f.caption_text == ""
    assert (f.label, f.number) == ("Figure 7", "7")
    assert ctx.doc.figures[1].caption_block_ids == [CAP]   # the unclaimed caption


def test_caption_block_used_once(two):
    ctx = no_llm(two[0])
    p2, p3 = B(1, "b002"), B(1, "b003")
    ctx.regions[1] = [region(caps=[CAP], content=[p2]), region(caps=[CAP], content=[p3])]
    fig.run(ctx)
    a, b = ctx.doc.figures
    assert a.caption_block_ids == [CAP] and a.label == "Figure 1"
    assert b.caption_block_ids == [] and b.label is None and b.text_block_ids == [p3]
    assert [f.id for f in ctx.doc.figures] == ["fig-01", "fig-02"]


def test_other_region_kinds_ignored(two):
    ctx = no_llm(two[0])
    ctx.regions[1] = [Region(kind="table", label=None, page=1, bbox_vlm=None,
                             caption_ids=[], content_ids=[B(1, "b003")])]
    fig.run(ctx)
    assert ctx.doc.block(B(1, "b003")).role == "paragraph"
    assert [f.caption_block_ids for f in ctx.doc.figures] == [[CAP]]


def test_content_kept_in_flow_by_role_policy(two):
    ctx = no_llm(two[0], role_policy="rules")
    para, head = B(1, "b003"), B(1, "b001")
    ctx.regions[1] = [region(caps=[CAP], content=[para, head])]
    fig.run(ctx)
    (f,) = ctx.doc.figures
    assert f.text_block_ids == []
    assert ctx.doc.block(para).role == "paragraph" and para in ctx.page_order[1]
    assert ctx.doc.block(head).role == "heading" and head in ctx.page_order[1]
    check_invariants(ctx)


def test_protected_heading_never_becomes_figure_text(two):
    ctx = no_llm(two[0])                 # default policy "vlm"
    head = B(1, "b001")
    ctx.regions[1] = [region(caps=[CAP], content=[head, B(1, "b003")])]
    fig.run(ctx)
    assert ctx.doc.block(head).role == "heading" and head in ctx.page_order[1]
    assert ctx.doc.figures[0].text_block_ids == [B(1, "b003")]


# ---------------------------------------------------------------- with the VLM (FakeLLM)

def test_from_fake_vlm_floats(two):
    pdf, spec = two
    ctx = fresh(pdf)
    fl = [{"kind": "figure", "label": "Bogus 9", "caption_ids": ["b004"],
           "content_ids": ["b003"], "panels": ["a", "b"], "bbox_2d": [100, 200, 500, 600]}]
    run_with(ctx, {1: rule_answer(ctx, 1, floats=fl)})
    fig.run(ctx)
    (f,) = ctx.doc.figures
    assert (f.label, f.number, f.caption_text) == ("Figure 1", "1", spec.figure_caption)
    assert f.text_block_ids == [B(1, "b003")]
    assert ctx.doc.block(B(1, "b003")).role == "figure_text"
    assert B(1, "b003") not in ctx.page_order[1]
    pg = ctx.doc.pages[1]
    assert f.bbox == pytest.approx((0.1 * pg.width, 0.2 * pg.height,
                                    0.5 * pg.width, 0.6 * pg.height))
    assert [p.label for p in f.panels] == ["a", "b"]
    assert ctx.stage_methods["figures"] == "vlm"
    check_invariants(ctx)


def test_pipeline_fake_llm_no_dangling_ids(two):
    pdf, spec = two
    ctx = fresh(pdf)
    fl = [{"kind": "figure", "caption_ids": ["b004"], "content_ids": ["b003"],
           "panels": ["a"]}]
    answers = {p: rule_answer(ctx, p) for p in ctx.rule_order}
    answers[1] = rule_answer(ctx, 1, floats=fl)
    stages: list[str] = []

    def responder(messages, **kw):
        stages.append(kw.get("stage"))
        return by_page(answers)(messages, **kw)

    doc = pipeline.parse(pdf, Config(), llm=FakeLLM(responder))
    assert "page_layout" in stages and "figures" not in stages  # figures makes no call
    (f,) = doc.figures
    assert f.label == "Figure 1" and f.text_block_ids == [B(1, "b003")]
    assert doc.pipeline.stage_methods["figures"] == "vlm"
    assert not [d for d in doc.diagnostics if d.code == "dangling_id"]
    assert not [d for d in doc.diagnostics if d.stage == "figures" and d.severity != "info"]


# ---------------------------------------------------------------- attention, no LLM

@pytest.mark.needs_paper
def test_attention_no_llm(attention_pdf):
    doc = pipeline.parse(attention_pdf, Config(use_llm=False), llm=None)
    labels = [f.label for f in doc.figures]
    assert labels == [f"Figure {i}" for i in range(1, 6)]
    for f in doc.figures:
        (cid,) = f.caption_block_ids
        cap = doc.block(cid)
        assert cap.role == "figure_caption" and f.page == cap.page
        assert f.caption_text == cap.text
    assert not [d for d in doc.diagnostics if d.code == "dangling_id"]
    assert not [d for d in doc.diagnostics if d.stage == "figures" and d.severity != "info"]
    assert doc.pipeline.stage_methods["figures"] == "rules"
    assert all(b.role in FLOW_ROLES or b.order is None for b in doc.blocks)


# ---------------------------------------------------------------- P11 guard

def test_no_geometry_imports():
    tree = ast.parse(SRC.read_text())
    mods = set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    assert not any(m.startswith("paperparse.pdf") for m in mods)
    assert not any(m == "paperparse.geometry" for m in mods)
    src = SRC.read_text()
    for word in ("ImageAtom", "DrawingCluster", "RuleLine", "candidate_ids", "iou"):
        assert word not in src
