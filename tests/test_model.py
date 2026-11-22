"""Tests for the Document model (PKG-02, DESIGN §3)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from paperparse import model as m
from paperparse.model import (
    FLOAT_ROLES, FLOW_ROLES, FURNITURE_ROLES, Author, Block, Cell, CitationMention, Claim,
    Diagnostic, Document, Equation, Evidence, Figure, FontSummary, Footnote, InlineAnn,
    Insights, Link, Metadata, Page, Panel, PipelineInfo, Provenance, Reference, RefFields,
    Resource, ResultClaim, Section, Site, SourceInfo, Table, XRef, Zone,
)

ROOT = Path(__file__).resolve().parents[1]


def _block(idx: int, *, page: int = 0, order: int | None = None, text: str | None = None,
           **kw) -> Block:
    text = text if text is not None else f"block {idx} text"
    return Block(
        id=f"p{page:03d}-b{idx:03d}", page=page, bbox=(10.0, 20.5, 300.25, 40.0),
        text=text, raw_lines=[text], line_ids=[f"p{page:03d}-l{idx:04d}"], line_starts=[0],
        font=FontSummary(name="Times", size=10.0, bold=False, italic=False),
        provenance=Provenance(source="text_layer"), order=order, **kw,
    )


def _source() -> SourceInfo:
    return SourceInfo(path="papers/x.pdf", sha256="ab" * 32, n_pages=2,
                      pdf_metadata={"title": "X"}, has_text_layer=True)


def _pipeline() -> PipelineInfo:
    return PipelineInfo(version="0.1.0", model_tag="qwen", config_hash="0123456789ab",
                        prompt_versions={"page_layout": "page_layout/v1"},
                        stage_methods={"page_layout": "vlm"},
                        llm_stats={"page_layout": {"calls": 2, "cached": 1, "secs": 3.5}})


def full_document() -> Document:
    """A Document holding at least one instance of every model class."""
    claim = Claim(statement="It works.",
                  evidence=[Evidence(block_id="p000-b001", table_id=None, quote="works",
                                     start=3, end=8, grounded=True)],
                  supported=True, provenance="llm_generated")
    result = ResultClaim(statement="BLEU 28.4", evidence=[], supported=False,
                         provenance="llm_generated", metric="BLEU", value="28.4",
                         dataset="WMT14", baseline=None, numbers_supported=False)
    blocks = [
        _block(0, order=0, text="Title", role="title", role_source="rules", role_conf=0.9),
        _block(1, order=1, text="It works well.", role="paragraph", role_source="vlm",
               role_alt="abstract", anns=[InlineAnn(start=3, end=8, kind="cite",
                                                    target="ref-000")],
               dehyph=[2], column=0, continues_to="p001-b000", section_id="sec-0000"),
        _block(2, text="Footnote", role="footnote", float_anchor="p000-b001"),
        _block(0, page=1, order=2, text="continued", role="paragraph"),
    ]
    return Document(
        schema_version="1.0", source=_source(), pipeline=_pipeline(),
        pages=[Page(index=0, width=612.0, height=792.0, rotation=0, text_layer="native",
                    zones=[Zone(bbox=(0, 0, 612, 792),
                                columns=[(0, 0, 300, 792), (312, 0, 612, 792)])],
                    layout_source="hybrid")],
        blocks=blocks,
        sections=[Section(id="sec-0000", level=1, number="1", title="Intro", kind="body",
                          heading_block_id=None, block_ids=["p000-b001"], children=[],
                          parent=None, page_start=0, toc_match=None)],
        tables=[Table(id="tbl-01", label="Table 1", number="1", page=0, bbox=(1, 2, 3, 4),
                      caption_block_ids=[], caption_text="Table 1: x", body_block_ids=[],
                      n_rows=1, n_cols=1, header_rows=1,
                      cells=[Cell(r=0, c=0, text="a", bbox=None, word_ids=["p000-w0001"])],
                      structure_source="vlm", flags=["row_overlap"])],
        figures=[Figure(id="fig-01", label=None, number=None, page=0, bbox=(0, 0, 0, 0),
                        bbox_source="fused", caption_block_ids=[], caption_text="",
                        text_block_ids=[], panels=[Panel(label="a", bbox=(1, 1, 2, 2))])],
        equations=[Equation(id="eq-001", page=0, bbox=(1, 2, 3, 4), block_id="p000-b001",
                            number="1", glyphs="x=y", latex="x=y", latex_source="vlm",
                            validation_score=0.75, validated=True)],
        footnotes=[Footnote(id="fn-01", page=0, marker="1", block_ids=["p000-b002"],
                            text="Footnote", kind="body",
                            ref_sites=[Site(block_id="p000-b001", start=0, end=1)])],
        references=[Reference(id="ref-000", index=0, label="[1]", block_ids=[], raw="A. 2017.",
                              fields=RefFields(authors=["A."], year="2017"),
                              field_spans={"authors": [(0, 2)], "year": [(3, 7)]},
                              parse_source="llm")],
        citations=[CitationMention(id="cit-0", block_id="p000-b001", start=3, end=8,
                                   text="works", style="numeric", ref_ids=["ref-000"],
                                   source="pdf_link", resolved=True)],
        xrefs=[XRef(block_id="p000-b001", start=0, end=2, text="It", target_kind="figure",
                    target_id="fig-01")],
        links=[Link(url="https://github.com/x/y", page=0, bbox=None, block_id=None,
                    start=None, end=None, source="text")],
        resources=[Resource(kind="code_repo", url="https://github.com/x/y", host="github.com",
                            block_ids=[], in_footnote=False, own=None)],
        metadata=Metadata(title="Title", title_block_ids=["p000-b000"],
                          authors=[Author(name="Ann", email="a@x.org",
                                          spans={"name": ("p000-b000", 0, 3)})]),
        insights=Insights(tldr=claim, contributions=[claim], results=[result],
                          datasets=["WMT14"]),
        diagnostics=[Diagnostic(severity="warn", code="c", stage="s", message="m",
                                page=None, block_id=None)],
    )


# ---------------------------------------------------------------- roles

def test_role_sets_partition():
    roles = set(m.Role.__args__)  # type: ignore[attr-defined]
    assert len(roles) == 21
    assert FLOW_ROLES | FLOAT_ROLES | FURNITURE_ROLES == roles - {"unknown"}
    assert not (FLOW_ROLES & FLOAT_ROLES or FLOW_ROLES & FURNITURE_ROLES
                or FLOAT_ROLES & FURNITURE_ROLES)
    assert "other" in FLOW_ROLES
    assert isinstance(FLOW_ROLES, frozenset)


# ---------------------------------------------------------------- strictness, defaults

@pytest.mark.parametrize("cls,data", [
    (Block, lambda: _block(0).model_dump()),
    (Table, lambda: full_document().tables[0].model_dump()),
])
def test_unknown_fields_rejected(cls, data):
    d = data()
    cls.model_validate(d)
    d["bogus"] = 1
    with pytest.raises(ValidationError):
        cls.model_validate(d)


def test_block_defaults():
    b = _block(0)
    assert b.role == "unknown" and b.role_source == "none"
    assert b.role_alt is None and b.order is None and b.dehyph == [] and b.anns == []
    assert b.provenance.verified is False


def test_no_arg_constructible():
    assert Metadata().authors == [] and Metadata().title is None
    assert Insights().tldr is None and Insights().results == []
    assert RefFields().authors == [] and RefFields().doi is None


def test_mutable_defaults_not_shared():
    a, b = Metadata(), Metadata()
    a.keywords.append("x")
    assert b.keywords == []


def test_nullable_fields_without_default_are_required():
    with pytest.raises(ValidationError):
        Cell(r=0, c=0, text="x")  # bbox: BBox|None has no default in §3


def test_result_claim_subclasses_claim():
    assert issubclass(ResultClaim, Claim)


def test_invalid_literal_rejected():
    with pytest.raises(ValidationError):
        _block(0, role="sidebar")


def test_zero_area_bbox_allowed():
    b = Block.model_validate({**_block(0).model_dump(), "bbox": (0, 0, 0, 0)})
    assert b.bbox == (0, 0, 0, 0)
    b = Block.model_validate({**_block(0).model_dump(), "bbox": (3, 4, 3, 9)})
    assert b.bbox == (3, 4, 3, 9)


@pytest.mark.parametrize("bbox", [
    (5, 0, 1, 1),                      # x0 > x1
    (0, 5, 1, 1),                      # y0 > y1
    (5, 5, 1, 1),
    (float("nan"), 0, 1, 1),
    (0, 0, float("nan"), 1),
    (0, float("inf"), 1, 1),
    (0, 0, 1, float("-inf")),
])
def test_invalid_bbox_rejected(bbox):
    with pytest.raises(ValidationError):
        Block.model_validate({**_block(0).model_dump(), "bbox": bbox})


def test_invalid_bbox_rejected_everywhere():
    with pytest.raises(ValidationError):
        Zone(bbox=(0, 0, 10, 10), columns=[(4, 0, 1, 10)])
    fig = full_document().figures[0].model_dump()
    Figure.model_validate(fig)  # the unmodified figure is valid
    with pytest.raises(ValidationError):
        Figure.model_validate({**fig, "bbox": (0, float("nan"), 1, 1)})


def _page(**kw):
    data = dict(index=0, width=612.0, height=792.0, rotation=0, text_layer="native", zones=[])
    data.update(kw)
    return Page(**data)


def test_page_size_valid():
    assert _page().width == 612.0
    assert _page(width=0.5, height=1e-3).height == 1e-3


@pytest.mark.parametrize("kw", [
    {"width": 0}, {"height": 0}, {"width": -1.0}, {"height": -612.0},
    {"width": float("nan")}, {"height": float("inf")}, {"width": float("inf")},
])
def test_page_size_invalid(kw):
    with pytest.raises(ValidationError):
        _page(**kw)


def test_document_json_with_bad_bbox_rejected():
    doc = full_document()
    data = json.loads(doc.model_dump_json())
    data["blocks"][0]["bbox"] = [10, 0, 1, 1]
    with pytest.raises(ValidationError):
        Document.model_validate(data)


# ---------------------------------------------------------------- serialization

def test_bbox_rounded_on_serialization():
    b = Block.model_validate({**_block(0).model_dump(), "bbox": (1.23456, 2.0, 3.005, 4.999)})
    assert json.loads(b.model_dump_json())["bbox"] == [1.23, 2.0, round(3.005, 2), 5.0]
    assert b.bbox[0] == 1.23456  # in-memory value untouched


def test_roundtrip_full_document():
    doc = full_document()
    s = doc.to_json()
    assert Document.from_json(s) == doc
    assert Document.from_json(doc.to_json(indent=2)) == doc


def test_roundtrip_through_file(tmp_path):
    doc = full_document()
    p = tmp_path / "doc.json"
    s = doc.to_json(p)
    assert p.read_text(encoding="utf-8") == s
    assert Document.from_json(p) == doc
    assert Document.from_json(str(p)) == doc


def test_roundtrip_equal_after_index_built():
    doc = full_document()
    doc.block("p000-b001")
    assert Document.from_json(doc.to_json()) == doc
    assert "_block_index" not in doc.to_json()


def test_from_json_bad_input():
    with pytest.raises(ValidationError):
        Document.from_json("{not json")
    with pytest.raises(ValidationError):
        Document.from_json("x" * 5000)  # too long to be a path -> parsed as JSON


def test_empty_document():
    d = Document.empty(_source(), _pipeline())
    assert d.schema_version == "1.0" and d.blocks == [] and d.insights is None
    assert d.metadata == Metadata()
    assert Document.from_json(d.to_json()) == d


# ---------------------------------------------------------------- helpers

def test_block_lookup_and_missing():
    doc = full_document()
    assert doc.block("p001-b000").text == "continued"
    with pytest.raises(KeyError):
        doc.block("missing")


def test_block_index_rebuilt_after_changes():
    doc = full_document()
    doc.block("p000-b000")
    doc.blocks.append(_block(5, page=1))
    assert doc.block("p001-b005").id == "p001-b005"
    doc.blocks[0] = _block(9)  # same length, replaced in place
    assert doc.block("p000-b009").id == "p000-b009"
    with pytest.raises(KeyError):
        doc.block("p000-b000")


def test_flow_blocks_and_text():
    doc = full_document()
    doc.blocks.reverse()
    fb = doc.flow_blocks()
    assert [b.order for b in fb] == [0, 1, 2]
    assert all(b.order is not None for b in fb)
    assert doc.flow_text() == "Title\n\nIt works well.\n\ncontinued"
    assert doc.flow_text(sep=" ") == "Title It works well. continued"


# ---------------------------------------------------------------- schema CLI

def test_schema_cli_matches_committed_file():
    out = subprocess.run([sys.executable, "-m", "paperparse.model", "--schema"],
                         capture_output=True, text=True, check=True).stdout
    assert out == (ROOT / "docs" / "document.schema.json").read_text(encoding="utf-8")
    schema = json.loads(out)
    assert schema["title"] == "Document"
    assert schema["additionalProperties"] is False


# ---------------------------------------------------------------- PKG-116 inline math

def test_inline_ann_latex_omitted_when_none():
    a = m.InlineAnn(start=0, end=1, kind="math")
    assert "latex" not in json.loads(a.model_dump_json())
    b = m.InlineAnn(start=0, end=1, kind="math", latex=r"\alpha")
    assert json.loads(b.model_dump_json())["latex"] == r"\alpha"
    assert m.InlineAnn.model_validate_json(b.model_dump_json()) == b
    assert m.InlineAnn.model_validate_json(a.model_dump_json()) == a


def test_pipeline_inline_math_omitted_when_none():
    p = m.PipelineInfo(version="0", model_tag=None, config_hash="h", prompt_versions={},
                       stage_methods={}, llm_stats={})
    assert "inline_math" not in json.loads(p.model_dump_json())
    info = m.InlineMathInfo(model="k", display_name="K", source="org/k", revision="r" * 40,
                            license_name="L", license_url="https://x.org/L",
                            license_sha256="ab" * 32, n_latex=3)
    q = p.model_copy(update={"inline_math": info})
    js = json.loads(q.model_dump_json())
    assert js["inline_math"] == info.model_dump()
    assert m.PipelineInfo.model_validate_json(q.model_dump_json()) == q
    with pytest.raises(ValidationError):
        m.InlineMathInfo(model="k", license_name="L", n_latex=1)  # license_url required
    with pytest.raises(ValidationError):
        m.InlineMathInfo(model="k", license_name="L", license_url="u", n_latex=1, extra=1)
