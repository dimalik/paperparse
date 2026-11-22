"""Deterministic synthetic Document + matching PDF for the paperparse_ext tests."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pymupdf

from paperparse.model import (
    FLOW_ROLES, Author, Block, CitationMention, Cell, Claim, Diagnostic, Document, Equation,
    Evidence, Figure, FontSummary, Insights, Metadata, Page, PipelineInfo, Provenance,
    RefFields, Reference, ResultClaim, Section, SourceInfo, Table, XRef,
)

PAGE_W, PAGE_H = 612.0, 792.0

# (page, idx, role, text, section_id)
BLOCK_SPECS: list[tuple[int, int, str, str, str | None]] = [
    (0, 0, "title", "A Synthetic Study of Widget Alignment", None),
    (0, 1, "author_info", "Ada Example", None),
    (0, 2, "abstract",
     "We study widget alignment. Our method improves accuracy on the test set.", "sec-0000"),
    (0, 3, "heading", "1 Introduction", "sec-0001"),
    (0, 4, "paragraph",
     "Widget alignment was introduced in prior work [1]. Our main results are in Table 1. "
     "They hold across seeds.", "sec-0001"),
    (0, 5, "paragraph",
     "The objective is defined in Eq. (1). It is minimised by gradient descent.", "sec-0001"),
    (1, 0, "heading", "2 Method", "sec-0002"),
    (1, 1, "paragraph", "We define the alignment energy as follows.", "sec-0002"),
    (1, 2, "equation", "E = m c2 (1)", "sec-0002"),
    (1, 3, "paragraph", "The normaliser sums over all widgets.", "sec-0002"),
    (1, 4, "equation", "Z = sum i x i", "sec-0002"),
    (1, 5, "table_caption", "Table 1: Results on the test set.", None),
    (1, 6, "table_body", "Model Accuracy Speed Base 85.0 1.0 Ours 91.2 0.9", None),
    (2, 0, "heading", "3 Results", "sec-0003"),
    (2, 1, "paragraph", "Our model reaches 91.2 accuracy. The baseline reaches 85.0.", "sec-0003"),
    (2, 2, "figure_caption", "Figure 1: Overview of the method.", None),
    (2, 3, "heading", "References", "sec-0004"),
    (2, 4, "reference_entry",
     "[1] B. Sample. Prior Widget Work. Journal of Widgets, 2020.", "sec-0004"),
    (2, 5, "reference_entry",
     "[2] C. Tester. Another Widget Paper. Widget Letters, 2021.", "sec-0004"),
    (2, 6, "heading", "A Extra Derivation", "sec-0005"),
    (2, 7, "paragraph", "The bound follows directly.", "sec-0005"),
    (2, 8, "equation", "b <= a", "sec-0005"),
]


def _bid(page: int, idx: int) -> str:
    return f"p{page:03d}-b{idx:03d}"


def _bbox(idx: int) -> tuple[float, float, float, float]:
    y0 = 72.0 + 50 * idx
    return (72.0, y0, 540.0, y0 + 40.0)


def make_pdf(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page(width=PAGE_W, height=PAGE_H)
    for page, idx, _role, text, _sec in BLOCK_SPECS:
        rc = doc[page].insert_textbox(pymupdf.Rect(*_bbox(idx)), text,
                                        fontsize=8, fontname="helv")
        assert rc >= 0, f"text of {_bid(page, idx)} did not fit"
    doc.save(str(path))
    doc.close()
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_document(pdf_path: Path | None = None, *, hard: bool = True) -> Document:
    font = FontSummary(name="Helvetica", size=8.0, bold=False, italic=False)
    blocks: list[Block] = []
    order = 0
    for page, idx, role, text, sec in BLOCK_SPECS:
        bid = _bid(page, idx)
        o = None
        if role in FLOW_ROLES:
            o = order
            order += 1
        blocks.append(Block(
            id=bid, page=page, bbox=_bbox(idx), role=role, role_source="vlm", role_alt=None,
            role_conf=None, level=1 if role == "heading" else None, text=text,
            raw_lines=[text], line_ids=[f"{bid}-l0"], line_starts=[0], dehyph=[], anns=[],
            font=font, column=0, order=o, continues_to=None, section_id=sec,
            float_anchor=None, provenance=Provenance(source="text_layer", verified=True),
        ))
    by_id = {b.id: b for b in blocks}

    pages = [Page(index=i, width=612, height=792, rotation=0, text_layer="native",
                  zones=[], layout_source="vlm") for i in range(3)]

    def sec(id_, number, title, kind, heading, bids, page_start):
        return Section(id=id_, level=1, number=number, title=title, kind=kind,
                       heading_block_id=heading,
                       heading_block_ids=[heading] if heading else [],
                       block_ids=bids, children=[], parent=None, page_start=page_start,
                       toc_match=None)

    sections = [
        sec("sec-0000", None, "Abstract", "abstract", None, ["p000-b002"], 0),
        sec("sec-0001", "1", "Introduction", "body", "p000-b003",
            ["p000-b004", "p000-b005"], 0),
        sec("sec-0002", "2", "Method", "body", "p001-b000",
            ["p001-b001", "p001-b002", "p001-b003", "p001-b004"], 1),
        sec("sec-0003", "3", "Results", "body", "p002-b000", ["p002-b001"], 2),
        sec("sec-0004", None, "References", "references", "p002-b003",
            ["p002-b004", "p002-b005"], 2),
        sec("sec-0005", "A", "Extra Derivation", "appendix", "p002-b006",
            ["p002-b007", "p002-b008"], 2),
    ]

    rows = [["Model", "Accuracy", "Speed"], ["Base", "85.0", "1.0"], ["Ours", "91.2", "0.9"]]
    cells = [
        Cell(r=r, c=c, rs=1, cs=1, text=t, bbox=None, is_header=(r == 0), anns=[],
             word_ids=[], grounded=not (hard and r == 2 and c == 2))
        for r, row in enumerate(rows) for c, t in enumerate(row)
    ]
    cap = by_id["p001-b005"]
    table = Table(
        id="tbl-01", label="Table 1", number="1", page=1, bbox=by_id["p001-b006"].bbox,
        caption_block_ids=["p001-b005"], caption_text=cap.text,
        body_block_ids=["p001-b006"], n_rows=3, n_cols=3, header_rows=1, cells=cells,
        structure_source="vlm",
        flags=["inconsistent", "ungrounded_cells:1"] if hard else [],
    )

    figure = Figure(
        id="fig-01", label="Figure 1", number="1", page=2, bbox=(72, 300, 540, 500),
        bbox_source="vlm", caption_block_ids=["p002-b002"],
        caption_text=by_id["p002-b002"].text, text_block_ids=[], panels=[],
    )

    def eq(id_, bid, number, latex, score, validated):
        b = by_id[bid]
        return Equation(id=id_, page=b.page, bbox=b.bbox, block_id=bid, number=number,
                        glyphs=b.text, latex=latex, latex_source="vlm",
                        validation_score=score, validated=validated)

    equations = [
        eq("eq-001", "p001-b002", "1", "E = mc^2", 0.95, True),
        eq("eq-002", "p001-b004", None, "Z = \\sum_i x_i",
           0.31 if hard else 0.9, not hard),
        eq("eq-003", "p002-b008", None, "b \\le a", 0.9, True),
    ]

    def ref(id_, index, label, bid, authors, title, venue, year):
        b = by_id[bid]
        raw = b.text
        spans = {
            "authors": [(raw.index(a), raw.index(a) + len(a)) for a in authors],
            "title": [(raw.index(title), raw.index(title) + len(title))],
            "venue": [(raw.index(venue), raw.index(venue) + len(venue))],
            "year": [(raw.index(year), raw.index(year) + len(year))],
        }
        return Reference(
            id=id_, index=index, label=label, block_ids=[bid], raw=raw,
            fields=RefFields(authors=authors, title=title, venue=venue, year=year),
            field_spans=spans, parse_source="llm", flags=[], line_ids=list(b.line_ids),
        )

    references = [
        ref("ref-001", 0, "1", "p002-b004", ["B. Sample"], "Prior Widget Work",
            "Journal of Widgets", "2020"),
        ref("ref-002", 1, "2", "p002-b005", ["C. Tester"], "Another Widget Paper",
            "Widget Letters", "2021"),
    ]

    t4 = by_id["p000-b004"].text
    s = t4.index("[1]")
    citations = [CitationMention(id="cit-001", block_id="p000-b004", start=s, end=s + 3,
                                 text="[1]", style="numeric", ref_ids=["ref-001"],
                                 source="marker_match", resolved=True)]

    def xref(bid, text, kind, target):
        st = by_id[bid].text.index(text)
        return XRef(block_id=bid, start=st, end=st + len(text), text=text,
                    target_kind=kind, target_id=target)

    xrefs = [xref("p000-b004", "Table 1", "table", "tbl-01"),
             xref("p000-b005", "Eq. (1)", "equation", "eq-001")]

    metadata = Metadata(
        title=by_id["p000-b000"].text, title_block_ids=["p000-b000"],
        authors=[Author(name="Ada Example", marks=[], affiliations=[], email=None,
                        spans={"name": ("p000-b001", 0, 11)})],
        abstract_block_ids=["p000-b002"], keywords=[],
    )

    insights = Insights(
        tldr=Claim(
            statement="A method for widget alignment that improves accuracy.",
            evidence=[Evidence(block_id="p000-b002", table_id=None,
                               quote="We study widget alignment.", start=0, end=26,
                               grounded=True)],
            supported=True, provenance="llm_generated"),
        results=[ResultClaim(
            statement="The model reaches 91.2 accuracy on the test set.",
            evidence=[Evidence(block_id=None, table_id="tbl-01", quote="91.2", start=None,
                               end=None, grounded=False)],
            supported=True, provenance="llm_generated", metric="accuracy", value="91.2",
            dataset=None, baseline=None, numbers_supported=True)],
    )

    diagnostics = []
    if hard:
        diagnostics = [
            Diagnostic(severity="warn", code="equation_unvalidated", stage="equations",
                       message="synthetic", page=1, block_id="p001-b004"),
            Diagnostic(severity="warn", code="table_inconsistent", stage="tables",
                       message="synthetic", page=1, block_id=None),
            Diagnostic(severity="info", code="tables_truncation_retry", stage="tables",
                       message="synthetic", page=1, block_id=None),
            Diagnostic(severity="warn", code="page_layout_fallback", stage="page_layout",
                       message="synthetic", page=2, block_id=None),
        ]

    if pdf_path is None:
        source = SourceInfo(path="synthetic.pdf", sha256="0" * 64, n_pages=3,
                            pdf_metadata={}, has_text_layer=True)
    else:
        source = SourceInfo(path=str(pdf_path), sha256=_sha256(pdf_path), n_pages=3,
                            pdf_metadata={}, has_text_layer=True)

    pipeline = PipelineInfo(version="0.1.0", model_tag="qwen3.8-27b-q4kxl",
                            config_hash="000000000000", prompt_versions={},
                            stage_methods={}, llm_stats={})

    return Document(
        schema_version="1.0", source=source, pipeline=pipeline, pages=pages, blocks=blocks,
        sections=sections, tables=[table], figures=[figure], equations=equations,
        footnotes=[], references=references, citations=citations, xrefs=xrefs, links=[],
        resources=[], metadata=metadata, insights=insights, diagnostics=diagnostics,
    )
