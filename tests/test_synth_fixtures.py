"""Sanity tests for the synthetic PDFs (raw PyMuPDF only, no paperparse imports)."""

import re

import pymupdf
import pytest

from fixtures.synth import (
    TWO_COL_ZONES,
    make_single_column_pdf,
    make_two_column_pdf,
)


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


def layer_text(path, spec) -> str:
    """Whitespace-free text layer with the recorded hyphen cases fused."""
    with pymupdf.open(path) as doc:
        text = squash("".join(p.get_text() for p in doc))
    for case in getattr(spec, "hyphen_cases", []):
        text = text.replace(case["line_end"] + case["line_start"], case["fused"])
    return text


def two_col_zone_lines(path, spec):
    """Yield (page_no, line bbox, text) for lines inside the two-column zones."""
    with pymupdf.open(path) as doc:
        for pno, zones in TWO_COL_ZONES.items():
            for block in doc[pno].get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    x0, y0, x1, y1 = line["bbox"]
                    cy = (y0 + y1) / 2
                    if any(z0 <= cy <= z1 for z0, z1 in zones):
                        text = "".join(s["text"] for s in line["spans"])
                        yield pno, (x0, y0, x1, y1), text


def test_page_counts(synth_two_col, synth_single) -> None:
    for (path, spec), n in ((synth_two_col, 2), (synth_single, 1)):
        with pymupdf.open(path) as doc:
            assert len(doc) == n == spec.n_pages
            assert all(p.rect.width == 612 and p.rect.height == 792 for p in doc)


def test_deterministic(tmp_path) -> None:
    for make in (make_two_column_pdf, make_single_column_pdf):
        path = tmp_path / f"{make.__name__}.pdf"
        spec_a = make(path)
        with pymupdf.open(path) as doc:
            text_a = [p.get_text() for p in doc]
        spec_b = make(path)
        with pymupdf.open(path) as doc:
            text_b = [p.get_text() for p in doc]
        assert text_a == text_b
        assert spec_a == spec_b


@pytest.mark.parametrize("fixture", ["synth_two_col", "synth_single"])
def test_flow_in_text_layer(fixture, request) -> None:
    path, spec = request.getfixturevalue(fixture)
    text = layer_text(path, spec)
    assert spec.flow and spec.title in spec.flow
    for s in spec.flow:
        assert squash(s) in text, s
    for s in spec.furniture:
        assert squash(s) in text, s
    for fn in spec.footnotes:
        assert squash(fn["text"]) in text
        assert squash(fn["marker"]) in text
    # every role key and role name is recorded for known blocks
    for block, role in spec.roles.items():
        assert squash(block) in text, block
        assert role in {
            "title", "author_info", "abstract", "heading", "paragraph", "equation",
            "reference_entry", "figure_caption", "table_caption", "footnote",
            "page_header", "page_number",
        }


def test_two_col_floats_and_references_in_text_layer(synth_two_col) -> None:
    path, spec = synth_two_col
    text = layer_text(path, spec)
    assert squash(spec.figure_caption) in text
    assert squash(spec.table_caption) in text
    for row in spec.table_grid:
        for cell in row:
            assert squash(cell) in text, cell
    for ref in spec.references:
        assert squash(ref) in text, ref
    assert len(spec.table_grid) == 4 and all(len(r) == 3 for r in spec.table_grid)
    assert spec.table_grid[0] == ["Model", "BLEU", "Params"]
    assert [c["ref_index"] for c in spec.citations] == [0, 1]
    for c in spec.citations:
        assert squash(c["context_before"] + c["text"]) in text


def test_table_cells_inside_table_bbox(synth_two_col) -> None:
    path, spec = synth_two_col
    x0, y0, x1, y1 = spec.table_bbox
    with pymupdf.open(path) as doc:
        page = doc[spec.table_page]
        for row in spec.table_grid:
            for cell in row:
                hits = [r for r in page.search_for(cell) if r.x0 >= x0 and r.x1 <= x1]
                assert hits, cell
                assert any(r.y0 >= y0 and r.y1 <= y1 + 1 for r in hits), cell
        # three horizontal rules inside the table bbox
        rules = [
            d for d in page.get_drawings()
            if abs(d["rect"].y0 - d["rect"].y1) < 1 and d["rect"].x1 - d["rect"].x0 > 200
        ]
        assert len(rules) == 3
        assert all(abs(d["width"] - 0.6) < 1e-6 for d in rules)


def test_links(synth_two_col) -> None:
    path, spec = synth_two_col
    with pymupdf.open(path) as doc:
        links0 = doc[0].get_links()
        goto = [lk for lk in links0 if lk["kind"] == pymupdf.LINK_GOTO]
        assert len(goto) == 2
        assert all(lk["page"] == 1 for lk in goto)
        # the link rects sit over the "[1]" / "[2]" words of page 0
        for lk, tok in zip(sorted(goto, key=lambda k: k["from"].y0), ["[1]", "[2]"]):
            words = doc[0].get_text("words", clip=lk["from"] + (-1, -1, 1, 1))
            assert any(w[4].startswith(tok) for w in words), (tok, words)
        uri = [lk for lk in doc[1].get_links() if lk["kind"] == pymupdf.LINK_URI]
        assert [lk["uri"] for lk in uri] == spec.uri_links
        words = doc[1].get_text("words", clip=uri[0]["from"] + (-1, -1, 1, 1))
        assert any(w[4] == spec.uri_links[0] for w in words)


def test_figure_image_bbox(synth_two_col) -> None:
    path, spec = synth_two_col
    with pymupdf.open(path) as doc:
        page = doc[spec.figure_page]
        images = page.get_images(full=True)
        assert len(images) == 1
        bbox = page.get_image_bbox(images[0])
        for got, want in zip(tuple(bbox), spec.figure_bbox):
            assert abs(got - want) <= 1.0
        assert doc[0].get_images(full=True) == []


def test_columns_do_not_overlap(synth_two_col) -> None:
    path, spec = synth_two_col
    n = 0
    for pno, (x0, y0, x1, y1), text in two_col_zone_lines(path, spec):
        n += 1
        left = x1 <= 300
        right = x0 >= 312
        assert left or right, (pno, text, (x0, x1))
    assert n > 40
    # both columns are really populated on page 0
    lines = list(two_col_zone_lines(path, spec))
    assert any(b[2] <= 300 for p, b, _ in lines if p == 0)
    assert any(b[0] >= 312 for p, b, _ in lines if p == 0)


def test_cross_column_pair_and_hyphen(synth_two_col) -> None:
    path, spec = synth_two_col
    (left_frag, right_frag), = spec.cross_column_pairs
    with pymupdf.open(path) as doc:
        page = doc[0]
        txt = squash(page.get_text())
        assert squash(left_frag + right_frag) in txt  # consecutive in reading order
        lrect = page.search_for(left_frag)[0] if page.search_for(left_frag) else None
        rrect = page.search_for(right_frag)[0] if page.search_for(right_frag) else None
        if lrect and rrect:
            assert lrect.x1 <= 300 and rrect.x0 >= 312 and lrect.y0 > rrect.y0
        (case,) = spec.hyphen_cases
        assert case["page"] == 0
        raw = page.get_text()
        assert case["line_end"] + "\n" + case["line_start"] in raw
        assert case["fused"] == "transformer"


def test_toc(synth_two_col) -> None:
    path, spec = synth_two_col
    with pymupdf.open(path) as doc:
        assert doc.get_toc() == [
            [1, "Introduction", 1],
            [1, "Method", 1],
            [1, "Results", 2],
            [1, "References", 2],
        ]


def test_spec_headings_and_footnote_contexts(synth_two_col, synth_single) -> None:
    _, spec = synth_two_col
    assert (1, "1", "Introduction") in spec.headings
    assert spec.footnotes[0]["ref_context"] == "Our simple baseline"
    assert spec.footnotes[1]["marker"] == "∗"
    _, single = synth_single
    assert single.headings == [(1, "1", "Introduction"), (2, "1.1", "Background")]
    assert single.references == [] and single.figure_bbox is None
    assert single.table_grid == [] and single.citations == []


def test_single_column_geometry_and_equation(synth_single) -> None:
    path, spec = synth_single
    with pymupdf.open(path) as doc:
        page = doc[0]
        (x0, x1), = spec.columns[0]
        assert (x0, x1) == (72.0, 540.0)
        lines = [
            ln["bbox"]
            for b in page.get_text("dict")["blocks"]
            for ln in b.get("lines", [])
        ]
        body = [b for b in lines if b[2] - b[0] > 300]
        assert body and all(b[0] >= 71 and b[2] <= 541 for b in body)
        # equation number right-aligned at x=540
        hits = [r for r in page.search_for("(1)") if r.x1 > 500]
        assert hits and abs(hits[0].x1 - 540) < 1.5
        # superscript "2" in the equation is smaller than the base glyphs
        sizes = {
            round(s["size"], 1)
            for b in page.get_text("dict")["blocks"]
            for ln in b.get("lines", [])
            for s in ln["spans"]
            if s["text"].strip() == "2"
        }
        assert 6.0 in sizes
