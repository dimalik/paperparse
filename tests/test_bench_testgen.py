"""Tests for bench.testgen: align + generate + write_outputs on the synthetic PDFs."""

from __future__ import annotations

import dataclasses
import re
import subprocess
from pathlib import Path
import sys
from collections import Counter

import pytest
import yaml

from fixtures import synth as S
from paperparse.bench.locate import PdfIndex
from paperparse.bench.schema import (
    BenchTest, GoldAuthor, GoldCell, GoldCitation, GoldDoc, GoldElement, GoldEquation,
    GoldFigure, GoldFootnote, GoldReference, GoldTable, load_tests,
)
from paperparse.bench.testgen import (
    Alignment, align, furniture_lines, generate, write_outputs,
)
from paperparse.pdf.atoms import DocAtoms, Line, PageAtoms, Span
from paperparse.pdf.extract import extract

WRONG = "This sentence was never drawn anywhere in the synthetic test document."
PAPER = "synth-two"


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=\.)\s+(?=[A-Z])", text) if len(s.split()) >= 5]


def clean(frags: list[str]) -> list[str]:
    """Drop sentences with cite markers or the inline footnote mark."""
    return [f for f in frags if "[" not in f and "baseline1" not in f]


def el(id, kind, path, text, frags=(), level=None, number=None) -> GoldElement:
    return GoldElement(id=id, kind=kind, section_path=list(path), level=level, number=number,
                       text=text, fragments=list(frags), in_appendix=False)


def head(id, number, title) -> GoldElement:
    return el(id, "heading", [title], title, level=1, number=number or None)


def build_gold(spec, *, wrong: bool = False) -> GoldDoc:
    intro_a = S.strip_markup(S.INTRO_A)
    intro_b = S.INTRO_B_BEFORE + " " + S.HYPHEN_HEAD + S.INTRO_B_AFTER
    intro_c = S.INTRO_C_1 + " " + S.INTRO_C_2
    left, right = spec.cross_column_pairs[0]
    c1 = sentences(S.INTRO_C_1)
    c_frags = c1[:-1] + [left, right] + sentences(S.INTRO_C_2)[-1:]
    method = sentences(S.METHOD_P)
    if wrong:
        method = method[:2] + [WRONG] + method[2:]
    elements = [
        head("h_abs", None, "Abstract"),
        el("abs", "abstract", [], S.ABSTRACT, sentences(S.ABSTRACT)),
        head("h1", "1", "Introduction"),
        el("p_a", "paragraph", ["Introduction"], intro_a, clean(sentences(intro_a))),
        el("p_b", "paragraph", ["Introduction"], intro_b, sentences(intro_b)),
        el("p_c", "paragraph", ["Introduction"], intro_c, c_frags),
        head("h2", "2", "Method"),
        el("p_m", "paragraph", ["Method"], S.METHOD_P, method),
        head("h3", "3", "Results"),
        el("p_r1", "paragraph", ["Results"], S.RESULTS_P1, sentences(S.RESULTS_P1)),
        el("p_r2", "paragraph", ["Results"], S.RESULTS_P2, sentences(S.RESULTS_P2)),
        head("h_refs", None, "References"),
    ]
    grid = spec.table_grid
    cells = [GoldCell(r=r, c=c, rs=1, cs=1, text=t, has_math=False, is_header=r == 0)
             for r, row in enumerate(grid) for c, t in enumerate(row)]
    table = GoldTable(id="T1", label="Table 1", caption="Synthetic results.",
                      n_rows=len(grid), n_cols=len(grid[0]), header_rows=1, cells=cells,
                      in_appendix=False, nested=False)
    figure = GoldFigure(id="F1", label="Figure 1",
                        caption="A synthetic figure used for testing.", in_appendix=False)
    fns = [GoldFootnote(id=f"fn{i}", mark=f["marker"], text=f["text"],
                        context_before=f["ref_context"], **{"in": "body" if i == 0 else "author"})
           for i, f in enumerate(spec.footnotes)]
    titles = ["A first cited paper title", "Second paper about parsing", "Tools for documents"]
    years = ["2019", "2021", "2020"]
    surnames = ["Author", "Coder", "Dev"]
    refs = []
    for i, raw in enumerate(spec.references):
        label, _, rest = raw.partition(" ")
        refs.append(GoldReference(id=f"bib.bib{i + 1}", index=i, label=label, raw=rest,
                                  title=titles[i], year=years[i],
                                  first_author_surname=surnames[i], fields_source="html"))
    cits = [GoldCitation(id=f"cit{k}", context_before=c["context_before"],
                         ref_ids=[f"bib.bib{c['ref_index'] + 1}"], element_id="p_a")
            for k, c in enumerate(spec.citations)]
    authors = [GoldAuthor(name=n, emails=[e]) for n, e in zip(spec.authors, spec.emails)]
    return GoldDoc(paper_id=PAPER, arxiv_id="2601.00001", html_source_url="x", title=spec.title,
                   authors=authors, elements=elements, tables=[table], figures=[figure],
                   footnotes=fns, equations=[], references=refs, citations=cits,
                   urls=list(spec.uri_links), conversion_errors=0)


@pytest.fixture(scope="module")
def index(synth_two_col) -> PdfIndex:
    return PdfIndex(extract(synth_two_col[0]))


def run(spec, index, *, wrong=False, pdf_id="arxiv"):
    gold = build_gold(spec, wrong=wrong)
    al = align(gold, index, paper_id=PAPER, pdf_id=pdf_id)
    tests, notes = generate(gold, index, al, paper_id=PAPER, pdf_id=pdf_id,
                            style="neurips", split="dev")
    return gold, al, tests, notes


@pytest.fixture(scope="module")
def result(synth_two_col, index):
    return run(synth_two_col[1], index)


def of(tests, type_):
    return [t for t in tests if t.type == type_]


def orders(tests):
    return {(t.params["before"], t.params["after"]): t for t in of(tests, "order")}


def first12(s: str) -> str:
    return " ".join(s.split()[:12])


# ---------------------------------------------------------------- alignment

def test_full_coverage(result) -> None:
    _, al, _, notes = result
    assert al.coverage == 1.0
    assert all(loc is not None for locs in al.fragments.values() for loc in locs)
    assert all(v is not None for v in al.headings.values())
    assert all(v is not None for v in al.captions.values())
    assert all(v is not None for v in al.footnotes.values())
    assert all(v is not None for v in al.references.values())
    assert al.two_column_pages == [0, 1]
    assert not [n for n in notes if n.startswith("fragment:")]


def test_wrong_fragment_noted_not_tested(synth_two_col, index) -> None:
    _, al, tests, notes = run(synth_two_col[1], index, wrong=True)
    assert al.coverage < 1.0
    assert any(WRONG[:40] in n for n in notes if n.startswith("fragment:"))
    key = "neverdrawn"
    for t in tests:
        assert key not in re.sub(r"\W", "", str(t.params)).lower()


def test_alignment_shape_for_scorer(result) -> None:
    _, al, _, _ = result
    d = al.model_dump(mode="json")
    assert set(d["fragments"]["p_m"][0]) == {"page", "bbox", "line_ids", "column",
                                             "cross_block", "offset", "page2", "column2",
                                             "wrapped"}
    again = Alignment.model_validate_json(al.model_dump_json())
    assert again.model_dump(mode="json") == d


# ---------------------------------------------------------------- order

def test_order_cross_column_pair(synth_two_col, result) -> None:
    left, right = synth_two_col[1].cross_column_pairs[0]
    t = orders(result[2])[(first12(left), first12(right))]
    assert "cross_column" in t.tags and t.page == 0


def test_order_cross_page_and_results_columns(result) -> None:
    o = orders(result[2])
    m_last = sentences(S.METHOD_P)[-1]
    r1 = sentences(S.RESULTS_P1)
    r2 = sentences(S.RESULTS_P2)
    assert "cross_page" in o[(first12(m_last), first12(r1[0]))].tags
    assert "cross_column" in o[(first12(r1[-1]), first12(r2[0]))].tags


def test_order_heading_pairs(result) -> None:
    o = orders(result[2])
    assert "cross_page" in o[("2 Method", "3 Results")].tags
    t = o[("3 Results", "References")]
    assert "across_float" in t.tags
    assert not {"cross_page", "cross_column", "same_block"} & set(t.tags)


def test_across_float_driven_by_figure_caption(synth_two_col, index) -> None:
    """The figure caption's text box (not a figure region) puts the float between
    "3 Results" and "References"; without located captions the tag disappears."""
    gold, al, tests, _ = run(synth_two_col[1], index)
    assert "across_float" in orders(tests)[("3 Results", "References")].tags
    no_fig = al.model_copy(update={"captions": {
        k: (None if k == "F1" else v) for k, v in al.captions.items()}})
    tests2, _ = generate(gold, index, no_fig, paper_id=PAPER, pdf_id="arxiv",
                         style="neurips", split="dev")
    assert "across_float" not in orders(tests2)[("3 Results", "References")].tags


def test_order_same_block_and_cap(result) -> None:
    tests = result[2]
    o = of(tests, "order")
    assert any("same_block" in t.tags for t in o)
    for t in o:
        assert sum(x in t.tags for x in ("cross_page", "cross_column", "same_block")) <= 1


# ---------------------------------------------------------------- furniture

def test_furniture(result) -> None:
    tests = result[2]
    rnf = of(tests, "region_not_flow")
    # header and page number on both pages -> one test each per page, page in params
    assert len(rnf) == 4
    assert all(set(t.params) == {"page", "bbox"} and t.page == t.params["page"] for t in rnf)
    assert sorted(t.params["page"] for t in rnf) == [0, 0, 1, 1]
    for page in (0, 1):
        on = [t for t in rnf if t.params["page"] == page]
        assert sum(t.params["bbox"][1] < 60 for t in on) == 1
        assert sum(t.params["bbox"][1] > 700 for t in on) == 1
    assert len({t.id for t in rnf}) == 4
    absent = of(tests, "text_absent")
    assert [t.params["text"] for t in absent] == ["Synthetic Conference 2026"]


# hand-built atoms: body lines at 10 pt (>= 25 chars) between y=100 and y=400 on a
# 600 x 800 page; furniture candidates above / below that extent

BODY = "Body text line that is long enough to count as body."


def _ln(page: int, n: int, text: str, x0: float, y0: float, size: float = 10.0,
        h: float = 12.0) -> Line:
    x1 = x0 + 5.0 * len(text)
    bbox = (x0, y0, x1, y0 + h)
    sp = Span(text=text, bbox=bbox, font="Times-Roman", size=size, flags=0, color=0,
              origin=(x0, y0 + h - 2))
    return Line(id=f"p{page:03d}-l{n:04d}", page=page, bbox=bbox, spans=[sp], text=text,
                dir=(1.0, 0.0), baseline_y=y0 + h - 2, src_block=n)


def _index(pages: list[list[tuple]], body: bool | list[bool] = True) -> PdfIndex:
    """`pages`: per page, extra lines as (text, x0, y0[, size]); body lines added unless
    `body` is False for that page."""
    out = []
    for p, extra in enumerate(pages):
        has_body = body if isinstance(body, bool) else body[p]
        lines = []
        if has_body:
            lines += [_ln(p, i, f"{BODY} {chr(65 + p)}{chr(65 + i)}", 60, 100 + 30 * i)
                      for i in range(11)]  # y 100..412, distinct text per page and line
        for k, e in enumerate(extra):
            lines.append(_ln(p, 100 + k, e[0], e[1], e[2], *(e[3:])))
        out.append(PageAtoms(index=p, width=600, height=800, rotation=0, text_layer="native",
                             lines=lines))
    return PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=out))


def _furn(idx: PdfIndex) -> list[tuple[int, str]]:
    return [(p, ln.text) for p, ln in furniture_lines(idx)]


def test_furniture_page_numbers_alternate_left_right() -> None:
    idx = _index([[(str(p + 1), 60 if p % 2 else 520, 760)] for p in range(4)])
    assert _furn(idx) == [(0, "1"), (1, "2"), (2, "3"), (3, "4")]


def test_furniture_bare_number_at_different_y_is_not_furniture() -> None:
    # "3" inside the body extent on every page (a table cell), and below the body extent
    # at a different y on every page (a table after the last body line)
    idx = _index([[("3", 300, 250), ("3", 300, 450 + 60 * p)] for p in range(4)])
    assert _furn(idx) == []


def test_furniture_running_header_on_three_pages() -> None:
    hdr = "Proceedings of a Workshop 2026"
    idx = _index([[(hdr, 150, 40, 8.0, 9.0)] for _ in range(3)])
    assert _furn(idx) == [(0, hdr), (1, hdr), (2, hdr)]


def test_furniture_header_inside_body_is_not_furniture() -> None:
    hdr = "Proceedings of a Workshop 2026"
    pages = [[(hdr, 150, 40, 8.0, 9.0)] for _ in range(3)]
    pages[1].append((hdr, 150, 250, 8.0, 9.0))  # quoted once inside the body
    assert _furn(_index(pages)) == [(0, hdr), (1, hdr), (2, hdr)]
    (ln,) = [ln for p, ln in furniture_lines(_index(pages)) if p == 1]
    assert ln.bbox[1] == 40


def test_furniture_threshold_and_position() -> None:
    hdr = "Proceedings of a Workshop 2026"
    # 4 pages: T = 3; on 2 pages only -> not furniture
    two = [[(hdr, 150, 40, 8.0, 9.0)] if p < 2 else [] for p in range(4)]
    assert _furn(_index(two)) == []
    # shifted by more than half a line height on one of 3 pages -> nowhere 3 at one y
    shifted = [[(hdr, 150, 40 + (6 if p == 2 else 0), 8.0, 9.0)] for p in range(3)]
    assert _furn(_index(shifted)) == []
    # within half a line height -> furniture
    near = [[(hdr, 150, 40 + (4 if p == 2 else 0), 8.0, 9.0)] for p in range(3)]
    assert len(_furn(_index(near))) == 3
    # a page without body lines has no extent and yields no furniture
    nobody = [[(hdr, 150, 40, 8.0, 9.0)] for _ in range(3)]
    assert [p for p, _ in _furn(_index(nobody, body=[True, True, False]))] == []
    assert [p for p, _ in _furn(_index(nobody + [[(hdr, 150, 40, 8.0, 9.0)]],
                                       body=[True, True, False, True]))] == [0, 1, 3]


def test_furniture_numeric_table_row_at_top_is_not_furniture() -> None:
    # a table at the top of 3 pages (no running header): the numeric cells recur at the
    # same y, but the row label differs per page -> not alone in the row (b)
    labels = ["Avg. GloVe", "BERT CLS", "SBERT-NLI"]
    pages = [[(labels[p], 60, 40), ("58.02", 200, 40), ("74.30", 300, 40)]
             for p in range(3)]
    assert _furn(_index(pages)) == []


def test_furniture_figure_text_below_running_header_is_not_furniture() -> None:
    # recurrent figure text (same form, same y) under a real running header: only the
    # header is outermost (a)
    hdr = "Proceedings of a Workshop 2026"
    pages = [[(hdr, 150, 20, 8.0, 9.0), (f"0.{p}5", 250, 50)] for p in range(3)]
    assert _furn(_index(pages)) == [(0, hdr), (1, hdr), (2, hdr)]
    # bottom edge: recurrent text above a page number is fine, text below it is not
    pages = [[(f"Fig. {p}", 250, 730), (str(p + 1), 300, 760)] for p in range(3)]
    assert _furn(_index(pages)) == [(0, "1"), (1, "2"), (2, "3")]


def test_furniture_title_left_page_number_right_row() -> None:
    title = "A Short Running Title"
    pages = [[(title, 60, 40, 8.0, 9.0), (str(p + 2), 520, 40, 8.0, 9.0)] for p in range(3)]
    assert _furn(_index(pages)) == [(0, title), (0, "2"), (1, title), (1, "3"),
                                    (2, title), (2, "4")]


def test_furniture_side_margin_stamp_does_not_block() -> None:
    stamp = "arXiv:1706.03762v7  [cs.CL]  2 Aug 2023"
    pages = [[(str(p + 1), 300, 760)] for p in range(3)]
    pages[0].append((stamp, 10, 300, 20.0))
    idx = _index(pages)
    (st,) = [ln for ln in idx.atoms.pages[0].lines if ln.text == stamp]
    st.bbox = (10.0, 100.0, 30.0, 790.0)  # rotated: tall box reaching the bottom margin
    st.dir = (0.0, -1.0)
    assert _furn(idx) == [(0, stamp), (0, "1"), (1, "2"), (2, "3")]


def test_furniture_body_size_running_title() -> None:
    # 25+ characters in body font size: recurrent, so not part of the body extent
    title = "A Long Running Title Set In Body Font"
    assert len(title) >= 25
    idx = _index([[(title, 150, 40)] for _ in range(3)])
    assert _furn(idx) == [(0, title), (1, title), (2, title)]


def test_furniture_one_page_document_has_no_recurrence() -> None:
    assert _furn(_index([[("1", 300, 760), ("Running head of the paper", 150, 40)]])) == []


def test_furniture_arxiv_stamp_by_pattern() -> None:
    stamp = "arXiv:1706.03762v7  [cs.CL]  2 Aug 2023"
    idx = _index([[(stamp, 10, 300, 20.0)]])  # inside the body's vertical extent
    assert _furn(idx) == [(0, stamp)]
    ref = "A. Author. A paper. arXiv preprint arXiv:2001.01234, 2020."
    assert _furn(_index([[(ref, 60, 300)], [(ref, 60, 300)]])) == []


def test_ids_unique_synth(result) -> None:
    ids = [t.id for t in result[2]]
    assert len(ids) == len(set(ids))


ATT = Path(__file__).resolve().parent.parent / "papers" / "vaswani2017-attention"
ATT_GOLD = Path(__file__).resolve().parent.parent / "bench/gold/vaswani2017-attention/gold.json"


@pytest.mark.parametrize("pdf_id", ["arxiv", "venue"])
def test_ids_unique_attention(pdf_id) -> None:
    pdf = ATT / f"{pdf_id}.pdf"
    if not pdf.exists() or not ATT_GOLD.exists():
        pytest.skip("attention PDF or gold.json missing")
    gold = GoldDoc.model_validate_json(ATT_GOLD.read_text(encoding="utf-8"))
    idx = PdfIndex(extract(pdf))
    al = align(gold, idx, paper_id=gold.paper_id, pdf_id=pdf_id)
    tests, _ = generate(gold, idx, al, paper_id=gold.paper_id, pdf_id=pdf_id,
                        style="neurips", split="dev")
    ids = [t.id for t in tests]
    assert len(ids) == len(set(ids))
    rnf = [t for t in tests if t.type == "region_not_flow"]
    assert rnf and all(t.page == t.params["page"] for t in rnf)
    assert not any(ch in t.params["cell"] for t in tests if t.type == "table_cell"
                   for ch in ("\ufffb", "\ufffc"))


def test_placeholder_cells() -> None:
    from paperparse.bench.testgen import _strip_placeholders
    assert _strip_placeholders("ByteNet \ufffb[18]\ufffb") == "ByteNet"
    assert _strip_placeholders("  a \ufffc  b ") == "a b"
    assert _strip_placeholders("\ufffb[1]\ufffb") == ""


def test_arxiv_stamp_pattern() -> None:
    from paperparse.bench.testgen import ARXIV_STAMP
    assert ARXIV_STAMP.search("arXiv:1706.03762v7  [cs.CL]  2 Aug 2023")
    assert not ARXIV_STAMP.search("D. Dev. Tools for documents. arXiv:2001.01234, 2020.")


def test_single_page_has_no_recurring_furniture(synth_single) -> None:
    path, spec = synth_single
    idx = PdfIndex(extract(path))
    gold = GoldDoc(paper_id="s", arxiv_id="1", html_source_url="x", title=spec.title,
                   authors=[GoldAuthor(name=spec.authors[0], emails=[])],
                   elements=[el("p1", "paragraph", ["Introduction"], S.strip_markup(S.S_P1),
                                sentences(S.strip_markup(S.S_P1)))],
                   tables=[], figures=[], footnotes=[],
                   equations=[GoldEquation(id="E1", number="1", latex="E=mc^{2}"),
                              GoldEquation(id="E2", number="7", latex="x")],
                   references=[], citations=[], urls=[], conversion_errors=0)
    al = align(gold, idx, paper_id="s", pdf_id="arxiv")
    tests, notes = generate(gold, idx, al, paper_id="s", pdf_id="arxiv", style="acl",
                            split="test")
    assert al.coverage == 1.0 and al.two_column_pages == []
    assert not of(tests, "region_not_flow") and not of(tests, "text_absent")
    eqs = of(tests, "equation")
    assert [(t.params, t.page) for t in eqs] == [({"number": "1", "latex": "E=mc^{2}"}, None)]
    assert any(n.startswith("equation:") for n in notes)
    assert all("single_column" in t.tags and "split:test" in t.tags for t in tests)
    assert of(tests, "metadata_authors")[0].params == {"names": ["Ada Example"]}


# ---------------------------------------------------------------- tables

def test_table_shape_and_cells(result) -> None:
    tests = result[2]
    (shape,) = of(tests, "table_shape")
    assert shape.params == {"label": "Table 1", "n_rows": 4, "n_cols": 3} and shape.page == 1
    cells = {t.params["cell"]: t.params for t in of(tests, "table_cell")}
    assert len(cells) == 12
    assert cells["28.4"] == {"label": "Table 1", "cell": "28.4", "left": "Big",
                             "right": "213M", "up": "27.3", "down": "29.1",
                             "left_heading": "Big"}
    big = cells["Big"]
    assert "left" not in big and "left_heading" not in big
    assert big["up"] == "Base"
    assert "up" not in cells["BLEU"]
    # PKG-39 item 2: top_heading is never generated
    assert not any("top_heading" in t.params for t in tests)
    assert not any("has_multispan" in t.tags for t in of(tests, "table_cell"))


# ---------------------------------------------------------------- other types

def test_typed_tests(synth_two_col, result) -> None:
    spec = synth_two_col[1]
    tests = result[2]
    fns = of(tests, "footnote")
    assert len(fns) == len(spec.footnotes)
    by_marker = {t.params["marker"]: t.params for t in fns}
    assert by_marker["1"] == {"marker": "1", "text_start": "This is the first footnote text.",
                              "context_before": "Our simple baseline"}
    assert by_marker[S.MARK]["context_before"] == "Ada Example"
    assert [t.params for t in of(tests, "ref_count")] == [{"n": 3}]
    refs = sorted((t.params["index"], t.params) for t in of(tests, "reference"))
    assert [p for _, p in refs][0] == {"title": "A first cited paper title", "index": 0,
                                       "year": "2019", "first_author_surname": "Author"}
    assert len(refs) == 3
    cits = {t.params["context_before"]: t.params["ref_titles"] for t in of(tests, "citation")}
    assert cits == {spec.citations[0]["context_before"]: ["A first cited paper title"],
                    spec.citations[1]["context_before"]: ["Second paper about parsing"]}
    (fig,) = of(tests, "figure")
    assert fig.params["label"] == "Figure 1" and fig.verified is False and fig.page == 1
    assert fig.params == {"label": "Figure 1",
                          "caption_start": "A synthetic figure used for testing."}
    assert [t.params for t in of(tests, "url")] == [{"url": spec.uri_links[0]}]
    heads = {t.params["title"]: t.params for t in of(tests, "heading")}
    assert len(heads) == len(spec.headings)
    for level, number, title in spec.headings:
        assert heads[title] == {"title": title, "level": level, "number": number or None,
                                "parent_title": None, "depth": 1, "number_printed": number}
    assert [t.params for t in of(tests, "metadata_title")] == [{"title": spec.title}]
    assert sorted(t.params["email"] for t in of(tests, "metadata_email")) == sorted(spec.emails)
    assert of(tests, "metadata_authors")[0].params == {"names": spec.authors}


def test_text_present_and_in_section(result) -> None:
    gold, _, tests, _ = result
    tp = of(tests, "text_present")
    n_frags = sum(len(e.fragments) for e in gold.elements)
    assert 0 < len(tp) <= n_frags and {t.page for t in tp} == {0, 1}
    assert all(len(t.params["text"].split()) <= 12 for t in tp)
    ins = of(tests, "in_section")
    assert ins and all(t.params["section_title"] in {"Introduction", "Method", "Results"}
                       for t in ins)


def test_tags_and_validation(result) -> None:
    tests = result[2]
    assert Counter(t.type for t in tests)["order"] > 0
    for t in tests:
        BenchTest.model_validate(t.model_dump())
        assert "style:neurips" in t.tags and "split:dev" in t.tags
        assert ("two_column" in t.tags) != ("single_column" in t.tags)
        assert t.source == "auto" and t.verified is False


def test_notes_for_missing_items(synth_two_col, index) -> None:
    spec = synth_two_col[1]
    gold = build_gold(spec)
    gold.figures.append(GoldFigure(id="F9", label="Figure 9", caption="Not here at all.",
                                   in_appendix=False))
    gold.urls.append("https://nowhere.example.com/zzz")
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    tests, notes = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv",
                            style="neurips", split="dev")
    assert al.captions["F9"] is None
    assert any(n.startswith("figure: Figure 9") for n in notes)
    assert any(n.startswith("url:") and "nowhere" in n for n in notes)
    assert len(of(tests, "figure")) == 1 and len(of(tests, "url")) == 1


# ---------------------------------------------------------------- outputs

def test_deterministic_and_written(synth_two_col, index, tmp_path) -> None:
    path, spec = synth_two_col
    outs = []
    for k in range(2):
        gold, al, tests, notes = run(spec, index)
        d = tmp_path / f"run{k}"
        write_outputs(d, al, tests, notes)
        outs.append(d)
    names = sorted(p.name for p in outs[0].rglob("*") if p.is_file())
    assert names == ["alignment.arxiv.json", "tests.arxiv.jsonl", "unlocated.arxiv.md"]
    for n in ["alignment.arxiv.json", "tests.arxiv.jsonl"]:
        assert (outs[0] / n).read_bytes() == (outs[1] / n).read_bytes()
    loaded = load_tests(outs[0] / "tests.arxiv.jsonl")
    assert sorted(t.id for t in loaded) == sorted(t.id for t in run(spec, index)[2])
    assert {t.id: t for t in loaded} == {t.id: t for t in run(spec, index)[2]}


def test_overrides_applied(synth_two_col, index, tmp_path) -> None:
    path, spec = synth_two_col
    gold, al, tests, notes = run(spec, index)
    tp = of(tests, "text_present")
    drop, edit, ver = tp[0].id, tp[1].id, tp[2].id
    yaml.safe_dump({"drop": [drop], "edit": {edit: {"text": "edited"}}, "verify": [ver]},
                   (tmp_path / "overrides.yaml").open("w"))
    write_outputs(tmp_path, al, tests, notes)
    out = {t.id: t for t in load_tests(tmp_path / "tests.arxiv.jsonl")}
    assert drop not in out
    assert out[edit].params["text"] == "edited"
    assert out[ver].verified is True


def test_overrides_add_per_pdf(synth_two_col, index, tmp_path) -> None:
    """One overrides.yaml with an add entry per PDF: each tests file gets only its own."""
    path, spec = synth_two_col
    gold, al, tests, notes = run(spec, index)
    adds = {pdf: BenchTest.make("text_present", {"text": f"manual {pdf}"}, paper_id=PAPER,
                                pdf_id=pdf, page=0) for pdf in ("arxiv", "venue")}
    yaml.safe_dump({"add": [t.model_dump(mode="json") for t in adds.values()]},
                   (tmp_path / "overrides.yaml").open("w"))
    _, venue_al, venue_tests, venue_notes = run(spec, index, pdf_id="venue")
    write_outputs(tmp_path, al, tests, notes)
    write_outputs(tmp_path, venue_al, venue_tests, venue_notes)
    for pdf in ("arxiv", "venue"):
        loaded = load_tests(tmp_path / f"tests.{pdf}.jsonl", expect=(PAPER, pdf))
        manual = [t for t in loaded if t.source == "manual"]
        assert [t.id for t in manual] == [adds[pdf].id]


def test_overrides_add_duplicate_or_foreign_paper_rejected(synth_two_col, index,
                                                         tmp_path) -> None:
    path, spec = synth_two_col
    gold, al, tests, notes = run(spec, index)
    ov = tmp_path / "overrides.yaml"
    yaml.safe_dump({"add": [tests[0].model_dump(mode="json")]}, ov.open("w"))
    with pytest.raises(ValueError, match=tests[0].id):
        write_outputs(tmp_path, al, tests, notes)
    foreign = BenchTest.make("text_present", {"text": "x"}, paper_id="other", pdf_id="arxiv")
    yaml.safe_dump({"add": [foreign.model_dump(mode="json")]}, ov.open("w"))
    with pytest.raises(ValueError, match="other"):
        write_outputs(tmp_path, al, tests, notes)


def test_figure_bboxes_overrides_rejected(synth_two_col, index, tmp_path) -> None:
    gold, al, tests, notes = run(synth_two_col[1], index)
    yaml.safe_dump({"figure_bboxes": {"Figure 1": {"page": 1, "bbox": [1, 2, 3, 4]}}},
                   (tmp_path / "overrides.yaml").open("w"))
    with pytest.raises(ValueError):
        write_outputs(tmp_path, al, tests, notes)


def test_unlocated_md_capped(synth_two_col, index, tmp_path) -> None:
    path, spec = synth_two_col
    gold, al, tests, _ = run(spec, index)
    notes = [f"fragment: missing {i}" for i in range(500)] + ["url: x"]
    write_outputs(tmp_path, al, tests, notes)
    text = (tmp_path / "review" / "unlocated.arxiv.md").read_text()
    assert len(text.splitlines()) <= 200
    assert "## fragment (500)" in text


def test_independence_from_pipeline() -> None:
    code = ("import sys, paperparse.bench.testgen\n"
            "bad = [m for m in ('paperparse.layout', 'paperparse.stages', "
            "'paperparse.pipeline', 'paperparse.context') if m in sys.modules]\n"
            "assert not bad, bad\n"
            "assert not any(m.startswith('pymupdf4llm') or m.startswith('pymupdf_layout') "
            "for m in sys.modules)\n")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cli_runs(synth_two_col, tmp_path) -> None:
    path, spec = synth_two_col
    papers = tmp_path / "papers" / "synth-two"
    papers.mkdir(parents=True)
    (papers / "arxiv.pdf").write_bytes(path.read_bytes())
    gold_dir = tmp_path / "gold" / "synth-two"
    gold_dir.mkdir(parents=True)
    (gold_dir / "gold.json").write_text(build_gold(spec).model_dump_json(by_alias=True))
    man = tmp_path / "papers.yaml"
    man.write_text(yaml.safe_dump({"papers": [{
        "paper_id": "synth-two", "arxiv_id": "2601.00001", "expected_title": spec.title,
        "style": "neurips", "columns": 2, "split": "dev", "core": True}]}))
    r = subprocess.run([sys.executable, "-m", "paperparse.bench.testgen", "--paper", "synth-two",
                        "--manifest", str(man), "--papers-root", str(tmp_path / "papers"),
                        "--gold-root", str(tmp_path / "gold")],
                       capture_output=True, text=True, check=True)
    assert ("synth-two/arxiv: coverage=1.000 body=1.000 appendix=- usable=True "
            "body_only=False") in r.stdout
    assert "synth-two/venue: skipped" in r.stdout
    assert (gold_dir / "tests.arxiv.jsonl").exists()


# ---------------------------------------------------------------- PKG-15 regressions

def _joined_gold(spec) -> GoldDoc:
    """Gold whose column-break sentence is ONE fragment (located cross-block)."""
    gold = build_gold(spec)
    left, right = spec.cross_column_pairs[0]
    c1 = sentences(S.INTRO_C_1)
    frags = c1[:-1] + [f"{left} {right}"] + sentences(S.INTRO_C_2)[-1:]
    els = [e.model_copy(update={"fragments": frags}) if e.id == "p_c" else e
           for e in gold.elements]
    return gold.model_copy(update={"elements": els})


def _joined_run(spec, index):
    gold = _joined_gold(spec)
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    tests, notes = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv",
                            style="neurips", split="dev")
    return gold, al, tests, notes


def test_text_present_cross_block_tagged(synth_two_col, index) -> None:
    """PKG-38 (P13, §27.4): the column-break string is a text_present test again, tagged
    cross_block + cross_column; single-block strings stay untagged."""
    spec = synth_two_col[1]
    _, al, tests, _ = _joined_run(spec, index)
    left, right = spec.cross_column_pairs[0]
    loc = al.fragments["p_c"][len(sentences(S.INTRO_C_1)) - 1]
    assert loc is not None and loc.cross_block and loc.column == 0 and loc.column2 == 1
    tp = {t.params["text"]: t for t in of(tests, "text_present")}
    s = first12(f"{left} {right}")
    assert not index.occurs(s)
    t = tp[s]
    assert "cross_block" in t.tags and "cross_column" in t.tags
    assert "cross_page" not in t.tags
    for x in tp.values():
        assert ("cross_block" in x.tags) == (not index.occurs(x.params["text"]))


def test_order_pair_with_cross_block_first_member(synth_two_col, index) -> None:
    """PKG-38: no bridging over cross-block fragments; the cross-block fragment is itself
    a pair member and tags the pair cross_block."""
    spec = synth_two_col[1]
    _, _, tests, _ = _joined_run(spec, index)
    left, right = spec.cross_column_pairs[0]
    joined = first12(f"{left} {right}")
    o = orders(tests)
    t = o[(joined, first12(sentences(S.INTRO_C_2)[-1]))]
    assert "cross_block" in t.tags
    assert "cross_block" in o[(first12(sentences(S.INTRO_C_1)[-2]), joined)].tags
    # the old bridged pair (skipping the cross-block fragment) is gone
    assert (first12(sentences(S.INTRO_C_1)[-2]), first12(sentences(S.INTRO_C_2)[-1])) not in o
    for x in of(tests, "order"):
        cb = not index.occurs(x.params["before"]) or not index.occurs(x.params["after"])
        assert ("cross_block" in x.tags) == cb


def test_cross_block_text_present_fails_on_wrong_column_order(synth_two_col, index) -> None:
    """The cross-column presence test passes only when the two columns are adjacent and
    in reading order."""
    from paperparse.bench.score import score_document
    from test_bench_score import mk_doc

    spec = synth_two_col[1]
    _, _, tests, _ = _joined_run(spec, index)
    left, right = spec.cross_column_pairs[0]
    t = next(t for t in of(tests, "text_present")
             if t.params["text"] == first12(f"{left} {right}"))
    a = f"Earlier words of the left column. {left}"
    b = f"{right} and more words of the right column."
    good = mk_doc([(a, "paragraph", 0), (b, "paragraph", 1)])
    bad = mk_doc([(b, "paragraph", 0), (a, "paragraph", 1)])
    assert score_document(good, [t])[0].passed is True
    assert score_document(bad, [t])[0].passed is False


def test_wrapped_location_never_in_order_pair(synth_two_col, index, tmp_path) -> None:
    """A gold line repeated after the PDF's only occurrence has no candidate after its
    predecessor: its location wraps (counted in coverage, noted) and it is no order
    member, so no backwards pair (last method sentence, first method sentence) exists."""
    spec = synth_two_col[1]
    gold = build_gold(spec)
    method = sentences(S.METHOD_P)
    els = [e.model_copy(update={"fragments": method + [method[0]]}) if e.id == "p_m" else e
           for e in gold.elements]
    gold = gold.model_copy(update={"elements": els})
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    rep_loc = al.fragments["p_m"][-1]
    assert rep_loc is not None and rep_loc.wrapped
    assert al.coverage == 1.0  # wrapped locations count toward coverage
    tests, notes = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv",
                            style="neurips", split="dev")
    o = orders(tests)
    rep_s = first12(method[0])
    assert (first12(method[-1]), rep_s) not in o
    assert all(t.params["before"] != rep_s or t.params["after"] == first12(method[1])
               for t in o.values())
    # its neighbours are paired with each other
    assert (first12(method[-1]), first12(sentences(S.RESULTS_P1)[0])) in o
    assert any(n.startswith("wrapped: p_m:") for n in notes)
    write_outputs(tmp_path, al, tests, notes)
    assert "## wrapped (1)" in (tmp_path / "review" / "unlocated.arxiv.md").read_text()


def test_label_variants_and_roman_numbers() -> None:
    from paperparse.bench.testgen import _is_figure_label, _label_variants, _roman
    assert _roman("XII") == 12 and _roman("IV") == 4 and _roman("4") is None
    assert _label_variants("TABLE IV") == ["TABLE IV", "Table IV", "Table 4"]
    assert _label_variants("Fig. 2") == ["Fig. 2", "Figure 2", "Figure II", "Fig. II"]
    assert _label_variants("Algorithm 1") == ["Algorithm 1"]
    assert _is_figure_label("Fig. 3") and _is_figure_label("Figure B.5")
    assert not _is_figure_label("") and not _is_figure_label("Algorithm 1")
    assert not _is_figure_label("Table 1")


def test_caption_label_as_printed_in_pdf(synth_two_col, index) -> None:
    """IEEE-style gold labels ("TABLE I", "Fig. 1") are located via the printed form and
    the tests carry the printed label."""
    gold = build_gold(synth_two_col[1])
    gold = gold.model_copy(update={
        "tables": [gold.tables[0].model_copy(update={"label": "TABLE I"})],
        "figures": [gold.figures[0].model_copy(update={"label": "Fig. 1"}),
                    gold.figures[0].model_copy(update={"id": "F0", "label": ""})]})
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    assert al.caption_labels["T1"] == "Table 1" and al.captions["T1"] is not None
    assert al.caption_labels["F1"] == "Figure 1"
    tests, notes = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv",
                            style="neurips", split="dev")
    assert [t.params["label"] for t in of(tests, "table_shape")] == ["Table 1"]
    assert {t.params["label"] for t in of(tests, "table_cell")} == {"Table 1"}
    assert [t.params["label"] for t in of(tests, "figure")] == ["Figure 1"]  # "" skipped
    assert any(n.startswith("figure: F0: label ''") for n in notes)


def test_words_drop_ref_marks() -> None:
    from paperparse.bench.testgen import _words
    assert _words("￺http://allennlp.org/elmo￺ and more", 8) == \
        "http://allennlp.org/elmo and more"
    assert _words("See ￺5￺ and ￻cite￻ x") == "See 5 and"


def test_unusable_pair_writes_no_tests(synth_two_col, tmp_path) -> None:
    from paperparse.bench.testgen import run_one
    path, spec = synth_two_col
    gold = build_gold(spec)
    gold = gold.model_copy(update={"elements": [
        e.model_copy(update={"fragments": [f"{WRONG} {k}" for k in range(4)]})
        if e.kind != "heading" else e for e in gold.elements]})
    gp = tmp_path / "gold.json"
    gp.write_text(gold.model_dump_json(by_alias=True))
    (tmp_path / "tests.arxiv.jsonl").write_text("stale\n")
    s = run_one(PAPER, "arxiv", path, gp, tmp_path, style="neurips", split="dev")
    assert s["usable"] is False and s["n_tests"] == 0
    assert not (tmp_path / "tests.arxiv.jsonl").exists()
    assert (tmp_path / "alignment.arxiv.json").exists()
    assert "unusable" in (tmp_path / "review" / "unlocated.arxiv.md").read_text()


def test_table_shape_ignores_empty_spacer_columns_and_rows(synth_two_col, index) -> None:
    gold = build_gold(synth_two_col[1])
    tab = gold.tables[0]
    extra = [GoldCell(r=r, c=tab.n_cols, rs=1, cs=1, text="", has_math=False, is_header=False)
             for r in range(tab.n_rows)]  # an empty spacer column ...
    extra += [GoldCell(r=tab.n_rows, c=c, rs=1, cs=1, text=" ", has_math=False,
                       is_header=False) for c in range(tab.n_cols + 1)]  # ... and blank row
    padded = tab.model_copy(update={"cells": [*tab.cells, *extra], "n_rows": tab.n_rows + 1,
                                    "n_cols": tab.n_cols + 1})
    gold = gold.model_copy(update={"tables": [padded]})
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    tests, _ = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv", style="neurips",
                        split="dev")
    [shape] = of(tests, "table_shape")
    assert (shape.params["n_rows"], shape.params["n_cols"]) == (tab.n_rows, tab.n_cols)


def test_footnote_located_at_line_start_with_pdf_marker(tmp_path) -> None:
    """A footnote whose text (a URL) also appears mid-line in a caption is located at the
    footnote body, and the marker printed in the PDF wins over the HTML numbering."""
    import pymupdf

    p = tmp_path / "fn.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 100), "Table 1: Results from the server (https://gluebenchmark.com/"
                     "leaderboard) are shown.", fontsize=10)
    page.insert_text((72, 300), "We also report the official leaderboard results here today.",
                     fontsize=10)
    page.insert_text((72, 700), "10", fontsize=6)
    page.insert_text((80, 703), "https://gluebenchmark.com/leaderboard", fontsize=8)
    page.insert_text((72, 720), "11", fontsize=6)
    page.insert_text((80, 723), "Just a note. Nothing else here.", fontsize=8)
    page.insert_text((72, 740), "3. Region is a generic term in this paper.", fontsize=8)
    doc.save(p)
    idx = PdfIndex(extract(p))
    gold = GoldDoc(
        paper_id="fn", arxiv_id="2601.00002", html_source_url="x", title="T", authors=[],
        elements=[], tables=[], figures=[], equations=[], references=[], citations=[],
        urls=[], conversion_errors=0,
        footnotes=[
            GoldFootnote(id="fnA", mark="12", text="￺https://gluebenchmark.com/leaderboard"
                         "￺", context_before="report the official leaderboard results",
                         **{"in": "body"}),
            GoldFootnote(id="fnB", mark="13", text="Just a note. Nothing else here.",
                         context_before=".", **{"in": "body"}),
            GoldFootnote(id="fnC", mark="3", text="Region is a generic term in this paper.",
                         context_before="", **{"in": "body"})])  # IEEE "3. " marker
    al = align(gold, idx, paper_id="fn", pdf_id="arxiv")
    assert al.footnotes["fnA"] is not None and al.footnotes["fnA"].bbox[1] > 650
    assert al.footnote_marks == {"fnA": "10", "fnB": "11", "fnC": "3"}
    tests, _ = generate(gold, idx, al, paper_id="fn", pdf_id="arxiv", style="acl", split="dev")
    fns = {t.params["marker"]: t.params for t in of(tests, "footnote")}
    assert fns["10"]["text_start"] == "https://gluebenchmark.com/leaderboard"
    assert fns["10"]["context_before"] == "report the official leaderboard results"
    assert fns["11"]["context_before"] is None  # "." pins down nothing


def test_heading_pair_skipped_when_later_heading_text_occurs_earlier(synth_two_col,
                                                                    index) -> None:
    """'Results' is mentioned in body text before the '3 Results' heading; an order pair
    whose `after` is the bare title would compare the wrong (first) occurrence."""
    gold = build_gold(synth_two_col[1])
    els = [e.model_copy(update={"number": None}) if e.id == "h3" else e
           for e in gold.elements]
    gold = gold.model_copy(update={"elements": els})
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    tests, _ = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv", style="neurips",
                        split="dev")
    first = index.candidates("Results")[0]
    assert index.order_key(first) < index.order_key(al.headings["h3"])
    assert ("2 Method", "Results") not in orders(tests)


# ---------------------------------------------------------------- PKG-20261116-39

def _appendix_gold(spec, n: int = 40) -> GoldDoc:
    """The synth gold plus an appendix that is not in the PDF (n absent fragments)."""
    gold = build_gold(spec)
    frags = [f"Appendix sentence number {i} describes material that the PDF omits."
             for i in range(n)]
    app = [GoldElement(id="h_app", kind="heading", section_path=["Appendix"], level=1,
                       number="A", text="Appendix", fragments=[], in_appendix=True),
           GoldElement(id="p_app", kind="paragraph", section_path=["Appendix"], level=None,
                       number=None, text=" ".join(frags), fragments=frags, in_appendix=True)]
    return gold.model_copy(update={"elements": [*gold.elements, *app]})


def test_body_only_pair_is_usable_and_tagged(synth_two_col, index, tmp_path) -> None:
    from paperparse.bench.testgen import body_only, run_one, usable

    path, spec = synth_two_col
    gold = _appendix_gold(spec)
    al = align(gold, index, paper_id=PAPER, pdf_id="venue")
    assert al.coverage < 0.85 and al.coverage_body == 1.0 and al.coverage_appendix == 0.0
    assert usable(al) and body_only(al)
    tests, _ = generate(gold, index, al, paper_id=PAPER, pdf_id="venue", style="neurips",
                        split="dev")
    assert tests and all("body_only" in t.tags for t in tests)
    # through run_one: the tests file is written (usable on coverage_body)
    (tmp_path / "gold.json").write_text(gold.model_dump_json(by_alias=True))
    s = run_one(PAPER, "venue", path, tmp_path / "gold.json", tmp_path, style="neurips",
                split="dev")
    assert s["usable"] and s["body_only"] and (tmp_path / "tests.venue.jsonl").is_file()
    # without an appendix: coverage_appendix is None and nothing is tagged body_only
    _, al2, tests2, _ = run(spec, index)
    assert al2.coverage_appendix is None and not body_only(al2)
    assert not any("body_only" in t.tags for t in tests2)


def test_low_body_coverage_is_unusable(synth_two_col, index) -> None:
    from paperparse.bench.testgen import usable

    gold = build_gold(synth_two_col[1])
    bad = [GoldElement(id=f"x{i}", kind="paragraph", section_path=[], level=None, number=None,
                       text="t", fragments=[f"Body sentence {i} that the PDF does not hold."],
                       in_appendix=False) for i in range(40)]
    gold = gold.model_copy(update={"elements": [*gold.elements, *bad]})
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    assert al.coverage_body < 0.85 and not usable(al)


def test_per_type_rng_streams_are_independent(synth_two_col, index) -> None:
    from paperparse.bench.testgen import _Gen

    gold, al, _, _ = run(synth_two_col[1], index)
    items = list(range(200))

    def gen():
        return _Gen(gold, index, al, paper_id=PAPER, pdf_id="arxiv", style="x", split="dev")

    g1 = gen()
    a = g1.sample(items, 7, "in_section")
    g2 = gen()
    g2.sample(items, 50, "order")  # another generator consumes its own stream
    g2.rng("text_present").shuffle(list(items))
    assert g2.sample(items, 7, "in_section") == a
    assert gen().sample(items, 7, "order") != a  # streams differ


def _pdf_index(tmp_path, lines: list[str]) -> PdfIndex:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    for i, text in enumerate(lines):
        page.insert_text((72, 72 + 28 * i), text, fontsize=10)
    doc.save(tmp_path / "x.pdf")
    doc.close()
    return PdfIndex(extract(tmp_path / "x.pdf"))


def _tiny_gold(**kw) -> GoldDoc:
    base = dict(paper_id="p", arxiv_id="0000.00000", html_source_url="u", title="Tiny",
                authors=[], elements=[], tables=[], figures=[], footnotes=[], equations=[],
                references=[], citations=[], urls=[], conversion_errors=0)
    base.update(kw)
    return GoldDoc(**base)


def test_heading_printed_with_number_dot(tmp_path) -> None:
    from paperparse.bench.testgen import _heading_strings

    assert _heading_strings("5.3", "RL") == ["5.3 RL", "5.3. RL", "RL"]
    assert _heading_strings("A.", "RL") == ["A. RL", "RL"]
    idx = _pdf_index(tmp_path, ["We apply Reinforcement Learning to many control problems.",
                                "5.3. Reinforcement Learning"])
    h = GoldElement(id="h", kind="heading", section_path=["Reinforcement Learning"], level=2,
                    number="5.3", text="Reinforcement Learning", fragments=[],
                    in_appendix=False)
    al = align(_tiny_gold(elements=[h]), idx, paper_id="p", pdf_id="arxiv")
    line = idx.atoms.line(al.headings["h"].line_ids[0])
    assert line.text.startswith("5.3.")


def test_footnote_with_empty_text_start_not_emitted(synth_two_col, index) -> None:
    gold, al, _, _ = run(synth_two_col[1], index)
    loc = next(v for v in al.footnotes.values() if v is not None)
    fn = GoldFootnote(id="fmath", mark="9", text="￼ is the learning rate used here.",
                      context_before="", **{"in": "body"})
    gold = gold.model_copy(update={"footnotes": [*gold.footnotes, fn]})
    al = al.model_copy(update={"footnotes": {**al.footnotes, "fmath": loc}})
    tests, notes = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv", style="neurips",
                            split="dev")
    assert all(t.params["text_start"].strip() for t in of(tests, "footnote"))
    assert any("fmath: empty text_start" in n for n in notes)


def test_equation_number_must_end_a_line(tmp_path) -> None:
    idx = _pdf_index(tmp_path, ["As shown in Eq. (1) we compute the loss for each batch.",
                                "y = f(x) + g(x) (2)"])
    gold = _tiny_gold(equations=[GoldEquation(id="q1", number="1", latex="x"),
                                 GoldEquation(id="q2", number="2", latex="y")])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    tests, notes = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x",
                            split="dev")
    assert [t.params["number"] for t in of(tests, "equation")] == ["2"]
    assert any("q1: (1) not found at a line end" in n for n in notes)


# ---------------------------------------------------------------- PKG-20261116-33

def test_blank_param_skips_one_test_with_note(synth_two_col, index) -> None:
    from paperparse.bench.testgen import _Gen, blank_params

    assert blank_params({"text": "  ", "page": 0, "context_before": None}) == ["text"]
    assert blank_params({"ref_titles": ["a", " "]}) == ["ref_titles"]
    assert blank_params({"text": "ok"}) == []
    spec = synth_two_col[1]
    gold = build_gold(spec)
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    g = _Gen(gold, index, al, paper_id=PAPER, pdf_id="arxiv", style="neurips", split="gen")
    g.add("footnote", {"marker": "1", "text_start": " "}, 0)
    g.add("text_present", {"text": "fine"}, 0)
    assert [t.type for t in g.tests] == ["text_present"]
    assert g.notes == ["blank_param: footnote skipped: blank text_start"]


def test_blind_write_outputs_no_review_no_overrides(synth_two_col, index, tmp_path) -> None:
    """Gen papers: blind and no overrides read."""
    path, spec = synth_two_col
    gold, al, tests, notes = run(spec, index)
    drop = of(tests, "text_present")[0].id
    yaml.safe_dump({"drop": [drop]}, (tmp_path / "overrides.yaml").open("w"))
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "unlocated.arxiv.md").write_text("stale")
    out = write_outputs(tmp_path, al, tests, notes, blind=True, use_overrides=False)
    assert drop in {t.id for t in out}  # overrides.yaml not read
    assert not (tmp_path / "review").exists()  # stale notes removed, no review dir
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "alignment.arxiv.json", "overrides.yaml", "tests.arxiv.jsonl"]


def test_test_split_applies_existing_overrides(synth_two_col, tmp_path) -> None:
    """A test-split paper with overrides.yaml (gold corrections) gets them applied, but no
    review/; the overrides file is never modified."""
    from paperparse.bench.testgen import main

    path, spec = synth_two_col
    man, papers = _mini(tmp_path, spec, path, [("tp", "test", True, "gold")])
    gold = tmp_path / "gold"
    main(["--paper", "tp", "--manifest", str(man), "--papers-root", str(papers),
          "--gold-root", str(gold)])
    base = load_tests(gold / "tp" / "tests.arxiv.jsonl")
    tp = of(base, "text_present")
    drop, edit = tp[0].id, tp[1].id
    ov = gold / "tp" / "overrides.yaml"
    ov.write_text(yaml.safe_dump({"drop": [drop], "edit": {edit: {"text": "edited"}}}))
    before = ov.read_bytes(), ov.stat().st_mtime_ns
    assert main(["--paper", "tp", "--manifest", str(man), "--papers-root", str(papers),
                 "--gold-root", str(gold)]) == 0
    out = {t.id: t for t in load_tests(gold / "tp" / "tests.arxiv.jsonl")}
    assert drop not in out and out[edit].params["text"] == "edited"
    assert all("split:test" in t.tags for t in out.values())
    assert not (gold / "tp" / "review").exists()
    assert (ov.read_bytes(), ov.stat().st_mtime_ns) == before  # read only


@pytest.mark.parametrize("split", ["dev", "test", "gen"])
def test_testgen_never_creates_overrides(synth_two_col, tmp_path, split) -> None:
    from paperparse.bench.testgen import main

    path, spec = synth_two_col
    root = "gold_gen" if split == "gen" else "gold"
    man, papers = _mini(tmp_path, spec, path, [("p1", split, True, root)])
    main(["--paper", "p1", "--manifest", str(man), "--papers-root", str(papers),
          "--gold-root", str(tmp_path / root)])
    assert (tmp_path / root / "p1" / "tests.arxiv.jsonl").exists()
    assert not list(tmp_path.rglob("overrides.yaml"))


def _mini(tmp_path, spec, path, entries, active=None):
    """Miniature benchmark: manifest entries (pid, split, core), PDFs and gold.json in the
    split's gold root (gold/ or gold_gen/)."""
    papers = tmp_path / "papers"
    man = tmp_path / "bench" / "papers.yaml"
    man.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (pid, split, core, root) in enumerate(entries):
        (papers / pid).mkdir(parents=True, exist_ok=True)
        (papers / pid / "arxiv.pdf").write_bytes(path.read_bytes())
        if root:
            gd = tmp_path / root / pid
            gd.mkdir(parents=True, exist_ok=True)
            (gd / "gold.json").write_text(build_gold(spec).model_dump_json(by_alias=True))
        rows.append({"paper_id": pid, "arxiv_id": f"2601.0000{k + 1}",
                     "expected_title": spec.title, "style": "revtex", "columns": 2,
                     "split": split, "core": core})
    man.write_text(yaml.safe_dump({"papers": rows}))
    if active is not None:
        (man.parent / "active.yaml").write_text(yaml.safe_dump({"papers": [
            {"paper_id": p, "split": s, "substituted_for": f} for p, s, f in active]}))
    return man, papers


def test_cli_all_uses_active_set_and_inherited_split(synth_two_col, tmp_path, capsys) -> None:
    from paperparse.bench.testgen import main

    path, spec = synth_two_col
    man, papers = _mini(tmp_path, spec, path, [
        ("dv", "dev", True, "gold"), ("ts", "test", True, None), ("rs", "dev", False, "gold")],
        active=[("dv", "dev", None), ("rs", "test", "ts")])
    gold = tmp_path / "gold"
    (gold / "rs" / "overrides.yaml").write_text("drop: []\n")
    assert main(["--all", "--manifest", str(man), "--papers-root", str(papers),
                 "--gold-root", str(gold)]) == 0
    out = capsys.readouterr().out
    assert "dv/arxiv" in out and "rs/arxiv" in out and "ts/" not in out
    rs = load_tests(gold / "rs" / "tests.arxiv.jsonl")
    assert rs and all("split:test" in t.tags for t in rs)  # inherited, not the manifest's dev
    assert not (gold / "rs" / "review").exists()  # blind: no review notes
    assert (gold / "dv" / "review" / "unlocated.arxiv.md").exists()
    # without active.yaml: the manifest's core entries
    (man.parent / "active.yaml").unlink()
    main(["--all", "--manifest", str(man), "--papers-root", str(papers),
          "--gold-root", str(gold)])
    out = capsys.readouterr().out
    assert "rs/" not in out and "ts/arxiv: skipped (no gold.json)" in out


def test_gen_build_into_gold_gen_with_status(synth_two_col, tmp_path, capsys) -> None:
    from paperparse.bench import blind
    from paperparse.bench.testgen import main

    path, spec = synth_two_col
    man, papers = _mini(tmp_path, spec, path, [
        ("g1", "gen", True, "gold_gen"), ("g2", "gen", True, "gold_gen"),
        ("g3", "gen", True, None)])
    gg = tmp_path / "gold_gen"
    blind.record_generator_error(gg / "g2", "gold_bbl", KeyError("x"))
    (gg / "g2" / "tests.arxiv.jsonl").write_text("stale\n")
    assert main(["--all", "--manifest", str(man), "--papers-root", str(papers),
                 "--gold-root", str(gg)]) == 0
    out = capsys.readouterr().out
    assert "g2/arxiv: skipped (generator error: gold_bbl)" in out
    files = sorted(p.relative_to(gg / "g1").as_posix() for p in (gg / "g1").rglob("*"))
    assert files == ["alignment.arxiv.json", "gold.json", "tests.arxiv.jsonl"]
    assert not (gg / "g2" / "tests.arxiv.jsonl").exists()
    status = (gg / "STATUS.md").read_text()
    rows = [ln for ln in status.splitlines() if ln.startswith("| g")]
    assert len(rows) == 3
    c1 = [c.strip() for c in rows[0].strip("|").split("|")]
    n1 = len(load_tests(gg / "g1" / "tests.arxiv.jsonl"))
    assert c1 == ["g1", "arxiv", "revtex", "1.000", "1.000", "—", "yes", str(n1), "—"]
    assert rows[1].endswith("| no | 0 | gold_bbl: KeyError |")
    assert rows[2].endswith("| no | 0 | no gold.json |")


def test_testgen_crash_on_gen_paper_recorded_class_only(synth_two_col, tmp_path, capsys,
                                                         monkeypatch) -> None:
    from paperparse.bench import blind, testgen

    path, spec = synth_two_col
    man, papers = _mini(tmp_path, spec, path, [("g1", "gen", True, "gold_gen")])

    def boom(*a, **kw):
        raise ValueError("secret paper text")

    monkeypatch.setattr(testgen, "run_one", boom)
    gg = tmp_path / "gold_gen"
    assert testgen.main(["--paper", "g1", "--manifest", str(man), "--papers-root",
                         str(papers), "--gold-root", str(gg)]) == 1
    out = capsys.readouterr().out
    assert "g1/arxiv: ERROR ValueError" in out and "secret" not in out
    assert blind.generator_errors(gg / "g1") == {"testgen:arxiv": "ValueError"}
    assert "| no | 0 | testgen:arxiv: ValueError |" in (gg / "STATUS.md").read_text()


def test_gold_html_failure_on_gen_paper_prints_class_only(tmp_path, capsys, monkeypatch) -> None:
    from paperparse.bench import blind, gold_html

    man = tmp_path / "papers.yaml"
    man.write_text(yaml.safe_dump({"papers": [{
        "paper_id": "g1", "arxiv_id": "2601.00001", "expected_title": "T", "style": "journal",
        "columns": 1, "split": "gen", "core": True}]}))

    def boom(*a, **kw):
        raise RuntimeError("secret paper text")

    monkeypatch.setattr(gold_html, "build_one", boom)
    assert gold_html.main(["--paper", "g1", "--manifest", str(man), "--gold-root",
                           str(tmp_path / "gg")]) == 1
    out = capsys.readouterr().out
    assert "g1: FAILED (RuntimeError)" in out and "secret" not in out
    assert blind.generator_errors(tmp_path / "gg" / "g1") == {"gold_html": "RuntimeError"}


# ---------------------------------------------------------------- PKG-20261117-45

def _gold(**kw) -> GoldDoc:
    base = dict(paper_id="inv", arxiv_id="2601.00045", html_source_url="x", title="",
                authors=[], elements=[], tables=[], figures=[], footnotes=[], equations=[],
                references=[], citations=[], urls=[], conversion_errors=0)
    base.update(kw)
    return GoldDoc(**base)


def _gen(gold: GoldDoc, idx: PdfIndex):
    al = align(gold, idx, paper_id="inv", pdf_id="venue")
    return generate(gold, idx, al, paper_id="inv", pdf_id="venue", style="acl", split="dev")


def _table_pdf(tmp_path: Path, gizmo: str) -> PdfIndex:
    """One page: an invented table whose first-column cell prints `gizmo`."""
    import pymupdf

    p = tmp_path / f"tab-{abs(hash(gizmo))}.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((72, 100), "Table 1: Invented widget scores.", fontsize=10)
    for y, (a, b) in zip((130, 150, 170, 190), [("Method", "Score"), (gizmo, "12.5"),
                                                  ("Doohickey", "13.7"), ("Gadget (2×)", "14.1")]):
        page.insert_text((72, y), a, fontsize=10)
        page.insert_text((300, y), b, fontsize=10)
    doc.save(p)
    return PdfIndex(extract(p))


def _table_gold() -> GoldDoc:
    grid = [["Method", "Score"], ["Gizmo ￻[7]￻", "12.5"], ["Doohickey", "13.7"],
            ["Gadget (2×2\\times)", "14.1"]]  # TeX leaked from unparsed math (H2)
    cells = [GoldCell(r=r, c=c, rs=1, cs=1, text=t, has_math=False, is_header=r == 0)
             for r, row in enumerate(grid) for c, t in enumerate(row)]
    tab = GoldTable(id="T1", label="Table 1", caption="Invented widget scores.", n_rows=4,
                    n_cols=2, header_rows=1, cells=cells, in_appendix=False, nested=False)
    return _gold(tables=[tab])


def test_table_cell_citation_neighbour_dropped_when_not_printed(tmp_path) -> None:
    """H1: the PDF numbers the citation [6], the gold (another version) [7]: the
    neighbour keys holding "Gizmo [7]" are dropped, the cell "Gizmo [7]" is no test."""
    tests, notes = _gen(_table_gold(), _table_pdf(tmp_path, "Gizmo [6]"))
    cells = {t.params["cell"]: t.params for t in of(tests, "table_cell")}
    assert "Gizmo [7]" not in cells and "Gizmo [6]" not in cells
    assert cells["12.5"] == {"label": "Table 1", "cell": "12.5", "up": "Score", "down": "13.7"}
    # the up-neighbour of "Doohickey" is the citation cell: the key is dropped, the lookup
    # does not walk on to "Score"
    assert cells["Doohickey"] == {"label": "Table 1", "cell": "Doohickey", "right": "13.7"}
    assert any("with citation not printed" in n for n in notes)


def test_table_cell_citation_neighbour_kept_when_printed(tmp_path) -> None:
    tests, _ = _gen(_table_gold(), _table_pdf(tmp_path, "Gizmo [7]"))
    cells = {t.params["cell"]: t.params for t in of(tests, "table_cell")}
    assert cells["12.5"]["left"] == "Gizmo [7]" and cells["12.5"]["left_heading"] == "Gizmo [7]"
    assert cells["Gizmo [7]"]["right"] == "12.5"


def test_table_cell_params_never_contain_tex(tmp_path) -> None:
    """H2: a cell whose gold text carries a TeX control sequence is neither a cell test
    nor a neighbour value."""
    from paperparse.bench.testgen import TEX_CONTROL, _cell_text

    assert _cell_text("Gadget (2×2\\times)") is None and _cell_text("a \\ b") == "a \\ b"
    tests, _ = _gen(_table_gold(), _table_pdf(tmp_path, "Gizmo [7]"))
    cells = {t.params["cell"]: t.params for t in of(tests, "table_cell")}
    assert "14.1" in cells and "left" not in cells["14.1"] and "left_heading" not in cells["14.1"]
    assert not any(isinstance(v, str) and TEX_CONTROL.search(v)
                   for t in of(tests, "table_cell") for v in t.params.values())


def _heading_gold() -> GoldDoc:
    def par(id_, sec, text):
        return GoldElement(id=id_, kind="paragraph", section_path=[sec], level=None,
                           number=None, text=text, fragments=[text], in_appendix=False)

    return _gold(elements=[
        el("h1", "heading", ["Widget Calibration"], "Widget Calibration", level=1, number="2"),
        par("p1", "Widget Calibration",
            "Widget calibration fixes the invented gauge offsets once per run."),
        el("h2", "heading", ["Sprocket Alignment"], "Sprocket Alignment", level=1,
           number="A.3"),
        par("p2", "Sprocket Alignment",
            "Sprocket alignment parts are listed in the invented appendix only."),
        el("h3", "heading", ["Gear Ratios"], "Gear Ratios", level=1, number="Appendix B"),
        par("p3", "Gear Ratios",
            "Gear ratios are chosen from a small invented catalogue each day."),
    ])


def test_heading_needs_line_anchored_location() -> None:
    """H3: "Sprocket Alignment" is printed only in mid-line prose: no heading location,
    no heading test. "Gear Ratios" is printed "B. Gear Ratios" (gold number "Appendix B"):
    a section-number token before the title still anchors it."""
    gold = _heading_gold()
    gold = gold.model_copy(update={"elements": [e for e in gold.elements if e.id != "p2"]})
    idx = _index([[
        ("2 Widget Calibration", 60, 440),
        ("Widget calibration fixes the invented gauge offsets once per run.", 60, 460),
        ("as noted, sprocket alignment is left to future invented work", 60, 480),
        ("B. Gear Ratios", 60, 500),
        ("Gear ratios are chosen from a small invented catalogue each day.", 60, 520),
    ]])
    al = align(gold, idx, paper_id="inv", pdf_id="venue")
    assert al.headings["h2"] is None  # only a mid-line (prose) occurrence
    assert al.headings["h1"] is not None and al.headings["h3"] is not None  # "B." prefix
    tests, notes = generate(gold, idx, al, paper_id="inv", pdf_id="venue", style="acl",
                            split="dev")
    assert sorted(t.params["title"] for t in of(tests, "heading")) == [
        "Gear Ratios", "Widget Calibration"]
    assert any(n.startswith("heading: h2") for n in notes)


def test_in_section_dropped_with_its_heading() -> None:
    """H3: an in_section test never names a section whose heading got no heading test."""
    gold = _heading_gold()
    idx = _index([[
        ("2 Widget Calibration", 60, 440),
        ("Widget calibration fixes the invented gauge offsets once per run.", 60, 460),
        ("as noted, sprocket alignment is left to future invented work", 60, 480),
        ("B. Gear Ratios", 60, 500),
        ("Gear ratios are chosen from a small invented catalogue each day.", 60, 520),
        ("The parts for the sprocket alignment are listed in the invented appendix.", 60, 540),
    ]])
    gold = gold.model_copy(update={"elements": [
        e if e.id != "p2" else e.model_copy(update={
            "text": "The parts for the sprocket alignment are listed in the invented appendix.",
            "fragments": ["The parts for the sprocket alignment are listed in the invented "
                          "appendix."]})
        for e in gold.elements]})
    tests, notes = _gen(gold, idx)
    secs = sorted(t.params["section_title"] for t in of(tests, "in_section"))
    assert secs == ["Gear Ratios", "Widget Calibration"]
    assert "Sprocket Alignment" not in {t.params["title"] for t in of(tests, "heading")}
    assert any(n.startswith("in_section: p2") for n in notes)


# ---------------------------------------------------------------- PKG-20261117-63

CAP = "Results of the main experiment on all tasks."


def _blk_index(lines: list[tuple[str, int]]) -> PdfIndex:
    """One page; `lines` = (text, source block) top to bottom, 30 pt apart."""
    out = [_ln(0, k, text, 60, 100 + 30 * k) for k, (text, _) in enumerate(lines)]
    out = [dataclasses.replace(ln, src_block=src) for ln, (_, src) in zip(out, lines)]
    return PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=[PageAtoms(
        index=0, width=600, height=800, rotation=0, text_layer="native", lines=out)]))


def _cap_align(idx: PdfIndex, label: str, caption: str = CAP, kind: str = "table"):
    if kind == "table":
        gold = _tiny_gold(tables=[GoldTable(id="T1", label=label, caption=caption, n_rows=0,
                                            n_cols=0, header_rows=0, cells=[],
                                            in_appendix=False, nested=False)])
    else:
        gold = _tiny_gold(figures=[GoldFigure(id="T1", label=label, caption=caption,
                                              in_appendix=False)])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    loc = al.captions["T1"]
    first = idx.atoms.line(loc.line_ids[0]).text if loc is not None else None
    return al.caption_labels.get("T1"), first


def test_caption_strings_order_today_first():
    """Today's strings keep their order and are not line-anchored; the added ones follow,
    variant-major / form-minor, line-anchored."""
    from paperparse.bench.testgen import _caption_strings
    c = _caption_strings("Table 2", "Results here.")
    assert c[:2] == [("Table 2: Results here.", "Table 2", False),
                     ("Table 2. Results here.", "Table 2", False)]
    assert c[2:] == [("Table 2 Results here.", "Table 2", True),
                     ("Table II: Results here.", "Table II", True),
                     ("Table II. Results here.", "Table II", True),
                     ("Table II Results here.", "Table II", True)]
    # no caption start: the bare label is not a candidate
    assert [s for s, _, _ in _caption_strings("Table 2", "")] == [
        "Table 2:", "Table 2.", "Table II:", "Table II."]


@pytest.mark.parametrize("same_block", [True, False])
def test_caption_label_alone_on_its_line(same_block):
    idx = _blk_index([("Some body text of the paper that runs on.", 0),
                      ("TABLE 1", 1), (CAP.upper(), 1 if same_block else 2)])
    label, line = _cap_align(idx, "Table 1")
    assert label == "Table 1" and line == "TABLE 1"


def test_caption_roman_printed_for_arabic_gold_label():
    idx = _blk_index([("Some body text of the paper that runs on.", 0),
                      ("TABLE II. " + CAP, 1)])
    assert _cap_align(idx, "Table 2") == ("Table II", "TABLE II. " + CAP)
    # label alone on its line and roman (IEEE conference style)
    idx = _blk_index([("TABLE II", 1), (CAP.upper(), 1)])
    assert _cap_align(idx, "Table 2") == ("Table II", "TABLE II")
    # figures too
    idx = _blk_index([("Fig. III: " + CAP, 1)])
    assert _cap_align(idx, "Figure 3", kind="figure") == ("Fig. III", "Fig. III: " + CAP)


def test_caption_gold_roman_pdf_arabic_still_located():
    idx = _blk_index([("Table 4: " + CAP, 1)])
    assert _cap_align(idx, "TABLE IV") == ("Table 4", "Table 4: " + CAP)


def test_caption_new_forms_not_taken_mid_line():
    """The same words in mid-line are a reference in prose, not the caption."""
    idx = _blk_index([("As we compare in Table 1 results of the main experiment on all "
                       "tasks.", 0), ("As we compare in Table I. results of the main "
                                      "experiment on all tasks.", 1)])
    assert _cap_align(idx, "Table 1") == (None, None)


def test_caption_prose_at_line_start_before_the_caption():
    """A prose line that starts with the label words ("Table 1 shows ...") before the
    caption does not match: the candidates carry the caption's first words. The caption
    found is the first located candidate in candidate order."""
    idx = _blk_index([("Table 1 shows the results of the main experiment.", 0),
                      ("Table 1", 1), (CAP, 1)])
    assert _cap_align(idx, "Table 1") == ("Table 1", "Table 1")


def test_caption_located_today_keeps_its_location():
    """New candidates that also match elsewhere (even earlier in the document) never move
    a caption that a string of today matches."""
    idx = _blk_index([("Table I " + CAP, 0), ("Table 1 " + CAP, 1), ("Table 1: " + CAP, 2)])
    label, line = _cap_align(idx, "Table 1")
    assert (label, line) == ("Table 1", "Table 1: " + CAP)


# ---------------------------------------------------------------- PKG-20261118-85 (refs)

def _ref(i: int, raw: str, title: str | None, src: str) -> GoldReference:
    return GoldReference(id=f"bib.bib{i}", index=i - 1, label=f"[{i}]", raw=raw, title=title,
                         year="2020", first_author_surname=None, fields_source=src)


_PRINTED_REFS = [
    "References",
    "[1] Alice Inventor and Bob Maker. Sprocket alignment for invented machines. 2020.",
    "[2] C. Writer and D. Reader. Gear trains in imaginary clocks. Invented Press, 2020.",
    "[3] E. Smith. Notes. 2020.",
]


def test_reference_located_by_html_title_when_raw_start_differs(tmp_path) -> None:
    """LaTeXML formats a .bib itself (initials, year after the authors); the PDF prints
    full names: the raw start is not found, the ltx_bib_title title is."""
    from paperparse.bench.testgen import _ref_strings

    idx = _pdf_index(tmp_path, _PRINTED_REFS)
    r1 = _ref(1, "A. Inventor and B. Maker (2020) Sprocket alignment for invented machines.",
              "Sprocket alignment for invented machines", "html")
    assert _ref_strings(r1) == ["A. Inventor and B. Maker (2020)",
                                "Sprocket alignment for invented machines"]
    gold = _tiny_gold(references=[r1])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    loc = al.references["bib.bib1"]
    assert loc is not None and idx.atoms.line(loc.line_ids[0]).text.startswith("[1] Alice")
    tests, _ = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x", split="dev")
    (t,) = of(tests, "reference")
    assert t.params["title"] == "Sprocket alignment for invented machines"


def test_reference_located_by_raw_start_when_title_not_printed(tmp_path) -> None:
    idx = _pdf_index(tmp_path, _PRINTED_REFS)
    # the html title differs from the printed one: located by today's raw start, keeps
    # that location; no reference test (its title is not printed), citation titles fall
    # back to the raw start
    r2 = _ref(2, "C. Writer and D. Reader. Gear trains in imaginary clocks. 2020.",
              "Gear Trains for Imaginary Clockwork", "html")
    gold = _tiny_gold(references=[r2])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    today = align(gold.model_copy(update={"references": [r2.model_copy(
        update={"title": None})]}), idx, paper_id="p", pdf_id="arxiv")
    assert al.references["bib.bib2"] is not None
    assert al.references["bib.bib2"] == today.references["bib.bib2"]
    tests, notes = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x",
                            split="dev")
    assert of(tests, "reference") == []
    assert any("title not printed" in n for n in notes)


def test_reference_bbl_title_wins_and_untitled_item_as_before(tmp_path) -> None:
    from paperparse.bench.testgen import _ref_string, _ref_strings

    idx = _pdf_index(tmp_path, _PRINTED_REFS)
    # a .bbl title is the only search string, as before
    rb = _ref(2, "C. Writer and D. Reader. Gear trains in imaginary clocks. 2020.",
              "Gear trains in imaginary clocks", "bbl")
    assert _ref_strings(rb) == ["Gear trains in imaginary clocks"] == [_ref_string(rb)]
    # no title at all: the raw start, as before
    r3 = _ref(3, "E. Smith. Notes. 2020.", None, "html")
    assert _ref_strings(r3) == ["E. Smith. Notes. 2020."]
    gold = _tiny_gold(references=[rb, r3])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    assert al.references["bib.bib2"] is not None and al.references["bib.bib3"] is not None
    tests, _ = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x", split="dev")
    assert [t.params["title"] for t in of(tests, "reference")] == [
        "Gear trains in imaginary clocks"]


def test_citation_titles_use_printed_title(tmp_path) -> None:
    idx = _pdf_index(tmp_path, ["As shown in the invented sprocket study [1] we proceed.",
                                *_PRINTED_REFS])
    r1 = _ref(1, "A. Inventor and B. Maker (2020) Sprocket alignment for invented machines.",
              "Sprocket alignment for invented machines", "html")
    cit = GoldCitation(id="cit1", context_before="As shown in the invented sprocket study",
                       ref_ids=["bib.bib1"], element_id="p1")
    gold = _tiny_gold(references=[r1], citations=[cit])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    tests, _ = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x", split="dev")
    (t,) = of(tests, "citation")
    assert t.params["ref_titles"] == ["Sprocket alignment for invented machines"]


# ---------------------------------------------------------------- PKG-75 heading depth

def test_heading_depth_param_from_section_path(synth_two_col, index) -> None:
    """`depth` = headings on the gold section path (itself included), beside the rank
    `level`: a paragraph-rank heading directly under a section (4, 2), a subsection (2, 2),
    an appendix heading (1, 1). The test id does not depend on `depth`."""
    from paperparse.bench.schema import BenchTest

    spec = synth_two_col[1]
    gold = build_gold(spec)
    upd = {"h2": {"section_path": ["Introduction", "Method"], "level": 4},
           "h3": {"section_path": ["Introduction", "Results"], "level": 2},
           "h_refs": {"section_path": ["References"], "level": 1, "in_appendix": True}}
    gold = gold.model_copy(update={"elements": [
        e.model_copy(update=upd[e.id]) if e.id in upd else e for e in gold.elements]})
    al = align(gold, index, paper_id=PAPER, pdf_id="arxiv")
    tests, _ = generate(gold, index, al, paper_id=PAPER, pdf_id="arxiv", style="neurips",
                        split="dev")
    heads = {t.params["title"]: t for t in of(tests, "heading")}
    got = {k: (t.params["level"], t.params["depth"], t.params["parent_title"])
           for k, t in heads.items()}
    assert got["Method"] == (4, 2, "Introduction")
    assert got["Results"] == (2, 2, "Introduction")
    assert got["References"] == (1, 1, None) and "appendix" in heads["References"].tags
    assert got["Introduction"] == (1, 1, None)
    for t in heads.values():
        no_depth = {k: v for k, v in t.params.items() if k != "depth"}
        assert t.id == BenchTest.make_id(PAPER, "arxiv", "heading", no_depth)


# ---------------------------------------------------------------- PKG-89 number_printed

def test_heading_number_printed_param() -> None:
    """`number_printed` = the text of the located heading line before the title: the
    printed "2" (gold "2"), the printed "B." (gold "Appendix B"), "" for a heading printed
    without a label (gold "A.3"). Not part of the test id."""
    gold = _heading_gold()
    idx = _index([[
        ("2 Widget Calibration", 60, 440),
        ("Widget calibration fixes the invented gauge offsets once per run.", 60, 460),
        ("Sprocket Alignment", 60, 480),
        ("Sprocket alignment parts are listed in the invented appendix only.", 60, 500),
        ("B. Gear Ratios", 60, 520),
        ("Gear ratios are chosen from a small invented catalogue each day.", 60, 540),
    ]])
    al = align(gold, idx, paper_id="inv", pdf_id="venue")
    tests, _ = generate(gold, idx, al, paper_id="inv", pdf_id="venue", style="acl",
                        split="dev")
    heads = {t.params["title"]: t for t in of(tests, "heading")}
    got = {k: (t.params["number"], t.params["number_printed"]) for k, t in heads.items()}
    assert got == {"Widget Calibration": ("2", "2"), "Sprocket Alignment": ("A.3", ""),
                   "Gear Ratios": ("Appendix B", "B.")}
    for t in heads.values():
        rest = {k: v for k, v in t.params.items() if k not in ("depth", "number_printed")}
        assert t.id == BenchTest.make_id("inv", "venue", "heading", rest)


def test_heading_number_printed_on_line_before_title_in_block() -> None:
    """A label printed on its own line of the same block ("IV" above "RESULTS"): the text
    from the start of the match line up to the title, whitespace collapsed."""
    gold = _tiny_gold(elements=[GoldElement(
        id="h", kind="heading", section_path=["Results"], level=1, number="4",
        text="Results", fragments=[], in_appendix=False)])
    lines = [_ln(0, i, f"{BODY} A{chr(65 + i)}", 60, 100 + 30 * i) for i in range(11)]
    a = _ln(0, 50, "IV.", 60, 440)
    b = _ln(0, 51, "Results", 60, 454)
    b = dataclasses.replace(b, src_block=50) if dataclasses.is_dataclass(b) else \
        b.model_copy(update={"src_block": 50})
    idx = PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=[PageAtoms(
        index=0, width=600, height=800, rotation=0, text_layer="native",
        lines=[*lines, a, b])]))
    loc = idx.locate("IV. Results", line_start=True)
    assert loc is not None
    assert idx.line_prefix(loc, ["IV. Results", "Results"], "Results") == "IV."
    loc2 = idx.locate("Results", line_start=True)
    # the bare title matches only where its line starts: "" before it
    assert idx.line_prefix(loc2, ["Results"], "Results") == ""
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    (t,) = of(generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x",
                       split="dev")[0], "heading")
    assert t.params["number_printed"] == ""  # gold "4": matched by the bare title line


def test_heading_number_printed_cross_block_and_title_like_label() -> None:
    """A label and title in separate source blocks ("APPENDIX A" | "MULTIHEAD WIDGETS",
    a cross-block match) give the label "APPENDIX A"; a heading whose title is the word
    of its label ("APPENDIX", gold number "Appendix B") printed alone gives ""."""
    gold = _tiny_gold(elements=[
        GoldElement(id="h1", kind="heading", section_path=["Multihead Widgets"], level=1,
                    number="Appendix A", text="Multihead Widgets", fragments=[],
                    in_appendix=True),
        GoldElement(id="h2", kind="heading", section_path=["Appendix"], level=1,
                    number="Appendix B", text="Appendix", fragments=[], in_appendix=True)])
    idx = _index([[("APPENDIX A", 60, 440), ("MULTIHEAD WIDGETS", 60, 456),
                   ("APPENDIX", 60, 520)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    assert al.headings["h1"].cross_block
    tests, _ = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x", split="dev")
    got = {t.params["title"]: t.params["number_printed"] for t in of(tests, "heading")}
    assert got == {"Multihead Widgets": "APPENDIX A", "Appendix": ""}


# ---------------------------------------------------------------- PKG-97 rule O

def _h(id_: str, number: str | None, text: str) -> GoldElement:
    return GoldElement(id=id_, kind="heading", section_path=[text], level=2, number=number,
                       text=text, fragments=[], in_appendix=False)


def _printed(gold: GoldDoc, idx: PdfIndex) -> dict[str, str | None]:
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    tests, _ = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x", split="dev")
    return {t.params["title"]: t.params.get("number_printed") for t in of(tests, "heading")}


def _line_text(idx: PdfIndex, loc) -> str:
    return idx.atoms.line(loc.line_ids[0]).text


def test_heading_strings_unchanged_by_rule_o() -> None:
    from paperparse.bench.testgen import _heading_strings

    assert _heading_strings("III-A", "T") == ["III-A T", "III-A. T", "T"]
    assert _heading_strings("3", "T") == ["3 T", "3. T", "T"]
    assert _heading_strings("A", "T") == ["A T", "A. T", "T"]
    assert _heading_strings(None, "T") == ["T"]


def test_heading_label_forms() -> None:
    from paperparse.bench.testgen import _heading_label_forms

    assert _heading_label_forms("III-A") == ("A.", "A)")
    assert _heading_label_forms("II.1") == ("1.", "1)")
    for n in ("3", "3.", "A", None):
        assert _heading_label_forms(n) == ()


def test_rule_o_label_occurrence_preferred_and_next_heading_after_it() -> None:
    """A list item `i) Title: ...` and a short label-less line come first; the heading is
    located at `A. Title` (bare-title candidate, offset behind the label) and the next
    heading is searched after it."""
    gold = _tiny_gold(elements=[_h("h1", "II-A", "Invented Gadgets"),
                                _h("h2", "II-B", "Spare Parts")])
    idx = _index([[("B. Spare Parts", 60, 420),
                   ("i) Invented Gadgets: an invented list item of the overview", 60, 440),
                   ("Invented Gadgets", 60, 460),
                   ("Spare Parts", 60, 480),
                   ("A. Invented Gadgets", 60, 500),
                   ("B. Spare Parts", 60, 520)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    h1, h2 = al.headings["h1"], al.headings["h2"]
    assert _line_text(idx, h1) == "A. Invented Gadgets" and h1.offset == 2
    assert h1.bbox[1] == 500 and h2.bbox[1] == 520 and not h2.wrapped
    assert _printed(gold, idx) == {"Invented Gadgets": "A.", "Spare Parts": "B."}


def test_rule_o_label_only_before_previous_heading_keeps_today() -> None:
    from paperparse.bench.testgen import _first_located, _heading_strings

    gold = _tiny_gold(elements=[_h("h1", "II-A", "First Widgets"),
                                _h("h2", "II-B", "Spare Parts")])
    idx = _index([[("B. Spare Parts", 60, 420), ("A. First Widgets", 60, 440),
                   ("Spare Parts", 60, 460)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    today = _first_located(idx, _heading_strings("II-B", "Spare Parts"),
                           after=al.headings["h1"], line_start=True)[1]
    assert al.headings["h2"] == today and today.bbox[1] == 460
    assert _printed(gold, idx)["Spare Parts"] == ""


def test_rule_o_label_in_separate_line_read_through_rule_r() -> None:
    gold = _tiny_gold(elements=[_h("h", "II-A", "Invented Gadgets")])
    a = _ln(0, 150, "A.", 60, 500)
    b = _ln(0, 151, "Invented Gadgets", 75, 500)
    b = dataclasses.replace(b, src_block=150) if dataclasses.is_dataclass(b) else \
        b.model_copy(update={"src_block": 150})
    base = _index([[("Invented Gadgets", 60, 440)]])
    pa = base.atoms.pages[0]
    idx = PdfIndex(DocAtoms(path="x.pdf", sha256="0", pages=[PageAtoms(
        index=0, width=600, height=800, rotation=0, text_layer="native",
        lines=[*pa.lines, a, b])]))
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    assert al.headings["h"].line_ids == ["p000-l0151"] and al.headings["h"].offset == 2
    assert _printed(gold, idx) == {"Invented Gadgets": "A."}


def test_rule_o_first_candidate_already_labelled_is_today() -> None:
    from paperparse.bench.testgen import _first_located, _heading_strings

    gold = _tiny_gold(elements=[_h("h", "IV-C", "Invented Gadgets")])
    idx = _index([[("C. Invented Gadgets", 60, 440), ("Invented Gadgets", 60, 480)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    assert al.headings["h"] == _first_located(idx, _heading_strings("IV-C", "Invented Gadgets"),
                                              line_start=True)[1]


def test_rule_o_not_tried_when_full_number_printed() -> None:
    from paperparse.bench.testgen import _first_located, _heading_strings

    gold = _tiny_gold(elements=[_h("h", "2.1", "Invented Gadgets")])
    idx = _index([[("1) Invented Gadgets", 60, 440), ("2.1 Invented Gadgets", 60, 480)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    today = _first_located(idx, _heading_strings("2.1", "Invented Gadgets"), line_start=True)[1]
    assert al.headings["h"] == today and today.bbox[1] == 480


def test_rule_o_dotted_number_last_component() -> None:
    gold = _tiny_gold(elements=[_h("h", "III.2.1", "Invented Gadgets")])
    idx = _index([[("Invented Gadgets", 60, 440), ("1. Invented Gadgets", 60, 480)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    assert al.headings["h"].bbox[1] == 480 and al.headings["h"].offset == 2
    assert _printed(gold, idx) == {"Invented Gadgets": "1."}


def test_rule_o_one_component_number_location_as_today() -> None:
    from paperparse.bench.testgen import _first_located, _heading_strings

    gold = _tiny_gold(elements=[_h("h", "2", "Invented Gadgets")])
    idx = _index([[("Invented Gadgets", 60, 440), ("2) Invented Gadgets", 60, 480)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    today = _first_located(idx, _heading_strings("2", "Invented Gadgets"), line_start=True)[1]
    assert al.headings["h"] == today and today.bbox[1] == 440


def test_rule_o_heading_pair_order_test_uses_bare_titles() -> None:
    gold = _tiny_gold(elements=[_h("h1", "II-A", "Invented Gadgets"),
                                _h("h2", "II-B", "Spare Parts")])
    idx = _index([[("A. Invented Gadgets", 60, 440), ("B. Spare Parts", 60, 480)]])
    al = align(gold, idx, paper_id="p", pdf_id="arxiv")
    tests, _ = generate(gold, idx, al, paper_id="p", pdf_id="arxiv", style="x", split="dev")
    assert ("Invented Gadgets", "Spare Parts") in orders(tests)
