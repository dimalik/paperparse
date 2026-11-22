"""Tests for paperparse.bench.gold_html (PKG-20261116-10)."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from paperparse.bench.gold_html import (
    CITE,
    MATH,
    REF,
    build_one,
    fragments,
    main,
    node_text,
    parse_html,
    parse_html_with_stats,
)
from paperparse.bench.schema import GoldDoc

FIXTURE = Path(__file__).parent / "fixtures" / "latexml_sample.html"
PROJECT = Path(__file__).resolve().parents[1]
ATTENTION = PROJECT / "papers" / "vaswani2017-attention" / "html" / "index.html"
MARKERS = (MATH, CITE, REF)


@pytest.fixture(scope="module")
def doc() -> GoldDoc:
    return parse_html(FIXTURE.read_text(encoding="utf-8"), paper_id="sample",
                      arxiv_id="0000.00000", source_url="https://arxiv.org/html/0000.00000v1")


def _p(html: str):
    soup = BeautifulSoup(f"<p class='ltx_p'>{html}</p>", "lxml")
    return soup.find("p")


# ---------------------------------------------------------------- node_text

def test_node_text_markers() -> None:
    node = _p("A <math class='ltx_Math' alttext='x'><mi>x</mi></math> and "
              "<cite class='ltx_cite'>[<a class='ltx_ref' href='#bib.bib1'>1</a>]</cite> "
              "see <a class='ltx_ref' href='#S2'><span class='ltx_text ltx_ref_tag'>2</span></a>.")
    assert node_text(node) == f"A {MATH} and {CITE}[1]{CITE} see {REF}2{REF}."


def test_node_text_removes_notes_errors_tags_and_collapses_ws() -> None:
    node = _p("  <span class='ltx_tag ltx_tag_section'>3 </span>Some\n\n  text"
              "<span class='ltx_note ltx_role_footnote'><sup class='ltx_note_mark'>1</sup>"
              "<span class='ltx_note_content'>hidden</span></span> here "
              "<span class='ltx_ERROR undefined'>\\bad</span> end ")
    assert node_text(node) == "Some text here end"


def test_node_text_ignores_math_internals() -> None:
    node = _p("<math class='ltx_Math' alttext='a+b'><mi>a</mi><mo>+</mo><mi>b</mi>"
              "<annotation>a+b</annotation></math>")
    assert node_text(node) == MATH


# ---------------------------------------------------------------- fragments

def test_fragments_split_and_filter() -> None:
    text = (f"one two three four five {MATH} six seven eight nine ten. "
            f"Short bit here {CITE}[1, 2]{CITE} after the cite there are words. "
            f"Eleven twelve thirteen fourteen fifteen {REF}Table 1{REF} too short")
    assert fragments(text) == [
        "one two three four five",
        "six seven eight nine ten.",
        "after the cite there are words.",
        "Eleven twelve thirteen fourteen fifteen",
    ]


def test_fragments_strip_punctuation_tokens() -> None:
    assert fragments(f"{MATH} , while also improving the model a lot ; {MATH}") == [
        "while also improving the model a lot"]


def test_fragments_sentence_end_needs_uppercase() -> None:
    assert fragments("We use e.g. this one rule here. and not split here") == [
        "We use e.g. this one rule here. and not split here"]


# ---------------------------------------------------------------- fixture: metadata

def test_title_and_authors(doc: GoldDoc) -> None:
    assert doc.title == "A Sample Paper on Gold Extraction"
    assert [(a.name, a.emails) for a in doc.authors] == [
        ("Alice Smith", ["alice@example.org"]), ("Bob Jones", [])]


def test_elements_order_kinds_levels_paths(doc: GoldDoc) -> None:
    got = [(e.kind, e.level, e.section_path) for e in doc.elements]
    intro, method, impl = ["Introduction"], ["Method"], ["Method", "Implementation Details"]
    assert got == [
        ("abstract", None, []),
        ("heading", 1, intro),
        ("paragraph", None, intro),
        ("paragraph", None, intro),
        ("paragraph", None, intro),
        ("list_item", None, intro),
        ("list_item", None, intro),
        ("heading", 1, method),
        ("paragraph", None, method),
        ("heading", 2, impl),
        ("paragraph", None, impl),
        ("heading", 1, ["Conclusion"]),
        ("paragraph", None, ["Conclusion"]),
        ("heading", 1, ["Extra Results"]),
        ("paragraph", None, ["Extra Results"]),
    ]
    for e in doc.elements:
        if e.kind == "heading":
            assert e.section_path[-1] == e.text
    assert [e.number for e in doc.elements if e.kind == "heading"] == [
        "1", "2", "2.1", "3", "Appendix A"]
    assert len({e.id for e in doc.elements}) == len(doc.elements)


def test_appendix_flag(doc: GoldDoc) -> None:
    flags = [(e.text[:20], e.in_appendix) for e in doc.elements if e.in_appendix]
    assert flags == [("Extra Results", True), ("This appendix lists ", True)]


def test_element_texts(doc: GoldDoc) -> None:
    by_id = {e.id: e for e in doc.elements}
    assert by_id["S1.p1.1"].text == (
        f"Document parsing has a long history in information retrieval research "
        f"{CITE}[1, 2]{CITE}. Every model computes a score {MATH} for each candidate span "
        f"in the page. As shown in Table {REF}1{REF}, the method works well on many "
        f"benchmark documents.")
    # footnote removed, ltx_ERROR removed, list bullet tag removed
    assert "released" not in by_id["S1.p2.1"].text
    assert by_id["S2.SS1.p1.1"].text.endswith("failed to convert during rendering of this paper.")
    assert by_id["S1.I1.i1"].text == (
        "a robust converter from rendered HTML into structured gold records;")


def test_fragments_on_fixture(doc: GoldDoc) -> None:
    by_id = {e.id: e for e in doc.elements}
    assert by_id["S1.p1.1"].fragments == [
        "Document parsing has a long history in information retrieval research",
        "Every model computes a score",
        "for each candidate span in the page.",
        "the method works well on many benchmark documents.",
    ]
    for e in doc.elements:
        for f in e.fragments:
            assert len(f.split()) >= 5
            assert not any(m in f for m in MARKERS)


# ---------------------------------------------------------------- fixture: objects

def test_footnote(doc: GoldDoc) -> None:
    assert len(doc.footnotes) == 1
    fn = doc.footnotes[0]
    assert (fn.mark, fn.text, fn.context_before, fn.in_) == (
        "1", "The code is released under an open license.",
        "Our parser runs entirely on local commodity hardware", "body")


def test_equation(doc: GoldDoc) -> None:
    assert [(q.number, q.latex) for q in doc.equations] == [("1", "E=mc^{2}")]


def test_figure(doc: GoldDoc) -> None:
    assert [(f.label, f.caption, f.in_appendix) for f in doc.figures] == [
        ("Figure 1", "Overview of the extraction pipeline.", False)]


def test_table(doc: GoldDoc) -> None:
    assert len(doc.tables) == 1
    t = doc.tables[0]
    assert (t.label, t.caption, t.n_rows, t.n_cols, t.header_rows, t.nested) == (
        "Table 1", "Results on the benchmark.", 4, 3, 2, False)
    cells = {(c.r, c.c): c for c in t.cells}
    assert (cells[(0, 1)].text, cells[(0, 1)].cs, cells[(0, 1)].rs) == ("Score", 2, 1)
    assert (cells[(0, 0)].text, cells[(0, 0)].rs) == ("Model", 2)
    assert (cells[(2, 0)].text, cells[(2, 0)].rs, cells[(2, 0)].is_header) == ("Ours", 2, False)
    assert (cells[(3, 1)].text, cells[(3, 2)].text) == ("89.0", "88.5")
    assert cells[(2, 2)].has_math and cells[(2, 2)].text == MATH
    assert all(cells[k].is_header for k in [(0, 0), (0, 1), (1, 1), (1, 2)])
    assert len(t.cells) == 9


def test_references(doc: GoldDoc) -> None:
    got = [(r.id, r.index, r.label, r.year, r.fields_source) for r in doc.references]
    assert got == [
        ("bib.bib1", 0, "[1]", None, "none"),
        ("bib.bib2", 1, "[2]", "1950a", "html"),
        ("bib.bib3", 2, "[3]", "1952", "html"),
    ]
    assert doc.references[1].raw == "Alan Turing. Computing machinery and intelligence. Mind, 1950a."
    assert all(r.title is None and r.first_author_surname is None for r in doc.references)


def test_citation(doc: GoldDoc) -> None:
    assert len(doc.citations) == 1
    c = doc.citations[0]
    assert c.ref_ids == ["bib.bib1", "bib.bib2"]
    assert c.context_before == "has a long history in information retrieval research"
    assert c.element_id == "S1.p1.1"


def test_urls_and_errors(doc: GoldDoc) -> None:
    assert doc.urls == ["https://github.com/example/goldparse"]
    assert doc.conversion_errors == 1


def test_json_round_trip(doc: GoldDoc) -> None:
    js = doc.model_dump_json(by_alias=True)
    assert '"in":"body"' in js.replace(" ", "")
    again = GoldDoc.model_validate_json(js)
    assert again == doc
    assert GoldDoc.model_validate(json.loads(js)) == doc


# ---------------------------------------------------------------- tolerance / CLI

def test_tolerant_on_garbage() -> None:
    html = ("<article class='ltx_document'><section class='ltx_section'>"
            "<p class='ltx_p'>Untitled section text with five words.</p></section>"
            "<li class='ltx_bibitem'><span class='ltx_bibblock'>No id here 2001.</span></li>"
            "<figure class='ltx_table'><table class='ltx_tabular'><tr class='ltx_tr'>"
            "<td class='ltx_td' colspan='x'>a</td></tr></table></figure></article>")
    doc, stats = parse_html_with_stats(html, paper_id="p", arxiv_id="a", source_url="u")
    assert stats.skipped >= 2  # untitled section + bibitem without id
    assert [e.text for e in doc.elements] == ["Untitled section text with five words."]
    assert doc.references == []
    assert doc.tables[0].cells[0].cs == 1 and doc.tables[0].label == ""
    parse_html("", paper_id="p", arxiv_id="a", source_url="u")
    parse_html("<html><body>not latexml</body></html>", paper_id="p", arxiv_id="a",
               source_url="u")


def test_side_by_side_tables_get_own_captions() -> None:
    html = ("<article class='ltx_document'><figure id='T5' class='ltx_table'>"
            "<figcaption class='ltx_caption'><span class='ltx_tag'>Table 4: </span>A.</figcaption>"
            "<table class='ltx_tabular'><tr class='ltx_tr'><td class='ltx_td'>1</td></tr></table>"
            "<figcaption class='ltx_caption'><span class='ltx_tag'>Table 5: </span>B.</figcaption>"
            "<table class='ltx_tabular'><tr class='ltx_tr'><td class='ltx_td'>2</td></tr></table>"
            "</figure><table class='ltx_tabular'><tr class='ltx_tr'><td class='ltx_td'>x</td>"
            "</tr></table></article>")
    doc = parse_html(html, paper_id="p", arxiv_id="a", source_url="u")
    assert [(t.id, t.label, t.caption) for t in doc.tables] == [
        ("T5a", "Table 4", "A."), ("T5b", "Table 5", "B.")]


def test_cli_build_one(tmp_path: Path) -> None:
    pdir = tmp_path / "papers" / "sample"
    (pdir / "html").mkdir(parents=True)
    (pdir / "html" / "index.html").write_text(FIXTURE.read_text(encoding="utf-8"),
                                               encoding="utf-8")
    (pdir / "meta.json").write_text(json.dumps({
        "paper_id": "sample", "arxiv_id": "0000.00000",
        "artifacts": {"html": {"status": "ok", "url": "https://arxiv.org/html/0000.00000v1"}},
    }), encoding="utf-8")
    line = build_one("sample", tmp_path / "papers", tmp_path / "gold")
    assert line.startswith("sample: elements=15 ")
    assert "conversion_errors=1 skipped=0" in line
    gold = GoldDoc.model_validate_json(
        (tmp_path / "gold" / "sample" / "gold.json").read_text(encoding="utf-8"))
    assert gold.arxiv_id == "0000.00000"
    assert gold.html_source_url == "https://arxiv.org/html/0000.00000v1"
    assert "not acquired" in build_one("missing", tmp_path / "papers", tmp_path / "gold")
    rc = main(["--paper", "sample", "--papers-root", str(tmp_path / "papers"),
               "--gold-root", str(tmp_path / "gold2")])
    assert rc == 0 and (tmp_path / "gold2" / "sample" / "gold.json").is_file()


# ---------------------------------------------------------------- real data

@pytest.fixture(scope="module")
def attention() -> GoldDoc:
    if not ATTENTION.is_file():
        pytest.skip("papers/vaswani2017-attention/html/index.html not acquired")
    return parse_html(ATTENTION.read_text(encoding="utf-8"), paper_id="vaswani2017-attention",
                      arxiv_id="1706.03762", source_url="https://arxiv.org/html/1706.03762v7")


def _lenient(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def test_real_attention_metadata(attention: GoldDoc) -> None:
    assert _lenient(attention.title) == _lenient("Attention Is All You Need")
    names = [a.name for a in attention.authors]
    assert len(names) == 8
    assert "Łukasz Kaiser" in names
    assert all(len(a.emails) == 1 for a in attention.authors)


def test_real_attention_structure(attention: GoldDoc) -> None:
    h1 = [e for e in attention.elements if e.kind == "heading" and e.level == 1]
    assert len(h1) >= 6
    assert "Model Architecture" in [e.text for e in h1]
    assert len(attention.tables) >= 4
    t2 = [t for t in attention.tables if t.label == "Table 2"]
    assert len(t2) == 1
    # The arXiv HTML grid of Table 2 is Model | BLEU(EN-DE, EN-FR) | spacer |
    # Training Cost(EN-DE, EN-FR) = 6 columns (the package guessed >= 7).
    assert t2[0].n_cols == 6
    assert len(attention.references) >= 30
    assert len(attention.citations) >= 40
    # The paper numbers only equations (1)-(3); MultiHead and the PE formulas are
    # unnumbered (the package guessed >= 5).
    numbered = [q for q in attention.equations if q.number]
    assert [q.number for q in numbered] == ["1", "2", "3"]
    assert len(attention.equations) >= 5


def test_real_attention_fragments_clean(attention: GoldDoc) -> None:
    n = 0
    for e in attention.elements:
        for f in e.fragments:
            n += 1
            assert len(f.split()) >= 5
            assert not any(m in f for m in MARKERS)
    assert n >= 100


# ---------------------------------------------------------------- PKG-15 regressions

def _doc(body: str) -> GoldDoc:
    return parse_html(f"<article class='ltx_document'>{body}</article>", paper_id="p",
                      arxiv_id="a", source_url="u")


def test_reference_year_ignores_arxiv_id_digits() -> None:
    doc = _doc("<section class='ltx_bibliography'><ul class='ltx_biblist'>"
               "<li class='ltx_bibitem' id='bib.bib1'><span class='ltx_bibblock'>S. Humeau. "
               "Poly-encoders. arXiv:1905.01969.</span></li>"
               "<li class='ltx_bibitem' id='bib.bib2'><span class='ltx_bibblock'>A. B. Title. "
               "arXiv:1905.01969, 2019b.</span></li></ul></section>")
    assert [r.year for r in doc.references] == [None, "2019b"]


def test_flex_figure_panels_become_figures() -> None:
    doc = _doc("<figure class='ltx_figure' id='F3'><div class='ltx_flex_figure'>"
               "<figure class='ltx_figure ltx_figure_panel' id='F3.fig1'><img/>"
               "<figcaption class='ltx_caption'><span class='ltx_tag'>Figure 2: </span>"
               "Left panel.</figcaption></figure>"
               "<figure class='ltx_figure ltx_figure_panel' id='F3.fig2'>"
               "<figcaption class='ltx_caption'><span class='ltx_tag'>Figure 3: </span>"
               "Right panel.</figcaption></figure></div></figure>"
               "<figure class='ltx_figure' id='F4'><figcaption class='ltx_caption'>"
               "<span class='ltx_tag'>Figure 4: </span>Outer.</figcaption>"
               "<figure class='ltx_figure ltx_figure_panel' id='F4.a'><figcaption "
               "class='ltx_caption'>(a) sub</figcaption></figure></figure>")
    assert [(f.id, f.label, f.caption) for f in doc.figures] == [
        ("F3.fig1", "Figure 2", "Left panel."), ("F3.fig2", "Figure 3", "Right panel."),
        ("F4", "Figure 4", "Outer.")]


def test_affiliation_lines_in_personname_are_not_authors() -> None:
    doc = _doc("<div class='ltx_authors'><span class='ltx_creator ltx_role_author'>"
               "<span class='ltx_personname'>Alexey Dosovitskiy, Lucas Beyer<sup>*</sup>"
               "<br class='ltx_break'/>Neil Houlsby<br class='ltx_break'/>"
               "<sup>*</sup>equal technical contribution<br class='ltx_break'/>"
               "Google Research, Brain Team</span></span></div>")
    assert [a.name for a in doc.authors] == ["Alexey Dosovitskiy", "Lucas Beyer", "Neil Houlsby"]


def _authors_html(names: list[str], note: str) -> str:
    creators = "".join(f"<span class='ltx_creator ltx_role_author'><span class='ltx_personname'>"
                       f"{n}</span></span>" for n in names[:-1])
    return (f"<div class='ltx_authors'>{creators}<span class='ltx_creator ltx_role_author'>"
            f"<span class='ltx_personname'>{names[-1]}</span>{note}</span></div>")


def test_emails_assigned_by_name_not_position() -> None:
    note = ("<span class='ltx_note ltx_role_thanks'><span class='ltx_note_content'>"
            "S. Ren: sqren@mail.ustc.edu.cn. K. He and J. Sun: {kahe,jiansun}@microsoft.com. "
            "R. Girshick: rbg@fb.com</span></span>")
    doc = _doc(_authors_html(["Shaoqing Ren", "Kaiming He", "Ross Girshick", "and Jian Sun"],
                             note))
    assert [(a.name, a.emails) for a in doc.authors] == [
        ("Shaoqing Ren", ["sqren@mail.ustc.edu.cn"]), ("Kaiming He", ["kahe@microsoft.com"]),
        ("Ross Girshick", ["rbg@fb.com"]), ("Jian Sun", ["jiansun@microsoft.com"])]


def test_brace_emails_with_contact_labels_and_ties_are_expanded() -> None:
    note = ("<span class='ltx_author_notes'><span class='ltx_contact ltx_role_affiliation'>"
            "<span class='ltx_contact_name'>Affiliation: </span>{edwardhu, yeshe,</span>"
            "<span class='ltx_contact ltx_role_affiliation'><span class='ltx_contact_name'>"
            "Affiliation: </span>phwallis}@microsoft.com</span>"
            "<span class='ltx_contact ltx_role_email'><span class='ltx_contact_name'>Email: "
            "</span>{kahe,˜v-xiangz}@example.com</span></span>")
    doc = _doc(_authors_html(["Edward Hu", "Yelong Shen", "Phillip Wallis", "Kaiming He",
                              "Xiangyu Zhang"], note))
    assert [a.emails for a in doc.authors] == [
        ["edwardhu@microsoft.com"], ["yeshe@microsoft.com"], ["phwallis@microsoft.com"],
        ["kahe@example.com"], ["v-xiangz@example.com"]]


# ---------------------------------------------------------------- PKG-20261116-39

def _tab(cells: str = "<td class='ltx_td'>1</td>") -> str:
    return f"<table class='ltx_tabular'><tr class='ltx_tr'>{cells}</tr></table>"


def test_split_table_ids_are_unique() -> None:
    # float T1 is split into T1a/T1b; a later float has the HTML id "T1a"
    html = ("<figure id='T1' class='ltx_table'>"
            "<figcaption class='ltx_caption'><span class='ltx_tag'>Table 1: </span>A."
            "</figcaption>" + _tab() + _tab() + "</figure>"
            "<figure id='T1a' class='ltx_table'>"
            "<figcaption class='ltx_caption'><span class='ltx_tag'>Table 2: </span>B."
            "</figcaption>" + _tab() + "</figure>")
    ids = [t.id for t in _doc(html).tables]
    assert len(ids) == 3 and len(set(ids)) == 3, ids
    assert ids[:2] == ["T1a", "T1b"]


def test_oversize_table_skipped_without_large_allocation() -> None:
    import tracemalloc

    big = "<td class='ltx_td' rowspan='1000' colspan='1000'>x</td>"
    html = ("<article class='ltx_document'><figure id='T9' class='ltx_table'>"
            "<figcaption class='ltx_caption'><span class='ltx_tag'>Table 9: </span>Big."
            "</figcaption>" + _tab(big * 3) + "</figure><figure id='T8' class='ltx_table'>"
            "<figcaption class='ltx_caption'><span class='ltx_tag'>Table 8: </span>Ok."
            "</figcaption>" + _tab() + "</figure></article>")
    tracemalloc.start()
    doc, stats = parse_html_with_stats(html, paper_id="p", arxiv_id="a", source_url="u")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert [t.id for t in doc.tables] == ["T8"]
    assert stats.tables_skipped_oversize == 1
    assert peak < 20_000_000  # a 3x10^6-position expansion would need far more


# ---------------------------------------------------------------- PKG-20261117-45 (H2)

_UNPARSED = ("<math class='ltx_math_unparsed' alttext='(3\\times)' display='inline'>"
             "<semantics><mrow><mn>3</mn><mo>×</mo></mrow>"
             "<annotation encoding='application/x-tex'>3\\times</annotation></semantics></math>")


def test_unparsed_math_in_table_cell_is_math() -> None:
    """LaTeXML's unparsed math (a <math> without the ltx_Math class) inside a table cell
    is the MATH placeholder, not "3×3\\times" (MathML text + TeX annotation)."""
    html = ("<figure id='T3' class='ltx_table'>"
            "<figcaption class='ltx_caption'><span class='ltx_tag'>Table 3: </span>Widgets."
            "</figcaption>" + _tab(f"<td class='ltx_td'>Gizmo {_UNPARSED}</td>"
                                   "<td class='ltx_td'>41.5</td>") + "</figure>")
    (t,) = _doc(html).tables
    cells = {(c.r, c.c): c for c in t.cells}
    assert cells[(0, 0)].has_math and cells[(0, 0)].text == f"Gizmo {MATH}"
    assert "\\" not in cells[(0, 0)].text
    assert not cells[(0, 1)].has_math and cells[(0, 1)].text == "41.5"


def test_unparsed_math_in_running_text_is_math() -> None:
    """PKG-85: in running text (paragraphs, list items, citation contexts) LaTeXML's
    unparsed math is the MATH placeholder, not its MathML text followed by the TeX
    source; parsed ltx_Math is unchanged."""
    doc = _doc("<section class='ltx_section'><h2 class='ltx_title ltx_title_section'>"
               "<span class='ltx_tag'>1 </span>Intro</h2><p class='ltx_p'>The widget is "
               f"scaled by {_UNPARSED} in every invented experiment here.</p>"
               "<p class='ltx_p'>The gadget is scaled by <math class='ltx_Math' "
               "alttext='x' display='inline'><mi>x</mi></math> in every invented run.</p>"
               "<ul class='ltx_itemize'><li class='ltx_item'><div class='ltx_para'>"
               f"<p class='ltx_p'>An item scaled by {_UNPARSED} in the invented list.</p>"
               "</div></li></ul></section>")
    p1, p2 = [e for e in doc.elements if e.kind == "paragraph"]
    assert p1.text == f"The widget is scaled by {MATH} in every invented experiment here."
    assert "\\" not in p1.text and "3×" not in p1.text
    assert p1.fragments == ["The widget is scaled by", "in every invented experiment here."]
    assert p2.text == f"The gadget is scaled by {MATH} in every invented run."
    (li,) = [e for e in doc.elements if e.kind == "list_item"]
    assert li.text == f"An item scaled by {MATH} in the invented list." and "\\" not in li.text


def test_unparsed_math_before_a_citation_cuts_the_context() -> None:
    doc = _doc("<section class='ltx_section'><h2 class='ltx_title'>Intro</h2>"
               f"<p class='ltx_p'>Results scaled by {_UNPARSED} as reported "
               "<cite class='ltx_cite'><a class='ltx_ref' href='#bib.bib1'>[1]</a></cite>."
               "</p></section><section class='ltx_bibliography'><ul class='ltx_biblist'>"
               "<li class='ltx_bibitem' id='bib.bib1'><span class='ltx_bibblock'>A. Author. "
               "Invented things. 2020.</span></li></ul></section>")
    (c,) = doc.citations
    assert c.context_before == "as reported"


def test_unparsed_math_outside_running_text_unchanged() -> None:
    """Scope pin: PKG-85 changes running text only; a caption keeps LaTeXML's text."""
    html = ("<figure id='F1' class='ltx_figure'><figcaption class='ltx_caption'>"
            f"<span class='ltx_tag'>Figure 1: </span>Gizmo {_UNPARSED} plot.</figcaption>"
            "</figure>")
    (f,) = _doc(html).figures
    assert MATH not in f.caption and "3\\times" in f.caption


def _bib(*items: str) -> str:
    return ("<section class='ltx_bibliography'><ul class='ltx_biblist'>" + "".join(items)
            + "</ul></section>")


def test_reference_title_from_ltx_bib_title() -> None:
    """PKG-85: an item LaTeXML formatted itself marks its title (ltx_bib_title); without a
    .bbl that is the reference title."""
    doc = _doc(_bib(
        "<li class='ltx_bibitem' id='bib.bib1'><span class='ltx_bibblock'>"
        "<span class='ltx_text ltx_bib_author'>A. Inventor and B. Maker</span> "
        "<span class='ltx_text ltx_bib_year'>(2021)</span></span>"
        "<span class='ltx_bibblock'><span class='ltx_text ltx_bib_title'>“Sprocket "
        "alignment for invented machines”</span>.</span>"
        "<span class='ltx_bibblock'>In Proc. Invented Conf.</span></li>",
        "<li class='ltx_bibitem' id='bib.bib2'><span class='ltx_bibblock'>C. Writer. "
        "Plain item without marked fields. 2019.</span></li>",
        "<li class='ltx_bibitem' id='bib.bib3'><span class='ltx_bibblock'>"
        "<span class='ltx_text ltx_bib_title'>Bounds for "
        "<math class='ltx_Math' alttext='n'><mi>n</mi></math> gears</span>, 2018."
        "</span></li>"))
    r1, r2, r3 = doc.references
    assert r1.title == "Sprocket alignment for invented machines"
    assert (r1.year, r1.first_author_surname, r1.fields_source) == ("2021", None, "html")
    assert r2.title is None and r2.fields_source == "html"  # as before
    assert r3.title is None  # math in the title: no printed string to search for


# ---------------------------------------------------------------- PKG-75 heading depth

def _sec(cls: str, sid: str, title: str, inner: str = "") -> str:
    return (f"<section class='{cls}' id='{sid}'><h2 class='ltx_title'>{title}</h2>"
            f"<div class='ltx_para'><p class='ltx_p'>Body text of {title}.</p></div>"
            f"{inner}</section>")


def test_heading_rank_and_nesting_depth() -> None:
    """`level` is the LaTeX rank; the nesting depth (PKG-75 `depth`) is the number of
    headings on the section path: \\paragraph under \\section = (4, 2), \\subsection =
    (2, 2), appendix = (1, 1), its subsection = (2, 2)."""
    doc = _doc(_sec("ltx_section", "S1", "Intro",
                    _sec("ltx_paragraph", "S1.SS0.SSS0.Px1", "Notes"))
               + _sec("ltx_section", "S2", "Method",
                      _sec("ltx_subsection", "S2.SS1", "Data"))
               + _sec("ltx_appendix", "A1", "Proofs",
                      _sec("ltx_subsection", "A1.SS1", "Lemma")))
    heads = [(e.text, e.level, len(e.section_path), e.in_appendix)
             for e in doc.elements if e.kind == "heading"]
    assert heads == [("Intro", 1, 1, False), ("Notes", 4, 2, False),
                     ("Method", 1, 1, False), ("Data", 2, 2, False),
                     ("Proofs", 1, 1, True), ("Lemma", 2, 2, True)]


# ---------------------------------------------------------------- PKG-103 class spans

def _span_table(rows: list[list[tuple[str, str]]], *, elem: str = "span",
                label: str = "Table 7") -> str:
    """A float with one tabular written as span elements (LaTeXML's form for some tables):
    each cell is (extra attributes / classes, text); the class string starts with
    ``ltx_td``."""
    tr = "tr" if elem == "table" else "span"
    td = "td" if elem == "table" else "span"
    body = "".join(
        f"<{tr} class='ltx_tr'>"
        + "".join(f"<{td} {attrs}>{text}</{td}>" for attrs, text in row)
        + f"</{tr}>" for row in rows)
    return (f"<figure id='T7' class='ltx_table'><figcaption class='ltx_caption'>"
            f"<span class='ltx_tag'>{label}: </span>Invented.</figcaption>"
            f"<{elem} class='ltx_tabular'>{body}</{elem}></figure>")


def _cells(t) -> dict[str, tuple[int, int, int, int]]:
    return {c.text: (c.r, c.c, c.rs, c.cs) for c in t.cells}


def _short_rows(t) -> list[int]:
    occ: dict[int, set[int]] = {r: set() for r in range(t.n_rows)}
    for c in t.cells:
        for dr in range(c.rs):
            for dc in range(c.cs):
                occ.setdefault(c.r + dr, set()).add(c.c + dc)
    return [r for r in range(t.n_rows) if len(occ[r]) < t.n_cols]


TD = "class='ltx_td'"


@pytest.mark.parametrize("elem", ["span", "table"])
def test_class_row_span_moves_the_rows_below(elem: str) -> None:
    rs3 = "class='ltx_td ltx_rowspan ltx_rowspan_3'"
    (t,) = _doc(_span_table([[(rs3, "Gizmo"), (TD, "a1"), (TD, "b1")],
                             [(TD, "a2"), (TD, "b2")],
                             [(TD, "a3"), (TD, "b3")],
                             [(TD, "Widget"), (TD, "a4"), (TD, "b4")]], elem=elem)).tables
    cells = _cells(t)
    assert cells["Gizmo"] == (0, 0, 3, 1)
    assert cells["a2"] == (1, 1, 1, 1) and cells["b2"] == (1, 2, 1, 1)
    assert cells["a3"] == (2, 1, 1, 1) and cells["b3"] == (2, 2, 1, 1)
    assert cells["Widget"] == (3, 0, 1, 1)
    assert (t.n_rows, t.n_cols) == (4, 3)
    assert _short_rows(t) == []


def test_class_column_span_moves_the_next_cell() -> None:
    cs2 = "class='ltx_td ltx_colspan ltx_colspan_2'"
    (t,) = _doc(_span_table([[(cs2, "Mass"), (TD, "Unit")],
                             [(TD, "x"), (TD, "y"), (TD, "z")]])).tables
    cells = _cells(t)
    assert cells["Mass"] == (0, 0, 1, 2) and cells["Unit"] == (0, 2, 1, 1)
    assert (t.n_rows, t.n_cols) == (2, 3)
    assert _short_rows(t) == []


def test_class_row_and_column_span_on_one_cell() -> None:
    both = "class='ltx_td ltx_rowspan ltx_rowspan_2 ltx_colspan ltx_colspan_2'"
    (t,) = _doc(_span_table([[(both, "Block"), (TD, "p")],
                             [(TD, "q")],
                             [(TD, "r"), (TD, "s"), (TD, "u")]])).tables
    cells = _cells(t)
    assert cells["Block"] == (0, 0, 2, 2)
    assert cells["p"] == (0, 2, 1, 1) and cells["q"] == (1, 2, 1, 1)
    assert cells["r"] == (2, 0, 1, 1) and cells["u"] == (2, 2, 1, 1)
    assert (t.n_rows, t.n_cols) == (3, 3)
    assert _short_rows(t) == []


def test_attribute_wins_over_class() -> None:
    a = "rowspan='2' class='ltx_td ltx_rowspan ltx_rowspan_3'"
    b = "colspan='1' class='ltx_td ltx_colspan ltx_colspan_2'"
    (t,) = _doc(_span_table([[(a, "Gizmo"), (b, "Mass"), (TD, "Unit")],
                             [(TD, "x"), (TD, "y")],
                             [(TD, "v"), (TD, "w"), (TD, "z")]])).tables
    cells = _cells(t)
    assert cells["Gizmo"] == (0, 0, 2, 1)
    assert cells["Mass"] == (0, 1, 1, 1) and cells["Unit"] == (0, 2, 1, 1)
    assert cells["x"] == (1, 1, 1, 1)
    assert cells["v"] == (2, 0, 1, 1)


@pytest.mark.parametrize("klass", ["ltx_rowspan", "ltx_rowspan ltx_rowspan_x",
                                   "ltx_rowspan ltx_rowspan_0", "ltx_rowspan_02x",
                                   "xltx_rowspan_3"])
def test_class_without_a_positive_number_is_one(klass: str) -> None:
    (t,) = _doc(_span_table([[(f"class='ltx_td {klass}'", "Gizmo"), (TD, "a1")],
                             [(TD, "Widget"), (TD, "a2")]])).tables
    cells = _cells(t)
    assert cells["Gizmo"] == (0, 0, 1, 1)
    assert cells["Widget"] == (1, 0, 1, 1)


def test_class_used_when_the_attribute_is_not_an_integer() -> None:
    bad = "rowspan='x' class='ltx_td ltx_rowspan ltx_rowspan_2'"
    (t,) = _doc(_span_table([[(bad, "Gizmo"), (TD, "a1")], [(TD, "a2")]])).tables
    assert _cells(t)["Gizmo"] == (0, 0, 2, 1) and _cells(t)["a2"] == (1, 1, 1, 1)


@pytest.mark.parametrize("big", [
    "class='ltx_td ltx_rowspan ltx_rowspan_200 ltx_colspan ltx_colspan_200'",
    "rowspan='200' colspan='200' class='ltx_td'"])
def test_budget_check_counts_class_spans(big: str) -> None:
    html = ("<article class='ltx_document'>"
            + _span_table([[(big, "x"), (TD, "y")]])
            + "<figure id='T8' class='ltx_table'><figcaption class='ltx_caption'>"
              "<span class='ltx_tag'>Table 8: </span>Ok.</figcaption>" + _tab() + "</figure>"
              "</article>")
    doc, stats = parse_html_with_stats(html, paper_id="p", arxiv_id="a", source_url="u")
    assert [t.id for t in doc.tables] == ["T8"]
    assert stats.tables_skipped_oversize == 1


def _pin(t) -> tuple:
    return ((t.n_rows, t.n_cols, t.header_rows, t.nested),
            [(c.r, c.c, c.rs, c.cs, c.text, c.is_header, c.has_math) for c in t.cells])


def test_attribute_span_table_unchanged(doc: GoldDoc) -> None:
    """The sample fixture (rowspan / colspan attributes) gives the pre-PKG-103 table."""
    assert _pin(doc.tables[0]) == ((4, 3, 2, False), [
        (0, 0, 2, 1, "Model", True, False), (0, 1, 1, 2, "Score", True, False),
        (1, 1, 1, 1, "Dev", True, False), (1, 2, 1, 1, "Test", True, False),
        (2, 0, 2, 1, "Ours", False, False), (2, 1, 1, 1, "91.2", False, False),
        (2, 2, 1, 1, MATH, False, True), (3, 1, 1, 1, "89.0", False, False),
        (3, 2, 1, 1, "88.5", False, False)])


def test_span_free_table_unchanged() -> None:
    th = "class='ltx_td ltx_th'"
    (t,) = _doc(_span_table([[(th, "Gadget"), (th, "Mass")],
                             [(TD, "Widget"), (TD, "4.2")],
                             [(TD, "Sprocket"), (TD, "7.9")]])).tables
    assert _pin(t) == ((3, 2, 1, False), [
        (0, 0, 1, 1, "Gadget", True, False), (0, 1, 1, 1, "Mass", True, False),
        (1, 0, 1, 1, "Widget", False, False), (1, 1, 1, 1, "4.2", False, False),
        (2, 0, 1, 1, "Sprocket", False, False), (2, 1, 1, 1, "7.9", False, False)])
