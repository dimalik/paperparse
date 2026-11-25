"""Chandra pipeline assembly: headings, re-join, furniture, footnotes, references, sub-figures;
plus recorded Chandra transcripts (raw/chandra-2, fold A/B and bench only)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from chandra_helpers import BENCH_PDFS, FOLD_PDFS, RAW, div, make_pdf, page

from paperparse_ext.chandra.assemble import (assemble, classify_heading, is_runin_label,
                                             needs_escalation, split_references)
from paperparse_ext.chandra.ocr import RawDirSource
from paperparse_ext.chandra.output import to_markdown
from paperparse_ext.chandra.pipeline import parse_pdf, text_layers
from paperparse_ext.chandra.textcheck import TextLayer

LONG = "This paragraph is long enough to be considered a real paragraph and it continues on"


# ---------------------------------------------------------------- headings
@pytest.mark.parametrize("text,expected", [
    ("Course Attributes:", True), ("Key results at a glance.", True), ("Contributions.", True),
    ("3.1 Training.", False), ("Introduction", False), ("Experiments with et al.", False)])
def test_runin_label_policy(text, expected):
    assert is_runin_label(text) is expected


def test_heading_levels_from_numbering():
    assert classify_heading("3 Method", 2, False) == (2, "3")
    assert classify_heading("3.2.1 Details", 2, False) == (4, "3.2.1")
    assert classify_heading("IV. EXPERIMENTS", 1, True) == (2, "IV")
    assert classify_heading("A. Datasets", 2, True) == (3, "A")
    assert classify_heading("Related Work", 3, False) == (2, None)
    assert classify_heading("Some unnumbered topic", 3, False) == (3, None)


def test_inline_label_heading_becomes_bold_paragraph():
    native = (div("Section-Header", (50, 50, 400, 60), "<h2>1 Introduction</h2>")
              + div("Section-Header", (50, 70, 400, 80), "<h3>Key results at a glance.</h3>")
              + div("Text", (50, 90, 400, 200), "<p>Results follow.</p>"))
    asm = assemble([page(native)])
    roles = [(b.role, b.md) for b in asm.flow]
    assert roles[0] == ("heading", "1 Introduction") and asm.flow[0].level == 2
    assert roles[1] == ("paragraph", "**Key results at a glance.**")
    assert asm.demoted[0]["how"] == "label_punctuation"


# ---------------------------------------------------------------- re-join + floats
def test_default_keeps_float_in_place_and_paragraph_split():
    asm = assemble([page(FLOAT_SPLIT)])
    assert [b.role for b in asm.flow] == ["paragraph", "figure", "figure_caption", "paragraph"]


def test_paragraph_rejoined_across_column_with_float_moved_after():
    asm = assemble([page(FLOAT_SPLIT)], floats="after")
    assert [b.role for b in asm.flow] == ["paragraph", "figure", "figure_caption"]
    p = asm.flow[0]
    assert p.text.endswith("continues on the second column where it ends.")
    assert [s["block"] for s in p.spans] == ["p000-b000", "p000-b003"]
    assert asm.joins[0]["moved_floats"] == ["p000-b001", "p000-b002"]
    assert asm.flow[1].caption_id == "p000-b002"


LAST_WORDS = LONG
FLOAT_SPLIT = (div("Text", (50, 700, 480, 950), f"<p>{LAST_WORDS}</p>")
               + div("Figure", (520, 50, 950, 300), '<img alt="plot"/>')
               + div("Caption", (520, 310, 950, 340), "<p>Figure 1: A plot.</p>")
               + div("Text", (520, 360, 950, 600), "<p>the second column where it ends.</p>"))


def test_no_join_after_sentence_end_or_without_break():
    closed = (div("Text", (50, 700, 480, 950), f"<p>{LONG} here.</p>")
              + div("Text", (520, 50, 950, 300), "<p>the next one.</p>"))
    assert len(assemble([page(closed)]).flow) == 2
    same_col = (div("Text", (50, 100, 480, 200), f"<p>{LONG}</p>")
                + div("Text", (50, 210, 480, 300), "<p>the next one.</p>"))
    assert len(assemble([page(same_col)]).flow) == 2


def test_join_across_page_break_dehyphenates():
    p0 = page(div("Text", (50, 800, 480, 950), f"<p>{LONG} the recog-</p>"), page=0)
    p1 = page(div("Text", (50, 50, 480, 300), "<p>nition step.</p>"), page=1)
    asm = assemble([p0, p1])
    assert len(asm.flow) == 1 and asm.flow[0].text.endswith("the recognition step.")
    assert asm.joins[0]["page_break"] is True


# ---------------------------------------------------------------- furniture, footnotes, references
def test_furniture_and_footnotes_leave_the_body():
    native = (div("Page-Header", (50, 10, 900, 30), "<p>Running Title</p>")
              + div("Text", (50, 100, 900, 200), "<p>Body text.</p>")
              + div("Footnote", (50, 850, 900, 880), "<p><sup>1</sup>A note.</p>")
              + div("Text", (480, 960, 520, 975), "<p>7</p>"))
    asm = assemble([page(native)])
    assert [b.text for b in asm.flow] == ["Body text."]
    assert {b.role for b in asm.furniture} == {"page_header", "page_number"}
    md = to_markdown(asm)
    assert "Running Title" not in md and md.rstrip().endswith("- <sup>1</sup> A note.")


def test_references_numbered_continuation_joined():
    items = ["[1] A. Author. Title one. In", "Proc. of X, 2019.", "[2] B. Author. Title two."]
    assert split_references(items) == ["[1] A. Author. Title one. In Proc. of X, 2019.",
                                       "[2] B. Author. Title two."]


def test_references_section_becomes_entries():
    native = (div("Section-Header", (50, 50, 400, 60), "<h2>References</h2>")
              + div("List-Group", (50, 70, 480, 900), "<ul><li>[1] A. One. T1.</li><li>[2] B. Two. T2</li></ul>")
              + div("Text", (520, 70, 950, 100), "<p>continued title, 2020.</p>"))
    asm = assemble([page(native)])
    assert [r["text"] for r in asm.references] == ["[1] A. One. T1.", "[2] B. Two. T2 continued title, 2020."]
    assert "- [2] B. Two. T2 continued title, 2020." in to_markdown(asm)


def test_subfigure_labels_from_textlayer(tmp_path):
    lines = [(100, 280, "(a) Training loss"), (500, 280, "(b) Test accuracy")]
    lines += [(100, 400 + 12 * i, "filler body text line to make the text layer usable") for i in range(3)]
    pdf = make_pdf(tmp_path / "f.pdf", [lines])
    native = (div("Figure", (50, 50, 950, 300), '<img alt="two plots"/>')
              + div("Caption", (50, 310, 950, 330), "<p>Figure 2: Curves.</p>"))
    with pymupdf.open(pdf) as d:
        tl = TextLayer.from_page(d[0])
    asm = assemble([page(native)], [tl])
    fig = asm.flow[0]
    assert fig.subcaptions == ["(a) Training loss", "(b) Test accuracy"]
    assert "(a) Training loss" in to_markdown(asm)


# ---------------------------------------------------------------- recorded transcripts
def _recorded(doc: str, pdf: Path):
    raw = RAW / doc
    if not raw.exists() or not pdf.exists():
        pytest.skip("recorded Chandra transcripts not available")
    src = RawDirSource(raw)
    n = len(list(raw.glob("p*.json")))
    pages = [src.page(pdf, "x", i) for i in range(n)]
    return assemble(pages, text_layers(pdf, list(range(n))))


def test_recorded_xgboost_structure():
    asm = _recorded("folds/chen2016-xgboost/arxiv", FOLD_PDFS / "chen2016-xgboost/arxiv.pdf")
    md = to_markdown(asm)
    assert md.startswith("# XGBoost: A Scalable Tree Boosting System")
    assert "## 8. REFERENCES" in md and len(asm.references) == 25   # [1]..[25]
    assert "arXiv:1603.02754v3" not in md          # margin stamp kept out of the body
    assert any(f.role == "page_header" and "arXiv" in f.text for f in asm.furniture)
    assert asm.joins and all(b.role != "footnote" for b in asm.flow)


def test_recorded_maltese_page_repaired():
    name = "multi_column/031262e6346a8b7db19239800839b132c1ce_page_8_pg1"
    asm = _recorded(f"bench/{name}", BENCH_PDFS / f"{name}.pdf")
    reps = {(r["from"], r["to"]) for r in asm.repairs}
    assert ("izzewwigha", "iżżewwiġha") in reps and ("hajja", "ħajja") in reps
    assert "iżżewwiġha" in to_markdown(asm)


def test_recorded_inline_labels_demoted():
    asm = _recorded("folds/tian2026-gpu-nvmeof/arxiv", FOLD_PDFS / "tian2026-gpu-nvmeof/arxiv.pdf")
    texts = {d["text"] for d in asm.demoted}
    assert "Key results at a glance." in texts
    assert not any(b.role == "heading" and b.text == "Key results at a glance." for b in asm.flow)
    name = "multi_column/04e85af12e0a127ebe1a8875250b0f3ab052_page_2_pg1"
    asm2 = _recorded(f"bench/{name}", BENCH_PDFS / f"{name}.pdf")
    assert not any(b.role == "heading" and b.text.startswith("Course Attributes") for b in asm2.flow)


def test_recorded_numbered_headings_kept():
    asm = _recorded("folds/ioffe2015-batchnorm/arxiv", FOLD_PDFS / "ioffe2015-batchnorm/arxiv.pdf")
    heads = [b.text for b in asm.flow if b.role == "heading"]
    assert "3.1 Training and Inference with Batch-Normalized Networks" in heads


def test_cli_parse_from_raw_writes_outputs(tmp_path):
    raw = RAW / "folds/khan2026-isac-privacy/arxiv"
    pdf = FOLD_PDFS / "khan2026-isac-privacy/arxiv.pdf"
    if not raw.exists():
        pytest.skip("recorded Chandra transcripts not available")
    s = parse_pdf(pdf, tmp_path, source=RawDirSource(raw), images=True, log=lambda *a: None)
    import json
    d = json.loads(Path(s["json"]).read_text())
    assert d["schema"] == "paperparse-chandra/1" and d["source"]["page_count"] == 6
    assert Path(s["md"]).read_text().startswith("# ")
    assert all(f["image"] and (tmp_path / f["image"]).exists() for f in d["figures"])
    assert {b["role"] for b in d["blocks"]} >= {"heading", "paragraph", "page_header"} or d["furniture"]


@pytest.mark.parametrize("lead", ["**Abstract**—", "Abstract—", "**Abstract.** ", "Abstract: "])
def test_runin_abstract_paragraph_gets_abstract_role(lead):
    native = (div("Title", (50, 50, 950, 100), "<h1>A Paper Title</h1>")
              + div("Text", (50, 200, 950, 400), f"<p>{lead}We study things in depth and report results.</p>")
              + div("Text", (50, 450, 950, 600), "<p>Abstractions are a different matter entirely here.</p>"))
    roles = [b.role for b in assemble([page(native)]).flow]
    assert roles[1] == "abstract" and roles[2] != "abstract"


# ---------------------------------------------------------------- title / abstract fallbacks
def test_recorded_vaswani_h2_title_promoted():
    asm = _recorded("folds/vaswani2017-attention/arxiv", FOLD_PDFS / "vaswani2017-attention/arxiv.pdf")
    titles = [b for b in asm.flow if b.role == "title"]
    assert [b.text for b in titles] == ["Attention Is All You Need"] and titles[0].level == 1
    assert sum(b.role == "author_info" for b in asm.flow) >= 8
    j = next(j for j, b in enumerate(asm.flow) if b.role == "heading" and b.text == "Abstract")
    assert asm.flow[j + 1].role == "abstract"


@pytest.mark.parametrize("doc,start", [
    ("belov2026-trion-spectrum", "Energy levels of trions"),
    ("chou2026-double-dots", "We study single-electron scattering"),
    ("viqueira2026-quantum-rnn", "Quantum machine learning has emerged"),
    # the package expected "Family members provide much", but that paragraph follows the
    # "1 Introduction" heading; the printed ACM abstract (before CCS Concepts) is this one
    ("garg2026-ai-caregivers", "Young adult caregivers (YACs)")])
def test_recorded_unlabelled_abstract(doc, start):
    asm = _recorded(f"folds/{doc}/arxiv", FOLD_PDFS / f"{doc}/arxiv.pdf")
    abstracts = [b for b in asm.flow if b.role == "abstract"]
    assert len(abstracts) == 1 and abstracts[0].text.startswith(start)


ABSTRACT_TEXT = "We study a problem in considerable depth and report the results here. " * 8   # > 500 chars


def test_h2_title_after_leading_paragraph_promoted():
    native = (div("Text", (50, 30, 950, 60), "<p>Permission to reproduce this work is granted.</p>")
              + div("Section-Header", (50, 80, 950, 120), "<h2>Sparse Models of Everything</h2>")
              + div("Text", (50, 130, 950, 150), "<p>A. Author, Some University</p>")
              + div("Section-Header", (50, 400, 950, 420), "<h2>1 Introduction</h2>"))
    flow = assemble([page(native)]).flow
    assert [(b.role, b.text) for b in flow if b.role == "title"] == [("title", "Sparse Models of Everything")]
    assert flow[2].role == "author_info" and flow[3].role == "heading"


def test_numbered_first_heading_not_promoted_to_title():
    native = (div("Text", (50, 30, 950, 60), "<p>Some leading paragraph.</p>")
              + div("Section-Header", (50, 80, 950, 120), "<h2>1 Introduction</h2>")
              + div("Text", (50, 130, 950, 300), "<p>Body text.</p>"))
    assert not any(b.role == "title" for b in assemble([page(native)]).flow)


@pytest.mark.parametrize("lead,expected", [("", "abstract"), ("Keywords: ", "paragraph")])
def test_unlabelled_long_paragraph_after_title_is_abstract(lead, expected):
    native = (div("Title", (50, 50, 950, 100), "<h1>A Paper Title</h1>")
              + div("Text", (50, 110, 950, 130), "<p>A. Author</p>")
              + div("Text", (50, 200, 950, 400), f"<p>{lead}{ABSTRACT_TEXT}</p>")
              + div("Section-Header", (50, 450, 950, 470), "<h2>1 Introduction</h2>")
              + div("Text", (50, 480, 950, 700), f"<p>{ABSTRACT_TEXT}</p>"))
    flow = assemble([page(native)]).flow
    assert flow[2].role == expected and flow[4].role == "paragraph"
    assert sum(b.role == "abstract" for b in flow) == (expected == "abstract")


def test_recorded_maltese_short_word_repaired():
    name = "multi_column/031262e6346a8b7db19239800839b132c1ce_page_8_pg1"
    asm = _recorded(f"bench/{name}", BENCH_PDFS / f"{name}.pdf")
    b = next(b for b in asm.flow if "a nibda" in b.text)
    md = to_markdown(asm)
    if "Ħa nibda" in b.check.textlayer:      # the branch that holds on this page
        assert "Ħa nibda" in md and "Ha nibda" not in md
        assert ("Ha", "Ħa") in {(r["from"], r["to"]) for r in asm.repairs}
    else:
        assert needs_escalation(b)
