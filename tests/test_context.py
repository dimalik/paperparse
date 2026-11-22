"""ParseContext, make_block and the block offset helpers (package 07)."""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import (
    ParseContext,
    block_char_boxes,
    make_block,
    offsets_for_rect,
    span_runs,
)
from paperparse.model import Document, PipelineInfo, SourceInfo
from paperparse.pdf.atoms import Char, DocAtoms, Line, PageAtoms, Span, Word
from paperparse.pdf.extract import extract
from paperparse.pipeline import parse


# ---------------------------------------------------------------- helpers

def ctx_for(path: Path) -> tuple[Document, ParseContext]:
    """Parse without LLM, plus a context holding the atoms and lexicon for the helpers."""
    doc = parse(path, Config(use_llm=False))
    ctx = ParseContext(pdf_path=path, config=Config(use_llm=False), llm=None)
    ctx.atoms = extract(path)
    ctx.lexicon = textnorm.build_lexicon(ln.text for p in ctx.atoms.pages for ln in p.lines)
    ctx.doc = doc
    return doc, ctx


def mk_span(text: str, x0: float, y: float, *, size: float = 9.0, font: str = "Helv",
            bold: bool = False, superscript: bool = False, w: float = 5.0) -> Span:
    chars = [Char(c=c, bbox=(x0 + i * w, y, x0 + (i + 1) * w, y + size))
             for i, c in enumerate(text)]
    bbox = (x0, y, x0 + len(text) * w, y + size)
    return Span(text=text, bbox=bbox, font=font, size=size, flags=0, color=0,
                origin=(x0, y + size), bold=bold, superscript=superscript, chars=chars)


def mk_line(lid: str, spans: list[Span]) -> Line:
    x0 = min(s.bbox[0] for s in spans)
    x1 = max(s.bbox[2] for s in spans)
    y0 = min(s.bbox[1] for s in spans)
    y1 = max(s.bbox[3] for s in spans)
    return Line(id=lid, page=0, bbox=(x0, y0, x1, y1), spans=spans,
                text="".join(s.text for s in spans), dir=(1.0, 0.0), baseline_y=y1,
                src_block=0)


def manual_ctx(lines: list[Line], words: list[Word] | None = None) -> ParseContext:
    page = PageAtoms(index=0, width=600, height=800, rotation=0, text_layer="native",
                     lines=lines, words=words or [])
    ctx = ParseContext(pdf_path=Path("x.pdf"), config=Config(use_llm=False), llm=None)
    ctx.atoms = DocAtoms(path="x.pdf", sha256="0", pages=[page])
    ctx.lexicon = textnorm.build_lexicon(ln.text for ln in lines)
    return ctx


def empty_doc() -> Document:
    return Document.empty(
        SourceInfo(path="x.pdf", sha256="0", n_pages=0, pdf_metadata={}, has_text_layer=False),
        PipelineInfo(version="0", model_tag=None, config_hash="0", prompt_versions={},
                     stage_methods={}, llm_stats={}))


@pytest.fixture(scope="module")
def synth_ctx(synth_two_col):
    path, spec = synth_two_col
    doc, ctx = ctx_for(path)
    return doc, ctx, spec


# ---------------------------------------------------------------- diagnostics, accessors

def test_diag_buffered_until_doc_exists():
    ctx = ParseContext(pdf_path=Path("x.pdf"), config=Config(), llm=None)
    ctx.diag("warn", "early", "before doc", stage="pipeline")
    ctx.diag("info", "early2", "before doc", stage="extract", page=3)
    doc = empty_doc()
    ctx.doc = doc
    assert [d.code for d in doc.diagnostics] == ["early", "early2"]
    assert doc.diagnostics[1].page == 3 and doc.diagnostics[1].block_id is None
    ctx.diag("error", "late", "after doc", stage="flow", block_id="p000-b000")
    assert [d.code for d in doc.diagnostics] == ["early", "early2", "late"]
    assert doc.diagnostics[-1].severity == "error"
    assert doc.diagnostics[-1].stage == "flow"


def test_line_and_words_in():
    ln = mk_line("p0-l0", [mk_span("ab cd", 10, 10)])
    w1 = Word(id="w0", text="ab", bbox=(10, 10, 20, 19), line_id="p0-l0", char_start=0,
              char_end=2)
    w2 = Word(id="w1", text="cd", bbox=(25, 10, 35, 19), line_id="p0-l0", char_start=3,
              char_end=5)
    ctx = manual_ctx([ln], [w1, w2])
    assert ctx.line("p0-l0") is ln
    assert [w.id for w in ctx.words_in(0, (0, 0, 22, 30))] == ["w0"]
    with pytest.raises(KeyError):
        ctx.line("nope")


# ---------------------------------------------------------------- make_block

def test_make_block_fields():
    l0 = mk_line("p0-l0", [mk_span("Hello ", 10, 10), mk_span("World", 40, 10, bold=True,
                                                                  size=9.04)])
    l1 = mk_line("p0-l1", [mk_span("again", 10, 22)])
    ctx = manual_ctx([l0, l1])
    b = make_block(ctx, 3, 7, [l0, l1])
    assert b.id == "p003-b007" and b.page == 3
    assert b.raw_lines == ["Hello World", "again"]
    assert b.line_ids == ["p0-l0", "p0-l1"]
    assert b.text == "Hello World again"
    assert b.line_starts == [0, 12]
    assert b.bbox == (10, 10, 65, 31)
    assert b.role == "unknown" and b.order is None
    assert b.provenance.source == "text_layer"
    # regular: "Hello"+"again" = 10 non-space chars beats bold "World" = 5
    assert (b.font.name, b.font.size, b.font.bold, b.font.italic) == ("Helv", 9.0, False, False)


def test_make_block_font_size_rounded():
    ln = mk_line("p0-l0", [mk_span("ab", 0, 0), mk_span("cdefg", 20, 0, size=10.04,
                                                          bold=True)])
    b = make_block(manual_ctx([ln]), 0, 0, [ln])
    assert b.font.size == 10.0 and b.font.bold


def test_make_block_dehyphenates_and_records():
    l0 = mk_line("p0-l0", [mk_span("a trans-", 0, 0)])
    l1 = mk_line("p0-l1", [mk_span("former b", 0, 12)])
    ctx = manual_ctx([l0, l1])
    b = make_block(ctx, 0, 0, [l0, l1])
    assert b.text == "a transformer b"
    assert b.dehyph == [7]


# ---------------------------------------------------------------- block_char_boxes

def test_char_boxes_ligature_hyphen_and_join_space():
    lig = mk_span("ﬁne trans-", 0, 0)  # "ﬁne trans-": ﬁ is one source char
    l0 = mk_line("p0-l0", [lig])
    l1 = mk_line("p0-l1", [mk_span("former", 0, 12)])
    l2 = mk_line("p0-l2", [mk_span("end", 0, 24)])
    ctx = manual_ctx([l0, l1, l2])
    b = make_block(ctx, 0, 0, [l0, l1, l2])
    assert b.text == "fine transformer end"
    boxes = block_char_boxes(ctx, b)
    assert len(boxes) == len(b.text)
    lig_box = lig.chars[0].bbox
    assert boxes[0] == lig_box and boxes[1] == lig_box  # "f","i" share the ligature box
    assert boxes[2] == lig.chars[1].bbox  # "n"
    # "trans" then "former": the dropped hyphen does not shift later boxes
    i_f = b.text.index("former")
    assert boxes[i_f] == l1.spans[0].chars[0].bbox
    assert boxes[i_f - 1] == lig.chars[-2].bbox  # "s" before the removed hyphen
    i_sp = b.text.index(" end")
    assert boxes[i_sp] is None  # inserted joining space
    assert boxes[i_sp + 1] == l2.spans[0].chars[0].bbox


def test_char_boxes_rejects_stale_text():
    ln = mk_line("p0-l0", [mk_span("abc", 0, 0)])
    ctx = manual_ctx([ln])
    b = make_block(ctx, 0, 0, [ln]).model_copy(update={"text": "xyz"})
    with pytest.raises(ValueError):
        block_char_boxes(ctx, b)


# ---------------------------------------------------------------- offsets_for_rect

def test_offsets_for_rect_manual():
    ln = mk_line("p0-l0", [mk_span("abcdef", 0, 0, w=10)])
    ctx = manual_ctx([ln])
    b = make_block(ctx, 0, 0, [ln])
    assert offsets_for_rect(ctx, b, (19, -1, 41, 10)) == (2, 4)  # c, d fully inside
    assert offsets_for_rect(ctx, b, (16, -1, 41, 10)) == (2, 4)  # b only 40 % covered
    assert offsets_for_rect(ctx, b, (14, -1, 41, 10)) == (1, 4)  # b 60 % covered
    assert offsets_for_rect(ctx, b, (200, 200, 300, 300)) is None


def test_offsets_for_rect_goto_link(synth_ctx):
    doc, ctx, _ = synth_ctx
    links = [lk for lk in ctx.atoms.pages[0].links if lk.kind == "goto"]
    assert len(links) == 2
    rect = links[0].bbox
    hits = []
    for b in doc.blocks:
        if b.page != 0:
            continue
        r = offsets_for_rect(ctx, b, rect)
        if r is not None:
            hits.append(b.text[r[0]:r[1]])
    assert hits == ["[1]"]


# ---------------------------------------------------------------- span_runs

def test_span_runs_superscript_footnote_marker(synth_ctx):
    doc, ctx, _ = synth_ctx
    blocks = [b for b in doc.blocks if "baseline1" in b.text]
    assert len(blocks) == 1
    b = blocks[0]
    runs = span_runs(ctx, b, lambda s: s.superscript)
    assert len(runs) == 1
    s, e = runs[0]
    assert b.text[s:e] == "1"
    assert b.text[s - len("baseline"):s] == "baseline"


def test_span_runs_line_boundary_and_trim():
    l0 = mk_line("p0-l0", [mk_span("x ", 0, 0), mk_span("bold ", 20, 0, bold=True),
                           mk_span("end ", 50, 0, bold=True)])
    l1 = mk_line("p0-l1", [mk_span("more", 0, 12, bold=True), mk_span(" tail", 30, 12)])
    l2 = mk_line("p0-l2", [mk_span("   ", 0, 24, bold=True), mk_span("z", 30, 24)])
    ctx = manual_ctx([l0, l1, l2])
    b = make_block(ctx, 0, 0, [l0, l1, l2])
    assert b.text == "x bold end more tail z"
    runs = span_runs(ctx, b, lambda s: s.bold)
    # two consecutive bold spans merge; the line break splits; whitespace-only run dropped
    assert [b.text[s:e] for s, e in runs] == ["bold end", "more"]
    assert span_runs(ctx, b, lambda s: False) == []


def test_span_runs_split_by_non_matching_span():
    ln = mk_line("p0-l0", [mk_span("aa", 0, 0, bold=True), mk_span("bb", 20, 0),
                           mk_span("cc", 40, 0, bold=True)])
    ctx = manual_ctx([ln])
    b = make_block(ctx, 0, 0, [ln])
    assert span_runs(ctx, b, lambda s: s.bold) == [(0, 2), (4, 6)]


# ---------------------------------------------------------------- invariants on real output

def _check_block_invariants(doc: Document, ctx: ParseContext) -> None:
    for b in doc.blocks:
        assert textnorm.join_lines(b.raw_lines, ctx.lexicon).text == b.text, b.id
        assert len(block_char_boxes(ctx, b)) == len(b.text), b.id


def test_block_invariants_synth(synth_ctx):
    doc, ctx, _ = synth_ctx
    assert doc.blocks
    _check_block_invariants(doc, ctx)


@pytest.mark.needs_paper
def test_block_invariants_attention(attention_pdf):
    doc, ctx = ctx_for(attention_pdf)
    assert len(doc.blocks) > 100
    _check_block_invariants(doc, ctx)
