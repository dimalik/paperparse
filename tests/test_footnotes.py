"""Tests for stage `footnotes` (PKG-22, DESIGN §8.4 / §20 / §21) — no LLM, no network."""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext, make_block
from paperparse.model import Block, Table
from paperparse.pdf.atoms import Char, DocAtoms, Line, PageAtoms, Span
from paperparse.pipeline import _new_document
from paperparse.stages import footnotes as fs
from paperparse.stages import page_layout as pl
from paperparse.verify import verify
from test_layout_regions import run_roles

PAGE_W, PAGE_H = 612.0, 792.0
CHAR_W = 5.0


# ---------------------------------------------------------------- hand-built documents

def S(text: str, *, sup: bool = False, math: bool = False) -> dict:
    return {"text": text, "sup": sup, "math": math}


class Builder:
    """Hand-built atoms + blocks: each block is one line made of styled spans."""

    def __init__(self, n_pages: int) -> None:
        self.pages = [PageAtoms(index=i, width=PAGE_W, height=PAGE_H, rotation=0,
                                text_layer="native") for i in range(n_pages)]
        self.specs: list[tuple[int, str, int | None, float, float, list[dict]]] = []

    def add(self, page: int, role: str, spans: list[dict], *, y: float,
            column: int | None = 0, x: float | None = None) -> int:
        x0 = x if x is not None else (60.0 if column in (0, None) else 320.0)
        self.specs.append((page, role, column, x0, y, spans))
        return len(self.specs) - 1

    def build(self, cont: set[int] = frozenset(),
              flow_order: dict[int, list[int]] | None = None) -> tuple[ParseContext, list[Block]]:
        line_objs: list[Line] = []
        for k, (page, _role, _col, x0, y, spans) in enumerate(self.specs):
            x = x0
            sps: list[Span] = []
            for sd in spans:
                size = 6.0 if sd["sup"] else 10.0
                top = y - 3.0 if sd["sup"] else y
                chars = []
                for c in sd["text"]:
                    chars.append(Char(c=c, bbox=(x, top, x + CHAR_W, top + size)))
                    x += CHAR_W
                bbox = (chars[0].bbox[0], top, chars[-1].bbox[2], top + size)
                sps.append(Span(text=sd["text"], bbox=bbox,
                                font="CMMI10" if sd["math"] else "Times-Roman",
                                size=size, flags=1 if sd["sup"] else 0, color=0,
                                origin=(bbox[0], top + size), superscript=sd["sup"],
                                math_font=sd["math"], chars=chars))
            text = "".join(sp.text for sp in sps)
            bb = (x0, y - 3.0, x, y + 10.0)
            ln = Line(id=f"p{page:03d}-l{k:04d}", page=page, bbox=bb, spans=sps, text=text,
                      dir=(1.0, 0.0), baseline_y=y + 10.0, src_block=k)
            self.pages[page].lines.append(ln)
            line_objs.append(ln)
        atoms = DocAtoms(path="hand.pdf", sha256="0" * 64, pages=self.pages)
        ctx = ParseContext(pdf_path=Path("hand.pdf"), config=Config(use_llm=False), llm=None,
                           atoms=atoms)
        ctx.lexicon = textnorm.build_lexicon(ln.text for p in atoms.pages for ln in p.lines)
        ctx.doc = _new_document(ctx)
        blocks: list[Block] = []
        idx: dict[int, int] = {}
        for k, (page, role, col, _x, _y, _s) in enumerate(self.specs):
            i = idx.get(page, 0)
            idx[page] = i + 1
            b = make_block(ctx, page, i, [line_objs[k]])
            b.role = role  # type: ignore[assignment]
            b.column = col
            blocks.append(b)
        ctx.doc.blocks = sorted(blocks, key=lambda b: b.id)
        for page in range(len(self.pages)):
            on_page = [b for b in blocks if b.page == page]
            ctx.rule_order[page] = [b.id for b in on_page]
            if flow_order and page in flow_order:
                ctx.page_order[page] = [blocks[k].id for k in flow_order[page]]
            else:
                ctx.page_order[page] = [b.id for b in on_page if b.role not in
                                        ("footnote", "figure_caption", "table_caption",
                                         "table_body", "figure_text", "page_number")]
        for k in cont:
            ctx.cont[blocks[k].id] = True
        return ctx, blocks


def sites_text(ctx: ParseContext, fn) -> list[tuple[str, str]]:
    return [(s.block_id, ctx.doc.block(s.block_id).text[s.start:s.end]) for s in fn.ref_sites]


def codes(ctx: ParseContext, code: str) -> list:
    return [d for d in ctx.doc.diagnostics if d.code == code]


def no_link_errors(ctx: ParseContext) -> None:
    errs = [d for d in verify(ctx.doc, ctx.atoms, ctx.lexicon)
            if d.severity == "error" and d.code in ("dangling_id", "span_mismatch",
                                                     "derived_text_mismatch",
                                                     "wrong_target_type")]
    assert errs == []


# ---------------------------------------------------------------- parse_marker

def test_parse_marker_superscript_run():
    bd = Builder(1)
    bd.add(0, "footnote", [S("7", sup=True), S("Code is available online.")], y=700)
    bd.add(0, "footnote", [S("ab", sup=True), S(" Table note.")], y=720)
    ctx, bl = bd.build()
    assert fs.parse_marker(bl[0], ctx) == ("7", 1)
    assert bl[0].text[1:] == "Code is available online."
    assert fs.parse_marker(bl[1], ctx) == ("ab", 3)


@pytest.mark.parametrize("text,expect", [
    ("12 See the appendix.", ("12", 3)),
    ("†Work done elsewhere.", ("†", 1)),
    ("∗∗ Second note.", ("∗∗", 3)),
    ("* Plain asterisk.", ("*", 2)),
    ("3Directly attached.", ("3", 1)),
    ("2017 was a year.", (None, 0)),
    ("3.5 percent of runs.", (None, 0)),
    ("1234 too long", (None, 0)),
    ("Plain text without marker.", (None, 0)),
])
def test_parse_marker_regex(text, expect):
    bd = Builder(1)
    bd.add(0, "footnote", [S(text)], y=700)
    ctx, bl = bd.build()
    assert fs.parse_marker(bl[0], ctx) == expect


# ---------------------------------------------------------------- synth_two_col

@pytest.fixture(scope="module")
def synth(synth_two_col):
    pdf, spec = synth_two_col
    ctx = run_roles(pdf)
    pl.run(ctx)  # no LLM: stage-4 fallback roles
    for fn in spec.footnotes:
        full = f"{fn['marker']} {fn['text']}"
        for b in ctx.doc.blocks:
            if b.page == fn["page"] and textnorm.squash(b.text) == textnorm.squash(full):
                if b.role != "footnote":
                    b.role = "footnote"
                    if b.id in ctx.page_order.get(b.page, []):
                        ctx.page_order[b.page].remove(b.id)
    fs.run(ctx)
    return ctx, spec


def test_synth_numbered_footnote(synth):
    ctx, spec = synth
    want = spec.footnotes[0]
    fns = [f for f in ctx.doc.footnotes if f.marker == "1"]
    assert len(fns) == 1
    fn = fns[0]
    assert fn.text == want["text"]
    assert fn.kind == "body"
    assert fn.page == want["page"]
    assert len(fn.ref_sites) == 1
    site = fn.ref_sites[0]
    blk = ctx.doc.block(site.block_id)
    assert want["ref_context"] in blk.text
    assert blk.text[site.start:site.end] == "1"


def test_synth_author_note(synth):
    ctx, spec = synth
    want = spec.footnotes[1]
    fns = [f for f in ctx.doc.footnotes if f.marker == want["marker"]]
    assert len(fns) == 1
    assert fns[0].kind == "author"
    assert fns[0].text == want["text"]


def test_synth_ann_order_and_verify(synth):
    ctx, _ = synth
    fn = next(f for f in ctx.doc.footnotes if f.marker == "1")
    site = fn.ref_sites[0]
    anns = [a for a in ctx.doc.block(site.block_id).anns if a.kind == "footnote_ref"]
    assert [(a.start, a.end, a.target) for a in anns] == [(site.start, site.end, fn.id)]
    fn_blocks = {i for f in ctx.doc.footnotes for i in f.block_ids}
    assert fn_blocks
    assert all(i not in ids for ids in ctx.page_order.values() for i in fn_blocks)
    assert ctx.stage_methods["footnotes"] == "rules"
    assert [f.id for f in ctx.doc.footnotes] == [f"fn-{k:02d}" for k in
                                                 range(1, len(ctx.doc.footnotes) + 1)]
    no_link_errors(ctx)


# ---------------------------------------------------------------- hand-built cases

def test_continued_on_next_page_via_cont():
    bd = Builder(2)
    bd.add(0, "paragraph", [S("A claim"), S("1", sup=True), S(" in the body.")], y=100)
    a = bd.add(0, "footnote", [S("1 The first part of a long note that")], y=700)
    b = bd.add(1, "footnote", [S("carries on over the page.")], y=700)
    bd.add(1, "paragraph", [S("Other text.")], y=100)
    ctx, bl = bd.build(cont={b})
    fs.run(ctx)
    assert len(ctx.doc.footnotes) == 1
    fn = ctx.doc.footnotes[0]
    assert fn.block_ids == [bl[a].id, bl[b].id]
    assert fn.text == "The first part of a long note that carries on over the page."
    assert fn.page == 0 and fn.marker == "1"
    assert sites_text(ctx, fn) == [(bl[0].id, "1")]
    assert not codes(ctx, "footnote_no_marker")
    no_link_errors(ctx)


def test_next_page_without_cont_is_new_unmarked_footnote():
    bd = Builder(2)
    bd.add(0, "footnote", [S("1 A complete note.")], y=700)
    bd.add(1, "footnote", [S("an orphan line")], y=700)
    ctx, bl = bd.build()
    fs.run(ctx)
    assert [f.marker for f in ctx.doc.footnotes] == ["1", ""]
    assert ctx.doc.footnotes[1].text == "an orphan line"
    d = codes(ctx, "footnote_no_marker")
    assert len(d) == 1 and d[0].severity == "info" and d[0].block_id == bl[1].id
    no_link_errors(ctx)


def test_two_markers_in_one_column_and_unmarked_continuation():
    bd = Builder(1)
    p = bd.add(0, "paragraph", [S("First"), S("1", sup=True), S(" and second"),
                                S("2", sup=True), S(" claims.")], y=100)
    f1 = bd.add(0, "footnote", [S("1 Note one.")], y=680)
    f2 = bd.add(0, "footnote", [S("2 Note two starts")], y=692)
    f3 = bd.add(0, "footnote", [S("and ends here.")], y=704)
    ctx, bl = bd.build()
    fs.run(ctx)
    fns = ctx.doc.footnotes
    assert [(f.id, f.marker) for f in fns] == [("fn-01", "1"), ("fn-02", "2")]
    assert fns[0].block_ids == [bl[f1].id]
    assert fns[1].block_ids == [bl[f2].id, bl[f3].id]
    assert fns[1].text == "Note two starts and ends here."
    assert [a.target for a in bl[p].anns if a.kind == "footnote_ref"] == ["fn-01", "fn-02"]
    assert sites_text(ctx, fns[0]) == [(bl[p].id, "1")]
    assert sites_text(ctx, fns[1]) == [(bl[p].id, "2")]
    no_link_errors(ctx)


def test_math_exponent_and_equation_block_are_not_sites():
    bd = Builder(1)
    bd.add(0, "heading", [S("1 Introduction")], y=60)
    m = bd.add(0, "paragraph", [S("The cost is "), S("n", math=True), S("2", sup=True),
                                S(" per step.")], y=100)
    e = bd.add(0, "equation", [S("x", math=True), S(" = y"), S("2", sup=True)], y=130)
    r = bd.add(0, "paragraph", [S("A remark"), S("2", sup=True), S(" here.")], y=160)
    bd.add(0, "footnote", [S("2 The real note.")], y=700)
    ctx, bl = bd.build()
    fs.run(ctx)
    fn = ctx.doc.footnotes[0]
    assert sites_text(ctx, fn) == [(bl[r].id, "2")]
    assert not [a for a in bl[m].anns if a.kind == "footnote_ref"]
    assert not [a for a in bl[e].anns if a.kind == "footnote_ref"]
    no_link_errors(ctx)


def test_digit_marker_links_to_previous_page():
    bd = Builder(3)
    s = bd.add(0, "paragraph", [S("Cited here"), S("3", sup=True), S(" first.")], y=100)
    bd.add(1, "paragraph", [S("Nothing on this page.")], y=100)
    bd.add(2, "paragraph", [S("Nor here.")], y=100)
    bd.add(2, "footnote", [S("3 A note set two pages later.")], y=700)
    ctx, bl = bd.build()
    fs.run(ctx)
    fn = ctx.doc.footnotes[0]
    assert fn.page == 2
    assert sites_text(ctx, fn) == [(bl[s].id, "3")]
    assert not codes(ctx, "footnote_unlinked")
    no_link_errors(ctx)


def test_digit_marker_window_and_same_page_preference():
    bd = Builder(4)
    bd.add(0, "paragraph", [S("Too far"), S("4", sup=True), S(" back.")], y=100)
    bd.add(3, "footnote", [S("4 Out of the window.")], y=700)
    ctx, _ = bd.build()
    fs.run(ctx)
    assert ctx.doc.footnotes[0].ref_sites == []
    d = codes(ctx, "footnote_unlinked")
    assert len(d) == 1 and d[0].severity == "info"

    bd = Builder(2)
    bd.add(0, "paragraph", [S("Earlier"), S("1", sup=True), S(" use.")], y=100)
    same = bd.add(1, "paragraph", [S("Local"), S("1", sup=True), S(" use.")], y=100)
    bd.add(1, "footnote", [S("1 Local note.")], y=700)
    ctx, bl = bd.build()
    fs.run(ctx)
    assert sites_text(ctx, ctx.doc.footnotes[0]) == [(bl[same].id, "1")]


def test_symbol_marker_same_page_only():
    bd = Builder(2)
    bd.add(0, "paragraph", [S("A name"), S("†", sup=True), S(" here.")], y=100)
    bd.add(1, "footnote", [S("†Symbol note on the next page.")], y=700)
    ctx, _ = bd.build()
    fs.run(ctx)
    assert ctx.doc.footnotes[0].ref_sites == []
    assert len(codes(ctx, "footnote_unlinked")) == 1


def test_shared_marker_on_a_page_takes_sites_in_reading_order():
    bd = Builder(1)
    left = bd.add(0, "paragraph", [S("Left"), S("a", sup=True), S(" text.")], y=100,
                  column=0)
    right = bd.add(0, "paragraph", [S("Right"), S("a", sup=True), S(" text.")], y=90,
                   column=1)
    bd.add(0, "footnote", [S("a", sup=True), S("Left note.")], y=700, column=0)
    bd.add(0, "footnote", [S("a", sup=True), S("Right note.")], y=700, column=1)
    ctx, bl = bd.build(flow_order={0: [left, right]})
    fs.run(ctx)
    f1, f2 = ctx.doc.footnotes
    assert (f1.text, f2.text) == ("Left note.", "Right note.")
    assert sites_text(ctx, f1) == [(bl[left].id, "a")]
    assert sites_text(ctx, f2) == [(bl[right].id, "a")]
    no_link_errors(ctx)


@pytest.mark.parametrize("run,markers,expect", [
    ("∗†", ["∗", "†"], [("∗", "∗"), ("†", "†")]),
    ("∗∗", ["∗∗"], [("∗∗", "∗∗")]),
    ("∗∗", ["∗"], [("∗", "∗"), ("∗", "∗")]),
    ("∗x", ["∗"], []),
])
def test_combined_superscript_markers(run, markers, expect):
    bd = Builder(1)
    p = bd.add(0, "paragraph", [S("Ann Author"), S(run, sup=True), S(" and more.")], y=100)
    for k, m in enumerate(markers):
        bd.add(0, "footnote", [S(f"{m}Note {k}.")], y=700 + 12 * k)
    ctx, bl = bd.build()
    fs.run(ctx)
    got = sorted((f.marker, t) for f in ctx.doc.footnotes for _, t in sites_text(ctx, f))
    assert got == sorted(expect)
    base = len("Ann Author")
    spans = sorted((s.start, s.end) for f in ctx.doc.footnotes for s in f.ref_sites)
    if expect:
        assert spans[0][0] == base and spans[-1][1] == base + len(run)
        assert all(ctx.doc.block(s.block_id).id == bl[p].id
                   for f in ctx.doc.footnotes for s in f.ref_sites)
    no_link_errors(ctx)


def test_kind_table_after_table_body_or_listed():
    bd = Builder(1)
    bd.add(0, "heading", [S("1 Introduction")], y=60)
    tb = bd.add(0, "table_body", [S("A 1.0 B 2.0")], y=300, column=1)
    n1 = bd.add(0, "footnote", [S("a", sup=True), S("Measured once.")], y=320, column=1)
    n2 = bd.add(0, "footnote", [S("b", sup=True), S("Measured twice.")], y=332, column=1)
    lst = bd.add(0, "footnote", [S("c", sup=True), S("Listed in the table.")], y=400,
                 column=0)
    bd.add(0, "paragraph", [S("Body above the note.")], y=380, column=0)
    ctx, bl = bd.build()
    ctx.doc.tables = [Table(id="tbl-01", label=None, number=None, page=0,
                            bbox=(300, 290, 560, 345), caption_block_ids=[],
                            caption_text="", body_block_ids=[bl[tb].id, bl[lst].id],
                            n_rows=0, n_cols=0, header_rows=0, cells=[],
                            structure_source="vlm")]
    fs.run(ctx)
    kinds = {f.block_ids[0]: f.kind for f in ctx.doc.footnotes}
    assert kinds[bl[n1].id] == "table"
    assert kinds[bl[n2].id] == "table"
    assert kinds[bl[lst].id] == "table"


def test_kind_author_above_first_body_heading():
    bd = Builder(2)
    bd.add(0, "title", [S("A Title")], y=40, column=None)
    a = bd.add(0, "footnote", [S("1 University of Somewhere.")], y=80, column=None)
    bd.add(0, "heading", [S("Abstract")], y=110)
    bd.add(0, "abstract", [S("We do things.")], y=130)
    bd.add(0, "heading", [S("1 Introduction")], y=200)
    b = bd.add(0, "footnote", [S("2 A body note.")], y=700)
    c = bd.add(1, "footnote", [S("†A later symbol note.")], y=700)
    ctx, bl = bd.build()
    fs.run(ctx)
    kinds = {f.block_ids[0]: f.kind for f in ctx.doc.footnotes}
    assert kinds == {bl[a].id: "author", bl[b].id: "body", bl[c].id: "body"}


def test_rerun_adds_no_duplicate_anns():
    bd = Builder(1)
    p = bd.add(0, "paragraph", [S("Claim"), S("1", sup=True), S(" here.")], y=100)
    bd.add(0, "footnote", [S("1 Note.")], y=700)
    ctx, bl = bd.build()
    fs.run(ctx)
    fs.run(ctx)
    assert len([a for a in bl[p].anns if a.kind == "footnote_ref"]) == 1
    assert len(ctx.doc.footnotes) == 1 and len(ctx.doc.footnotes[0].ref_sites) == 1


def test_cont_without_anchor_starts_new_footnote():
    bd = Builder(3)
    bd.add(0, "footnote", [S("1 A note on page one.")], y=700)
    b = bd.add(2, "footnote", [S("2 Claims to continue across two pages.")], y=700)
    ctx, bl = bd.build(cont={b})
    fs.run(ctx)
    assert [f.marker for f in ctx.doc.footnotes] == ["1", "2"]
    assert ctx.doc.footnotes[1].block_ids == [bl[b].id]


def test_no_footnotes():
    bd = Builder(1)
    bd.add(0, "paragraph", [S("Just text"), S("1", sup=True)], y=100)
    ctx, bl = bd.build()
    fs.run(ctx)
    assert ctx.doc.footnotes == []
    assert bl[0].anns == []
    assert ctx.stage_methods["footnotes"] == "rules"


def test_site_window_constant():
    assert fs.FOOTNOTE_SITE_WINDOW == 2
    assert not hasattr(Config().layout, "footnote_site_window")


# ---------------------------------------------------------------- attention.pdf

@pytest.mark.needs_paper
def test_attention_author_notes(attention_pdf):
    ctx = run_roles(attention_pdf)
    pl.run(ctx)
    starts = {"∗Equal contribution": "∗", "†Work performed": "†", "‡Work performed": "‡"}
    found = []
    for b in ctx.doc.blocks:
        if b.page == 0 and any(b.text.startswith(s) for s in starts):
            b.role = "footnote"
            if b.id in ctx.page_order.get(0, []):
                ctx.page_order[0].remove(b.id)
            found.append(b.id)
    assert len(found) == 3
    fs.run(ctx)
    p0 = [f for f in ctx.doc.footnotes if f.page == 0]
    by_marker = {f.marker: f for f in p0}
    assert {"∗", "†", "‡"} <= set(by_marker)
    for m in ("∗", "†", "‡"):
        assert by_marker[m].kind == "author"
    assert by_marker["∗"].text.startswith("Equal contribution")
    assert by_marker["∗"].ref_sites  # superscript ∗ after author names
    assert by_marker["†"].ref_sites  # from combined runs such as "∗†"
    assert by_marker["‡"].ref_sites
    for f in ctx.doc.footnotes:
        for s in f.ref_sites:
            assert ctx.doc.block(s.block_id).text[s.start:s.end] == f.marker
    no_link_errors(ctx)
