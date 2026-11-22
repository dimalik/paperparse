"""Column check (PKG-87, DESIGN §6.1): a size-agnostic gutter search proposes regions in
single-column pieces; the model answers `columns` or `across` per region from the page image.

Invented fixtures only (no benchmark content); FakeLLM / stub server, no real model.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config, LayoutConfig
from paperparse.context import ParseContext
from paperparse.layout import columns as col
from paperparse.layout.columns import (
    ColumnCandidate,
    classify_lines,
    column_candidates,
    detect_zones,
    find_gutters,
    is_voter,
)
from paperparse.llm import FakeLLM, LLMBadOutput, LLMTruncated, LLMUnavailable
from paperparse.llm.client import LLMResult
from paperparse.llm.prompts import column_check as prompt
from paperparse.llm.schema_check import validate
from paperparse.pdf.atoms import Char, DocAtoms, Line, PageAtoms, Span
from paperparse.pdf.extract import extract
from paperparse.pipeline import _new_document
from paperparse.stages import segment as sg

REPO = Path(__file__).resolve().parents[1]
ATTENTION = REPO / "papers" / "attention.pdf"
FILLER = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor"
TXT = FILLER[:44]
WIDE = FILLER + " sed"


# ---------------------------------------------------------------- builders

class PB:
    """Page builder: lines with a given left/right x, baseline and font size."""

    def __init__(self, index: int = 0, w: float = 612.0, h: float = 792.0) -> None:
        self.index, self.w, self.h = index, w, h
        self.lines: list[Line] = []

    def add(self, x0: float, base: float, text: str, x1: float, size: float = 10.0) -> Line:
        step = (x1 - x0) / max(1, len(text))
        chars = [Char(c, (x0 + i * step, base - 0.75 * size, x0 + (i + 1) * step,
                          base + 0.21 * size)) for i, c in enumerate(text)]
        bbox = (x0, base - 0.75 * size, x1, base + 0.21 * size)
        sp = Span(text=text, bbox=bbox, font="Times-Roman", size=size, flags=0, color=0,
                  origin=(x0, base), chars=chars)
        ln = Line(id=f"p{self.index:03d}-l{len(self.lines):04d}", page=self.index, bbox=bbox,
                  spans=[sp], text=text, dir=(1.0, 0.0), baseline_y=base, src_block=0)
        self.lines.append(ln)
        return ln

    def cols(self, y0: float, n: int, lead: float, size: float, sizes=None,
             right: bool = True, left: bool = True) -> None:
        sl, sr = sizes or (size, size)
        for i in range(n):
            if left:
                self.add(60, y0 + i * lead, f"{TXT} {i:02d}", 290, sl)
            if right:
                self.add(320, y0 + i * lead, f"{TXT} {i:02d}", 550, sr)

    def page(self) -> PageAtoms:
        return PageAtoms(index=self.index, width=self.w, height=self.h, rotation=0,
                         text_layer="native", lines=list(self.lines))


def right_smaller() -> PageAtoms:
    """Two columns; the right one set in a smaller size than the body (no voter)."""
    pb = PB()
    for i in range(30):
        pb.add(60, 100 + i * 12, f"{TXT} {i:02d}", 290, 10.0)
    for i in range(30):
        pb.add(320, 100 + i * 10, f"{TXT} {i:02d}", 550, 8.0)
    return pb.page()


def both_smaller() -> PageAtoms:
    pb = PB()
    pb.cols(100, 30, 10, 8.0)
    return pb.page()


def heading_above() -> PageAtoms:
    """A full-width heading above a two-column region in a small size."""
    pb = PB()
    pb.add(60, 80, "A full width heading line that spans the page gutter", 550, 12.0)
    pb.cols(110, 30, 10, 8.0)
    return pb.page()


def wide_table() -> PageAtoms:
    """A single-column paragraph above a table whose cells leave an empty strip."""
    pb = PB()
    for i in range(10):
        pb.add(60, 100 + i * 12, WIDE, 550, 10.0)
    for i in range(12):
        pb.add(60, 240 + i * 11, f"Configuration of model {i:02d}", 240, 8.0)
        pb.add(380, 240 + i * 11, f"accuracy on the validation set {i:02d}", 550, 8.0)
    return pb.page()


def two_regions() -> PageAtoms:
    """Two small-size two-column regions separated by a full-width paragraph."""
    pb = PB()
    pb.cols(100, 12, 10, 8.0)
    for i in range(8):
        pb.add(60, 240 + i * 12, WIDE, 550, 10.0)
    pb.cols(360, 12, 10, 8.0)
    return pb.page()


def two_columns_today() -> PageAtoms:
    pb = PB()
    pb.cols(100, 30, 12, 10.0)
    return pb.page()


def body_page(index: int) -> PageAtoms:
    """A two-column body-size page (multi-column today, no candidate) that fixes the
    document's body size at 10 pt."""
    pb = PB(index)
    pb.cols(100, 45, 12, 10.0)
    return pb.page()


FIXTURES = {"right_smaller": right_smaller, "both_smaller": both_smaller,
            "heading_above": heading_above, "wide_table": wide_table,
            "two_regions": two_regions, "two_columns_today": two_columns_today}


def zkey(zones) -> list:
    return [(z.bbox, list(z.columns)) for z in zones]


def core(page: PageAtoms) -> list[Line]:
    return classify_lines(page, 10.0).core


# ---------------------------------------------------------------- geometry (step 0)

def test_size_test_off_keeps_the_char_test_only():
    pb = PB()
    small = pb.add(60, 100, TXT, 290, 6.0)
    short = pb.add(60, 120, "short", 290, 10.0)
    body = pb.add(60, 140, TXT, 290, 10.0)
    assert not is_voter(small, 10.0) and is_voter(small, 10.0, size_test=False)
    assert not is_voter(short, 10.0, size_test=False)
    assert is_voter(body, 10.0) and is_voter(body, 10.0, size_test=False)
    cfg = LayoutConfig()
    assert cfg.model_dump() == LayoutConfig().model_dump()  # nothing mutated


@pytest.mark.parametrize("make", [right_smaller, both_smaller])
def test_small_column_is_one_zone_today_and_one_candidate(make):
    pg = make()
    today = detect_zones(pg, 10.0)
    assert [len(z.columns) for z in today] == [1]
    assert find_gutters(pg.lines, 10.0) == []  # today: voters on one side at most
    cands = column_candidates(pg, 10.0)
    assert len(cands) == 1
    c = cands[0]
    assert (c.piece, c.index) == (0, 0) and len(c.gutters) == 1
    assert c.gutters[0][0] >= 290 - 1e-6 and c.gutters[0][1] <= 320 + 1e-6
    assert set(c.line_ids) == {ln.id for ln in core(pg)}
    # accepted: one two-column zone, every core line in exactly one column
    z = detect_zones(pg, 10.0, accepted=cands)
    assert [len(x.columns) for x in z] == [2]
    for ln in core(pg):
        xc = (ln.bbox[0] + ln.bbox[2]) / 2
        hits = [k for k, cb in enumerate(z[0].columns) if cb[0] <= xc <= cb[2]]
        assert hits == [0 if xc < 305 else 1]
    # not accepted: today's zones, exactly
    assert zkey(detect_zones(pg, 10.0, accepted=())) == zkey(today)
    assert zkey(detect_zones(pg, 10.0)) == zkey(today)


def test_full_width_heading_stays_a_full_width_zone():
    pg = heading_above()
    assert [len(z.columns) for z in detect_zones(pg, 10.0)] == [1]
    cands = column_candidates(pg, 10.0)
    assert len(cands) == 1 and pg.lines[0].id not in cands[0].line_ids
    z = detect_zones(pg, 10.0, accepted=cands)
    assert [len(x.columns) for x in z] == [1, 2]
    assert z[0].bbox[1] < z[1].bbox[1]
    head = pg.lines[0].bbox
    assert z[0].bbox[0] <= head[0] and z[0].bbox[2] >= head[2]


def test_wide_table_gives_a_candidate_and_across_changes_nothing():
    pg = wide_table()
    today = detect_zones(pg, 10.0)
    assert [len(z.columns) for z in today] == [1]
    cands = column_candidates(pg, 10.0)
    assert len(cands) == 1
    assert len(cands[0].line_ids) == 24  # the table rows only, not the paragraph
    assert zkey(detect_zones(pg, 10.0, accepted=[])) == zkey(today)


def test_multi_column_today_has_no_candidate():
    pg = two_columns_today()
    assert [len(z.columns) for z in detect_zones(pg, 10.0)] == [2]
    assert column_candidates(pg, 10.0) == []
    # a stale candidate naming a multi-column piece is ignored
    fake = ColumnCandidate(piece=0, index=0, bbox=(0, 0, 1, 1), gutters=((290.0, 320.0),),
                           line_ids=tuple(ln.id for ln in pg.lines))
    assert zkey(detect_zones(pg, 10.0, accepted=[fake])) == zkey(detect_zones(pg, 10.0))


def test_two_candidates_one_accepted_changes_only_that_region():
    pg = two_regions()
    assert [len(z.columns) for z in detect_zones(pg, 10.0)] == [1]
    c1, c2 = column_candidates(pg, 10.0)
    assert (c1.piece, c2.piece) == (0, 0) and c1.index < c2.index
    assert c1.bbox[3] < c2.bbox[1]
    assert [len(z.columns) for z in detect_zones(pg, 10.0, accepted=[c1])] == [2, 1]
    assert [len(z.columns) for z in detect_zones(pg, 10.0, accepted=[c2])] == [1, 2]
    assert [len(z.columns) for z in detect_zones(pg, 10.0, accepted=[c1, c2])] == [2, 1, 2]


def test_candidate_with_other_lines_is_not_applied():
    pg = right_smaller()
    (c,) = column_candidates(pg, 10.0)
    other = ColumnCandidate(c.piece, c.index, c.bbox, c.gutters, c.line_ids[:-1])
    assert zkey(detect_zones(pg, 10.0, accepted=[other])) == zkey(detect_zones(pg, 10.0))


def _covers_once(page: PageAtoms, zones, body: float) -> bool:
    for ln in classify_lines(page, body).core:
        x, y = (ln.bbox[0] + ln.bbox[2]) / 2, (ln.bbox[1] + ln.bbox[3]) / 2
        n = sum(1 for z in zones if z.bbox[0] - 0.01 <= x <= z.bbox[2] + 0.01
                and z.bbox[1] - 0.01 <= y <= z.bbox[3] + 0.01)
        if n != 1:
            return False
    return True


def _top_to_bottom(zones) -> bool:
    return all(a.bbox[1] <= b.bbox[1] for a, b in zip(zones, zones[1:]))


def _property_pages(synth_two_col, synth_single) -> list[tuple[PageAtoms, float]]:
    from paperparse.layout.columns import body_font_size
    out = [(f(), 10.0) for f in FIXTURES.values()]
    for path in (synth_two_col[0], synth_single[0]):
        atoms = extract(path)
        body = body_font_size(atoms)
        out += [(p, body) for p in atoms.pages]
    return out


def test_zones_stay_a_top_to_bottom_cover_with_every_candidate_accepted(synth_two_col,
                                                                        synth_single):
    n_cand = 0
    for page, body in _property_pages(synth_two_col, synth_single):
        hints = sg.spanning_hints(page, body)
        today = detect_zones(page, body, hints)
        cands = column_candidates(page, body, hints)
        n_cand += len(cands)
        allz = detect_zones(page, body, hints, accepted=cands)
        assert _top_to_bottom(allz)
        if _covers_once(page, today, body):
            assert _covers_once(page, allz, body)
    assert n_cand >= 6


# ---------------------------------------------------------------- prompt

def test_prompt_row_schema_and_budget():
    row = prompt.format_row("R1", (98, 120, 899, 520), [500], ["a" * 60, "right head"])
    assert row == ("R1 | 98 120 899 520 | split x 500 | left: " + "a" * 40
                   + " | right: right head")
    row3 = prompt.format_row("R2", (0, 0, 1000, 1000), [333, 666], ["x", "y", "z"])
    assert row3 == "R2 | 0 0 1000 1000 | split x 333 666 | left: x | middle: y | right: z"
    s = prompt.schema(["R1", "R2"])
    assert validate({"regions": [{"id": "R1", "layout": "columns"},
                                 {"id": "R2", "layout": "across"}]}, s) == []
    assert validate({"regions": [{"id": "R3", "layout": "columns"}]}, s) != []
    assert validate({"regions": [{"id": "R1", "layout": "rows"}]}, s) != []
    assert prompt.max_tokens(1) == 130 and prompt.max_tokens(3) == 190
    assert prompt.VERSION == "column_check/v1"
    for word in ("columns", "across", "table", "equation", "affiliations", "image"):
        assert word in prompt.SYSTEM


def test_parse_answer_needs_every_id_exactly_once():
    ids = ["R1", "R2"]
    ok = {"regions": [{"id": "R2", "layout": "across"}, {"id": "R1", "layout": "columns"}]}
    assert sg.parse_answer(ok, ids) == {"R1": "columns", "R2": "across"}
    assert sg.parse_answer({"regions": [{"id": "R1", "layout": "columns"}]}, ids) is None
    assert sg.parse_answer({"regions": [{"id": "R1", "layout": "columns"},
                                        {"id": "R1", "layout": "across"},
                                        {"id": "R2", "layout": "across"}]}, ids) is None
    assert sg.parse_answer({"regions": [{"id": "R1", "layout": "columns"},
                                        {"id": "R2", "layout": "maybe"}]}, ids) is None
    assert sg.parse_answer([], ids) is None
    assert sg.parse_answer({"regions": "R1"}, ids) is None


# ---------------------------------------------------------------- stage

def rows_of(messages) -> tuple[int, list[str]]:
    text = messages[1]["content"][1]["text"]
    page = int(re.match(r"Page (\d+) of", text).group(1)) - 1
    return page, [r for r in text.split("\n") if re.match(r"R\d+ \|", r)]


def answering(layouts: dict[tuple[int, str], str] | str, record: list | None = None):
    """Responder: {(page, region id): layout}, or one layout for every region."""
    def respond(messages, **kw):
        assert kw["stage"] == "column_check"
        page, rows = rows_of(messages)
        if record is not None:
            record.append((page, rows))
        ids = [r.split(" | ", 1)[0] for r in rows]
        lay = (lambda i: layouts) if isinstance(layouts, str) else (
            lambda i: layouts.get((page, i), "across"))
        return {"regions": [{"id": i, "layout": lay(i)} for i in ids]}
    return respond


@pytest.fixture(autouse=True)
def no_render(monkeypatch):
    """No PDF behind the fixtures: record the dpi of every page image instead."""
    seen: list[tuple[int, int]] = []

    def png(ctx, page, dpi):
        seen.append((page, dpi))
        return f"PNG{page}@{dpi}".encode()
    monkeypatch.setattr(sg, "_page_png", png)
    return seen


def build(pages: list[PageAtoms], llm=None, key: str = "vlm") -> ParseContext:
    pages = [PageAtoms(index=i, width=p.width, height=p.height, rotation=0,
                       text_layer="native",
                       lines=[Line(id=f"p{i:03d}-l{k:04d}", page=i, bbox=ln.bbox,
                                   spans=ln.spans, text=ln.text, dir=ln.dir,
                                   baseline_y=ln.baseline_y, src_block=0)
                              for k, ln in enumerate(p.lines)])
             for i, p in enumerate(pages)]
    atoms = DocAtoms(path="x.pdf", sha256="0" * 64, pages=pages)
    cfg = Config(use_llm=llm is not None, layout={"column_check": key})
    ctx = ParseContext(pdf_path=Path("x.pdf"), config=cfg, llm=llm, atoms=atoms)
    ctx.lexicon = textnorm.build_lexicon(ln.text for pa in pages for ln in pa.lines)
    ctx.doc = _new_document(ctx)
    return ctx


def run(pages, llm=None, key="vlm") -> ParseContext:
    ctx = build(pages, llm, key)
    sg.run(ctx)
    return ctx


def snapshot(ctx: ParseContext) -> tuple:
    return ([p.model_dump() for p in ctx.doc.pages], [b.model_dump() for b in ctx.doc.blocks],
            dict(ctx.rule_order))


def diags(ctx, code):
    return [d for d in ctx.doc.diagnostics if d.code == code]


DOC = [right_smaller, wide_table, two_columns_today]  # page 3 = body page


def doc_pages():
    return [f() for f in DOC] + [body_page(3)]


def test_key_off_and_no_llm_issue_nothing_and_change_nothing():
    base = run(doc_pages(), None, key="off")
    llm = FakeLLM(answering("columns"))
    off = run(doc_pages(), llm, key="off")
    assert llm.calls == [] and snapshot(off) == snapshot(base)
    on_no_llm = run(doc_pages(), None, key="vlm")
    assert snapshot(on_no_llm) == snapshot(base)
    for ctx in (off, on_no_llm):
        assert "column_check" not in ctx.prompt_versions
        assert not diags(ctx, "column_check") and not diags(ctx, "column_check_failed")
        assert ctx.stage_methods["segment"] == "rules"


def test_columns_answer_rezones_only_that_page(no_render):
    base = run(doc_pages(), None, key="off")
    rec: list = []
    llm = FakeLLM(answering({(0, "R1"): "columns"}, rec))
    ctx = run(doc_pages(), llm)
    assert [p for p, _ in rec] == [0, 1]           # pages with candidates, in order
    assert no_render == [(0, 144), (1, 144)]       # the page image at layout_dpi
    assert ctx.prompt_versions["column_check"] == "column_check/v1"
    assert ctx.stage_methods["segment"] == "rules"
    p0, p1 = ctx.doc.pages[0], ctx.doc.pages[1]
    assert [len(z.columns) for z in p0.zones] == [2]
    # page 0: no block holds lines of both sides
    for b in (b for b in ctx.doc.blocks if b.page == 0):
        xs = {ctx.line(i).bbox[0] < 305 for i in b.line_ids}
        assert len(xs) == 1
    assert sorted(i for b in ctx.doc.blocks if b.page == 0 for i in b.line_ids) == \
        sorted(ln.id for ln in ctx.atoms.pages[0].lines)
    # page 1 (answered across) and the other pages: as without the check
    bp, bb, bo = snapshot(base)
    np_, nb, no = snapshot(ctx)
    assert np_[1:] == bp[1:]
    assert [b for b in nb if b["page"] != 0] == [b for b in bb if b["page"] != 0]
    assert {k: v for k, v in no.items() if k != 0} == {k: v for k, v in bo.items() if k != 0}
    (d0, d1) = diags(ctx, "column_check")
    assert d0.severity == "info" and d0.page == 0 and d0.message.endswith("R1 columns")
    assert d1.page == 1 and d1.message.endswith("R1 across")


def test_across_everywhere_gives_todays_zones_and_blocks():
    base = run(doc_pages(), None, key="off")
    llm = FakeLLM(answering("across"))
    ctx = run(doc_pages(), llm)
    assert len(llm.calls) == 2
    assert snapshot(ctx) == snapshot(base)


def test_two_candidates_one_accepted_in_the_stage():
    llm = FakeLLM(answering({(0, "R2"): "columns"}))
    ctx = run([two_regions(), body_page(1)], llm)
    assert [len(z.columns) for z in ctx.doc.pages[0].zones] == [1, 2]


def test_request_shape(no_render):
    pages = [two_regions(), heading_above(), body_page(2), body_page(3)]  # body size 10
    llm = FakeLLM(answering("across"))
    ctx = run(pages, llm)
    calls = llm.calls
    assert len(calls) == 2
    for c, page in zip(calls, (0, 1)):
        pa = ctx.atoms.pages[page]
        cands = column_candidates(pa, 10.0, sg.spanning_hints(pa, 10.0))
        assert c["stage"] == "column_check" and c["prompt_version"] == "column_check/v1"
        assert c["think"] is False and c["temperature"] == 0.0 and c["attempt"] == 0
        assert c["max_tokens"] == 100 + 30 * len(cands)
        ids = [f"R{k + 1}" for k in range(len(cands))]
        enum = c["json_schema"]["properties"]["regions"]["items"]["properties"]["id"]["enum"]
        assert enum == ids
        sys_msg, user = c["messages"]
        assert sys_msg["content"] == prompt.SYSTEM
        img, txt = user["content"]
        assert img["type"] == "image_url" and img["image_url"]["url"].startswith(
            "data:image/png;base64,")
        assert txt["text"].startswith(f"Page {page + 1} of 4.\n")
        _, rows = rows_of(c["messages"])
        assert len(rows) == len(cands)
        for row, cd, rid in zip(rows, cands, ids):
            parts = row.split(" | ")
            assert parts[0] == rid
            x0, y0, x1, y1 = (int(v) for v in parts[1].split())
            assert (x0, y0, x1, y1) == (round(cd.bbox[0] / 612 * 1000),
                                        round(cd.bbox[1] / 792 * 1000),
                                        round(cd.bbox[2] / 612 * 1000),
                                        round(cd.bbox[3] / 792 * 1000))
            g = cd.gutters[0]
            assert parts[2] == f"split x {round((g[0] + g[1]) / 2 / 612 * 1000)}"
            assert parts[3].startswith("left: lorem ipsum") and parts[4].startswith("right: ")
            assert len(parts[3]) <= len("left: ") + 40
    assert no_render == [(0, 144), (1, 144)]
    # deterministic: the same document gives the same request bodies
    llm2 = FakeLLM(answering("across"))
    run(pages, llm2)
    assert [json.dumps(c, sort_keys=True) for c in llm2.calls] == \
        [json.dumps(c, sort_keys=True) for c in calls]


def _bad(kind):
    def respond(messages, **kw):
        page, rows = rows_of(messages)
        if page != 0:
            return answering("columns")(messages, **kw)
        if kind == "missing":
            return {"regions": []}
        if kind == "twice":
            return {"regions": [{"id": "R1", "layout": "columns"},
                                {"id": "R1", "layout": "across"}]}
        if kind == "malformed":
            return "not json"
        if kind == "truncated":
            return LLMTruncated("cut")
        if kind == "bad":
            return LLMBadOutput("schema")
        raise AssertionError(kind)
    return respond


@pytest.mark.parametrize("kind", ["missing", "twice", "malformed", "truncated", "bad"])
def test_failed_answer_keeps_todays_zones_and_warns(kind):
    base = run([right_smaller(), right_smaller_p(1), body_page(2)], None, key="off")
    llm = FakeLLM(_bad(kind), validate=False)
    ctx = run([right_smaller(), right_smaller_p(1), body_page(2)], llm)
    assert snapshot(ctx)[0][0] == snapshot(base)[0][0]           # page 0: today's zones
    assert [len(z.columns) for z in ctx.doc.pages[1].zones] == [2]  # page 1 still applied
    (w,) = diags(ctx, "column_check_failed")
    assert w.severity == "warn" and w.page == 0
    assert [d.page for d in diags(ctx, "column_check")] == [1]


def right_smaller_p(index: int) -> PageAtoms:
    pg = right_smaller()
    return PageAtoms(index=index, width=pg.width, height=pg.height, rotation=0,
                     text_layer="native", lines=pg.lines)


class _LengthLLM:
    """A client whose answer is cut at max_tokens (finish == "length") with a parsable body."""

    max_concurrency = 1

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, **kw):
        self.calls += 1
        ans = {"regions": [{"id": "R1", "layout": "columns"}]}
        return LLMResult(content=json.dumps(ans), parsed=ans, reasoning="", finish="length",
                         usage={}, timings={}, secs=0.0, cached=False, key="k")


def test_finish_length_is_a_failed_answer():
    base = run([right_smaller(), body_page(1)], None, key="off")
    llm = _LengthLLM()
    ctx = run([right_smaller(), body_page(1)], llm)
    assert llm.calls == 1
    assert snapshot(ctx) == snapshot(base)
    (w,) = diags(ctx, "column_check_failed")
    assert "finish=length" in w.message


def test_unavailable_llm_keeps_todays_zones_on_the_remaining_pages():
    base = run([right_smaller(), right_smaller_p(1), body_page(2)], None, key="off")
    llm = FakeLLM(lambda m, **kw: LLMUnavailable("down"))
    ctx = run([right_smaller(), right_smaller_p(1), body_page(2)], llm)
    assert len(llm.calls) == 1                       # no request after the first failure
    assert snapshot(ctx)[:2] == snapshot(base)[:2]
    (w,) = diags(ctx, "column_check_failed")
    assert w.severity == "warn" and w.page == 0 and "1 remaining" in w.message


def test_prefetching_client_gives_the_same_result():
    serial = run(doc_pages(), FakeLLM(answering({(0, "R1"): "columns"})))
    llm = FakeLLM(answering({(0, "R1"): "columns"}), max_concurrency=2)
    try:
        par = run(doc_pages(), llm)
    finally:
        llm.close()
    assert snapshot(par) == snapshot(serial)


def test_ro_replay_of_a_key_on_run_issues_no_attempt(tmp_path):
    from helpers_llm import Stub, completion

    from paperparse.llm import LLMCache, LLMClient

    stub = Stub()

    def respond(body):
        return 200, completion(json.dumps(answering({(0, "R1"): "columns"})(
            body["messages"], stage="column_check")))
    stub.respond = respond
    out = []
    try:
        for mode in ("rw", "ro"):
            n0 = len(stub.requests)
            ctx = build(doc_pages(), None)
            ctx.config = Config(layout={"column_check": "vlm"})
            ctx.llm = LLMClient(base_url=stub.url, model_tag="t",
                                cache=LLMCache(tmp_path / "c", mode), sleep=lambda s: None)
            sg.run(ctx)
            out.append((ctx, len(stub.requests) - n0))
    finally:
        stub.close()
    (rw, n_rw), (ro, n_ro) = out
    assert n_rw == 2 and n_ro == 0
    assert snapshot(rw) == snapshot(ro)
    assert [len(z.columns) for z in ro.doc.pages[0].zones] == [2]
    assert ro.llm.stats["column_check"]["attempts"] == 0


def test_ro_cache_miss_is_a_failed_page():
    from paperparse.llm import CacheMiss

    base = run(doc_pages(), None, key="off")
    ctx = run(doc_pages(), FakeLLM(lambda m, **kw: CacheMiss("no entry")), key="vlm")
    assert snapshot(ctx) == snapshot(base)
    assert [d.page for d in diags(ctx, "column_check_failed")] == [0, 1]


# ---------------------------------------------------------------- whole pipeline

@pytest.mark.skipif(not ATTENTION.exists(), reason="papers/attention.pdf missing")
def test_key_on_equals_key_off_on_attention():
    """attention.pdf has no candidate: key `vlm` sends no column_check request and the
    document, request bodies and cache keys equal those of key `off`."""
    from helpers_llm import schema_responder

    from paperparse.llm.cache import canonical_json, make_key, normalize_messages
    from paperparse.pipeline import parse

    atoms = extract(ATTENTION)
    from paperparse.layout.columns import body_font_size
    body = body_font_size(atoms)
    assert all(not column_candidates(p, body, sg.spanning_hints(p, body)) for p in atoms.pages)

    def go(key):
        llm = FakeLLM(schema_responder(), max_concurrency=1)
        doc = parse(ATTENTION, Config(layout={"column_check": key}), llm=llm)
        d = json.loads(doc.model_dump_json())
        d["pipeline"]["config_hash"] = "X"
        bodies = [canonical_json({**{k: v for k, v in c.items() if k != "messages"},
                                  "messages": normalize_messages(c["messages"])})
                  for c in llm.calls]
        keys = [make_key(messages=c["messages"], model_tag="m",
                         **{k: v for k, v in c.items() if k != "messages"}) for c in llm.calls]
        return d, bodies, keys

    off, on = go("off"), go("vlm")
    assert on == off
    assert not any('"column_check"' in b for b in on[1])


def test_columns_module_exports():
    assert "column_candidates" in col.__all__ and "ColumnCandidate" in col.__all__


def test_render_failure_keeps_that_pages_zones_and_does_not_crash(monkeypatch):
    base = run([right_smaller(), right_smaller_p(1), body_page(2)], None, key="off")

    def png(ctx, page, dpi):
        if page == 0:
            raise RuntimeError("render failed")
        return f"PNG{page}@{dpi}".encode()
    monkeypatch.setattr(sg, "_page_png", png)
    rec: list = []
    llm = FakeLLM(answering("columns", rec))
    ctx = run([right_smaller(), right_smaller_p(1), body_page(2)], llm)
    assert [p for p, _ in rec] == [1]                                # only page 1 is asked
    assert snapshot(ctx)[0][0] == snapshot(base)[0][0]               # page 0: today's zones
    assert [b for b in snapshot(ctx)[1] if b["page"] == 0] == \
        [b for b in snapshot(base)[1] if b["page"] == 0]
    assert [len(z.columns) for z in ctx.doc.pages[1].zones] == [2]   # page 1 still applied
    (w,) = diags(ctx, "column_check_failed")
    assert w.severity == "warn" and w.page == 0 and "RuntimeError" in w.message
    assert [d.page for d in diags(ctx, "column_check")] == [1]


def test_unavailable_after_an_accepted_page_keeps_that_page():
    def respond(messages, **kw):
        page, _ = rows_of(messages)
        if page == 1:
            return LLMUnavailable("down")
        return answering("columns")(messages, **kw)
    ctx = run([right_smaller(), right_smaller_p(1), body_page(2)], FakeLLM(respond))
    assert [len(z.columns) for z in ctx.doc.pages[0].zones] == [2]
    assert [len(z.columns) for z in ctx.doc.pages[1].zones] == [1]
    (w,) = diags(ctx, "column_check_failed")
    assert w.page == 1 and "0 remaining" in w.message
