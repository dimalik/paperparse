"""Unit tests for stage `tables` (PKG-20, DESIGN §23.2, §32.2) — FakeLLM only, no server."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from paperparse import verify as verify_mod
from paperparse.config import Config, TablesConfig
from paperparse.context import ParseContext
from paperparse.llm import (FakeLLM, LLMBadOutput, LLMContextOverflow, LLMTruncated,
                            LLMUnavailable)
from paperparse.llm.prompts import tables as prompt
from paperparse.llm.schema_check import validate as schema_validate
from paperparse.model import FLOW_ROLES
from paperparse.pdf.atoms import Word
from paperparse.stages import page_layout as pl
from paperparse.stages import tables as tb
from test_page_layout import fresh, rule_answer, run_with

SRC = Path(__file__).resolve().parents[1] / "src" / "paperparse"
CFG = TablesConfig()

CAP = "b009"                                       # "Table 1: Synthetic results." (page 1)
BODY = ["b010", "b011", "b012", "b013", "b014", "b015"]  # the table's text blocks
TABLE_BOX_1000 = [505, 505, 865, 625]              # rough VLM box (0-1000)


# ---------------------------------------------------------------- word-level helpers

def mk_lines(*lines: str, page: int = 0, start: int = 0) -> list[list[Word]]:
    """Text-layer lines as word lists (ids w<line>_<k>, one 10pt row per line)."""
    out: list[list[Word]] = []
    for li, text in enumerate(lines, start=start):
        ws: list[Word] = []
        pos = 0
        for k, tok in enumerate(text.split()):
            cs = text.index(tok, pos)
            pos = cs + len(tok)
            x0 = 10.0 * cs
            ws.append(Word(id=f"w{li}_{k}", text=tok, bbox=(x0, 12.0 * li, x0 + 8 * len(tok),
                                                             12.0 * li + 10),
                           line_id=f"l{li}", char_start=cs, char_end=pos))
        out.append(ws)
    return out


def ids(g) -> list[str]:
    return [w.id for w in g.words]


# ---------------------------------------------------------------- ground_cell

def test_ground_exact_single_line():
    page = mk_lines("Model BLEU Params", "Transformer (big) 28.4 213M")
    g = tb.ground_cell("Transformer (big)", [], page, set(), CFG)
    assert g is not None and g.text == "Transformer (big)" and ids(g) == ["w1_0", "w1_1"]
    assert g.bbox == (0.0, 12.0, 10.0 * 12 + 8 * 5, 22.0)


def test_ground_two_line_cell():
    page = mk_lines("Layer 12.5", "Type 7.1", "something else")
    g = tb.ground_cell("Layer Type", [], page, set(), CFG)
    assert g is not None and ids(g) == ["w0_0", "w1_0"] and g.text == "Layer Type"


def test_ground_hallucinated_digit_rejected():
    page = mk_lines("Big 28.4 213M")
    assert tb.ground_cell("28.9", [], page, set(), CFG) is None


def test_ground_typo_snaps_to_source_word():
    page = mk_lines("Parameters Steps", "Base 65M")
    g = tb.ground_cell("Parametrs", [], page, set(), CFG)
    assert g is not None and g.text == "Parameters" and ids(g) == ["w0_0"]


def test_ground_prefers_unused_occurrence():
    page = mk_lines("Base 28.4", "Big 28.4")
    g1 = tb.ground_cell("28.4", [], page, set(), CFG)
    g2 = tb.ground_cell("28.4", [], page, {"w0_1"}, CFG)
    assert ids(g1) == ["w0_1"] and ids(g2) == ["w1_1"]
    # all occurrences used: still grounded (a word may serve several cells)
    assert ids(tb.ground_cell("28.4", [], page, {"w0_1", "w1_1"}, CFG)) == ["w0_1"]


def test_ground_whole_words_only():
    page = mk_lines("Big 28.4 213M")
    assert tb.ground_cell("28", [], page, set(), CFG) is None
    assert tb.ground_cell("21", [], page, set(), CFG) is None


def test_ground_superscript_digits_equal_after_nfkc():
    page = mk_lines("Big 2.3 · 1019")
    g = tb.ground_cell("2.3 · 10¹⁹", [], page, set(), CFG)
    assert g is not None and g.text == "2.3 · 1019"
    assert tb.ground_cell("2.3 · 10¹⁸", [], page, set(), CFG) is None


def test_ground_latex_cell_rejected():
    page = mk_lines("FLOPs 1018 2.3 1019")
    assert tb.ground_cell("$10^{18}$", [], page, set(), CFG) is None


def test_ground_scope_before_page():
    page = mk_lines("in the text 65M parameters", "Base 65M")
    scope = [page[1]]
    g = tb.ground_cell("65M", scope, page, set(), CFG)
    assert ids(g) == ["w1_1"]
    assert ids(tb.ground_cell("parameters", scope, page, set(), CFG)) == ["w0_4"]


def test_ground_dash_placeholder():
    page = mk_lines("Base – 65M", "Big 1.2 –")
    g = tb.ground_cell("–", [], page, set(), CFG)
    assert ids(g) == ["w0_1"]
    assert ids(tb.ground_cell("-", [], page, {"w0_1"}, CFG)) == ["w1_2"]


def test_ground_results_are_whole_words():
    page = mk_lines("EN-DE EN-FR Training Cost", "ByteNet 23.75 1.0 · 10^20")
    texts = {w.text for ws in page for w in ws}
    for cell in ("EN-DE", "Training Cost", "ByteNet", "23.75", "Trainng"):
        g = tb.ground_cell(cell, [], page, set(), CFG)
        assert g is not None, cell
        assert all(w.text in texts for w in g.words)
        assert g.text == " ".join(w.text for w in g.words)


# ---------------------------------------------------------------- validate / agree

def raw_table(cells, n_rows=2, n_cols=2, **kw):
    return {"caption_id": "none", "label": "", "n_rows": n_rows, "n_cols": n_cols,
            "header_rows": 1, "cells": [dict(r=r, c=c, rs=rs, cs=cs, text=t)
                                        for r, c, rs, cs, t in cells], **kw}


def test_validate_table():
    ok = tb.validate_table(raw_table([(0, 0, 1, 2, "H"), (1, 1, 1, 1, "x")]))
    assert ok is not None and len(ok.cells) == 2 and ok.caption_id is None
    assert tb.validate_table(raw_table([(0, 0, 1, 1, "a"), (2, 0, 1, 1, "b")])) is None
    assert tb.validate_table(raw_table([(0, 0, 1, 2, "a"), (0, 1, 1, 1, "b")])) is None
    assert tb.validate_table(raw_table([(0, 0, 2, 1, "a"), (1, 0, 1, 1, "b")])) is None
    assert tb.validate_table(raw_table([(0, 1, 1, 2, "a")])) is None
    assert tb.validate_table(raw_table([])) is None
    assert tb.validate_table(raw_table([(0, 0, 1, 1, " ")])) is None  # only empty cells
    assert tb.validate_table(raw_table([(0, 0, 1, 1, "a")], n_rows=60, n_cols=51)) is None
    assert tb.validate_table(raw_table([(0, 0, 1, 1, "a")], n_rows=60, n_cols=50)) is not None


def test_tables_agree():
    page = mk_lines("A B", "1.0 2.0")
    s1 = tb.validate_table(raw_table([(0, 0, 1, 1, "A"), (0, 1, 1, 1, "B"),
                                      (1, 0, 1, 1, "1.0"), (1, 1, 1, 1, "2.0")]))
    s2 = tb.validate_table(raw_table([(0, 0, 1, 1, "a"), (0, 1, 1, 1, "B"),
                                      (1, 0, 1, 1, "1.0"), (1, 1, 1, 1, "2.0")]))
    s3 = tb.validate_table(raw_table([(0, 0, 1, 1, "A"), (0, 1, 1, 1, "B"),
                                      (1, 0, 1, 1, "1.0")]))
    g1, g2, g3 = (tb.ground_table(s, [], page, CFG) for s in (s1, s2, s3))
    assert g1.grounded_share == 1.0
    assert tb.tables_agree(g1, g2, 0.95)          # "a" grounds to "A" (lenient)
    assert not tb.tables_agree(g1, g3, 0.95)      # 3 of 4 positions
    assert tb.tables_agree(g1, g3, 0.75)


# ---------------------------------------------------------------- prompt module

def test_prompt_module():
    assert prompt.VERSION == "tables/v2"
    assert prompt.MAX_TOKENS == 8000 and prompt.ONE_MAX_TOKENS == 6000
    m = prompt.build_messages(b"png", [("b012", "Table 2: Some caption")])
    assert m[0]["content"] == prompt.SYSTEM
    assert m[1]["content"][0]["type"] == "image_url"
    assert 'b012 | "Table 2: Some caption"' in m[1]["content"][1]["text"]
    m0 = prompt.build_messages(b"png", [])
    assert "No table captions were detected on this page." in m0[1]["content"][1]["text"]
    s = prompt.schema(["b012"])
    enum = s["properties"]["tables"]["items"]["properties"]["caption_id"]["enum"]
    assert enum == ["b012", "none"]
    good = {"tables": [{"caption_id": "none", "label": "", "n_rows": 1, "n_cols": 1,
                        "header_rows": 0, "cells": [{"r": 0, "c": 0, "rs": 1, "cs": 1,
                                                     "text": "x"}]}]}
    assert schema_validate(good, s) == []
    bad = copy.deepcopy(good)
    bad["tables"][0]["cells"][0]["rs"] = 0
    assert schema_validate(bad, s)
    bad = copy.deepcopy(good)
    bad["tables"][0]["extra"] = 1
    assert schema_validate(bad, s)
    one = prompt.one_schema()
    assert "caption_id" not in one["properties"]
    assert schema_validate({k: v for k, v in good["tables"][0].items() if k != "caption_id"},
                           one) == []
    m1 = prompt.build_one_messages(b"png", "Table 3", "Table 3: Variations on a model")
    assert m1[0]["content"] == prompt.SYSTEM_ONE
    assert "Table 3" in m1[1]["content"][1]["text"]
    for text in (prompt.SYSTEM, prompt.SYSTEM_ONE):
        assert "LaTeX" in text and "Markdown" in text


# ---------------------------------------------------------------- stage on synth_two_col

@pytest.fixture(scope="module")
def two(synth_two_col):
    return synth_two_col


def layout(pdf: Path, *, bbox: bool = True, region: bool = True, **cfg) -> ParseContext:
    """Rules + FakeLLM page layout with the synthetic table as a `table` float."""
    ctx = fresh(pdf, **cfg)
    ans = {}
    if region:
        fl = {"kind": "table", "label": "Table 1", "caption_ids": [CAP], "content_ids": BODY}
        if bbox:
            fl["bbox_2d"] = TABLE_BOX_1000
        ans[1] = rule_answer(ctx, 1, roles={i: "table_body" for i in BODY}, floats=[fl])
    run_with(ctx, ans)
    return ctx


def grid_cells(grid, *, header_rows: int = 1):
    return [{"r": r, "c": c, "rs": 1, "cs": 1, "text": t}
            for r, row in enumerate(grid) for c, t in enumerate(row)]


def table_ans(grid, *, caption_id=CAP, label="Table 1", cells=None, n_rows=None,
              n_cols=None, header_rows=1) -> dict:
    return {"caption_id": caption_id, "label": label,
            "n_rows": n_rows or len(grid), "n_cols": n_cols or len(grid[0]),
            "header_rows": header_rows, "cells": cells if cells is not None else grid_cells(grid)}


def one_ans(grid, **kw) -> dict:
    d = table_ans(grid, **kw)
    d.pop("caption_id")
    return d


def responder(first, second=None):
    """FakeLLM responder: `first` for stage tables, `second` for tables_verify."""
    seconds = second if isinstance(second, list) else None

    def fn(messages, **kw):
        if kw["stage"] == "tables":
            return first(messages, **kw) if callable(first) else first
        if kw["stage"] == "tables_verify":
            if seconds is not None:
                return seconds.pop(0)
            return second
        raise AssertionError(f"unexpected stage {kw['stage']}")
    return fn


def run_tables(ctx: ParseContext, first, second=None) -> FakeLLM:
    ctx.llm = FakeLLM(responder(first, second))
    tb.run(ctx)
    return ctx.llm


def calls(fake: FakeLLM, stage: str) -> list[dict]:
    return [c for c in fake.calls if c["stage"] == stage]


def diags(ctx, code):
    return [d for d in ctx.doc.diagnostics if d.code == code]


def table_errors(ctx: ParseContext) -> list:
    out = verify_mod.verify(ctx.doc, ctx.atoms, ctx.lexicon or None)
    return [d for d in out if d.severity == "error" and "table" in d.message]


def grid_of(t) -> list[list[str]]:
    g = [[""] * t.n_cols for _ in range(t.n_rows)]
    for c in t.cells:
        g[c.r][c.c] = c.text
    return g


def test_both_views_correct(two):
    pdf, spec = two
    ctx = layout(pdf)
    grid = spec.table_grid
    fake = run_tables(ctx, {"tables": [table_ans(grid)]}, one_ans(grid))
    assert len(calls(fake, "tables")) == 1 and len(calls(fake, "tables_verify")) == 1
    (t,) = ctx.doc.tables
    assert t.id == "tbl-01" and t.page == 1 and t.label == "Table 1" and t.number == "1"
    assert (t.n_rows, t.n_cols, t.header_rows) == (4, 3, 1)
    assert grid_of(t) == grid
    assert all(c.grounded and c.word_ids and c.bbox for c in t.cells)
    assert t.flags == [] and t.structure_source == "vlm"
    assert [c.is_header for c in t.cells] == [True] * 3 + [False] * 9
    assert t.caption_block_ids == ["p001-" + CAP] and t.caption_text == spec.table_caption
    assert set(t.body_block_ids) == {f"p001-{b}" for b in BODY}
    for bid in t.body_block_ids:
        b = ctx.doc.block(bid)
        assert b.role == "table_body" and bid not in ctx.page_order[1]
    # bbox = union of the grounded words, inside the drawn table
    x0, y0, x1, y1 = t.bbox
    assert 315 < x0 < x1 < 530 and 420 < y0 < y1 < 490
    # header cells are bold in the synthetic PDF
    assert all(any(a.kind == "bold" for a in c.anns) for c in t.cells if c.r == 0)
    assert ctx.stage_methods["tables"] == "vlm"
    assert ctx.prompt_versions["tables"] == "tables/v2"
    assert ctx.prompt_versions["tables_verify"] == "tables/v2"
    assert table_errors(ctx) == []


def test_crop_used_for_second_view(two, monkeypatch):
    pdf, spec = two
    ctx = layout(pdf)
    seen = {}
    real = tb.render_crop

    def spy(path, page, bbox, dpi=200, **kw):
        seen["bbox"], seen["dpi"], seen["page"] = bbox, dpi, page
        return real(path, page, bbox, dpi=dpi, **kw)
    monkeypatch.setattr(tb, "render_crop", spy)
    fake = run_tables(ctx, {"tables": [table_ans(spec.table_grid)]}, one_ans(spec.table_grid))
    assert seen["page"] == 1 and seen["dpi"] == CFG.crop_dpi
    region = [r for r in ctx.regions[1] if r.kind == "table"][0]
    m = CFG.crop_margin_frac
    w, h = ctx.doc.pages[1].width, ctx.doc.pages[1].height
    assert seen["bbox"][0] == pytest.approx(region.bbox_vlm[0] - m * w)
    assert seen["bbox"][3] == pytest.approx(region.bbox_vlm[3] + m * h)
    text = calls(fake, "tables_verify")[0]["messages"][1]["content"][1]["text"]
    assert "Table 1" in text and "Synthetic results" in text


def test_no_box_uses_whole_page(two, monkeypatch):
    pdf, spec = two
    ctx = layout(pdf, bbox=False)
    dpis = []
    real = tb.render_page

    def spy(path, page, dpi=144, **kw):
        dpis.append(dpi)
        return real(path, page, dpi, **kw)
    monkeypatch.setattr(tb, "render_page", spy)
    monkeypatch.setattr(tb, "render_crop", lambda *a, **k: pytest.fail("crop without a box"))
    run_tables(ctx, {"tables": [table_ans(spec.table_grid)]}, one_ans(spec.table_grid))
    assert dpis == [CFG.page_dpi, CFG.verify_page_dpi]
    assert ctx.doc.tables[0].flags == []


def wrong(grid, r, c, text):
    g = [list(row) for row in grid]
    g[r][c] = text
    return g


def test_first_wrong_digit_second_correct(two):
    pdf, spec = two
    ctx = layout(pdf)
    grid = spec.table_grid
    run_tables(ctx, {"tables": [table_ans(wrong(grid, 2, 1, "28.9"))]}, one_ans(grid))
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and all(c.grounded for c in t.cells)
    assert t.flags == ["inconsistent"]
    (d,) = diags(ctx, "table_inconsistent")
    assert d.severity == "warn" and "second" in d.message
    assert t.caption_block_ids == ["p001-" + CAP]
    assert table_errors(ctx) == []


def test_second_other_column_count_keeps_first(two):
    pdf, spec = two
    ctx = layout(pdf)
    grid = spec.table_grid
    two_cols = [row[:2] for row in grid]
    run_tables(ctx, {"tables": [table_ans(grid)]}, one_ans(two_cols))
    (t,) = ctx.doc.tables
    assert t.n_cols == 3 and grid_of(t) == grid
    assert t.flags == ["inconsistent"]
    assert len(diags(ctx, "table_inconsistent")) == 1


def test_wrong_digit_in_kept_version(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"consistency_check": False})
    grid = spec.table_grid
    fake = run_tables(ctx, {"tables": [table_ans(wrong(grid, 2, 1, "28.9"))]})
    assert len(fake.calls) == 1   # one call per page when the check is off
    (t,) = ctx.doc.tables
    bad = [c for c in t.cells if not c.grounded]
    assert len(bad) == 1 and bad[0].text == "28.9" and bad[0].word_ids == []
    assert bad[0].bbox is None
    assert t.flags == ["ungrounded_cells:1"]
    assert table_errors(ctx) == []


def test_typo_cell_stored_as_source_word(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"consistency_check": False})
    grid = spec.table_grid
    run_tables(ctx, {"tables": [table_ans(wrong(grid, 0, 2, "Params."))]})
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == []


def test_both_views_wrong_digit_same(two):
    pdf, spec = two
    ctx = layout(pdf)
    bad = wrong(spec.table_grid, 2, 1, "28.9")
    run_tables(ctx, {"tables": [table_ans(bad)]}, one_ans(bad))
    (t,) = ctx.doc.tables
    assert t.flags == ["ungrounded_cells:1"]


@pytest.mark.parametrize("err", [LLMBadOutput("truncated"), "invalid"])
def test_second_call_fails_unverified(two, err):
    pdf, spec = two
    ctx = layout(pdf)
    second = err if isinstance(err, Exception) else one_ans(spec.table_grid, n_rows=2)
    run_tables(ctx, {"tables": [table_ans(spec.table_grid)]}, second)
    (t,) = ctx.doc.tables
    assert t.flags == ["unverified"] and grid_of(t) == spec.table_grid
    assert not diags(ctx, "table_inconsistent")


def test_spans_and_omitted_cells(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"consistency_check": False})
    grid = spec.table_grid
    cells = grid_cells(grid)
    # header "BLEU" spanning two columns (instead of BLEU, Params), and "65M" omitted
    cells = [c for c in cells if not (c["r"] == 0 and c["c"] == 2) and c["text"] != "65M"]
    next(c for c in cells if c["text"] == "BLEU")["cs"] = 2
    run_tables(ctx, {"tables": [table_ans(grid, cells=cells)]})
    (t,) = ctx.doc.tables
    head = next(c for c in t.cells if c.text == "BLEU")
    assert (head.r, head.c, head.rs, head.cs) == (0, 1, 1, 2) and head.is_header
    assert len(t.cells) == 10
    assert not any(c.r == 1 and c.c == 2 for c in t.cells)
    assert all(c.grounded for c in t.cells) and t.flags == []
    assert table_errors(ctx) == []


def test_two_tables_one_without_caption(two):
    pdf, spec = two
    ctx = layout(pdf)
    grid = spec.table_grid
    other = [["Base", "65M"], ["Ours", "70M"]]
    first = {"tables": [table_ans(grid), table_ans(other, caption_id="none", label="Table 9",
                                                   header_rows=0)]}
    fake = run_tables(ctx, first, [one_ans(grid), one_ans(other, label="Table 9",
                                                          header_rows=0)])
    assert len(calls(fake, "tables")) == 1 and len(calls(fake, "tables_verify")) == 2
    t1, t2 = ctx.doc.tables
    assert (t1.id, t2.id) == ("tbl-01", "tbl-02")
    assert t1.label == "Table 1" and t1.caption_block_ids == ["p001-" + CAP]
    assert t2.label == "Table 9" and t2.number == "9" and t2.caption_block_ids == []
    assert t2.caption_text == "" and all(c.grounded for c in t2.cells)
    assert not any(c.is_header for c in t2.cells)
    # second view of the uncaptioned table names it by the VLM label, whole page
    text = calls(fake, "tables_verify")[1]["messages"][1]["content"][1]["text"]
    assert "Table 9" in text
    assert table_errors(ctx) == []
    assert not diags(ctx, "table_missing")


def test_invalid_answer_dropped(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"invalid_requery": False})  # key off (default on since PKG-105)
    bad = table_ans(spec.table_grid, n_rows=2)   # cells outside 2 x 3
    fake = run_tables(ctx, {"tables": [bad]})
    assert ctx.doc.tables == [] and len(fake.calls) == 1
    assert len(diags(ctx, "table_invalid")) == 1
    (m,) = diags(ctx, "table_missing")
    assert m.block_id == "p001-" + CAP and m.severity == "warn"


def test_first_call_retry_then_failed(two):
    pdf, spec = two
    ctx = layout(pdf)
    answers = [LLMBadOutput("bad"), {"tables": [table_ans(spec.table_grid)]}]
    fake = run_tables(ctx, lambda m, **kw: answers.pop(0), one_ans(spec.table_grid))
    assert [c["attempt"] for c in calls(fake, "tables")] == [0, 1]
    assert len(ctx.doc.tables) == 1
    ctx = layout(pdf)
    fake = run_tables(ctx, LLMBadOutput("bad"))
    assert [c["attempt"] for c in calls(fake, "tables")] == [0, 1]
    assert ctx.doc.tables == [] and len(diags(ctx, "tables_failed")) == 1
    assert ctx.stage_methods["tables"] == "fallback"


# ---------------------------------------------------------------- PKG-69 truncation retry

TRUNC_MSG = "output truncated (finish_reason=length) for a json_schema request"


def trunc() -> LLMTruncated:
    return LLMTruncated(TRUNC_MSG)


def budgets(fake: FakeLLM, stage: str) -> list[tuple[int, int]]:
    return [(c["attempt"], c["max_tokens"]) for c in calls(fake, stage)]


def test_truncation_retry_default_is_double():
    assert TablesConfig().truncation_retry == "double"   # accepted: q69-trunc-retry


def test_first_view_truncated_then_answered_at_doubled_budget(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "double"})
    answers = [trunc(), {"tables": [table_ans(spec.table_grid)]}]
    fake = run_tables(ctx, lambda m, **kw: answers.pop(0), one_ans(spec.table_grid))
    assert budgets(fake, "tables") == [(0, prompt.MAX_TOKENS), (1, 2 * prompt.MAX_TOKENS)]
    assert budgets(fake, "tables")[1][1] == 16000
    c0, c1 = calls(fake, "tables")
    assert c0["messages"] == c1["messages"] and c0["json_schema"] == c1["json_schema"]
    (t,) = ctx.doc.tables
    assert grid_of(t) == spec.table_grid and t.flags == []
    assert not diags(ctx, "tables_failed")
    (d,) = diags(ctx, "tables_truncation_retry")
    assert d.severity == "info" and d.stage == "tables" and d.page == 1
    assert "16000" in d.message and d.message.endswith(": ok")


@pytest.mark.parametrize("again", [trunc(), LLMContextOverflow("context overflow")])
def test_first_view_truncated_twice_failed_as_today(two, again):
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "double"})
    answers = [trunc(), again]
    fake = run_tables(ctx, lambda m, **kw: answers.pop(0))
    assert budgets(fake, "tables") == [(0, 8000), (1, 16000)]
    assert ctx.doc.tables == []
    (f,) = diags(ctx, "tables_failed")
    assert f.message == f"table transcription failed after a retry: {again!s}"[:300]
    (d,) = diags(ctx, "tables_truncation_retry")
    assert d.message.endswith(": failed")
    assert ctx.stage_methods["tables"] == "fallback"


def test_first_view_other_failure_retried_with_original_budget(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "double"})
    answers = [LLMBadOutput("invalid JSON output: x"), {"tables": [table_ans(spec.table_grid)]}]
    fake = run_tables(ctx, lambda m, **kw: answers.pop(0), one_ans(spec.table_grid))
    assert budgets(fake, "tables") == [(0, prompt.MAX_TOKENS), (1, prompt.MAX_TOKENS)]
    assert len(ctx.doc.tables) == 1 and not diags(ctx, "tables_truncation_retry")


def test_second_view_truncated_then_answered_is_used(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "double"})
    grid = spec.table_grid
    # the first view has a wrong digit; the escalated second view is right and wins
    fake = run_tables(ctx, {"tables": [table_ans(wrong(grid, 2, 1, "28.9"))]},
                      [trunc(), one_ans(grid)])
    assert budgets(fake, "tables_verify") == [(0, prompt.ONE_MAX_TOKENS),
                                              (1, 2 * prompt.ONE_MAX_TOKENS)]
    assert budgets(fake, "tables_verify")[1][1] == 12000
    v0, v1 = calls(fake, "tables_verify")
    assert v0["messages"] == v1["messages"] and v0["json_schema"] == v1["json_schema"]
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == ["inconsistent"]
    (d,) = diags(ctx, "tables_truncation_retry")
    assert "second view" in d.message and "Table 1" in d.message and d.message.endswith(": ok")
    assert table_errors(ctx) == []


@pytest.mark.parametrize("again", [trunc(), "invalid"])
def test_second_view_truncated_twice_unverified(two, again):
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "double"})
    second = again if isinstance(again, Exception) else one_ans(spec.table_grid, n_rows=2)
    fake = run_tables(ctx, {"tables": [table_ans(spec.table_grid)]}, [trunc(), second])
    assert budgets(fake, "tables_verify") == [(0, 6000), (1, 12000)]
    (t,) = ctx.doc.tables
    assert t.flags == ["unverified"] and grid_of(t) == spec.table_grid
    (d,) = diags(ctx, "tables_truncation_retry")
    assert d.message.endswith(": failed")


def test_second_view_other_failure_not_retried(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "double"})
    fake = run_tables(ctx, {"tables": [table_ans(spec.table_grid)]},
                      [LLMBadOutput("invalid JSON output: x")])
    assert budgets(fake, "tables_verify") == [(0, 6000)]
    assert ctx.doc.tables[0].flags == ["unverified"]
    assert not diags(ctx, "tables_truncation_retry")


def test_same_repeats_identical_request_and_gives_up_second_view(two):
    """`same` = the pre-PKG-69 behaviour: identical first-view retry, no second-view retry,
    no new diagnostic."""
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "same"})
    answers = [trunc(), {"tables": [table_ans(spec.table_grid)]}]
    fake = run_tables(ctx, lambda m, **kw: answers.pop(0), [trunc()])
    assert budgets(fake, "tables") == [(0, 8000), (1, 8000)]
    assert budgets(fake, "tables_verify") == [(0, 6000)]
    assert ctx.doc.tables[0].flags == ["unverified"]
    assert not diags(ctx, "tables_truncation_retry")
    ctx = layout(pdf, tables={"truncation_retry": "same"})
    fake = run_tables(ctx, trunc())
    assert budgets(fake, "tables") == [(0, 8000), (1, 8000)]
    (f,) = diags(ctx, "tables_failed")
    assert f.message == f"table transcription failed after a retry: {TRUNC_MSG}"


def test_double_with_prefetch(two):
    """Prefetch plans attempt-0 requests only; the escalated call is made serially."""
    pdf, spec = two
    ctx = layout(pdf, tables={"truncation_retry": "double"})
    grid = spec.table_grid

    def fn(messages, **kw):
        if kw["stage"] == "tables":
            return trunc() if kw["max_tokens"] == 8000 else {"tables": [table_ans(grid)]}
        return trunc() if kw["max_tokens"] == 6000 else one_ans(grid)
    ctx.llm = FakeLLM(fn, max_concurrency=2)
    try:
        tb.run(ctx)
    finally:
        ctx.llm.close()
    assert sorted(budgets(ctx.llm, "tables")) == [(0, 8000), (1, 16000)]
    assert sorted(budgets(ctx.llm, "tables_verify")) == [(0, 6000), (1, 12000)]
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == []
    assert [d.message.endswith(": ok") for d in diags(ctx, "tables_truncation_retry")] == [True] * 2


def test_double_without_truncation_identical_to_same(two):
    pdf, spec = two
    out = []
    for mode in ("same", "double"):
        ctx = layout(pdf, tables={"truncation_retry": mode})
        answers = [LLMBadOutput("bad"), {"tables": [table_ans(spec.table_grid)]}]
        fake = run_tables(ctx, lambda m, **kw: answers.pop(0), one_ans(spec.table_grid))
        out.append((fake.calls, ctx.doc.model_dump_json()))
    assert out[0] == out[1]


def test_llm_unavailable_stops(two):
    pdf, spec = two
    ctx = layout(pdf)
    fake = run_tables(ctx, LLMUnavailable("down"))
    assert len(fake.calls) == 1 and ctx.doc.tables == []
    assert diags(ctx, "tables_failed") and diags(ctx, "table_missing")


def test_check_off_one_call_per_page(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"consistency_check": False})
    fake = run_tables(ctx, {"tables": [table_ans(spec.table_grid)]})
    assert len(fake.calls) == 1 and calls(fake, "tables")
    assert ctx.doc.tables[0].flags == []


def test_call_parameters(two):
    pdf, spec = two
    ctx = layout(pdf)
    fake = run_tables(ctx, {"tables": [table_ans(spec.table_grid)]}, one_ans(spec.table_grid))
    c1, c2 = fake.calls
    assert c1["think"] is False and c1["temperature"] == 0.0
    assert c1["max_tokens"] == prompt.MAX_TOKENS and c2["max_tokens"] == prompt.ONE_MAX_TOKENS
    assert c1["prompt_version"] == prompt.VERSION
    enum = c1["json_schema"]["properties"]["tables"]["items"]["properties"]["caption_id"]["enum"]
    assert enum == [CAP, "none"]
    assert 'b009 | "Table 1: Synthetic results."' in c1["messages"][1]["content"][1]["text"]


def test_no_region_uses_caption_block(two):
    """Rules-only layout (one region per caption, no content): grounding on the page."""
    pdf, spec = two
    ctx = fresh(pdf)
    ctx.llm = None
    pl.run(ctx)                     # fallback: region per caption block, no content
    fake = run_tables(ctx, {"tables": [table_ans(spec.table_grid, caption_id="none")]},
                      one_ans(spec.table_grid))
    (t,) = ctx.doc.tables
    assert grid_of(t) == spec.table_grid and t.caption_block_ids == ["p001-" + CAP]
    # body blocks found by the word-fraction rule leave the flow. Without a scope the
    # header "BLEU" grounds to its first exact occurrence on the page (in the prose), so
    # its one-word block is not reached; texts are still exact.
    assert {f"p001-{b}" for b in BODY} - set(t.body_block_ids) <= {"p001-b011"}
    assert len(t.body_block_ids) >= 5
    assert all(ctx.doc.block(b).role == "table_body" for b in t.body_block_ids)
    assert not set(t.body_block_ids) & set(ctx.page_order[1])
    assert all(ctx.doc.block(i).role in FLOW_ROLES for i in ctx.page_order[1])
    assert len(fake.calls) == 2
    assert table_errors(ctx) == []


def test_no_llm(two):
    pdf, _ = two
    ctx = layout(pdf)
    ctx.llm = None
    before = {b.id: b.role for b in ctx.doc.blocks}
    tb.run(ctx)
    assert ctx.doc.tables == []
    (d,) = diags(ctx, "tables_skipped_no_llm")
    assert d.severity == "warn"
    assert ctx.stage_methods["tables"] == "skipped"
    assert {b.id: b.role for b in ctx.doc.blocks} == before


def test_no_paper_specific_in_new_files():
    from test_no_paper_specific import violations
    assert violations(SRC) == []


def test_config_defaults_used():
    cfg = Config()
    assert cfg.tables.page_dpi == 200 and cfg.tables.consistency_check is True


# ---------------------------------------------------------------- PKG-72 ro replay of escalations

def _replay_pair(pdf, tmp_path, answers: dict):
    """Run tables in `rw` against a stub answering by max_tokens (a value of None = cut at
    the budget), then in `ro` from the same cache. Returns (rw ctx, ro ctx, posts in rw,
    posts in ro)."""
    import json as _json

    from helpers_llm import Stub, completion

    from paperparse.llm import LLMCache, LLMClient

    stub = Stub()

    def respond(body):
        ans = answers[body["max_tokens"]]
        if ans is None:
            return 200, completion('{"tables": [', "length",
                                   completion_tokens=body["max_tokens"])
        return 200, completion(_json.dumps(ans))
    stub.respond = respond
    out = []
    try:
        for mode in ("rw", "ro"):
            n0 = len(stub.requests)
            ctx = layout(pdf, tables={"truncation_retry": "double"})
            ctx.llm = LLMClient(base_url=stub.url, model_tag="t",
                                cache=LLMCache(tmp_path / "c", mode), sleep=lambda s: None)
            tb.run(ctx)
            out.append((ctx, len(stub.requests) - n0))
    finally:
        stub.close()
    (rw, n_rw), (ro, n_ro) = out
    return rw, ro, n_rw, n_ro


def _same_outcome(a, b) -> None:
    assert [t.model_dump() for t in a.doc.tables] == [t.model_dump() for t in b.doc.tables]
    assert ([(d.severity, d.code, d.message) for d in a.doc.diagnostics]
            == [(d.severity, d.code, d.message) for d in b.doc.diagnostics])
    assert a.stage_methods.get("tables") == b.stage_methods.get("tables")


def test_ro_replays_first_view_escalation(two, tmp_path):
    pdf, spec = two
    grid = spec.table_grid
    rw, ro, n_rw, n_ro = _replay_pair(pdf, tmp_path, {
        8000: None, 16000: {"tables": [table_ans(grid)]}, 6000: one_ans(grid)})
    assert n_rw == 3 and n_ro == 0
    (d,) = diags(rw, "tables_truncation_retry")
    assert d.message.endswith(": ok") and grid_of(rw.doc.tables[0]) == grid
    _same_outcome(rw, ro)
    assert ro.llm.stats["tables"]["attempts"] == 0


def test_ro_replays_second_view_escalation(two, tmp_path):
    pdf, spec = two
    grid = spec.table_grid
    rw, ro, n_rw, n_ro = _replay_pair(pdf, tmp_path, {
        8000: {"tables": [table_ans(wrong(grid, 2, 1, "28.9"))]}, 6000: None,
        12000: one_ans(grid)})
    assert n_rw == 3 and n_ro == 0
    (t,) = rw.doc.tables
    assert grid_of(t) == grid and t.flags == ["inconsistent"]
    _same_outcome(rw, ro)


def test_ro_replays_first_view_cut_twice(two, tmp_path):
    pdf, spec = two
    rw, ro, n_rw, n_ro = _replay_pair(pdf, tmp_path, {8000: None, 16000: None})
    assert n_rw == 2 and n_ro == 0
    assert rw.doc.tables == [] and diags(rw, "tables_failed")
    assert TRUNC_MSG in diags(rw, "tables_failed")[0].message
    _same_outcome(rw, ro)
    assert not any("CacheMiss" in d.message for d in ro.doc.diagnostics)


# ---------------------------------------------------------------- PKG-70 grid output

def gt(rows, **kw) -> dict:
    """A grid table object as the first view answers it."""
    return {"caption_id": "none", "label": "", "rows": rows, "header_rows": 1, **kw}


def cells_of(s) -> list[tuple]:
    return [(c.r, c.c, c.rs, c.cs, c.text) for c in s.cells]


def test_grid_plain_3x3():
    s = tb.structure_from_grid(gt([["A", "B", "C"], ["1", "2", "3"], ["4", "5", "6"]]))
    assert (s.n_rows, s.n_cols, s.header_rows) == (3, 3, 1)
    assert cells_of(s) == [(r, c, 1, 1, t) for r, row in
                           enumerate([["A", "B", "C"], ["1", "2", "3"], ["4", "5", "6"]])
                           for c, t in enumerate(row)]
    assert (s.ragged_rows, s.orphan_markers) == (0, 0)


def test_grid_column_spanning_header():
    s = tb.structure_from_grid(gt([["Method", "Acc", "<<", "<<"], ["", "a", "b", "c"],
                                   ["x", "1", "2", "3"]]))
    assert cells_of(s)[:2] == [(0, 0, 1, 1, "Method"), (0, 1, 1, 3, "Acc")]
    assert (1, 0) not in {(c.r, c.c) for c in s.cells}          # "" is an empty position
    assert len(s.cells) == 2 + 3 + 4 and s.orphan_markers == 0


def test_grid_row_spanning_stub():
    s = tb.structure_from_grid(gt([["Group", "v"], ["A", "1"], ["^^", "2"], ["^^", "3"],
                                   ["B", "4"]]))
    assert (1, 0, 3, 1, "A") in cells_of(s) and (4, 0, 1, 1, "B") in cells_of(s)
    assert s.n_rows == 5 and s.orphan_markers == 0 and len(s.cells) == 2 + 1 + 3 + 2


@pytest.mark.parametrize("second", [["^^", "^^"], ["^^", "<<"]])
def test_grid_2x2_block(second):
    s = tb.structure_from_grid(gt([["A", "<<", "x"], [*second, "y"], ["p", "q", "r"]]))
    assert cells_of(s)[:3] == [(0, 0, 2, 2, "A"), (0, 2, 1, 1, "x"), (1, 2, 1, 1, "y")]
    assert len(s.cells) == 6 and s.orphan_markers == 0


def test_grid_orphan_markers():
    # "<<" in column 0 and "^^" in row 0: empty positions
    s = tb.structure_from_grid(gt([["<<", "^^", "H"], ["a", "b", "c"]]))
    assert cells_of(s) == [(0, 2, 1, 1, "H"), (1, 0, 1, 1, "a"), (1, 1, 1, 1, "b"),
                           (1, 2, 1, 1, "c")]
    assert s.orphan_markers == 2
    # "^^" under an empty position
    s = tb.structure_from_grid(gt([["", "H"], ["^^", "x"]]))
    assert cells_of(s) == [(0, 1, 1, 1, "H"), (1, 1, 1, 1, "x")] and s.orphan_markers == 1
    # "^^" under a column-spanning cell whose other column is not a marker: no row span
    s = tb.structure_from_grid(gt([["A", "<<"], ["^^", "x"]]))
    assert cells_of(s) == [(0, 0, 1, 2, "A"), (1, 1, 1, 1, "x")] and s.orphan_markers == 1
    # "<<" right of an empty position
    s = tb.structure_from_grid(gt([["", "<<", "H"]]))
    assert cells_of(s) == [(0, 2, 1, 1, "H")] and s.orphan_markers == 1


def test_grid_ragged_rows_padded():
    s = tb.structure_from_grid(gt([["A", "B", "C"], ["1"], ["2", "3"]]))
    assert (s.n_rows, s.n_cols, s.ragged_rows) == (3, 3, 2)
    assert cells_of(s) == [(0, 0, 1, 1, "A"), (0, 1, 1, 1, "B"), (0, 2, 1, 1, "C"),
                           (1, 0, 1, 1, "1"), (2, 0, 1, 1, "2"), (2, 1, 1, 1, "3")]


def test_grid_invalid_answers():
    for raw in (None, [], "rows", {}, gt([]), gt("a"), gt(["a", "b"]), gt([["a"], "b"]),
                gt([["a", 1]]), gt([[]]), gt([["", " "], ["<<", "^^"]]), gt([["^^"]])):
        assert tb.structure_from_grid(raw) is None, raw
    assert tb.structure_from_grid(gt([["a"] + [""] * 50] * 60)) is None       # 60 x 51
    assert tb.structure_from_grid(gt([["a"] + [""] * 49] * 60)) is not None   # 60 x 50
    assert tb.structure_from_grid(gt([["a"]] + [[]] * 2999)) is not None      # 3000 x 1
    assert tb.structure_from_grid(gt([["a", "b"]] + [[]] * 1500)) is None     # 1501 x 2


def test_grid_fields():
    s = tb.structure_from_grid({"caption_id": "b007", "label": " Table 5 ",
                                "rows": [[" x  ", " << "], ["1", "2"]], "header_rows": 9})
    assert s.caption_id == "b007" and s.label == "Table 5" and s.header_rows == 2
    assert cells_of(s)[0] == (0, 0, 1, 2, "x")
    s = tb.structure_from_grid({"caption_id": "none", "label": 3, "rows": [["x"]],
                                "header_rows": -1})
    assert s.caption_id is None and s.label == "" and s.header_rows == 0
    assert tb.structure_from_grid({"rows": [["x"]]}).header_rows == 0
    assert tb.structure_from_grid({"rows": [["x"]], "header_rows": True}).header_rows == 0


def test_grid_cells_never_overlap():
    import random
    rng = random.Random(70)
    vocab = ["", "", "x", "y", "<<", "<<", "^^", "^^", " ^^ ", "<< "]
    n_parsed = 0
    for _ in range(3000):
        n_r, n_c = rng.randint(1, 6), rng.randint(1, 6)
        rows = [[rng.choice(vocab) for _ in range(rng.randint(0, n_c))] for _ in range(n_r)]
        s = tb.structure_from_grid(gt(rows))
        if s is None:
            continue
        n_parsed += 1
        seen: set[tuple[int, int]] = set()
        for c in s.cells:
            assert c.r + c.rs <= s.n_rows and c.c + c.cs <= s.n_cols and c.text.strip()
            for pos in ((r, k) for r in range(c.r, c.r + c.rs) for k in range(c.c, c.c + c.cs)):
                assert pos not in seen, rows
                seen.add(pos)
        # the result is a valid cells answer as well
        raw = {"n_rows": s.n_rows, "n_cols": s.n_cols, "header_rows": s.header_rows,
               "cells": [dict(r=c.r, c=c.c, rs=c.rs, cs=c.cs, text=c.text) for c in s.cells]}
        assert cells_of(tb.validate_table(raw)) == cells_of(s)
        markers = sum(1 for row in rows for e in row if e.strip() in ("<<", "^^"))
        spanned = sum(c.rs * c.cs - 1 for c in s.cells)
        assert s.orphan_markers == markers - spanned
    assert n_parsed > 1000


def _example(system: str) -> dict:
    import json
    return json.loads(system.split("Invented example")[1].split(":\n", 1)[1].replace("\n", ""))


def test_grid_examples_parse():
    """PKG-73: the invented examples are clean answers of the specification (declared
    width = every row's length, a group title as a spanning cell, "" at a row start)."""
    s = tb.structure_from_grid(_example(prompt.SYSTEM_GRID)["tables"][0])
    assert (s.n_rows, s.n_cols, s.header_rows, s.declared_cols) == (5, 3, 2, 3)
    assert s.short_rows == [] and not s.ncols_mismatch and s.orphan_markers == 0
    assert cells_of(s) == [(0, 0, 2, 1, "Method"), (0, 1, 1, 2, "Accuracy (%)"),
                           (1, 1, 1, 1, "val"), (1, 2, 1, 1, "test"),
                           (2, 0, 1, 3, "Small models"), (3, 0, 1, 1, "Linear probe"),
                           (3, 2, 1, 1, "71.6"), (4, 1, 1, 1, "72.4"), (4, 2, 1, 1, "73.0")]
    one = tb.structure_from_grid(_example(prompt.SYSTEM_ONE_GRID))
    assert (one.n_rows, one.n_cols, one.declared_cols, one.short_rows) == (2, 2, 2, [])
    assert schema_validate(_example(prompt.SYSTEM_GRID), prompt.schema(["b007"], "grid")) == []
    assert schema_validate(_example(prompt.SYSTEM_ONE_GRID), prompt.one_schema("grid")) == []


def test_grid_prompt_module():
    assert prompt.GRID_VERSION == "tables/v3+grid"
    assert prompt.version() == prompt.version("cells") == "tables/v2"
    assert prompt.version("grid") == "tables/v3+grid"
    # default = cells, byte-identical to the explicit value
    assert prompt.build_messages(b"png", [("b012", "Table 2: X")]) == \
        prompt.build_messages(b"png", [("b012", "Table 2: X")], "cells")
    assert prompt.schema(["b012"]) == prompt.schema(["b012"], "cells")
    assert prompt.one_schema() == prompt.one_schema("cells")
    m = prompt.build_messages(b"png", [("b012", "Table 2: X")], "grid")
    assert m[0]["content"] == prompt.SYSTEM_GRID
    assert m[1] == prompt.build_messages(b"png", [("b012", "Table 2: X")])[1]
    m1 = prompt.build_one_messages(b"png", "Table 3", "Table 3: Y", "grid")
    assert m1[0]["content"] == prompt.SYSTEM_ONE_GRID
    assert m1[1] == prompt.build_one_messages(b"png", "Table 3", "Table 3: Y")[1]
    s = prompt.schema(["b012"], "grid")
    item = s["properties"]["tables"]["items"]
    order = ["caption_id", "label", "n_cols", "rows", "header_rows"]
    assert list(item["properties"]) == order and item["required"] == order
    assert item["additionalProperties"] is False
    assert item["properties"]["n_cols"] == {"type": "integer", "minimum": 1}
    good = {"tables": [{"caption_id": "none", "label": "", "n_cols": 2,
                        "rows": [["a", "<<"], ["1", ""]], "header_rows": 1}]}
    assert schema_validate(good, s) == []
    # the grammar does not force the row length
    short = copy.deepcopy(good)
    short["tables"][0]["rows"][1] = ["1"]
    assert schema_validate(short, s) == []
    for k, v in (("rows", [["a", 1]]), ("header_rows", -1), ("n_cols", 0), ("extra", 1)):
        bad = copy.deepcopy(good)
        bad["tables"][0][k] = v
        assert schema_validate(bad, s), k
    for k in ("rows", "n_cols"):
        bad = copy.deepcopy(good)
        del bad["tables"][0][k]
        assert schema_validate(bad, s), k
    one = prompt.one_schema("grid")
    assert list(one["properties"]) == order[1:] and one["required"] == order[1:]
    assert schema_validate({k: v for k, v in good["tables"][0].items() if k != "caption_id"},
                           one) == []
    for text in (prompt.SYSTEM_GRID, prompt.SYSTEM_ONE_GRID):
        assert "LaTeX" in text and '"<<"' in text and '"^^"' in text and "n_rows" not in text
        assert "header_rows" in text and "n_cols" in text and "exactly n_cols entries" in text
        assert "first position of a row" in text and "group title" in text


def test_width_reask_messages():
    base = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    answer = {"tables": [{"label": "Täble", "rows": [["a"]]}]}
    faults = [prompt.WidthFault(2, "Table 9", 3, [(2, 1), (4, 2)]),
              prompt.WidthFault(3, "", 2, [(1, 1)])]
    m = prompt.width_reask_messages(base, answer, faults)
    assert m[:2] == base and len(m) == 4
    assert m[2] == {"role": "assistant",
                    "content": '{"tables":[{"label":"Täble","rows":[["a"]]}]}'}
    text = m[3]["content"]
    assert m[3]["role"] == "user"
    assert 'table 2 of your answer ("Table 9"): 3 positions wide; row 2 has 1 entry; ' \
           'row 4 has 2 entries' in text
    assert "table 3 of your answer (no label): 2 positions wide; row 1 has 1 entry" in text
    assert '""' in text and "first position of a row" in text and "all tables" in text
    assert m == prompt.width_reask_messages(base, answer, faults)      # deterministic
    one = prompt.width_reask_messages(base, {"label": "x"},
                                      [prompt.WidthFault(None, "Table 9", 4, [(3, 3)])])
    assert "the table is 4 positions wide; row 3 has 3 entries." in one[3]["content"]
    assert "all tables" not in one[3]["content"]


# ---------------------------------------------------------------- PKG-73 declared width

@pytest.mark.parametrize("declared, mismatch", [(None, False), (3, False), (5, True),
                                                (2, True), (0, False), ("3", False)])
def test_grid_width_equal_rows(declared, mismatch):
    rows = [["A", "B", "C"], ["1", "2", "3"]]
    raw = gt(rows) if declared is None else gt(rows, n_cols=declared)
    s = tb.structure_from_grid(raw)
    assert (s.n_rows, s.n_cols, s.short_rows, s.ragged_rows) == (2, 3, [], 0)
    assert s.ncols_mismatch is mismatch
    assert s.declared_cols == (declared if isinstance(declared, int) and declared >= 1
                               else None)
    assert len(s.cells) == 6


def test_grid_width_one_short_row_declared_longest():
    s = tb.structure_from_grid(gt([["A", "B", "C"], ["x", "y"], ["1", "2", "3"]], n_cols=3))
    assert (s.n_cols, s.short_rows, s.ragged_rows, s.ncols_mismatch) == (3, [(1, 2)], 1, False)
    # padded on the right, never realigned
    assert [(c.r, c.c, c.text) for c in s.cells if c.r == 1] == [(1, 0, "x"), (1, 1, "y")]


def test_grid_width_all_rows_shorter_than_declared():
    s = tb.structure_from_grid(gt([["A", "B"], ["1"], ["2", "3"]], n_cols=4))
    assert (s.n_rows, s.n_cols) == (3, 4)
    assert s.short_rows == [(0, 2), (1, 1), (2, 2)] and s.ragged_rows == 3
    assert not s.ncols_mismatch and s.declared_cols == 4


def test_grid_width_declared_below_longest():
    s = tb.structure_from_grid(gt([["A", "B", "C"], ["1"], ["2", "3"]], n_cols=2))
    assert s.n_cols == 3 and s.short_rows == [(1, 1), (2, 2)] and not s.ncols_mismatch
    # a declared width that is not an int >= 1 is absent
    for bad in (0, -2, True, "4", 2.0):
        s = tb.structure_from_grid(gt([["A", "B", "C"], ["1"]], n_cols=bad))
        assert s.n_cols == 3 and s.short_rows == [(1, 1)] and s.declared_cols is None, bad


def test_grid_width_max_grid_counts_declared_width():
    rows = [["a"] + [""] * 9] * 299 + [["b"]]
    assert tb.structure_from_grid(gt(rows, n_cols=10)) is not None             # 300 x 10
    assert tb.structure_from_grid(gt(rows, n_cols=11)) is None                 # 300 x 11
    assert tb.structure_from_grid(gt([["a"] * 10] * 300, n_cols=11)) is not None  # equal rows


def grid_ans(grid, *, caption_id=CAP, label="Table 1", header_rows=1, rows=None,
             n_cols=None) -> dict:
    rows = rows if rows is not None else [list(r) for r in grid]
    return {"caption_id": caption_id, "label": label,
            "n_cols": n_cols if n_cols is not None else max((len(r) for r in rows), default=1),
            "rows": rows, "header_rows": header_rows}


def one_grid(grid, **kw) -> dict:
    d = grid_ans(grid, **kw)
    d.pop("caption_id")
    return d


def test_grid_stage_both_views(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid
    fake = run_tables(ctx, {"tables": [grid_ans(grid)]}, one_grid(grid))
    (c1,), (c2,) = calls(fake, "tables"), calls(fake, "tables_verify")   # clean: no re-ask
    assert c1["prompt_version"] == c2["prompt_version"] == "tables/v3+grid"
    assert c1["json_schema"] == prompt.schema([CAP], "grid")
    assert c2["json_schema"] == prompt.one_schema("grid")
    assert c1["messages"][0]["content"] == prompt.SYSTEM_GRID
    assert c2["messages"][0]["content"] == prompt.SYSTEM_ONE_GRID
    assert c1["max_tokens"] == prompt.MAX_TOKENS and c2["max_tokens"] == prompt.ONE_MAX_TOKENS
    (t,) = ctx.doc.tables
    assert (t.n_rows, t.n_cols, t.header_rows) == (4, 3, 1) and grid_of(t) == grid
    assert all(c.grounded and c.word_ids and c.bbox for c in t.cells) and t.flags == []
    assert t.caption_block_ids == ["p001-" + CAP]
    assert ctx.prompt_versions["tables"] == ctx.prompt_versions["tables_verify"] \
        == "tables/v3+grid"
    for code in ("table_grid_ragged", "table_grid_orphan_markers", "table_grid_width_retry",
                 "table_grid_ncols_mismatch"):
        assert not diags(ctx, code), code
    assert table_errors(ctx) == []


def test_grid_stage_same_table_as_cells(two):
    """A span and an empty position: the grid answer builds the table the cells answer
    builds."""
    pdf, spec = two
    grid = spec.table_grid
    cells = [c for c in grid_cells(grid) if not (c["r"] == 0 and c["c"] == 2)
             and c["text"] != "65M"]
    next(c for c in cells if c["text"] == "BLEU")["cs"] = 2
    rows = [list(r) for r in grid]
    rows[0][2] = "<<"
    rows[1][2] = ""
    out = []
    for output, ans in (("cells", table_ans(grid, cells=cells)), ("grid", grid_ans(grid, rows=rows))):
        ctx = layout(pdf, tables={"output": output, "consistency_check": False})
        run_tables(ctx, {"tables": [ans]})
        out.append([t.model_dump() for t in ctx.doc.tables])
        assert table_errors(ctx) == []
    assert out[0] == out[1] and out[0]


def test_grid_stage_invalid_dropped(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    fake = run_tables(ctx, {"tables": [grid_ans(spec.table_grid, rows=[["", "<<"]]),
                                       grid_ans(spec.table_grid, rows=[])]})
    assert ctx.doc.tables == [] and len(fake.calls) == 1
    assert len(diags(ctx, "table_invalid")) == 2 and diags(ctx, "table_missing")
    # a cells-format answer is not a grid answer
    assert tb.structure_from_grid(table_ans(spec.table_grid)) is None


def test_grid_stage_second_view_invalid_unverified(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    run_tables(ctx, {"tables": [grid_ans(spec.table_grid)]}, one_ans(spec.table_grid))
    (t,) = ctx.doc.tables
    assert t.flags == ["unverified"] and diags(ctx, "table_unverified")


def test_grid_stage_prefetch_and_escalation(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid

    def fn(messages, **kw):
        assert kw["prompt_version"] == "tables/v3+grid"
        if kw["stage"] == "tables":
            return trunc() if kw["max_tokens"] == 8000 else {"tables": [grid_ans(grid)]}
        return one_grid(grid)
    ctx.llm = FakeLLM(fn, max_concurrency=2)
    try:
        tb.run(ctx)
    finally:
        ctx.llm.close()
    assert sorted(budgets(ctx.llm, "tables")) == [(0, 8000), (1, 16000)]
    assert budgets(ctx.llm, "tables_verify") == [(0, 6000)]
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == []


def test_grid_stage_diagnostics(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid
    rows = [list(r) for r in grid]
    rows[2] = rows[2] + ["^^"]          # widens the grid: 3 rows short, 1 orphan
    second = [list(r) for r in grid]
    second[3] = second[3][:2]           # one short row in the second view
    # the same answers again on the re-asks: equal short rows -> the first answers stay
    fake = run_tables(ctx, {"tables": [grid_ans(grid, rows=rows)]},
                      one_grid(grid, rows=second))
    assert budgets(fake, "tables") == [(0, 8000), (2, 8000)]
    assert budgets(fake, "tables_verify") == [(0, 6000), (2, 6000)]
    w1, w2 = diags(ctx, "table_grid_width_retry")
    assert w1.severity == "info" and w1.stage == "tables" and w1.page == 1
    assert w1.message == "first view: short rows 3 -> 3; kept the first answer"
    assert w2.message == "second view of Table 1: short rows 1 -> 1; kept the first answer"
    (rg1, rg2) = diags(ctx, "table_grid_ragged")
    (orph,) = diags(ctx, "table_grid_orphan_markers")
    assert rg1.severity == "info" and rg1.stage == "tables" and rg1.page == 1
    assert rg1.message.startswith("table #1 of the page answer: 3 row(s) shorter than the "
                                  "table's width (4 entries)")
    assert rg2.message.startswith("second view of Table 1: 1 row(s)")
    assert orph.message.startswith("table #1 of the page answer: 1 span marker(s)")
    (t,) = ctx.doc.tables
    assert (t.n_rows, t.n_cols) == (4, 4) and "inconsistent" in t.flags


def test_grid_stage_ncols_mismatch_diag(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid
    fake = run_tables(ctx, {"tables": [grid_ans(grid, n_cols=5)]}, one_grid(grid))
    assert len(fake.calls) == 2                 # equal rows: no short row, no re-ask
    (d,) = diags(ctx, "table_grid_ncols_mismatch")
    assert d.severity == "info" and d.page == 1
    assert d.message == ("table #1 of the page answer: n_cols 5 declared, every row has 3 "
                         "entries; the rows' width is used")
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == []


OTHER = [["Base", "65M"], ["Ours", "70M"], ["Big", "90M"]]


def _page_answers(grid, other_rows) -> dict:
    return {"tables": [grid_ans(grid),
                       grid_ans(OTHER, caption_id="none", label="Table 9", header_rows=0,
                                rows=other_rows, n_cols=2)]}


SHORT_OTHER = [["Base", "65M"], ["70M"], ["Big", "90M"]]     # stub entry left out of row 2


@pytest.mark.parametrize("reask", ["clean", "equal", "worse", "bad", "cut", "no_tables"])
def test_grid_width_reask_first_view(two, reask):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid", "consistency_check": False})
    grid = spec.table_grid
    first = _page_answers(grid, SHORT_OTHER)
    again = {"clean": _page_answers(grid, [list(r) for r in OTHER]),
             "equal": _page_answers(grid, [["Base", "65M"], ["Ours", "70M"], ["90M"]]),
             "worse": _page_answers(grid, [["65M"], ["70M"], ["Big", "90M"]]),
             "bad": LLMBadOutput("invalid JSON output: x"),
             "cut": trunc(),
             "no_tables": {"tables": "none"}}[reask]

    def fn(messages, **kw):
        return again if kw["attempt"] == 2 else first
    fake = FakeLLM(responder(fn), validate=False)
    ctx.llm = fake
    tb.run(ctx)
    c0, c2 = calls(fake, "tables")
    assert (c0["attempt"], c2["attempt"]) == (0, 2)
    for k in ("stage", "prompt_version", "max_tokens", "json_schema", "think", "temperature"):
        assert c2[k] == c0[k], k
    assert c2["messages"][:2] == c0["messages"]
    assert c2["messages"][2] == {"role": "assistant", "content": __import__("json").dumps(
        first, ensure_ascii=False, separators=(",", ":"))}
    text = c2["messages"][3]["content"]
    assert c2["messages"][3]["role"] == "user"
    assert 'table 2 of your answer ("Table 9"): 2 positions wide; row 2 has 1 entry' in text
    assert "table 1" not in text
    (d,) = diags(ctx, "table_grid_width_retry")
    t1, t2 = ctx.doc.tables
    assert grid_of(t1) == grid
    if reask == "clean":
        assert d.message == "first view: short rows 1 -> 0; kept the re-ask answer"
        assert grid_of(t2) == OTHER and not diags(ctx, "table_grid_ragged")
    else:
        if reask in ("equal", "worse"):
            n = 1 if reask == "equal" else 2
            assert d.message == f"first view: short rows 1 -> {n}; kept the first answer"
        else:
            why = {"bad": "LLMBadOutput", "cut": "LLMTruncated",
                   "no_tables": "answer has no 'tables' list"}[reask]
            assert d.message == f"first view: 1 short row(s); re-ask failed ({why}); " \
                                "kept the first answer"
        assert grid_of(t2) == [["Base", "65M"], ["70M", ""], ["Big", "90M"]]
        (rg,) = diags(ctx, "table_grid_ragged")
        assert rg.message.startswith("table #2 of the page answer: 1 row(s)")
    assert len(calls(fake, "tables")) == 2          # one re-ask, never a second one


@pytest.mark.parametrize("reask", ["clean", "equal", "worse", "bad", "cut"])
def test_grid_width_reask_second_view(two, reask):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[2] = short[2][1:]                         # stub left out: values shift left
    worse = [list(r) for r in grid]
    worse[2], worse[3] = worse[2][1:], worse[3][1:]
    again = {"clean": one_grid(grid), "equal": one_grid(grid, rows=short),
             "worse": one_grid(grid, rows=worse), "bad": LLMBadOutput("x"),
             "cut": trunc()}[reask]

    def second(messages, **kw):
        return again if kw["attempt"] == 2 else one_grid(grid, rows=short)

    def fn(messages, **kw):
        if kw["stage"] == "tables":
            return {"tables": [grid_ans(grid)]}
        return second(messages, **kw)
    fake = FakeLLM(fn)
    ctx.llm = fake
    tb.run(ctx)
    assert budgets(fake, "tables") == [(0, 8000)]
    c0, c2 = calls(fake, "tables_verify")
    assert (c0["attempt"], c2["attempt"], c2["max_tokens"]) == (0, 2, 6000)
    assert c2["json_schema"] == c0["json_schema"] and c2["messages"][:2] == c0["messages"]
    assert c2["messages"][2]["role"] == "assistant"
    assert "the table is 3 positions wide; row 3 has 2 entries." in c2["messages"][3]["content"]
    (d,) = diags(ctx, "table_grid_width_retry")
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid
    if reask == "clean":
        assert d.message == "second view of Table 1: short rows 1 -> 0; kept the re-ask answer"
        assert t.flags == [] and not diags(ctx, "table_grid_ragged")
    else:
        assert "kept the first answer" in d.message
        assert t.flags == ["inconsistent"]
        (rg,) = diags(ctx, "table_grid_ragged")
        assert rg.message.startswith("second view of Table 1: 1 row(s)")


def test_grid_width_reask_after_escalated_first_view(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[1] = short[1][1:]

    def fn(messages, **kw):
        if kw["attempt"] == 0:
            return trunc()
        if kw["attempt"] == 1:
            return {"tables": [grid_ans(grid, rows=short, n_cols=3)]}
        return {"tables": [grid_ans(grid)]}
    fake = run_tables(ctx, fn, one_grid(grid))
    assert budgets(fake, "tables") == [(0, 8000), (1, 16000), (2, 16000)]
    c1, c2 = calls(fake, "tables")[1:]
    assert c2["messages"][:2] == c1["messages"]
    (r,) = diags(ctx, "tables_truncation_retry")
    (w,) = diags(ctx, "table_grid_width_retry")
    assert r.message.endswith(": ok") and w.message.endswith("kept the re-ask answer")
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == []


def test_grid_width_reask_after_escalated_second_view(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[1] = short[1][1:]
    seconds = {0: trunc(), 1: one_grid(grid, rows=short, n_cols=3), 2: one_grid(grid)}
    fake = run_tables(ctx, {"tables": [grid_ans(grid)]},
                      [seconds[0], seconds[1], seconds[2]])
    assert budgets(fake, "tables_verify") == [(0, 6000), (1, 12000), (2, 12000)]
    (w,) = diags(ctx, "table_grid_width_retry")
    assert w.message == "second view of Table 1: short rows 1 -> 0; kept the re-ask answer"
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == []


def test_grid_width_reask_with_prefetch(two):
    """Prefetch plans from the attempt-0 answer; the re-ask is serial; the prefetched
    second view of the same table is used."""
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid"})
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[3] = short[3][1:]

    def fn(messages, **kw):
        if kw["stage"] == "tables":
            rows = grid if kw["attempt"] == 2 else short
            return {"tables": [grid_ans(grid, rows=[list(r) for r in rows], n_cols=3)]}
        return one_grid(grid)
    ctx.llm = FakeLLM(fn, max_concurrency=2)
    try:
        tb.run(ctx)
    finally:
        ctx.llm.close()
    assert sorted(budgets(ctx.llm, "tables")) == [(0, 8000), (2, 8000)]
    assert budgets(ctx.llm, "tables_verify") == [(0, 6000)]
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == []


def test_cells_output_never_reasks(two):
    pdf, spec = two
    ctx = layout(pdf)
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[3] = short[3][1:]
    fake = run_tables(ctx, {"tables": [table_ans(grid)]}, one_ans(grid))
    assert [c["attempt"] for c in fake.calls] == [0, 0]
    assert not diags(ctx, "table_grid_width_retry")


@pytest.mark.parametrize("reask", ["clean", "cut"])
def test_ro_replays_width_reask(two, tmp_path, reask):
    """A stage run with a width re-ask replays from the cache with 0 attempts and the
    same document (a cut re-ask replays through its failure record)."""
    import json as _json

    from helpers_llm import Stub, completion

    from paperparse.llm import LLMCache, LLMClient

    pdf, spec = two
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[2] = short[2][1:]
    stub = Stub()

    def respond(body):
        verify = body["max_tokens"] == 6000
        if len(body["messages"]) == 4:                      # the re-ask
            if reask == "cut":
                return 200, completion('{"tables": [', "length",
                                       completion_tokens=body["max_tokens"])
            ans = one_grid(grid) if verify else {"tables": [grid_ans(grid)]}
        else:
            ans = (one_grid(grid, rows=short, n_cols=3) if verify
                   else {"tables": [grid_ans(grid, rows=short, n_cols=3)]})
        return 200, completion(_json.dumps(ans))
    stub.respond = respond
    out = []
    try:
        for mode in ("rw", "ro"):
            n0 = len(stub.requests)
            ctx = layout(pdf, tables={"output": "grid"})
            ctx.llm = LLMClient(base_url=stub.url, model_tag="t",
                                cache=LLMCache(tmp_path / "c", mode), sleep=lambda s: None)
            tb.run(ctx)
            out.append((ctx, len(stub.requests) - n0))
    finally:
        stub.close()
    (rw, n_rw), (ro, n_ro) = out
    assert n_rw == 4 and n_ro == 0
    w = diags(rw, "table_grid_width_retry")
    assert len(w) == 2
    if reask == "clean":
        assert grid_of(rw.doc.tables[0]) == grid and rw.doc.tables[0].flags == []
    else:
        assert all("re-ask failed (LLMTruncated)" in d.message for d in w)
    _same_outcome(rw, ro)
    assert ro.llm.stats["tables"]["attempts"] == 0
    assert ro.llm.stats["tables_verify"]["attempts"] == 0
    assert not any("CacheMiss" in d.message for d in ro.doc.diagnostics)


def _cells_fingerprint(pdf, spec) -> str:
    """sha256 over the request bodies and the table output of several cells-mode runs
    (pinned on the pre-PKG-70 code: `tables.output: cells` must reproduce it). The runs
    set `invalid_requery: false`, the value of that code (default true since PKG-105)."""
    import hashlib
    import json

    from paperparse.llm.cache import canonical_json, normalize_messages
    grid = spec.table_grid
    cells = [c for c in grid_cells(grid) if not (c["r"] == 0 and c["c"] == 2)]
    next(c for c in cells if c["text"] == "BLEU")["cs"] = 2
    other = [["Base", "65M"], ["Ours", "70M"]]
    OFF = {"invalid_requery": False}
    runs = [
        (OFF, {"tables": [table_ans(grid)]}, one_ans(grid)),
        (OFF, {"tables": [table_ans(grid, cells=cells)]}, one_ans(grid)),
        (OFF, {"tables": [table_ans(grid), table_ans(other, caption_id="none",
                                                    label="Table 9", header_rows=0)]},
         [one_ans(grid), one_ans(other, label="Table 9", header_rows=0)]),
        (OFF, {"tables": [table_ans(grid, n_rows=2)]}, None),
        (OFF, {"tables": [table_ans(grid)]}, trunc()),
    ]
    h = hashlib.sha256()
    for cfg, first, second in runs:
        ctx = layout(pdf, tables=cfg) if cfg else layout(pdf)
        fake = run_tables(ctx, first, copy.deepcopy(second))
        for c in fake.calls:
            body = {k: v for k, v in c.items() if k != "messages"}
            body["messages"] = normalize_messages(c["messages"])
            h.update(canonical_json(body).encode())
        h.update(json.dumps([t.model_dump() for t in ctx.doc.tables], sort_keys=True).encode())
        h.update(json.dumps([d.model_dump() for d in ctx.doc.diagnostics],
                            sort_keys=True).encode())
        h.update(json.dumps(ctx.prompt_versions, sort_keys=True).encode())
    return h.hexdigest()[:16]


CELLS_FINGERPRINT = "4f83553e5a0a588e"  # pre-PKG-70 code, computed from the snapshot


@pytest.mark.parametrize("explicit", [False, True])
def test_cells_output_byte_identical_to_pre_pkg70(two, explicit, monkeypatch):
    pdf, spec = two
    if explicit:
        real = layout

        def with_cells(p, **kw):
            t = dict(kw.pop("tables", {}))
            t.setdefault("output", "cells")
            return real(p, tables=t, **kw)
        monkeypatch.setitem(globals(), "layout", with_cells)
    assert _cells_fingerprint(pdf, spec) == CELLS_FINGERPRINT


# ---------------------------------------------------------------- PKG-48 behaviour T

def collide(grid, **kw) -> dict:
    """A first-view cells object whose spans collide (not a valid grid)."""
    cells = grid_cells(grid) + [{"r": 1, "c": 0, "rs": 1, "cs": 2, "text": "X"}]
    return table_ans(grid, cells=cells, **kw)


def requery_fn(first, reask, second=None):
    """Responder: `first` for stage tables, `reask` for the grid single-table request,
    `second` for the cells second view."""
    def fn(messages, **kw):
        if kw["stage"] == "tables":
            return first
        assert kw["stage"] == "tables_verify"
        if kw["prompt_version"] == "tables/v3+grid":
            return reask(kw) if callable(reask) else reask
        assert kw["prompt_version"] == "tables/v2"
        return second
    return fn


def test_requery_default_on():  # PKG-105 accepted (item 19 (c))
    assert Config().tables.invalid_requery is True


def test_requery_recovers_invalid_object(two):
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, tables={"invalid_requery": True})
    fake = FakeLLM(requery_fn({"tables": [collide(grid)]}, one_grid(grid), one_ans(grid)))
    ctx.llm = fake
    tb.run(ctx)
    c1, = calls(fake, "tables")
    r, v = calls(fake, "tables_verify")
    # the re-ask: the single-table request in the grid encoding, attempt 0
    assert r["prompt_version"] == "tables/v3+grid" and r["attempt"] == 0
    assert r["json_schema"] == prompt.one_schema("grid")
    assert r["messages"][0]["content"] == prompt.SYSTEM_ONE_GRID
    assert r["max_tokens"] == prompt.ONE_MAX_TOKENS
    text = r["messages"][1]["content"][1]["text"]
    assert text.startswith("Table: Table 1\n") and spec.table_caption[:20] in text
    # the second view: cells encoding, same image and naming
    assert v["prompt_version"] == "tables/v2" and v["json_schema"] == prompt.one_schema()
    assert v["messages"][0]["content"] == prompt.SYSTEM_ONE
    assert v["messages"][1]["content"] == r["messages"][1]["content"]
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == ["requeried"]
    assert t.caption_block_ids == ["p001-" + CAP] and t.label == "Table 1"
    assert set(t.body_block_ids) == {f"p001-{b}" for b in BODY}
    assert all(c.grounded for c in t.cells)
    assert len(diags(ctx, "table_invalid")) == 1 and not diags(ctx, "table_missing")
    (d,) = diags(ctx, "table_requery")
    assert d.severity == "info" and d.page == 1 and d.block_id == "p001-" + CAP
    assert d.message == ("Table 1: invalid first-view object re-asked in the grid encoding; "
                         "recovered (4x3, 0 short row(s))")
    assert ctx.prompt_versions["tables_requery"] == "tables/v3+grid"
    assert ctx.prompt_versions["tables"] == "tables/v2"
    assert table_errors(ctx) == []


def test_requery_second_view_disagrees(two):
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, tables={"invalid_requery": True})
    ctx.llm = FakeLLM(requery_fn({"tables": [collide(grid)]}, one_grid(grid),
                                 one_ans(wrong(grid, 2, 1, "28.9"))))
    tb.run(ctx)
    (t,) = ctx.doc.tables
    assert t.flags == ["requeried", "inconsistent"] and grid_of(t) == grid


def test_requery_second_view_failed(two):
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, tables={"invalid_requery": True})
    ctx.llm = FakeLLM(requery_fn({"tables": [collide(grid)]}, one_grid(grid),
                                 LLMBadOutput("x")))
    tb.run(ctx)
    (t,) = ctx.doc.tables
    assert t.flags == ["requeried", "unverified"]


def test_requery_without_consistency_check(two):
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, tables={"invalid_requery": True, "consistency_check": False})
    fake = FakeLLM(requery_fn({"tables": [collide(grid)]}, one_grid(grid)))
    ctx.llm = fake
    tb.run(ctx)
    assert len(calls(fake, "tables_verify")) == 1
    (t,) = ctx.doc.tables
    assert t.flags == ["requeried"] and grid_of(t) == grid


def test_requery_whole_page_without_box(two):
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, bbox=False, tables={"invalid_requery": True})
    fake = FakeLLM(requery_fn({"tables": [collide(grid)]}, one_grid(grid), one_ans(grid)))
    ctx.llm = fake
    tb.run(ctx)
    r, v = calls(fake, "tables_verify")
    assert r["messages"][1]["content"][0] == v["messages"][1]["content"][0]
    assert ctx.doc.tables[0].flags == ["requeried"]


@pytest.mark.parametrize("reask", ["bad", "cut", "invalid", "cells_answer"])
def test_requery_failed_dropped_as_today(two, reask):
    pdf, spec = two
    grid = spec.table_grid
    ans = {"bad": LLMBadOutput("x"), "cut": trunc(),
           "invalid": one_grid(grid, rows=[["", "<<"]]),
           "cells_answer": one_ans(grid)}[reask]
    ctx = layout(pdf, tables={"invalid_requery": True})
    fake = FakeLLM(requery_fn({"tables": [collide(grid)]}, ans, one_ans(grid)),
                   validate=False)
    ctx.llm = fake
    tb.run(ctx)
    assert ctx.doc.tables == [] and len(calls(fake, "tables_verify")) == 1
    assert len(diags(ctx, "table_invalid")) == 1 and diags(ctx, "table_missing")
    (d,) = diags(ctx, "table_requery")
    why = {"bad": "LLMBadOutput", "cut": "LLMTruncated", "invalid": "not a valid grid",
           "cells_answer": "not a valid grid"}[reask]
    assert d.message.endswith(f"failed ({why}); dropped")


@pytest.mark.parametrize("first", ["none", "unknown", "named", "no_cap_field", "not_dict"])
def test_requery_not_issued(two, first):
    pdf, spec = two
    grid = spec.table_grid
    other = [["Base", "65M"], ["Ours", "70M"]]
    answer = {
        "none": [collide(grid, caption_id="none")],
        "unknown": [collide(grid, caption_id="b999")],
        "named": [table_ans(grid), collide(other, label="Table 9")],
        "no_cap_field": [{k: v for k, v in collide(grid).items() if k != "caption_id"}],
        "not_dict": ["Table 1"],
    }[first]
    ctx = layout(pdf, tables={"invalid_requery": True})
    fake = FakeLLM(requery_fn({"tables": answer}, AssertionError("no re-ask"),
                              one_ans(grid)), validate=False)
    ctx.llm = fake
    tb.run(ctx)
    assert all(c["prompt_version"] == "tables/v2" for c in fake.calls)
    assert not diags(ctx, "table_requery")
    assert len(diags(ctx, "table_invalid")) == 1
    assert [t.flags for t in ctx.doc.tables] == ([[]] if first == "named" else [])


def test_requery_one_reask_per_caption(two):
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, tables={"invalid_requery": True})
    fake = FakeLLM(requery_fn({"tables": [collide(grid), collide(grid)]}, one_grid(grid),
                              one_ans(grid)))
    ctx.llm = fake
    tb.run(ctx)
    assert [c["prompt_version"] for c in calls(fake, "tables_verify")] == \
        ["tables/v3+grid", "tables/v2"]
    assert len(ctx.doc.tables) == 1 and len(diags(ctx, "table_invalid")) == 2


def test_requery_keeps_answer_order(two):
    """The recovered table takes the position of the invalid object in the answer."""
    pdf, spec = two
    grid = spec.table_grid
    other = [["Base", "65M"], ["Ours", "70M"]]
    ctx = layout(pdf, tables={"invalid_requery": True, "consistency_check": False})
    ctx.llm = FakeLLM(requery_fn(
        {"tables": [collide(grid), table_ans(other, caption_id="none", label="Table 9",
                                             header_rows=0)]}, one_grid(grid)))
    tb.run(ctx)
    t1, t2 = ctx.doc.tables
    assert (t1.id, t1.flags, grid_of(t1)) == ("tbl-01", ["requeried"], grid)
    assert (t2.id, t2.flags, grid_of(t2)) == ("tbl-02", [], other)


def test_requery_width_reask(two):
    pdf, spec = two
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[2] = short[2][1:]

    def reask(kw):
        return one_grid(grid) if kw["attempt"] == 2 else one_grid(grid, rows=short, n_cols=3)
    ctx = layout(pdf, tables={"invalid_requery": True})
    fake = FakeLLM(requery_fn({"tables": [collide(grid)]}, reask, one_ans(grid)))
    ctx.llm = fake
    tb.run(ctx)
    r0, r2, v = calls(fake, "tables_verify")
    assert (r0["attempt"], r2["attempt"], v["attempt"]) == (0, 2, 0)
    assert r2["prompt_version"] == "tables/v3+grid" and r2["messages"][:2] == r0["messages"]
    (w,) = diags(ctx, "table_grid_width_retry")
    assert w.message == "re-ask of Table 1: short rows 1 -> 0; kept the re-ask answer"
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and t.flags == ["requeried"]


def test_requery_key_off_as_today(two):
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, tables={"invalid_requery": False})
    fake = run_tables(ctx, {"tables": [collide(grid)]}, one_ans(grid))
    assert len(fake.calls) == 1 and ctx.doc.tables == []
    assert diags(ctx, "table_invalid") and diags(ctx, "table_missing")
    assert "tables_requery" not in ctx.prompt_versions


def test_requery_inactive_with_grid_output(two):
    pdf, spec = two
    ctx = layout(pdf, tables={"output": "grid", "invalid_requery": True})
    fake = run_tables(ctx, {"tables": [grid_ans(spec.table_grid, rows=[["", "<<"]])]})
    assert len(fake.calls) == 1 and ctx.doc.tables == []
    assert not diags(ctx, "table_requery") and "tables_requery" not in ctx.prompt_versions


@pytest.mark.parametrize("on", [False, True])
def test_requery_key_does_not_touch_valid_answers(two, on):
    """With no invalid object the key changes no request and no output."""
    pdf, spec = two
    grid = spec.table_grid
    other = [["Base", "65M"], ["Ours", "70M"]]
    ctx = layout(pdf, tables={"invalid_requery": on})
    fake = run_tables(ctx, {"tables": [table_ans(grid), table_ans(
        other, caption_id="none", label="Table 9", header_rows=0)]},
        [one_ans(grid), one_ans(other, label="Table 9", header_rows=0)])
    key = [(c["stage"], c["prompt_version"], c["attempt"]) for c in fake.calls]
    assert key == [("tables", "tables/v2", 0)] + [("tables_verify", "tables/v2", 0)] * 2
    assert [t.flags for t in ctx.doc.tables] == [[], []]


def test_ro_replays_requery(two, tmp_path):
    import json as _json

    from helpers_llm import Stub, completion

    from paperparse.llm import LLMCache, LLMClient

    pdf, spec = two
    grid = spec.table_grid
    stub = Stub()

    def respond(body):
        if body["max_tokens"] == prompt.MAX_TOKENS:
            ans = {"tables": [collide(grid)]}
        elif body["messages"][0]["content"] == prompt.SYSTEM_ONE_GRID:
            ans = one_grid(grid)
        else:
            ans = one_ans(grid)
        return 200, completion(_json.dumps(ans))
    stub.respond = respond
    out = []
    try:
        for mode in ("rw", "ro"):
            n0 = len(stub.requests)
            ctx = layout(pdf, tables={"invalid_requery": True})
            ctx.llm = LLMClient(base_url=stub.url, model_tag="t",
                                cache=LLMCache(tmp_path / "c", mode), sleep=lambda s: None)
            tb.run(ctx)
            out.append((ctx, len(stub.requests) - n0))
    finally:
        stub.close()
    (rw, n_rw), (ro, n_ro) = out
    assert n_rw == 3 and n_ro == 0
    assert rw.doc.tables[0].flags == ["requeried"] and grid_of(rw.doc.tables[0]) == grid
    _same_outcome(rw, ro)
    assert ro.llm.stats["tables"]["attempts"] == 0
    assert ro.llm.stats["tables_verify"]["attempts"] == 0
    assert ro.prompt_versions == rw.prompt_versions


# ---------------------------------------------------------------- PKG-49 prompt variant "rows"

def test_prompt_variant_default_v1():
    assert Config().tables.prompt_variant == "v1" and CFG.prompt_variant == "v1"
    assert prompt.PROMPT_VARIANTS == ("v1", "rows")
    assert prompt.version() == prompt.version("cells", "v1") == "tables/v2"
    assert prompt.version("cells", "rows") == "tables/v2+rows"
    # the grid encoding is not changed by the variant
    assert prompt.version("grid", "rows") == prompt.version("grid") == "tables/v3+grid"


def test_rows_prompt_builders():
    caps = [("b012", "Table 2: X")]
    v1 = prompt.build_messages(b"png", caps)
    assert prompt.build_messages(b"png", caps, "cells", "v1") == v1
    rows = prompt.build_messages(b"png", caps, "cells", "rows")
    assert rows[0]["content"] == prompt.SYSTEM_ROWS and rows[1] == v1[1]
    one = prompt.build_one_messages(b"png", "Table 3", "Table 3: Y")
    assert prompt.build_one_messages(b"png", "Table 3", "Table 3: Y", "cells", "v1") == one
    one_r = prompt.build_one_messages(b"png", "Table 3", "Table 3: Y", "cells", "rows")
    assert one_r[0]["content"] == prompt.SYSTEM_ONE_ROWS and one_r[1] == one[1]
    # grid: the variant changes nothing
    assert prompt.build_messages(b"png", caps, "grid", "rows") == \
        prompt.build_messages(b"png", caps, "grid")
    assert prompt.build_one_messages(b"png", "T", "Y", "grid", "rows") == \
        prompt.build_one_messages(b"png", "T", "Y", "grid")


def test_rows_prompt_text():
    for v1, rows in ((prompt.SYSTEM, prompt.SYSTEM_ROWS),
                     (prompt.SYSTEM_ONE, prompt.SYSTEM_ONE_ROWS)):
        head = v1.split("Structure and cells:")[0]
        assert rows.startswith(head) and rows != v1
        assert prompt._CELL_RULES in rows and prompt._ROW_RULES in rows
        for phrase in ("Every printed text row of the table is one row of the grid",
                       "header_rows is 2", "spanning cell", "Do not merge two printed rows",
                       "do not split one printed row", "only dashes or symbols",
                       "group title", "cs = n_cols", "header rows included",
                       "count\n    the printed rows", "equals n_rows",
                       "Rule 5 is for text that wraps inside one cell"):
            assert phrase in rows, phrase
        assert "LaTeX" in rows and '"<<"' not in rows
    # the first-view example is unchanged (it already has a two-line header)
    assert _example(prompt.SYSTEM_ROWS) == _example(prompt.SYSTEM)
    assert _example(prompt.SYSTEM_ONE_ROWS) != _example(prompt.SYSTEM_ONE)


def test_rows_examples_are_valid_answers():
    """The invented examples obey the row rules: a two-line header, header_rows 2."""
    first = _example(prompt.SYSTEM_ROWS)
    assert schema_validate(first, prompt.schema(["b007"])) == []
    s = tb.validate_table(first["tables"][0])
    assert s is not None and (s.n_rows, s.n_cols, s.header_rows) == (3, 3, 2)
    one = _example(prompt.SYSTEM_ONE_ROWS)
    assert schema_validate(one, prompt.one_schema()) == []
    s1 = tb.validate_table(one)
    assert s1 is not None and (s1.n_rows, s1.n_cols, s1.header_rows) == (3, 3, 2)
    assert {(c.r, c.c, c.text) for c in s1.cells if c.r == 1} == {(1, 1, "(M)"),
                                                                   (1, 2, "(dev)")}


def test_rows_requests_differ_only_in_system_prompt_and_version(two):
    """Key on: same answers -> same tables; the request bodies of both views differ from
    "v1" only in the system message and the prompt version."""
    pdf, spec = two
    grid = spec.table_grid
    other = [["Base", "65M"], ["Ours", "70M"]]
    first = {"tables": [table_ans(grid), table_ans(other, caption_id="none", label="Table 9",
                                                  header_rows=0)]}
    second = [one_ans(grid), one_ans(other, label="Table 9", header_rows=0)]
    out = {}
    for var in ("v1", "rows"):
        ctx = layout(pdf, tables={"prompt_variant": var})
        fake = run_tables(ctx, first, copy.deepcopy(second))
        out[var] = (ctx, fake.calls)
    (c_v1, calls_v1), (c_rows, calls_rows) = out["v1"], out["rows"]
    assert len(calls_v1) == len(calls_rows) == 3
    for a, b in zip(calls_v1, calls_rows):
        assert a["stage"] == b["stage"]
        sys_rows = prompt.SYSTEM_ROWS if a["stage"] == "tables" else prompt.SYSTEM_ONE_ROWS
        sys_v1 = prompt.SYSTEM if a["stage"] == "tables" else prompt.SYSTEM_ONE
        assert a["messages"][0]["content"] == sys_v1
        assert b["messages"][0]["content"] == sys_rows
        assert a["messages"][1:] == b["messages"][1:]
        assert a["prompt_version"] == "tables/v2" and b["prompt_version"] == "tables/v2+rows"
        rest = lambda c: {k: v for k, v in c.items() if k not in ("messages", "prompt_version")}
        assert rest(a) == rest(b)
    assert c_rows.prompt_versions["tables"] == c_rows.prompt_versions["tables_verify"] \
        == "tables/v2+rows"
    assert [t.model_dump() for t in c_v1.doc.tables] == \
        [t.model_dump() for t in c_rows.doc.tables]
    assert table_errors(c_rows) == []


def test_rows_inactive_with_grid_output(two):
    pdf, spec = two
    grid = spec.table_grid
    out = []
    for var in ("v1", "rows"):
        ctx = layout(pdf, tables={"output": "grid", "prompt_variant": var})
        fake = run_tables(ctx, {"tables": [grid_ans(grid)]}, one_grid(grid))
        out.append((fake.calls, ctx.prompt_versions, [t.model_dump() for t in ctx.doc.tables]))
    assert out[0] == out[1]
    assert {c["prompt_version"] for c in out[1][0]} == {"tables/v3+grid"}


def test_rows_requery_stays_grid_second_view_rows(two):
    """PKG-48 re-ask of an invalid object is the grid request (unchanged); the recovered
    table's cells second view uses the "rows" wording."""
    pdf, spec = two
    grid = spec.table_grid
    ctx = layout(pdf, tables={"invalid_requery": True, "prompt_variant": "rows"})
    seen = []

    def fn(messages, **kw):
        seen.append((kw["stage"], kw["prompt_version"], messages[0]["content"]))
        if kw["stage"] == "tables":
            return {"tables": [collide(grid)]}
        if kw["prompt_version"] == "tables/v3+grid":
            return one_grid(grid)
        return one_ans(grid)
    ctx.llm = FakeLLM(fn)
    tb.run(ctx)
    assert seen == [("tables", "tables/v2+rows", prompt.SYSTEM_ROWS),
                    ("tables_verify", "tables/v3+grid", prompt.SYSTEM_ONE_GRID),
                    ("tables_verify", "tables/v2+rows", prompt.SYSTEM_ONE_ROWS)]
    assert ctx.prompt_versions["tables_requery"] == "tables/v3+grid"
    (t,) = ctx.doc.tables
    assert grid_of(t) == grid and "requeried" in t.flags


def _grid_fingerprint(pdf, spec, extra: dict) -> str:
    """sha256 over request bodies, tables, diagnostics and prompt versions of grid-mode
    runs (clean answer, two tables, a short row with its width re-ask, a cut second view)."""
    import hashlib
    import json

    from paperparse.llm.cache import canonical_json, normalize_messages
    grid = spec.table_grid
    short = [list(r) for r in grid]
    short[2] = short[2][1:]
    other = [["Base", "65M"], ["Ours", "70M"]]
    runs = [
        ({"tables": [grid_ans(grid)]}, one_grid(grid)),
        ({"tables": [grid_ans(grid), grid_ans(other, caption_id="none", label="Table 9",
                                              header_rows=0)]},
         [one_grid(grid), one_grid(other, label="Table 9", header_rows=0)]),
        ([{"tables": [grid_ans(grid, rows=short)]}, {"tables": [grid_ans(grid)]}],
         one_grid(grid)),
        ({"tables": [grid_ans(grid)]}, trunc()),
    ]
    h = hashlib.sha256()
    for first, second in runs:
        ctx = layout(pdf, tables={"output": "grid", **extra})
        firsts = list(first) if isinstance(first, list) else None
        f = (lambda m, **kw: firsts.pop(0)) if firsts is not None else first
        fake = run_tables(ctx, f, copy.deepcopy(second))
        for c in fake.calls:
            body = {k: v for k, v in c.items() if k != "messages"}
            body["messages"] = normalize_messages(c["messages"])
            h.update(canonical_json(body).encode())
        h.update(json.dumps([t.model_dump() for t in ctx.doc.tables], sort_keys=True).encode())
        h.update(json.dumps([d.model_dump() for d in ctx.doc.diagnostics],
                            sort_keys=True).encode())
        h.update(json.dumps(ctx.prompt_versions, sort_keys=True).encode())
    return h.hexdigest()[:16]


GRID_FINGERPRINT = "c110a486e40aec8b"  # pre-PKG-49 code, computed from the snapshot


@pytest.mark.parametrize("extra", [{}, {"prompt_variant": "v1"}, {"prompt_variant": "rows"}])
def test_grid_output_byte_identical_to_pre_pkg49(two, extra):
    pdf, spec = two
    assert _grid_fingerprint(pdf, spec, extra) == GRID_FINGERPRINT


@pytest.mark.parametrize("variant", [None, "v1"])
def test_cells_v1_byte_identical_to_pre_pkg70(two, variant, monkeypatch):
    """`prompt_variant: v1` (explicit or default) reproduces the pinned cells fingerprint."""
    pdf, spec = two
    if variant is not None:
        real = layout

        def with_variant(p, **kw):
            t = dict(kw.pop("tables", {}))
            t.setdefault("prompt_variant", variant)
            return real(p, tables=t, **kw)
        monkeypatch.setitem(globals(), "layout", with_variant)
    assert _cells_fingerprint(pdf, spec) == CELLS_FINGERPRINT


def test_cells_rows_fingerprint_differs(two, monkeypatch):
    pdf, spec = two
    real = layout

    def with_rows(p, **kw):
        t = dict(kw.pop("tables", {}))
        t.setdefault("prompt_variant", "rows")
        return real(p, tables=t, **kw)
    monkeypatch.setitem(globals(), "layout", with_rows)
    assert _cells_fingerprint(pdf, spec) != CELLS_FINGERPRINT


def test_rows_text_reached_by_paper_specific_scan(tmp_path):
    """The row rules live in llm/prompts/tables.py, which the scan of
    tests/test_no_paper_specific.py reads as a prompt file (gold fragments included)."""
    from test_no_paper_specific import _scanned_files, dev_gold_fragments, violations

    from paperparse.textnorm import squash
    f = SRC / "llm" / "prompts" / "tables.py"
    assert f in _scanned_files(SRC)
    raw = f.read_text(encoding="utf-8")
    for line in prompt._ROW_RULES.splitlines():
        assert line in raw
    frags = dev_gold_fragments()
    if not frags:
        pytest.skip("no open-fold gold present")
    # a gold fragment placed inside the row rules of a copy of the file is found
    pid, frag = frags[0]
    prompts = tmp_path / "llm" / "prompts"
    prompts.mkdir(parents=True)
    bad = raw.replace("Rows:\n7.", f"Rows:\n{frag}\n7.", 1)
    assert bad != raw and squash(frag) in squash(bad)
    (prompts / "tables.py").write_text(bad, encoding="utf-8")
    assert any(v.startswith("llm/prompts/tables.py:") and pid in v for v in violations(tmp_path))
    (prompts / "tables.py").write_text(raw, encoding="utf-8")
    assert not any("gold fragment" in v for v in violations(tmp_path))
