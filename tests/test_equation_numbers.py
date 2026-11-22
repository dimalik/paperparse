"""PKG-60: equation numbers — behaviour 0 (`equations.number_anchor`, line-end anchored
lookup). FakeLLM / pure helpers only, no LLM server."""

from __future__ import annotations

import pytest

from paperparse import textnorm
from paperparse.model import Block, FontSummary, Provenance
from paperparse.stages import equations as eqs


def blk(bid: str, *lines: str) -> Block:
    jr = textnorm.join_lines(list(lines))
    return Block(id=bid, page=0, bbox=(10.0, 10.0, 200.0, 40.0), role="equation",
                 text=jr.text, raw_lines=list(lines),
                 line_ids=[f"{bid}-l{i}" for i in range(len(lines))],
                 line_starts=jr.line_starts,
                 font=FontSummary(name="Times", size=10.0, bold=False, italic=False),
                 provenance=Provenance(source="text_layer"))


def glyphs(blocks: list[Block]) -> str:
    return " ".join(b.text for b in blocks)


def lookup(*blocks: Block):
    return eqs.line_number(list(blocks), glyphs(list(blocks)))


def test_number_line_followed_by_script_lines():
    # the PDF stores the lower line's sub-/superscripts after the number
    b = blk("b1", "L = ∑ x (3)", "i", "2")
    body, number, n = lookup(b)
    assert number == "3" and n == 1
    assert body == "L = ∑ x i 2"
    assert eqs.split_number(b.text)[1] is None  # the end-anchored lookup misses it


@pytest.mark.parametrize("lines", [
    ("E = mc2 (1)",),
    ("a + b", "= c (12a)"),
    ("x = y ( A.3 )",),
    ("f(x) = g(2.1)", "+ h (4.2.1)"),
    ("E = mc2",),
    ("y = f(x)",),
])
def test_number_on_last_line_same_as_text_end(lines):
    b = blk("b1", *lines)
    g = glyphs([b])
    body, number, _ = lookup(b)
    assert (body, number) == eqs.split_number(g)
    assert eqs.find_number([b], g, "line_end") == eqs.find_number([b], g, "text_end")


def test_two_numbered_lines_last_number_wins():
    b = blk("b1", "a = b (1)", "c = d (2)", "k")
    body, number, n = lookup(b)
    assert number == "2" and n == 2
    assert body == "a = b (1) c = d k"


def test_across_blocks_reading_order():
    b1, b2 = blk("b1", "a = b (5)", "j"), blk("b2", "c = d", "i")
    body, number, n = lookup(b1, b2)
    assert (number, n) == ("5", 1)
    assert body == "a = b j c = d i"


@pytest.mark.parametrize("line", ["f(2) + x", "g(1) = (2) + y", "(3)x"])
def test_bracketed_number_inside_a_line_is_not_a_number(line):
    b = blk("b1", line, "z")
    assert lookup(b) == (b.text, None, 0)


def test_no_number():
    b = blk("b1", "y = a x", "+ b")
    assert lookup(b) == (b.text, None, 0)


def test_body_has_token_removed_exactly_once():
    # the same token appears inside the formula: only the line-final one is removed
    b = blk("b1", "u (7) = v (7)", "t")
    body, number, _ = lookup(b)
    assert number == "7"
    assert body == "u (7) = v t"
    assert body.count("(7)") == 1


def test_empty_raw_line_skipped():
    b = blk("b1", "a = b (4)", "", "x")
    assert lookup(b)[1:] == ("4", 1)


def test_key_off_is_text_end():
    b = blk("b1", "L = ∑ x (3)", "i")
    g = glyphs([b])
    assert eqs.find_number([b], g, "text_end") == eqs.split_number(g) == (g, None)


# ---------------------------------------------------------------- stage (synth_single)

def test_stage_line_end_finds_number_inside_group(synth_single):
    from test_equations import layout, run_eq
    roles = {0: {"b005": "equation", "b006": "equation", "b007": "equation"}}
    cont = {0: {"b006", "b007"}}
    off = layout(synth_single[0], roles, cont, equations={"number_anchor": "text_end"})
    run_eq(off, None)
    on = layout(synth_single[0], roles, cont, equations={"number_anchor": "line_end"})
    run_eq(on, None)
    (e_off,), (e_on,) = off.doc.equations, on.doc.equations
    assert e_off.number is None  # "(1)" ends the middle block, not the joined text
    assert e_on.number == "1"
    assert e_on.glyphs == e_off.glyphs


def test_stage_line_end_same_as_text_end_on_single(synth_single):
    from test_equations import run_eq, single
    off = single(synth_single, equations={"number_anchor": "text_end"})
    on = single(synth_single, equations={"number_anchor": "line_end"})
    run_eq(off, [{"latex": "E = mc^2"}])
    run_eq(on, [{"latex": "E = mc^2"}])
    assert [e.model_dump() for e in on.doc.equations] == [e.model_dump() for e in off.doc.equations]


# ---------------------------------------------------------------- PKG-66: rows of a display

from paperparse.llm import CacheMiss, FakeLLM, LLMTruncated  # noqa: E402
from paperparse.llm.prompts import equations as prompt  # noqa: E402
from paperparse.model import Equation  # noqa: E402
from paperparse.verify import verify  # noqa: E402

S3 = ("b005", "b006", "b007")
LATEX_ANSWER = {"latex": "a = b c = d e = f"}


def set_lines(b: Block, *lines: str) -> None:
    jr = textnorm.join_lines(list(lines))
    b.text, b.raw_lines, b.line_starts = jr.text, list(lines), jr.line_starts


def display3(synth_single, lines: tuple, rows: bool = True, **eq_cfg):
    """synth_single with b005-b007 as one `cont` display whose blocks carry `lines`."""
    from test_equations import layout
    from test_page_layout import B
    ctx = layout(synth_single[0], {0: dict.fromkeys(S3, "equation")}, {0: {"b006", "b007"}},
                 equations={"number_rows": rows, **eq_cfg})
    for s, ls in zip(S3, lines):
        set_lines(ctx.doc.block(B(0, s)), *ls)
    return ctx


def responder(rows_answers: list, latex_answers: list | None = None):
    """Rows answers for rows requests, LaTeX answers for present requests, in order."""
    rq, lq = list(rows_answers), list(latex_answers or [LATEX_ANSWER] * 4)

    def fn(messages, **kw):
        if kw["json_schema"] == prompt.rows_schema():
            return rq.pop(0)
        return lq.pop(0)
    return fn


def rows(*pairs) -> dict:
    return {"rows": [{"latex": lx, "number": n} for lx, n in pairs]}


def run_rows(ctx, rows_answers, latex_answers=None) -> FakeLLM:
    llm = FakeLLM(responder(rows_answers, latex_answers))
    ctx.llm = llm
    eqs.run(ctx)
    return llm


def codes(ctx, code):
    return [d for d in ctx.doc.diagnostics if d.code == code]


L123 = (("a = b (1)",), ("c = d (2)",), ("e = f (3)",))


def test_three_numbered_rows_three_records(synth_single):
    ctx = display3(synth_single, L123)
    llm = run_rows(ctx, [rows(("a = b", "(1)"), ("c = d", "(2)"), ("e = f", "(3)"))])
    got = ctx.doc.equations
    assert [e.id for e in got] == ["eq-001", "eq-002", "eq-003"]
    assert [e.number for e in got] == ["1", "2", "3"]
    assert [e.latex for e in got] == ["a = b", "c = d", "e = f"]
    assert {e.group_id for e in got} == {"eq-001"}
    assert len({(e.block_id, e.page, e.bbox, e.glyphs) for e in got}) == 1
    assert all(e.validated and e.validation_score == 1.0 for e in got)
    assert [c["prompt_version"] for c in llm.calls] == [prompt.ROWS_VERSION]
    assert llm.calls[0]["max_tokens"] == 2 * prompt.max_tokens == 1600
    assert ctx.prompt_versions["equations_rows"] == prompt.ROWS_VERSION
    assert not codes(ctx, "equation_rows_fallback")
    assert '"group_id":"eq-001"' in got[1].model_dump_json()


def test_unnumbered_middle_row_joins_following_record(synth_single):
    ctx = display3(synth_single, (("a = b (1)",), ("x",), ("c = d (2)",)))
    run_rows(ctx, [rows(("a = b", "(1)"), ("x", None), ("c = d", "(2)"))])
    got = ctx.doc.equations
    assert [e.number for e in got] == ["1", "2"]
    assert got[0].latex == "a = b"
    assert got[1].latex == r"\begin{aligned} x \\ c = d \end{aligned}"


def test_trailing_unnumbered_row_joins_last_record(synth_single):
    ctx = display3(synth_single, (("a = b (1)",), ("c = d (2)",), ("x",)))
    run_rows(ctx, [rows(("a = b", "(1)"), ("c = d", "(2)"), ("x", None))])
    got = ctx.doc.equations
    assert [e.number for e in got] == ["1", "2"]
    assert got[1].latex == r"\begin{aligned} c = d \\ x \end{aligned}"


def test_number_without_token_dropped(synth_single):
    ctx = display3(synth_single, L123)
    run_rows(ctx, [rows(("a = b", "(1)"), ("c = d", "(9)"), ("e = f", "(3)"))])
    got = ctx.doc.equations
    assert [e.number for e in got] == ["1", "3"]
    assert got[1].latex == r"\begin{aligned} c = d \\ e = f \end{aligned}"
    (d,) = codes(ctx, "equation_number_unconfirmed")
    assert d.severity == "info" and "reason=no_token" in d.message and "'(9)'" in d.message


def test_two_equal_tokens_ambiguous(synth_single):
    ctx = display3(synth_single, (("a = b (1)",), ("x (2)",), ("c = d (1)",)))
    run_rows(ctx, [rows(("a = b", "(1)"), ("x", "(2)"), ("c = d", None))])
    (e,) = ctx.doc.equations
    assert e.number == "2" and e.group_id is None
    (d,) = codes(ctx, "equation_number_unconfirmed")
    assert "reason=ambiguous" in d.message


def test_repeated_number_used(synth_single):
    ctx = display3(synth_single, L123)
    run_rows(ctx, [rows(("a = b", "(1)"), ("c = d", "(1)"), ("e = f", "(3)"))])
    assert [e.number for e in ctx.doc.equations] == ["1", "3"]
    (d,) = codes(ctx, "equation_number_unconfirmed")
    assert "reason=used" in d.message


def test_token_not_reported_yields_no_record(synth_single):
    # "(2)" ends a text line but the VLM reads it as part of the formula
    ctx = display3(synth_single, (("a = b (1)",), ("c = g(2)",), ("e = f (3)",)))
    run_rows(ctx, [rows(("a = b", "(1)"), ("c = g(2)", None), ("e = f", "(3)"))])
    got = ctx.doc.equations
    assert [e.number for e in got] == ["1", "3"]
    assert got[1].latex == r"\begin{aligned} c = g(2) \\ e = f \end{aligned}"


def keyoff_records(synth_single, lines, latex_answers=None):
    ctx = display3(synth_single, lines, rows=False)
    llm = run_rows(ctx, [], latex_answers)
    return [e.model_dump() for e in ctx.doc.equations], llm.calls


@pytest.mark.parametrize("answer,why", [
    (rows(("a = b", "(7)"), ("c = d", None)), "no confirmed number"),
    (rows(("a = b", None), ("c = d", None)), "no confirmed number"),
    ({"rows": []}, "no rows"),
    ('{"rows": [', "unparsable"),
    (CacheMiss("k"), "missing"),
    (LLMTruncated("output truncated"), "truncated"),
])
def test_unusable_answer_falls_back_to_key_off_record(synth_single, answer, why):
    want, off_calls = keyoff_records(synth_single, L123)
    ctx = display3(synth_single, L123)
    llm = run_rows(ctx, [answer])
    assert [e.model_dump() for e in ctx.doc.equations] == want
    assert ctx.doc.equations[0].number == "3" and ctx.doc.equations[0].group_id is None
    assert llm.calls[1:] == off_calls  # then the present request, as with the key off
    (d,) = codes(ctx, "equation_rows_fallback")
    assert d.severity == "info" and why in d.message
    assert not codes(ctx, "equation_number_unconfirmed")


def test_one_token_uses_present_request(synth_single):
    lines = (("a = b",), ("c = d (2)",), ("e = f",))
    want, off_calls = keyoff_records(synth_single, lines)
    ctx = display3(synth_single, lines)
    llm = run_rows(ctx, [])
    assert llm.calls == off_calls
    assert [e.model_dump() for e in ctx.doc.equations] == want


def two_page(synth_two_col, p0_lines, p1_lines, rows_on):
    from test_equations import layout
    from test_page_layout import B
    ctx = layout(synth_two_col[0], {0: {"b013": "equation"}, 1: {"b002": "equation"}},
                 {1: {"b002"}}, equations={"number_rows": rows_on})
    set_lines(ctx.doc.block(B(0, "b013")), *p0_lines)
    set_lines(ctx.doc.block(B(1, "b002")), *p1_lines)
    return ctx


@pytest.mark.parametrize("p0,p1", [
    (("a = b (1)",), ("c = d (2)",)),          # one token per page
    (("a = b (1)", "c = d (2)"), ("e = f",)),  # two tokens on the first page
])
def test_cross_page_display_not_eligible(synth_two_col, p0, p1):
    off = two_page(synth_two_col, p0, p1, False)
    off_llm = run_rows(off, [])
    on = two_page(synth_two_col, p0, p1, True)
    on_llm = run_rows(on, [])
    assert on_llm.calls == off_llm.calls
    assert all(c["prompt_version"] == prompt.VERSION for c in on_llm.calls)
    assert [e.model_dump() for e in on.doc.equations] == \
        [e.model_dump() for e in off.doc.equations]
    assert on.doc.equations[0].number == "2"
    (d,) = codes(on, "equation_rows_cross_page")
    assert d.severity == "info" and "[0, 1]" in d.message
    assert not codes(off, "equation_rows_cross_page")


@pytest.mark.parametrize("vlm", ["(2)", "2", " ( 2 ) ", "[2]", "( 2)"])
def test_number_forms_confirm(synth_single, vlm):
    ctx = display3(synth_single, L123)
    run_rows(ctx, [rows(("a = b", "(1)"), ("c = d", vlm), ("e = f", "(3)"))])
    assert [e.number for e in ctx.doc.equations] == ["1", "2", "3"]


def test_inner_spaces_confirm(synth_single):
    ctx = display3(synth_single, (("a = b (12a)",), ("c = d (12b)",), ("e",)))
    run_rows(ctx, [rows(("a = b", "(12 a)"), ("c = d", "12 b"), ("e", None))])
    assert [e.number for e in ctx.doc.equations] == ["12a", "12b"]


BAD = r"\nabla_\theta J(\theta) = \mathbb{E}[r]"


def test_retry_keeps_better_attempt(synth_single):
    ctx = display3(synth_single, L123)
    llm = run_rows(ctx, [rows((BAD, "(3)")),
                         rows(("a = b", "(1)"), ("c = d", "(2)"), ("e = f", "(3)"))])
    assert [c["attempt"] for c in llm.calls] == [0, 1]
    assert llm.calls[0]["messages"] != llm.calls[1]["messages"]
    got = ctx.doc.equations
    assert [e.number for e in got] == ["1", "2", "3"] and all(e.validated for e in got)
    assert not codes(ctx, "equation_unvalidated")


@pytest.mark.parametrize("second", [{"rows": []}, rows((BAD, "(9)")), '{"rows": ['])
def test_unusable_retry_keeps_attempt_0(synth_single, second):
    ctx = display3(synth_single, L123)
    llm = run_rows(ctx, [rows((BAD, "(1)"), ("y", "(2)")), second])
    assert [c["attempt"] for c in llm.calls] == [0, 1]
    got = ctx.doc.equations
    assert [e.number for e in got] == ["1", "2"]
    assert [e.latex for e in got] == [eqs.clean_latex(BAD), "y"]
    assert not any(e.validated for e in got)
    assert len({e.validation_score for e in got}) == 1
    (d,) = codes(ctx, "equation_unvalidated")  # once per display
    assert "eq-001, eq-002" in d.message
    assert not codes(ctx, "equation_number_unconfirmed")  # the discarded answer's drop


def test_prefetch_plans_rows_request(synth_single):
    ctx = display3(synth_single, L123)
    answer = rows(("a = b", "(1)"), ("c = d", "(2)"), ("e = f", "(3)"))

    def fn(messages, **kw):
        return answer if kw["json_schema"] == prompt.rows_schema() else LATEX_ANSWER
    llm = FakeLLM(fn, max_concurrency=2)
    ctx.llm = llm
    try:
        eqs.run(ctx)
    finally:
        llm.close()
    assert [e.number for e in ctx.doc.equations] == ["1", "2", "3"]
    assert [c["prompt_version"] for c in llm.calls] == [prompt.ROWS_VERSION]


def test_verify_groups(synth_single):
    from test_equations import finish, run_eq, three
    ctx = three(synth_single, cont=True)
    run_eq(ctx, None)
    (e,) = ctx.doc.equations
    recs = [e.model_copy(update={"id": f"eq-00{i}", "group_id": "eq-001", "number": str(i)})
            for i in (1, 2, 3)]
    ctx.doc.equations = recs
    finish(ctx)
    assert not [d for d in ctx.doc.diagnostics if d.severity == "error"]
    from paperparse.verify import quality_summary
    assert quality_summary(ctx.doc)["equations_unvalidated"] == 1  # one display

    def errors(doc):
        return [d for d in verify(doc, ctx.atoms) if d.code == "equation_group_inconsistent"]
    assert not errors(ctx.doc)
    broken = ctx.doc.model_copy(deep=True)
    broken.equations[2].bbox = (0.0, 0.0, 1.0, 1.0)
    assert len(errors(broken)) == 1
    broken = ctx.doc.model_copy(deep=True)
    broken.equations[0].group_id = None  # first record does not carry the group id
    assert "first record is eq-002" in errors(broken)[0].message
    broken = ctx.doc.model_copy(deep=True)
    broken.equations.insert(1, Equation(**{**recs[0].model_dump(), "id": "eq-009",
                                           "group_id": None}))
    assert "not consecutive" in errors(broken)[0].message


def test_key_off_documents_have_no_group_id(synth_single):
    ctx = display3(synth_single, L123, rows=False)
    llm = run_rows(ctx, [])
    (e,) = ctx.doc.equations
    assert e.number == "3" and "group_id" not in e.model_dump_json()
    assert all(c["prompt_version"] == prompt.VERSION for c in llm.calls)
    assert "equations_rows" not in ctx.prompt_versions
