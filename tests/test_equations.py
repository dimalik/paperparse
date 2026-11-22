"""Unit tests for stage `equations` (PKG-21, DESIGN §23.3) — FakeLLM, no LLM server."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from paperparse.context import ParseContext
from paperparse.llm import CacheMiss, FakeLLM, LLMBadOutput, LLMUnavailable
from paperparse.llm.prompts import equations as prompt
from paperparse.pipeline import STAGES
from paperparse.stages import equations as eqs
from paperparse.stages import page_layout as pl
from test_page_layout import B, fresh, rule_answer, run_with

SRC = Path(__file__).resolve().parents[1] / "src" / "paperparse" / "stages" / "equations.py"
EQ = B(0, "b006")  # "E = mc2 (1)" on synth_single
GOOD = {"latex": "E = mc^2"}
UNRELATED = {"latex": r"\nabla_\theta J(\theta) = \mathbb{E}[r]"}
ATT_LATEX = r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(\frac{QK^{T}}{\sqrt{d_k}})V"
ATT_GLYPHS = "Attention(Q, K, V ) = softmax(QKT √dk )V"


# ---------------------------------------------------------------- helpers

def layout(pdf: Path, answers_roles: dict[int, dict], cont: dict[int, set] | None = None,
           **cfg) -> ParseContext:
    """Pipeline up to `page_layout` with a FakeLLM layout = rule layout + role overrides."""
    ctx = fresh(pdf, **cfg)
    cont = cont or {}
    answers = {p: rule_answer(ctx, p, roles=r, cont=cont.get(p, frozenset()))
               for p, r in answers_roles.items()}
    run_with(ctx, answers)
    return ctx


def single(synth_single, **cfg) -> ParseContext:
    return layout(synth_single[0], {0: {"b006": "equation"}}, **cfg)


def run_eq(ctx: ParseContext, responder) -> FakeLLM | None:
    ctx.llm = None if responder is None else FakeLLM(responder)
    eqs.run(ctx)
    return ctx.llm


def finish(ctx: ParseContext) -> None:
    """Run footnotes, flow and verify on `ctx` without an LLM (the stages that touch
    equation blocks' order and continuations, then the invariants)."""
    ctx.llm = None
    mods = dict(STAGES)
    for name in ("footnotes", "flow", "verify"):
        mods[name].run(ctx)


def diags(ctx: ParseContext, code: str | None = None, stage: str | None = None) -> list:
    return [d for d in ctx.doc.diagnostics
            if (code is None or d.code == code) and (stage is None or d.stage == stage)]


def texts(ctx: ParseContext) -> dict[str, str]:
    return {b.id: b.text for b in ctx.doc.blocks}


# ---------------------------------------------------------------- pure helpers

@pytest.mark.parametrize("text,expect", [
    ("E = mc2 (1)", ("E = mc2", "1")),
    ("a + b = c (12a)", ("a + b = c", "12a")),
    ("x = y ( A.3 )", ("x = y", "A.3")),
    ("f(x) = g(2.1) (4.2.1)", ("f(x) = g(2.1)", "4.2.1")),
    ("E = mc2", ("E = mc2", None)),
    ("y = f(x)", ("y = f(x)", None)),
])
def test_split_number(text, expect):
    assert eqs.split_number(text) == expect


def test_math_similarity_acceptance():
    assert eqs.math_similarity(r"E = mc^{2}", "E = mc2") >= 0.9
    assert eqs.math_similarity(ATT_LATEX, ATT_GLYPHS) >= 0.6
    assert eqs.math_similarity(r"\nabla_\theta J(\theta)=\mathbb{E}[r]", ATT_GLYPHS) < 0.4


def test_latex_glyph_table_and_operators():
    bag = eqs.latex_to_glyph_bag(
        r"\sum_{i} \alpha_i \log x \leq \int \infty \cdot \partial \nabla \times "
        r"\operatorname{KL} \text{if } \varepsilon \to \sqrt{2}")
    for ch in "∑α≤∫∞·∂∇×→√":
        assert bag[ch] == 1, ch
    for word in ("log", "KL", "if"):
        assert all(bag[c] >= 1 for c in word), word
    # commands outside the table contribute nothing, their arguments stay
    assert eqs.latex_to_glyph_bag(r"\frac{a}{b}\left(\mathbb{R}\right)") == Counter("abR")
    # variants fold together under NFKC; punctuation is dropped on both sides
    assert eqs.math_similarity(r"\epsilon + \phi", "ε + φ") == 1.0
    assert eqs.glyph_bag("f(x) = −x, 𝑥 ⋅ y") == Counter({"x": 3, "f": 1, "y": 1, "·": 1})
    assert eqs.math_similarity("", "x") == 0.0 and eqs.math_similarity("x", "") == 0.0


def test_latex_layout_arguments_contribute_nothing():
    # environment names, column specs, spacing, colours and labels are not shown glyphs
    latex = (r"\begin{aligned} O(1) \\ O(\log_k(n)) \end{aligned}"
             r"\begin{array}{cc} a & b \end{array}\hspace{2em}\textcolor{red}{x}\label{e1}")
    assert eqs.latex_to_glyph_bag(latex) == Counter("O1OlogknabX".replace("X", "x"))
    assert eqs.latex_to_glyph_bag(r"\begin{pmatrix}{z}\end{pmatrix}") == Counter("z")
    assert eqs.math_similarity(r"\begin{aligned}O(1) \\ O(n)\end{aligned}",
                               "O(1) O(n)") == 1.0


@pytest.mark.parametrize("raw", [
    "$$E=mc^2$$",
    "\\[E=mc^2\\]",
    "\\begin{equation}E=mc^2\\tag{1}\\end{equation}",
    "  $E=mc^2$ ",
    "\\(E=mc^2\\)",
    "\\begin{equation*}E=mc^2\\end{equation*}",
    "\\begin{align}E=mc^2 \\label{eq:x}\\end{align}",
    "E=mc^2 \\qquad (12a)",
    "$$\\[E=mc^2\\]$$",
])
def test_clean_latex(raw):
    assert eqs.clean_latex(raw) == "E=mc^2"


def test_clean_latex_keeps_content():
    assert eqs.clean_latex("y = f(1)") == "y = f(1)"  # an argument, not an equation number
    assert eqs.clean_latex(r"\begin{aligned} a &= b \\ c &= d \end{aligned}") == \
        r"\begin{aligned} a &= b \\ c &= d \end{aligned}"


def test_prompt_module():
    assert prompt.VERSION == "equations/v2" and prompt.max_tokens == 800
    s = prompt.schema()
    assert s["properties"] == {"latex": {"type": "string"}}
    assert s["required"] == ["latex"] and s["additionalProperties"] is False
    msgs = prompt.build_messages(b"\x89PNG")
    assert msgs[0] == {"role": "system", "content": prompt.SYSTEM}
    kinds = [p["type"] for p in msgs[1]["content"]]
    assert kinds == ["image_url", "text"]
    retry = prompt.build_messages(b"\x89PNG", retry=True)
    assert retry[0] == msgs[0] and retry[1] != msgs[1]


# ---------------------------------------------------------------- grouping

def three(synth_single, cont: bool) -> ParseContext:
    roles = {"b005": "equation", "b006": "equation", "b007": "equation"}
    return layout(synth_single[0], {0: roles}, {0: {"b006", "b007"}} if cont else None)


def test_grouping_with_cont(synth_single):
    ctx = three(synth_single, cont=True)
    ids = [B(0, s) for s in ("b005", "b006", "b007")]
    before = texts(ctx)
    run_eq(ctx, None)
    (eq,) = ctx.doc.equations
    blocks = [ctx.doc.block(i) for i in ids]
    assert eq.id == "eq-001" and eq.block_id == ids[0] and eq.page == 0
    assert eq.glyphs == " ".join(b.text for b in blocks)
    assert [b.continues_to for b in blocks] == [ids[1], ids[2], None]
    assert eq.bbox == (min(b.bbox[0] for b in blocks), min(b.bbox[1] for b in blocks),
                       max(b.bbox[2] for b in blocks), max(b.bbox[3] for b in blocks))
    assert texts(ctx) == before
    finish(ctx)
    assert not diags(ctx, "derived_text_mismatch") and not diags(ctx, "continuation_invalid")
    assert not [d for d in ctx.doc.diagnostics if d.severity == "error"]


def test_grouping_without_cont(synth_single):
    ctx = three(synth_single, cont=False)
    run_eq(ctx, None)
    got = ctx.doc.equations
    assert [e.id for e in got] == ["eq-001", "eq-002", "eq-003"]
    assert [e.block_id for e in got] == [B(0, s) for s in ("b005", "b006", "b007")]
    assert [e.number for e in got] == [None, "1", None]
    assert all(ctx.doc.block(e.block_id).continues_to is None for e in got)


def test_grouping_across_pages(synth_two_col):
    pdf = synth_two_col[0]
    ctx = layout(pdf, {0: {"b013": "equation"}, 1: {"b002": "equation", "b003": "equation"}},
                 {1: {"b002"}})
    groups = eqs.equation_groups(ctx)
    assert [[b.id for b in g] for g in groups] == [[B(0, "b013"), B(1, "b002")],
                                                  [B(1, "b003")]]
    run_eq(ctx, None)
    e1 = ctx.doc.equations[0]
    assert e1.page == 0 and e1.bbox == ctx.doc.block(B(0, "b013")).bbox  # page-0 part only
    assert ctx.doc.block(B(0, "b013")).continues_to == B(1, "b002")
    finish(ctx)
    assert not [d for d in ctx.doc.diagnostics if d.severity == "error"]


def test_cont_without_previous_equation_starts_group(synth_two_col):
    # the first equation block of page 1 has `cont`, but page 0 has no equation
    ctx = layout(synth_two_col[0], {1: {"b002": "equation", "b003": "equation"}},
                 {1: {"b003"}})
    ctx.cont[B(1, "b002")] = True
    groups = eqs.equation_groups(ctx)
    assert [[b.id for b in g] for g in groups] == [[B(1, "b002"), B(1, "b003")]]


# ---------------------------------------------------------------- LLM paths (synth_single)

def test_single_validated(synth_single):
    ctx = single(synth_single)
    before = texts(ctx)
    llm = run_eq(ctx, [GOOD])
    (eq,) = ctx.doc.equations
    assert (eq.id, eq.block_id, eq.number, eq.page) == ("eq-001", EQ, "1", 0)
    assert eq.glyphs == "E = mc2 (1)"
    assert eq.latex == "E = mc^2" and eq.latex_source == "vlm" and eq.validated
    assert eq.validation_score == 1.0
    (call,) = llm.calls
    assert call["stage"] == "equations" and call["prompt_version"] == "equations/v2"
    assert call["think"] is False and call["temperature"] == 0.0 and call["attempt"] == 0
    assert call["max_tokens"] == 800 and call["json_schema"] == prompt.schema()
    assert call["messages"][1]["content"][0]["image_url"]["url"].startswith(
        "data:image/png;base64,")
    assert ctx.prompt_versions["equations"] == "equations/v2"
    assert ctx.stage_methods["equations"] == "vlm"
    assert not diags(ctx, stage="equations")
    assert texts(ctx) == before
    assert llm.stats["equations"]["calls"] == 1


def test_retry_keeps_better_answer(synth_single):
    ctx = single(synth_single)
    llm = run_eq(ctx, [UNRELATED, GOOD])
    (eq,) = ctx.doc.equations
    assert [c["attempt"] for c in llm.calls] == [0, 1]
    assert llm.calls[0]["messages"] != llm.calls[1]["messages"]  # not a byte-identical re-ask
    assert eq.latex == "E = mc^2" and eq.validated
    assert not diags(ctx, "equation_unvalidated")


def test_unrelated_twice_flagged(synth_single):
    ctx = single(synth_single)
    llm = run_eq(ctx, [UNRELATED, UNRELATED])
    (eq,) = ctx.doc.equations
    assert len(llm.calls) == 2
    assert eq.latex == eqs.clean_latex(UNRELATED["latex"]) and eq.latex_source == "vlm"
    assert eq.validated is False and eq.validation_score < 0.6
    (d,) = diags(ctx, "equation_unvalidated")
    assert d.severity == "warn" and d.block_id == EQ


def test_retry_disabled(synth_single):
    ctx = single(synth_single, equations={"retry": False})
    llm = run_eq(ctx, [UNRELATED])
    assert len(llm.calls) == 1 and ctx.doc.equations[0].validated is False


def test_min_validation_knob(synth_single):
    ctx = single(synth_single, equations={"min_validation": 0.0})
    llm = run_eq(ctx, [UNRELATED])
    assert len(llm.calls) == 1 and ctx.doc.equations[0].validated is True


@pytest.mark.parametrize("err", [LLMBadOutput("truncated"), CacheMiss("no entry")])
def test_bad_output(synth_single, err):
    ctx = single(synth_single)
    llm = run_eq(ctx, [err])
    (eq,) = ctx.doc.equations
    assert len(llm.calls) == 1
    assert eq.latex is None and eq.latex_source is None and eq.validation_score is None
    assert not eq.validated and eq.number == "1"
    assert [d.code for d in diags(ctx, stage="equations")] == ["equation_latex_failed"]


def test_bad_output_on_retry_keeps_first(synth_single):
    ctx = single(synth_single)
    run_eq(ctx, [UNRELATED, LLMBadOutput("x")])
    eq = ctx.doc.equations[0]
    assert eq.latex is not None and eq.validated is False


def test_unavailable_stops_calling(synth_single):
    ctx = three(synth_single, cont=False)
    llm = run_eq(ctx, [LLMUnavailable("down")])
    assert len(llm.calls) == 1
    assert len(ctx.doc.equations) == 3
    assert all(e.latex is None and e.latex_source is None for e in ctx.doc.equations)
    (d,) = diags(ctx, stage="equations")
    assert d.code == "equations_llm_unavailable" and d.severity == "warn"
    assert ctx.stage_methods["equations"] == "rules"


def test_no_llm(synth_single):
    ctx = single(synth_single)
    before = texts(ctx)
    run_eq(ctx, None)
    (eq,) = ctx.doc.equations
    assert eq.latex is None and eq.latex_source is None and eq.validation_score is None
    assert eq.number == "1" and eq.glyphs == "E = mc2 (1)" and not eq.validated
    assert not [d for d in diags(ctx, stage="equations") if d.severity != "info"]
    assert ctx.stage_methods["equations"] == "rules"
    assert "equations" not in ctx.prompt_versions
    assert texts(ctx) == before


def test_no_equations_no_calls(synth_single):
    ctx = fresh(synth_single[0])
    pl.run(ctx)  # no LLM: rule roles, no equation on synth_single
    llm = FakeLLM([])
    ctx.llm = llm
    eqs.run(ctx)
    assert ctx.doc.equations == [] and llm.calls == []


# ---------------------------------------------------------------- verification

def test_verify_clean_with_latex(synth_single):
    ctx = single(synth_single)
    before = texts(ctx)
    run_eq(ctx, [GOOD])
    finish(ctx)
    for code in ("generated_text_unlabelled", "derived_text_mismatch", "text_mismatch",
                 "continuation_invalid", "dangling_id"):
        assert not diags(ctx, code), code
    assert texts(ctx) == before
    assert ctx.doc.block(EQ).order is not None  # the equation stays in the reading flow


def test_i8_fires_on_unlabelled_latex(synth_single):
    from paperparse.verify import verify

    ctx = single(synth_single)
    run_eq(ctx, [GOOD])
    finish(ctx)
    ctx.doc.equations[0].latex_source = None
    assert any(d.code == "generated_text_unlabelled" for d in verify(ctx.doc, ctx.atoms))


def test_no_paper_specific_strings_in_stage():
    from test_no_paper_specific import forbidden_strings

    for path in (SRC, Path(prompt.__file__)):
        text = path.read_text(encoding="utf-8").casefold()
        assert not [s for s in forbidden_strings() if s in text], path


# ---------------------------------------------------------------- VLM-role-only LaTeX

def mixed(synth_two_col) -> ParseContext:
    """Page 0: VLM layout with a VLM `equation` role; page 1: layout fell back to rules
    and carries two rule-only `equation` guesses."""
    ctx = fresh(synth_two_col[0], equations={"retry": False})
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b013": "equation"}),
                   1: LLMBadOutput("bad")})
    assert ctx.doc.block(B(0, "b013")).role_source == "vlm"
    assert ctx.doc.pages[0].layout_source != "rules"
    assert ctx.doc.pages[1].layout_source == "rules"
    for s in ("b002", "b005"):  # rule-prior guesses, as the rule layer would set them
        b = ctx.doc.block(B(1, s))
        b.role, b.role_source = "equation", "rules"
    return ctx


def test_vlm_role_detection(synth_two_col):
    ctx = mixed(synth_two_col)
    groups = eqs.equation_groups(ctx)
    assert [[b.id for b in g] for g in groups] == [[B(0, "b013")], [B(1, "b002")],
                                                  [B(1, "b005")]]
    assert [eqs.vlm_role(g) for g in groups] == [True, False, False]


def test_mixed_document_only_vlm_role_equations_called(synth_two_col):
    ctx = mixed(synth_two_col)
    llm = run_eq(ctx, lambda messages, **kw: GOOD)
    assert len(llm.calls) == 1
    e1, e2, e3 = ctx.doc.equations
    assert e1.block_id == B(0, "b013") and e1.latex == "E = mc^2" and e1.latex_source == "vlm"
    for e, s in ((e2, "b002"), (e3, "b005")):
        assert e.block_id == B(1, s) and e.page == 1
        assert e.glyphs == ctx.doc.block(B(1, s)).text
        assert e.latex is None and e.latex_source is None and e.validation_score is None
        assert not e.validated
    eq_diags = diags(ctx, stage="equations")
    (skip,) = [d for d in eq_diags if d.code == "equation_latex_skipped_rule_role"]
    assert skip.severity == "info" and skip.page == 1 and skip.message.startswith("2 ")
    assert not [d for d in eq_diags if d.severity != "info"
                and d.block_id in (e2.block_id, e3.block_id)]
    assert ctx.stage_methods["equations"] == "vlm"


def test_rule_only_equations_make_no_calls(synth_two_col):
    ctx = mixed(synth_two_col)
    ctx.doc.block(B(0, "b013")).role_source = "rules"  # e.g. rules won under hybrid
    llm = run_eq(ctx, [])
    assert llm.calls == []
    assert len(ctx.doc.equations) == 3
    assert all(e.latex is None and e.glyphs for e in ctx.doc.equations)
    skips = diags(ctx, "equation_latex_skipped_rule_role")
    assert [(d.page, d.severity) for d in skips] == [(0, "info"), (1, "info")]
    assert not [d for d in diags(ctx, stage="equations") if d.severity != "info"]
