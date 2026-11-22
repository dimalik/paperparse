"""Unit tests for the insights stage (PKG-20261116-27). FakeLLM only; no server needed."""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from paperparse import verify as V
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.llm import FakeLLM, LLMBadOutput, LLMUnavailable
from paperparse.llm.prompts import insights as P
from paperparse.llm.schema_check import validate
from paperparse.model import (
    Block, Cell, Document, Evidence, FontSummary, PipelineInfo, Provenance, Resource,
    ResultClaim, Section, SourceInfo, Table,
)
from paperparse.pipeline import parse
from paperparse.stages import insights as S

ABSTRACT = "We propose a sparse widget model. It improves BLEU to 29.1 on the toy set."
INTRO_A = "Widgets are common in practice. We show that pruning helps a lot and gener-"
INTRO_B = "alizes across many settings with little extra cost."
RESULTS = "Our model reaches 29.1 BLEU in 2019 runs, compared to 27.3 for the baseline."
RELATED = "Earlier work studied dense widgets at length. " * 20
APPENDIX = "Further derivations of the widget bound are given here in full detail. " * 30
REF = "[1] A. Person. An old paper on widgets. 2001."
HEADER = "Preprint under review header"
CAPTION = "Table 1: Main results on the toy set."


def _block(bid: str, text: str, role: str = "paragraph", order: int | None = None,
           **kw) -> Block:
    return Block(
        id=bid, page=int(bid[1:4]), bbox=(10.0, 20.0, 300.0, 40.0), role=role,
        text=text, raw_lines=[text], line_ids=[], line_starts=[0],
        font=FontSummary(name="Times", size=10.0, bold=False, italic=False),
        provenance=Provenance(source="text_layer"), order=order, **kw,
    )


def _section(sid: str, kind: str, title: str, ids: list[str], heading: str | None = None,
             parent: str | None = None, number: str | None = None) -> Section:
    return Section(id=sid, level=1 if parent is None else 2, number=number, title=title,
                   kind=kind, heading_block_id=heading,
                   heading_block_ids=[heading] if heading is not None else [],
                   block_ids=ids, children=[],
                   parent=parent, page_start=0, toc_match=None)


def make_doc() -> Document:
    d = Document.empty(
        SourceInfo(path="x.pdf", sha256="ab" * 32, n_pages=3, pdf_metadata={},
                   has_text_layer=True),
        PipelineInfo(version="0", model_tag=None, config_hash="0" * 16, prompt_versions={},
                     stage_methods={}, llm_stats={}))
    blocks = [
        _block("p000-b000", "A Study of Sparse Widgets", "title", 0, section_id="sec-0001"),
        _block("p000-b001", ABSTRACT, "abstract", 1, section_id="sec-0002"),
        _block("p000-b002", "1 Introduction", "heading", 2, section_id="sec-0003"),
        _block("p000-b003", INTRO_A, "paragraph", 3, section_id="sec-0003",
               continues_to="p001-b000"),
        _block("p000-b004", HEADER, "page_header", None),
        _block("p001-b000", INTRO_B, "paragraph", 4, section_id="sec-0003"),
        _block("p001-b001", CAPTION, "table_caption", None, float_anchor="p001-b000"),
        _block("p001-b002", "2 Related Work", "heading", 5, section_id="sec-0004"),
        _block("p001-b003", RELATED, "paragraph", 6, section_id="sec-0004"),
        _block("p001-b004", "3 Results", "heading", 7, section_id="sec-0005"),
        _block("p001-b005", RESULTS, "paragraph", 8, section_id="sec-0005"),
        _block("p002-b000", "References", "heading", 9, section_id="sec-0006"),
        _block("p002-b001", REF, "reference_entry", 10, section_id="sec-0006"),
        _block("p002-b002", "A Proofs", "heading", 11, section_id="sec-0007"),
        _block("p002-b003", APPENDIX, "paragraph", 12, section_id="sec-0007"),
    ]
    d.blocks = blocks
    d.sections = [
        _section("sec-0001", "front", "", ["p000-b000"]),
        _section("sec-0002", "abstract", "", ["p000-b001"]),
        _section("sec-0003", "body", "Introduction", ["p000-b002", "p000-b003", "p001-b000"],
                 "p000-b002", number="1"),
        _section("sec-0004", "body", "Related Work", ["p001-b002", "p001-b003"], "p001-b002",
                 number="2"),
        _section("sec-0005", "body", "Results", ["p001-b004", "p001-b005"], "p001-b004",
                 number="3"),
        _section("sec-0006", "references", "References", ["p002-b000", "p002-b001"],
                 "p002-b000"),
        _section("sec-0007", "appendix", "Proofs", ["p002-b002", "p002-b003"], "p002-b002",
                 number="A"),
    ]
    cells = [Cell(r=0, c=0, text="Model", bbox=None, is_header=True),
             Cell(r=0, c=1, text="BLEU", bbox=None, is_header=True),
             Cell(r=1, c=0, text="Ours", bbox=None), Cell(r=1, c=1, text="29.1", bbox=None),
             Cell(r=2, c=0, text="Base", bbox=None), Cell(r=2, c=1, text="27.3", bbox=None)]
    d.tables = [Table(id="tbl-01", label="Table 1", number="1", page=1, bbox=(0, 0, 1, 1),
                      caption_block_ids=["p001-b001"], caption_text=CAPTION,
                      body_block_ids=[], n_rows=3, n_cols=2, header_rows=1, cells=cells,
                      structure_source="vlm")]
    d.resources = [
        Resource(kind="code_repo", url="https://github.com/example/widgets", host="github.com",
                 block_ids=["p000-b003"], in_footnote=False, own=None),
        Resource(kind="code_repo", url="https://github.com/other/lib", host="github.com",
                 block_ids=["p001-b003"], in_footnote=False, own=None),
        Resource(kind="dataset", url="https://data.example.org/toy", host="data.example.org",
                 block_ids=["p001-b003"], in_footnote=False, own=None),
    ]
    return d


def claim(stmt: str, *ev: tuple[str, str]) -> dict:
    return {"statement": stmt, "evidence": [{"id": i, "quote": q} for i, q in ev]}


def result(stmt: str, *ev: tuple[str, str], value: str | None = None) -> dict:
    return {**claim(stmt, *ev), "metric": "BLEU", "value": value, "dataset": "toy set",
            "baseline": None}


def answer(**over) -> dict:
    a = {
        "tldr": claim("A sparse widget model.", ("b:p000-b001", "We propose a sparse widget model.")),
        "problem": claim("Widgets are common.", ("b:p000-b003", "Widgets are common in practice.")),
        "contributions": [claim("Pruning helps.", ("b:p000-b003", "pruning helps a lot"))],
        "methods": [],
        "results": [result("BLEU improves to 29.1.", ("b:p001-b005", "reaches 29.1 BLEU"),
                           value="29.1")],
        "limitations": [],
        "datasets": ["toy set", "Imaginary Corpus"],
        "own_code_urls": [],
    }
    a.update(over)
    return a


def make_ctx(llm, **cfg) -> ParseContext:
    ctx = ParseContext(pdf_path=Path("x.pdf"), config=Config(**cfg), llm=llm)
    ctx.doc = make_doc()
    return ctx


def check_verify(doc: Document) -> list:
    """Diagnostics of the verify checks that look at insights (I6, I7, I8, I9)."""
    out = V._Out()
    V._check_ids(doc, out)
    V._check_spans(doc, out)
    V._check_generated(doc, out)
    V._check_derived(doc, SimpleNamespace(pages=[]), set(), out)
    return out.items


# ---------------------------------------------------------------- render_paper_text

def test_render_ids_once_no_refs_no_furniture():
    doc = make_doc()
    text, stats = S.render_paper_text(doc, 100000)
    flow_heads = [b for b in doc.flow_blocks()
                  if b.role not in ("heading", "reference_entry") and b.id != "p001-b000"]
    for b in flow_heads:
        assert text.count(f"[b:{b.id}]") == 1
    assert "p001-b000" not in text               # continuation tail is under its head id
    assert "[b:p000-b003] " + INTRO_A[:-1] + INTRO_B in text   # chain joined (dehyphenated)
    assert REF not in text and "p002-b001" not in text
    assert HEADER not in text
    assert "## 1 Introduction" in text and "## A Proofs" in text
    assert stats["dropped_sections"] == [] and stats["est_tokens"] <= 100000
    assert stats["est_tokens"] == math.ceil(len(text) / 3.2)


def test_render_caption_and_table_after_anchor():
    text, _ = S.render_paper_text(make_doc(), 100000)
    i_para = text.index("[b:p000-b003]")
    i_cap = text.index("[b:p001-b001] (caption) " + CAPTION)
    i_tab = text.index("[t:tbl-01] Table 1")
    i_next = text.index("## 2 Related Work")
    assert i_para < i_cap < i_tab < i_next
    assert "| Model | BLEU |\n| Ours | 29.1 |\n| Base | 27.3 |" in text


def test_truncation_drops_appendix_first():
    doc = make_doc()
    full, _ = S.render_paper_text(doc, 100000)
    budget = int((len(full) - len(APPENDIX) + 50) / 3.2)
    text, stats = S.render_paper_text(doc, budget)
    assert stats["dropped_sections"] == ["sec-0007"]
    assert stats["est_tokens"] <= budget
    assert APPENDIX[:40] not in text and "## A Proofs" in text   # heading kept
    assert RELATED[:40] in text and CAPTION in text


def test_truncation_then_non_kept_body_sections():
    doc = make_doc()
    full, _ = S.render_paper_text(doc, 100000)
    budget = int((len(full) - len(APPENDIX) - len(RELATED) + 50) / 3.2)
    text, stats = S.render_paper_text(doc, budget)
    assert stats["dropped_sections"] == ["sec-0007", "sec-0004"]
    assert stats["est_tokens"] <= budget
    assert RESULTS in text and ABSTRACT in text and "## 2 Related Work" in text
    assert CAPTION in text and "[t:tbl-01]" in text   # caption and results-side table kept


def test_truncation_last_resort_keeps_headings_and_captions():
    doc = make_doc()
    text, stats = S.render_paper_text(doc, 120)
    assert stats["est_tokens"] <= 120
    assert stats["dropped_entries"] >= 1
    assert "## 3 Results" in text and CAPTION in text


# ---------------------------------------------------------------- check_claim

def test_fully_supported_claim_slice_equals_quote():
    doc = make_doc()
    c = S.check_claim(doc, claim("x", ("b:p000-b001", "we propose a sparse widget model")))
    (e,) = c.evidence
    assert e.grounded and c.supported and c.provenance == "llm_generated"
    assert e.block_id == "p000-b001" and e.table_id is None
    assert doc.block(e.block_id).text[e.start:e.end] == e.quote == "We propose a sparse widget model"


def test_paraphrased_quote_is_ungrounded():
    doc = make_doc()
    q = "the authors suggest a thin gadget approach"
    c = S.check_claim(doc, claim("x", ("b:p000-b001", q)))
    (e,) = c.evidence
    assert not e.grounded and not c.supported
    assert e.quote == q and e.start is None and e.end is None and e.block_id == "p000-b001"


@pytest.mark.parametrize("rid", ["b:p999-b999", "t:tbl-99", "", "x:p000-b001", "fig-01"])
def test_unknown_evidence_id(rid):
    c = S.check_claim(make_doc(), claim("x", (rid, "We propose a sparse widget model.")))
    (e,) = c.evidence
    assert not e.grounded and not c.supported
    assert e.block_id is None and e.table_id is None


def test_cross_block_quote_split_per_block():
    doc = make_doc()
    c = S.check_claim(doc, claim("x", ("b:p000-b003", "pruning helps a lot and generalizes across many settings")))
    assert c.supported and len(c.evidence) == 2
    for e in c.evidence:
        assert e.grounded and doc.block(e.block_id).text[e.start:e.end] == e.quote
    assert [e.block_id for e in c.evidence] == ["p000-b003", "p001-b000"]


def test_table_evidence():
    doc = make_doc()
    c = S.check_claim(doc, claim("x", ("t:tbl-01", "Ours | 29.1"), ("t:tbl-01", "Main results")))
    a, b = c.evidence
    assert a.grounded and a.table_id == "tbl-01" and a.block_id is None
    assert a.quote == "Ours 29.1" and a.start is None
    assert b.grounded and b.quote == "Main results"
    doc.insights = S.Insights(tldr=c)
    assert check_verify(doc) == []


def test_table_evidence_ungrounded():
    c = S.check_claim(make_doc(), claim("x", ("t:tbl-01", "Ours 35.0")))
    (e,) = c.evidence
    assert not e.grounded and e.table_id == "tbl-01" and e.quote == "Ours 35.0"


# ---------------------------------------------------------------- numbers

def _rc(doc, raw) -> ResultClaim:
    return S._result_claim(doc, raw, None)


def test_numbers_supported_vs_unsupported():
    doc = make_doc()
    ok = _rc(doc, result("improves BLEU to 29.1", ("b:p001-b005", "reaches 29.1 BLEU")))
    bad = _rc(doc, result("improves BLEU to 31.5", ("b:p001-b005", "reaches 29.1 BLEU")))
    assert ok.supported and ok.numbers_supported
    assert bad.supported and not bad.numbers_supported
    val = _rc(doc, result("improves BLEU", ("b:p001-b005", "reaches 29.1 BLEU"), value="31.5"))
    assert not val.numbers_supported


def test_numbers_years_percent_and_ungrounded_evidence():
    ev = Evidence(block_id="b", table_id=None, quote="up 12.5% in 2020 at 3 sites",
                  start=0, end=1, grounded=True)
    bad_ev = ev.model_copy(update={"grounded": False})
    mk = lambda s, e: ResultClaim(statement=s, evidence=[e], supported=e.grounded,  # noqa: E731
                                  provenance="llm_generated", metric=None, value=None,
                                  dataset=None, baseline=None, numbers_supported=False)
    assert S.check_numbers(mk("12.5% better in 2021 across 3 sites", ev))   # year ignored
    assert S.check_numbers(mk("12.5 better", ev))
    assert not S.check_numbers(mk("12.5 better", bad_ev))   # only grounded evidence counts
    assert not S.check_numbers(mk("12 better", ev))          # 12 is not the token 12.5
    assert S.check_numbers(mk("no numbers here", bad_ev))


# ---------------------------------------------------------------- run

def test_no_llm_only_skipped_diagnostic():
    ctx = make_ctx(None)
    S.run(ctx)
    assert ctx.doc.insights is None
    assert [(d.severity, d.code) for d in ctx.doc.diagnostics] == [("info", "insights_skipped")]
    assert ctx.stage_methods["insights"] == "skipped"


def test_run_builds_insights_and_call_parameters():
    fake = FakeLLM([answer(
        contributions=[claim("Pruning helps.", ("b:p000-b003", "pruning helps a lot")),
                       claim("Invented.", ("b:p000-b003", "this sentence is not in the paper"))],
        results=[result("improves BLEU to 29.1", ("b:p001-b005", "reaches 29.1 BLEU")),
                 result("improves BLEU to 31.5", ("b:p001-b005", "reaches 29.1 BLEU"))],
    )])
    ctx = make_ctx(fake, insights={"think": False})
    S.run(ctx)
    (call,) = fake.calls
    assert call["stage"] == "insights" and call["temperature"] == 0.2
    assert call["think"] is False and call["attempt"] == 0
    assert call["max_tokens"] == P.max_tokens and call["prompt_version"] == P.VERSION
    assert "[b:p001-b005] " + RESULTS in call["messages"][1]["content"]
    ins = ctx.doc.insights
    assert ctx.stage_methods["insights"] == "llm"
    assert ctx.prompt_versions["insights"] == "insights/v1"
    assert ins.tldr.supported and ins.problem.supported
    assert [c.supported for c in ins.contributions] == [True, False]
    assert [r.numbers_supported for r in ins.results] == [True, False]
    assert ins.datasets == ["toy set"]
    diags = [(d.severity, d.code, d.message) for d in ctx.doc.diagnostics]
    assert ("warn", "insight_unsupported", "Invented.") in diags
    assert ("warn", "insight_number_unsupported", "improves BLEU to 31.5") in diags
    assert sum(d[1] == "insight_unsupported" for d in diags) == 1
    assert check_verify(ctx.doc) == []


def test_think_follows_config():
    fake = FakeLLM([answer()])
    S.run(make_ctx(fake))
    assert fake.calls[0]["think"] is False  # default (config.InsightsConfig)
    fake = FakeLLM([answer()])
    S.run(make_ctx(fake, insights={"think": True}))
    assert fake.calls[0]["think"] is True


def test_unsupported_message_truncated_to_80():
    long = "word " * 40
    fake = FakeLLM([answer(methods=[claim(long, ("b:p000-b001", "nowhere to be found here"))])])
    ctx = make_ctx(fake)
    S.run(ctx)
    (d,) = [d for d in ctx.doc.diagnostics if d.code == "insight_unsupported"]
    assert d.message == long.strip()[:80]


def test_own_code_present():
    fake = FakeLLM([answer(own_code_urls=["github.com/example/widgets/"])])
    ctx = make_ctx(fake)
    S.run(ctx)
    res = {r.url: r.own for r in ctx.doc.resources}
    assert ctx.doc.insights.own_code == ["https://github.com/example/widgets"]
    assert res == {"https://github.com/example/widgets": True,
                   "https://github.com/other/lib": False,
                   "https://data.example.org/toy": None}


def test_own_code_absent():
    fake = FakeLLM([answer(own_code_urls=["https://github.com/someone/else"])])
    ctx = make_ctx(fake)
    S.run(ctx)
    assert ctx.doc.insights.own_code == []
    assert [r.own for r in ctx.doc.resources] == [False, False, None]


def test_bad_output_then_retry_succeeds():
    fake = FakeLLM([LLMBadOutput("truncated"), answer()])
    ctx = make_ctx(fake, insights={"think": True})
    S.run(ctx)
    assert [(c["think"], c["attempt"]) for c in fake.calls] == [(True, 0), (False, 1)]
    assert ctx.doc.insights is not None and ctx.stage_methods["insights"] == "llm"
    assert not any(d.code == "insights_failed" for d in ctx.doc.diagnostics)


def test_bad_output_twice_fails():
    fake = FakeLLM([LLMBadOutput("a"), LLMBadOutput("b")])
    ctx = make_ctx(fake)
    S.run(ctx)
    assert ctx.doc.insights is None and ctx.stage_methods["insights"] == "fallback"
    assert [(d.severity, d.code) for d in ctx.doc.diagnostics] == [("warn", "insights_failed")]


def test_schema_invalid_answer_retried():
    bad = answer()
    del bad["datasets"]
    fake = FakeLLM([bad, answer()])     # FakeLLM validates -> LLMBadOutput -> retry
    ctx = make_ctx(fake)
    S.run(ctx)
    assert len(fake.calls) == 2 and ctx.doc.insights is not None


def test_unavailable_falls_back_without_retry():
    fake = FakeLLM([LLMUnavailable("down")])
    ctx = make_ctx(fake)
    S.run(ctx)
    assert len(fake.calls) == 1 and ctx.doc.insights is None
    assert ctx.stage_methods["insights"] == "fallback"


def test_limits_applied():
    many = [claim(f"c{i}", ("b:p000-b001", "sparse widget model")) for i in range(9)]
    fake = FakeLLM([answer(contributions=many, limitations=many)], validate=False)
    ctx = make_ctx(fake)
    S.run(ctx)
    assert len(ctx.doc.insights.contributions) == P.MAX_CONTRIBUTIONS
    assert len(ctx.doc.insights.limitations) == P.MAX_LIMITATIONS


# ---------------------------------------------------------------- prompt module

def test_prompt_module():
    msgs = P.build_messages("[b:p000-b001] text")
    assert msgs[0] == {"role": "system", "content": P.SYSTEM}
    assert msgs[1]["role"] == "user" and "[b:p000-b001] text" in msgs[1]["content"]
    assert P.VERSION == "insights/v1" and P.max_tokens == 6000
    sch = P.schema()
    assert set(sch["required"]) == {"tldr", "problem", "contributions", "methods", "results",
                                    "limitations", "datasets", "own_code_urls"}
    assert validate(answer(), sch) == []
    assert validate({**answer(), "tldr": None}, sch) != []
    r = sch["properties"]["results"]["items"]
    assert set(r["required"]) >= {"metric", "value", "dataset", "baseline"}
    for word in ("verbatim", "25 words", "not reviewing"):
        assert word in P.SYSTEM


# ---------------------------------------------------------------- end to end (synth PDF)

def test_pipeline_synth_fake_llm_verifies_clean(synth_two_col):
    def responder(messages, **kw):
        assert kw["stage"] == "insights"
        text = messages[1]["content"]
        m = re.search(r"\[b:(p\d{3}-b\d{3})\] ((?:\S+ ){6})", text)
        assert m
        bid, quote = m.group(1), m.group(2).strip()
        return answer(tldr=claim("t", (f"b:{bid}", quote)),
                      problem=claim("p", (f"b:{bid}", "not in this document at all")),
                      contributions=[], results=[], datasets=[])

    fake = FakeLLM(responder)
    # only insights talks to the (fake) LLM; the other LLM stages are skipped
    other_llm = ["page_layout", "tables", "equations", "references", "citations", "metadata"]
    doc = parse(synth_two_col[0], Config(stages={"skip": other_llm}), llm=fake)
    assert len(fake.calls) == 1
    assert doc.insights is not None and doc.insights.tldr.supported
    assert not doc.insights.problem.supported
    assert doc.pipeline.stage_methods["insights"] == "llm"
    assert doc.pipeline.llm_stats["insights"]["calls"] == 1
    bad = {"dangling_id", "span_mismatch", "derived_text_mismatch",
           "generated_text_unlabelled"}
    assert not [d for d in doc.diagnostics if d.code in bad]


# ---------------------------------------------------------------- PKG-72 slot budget, back-off

from paperparse.llm import LLMContextOverflow  # noqa: E402

OVERFLOW = "context overflow (HTTP 400 from /v1/chat/completions): prompt_tokens=40000"


def _with_slot(fake: FakeLLM, n_ctx_slot):
    fake.server_info = lambda: {"total_slots": 2, "n_ctx_slot": n_ctx_slot}
    return fake


def _n_ctx_for(cap: int) -> int:
    """The slot context whose slot cap is `cap`."""
    return cap - S._slot_cap(0)


def _codes(ctx) -> list[str]:
    return [d.code for d in ctx.doc.diagnostics]


class _NoServerInfo:
    """An LLM without `server_info` (delegates chat to a FakeLLM)."""

    def __init__(self, fake: FakeLLM) -> None:
        self.fake = fake

    def chat(self, messages, **kw):
        return self.fake.chat(messages, **kw)


def test_slot_cap_formula():
    overhead = math.ceil(sum(len(m["content"]) for m in P.build_messages("")) / 3.2)
    assert S._slot_cap(33792) == 33792 - P.max_tokens - overhead - S.SLOT_MARGIN_TOKENS
    assert (S.SLOT_MARGIN_TOKENS, S.SHRINK, S.MAX_SHRINKS) == (512, 0.8, 2)


@pytest.mark.parametrize("llm", ["none", "no_method"])
def test_no_slot_info_request_identical_to_config_cap(llm):
    doc = make_doc()
    full, _ = S.render_paper_text(doc, 45000)
    fake = FakeLLM([answer()])
    S.run(make_ctx(_with_slot(fake, None) if llm == "none" else _NoServerInfo(fake)))
    (call,) = fake.calls
    assert call["messages"] == P.build_messages(full)


def test_slot_cap_above_document_no_diagnostic_identical_request():
    doc = make_doc()
    full, st = S.render_paper_text(doc, 45000)
    fake = _with_slot(FakeLLM([answer()]), _n_ctx_for(st["est_tokens"] + 1))
    ctx = make_ctx(fake)
    S.run(ctx)
    (call,) = fake.calls
    assert call["messages"] == P.build_messages(full)
    assert "insights_slot_budget" not in _codes(ctx)
    assert "insights_input_truncated" not in _codes(ctx)


def test_slot_cap_below_config_cap_truncates_and_reports():
    doc = make_doc()
    full, _ = S.render_paper_text(doc, 100000)
    budget = int((len(full) - len(APPENDIX) + 50) / 3.2)
    fake = _with_slot(FakeLLM([answer()]), _n_ctx_for(budget))
    ctx = make_ctx(fake)
    S.run(ctx)
    (call,) = fake.calls
    want, st = S.render_paper_text(doc, budget)
    assert call["messages"] == P.build_messages(want) and st["dropped_sections"] == ["sec-0007"]
    (d,) = [d for d in ctx.doc.diagnostics if d.code == "insights_slot_budget"]
    assert d.severity == "info" and d.stage == "insights"
    assert (f"input cap {budget} (config 45000, slot n_ctx {_n_ctx_for(budget)}, "
            f"0 shrinks") in d.message
    assert _codes(ctx).count("insights_input_truncated") == 1
    assert ctx.doc.insights is not None


def test_overflow_rerenders_at_shrink_and_retries_attempt0():
    doc = make_doc()
    full, st = S.render_paper_text(doc, 45000)
    fake = FakeLLM([LLMContextOverflow(OVERFLOW), answer()])
    ctx = make_ctx(fake, insights={"think": True})
    S.run(ctx)
    assert [(c["attempt"], c["think"]) for c in fake.calls] == [(0, True), (0, True)]
    assert fake.calls[0]["messages"] == P.build_messages(full)
    cap = math.floor(0.8 * st["est_tokens"])
    shrunk, st2 = S.render_paper_text(doc, cap)
    assert fake.calls[1]["messages"] == P.build_messages(shrunk) and shrunk != full
    assert ctx.doc.insights is not None and ctx.stage_methods["insights"] == "llm"
    (t,) = [d for d in ctx.doc.diagnostics if d.code == "insights_input_truncated"]
    assert f"~{st2['est_tokens']} tokens" in t.message
    (d,) = [d for d in ctx.doc.diagnostics if d.code == "insights_slot_budget"]
    assert f"input cap {cap} " in d.message and "1 shrinks" in d.message


def test_three_overflows_fail():
    fake = FakeLLM([LLMContextOverflow(OVERFLOW)] * 3)
    ctx = make_ctx(fake)
    S.run(ctx)
    assert [c["attempt"] for c in fake.calls] == [0, 0, 0]
    assert len({str(c["messages"]) for c in fake.calls}) == 3
    assert ctx.doc.insights is None and ctx.stage_methods["insights"] == "fallback"
    (f,) = [d for d in ctx.doc.diagnostics if d.code == "insights_failed"]
    assert f.message == f"insights call failed: {LLMContextOverflow(OVERFLOW)!r}"[:300]
    assert "2 shrinks" in [d for d in ctx.doc.diagnostics
                           if d.code == "insights_slot_budget"][0].message


def test_invalid_json_at_attempt0_keeps_retry_path():
    fake = FakeLLM([LLMBadOutput("invalid JSON output: x"), answer()])
    ctx = make_ctx(fake, insights={"think": True})
    S.run(ctx)
    assert [(c["attempt"], c["think"]) for c in fake.calls] == [(0, True), (1, False)]
    assert fake.calls[0]["messages"] == fake.calls[1]["messages"]
    assert ctx.doc.insights is not None
    assert "insights_slot_budget" not in _codes(ctx)


def test_overflow_at_attempt1_fails():
    fake = FakeLLM([LLMBadOutput("invalid JSON output: x"), LLMContextOverflow(OVERFLOW)])
    ctx = make_ctx(fake)
    S.run(ctx)
    assert [c["attempt"] for c in fake.calls] == [0, 1]
    assert ctx.doc.insights is None and "insights_failed" in _codes(ctx)


def test_overflow_then_success_replays_in_ro(tmp_path):
    import json as _json

    from helpers_llm import Stub, completion

    from paperparse.llm import LLMCache, LLMClient

    doc = make_doc()
    full, _ = S.render_paper_text(doc, 45000)
    stub = Stub()
    stub.props = {"total_slots": 2, "default_generation_settings": {"n_ctx": 100000}}

    def respond(body):
        if body["messages"][1]["content"] == P.build_messages(full)[1]["content"]:
            return 400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                   "message": "the request exceeds the available context size",
                                   "n_prompt_tokens": 40000, "n_ctx": 33792}}
        return 200, completion(_json.dumps(answer()))
    stub.respond = respond
    out = []
    try:
        for mode in ("rw", "ro"):
            n0 = len(stub.requests)
            llm = LLMClient(base_url=stub.url, model_tag="t",
                            cache=LLMCache(tmp_path / "c", mode), sleep=lambda s: None)
            ctx = make_ctx(llm)
            S.run(ctx)
            out.append((ctx, len(stub.requests) - n0))
    finally:
        stub.close()
    (rw, n_rw), (ro, n_ro) = out
    assert n_rw == 2 and n_ro == 0
    assert rw.doc.insights is not None
    assert rw.doc.insights.model_dump() == ro.doc.insights.model_dump()
    assert ([(d.code, d.message) for d in rw.doc.diagnostics]
            == [(d.code, d.message) for d in ro.doc.diagnostics])
    assert "insights_slot_budget" in _codes(rw)
    assert ro.llm.stats["insights"]["attempts"] == 0


# ---------------------------------------------------------------- PKG-77 context_size fallback

def test_slot_cap_from_context_size_fallback_equals_props_cap(tmp_path):
    from paperparse.llm import LLMClient
    cfg = Config.model_validate({"llm": {"base_url": "http://127.0.0.1:9", "context_size": 33792}})
    fallback = LLMClient.from_config(cfg.llm, None)          # nothing listens: no /props
    via_props = _with_slot(FakeLLM([]), 33792)
    assert S._slot_ctx(fallback) == S._slot_ctx(via_props) == 33792
    assert S._slot_cap(S._slot_ctx(fallback)) == S._slot_cap(S._slot_ctx(via_props))


# ---------------------------------------------------------------- PKG-95 no /props with context_size

class _CtxClient:
    """A client with a `context_size` attribute whose `server_info` counts its calls."""

    def __init__(self, context_size, info=None, raises=False) -> None:
        self.context_size = context_size
        self.calls = 0
        self._info = info
        self._raises = raises

    def server_info(self):
        self.calls += 1
        if self._raises:
            raise AssertionError("server_info must not be called")
        return self._info


def test_slot_ctx_context_size_set_skips_server_info():
    c = _CtxClient(33792, raises=True)
    assert S._slot_ctx(c) == 33792
    assert c.calls == 0


def test_slot_ctx_context_size_none_asks_server_once():
    c = _CtxClient(None, info={"total_slots": 2, "n_ctx_slot": 16384})
    assert S._slot_ctx(c) == 16384
    assert c.calls == 1


def test_slot_ctx_client_without_context_size_attribute_as_before():
    assert S._slot_ctx(_with_slot(FakeLLM([]), 20000)) == 20000
    assert S._slot_ctx(_NoServerInfo(FakeLLM([]))) is None


def test_ro_insights_with_context_size_opens_no_connection(tmp_path):
    import socket
    from paperparse.llm import LLMCache, LLMClient
    lst = socket.socket()
    lst.bind(("127.0.0.1", 0))
    lst.listen(8)
    lst.setblocking(False)
    try:
        cfg = Config.model_validate({"llm": {"base_url": f"http://127.0.0.1:{lst.getsockname()[1]}",
                                             "context_size": 33792, "cache_mode": "ro"}})
        llm = LLMClient.from_config(cfg.llm, LLMCache(tmp_path / "c", "ro"))
        ctx = make_ctx(llm)
        S.run(ctx)           # empty read-only cache: a miss, never a request
        try:
            lst.accept()
            n = 1
        except BlockingIOError:
            n = 0
        assert n == 0
    finally:
        lst.close()
