"""Unit tests for stage `page_layout` (PKG-18, DESIGN §21) — FakeLLM only, no server."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.llm import CacheMiss, FakeLLM, LLMBadOutput, LLMUnavailable
from paperparse.llm.prompts import page_layout as prompt
from paperparse.model import FLOW_ROLES
from paperparse.stages import page_layout as pl
from test_layout_regions import run_roles

SRC = Path(__file__).resolve().parents[1] / "src" / "paperparse"


# ---------------------------------------------------------------- helpers

def fresh(pdf: Path, **cfg) -> ParseContext:
    ctx = run_roles(pdf)
    # first-pass tests: the second pass (PKG-31, tests/test_second_pass.py) stays off
    # unless a test turns it on explicitly
    cfg["second_pass"] = {"enabled": False, **cfg.get("second_pass", {})}
    ctx.config = Config(**cfg)
    return ctx


def page_of(messages) -> int:
    text = messages[1]["content"][1]["text"]
    return int(re.match(r"Page (\d+) of", text).group(1)) - 1


def rule_answer(ctx: ParseContext, page: int, roles: dict[str, str] | None = None,
                order: list[str] | None = None, cont: set[str] = frozenset(),
                floats: list[dict] | None = None, drop: set[str] = frozenset(),
                levels: dict[str, int] | None = None) -> dict:
    """per_block answer = the rule layout of `page`, with overrides (short ids)."""
    roles = roles or {}
    levels = levels or {}
    ids = [prompt.short_id(i) for i in ctx.rule_order[page]]
    ids = order or ids
    out = []
    for s in ids:
        if s in drop:
            continue
        b = ctx.doc.block(f"p{page:03d}-{s}")
        r = roles.get(s, "paragraph" if b.role == "unknown" else b.role)
        d = {"id": s, "role": r}
        if r == "heading":
            d["level"] = levels.get(s, b.level or 1)
        if s in cont:
            d["cont"] = True
        out.append(d)
    return {"blocks": out, "floats": floats or []}


def to_split(ans: dict) -> dict:
    order = [d["id"] for d in ans["blocks"] if d["role"] in FLOW_ROLES]
    roles = [{k: v for k, v in d.items() if k != "cont"} for d in ans["blocks"]
             if d["role"] != "paragraph"]
    return {"order": order, "roles": roles,
            "cont": [d["id"] for d in ans["blocks"] if d.get("cont")],
            "floats": ans["floats"]}


def by_page(answers: dict[int, object]):
    def responder(messages, **kw):
        return answers[page_of(messages)]
    return responder


def run_with(ctx: ParseContext, answers: dict[int, object], *, validate: bool = True) -> FakeLLM:
    for p in ctx.rule_order:
        answers.setdefault(p, rule_answer(ctx, p))
    ctx.llm = FakeLLM(by_page(answers), validate=validate)
    pl.run(ctx)
    return ctx.llm


def diags(ctx: ParseContext, code: str) -> list:
    return [d for d in ctx.doc.diagnostics if d.code == code]


def check_invariants(ctx: ParseContext) -> None:
    doc = ctx.doc
    for pg in doc.pages:
        order = ctx.page_order.get(pg.index, [])
        assert len(order) == len(set(order))
        assert all(doc.block(i).page == pg.index for i in order)
        flow = {b.id for b in doc.blocks if b.page == pg.index and b.role in FLOW_ROLES}
        assert set(order) == flow
        assert all(b.role != "unknown" for b in doc.blocks)


def B(page: int, s: str) -> str:
    return f"p{page:03d}-{s}"


@pytest.fixture(scope="module")
def two_pdf(synth_two_col):
    return synth_two_col[0]


@pytest.fixture(scope="module")
def single_pdf(synth_single):
    return synth_single[0]


# ---------------------------------------------------------------- prompt module

def test_prompt_version_and_variants():
    assert prompt.VERSION == "page_layout/v2"
    assert prompt.prompt_version("prior=none", "split") == "page_layout/v2+prior=none+split"
    with pytest.raises(ValueError):
        prompt.prompt_version("prior=guess", "per_block")
    with pytest.raises(ValueError):
        prompt.build_messages(b"x", 0, 1, [], "per_block", variant="bogus")


def test_max_tokens():
    assert prompt.max_tokens(10, "per_block") == 1040
    assert prompt.max_tokens(10, "split") == 920
    assert prompt.max_tokens(10, "per_block", base=100, per_block=30) == 400
    assert prompt.max_tokens(10, "split", base=100, per_block=30) == 250


@pytest.mark.parametrize("output", ["per_block", "split"])
def test_schema_restricts_ids_and_roles(output):
    s = prompt.schema(["b000", "b001"], output)
    assert s["additionalProperties"] is False
    txt = repr(s)
    assert "'enum': ['b000', 'b001']" in txt
    roles = (s["properties"]["blocks"]["items"]["properties"]["role"]["enum"]
             if output == "per_block" else
             s["properties"]["roles"]["items"]["properties"]["role"]["enum"])
    assert "unknown" not in roles and "other" in roles and len(roles) == 20
    fl = s["properties"]["floats"]["items"]
    assert fl["additionalProperties"] is False
    assert set(fl["required"]) == {"kind", "caption_ids", "content_ids"}
    assert fl["properties"]["caption_ids"]["items"]["enum"] == ["b000", "b001"]


def test_build_messages_one_image_static_system_first():
    m = prompt.build_messages(b"\x89PNG", 2, 9, ["b000 | 1,2,3,4 | size=M | \"x\""], "split")
    assert m[0] == {"role": "system", "content": prompt.SYSTEM_SPLIT}
    parts = [p for msg in m if isinstance(msg["content"], list) for p in msg["content"]]
    assert sum(p.get("type") == "image_url" for p in parts) == 1
    assert m[1]["content"][0]["type"] == "image_url"
    assert m[1]["content"][1]["text"].startswith("Page 3 of 9.")


def test_system_prompts_never_ask_for_transcription():
    for system in (prompt.SYSTEM_PER_BLOCK, prompt.SYSTEM_SPLIT):
        low = system.lower()
        assert "never transcribe" in low
        for m in re.finditer(r"transcri\w*", low):
            assert low[max(0, m.start() - 6):m.start()].strip() == "never", low[m.start() - 40:]
        assert "cont" in low and "run-in head" in low and "author" in low


def test_text_excerpt_bounds():
    assert prompt.text_excerpt("short text", 70, 40) == "short text"
    long = "x" * 300
    ex = prompt.text_excerpt(long, 70, 40)
    assert len(ex) <= 70 + 40 + 5 and " … " in ex


def test_format_block_line(two_pdf):
    ctx = fresh(two_pdf)
    b = ctx.doc.block(B(0, "b011"))
    pg = ctx.doc.pages[0]
    body = b.font.size
    line = prompt.format_block_line(b, pg.width, pg.height, body, ["math"], True)
    assert re.match(r'^b011 \| \d+,\d+,\d+,\d+ \| col=2 \| size=M \| guess=paragraph\(0\.5\) '
                    r'\| math \| ".*"$', line), line
    nog = prompt.format_block_line(b, pg.width, pg.height, body + 1, [], False)
    assert "guess" not in nog and "size=S" in nog
    assert "size=L" in prompt.format_block_line(b, pg.width, pg.height, body - 1, [], False)
    b.role, b.role_conf = "unknown", None
    assert "guess=?" in prompt.format_block_line(b, pg.width, pg.height, body, [], True)


def test_prompt_lines_and_text_limits(two_pdf, single_pdf):
    for pdf in (two_pdf, single_pdf):
        ctx = fresh(pdf)
        llm = run_with(ctx, {})
        for call in llm.calls:
            text = call["messages"][1]["content"][1]["text"]
            lines = text.split("\n")[2:]
            assert len(lines) == len(call["json_schema"]["properties"]["blocks"]["items"]
                                     ["properties"]["id"]["enum"])
            for ln in lines:
                quoted = ln.split(' | "', 1)[1][:-1]
                assert len(quoted) <= 70 + 40 + 5
            assert call["stage"] == "page_layout" and call["attempt"] == 0
            assert call["prompt_version"] == "page_layout/v2+prior=role+order+per_block+runin"
            assert call["max_tokens"] == prompt.max_tokens(len(lines), "per_block")


def test_max_tokens_follows_config(two_pdf):
    ctx = fresh(two_pdf, page_layout={"max_tokens_base": 123, "max_tokens_per_block": 7})
    llm = run_with(ctx, {})
    assert llm.calls
    for call in llm.calls:
        n = len(call["json_schema"]["properties"]["blocks"]["items"]["properties"]["id"]["enum"])
        assert call["max_tokens"] == 123 + 7 * n

def test_prior_none_variant_sorted_without_guesses(two_pdf):
    ctx = fresh(two_pdf, page_layout={"variant": "prior=none"})
    llm = run_with(ctx, {})
    text = llm.calls[0]["messages"][1]["content"][1]["text"]
    lines = text.split("\n")[2:]
    assert all("guess" not in ln for ln in lines)
    tops = [(int(ln.split(" | ")[1].split(",")[1]), int(ln.split(" | ")[1].split(",")[0]))
            for ln in lines]
    assert tops == sorted(tops)
    assert ctx.prompt_versions["page_layout"] == "page_layout/v2+prior=none+per_block+runin"


def test_block_hints(two_pdf, single_pdf):
    ctx = fresh(two_pdf)
    assert "sup-start" in pl.block_hints(ctx, ctx.doc.block(B(0, "b010")))
    assert pl.block_hints(ctx, ctx.doc.block(B(0, "b007"))) == []
    ctx.config = Config(layout={"equation_math_share": 0.0})
    assert "math" in pl.block_hints(ctx, ctx.doc.block(B(0, "b007")))


def test_no_rule_confidence_literal_in_source():
    src = (SRC / "stages" / "page_layout.py").read_text(encoding="utf-8")
    assert "0.8" not in src


# ---------------------------------------------------------------- parse / validate

def test_parse_response_split_matches_per_block(two_pdf):
    ctx = fresh(two_pdf)
    ans = rule_answer(ctx, 0, cont={"b011"})
    a = pl.parse_response(ans, "per_block")
    b = pl.parse_response(to_split(ans), "split")
    assert {e[0]: e[1:] for e in a.entries} == {e[0]: e[1:] for e in b.entries}
    assert [e[0] for e in a.entries if e[1] in FLOW_ROLES] == \
        [e[0] for e in b.entries if e[1] in FLOW_ROLES]


def test_validate_repairs():
    ids = [f"p002-b00{k}" for k in range(5)]
    rule_roles = {i: "paragraph" for i in ids} | {"p002-b003": "unknown"}
    raw = pl.Raw(entries=[("b000", "heading", 2, False), ("b002", "paragraph", None, True),
                          ("b002", "footnote", None, False), ("b009", "paragraph", None, False),
                          ("b004", "paragraph", None, False)],
                 floats=[pl.RawFloat("table", ["b004", "p001-b000"], ["b002", "b001"]),
                         pl.RawFloat("figure", [], ["b001", "p002-b004"])])
    v = pl.validate(raw, ids, ids, rule_roles)
    assert v.order == ["p002-b000", "p002-b001", "p002-b002", "p002-b003", "p002-b004"]
    assert v.missing == ["p002-b001", "p002-b003"]
    assert v.roles["p002-b003"] == "paragraph" and v.roles["p002-b002"] == "paragraph"
    assert v.levels["p002-b000"] == 2 and v.cont == {"p002-b002"}
    assert v.missing_frac == pytest.approx(0.4)
    assert v.floats[0].caption_ids == ["p002-b004"]
    assert v.floats[0].content_ids == ["p002-b002", "p002-b001"]
    assert v.floats[1].content_ids == ["p002-b004"]   # b001 already used: first float wins
    assert v.n_dropped == 4                              # dup, unknown, foreign caption, reuse


def test_validate_missing_first_in_rule_order_goes_first():
    ids = ["p000-b000", "p000-b001", "p000-b002"]
    raw = pl.Raw([("b002", "paragraph", None, False), ("b001", "paragraph", None, False)], [])
    v = pl.validate(raw, ids, ids, {i: "title" for i in ids})
    assert v.order == ["p000-b000", "p000-b002", "p000-b001"]
    assert v.roles["p000-b000"] == "title"


# ---------------------------------------------------------------- scenarios

def test_s1_correct_response_applied(two_pdf):
    ctx = fresh(two_pdf)
    ans0 = rule_answer(ctx, 0, roles={"b005": "abstract"}, cont={"b011"})
    llm = run_with(ctx, {0: ans0})
    assert len(llm.calls) == 2
    doc = ctx.doc
    assert doc.block(B(0, "b001")).role == "title"
    assert doc.block(B(0, "b001")).role_source == "vlm"
    assert doc.block(B(0, "b015")).role_source == "rules"      # protected page number
    assert ctx.page_order[0] == [B(0, s) for s in
                                 ["b001", "b002", "b003", "b004", "b005", "b006", "b007",
                                  "b008", "b009", "b011", "b012", "b013"]]
    assert ctx.cont == {B(0, "b011"): True}
    assert all(p.layout_source == "vlm" for p in doc.pages)
    assert ctx.stage_methods["page_layout"] == "vlm"
    assert ctx.prompt_versions["page_layout"] == "page_layout/v2+prior=role+order+per_block+runin"
    assert not diags(ctx, "order_disagreement") and not diags(ctx, "layout_ids_repaired")
    check_invariants(ctx)


def _swapped(ctx):
    order = [prompt.short_id(i) for i in ctx.rule_order[0]]
    k, j = order.index("b007"), order.index("b008")
    order[k], order[j] = order[j], order[k]
    return rule_answer(ctx, 0, order=order)


def test_s2_order_vlm_accepted(two_pdf):
    ctx = fresh(two_pdf)
    run_with(ctx, {0: _swapped(ctx)})
    o = ctx.page_order[0]
    assert o.index(B(0, "b008")) < o.index(B(0, "b007"))
    d = diags(ctx, "order_disagreement")
    assert [x.page for x in d] == [0] and d[0].severity == "info"


def test_s2_order_hybrid_rejected(two_pdf):
    ctx = fresh(two_pdf, order_policy="hybrid")
    run_with(ctx, {0: _swapped(ctx)})
    o = ctx.page_order[0]
    assert o.index(B(0, "b007")) < o.index(B(0, "b008"))
    assert diags(ctx, "order_disagreement")
    assert ctx.doc.pages[0].layout_source == "hybrid"


def test_order_hybrid_accepts_column_consistent_order(two_pdf):
    # reading the right column before the left one keeps every column top-down
    ctx = fresh(two_pdf, order_policy="hybrid")
    order = [prompt.short_id(i) for i in ctx.rule_order[0]]
    right = ["b011", "b012", "b013"]
    order = [s for s in order if s not in right]
    k = order.index("b006")
    order[k:k] = right
    run_with(ctx, {0: rule_answer(ctx, 0, order=order)})
    o = ctx.page_order[0]
    assert o.index(B(0, "b013")) < o.index(B(0, "b006"))
    assert diags(ctx, "order_disagreement")


def test_order_policy_rules(two_pdf):
    ctx = fresh(two_pdf, order_policy="rules")
    run_with(ctx, {0: _swapped(ctx)})
    o = ctx.page_order[0]
    assert o.index(B(0, "b007")) < o.index(B(0, "b008"))


def test_s3_protection(two_pdf):
    ctx = fresh(two_pdf)
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b015": "paragraph", "b008": "footnote"})})
    pn, fn = ctx.doc.block(B(0, "b015")), ctx.doc.block(B(0, "b008"))
    assert (pn.role, pn.role_source, pn.role_alt) == ("page_number", "rules", "paragraph")
    assert (fn.role, fn.role_source, fn.role_alt) == ("footnote", "vlm", "paragraph")
    assert B(0, "b008") not in ctx.page_order[0] and B(0, "b015") not in ctx.page_order[0]
    # rule paragraph had conf 0.5 < disagree_conf -> no role_disagreement
    assert not [d for d in diags(ctx, "role_disagreement") if d.block_id == B(0, "b008")]


def test_role_disagreement_uses_disagree_conf(two_pdf):
    ctx = fresh(two_pdf)
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b010": "paragraph"})})  # footnote@0.6
    d = diags(ctx, "role_disagreement")
    assert [x.block_id for x in d] == [B(0, "b010")] and d[0].severity == "info"
    ctx = fresh(two_pdf, second_pass={"disagree_conf": 0.65})
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b010": "paragraph"})})
    assert not diags(ctx, "role_disagreement")


def test_s4_hybrid_role_policy(two_pdf):
    ctx = fresh(two_pdf, role_policy="hybrid")
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b001": "heading", "b007": "list_item"})})
    t, p = ctx.doc.block(B(0, "b001")), ctx.doc.block(B(0, "b007"))
    assert t.role_conf == 0.6 and (t.role, t.role_source, t.role_alt) == ("title", "rules",
                                                                          "heading")
    assert p.role_conf == 0.5 and (p.role, p.role_source, p.role_alt) == ("list_item", "vlm",
                                                                          "paragraph")
    assert ctx.doc.pages[0].layout_source == "hybrid"


def test_role_policy_rules_unknown_takes_vlm(two_pdf):
    ctx = fresh(two_pdf, role_policy="rules", order_policy="rules")
    b = ctx.doc.block(B(0, "b013"))
    b.role, b.role_conf = "unknown", None
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b013": "list_item", "b007": "footnote"})})
    assert ctx.doc.block(B(0, "b013")).role == "list_item"
    assert ctx.doc.block(B(0, "b007")).role == "paragraph"
    assert ctx.doc.block(B(0, "b007")).role_alt == "footnote"
    assert ctx.doc.pages[0].layout_source == "rules"


def test_s5_missing_below_limit_inserted(two_pdf):
    ctx = fresh(two_pdf)
    llm = run_with(ctx, {0: rule_answer(ctx, 0, drop={"b008"})})
    assert len(llm.calls) == 2
    b = ctx.doc.block(B(0, "b008"))
    assert (b.role, b.role_source) == ("paragraph", "rules")
    o = ctx.page_order[0]
    assert o.index(B(0, "b008")) == o.index(B(0, "b007")) + 1
    d = diags(ctx, "layout_ids_repaired")
    assert [x.page for x in d] == [0] and "inserted 1" in d[0].message
    assert ctx.doc.pages[0].layout_source == "vlm"


def test_s5_missing_above_limit_retry_then_fallback(two_pdf):
    ctx = fresh(two_pdf)
    bad = rule_answer(ctx, 0, drop={"b007", "b008", "b009", "b011", "b013"})
    llm = run_with(ctx, {0: bad})
    p0 = [c for c in llm.calls if page_of(c["messages"]) == 0]
    assert [c["attempt"] for c in p0] == [0, 1]
    assert p0[1]["max_tokens"] == 2 * p0[0]["max_tokens"]
    w = diags(ctx, "page_layout_fallback")
    assert [x.page for x in w] == [0] and w[0].severity == "warn"
    assert ctx.doc.pages[0].layout_source == "rules"
    assert ctx.doc.pages[1].layout_source == "vlm"
    assert ctx.stage_methods["page_layout"] == "vlm"
    check_invariants(ctx)


@pytest.mark.parametrize("exc", [LLMBadOutput("truncated (finish=length)"), CacheMiss("x")])
def test_bad_output_retry_then_fallback(two_pdf, exc):
    ctx = fresh(two_pdf)
    llm = run_with(ctx, {0: exc, 1: exc})
    assert [c["attempt"] for c in llm.calls] == [0, 1, 0, 1]
    assert len(diags(ctx, "page_layout_fallback")) == 2
    assert ctx.stage_methods["page_layout"] == "fallback"
    check_invariants(ctx)


def test_bad_output_then_good_retry(two_pdf):
    ctx = fresh(two_pdf)
    good = rule_answer(ctx, 0)
    ctx.llm = FakeLLM([LLMBadOutput("bad"), good, rule_answer(ctx, 1)])
    pl.run(ctx)
    assert [c["attempt"] for c in ctx.llm.calls] == [0, 1, 0]
    assert ctx.doc.pages[0].layout_source == "vlm" and not diags(ctx, "page_layout_fallback")


def test_s6_bad_ids_dropped(two_pdf):
    ctx = fresh(two_pdf)
    ans = rule_answer(ctx, 0)
    ans["blocks"].insert(3, dict(ans["blocks"][5]))           # duplicate
    ans["blocks"].append({"id": "b777", "role": "paragraph"})  # unknown id
    ans["blocks"].append({"id": "b016", "role": "paragraph"})  # exists on page 1 only
    ans["floats"] = [{"kind": "table", "caption_ids": [], "content_ids": ["p001-b010"]}]
    run_with(ctx, {0: ans}, validate=False)
    o = ctx.page_order[0]
    assert len(o) == len(set(o)) and all(i.startswith("p000-") for i in o)
    d = diags(ctx, "layout_ids_repaired")
    assert [x.page for x in d] == [0] and "dropped 4" in d[0].message
    assert ctx.regions[0][0].content_ids == []
    assert ctx.doc.block(B(1, "b010")).page == 1
    check_invariants(ctx)


def test_s7_cont_acceptance(two_pdf):
    ctx = fresh(two_pdf)
    run_with(ctx, {0: rule_answer(ctx, 0, cont={"b007", "b011", "b010"}),
                   1: rule_answer(ctx, 1, cont={"b002", "b006"})})
    # b011: earlier paragraph b009 exists (footnote b010 lies between in the list)
    assert ctx.cont.get(B(0, "b011")) is True
    # b007: first paragraph of page 0, no previous page -> ignored
    assert B(0, "b007") not in ctx.cont
    # b010: first footnote on page 0 -> no anchor -> ignored
    assert B(0, "b010") not in ctx.cont
    # page 1: first paragraph continues the last paragraph of page 0
    assert ctx.cont.get(B(1, "b002")) is True
    # page 1: first reference entry; page 0 has none -> ignored
    assert B(1, "b006") not in ctx.cont


def test_cont_across_an_equation(single_pdf):
    ctx = fresh(single_pdf)
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b006": "equation"}, cont={"b007"})})
    assert ctx.doc.block(B(0, "b006")).role == "equation"
    assert ctx.cont == {B(0, "b007"): True}
    assert ctx.page_order[0].index(B(0, "b006")) < ctx.page_order[0].index(B(0, "b007"))


def test_cont_needs_same_final_role(single_pdf):
    ctx = fresh(single_pdf)
    # b005 relabelled list_item: b007 (paragraph) still has b003 before it -> accepted;
    # b006 equation with cont, no earlier equation and no previous page -> ignored
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b006": "equation"}, cont={"b006"})})
    assert ctx.cont == {}


def test_s8_table_float_content(two_pdf):
    ctx = fresh(two_pdf)
    fl = [{"kind": "table", "label": "Bogus 9", "caption_ids": ["b009"],
           "content_ids": ["b002", "b003"], "bbox_2d": [500, 100, 900, 300]}]
    run_with(ctx, {1: rule_answer(ctx, 1, floats=fl)})
    for s in ("b002", "b003"):
        b = ctx.doc.block(B(1, s))
        assert (b.role, b.role_source, b.role_alt) == ("table_body", "merged", "paragraph")
        assert B(1, s) not in ctx.page_order[1]
    (r,) = ctx.regions[1]
    assert r.kind == "table" and r.label == "Table 1"          # from the caption text
    assert r.caption_ids == [B(1, "b009")] and r.content_ids == [B(1, "b002"), B(1, "b003")]
    pg = ctx.doc.pages[1]
    assert r.bbox_vlm == pytest.approx((0.5 * pg.width, 0.1 * pg.height,
                                        0.9 * pg.width, 0.3 * pg.height))
    assert r.candidate_ids == [] and r.page == 1
    check_invariants(ctx)


def test_float_content_never_overrides_protected(two_pdf):
    ctx = fresh(two_pdf, page_layout={"heading_policy": "protected"})  # heading protected only under this policy
    fl = [{"kind": "figure", "caption_ids": [], "content_ids": ["b001", "b002"]}]
    run_with(ctx, {1: rule_answer(ctx, 1, floats=fl)})
    assert ctx.doc.block(B(1, "b001")).role == "heading"        # protected (TOC heading)
    assert ctx.doc.block(B(1, "b002")).role == "figure_text"


def test_float_content_respects_hybrid_policy(two_pdf):
    ctx = fresh(two_pdf, role_policy="hybrid")
    fl = [{"kind": "algorithm", "caption_ids": [], "content_ids": ["b006", "b002"]}]
    run_with(ctx, {1: rule_answer(ctx, 1, floats=fl)})
    assert ctx.doc.block(B(1, "b006")).role == "reference_entry"  # rule conf 0.6 wins
    assert ctx.doc.block(B(1, "b002")).role == "algorithm"        # conf 0.5 -> VLM
    assert ctx.doc.block(B(1, "b002")).role_source == "merged"
    assert B(1, "b002") in ctx.page_order[1]                       # algorithm is flow


def test_s9_split_equals_per_block(two_pdf):
    fl = [{"kind": "table", "caption_ids": ["b009"], "content_ids": ["b010", "b011"]}]

    def answers(ctx):
        return {0: rule_answer(ctx, 0, roles={"b008": "footnote"}, cont={"b011"}),
                1: rule_answer(ctx, 1, floats=fl, cont={"b002"})}

    a = fresh(two_pdf)
    run_with(a, answers(a))
    b = fresh(two_pdf, page_layout={"output": "split"})
    run_with(b, {p: to_split(x) for p, x in answers(b).items()})
    assert b.llm.calls[0]["prompt_version"].endswith("+split+runin")
    assert "order" in b.llm.calls[0]["json_schema"]["properties"]
    key = lambda c: [(x.id, x.role, x.role_source, x.role_alt, x.level) for x in c.doc.blocks]
    assert key(a) == key(b)
    assert a.page_order == b.page_order and a.cont == b.cont
    assert [(r.kind, r.caption_ids, r.content_ids) for r in a.regions[1]] == \
        [(r.kind, r.caption_ids, r.content_ids) for r in b.regions[1]]


def test_s10_llm_unavailable_falls_back_everywhere(two_pdf):
    ctx = fresh(two_pdf)
    ctx.llm = FakeLLM([LLMUnavailable("down")])
    pl.run(ctx)
    assert len(ctx.llm.calls) == 1
    assert all(p.layout_source == "rules" for p in ctx.doc.pages)
    assert ctx.stage_methods["page_layout"] == "fallback"
    assert [d.page for d in diags(ctx, "page_layout_fallback")] == [0]
    check_invariants(ctx)


def test_s10_no_llm_fallback(two_pdf):
    ctx = fresh(two_pdf)
    ctx.doc.block(B(0, "b013")).role = "unknown"
    pl.run(ctx)
    assert ctx.stage_methods["page_layout"] == "rules"
    assert "page_layout" not in ctx.prompt_versions
    assert ctx.doc.block(B(0, "b013")).role == "paragraph"
    assert ctx.page_order[0] == [i for i in ctx.rule_order[0]
                                 if ctx.doc.block(i).role in FLOW_ROLES]
    assert [(r.kind, r.label, r.caption_ids, r.content_ids) for r in ctx.regions[1]] == [
        ("figure", "Figure 1", [B(1, "b004")], []), ("table", "Table 1", [B(1, "b009")], [])]
    assert not diags(ctx, "page_layout_fallback")
    check_invariants(ctx)


def test_split_into_two_calls(two_pdf):
    ctx = fresh(two_pdf, page_layout={"max_blocks_per_call": 10})

    def responder(messages, **kw):
        enum = kw["json_schema"]["properties"]["blocks"]["items"]["properties"]["id"]["enum"]
        ans = rule_answer(ctx, page_of(messages))
        return {"blocks": [d for d in ans["blocks"] if d["id"] in enum], "floats": []}

    llm = ctx.llm = FakeLLM(responder)
    pl.run(ctx)
    by_p: dict[int, list] = {}
    for c in llm.calls:
        by_p.setdefault(page_of(c["messages"]), []).append(c)
    assert all(len(v) == 2 for v in by_p.values())
    for p, calls in by_p.items():
        enums = [c["json_schema"]["properties"]["blocks"]["items"]["properties"]["id"]["enum"]
                 for c in calls]
        assert not set(enums[0]) & set(enums[1])
        assert sorted(enums[0] + enums[1]) == sorted(prompt.short_id(i)
                                                     for i in ctx.rule_order[p])
        assert "part 1 of 2" in calls[0]["messages"][1]["content"][1]["text"]
        last, first = B(p, enums[0][-1]), B(p, enums[1][0])
        assert pl._zone_index(ctx, ctx.doc.block(last)) != pl._zone_index(ctx, ctx.doc.block(first))
    assert all(p.layout_source == "vlm" for p in ctx.doc.pages)
    assert not diags(ctx, "layout_ids_repaired")
    check_invariants(ctx)


def test_second_pass_hook_receives_signals(two_pdf, monkeypatch):
    seen = []

    def spy(ctx, page, first, signals):
        seen.append((page, signals))
        return first

    monkeypatch.setattr(pl.second_pass, "refine_page", spy)
    ctx = fresh(two_pdf)
    run_with(ctx, {0: rule_answer(ctx, 0, roles={"b010": "paragraph"}, drop={"b013"})})
    s0 = dict(seen)[0]
    assert s0.multi_column and s0.repaired_ids == [B(0, "b013")]
    assert s0.disagreements == [B(0, "b010")]
    assert s0.order_differs_from_rules is False
    ctx = fresh(two_pdf)
    seen.clear()
    run_with(ctx, {0: _swapped(ctx)})
    assert dict(seen)[0].order_differs_from_rules is True


def test_ids_lines_and_texts_unchanged(two_pdf, single_pdf):
    for pdf in (two_pdf, single_pdf):
        ctx = fresh(pdf)
        before = [(b.id, b.page, b.text, tuple(b.line_ids)) for b in ctx.doc.blocks]
        run_with(ctx, {})
        assert [(b.id, b.page, b.text, tuple(b.line_ids)) for b in ctx.doc.blocks] == before
        lines = [lid for b in ctx.doc.blocks for lid in b.line_ids]
        all_lines = [ln.id for p in ctx.atoms.pages for ln in p.lines]
        assert len(lines) == len(set(lines)) and set(lines) == set(all_lines)
        check_invariants(ctx)


@pytest.mark.needs_paper
def test_invariants_on_attention_with_echo(attention_pdf):
    ctx = fresh(attention_pdf)
    before = [(b.id, tuple(b.line_ids)) for b in ctx.doc.blocks]
    run_with(ctx, {})
    check_invariants(ctx)
    assert [(b.id, tuple(b.line_ids)) for b in ctx.doc.blocks] == before
    assert ctx.stage_methods["page_layout"] == "vlm"
