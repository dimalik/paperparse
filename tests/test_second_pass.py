"""Unit tests for the second focused VLM pass (PKG-31, DESIGN §22) — FakeLLM only."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.layout import second_pass as sp
from paperparse.llm import CacheMiss, FakeLLM, LLMBadOutput, LLMUnavailable
from paperparse.llm.prompts import second_pass as prompt
from paperparse.model import FLOW_ROLES
from paperparse.stages import page_layout as pl
from paperparse.stages.page_layout import RawFloat, Signals, Validated
from test_layout_regions import run_roles


def B(page: int, s: str) -> str:
    return f"p{page:03d}-{s}"


def fresh(pdf: Path, llm=None, **cfg) -> ParseContext:
    ctx = run_roles(pdf)
    ctx.config = Config(**cfg)
    ctx.llm = llm
    return ctx


def first_of(ctx: ParseContext, page: int, order: list[str] | None = None,
             roles: dict[str, str] | None = None) -> Validated:
    """A first-pass result equal to the rule layout, with overrides (short ids)."""
    ids = list(ctx.rule_order[page])
    if order is not None:
        ids = [B(page, s) for s in order]
    rmap = {}
    for i in ids:
        r = ctx.doc.block(i).role
        rmap[i] = "paragraph" if r == "unknown" else r
    for s, r in (roles or {}).items():
        rmap[B(page, s)] = r
    levels = {i: (ctx.doc.block(i).level or 1) if rmap[i] == "heading" else None for i in ids}
    return Validated(order=ids, roles=rmap, levels=levels, cont=set(), floats=[],
                     missing=[], problems=[], missing_frac=0.0)


def sig(multi=True, differs=False, repaired=(), dis=()) -> Signals:
    return Signals(repaired_ids=list(repaired), order_differs_from_rules=differs,
                   multi_column=multi, disagreements=list(dis))


def snapshot(v: Validated):
    return (list(v.order), dict(v.roles), dict(v.levels), set(v.cont), list(v.missing),
            [(f.kind, list(f.caption_ids), list(f.content_ids)) for f in v.floats])


def diags(ctx: ParseContext, code: str) -> list:
    return [d for d in ctx.doc.diagnostics if d.code == code]


def is_order_call(call) -> bool:
    return "order" in call["json_schema"]["properties"]


def enum_of(call) -> list[str]:
    props = call["json_schema"]["properties"]
    if "order" in props:
        return props["order"]["items"]["enum"]
    return props["blocks"]["items"]["properties"]["id"]["enum"]


# right column first: a deliberately wrong reading order of synth_two_col page 0
WRONG = ["b000", "b001", "b002", "b003", "b004", "b005", "b006", "b011", "b012", "b013",
         "b007", "b008", "b009", "b010", "b014", "b015"]
RULE_FLOW = ["b001", "b002", "b003", "b004", "b005", "b006", "b007", "b008", "b009",
             "b011", "b012", "b013"]
WRONG_FLOW = [s for s in WRONG if s in RULE_FLOW]


@pytest.fixture(scope="module")
def two_pdf(synth_two_col):
    return synth_two_col[0]


@pytest.fixture(scope="module")
def single_pdf(synth_single):
    return synth_single[0]


# ---------------------------------------------------------------- prompt module

def test_prompt_module_contract():
    assert prompt.VERSION == "second_pass/v1"
    assert prompt.order_max_tokens(10) == 260
    assert prompt.role_max_tokens(3) == 248
    s = prompt.order_schema(["b001", "b002", "b001"])
    assert s["properties"]["order"]["items"]["enum"] == ["b001", "b002"]
    r = prompt.role_schema(["b004"])
    item = r["properties"]["blocks"]["items"]
    assert item["required"] == ["id", "role"] and item["properties"]["id"]["enum"] == ["b004"]
    assert "unknown" not in item["properties"]["role"]["enum"]
    msgs = prompt.build_order_messages(b"png", [("b001", (1, 2, 3, 4), "Hello")],
                                       ["b001"], ["b001"])
    text = msgs[1]["content"][1]["text"]
    assert 'b001 | 1,2,3,4 | "Hello"' in text and "Candidate A: b001" in text
    msgs = prompt.build_role_messages(b"png", [("b001", (0, 0, 10, 10), "x", True),
                                               ("b002", (0, 20, 10, 30), "y", False)],
                                      ["b001"])
    text = msgs[1]["content"][1]["text"]
    assert "b001 | 0,0,10,10 | target" in text and "b002 | 0,20,10,30 | context" in text
    assert prompt.head("a  b " + "c" * 80).startswith("a b c") and len(prompt.head("x" * 80)) <= 52


# ---------------------------------------------------------------- gating

def test_no_trigger_no_calls(two_pdf):
    llm = FakeLLM([])
    ctx = fresh(two_pdf, llm)
    first = first_of(ctx, 0)
    assert sp.refine_page(ctx, 0, first, sig(multi=True, differs=False)) is first
    assert llm.calls == [] and "second_pass" not in ctx.prompt_versions


def test_disabled_or_no_llm_no_calls(two_pdf):
    llm = FakeLLM([])
    ctx = fresh(two_pdf, llm, second_pass={"enabled": False})
    first = first_of(ctx, 0, order=WRONG, roles={"b009": "other"})
    assert sp.refine_page(ctx, 0, first, sig(differs=True)) is first
    assert llm.calls == []
    ctx = fresh(two_pdf, None)
    assert sp.refine_page(ctx, 0, first, sig(differs=True)) is first


def test_check_switches(two_pdf):
    llm = FakeLLM([])
    ctx = fresh(two_pdf, llm, second_pass={"order_check": False, "role_check": False})
    first = first_of(ctx, 0, order=WRONG, roles={"b009": "other"})
    assert sp.refine_page(ctx, 0, first, sig(differs=True)) is first
    assert llm.calls == []


# ---------------------------------------------------------------- order check

def test_order_check_b_restores_rule_order(two_pdf):
    llm = FakeLLM([{"order": RULE_FLOW}])
    ctx = fresh(two_pdf, llm, second_pass={"role_check": False})
    first = first_of(ctx, 0, order=WRONG)
    before = snapshot(first)
    out = sp.refine_page(ctx, 0, first, sig(differs=True))
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["stage"] == "second_pass" and call["prompt_version"] == "second_pass/v1"
    assert call["max_tokens"] == 200 + 6 * len(RULE_FLOW)
    assert sorted(enum_of(call)) == sorted(RULE_FLOW)        # flow blocks only
    text = call["messages"][1]["content"][1]["text"]
    assert "Candidate A: " + " ".join(WRONG_FLOW) in text
    assert "Candidate B: " + " ".join(RULE_FLOW) in text
    flow = [i for i in out.order if out.roles[i] in FLOW_ROLES]
    assert flow == [B(0, s) for s in RULE_FLOW]
    # non-flow ids keep their slots
    for k, i in enumerate(first.order):
        if first.roles[i] not in FLOW_ROLES:
            assert out.order[k] == i
    assert snapshot(first) == before                          # input not mutated
    (d,) = diags(ctx, "order_second_pass")
    assert d.message == "B" and d.page == 0
    assert ctx.prompt_versions["second_pass"] == "second_pass/v1"
    # the stage's signals now agree with the rules
    assert not pl.compute_signals(ctx, 0, out).order_differs_from_rules


def test_order_check_a_and_other(two_pdf):
    llm = FakeLLM([{"order": WRONG_FLOW}])
    ctx = fresh(two_pdf, llm, second_pass={"role_check": False})
    first = first_of(ctx, 0, order=WRONG)
    assert snapshot(sp.refine_page(ctx, 0, first, sig(differs=True))) == snapshot(first)
    assert diags(ctx, "order_second_pass")[0].message == "A"

    other = RULE_FLOW[:6] + ["b007", "b011", "b008", "b009", "b012", "b013"]
    llm = FakeLLM([{"order": other}])
    ctx = fresh(two_pdf, llm, second_pass={"role_check": False})
    out = sp.refine_page(ctx, 0, first, sig(differs=True))
    assert [i for i in out.order if out.roles[i] in FLOW_ROLES] == [B(0, s) for s in other]
    assert diags(ctx, "order_second_pass")[0].message == "other"


@pytest.mark.parametrize("answer", [RULE_FLOW[:-1], RULE_FLOW + ["b001"],
                                    RULE_FLOW[:-1] + ["b001"], "nope"])
def test_order_check_invalid_answer_keeps_first(two_pdf, answer):
    llm = FakeLLM([{"order": answer}], validate=False)
    ctx = fresh(two_pdf, llm, second_pass={"role_check": False})
    first = first_of(ctx, 0, order=WRONG)
    out = sp.refine_page(ctx, 0, first, sig(differs=True))
    assert snapshot(out) == snapshot(first)
    (d,) = diags(ctx, "order_second_pass")
    assert d.message.startswith("other")


def test_single_column_page_no_order_call(single_pdf):
    llm = FakeLLM([])
    ctx = fresh(single_pdf, llm, second_pass={"role_check": False})
    first = first_of(ctx, 0)
    first.order = list(reversed(first.order))
    s = pl.compute_signals(ctx, 0, first)
    assert s.order_differs_from_rules and not s.multi_column
    assert sp.refine_page(ctx, 0, first, s) is first
    assert llm.calls == []


# ---------------------------------------------------------------- role check

def test_role_check_two_far_targets_two_crops(two_pdf):
    seen = []

    def responder(messages, **kw):
        tid = enum_of({"json_schema": kw["json_schema"]})
        seen.append((tid, messages))
        return {"blocks": [{"id": t, "role": "paragraph"} for t in tid]}

    llm = FakeLLM(responder)
    ctx = fresh(two_pdf, llm)
    first = first_of(ctx, 0, roles={"b004": "other", "b009": "other"})
    out = sp.refine_page(ctx, 0, first, sig())
    assert [t for t, _ in seen] == [["b004"], ["b009"]]
    for call in llm.calls:
        assert call["stage"] == "second_pass" and call["max_tokens"] == 216
    for tid, msgs in seen:
        text = msgs[1]["content"][1]["text"]
        assert f"{tid[0]} | " in text and "target" in text and "context" in text
        img = Image.open(io.BytesIO(bytes_of(msgs)))
        assert img.width < 1700 and img.height < 1700          # a crop, not the page
    assert out.roles[B(0, "b004")] == "paragraph" and out.roles[B(0, "b009")] == "paragraph"
    (d,) = diags(ctx, "role_second_pass")
    assert d.message.startswith("2 roles changed")


def bytes_of(msgs) -> bytes:
    import base64
    url = msgs[1]["content"][0]["image_url"]["url"]
    return base64.b64decode(url.split(",", 1)[1])


def test_role_check_close_targets_one_crop_and_context(two_pdf):
    llm = FakeLLM(lambda m, **kw: {"blocks": []})
    ctx = fresh(two_pdf, llm)
    first = first_of(ctx, 0, roles={"b007": "other", "b008": "other"})
    sp.refine_page(ctx, 0, first, sig())
    (call,) = llm.calls
    assert enum_of(call) == ["b007", "b008"]
    text = call["messages"][1]["content"][1]["text"]
    # every block intersecting the crop is listed; the right-column block too
    assert "b009 | " in text and "b013 | " in text and "b007 | " in text


def test_role_check_columns_split_groups_and_region_cap(two_pdf):
    llm = FakeLLM(lambda m, **kw: {"blocks": []})
    ctx = fresh(two_pdf, llm)
    roles = {"b004": "other", "b009": "other", "b013": "other"}
    sp.refine_page(ctx, 0, first_of(ctx, 0, roles=roles), sig())
    assert len(llm.calls) == 2                               # max_regions_per_page = 2
    assert [enum_of(c) for c in llm.calls] == [["b004"], ["b009"]]

    llm = FakeLLM(lambda m, **kw: {"blocks": []})
    ctx = fresh(two_pdf, llm, second_pass={"max_regions_per_page": 3})
    sp.refine_page(ctx, 0, first_of(ctx, 0, roles=roles), sig())
    assert [enum_of(c) for c in llm.calls] == [["b004"], ["b009"], ["b013"]]

    # same y range, different column -> separate groups
    ctx = fresh(two_pdf, None)
    g = sp.group_targets(ctx, 0, [B(0, "b007"), B(0, "b011")])
    assert g == [[B(0, "b007")], [B(0, "b011")]]


def test_role_check_answer_replaces_role_level_cont(two_pdf):
    llm = FakeLLM([{"blocks": [{"id": "b009", "role": "heading", "level": 2}]},
                   ])
    ctx = fresh(two_pdf, llm)
    first = first_of(ctx, 0, roles={"b009": "other"})
    first.cont.add(B(0, "b009"))
    out = sp.refine_page(ctx, 0, first, sig())
    i = B(0, "b009")
    assert out.roles[i] == "heading" and out.levels[i] == 2 and i not in out.cont
    assert first.roles[i] == "other" and i in first.cont       # input untouched

    llm = FakeLLM([{"blocks": [{"id": "b009", "role": "paragraph", "cont": True}]}])
    ctx = fresh(two_pdf, llm)
    out = sp.refine_page(ctx, 0, first_of(ctx, 0, roles={"b009": "other"}), sig())
    assert out.roles[i] == "paragraph" and out.levels[i] is None and i in out.cont


def test_role_check_targets_union_minus_protected(two_pdf):
    # b006 is a TOC heading: protected only under heading_policy "protected" (PKG-58)
    ctx = fresh(two_pdf, None, page_layout={"heading_policy": "protected"})
    first = first_of(ctx, 0, roles={"b011": "other"})
    # b006 / b015 are protected rule roles (conf 0.95): never targets
    t = sp.role_targets(ctx, first, sig(repaired=[B(0, "b008"), B(0, "b015")],
                                        dis=[B(0, "b006"), B(0, "b010")]))
    assert t == [B(0, "b008"), B(0, "b010"), B(0, "b011")]

    llm = FakeLLM([])
    ctx = fresh(two_pdf, llm, page_layout={"heading_policy": "protected"})
    assert sp.refine_page(ctx, 0, first_of(ctx, 0), sig(dis=[B(0, "b006")])).roles \
        == first_of(ctx, 0).roles
    assert llm.calls == []


def test_role_check_ignores_non_target_ids(two_pdf):
    ans = {"blocks": [{"id": "b008", "role": "equation"},
                      {"id": "b009", "role": "list_item"},
                      {"id": "b009", "role": "equation"},
                      {"id": "b007", "role": "bogus"}]}
    llm = FakeLLM([ans], validate=False)
    ctx = fresh(two_pdf, llm)
    first = first_of(ctx, 0, roles={"b009": "other"})
    out = sp.refine_page(ctx, 0, first, sig())
    assert out.roles[B(0, "b009")] == "list_item"            # first answer per id wins
    assert out.roles[B(0, "b008")] == first.roles[B(0, "b008")]
    assert out.roles[B(0, "b007")] == first.roles[B(0, "b007")]


def test_role_check_repaired_id_and_float_content(two_pdf):
    i = B(0, "b009")
    llm = FakeLLM([{"blocks": [{"id": "b009", "role": "paragraph"}]}])
    ctx = fresh(two_pdf, llm)
    first = first_of(ctx, 0)
    first.missing = [i]
    first.missing_frac = 1 / len(first.order)
    first.floats = [RawFloat(kind="figure", caption_ids=[], content_ids=[i, B(0, "b008")])]
    out = sp.refine_page(ctx, 0, first, sig(repaired=[i]))
    assert out.missing == [] and out.missing_frac == 0.0     # the VLM answered it
    assert out.floats[0].content_ids == [B(0, "b008")]       # the answer is final
    assert first.missing == [i] and i in first.floats[0].content_ids


# ---------------------------------------------------------------- budget / errors

def test_budget(two_pdf):
    llm = FakeLLM([{"order": RULE_FLOW}])
    ctx = fresh(two_pdf, llm, second_pass={"max_calls_per_paper": 1})
    first = first_of(ctx, 0, order=WRONG, roles={"b009": "other"})
    sp.refine_page(ctx, 0, first, sig(differs=True))         # order call, then no role call
    out = sp.refine_page(ctx, 0, first, sig(differs=True))   # nothing more
    assert len(llm.calls) == 1 and is_order_call(llm.calls[0])
    assert snapshot(out) == snapshot(first)
    (d,) = diags(ctx, "second_pass_budget")
    assert d.severity == "info"


@pytest.mark.parametrize("err", [LLMBadOutput("bad"), CacheMiss("miss"),
                                 LLMUnavailable("down")])
def test_llm_errors_leave_first_unchanged(two_pdf, err):
    llm = FakeLLM(lambda m, **kw: err)
    ctx = fresh(two_pdf, llm)
    first = first_of(ctx, 0, order=WRONG, roles={"b004": "other", "b009": "other"})
    before = snapshot(first)
    out = sp.refine_page(ctx, 0, first, sig(differs=True))
    assert snapshot(out) == before
    if isinstance(err, LLMUnavailable):
        assert len(llm.calls) == 1                            # no further calls
        assert sp.refine_page(ctx, 1, first_of(ctx, 1), sig(differs=True)) is not None
        assert len(llm.calls) == 1
    else:
        assert len(llm.calls) == 3                            # order + two crops
        assert "failed" in diags(ctx, "role_second_pass")[0].message


# ---------------------------------------------------------------- through the stage

def test_stage_uses_second_pass(two_pdf):
    """Stage 4 end to end: a wrong first-pass order is corrected by the order check."""
    from test_page_layout import page_of, rule_answer

    def responder(messages, **kw):
        if kw["stage"] == "second_pass":
            return {"order": RULE_FLOW}
        page = page_of(messages)
        return rule_answer(ctx, page, order=WRONG if page == 0 else None)

    ctx = fresh(two_pdf, None)
    ctx.llm = FakeLLM(responder)
    pl.run(ctx)
    assert ctx.page_order[0] == [B(0, s) for s in RULE_FLOW]
    assert ctx.llm.stats["second_pass"]["calls"] == 1
    assert ctx.prompt_versions["second_pass"] == "second_pass/v1"
    assert not diags(ctx, "order_disagreement")
    assert [d.message for d in diags(ctx, "order_second_pass")] == ["B"]


# ---------------------------------------------------------------- caption adjudication (PKG-128)
# synth_two_col page 1: b004 "Figure 1: ..." figure_caption (0.95), b009 "Table 1: ..."
# table_caption (0.95), b002 / b003 paragraphs (0.5)

AD = {"page_layout": {"caption_policy": "adjudicate"}}
# the key at "protected" (today's behaviour before PKG-139 phase V flipped the default)
OFF = {"page_layout": {"caption_policy": "protected"}}
FIG, TAB = B(1, "b004"), B(1, "b009")


def is_caption_call(call) -> bool:
    return call["prompt_version"] == prompt.CAPTION_VERSION


def answer_for(roles: dict[str, dict]):
    """Responder: caption calls answer `roles` ({short id: answer item}); others empty."""
    def fn(messages, **kw):
        if kw["prompt_version"] == prompt.CAPTION_VERSION:
            tid = enum_of({"json_schema": kw["json_schema"]})
            return {"blocks": [{"id": t, **roles[t]} for t in tid if t in roles]}
        return {"blocks": []}
    return fn


def test_caption_policy_key():
    assert Config().page_layout.caption_policy == "adjudicate"  # default since PKG-139 phase V
    assert Config(**AD).page_layout.caption_policy == "adjudicate"
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Config(page_layout={"caption_policy": "vlm"})


def test_caption_targets(two_pdf):
    ctx = fresh(two_pdf, None, **OFF)
    first = first_of(ctx, 1, roles={"b004": "paragraph", "b009": "paragraph"})
    assert sp.caption_targets(ctx, first) == []                    # key off
    ctx = fresh(two_pdf, None, **AD)
    assert sp.caption_targets(ctx, first) == [FIG, TAB]
    # the VLM agrees (caption role) or calls it a non-flow role: no target
    assert sp.caption_targets(ctx, first_of(ctx, 1)) == []
    assert sp.caption_targets(ctx, first_of(ctx, 1, roles={"b004": "footnote"})) == []
    # a VLM float that lists the block as its caption: no target
    f = first_of(ctx, 1, roles={"b004": "paragraph", "b009": "paragraph"})
    f.floats = [RawFloat(kind="table", caption_ids=[TAB], content_ids=[])]
    assert sp.caption_targets(ctx, f) == [FIG]
    # a repaired id has no VLM role
    f = first_of(ctx, 1, roles={"b004": "paragraph"})
    f.missing = [FIG]
    assert sp.caption_targets(ctx, f) == []
    # below protect_conf the caption is not protected: the VLM already wins, no target
    ctx = fresh(two_pdf, None, page_layout={"caption_policy": "adjudicate", "protect_conf": 0.99})
    assert sp.caption_targets(ctx, first) == []
    # hybrid / rules pages have no adjudication targets
    for pol in ("hybrid", "rules"):
        ctx = fresh(two_pdf, None, role_policy=pol, **AD)
        assert sp.caption_targets(ctx, first) == []


def test_caption_request_is_the_role_request_plus_one_sentence(two_pdf):
    llm = FakeLLM(answer_for({"b004": {"role": "paragraph"}}))
    ctx = fresh(two_pdf, llm, **AD)
    first = first_of(ctx, 1, roles={"b004": "paragraph"})
    sp.refine_page(ctx, 1, first, sig())
    (call,) = llm.calls
    assert call["stage"] == "second_pass" and call["prompt_version"] == "second_pass/v1+caption"
    assert enum_of(call) == ["b004"] and call["max_tokens"] == prompt.role_max_tokens(1)
    assert call["messages"][0] == {"role": "system", "content": prompt.SYSTEM_ROLE}
    text = call["messages"][1]["content"][1]["text"]
    assert text.count(prompt.CAPTION_QUESTION) == 1 and "b004 | " in text
    # the same group as a plain role-check request differs by that sentence only
    plain = sp.roles_request(ctx, 1, [FIG], list(first.order))
    ptext = plain.messages[1]["content"][1]["text"]
    assert text == ptext.replace("\n\nGive the role", "\n\n" + prompt.CAPTION_QUESTION
                                 + "\n\nGive the role")
    assert plain.prompt_version == prompt.VERSION
    assert plain.messages[1]["content"][0] == call["messages"][1]["content"][0]   # same crop
    assert ctx.prompt_versions == {"second_pass_caption": "second_pass/v1+caption"}
    assert "role_second_pass" not in {d.code for d in ctx.doc.diagnostics}


def test_caption_question_is_generic():
    import re
    q = prompt.CAPTION_QUESTION
    assert "figure or table label" in q.lower() and "running text" in q.lower()
    # one sentence; names both caption roles and a body role from the schema enum
    assert q.count(".") == 1 and q.endswith(".")
    assert all(r in q for r in ("figure_caption", "table_caption", "paragraph"))
    assert all(r in prompt.ROLES for r in ("figure_caption", "table_caption", "paragraph"))
    # no digits, no quoted text, no label example (no benchmark content can be in it)
    assert not re.search(r"\d", q) and '"' not in q and "'" not in q
    assert prompt.CAPTION_VERSION == prompt.VERSION + "+caption" != prompt.VERSION
    assert prompt.CAPTION_QUESTION not in prompt.SYSTEM_ROLE


def test_caption_to_flow_with_cont(two_pdf):
    llm = FakeLLM(answer_for({"b004": {"role": "paragraph", "cont": True}}))
    ctx = fresh(two_pdf, llm, **AD)
    first = first_of(ctx, 1, roles={"b004": "paragraph"})
    first.floats = [RawFloat(kind="figure", caption_ids=[], content_ids=[FIG, B(1, "b003")])]
    before = snapshot(first)
    out = sp.refine_page(ctx, 1, first, sig())
    assert out.caption_flow == {FIG} and out.roles[FIG] == "paragraph" and FIG in out.cont
    assert out.floats[0].content_ids == [B(1, "b003")]          # the answer is final
    assert snapshot(first) == before and first.caption_flow == set()
    (d,) = diags(ctx, "caption_adjudicated")
    assert d.severity == "info" and d.page == 1
    assert d.message.startswith("1 targets, 1 to flow, 0 kept as caption, 0 unadjudicated")
    assert d.message.endswith("1 answers equal the first-pass role")
    assert not diags(ctx, "caption_unadjudicated")


@pytest.mark.parametrize("role", ["figure_caption", "table_caption"])
def test_caption_kept(two_pdf, role):
    llm = FakeLLM(answer_for({"b004": {"role": role}}))
    ctx = fresh(two_pdf, llm, **AD)
    first = first_of(ctx, 1, roles={"b004": "paragraph"})
    assert sp.refine_page(ctx, 1, first, sig()) is first
    (d,) = diags(ctx, "caption_adjudicated")
    assert d.message.startswith("1 targets, 0 to flow, 1 kept as caption, 0 unadjudicated")
    assert not diags(ctx, "caption_unadjudicated")


def _unadjudicated(ctx) -> list[tuple[str, str]]:
    return [(d.block_id, d.message.rsplit("(", 1)[1].rstrip(")"))
            for d in diags(ctx, "caption_unadjudicated")]


@pytest.mark.parametrize("responder,reason", [
    (answer_for({"b004": {"role": "footnote"}}), "other_role"),
    (answer_for({"b004": {"role": "page_footer"}}), "other_role"),
    (answer_for({}), "no_answer"),
    (lambda m, **kw: LLMBadOutput("bad"), "no_answer"),
    (lambda m, **kw: CacheMiss("miss"), "no_answer"),
    (lambda m, **kw: LLMUnavailable("down"), "no_answer"),
])
def test_caption_unadjudicated_reasons(two_pdf, responder, reason):
    llm = FakeLLM(responder)
    ctx = fresh(two_pdf, llm, **AD)
    first = first_of(ctx, 1, roles={"b004": "paragraph"})
    assert snapshot(sp.refine_page(ctx, 1, first, sig())) == snapshot(first)
    assert len(llm.calls) == 1
    assert _unadjudicated(ctx) == [(FIG, reason)]
    (d,) = diags(ctx, "caption_adjudicated")
    assert "0 to flow, 0 kept as caption, 1 unadjudicated" in d.message


def test_caption_unadjudicated_budget_and_disabled(two_pdf):
    # the regular role-check group takes the last call of the budget: budget
    llm = FakeLLM(answer_for({}))
    ctx = fresh(two_pdf, llm, second_pass={"max_calls_per_paper": 1}, **AD)
    first = first_of(ctx, 1, roles={"b002": "other", "b004": "paragraph"})
    sp.refine_page(ctx, 1, first, sig())
    assert len(llm.calls) == 1 and not is_caption_call(llm.calls[0])
    assert _unadjudicated(ctx) == [(FIG, "budget")]
    # beyond max_regions_per_page caption groups: budget
    llm = FakeLLM(answer_for({"b004": {"role": "paragraph"}}))
    ctx = fresh(two_pdf, llm, second_pass={"max_regions_per_page": 1}, **AD)
    first = first_of(ctx, 1, roles={"b004": "paragraph", "b009": "paragraph"})
    out = sp.refine_page(ctx, 1, first, sig())
    assert [enum_of(c) for c in llm.calls] == [["b004"]]
    assert out.caption_flow == {FIG} and _unadjudicated(ctx) == [(TAB, "budget")]
    # second pass disabled / role check off: no call, no_answer
    for cfg in ({"enabled": False}, {"role_check": False}):
        llm = FakeLLM([])
        ctx = fresh(two_pdf, llm, second_pass=cfg, **AD)
        first = first_of(ctx, 1, roles={"b004": "paragraph"})
        assert sp.refine_page(ctx, 1, first, sig()) is first
        assert llm.calls == [] and _unadjudicated(ctx) == [(FIG, "no_answer")]


def test_caption_groups_after_regular_groups_and_regular_requests_identical(two_pdf):
    """A page with both kinds of target: the regular requests are byte-identical with the key
    on or off; the caption group comes after them; the plan builds the same requests."""
    roles = {"b002": "other", "b004": "paragraph", "b009": "paragraph"}
    off = FakeLLM(answer_for({}))
    ctx = fresh(two_pdf, off, **OFF)
    sp.refine_page(ctx, 1, first_of(ctx, 1, roles=roles), sig())
    on = FakeLLM(answer_for({"b004": {"role": "paragraph"}, "b009": {"role": "table_caption"}}))
    ctx_on = fresh(two_pdf, on, **AD)
    out = sp.refine_page(ctx_on, 1, first_of(ctx_on, 1, roles=roles), sig())
    n = len(off.calls)
    assert n >= 1 and not any(is_caption_call(c) for c in off.calls)
    assert on.calls[:n] == off.calls                                  # byte-identical
    assert [enum_of(c) for c in on.calls[n:]] == [["b004"], ["b009"]]
    assert all(is_caption_call(c) for c in on.calls[n:])
    assert out.caption_flow == {FIG}
    assert ctx_on.prompt_versions == {"second_pass": "second_pass/v1",
                                      "second_pass_caption": "second_pass/v1+caption"}
    # the prefetch plan issues exactly the serial requests, in the same order
    ctx_p = fresh(two_pdf, FakeLLM([]), **AD)
    reqs, left = sp.plan_page(ctx_p, 1, first_of(ctx_p, 1, roles=roles), sig(), 30)
    assert left == 30 - len(on.calls)
    assert [(r.messages, r.kwargs()) for r in reqs] == \
        [(c["messages"], {k: v for k, v in c.items() if k != "messages"}) for c in on.calls]
    ctx_p = fresh(two_pdf, FakeLLM([]), **OFF)
    reqs, _ = sp.plan_page(ctx_p, 1, first_of(ctx_p, 1, roles=roles), sig(), 30)
    assert len(reqs) == n


def _stage(two_pdf, caption_answer: dict | None, **cfg):
    """Stage 4 end to end on synth_two_col: the first pass calls b004 running text (with
    cont), the caption call answers `caption_answer`; then stage figures."""
    from paperparse.stages import figures as fig
    from test_page_layout import page_of, rule_answer

    def responder(messages, **kw):
        if kw["stage"] == "second_pass":
            tid = enum_of({"json_schema": kw["json_schema"]})
            assert kw["prompt_version"] == prompt.CAPTION_VERSION and tid == ["b004"]
            return {"blocks": [{"id": "b004", **caption_answer}]} if caption_answer else \
                {"blocks": []}
        page = page_of(messages)
        if page == 1:
            return rule_answer(ctx, 1, roles={"b004": "paragraph"}, cont={"b004"})
        return rule_answer(ctx, page)

    ctx = fresh(two_pdf, None, **cfg)
    ctx.llm = FakeLLM(responder)
    pl.run(ctx)
    fig.run(ctx)
    return ctx


def _state_of(ctx):
    d = ctx.doc
    return ([(b.id, b.role, b.role_source, b.role_alt) for b in d.blocks],
            {k: list(v) for k, v in ctx.page_order.items()}, dict(ctx.cont),
            [(r.kind, r.caption_ids, r.content_ids) for p in sorted(ctx.regions)
             for r in ctx.regions[p]],
            [(f.id, f.label, f.caption_block_ids, f.caption_text) for f in d.figures])


def test_stage_caption_to_flow_joins_the_flow(two_pdf):
    ctx = _stage(two_pdf, {"role": "paragraph", "cont": True}, **AD)
    b = ctx.doc.block(FIG)
    assert (b.role, b.role_source, b.role_alt) == ("paragraph", "vlm", "figure_caption")
    assert FIG in ctx.page_order[1] and ctx.cont.get(FIG) is True
    k = ctx.page_order[1].index(FIG)
    assert ctx.doc.block(ctx.page_order[1][k - 1]).role == "paragraph"
    # no Figure, no caption-only float, in no caption id list
    assert ctx.doc.figures == []
    assert all(FIG not in r.caption_ids for p in ctx.regions for r in ctx.regions[p])
    assert ctx.llm.stats["second_pass"]["calls"] == 1
    # the protected value (pre-PKG-139 default): a caption-only figure from b004
    off = _stage(two_pdf, None, **OFF)
    assert off.doc.block(FIG).role == "figure_caption" and FIG not in off.page_order[1]
    assert [f.caption_block_ids for f in off.doc.figures] == [[FIG]]
    assert "second_pass" not in off.llm.stats


def test_stage_caption_kept_equals_today(two_pdf):
    # "today" = the protected value, the default before PKG-139 phase V
    off = _stage(two_pdf, None, **OFF)
    for ans in ({"role": "figure_caption"}, {"role": "footnote"}, None):
        on = _stage(two_pdf, ans, **AD)
        assert _state_of(on) == _state_of(off)
        codes = {d.code for d in on.doc.diagnostics} - {d.code for d in off.doc.diagnostics}
        assert codes <= {"caption_adjudicated", "caption_unadjudicated"}


def test_stage_table_caption_to_flow_yields_no_table(two_pdf):
    from paperparse.stages import tables as tb
    from test_page_layout import page_of, rule_answer

    def run(**cfg):
        def responder(messages, **kw):
            if kw["stage"] == "second_pass":
                return {"blocks": [{"id": "b009", "role": "paragraph"}]}
            if kw["stage"] in ("tables", "tables_verify"):
                return {"tables": []}
            page = page_of(messages)
            if page == 1:
                return rule_answer(ctx, 1, roles={"b009": "paragraph"})
            return rule_answer(ctx, page)
        ctx = fresh(two_pdf, None, **cfg)
        ctx.llm = FakeLLM(responder, validate=False)
        pl.run(ctx)
        tb.run(ctx)
        return ctx

    on = run(**AD)
    b = on.doc.block(TAB)
    assert (b.role, b.role_source) == ("paragraph", "vlm") and TAB in on.page_order[1]
    assert on.doc.tables == [] and not diags(on, "table_missing")
    assert "tables" not in on.llm.stats                          # no page to transcribe
    off = run(**OFF)
    assert off.doc.block(TAB).role == "table_caption"
    assert [d.block_id for d in diags(off, "table_missing")] == [TAB]


# ---------------------------------------------------------------- PKG-128 phase A: reviewer nit 3

def test_caption_answer_other_and_heading_go_to_flow(two_pdf):
    """`other` and `heading` are flow roles: the answer is final (scope item 5)."""
    llm = FakeLLM(answer_for({"b004": {"role": "other"},
                              "b009": {"role": "heading", "level": 2}}))
    ctx = fresh(two_pdf, llm, **AD)
    first = first_of(ctx, 1, roles={"b004": "paragraph", "b009": "paragraph"})
    out = sp.refine_page(ctx, 1, first, sig())
    assert out.caption_flow == {FIG, TAB}
    assert (out.roles[FIG], out.levels[FIG]) == ("other", None)
    assert (out.roles[TAB], out.levels[TAB]) == ("heading", 2)
    (d,) = diags(ctx, "caption_adjudicated")
    assert d.message.startswith("2 targets, 2 to flow, 0 kept as caption, 0 unadjudicated")
    assert d.message.endswith("0 answers equal the first-pass role")


def test_caption_unavailable_on_first_of_two_groups(two_pdf):
    llm = FakeLLM(lambda m, **kw: LLMUnavailable("down"))
    ctx = fresh(two_pdf, llm, **AD)
    first = first_of(ctx, 1, roles={"b004": "paragraph", "b009": "paragraph"})
    assert snapshot(sp.refine_page(ctx, 1, first, sig())) == snapshot(first)
    assert len(llm.calls) == 1                          # no call after the LLM went away
    assert sorted(_unadjudicated(ctx)) == [(FIG, "no_answer"), (TAB, "no_answer")]
    # later pages: no further call, the targets are unadjudicated (no_answer)
    assert sp.refine_page(ctx, 1, first, sig()) is first and len(llm.calls) == 1


def test_caption_to_flow_keeps_or_drops_the_runin_flag(two_pdf):
    for role, kept in (("paragraph", True), ("list_item", True), ("heading", False)):
        llm = FakeLLM(answer_for({"b004": {"role": role, **({"level": 1} if role == "heading" else {})}}))
        ctx = fresh(two_pdf, llm, **AD)
        first = first_of(ctx, 1, roles={"b004": "paragraph"})
        first.runin.add(FIG)
        out = sp.refine_page(ctx, 1, first, sig())
        assert (FIG in out.runin) is kept, role
        assert FIG in first.runin                        # input untouched
