"""PKG-58: run-in heads (`page_layout.runin`) and the heading policy
(`page_layout.heading_policy`). Synthetic spans / FakeLLM only; no real model.

Behaviour 1: the VLM flags a block that begins with a run-in head; the title extent is
the block's leading style run in the text layer; the block opens a Section whose title is
`block.text[s:e]` (verify I9), level by outline / VLM / dotted number / enclosing + 1,
clamped to 2..4. Behaviour 2: under `heading_policy: vlm` a rule heading is a guess.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from helpers_llm import schema_responder

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext, make_block
from paperparse.layout import runin, second_pass
from paperparse.llm import FakeLLM
from paperparse.llm.prompts import page_layout as prompt
from paperparse.model import Document, Page, PipelineInfo, SourceInfo, Zone
from paperparse.pdf.atoms import Char, DocAtoms, Line, PageAtoms, Span
from paperparse.pipeline import parse
from paperparse.render_md import render_markdown
from paperparse.stages import flow
from paperparse.stages import page_layout as pl
from paperparse.verify import verify

W = 5.0  # glyph width


# ---------------------------------------------------------------- synthetic atoms

def sp(text: str, x0: float, baseline: float, *, font: str = "ABCDEF+Times-Roman",
       bold: bool = False, italic: bool = False, math: bool = False, sup: bool = False,
       size: float = 10.0) -> Span:
    y0 = baseline - size
    chars = [Char(c=c, bbox=(x0 + i * W, y0, x0 + (i + 1) * W, baseline))
             for i, c in enumerate(text)]
    return Span(text=text, bbox=(x0, y0, x0 + len(text) * W, baseline), font=font,
                size=size, flags=0, color=0, origin=(x0, baseline), bold=bold,
                italic=italic, superscript=sup, math_font=math, chars=chars)


def run(parts: list[tuple[str, dict]], x0: float, baseline: float) -> list[Span]:
    """Consecutive spans on one baseline."""
    out, x = [], x0
    for text, kw in parts:
        out.append(sp(text, x, baseline, **kw))
        x += len(text) * W
    return out


def ln(lid: str, spans: list[Span], baseline: float) -> Line:
    return Line(id=lid, page=0, bbox=(min(s.bbox[0] for s in spans), baseline - 10,
                                      max(s.bbox[2] for s in spans), baseline),
                spans=spans, text="".join(s.text for s in spans), dir=(1.0, 0.0),
                baseline_y=baseline, src_block=0)


BOLD = {"font": "GHIJKL+Times-Bold", "bold": True}
REG: dict = {}
MATH = {"font": "MNOPQR+CMMI10", "math": True}


class Doc:
    """A one-page document: `blocks` = list of (lines, rule role, rule conf)."""

    def __init__(self, blocks: list[tuple[list[Line], str, float | None]], *,
                 cfg: dict | None = None, toc: list | None = None) -> None:
        lines = [x for b in blocks for x in b[0]]
        page = PageAtoms(index=0, width=600, height=800, rotation=0, text_layer="native",
                         lines=lines)
        self.cfg = Config.model_validate(cfg or {})
        ctx = ParseContext(pdf_path=Path("x.pdf"), config=self.cfg, llm=None)
        ctx.atoms = DocAtoms(path="x.pdf", sha256="0", pages=[page], toc=toc or [])
        ctx.lexicon = textnorm.build_lexicon(x.text for x in lines)
        doc = Document.empty(
            SourceInfo(path="x.pdf", sha256="0", n_pages=1, pdf_metadata={},
                       has_text_layer=True),
            PipelineInfo(version="0", model_tag=None, config_hash="0", prompt_versions={},
                         stage_methods={}, llm_stats={}))
        doc.pages = [Page(index=0, width=600, height=800, rotation=0, text_layer="native",
                          zones=[Zone(bbox=(0, 0, 600, 800), columns=[(0, 0, 600, 800)])])]
        ctx.doc = doc
        for k, (ls, role, conf) in enumerate(blocks):
            b = make_block(ctx, 0, k, ls)
            b.role = role  # type: ignore[assignment]
            b.role_conf = conf
            b.role_source = "rules"
            if role == "heading":
                b.level = 1
            doc.blocks.append(b)
        ctx.rule_order[0] = [b.id for b in doc.blocks]
        self.ctx = ctx
        self.doc = doc

    def ids(self) -> list[str]:
        return [b.id for b in self.doc.blocks]

    def layout(self, answer: dict, output: str = "per_block") -> pl.Validated:
        ctx = self.ctx
        raw = pl.parse_response(answer, output, ctx.config.page_layout.runin)
        rr = {b.id: b.role for b in self.doc.blocks}
        v = pl.validate(raw, self.ids(), self.ids(), rr, ctx.config)
        pl.apply(ctx, 0, v)
        return v

    def flow(self) -> None:
        flow.run(self.ctx)

    def diags(self, code: str) -> list:
        return [d for d in self.doc.diagnostics if d.code == code]

    def verify_errors(self) -> list:
        return [d for d in verify(self.doc, self.ctx.atoms, self.ctx.lexicon)
                if d.severity == "error"]


RUNIN_ON = {"page_layout": {"runin": True}}


def para_head_body(lid: str, head: str, body: str, baseline: float,
                   head_kw: dict = BOLD) -> list[Line]:
    """Head and body as spans of one text-layer line."""
    return [ln(lid, run([(head, head_kw), (body, REG)], 50, baseline), baseline)]


def plain(lid: str, text: str, baseline: float, kw: dict = REG) -> list[Line]:
    return [ln(lid, run([(text, kw)], 50, baseline), baseline)]


def blk(i: str, role: str, **kw) -> dict:
    return {"id": i, "role": role, **kw}


# ---------------------------------------------------------------- title span (decision 3)

def test_head_and_body_spans_of_one_line():
    d = Doc([(para_head_body("l0", "Training Details.", " We train the model.", 100),
              "paragraph", 0.5)], cfg=RUNIN_ON)
    b = d.doc.blocks[0]
    ts = runin.title_span(d.ctx, b)
    assert ts is not None and b.text[ts.start:ts.end] == "Training Details"
    assert not ts.has_script and not ts.whole_block


def test_head_own_line_on_body_baseline():
    head = ln("l0", run([("Setup:", BOLD)], 50, 100), 100)
    body = ln("l1", run([("we use two GPUs.", REG)], 85, 100.4), 100.4)
    d = Doc([([head, body], "paragraph", 0.5)], cfg=RUNIN_ON)
    b = d.doc.blocks[0]
    ts = runin.title_span(d.ctx, b)
    assert ts is not None and b.text[ts.start:ts.end] == "Setup"


def test_math_span_inside_title_does_not_cut_it():
    spans = run([("Effect of ", BOLD), ("α", MATH), (" on loss.", BOLD),
                 (" The body text.", REG)], 50, 100)
    d = Doc([([ln("l0", spans, 100)], "paragraph", 0.5)], cfg=RUNIN_ON)
    b = d.doc.blocks[0]
    ts = runin.title_span(d.ctx, b)
    assert ts is not None and b.text[ts.start:ts.end] == "Effect of α on loss"
    assert ts.has_script


def test_title_run_wraps_to_second_line():
    l0 = ln("l0", run([("A Rather Long Title That", BOLD)], 50, 100), 100)
    l1 = ln("l1", run([("Wraps.", BOLD), (" Then the body follows.", REG)], 50, 112), 112)
    d = Doc([([l0, l1], "paragraph", 0.5)], cfg=RUNIN_ON)
    b = d.doc.blocks[0]
    ts = runin.title_span(d.ctx, b)
    assert ts is not None and b.text[ts.start:ts.end] == "A Rather Long Title That Wraps"


def test_subset_prefix_and_size_ignored_whitespace_span_neutral():
    spans = run([("Model", {"font": "AAAAAA+Times-Bold", "bold": True}),
                 (" ", REG),
                 ("Choice.", {"font": "BBBBBB+Times-Bold", "bold": True, "size": 11.0}),
                 (" Body.", REG)], 50, 100)
    d = Doc([([ln("l0", spans, 100)], "paragraph", 0.5)], cfg=RUNIN_ON)
    b = d.doc.blocks[0]
    ts = runin.title_span(d.ctx, b)
    assert ts is not None and b.text[ts.start:ts.end] == "Model Choice"


def test_whole_multiline_block_in_one_style_is_ignored():
    l0 = ln("l0", run([("All of this paragraph is set", REG)], 50, 100), 100)
    l1 = ln("l1", run([("in one typeface only.", REG)], 50, 112), 112)
    d = Doc([([l0, l1], "paragraph", 0.5)], cfg=RUNIN_ON)
    assert runin.title_span(d.ctx, d.doc.blocks[0]) is None
    d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    assert d.doc.blocks[0].runin_span is None
    assert len(d.diags("runin_no_style_boundary")) == 1
    d.flow()
    assert all(s.title_span is None for s in d.doc.sections)


# ---------------------------------------------------------------- page_layout + flow

def test_runin_paragraph_opens_section_and_stays_in_flow():
    d = Doc([(plain("l0", "3 Method", 60, BOLD), "heading", 0.5),
             (plain("l1", "Intro text of the method.", 80), "paragraph", 0.5),
             (para_head_body("l2", "Training Details.", " We train the model.", 100),
              "paragraph", 0.5)], cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "heading", level=1), blk("b001", "paragraph"),
                         blk("b002", "paragraph", runin=True)], "floats": []})
    d.flow()
    b2 = d.doc.blocks[2]
    assert b2.role == "paragraph" and b2.runin_span == (0, len("Training Details"))
    sec = next(s for s in d.doc.sections if s.title_span is not None)
    assert (sec.number, sec.title, sec.level) == (None, "Training Details", 2)
    assert sec.heading_block_id == b2.id and sec.heading_block_ids == [b2.id]
    assert sec.block_ids == [b2.id]
    parent = next(s for s in d.doc.sections if s.title == "Method")
    assert sec.parent == parent.id and parent.block_ids == ["p000-b000", "p000-b001"]
    assert b2.section_id == sec.id and b2.order is not None
    assert not d.verify_errors()
    assert len(d.diags("runin_section")) == 1


def test_title_only_block_with_cont():
    d = Doc([(plain("l0", "Ablations.", 100, BOLD), "paragraph", 0.5),
             (plain("l1", "We remove each part in turn.", 100.2), "paragraph", 0.5)],
            cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "paragraph", runin=True),
                         blk("b001", "paragraph", cont=True)], "floats": []})
    d.flow()
    h, body = d.doc.blocks
    assert h.runin_span == (0, len("Ablations"))
    assert h.continues_to == body.id
    sec = next(s for s in d.doc.sections if s.title_span is not None)
    assert sec.title == "Ablations" and sec.block_ids == [h.id, body.id]
    assert not d.verify_errors()


def test_heading_with_runin_and_boundary_becomes_paragraph():
    d = Doc([(para_head_body("l0", "Results.", " The scores rise.", 100), "heading", 0.5)],
            cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "heading", level=3, runin=True)], "floats": []})
    b = d.doc.blocks[0]
    assert (b.role, b.role_source, b.level) == ("paragraph", "vlm", None)
    assert b.runin_span == (0, len("Results"))
    assert len(d.diags("runin_heading_split")) == 1
    d.flow()
    sec = d.doc.sections[-1]
    assert (sec.title, sec.level) == ("Results", 3)
    assert not d.verify_errors()


def test_heading_with_runin_without_boundary_stays_heading():
    d = Doc([(plain("l0", "4 Results", 100, BOLD), "heading", 0.5)], cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "heading", level=1, runin=True)], "floats": []})
    b = d.doc.blocks[0]
    assert b.role == "heading" and b.runin_span is None and b.level == 1
    assert len(d.diags("runin_no_style_boundary")) == 1
    d.flow()
    assert d.doc.sections[-1].title_span is None
    assert not d.verify_errors()


def test_list_item_enumerator_is_the_number():
    d = Doc([(para_head_body("l0", "1) Compute Budget:", " we cap it.", 100), "list_item",
              0.5)], cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "list_item", runin=True)], "floats": []})
    d.flow()
    sec = d.doc.sections[-1]
    assert (sec.number, sec.title) == ("1)", "Compute Budget")
    assert not d.verify_errors()


def test_split_runin_title_keeps_own_line_split():
    assert flow.split_runin_title("a) Robustness") == ("a)", "Robustness")
    assert flow.split_runin_title("3.2.1 Data") == ("3.2.1", "Data")
    assert flow.split_runin_title("Data Sets") == (None, "Data Sets")
    # the own-line split is unchanged: "1)" is not a number there
    assert flow.split_heading("1) Robustness") == (None, "1) Robustness")


def test_flag_on_caption_dropped():
    d = Doc([(para_head_body("l0", "Figure 2:", " A plot.", 100), "paragraph", 0.5)],
            cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "figure_caption", runin=True)], "floats": []})
    assert d.doc.blocks[0].runin_span is None
    assert len(d.diags("runin_wrong_role")) == 1


def _levels_doc(vlm_levels: list[int | None], heads: list[str], own_level: int = 2,
                toc: list | None = None) -> Doc:
    blocks = [(plain("l0", "2.1 Setting", 60, BOLD), "heading", 0.5)]
    for k, h in enumerate(heads):
        blocks.append((para_head_body(f"l{k + 1}", h, " Body text here.", 80 + 20 * k),
                       "paragraph", 0.5))
    d = Doc(blocks, cfg=RUNIN_ON, toc=toc)
    ans = [blk("b000", "heading", level=own_level)]
    for k, lv in enumerate(vlm_levels):
        e = blk(f"b{k + 1:03d}", "paragraph", runin=True)
        if lv is not None:
            e["level"] = lv
        ans.append(e)
    d.layout({"blocks": ans, "floats": []})
    d.flow()
    return d


def test_levels_vlm_number_enclosing_and_clamp():
    d = _levels_doc([4, None, None, 1], ["Alpha.", "2.1.3 Beta.", "Gamma.", "Delta."])
    secs = {s.title: s for s in d.doc.sections}
    assert secs["Setting"].level == 2
    assert secs["Alpha"].level == 4                 # VLM level
    assert secs["Beta"].level == 3                  # dotted number depth
    assert secs["Gamma"].level == 3                 # enclosing own-line heading + 1
    assert secs["Delta"].level == 2                 # VLM 1 clamped to 2
    srcs = [d_.message.rsplit(" ", 1)[-1] for d_ in d.diags("runin_section")]
    assert srcs == ["vlm", "number", "enclosing", "vlm"]
    assert not d.verify_errors()


def test_consecutive_runin_heads_are_siblings_nested_under_own_line():
    d = _levels_doc([None, None], ["First.", "Second."], own_level=2)
    secs = {s.title: s for s in d.doc.sections}
    assert secs["First"].level == secs["Second"].level == 3
    assert secs["First"].parent == secs["Setting"].id
    assert secs["Second"].parent == secs["Setting"].id
    assert secs["Setting"].children == [secs["First"].id, secs["Second"].id]


def test_level_from_outline_first():
    d = _levels_doc([4], ["Alpha."], toc=[(1, "2.1 Setting", 0), (3, "Alpha", 0)])
    secs = {s.title: s for s in d.doc.sections}
    assert secs["Alpha"].level == 3 and secs["Alpha"].toc_match is True


def test_i9_runin_pass_and_fail():
    d = Doc([(para_head_body("l0", "Results.", " The scores rise.", 100), "paragraph",
              0.5)], cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    d.flow()
    assert not d.verify_errors()
    sec = d.doc.sections[-1]
    sec.title = "Resolts"
    errs = d.verify_errors()
    assert [e.code for e in errs] == ["derived_text_mismatch"]
    sec.title = "Results"
    sec.title_span = (0, 999)
    assert [e.code for e in d.verify_errors()] == ["derived_text_mismatch"]


def test_split_output_runin_list():
    d = Doc([(plain("l0", "Intro.", 80), "paragraph", 0.5),
             (para_head_body("l1", "Results.", " The scores rise.", 100), "paragraph",
              0.5)], cfg=RUNIN_ON)
    ans = {"order": ["b000", "b001"], "roles": [{"id": "b001", "role": "paragraph",
                                                 "level": 4}],
           "cont": [], "runin": ["b001"], "floats": []}
    v = d.layout(ans, output="split")
    assert v.runin == {"p000-b001"} and v.runin_levels == {"p000-b001": 4}
    d.flow()
    assert d.doc.sections[-1].level == 4 and d.doc.sections[-1].title == "Results"


def test_runin_flag_ignored_when_key_off():
    d = Doc([(para_head_body("l0", "Results.", " The scores rise.", 100), "paragraph",
              0.5)], cfg={"page_layout": {"runin": False}})
    v = d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    assert v.runin == set() and d.doc.blocks[0].runin_span is None


def test_render_md_runin_section_has_no_heading_line():
    d = Doc([(plain("l0", "3 Method", 60, BOLD), "heading", 0.5),
             (para_head_body("l1", "Training Details.", " We train the model.", 100),
              "paragraph", 0.5)], cfg=RUNIN_ON)
    d.layout({"blocks": [blk("b000", "heading", level=1),
                         blk("b001", "paragraph", runin=True)], "floats": []})
    d.flow()
    md = render_markdown(d.doc)
    assert md.count("Training Details") == 1
    assert "# Training Details" not in md and "## 3 Method" in md
    sec = d.doc.sections[-1]
    assert f'<a id="{sec.id}"></a>' in md


def test_second_pass_role_change_drops_runin(monkeypatch):
    d = Doc([(para_head_body("l0", "Alpha.", " Body.", 100), "paragraph", 0.5),
              (para_head_body("l1", "Beta.", " Body.", 120), "paragraph", 0.5),
              (para_head_body("l2", "Gamma.", " Body.", 140), "paragraph", 0.5)],
             cfg=RUNIN_ON)
    ids = d.ids()
    v = pl.Validated(order=ids, roles={i: "other" for i in ids},
                     levels={i: None for i in ids}, cont=set(), floats=[], missing=[],
                     problems=[], missing_frac=0.0, runin=set(ids),
                     runin_levels={i: None for i in ids})
    sig = pl.Signals(repaired_ids=[], order_differs_from_rules=False, multi_column=False,
                     disagreements=[])
    ans = {ids[0]: ("heading", 2, False), ids[1]: ("list_item", None, False),
           ids[2]: ("other", None, False)}
    monkeypatch.setattr(second_pass, "_ask_roles",
                        lambda ctx, page, group, page_ids: {i: ans[i] for i in group})
    out = second_pass.role_check(d.ctx, 0, v, sig)
    # changed to heading: flag lost; changed to list_item: kept; unchanged: kept
    assert out.runin == {ids[1], ids[2]}
    assert v.runin == set(ids)  # the first-pass result is not mutated


# ---------------------------------------------------------------- prompt / key off

def test_prompt_version_and_schema_runin():
    assert prompt.prompt_version("prior=role+order", "per_block") == \
        "page_layout/v2+prior=role+order+per_block"
    assert prompt.prompt_version("prior=role+order", "per_block", True).endswith("+runin")
    s0 = prompt.schema(["b000"], "per_block")
    s1 = prompt.schema(["b000"], "per_block", True)
    assert "runin" not in json.dumps(s0)
    assert s1["properties"]["blocks"]["items"]["properties"]["runin"] == {
        "type": "boolean", "enum": [True]}
    sp0, sp1 = prompt.schema(["b000"], "split"), prompt.schema(["b000"], "split", True)
    assert "runin" not in json.dumps(sp0)
    assert list(sp1["properties"]) == ["order", "roles", "cont", "runin", "floats"]
    assert "runin" not in sp1["required"]
    assert "runin" not in prompt.SYSTEM_PER_BLOCK and "runin" not in prompt.SYSTEM_SPLIT
    for sysp in (prompt.SYSTEM_PER_BLOCK_RUNIN, prompt.SYSTEM_SPLIT_RUNIN):
        assert "runin" in sysp and "own line or lines" in sysp


# sha256 of the key-off system prompts as before PKG-58 (byte-identical request bodies)
SYSTEM_SHA_PRE_PKG58 = {
    "per_block": "092cca06b4dba530809c3fb77aa8266295c7612314b2ebb404ac41bc4451ec98",
    "split": "000433e5b01b0f45a00f71cb90590f731b81abde43d558c651ba3dc18fc22a62",
}


def test_key_off_system_prompts_unchanged():
    for out, want in SYSTEM_SHA_PRE_PKG58.items():
        got = hashlib.sha256(prompt.system_prompt(out).encode()).hexdigest()
        assert got == want, out


def _fake_parse(pdf: Path, cfg: dict) -> tuple[dict, FakeLLM]:
    llm = FakeLLM(schema_responder(), max_concurrency=1)
    doc = parse(pdf, Config.model_validate(cfg), llm=llm)
    d = json.loads(doc.model_dump_json())
    d["source"]["path"] = "x.pdf"
    return d, llm


@pytest.fixture
def attention_pdf_path(repo_root) -> Path:
    path = repo_root / "papers" / "attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    return path


KEY_OFF = {"page_layout": {"runin": False, "heading_policy": "protected"}}


def test_key_off_document_and_requests(attention_pdf_path):
    # the pre-PKG-58 request bodies / document were checked byte for byte at dispatch
    # (pkg58-work/keyoff-ref); here: key off emits no run-in field, schema or prompt text
    d_def, l_def = _fake_parse(attention_pdf_path, KEY_OFF)
    d_off, l_off = _fake_parse(attention_pdf_path,
                               {"page_layout": {"heading_policy": "protected",
                                                "runin": False}})
    assert d_def == d_off
    assert [c["messages"] for c in l_def.calls] == [c["messages"] for c in l_off.calls]
    raw = json.dumps(d_def)
    assert "runin_span" not in raw and "title_span" not in raw
    for c in l_def.calls:
        assert "runin" not in json.dumps(c.get("json_schema") or {})
        assert "runin" not in json.dumps(c["messages"][0])
    assert d_def["pipeline"]["prompt_versions"]["page_layout"] == \
        "page_layout/v2+prior=role+order+per_block"


def test_key_on_fake_llm_parses_and_verifies(attention_pdf_path):
    d, llm = _fake_parse(attention_pdf_path, RUNIN_ON)
    assert d["pipeline"]["prompt_versions"]["page_layout"].endswith("+runin")
    assert not [x for x in d["diagnostics"] if x["severity"] == "error"]
    doc = Document.model_validate(d)
    md = render_markdown(doc)
    for s in doc.sections:
        if s.title_span is not None:
            b = doc.block(s.heading_block_id)
            assert b.role in ("paragraph", "list_item") and b.runin_span == s.title_span
            assert f'<a id="{s.id}"></a>' in md


# ---------------------------------------------------------------- behaviour 2

def _policy_doc(policy: str, rule_conf: float = 0.95) -> Doc:
    return Doc([(plain("l0", "Related Work", 60, BOLD), "heading", rule_conf),
                (plain("l1", "Body text.", 80), "paragraph", 0.5)],
               cfg={"page_layout": {"heading_policy": policy}})


@pytest.mark.parametrize("policy,want", [("protected", "heading"), ("vlm", "paragraph")])
def test_outline_heading_vs_vlm_paragraph(policy, want):
    d = _policy_doc(policy)
    d.layout({"blocks": [blk("b000", "paragraph"), blk("b001", "paragraph")],
              "floats": []})
    b = d.doc.blocks[0]
    assert b.role == want
    assert b.role_source == ("rules" if policy == "protected" else "vlm")


def test_vlm_heading_without_rule_guess_unchanged():
    for policy in ("protected", "vlm"):
        d = _policy_doc(policy, rule_conf=None)  # type: ignore[arg-type]
        d.doc.blocks[0].role = "unknown"
        d.layout({"blocks": [blk("b000", "heading", level=2), blk("b001", "paragraph")],
                  "floats": []})
        b = d.doc.blocks[0]
        assert (b.role, b.level, b.role_source) == ("heading", 2, "vlm")


def test_heading_policy_vlm_unprotects_second_pass_targets():
    for policy, protected in (("protected", True), ("vlm", False)):
        d = _policy_doc(policy)
        b = d.doc.blocks[0]
        assert second_pass._protected(d.ctx, b) is protected
        v = pl.Validated(order=d.ids(), roles={i: "other" for i in d.ids()},
                         levels={i: None for i in d.ids()}, cont=set(), floats=[],
                         missing=[], problems=[], missing_frac=0.0)
        sig = pl.Signals(repaired_ids=[], order_differs_from_rules=False,
                         multi_column=False, disagreements=[])
        targets = second_pass.role_targets(d.ctx, v, sig)
        assert (b.id in targets) is (not protected)


def test_heading_policy_keeps_page_layout_requests(attention_pdf_path):
    for runin_on in (False, True):
        _assert_same_layout_requests(attention_pdf_path, runin_on)


def _assert_same_layout_requests(attention_pdf_path, runin_on):
    _, l0 = _fake_parse(attention_pdf_path, {"page_layout": {"runin": runin_on}})
    _, l1 = _fake_parse(attention_pdf_path, {"page_layout": {"heading_policy": "vlm",
                                                             "runin": runin_on}})
    pl0 = [c for c in l0.calls if c["stage"] == "page_layout"]
    pl1 = [c for c in l1.calls if c["stage"] == "page_layout"]
    assert pl0 and [c["messages"] for c in pl0] == [c["messages"] for c in pl1]


# ---------------------------------------------------------------- PKG-67 runin_extent: vlm

from paperparse.llm import LLMError, LLMUnavailable  # noqa: E402
from paperparse.llm.prompts import runin_head as head_prompt  # noqa: E402

ITAL = {"font": "STUVWX+Times-Italic", "italic": True}
HEAD_ON = {"page_layout": {"runin": True, "runin_extent": "vlm"}}


def test_ground_head_pure():
    t = "2.3 Invented Title. The body follows here."
    want = (0, len("2.3 Invented Title"))         # 8d: closing period excluded
    assert runin.ground_head(t, "2.3 Invented Title.") == want
    assert runin.ground_head(t, "2.3 Invented Title") == want       # period as printed
    assert runin.ground_head(t, "2.3  invented\ntitle") == want     # spacing / case
    assert runin.ground_head("Encoder: The encoder is", "Encoder") == (0, len("Encoder"))
    assert runin.ground_head("Results — the scores", "Results") == (0, len("Results —"))
    assert runin.ground_head(t, "Another Title.") is None
    assert runin.ground_head(t, "") is None and runin.ground_head(t, " .: ") is None
    assert runin.ground_head(t, t) == (0, len(t) - 1)               # whole block, no "."
    assert runin.ground_head(t, t + " extra") is None



# ---------------------------------------------------------------- PKG-67 amendment 8d

@pytest.mark.parametrize("head", ["4.1 Invented Heading.", "4.1 Invented Heading",
                                  "4.1 Invented Heading:"])
def test_ground_head_with_and_without_closing_period_same_span(head):
    t = "4.1 Invented Heading. A sentence follows."
    assert runin.ground_head(t, head) == (0, len("4.1 Invented Heading"))
    t2 = "Invented Heading: a sentence follows."
    assert runin.ground_head(t2, head.removeprefix("4.1 ")) == (0, len("Invented Heading"))


@pytest.mark.parametrize("text,head,want", [
    ("Invented Title.\u2014 The body follows.", "Invented Title.", "Invented Title.\u2014"),
    ("Invented Title. \u2014 The body follows.", "Invented Title", "Invented Title. \u2014"),
    ("Invented Title.: The body follows.", "Invented Title", "Invented Title."),
    ("Invented Title.. The body follows.", "Invented Title.", "Invented Title."),
])
def test_ground_head_drops_one_character_at_most(text, head, want):
    g = runin.ground_head(text, head)
    assert g is not None and text[g[0]:g[1]] == want
    untrimmed = runin._ground_end(text, head)
    assert untrimmed is not None and untrimmed - g[1] <= 1


@pytest.mark.parametrize("title", ["2.3 Invented Title.", "Invented Title:",
                                   "Invented Title"])
def test_grounded_and_style_span_same_end(title):
    blocks = [([ln("l0", run([(title, BOLD), (" The body of the paragraph.", REG)],
                             50, 100), 100)], "paragraph", 0.5)]
    d = Doc(blocks)
    b = d.doc.blocks[0]
    ts = runin.title_span(d.ctx, b)
    gs = runin.grounded_span(d.ctx, b, title)
    assert ts is not None and gs is not None
    assert (gs.start, gs.end) == (ts.start, ts.end)
    assert b.text[gs.start:gs.end] == title.rstrip(".:")
    assert gs.whole_block is False


def test_grounded_whole_block_flag_ignores_edge_treatment():
    # a one-line heading block that is its title plus the closing period stays whole
    blocks = [([ln("l0", run([("Invented Heading.", BOLD)], 50, 100), 100)],
               "heading", 0.5)]
    d = Doc(blocks)
    b = d.doc.blocks[0]
    gs = runin.grounded_span(d.ctx, b, "Invented Heading")
    ts = runin.title_span(d.ctx, b)
    assert gs is not None and ts is not None
    assert (gs.start, gs.end, gs.whole_block) == (ts.start, ts.end, ts.whole_block)
    assert gs.whole_block is True and b.text[:gs.end] == "Invented Heading"


def _head_doc(blocks, answer, monkeypatch, *, cfg=HEAD_ON):
    """Doc + FakeLLM answering the runin_head request with `answer` (dict, exception or
    callable(messages, kw))."""
    d = Doc(blocks, cfg=cfg)

    def responder(messages, **kw):
        if callable(answer) and not isinstance(answer, BaseException):
            return answer(messages, kw)
        return answer

    d.ctx.llm = FakeLLM(responder, max_concurrency=1)
    monkeypatch.setattr(pl, "_page_png", lambda ctx, page: b"PNG-of-page")
    return d


def _num_ital_block(lid="l0", baseline=100.0, body=" The body of the paragraph."):
    return ([ln(lid, run([("2.3", BOLD), (" Invented Title.", ITAL), (body, REG)], 50,
                         baseline), baseline)], "paragraph", 0.5)


def test_bold_number_italic_title_grounded(monkeypatch):
    d = _head_doc([_num_ital_block()],
                  {"heads": [{"id": "b000", "head": "2.3 Invented Title."}]}, monkeypatch)
    b = d.doc.blocks[0]
    ts = runin.title_span(d.ctx, b)
    assert ts is not None and b.text[ts.start:ts.end] == "2.3"   # style run alone
    d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    assert b.text[b.runin_span[0]:b.runin_span[1]] == "2.3 Invented Title"
    assert not [x for x in d.doc.diagnostics if x.code.startswith("runin_head")]
    assert d.ctx.prompt_versions["runin_head"] == "runin_head/v1"
    d.flow()
    sec = next(s for s in d.doc.sections if s.title_span is not None)
    assert (sec.number, sec.title) == ("2.3", "Invented Title")
    assert not d.verify_errors()


@pytest.mark.parametrize("head", ["2.3 Invented Title", "2.3 Invented Title.",
                                  "2.3  Invented\nTitle."])
def test_head_variants_same_span(monkeypatch, head):
    d = _head_doc([_num_ital_block()], {"heads": [{"id": "b000", "head": head}]},
                  monkeypatch)
    d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    assert d.doc.blocks[0].runin_span == (0, len("2.3 Invented Title"))


@pytest.mark.parametrize("head,code", [
    ("Some Other Title.", "runin_head_ungrounded"),
    (".", "runin_head_ungrounded"),
    ("", "runin_head_empty"),
    (None, "runin_head_missing"),
])
def test_head_fallback_to_style_run(monkeypatch, head, code):
    ans = {"heads": [] if head is None else [{"id": "b000", "head": head}]}
    d = _head_doc([_num_ital_block()], ans, monkeypatch)
    d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    assert d.doc.blocks[0].runin_span == (0, len("2.3"))      # the style run, as today
    got = [x.code for x in d.doc.diagnostics if x.code.startswith("runin_head")]
    assert got == [code]
    assert all(x.severity == "info" for x in d.doc.diagnostics if x.code == code)


def test_head_equal_to_whole_block(monkeypatch):
    l0 = ln("l0", run([("A short paragraph that is", REG)], 50, 100), 100)
    l1 = ln("l1", run([("all one face.", REG)], 50, 112), 112)
    whole = "A short paragraph that is all one face."
    d = _head_doc([([l0, l1], "paragraph", 0.5)],
                  {"heads": [{"id": "b000", "head": whole}]}, monkeypatch)
    b = d.doc.blocks[0]
    assert runin.title_span(d.ctx, b) is None                  # no style boundary
    d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    assert b.runin_span == (0, len(b.text) - 1) and b.text == whole   # 8d: no "."


def test_one_request_per_page_rows_in_page_order(monkeypatch):
    long_body = " " + " ".join(["word"] * 80)
    seen: list = []

    def answer(messages, kw):
        seen.append((messages, kw))
        return {"heads": [{"id": "b002", "head": "Second."}, {"id": "b000", "head": "First."}]}

    d = _head_doc([(para_head_body("l0", "First.", long_body, 100), "paragraph", 0.5),
                   (plain("l1", "Plain text here.", 120), "paragraph", 0.5),
                   (para_head_body("l2", "Second.", " Short body.", 140), "paragraph", 0.5)],
                  answer, monkeypatch)
    d.layout({"blocks": [blk("b000", "paragraph", runin=True), blk("b001", "paragraph"),
                         blk("b002", "paragraph", runin=True)], "floats": []})
    calls = [c for c in d.ctx.llm.calls if c["stage"] == "runin_head"]
    assert len(calls) == 1 and len(seen) == 1
    c = calls[0]
    assert c["prompt_version"] == "runin_head/v1" and c["max_tokens"] == 100 + 60 * 2
    assert c["temperature"] == 0.0 and c["think"] is False
    assert c["json_schema"]["properties"]["heads"]["items"]["properties"]["id"]["enum"] == \
        ["b000", "b002"]
    sysm, user = c["messages"]
    assert sysm["content"] == head_prompt.SYSTEM
    text = user["content"][-1]["text"]
    rows = [r for r in text.splitlines() if r.startswith("[")]
    t0 = d.doc.blocks[0].text
    cut = t0[:240]
    cut = cut[:cut.rfind(" ")] if not t0[240].isspace() else cut
    assert rows == [f"[b000] {' '.join(cut.split())}", "[b002] Second. Short body."]
    assert len(rows[0]) - len("[b000] ") <= 240 and rows[0].endswith("word")
    b0, _, b2 = d.doc.blocks
    assert b0.runin_span == (0, len("First")) and b2.runin_span == (0, len("Second"))


def test_row_text_cut():
    assert head_prompt.row_text("short  text\nhere") == "short text here"
    t = "a" * 238 + " bcdef ghi"
    assert head_prompt.row_text(t) == "a" * 238
    t2 = "a" * 240 + " tail"
    assert head_prompt.row_text(t2) == "a" * 240
    assert head_prompt.max_tokens(3) == 280
    assert head_prompt.VERSION == "runin_head/v1"


def test_no_request_without_honoured_flag(monkeypatch):
    d = _head_doc([(para_head_body("l0", "Figure 2:", " A plot.", 100), "paragraph", 0.5),
                   (para_head_body("l1", "Alpha.", " Body.", 120), "paragraph", 0.5)],
                  {"heads": []}, monkeypatch)
    d.layout({"blocks": [blk("b000", "figure_caption", runin=True),
                         blk("b001", "paragraph")], "floats": []})
    assert not d.ctx.llm.calls
    assert "runin_head" not in d.ctx.prompt_versions


@pytest.mark.parametrize("exc", [LLMError("boom"), LLMUnavailable("down"), "not-an-object"])
def test_failed_request_style_run_for_page(monkeypatch, exc):
    d = _head_doc([_num_ital_block(),
                   (para_head_body("l1", "Alpha.", " Body.", 140), "paragraph", 0.5)],
                  {"heads": []} if exc == "not-an-object" else exc, monkeypatch)
    if exc == "not-an-object":
        d.ctx.llm = FakeLLM(lambda m, **kw: "[]", validate=False, max_concurrency=1)
    d.layout({"blocks": [blk("b000", "paragraph", runin=True),
                         blk("b001", "paragraph", runin=True)], "floats": []})
    b0, b1 = d.doc.blocks
    assert b0.runin_span == (0, len("2.3")) and b1.runin_span == (0, len("Alpha"))
    got = [x for x in d.doc.diagnostics if x.code.startswith("runin_head")]
    assert [x.code for x in got] == ["runin_head_failed"] and got[0].severity == "info"


def test_key_off_no_runin_head_request(monkeypatch):
    off = {"page_layout": {**RUNIN_ON["page_layout"], "runin_extent": "style"}}
    d = _head_doc([_num_ital_block()], {"heads": [{"id": "b000", "head": "x"}]},
                  monkeypatch, cfg=off)
    d.layout({"blocks": [blk("b000", "paragraph", runin=True)], "floats": []})
    assert not d.ctx.llm.calls and d.doc.blocks[0].runin_span == (0, len("2.3"))
    assert not [x for x in d.doc.diagnostics if x.code.startswith("runin_head")]


def test_runin_extent_key_default_and_page_layout_requests_unchanged(attention_pdf_path):
    assert Config().page_layout.runin_extent == "vlm"          # PKG-67 accepted (8d)
    d_def, l_def = _fake_parse(attention_pdf_path, {})
    d_vlm, l_vlm = _fake_parse(attention_pdf_path, {"page_layout": {"runin_extent": "vlm"}})
    d_sty, l_sty = _fake_parse(attention_pdf_path, {"page_layout": {"runin_extent": "style"}})
    assert d_def == d_vlm
    assert [(c["stage"], c["messages"], c["json_schema"]) for c in l_def.calls] == \
        [(c["stage"], c["messages"], c["json_schema"]) for c in l_vlm.calls]
    assert not [c for c in l_sty.calls if c["stage"] == "runin_head"]
    assert "runin_head" not in d_sty["pipeline"]["prompt_versions"]
    # the page_layout request body does not depend on the key
    key = ("messages", "json_schema", "prompt_version", "max_tokens")
    pl_sty = [tuple(json.dumps(c[k], sort_keys=True) for k in key)
              for c in l_sty.calls if c["stage"] == "page_layout"]
    pl_vlm = [tuple(json.dumps(c[k], sort_keys=True) for k in key)
              for c in l_vlm.calls if c["stage"] == "page_layout"]
    assert pl_sty and pl_sty == pl_vlm
    assert [c for c in l_def.calls if c["stage"] == "runin_head"]


def test_key_on_fake_llm_runin_head_verifies(attention_pdf_path):
    d, llm = _fake_parse(attention_pdf_path, HEAD_ON)
    assert d["pipeline"]["prompt_versions"]["runin_head"] == "runin_head/v1"
    assert not [x for x in d["diagnostics"] if x["severity"] == "error"]
    assert [c for c in llm.calls if c["stage"] == "runin_head"]
    codes = {x["code"] for x in d["diagnostics"]}
    assert "runin_head_failed" not in codes
