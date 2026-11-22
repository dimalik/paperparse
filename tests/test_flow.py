"""Stage `flow` (PKG-23, DESIGN §9 as amended by §20–§21): order, continuations, float
anchors, inline annotations, sections. No LLM: rule pages come from the no-LLM pipeline,
VLM pages are simulated by setting `layout_source` and `ctx.cont` by hand."""

from __future__ import annotations

from pathlib import Path

import pytest

from fixtures import synth
from paperparse import pipeline, textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.model import FLOAT_ROLES, FURNITURE_ROLES, Block, InlineAnn
from paperparse.pipeline import STAGES, parse
from paperparse.stages import flow
from paperparse.verify import verify

NO_LLM = Config(use_llm=False)


# ---------------------------------------------------------------- helpers

def prepare(pdf: Path) -> ParseContext:
    """Run the no-LLM pipeline up to (excluding) `flow`."""
    ctx = ParseContext(pdf_path=Path(pdf), config=NO_LLM, llm=None)
    for name, mod in STAGES:
        if name == "flow":
            break
        mod.run(ctx)
        if name == "extract":
            assert ctx.atoms is not None
            ctx.lexicon = textnorm.build_lexicon(
                ln.text for p in ctx.atoms.pages for ln in p.lines)
            ctx.doc = pipeline._new_document(ctx)
    return ctx


def find(ctx: ParseContext, prefix: str) -> Block:
    hits = [b for b in ctx.doc.blocks if b.text.startswith(prefix)]
    assert len(hits) == 1, (prefix, [b.id for b in hits])
    return hits[0]


def as_vlm(ctx: ParseContext, source: str = "vlm") -> None:
    for p in ctx.doc.pages:
        p.layout_source = source


def sections_by_title(doc):
    return {s.title: s for s in doc.sections}


@pytest.fixture
def two(synth_two_col):
    return prepare(synth_two_col[0])


@pytest.fixture
def single(synth_single):
    return prepare(synth_single[0])


# ---------------------------------------------------------------- order and anchors

def test_two_col_order_follows_spec(two, synth_two_col):
    _, spec = synth_two_col
    flow.run(two)
    doc = two.doc
    fb = doc.flow_blocks()
    assert [b.order for b in fb] == list(range(len(fb)))

    def orders(s: str) -> list[int]:
        s = " ".join(s.split())
        out = [b.order for b in fb if len(b.text) >= 20 and b.text in s or b.text == s]
        assert out, s
        return out

    for a, b in zip(spec.flow, spec.flow[1:]):
        assert max(orders(a)) < min(orders(b)), (a[:30], b[:30])
    for b in doc.blocks:
        if b.role in FURNITURE_ROLES or b.role in FLOAT_ROLES:
            assert b.order is None, b.id
        if b.role in FLOAT_ROLES:
            assert b.float_anchor is not None, b.id
            assert doc.block(b.float_anchor).page == b.page
            assert doc.block(b.float_anchor).order is not None
    assert two.stage_methods["flow"] == "rules"


def test_float_anchor_is_last_preceding_flow_block(two):
    flow.run(two)
    cap = find(two, "Figure 1:")
    assert cap.float_anchor == find(two, "Several observations").id
    tcap = find(two, "Table 1:")
    assert tcap.float_anchor == find(two, "[3] D. Dev").id
    fn = find(two, "∗ Equal contribution")
    assert fn.float_anchor == find(two, "The method is intentionally").id


def test_float_anchor_falls_back_to_previous_page(two):
    head = find(two, "3 Results")
    head.role = "figure_caption"
    two.page_order[1] = [i for i in two.page_order[1] if i != head.id]
    flow.run(two)
    assert head.order is None
    assert head.float_anchor == find(two, "The method is intentionally").id
    # floats inherit the section of their anchor
    assert head.section_id == two.doc.block(head.float_anchor).section_id


def test_page_without_order_uses_rule_order(two):
    unknown = find(two, "Several observations")
    unknown.role = "unknown"
    del two.page_order[1]
    flow.run(two)
    doc = two.doc
    fb = doc.flow_blocks()
    assert [b.order for b in fb] == list(range(len(fb)))
    assert unknown.order is not None
    assert all(b.role not in FURNITURE_ROLES for b in fb)


# ---------------------------------------------------------------- continuations: rule pages

def test_rule_page_cross_column_link(two):
    flow.run(two)
    left = find(two, "Because the layout is fixed")
    right = find(two, "left column and carries on")
    assert left.continues_to == right.id
    assert right.continues_to is None  # ends with a period before "2 Method"
    linked = [b.id for b in two.doc.blocks if b.continues_to is not None]
    assert linked == [left.id]
    assert not [d for d in verify(two.doc, two.atoms, two.lexicon)
                if d.code == "continuation_invalid"]


def test_rule_page_no_link_on_sentence_end_or_uppercase(two):
    left = find(two, "Because the layout is fixed")
    right = find(two, "left column and carries on")
    flow.run(two)
    assert left.continues_to == right.id
    # same pair, but the right part starts uppercase and A has no hyphen: no link
    a = left.model_copy(update={"text": left.text + "."})
    assert not flow._rule_stitch(a, right)
    b = right.model_copy(update={"text": "Left" + right.text[4:]})
    assert not flow._rule_stitch(left, b)
    hy = left.model_copy(update={"text": left.text + " state-"})
    assert flow._rule_stitch(hy, b)
    other = right.model_copy(update={"role": "list_item"})
    assert not flow._rule_stitch(left, other)


# ---------------------------------------------------------------- continuations: VLM pages

def test_vlm_page_without_cont_is_not_linked(two):
    as_vlm(two)
    flow.run(two)
    assert all(b.continues_to is None for b in two.doc.blocks)


def test_vlm_cont_links_nearest_same_role(two):
    as_vlm(two, "hybrid")
    right = find(two, "left column and carries on")
    two.cont[right.id] = True
    flow.run(two)
    assert find(two, "Because the layout is fixed").continues_to == right.id


def test_vlm_cont_across_page_break(two):
    as_vlm(two)
    head = find(two, "3 Results")
    head.role = "equation"  # no heading in between any more
    b = find(two, "Table 1 summarizes")
    two.cont[b.id] = True
    flow.run(two)
    a = find(two, "The method is intentionally")
    assert a.page == 0 and b.page == 1
    assert a.continues_to == b.id
    assert head.continues_to is None


def test_vlm_cont_across_interposed_equation(single):
    as_vlm(single)
    eq = find(single, "E = mc2")
    eq.role = "equation"
    p3 = find(single, "After the equation")
    single.cont[p3.id] = True
    flow.run(single)
    assert find(single, "The background is short").continues_to == p3.id
    assert eq.continues_to is None
    assert not [d for d in verify(single.doc, single.atoms, single.lexicon)
                if d.code == "continuation_invalid"]


def test_vlm_cont_never_crosses_heading(two):
    as_vlm(two)
    for prefix in ("Table 1 summarizes", "The method is intentionally"):
        two.cont[find(two, prefix).id] = True
    flow.run(two)
    assert all(b.continues_to is None for b in two.doc.blocks)


def test_vlm_cont_without_same_role_anchor(two):
    as_vlm(two)
    first_ref = find(two, "[1] A. Author")
    two.cont[first_ref.id] = True  # no reference entry before it
    flow.run(two)
    assert all(b.continues_to is None for b in two.doc.blocks)


def test_vlm_cont_search_stops_at_previous_page(attention_pdf):
    ctx = prepare(attention_pdf)
    as_vlm(ctx)
    doc = ctx.doc
    # make one block on page 2 a title: the only other title is on page 0
    b = next(x for x in doc.blocks if x.page == 2 and x.role == "paragraph")
    b.role = "title"
    ctx.cont[b.id] = True
    flow.run(ctx)
    assert all(x.continues_to is None for x in doc.blocks)


# ---------------------------------------------------------------- inline annotations

def test_sup_annotation_exact_offsets(two):
    flow.run(two)
    para = find(two, "Parsing academic papers")
    i = para.text.index("baseline1") + len("baseline")
    sups = [(a.start, a.end) for a in para.anns if a.kind == "sup"]
    assert (i, i + 1) in sups
    assert para.text[i:i + 1] == "1"


def test_bold_heading_has_no_whole_block_bold(two):
    flow.run(two)
    for prefix in ("1 Introduction", "Abstract", "References"):
        assert not [a for a in find(two, prefix).anns if a.kind == "bold"]
    assert not [a for a in find(two, "A Synthetic Two-Column").anns if a.kind == "bold"]


def test_annotations_keep_existing_and_are_idempotent(two):
    para = find(two, "Parsing academic papers")
    keep = InlineAnn(start=0, end=7, kind="cite", target="ref-001")
    para.anns = [keep]
    flow.run(two)
    first = list(para.anns)
    assert first[0] == keep and any(a.kind == "sup" for a in first)
    flow.inline_annotations(two)
    assert para.anns == first


def test_merge_runs_across_single_space():
    text = "ab cd  ef"
    assert flow._merge_runs(text, [(0, 2), (3, 5), (7, 9)]) == [(0, 5), (7, 9)]
    assert flow._merge_runs("abcd", [(2, 4), (0, 2)]) == [(0, 4)]


# ---------------------------------------------------------------- sections

def test_split_heading():
    assert flow.split_heading("3.2.1 Scaled Dot-Product Attention") == (
        "3.2.1", "Scaled Dot-Product Attention")
    assert flow.split_heading("References") == (None, "References")
    assert flow.split_heading("IV. Results") == ("IV.", "Results")
    assert flow.split_heading("A.1 Proofs") == ("A.1", "Proofs")
    assert flow.split_heading("2.  Method ") == ("2.", "Method")


def test_two_col_sections(two):
    flow.run(two)
    doc = two.doc
    secs = doc.sections
    assert [(s.kind, s.number, s.title) for s in secs] == [
        ("front", None, ""), ("abstract", None, "Abstract"), ("body", "1", "Introduction"),
        ("body", "2", "Method"), ("body", "3", "Results"), ("references", None, "References")]
    assert [s.id for s in secs] == [f"sec-{i:04d}" for i in range(1, 7)]
    assert secs[0].heading_block_id is None and secs[0].toc_match is None
    assert secs[1].toc_match is False
    assert all(s.toc_match is True for s in secs[2:])
    assert all(s.level == 1 and s.parent is None for s in secs)
    by = sections_by_title(doc)
    assert by["Introduction"].page_start == 0 and by["Results"].page_start == 1
    assert find(two, "A Synthetic Two-Column").section_id == secs[0].id
    assert find(two, "We present a small").section_id == by["Abstract"].id
    for prefix in ("Parsing academic", "The design of", "Because the layout",
                   "left column and"):
        assert find(two, prefix).section_id == by["Introduction"].id
    assert find(two, "The method is").section_id == by["Method"].id
    assert find(two, "Several observations").section_id == by["Results"].id
    for r in synth.REFERENCES:
        assert find(two, r[:12]).section_id == by["References"].id
    # section block lists: heading first, flow order, every flow block exactly once
    all_ids = [i for s in secs for i in s.block_ids]
    assert sorted(all_ids) == sorted(b.id for b in doc.flow_blocks())
    assert by["Method"].block_ids[0] == by["Method"].heading_block_id
    codes = [(d.code, d.severity) for d in doc.diagnostics if d.stage == "flow"]
    assert codes == [("heading_not_in_toc", "info")]


def test_single_subsection_is_child(single):
    flow.run(single)
    by = sections_by_title(single.doc)
    intro, bg = by["Introduction"], by["Background"]
    assert bg.level == 2 and bg.parent == intro.id and bg.number == "1.1"
    assert intro.children == [bg.id] and intro.level == 1
    assert bg.toc_match is None  # no outline
    assert find(single, "After the equation").section_id == bg.id
    assert find(single, "1 A footnote").section_id == bg.id


def test_level_from_block_level_without_toc_or_number(two):
    head = find(two, "Abstract")
    head.level = 3
    flow.run(two)
    assert sections_by_title(two.doc)["Abstract"].level == 3


def test_level_fallbacks_and_toc_priority(two, single):
    find(two, "2 Method").level = 3  # TOC level wins
    find(two, "Abstract").level = None  # no TOC match, no number, no level -> 1
    flow.run(two)
    by = sections_by_title(two.doc)
    assert by["Method"].level == 1 and by["Abstract"].level == 1
    find(single, "1.1 Background").level = None  # dotted depth
    flow.run(single)
    assert sections_by_title(single.doc)["Background"].level == 2


def test_heading_level_jump_diagnostic(single):
    find(single, "1.1 Background").level = 3
    flow.run(single)
    jumps = [d for d in single.doc.diagnostics if d.code == "heading_level_jump"]
    assert len(jumps) == 1 and jumps[0].severity == "info"


def test_toc_heading_missing(two):
    find(two, "2 Method").role = "paragraph"
    flow.run(two)
    miss = [d for d in two.doc.diagnostics if d.code == "toc_heading_missing"]
    assert len(miss) == 1 and miss[0].severity == "warn" and "Method" in miss[0].message


def test_headingless_abstract_section(two):
    find(two, "Abstract").role = "paragraph"
    flow.run(two)
    secs = two.doc.sections
    assert [s.kind for s in secs[:2]] == ["front", "abstract"]
    ab = secs[1]
    assert ab.heading_block_id is None and ab.title == ""
    assert ab.block_ids == [find(two, "We present a small").id]
    assert find(two, "Abstract").id in secs[0].block_ids


def test_section_kinds(two):
    doc = two.doc
    refs = [find(two, t) for t in ("Model", "BLEU", "Params")]
    for b in refs:
        b.role = "heading"
    refs[0].text = "Acknowledgments"
    refs[1].text = "B Extra Results"
    refs[2].text = "Notes"
    find(two, "2 Method").text = "A Method"  # a lone letter before the references
    flow.assign_order(two)
    flow.build_sections(two)  # no annotations: texts were edited by hand
    kinds = {s.title: (s.kind, s.number) for s in doc.sections}
    assert kinds["Acknowledgments"] == ("acknowledgments", None)
    assert kinds["Extra Results"] == ("appendix", "B")
    assert kinds["Notes"] == ("appendix", None)  # any heading after References
    assert kinds["A Method"] == ("body", None)


def test_appendix_title_and_lettered_number(single):
    find(single, "1.1 Background").text = "A.1 Background"
    find(single, "1 Introduction").text = "Appendix"
    flow.assign_order(single)
    flow.build_sections(single)
    secs = {s.title: s for s in single.doc.sections}
    assert secs["Appendix"].kind == "appendix"
    assert secs["Background"].kind == "appendix" and secs["Background"].number == "A.1"


def test_continued_heading_forms_one_section(two):
    as_vlm(two)
    body = find(two, "We present a small")
    body.role = "heading"
    two.cont[body.id] = True
    flow.run(two)
    head = find(two, "Abstract")
    assert head.continues_to == body.id
    titles = [s.title for s in two.doc.sections]
    assert sum(t.startswith("Abstract") for t in titles) == 1
    sec = next(s for s in two.doc.sections if s.title.startswith("Abstract"))
    assert body.id in sec.block_ids and sec.heading_block_id == head.id


# ---------------------------------------------------------------- end to end

@pytest.mark.needs_paper
def test_attention_sections(attention_pdf):
    doc = parse(attention_pdf, NO_LLM)
    titles = [s.title for s in doc.sections]
    for t in ("Introduction", "Background", "Model Architecture", "Attention",
              "Scaled Dot-Product Attention", "Conclusion", "References"):
        assert t in titles, t
    by = {s.id: s for s in doc.sections}
    sdpa = next(s for s in doc.sections if s.title == "Scaled Dot-Product Attention")
    assert sdpa.level == 3 and sdpa.toc_match is True
    parent = by[sdpa.parent]
    assert parent.title == "Attention" and parent.level == 2
    assert by[parent.parent].title == "Model Architecture"
    assert by[parent.parent].parent is None
    assert next(s for s in doc.sections if s.title == "References").kind == "references"
    assert not [d for d in doc.diagnostics if d.code == "toc_heading_missing"]


def _verify_errors(doc):
    return [d for d in doc.diagnostics
            if d.code in ("order_invalid", "order_missing", "dangling_id",
                          "continuation_invalid")]


def test_verify_clean_on_synth(synth_two_col, synth_single):
    for pdf in (synth_two_col[0], synth_single[0]):
        doc = parse(pdf, NO_LLM)
        assert doc.pipeline.stage_methods["flow"] == "rules"
        assert _verify_errors(doc) == []


@pytest.mark.needs_paper
def test_verify_clean_on_attention(attention_pdf):
    assert _verify_errors(parse(attention_pdf, NO_LLM)) == []


# ---------------------------------------------------------------- PKG-59 heading chains

def _chain_heading(ctx: ParseContext, prefixes: list[str]) -> list[Block]:
    """Make the blocks after a heading continuation headings (VLM `cont`) and run flow."""
    as_vlm(ctx)
    conts = [find(ctx, p) for p in prefixes]
    for b in conts:
        b.role = "heading"
        ctx.cont[b.id] = True
    flow.run(ctx)
    return conts


def _i9_errors(doc, ctx: ParseContext):
    return [d for d in verify(doc, ctx.atoms, ctx.lexicon or None)
            if d.code == "derived_text_mismatch"]


def test_two_block_heading_records_chain(two):
    (cont,) = _chain_heading(two, ["Parsing academic"])
    doc = two.doc
    head = find(two, "1 Introduction")
    assert head.continues_to == cont.id
    sec = next(s for s in doc.sections if s.number == "1")
    assert sec.heading_block_id == head.id
    assert sec.heading_block_ids == [head.id, cont.id]
    assert sec.title == "Introduction " + cont.text
    assert cont.id in sec.block_ids
    assert sum(s.title.startswith("Parsing academic") for s in doc.sections) == 0
    assert _i9_errors(doc, two) == []


def test_two_block_heading_rendered_once(two):
    from paperparse.render_md import render_markdown
    (cont,) = _chain_heading(two, ["Parsing academic"])
    md = render_markdown(two.doc)
    key = cont.text[:30]
    hits = [ln for ln in md.splitlines() if key in ln]
    assert len(hits) == 1
    assert hits[0].startswith("#") and "1 Introduction " + key in hits[0]


def test_three_block_heading_chain(two):
    c1, c2 = _chain_heading(two, ["Parsing academic", "The design of"])
    doc = two.doc
    head = find(two, "1 Introduction")
    sec = next(s for s in doc.sections if s.number == "1")
    assert sec.heading_block_ids == [head.id, c1.id, c2.id]
    assert sec.title == f"Introduction {c1.text} {c2.text}"
    assert _i9_errors(doc, two) == []


def test_single_block_heading_chain_is_itself(two):
    flow.run(two)
    for s in two.doc.sections:
        if s.heading_block_id is None:
            assert s.heading_block_ids == []
        else:
            assert s.heading_block_ids == [s.heading_block_id]
    assert _i9_errors(two.doc, two) == []


def test_headingless_sections_have_empty_chain(two):
    find(two, "Abstract").role = "paragraph"
    flow.run(two)
    secs = two.doc.sections
    assert [s.kind for s in secs[:2]] == ["front", "abstract"]
    assert secs[0].heading_block_ids == [] and secs[1].heading_block_ids == []


# ---------------------------------------------------------------- PKG-123 cont_interposed

OUTSIDE = Config(use_llm=False, cont_interposed="outside")
# PKG-126: "outside" is the default; the key-off case sets the old value explicitly
KEEP = Config(use_llm=False, cont_interposed="keep")


def invented(ctx: ParseContext, spec, sources=("vlm", "vlm", "vlm"), outside=True,
             extra=()) -> dict[str, Block]:
    """Replace the document's blocks by an invented flow. `spec`: (name, page, role, cont)
    in model reading order (`cont` = the VLM flag that B continues the previous same-role
    block); `extra`: (name, page, role) blocks outside the flow (in rule order after the
    flow blocks of their page). Every block copies one real paragraph's lines and text."""
    doc = ctx.doc
    proto = next(b for b in doc.blocks if b.role == "paragraph")
    p0 = doc.pages[0]
    doc.pages = [p0.model_copy(update={"index": i, "layout_source": s})
                 for i, s in enumerate(sources)]
    blocks, names, k = [], {}, {}
    for name, page, role, *_ in list(spec) + list(extra):
        k[page] = k.get(page, -1) + 1
        b = proto.model_copy(deep=True, update={
            "id": f"p{page:03d}-b{k[page]:03d}", "page": page, "role": role, "order": None,
            "continues_to": None, "section_id": None, "float_anchor": None, "anns": [],
            "level": None, "column": None, "runin_span": None})
        blocks.append(b)
        names[name] = b
    doc.blocks = sorted(blocks, key=lambda b: (b.page, b.id))
    doc._block_index = None
    ctx.config = OUTSIDE if outside else KEEP
    ctx.cont = {names[n].id: True for n, _, _, c in spec if c}
    ctx.page_order = {i: [] for i in range(len(sources))}
    for n, page, _, _ in spec:
        ctx.page_order[page].append(names[n].id)
    ctx.rule_order = {p: list(ids) for p, ids in ctx.page_order.items()}
    for n, page, _ in extra:
        ctx.rule_order[page].append(names[n].id)
    return names


def flow_names(ctx: ParseContext, names: dict[str, Block]) -> list[str]:
    back = {b.id: n for n, b in names.items()}
    return [back[b.id] for b in ctx.doc.flow_blocks()]


def diags(ctx: ParseContext, code: str) -> list:
    return [d for d in ctx.doc.diagnostics if d.code == code]


def test_cont_interposed_other_on_a_page_moves_before_a(two):
    n = invented(two, [("h", 0, "heading", False), ("A", 0, "paragraph", False),
                       ("lic", 0, "other", False), ("B", 1, "paragraph", True)])
    flow.run(two)
    assert n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["h", "lic", "A", "B"]
    assert [b.order for b in two.doc.flow_blocks()] == [0, 1, 2, 3]
    assert two.page_order[0] == [n["h"].id, n["lic"].id, n["A"].id]
    (d,) = diags(two, "cont_interposed")
    assert d.severity == "info" and d.page == 0 and d.block_id == n["A"].id
    assert n["lic"].id in d.message and n["B"].id in d.message
    assert not diags(two, "cont_interposed_kept")
    assert n["lic"].role == "other" and n["lic"].continues_to is None
    assert two.stage_methods["flow"] == "rules"


def test_cont_interposed_keep_leaves_order(two):
    n = invented(two, [("h", 0, "heading", False), ("A", 0, "paragraph", False),
                       ("lic", 0, "other", False), ("B", 1, "paragraph", True)], outside=False)
    flow.run(two)
    assert n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["h", "A", "lic", "B"]
    assert not diags(two, "cont_interposed") and not diags(two, "cont_interposed_kept")


def test_cont_interposed_a_and_b_on_one_page(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 0, "paragraph", True), ("x", 0, "paragraph", False)])
    flow.run(two)
    assert flow_names(two, n) == ["A", "B", "o", "x"]  # amendment a: closed on the page -> after


def test_cont_interposed_equation_in_s_not_moved(two):
    n = invented(two, [("A", 0, "paragraph", False), ("eq", 0, "equation", False),
                       ("o", 0, "other", False), ("B", 1, "paragraph", True)])
    flow.run(two)
    assert flow_names(two, n) == ["o", "A", "eq", "B"]


def test_cont_interposed_only_equation_no_change(two):
    n = invented(two, [("A", 0, "paragraph", False), ("eq", 0, "equation", False),
                       ("B", 1, "paragraph", True)])
    flow.run(two)
    assert n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["A", "eq", "B"]
    assert not diags(two, "cont_interposed") and not diags(two, "cont_interposed_kept")


def test_cont_interposed_two_other_blocks_keep_order(two):
    n = invented(two, [("p", 0, "paragraph", False), ("A", 0, "paragraph", False),
                       ("o2", 0, "other", False), ("o1", 0, "other", False),
                       ("B", 1, "paragraph", True)])
    flow.run(two)
    assert flow_names(two, n) == ["p", "o2", "o1", "A", "B"]
    (d,) = diags(two, "cont_interposed")
    assert d.message.index(n["o2"].id) < d.message.index(n["o1"].id)


def test_cont_interposed_chain_head_on_a_page(two):
    n = invented(two, [("p", 0, "paragraph", False), ("Z", 0, "paragraph", False),
                       ("q", 0, "list_item", False), ("A", 0, "paragraph", True),
                       ("o", 0, "other", False), ("B", 1, "paragraph", True)])
    flow.run(two)
    assert n["Z"].continues_to == n["A"].id and n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["p", "o", "Z", "q", "A", "B"]
    (d,) = diags(two, "cont_interposed")
    assert f"before {n['Z'].id}" in d.message


def test_cont_interposed_chain_head_on_previous_page_kept(two):
    n = invented(two, [("Z", 0, "paragraph", False), ("A", 1, "paragraph", True),
                       ("o", 1, "other", False), ("B", 2, "paragraph", True)])
    flow.run(two)
    assert n["Z"].continues_to == n["A"].id and n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["Z", "A", "o", "B"]
    assert not diags(two, "cont_interposed")
    (d,) = diags(two, "cont_interposed_kept")
    assert d.severity == "info" and "reason pred_other_page" in d.message and d.block_id == n["A"].id


def test_cont_interposed_other_on_b_page_stays(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o0", 0, "other", False),
                       ("o1", 1, "other", False), ("B", 1, "paragraph", True)])
    flow.run(two)
    assert flow_names(two, n) == ["o0", "A", "o1", "B"]
    assert len(diags(two, "cont_interposed")) == 1
    (d,) = diags(two, "cont_interposed_kept")
    assert "reason other_page;" in d.message and n["o1"].id in d.message


def test_cont_interposed_rule_page_link_ignored(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 1, "paragraph", False)], sources=("vlm", "rules"))
    n["A"].continues_to = n["B"].id  # a link whose B is on a rule page
    flow.run(two)
    assert n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["A", "o", "B"]
    assert not diags(two, "cont_interposed") and not diags(two, "cont_interposed_kept")


def test_cont_interposed_rule_page_of_a_never_rewritten(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 1, "paragraph", True)], sources=("rules", "vlm"))
    n["A"].continues_to = n["B"].id
    flow.run(two)
    assert flow_names(two, n) == ["A", "o", "B"]
    (d,) = diags(two, "cont_interposed_kept")
    assert "reason rule_page;" in d.message


def test_cont_interposed_hybrid_counts_as_vlm(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 1, "paragraph", True)], sources=("hybrid", "hybrid"))
    flow.run(two)
    assert flow_names(two, n) == ["o", "A", "B"]


def test_cont_interposed_heading_between_no_link(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("h", 0, "heading", False), ("B", 1, "paragraph", True)])
    flow.run(two)
    assert n["A"].continues_to is None
    assert flow_names(two, n) == ["A", "o", "h", "B"]
    assert not diags(two, "cont_interposed") and not diags(two, "cont_interposed_kept")


def test_cont_interposed_idempotent(two):
    spec = [("p", 0, "paragraph", False), ("Z", 0, "paragraph", False),
            ("q", 0, "list_item", False), ("A", 0, "paragraph", True),
            ("o", 0, "other", False), ("eq", 0, "equation", False), ("o1", 1, "other", False),
            ("B", 1, "paragraph", True), ("o2", 1, "other", False), ("C", 2, "paragraph", True),
            ("Y", 2, "list_item", False), ("o3", 2, "other", False),
            ("W", 3, "list_item", True)]
    n = invented(two, spec, sources=("vlm", "vlm", "vlm", "vlm"))
    flow.run(two)
    want = ["p", "o", "Z", "q", "A", "eq", "o1", "B", "o2", "C", "o3", "Y", "W"]
    assert flow_names(two, n) == want
    assert len(diags(two, "cont_interposed")) == 2
    kept = diags(two, "cont_interposed_kept")
    assert sorted(d.message.split("reason ")[1].split(";")[0] for d in kept) == \
        ["other_page", "pred_other_page"]
    once = [(b.id, b.order, b.continues_to) for b in two.doc.blocks]
    two.doc.diagnostics = []
    flow.run(two)  # the stage again on its own output: nothing moves
    assert [(b.id, b.order, b.continues_to) for b in two.doc.blocks] == once
    assert not diags(two, "cont_interposed")


def test_cont_interposed_non_flow_block_untouched(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 1, "paragraph", True)], extra=[("fn", 0, "footnote")])
    flow.run(two)
    assert n["fn"].order is None and flow_names(two, n) == ["o", "A", "B"]


def test_cont_interposed_anchors_and_sections_follow_new_order(two):
    n = invented(two, [("h", 0, "heading", False), ("A", 0, "paragraph", False),
                       ("o", 0, "other", False), ("h2", 1, "heading", False),
                       ("B", 1, "paragraph", False)],
                 extra=[("cap", 0, "figure_caption")])
    # the caption follows `o` in rule order; after the move A is the last flow block
    # before it in order
    two.rule_order[0] = [n[x].id for x in ("h", "A", "o", "cap")]
    n2 = dict(n)
    two.cont[n["B"].id] = False
    flow.run(two)  # no link (heading h2 between): nothing moves; anchor = o
    assert flow_names(two, n2) == ["h", "A", "o", "h2", "B"]
    assert n["cap"].float_anchor == n["o"].id

    n = invented(two, [("h", 0, "heading", False), ("A", 0, "paragraph", False),
                       ("o", 0, "other", False), ("B", 1, "paragraph", True),
                       ("h2", 1, "heading", False), ("x", 1, "paragraph", False)],
                 extra=[("cap", 0, "figure_caption")])
    two.rule_order[0] = [n[x].id for x in ("h", "A", "o", "cap")]
    flow.run(two)
    assert flow_names(two, n) == ["h", "o", "A", "B", "h2", "x"]
    assert n["cap"].float_anchor == n["A"].id  # the last flow block before it, new order
    secs = two.doc.sections
    first = next(s for s in secs if s.heading_block_id == n["h"].id)
    assert first.block_ids[:3] == [n["h"].id, n["o"].id, n["A"].id]
    for s in secs:  # section blocks are in the new order
        orders = [two.doc.block(b).order for b in s.block_ids
                  if two.doc.block(b).order is not None]
        assert orders == sorted(orders)
    assert n["o"].section_id == n["A"].section_id == first.id
    assert n["cap"].section_id == first.id


# ---------------------------------------------------------------- PKG-123 amendment a

def test_outside_one_page_chain_ends_moves_after(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 0, "paragraph", True)])
    flow.run(two)
    assert flow_names(two, n) == ["A", "B", "o"]
    (d,) = diags(two, "cont_interposed")
    assert f"moved after {n['B'].id}" in d.message
    assert not diags(two, "cont_interposed_kept")


def test_outside_three_block_chain_moves_after_tail(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 0, "paragraph", True), ("x", 0, "equation", False),
                       ("C", 0, "paragraph", True)])
    flow.run(two)
    assert n["A"].continues_to == n["B"].id and n["B"].continues_to == n["C"].id
    assert flow_names(two, n) == ["A", "B", "x", "C", "o"]


def test_outside_chain_runs_on_to_next_page_moves_before_head(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 0, "paragraph", True), ("C", 1, "paragraph", True)])
    flow.run(two)
    assert n["B"].continues_to == n["C"].id
    assert flow_names(two, n) == ["o", "A", "B", "C"]
    (d,) = diags(two, "cont_interposed")
    assert f"moved before {n['A'].id}" in d.message


def test_outside_head_continues_previous_page_still_moves_after(two):
    n = invented(two, [("Z", 0, "paragraph", False), ("A", 1, "paragraph", True),
                       ("o", 1, "other", False), ("B", 1, "paragraph", True)])
    flow.run(two)
    assert n["Z"].continues_to == n["A"].id and n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["Z", "A", "B", "o"]
    (d,) = diags(two, "cont_interposed")
    assert f"moved after {n['B'].id}" in d.message
    assert not diags(two, "cont_interposed_kept")


def test_outside_two_links_of_one_chain_keep_original_order(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o1", 0, "other", False),
                       ("B", 0, "paragraph", True), ("o2", 0, "other", False),
                       ("C", 0, "paragraph", True)])
    flow.run(two)
    assert flow_names(two, n) == ["A", "B", "C", "o1", "o2"]
    assert len(diags(two, "cont_interposed")) == 2
    assert all(f"moved after {n['C'].id}" in d.message for d in diags(two, "cont_interposed"))


def test_outside_crossing_links_of_two_roles(two):
    n = invented(two, [("A", 0, "paragraph", False), ("X", 0, "list_item", False),
                       ("B", 0, "paragraph", True), ("o", 0, "other", False),
                       ("Y", 0, "list_item", True)])
    flow.run(two)
    assert n["A"].continues_to == n["B"].id and n["X"].continues_to == n["Y"].id
    assert flow_names(two, n) == ["A", "X", "B", "Y", "o"]
    assert not diags(two, "cont_interposed_kept")


def test_outside_crossing_post_pass_reports_link(two):
    n = invented(two, [("P", 0, "list_item", False), ("A", 0, "paragraph", False),
                       ("Q", 0, "list_item", True), ("o", 0, "other", False),
                       ("B", 1, "paragraph", True)])
    flow.run(two)
    assert n["P"].continues_to == n["Q"].id and n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["P", "o", "A", "Q", "B"]
    (d,) = diags(two, "cont_interposed")
    assert f"moved before {n['A'].id}" in d.message
    (k,) = diags(two, "cont_interposed_kept")
    assert "reason crossing;" in k.message and k.block_id == n["P"].id
    assert n["o"].id in k.message


def test_outside_unknown_role_not_moved(two):
    n = invented(two, [("A", 0, "paragraph", False), ("u", 0, "unknown", False),
                       ("B", 0, "paragraph", True)])
    flow.run(two)
    assert n["A"].continues_to == n["B"].id
    assert flow_names(two, n) == ["A", "u", "B"]
    assert not diags(two, "cont_interposed") and not diags(two, "cont_interposed_kept")


@pytest.mark.parametrize("spec,want", [
    ([("p", 0, "paragraph", False), ("A", 0, "paragraph", False), ("o", 0, "other", False),
      ("B", 0, "paragraph", True), ("x", 0, "list_item", False)],
     ["p", "A", "B", "o", "x"]),                                   # after
    ([("p", 0, "paragraph", False), ("A", 0, "paragraph", False), ("o", 0, "other", False),
      ("B", 1, "paragraph", True), ("x", 1, "list_item", False)],
     ["p", "o", "A", "B", "x"]),                                   # before
])
def test_outside_idempotent(two, spec, want):
    n = invented(two, spec)
    flow.run(two)
    assert flow_names(two, n) == want
    once = [(b.id, b.order, b.continues_to, b.float_anchor, b.section_id)
            for b in two.doc.blocks]
    two.doc.diagnostics = []
    flow.run(two)
    assert [(b.id, b.order, b.continues_to, b.float_anchor, b.section_id)
            for b in two.doc.blocks] == once
    assert not diags(two, "cont_interposed") and not diags(two, "cont_interposed_kept")


def test_outside_after_move_anchors_and_sections(two):
    n = invented(two, [("h", 0, "heading", False), ("A", 0, "paragraph", False),
                       ("o", 0, "other", False), ("B", 0, "paragraph", True),
                       ("h2", 1, "heading", False), ("x", 1, "paragraph", False)],
                 extra=[("cap", 0, "figure_caption"), ("cap2", 0, "figure_caption")])
    # cap follows A in rule order, cap2 follows o
    two.rule_order[0] = [n[k].id for k in ("h", "A", "cap", "o", "cap2", "B")]
    flow.run(two)
    assert flow_names(two, n) == ["h", "A", "B", "o", "h2", "x"]
    assert n["cap"].float_anchor == n["A"].id
    assert n["cap2"].float_anchor == n["o"].id  # o now has the highest order before it
    secs = two.doc.sections
    first = next(s for s in secs if s.heading_block_id == n["h"].id)
    assert first.block_ids[:4] == [n["h"].id, n["A"].id, n["B"].id, n["o"].id]
    for s in secs:
        orders = [two.doc.block(b).order for b in s.block_ids
                  if two.doc.block(b).order is not None]
        assert orders == sorted(orders)
    assert n["o"].section_id == n["A"].section_id == n["cap2"].section_id == first.id


def test_outside_diagnostic_text_names_placement(two):
    n = invented(two, [("A", 0, "paragraph", False), ("o", 0, "other", False),
                       ("B", 0, "paragraph", True), ("C", 0, "paragraph", False),
                       ("o2", 0, "other", False), ("D", 1, "paragraph", True)])
    flow.run(two)
    msgs = sorted(d.message for d in diags(two, "cont_interposed"))
    assert any(f"moved after {n['B'].id}" in m for m in msgs)
    assert any(f"moved before {n['C'].id}" in m for m in msgs)
    assert flow_names(two, n) == ["A", "B", "o", "o2", "C", "D"]
