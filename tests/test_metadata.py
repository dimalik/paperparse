"""Tests for stage `metadata` (PKG-26, DESIGN §11.1 amended, §24, §23.4 I9) — FakeLLM only."""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.grounding_short import ground_short
from paperparse.llm import FakeLLM, LLMBadOutput, LLMUnavailable
from paperparse.llm.prompts import metadata as prompt
from paperparse.pipeline import STAGES, _new_document
from paperparse.stages import metadata as md_stage
from paperparse.stages.metadata import EmailHit, author_crop, extract_emails
from paperparse.verify import verify
from test_footnotes import Builder, S

# ---------------------------------------------------------------- helpers


def pre_ctx(pdf: Path, **cfg) -> ParseContext:
    """Run every stage before `metadata` without an LLM; return the context."""
    config = Config(use_llm=False, **cfg)
    ctx = ParseContext(pdf_path=Path(pdf), config=config, llm=None)
    for name, mod in STAGES:
        if name == "metadata":
            break
        mod.run(ctx)
        if name == "extract":
            ctx.lexicon = textnorm.build_lexicon(
                ln.text for p in ctx.atoms.pages for ln in p.lines)
            ctx.doc = _new_document(ctx)
    return ctx


def answer(*authors: tuple) -> dict:
    return {"authors": [{"name": n, "marks": list(m), "affiliations": list(a), "email": e}
                        for n, m, a, e in authors]}


def run_with(ctx: ParseContext, reply) -> FakeLLM:
    fake = FakeLLM([reply])
    ctx.llm = fake
    md_stage.run(ctx)
    return fake


def codes(ctx: ParseContext, code: str) -> list:
    return [d for d in ctx.doc.diagnostics if d.code == code]


def no_i9(ctx: ParseContext) -> None:
    diags = verify(ctx.doc, ctx.atoms, ctx.lexicon)
    bad = [d for d in diags if d.code in ("derived_text_mismatch", "span_mismatch",
                                          "dangling_id")]
    assert bad == [], [d.message for d in bad]


def n_images(call: dict) -> int:
    return sum(1 for m in call["messages"] if isinstance(m["content"], list)
               for p in m["content"] if p.get("type") == "image_url")


@pytest.fixture
def synth_ctx(synth_two_col):
    pdf, spec = synth_two_col
    return pre_ctx(pdf), spec


VERBATIM = (("Ada Example", ["∗"], [], "ada@example.org"),
            ("Bob Sample", [], [], "bob.sample@example.org"))


# ---------------------------------------------------------------- extract_emails

def test_extract_emails_group_and_plain():
    t = "{ada,bob}@example.org, carol@x.io"
    hits = extract_emails(t)
    assert [(h.email, h.expanded) for h in hits] == [
        ("ada@example.org", True), ("bob@example.org", True), ("carol@x.io", False)]
    assert [t[h.start:h.end] for h in hits] == ["ada", "bob", "carol@x.io"]


def test_extract_emails_bracket_pipe_group():
    t = "[ann|ben]@lab.example.edu"
    assert [(h.email, t[h.start:h.end]) for h in extract_emails(t)] == [
        ("ann@lab.example.edu", "ann"), ("ben@lab.example.edu", "ben")]


def test_extract_emails_unbracketed_list_not_expanded():
    assert extract_emails("a,b@x.org") == [EmailHit("b@x.org", 2, 9, False)]


def test_extract_emails_trailing_period():
    assert [h.email for h in extract_emails("Contact: me.too@uni.example.ac.uk.")] == [
        "me.too@uni.example.ac.uk"]


# ---------------------------------------------------------------- prompt

def test_prompt_messages_and_schema():
    msgs = prompt.build_messages(b"\x89PNG", [("p000-b002", "Ada  Example"),
                                              ("footnote p000-b014", "∗ Equal")])
    user = msgs[1]["content"]
    assert user[0]["type"] == "image_url"
    assert "[p000-b002] Ada Example" in user[1]["text"]
    assert "[footnote p000-b014] ∗ Equal" in user[1]["text"]
    assert all(p["type"] == "text" for p in prompt.build_messages(None, [])[1]["content"])
    sc = prompt.schema()
    assert sc["additionalProperties"] is False
    item = sc["properties"]["authors"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["properties"]) == {"name", "marks", "affiliations", "email"}
    assert prompt.VERSION == "metadata/v2" and prompt.max_tokens == 2000


# ---------------------------------------------------------------- synth_two_col + FakeLLM

def test_synth_verbatim(synth_ctx):
    ctx, spec = synth_ctx
    fake = run_with(ctx, answer(*VERBATIM))
    md = ctx.doc.metadata
    assert md.title == spec.title
    assert [a.name for a in md.authors] == spec.authors
    first = md.authors[0]
    assert "∗" in first.marks and "∗" not in first.name
    assert [a.email for a in md.authors] == spec.emails
    assert md.abstract_block_ids
    assert len(fake.calls) == 1 and n_images(fake.calls[0]) == 1
    call = fake.calls[0]
    assert call["stage"] == "metadata" and call["think"] is False
    assert call["temperature"] == 0.0 and call["prompt_version"] == "metadata/v2"
    assert ctx.stage_methods["metadata"] == "llm"
    assert ctx.prompt_versions["metadata"] == "metadata/v2"
    assert codes(ctx, "email_unassigned") == []
    no_i9(ctx)


def test_author_crop_full_width(synth_ctx):
    ctx, _ = synth_ctx
    box = author_crop(ctx)
    page = ctx.doc.pages[0]
    blocks = [b for b in ctx.doc.blocks if b.page == 0 and b.role in ("title", "author_info")]
    assert box[0] == 0.0 and box[2] == page.width
    assert box[1] == min(b.bbox[1] for b in blocks)
    assert box[3] == max(b.bbox[3] for b in blocks)


def test_use_image_false_has_no_image(synth_two_col):
    ctx = pre_ctx(synth_two_col[0], metadata={"use_image": False})
    fake = run_with(ctx, answer(*VERBATIM))
    assert n_images(fake.calls[0]) == 0
    assert len(ctx.doc.metadata.authors) == 2


def test_transposed_name_snaps_to_source(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(VERBATIM[0], ("Bob Sampel", [], [], None)))
    assert [a.name for a in ctx.doc.metadata.authors] == ["Ada Example", "Bob Sample"]
    no_i9(ctx)


def test_one_edit_name_snaps_to_source(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(VERBATIM[0], ("Bob Samplr", [], [], None)))
    assert [a.name for a in ctx.doc.metadata.authors] == ["Ada Example", "Bob Sample"]
    no_i9(ctx)


def test_two_wrong_letters_dropped(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(VERBATIM[0], ("Bob Sxmplx", [], [], None)))
    assert [a.name for a in ctx.doc.metadata.authors] == ["Ada Example"]
    assert len(codes(ctx, "author_ungrounded")) == 1
    assert codes(ctx, "author_ungrounded")[0].severity == "warn"


def test_trailing_punctuation_trimmed(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(("Ada Example,", ["∗"], [], None)))
    (a,) = ctx.doc.metadata.authors
    assert a.name == "Ada Example" and a.marks == ["∗"]
    no_i9(ctx)


def test_ascii_star_mark_folds_to_source(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(("Ada Example", ["*", "7"], [], None)))
    assert ctx.doc.metadata.authors[0].marks == ["∗"]


def test_mark_not_after_name_dropped(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(("Bob Sample", ["∗"], [], None)))
    assert ctx.doc.metadata.authors[0].marks == []


def test_misspelled_email_snaps(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(VERBATIM[0], ("Bob Sample", [], [], "bob.smaple@example.org")))
    bob = ctx.doc.metadata.authors[1]
    assert bob.email == "bob.sample@example.org"
    bid, s, e = bob.spans["email"]
    assert ctx.doc.block(bid).text[s:e] == "bob.sample@example.org"
    no_i9(ctx)


def test_unknown_email_dropped_and_unassigned(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(("Ada Example", [], [], "someone@else.net"),
                         ("Bob Sample", [], [], "BOB.SAMPLE@example.org")))
    ada, bob = ctx.doc.metadata.authors
    assert ada.email is None and bob.email == "bob.sample@example.org"
    assert len(codes(ctx, "email_ungrounded")) == 1
    (un,) = codes(ctx, "email_unassigned")
    assert "ada@example.org" in un.message and "bob.sample" not in un.message
    no_i9(ctx)


def test_hallucinated_author_dropped(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(*VERBATIM, ("Carla Phantom", [], [], "carla@phantom.org")))
    assert [a.name for a in ctx.doc.metadata.authors] == ["Ada Example", "Bob Sample"]
    assert len(codes(ctx, "author_ungrounded")) == 1


def test_duplicate_author_dropped(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(*VERBATIM, ("Ada Example", [], [], None)))
    assert [a.name for a in ctx.doc.metadata.authors] == ["Ada Example", "Bob Sample"]
    assert codes(ctx, "author_duplicate")[0].severity == "info"


def test_affiliation_grounding(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, answer(("Ada Example", [], ["Equal contribution", "Imaginary Institute"],
                          None)))
    # the footnote text grounds (page-0 footnote is a source); the invented one is dropped
    assert ctx.doc.metadata.authors[0].affiliations == ["Equal contribution"]
    no_i9(ctx)


# ---------------------------------------------------------------- no LLM / errors

def test_no_llm(synth_ctx):
    ctx, spec = synth_ctx
    md_stage.run(ctx)
    md = ctx.doc.metadata
    assert md.authors == []
    assert md.title == spec.title and md.title_block_ids and md.abstract_block_ids
    (w,) = codes(ctx, "authors_unparsed")
    assert w.severity == "warn"
    assert all(e in w.message for e in spec.emails)
    assert ctx.stage_methods["metadata"] == "rules"
    assert "metadata" not in ctx.prompt_versions
    no_i9(ctx)


@pytest.mark.parametrize("err", [LLMUnavailable("down"), LLMBadOutput("bad")])
def test_llm_error_fallback(synth_ctx, err):
    ctx, spec = synth_ctx
    run_with(ctx, err)
    assert ctx.doc.metadata.authors == []
    assert ctx.doc.metadata.title == spec.title
    assert len(codes(ctx, "authors_unparsed")) == 1
    assert ctx.stage_methods["metadata"] == "fallback"


def test_schema_violation_is_fallback(synth_ctx):
    ctx, _ = synth_ctx
    run_with(ctx, {"authors": [{"name": "Ada Example"}]})
    assert ctx.doc.metadata.authors == []
    assert ctx.stage_methods["metadata"] == "fallback"


# ---------------------------------------------------------------- hand-built contexts

def hand_ctx(rows: list[tuple[str, str, float]]) -> ParseContext:
    bld = Builder(1)
    for role, text, y in rows:
        bld.add(0, role, [S(text)], y=y, column=None)
    ctx, _ = bld.build()
    ctx.config = Config(use_llm=False, metadata={"use_image": False})
    return ctx


def test_grouped_emails_expand():
    ctx = hand_ctx([("title", "A Made Up Title", 60.0),
                    ("author_info", "Ada Lovel Bob Byron", 90.0),
                    ("author_info", "{ada,bob}@example.org", 110.0),
                    ("paragraph", "Keywords: alpha, beta; gamma · delta", 200.0)])
    run_with(ctx, answer(("Ada Lovel", [], [], "ada@example.org"),
                         ("Bob Byron", [], [], "bob@example.org")))
    md = ctx.doc.metadata
    assert [a.email for a in md.authors] == ["ada@example.org", "bob@example.org"]
    for a in md.authors:
        bid, s, e = a.spans["email"]
        assert ctx.doc.block(bid).text[s:e] == a.email.split("@")[0]
    assert len(codes(ctx, "email_expanded")) == 2
    assert md.keywords == ["alpha", "beta", "gamma", "delta"]
    assert md.title == "A Made Up Title"
    no_i9(ctx)


def test_no_author_blocks_no_call():
    ctx = hand_ctx([("title", "A Made Up Title", 60.0), ("paragraph", "Body text.", 100.0)])
    fake = FakeLLM([])
    ctx.llm = fake
    md_stage.run(ctx)
    assert fake.calls == [] and ctx.doc.metadata.authors == []
    assert len(codes(ctx, "authors_unparsed")) == 1
    assert ctx.stage_methods["metadata"] == "rules"


# ---------------------------------------------------------------- PKG-101 M: name_marks

def sup_ctx(author_spans: list[list[dict]], **meta) -> ParseContext:
    """Title + one author_info block per entry of `author_spans` (styled spans)."""
    bld = Builder(1)
    bld.add(0, "title", [S("A Made Up Title")], y=60.0, column=None)
    for k, spans in enumerate(author_spans):
        bld.add(0, "author_info", spans, y=90.0 + 20.0 * k, column=None)
    ctx, _ = bld.build()
    ctx.config = Config(use_llm=False, metadata={"use_image": False, **meta})
    return ctx


GLUED = [S("Mira Kestrelova"), S("1,2,3", sup=True), S(", Odo Brannigan"), S("1", sup=True)]


def authors_of(ctx: ParseContext) -> list[tuple[str, list[str]]]:
    return [(a.name, a.marks) for a in ctx.doc.metadata.authors]


def test_name_marks_default_script():
    assert Config().metadata.name_marks == "script"  # accepted: q101-marks


def test_glued_digit_marks_text_drops_script_grounds():
    reply = answer(("Mira Kestrelova", ["1", "2"], [], None), ("Odo Brannigan", ["1"], [], None))
    ctx = sup_ctx([GLUED], name_marks="text")
    run_with(ctx, reply)
    assert authors_of(ctx) == [] and len(codes(ctx, "author_ungrounded")) == 2
    ctx = sup_ctx([GLUED], name_marks="script")
    run_with(ctx, reply)
    assert authors_of(ctx) == [("Mira Kestrelova", ["1", "2"]), ("Odo Brannigan", ["1"])]
    assert codes(ctx, "author_ungrounded") == []
    no_i9(ctx)


def test_glued_letter_mark_returned_in_the_name():
    spans = [S("Ada Lovel, Bob Byron"), S("a,∗", sup=True)]
    reply = answer(("Ada Lovel", [], [], None), ("Bob Byrona", ["a", "∗"], [], None))
    ctx = sup_ctx([spans], name_marks="text")
    run_with(ctx, reply)
    assert authors_of(ctx)[1] == ("Bob Byrona", ["∗"])  # today: the mark stays in the name
    ctx = sup_ctx([spans], name_marks="script")
    run_with(ctx, reply)
    assert authors_of(ctx) == [("Ada Lovel", []), ("Bob Byron", ["a", "∗"])]
    no_i9(ctx)


def test_edge_cut_mark_offered_to_mark_grounding():
    # a short name grounds only exactly: not in the mark-free view, so rule (b) cuts the
    # glued superscript and offers it as a mark although the model did not return one
    spans = [S("Wu Li"), S("a", sup=True)]
    ctx = sup_ctx([spans], name_marks="script")
    run_with(ctx, answer(("Lia", [], [], None)))
    assert authors_of(ctx) == [("Li", ["a"])]
    a = ctx.doc.metadata.authors[0]
    bid, s, e = a.spans["name"]
    assert ctx.doc.block(bid).text[s:e] == "Li"
    no_i9(ctx)


def test_cut_edges_only_superscripts_and_left_separators():
    # no superscript at either edge: unchanged, nothing cut
    assert md_stage._cut_edges("Ab Cd", [False] * 5, 0, 5) == (0, 5, ())
    # trailing ", 12" from a superscript span: cut, the mark offered
    assert md_stage._cut_edges("Ab, 12", [False, False] + [True] * 4, 0, 6) == (0, 2, ("12",))
    # a trailing superscript then a plain comma: the comma left at the edge goes too
    assert md_stage._cut_edges("Ab1,", [False, False, True, False], 0, 3) == (0, 2, ("1",))
    # leading mark and the space after it
    assert md_stage._cut_edges("∗ Ab", [True, False, False, False], 0, 4) == (2, 4, ("∗",))
    # nothing but superscripts: no hit
    assert md_stage._cut_edges("12", [True, True], 0, 2) is None


def test_name_preceded_by_superscript_mark():
    spans = [S("∗", sup=True), S("Ada Lovel and "), S("†", sup=True), S("Bob Byron")]
    ctx = sup_ctx([spans], name_marks="script")
    run_with(ctx, answer(("Ada Lovel", ["∗"], [], None), ("Bob Byron", [], [], None)))
    assert [n for n, _ in authors_of(ctx)] == ["Ada Lovel", "Bob Byron"]
    no_i9(ctx)


def test_superscript_inside_a_name_grounds_as_today():
    spans = [S("Ada M"), S("c", sup=True), S("Donald, Bob Byron")]
    reply = answer(("Ada McDonald", [], [], None), ("Bob Byron", [], [], None))
    ctx_t = sup_ctx([spans], name_marks="text")
    run_with(ctx_t, reply)
    ctx_s = sup_ctx([spans], name_marks="script")
    run_with(ctx_s, reply)
    assert authors_of(ctx_s) == authors_of(ctx_t) == [("Ada McDonald", []), ("Bob Byron", [])]
    assert [a.spans for a in ctx_s.doc.metadata.authors] == \
        [a.spans for a in ctx_t.doc.metadata.authors]
    no_i9(ctx_s)


def test_no_superscripts_identical_to_text():
    blocks = [[S("Ada Lovel, Bob Byron")], [S("ada@example.org")]]
    reply = answer(("Ada Lovel", ["∗"], [], "ada@example.org"), ("Bob Byrne", [], [], None),
                   ("Nobody Here", [], [], None))
    ctx_t = sup_ctx(blocks, name_marks="text")
    run_with(ctx_t, reply)
    ctx_s = sup_ctx(blocks, name_marks="script")
    run_with(ctx_s, reply)
    assert ctx_s.doc.metadata.model_dump() == ctx_t.doc.metadata.model_dump()
    assert [d.model_dump() for d in ctx_s.doc.diagnostics] == \
        [d.model_dump() for d in ctx_t.doc.diagnostics]
    no_i9(ctx_s)


def test_name_absent_is_ungrounded_with_script():
    ctx = sup_ctx([GLUED], name_marks="script")
    run_with(ctx, answer(("Quill Varnasse", ["1"], [], None)))
    assert authors_of(ctx) == [] and len(codes(ctx, "author_ungrounded")) == 1
    no_i9(ctx)


# ---------------------------------------------------------------- PKG-101 R: truncation_retry

def trunc_ctx(**meta) -> ParseContext:
    return sup_ctx([[S("Ada Lovel, Bob Byron")]], **meta)


REPLY_AB = answer(("Ada Lovel", [], [], None), ("Bob Byron", [], [], None))


def test_truncation_retry_default_double():
    assert Config().metadata.truncation_retry == "double"  # accepted: q101-trunc


def test_truncated_then_complete_parses_authors():
    from paperparse.llm import LLMTruncated
    ctx = trunc_ctx(truncation_retry="double")
    fake = FakeLLM([LLMTruncated("cut"), REPLY_AB])
    ctx.llm = fake
    md_stage.run(ctx)
    assert [a.name for a in ctx.doc.metadata.authors] == ["Ada Lovel", "Bob Byron"]
    first, second = fake.calls
    assert first["attempt"] == 0 and second["attempt"] == 1
    assert second["max_tokens"] == 2 * first["max_tokens"] == 2 * prompt.max_tokens
    assert second["messages"] == first["messages"]
    assert {k: v for k, v in second.items() if k not in ("attempt", "max_tokens")} == \
        {k: v for k, v in first.items() if k not in ("attempt", "max_tokens")}
    diags = codes(ctx, "metadata_truncation_retry")
    assert len(diags) == 1 and diags[0].severity == "info" and diags[0].message.endswith(": ok")
    assert codes(ctx, "authors_unparsed") == []
    assert ctx.stage_methods["metadata"] == "llm"
    no_i9(ctx)


@pytest.mark.parametrize("second", ["truncated", "bad", "unavailable"])
def test_truncated_then_failed_is_unparsed(second):
    from paperparse.llm import LLMTruncated
    err = {"truncated": LLMTruncated("cut again"), "bad": LLMBadOutput("not json"),
           "unavailable": LLMUnavailable("down")}[second]
    ctx = trunc_ctx(truncation_retry="double")
    fake = FakeLLM([LLMTruncated("cut"), err])
    ctx.llm = fake
    md_stage.run(ctx)
    assert ctx.doc.metadata.authors == [] and len(fake.calls) == 2
    assert len(codes(ctx, "authors_unparsed")) == 1
    diags = codes(ctx, "metadata_truncation_retry")
    assert len(diags) == 1 and diags[0].message.endswith(": failed")
    assert ctx.stage_methods["metadata"] == "fallback"


def test_truncated_off_one_request():
    from paperparse.llm import LLMTruncated
    ctx = trunc_ctx(truncation_retry="off")
    fake = FakeLLM([LLMTruncated("cut")])
    ctx.llm = fake
    md_stage.run(ctx)
    assert len(fake.calls) == 1 and fake.calls[0]["attempt"] == 0
    assert ctx.doc.metadata.authors == [] and len(codes(ctx, "authors_unparsed")) == 1
    assert codes(ctx, "metadata_truncation_retry") == []


def test_double_does_not_retry_other_errors():
    ctx = trunc_ctx(truncation_retry="double")
    fake = FakeLLM([LLMBadOutput("not json")])
    ctx.llm = fake
    md_stage.run(ctx)
    assert len(fake.calls) == 1 and codes(ctx, "metadata_truncation_retry") == []
    assert len(codes(ctx, "authors_unparsed")) == 1


def test_double_untruncated_answer_one_request():
    ctx = trunc_ctx(truncation_retry="double")
    fake = FakeLLM([REPLY_AB])
    ctx.llm = fake
    md_stage.run(ctx)
    assert len(fake.calls) == 1 and len(ctx.doc.metadata.authors) == 2
