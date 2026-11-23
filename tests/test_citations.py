"""Tests for the citations stage (PKG-25): mentions, xrefs, links, resources."""

from __future__ import annotations

from pathlib import Path

import pytest

from paperparse import pipeline, textnorm
from paperparse.config import Config
from paperparse.context import ParseContext, make_block
from paperparse.llm import FakeLLM, LLMBadOutput, LLMUnavailable
from paperparse.llm.prompts import citations as prompt
from paperparse.llm.schema_check import validate
from paperparse.model import (Equation, Figure, Footnote, RefFields, Reference, Section,
                              Table)
from paperparse.pdf.atoms import Char, DocAtoms, Line, LinkAtom, PageAtoms, Span
from paperparse.pipeline import STAGES
from paperparse.stages import citations as cs
from paperparse.verify import verify

CHAR_W = 5.0
LINE_H = 10.0
LEAD = 12.0


# ---------------------------------------------------------------- hand-built documents

class Builder:
    """Blocks of one-line-per-row text at explicit positions on explicit pages."""

    def __init__(self, n_pages: int = 1) -> None:
        self.n_pages = n_pages
        self.specs: list[tuple[int, str, list[str], float, float]] = []
        self.links: list[LinkAtom] = []

    def block(self, role: str, *lines: str, page: int = 0, x: float = 60.0,
              y: float = 60.0) -> int:
        self.specs.append((page, role, list(lines), x, y))
        return len(self.specs) - 1

    def char_rect(self, k: int, needle: str, occurrence: int = 0) -> tuple:
        """Rect over `needle` in block k (single line)."""
        page, _, lines, x, y = self.specs[k]
        for li, text in enumerate(lines):
            i = -1
            for _ in range(occurrence + 1):
                i = text.find(needle, i + 1)
                if i < 0:
                    break
            if i >= 0:
                yy = y + li * LEAD
                return (x + i * CHAR_W, yy, x + (i + len(needle)) * CHAR_W, yy + LINE_H)
        raise ValueError(needle)

    def link_to(self, k: int, needle: str, dest_page: int, dest: tuple[float, float]) -> None:
        page = self.specs[k][0]
        self.links.append(LinkAtom(page=page, bbox=self.char_rect(k, needle), kind="named",
                                   dest_page=dest_page, dest_point=dest, dest_name="d"))

    def uri(self, k: int, needle: str, url: str) -> None:
        self.links.append(LinkAtom(page=self.specs[k][0], bbox=self.char_rect(k, needle),
                                   kind="uri", uri=url))

    def build(self, llm=None, **cit_cfg) -> ParseContext:
        pages = [PageAtoms(index=i, width=612.0, height=792.0, rotation=0,
                           text_layer="native") for i in range(self.n_pages)]
        groups: list[list[Line]] = []
        n = 0
        for page, _, lines, x, y in self.specs:
            g = []
            for li, text in enumerate(lines):
                yy = y + li * LEAD
                chars = [Char(c=c, bbox=(x + i * CHAR_W, yy, x + (i + 1) * CHAR_W, yy + LINE_H))
                         for i, c in enumerate(text)]
                bb = (x, yy, x + max(1, len(text)) * CHAR_W, yy + LINE_H)
                sp = Span(text=text, bbox=bb, font="Times-Roman", size=10.0, flags=0, color=0,
                          origin=(x, yy + LINE_H), chars=chars)
                ln = Line(id=f"p{page:03d}-l{n:04d}", page=page, bbox=bb, spans=[sp],
                          text=text, dir=(1.0, 0.0), baseline_y=yy + LINE_H, src_block=n)
                n += 1
                pages[page].lines.append(ln)
                g.append(ln)
            groups.append(g)
        for lk in self.links:
            pages[lk.page].links.append(lk)
        atoms = DocAtoms(path="hand.pdf", sha256="0" * 64, pages=pages)
        cfg = Config(use_llm=llm is not None, citations=cit_cfg)
        ctx = ParseContext(pdf_path=Path("hand.pdf"), config=cfg, llm=llm, atoms=atoms)
        ctx.lexicon = textnorm.build_lexicon(ln.text for p in pages for ln in p.lines)
        ctx.doc = pipeline._new_document(ctx)
        blocks = []
        per_page: dict[int, int] = {}
        order = 0
        for (page, role, *_), g in zip(self.specs, groups):
            idx = per_page.get(page, 0)
            per_page[page] = idx + 1
            b = make_block(ctx, page, idx, g)
            b.role = role
            if role in ("paragraph", "heading", "reference_entry", "list_item", "equation"):
                b.order = order
                order += 1
                ctx.page_order.setdefault(page, []).append(b.id)
            ctx.rule_order.setdefault(page, []).append(b.id)
            blocks.append(b)
        ctx.doc.blocks = blocks
        return ctx


def add_refs(ctx: ParseContext, raws: list[str], *, labels: bool = False,
             authors: list[list[str]] | None = None) -> None:
    """One Reference per reference_entry block, in block order (raw = block text)."""
    blocks = [b for b in ctx.doc.blocks if b.role == "reference_entry"]
    refs = []
    for i, b in enumerate(blocks):
        assert b.text == raws[i]
        label = raws[i].split()[0] if labels else None
        fields = RefFields(authors=authors[i]) if authors else RefFields()
        refs.append(Reference(id=f"ref-{i + 1:03d}", index=i, label=label, block_ids=[b.id],
                              raw=b.text, fields=fields, field_spans={}, parse_source="none"))
    ctx.doc.references = refs


def text_doc(paragraphs: list[str], refs: list[str], *, labels: bool = False,
             llm=None, roles: list[str] | None = None, **cfg) -> ParseContext:
    bd = Builder()
    y = 60.0
    for i, p in enumerate(paragraphs):
        bd.block(roles[i] if roles else "paragraph", p, y=y)
        y += 30
    y = 400.0
    for r in refs:
        bd.block("reference_entry", r, y=y)
        y += 20
    ctx = bd.build(llm=llm, **cfg)
    add_refs(ctx, refs, labels=labels)
    return ctx


AY_REFS = [
    "Jacob Devlin, Ming Chang, and Kenton Lee. 2019. Pre-training of encoders. In Proc.",
    "Matthew Peters, Mark Neumann, and Ann Iyyer. 2018. Deep representations. In Proc.",
    "Alice Smith and Bob Jones. 2020. A joint study of things. Journal of Studies.",
]
NUM_REFS = [f"[{i}] A. Author{i}. Title number {i}. Venue, 20{10 + i}." for i in range(1, 7)]


def check_spans(ctx: ParseContext) -> None:
    doc = ctx.doc
    for m in [*doc.citations, *doc.xrefs]:
        assert doc.block(m.block_id).text[m.start:m.end] == m.text


def mentions(ctx: ParseContext) -> list[tuple[str, list[str], bool, str]]:
    return [(m.text, m.ref_ids, m.resolved, m.style) for m in ctx.doc.citations]


# ---------------------------------------------------------------- prompt module

def test_prompt_module():
    assert prompt.VERSION == "citations/v1"
    assert prompt.max_tokens(10) == 240
    msgs = prompt.build_messages([("m1", "Wang et al., 2021", "x" * 500)],
                                 [("ref-001", "y" * 300)])
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    body = msgs[1]["content"]
    assert 'm1 "Wang et al., 2021"' in body and "x" * 201 not in body
    assert "ref-001 " + "y" * 120 in body and "y" * 121 not in body
    sch = prompt.schema(["m1", "m2"], ["ref-001", "ref-002"])
    assert validate({"links": [{"mention": "m1", "ref": "ref-002"},
                               {"mention": "m2", "ref": None}]}, sch) == []
    assert validate({"links": [{"mention": "m1", "ref": "ref-003"}]}, sch)
    assert validate({"links": [{"mention": "m9", "ref": None}]}, sch)
    assert validate({"links": [{"mention": "m1", "ref": "ref-001", "text": "x"}]}, sch)


# ---------------------------------------------------------------- author-year markers

def test_parenthetical_author_year():
    ctx = text_doc(["as shown before (Devlin et al., 2019) for this."], AY_REFS)
    cs.run(ctx)
    assert mentions(ctx) == [("Devlin et al., 2019", ["ref-001"], True, "author_year")]
    m = ctx.doc.citations[0]
    assert m.source == "marker_match" and m.id == "cit-0001"
    check_spans(ctx)


def test_textual_author_year():
    ctx = text_doc(["Devlin et al. (2019) showed this."], AY_REFS)
    cs.run(ctx)
    assert mentions(ctx) == [("Devlin et al. (2019)", ["ref-001"], True, "author_year")]
    check_spans(ctx)


def test_two_works_in_one_parenthesis_with_suffix():
    refs = ["Jacob Devlin and Ann Lee. 2019a. First paper. In Proc.",
            "Jacob Devlin and Ann Lee. 2019b. Second paper. In Proc.",
            "Matthew Peters and Mark Neumann. 2018. Deep representations. In Proc."]
    para = ["Prior work (Peters et al., 2018; Devlin et al., 2019a) did it."]
    ctx = text_doc(para, refs, group_mentions=False)
    cs.run(ctx)
    assert mentions(ctx) == [("Peters et al., 2018", ["ref-003"], True, "author_year"),
                             ("Devlin et al., 2019a", ["ref-001"], True, "author_year")]
    check_spans(ctx)
    # default (group_mentions): one mention for the group, items resolved one by one
    ctx = text_doc(para, refs)
    cs.run(ctx)
    assert mentions(ctx) == [("Peters et al., 2018; Devlin et al., 2019a",
                              ["ref-003", "ref-001"], True, "author_year")]
    assert cite_anns(ctx) == [("Peters et al., 2018", "ref-003"),
                              ("Devlin et al., 2019a", "ref-001")]
    check_spans(ctx)


def test_year_without_suffix_is_ambiguous_between_suffixed_entries():
    refs = ["Jacob Devlin and Ann Lee. 2019a. First paper. In Proc.",
            "Jacob Devlin and Ann Lee. 2019b. Second paper. In Proc."]
    ctx = text_doc(["See Devlin et al. (2019) here."], refs)
    cs.run(ctx)
    assert mentions(ctx) == [("Devlin et al. (2019)", [], False, "author_year")]


def test_two_author_textual():
    ctx = text_doc(["As Smith and Jones (2020) argue."], AY_REFS)
    cs.run(ctx)
    assert mentions(ctx) == [("Smith and Jones (2020)", ["ref-003"], True, "author_year")]
    check_spans(ctx)


def test_surname_from_authors_field():
    refs = ["Smith, A. and Jones, B. 2020. A joint study. Journal."]
    ctx = text_doc(["As Smith and Jones (2020) argue."], refs)
    ctx.doc.references[0].fields.authors = ["Smith, A."]
    cs.run(ctx)
    assert mentions(ctx) == [("Smith and Jones (2020)", ["ref-001"], True, "author_year")]


def test_lowercase_year_is_no_mention():
    ctx = text_doc(["The model was released in 2019 and improved."], AY_REFS)
    cs.run(ctx)
    assert ctx.doc.citations == []


def test_no_markers_in_reference_entries_or_furniture():
    ctx = text_doc(["Devlin et al. (2019) is cited.", "Smith (2020) header"], AY_REFS,
                   roles=["page_header", "page_footer"])
    cs.run(ctx)
    assert ctx.doc.citations == []  # bibliography entries contain "Devlin, …. 2019" too


def test_author_year_skipped_in_numeric_paper():
    ctx = text_doc(["Results on WMT 2014 English-German [2] are good."], NUM_REFS,
                   labels=True)
    cs.run(ctx)
    assert mentions(ctx) == [("[2]", ["ref-002"], True, "numeric")]
    assert any(d.code == "author_year_markers_skipped" and d.severity == "info"
               for d in ctx.doc.diagnostics)


# ---------------------------------------------------------------- numeric markers

def test_numeric_range_and_list():
    ctx = text_doc(["Several works [3–5] and others [1, 2] exist."], NUM_REFS, labels=True)
    cs.run(ctx)
    assert mentions(ctx) == [("[3–5]", ["ref-003", "ref-004", "ref-005"], True, "numeric"),
                             ("[1, 2]", ["ref-001", "ref-002"], True, "numeric")]
    check_spans(ctx)


def test_numeric_by_index_when_labels_absent():
    refs = [f"Author{i}. Title {i}. Venue, 20{10 + i}." for i in range(1, 4)]
    ctx = text_doc(["See [2] and [1-3]."], refs)
    cs.run(ctx)
    assert mentions(ctx) == [("[2]", ["ref-002"], True, "numeric"),
                             ("[1-3]", ["ref-001", "ref-002", "ref-003"], True, "numeric")]


def test_numeric_skipped_when_number_exceeds_references():
    para = ["See [2] and the interval [0, 100]."]
    ctx = text_doc(para, NUM_REFS, labels=True, numeric_gate="document")
    cs.run(ctx)
    assert ctx.doc.citations == []
    assert any(d.code == "numeric_markers_skipped" for d in ctx.doc.diagnostics)
    # default (numeric_gate "marker"): [2] is used, [0, 100] maps to nothing
    ctx = text_doc(para, NUM_REFS, labels=True)
    cs.run(ctx)
    assert mentions(ctx) == [("[2]", ["ref-002"], True, "numeric")]
    assert any(d.code == "numeric_markers_out_of_range" for d in ctx.doc.diagnostics)


# ---------------------------------------------------------------- LLM resolve

WANG_REFS = ["Carl Wang and Dan Lee. 2021. First work on graphs. Venue A.",
             "Carl Wang and Eve Kim. 2021. Second work on trees. Venue B.",
             "Alice Smith and Bob Jones. 2020. A joint study of things. Journal."]


def test_ambiguous_unresolved_without_llm():
    ctx = text_doc(["This follows Wang et al. (2021) closely."], WANG_REFS)
    cs.run(ctx)
    assert mentions(ctx) == [("Wang et al. (2021)", [], False, "author_year")]
    assert ctx.stage_methods["citations"] == "rules"
    assert any(d.code == "citations_unresolved" and d.severity == "warn"
               for d in ctx.doc.diagnostics)
    b = ctx.doc.block(ctx.doc.citations[0].block_id)
    assert [(a.kind, a.target) for a in b.anns] == [("cite", None)]


def test_ambiguous_resolved_by_llm():
    fake = FakeLLM([{"links": [{"mention": "m1", "ref": "ref-002"}]}])
    ctx = text_doc(["This follows Wang et al. (2021) closely."], WANG_REFS, llm=fake)
    cs.run(ctx)
    assert mentions(ctx) == [("Wang et al. (2021)", ["ref-002"], True, "author_year")]
    assert ctx.doc.citations[0].source == "marker_match"
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["stage"] == "citations" and call["think"] is False
    assert call["temperature"] == 0.0 and call["prompt_version"] == "citations/v1"
    assert call["max_tokens"] == prompt.max_tokens(1)
    enum = call["json_schema"]["properties"]["links"]["items"]["properties"]["ref"]["anyOf"][0]
    assert enum["enum"] == ["ref-001", "ref-002"]  # same surname/year only, not Smith 2020
    user = call["messages"][1]["content"]
    assert 'm1 "Wang et al. (2021)"' in user and "closely" in user
    assert ctx.stage_methods["citations"] == "llm"
    assert ctx.prompt_versions["citations"] == "citations/v1"
    assert any(d.code == "citations_llm_resolved" for d in ctx.doc.diagnostics)
    b = ctx.doc.block(ctx.doc.citations[0].block_id)
    assert ("cite", "ref-002") in [(a.kind, a.target) for a in b.anns]


def test_llm_null_leaves_unresolved():
    fake = FakeLLM([{"links": [{"mention": "m1", "ref": None}]}])
    ctx = text_doc(["This follows Wang et al. (2021) closely."], WANG_REFS, llm=fake)
    cs.run(ctx)
    assert mentions(ctx) == [("Wang et al. (2021)", [], False, "author_year")]
    assert len(fake.calls) == 1


def test_llm_answer_outside_candidates_rejected_by_schema():
    fake = FakeLLM([{"links": [{"mention": "m1", "ref": "ref-003"}]}])
    ctx = text_doc(["This follows Wang et al. (2021) closely."], WANG_REFS, llm=fake)
    cs.run(ctx)
    assert mentions(ctx)[0][2] is False
    assert any(d.code == "citations_llm_failed" for d in ctx.doc.diagnostics)
    assert ctx.stage_methods["citations"] == "fallback"


@pytest.mark.parametrize("exc", [LLMUnavailable("down"), LLMBadOutput("bad")])
def test_llm_errors_leave_unresolved(exc):
    fake = FakeLLM([exc])
    ctx = text_doc(["This follows Wang et al. (2021) closely."], WANG_REFS, llm=fake)
    cs.run(ctx)
    assert mentions(ctx)[0][2] is False


def test_llm_not_called_when_everything_resolves():
    fake = FakeLLM([])
    ctx = text_doc(["As Smith and Jones (2020) argue."], WANG_REFS, llm=fake)
    cs.run(ctx)
    assert fake.calls == [] and ctx.stage_methods["citations"] == "rules"
    assert "citations" not in ctx.prompt_versions


def test_llm_disabled_by_config():
    fake = FakeLLM([])
    ctx = text_doc(["This follows Wang et al. (2021) closely."], WANG_REFS, llm=fake,
                   llm_resolve=False)
    cs.run(ctx)
    assert fake.calls == []


def test_llm_call_cap_and_batches():
    para = " ".join(["Wang et al. (2021) again."] * 70)
    seen: list[int] = []

    def responder(messages, **kw):
        ids = kw["json_schema"]["properties"]["links"]["items"]["properties"]["mention"]["enum"]
        seen.append(len(ids))
        return {"links": [{"mention": i, "ref": "ref-001"} for i in ids]}

    fake = FakeLLM(responder)
    ctx = text_doc([para], WANG_REFS, llm=fake)
    cs.run(ctx)
    assert seen == [30, 30]  # max_resolve_calls = 2, 30 mentions per call
    assert sum(m.resolved for m in ctx.doc.citations) == 60

    fake1 = FakeLLM(responder)
    ctx = text_doc([para], WANG_REFS, llm=fake1, max_resolve_calls=1)
    cs.run(ctx)
    assert len(fake1.calls) == 1


def test_max_candidates_cap():
    refs = [f"Carl Wang and Person{i}. 2021. Work {i}. Venue." for i in range(6)]
    fake = FakeLLM([{"links": [{"mention": "m1", "ref": None}]}])
    ctx = text_doc(["See Wang et al. (2021)."], refs, llm=fake, max_candidates=3)
    cs.run(ctx)
    enum = (fake.calls[0]["json_schema"]["properties"]["links"]["items"]["properties"]
            ["ref"]["anyOf"][0]["enum"])
    assert enum == ["ref-001", "ref-002", "ref-003"]


# ---------------------------------------------------------------- links from PDF links

def two_column_bib() -> tuple[Builder, list[int], list[str]]:
    """Left column refs at y=100/124/148, right column refs offset by +6 (two-column
    bibliography where the columns' entry starts interleave in y)."""
    bd = Builder(n_pages=2)
    body = bd.block("paragraph", "Prior work [5] and [2] matters.", page=0, x=60, y=80)
    raws = []
    ks = []
    for i, (x, y) in enumerate([(60, 100), (60, 124), (60, 148),
                                (320, 106), (320, 130), (320, 154)]):
        raw = f"[{i + 1}] Name{i + 1}. Title {i + 1}. Venue."
        raws.append(raw)
        ks.append(bd.block("reference_entry", raw, page=1, x=x, y=y))
    return bd, [body, *ks], raws


def test_two_column_bibliography_link_resolution():
    bd, ks, raws = two_column_bib()
    # hyperref-style anchors: a few points above the entry, a few points left of it
    bd.link_to(ks[0], "[5]", 1, (315.0, 127.0))
    bd.link_to(ks[0], "[2]", 1, (55.0, 121.0))
    ctx = bd.build()
    add_refs(ctx, raws, labels=True)
    assert cs.reference_at(ctx, 1, (315.0, 127.0)).id == "ref-005"
    assert cs.reference_at(ctx, 1, (55.0, 121.0)).id == "ref-002"
    cs.run(ctx)
    assert [(m.text, m.ref_ids, m.source) for m in ctx.doc.citations] == [
        ("[5]", ["ref-005"], "pdf_link"), ("[2]", ["ref-002"], "pdf_link")]
    check_spans(ctx)


def test_reference_at_column_tolerance_is_config():
    bd, ks, raws = two_column_bib()
    ctx = bd.build(column_tol=1.0)
    add_refs(ctx, raws, labels=True)
    # 5 points left of the right column is outside a 1-point tolerance: falls to the
    # containment check, which finds nothing
    assert cs.reference_at(ctx, 1, (315.0, 127.0)) is None
    assert cs.reference_at(ctx, 1, (322.0, 132.0)).id == "ref-005"  # inside a line box


def test_reference_at_rejects_float_above_bibliography():
    bd = Builder()
    bd.block("table_caption", "Table 4: Results.", x=60, y=60)
    bd.block("heading", "References", x=60, y=200)
    bd.block("reference_entry", "[1] A. Author. Title. Venue.", x=60, y=230)
    ctx = bd.build()
    add_refs(ctx, ["[1] A. Author. Title. Venue."], labels=True)
    assert cs.reference_at(ctx, 0, (60.0, 57.0)) is None
    assert cs.reference_at(ctx, 0, (60.0, 227.0)).id == "ref-001"


def test_link_mentions_merge_and_xrefs():
    bd = Builder()
    body = bd.block("paragraph", "As in (Peters et al., 2018) and Figure 1, Table 2, Section 3,",
                    "Eq. 4 and note 5 plus Box 6.", x=60, y=60)
    sec = bd.block("heading", "3 Method", x=60, y=200)
    cap = bd.block("figure_caption", "Figure 1: A picture.", x=60, y=260)
    tb = bd.block("table_body", "a b c", x=60, y=300)
    eq = bd.block("equation", "x = y (4)", x=60, y=340)
    fn = bd.block("footnote", "5 A note.", x=60, y=700)
    oth = bd.block("paragraph", "Plain text here.", x=60, y=600)
    ref = bd.block("reference_entry", "Matthew Peters. 2018. Deep things. In Proc.", x=60,
                   y=740)
    bd.link_to(body, "(Peters et al.,", 0, (60.0, 737.0))
    bd.link_to(body, "2018)", 0, (60.0, 737.0))
    bd.link_to(body, "Figure 1", 0, (60.0, 257.0))
    bd.link_to(body, "Table 2", 0, (60.0, 297.0))
    bd.link_to(body, "Section 3", 0, (60.0, 197.0))
    bd.link_to(body, "Eq. 4", 0, (60.0, 337.0))
    bd.link_to(body, "note 5", 0, (60.0, 697.0))
    bd.link_to(body, "Box 6", 0, (60.0, 597.0))
    bd.links.append(LinkAtom(page=0, bbox=(400, 400, 410, 410), kind="named", dest_page=0,
                             dest_point=(60.0, 60.0), dest_name="x"))  # over no text
    bd.links.append(LinkAtom(page=0, bbox=(60, 60, 70, 70), kind="named", dest_page=None,
                             dest_point=None, dest_name="missing"))  # unresolved dest
    ctx = bd.build()
    add_refs(ctx, ["Matthew Peters. 2018. Deep things. In Proc."])
    d = ctx.doc
    bid = lambda k: d.blocks[k].id  # noqa: E731
    d.figures = [Figure(id="fig-01", label="Figure 1", number="1", page=0, bbox=(0, 0, 1, 1),
                        bbox_source="vlm", caption_block_ids=[bid(cap)],
                        caption_text="Figure 1: A picture.", text_block_ids=[])]
    d.tables = [Table(id="tbl-01", label="Table 2", number="2", page=0, bbox=(0, 0, 1, 1),
                      caption_block_ids=[], caption_text="", body_block_ids=[bid(tb)],
                      n_rows=0, n_cols=0, header_rows=0, cells=[], structure_source="vlm")]
    d.equations = [Equation(id="eq-001", page=0, bbox=(0, 0, 1, 1), block_id=bid(eq),
                            number="4", glyphs="x = y (4)", latex=None, latex_source=None,
                            validation_score=None)]
    d.sections = [Section(id="sec-0001", level=1, number="3", title="Method", kind="body",
                          heading_block_id=bid(sec), heading_block_ids=[bid(sec)],
                          block_ids=[bid(sec)], children=[],
                          parent=None, page_start=0, toc_match=None)]
    d.footnotes = [Footnote(id="fn-01", page=0, marker="5", block_ids=[bid(fn)],
                            text="A note.", kind="body", ref_sites=[])]
    lr = cs.mentions_from_links(ctx)
    assert lr.n_internal == 9 and lr.n_unmapped == 1 and lr.n_raw == 8
    assert lr.n_raw + lr.n_unmapped == lr.n_internal
    assert [(m.text, m.ref_ids, m.style) for m in lr.mentions] == [
        ("Peters et al., 2018", ["ref-001"], "author_year")]
    got = sorted((x.text, x.target_kind, x.target_id) for x in lr.xrefs)
    assert got == sorted([("Figure 1", "figure", "fig-01"), ("Table 2", "table", "tbl-01"),
                          ("Section 3", "section", "sec-0001"),
                          ("Eq. 4", "equation", "eq-001"), ("note 5", "footnote", "fn-01"),
                          ("Box 6", "other", None)])
    for x in lr.xrefs:
        assert d.block(x.block_id).text[x.start:x.end] == x.text
    assert sum(dg.code == "link_unmapped" for dg in d.diagnostics) == 1
    cs.run(ctx)
    check_spans(ctx)
    kinds = [(a.kind, a.target) for a in d.blocks[body].anns]
    assert ("cite", "ref-001") in kinds and ("xref", "fig-01") in kinds
    assert len(kinds) == len(set(kinds))
    cs.run(ctx)  # re-running adds no duplicate annotations
    assert len(d.blocks[body].anns) == len(kinds)


def test_target_at_is_column_aware_and_uses_float_members():
    bd = Builder()
    left = bd.block("paragraph", "Left column text.", x=60, y=100)
    figt = bd.block("figure_text", "axis label", x=320, y=104)
    cap = bd.block("figure_caption", "Figure 2: Right.", x=320, y=160)
    ctx = bd.build()
    d = ctx.doc
    d.figures = [Figure(id="fig-02", label="Figure 2", number="2", page=0, bbox=(0, 0, 1, 1),
                        bbox_source="vlm", caption_block_ids=[d.blocks[cap].id],
                        caption_text="Figure 2: Right.", text_block_ids=[d.blocks[figt].id])]
    # anchor at the top of the right-column float: the left paragraph (top 100) is
    # nearer in y but in the other column; the figure's member block maps to the figure
    assert cs.target_at(ctx, 0, (318.0, 101.0)) == ("figure", "fig-02")
    assert cs.target_at(ctx, 0, (58.0, 97.0)) == ("other", None)
    assert left == 0


def test_no_internal_links_diagnostic():
    ctx = text_doc(["Nothing cited."], AY_REFS)
    cs.run(ctx)
    assert any(d.code == "no_internal_links" and d.severity == "info"
               for d in ctx.doc.diagnostics)


def test_mention_style():
    assert cs.mention_style("[12]") == "numeric" and cs.mention_style("7") == "numeric"
    assert cs.mention_style("Peters et al., 2018") == "author_year"
    assert cs.mention_style("Vaswani") == "author_year"
    assert cs.mention_style("ibid") == "other"


# ---------------------------------------------------------------- links and resources

def test_url_broken_across_lines():
    bd = Builder()
    k = bd.block("paragraph", "Code is at https://github.com/org/", "repo-name for all.")
    bd.block("paragraph", "See https://example.org/abc", "for details.", y=200)
    ctx = bd.build()
    links = cs.collect_links(ctx)
    assert [(lk.url, lk.source) for lk in links] == [
        ("https://github.com/org/repo-name", "text"), ("https://example.org/abc", "text")]
    lk = links[0]
    b = ctx.doc.blocks[k]
    assert b.text[lk.start:lk.end] == "https://github.com/org/ repo-name"
    assert lk.bbox is not None and lk.block_id == b.id


def test_url_line_break_after_dot():
    bd = Builder()
    bd.block("paragraph", "Read https://blog.", "example.com/post-one. Then more.")
    bd.block("paragraph", "Board at https://site.org/faq).", "The end.", y=200)
    ctx = bd.build()
    assert [lk.url for lk in cs.collect_links(ctx)] == [
        "https://blog.example.com/post-one", "https://site.org/faq"]


def test_url_trailing_punctuation_and_hosts():
    bd = Builder()
    bd.block("paragraph", "Weights: https://huggingface.co/org/model-x. Data at",
             "https://huggingface.co/datasets/org/set, paper https://arxiv.org/abs/2101.00001;",
             "demo https://huggingface.co/spaces/org/app and (github.com/team/tool) or",
             "www.example.com/page/ and https://team.github.io/proj/ too.")
    ctx = bd.build()
    cs.run(ctx)
    urls = [lk.url for lk in ctx.doc.links]
    assert urls == ["https://huggingface.co/org/model-x", "https://huggingface.co/datasets/org/set",
                    "https://arxiv.org/abs/2101.00001", "https://huggingface.co/spaces/org/app",
                    "github.com/team/tool", "www.example.com/page/",
                    "https://team.github.io/proj/"]
    kinds = [(r.kind, r.host) for r in ctx.doc.resources]
    assert kinds == [("model", "huggingface.co"), ("dataset", "huggingface.co"),
                     ("paper", "arxiv.org"), ("demo", "huggingface.co"),
                     ("code_repo", "github.com"), ("other", "example.com"),
                     ("project_page", "team.github.io")]
    assert all(r.own is None and not r.in_footnote for r in ctx.doc.resources)
    b = ctx.doc.blocks[0]
    assert [a.target for a in b.anns if a.kind == "link"] == urls


def test_classify_url_table():
    cases = {
        "https://gitlab.com/a/b": "code_repo", "https://bitbucket.org/a/b": "code_repo",
        "https://codeberg.org/a/b": "code_repo", "https://sourceforge.net/p/x": "code_repo",
        "https://zenodo.org/record/1": "dataset", "https://www.kaggle.com/datasets/a/b": "dataset",
        "https://kaggle.com/competitions/x": "other", "https://figshare.com/x": "dataset",
        "https://datahub.io/core/x": "dataset", "https://doi.org/10.1/x": "paper",
        "https://aclanthology.org/X1-1": "paper", "https://openreview.net/forum?id=x": "paper",
        "https://huggingface.co/": "other", "https://example.com": "other",
    }
    for url, kind in cases.items():
        assert cs.classify_url(url)[0] == kind, url


def test_footnote_url_becomes_resource_and_dedup():
    bd = Builder()
    p = bd.block("paragraph", "Our code is public.1 See also https://github.com/me/tool.")
    fn = bd.block("footnote", "1https://github.com/me/tool", x=60, y=700)
    ctx = bd.build()
    cs.run(ctx)
    assert [lk.block_id for lk in ctx.doc.links] == [ctx.doc.blocks[p].id,
                                                    ctx.doc.blocks[fn].id]
    assert len(ctx.doc.resources) == 1
    r = ctx.doc.resources[0]
    assert r.kind == "code_repo" and r.in_footnote is True
    assert r.block_ids == [ctx.doc.blocks[p].id, ctx.doc.blocks[fn].id]


def test_text_url_equal_to_annotation_is_skipped():
    bd = Builder()
    k = bd.block("paragraph", "Code: https://www.github.com/me/tool/ is here.")
    bd.uri(k, "https://www.github.com/me/tool/", "http://github.com/me/tool")
    ctx = bd.build()
    cs.run(ctx)
    assert [(lk.url, lk.source) for lk in ctx.doc.links] == [
        ("http://github.com/me/tool", "annotation")]
    lk = ctx.doc.links[0]
    assert ctx.doc.blocks[k].text[lk.start:lk.end] == "https://www.github.com/me/tool/"
    assert cs.normalize_url("HTTPS://www.GitHub.com/me/tool/") == "github.com/me/tool"


def test_no_urls_from_furniture():
    bd = Builder()
    bd.block("page_header", "Preprint at https://example.org/x")
    ctx = bd.build()
    assert cs.collect_links(ctx) == []


# ---------------------------------------------------------------- synthetic PDF

def prepare_synth(pdf: Path, spec) -> ParseContext:
    """No-LLM stages through `references`; table cells set to table_body (VLM stand-in)."""
    ctx = ParseContext(pdf_path=Path(pdf), config=Config(use_llm=False), llm=None)
    for name, mod in STAGES:
        if name == "citations":
            break
        mod.run(ctx)
        if name == "extract":
            ctx.lexicon = textnorm.build_lexicon(
                ln.text for p in ctx.atoms.pages for ln in p.lines)
            ctx.doc = pipeline._new_document(ctx)
        if name == "rule_roles":
            for b in ctx.doc.blocks:
                if b.role == "reference_entry" and not any(
                        r.startswith(b.text) for r in spec.references):
                    b.role = "table_body"
    return ctx


def test_synth_link_mentions(synth_two_col):
    pdf, spec = synth_two_col
    ctx = prepare_synth(pdf, spec)
    assert len(ctx.doc.references) == len(spec.references)
    cs.run(ctx)
    doc = ctx.doc
    got = [(m.text, m.ref_ids, m.source, m.resolved, m.style) for m in doc.citations]
    assert got == [("[1]", ["ref-001"], "pdf_link", True, "numeric"),
                   ("[2]", ["ref-002"], "pdf_link", True, "numeric")]
    check_spans(ctx)
    assert ctx.stage_methods["citations"] == "rules"
    # the URI link: once in links (annotation), once as a code_repo resource
    gh = [lk for lk in doc.links if "github.com" in lk.url]
    assert [(lk.url, lk.source) for lk in gh] == [(spec.uri_links[0], "annotation")]
    assert gh[0].block_id is not None
    res = [r for r in doc.resources if r.host == "github.com"]
    assert len(res) == 1 and res[0].kind == "code_repo"


def test_synth_marker_path_without_links(synth_two_col):
    pdf, spec = synth_two_col
    ctx = prepare_synth(pdf, spec)
    for p in ctx.atoms.pages:
        p.links = []
    cs.run(ctx)
    got = [(m.text, m.ref_ids, m.source, m.resolved) for m in ctx.doc.citations]
    assert got == [("[1]", ["ref-001"], "marker_match", True),
                   ("[2]", ["ref-002"], "marker_match", True)]
    check_spans(ctx)
    assert any(d.code == "no_internal_links" for d in ctx.doc.diagnostics)
    gh = [lk for lk in ctx.doc.links if "github.com" in lk.url]
    assert [lk.source for lk in gh] == ["text"]  # without the annotation the text URL counts


def test_synth_pipeline_verifies(synth_two_col):
    doc = pipeline.parse(synth_two_col[0], Config(use_llm=False))
    codes = {d.code for d in doc.diagnostics if d.severity == "error"}
    assert "dangling_id" not in codes and "span_mismatch" not in codes
    assert doc.pipeline.stage_methods["citations"] == "rules"


# ---------------------------------------------------------------- attention.pdf

@pytest.mark.needs_paper
def test_attention_no_llm(attention_pdf):
    captured: dict = {}
    real_run = cs.run

    def spy(ctx):
        captured["links"] = cs.mentions_from_links(ctx)
        ctx.doc.diagnostics = [d for d in ctx.doc.diagnostics if d.code != "link_unmapped"]
        real_run(ctx)
        captured["ctx"] = ctx

    stages = [(n, (type("M", (), {"NAME": n, "run": staticmethod(spy)}) if n == "citations"
                   else m)) for n, m in STAGES]
    orig = pipeline.STAGES
    pipeline.STAGES = stages
    try:
        doc = pipeline.parse(attention_pdf, Config(use_llm=False))
    finally:
        pipeline.STAGES = orig
    ctx = captured["ctx"]
    links = [m for m in doc.citations if m.source == "pdf_link"]
    assert sum(len(m.ref_ids) for m in links) >= 72  # citation groups carry several refs
    assert sum(m.resolved for m in links) / len(links) >= 0.95
    cite = [a for b in doc.blocks for a in b.anns if a.kind == "cite"]
    assert len(cite) >= 72  # one annotation per cited item
    assert len(doc.xrefs) >= 15
    for m in [*doc.citations, *doc.xrefs]:
        assert doc.block(m.block_id).text[m.start:m.end] == m.text
    uris = [lk for p in ctx.atoms.pages for lk in p.links if lk.kind == "uri"]
    ann = [lk for lk in doc.links if lk.source == "annotation"]
    assert sorted(lk.url for lk in ann) == sorted(lk.uri for lk in uris)
    assert any(r.kind == "code_repo" and "tensor2tensor" in r.url for r in doc.resources)
    lr = captured["links"]
    n_internal = sum(1 for p in ctx.atoms.pages for lk in p.links if cs._is_internal(lk))
    n_unmapped = sum(d.code == "link_unmapped" for d in doc.diagnostics)
    assert lr.n_raw + n_unmapped == n_internal == lr.n_internal
    codes = {d.code for d in doc.diagnostics if d.severity == "error"}
    assert "dangling_id" not in codes and "span_mismatch" not in codes


def test_verify_clean_on_hand_built():
    fake = FakeLLM([{"links": [{"mention": "m1", "ref": "ref-001"}]}])
    ctx = text_doc(["This follows Wang et al. (2021) at https://github.com/a/b."],
                   WANG_REFS, llm=fake)
    cs.run(ctx)
    diags = verify(ctx.doc, ctx.atoms)
    assert not [d for d in diags if d.code in ("dangling_id", "span_mismatch")]


# ---------------------------------------------------------------- PKG-44: citation groups

GROUP = {"group_mentions": True}


def cite_anns(ctx: ParseContext, k: int = 0) -> list[tuple[str, str | None]]:
    b = ctx.doc.blocks[k]
    return [(b.text[a.start:a.end], a.target) for a in b.anns if a.kind == "cite"]


def test_group_author_year_three_in_parentheses():
    ctx = text_doc(["Prior work (Devlin et al., 2019; Peters et al., 2018; Smith and "
                    "Jones, 2020) did it."], AY_REFS, **GROUP)
    cs.run(ctx)
    assert mentions(ctx) == [
        ("Devlin et al., 2019; Peters et al., 2018; Smith and Jones, 2020",
         ["ref-001", "ref-002", "ref-003"], True, "author_year")]
    m = ctx.doc.citations[0]
    assert m.source == "marker_match" and m.id == "cit-0001"
    # one cite annotation per member, each with its own target
    assert cite_anns(ctx) == [("Devlin et al., 2019", "ref-001"),
                              ("Peters et al., 2018", "ref-002"),
                              ("Smith and Jones, 2020", "ref-003")]
    check_spans(ctx)
    diags = verify(ctx.doc, ctx.atoms)
    assert not [d for d in diags if d.severity == "error"]
    assert any(d.code == "citation_groups" for d in ctx.doc.diagnostics)


def test_group_textual_author_year():
    ctx = text_doc(["As Devlin et al. (2019); Peters et al. (2018) showed."], AY_REFS,
                   **GROUP)
    cs.run(ctx)
    assert mentions(ctx) == [("Devlin et al. (2019); Peters et al. (2018)",
                              ["ref-001", "ref-002"], True, "author_year")]
    check_spans(ctx)


def test_group_numeric_links_each_its_own_link():
    bd, ks, raws = two_column_bib()
    bd.specs[ks[0]] = (0, "paragraph", ["Prior work [1, 2, 3] matters."], 60, 80)
    bd.link_to(ks[0], "1", 1, (55.0, 97.0))
    bd.link_to(ks[0], "2", 1, (55.0, 121.0))
    bd.link_to(ks[0], "3", 1, (55.0, 145.0))
    ctx = bd.build(**GROUP)
    add_refs(ctx, raws, labels=True)
    cs.run(ctx)
    assert [(m.text, m.ref_ids, m.source, m.resolved) for m in ctx.doc.citations] == [
        ("1, 2, 3", ["ref-001", "ref-002", "ref-003"], "pdf_link", True)]
    assert cite_anns(ctx) == [("1", "ref-001"), ("2", "ref-002"), ("3", "ref-003")]
    check_spans(ctx)
    diags = verify(ctx.doc, ctx.atoms)
    assert not [d for d in diags if d.code in ("dangling_id", "span_mismatch")]


def test_group_link_and_marker_members_mixed_source():
    bd, ks, raws = two_column_bib()
    bd.specs[ks[0]] = (0, "paragraph", ["Prior work [1], [2] matters."], 60, 80)
    bd.link_to(ks[0], "[1]", 1, (55.0, 97.0))  # [2] has no link: marker path
    ctx = bd.build(**GROUP)
    add_refs(ctx, raws, labels=True)
    cs.run(ctx)
    assert [(m.text, m.ref_ids, m.source) for m in ctx.doc.citations] == [
        ("[1], [2]", ["ref-001", "ref-002"], "marker_match")]


def test_citations_separated_by_words_stay_separate():
    ctx = text_doc(["Both (Devlin et al., 2019) and (Peters et al., 2018) apply; "
                    "Smith and Jones (2020) e.g. Devlin et al. (2019) too."], AY_REFS,
                   **GROUP)
    cs.run(ctx)
    assert [t for t, *_ in mentions(ctx)] == ["Devlin et al., 2019", "Peters et al., 2018",
                                              "Smith and Jones (2020)",
                                              "Devlin et al. (2019)"]
    assert [m.id for m in ctx.doc.citations] == [f"cit-{i:04d}" for i in range(1, 5)]


def test_group_with_unresolved_member():
    ctx = text_doc(["See (Wang et al., 2021; Smith and Jones, 2020) here."], WANG_REFS,
                   **GROUP)
    cs.run(ctx)
    assert mentions(ctx) == [("Wang et al., 2021; Smith and Jones, 2020", ["ref-003"],
                              False, "author_year")]
    assert cite_anns(ctx) == [("Wang et al., 2021", None),
                              ("Smith and Jones, 2020", "ref-003")]


def test_group_members_resolved_by_llm_one_by_one():
    fake = FakeLLM([{"links": [{"mention": "m1", "ref": "ref-002"}]}])
    ctx = text_doc(["See (Wang et al., 2021; Smith and Jones, 2020) here."], WANG_REFS,
                   llm=fake, **GROUP)
    cs.run(ctx)
    assert mentions(ctx) == [("Wang et al., 2021; Smith and Jones, 2020",
                              ["ref-002", "ref-003"], True, "author_year")]
    body = fake.calls[0]["messages"][1]["content"]
    assert 'm1 "Wang et al., 2021"' in body and "m2" not in body


def test_old_key_values_keep_items_separate():
    para = ["Prior work (Devlin et al., 2019; Peters et al., 2018) did it."]
    old = text_doc(para, AY_REFS, group_mentions=False, numeric_gate="document")
    cs.run(old)
    assert mentions(old) == [
        ("Devlin et al., 2019", ["ref-001"], True, "author_year"),
        ("Peters et al., 2018", ["ref-002"], True, "author_year")]
    assert [m.id for m in old.doc.citations] == ["cit-0001", "cit-0002"]
    assert not any(d.code == "citation_groups" for d in old.doc.diagnostics)
    # the per-item annotations are the same with and without grouping
    new = text_doc(para, AY_REFS, group_mentions=True)
    cs.run(new)
    assert old.doc.blocks[0].anns == new.doc.blocks[0].anns


# ---------------------------------------------------------------- PKG-44: numeric gate

REFS50 = [f"[{i}] A. Author{i}. Title number {i}. Venue, 2001." for i in range(1, 51)]


def test_stray_number_does_not_disable_numeric_markers():
    para = ["Shown in [3] and in [7, 11], with a stray [480] and [3, 480]."]
    ctx = text_doc(para, REFS50, labels=True, numeric_gate="marker")
    cs.run(ctx)
    assert mentions(ctx) == [("[3]", ["ref-003"], True, "numeric"),
                             ("[7, 11]", ["ref-007", "ref-011"], True, "numeric"),
                             ("[3, 480]", ["ref-003"], False, "numeric")]
    d = [x for x in ctx.doc.diagnostics if x.code == "numeric_markers_out_of_range"]
    assert len(d) == 1 and d[0].severity == "info"
    assert "2 of 4" in d[0].message and "1 kept unresolved, 1 not used" in d[0].message
    assert not any(x.code == "numeric_markers_skipped" for x in ctx.doc.diagnostics)
    # the old document-wide gate drops every numeric marker
    old = text_doc(para, REFS50, labels=True, numeric_gate="document")
    cs.run(old)
    assert old.doc.citations == []
    assert any(x.code == "numeric_markers_skipped" for x in old.doc.diagnostics)


def test_numeric_gate_marker_by_index_out_of_range():
    refs = [f"Author{i}. Title {i}. Venue, 20{10 + i}." for i in range(1, 4)]
    ctx = text_doc(["See [2] and [9] and [0]."], refs, numeric_gate="marker")
    cs.run(ctx)
    assert mentions(ctx) == [("[2]", ["ref-002"], True, "numeric")]


def test_numeric_gate_marker_keeps_in_range_output():
    ctx = text_doc(["Several works [3–5] and others [1, 2] exist."], NUM_REFS, labels=True,
                   numeric_gate="marker")
    cs.run(ctx)
    assert mentions(ctx) == [("[3–5]", ["ref-003", "ref-004", "ref-005"], True, "numeric"),
                             ("[1, 2]", ["ref-001", "ref-002"], True, "numeric")]
    assert not any(x.code == "numeric_markers_out_of_range" for x in ctx.doc.diagnostics)


def test_numeric_group_with_both_keys_new():
    ctx = text_doc(["Shown in [3], [7] and [480]."], REFS50, labels=True,
                   group_mentions=True, numeric_gate="marker")
    cs.run(ctx)
    assert mentions(ctx) == [("[3], [7]", ["ref-003", "ref-007"], True, "numeric")]


# ---------------------------------------------------------------- PKG-82 numeric ranges / pinpoints

RANGES = {"numeric_ranges": True}  # the default since PKG-82 R was accepted
OFF = {"numeric_ranges": False}
LOCATOR = {"numeric_locator": True}  # the default since PKG-82 L was accepted
LOC_OFF = {"numeric_locator": False}


def linked_doc(para: str, links: list[tuple[str, int, int]], labels: list[int] | None = None,
               **cfg) -> ParseContext:
    """One paragraph on page 0 and a one-column bibliography on page 1 (entry k at
    y = 100 + 24 k, printed label `labels[k]`, default k + 1). `links`: (needle,
    occurrence, entry index) — an internal link over that needle to that entry."""
    labels = labels or [1, 2, 3, 4, 5, 6]
    bd = Builder(n_pages=2)
    k0 = bd.block("paragraph", para, page=0, x=60, y=80)
    raws = []
    for i, n in enumerate(labels):
        raw = f"[{n}] Name{n}. Title {n}. Venue."
        raws.append(raw)
        bd.block("reference_entry", raw, page=1, x=60, y=100 + 24 * i)
    for needle, occ, entry in links:
        bd.links.append(LinkAtom(page=0, bbox=bd.char_rect(k0, needle, occ), kind="named",
                                 dest_page=1, dest_point=(55.0, 97.0 + 24 * entry),
                                 dest_name="d"))
    ctx = bd.build(**cfg)
    add_refs(ctx, raws, labels=True)
    return ctx


def cites(ctx: ParseContext) -> list[tuple[str, list[str], str, bool]]:
    return [(m.text, m.ref_ids, m.source, m.resolved) for m in ctx.doc.citations]


def range_diag(ctx: ParseContext) -> str | None:
    ds = [d.message for d in ctx.doc.diagnostics if d.code == "numeric_ranges"]
    assert len(ds) <= 1
    return ds[0] if ds else None


def test_range_endpoints_linked_inner_number_added_by_label():
    links = [("2", 0, 1), ("4", 0, 3)]
    off = linked_doc("Known [2–4] results.", links, **OFF)
    cs.run(off)
    assert cites(off) == [("2", ["ref-002"], "pdf_link", True),
                          ("4", ["ref-004"], "pdf_link", True)]
    assert range_diag(off) is None
    ctx = linked_doc("Known [2–4] results.", links, **RANGES)
    cs.run(ctx)
    assert cites(ctx) == [("[2–4]", ["ref-002", "ref-003", "ref-004"], "marker_match", True)]
    assert ctx.doc.citations[0].style == "numeric"
    assert range_diag(ctx).startswith("1 range brackets expanded, 1 numbers added, 0 left "
                                      "unchanged (number without labelled reference), 0 ")
    check_spans(ctx)
    assert not [d for d in verify(ctx.doc, ctx.atoms) if d.severity == "error"]


def test_range_all_numbers_linked_is_one_pdf_link_mention():
    ctx = linked_doc("Known [2–3] results.", [("2", 0, 1), ("3", 0, 2)], **RANGES)
    cs.run(ctx)
    assert cites(ctx) == [("[2–3]", ["ref-002", "ref-003"], "pdf_link", True)]
    assert "0 numbers added" in range_diag(ctx)


def test_range_with_list_part_links_on_every_printed_number():
    links = [("1", 0, 0), ("3", 0, 2), ("5", 0, 4)]
    off = linked_doc("Known [1, 3–5] results.", links, **OFF)
    cs.run(off)
    assert cites(off) == [("1, 3", ["ref-001", "ref-003"], "pdf_link", True),
                          ("5", ["ref-005"], "pdf_link", True)]
    ctx = linked_doc("Known [1, 3–5] results.", links, **RANGES)
    cs.run(ctx)
    assert cites(ctx) == [("[1, 3–5]", ["ref-001", "ref-003", "ref-004", "ref-005"],
                           "marker_match", True)]
    check_spans(ctx)


def test_range_unchanged_when_an_inner_label_is_missing():
    links = [("2", 0, 1), ("4", 0, 2)]
    kw = {"labels": [1, 2, 4, 5, 6]}
    off = linked_doc("Known [2–4] results.", links, **kw, **OFF)
    cs.run(off)
    ctx = linked_doc("Known [2–4] results.", links, **kw, **RANGES)
    cs.run(ctx)
    assert cites(ctx) == cites(off) == [("2", ["ref-002"], "pdf_link", True),
                                        ("4", ["ref-003"], "pdf_link", True)]
    assert "1 left unchanged (number without" in range_diag(ctx)


def test_range_unchanged_when_a_link_points_outside_the_numbers():
    links = [("2", 0, 1), ("4", 0, 4)]  # the link on 4 lands on the entry labelled 5
    off = linked_doc("Known [2–4] results.", links, **OFF)
    cs.run(off)
    ctx = linked_doc("Known [2–4] results.", links, **RANGES)
    cs.run(ctx)
    assert cites(ctx) == cites(off) == [("2", ["ref-002"], "pdf_link", True),
                                        ("4", ["ref-005"], "pdf_link", True)]
    assert "1 left unchanged (link outside" in range_diag(ctx)


def test_range_maps_by_label_not_by_reference_position():
    # entries stored in the order 3, 1, 2, 4, 5, 6 (labels differ from positions)
    ctx = linked_doc("Known [1–3] results.", [("1", 0, 1), ("3", 0, 0)],
                     labels=[3, 1, 2, 4, 5, 6], **RANGES)
    cs.run(ctx)
    assert cites(ctx) == [("[1–3]", ["ref-002", "ref-003", "ref-001"], "marker_match", True)]


def test_range_across_brackets_without_links():
    off = text_doc(["Known [2]–[4] results."], NUM_REFS, labels=True, **OFF)
    cs.run(off)
    assert mentions(off) == [("[2]", ["ref-002"], True, "numeric"),
                             ("[4]", ["ref-004"], True, "numeric")]
    ctx = text_doc(["Known [2]–[4] results."], NUM_REFS, labels=True, **RANGES)
    cs.run(ctx)
    assert cites(ctx) == [("[2]–[4]", ["ref-002", "ref-003", "ref-004"], "marker_match", True)]
    assert "1 cross-bracket ranges joined" in range_diag(ctx)
    assert "1 numbers added" in range_diag(ctx)
    check_spans(ctx)


def test_range_across_brackets_with_links_and_a_following_group_member():
    ctx = linked_doc("Known [2] - [4], [6] results.",
                     [("[2]", 0, 1), ("[4]", 0, 3), ("[6]", 0, 5)], **RANGES)
    cs.run(ctx)
    assert cites(ctx) == [("[2] - [4], [6]", ["ref-002", "ref-003", "ref-004", "ref-006"],
                           "marker_match", True)]
    ctx = linked_doc("Known [2]–[3] results.", [("[2]", 0, 1), ("[3]", 0, 2)], **RANGES)
    cs.run(ctx)
    assert cites(ctx) == [("[2]–[3]", ["ref-002", "ref-003"], "pdf_link", True)]


@pytest.mark.parametrize("para", ["Known [4]–[2] results.", "Known [2] – see also [4] here."])
def test_range_across_brackets_unchanged(para):
    off = text_doc([para], NUM_REFS, labels=True, **OFF)
    cs.run(off)
    ctx = text_doc([para], NUM_REFS, labels=True, **RANGES)
    cs.run(ctx)
    assert cites(ctx) == cites(off) and len(cites(ctx)) == 2
    assert range_diag(ctx) is None


def test_range_no_effect_with_author_year_bibliography():
    bd = Builder(n_pages=2)
    k0 = bd.block("paragraph", "Known [1–3] and (Devlin et al., 2019)–(Peters et al., "
                  "2018) results.", page=0, x=60, y=80)
    for i, r in enumerate(AY_REFS):
        bd.block("reference_entry", r, page=1, x=60, y=100 + 24 * i)
    for needle, entry in (("1", 0), ("3", 2)):
        bd.links.append(LinkAtom(page=0, bbox=bd.char_rect(k0, needle), kind="named",
                                 dest_page=1, dest_point=(55.0, 97.0 + 24 * entry),
                                 dest_name="d"))
    out = []
    for cfg in (OFF, RANGES):
        ctx = bd.build(**cfg)
        add_refs(ctx, AY_REFS)
        cs.run(ctx)
        out.append(cites(ctx))
        assert range_diag(ctx) is None
    assert out[0] == out[1] and len(out[0]) == 4


def test_range_key_off_is_pre_pkg82_behaviour():
    para = "A [2–4] b [2]–[4] c [1, 3–5] d."
    links = [("2", 0, 1), ("4", 0, 3)]
    ctx = linked_doc(para, links, **OFF)
    cs.run(ctx)
    assert cites(ctx) == [("2", ["ref-002"], "pdf_link", True),
                          ("4", ["ref-004"], "pdf_link", True),
                          ("[2]", ["ref-002"], "marker_match", True),
                          ("[4]", ["ref-004"], "marker_match", True),
                          ("[1, 3–5]", ["ref-001", "ref-003", "ref-004", "ref-005"],
                           "marker_match", True)]
    assert not any(d.code == "numeric_ranges" for d in ctx.doc.diagnostics)


REFS50 = [f"[{i}] A. Author{i}. Title number {i}. Venue, 2010." for i in range(1, 51)]


@pytest.mark.parametrize("bracket,ids", [
    ("[7, Theorem 5]", ["ref-007"]),
    ("[12, Section 3.2]", ["ref-012"]),
    ("[3, p. 14]", ["ref-003"]),
    ("[3, pp. 14–18]", ["ref-003"]),
    ("[4, §2]", ["ref-004"]),
    ("[2, 5; Chapter 3]", ["ref-002", "ref-005"]),
    ("[19, §15, Theorem 1]", ["ref-019"]),
    ("[6, Part IV]", ["ref-006"]),
    ("[3–5, Lemma 2]", ["ref-003", "ref-004", "ref-005"]),
])
def test_locator_bracket_is_a_numeric_mention(bracket, ids):
    para = f"As shown in {bracket}, it holds."
    off = text_doc([para], REFS50, labels=True, **LOC_OFF)
    cs.run(off)
    assert cites(off) == []
    ctx = text_doc([para], REFS50, labels=True, **LOCATOR)
    cs.run(ctx)
    assert mentions(ctx) == [(bracket, ids, True, "numeric")]
    assert ctx.doc.citations[0].source == "marker_match"
    check_spans(ctx)


@pytest.mark.parametrize("bracket", [
    "[0, T]", "[1, n]", "[1, x2]", "[a, Theorem 2]", "[3, see the proof]",
    "[3, Theorem 5 of the long and winding companion paper]",  # pinpoint > 40 characters
    "[3, In]", "[3, Theorem]",
])
def test_locator_non_matches(bracket):
    para = f"Take {bracket} here."
    for cfg in (LOC_OFF, LOCATOR):
        ctx = text_doc([para], REFS50, labels=True, **cfg)
        cs.run(ctx)
        assert cites(ctx) == []


def test_locator_interval_keeps_numeric_behaviour():
    para = "On [0, 1] and [1, 2], see [3, p. 4]."
    off = text_doc([para], REFS50, labels=True, **LOC_OFF)
    cs.run(off)
    ctx = text_doc([para], REFS50, labels=True, **LOCATOR)
    cs.run(ctx)
    assert cites(ctx) == [*cites(off), ("[3, p. 4]", ["ref-003"], "marker_match", True)]
    assert cites(off) == [("[0, 1]", ["ref-001"], "marker_match", False),  # as before
                          ("[1, 2]", ["ref-001", "ref-002"], "marker_match", True)]


def test_locator_number_above_reference_count_is_not_a_mention():
    ctx = text_doc(["See [80, Theorem 2] and [9, Lemma 1]."], REFS50, labels=True,
                   numeric_gate="marker", **LOCATOR)
    cs.run(ctx)
    assert mentions(ctx) == [("[9, Lemma 1]", ["ref-009"], True, "numeric")]


def test_locator_inside_links_is_skipped_like_any_marker():
    ctx = linked_doc("See [2, Theorem 5] here.", [("2", 0, 1)], **LOCATOR)
    cs.run(ctx)
    assert cites(ctx) == [("2", ["ref-002"], "pdf_link", True)]


# ---------------------------------------------------------------- PKG-137 G: link bracket span

BR = {"link_bracket_span": True}  # the default since PKG-137 G phase A
BR_OFF = {"link_bracket_span": False}


def test_bracket_span_two_bracket_pairs_form_one_group():
    links = [("2", 0, 1), ("3", 0, 2)]
    off = linked_doc("Known [2], [3] results.", links, **BR_OFF)
    cs.run(off)
    assert cites(off) == [("2", ["ref-002"], "pdf_link", True),
                          ("3", ["ref-003"], "pdf_link", True)]
    ctx = linked_doc("Known [2], [3] results.", links, **BR)
    cs.run(ctx)
    assert cites(ctx) == [("[2], [3]", ["ref-002", "ref-003"], "pdf_link", True)]
    check_spans(ctx)
    assert not [d for d in verify(ctx.doc, ctx.atoms) if d.severity == "error"]


@pytest.mark.parametrize("para", ["Known [1]–[3] results.", "Known [1]– [3] results."])
def test_bracket_span_range_across_brackets_joins(para):
    links = [("1", 0, 0), ("3", 0, 2)]
    off = linked_doc(para, links, **BR_OFF)
    cs.run(off)
    assert [m.ref_ids for m in off.doc.citations] == [["ref-001"], ["ref-003"]]
    ctx = linked_doc(para, links, **BR)
    cs.run(ctx)
    assert cites(ctx) == [(para[6:-9], ["ref-001", "ref-002", "ref-003"], "marker_match",
                           True)]
    assert "1 cross-bracket ranges joined" in range_diag(ctx)
    check_spans(ctx)


def test_bracket_span_link_over_the_brackets_is_unchanged():
    links = [("[2]", 0, 1), ("[4]", 0, 3)]
    off = linked_doc("Known [2] and [4] results.", links, **BR_OFF)
    cs.run(off)
    ctx = linked_doc("Known [2] and [4] results.", links, **BR)
    cs.run(ctx)
    assert cites(ctx) == cites(off) == [("[2]", ["ref-002"], "pdf_link", True),
                                        ("[4]", ["ref-004"], "pdf_link", True)]


@pytest.mark.parametrize("para,links", [
    ("Known [2, 3] results.", [("2", 0, 1), ("3", 0, 2)]),
    ("Known 2 and 3 results.", [("2", 0, 1), ("3", 0, 2)]),
    ("Known [2a] and (3) results.", [("2", 0, 1), ("3", 0, 2)]),
])
def test_bracket_span_digits_not_enclosed_are_unchanged(para, links):
    off = linked_doc(para, links, **BR_OFF)
    cs.run(off)
    ctx = linked_doc(para, links, **BR)
    cs.run(ctx)
    assert cites(ctx) == cites(off)


def test_bracket_span_without_range_join():
    ctx = linked_doc("Known [1]–[3] results.", [("1", 0, 0), ("3", 0, 2)], **BR, **OFF)
    cs.run(ctx)
    assert cites(ctx) == [("[1]", ["ref-001"], "pdf_link", True),
                          ("[3]", ["ref-003"], "pdf_link", True)]


def test_bracket_span_without_groups():
    ctx = linked_doc("Known [2], [3] results.", [("2", 0, 1), ("3", 0, 2)],
                     group_mentions=False, **BR)
    cs.run(ctx)
    assert cites(ctx) == [("[2]", ["ref-002"], "pdf_link", True),
                          ("[3]", ["ref-003"], "pdf_link", True)]


def test_link_bracket_span_on_by_default():
    assert Config().citations.link_bracket_span is True  # since PKG-137 G phase A
