"""Tests for stage `references` (PKG-24, DESIGN §10.1 / §24) — FakeLLM only, no server."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from paperparse import pipeline, textnorm
from paperparse.config import Config
from paperparse.context import ParseContext, make_block
from paperparse.llm import FakeLLM, LLMBadOutput, LLMUnavailable
from paperparse.llm.prompts import references as prompt
from paperparse.llm.schema_check import validate
from paperparse.model import Block, Reference, Section
from paperparse.pdf.atoms import Char, DocAtoms, Line, LinkAtom, PageAtoms, Span
from paperparse.pipeline import STAGES, _new_document
from paperparse.stages import references as rs
from paperparse.verify import verify

REPO = Path(__file__).resolve().parents[1]
ATTENTION = REPO / "papers" / "attention.pdf"
CHAR_W = 5.0
LEAD = 12.0


# ---------------------------------------------------------------- helpers

def check_spans(refs: list[Reference]) -> None:
    """Every stored field value equals raw[s:e] of its span(s)."""
    for r in refs:
        f = r.fields
        assert len(r.field_spans.get("authors", [])) == len(f.authors)
        for (s, e), a in zip(r.field_spans.get("authors", []), f.authors):
            assert r.raw[s:e] == a
        for fld in ("title", "venue", "year", "volume", "pages", "doi", "arxiv_id", "url"):
            v = getattr(f, fld)
            sp = r.field_spans.get(fld)
            if v is None:
                assert not sp, (r.id, fld)
                continue
            if fld == "url" and not sp:
                continue  # link-annotation URI
            assert sp and len(sp) == 1
            assert r.raw[sp[0][0]:sp[0][1]] == v, (r.id, fld, v)


def codes(ctx: ParseContext, code: str) -> list:
    return [d for d in ctx.doc.diagnostics if d.code == code]


def router(split=None, fields=None, other=None):
    """FakeLLM responder dispatching on the stage name."""
    def respond(messages, **kw):
        stage = kw["stage"]
        if stage == "references_split":
            r = split(messages, **kw) if callable(split) else split
        elif stage == "references":
            r = fields(messages, **kw) if callable(fields) else fields
        else:
            r = other(messages, **kw) if callable(other) else LLMUnavailable("not routed")
        if r is None:
            raise AssertionError(f"unexpected call for stage {stage}")
        return json.dumps(r) if isinstance(r, list) else r  # FakeLLM takes lists as queues
    return respond


def split_lines_of(messages) -> list[str]:
    return messages[1]["content"].split("\n")[1:]


def entries_of(messages) -> list[tuple[str, str]]:
    out = []
    for row in messages[1]["content"].split("\n")[1:]:
        m = re.match(r"\[(r\d+)\] (.*)$", row)
        assert m, row
        out.append((m.group(1), m.group(2)))
    return out


def null_entry(rid: str) -> dict:
    return {"id": rid, "authors": [], "title": None, "venue": None, "year": None,
            "volume": None, "pages": None}


def null_fields(messages, **kw):
    return [null_entry(i) for i, _ in entries_of(messages)]


# ---------------------------------------------------------------- hand-built bibliographies

class Bib:
    """Hand-built single-page bibliography: blocks of one-line-per-row lines."""

    def __init__(self) -> None:
        self.blocks: list[list[str]] = []
        self.links: list[LinkAtom] = []
        self.cont: set[int] = set()

    def block(self, *lines: str, cont: bool = False) -> Bib:
        if cont:
            self.cont.add(len(self.blocks))
        self.blocks.append(list(lines))
        return self

    def build(self, llm=None, **ref_cfg) -> tuple[ParseContext, list[Line]]:
        page = PageAtoms(index=0, width=612.0, height=792.0, rotation=0, text_layer="native")
        y = 60.0
        groups: list[list[Line]] = []
        k = 0
        for rows in self.blocks:
            g = []
            for text in rows:
                chars = [Char(c=c, bbox=(60.0 + i * CHAR_W, y, 60.0 + (i + 1) * CHAR_W, y + 10))
                         for i, c in enumerate(text)]
                bb = (60.0, y, 60.0 + max(1, len(text)) * CHAR_W, y + 10.0)
                sp = Span(text=text, bbox=bb, font="Times-Roman", size=10.0, flags=0, color=0,
                          origin=(60.0, y + 10), chars=chars)
                ln = Line(id=f"p000-l{k:04d}", page=0, bbox=bb, spans=[sp], text=text,
                          dir=(1.0, 0.0), baseline_y=y + 10, src_block=len(groups))
                page.lines.append(ln)
                g.append(ln)
                k += 1
                y += LEAD
            groups.append(g)
            y += 4.0
        page.links = list(self.links)
        atoms = DocAtoms(path="bib.pdf", sha256="0" * 64, pages=[page])
        # the text view (default before PKG-86) unless the test says otherwise
        cfg = Config(use_llm=llm is not None, references={"split_view": "text", **ref_cfg})
        ctx = ParseContext(pdf_path=Path("bib.pdf"), config=cfg, llm=llm, atoms=atoms)
        ctx.lexicon = textnorm.build_lexicon(ln.text for ln in page.lines)
        ctx.doc = _new_document(ctx)
        blocks: list[Block] = []
        for i, g in enumerate(groups):
            b = make_block(ctx, 0, i, g)
            b.role = "reference_entry"
            b.column = 0
            blocks.append(b)
        ctx.doc.blocks = blocks
        ctx.rule_order[0] = [b.id for b in blocks]
        ctx.page_order[0] = [b.id for b in blocks]
        for i in self.cont:
            ctx.cont[blocks[i].id] = True
        return ctx, page.lines


AUTHOR_YEAR = [
    "Doe, J. and Roe, K. (2001). A study of examples in",
    "practice. Journal of Examples, 7:1-9.",
    "Moe, L. (2003). Further examples. In Proceedings",
    "of the Workshop on Things, pages 10-20.",
    "Poe, M., Zoe, N., and Loe, O. (2005). Examples",
    "revisited at scale. Example Press.",
]


# ---------------------------------------------------------------- prompt module

def test_prompt_version_and_budgets():
    assert prompt.VERSION == "references/v2"
    assert prompt.split_max_tokens(100) == 800
    assert prompt.fields_max_tokens(10, 2000) == 200 + 1200 + 1000
    assert prompt.fields_max_tokens(10, 100000) == 6000


def test_split_line_format_and_truncation():
    long = "x" * 200
    msgs = prompt.build_split_messages([("L000", "[1] A. Author.", True), ("L001", long, False)])
    rows = split_lines_of(msgs)
    assert rows[0] == "L000* [1] A. Author."
    assert rows[1] == "L001 " + "x" * 90
    assert msgs[0]["content"] == prompt.SPLIT_SYSTEM and "Do not return any text" in \
        prompt.SPLIT_SYSTEM


def test_schemas_validate():
    s = prompt.split_schema(["L000", "L001"])
    assert validate({"starts": ["L001"]}, s) == []
    assert validate({"starts": ["L009"]}, s) != []
    f = prompt.fields_schema(["r1", "r2"])
    assert validate([null_entry("r1"), {**null_entry("r2"), "authors": ["A"],
                                        "title": "T"}], f) == []
    assert validate([{**null_entry("r3")}], f) != []
    assert validate([{**null_entry("r1"), "extra": 1}], f) != []


# ---------------------------------------------------------------- synth_two_col

def prepare_synth(pdf: Path, spec) -> ParseContext:
    """No-LLM stages up to `flow`; table cells set to table_body as a stand-in for the VLM."""
    ctx = ParseContext(pdf_path=Path(pdf), config=Config(use_llm=False), llm=None)
    for name, mod in STAGES:
        if name == "references":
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


@pytest.fixture
def synth(synth_two_col):
    pdf, spec = synth_two_col
    return prepare_synth(pdf, spec), spec


TRUE_STARTS = {"starts": ["L000", "L002", "L004"]}


def run_with(ctx: ParseContext, llm) -> ParseContext:
    ctx.llm = llm
    ctx.config = Config(references={"split_view": "text"})  # the text view (pre-PKG-86 default)
    rs.run(ctx)
    return ctx


def test_synth_reference_lines(synth):
    ctx, spec = synth
    lines = rs.reference_lines(ctx)
    assert len(lines) == 6
    assert sorted(rs.rule_starts(ctx, lines)) == [0, 2, 4]


def test_synth_llm_split(synth):
    ctx, spec = synth
    fake = FakeLLM(router(split=TRUE_STARTS, fields=null_fields))
    run_with(ctx, fake)
    refs = ctx.doc.references
    assert len(refs) == 3
    for r, want in zip(refs, spec.references):
        assert textnorm.norm_match(r.raw, "lenient") == textnorm.norm_match(want, "lenient")
    assert [r.label for r in refs] == ["[1]", "[2]", "[3]"]
    assert [r.fields.year for r in refs] == ["2019", "2021", "2020"]
    assert refs[2].fields.arxiv_id == "2001.01234"
    assert "github.com/example/tools" in refs[2].fields.url
    assert [r.id for r in refs] == ["ref-001", "ref-002", "ref-003"]
    assert [r.index for r in refs] == [0, 1, 2]
    assert all(len(r.block_ids) == 1 for r in refs)
    assert "strategy llm, 3 entries" in codes(ctx, "reference_split_strategy")[0].message
    assert ctx.stage_methods["references"] == "llm"
    assert ctx.prompt_versions["references"] == ctx.prompt_versions["references_split"] \
        == "references/v2"
    assert not codes(ctx, "reference_split_disagreement")
    check_spans(refs)
    split_call = next(c for c in fake.calls if c["stage"] == "references_split")
    assert split_call["think"] is False and split_call["temperature"] == 0.0
    errs = [d for d in verify(ctx.doc, ctx.atoms, ctx.lexicon)
            if d.code in ("span_mismatch", "derived_text_mismatch", "dangling_id")]
    assert errs == []


def test_synth_hint_stars_on_rule_starts(synth):
    ctx, _ = synth
    fake = FakeLLM(router(split=TRUE_STARTS, fields=null_fields))
    run_with(ctx, fake)
    call = next(c for c in fake.calls if c["stage"] == "references_split")
    rows = split_lines_of(call["messages"])
    lines = rs.reference_lines(ctx)
    hints = rs.rule_starts(ctx, lines)
    assert len(rows) == len(lines)
    for i, row in enumerate(rows):
        lid, _, text = row.partition(" ")
        assert lid.rstrip("*") == f"L{i:03d}"
        assert lid.endswith("*") == (i in hints)
        assert len(text) <= 90
        assert len(row) <= len(lid) + 1 + 90


def test_synth_llm_missing_start_gives_fewer_entries(synth):
    ctx, spec = synth
    run_with(ctx, FakeLLM(router(split={"starts": ["L000", "L004"]}, fields=null_fields)))
    refs = ctx.doc.references
    assert len(refs) == 2
    assert refs[0].raw.startswith("[1]") and "[2] C. Coder" in refs[0].raw
    assert refs[0].block_ids == [refs[0].block_ids[0], refs[0].block_ids[1]]
    d = codes(ctx, "reference_split_disagreement")
    assert len(d) == 1 and d[0].severity == "info"
    check_spans(refs)


def test_synth_split_error_falls_back_to_rules(synth):
    ctx, spec = synth
    run_with(ctx, FakeLLM(router(split=LLMBadOutput("bad"), fields=null_fields)))
    refs = ctx.doc.references
    assert [r.label for r in refs] == ["[1]", "[2]", "[3]"]
    assert "strategy rules" in codes(ctx, "reference_split_strategy")[0].message
    assert ctx.stage_methods["references"] == "fallback"


def test_synth_no_llm(synth):
    ctx, spec = synth
    ctx.config = Config(use_llm=False)
    rs.run(ctx)
    refs = ctx.doc.references
    assert len(refs) == 3
    assert all(r.parse_source == "regex" for r in refs)
    assert ctx.stage_methods["references"] == "rules"
    assert "references" not in ctx.prompt_versions
    stage_diags = [d for d in ctx.doc.diagnostics if d.stage == "references"]
    assert all(d.severity == "info" for d in stage_diags)
    check_spans(refs)


def test_synth_url_from_link_annotation_when_text_has_none(synth):
    ctx, spec = synth
    lines = rs.reference_lines(ctx)
    refs = rs.build_references(ctx, lines, [0, 2, 4])
    assert refs[2].field_spans["url"]  # text URL wins, with a span
    # drop the text URL from the third entry's lines: the annotation URI is used, no span
    for ln in lines[4:]:
        ln_text = ln.text
        if "https://" in ln_text:
            ln.text = ln_text.split("https://")[0]
            try:
                r = rs.build_references(ctx, lines, [0, 2, 4])[2]
            finally:
                ln.text = ln_text
            assert r.fields.url == spec.uri_links[0]
            assert "url" not in r.field_spans
            break
    else:
        pytest.fail("URL line not found")


# ---------------------------------------------------------------- unlabelled author-year

def test_author_year_only_llm_can_split():
    bib = Bib().block(*AUTHOR_YEAR)
    ctx, lines = bib.build()
    assert rs.rule_starts(ctx, lines) == {0}
    rs.run(ctx)
    assert len(ctx.doc.references) == 1

    fake = FakeLLM(router(split={"starts": ["L000", "L002", "L004"]}, fields=null_fields))
    ctx, lines = Bib().block(*AUTHOR_YEAR).build(llm=fake)
    rs.run(ctx)
    refs = ctx.doc.references
    assert len(refs) == 3
    assert [r.label for r in refs] == [None, None, None]
    assert [r.fields.year for r in refs] == ["2001", "2003", "2005"]
    assert refs[1].raw == ("Moe, L. (2003). Further examples. In Proceedings of the "
                           "Workshop on Things, pages 10-20.")
    check_spans(refs)


def test_llm_first_line_always_start():
    fake = FakeLLM(router(split={"starts": ["L002"]}, fields=null_fields))
    ctx, lines = Bib().block(*AUTHOR_YEAR).build(llm=fake)
    assert rs.llm_starts(ctx, lines, {0}) == [0, 2]


def test_llm_empty_answer_is_none():
    fake = FakeLLM(router(split={"starts": []}))
    ctx, lines = Bib().block(*AUTHOR_YEAR).build(llm=fake)
    assert rs.llm_starts(ctx, lines, {0}) is None
    starts, strategy = rs.entry_starts(ctx, lines)
    assert (starts, strategy) == ([0], "rules")


def test_split_windows_overlap_and_union():
    rows = [f"Name{i}, A. ({2000 + i}). Title {i}." for i in range(12)]
    seen: list[list[str]] = []

    def split(messages, **kw):
        ids = [r.split(" ")[0].rstrip("*") for r in split_lines_of(messages)]
        seen.append(ids)
        return {"starts": ids[::2]}

    fake = FakeLLM(router(split=split))
    ctx, lines = Bib().block(*rows).build(llm=fake, split_lines_per_call=8)
    got = rs.llm_starts(ctx, lines, {0})
    assert [len(w) for w in seen] == [8, 8, 6]
    assert seen[0][-5:] == seen[1][:5] and seen[1][-5:] == seen[2][:5]
    assert all(c["max_tokens"] == prompt.split_max_tokens(len(w))
               for c, w in zip(fake.calls, seen))
    assert got == sorted({0, 2, 4, 6, 3, 5, 7, 9, 8, 10})


def test_split_window_error_returns_none():
    answers = iter([{"starts": ["L000"]}, LLMUnavailable("down")])
    fake = FakeLLM(router(split=lambda m, **kw: next(answers)))
    rows = [f"Row {i} text." for i in range(12)]
    ctx, lines = Bib().block(*rows).build(llm=fake, split_lines_per_call=8)
    assert rs.llm_starts(ctx, lines, {0}) is None


# ---------------------------------------------------------------- rule starts

def test_rule_label_patterns():
    ctx, lines = Bib().block(
        "[12] A. Author. Title.", "continues here.",
        "3. B. Writer. Another.", "[Vas17] C. Coder.", "[ABC+20a] D. Dev.",
        "Fig. 2 not a label", "plain line").build()
    assert rs.rule_starts(ctx, lines) == {0, 2, 3, 4}
    refs = rs.build_references(ctx, lines, [0, 2, 3, 4])
    assert [r.label for r in refs] == ["[12]", "3.", "[Vas17]", "[ABC+20a]"]


def test_rule_block_start_respects_cont():
    bib = Bib().block("Doe, J. A first title", "in two lines.") \
        .block("Still the first entry, 2001.", cont=True) \
        .block("Roe, K. Second entry, 2002.")
    ctx, lines = bib.build()
    assert rs.rule_starts(ctx, lines) == {0, 3}
    rs.run(ctx)
    refs = ctx.doc.references
    assert len(refs) == 2 and len(refs[0].block_ids) == 2


def test_rule_link_destination_marks_nearest_line():
    bib = Bib().block(*AUTHOR_YEAR)
    # destination slightly above line 2's top edge: marks line 2 only (not line 1)
    top2 = 60.0 + 2 * LEAD
    bib.links = [LinkAtom(page=0, bbox=(0, 0, 1, 1), kind="goto", dest_page=0,
                          dest_point=(60.0, top2 - 3.0)),
                 # far away from any line: ignored
                 LinkAtom(page=0, bbox=(0, 0, 1, 1), kind="goto", dest_page=0,
                          dest_point=(60.0, 700.0)),
                 # outside the column horizontally: ignored
                 LinkAtom(page=0, bbox=(0, 0, 1, 1), kind="goto", dest_page=0,
                          dest_point=(500.0, 60.0 + 4 * LEAD))]
    ctx, lines = bib.build()
    assert rs.rule_starts(ctx, lines) == {0, 2}


# ---------------------------------------------------------------- regex fields

@pytest.mark.parametrize("raw,want", [
    ("A. B. Title. arXiv:1905.01969, 2019.", {"year": "2019", "arxiv_id": "1905.01969"}),
    ("A. B. Title. arXiv preprint arXiv:1905.01969.", {"arxiv_id": "1905.01969"}),
    ("A. B. Title. https://arxiv.org/abs/2003.12345.",
     {"arxiv_id": "2003.12345", "url": "https://arxiv.org/abs/2003.12345"}),
    ("A. B. Title. J. X, 2008. doi:10.1145/2019.20201.",
     {"year": "2008", "doi": "10.1145/2019.20201"}),
    ("A. B. (1999a). Title, 2003b; pages 1999-2001.", {"year": "2001"}),
    ("A. B. Title. 120171 items and 2017.5 units.", {}),
    ("C. D. Tool (https://example.org/tool), 2020.",
     {"year": "2020", "url": "https://example.org/tool"}),
])
def test_regex_fields(raw, want):
    values, spans = rs.regex_fields(raw)
    assert values == want
    for k, v in values.items():
        (s, e), = spans[k]
        assert raw[s:e] == v


# ---------------------------------------------------------------- field parsing

RAW_A = "[1] A. Author and B. Writer. A first cited paper title. In Proceedings of " \
        "Something, 2019."


def field_ctx(raws: list[str], fields, **cfg) -> ParseContext:
    """Hand-built context where each raw string is its own one-line block."""
    fake = FakeLLM(router(split=lambda m, **kw: {"starts": [
        r.split(" ")[0].rstrip("*") for r in split_lines_of(m)]}, fields=fields))
    bib = Bib()
    for r in raws:
        bib.block(r)
    ctx, _ = bib.build(llm=fake, **cfg)
    rs.run(ctx)
    return ctx


def test_fields_verbatim():
    ans = [{"id": "r1", "authors": ["A. Author", "B. Writer"],
            "title": "A first cited paper title", "venue": "Proceedings of Something",
            "year": "2019", "volume": None, "pages": None}]
    ctx = field_ctx([RAW_A], ans)
    r = ctx.doc.references[0]
    assert r.fields.authors == ["A. Author", "B. Writer"]
    assert r.fields.title == "A first cited paper title"
    assert r.fields.venue == "Proceedings of Something"
    assert r.fields.year == "2019"
    assert r.parse_source == "llm" and r.flags == []
    check_spans([r])
    fcall = next(c for c in ctx.llm.calls if c["stage"] == "references")
    assert fcall["think"] is False and fcall["temperature"] == 0.0 and fcall["attempt"] == 0
    assert entries_of(fcall["messages"]) == [("r1", RAW_A)]


def test_fields_hallucinated_author_and_wrong_title_word():
    ans = [{"id": "r1", "authors": ["A. Author", "Q. Phantom", "B. Writer"],
            "title": "A first quoted paper heading", "venue": "Proceedings of Something",
            "year": None, "volume": None, "pages": None}]
    ctx = field_ctx([RAW_A], ans, retry_ungrounded_frac=0.9)
    r = ctx.doc.references[0]
    assert r.fields.authors == ["A. Author", "B. Writer"]
    assert r.fields.title is None
    assert r.fields.venue == "Proceedings of Something"
    assert r.flags == ["ungrounded:authors", "ungrounded:title"]
    assert r.parse_source == "llm"
    check_spans([r])


def test_fields_year_regex_wins_and_llm_year_must_ground():
    ans = [{"id": "r1", "authors": [], "title": None, "venue": None, "year": "2018",
            "volume": None, "pages": None},
           {"id": "r2", "authors": [], "title": None, "venue": None, "year": "1998",
            "volume": None, "pages": None},
           {"id": "r3", "authors": [], "title": None, "venue": None, "year": "in press",
            "volume": None, "pages": None}]
    ctx = field_ctx([RAW_A, "[2] C. Coder. Undated note.",
                     "[3] D. Dev. Forthcoming work, in press."], ans,
                    retry_ungrounded_frac=0.9)
    r1, r2, r3 = ctx.doc.references
    assert r1.fields.year == "2019" and r1.flags == []
    assert r2.fields.year is None and r2.flags == ["ungrounded:year"]
    assert r3.fields.year == "in press" and r3.flags == []
    check_spans([r1, r2, r3])


def test_fields_retry_above_fraction_keeps_better():
    bad = [{"id": "r1", "authors": ["Z. Nobody"], "title": "Unrelated words entirely",
            "venue": "Journal of Nothing", "year": None, "volume": None, "pages": None}]
    good = [{"id": "r1", "authors": ["A. Author", "B. Writer"],
             "title": "A first cited paper title", "venue": None, "year": None,
             "volume": None, "pages": None}]
    answers = iter([bad, good])
    ctx = field_ctx([RAW_A], lambda m, **kw: next(answers))
    fcalls = [c for c in ctx.llm.calls if c["stage"] == "references"]
    assert [c["attempt"] for c in fcalls] == [0, 1]
    r = ctx.doc.references[0]
    assert r.fields.authors == ["A. Author", "B. Writer"] and r.flags == []
    check_spans([r])


def test_fields_retry_worse_keeps_first():
    first = [{"id": "r1", "authors": ["A. Author", "Q. Phantom"], "title": None,
              "venue": None, "year": None, "volume": None, "pages": None}]
    worse = [{"id": "r1", "authors": ["Q. Phantom", "Z. Nobody"], "title": None,
              "venue": None, "year": None, "volume": None, "pages": None}]
    answers = iter([first, worse])
    ctx = field_ctx([RAW_A], lambda m, **kw: next(answers), retry_ungrounded_frac=0.3)
    assert [c["attempt"] for c in ctx.llm.calls if c["stage"] == "references"] == [0, 1]
    r = ctx.doc.references[0]
    assert r.fields.authors == ["A. Author"] and r.flags == ["ungrounded:authors"]


def test_fields_no_retry_at_or_below_fraction():
    ans = [{"id": "r1", "authors": ["A. Author", "B. Writer", "Q. Phantom"],
            "title": "A first cited paper title", "venue": None, "year": None,
            "volume": None, "pages": None}]  # 1 of 4 ungrounded = 0.25 <= 0.3
    ctx = field_ctx([RAW_A], ans)
    assert [c["attempt"] for c in ctx.llm.calls if c["stage"] == "references"] == [0]


def test_fields_batches_and_errors():
    raws = [f"[{i}] N{i}, A. Title number {i}, 20{10 + i}." for i in range(1, 6)]
    calls = iter([LLMBadOutput("broken"), None])

    def fields(messages, **kw):
        nxt = next(calls)
        if isinstance(nxt, Exception):
            return nxt
        return [{**null_entry(i), "title": f"Title number {int(i[1:]) + 3}"}
                for i, _ in entries_of(messages)]

    ctx = field_ctx(raws, fields, batch_size=3)
    refs = ctx.doc.references
    assert [r.parse_source for r in refs] == ["regex"] * 3 + ["llm"] * 2
    assert [r.fields.title for r in refs[3:]] == ["Title number 4", "Title number 5"]
    assert ctx.stage_methods["references"] == "fallback"
    assert codes(ctx, "references_llm_failed")
    check_spans(refs)


def test_fields_unavailable_stops_further_batches():
    raws = [f"[{i}] N{i}, A. Title {i}." for i in range(1, 6)]
    ctx = field_ctx(raws, LLMUnavailable("down"), batch_size=2)
    assert len([c for c in ctx.llm.calls if c["stage"] == "references"]) == 1
    assert {r.parse_source for r in ctx.doc.references} == {"none"}


def test_references_missing_and_no_references():
    ctx, _ = Bib().block("Some paragraph.").build()
    ctx.doc.blocks[0].role = "paragraph"
    rs.run(ctx)
    assert ctx.doc.references == [] and not codes(ctx, "references_missing")
    ctx.doc.sections = [Section(id="sec-0001", level=1, number=None, title="References",
                                kind="references", heading_block_id=None, block_ids=[],
                                children=[], parent=None, page_start=0, toc_match=None)]
    rs.run(ctx)
    d = codes(ctx, "references_missing")
    assert len(d) == 1 and d[0].severity == "warn"


# ---------------------------------------------------------------- attention.pdf

@pytest.mark.needs_paper
def test_attention_no_llm_labels():
    doc = pipeline.parse(ATTENTION, Config(use_llm=False), llm=None)
    labels = [r.label for r in doc.references]
    n = max(int(m.group(1)) for r in doc.references for m in re.finditer(r"\[(\d+)\]", r.raw))
    assert n == 40
    assert labels[:n] == [f"[{i}]" for i in range(1, n + 1)]
    # PKG-24 decision (A): at most the trailing role-misassigned blocks, unlabelled
    assert all(lbl is None for lbl in labels[n:]) and len(labels) - n <= 1
    assert all(r.parse_source in ("regex", "none") for r in doc.references)
    ref_diags = [d for d in doc.diagnostics if d.stage == "references"]
    assert all(d.severity == "info" for d in ref_diags)
    errs = [d for d in doc.diagnostics if d.code in ("span_mismatch", "derived_text_mismatch")]
    assert errs == []
    check_spans(doc.references)


@pytest.mark.needs_paper
def test_attention_vlm_heading_gives_exactly_40():
    """When the page-layout output labels the appendix heading `heading`, 40 entries."""
    base = pipeline.parse(ATTENTION, Config(use_llm=False), llm=None)
    roles = {b.id: b.role for b in base.blocks}
    target = next(b.id for b in base.blocks
                  if b.role == "reference_entry" and b.text == "Attention Visualizations")

    def layout(messages, **kw):
        text = messages[1]["content"][1]["text"]
        page = int(re.match(r"Page (\d+) of", text).group(1)) - 1
        ids = kw["json_schema"]["properties"]["blocks"]["items"]["properties"]["id"]["enum"]
        out = []
        for sid in ids:
            bid = f"p{page:03d}-{sid}"
            role = "heading" if bid == target else roles[bid]
            out.append({"id": sid, "role": role, **({"level": 1} if role == "heading" else {})})
        return {"blocks": out, "floats": []}

    fake = FakeLLM(router(split=LLMBadOutput("x"), fields=LLMBadOutput("x"),
                          other=lambda m, **kw: layout(m, **kw) if kw["stage"] == "page_layout"
                          else LLMBadOutput("not routed")))
    doc = pipeline.parse(ATTENTION, Config(second_pass={"enabled": False}), llm=fake)
    assert next(b for b in doc.blocks if b.id == target).role == "heading"
    assert len(doc.references) == 40
    assert [r.label for r in doc.references] == [f"[{i}]" for i in range(1, 41)]


# ---------------------------------------------------------------- line provenance (PKG-86)

def _assert_line_provenance(ctx: ParseContext) -> None:
    refs = ctx.doc.references
    seq = rs.reference_lines(ctx)
    assert refs and all(r.line_ids for r in refs)
    # the runs of the line sequence, in order, each line once
    assert [lid for r in refs for lid in r.line_ids] == [ln.id for ln in seq]
    for r in refs:
        texts = [ctx.line(lid).text for lid in r.line_ids]
        assert r.raw == textnorm.join_lines(texts, ctx.lexicon).text
    diags = verify(ctx.doc, ctx.atoms, ctx.lexicon)
    assert not [d for d in diags if d.code in (
        "derived_text_mismatch", "reference_line_order", "reference_block_lines_unused")]


def test_line_ids_text_view_llm_split(synth):
    ctx, _ = synth
    run_with(ctx, FakeLLM(router(split=TRUE_STARTS, fields=null_fields)))
    assert "strategy llm" in codes(ctx, "reference_split_strategy")[0].message
    assert [len(r.line_ids) for r in ctx.doc.references] == [2, 2, 2]
    _assert_line_provenance(ctx)


def test_line_ids_rule_path(synth):
    ctx, _ = synth
    ctx.config = Config(use_llm=False)
    rs.run(ctx)
    assert ctx.stage_methods["references"] == "rules"
    _assert_line_provenance(ctx)
