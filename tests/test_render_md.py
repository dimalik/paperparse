"""Tests for the Markdown renderer (PKG-28, hardening PKG-42)."""

from __future__ import annotations

import random
import re
import subprocess
import sys
from pathlib import Path

from paperparse.model import (
    Author, Block, Cell, Claim, Diagnostic, Document, Equation, Evidence, Figure,
    FontSummary, Footnote, InlineAnn, Insights, Metadata, PipelineInfo, Provenance,
    Reference, RefFields, Section, Site, SourceInfo, Table,
)
from paperparse.render_md import (
    NOTE_INCONSISTENT, NOTE_INVALID, NOTE_UNGROUNDED, NOTE_UNVERIFIED, apply_anns, esc_html,
    esc_md, paragraph_text, render_markdown, safe_link_target, table_to_md, valid_id,
)

ROOT = Path(__file__).resolve().parents[1]

_UNESC_RE = re.compile(r"\\([\\`*_\[\]<>|#!~])|&amp;")


def unesc(md: str) -> str:
    """Undo `esc_md`: the visible text of escaped Markdown."""
    return _UNESC_RE.sub(lambda m: m.group(1) or "&", md)


P1_A = "Prior work used recurrence. We propose the trans-"
P1_B = "former model based on attention."
P3 = "Results are strong1 as shown in [3] and at our site."


def _source() -> SourceInfo:
    return SourceInfo(path="papers/x.pdf", sha256="ab" * 32, n_pages=2,
                      pdf_metadata={}, has_text_layer=True)


def _pipeline() -> PipelineInfo:
    return PipelineInfo(version="0.1.0", model_tag=None, config_hash="0" * 16,
                        prompt_versions={}, stage_methods={}, llm_stats={})


def _block(bid: str, text: str, role: str = "paragraph", order: int | None = None,
           **kw) -> Block:
    return Block(
        id=bid, page=int(bid[1:4]), bbox=(10.0, 20.0, 300.0, 40.0), role=role,
        text=text, raw_lines=kw.pop("raw_lines", [text]), line_ids=[], line_starts=[0],
        font=FontSummary(name="Times", size=10.0, bold=False, italic=False),
        provenance=Provenance(source="text_layer"), order=order, **kw,
    )


def _claim(stmt: str, supported: bool, quote: str, grounded: bool) -> Claim:
    return Claim(statement=stmt, supported=supported, provenance="llm_generated",
                 evidence=[Evidence(block_id="p000-b003", table_id=None, quote=quote,
                                    start=None, end=None, grounded=grounded)])


def _cell(r: int, c: int, text: str, **kw) -> Cell:
    return Cell(r=r, c=c, text=text, bbox=None, **kw)


def make_doc() -> Document:
    d = Document.empty(_source(), _pipeline())
    i_cs = P3.index("strong") + len("strong")
    i_ref = P3.index("[3]")
    i_site = P3.index("our site")
    d.blocks = [
        _block("p000-b000", "Attention Is All You Need", "title", 0),
        _block("p000-b001", "Ann Author ann@x.org", "author_info", 1),
        _block("p000-b002", "Introduction", "heading", 2, level=1),
        _block("p000-b003", P1_A, "paragraph", 3, continues_to="p001-b000"),
        _block("p000-b004", "Figure 1: The model.", "figure_caption", None,
               float_anchor="p000-b003"),
        _block("p000-b005", "x = y + 1 (1)", "equation", 4),
        _block("p000-b006", "a_b < c", "equation", 5),
        _block("p000-b007", "Table 1: Simple.", "table_caption", None,
               float_anchor="p000-b006"),
        _block("p000-b008", "1 Footnote text.", "footnote", None),
        _block("p001-b000", P1_B, "paragraph", 6,
               anns=[InlineAnn(start=7, end=12, kind="italic")]),
        _block("p001-b001", P3, "paragraph", 7, anns=[
            InlineAnn(start=0, end=7, kind="bold"),
            InlineAnn(start=i_cs, end=i_cs + 1, kind="sup"),
            InlineAnn(start=i_cs, end=i_cs + 1, kind="footnote_ref", target="fn-01"),
            InlineAnn(start=i_ref, end=i_ref + 3, kind="cite", target="ref-001"),
            InlineAnn(start=i_site - 3, end=i_site + 8, kind="bold"),
            InlineAnn(start=i_site, end=i_site + 8, kind="link", target="https://x.org"),
        ]),
        _block("p001-b002", "Table 2: Spanned.", "table_caption", None,
               float_anchor="p001-b001"),
        _block("p001-b003", "for i in range(3):", "code", 8,
               raw_lines=["for i in range(3):", "    print(i)"]),
        _block("p001-b004", "Item one", "list_item", 9),
        _block("p001-b005", "[3] A. Smith. Paper.", "reference_entry", 10),
        _block("p001-b006", "[4] B. Jones. Other.", "reference_entry", 11),
    ]
    d.metadata = Metadata(title="Attention Is All You Need", title_block_ids=["p000-b000"],
                          authors=[Author(name="Ann Author", email="ann@x.org", spans={}),
                                   Author(name="Bob Writer", email=None, spans={})])
    d.figures = [
        Figure(id="fig-01", label="Figure 1", number="1", page=0, bbox=(50.0, 100.5, 300.0, 250.0),
               bbox_source="image", caption_block_ids=["p000-b004"],
               caption_text="The model.", text_block_ids=[]),
        Figure(id="fig-02", label="Figure 2", number="2", page=1, bbox=(0.0, 0.0, 0.0, 0.0),
               bbox_source="image", caption_block_ids=[], caption_text="Orphan.",
               text_block_ids=[]),
    ]
    d.tables = [
        Table(id="tbl-01", label="Table 1", number="1", page=0, bbox=(0, 0, 1, 1),
              caption_block_ids=["p000-b007"], caption_text="Simple.", body_block_ids=[],
              n_rows=3, n_cols=2, header_rows=1, structure_source="rules",
              cells=[_cell(0, 0, "Model", is_header=True), _cell(0, 1, "BLEU", is_header=True),
                     _cell(1, 0, "A|B"), _cell(1, 1, "28.4"), _cell(2, 0, "C")]),
        Table(id="tbl-02", label="Table 2", number="2", page=1, bbox=(0, 0, 1, 1),
              caption_block_ids=["p001-b002"], caption_text="Spanned.", body_block_ids=[],
              n_rows=3, n_cols=2, header_rows=2, structure_source="vlm",
              cells=[_cell(0, 0, "Score", is_header=True, cs=2),
                     _cell(1, 0, "EN", is_header=True), _cell(1, 1, "DE", is_header=True),
                     _cell(2, 0, "1 < 2"), _cell(2, 1, "3")]),
    ]
    d.equations = [
        Equation(id="eq-001", page=0, bbox=(0, 0, 1, 1), block_id="p000-b005", number="1",
                 glyphs="x = y + 1", latex="x = y + 1", latex_source="vlm",
                 validation_score=1.0, validated=True),
        Equation(id="eq-002", page=0, bbox=(0, 0, 1, 1), block_id="p000-b006", number=None,
                 glyphs="a_b < c", latex=None, latex_source=None, validation_score=None),
    ]
    d.references = [
        Reference(id="ref-001", index=0, label="3", block_ids=["p001-b005"],
                  raw="[3] A. Smith. Paper.", fields=RefFields(), field_spans={},
                  parse_source="regex"),
        Reference(id="ref-002", index=1, label="4", block_ids=["p001-b006"],
                  raw="[4] B. Jones. Other.", fields=RefFields(), field_spans={},
                  parse_source="regex"),
    ]
    d.footnotes = [Footnote(id="fn-01", page=0, marker="1", block_ids=["p000-b008"],
                            text="Footnote text.", kind="body",
                            ref_sites=[Site(block_id="p001-b001", start=i_cs, end=i_cs + 1)])]
    d.insights = Insights(
        tldr=_claim("Attention suffices.", True, "based on attention", True),
        contributions=[_claim("It is fast.", False, "trains in 1 hour", False)],
    )
    d.diagnostics = [Diagnostic(severity="warn", code="w", stage="s", message="m",
                                page=None, block_id=None)]
    return d


# ---------------------------------------------------------------- paragraph_text

def test_paragraph_text_joins_chain_and_dehyphenates():
    d = make_doc()
    text, ids, anns = paragraph_text(d, "p000-b003")
    assert ids == ["p000-b003", "p001-b000"]
    assert "transformer model" in text
    assert "trans-" not in text
    # the italic on "model" in block 2 lands on "model" of the joined text
    (a,) = anns
    assert a.kind == "italic"
    assert text[a.start:a.end] == "model"


def test_paragraph_text_drops_vanished_annotation():
    d = Document.empty(_source(), _pipeline())
    d.blocks = [
        _block("p000-b000", "the trans-", order=0, continues_to="p000-b001",
               anns=[InlineAnn(start=9, end=10, kind="bold"),
                     InlineAnn(start=4, end=10, kind="italic")]),
        _block("p000-b001", "former", order=1),
    ]
    text, _, anns = paragraph_text(d, "p000-b000")
    assert text == "the transformer"
    assert [a.kind for a in anns] == ["italic"]
    assert text[anns[0].start:anns[0].end] == "trans"


def test_linked_paragraph_rendered_once():
    md = render_markdown(make_doc())
    assert md.count("transformer") == 1
    assert "transformer *model* based" in md
    assert P1_B not in md


# ---------------------------------------------------------------- apply_anns

def test_escape_specials():
    out = apply_anns("#a*b_c[d]e<f>g|h #i", [], set())
    assert out == r"\#a\*b\_c\[d\]e\<f\>g\|h \#i"


def test_each_annotation_kind():
    t = "abcdefghij"
    cases = {
        "bold": "**ab**", "italic": "*ab*", "mono": "`ab`", "sup": "<sup>ab</sup>",
        "sub": "<sub>ab</sub>", "math": "ab",
    }
    for kind, want in cases.items():
        assert apply_anns(t, [InlineAnn(start=0, end=2, kind=kind)], set()) == want + t[2:]
    assert apply_anns(t, [InlineAnn(start=0, end=2, kind="link", target="https://u")],
                      set()) == "[ab](<https://u>)" + t[2:]
    assert apply_anns(t, [InlineAnn(start=0, end=2, kind="link", target="u")], set()) == t
    assert apply_anns(t, [InlineAnn(start=0, end=2, kind="cite", target="ref-001")], set()) \
        == "[ab](#ref-001)" + t[2:]
    assert apply_anns(t, [InlineAnn(start=0, end=2, kind="xref", target="fig-01")], set()) \
        == "[ab](#fig-01)" + t[2:]
    assert apply_anns(t, [InlineAnn(start=0, end=2, kind="xref")], set()) == t


def test_footnote_ref_replaced_or_sup():
    t = "text1 more"
    a = InlineAnn(start=4, end=5, kind="footnote_ref", target="fn-01")
    assert apply_anns(t, [a], {"fn-01"}) == "text[^fn-01] more"
    assert apply_anns(t, [a], set()) == "text<sup>1</sup> more"


def test_sup_same_range_as_footnote_or_cite_ignored():
    t = "x1 y"
    anns = [InlineAnn(start=1, end=2, kind="sup"),
            InlineAnn(start=1, end=2, kind="footnote_ref", target="fn-01")]
    assert apply_anns(t, anns, {"fn-01"}) == "x[^fn-01] y"
    anns = [InlineAnn(start=1, end=2, kind="sup"),
            InlineAnn(start=1, end=2, kind="cite", target="ref-001")]
    assert apply_anns(t, anns, set()) == "x[1](#ref-001) y"


def test_nesting_and_partial_overlap():
    t = "see our site now"
    anns = [InlineAnn(start=8, end=12, kind="link", target="https://x"),
            InlineAnn(start=4, end=12, kind="bold")]
    assert apply_anns(t, anns, set()) == "see **our [site](<https://x>)** now"
    # partial overlap: the one starting first wins
    anns = [InlineAnn(start=4, end=12, kind="bold"), InlineAnn(start=8, end=16, kind="italic")]
    assert apply_anns(t, anns, set()) == "see **our site** now"
    anns = [InlineAnn(start=8, end=16, kind="italic"), InlineAnn(start=4, end=12, kind="bold")]
    assert apply_anns(t, anns, set()) == "see **our site** now"


def test_annotations_in_rendered_document():
    md = render_markdown(make_doc())
    assert "**Results**" in md
    assert "strong[^fn-01]" in md
    assert "<sup>1</sup>" not in md
    assert "[\\[3\\]](#ref-001)" in md
    assert "**at [our site](<https://x.org>)**" in md
    assert "[^fn-01]: Footnote text." in md


# ---------------------------------------------------------------- tables

def test_simple_table_pipe():
    md = table_to_md(make_doc().tables[0])
    lines = md.splitlines()
    assert lines[0] == "**Table 1:** Simple."
    i = lines.index("| Model | BLEU |")
    assert lines[i + 1] == "|---|---|"
    assert lines[i + 2] == "| A\\|B | 28.4 |"
    assert lines[i + 3] == "| C |  |"


def test_simple_table_no_header_rows():
    t = make_doc().tables[0].model_copy(update={"header_rows": 0, "label": None})
    lines = table_to_md(t).splitlines()
    assert lines[0] == "Simple."
    i = lines.index("|  |  |")
    assert lines[i + 1] == "|---|---|"
    assert lines[i + 2] == "| Model | BLEU |"


def test_spanned_table_html():
    md = table_to_md(make_doc().tables[1])
    assert md.startswith("**Table 2:** Spanned.")
    assert '<th colspan="2">Score</th>' in md
    assert "<tr><th>EN</th><th>DE</th></tr>" in md
    assert "<td>1 &lt; 2</td>" in md
    assert md.count("<tr>") == 3


def test_tables_in_document_after_anchor():
    md = render_markdown(make_doc())
    eq_pos = md.index("a_b < c")  # equation fenced block, anchor of tbl-01
    assert md.index("**Table 1:** Simple.") > eq_pos
    assert md.index("**Table 2:** Spanned.") > md.index("strong[^fn-01]")
    assert md.index("**Table 2:** Spanned.") < md.index("for i in range(3):")


# ---------------------------------------------------------------- figures, equations

def test_figure_after_anchor_and_orphan_at_end():
    md = render_markdown(make_doc())
    parts = md.split("\n\n")
    i = next(k for k, p in enumerate(parts) if "transformer" in p)
    assert parts[i + 1] == '<a id="fig-01"></a>'
    assert parts[i + 2] == ("**Figure 1:** The model.\n"
                            "<!-- figure fig-01 page 0 bbox 50,100.5,300,250 -->")
    j = next(k for k, p in enumerate(parts) if p.startswith("**Figure 2:**"))
    assert "<!-- figure fig-02 page 1 bbox 0,0,0,0 -->" in parts[j]
    assert j > next(k for k, p in enumerate(parts) if p == "- Item one")
    assert j < parts.index("## References")


def test_equations():
    md = render_markdown(make_doc())
    assert "$$x = y + 1$$ (1)\n<!-- LaTeX transcribed by the model -->" in md
    assert "```\na_b < c\n```" in md
    assert "```\nfor i in range(3):\n    print(i)\n```" in md


# ---------------------------------------------------------------- document level

def test_header_and_skips():
    md = render_markdown(make_doc())
    assert md.startswith(
        "# Attention Is All You Need\n\nAnn Author \\<ann@x.org\\>, Bob Writer\n\n")
    assert md.count("Attention Is All You Need") == 1
    assert "Ann Author ann@x.org" not in md
    assert "## Introduction" in md
    assert "- Item one" in md


def test_references_and_cite_targets():
    md = render_markdown(make_doc())
    assert "## References" in md
    anchors = re.findall(r'<a id="(ref-[^"]+)"></a>', md)
    assert anchors == ["ref-001", "ref-002"]
    assert '<a id="ref-001"></a>\\[3\\] A. Smith. Paper.' in md
    # reference_entry blocks are not rendered as flow text
    assert md.count("A. Smith. Paper.") == 1
    cites = re.findall(r"\]\(#(ref-[^)]+)\)", md)
    assert cites and all(c in anchors for c in cites)


def test_insights_and_diagnostics():
    md = render_markdown(make_doc())
    assert "## Key ideas and results (model-generated)" in md
    assert "- Attention suffices. (supported)" in md
    assert "> based on attention" in md
    assert "- It is fast. (UNSUPPORTED)" in md
    assert "> trains in 1 hour (not found in source)" in md
    assert md.rstrip("\n").splitlines()[-1] == "<!-- diagnostics: errors=0 warnings=1 -->"
    md2 = render_markdown(make_doc(), insights=False)
    assert "Key ideas" not in md2


def test_document_not_mutated():
    d = make_doc()
    before = d.model_dump_json()
    render_markdown(d)
    assert d.model_dump_json() == before


def test_empty_and_sparse_documents():
    d = Document.empty(_source(), _pipeline())
    md = render_markdown(d)
    assert isinstance(md, str)
    assert "<!-- diagnostics: errors=0 warnings=0 -->" in md
    d.blocks = [_block("p000-b000", "Head", "heading", 0),
                _block("p000-b001", "Body", "paragraph", 1),
                _block("p000-b002", "", "unknown", 2)]
    d.figures = [Figure(id="fig-01", label=None, number=None, page=0, bbox=(1, 1, 1, 1),
                        bbox_source="vlm", caption_block_ids=[], caption_text="",
                        text_block_ids=[])]
    md = render_markdown(d)
    assert "## Head" in md and "Body" in md
    assert "<!-- figure fig-01 page 0 bbox 1,1,1,1 -->" in md


def test_property_flow_texts_survive_escaping():
    rng = random.Random(28)
    alphabet = "abcXYZ0129*_[]|#<>\\`!~&"
    for _ in range(20):
        d = Document.empty(_source(), _pipeline())
        texts = []
        for k in range(rng.randint(1, 6)):
            words = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6)))
                     for _ in range(rng.randint(1, 4))]
            t = " ".join(words)
            texts.append(t)
            d.blocks.append(_block(f"p000-b{k:03d}", t, "paragraph", k))
        md = render_markdown(d)
        plain = unesc(md)
        pos = 0
        for t in texts:
            i = plain.find(t, pos)
            assert i >= 0, (t, md)
            pos = i + len(t)


def test_cli(tmp_path):
    p = tmp_path / "doc.json"
    make_doc().to_json(p)
    out = tmp_path / "out.md"
    r = subprocess.run([sys.executable, "-m", "paperparse.render_md", str(p), "-o", str(out),
                        "--no-insights"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    md = out.read_text(encoding="utf-8")
    assert md == render_markdown(make_doc(), insights=False)
    r = subprocess.run([sys.executable, "-m", "paperparse.render_md", str(p)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and r.stdout == render_markdown(make_doc())


# ================================================================ PKG-42 hardening

import time  # noqa: E402

import pytest  # noqa: E402

HOSTILE_P = "<script>alert(1)</script> [x](javascript:alert(1)) ![i](http://e/x.png)"
HOSTILE_CAP = "Bad </td><img src=x onerror=1> caption"
HOSTILE_CELL = "a|b <b>x</b>"
HOSTILE_FN = "# Not a heading"
HOSTILE_REF = 'Ref "><a href=x>here'
HOSTILE_CLAIM = "It is **very** good"
BAD_ID = 'x" onmouseover="1'


def _doc(*blocks: Block) -> Document:
    d = Document.empty(_source(), _pipeline())
    d.blocks = list(blocks)
    return d


def _ref(rid: str, raw: str, block_ids: list[str]) -> Reference:
    return Reference(id=rid, index=0, label=None, block_ids=block_ids, raw=raw,
                     fields=RefFields(), field_spans={}, parse_source="regex")


def _table(cells: list[Cell], n_rows: int, n_cols: int, header_rows: int = 0,
           flags: list[str] | None = None, tid: str = "tbl-01") -> Table:
    return Table(id=tid, label=None, number=None, page=0, bbox=(0, 0, 1, 1),
                 caption_block_ids=[], caption_text="", body_block_ids=[], n_rows=n_rows,
                 n_cols=n_cols, header_rows=header_rows, cells=cells,
                 structure_source="vlm", flags=flags or [])


def _eq(eid: str, block_id: str, glyphs: str, latex: str | None, validated: bool,
        number: str | None = None) -> Equation:
    return Equation(id=eid, page=0, bbox=(0, 0, 1, 1), block_id=block_id, number=number,
                    glyphs=glyphs, latex=latex, latex_source="vlm" if latex else None,
                    validation_score=None, validated=validated)


def _section(sid: str, heading_block_id: str) -> Section:
    return Section(id=sid, level=1, number=None, title="t", kind="body",
                   heading_block_id=heading_block_id, heading_block_ids=[heading_block_id],
                   block_ids=[], children=[],
                   parent=None, page_start=0, toc_match=None)


def _no_active_markup(md: str) -> None:
    for tag in ("<script", "<img", "<a href=x", "<b>", "</td>"):
        assert not re.search(r"(?<!\\)" + re.escape(tag), md), (tag, md)
    assert not re.search(r"(?<!\\)\]\(", md), md      # no Markdown link
    assert not re.search(r"(?<!\\)!\[", md), md       # no Markdown image
    assert "javascript:alert(1))" in unesc(md)


# ---------------------------------------------------------------- escaping helpers

def test_esc_md_escapes_every_special_and_ampersand():
    assert esc_md("\\`*_[]<>|#!~&x") == "\\\\\\`\\*\\_\\[\\]\\<\\>\\|\\#\\!\\~&amp;x"
    s = "a\\b `c` *d* _e_ [f](g) <h> |i| #j !k ~l &m; plain"
    assert unesc(esc_md(s)) == s


def test_esc_md_line_breaks_become_spaces():
    assert esc_md("a\nb\r\nc") == "a b  c"


def test_esc_html():
    assert esc_html("""<a href="x">&'""") == "&lt;a href=&quot;x&quot;&gt;&amp;&#x27;"


@pytest.mark.parametrize("s,ok", [
    ("ref-001", True), ("fig-01", True), ("sec:1.2_a", True), ("", False), (None, False),
    (BAD_ID, False), ("a b", False), ("a\n", False), ("x)", False), ("é", False),
])
def test_valid_id(s, ok):
    assert valid_id(s) is ok


@pytest.mark.parametrize("target", [
    "javascript:alert(1)", "JaVaScRiPt:alert(1)", "data:text/html,<script>alert(1)</script>",
    "file:///etc/passwd", "https://example.org/a\nb", "https://example.org/\x00",
    "https://example.org/a\rb", "https://e.org/\x1b[0m",
    "vbscript:x", "//example.org", "relative/path", "", None,
])
def test_unsafe_link_targets_rejected(target):
    assert safe_link_target(target) is None
    t = "click here"
    out = apply_anns(t, [InlineAnn(start=0, end=5, kind="link", target=target)], set())
    assert out == t


def test_safe_link_targets_encoded():
    assert safe_link_target("https://example.org/a b)") == "<https://example.org/a%20b)>"
    assert safe_link_target("  HTTPS://x.org/<y>\t") == "<HTTPS://x.org/%3Cy%3E>"
    assert safe_link_target("http://x.org/a　b") == "<http://x.org/a%E3%80%80b>"
    assert safe_link_target("mailto:a@b.org") == "<mailto:a@b.org>"
    out = apply_anns("mail us", [InlineAnn(start=0, end=7, kind="link",
                                           target="mailto:a@b.org")], set())
    assert out == "[mail us](<mailto:a@b.org>)"
    out = apply_anns("x", [InlineAnn(start=0, end=1, kind="link",
                                     target="https://example.org/a b)")], set())
    assert out == "[x](<https://example.org/a%20b)>)"


def test_fence_longer_than_backtick_runs():
    d = _doc(_block("p000-b000", "a ```` b", "equation", 0),
             _block("p000-b001", "x", "code", 1, raw_lines=["``````", "y"]))
    md = render_markdown(d)
    assert "`````\na ```` b\n`````" in md
    assert "```````\n``````\ny\n```````" in md


def test_mono_code_span_not_escaped():
    out = apply_anns("use a`b*c here", [InlineAnn(start=4, end=9, kind="mono")], set())
    assert out == "use ``a`b*c`` here"


# ---------------------------------------------------------------- hostile content

def _hostile_doc() -> Document:
    d = _doc(_block("p000-b000", HOSTILE_P, "paragraph", 0),
             _block("p000-b001", "Figure 1: x", "figure_caption", None),
             _block("p000-b002", "# Heading <i>", "heading", 1, level=1),
             _block("p000-b003", "- [y](https://a) | <u>", "list_item", 2))
    d.metadata = Metadata(title="T <script>x</script>",
                          authors=[Author(name="[n](javascript:1)", email="<b>@x.org",
                                          spans={})])
    d.figures = [Figure(id="fig-01", label="Figure 1", number="1", page=0,
                        bbox=(0, 0, 1, 1), bbox_source="vlm", caption_block_ids=[],
                        caption_text=HOSTILE_CAP, text_block_ids=[])]
    d.tables = [_table([_cell(0, 0, HOSTILE_CELL), _cell(0, 1, "ok")], 1, 2, 1)]
    d.footnotes = [Footnote(id="fn-01", page=0, marker="1", block_ids=[], text=HOSTILE_FN,
                            kind="body", ref_sites=[])]
    d.references = [_ref("ref-001", HOSTILE_REF, [])]
    d.insights = Insights(tldr=_claim(HOSTILE_CLAIM, True, "<img src=q>", True))
    return d


def test_hostile_content_is_inert_and_visible():
    md = render_markdown(_hostile_doc())
    _no_active_markup(md)
    plain = unesc(md)
    for s in (HOSTILE_P, HOSTILE_CAP, HOSTILE_CELL, HOSTILE_FN, HOSTILE_REF, HOSTILE_CLAIM,
              "T <script>x</script>", "# Heading <i>", "- [y](https://a) | <u>",
              "<img src=q>", "[n](javascript:1)", "<b>@x.org"):
        assert s in plain, s
    assert "**very**" not in md


def test_hostile_paragraph_exact_escape():
    md = render_markdown(_doc(_block("p000-b000", HOSTILE_P, "paragraph", 0)))
    assert md.startswith(r"\<script\>alert(1)\</script\> \[x\](javascript:alert(1)) "
                         r"\!\[i\](http://e/x.png)")


def test_hostile_table_cell_pipe_and_html():
    md = table_to_md(_table([_cell(0, 0, HOSTILE_CELL), _cell(0, 1, "ok")], 1, 2, 1))
    assert "| a\\|b \\<b\\>x\\</b\\> | ok |" in md
    html_md = table_to_md(_table([_cell(0, 0, HOSTILE_CELL, cs=2)], 1, 2, 1))
    assert "<td colspan=\"2\">a|b &lt;b&gt;x&lt;/b&gt;</td>" in html_md


def test_hostile_footnote_and_reference():
    md = render_markdown(_hostile_doc())
    assert "[^fn-01]: \\# Not a heading" in md
    assert '<a id="ref-001"></a>Ref "\\>\\<a href=x\\>here' in md
    assert "- It is \\*\\*very\\*\\* good (supported)" in md
    assert "\\[n\\](javascript:1) \\<\\<b\\>@x.org\\>" in md


def test_invalid_ids_produce_no_anchor_and_no_link():
    t = "see Figure 1 and [1]"
    anns = [InlineAnn(start=4, end=12, kind="xref", target=BAD_ID),
            InlineAnn(start=17, end=20, kind="cite", target=BAD_ID),
            InlineAnn(start=0, end=3, kind="footnote_ref", target=BAD_ID)]
    assert apply_anns(t, anns, {BAD_ID}) == "<sup>see</sup> Figure 1 and \\[1\\]"
    d = _doc(_block("p000-b000", t, "paragraph", 0, anns=anns),
             _block("p000-b001", "Intro", "heading", 1, level=1),
             _block("p000-b002", "x", "equation", 2))
    d.references = [_ref(BAD_ID, "[1] Smith.", [])]
    d.figures = [Figure(id=BAD_ID, label=None, number=None, page=0, bbox=(0, 0, 1, 1),
                        bbox_source="vlm", caption_block_ids=[], caption_text="cap",
                        text_block_ids=[])]
    d.tables = [_table([_cell(0, 0, "c")], 1, 1, tid=BAD_ID)]
    d.equations = [_eq(BAD_ID, "p000-b002", "x", None, False)]
    d.sections = [_section(BAD_ID, "p000-b001")]
    d.footnotes = [Footnote(id=BAD_ID, page=0, marker="1", block_ids=[], text="fn",
                            kind="body", ref_sites=[])]
    md = render_markdown(d)
    assert "<a id" not in md
    assert "](#" not in md and not re.search(r"(?<!\\)\[\^x", md)
    assert '\\[^x" onmouseover="1\\]: fn' in md
    assert "<!-- figure ? page 0" in md
    assert "\\[1\\] Smith." in md


# ---------------------------------------------------------------- bibliography fallback

def _bib_doc() -> Document:
    return _doc(_block("p000-b000", "Body text.", "paragraph", 0),
                _block("p000-b001", "[1] A. One. First.", "reference_entry", 1),
                _block("p000-b002", "[2] B. Two. Second.", "reference_entry", 2),
                _block("p000-b003", "[3] C. Three. Third.", "reference_entry", 3))


def test_bibliography_all_uncovered_rendered():
    md = render_markdown(_bib_doc())
    parts = md.split("\n\n")
    i = parts.index("## References")
    assert parts[i + 1:i + 4] == ["\\[1\\] A. One. First.", "\\[2\\] B. Two. Second.",
                                  "\\[3\\] C. Three. Third."]


def test_bibliography_partial_cover():
    d = _bib_doc()
    d.references = [_ref("ref-002", "[2] B. Two. Second.", ["p000-b002"])]
    md = render_markdown(d)
    assert md.count("B. Two. Second.") == 1
    parts = md.split("\n\n")
    i = parts.index("## References")
    assert parts[i + 1:i + 4] == ['<a id="ref-002"></a>\\[2\\] B. Two. Second.',
                                  "\\[1\\] A. One. First.", "\\[3\\] C. Three. Third."]


def test_bibliography_uncovered_chain_joined_once():
    d = _doc(_block("p000-b000", "[1] A. One. A very long ti-", "reference_entry", 0,
                    continues_to="p001-b000"),
             _block("p001-b000", "tle here.", "reference_entry", 1))
    md = render_markdown(d)
    assert md.count("tle here") == 1
    assert "\\[1\\] A. One. A very long title here." in md


# ---------------------------------------------------------------- marking

def test_ungrounded_cell_marked_pipe():
    t = _table([_cell(0, 0, "h"), _cell(0, 1, "g"), _cell(1, 0, "12.5", grounded=False),
                _cell(1, 1, "", grounded=False)], 2, 2, 1)
    md = table_to_md(t)
    assert "| 12.5 [?] |  |" in md
    assert md.endswith("\n\n" + NOTE_UNGROUNDED)
    assert NOTE_INCONSISTENT not in md and NOTE_UNVERIFIED not in md


def test_grounded_table_has_no_notes():
    md = table_to_md(_table([_cell(0, 0, "a")], 1, 1, 1))
    assert "[?]" not in md and "*" not in md


def test_ungrounded_cell_marked_html():
    t = _table([_cell(0, 0, "A", cs=2), _cell(1, 0, "x", grounded=False),
                _cell(1, 1, "y")], 2, 2, 1)
    md = table_to_md(t)
    assert "<td>x [?]</td><td>y</td>" in md
    assert NOTE_UNGROUNDED in md


def test_table_flag_notes():
    md = table_to_md(_table([_cell(0, 0, "a")], 1, 1, 1, flags=["inconsistent"]))
    assert md.endswith(NOTE_INCONSISTENT)
    md = table_to_md(_table([_cell(0, 0, "a", grounded=False)], 1, 1, 1,
                            flags=["unverified", "inconsistent"]))
    assert md.endswith("\n\n".join([NOTE_UNGROUNDED, NOTE_INCONSISTENT, NOTE_UNVERIFIED]))
    assert NOTE_INCONSISTENT == "*This table's two transcriptions disagreed.*"
    assert NOTE_UNVERIFIED == "*This table was not double-checked.*"
    assert NOTE_UNGROUNDED == ("*Cells marked [?] could not be verified against the PDF "
                               "text layer.*")


def test_unvalidated_equation_glyphs_first():
    d = _doc(_block("p000-b000", "x = y (1)", "equation", 0))
    d.equations = [_eq("eq-001", "p000-b000", "x = y (1)", "x = y", False, "1")]
    md = render_markdown(d)
    g = md.index("```\nx = y (1)\n```")
    lab = md.index("*Unverified LaTeX transcription:* $$x = y$$")
    assert g < lab
    assert "LaTeX transcribed by the model" not in md


def test_validated_equation_latex_with_comment():
    d = _doc(_block("p000-b000", "x = y (1)", "equation", 0))
    d.equations = [_eq("eq-001", "p000-b000", "x = y (1)", "x = y", True, "1")]
    md = render_markdown(d)
    assert '<a id="eq-001"></a>\n\n$$x = y$$ (1)\n<!-- LaTeX transcribed by the model -->' in md
    assert "```" not in md


def test_equation_without_latex_glyphs_only():
    d = _doc(_block("p000-b000", "x = y", "equation", 0))
    d.equations = [_eq("eq-001", "p000-b000", "x = y", None, False)]
    md = render_markdown(d)
    assert "```\nx = y\n```" in md
    assert "$$" not in md and "Unverified" not in md


def test_latex_cannot_inject_markup():
    d = _doc(_block("p000-b000", "a < b", "equation", 0))
    d.equations = [_eq("eq-001", "p000-b000", "a < b",
                       "a <script>x</script> $$ <img src=x>\n\nb", True)]
    md = render_markdown(d)
    assert "<script" not in md and "<img" not in md
    assert r"$$a \lt script\gt x\lt /script\gt  \$\$ \lt img src=x\gt   b$$" in md


# ---------------------------------------------------------------- continuation safety

def test_continuation_two_cycle_renders_once():
    d = _doc(_block("p000-b000", "alpha one", order=0, continues_to="p000-b001"),
             _block("p000-b001", "beta two", order=1, continues_to="p000-b000"))
    md = render_markdown(d)
    assert md.count("alpha one") == 1 and md.count("beta two") == 1
    assert "alpha one beta two" in md


def test_continuation_two_predecessors_renders_once():
    d = _doc(_block("p000-b000", "first pred", order=0, continues_to="p000-b002"),
             _block("p000-b001", "second pred", order=1, continues_to="p000-b002"),
             _block("p000-b002", "shared tail", order=2))
    md = render_markdown(d)
    assert md.count("shared tail") == 1
    assert md.count("first pred") == 1 and md.count("second pred") == 1


def test_heading_continues_to_paragraph_not_suppressed():
    d = _doc(_block("p000-b000", "Method", "heading", 0, level=1, continues_to="p000-b001"),
             _block("p000-b001", "We do things.", order=1))
    md = render_markdown(d)
    assert "## Method" in md and md.count("We do things.") == 1


def test_continuation_to_other_role_or_missing_block():
    d = _doc(_block("p000-b000", "para", order=0, continues_to="p000-b001"),
             _block("p000-b001", "Item", "list_item", 1),
             _block("p000-b002", "dangling", order=2, continues_to="p999-b999"))
    md = render_markdown(d)
    assert "para\n\n- Item\n\ndangling" in md


def test_continuation_chain_capped_at_50():
    blocks = [_block(f"p000-b{k:03d}", f"w{k:03d}", order=k,
                     continues_to=f"p000-b{k + 1:03d}" if k < 59 else None)
              for k in range(60)]
    d = _doc(*blocks)
    text, ids, _ = paragraph_text(d, "p000-b000")
    assert len(ids) == 50
    md = render_markdown(d)
    for k in range(60):
        assert md.count(f"w{k:03d}") == 1
    assert "w049\n\nw050 w051" in md


def test_paragraph_text_respects_consumed():
    d = _doc(_block("p000-b000", "a", order=0, continues_to="p000-b001"),
             _block("p000-b001", "b", order=1))
    assert paragraph_text(d, "p000-b000", consumed={"p000-b001"})[0] == "a"
    assert paragraph_text(d, "p999-b000") == ("", [], [])


# ---------------------------------------------------------------- lexicon-aware joining

def test_lexicon_keeps_document_compound():
    d = _doc(_block("p000-b000", "The model uses self-", order=0, continues_to="p000-b001"),
             _block("p000-b001", "attention layers.", order=1),
             _block("p000-b002", "We study self-attention here.", order=2))
    text, _, _ = paragraph_text(d, "p000-b000")
    assert text == "The model uses self-attention layers."
    assert "uses self-attention layers." in render_markdown(d)


def test_lexicon_removes_hyphen_otherwise():
    d = _doc(_block("p000-b000", "The new trans-", order=0, continues_to="p000-b001"),
             _block("p000-b001", "former layers.", order=1),
             _block("p000-b002", "Unrelated text.", order=2))
    assert paragraph_text(d, "p000-b000")[0] == "The new transformer layers."
    assert "The new transformer layers." in render_markdown(d)


# ---------------------------------------------------------------- table robustness

def _assert_fallback(md: str) -> None:
    assert md.rstrip().endswith(NOTE_INVALID)
    assert "<table>" not in md and "|---" not in md


def test_table_negative_index_fallback():
    md = table_to_md(_table([_cell(-1, 0, "neg*"), _cell(0, 0, "ok")], 2, 2, 1))
    _assert_fallback(md)
    assert "- (-1, 0) neg\\*" in md and "- (0, 0) ok" in md


def test_table_duplicate_position_fallback():
    md = table_to_md(_table([_cell(0, 0, "first"), _cell(0, 0, "second")], 1, 1, 1))
    _assert_fallback(md)
    assert "first" in md and "second" in md


def test_table_overlapping_span_and_out_of_bounds_fallback():
    _assert_fallback(table_to_md(_table([_cell(0, 0, "a", cs=2), _cell(0, 1, "b")], 1, 2)))
    _assert_fallback(table_to_md(_table([_cell(0, 1, "a", cs=2)], 1, 2)))
    _assert_fallback(table_to_md(_table([_cell(3, 0, "a")], 2, 2)))
    _assert_fallback(table_to_md(_table([_cell(0, 0, "a", rs=0)], 2, 2)))


def test_table_huge_dimensions_fallback_fast():
    t0 = time.perf_counter()
    md = table_to_md(_table([_cell(0, 0, "x", rs=100000, cs=100000), _cell(5, 5, "y")],
                            100000, 100000, 2))
    assert time.perf_counter() - t0 < 0.5
    _assert_fallback(md)
    assert "- (0, 0) x" in md and "- (5, 5) y" in md


def test_table_fallback_in_document_with_ungrounded_mark():
    d = _doc(_block("p000-b000", "Body.", order=0))
    d.tables = [_table([_cell(-1, 0, "z", grounded=False)], 1, 1)]
    md = render_markdown(d)
    assert "- (-1, 0) z [?]" in md and NOTE_INVALID in md and NOTE_UNGROUNDED in md


def test_html_table_keeps_empty_positions():
    md = table_to_md(_table([_cell(0, 2, "lone")], 2, 3, 2))
    rows = re.findall(r"<tr>(.*?)</tr>", md)
    assert rows[0] == "<td></td><td></td><td>lone</td>"
    assert rows[1] == "<td></td><td></td><td></td>"


def test_html_table_spans_take_positions():
    md = table_to_md(_table([_cell(0, 0, "A", rs=2), _cell(0, 1, "B", cs=2),
                             _cell(1, 2, "C")], 2, 3, 2))
    rows = re.findall(r"<tr>(.*?)</tr>", md)
    assert rows[0] == '<td rowspan="2">A</td><td colspan="2">B</td>'
    assert rows[1] == "<td></td><td>C</td>"


# ---------------------------------------------------------------- anchors

def _xref_doc() -> Document:
    text = "See Fig 1, Tab 1, Eq 1, Sec 1, note, [1] and Fig 9."

    def ann(word: str, kind: str, target: str) -> InlineAnn:
        i = text.index(word)
        return InlineAnn(start=i, end=i + len(word), kind=kind, target=target)

    d = _doc(_block("p000-b000", "Intro", "heading", 0, level=1),
             _block("p000-b001", text, "paragraph", 1, anns=[
                 ann("Fig 1", "xref", "fig-01"), ann("Tab 1", "xref", "tbl-01"),
                 ann("Eq 1", "xref", "eq-001"), ann("Sec 1", "xref", "sec-0001"),
                 ann("note", "xref", "fn-01"), ann("[1]", "cite", "ref-001"),
                 ann("Fig 9", "xref", "fig-99")]),
             _block("p000-b002", "x = 1", "equation", 2))
    d.sections = [_section("sec-0001", "p000-b000")]
    d.figures = [Figure(id="fig-01", label="Figure 1", number="1", page=0, bbox=(0, 0, 1, 1),
                        bbox_source="vlm", caption_block_ids=[], caption_text="F.",
                        text_block_ids=[])]
    d.tables = [_table([_cell(0, 0, "c")], 1, 1, 1)]
    d.equations = [_eq("eq-001", "p000-b002", "x = 1", None, False)]
    d.footnotes = [Footnote(id="fn-01", page=0, marker="1", block_ids=[], text="Note.",
                            kind="body", ref_sites=[])]
    d.references = [_ref("ref-001", "[1] Smith.", [])]
    return d


def test_every_fragment_link_has_anchor():
    md = render_markdown(_xref_doc())
    anchors = re.findall(r'<a id="([^"]+)"></a>', md)
    links = re.findall(r"\]\(#([^)]+)\)", md)
    assert sorted(set(links)) == ["eq-001", "fig-01", "fn-01", "ref-001", "sec-0001", "tbl-01"]
    assert all(t in anchors for t in links)
    assert len(anchors) == len(set(anchors))
    # dangling target: rendered without a link
    assert "and Fig 9." in md


def test_anchor_precedes_rendered_objects():
    md = render_markdown(_xref_doc())
    assert '<a id="sec-0001"></a>\n\n## Intro' in md
    assert '<a id="fig-01"></a>\n\n**Figure 1:** F.' in md
    assert '<a id="tbl-01"></a>\n\n| c |' in md
    assert '<a id="eq-001"></a>\n\n```\nx = 1\n```' in md
    assert '<a id="fn-01"></a>\n\n[^fn-01]: Note.' in md


def test_make_doc_links_resolve():
    md = render_markdown(make_doc())
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', md))
    assert {"fig-01", "fig-02", "tbl-01", "tbl-02", "eq-001", "eq-002", "fn-01",
            "ref-001", "ref-002"} <= anchors
    assert all(t in anchors for t in re.findall(r"\]\(#([^)]+)\)", md))


def test_heading_level_clamped():
    d = _doc(_block("p000-b000", "Deep", "heading", 0, level=12),
             _block("p000-b001", "Zero", "heading", 1, level=0))
    md = render_markdown(d)
    assert "###### Deep" in md and "####### " not in md
    assert "## Zero" in md


def _eq_group_doc(latex: str | None, validated: bool) -> Document:
    """Synthetic 3-block equation group (chained with `continues_to`) between paragraphs."""
    d = _doc(_block("p000-b000", "Before text.", "paragraph", 0),
             _block("p000-b001", "alpha = beta", "equation", 1, continues_to="p000-b002"),
             _block("p000-b002", "+ gamma", "equation", 2, continues_to="p000-b003"),
             _block("p000-b003", "+ delta (7)", "equation", 3),
             _block("p000-b004", "After text.", "paragraph", 4))
    d.equations = [_eq("eq-001", "p000-b001", "alpha = beta + gamma + delta (7)", latex,
                       validated, "7")]
    return d


def test_multi_block_equation_rendered_once_unvalidated():
    md = render_markdown(_eq_group_doc(r"a = b + c + d", False))
    assert md.count("alpha = beta + gamma + delta (7)") == 1
    assert md.count("a = b + c + d") == 1
    for t in ("alpha = beta", "+ gamma", "+ delta (7)"):
        assert md.count(t) == 1  # only inside the group's glyph text
    assert md.count("```") == 2  # one fence (open + close)
    assert md.count('<a id="eq-001"></a>') == 1
    assert md.index("Before text.") < md.index("alpha = beta") < md.index("After text.")


def test_multi_block_equation_rendered_once_validated():
    md = render_markdown(_eq_group_doc(r"a = b + c + d", True))
    assert md.count("$$a = b + c + d$$ (7)") == 1
    assert "```" not in md and "gamma" not in md and "delta" not in md
    assert md.index("Before text.") < md.index("$$a = b") < md.index("After text.")


# ---------------------------------------------------------------- PKG-59 heading chains

def _chain_doc(n: int) -> Document:
    heads = [_block("p000-b000", "3 Results on the", "heading", 0, level=1)]
    heads += [_block(f"p000-b00{i}", f"part{i} of the title", "heading", i, level=1)
              for i in range(1, n)]
    for a, b in zip(heads, heads[1:]):
        a.continues_to = b.id
    body = _block(f"p000-b00{n}", "Body text.", "paragraph", n)
    d = _doc(*heads, body)
    d.sections = [Section(id="sec-0001", level=1, number="3",
                          title=" ".join(h.text for h in heads)[2:], kind="body",
                          heading_block_id=heads[0].id,
                          heading_block_ids=[h.id for h in heads],
                          block_ids=[h.id for h in heads] + [body.id], children=[],
                          parent=None, page_start=0, toc_match=None)]
    return d


@pytest.mark.parametrize("n", [2, 3])
def test_heading_chain_rendered_once(n):
    md = render_markdown(_chain_doc(n))
    heads = [ln for ln in md.splitlines() if ln.startswith("#")]
    full = " ".join(["3 Results on the"] + [f"part{i} of the title" for i in range(1, n)])
    assert heads == ["## " + full]
    assert md.count("part1 of the title") == 1
    assert '<a id="sec-0001"></a>' in md and "Body text." in md


def test_single_heading_rendering_unchanged():
    d = _chain_doc(2)
    d.blocks[0].continues_to = None
    d.sections[0].heading_block_ids = ["p000-b000"]
    md = render_markdown(d)
    assert [ln for ln in md.splitlines() if ln.startswith("#")] == [
        "## 3 Results on the", "## part1 of the title"]


# ---------------------------------------------------------------- PKG-66 rows of a display

def test_display_with_three_numbered_rows_printed_at_one_position():
    d = _eq_group_doc(None, True)
    glyphs = "alpha = beta + gamma + delta (7)"
    recs = [_eq(f"eq-00{i}", "p000-b001", glyphs, latex, True, num)
            for i, (latex, num) in enumerate([("a = b", "5"), ("c = d", "6"),
                                              ("e = f", "7")], start=1)]
    for r in recs:
        r.group_id = "eq-001"
    d.equations = recs
    md = render_markdown(d)
    blocks = ["$$a = b$$ (5)", "$$c = d$$ (6)", "$$e = f$$ (7)"]
    pos = [md.index(b) for b in blocks]
    assert md.index("Before text.") < pos[0] < pos[1] < pos[2] < md.index("After text.")
    for b in blocks:
        assert md.count(b) == 1
    for i in (1, 2, 3):
        assert md.count(f'<a id="eq-00{i}"></a>') == 1
        assert md.index(f'<a id="eq-00{i}"></a>') < pos[i - 1]
    assert "alpha" not in md and "gamma" not in md and "```" not in md
    assert "\\tag" not in md and "aligned" not in md


# ---------------------------------------------------------------- PKG-119 unclaimed table text

UNCLAIMED_HEAD = "<!-- table text without structure (page {}) -->"


def _tb(bid: str, lines: list[str], anchor: str | None, y: float = 20.0,
        x: float = 10.0) -> Block:
    b = _block(bid, " ".join(lines), "table_body", None, raw_lines=lines,
               float_anchor=anchor)
    b.bbox = (x, y, x + 100.0, y + 10.0)
    return b


def _loose_doc() -> Document:
    """Flow: heading, paragraph p000-b001 (anchor of a figure and of table text), refs."""
    d = _doc(_block("p000-b000", "Intro", "heading", 0, level=1),
             _block("p000-b001", "First paragraph.", "paragraph", 1),
             _block("p000-b002", "Figure 1: F.", "figure_caption", None,
                    float_anchor="p000-b001"),
             _tb("p000-b003", ["Model  BLEU", "A  28.4"], "p000-b001", y=100.0),
             _tb("p000-b004", ["B  27.1"], "p000-b001", y=120.0),
             _block("p001-b000", "Second paragraph.", "paragraph", 2),
             _block("p001-b001", "[1] A. Ref.", "reference_entry", 3))
    d.figures = [Figure(id="fig-01", label="Figure 1", number="1", page=0, bbox=(0, 0, 1, 1),
                        bbox_source="vlm", caption_block_ids=["p000-b002"],
                        caption_text="F.", text_block_ids=[])]
    return d


def _parts(md: str) -> list[str]:
    return md.split("\n\n")


def test_unclaimed_table_lines_in_one_fence_under_comment():
    md = render_markdown(_loose_doc())
    group = UNCLAIMED_HEAD.format(0) + "\n```\nModel  BLEU\nA  28.4\nB  27.1\n```"
    assert md.count(group) == 1
    assert md.count("table text without structure") == 1
    assert md.count("```") == 2


def test_claimed_table_body_not_printed_by_fallback():
    d = _loose_doc()
    d.tables = [_table([_cell(0, 0, "Model")], 1, 1)]
    d.tables[0].body_block_ids = ["p000-b003"]
    md = render_markdown(d)
    assert "Model  BLEU" not in md and "A  28.4" not in md
    assert UNCLAIMED_HEAD.format(0) + "\n```\nB  27.1\n```" in md


def test_unclaimed_groups_split_by_page_and_anchor():
    same = _doc(_tb("p000-b000", ["a 1"], "x", y=50.0), _tb("p000-b001", ["b 2"], "x", y=10.0))
    md = render_markdown(same)
    assert md.count("table text without structure") == 1
    assert UNCLAIMED_HEAD.format(0) + "\n```\nb 2\na 1\n```" in md  # sorted by top
    pages = _doc(_tb("p000-b000", ["a 1"], "x"), _tb("p001-b000", ["b 2"], "x"))
    md = render_markdown(pages)
    assert md.count("table text without structure") == 2
    assert md.index(UNCLAIMED_HEAD.format(0)) < md.index(UNCLAIMED_HEAD.format(1))
    anchors = _doc(_tb("p000-b000", ["a 1"], "x", y=10.0), _tb("p000-b001", ["b 2"], "y", y=20.0),
                   _tb("p000-b002", ["c 3"], "x", y=30.0))
    md = render_markdown(anchors)
    assert md.count("table text without structure") == 3  # neighbours only


def test_unclaimed_group_after_anchor_block_and_its_floats():
    parts = _parts(render_markdown(_loose_doc()))
    i = parts.index("First paragraph.")
    assert parts[i + 1] == '<a id="fig-01"></a>'
    assert parts[i + 2].startswith("**Figure 1:** F.")
    assert parts[i + 3].startswith(UNCLAIMED_HEAD.format(0))
    assert parts[i + 4] == "Second paragraph."


def test_unclaimed_group_without_flow_anchor_before_references():
    d = _loose_doc()
    for b in d.blocks:
        if b.role == "table_body":
            b.float_anchor = None
    d.blocks.append(_tb("p001-b002", ["z 9"], "p009-b999"))  # anchor not in the flow
    d.figures.append(Figure(id="fig-02", label="Figure 2", number="2", page=1,
                            bbox=(0, 0, 1, 1), bbox_source="vlm", caption_block_ids=[],
                            caption_text="Orphan.", text_block_ids=[]))
    parts = _parts(render_markdown(d))
    g0 = next(k for k, p in enumerate(parts) if p.startswith(UNCLAIMED_HEAD.format(0)))
    g1 = next(k for k, p in enumerate(parts) if p.startswith(UNCLAIMED_HEAD.format(1)))
    fig2 = next(k for k, p in enumerate(parts) if p.startswith("**Figure 2:**"))
    ref_fallback = next(k for k, p in enumerate(parts) if "A. Ref." in p)
    assert parts.index("Second paragraph.") < fig2 < g0 < g1 < ref_fallback
    assert parts[g1 + 1] == "## References"


def test_document_of_only_table_body_blocks_renders_their_lines():
    d = _doc(_tb("p000-b000", ["x | y", "`1` *2*"], None),
             _tb("p000-b001", ["<b>3</b>"], None, y=40.0))
    md = render_markdown(d)
    for line in ("x | y", "`1` *2*", "<b>3</b>"):
        assert line in md.splitlines()
    assert md.startswith(UNCLAIMED_HEAD.format(0) + "\n```\n")


def test_unclaimed_table_text_adds_no_anchor():
    d = _loose_doc()
    md = render_markdown(d)
    d.blocks = [b for b in d.blocks if b.role != "table_body"]
    without = render_markdown(d)
    ids = re.compile(r'<a id="([^"]*)"></a>')
    assert ids.findall(md) == ids.findall(without) == ["fig-01"]
    assert "p000-b003" not in md and "p000-b004" not in md


def test_empty_or_lineless_table_body_not_printed():
    d = _doc(_block("p000-b000", "Body.", "paragraph", 0), _tb("p000-b001", [], None))
    assert "table text without structure" not in render_markdown(d)


def test_unclaimed_order_survives_json_round_trip(tmp_path):
    """One table row whose cells differ in top by < 0.005 pt in memory: the serialized bbox
    (2 decimals) ties them, so the order must be by left both before and after a reload."""
    d = _doc(_block("p000-b000", "Body.", "paragraph", 0),
             _tb("p000-b001", ["Sobel"], "p000-b000", y=100.004, x=300.0),
             _tb("p000-b002", ["Crop"], "p000-b000", y=100.003, x=100.0),
             _tb("p000-b003", ["Color"], "p000-b000", y=100.001, x=200.0),
             _tb("p000-b004", ["A 1"], "p000-b000", y=112.0, x=100.0))
    fresh = render_markdown(d)
    f = tmp_path / "document.json"
    d.to_json(f)
    reloaded = render_markdown(Document.from_json(f))
    assert fresh == reloaded
    assert UNCLAIMED_HEAD.format(0) + "\n```\nCrop\nColor\nSobel\nA 1\n```" in fresh


def _claim_in_figure(d: Document, *ids: str) -> None:
    d.figures[0].text_block_ids = list(ids)


def _without_blocks(d: Document, *ids: str) -> Document:
    d.blocks = [b for b in d.blocks if b.id not in ids]
    return d


def _reloaded(d: Document, tmp_path) -> str:
    f = tmp_path / "document.json"
    d.to_json(f)
    return render_markdown(Document.from_json(f))


def test_figure_claimed_table_body_not_printed(tmp_path):
    """PKG-124: a block a figure claims is figure text; the fallback does not print it."""
    d = _loose_doc()
    _claim_in_figure(d, "p000-b003", "p000-b004")
    md = render_markdown(d)
    assert "table text without structure" not in md
    assert "Model  BLEU" not in md and "B  27.1" not in md
    assert md == render_markdown(_without_blocks(_loose_doc(), "p000-b003", "p000-b004"))
    assert md == _reloaded(d, tmp_path)


def test_figure_claimed_and_unclaimed_table_body_prints_only_unclaimed(tmp_path):
    d = _loose_doc()
    _claim_in_figure(d, "p000-b003")
    md = render_markdown(d)
    assert UNCLAIMED_HEAD.format(0) + "\n```\nB  27.1\n```" in md
    assert md.count("table text without structure") == 1
    assert "Model  BLEU" not in md and "A  28.4" not in md
    assert md == _reloaded(d, tmp_path)


def test_ordered_table_body_without_table_prints_once(tmp_path):
    d = _loose_doc()
    d.blocks[3].order = 4  # p000-b003 now sits in the flow
    md = render_markdown(d)
    assert md.count("Model BLEU A 28.4") == 1  # the flow prints the block's joined text
    assert "Model  BLEU" not in md  # and the fallback does not print its lines again
    assert UNCLAIMED_HEAD.format(0) + "\n```\nB  27.1\n```" in md
    assert md == _reloaded(d, tmp_path)


def test_table_and_figure_claimed_block_is_rendered_by_the_table(tmp_path):
    d = _loose_doc()
    d.tables = [_table([_cell(0, 0, "Model")], 1, 1)]
    d.tables[0].body_block_ids = ["p000-b003"]
    before = render_markdown(d)
    _claim_in_figure(d, "p000-b003")
    md = render_markdown(d)
    assert md == before
    assert "Model  BLEU" not in md
    assert UNCLAIMED_HEAD.format(0) + "\n```\nB  27.1\n```" in md
    assert md == _reloaded(d, tmp_path)


def test_figure_claim_only_changes_by_removed_fallback_groups():
    d = _loose_doc()
    old = _parts(render_markdown(d))
    _claim_in_figure(d, "p000-b003", "p000-b004")
    new = _parts(render_markdown(d))
    assert new == [p for p in old if not p.startswith("<!-- table text without structure")]


def _builder_docs() -> list[Document]:
    return [make_doc(), _hostile_doc(), _bib_doc(), _xref_doc(), _eq_group_doc("a", True),
            _eq_group_doc(None, False), _chain_doc(2), _chain_doc(3), _loose_doc()]


def test_without_unclaimed_blocks_rendering_unchanged(monkeypatch):
    """Documents without unclaimed table text render exactly as before PKG-119; adding
    such text only inserts parts (every other part keeps its bytes and order)."""
    import paperparse.render_md as rm
    for d in _builder_docs()[:-1]:
        md = render_markdown(d)
        assert "table text without structure" not in md
        with monkeypatch.context() as m:
            m.setattr(rm, "_unclaimed_table_groups", lambda doc: [])
            assert render_markdown(d) == md
    d = _loose_doc()
    with monkeypatch.context() as m:
        m.setattr(rm, "_unclaimed_table_groups", lambda doc: [])
        old = _parts(render_markdown(d))
    new = [p for p in _parts(render_markdown(d))
           if not p.startswith("<!-- table text without structure")]
    assert new == old


# ---------------------------------------------------------------- PKG-116 inline LaTeX

from paperparse.model import InlineMathInfo  # noqa: E402
from paperparse.render_md import INLINE_MATH_CREDIT  # noqa: E402

LTX_TEXT = "for every x ≤ 3 we have y"  # "x ≤ 3" = (10, 15)
CREDIT_HEAD = "*Inline math (the \\$…\\$ spans): LaTeX written by "


def _ltx(start: int, end: int, latex: str | None = r"x \le 3") -> InlineAnn:
    return InlineAnn(start=start, end=end, kind="math", latex=latex)


def _info(**kw) -> InlineMathInfo:
    base = dict(model="ocr-x", display_name="OCR X", source="org/ocr-x",
                revision="0123456789abcdef0123", license_name="Some Licence",
                license_url="https://example.org/LICENSE", license_sha256=None, n_latex=1)
    return InlineMathInfo(**{**base, **kw})


def _ltx_doc(text: str, anns: list[InlineAnn], info: InlineMathInfo | None = None) -> Document:
    d = _doc(_block("p000-b000", text, "paragraph", 0, anns=anns))
    if info is not None:
        d.pipeline = d.pipeline.model_copy(update={"inline_math": info})
    return d


def test_latex_ann_rendered_in_place_of_its_range():
    assert apply_anns(LTX_TEXT, [_ltx(10, 15)], set(), render_latex=True) == r"for every $x \le 3$ we have y"
    # the period stays outside (range ends inside a whitespace word)
    t = "the angle θ. we"
    assert apply_anns(t, [_ltx(10, 11, r"\theta")], set(), render_latex=True) == r"the angle $\theta$. we"
    # LaTeX is written verbatim (esc_md does not touch it)
    assert apply_anns("a b_1 c", [_ltx(2, 5, r"b_{1}")], set(), render_latex=True) == r"a $b_{1}$ c"


def test_math_ann_without_latex_stays_a_no_op():
    md = apply_anns(LTX_TEXT, [InlineAnn(start=10, end=15, kind="math")], set(), render_latex=True)
    assert md == esc_md(LTX_TEXT) and "$" not in md


def test_style_ann_straddling_latex_not_rendered():
    for k in ("bold", "italic", "sup", "sub", "mono", "math"):
        md = apply_anns(LTX_TEXT, [InlineAnn(start=12, end=20, kind=k), _ltx(10, 15)], set(), render_latex=True)
        assert md == r"for every $x \le 3$ we have y", k
        md = apply_anns(LTX_TEXT, [_ltx(10, 15), InlineAnn(start=4, end=12, kind=k)], set(), render_latex=True)
        assert md == r"for every $x \le 3$ we have y", k


def test_ann_inside_latex_not_rendered():
    anns = [_ltx(10, 15), InlineAnn(start=14, end=15, kind="sup"),
            InlineAnn(start=10, end=11, kind="italic")]
    assert apply_anns(LTX_TEXT, anns, set(), render_latex=True) == r"for every $x \le 3$ we have y"


def test_containing_ann_renders_around_latex():
    md = apply_anns(LTX_TEXT, [InlineAnn(start=4, end=18, kind="bold"), _ltx(10, 15)], set(), render_latex=True)
    assert md == r"for **every $x \le 3$ we** have y"
    # same range: the other annotation contains it
    md = apply_anns(LTX_TEXT, [_ltx(10, 15), InlineAnn(start=10, end=15, kind="italic")], set(), render_latex=True)
    assert md == r"for every *$x \le 3$* we have y"
    md = apply_anns(LTX_TEXT, [InlineAnn(start=4, end=18, kind="cite", target="ref-1"),
                               _ltx(10, 15)], set(), render_latex=True)
    assert md == r"for [every $x \le 3$ we](#ref-1) have y"


def test_latex_partly_overlapping_a_link_kind_shown_as_text():
    anns = [_ltx(10, 15), InlineAnn(start=12, end=20, kind="cite", target="ref-1")]
    md = apply_anns(LTX_TEXT, anns, set(), render_latex=True)
    assert "$" not in md and "](#ref-1)" in md


def test_latex_through_paragraph_text_and_chain():
    d = _ltx_doc(LTX_TEXT, [_ltx(10, 15)], _info())
    text, _, anns = paragraph_text(d, "p000-b000")
    assert [(a.start, a.end, a.latex) for a in anns] == [(10, 15, r"x \le 3")]
    # a continued block keeps its LaTeX when the joined text holds the range verbatim
    b0 = _block("p000-b000", "first part", "paragraph", 0, continues_to="p000-b001")
    b1 = _block("p000-b001", "the angle θ. we", "paragraph", None,
                anns=[_ltx(10, 11, r"\theta")])
    d = _doc(b0, b1)
    text, _, anns = paragraph_text(d, "p000-b000")
    (a,) = anns
    assert text[a.start:a.end] == "θ" and a.latex == r"\theta"


def test_credit_line_present_iff_latex_rendered():
    md = render_markdown(_ltx_doc(LTX_TEXT, [_ltx(10, 15)], _info()))
    last = md.rstrip("\n").split("\n\n")[-1]
    assert last == ("*Inline math (the \\$…\\$ spans): LaTeX written by OCR X (org/ocr-x @ "
                    "0123456789ab). These strings are subject to that model's licence: "
                    "Some Licence, https://example.org/LICENSE. All other text is the PDF's "
                    "text layer.*")
    assert md.count(CREDIT_HEAD) == 1
    # no LaTeX annotation: no line, even with pipeline.inline_math
    assert CREDIT_HEAD not in render_markdown(_ltx_doc(LTX_TEXT, [], _info()))
    assert CREDIT_HEAD not in render_markdown(
        _ltx_doc(LTX_TEXT, [InlineAnn(start=10, end=15, kind="math")], _info()))
    # LaTeX not rendered (the block is not printed through annotations): no line
    d = _ltx_doc(LTX_TEXT, [_ltx(10, 15)], _info())
    d.blocks[0].role = "heading"
    assert CREDIT_HEAD not in render_markdown(d)
    # no usable attribution (none, or an empty licence URL): no LaTeX and no line; the
    # text-layer range stays (verify reports inline_math_unattributed) (10b-5)
    for info in (None, _info(license_url=""), _info(license_url="  "), _info(model=" ")):
        md = render_markdown(_ltx_doc(LTX_TEXT, [_ltx(10, 15)], info))
        assert CREDIT_HEAD not in md and "$" not in md
        assert esc_md(LTX_TEXT) in md


def test_credit_line_values_escaped_and_url_checked():
    info = _info(display_name="X *bold* [y](z)", license_name="L_1 <b>",
                 license_url="javascript:alert(1)")
    md = render_markdown(_ltx_doc(LTX_TEXT, [_ltx(10, 15)], info))
    last = md.rstrip("\n").split("\n\n")[-1]
    assert esc_md("X *bold* [y](z)") in last and esc_md("L_1 <b>") in last
    assert "javascript" not in md and "licence: L\\_1 \\<b\\>. All other" in last
    assert INLINE_MATH_CREDIT.startswith("*") and INLINE_MATH_CREDIT.endswith("*")


# sha256[:16] of render_markdown(d, insights=True / False) for each `_builder_docs()` document,
# produced by the renderer before PKG-116 (PKG-119 base)
PRE_PKG116_RENDER = [
    "f7b5f1fa6486ae98", "d0924d7e2137df43", "55743dabc978d107", "4b46b55242e8bbb5",
    "c0a3f82a73aab68b", "c0a3f82a73aab68b", "d581d0116a5d7be6", "d581d0116a5d7be6",
    "82c483febf301eaf", "82c483febf301eaf", "3c49738548e9ae1b", "3c49738548e9ae1b",
    "cf92c2e6556a9609", "cf92c2e6556a9609", "906ccc4e83799705", "906ccc4e83799705",
    "a0fc90e425ea6872", "a0fc90e425ea6872",
]


def test_documents_without_latex_render_unchanged_by_pkg116():
    """The builder documents have no `latex` annotation: their Markdown is byte-identical to
    the pre-PKG-116 renderer's (pinned hashes) and carries no credit line."""
    import hashlib
    got = []
    for d in _builder_docs():
        for ins in (True, False):
            md = render_markdown(d, insights=ins)
            assert CREDIT_HEAD not in md
            got.append(hashlib.sha256(md.encode()).hexdigest()[:16])
    assert got == PRE_PKG116_RENDER


@pytest.mark.parametrize("bad", ["y\\", " x ", "x ", "a$b", "a\nb", "a\rb", ""])
def test_unrenderable_latex_keeps_the_text(bad):
    """10b-5: a string that would break its own `$...$` span is not rendered, even with
    attribution; the range is a plain math annotation (text escaped as today, not opaque)."""
    anns = [_ltx(10, 15, bad), InlineAnn(start=12, end=13, kind="sup")]
    md = render_markdown(_ltx_doc(LTX_TEXT, anns, _info()))
    assert "$" not in md and CREDIT_HEAD not in md
    assert "for every x <sup>≤</sup> 3 we have y" in md
    assert apply_anns(LTX_TEXT, [_ltx(10, 15, bad)], set(), render_latex=True) == esc_md(LTX_TEXT)


def test_clean_latex_with_attribution_rendered_with_credit():
    md = render_markdown(_ltx_doc(LTX_TEXT, [_ltx(10, 15)], _info()))
    assert r"for every $x \le 3$ we have y" in md and md.count(CREDIT_HEAD) == 1
    # without render_latex (the default of apply_anns) no LaTeX is written
    assert apply_anns(LTX_TEXT, [_ltx(10, 15)], set()) == esc_md(LTX_TEXT)


def test_latex_renderable():
    from paperparse.render_md import latex_renderable
    assert latex_renderable("x") and latex_renderable(r"\alpha")
    for bad in (None, "", "y\\", " x", "x ", "a$b", "a\nb", "a\rb", "\\\\\\"):
        assert not latex_renderable(bad), bad
    # PKG-125d: `y\\` (a backslash that takes a backslash) is S0 by PKG-125b C7 (a), and the
    # renderer now refuses everything S0 refuses
    assert not latex_renderable("y\\\\")


def test_pkg125_backtick_latex_not_rendered():
    """PKG-125 C5: a backtick could open a Markdown code span that swallows the closing `$`;
    the renderer refuses the string itself (the range stays text, no credit line)."""
    from paperparse.render_md import latex_renderable
    assert not latex_renderable("x`") and not latex_renderable("`x") and not latex_renderable("a`b")
    assert latex_renderable("x")
    md = render_markdown(_ltx_doc(LTX_TEXT, [_ltx(10, 15, "x`")], _info()))
    assert "$" not in md and "`" not in md and CREDIT_HEAD not in md
    assert esc_md(LTX_TEXT) in md
    assert apply_anns(LTX_TEXT, [_ltx(10, 15, "x`")], set(), render_latex=True) == esc_md(LTX_TEXT)


def test_pkg125c_latex_renderable_specials():
    """PKG-125c C9: an `&`, `#` or `~` that no backslash took is refused by the renderer (the
    guard's raw scan); the escaped `\\&`, `\\#` stay renderable."""
    from paperparse.render_md import latex_renderable
    for bad in ("x&y", "x#y", "x~y", "x\\\\&y", "~", "a\\,b&"):
        assert not latex_renderable(bad), bad
    for ok in (r"x\&y", r"x\#y", r"x\,y", "x"):
        assert latex_renderable(ok), ok


@pytest.mark.parametrize("bad", ["x&y", "x#y", "x~y"])
def test_pkg125c_special_latex_not_rendered(bad):
    """PKG-125c C9: a stored string with a free `&`, `#` or `~` is not written with `$` (the
    range stays text, no credit line)."""
    md = render_markdown(_ltx_doc(LTX_TEXT, [_ltx(10, 15, bad)], _info()))
    assert "$" not in md and CREDIT_HEAD not in md
    assert esc_md(LTX_TEXT) in md
    assert apply_anns(LTX_TEXT, [_ltx(10, 15, bad)], set(), render_latex=True) == esc_md(LTX_TEXT)



def test_pkg125d_latex_renderable_is_s0_plus_braces():
    """PKG-125d: the renderer refuses everything the guard's S0 refuses (`shape_fails`, one
    predicate for both) and an unbalanced brace; reject-only, the range stays text."""
    from paperparse.inline_skeleton import braces_balanced, shape_fails
    from paperparse.render_md import latex_renderable
    for bad in ("3\\ %", "3\\\\,%", "x^^2", "x^2^3", "{x^2^3}", "x^2'", "x^{2"):
        assert not latex_renderable(bad), bad
    for ok in (r"3\%", "x'^2", "x^{2^3}"):
        assert latex_renderable(ok), ok
    import random
    rnd = random.Random(1251)
    alphabet = ["x", "2", "^", "_", "{", "}", "'", " ", "\\", "%", "&", "`", "$", "\n",
                r"\alpha", r"\mathrm", r"\,"]
    for _ in range(3000):
        s = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 8)))
        expect = ("$" not in s and "\n" not in s and "\r" not in s and braces_balanced(s)
                  and not shape_fails(s))
        assert latex_renderable(s) == expect, s


@pytest.mark.parametrize("bad", ["3\\ %", "3\\\\,%", "x^^2", "x^2^3", "{x^2^3}", "x^2'", "x^{2"])
def test_pkg125d_s0_latex_not_rendered(bad):
    """PKG-125d: a stored string of each kind is not written with `$` (the range stays text, no
    credit line, since it is the only LaTeX string of the document)."""
    md = render_markdown(_ltx_doc(LTX_TEXT, [_ltx(10, 15, bad)], _info()))
    assert "$" not in md and CREDIT_HEAD not in md
    assert esc_md(LTX_TEXT) in md
    assert apply_anns(LTX_TEXT, [_ltx(10, 15, bad)], set(), render_latex=True) == esc_md(LTX_TEXT)
