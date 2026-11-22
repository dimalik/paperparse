"""Rule-based block roles (packages 17 and 32, DESIGN §6.4, §20 P7, §30)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf
import pytest

from paperparse import cli, textnorm
from paperparse.config import Config
from paperparse.context import ParseContext
from paperparse.layout.rules import (
    caption_kind,
    footnote_score,
    furniture_key,
    heading_parts,
    in_graphic,
    is_page_number,
    is_reference_title,
    match_toc,
    math_share,
)
from paperparse.model import FLOW_ROLES, Block, Document
from paperparse.pdf.atoms import DocAtoms, ImageAtom, PageAtoms, RuleLine
from paperparse.pipeline import _new_document
from paperparse.stages import segment as segment_stage
from test_layout_columns import PB
from test_layout_regions import run_roles

REPO = Path(__file__).resolve().parent.parent


def blocks(ctx: ParseContext) -> list[Block]:
    assert ctx.doc is not None
    return ctx.doc.blocks


def by_text(ctx: ParseContext, text: str) -> list[Block]:
    """Blocks whose text equals `text`, or (for split paragraphs) that `text` contains.

    Raises AssertionError when no block matches.
    """
    text = " ".join(text.split())
    exact = [b for b in blocks(ctx) if b.text == text]
    found = exact or [b for b in blocks(ctx) if len(b.text) > 20 and b.text in text]
    if not found:
        raise AssertionError(f"no block for {text[:60]!r}")
    return found


def assert_roles(ctx: ParseContext, text: str, role: str) -> None:
    """Every block matching `text` has `role`, and together they cover all of `text`."""
    found = by_text(ctx, text)
    assert all(b.role == role for b in found), (text[:40], [b.role for b in found], role)
    joined = textnorm.squash("".join(b.text for b in found))
    assert textnorm.squash(text) in joined, f"matched blocks do not cover {text[:60]!r}"


PROTECTED = {"watermark", "page_number", "page_header", "page_footer", "figure_caption",
             "table_caption", "heading"}


def check_conf_policy(ctx: ParseContext) -> None:
    """DESIGN §20 P7: conf >= 0.9 only for the deterministic roles, else <= 0.6 / None."""
    for b in blocks(ctx):
        if b.role_conf is not None and b.role_conf >= 0.9:
            assert b.role in PROTECTED, (b.id, b.role, b.role_conf)
        else:
            assert b.role_conf is None or b.role_conf <= 0.6, (b.id, b.role, b.role_conf)
        if b.role == "equation":
            assert b.role_conf == 0.4
        if b.role_conf is None:
            assert b.role == "unknown"


@pytest.fixture(scope="module")
def two_col(synth_two_col):
    pdf, spec = synth_two_col
    return run_roles(pdf), spec


@pytest.fixture(scope="module")
def single(synth_single):
    pdf, spec = synth_single
    return run_roles(pdf), spec


@pytest.fixture(scope="module")
def att():
    path = REPO / "papers" / "attention.pdf"
    if not path.exists():
        pytest.skip("papers/attention.pdf is missing")
    return run_roles(path)


# ---------------------------------------------------------------- helpers

@pytest.mark.parametrize("text,expected", [
    ("Figure 1: A synthetic figure.", ("figure", "Figure 1", "1")),
    ("Fig. 3. Results on COCO", ("figure", "Figure 3", "3")),
    ("Fig. 3. Results", ("figure", "Figure 3", "3")),
    ("FIGURE 1: Overview", ("figure", "Figure 1", "1")),
    ("Figure 1.2: Results", ("figure", "Figure 1.2", "1.2")),
    ("Figure 4a. Left panel", ("figure", "Figure 4a", "4a")),
    ("Table 2: The Transformer achieves", ("table", "Table 2", "2")),
    ("Table A.1: Hyper-parameters", ("table", "Table A.1", "A.1")),
    ("Table A.1: Extra", ("table", "Table A.1", "A.1")),
    ("table 5: lower-case keyword", ("table", "Table 5", "5")),
    ("TABLE IV COMPARISON OF METHODS", ("table", "Table IV", "IV")),
    ("TABLE II", ("table", "Table II", "II")),
    ("Algorithm 1: Batch Normalizing Transform", ("algorithm", "Algorithm 1", "1")),
    ("Algorithm 2: Training", ("algorithm", "Algorithm 2", "2")),
    ("Listing 2. Training loop", ("algorithm", "Listing 2", "2")),
    ("Table 1 summarizes the results of three models", None),
    ("Table 2 shows that the model", None),
    ("Figure 3 illustrates", None),
    ("Figures 1 and 2 show", None),
    ("Figures show that", None),
    ("Tablets are", None),
    ("Table Comparison", None),
    ("TABLE COMPARISON", None),
    ("Figure 1:Results", None),
    ("In Table 3 rows (A), we vary", None),
])
def test_caption_kind(text, expected):
    assert caption_kind(text) == expected


@pytest.mark.parametrize("text,allow_letter,expected", [
    ("1 Introduction", False, ("1", "Introduction")),
    ("3.2.1 Scaled Dot-Product Attention", False, ("3.2.1", "Scaled Dot-Product Attention")),
    ("2.1. The Contrastive Learning Framework", False, ("2.1", "The Contrastive Learning Framework")),
    ("IV. EXPERIMENTS", False, ("IV", "EXPERIMENTS")),
    ("A.1 Proofs", False, ("A.1", "Proofs")),
    ("A Synthetic Two-Column Paper", False, None),
    ("A Additional Results", True, ("A", "Additional Results")),
    ("3.3 · 1018", False, None),
    ("41.29", False, None),
    ("Introduction", False, None),
])
def test_heading_parts(text, allow_letter, expected):
    assert heading_parts(text, allow_letter=allow_letter) == expected


def _blk(text: str, bbox=(300, 760, 310, 772), n_lines: int = 1) -> Block:
    from paperparse.model import FontSummary, Provenance
    return Block(id="p000-b000", page=0, bbox=bbox, text=text, raw_lines=[text] * n_lines,
                 line_ids=[f"p000-l{i:04d}" for i in range(n_lines)],
                 line_starts=[0] * n_lines,
                 font=FontSummary(name="Times", size=10.0, bold=False, italic=False),
                 provenance=Provenance(source="text_layer"))


def test_is_page_number():
    assert is_page_number(_blk("12"), 792)
    assert is_page_number(_blk("xii"), 792)
    assert is_page_number(_blk("Page 3 of 9"), 792)
    assert not is_page_number(_blk("12", bbox=(300, 400, 310, 412)), 792)  # mid-page
    assert not is_page_number(_blk("12 Results"), 792)


def test_furniture_key_and_reference_title():
    assert furniture_key("Published as a conference paper at ICLR 2021") == \
        furniture_key("Published as a conference paper at ICLR 2022")
    assert furniture_key("Page 4") == furniture_key("Page 17")
    assert is_reference_title("References") and is_reference_title("6 REFERENCES")
    assert is_reference_title("Bibliography") and not is_reference_title("Reference Point Methods")


def test_match_toc():
    toc = [(2, "Positional Encoding", 5), (1, "Why Self-Attention", 5)]
    assert match_toc(_blk("3.5 Positional Encoding"), toc) == toc[0]
    assert match_toc(_blk("Why Self-Attention"), toc) == toc[1]
    assert match_toc(_blk("Positional Encodings are used"), toc) is None
    assert match_toc(_blk("Positional Encoding", n_lines=4), toc) is None


def test_in_graphic_excludes_text_inside_figures():
    pa = PageAtoms(index=0, width=612, height=792, rotation=0, text_layer="native",
                   images=[ImageAtom(page=0, bbox=(100, 40, 500, 300), xref=1, width=1,
                                     height=1)])
    assert in_graphic(pa, (200, 50, 240, 56))
    assert not in_graphic(pa, (200, 20, 240, 30))


# ---------------------------------------------------------------- synthetic documents

def test_by_text_raises_on_missing_text(two_col):
    ctx, _ = two_col
    with pytest.raises(AssertionError):
        by_text(ctx, "text that is not in the document")


def test_synth_two_col_roles_match_spec(two_col):
    ctx, spec = two_col
    for text, role in spec.roles.items():
        assert_roles(ctx, text, role)


def test_synth_two_col_counts_and_levels(two_col):
    ctx, spec = two_col
    c = Counter(b.role for b in blocks(ctx))
    assert c["footnote"] == 2 and c["page_header"] == 2 and c["page_number"] == 2
    assert c["reference_entry"] >= 3 and c["unknown"] == 0
    cells = [b for b in blocks(ctx) if b.page == 1 and b.bbox[1] > 420 and b.bbox[0] >= 315
             and b.bbox[3] < 490 and b.role != "table_caption"]
    # no table candidates (figures/tables come from the VLM): cells are low-confidence
    # guesses that the VLM page-layout stage overrides (here: reference_entry, since the
    # table follows the References heading and the rules do not look at font sizes)
    assert len(cells) >= 4 and all((b.role_conf or 0) <= 0.6 for b in cells)
    heads = [(b.level, b.text) for b in blocks(ctx) if b.role == "heading"]
    assert heads == [(1, "Abstract"), (1, "1 Introduction"), (1, "2 Method"),
                     (1, "3 Results"), (1, "References")]


def test_synth_single_equation_guess_and_subheading(single):
    ctx, spec = single
    # the synthetic equation is set in a text font with few math glyphs: the rule
    # guess follows math_share alone (the VLM decides display equations)
    eq = by_text(ctx, "E = mc2 (1)")
    assert len(eq) == 1
    expect = "equation" if math_share(eq[0], ctx) >= 0.5 else "paragraph"
    assert eq[0].role == expect and eq[0].role_conf <= 0.6
    h2 = by_text(ctx, "1.1 Background")
    assert h2[0].role == "heading" and h2[0].level == 2
    for text, role in spec.roles.items():
        if role != "equation":
            assert_roles(ctx, text, role)


def test_role_source_conf_and_no_unknown(two_col, single):
    for ctx, _ in (two_col, single):
        for b in blocks(ctx):
            assert b.role != "unknown" and b.role_source == "rules"
            assert b.role_conf is not None and 0 < b.role_conf <= 1
            assert (b.level is not None) == (b.role == "heading")
        protected = [b for b in blocks(ctx)
                     if b.role in ("page_number", "page_header", "figure_caption",
                                   "table_caption")]
        assert protected and all(b.role_conf >= 0.9 for b in protected)
        check_conf_policy(ctx)


def test_conf_policy_attention(att):
    check_conf_policy(att)


def test_page_order_is_rule_order_filtered_to_flow(two_col):
    ctx, _ = two_col
    assert ctx.doc is not None
    for p, ids in ctx.rule_order.items():
        assert ctx.page_order[p] == [i for i in ids if ctx.doc.block(i).role in FLOW_ROLES]
    assert ctx.stage_methods["rule_roles"] == "rules"


def test_footnote_score_synth(two_col):
    ctx, _ = two_col
    fn = by_text(ctx, "1 This is the first footnote text.")[0]
    body = by_text(ctx, "2 Method")[0]
    assert footnote_score(fn, ctx) >= 0.9  # marker + short rule above
    assert footnote_score(body, ctx) == 0.0


def _footnote_page_ctx(rule_x: tuple[float, float]) -> ParseContext:
    """Two body columns; a small-font block (no marker) at the bottom of each column at
    the same height; one short rule above the blocks at `rule_x`."""
    pb = PB()
    pb.column(54, 297, 100, 40)
    pb.column(315, 558, 100, 40)
    pb.add(54, 610, "left small text without any marker " + "w" * 20, size=8, x1=297)
    pb.add(315, 610, "right small text without any marker " + "w" * 20, size=8, x1=558)
    page = pb.page()
    page.rules = [RuleLine(page=0, x0=rule_x[0], y0=596, x1=rule_x[1], y1=596, width=0.5,
                           horizontal=True)]
    ctx = ParseContext(pdf_path=Path("hand-built.pdf"), config=Config(use_llm=False), llm=None)
    ctx.atoms = DocAtoms(path="hand-built.pdf", sha256="0" * 64, pages=[page])
    ctx.doc = _new_document(ctx)
    segment_stage.run(ctx)
    return ctx


def test_footnote_separator_must_lie_in_the_block_column():
    ctx = _footnote_page_ctx((54, 120))         # short rule in the LEFT column
    left = [b for b in blocks(ctx) if b.text.startswith("left small")]
    right = [b for b in blocks(ctx) if b.text.startswith("right small")]
    assert len(left) == 1 and len(right) == 1
    assert left[0].column == 0 and right[0].column == 1
    assert footnote_score(right[0], ctx) == 0.0   # the left rule is not its separator
    assert footnote_score(left[0], ctx) >= 0.65   # ... but it is the left block's


# ---------------------------------------------------------------- inline math regression

TIRO, SYMB = pymupdf.Font("tiro"), pymupdf.Font("symb")
PROSE = ("Plain prose fills this column so that the body font and size are well defined "
         "for the rule stage")
HEAVY = [("so ", TIRO), ("α+β−γ·δ=θ⊗λ≤μ⊕ν", SYMB), (" and ", TIRO),
         ("π×ρ≈σ∗τ, φ∈Ω", SYMB), (" for all ", TIRO), ("χ,ψ", SYMB), (" we have", TIRO)]


def _runs(page, x, y, runs, size=10.0):
    tw = pymupdf.TextWriter(page.rect)
    pos = (x, y)
    for text, font in runs:
        tw.append(pos, text, font=font, fontsize=size)
        pos = tw.last_point
    tw.write_text(page)


@pytest.fixture(scope="module")
def math_doc(tmp_path_factory):
    """Times body text, a full-width 3-line paragraph with heavy Symbol-font inline math,
    and a centred numbered display equation."""
    path = tmp_path_factory.mktemp("math") / "math.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 100.0
    for _ in range(3):
        for _ in range(4):
            _runs(page, 72, y, [(PROSE, TIRO)])
            y += 12
        y += 8
    target = TIRO.text_length(PROSE, fontsize=10)
    line = list(HEAVY)
    while sum(f.text_length(t, fontsize=10) for t, f in line) < target - 25:
        line += [(" and ", TIRO), ("ξ⊕ζ", SYMB)]
    for _ in range(3):
        _runs(page, 72, y, line)
        y += 12
    y += 12
    _runs(page, 230, y, [("α+β=γ⊗δ", SYMB)])
    _runs(page, 420, y, [("(1)", TIRO)])
    y += 20
    for _ in range(4):
        _runs(page, 72, y, [(PROSE, TIRO)])
        y += 12
    doc.save(str(path))
    doc.close()
    return run_roles(path)


def test_heavy_inline_math_paragraph_is_a_low_conf_equation_guess(math_doc):
    heavy = [b for b in blocks(math_doc) if b.text.startswith("so α")]
    assert len(heavy) == 1
    b = heavy[0]
    # most chars are math and the block is short: the rule guesses equation with a low
    # confidence (no centring/width gates); the VLM decides
    assert math_share(b, math_doc) >= 0.5
    assert b.role == "equation" and b.role_conf == 0.4


def test_math_share_definition(math_doc):
    import inspect
    src = inspect.getsource(math_share)
    assert "family" not in src and "len(" not in src   # no font-family / token-length clause
    prose = [b for b in blocks(math_doc) if b.text.startswith("Plain prose")]
    assert prose and all(math_share(b, math_doc) == 0.0 for b in prose)


def test_symbol_font_display_equation(math_doc):
    eq = [b for b in blocks(math_doc) if b.text.startswith("α+β=γ")]
    assert len(eq) == 1 and eq[0].role == "equation" and eq[0].role_conf == 0.4
    prose = [b for b in blocks(math_doc) if b.text.startswith("Plain prose")]
    assert prose and all(b.role == "paragraph" for b in prose)
    assert all(math_share(b, math_doc) < 0.1 for b in prose)


# ---------------------------------------------------------------- attention.pdf

@pytest.mark.needs_paper
def test_attention_front_matter(att):
    title = [b for b in blocks(att) if b.role == "title"]
    assert [b.text for b in title] == ["Attention Is All You Need"]
    emails = ["avaswani@google.com", "noam@google.com", "nikip@google.com", "usz@google.com",
              "llion@google.com", "aidan@cs.toronto.edu", "lukaszkaiser@google.com",
              "illia.polosukhin@gmail.com"]
    for e in emails:
        holders = [b for b in blocks(att) if e in b.text]
        assert holders and all(b.role == "author_info" for b in holders), e
    stamp = [b for b in blocks(att) if b.text.startswith("arXiv:1706.03762")]
    assert len(stamp) == 1 and stamp[0].role == "watermark" and stamp[0].role_conf >= 0.9
    fns = [b for b in blocks(att) if b.page == 0 and b.role == "footnote"]
    assert sorted(b.text[0] for b in fns) == sorted("∗†‡")
    abstract = [b for b in blocks(att) if b.role == "abstract"]
    assert len(abstract) == 1 and abstract[0].text.startswith("The dominant sequence")


@pytest.mark.needs_paper
def test_attention_page_numbers(att):
    pages = {b.page for b in blocks(att) if b.role == "page_number"}
    assert len(pages) >= 13
    for b in blocks(att):
        if b.role == "page_number":
            assert b.text.strip() == str(b.page + 1)


@pytest.mark.needs_paper
def test_attention_toc_headings(att):
    assert att.atoms is not None
    toc = {textnorm.norm_match(t, "lenient"): lvl for lvl, t, _ in att.atoms.toc}
    matched = 0
    for b in blocks(att):
        if b.role != "heading":
            continue
        hp = heading_parts(b.text)
        if hp and textnorm.norm_match(hp[1], "lenient") in toc:
            matched += 1
            assert b.level == toc[textnorm.norm_match(hp[1], "lenient")]
            assert b.level == len(hp[0].split("."))
            assert b.role_conf >= 0.9
    assert matched >= 20
    # the figure label with a TOC title is not the heading
    label = [b for b in blocks(att) if b.text == "Scaled Dot-Product Attention"]
    assert label and label[0].role != "heading"


@pytest.mark.needs_paper
def test_attention_reference_section(att):
    assert att.doc is not None
    order = [att.doc.block(i) for p in sorted(att.rule_order) for i in att.rule_order[p]]
    start = next(i for i, b in enumerate(order) if b.text == "References")
    assert order[start].role == "heading"
    nxt = [i for i in range(start + 1, len(order)) if order[i].role == "heading"]
    end = nxt[0] if nxt else len(order)
    refs = [b for b in order[start + 1:end] if b.role == "reference_entry"]
    labels = {m.group(1) for b in refs if (m := re.match(r"\[(\d+)\]", b.text))}
    assert len(labels) == 40
    pages = {b.page for b in refs if b.text.startswith("[")}
    assert all(b.role == "reference_entry" for b in order[start + 1:end]
               if b.page in pages and b.role not in ("page_number",))
    # the unnumbered appendix heading after the bibliography is left to the VLM:
    # whatever the rules guess there is overridable (conf < 0.9)
    appendix = next(b for b in order if b.text == "Attention Visualizations")
    assert appendix.role_conf is not None and appendix.role_conf < 0.9


@pytest.mark.needs_paper
def test_attention_captions_and_figure_text(att):
    caps = {b.text.split(":")[0]: b.role for b in blocks(att)
            if re.match(r"(Table|Figure) \d+:", b.text)}
    assert caps == {**{f"Table {i}": "table_caption" for i in range(1, 5)},
                    **{f"Figure {i}": "figure_caption" for i in range(1, 6)}}
    # rotated text that is not a stamp gets no rule role (left to the VLM)
    rotated = [b for b in blocks(att) if b.page >= 12 and b.text in ("<pad>", "<EOS>")]
    assert rotated and all(b.role == "unknown" and b.role_conf is None for b in rotated)
    assert sum(b.role == "watermark" for b in blocks(att)) == 1


@pytest.mark.needs_paper
def test_attention_cli_flow_text(attention_pdf, tmp_path):
    out = tmp_path / "a.json"
    assert cli.main(["parse", str(attention_pdf), "-o", str(out), "--no-llm", "--quiet"]) == 0
    doc = Document.from_json(out)
    flow = doc.flow_text()
    assert "arXiv:1706.03762" not in flow
    numbers = [b for b in doc.blocks if b.role == "page_number"]
    assert len({b.page for b in numbers}) >= 13 and all(b.order is None for b in numbers)
    assert all(b.role_source == "rules" for b in doc.blocks)
    # only rotated non-stamp text stays unknown, and it is never part of the flow
    assert all(b.role_conf is None and b.order is None
               for b in doc.blocks if b.role == "unknown")
    assert not any(d.severity == "error" for d in doc.diagnostics)


# ---------------------------------------------------------------- source-level guards

LAYOUT_SOURCES = ["layout/columns.py", "layout/segments.py", "layout/rules.py",
                  "layout/regions.py", "stages/segment.py"]
SRC = REPO / "src" / "paperparse"


def test_no_module_level_numeric_constants():
    pat = re.compile(r"^[A-Z][A-Z_0-9]* *= *-?[0-9]", re.M)
    for rel in LAYOUT_SOURCES:
        assert not pat.findall((SRC / rel).read_text(encoding="utf-8")), rel


def test_no_ctx_dict_access_in_layout():
    for path in (SRC / "layout").glob("*.py"):
        assert "__dict__" not in path.read_text(encoding="utf-8"), path.name
