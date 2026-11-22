"""Block segmentation and rule reading order (package 16, DESIGN §6.2, §6.3)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pytest

from paperparse import cli, textnorm
from paperparse.config import Config, LayoutConfig
from paperparse.context import ParseContext
from paperparse.layout.columns import detect_zones
from paperparse.layout.segments import segment_groups, segment_page
from paperparse.model import Block, Document
from paperparse.pdf.atoms import ImageAtom, PageAtoms
from paperparse.pipeline import _new_document, parse
from paperparse.stages import extract as extract_stage
from paperparse.stages import segment as segment_stage
from test_layout_columns import FILLER, PB, mk_line

REPO = Path(__file__).resolve().parent.parent
BERT = REPO / "papers" / "devlin2019-bert" / "arxiv.pdf"
ID_RE = re.compile(r"^p(\d{3})-b(\d{3})$")


def run_segment(pdf: Path, config: Config | None = None) -> ParseContext:
    ctx = ParseContext(pdf_path=Path(pdf), config=config or Config(use_llm=False), llm=None)
    extract_stage.run(ctx)
    assert ctx.atoms is not None
    ctx.lexicon = textnorm.build_lexicon(ln.text for p in ctx.atoms.pages for ln in p.lines)
    ctx.doc = _new_document(ctx)
    segment_stage.run(ctx)
    return ctx


def ordered(ctx: ParseContext) -> list[Block]:
    assert ctx.doc is not None
    return [ctx.doc.block(bid) for p in sorted(ctx.rule_order) for bid in ctx.rule_order[p]]


def block_with(blocks: list[Block], needle: str) -> int:
    needle = " ".join(needle.split())
    hits = [i for i, b in enumerate(blocks) if needle in " ".join(b.text.split())]
    assert hits, needle
    return hits[0]


def line_page(line_id: str) -> int:
    return int(line_id[1:4])


@pytest.fixture(scope="module")
def two(synth_two_col):
    path, spec = synth_two_col
    return run_segment(path), spec


@pytest.fixture(scope="module")
def single(synth_single):
    path, spec = synth_single
    return run_segment(path), spec


ATTENTION = REPO / "papers" / "attention.pdf"


@pytest.fixture(scope="module")
def att():
    if not ATTENTION.exists():
        pytest.skip("papers/attention.pdf is missing")
    t = time.perf_counter()
    ctx = run_segment(ATTENTION)
    return ctx, time.perf_counter() - t


def check_structure(ctx: ParseContext) -> None:
    assert ctx.atoms is not None and ctx.doc is not None
    atom_ids = sorted(ln.id for p in ctx.atoms.pages for ln in p.lines)
    block_ids = [lid for b in ctx.doc.blocks for lid in b.line_ids]
    assert sorted(block_ids) == atom_ids                  # every line in exactly one block
    for p in ctx.atoms.pages:
        ids = ctx.rule_order[p.index]
        assert [int(ID_RE.match(i).group(2)) for i in ids] == list(range(len(ids)))
        assert all(int(ID_RE.match(i).group(1)) == p.index for i in ids)
    assert [b.id for b in ctx.doc.blocks] == [i for p in sorted(ctx.rule_order)
                                              for i in ctx.rule_order[p]]
    for b in ctx.doc.blocks:
        assert all(line_page(lid) == b.page for lid in b.line_ids)


# ---------------------------------------------------------------- synthetic two-column

def test_two_col_structure_and_stage_outputs(two):
    ctx, _ = two
    check_structure(ctx)
    assert ctx.stage_methods["segment"] == "rules"
    assert all(p.zones for p in ctx.doc.pages)


def test_two_col_flow_order(two):
    ctx, spec = two
    skip = set(spec.furniture) | {spec.figure_caption, spec.table_caption}
    skip |= {r for r, role in spec.roles.items() if role == "footnote"}
    cells = {c for row in spec.table_grid for c in row}
    blocks = [b for b in ordered(ctx)
              if b.text not in skip and not set(b.text.split()) <= cells]
    pos = [block_with(blocks, item[:40]) for item in spec.flow]
    assert all(a < b for a, b in zip(pos, pos[1:])), list(zip(spec.flow, pos))


def test_two_col_cross_column_pairs(two):
    ctx, spec = two
    blocks = ordered(ctx)
    for first, second in spec.cross_column_pairs:
        a = block_with(blocks, first)
        b = block_with(blocks, second)
        assert a < b
        assert blocks[a].column == 0 and blocks[b].column == 1   # stay separate blocks


def test_two_col_headings_alone(two):
    ctx, spec = two
    texts = [b.text for b in ctx.doc.blocks]
    for _, num, title in spec.headings:
        heading = f"{num} {title}".strip()
        assert heading in texts, heading


def test_two_col_footnotes_and_captions_own_blocks(two):
    ctx, spec = two
    texts = [b.text for b in ctx.doc.blocks]
    for fn in spec.footnotes:
        assert f"{fn['marker']} {fn['text']}" in texts
    assert spec.figure_caption in texts
    assert spec.table_caption in texts


def test_two_col_blocks_never_span_columns(two):
    ctx, _ = two
    for b in ctx.doc.blocks:
        zones = ctx.doc.pages[b.page].zones
        lines = [ctx.line(lid) for lid in b.line_ids]
        for z in zones:
            if len(z.columns) < 2:
                continue
            cols = set()
            for ln in lines:
                yc = (ln.bbox[1] + ln.bbox[3]) / 2
                if z.bbox[1] <= yc <= z.bbox[3]:
                    xc = (ln.bbox[0] + ln.bbox[2]) / 2
                    cols.add(xc > (z.columns[0][2] + z.columns[1][0]) / 2)
            assert len(cols) <= 1, b.text


def test_two_col_table_cells_not_mixed_with_paragraphs(two):
    ctx, spec = two
    cells = {c for row in spec.table_grid for c in row}
    for b in ctx.doc.blocks:
        kinds = {ln in cells for ln in (s.strip() for s in b.raw_lines)}
        assert len(kinds) == 1, b.raw_lines


def test_two_col_intro_paragraphs_split(two):
    ctx, spec = two
    blocks = ordered(ctx)
    a = block_with(blocks, "Parsing academic papers")
    b = block_with(blocks, "The design of the test document")
    c = block_with(blocks, "Because the layout is fixed")
    assert a < b < c
    assert blocks[b].text.startswith("The design") and blocks[c].text.startswith("Because")


def test_two_col_columns_set(two):
    ctx, _ = two
    page0 = [b for b in ordered(ctx) if b.page == 0]
    method = next(b for b in page0 if b.text == "2 Method")
    intro = next(b for b in page0 if b.text == "1 Introduction")
    assert intro.column == 0 and method.column == 1
    assert next(b for b in page0 if b.text.startswith("A Synthetic")).column == 0
    assert all(b.column is None for b in ctx.doc.blocks if b.text.startswith("Synthetic Conf"))


# ---------------------------------------------------------------- synthetic single column

def test_single_structure_and_order(single):
    ctx, spec = single
    check_structure(ctx)
    assert all(len(z.columns) == 1 for p in ctx.doc.pages for z in p.zones)
    blocks = [b for b in ordered(ctx) if b.text not in spec.furniture
              and spec.roles.get(b.text) != "footnote"]
    pos = [block_with(blocks, item[:40]) for item in spec.flow]
    assert all(a < b for a, b in zip(pos, pos[1:]))


def test_single_headings_equation_footnote(single):
    ctx, spec = single
    texts = [b.text for b in ctx.doc.blocks]
    assert "1 Introduction" in texts and "1.1 Background" in texts
    eq = next(r for r, role in spec.roles.items() if role == "equation")
    assert eq in texts                       # display equation + its number, own block
    fn = next(r for r, role in spec.roles.items() if role == "footnote")
    assert fn in texts


# ---------------------------------------------------------------- unit: break rules

def page_groups(pb: PB, **kw) -> list[list[str]]:
    page = pb.page()
    for k, v in kw.items():
        setattr(page, k, v)
    zones = detect_zones(page, 10.0)
    return [[ln.text for ln in g] for g in segment_page(page, zones, 10.0)]


def test_hanging_references_stay_entries():
    pb = PB()
    y = 100.0
    entries = [3, 2, 2, 4, 2]
    for k, n in enumerate(entries):
        for i in range(n):
            x = 72.0 if i == 0 else 82.0
            pb.add(x, y, f"entry{k} line{i} " + "w" * 60, x1=540)
            y += 12.0
    groups = page_groups(pb)
    assert len(groups) == len(entries)
    for k, (g, n) in enumerate(zip(groups, entries)):
        assert len(g) == n and all(t.startswith(f"entry{k} ") for t in g)


def test_paragraph_indent_breaks_and_heading_size_breaks():
    pb = PB()
    pb.add(72, 90, "2 Heading", size=12, bold=True)
    for i in range(4):
        pb.add(72 + (12 if i == 0 else 0), 108 + 12 * i, f"para1 {i} " + "w" * 70, x1=540)
    for i in range(3):
        pb.add(72 + (12 if i == 0 else 0), 156 + 12 * i, f"para2 {i} " + "w" * 70, x1=540)
    groups = page_groups(pb)
    assert [g[0].split()[0] for g in groups] == ["2", "para1", "para2"]
    assert [len(g) for g in groups] == [1, 4, 3]


def test_rule_line_and_bullets_break():
    from paperparse.pdf.atoms import RuleLine
    pb = PB()
    for i in range(3):
        pb.add(72, 100 + 12 * i, f"body {i} " + "w" * 70, x1=540)
    pb.add(72, 136, "• first item " + "w" * 60, x1=540)
    pb.add(82, 148, "continued item text " + "w" * 50, x1=540)
    pb.add(72, 160, "• second item " + "w" * 60, x1=540)
    pb.add(72, 190, "1 A footnote that sits below a short rule", size=8, x1=300)
    rules = [RuleLine(page=0, x0=72, y0=180, x1=120, y1=180, width=0.5, horizontal=True)]
    groups = page_groups(pb, rules=rules)
    assert [g[0].split()[0] for g in groups] == ["body", "•", "•", "1"]
    assert [len(g) for g in groups] == [3, 2, 1, 1]


def test_wide_gap_rows_are_cells_and_equation_number_stays():
    pb = PB()
    for i in range(3):
        pb.add(72, 100 + 12 * i, f"text {i} " + "w" * 70, x1=540)
    pb.add(250, 150, "y = f(x)", x1=300)
    pb.add(510, 150, "(3)", x1=525)
    for r in range(3):       # a 3-column table
        for c, x in enumerate((100, 250, 400)):
            pb.add(x, 190 + 12 * r, f"c{r}{c}", x1=x + 20)
    groups = page_groups(pb)
    assert ["y = f(x)", "(3)"] in groups
    assert ["c00", "c10", "c20"] in groups and ["c02", "c12", "c22"] in groups
    for g in groups:
        assert not (any(t.startswith("text") for t in g) and any(t.startswith("c") for t in g))


def test_rotated_lines_last_and_margins_first():
    pb = PB()
    pb.add(250, 36, "Running Header", size=8, x1=350)
    for i in range(5):
        pb.add(72, 100 + 12 * i, f"body {i} " + "w" * 70, x1=540)
    pb.add(300, 770, "3", x1=306)
    pb.add(20, 400, "arXiv:1234.5678v1 [cs.CL]", size=20, direction=(0.0, -1.0))
    page = pb.page()
    zones = detect_zones(page, 10.0)
    groups = segment_groups(page, zones, 10.0)
    assert [g.lines[0].text.split()[0] for g in groups] == ["Running", "body", "3", "arXiv:1234.5678v1"]
    assert groups[0].column is None and groups[1].column == 0 and groups[-1].column is None


def test_no_text_layer_page_has_no_blocks(synth_two_col, monkeypatch):
    path, _ = synth_two_col
    real = extract_stage.extract

    def fake(p):
        atoms = real(p)
        atoms.pages[1].text_layer = "none"
        return atoms

    monkeypatch.setattr(extract_stage, "extract", fake)
    ctx = run_segment(path)
    assert ctx.rule_order[1] == [] and ctx.doc.pages[1].zones == []
    assert all(b.page == 0 for b in ctx.doc.blocks)


def test_spanning_hints_threshold(synth_two_col):
    page = PageAtoms(index=0, width=612, height=792, rotation=0, text_layer="native")
    pb = PB()
    pb.column(54, 297, 100, 10)
    pb.column(315, 558, 100, 10)
    page.lines = pb.lines
    page.images = [ImageAtom(0, (100, 300, 500, 400), 1, 10, 10),   # 400 / 504 > 60%
                   ImageAtom(0, (100, 450, 300, 500), 2, 10, 10),   # narrow
                   ImageAtom(0, (0, 0, 612, 792), 3, 10, 10)]       # page background
    assert segment_stage.spanning_hints(page, 10.0) == [(100, 300, 500, 400)]


def test_upper_case_caption_below_prose_starts_block():
    # same font, size and leading as the prose above: only the caption start breaks
    pb = PB()
    for i in range(3):
        pb.add(72, 100 + 12 * i, f"prose {i} " + "w" * 70, x1=540)
    pb.add(72, 136, "FIGURE 2: Overview of the system " + "w" * 40, x1=540)
    pb.add(72, 148, "caption continues here " + "w" * 50, x1=540)
    groups = page_groups(pb)
    assert [g[0].split()[0] for g in groups] == ["prose", "FIGURE"]
    assert [len(g) for g in groups] == [3, 2]
    # an all-caps label without a delimiter ("TABLE IV COMPARISON") also starts a block
    pb = PB()
    for i in range(3):
        pb.add(72, 100 + 12 * i, f"prose {i} " + "w" * 70, x1=540)
    pb.add(72, 136, "TABLE IV COMPARISON OF METHODS " + "W" * 40, x1=540)
    assert [g[0].split()[0] for g in page_groups(pb)] == ["prose", "TABLE"]


def _n_blocks(path: Path, **knobs) -> int:
    ctx = run_segment(path, Config(use_llm=False, layout=LayoutConfig(**knobs)))
    assert ctx.doc is not None
    return len(ctx.doc.blocks)


def test_paragraph_gap_knob_changes_segmentation(synth_two_col, synth_single):
    # thresholds are read from ctx.config.layout: a very large paragraph-gap knob
    # merges gap-separated blocks; a negative one breaks at every line pitch.  (On
    # synth_single every block boundary also has a size/bold/indent cue, so only the
    # second direction is visible there.)
    two, single = synth_two_col[0], synth_single[0]
    assert _n_blocks(two, gap_k=100.0) < _n_blocks(two)
    assert _n_blocks(single, gap_k=-0.5) > _n_blocks(single)


SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "segment_snapshot.json"


@pytest.fixture
def default_quad_corrections():
    """Importing pymupdf4llm (bench baselines) globally sets
    `pymupdf.TOOLS.unset_quad_corrections(True)`, which moves line boxes; the snapshot
    was recorded with pymupdf's default, so pin it for the test and restore it after."""
    import pymupdf

    before = bool(pymupdf.TOOLS.unset_quad_corrections())
    pymupdf.TOOLS.unset_quad_corrections(False)
    yield
    pymupdf.TOOLS.unset_quad_corrections(before)


@pytest.mark.parametrize("name", ["synth_two_col", "synth_single", "attention"])
def test_segmentation_snapshot(name, request, default_quad_corrections):
    """Block ids and line ids recorded before PKG-32; config lifting must not move them."""
    if name == "attention":
        if not ATTENTION.exists():
            pytest.skip("papers/attention.pdf is missing")
        path = ATTENTION
    else:
        path, _ = request.getfixturevalue(name)
    ctx = run_segment(path)
    got = {b.id: b.line_ids for b in ctx.doc.blocks}
    assert got == json.loads(SNAPSHOT.read_text(encoding="utf-8"))[name]


# ---------------------------------------------------------------- real PDFs

@pytest.mark.needs_paper
def test_attention_structure_and_speed(att):
    ctx, secs = att
    check_structure(ctx)
    assert secs < 3.0
    assert all(len(z.columns) == 1 for p in ctx.doc.pages for z in p.zones)
    head = [b for b in ctx.doc.blocks if "Scaled Dot-Product Attention" in b.text
            and "3.2.1" in b.text]
    assert head and len(head[0].line_ids) <= 2


@pytest.mark.needs_paper
def test_deterministic(attention_pdf, att):
    ctx, _ = att
    again = run_segment(attention_pdf)
    assert [b.model_dump() for b in again.doc.blocks] == [b.model_dump() for b in ctx.doc.blocks]
    assert again.rule_order == ctx.rule_order


@pytest.mark.skipif(not BERT.exists(), reason="papers/devlin2019-bert/arxiv.pdf missing")
def test_bert_column_order():
    ctx = run_segment(BERT)
    check_structure(ctx)
    pages = ctx.doc.pages
    multi = sum(1 for p in pages if any(len(z.columns) == 2 for z in p.zones))
    assert multi >= 0.8 * len(pages)
    blocks = [ctx.doc.block(b) for b in ctx.rule_order[1]]
    p1 = ctx.doc.pages[1]
    for zi, z in enumerate(p1.zones):
        if len(z.columns) != 2:
            continue
        idx = [i for i, b in enumerate(blocks)
               if z.bbox[1] <= (b.bbox[1] + b.bbox[3]) / 2 <= z.bbox[3]]
        c0 = [i for i in idx if blocks[i].column == 0]
        c1 = [i for i in idx if blocks[i].column == 1]
        assert c0 and c1 and max(c0) < min(c1)


@pytest.mark.needs_paper
def test_cli_parse_three_pdfs(synth_two_col, synth_single, attention_pdf, tmp_path):
    for i, pdf in enumerate([synth_two_col[0], synth_single[0], attention_pdf]):
        out = tmp_path / f"o{i}.json"
        assert cli.main(["parse", str(pdf), "-o", str(out), "--no-llm", "--quiet"]) == 0
        doc = Document.from_json(out)
        assert doc.pipeline.stage_methods["segment"] == "rules"
        assert all(p.zones for p in doc.pages)
        errors = [d for d in doc.diagnostics if d.severity == "error"]
        assert errors == [], errors[:3]


def test_parse_api_fills_zones(synth_single):
    doc = parse(synth_single[0], Config(use_llm=False), llm=None)
    assert doc.pages[0].zones and all(b.column == 0 for b in doc.blocks
                                      if b.text != "1")


# ---------------------------------------------------------------- feature switches (PKG-55)
# Each feature removed by PKG-36 is behind one LayoutConfig boolean (default on =
# pre-prune behaviour).  Defaults must reproduce the pre-prune snapshot; all six off must
# reproduce the post-prune snapshot (copied from the PKG-36 code, not regenerated).

SWITCHES = ("seg_hanging_indent", "seg_label_merge", "seg_eqnum_attach", "seg_cell_lanes",
            "zone_absorb_tails", "zone_slab_refine")
ALL_OFF = {k: False for k in SWITCHES}
SNAPSHOT_PRUNED = SNAPSHOT.parent / "segment_snapshot_pruned.json"
# smallest switch sets that make the known-defect tests pass (found by search over all
# subsets): with only seg_label_merge off, the "Model" cells stack into lanes
MODEL_ROWS_OFF = {"seg_label_merge": False, "seg_cell_lanes": False}
FULL_WIDTH_OFF = {"zone_absorb_tails": False}


def layout_cfg(**switches) -> LayoutConfig:
    return LayoutConfig(**switches)


def groups_cfg(pb: PB, cfg: LayoutConfig, **kw) -> list[list[str]]:
    page = pb.page()
    for k, v in kw.items():
        setattr(page, k, v)
    zones = detect_zones(page, 10.0, cfg=cfg)
    return [[ln.text for ln in g] for g in segment_page(page, zones, 10.0, cfg)]


def test_switch_defaults_are_on():
    c = LayoutConfig()
    assert all(getattr(c, k) is True for k in SWITCHES)


@pytest.mark.parametrize("name", ["synth_two_col", "synth_single", "attention"])
def test_segmentation_all_switches_off_is_post_prune(name, request, default_quad_corrections):
    if name == "attention":
        if not ATTENTION.exists():
            pytest.skip("papers/attention.pdf is missing")
        path = ATTENTION
    else:
        path, _ = request.getfixturevalue(name)
    ctx = run_segment(path, Config(use_llm=False, layout=layout_cfg(**ALL_OFF)))
    got = {b.id: b.line_ids for b in ctx.doc.blocks}
    assert got == json.loads(SNAPSHOT_PRUNED.read_text(encoding="utf-8"))[name]


# --- known defects of the restored features (reviews/2026-11-16-223210-codex-layout.md)

def _model_rows_page() -> PB:
    pb = PB()
    for i in range(2):
        pb.add(72, 100 + 12 * i, f"text {i} " + "w" * 70, x1=540)
    for r, name in enumerate(["Model A", "Model B", "Model C"]):
        pb.add(72, 140 + 12 * r, name, x1=110)
        pb.add(160, 140 + 12 * r, f"a long description of model {r} " + "w" * 40, x1=540)
    return pb


def _check_model_cells(groups: list[list[str]]) -> None:
    # a two-cluster row with a short first cluster is not a "label + text" line: the
    # clusters stay separate groups, and consecutive such rows never form a paragraph
    assert groups[0] == [f"text {i} " + "w" * 70 for i in range(2)]
    rest = groups[1:]
    assert len(rest) == 6 and all(len(g) == 1 for g in rest)
    assert [g[0] for g in rest[::2]] == ["Model A", "Model B", "Model C"]
    assert all(g[0].startswith("a long description") for g in rest[1::2])


@pytest.mark.xfail(strict=True, reason="Codex finding 4: label merge (seg_label_merge)")
def test_model_name_and_description_cells_stay_separate_default():
    _check_model_cells(groups_cfg(_model_rows_page(), layout_cfg()))


def test_model_name_and_description_cells_stay_separate_switched_off():
    _check_model_cells(groups_cfg(_model_rows_page(), layout_cfg(**MODEL_ROWS_OFF)))


def _full_width_then_columns(cfg: LayoutConfig) -> None:
    # full-width text followed immediately by two columns of the same size and leading:
    # the column lines stay in a two-column zone (nothing absorbs them into the band)
    pb = PB()
    for i in range(4):
        pb.add(54, 100 + 12 * i, FILLER, x1=558)
    pb.column(54, 297, 148, 20)
    pb.column(315, 558, 148, 20)
    page = pb.page()
    zones = detect_zones(page, 10.0, cfg=cfg)
    assert [len(z.columns) for z in zones] == [1, 2]
    assert zones[0].bbox[3] < 148 - 7.5 + 1          # the band ends with the 4th line
    groups = segment_groups(page, zones, 10.0, cfg)
    full = [g for g in groups if g.zone == 0]
    assert [ln.text for g in full for ln in g.lines] == [FILLER] * 4
    for g in groups:
        if g.zone == 1:
            assert g.column in (0, 1)
            xs = {ln.bbox[0] for ln in g.lines}
            assert xs <= {54.0} or xs <= {315.0}     # never both columns


@pytest.mark.xfail(strict=True, reason="Codex finding 3: tail absorption (zone_absorb_tails)")
def test_full_width_paragraph_then_two_columns_not_absorbed():
    _full_width_then_columns(layout_cfg())


def test_full_width_paragraph_then_two_columns_not_absorbed_switched_off():
    _full_width_then_columns(layout_cfg(**FULL_WIDTH_OFF))


# --- every switch is live: one hand-built page whose block list differs on vs off

def _hanging_page() -> PB:
    pb = PB()
    y = 100.0
    for k, n in enumerate([3, 2, 2, 4, 2]):
        for i in range(n):
            pb.add(72.0 if i == 0 else 82.0, y, f"entry{k} line{i} " + "w" * 60, x1=540)
            y += 12.0
    return pb


def _eqnum_page() -> PB:
    pb = PB()
    for i in range(3):
        pb.add(72, 100 + 12 * i, f"text {i} " + "w" * 70, x1=540)
    pb.add(250, 150, "y = f(x)", x1=300)
    pb.add(510, 150, "(3)", x1=525)
    pb.add(72, 180, "after " + "w" * 70, x1=540)
    return pb


def _table_page() -> PB:
    pb = PB()
    for i in range(3):
        pb.add(72, 100 + 12 * i, f"text {i} " + "w" * 70, x1=540)
    for r in range(3):
        for c, x in enumerate((100, 250, 400)):
            pb.add(x, 190 + 12 * r, f"c{r}{c}", x1=x + 20)
    return pb


def _caption_tail_page() -> PB:
    pb = PB()
    pb.column(54, 297, 80, 12)
    pb.column(315, 558, 80, 12)
    pb.add(54, 360, FILLER, x1=558, size=9)
    pb.add(54, 371, FILLER, x1=558, size=9)
    pb.add(54, 382, "end of caption.", size=9, x1=120)
    pb.column(54, 297, 420, 12)
    pb.column(315, 558, 420, 12)
    return pb


def _slab_page() -> PB:
    # many full-width lines hide the page gutter; below a white gap, two columns
    pb = PB()
    for i in range(20):
        pb.add(54, 80 + 12 * i, FILLER, x1=558)
    pb.column(54, 297, 340, 6)
    pb.column(315, 558, 340, 6)
    return pb


LIVE = [
    ("seg_hanging_indent", _hanging_page, {}),
    ("seg_label_merge", _model_rows_page, {}),
    ("seg_eqnum_attach", _eqnum_page, {}),
    ("seg_cell_lanes", _table_page, {}),
    ("zone_absorb_tails", _caption_tail_page, {"hints": [(100.0, 230.0, 500.0, 345.0)]}),
    ("zone_slab_refine", _slab_page, {}),
]


@pytest.mark.parametrize("switch,build,extra", LIVE, ids=[s for s, _, _ in LIVE])
def test_switch_is_live(switch, build, extra):
    def run(cfg: LayoutConfig) -> list[list[str]]:
        page = build().page()
        zones = detect_zones(page, 10.0, extra.get("hints", ()), cfg=cfg)
        return [[ln.text for ln in g] for g in segment_page(page, zones, 10.0, cfg)]

    on, off = run(layout_cfg()), run(layout_cfg(**{switch: False}))
    assert on != off


# --- under-segmentation guards hold for the default and for all switches off

@pytest.fixture(scope="module", params=["default", "all_off"])
def two_cfg(request, synth_two_col):
    path, spec = synth_two_col
    cfg = Config(use_llm=False, layout=layout_cfg(**({} if request.param == "default" else ALL_OFF)))
    return run_segment(path, cfg), spec


def test_guard_heading_never_with_body_text(two_cfg):
    ctx, spec = two_cfg
    texts = [b.text for b in ctx.doc.blocks]
    for _, num, title in spec.headings:
        heading = f"{num} {title}".strip()
        assert heading in texts, heading


def test_guard_footnote_never_with_body_text(two_cfg):
    ctx, spec = two_cfg
    for fn in spec.footnotes:
        full = f"{fn['marker']} {fn['text']}"
        holder = [b for b in ctx.doc.blocks if fn["text"][:30] in " ".join(b.text.split())]
        assert holder, full
        for b in holder:
            assert " ".join(b.text.split()) in " ".join(full.split()), b.text


def test_guard_no_block_spans_two_columns(two_cfg):
    test_two_col_blocks_never_span_columns(two_cfg)
