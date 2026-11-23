"""Verification invariants I1–I8, quality summary, verify stage and CLI (package 08)."""

from __future__ import annotations

import json
import time
from collections import Counter

import pytest

from paperparse import cli, textnorm
from paperparse.config import Config
from paperparse.model import (
    Author,
    Block,
    Cell,
    CitationMention,
    Claim,
    Document,
    Equation,
    Evidence,
    Figure,
    Footnote,
    Insights,
    InlineAnn,
    RefFields,
    Reference,
    Section,
    Site,
    Table,
    XRef,
)
from paperparse.pdf.atoms import DocAtoms
from paperparse.pdf.extract import extract
from paperparse.pipeline import parse
from paperparse.verify import quality_summary, verify

NO_LLM = Config(use_llm=False)

SUMMARY_KEYS = {
    "n_blocks", "role_counts", "role_disagreement_share", "table_cells_total",
    "table_cells_ungrounded", "tables_inconsistent", "derived_text_errors",
    "equations_unvalidated", "citations_unresolved", "references_ungrounded",
    "pages_layout_rules", "pages_text_layer_not_native", "n_error", "n_warn",
}


# ---------------------------------------------------------------- fixtures / helpers

@pytest.fixture(scope="module")
def synth_base(synth_two_col) -> tuple[Document, DocAtoms, set[str]]:
    pdf, _ = synth_two_col
    doc = parse(pdf, NO_LLM)
    # the hand-built fixtures below define their own sections: drop the flow stage's
    doc.sections = []
    doc.references = []  # likewise for the references stage's ref-001…
    doc.citations, doc.xrefs, doc.links, doc.resources = [], [], [], []  # and citations'
    for b in doc.blocks:
        b.section_id = None
        b.anns = [a for a in b.anns if a.kind not in ("cite", "xref", "link")]
    atoms = extract(pdf)
    lex = textnorm.build_lexicon(ln.text for p in atoms.pages for ln in p.lines)
    return doc, atoms, lex


@pytest.fixture
def base(synth_base):
    doc, atoms, lex = synth_base
    return doc.model_copy(deep=True), atoms, lex


def problems(diags) -> Counter[str]:
    return Counter(d.code for d in diags if d.severity != "info")


def rejoin(b: Block, lex: set[str]) -> None:
    """Keep a mutated block self-consistent (text/line_starts/dehyph from raw_lines)."""
    jr = textnorm.join_lines(b.raw_lines, lex)
    b.text, b.line_starts, b.dehyph = jr.text, jr.line_starts, jr.dehyph


def multi_line_block(doc: Document) -> Block:
    return next(b for b in doc.blocks if len(b.line_ids) >= 3)


def cit(b: Block, start: int, end: int, text: str, ref_ids: list[str]) -> CitationMention:
    return CitationMention(id="cit-0001", block_id=b.id, start=start, end=end, text=text,
                           style="numeric", ref_ids=ref_ids, source="marker_match",
                           resolved=bool(ref_ids))


def two_words(atoms: DocAtoms):
    by_line: dict[str, list] = {}
    for w in atoms.pages[0].words:
        by_line.setdefault(w.line_id, []).append(w)
    return next(ws for ws in by_line.values() if len(ws) >= 4)


def make_table(cells: list[Cell]) -> Table:
    return Table(id="tbl-01", label=None, number=None, page=0, bbox=(10, 10, 100, 100),
                 caption_block_ids=[], caption_text="", body_block_ids=[], n_rows=1,
                 n_cols=len(cells), header_rows=0, cells=cells, structure_source="rules")


def cell(c: int, words, text: str | None = None) -> Cell:
    return Cell(r=0, c=c, text=text if text is not None else " ".join(w.text for w in words),
                bbox=None, word_ids=[w.id for w in words])


# ---------------------------------------------------------------- clean documents

def test_synth_clean_and_verified(synth_base):
    doc, _, _ = synth_base
    assert not [d for d in doc.diagnostics if d.severity == "error"]
    assert not [d for d in doc.diagnostics if d.stage == "verify" and d.severity != "info"]
    assert doc.blocks and all(b.provenance.verified for b in doc.blocks)


def test_attention_clean_verified_and_fast(attention_pdf):
    doc = parse(attention_pdf, NO_LLM)
    assert not [d for d in doc.diagnostics if d.severity == "error"]
    assert len(doc.blocks) > 100 and all(b.provenance.verified for b in doc.blocks)
    atoms = extract(attention_pdf)
    t0 = time.perf_counter()
    diags = verify(doc, atoms)
    assert time.perf_counter() - t0 < 1.0
    assert not [d for d in diags if d.severity == "error"]


def test_lexicon_none_rebuilds(base):
    doc, atoms, lex = base
    assert verify(doc, atoms) == verify(doc, atoms, lex) == []


def test_all_diagnostics_have_stage_verify(base):
    doc, atoms, _ = base
    doc.blocks[0].text += "!"
    doc.blocks[1].order = None
    diags = verify(doc, atoms)
    assert diags and all(d.stage == "verify" for d in diags)


# ---------------------------------------------------------------- mutation tests (one per invariant)

def test_i1_text_char_changed(base):
    doc, atoms, _ = base
    b = doc.blocks[3]
    i = 2
    b.text = b.text[:i] + ("X" if b.text[i] != "X" else "Y") + b.text[i + 1:]
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"text_mismatch": 1})
    assert diags[0].block_id == b.id and diags[0].severity == "error"
    assert not doc.block(b.id).provenance.verified
    assert sum(not x.provenance.verified for x in doc.blocks) == 1


def test_i1_raw_line_not_from_text_layer(base):
    doc, atoms, lex = base
    b = multi_line_block(doc)
    b.raw_lines[0] = b.raw_lines[0] + " extra"
    rejoin(b, lex)
    assert set(problems(verify(doc, atoms))) == {"text_mismatch"}


def test_i2_line_removed(base):
    doc, atoms, lex = base
    b = multi_line_block(doc)
    b.line_ids.pop()
    b.raw_lines.pop()
    rejoin(b, lex)
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"line_unassigned": 1})
    assert diags[0].severity == "error"


def test_i2_line_duplicated(base):
    doc, atoms, lex = base
    a, b = doc.blocks[0], doc.blocks[5]
    b.line_ids.append(a.line_ids[0])
    b.raw_lines.append(a.raw_lines[0])
    rejoin(b, lex)
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"line_duplicated": 1})
    assert not doc.block(a.id).provenance.verified
    assert not doc.block(b.id).provenance.verified
    assert sum(not x.provenance.verified for x in doc.blocks) == 2


def test_i4_furniture_with_order(base):
    doc, atoms, _ = base
    b = next(x for x in doc.blocks if x.order is not None)
    b.role = "page_header"
    assert problems(verify(doc, atoms)) == Counter({"order_invalid": 1})


def test_i4_float_with_order(base):
    doc, atoms, _ = base
    next(x for x in doc.blocks if x.order is not None).role = "figure_caption"
    assert problems(verify(doc, atoms)) == Counter({"order_invalid": 1})


def test_i4_duplicate_order(base):
    doc, atoms, _ = base
    flow = doc.flow_blocks()
    flow[1].order = flow[0].order
    assert set(problems(verify(doc, atoms))) == {"order_invalid"}


def test_i4_gap_in_order(base):
    doc, atoms, _ = base
    flow = doc.flow_blocks()
    flow[-1].order = len(flow) + 5
    assert set(problems(verify(doc, atoms))) == {"order_invalid"}


def test_i6_citation_dangling_ref(base):
    doc, atoms, _ = base
    b = doc.blocks[3]
    doc.citations.append(cit(b, 0, 5, b.text[0:5], ["ref-999"]))
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"dangling_id": 1})
    assert "ref-999" in diags[0].message


def test_i6_citation_with_valid_ref_is_clean(base):
    doc, atoms, _ = base
    b = doc.blocks[3]
    doc.references.append(Reference(id="ref-001", index=0, label="1", block_ids=[b.id],
                                    raw=b.text, fields=RefFields(), field_spans={},
                                    parse_source="none"))
    doc.citations.append(cit(b, 0, 5, b.text[0:5], ["ref-001"]))
    assert verify(doc, atoms) == []


@pytest.mark.parametrize("field", ["section_block", "section_parent", "xref_target",
                                   "ann_target", "continues_to", "metadata_title",
                                   "equation_block", "evidence_table"])
def test_i6_other_fields(base, field):
    doc, atoms, _ = base
    b = doc.blocks[2]
    if field == "section_block":
        doc.sections.append(Section(id="sec-0001", level=1, number="1", title="x",
                                    kind="body", heading_block_id=None,
                                    block_ids=["p099-b000"], children=[], parent=None,
                                    page_start=0, toc_match=None))
    elif field == "section_parent":
        h = next(x for x in doc.blocks if x.role == "heading")
        doc.sections.append(Section(id="sec-0001", level=1, number=None, title=h.text,
                                    kind="body", heading_block_id=h.id, heading_block_ids=[h.id],
                                    block_ids=[h.id],
                                    children=[], parent="sec-0042", page_start=0,
                                    toc_match=None))
    elif field == "xref_target":
        doc.xrefs.append(XRef(block_id=b.id, start=0, end=3, text=b.text[:3],
                              target_kind="figure", target_id="fig-09"))
    elif field == "ann_target":
        b.anns.append(InlineAnn(start=0, end=2, kind="footnote_ref", target="fn-77"))
    elif field == "continues_to":
        b.continues_to = "p042-b001"
    elif field == "metadata_title":
        doc.metadata.title_block_ids = ["nope"]
    elif field == "equation_block":
        doc.equations.append(Equation(id="eq-001", page=0, bbox=b.bbox, block_id="nope",
                                      number=None, glyphs="", latex=None, latex_source=None,
                                      validation_score=None))
    elif field == "evidence_table":
        doc.insights = Insights(tldr=Claim(
            statement="s", supported=True, provenance="llm_generated",
            evidence=[Evidence(block_id=None, table_id="tbl-99", quote="q", start=None,
                               end=None, grounded=True)]))
    assert problems(verify(doc, atoms)) == Counter({"dangling_id": 1})


def test_i6_link_ann_target_is_not_an_id(base):
    doc, atoms, _ = base
    doc.blocks[2].anns.append(InlineAnn(start=0, end=2, kind="link",
                                        target="https://example.org"))
    assert verify(doc, atoms) == []


def test_i7_citation_text_mismatch(base):
    doc, atoms, _ = base
    b = doc.blocks[3]
    doc.citations.append(cit(b, 0, 5, b.text[0:4] + "#", []))
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"span_mismatch": 1})
    assert diags[0].block_id == b.id


def test_i7_out_of_bounds_and_evidence(base):
    doc, atoms, _ = base
    b = doc.blocks[3]
    doc.xrefs.append(XRef(block_id=b.id, start=0, end=len(b.text) + 3, text="x",
                          target_kind="other", target_id=None))
    doc.insights = Insights(tldr=Claim(
        statement="s", supported=True, provenance="llm_generated",
        evidence=[Evidence(block_id=b.id, table_id=None, quote="not it", start=0, end=6,
                           grounded=True),
                  Evidence(block_id=b.id, table_id=None, quote="ungrounded is fine",
                           start=None, end=None, grounded=False)]))
    assert problems(verify(doc, atoms)) == Counter({"span_mismatch": 2})


def test_i7_reference_field_spans(base):
    """I7 checks span bounds and field names; values are I9 (derived_text_mismatch)."""
    doc, atoms, _ = base
    b = doc.block("p001-b006")
    raw = b.text
    title = "A first cited paper title"
    ts = raw.index(title)
    ok = Reference(id="ref-001", index=0, label="1", block_ids=[b.id], raw=raw,
                   fields=RefFields(authors=["A. Author", "B. Writer"], title=title),
                   field_spans={"authors": [(4, 13), (18, 27)],
                                "title": [(ts, ts + len(title))]},
                   parse_source="regex")
    doc.references.append(ok)
    assert verify(doc, atoms) == []
    bad = ok.model_copy(deep=True)
    bad.id = "ref-002"
    bad.field_spans["title"] = [(ts, len(raw) + 5)]
    bad.field_spans["nonsense"] = [(0, 1)]
    doc.references.append(bad)
    assert problems(verify(doc, atoms)) == Counter({"span_mismatch": 2})
    bad.field_spans = dict(ok.field_spans)
    bad.fields.title = "A second cited paper title"
    bad.field_spans["authors"] = [(4, 13)]
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"derived_text_mismatch": 1})
    assert "ref-002" in diags[0].message and "authors" in diags[0].message


def test_i8_latex_without_source(base):
    doc, atoms, _ = base
    b = doc.blocks[4]
    eq = Equation(id="eq-001", page=b.page, bbox=b.bbox, block_id=b.id, number=None,
                  glyphs=b.text, latex=r"x^2", latex_source=None, validation_score=None)
    doc.equations.append(eq)
    assert problems(verify(doc, atoms)) == Counter({"generated_text_unlabelled": 1})
    eq.latex_source = "vlm"
    assert verify(doc, atoms) == []


def test_i8_claim_without_provenance(base):
    doc, atoms, _ = base
    doc.insights = Insights(tldr=Claim.model_construct(statement="s", evidence=[],
                                                       supported=False, provenance=None))
    assert problems(verify(doc, atoms)) == Counter({"generated_text_unlabelled": 1})


def test_i3_grounded_cells_clean(base):
    doc, atoms, _ = base
    ws = two_words(atoms)
    doc.tables.append(make_table([cell(0, ws[:2]), cell(1, ws[2:4])]))
    assert verify(doc, atoms) == []


def test_i3_cell_text_differs(base):
    doc, atoms, _ = base
    ws = two_words(atoms)
    doc.tables.append(make_table([cell(0, ws[:2], text=ws[0].text + " zz"),
                                  cell(1, ws[2:4])]))
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"table_cell_ungrounded": 1})
    assert diags[0].severity == "error"


def test_i3_ungrounded_cell_not_checked(base):
    doc, atoms, _ = base
    ws = two_words(atoms)
    c = cell(0, ws[:2], text="anything")
    c.grounded = False
    doc.tables.append(make_table([c]))
    assert verify(doc, atoms) == []


def test_i3_multi_line_cell(base):
    doc, atoms, lex = base
    words = atoms.pages[0].words
    l0 = words[0].line_id
    l1 = next(w.line_id for w in words if w.line_id != l0)
    w0 = [w for w in words if w.line_id == l0][-1]
    w1 = [w for w in words if w.line_id == l1][0]
    text = textnorm.join_lines([w0.text, w1.text], lex).text
    # word_ids given out of order: lines are taken in reading order
    doc.tables.append(make_table([Cell(r=0, c=0, text=text, bbox=None,
                                       word_ids=[w1.id, w0.id])]))
    assert verify(doc, atoms) == []


def test_i5_bbox_out_of_page(base):
    doc, atoms, _ = base
    b = doc.blocks[0]
    w = doc.pages[b.page].width
    b.bbox = (b.bbox[0], b.bbox[1], w + 50, b.bbox[3])
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"bbox_out_of_page": 1})
    assert diags[0].severity == "warn" and diags[0].block_id == b.id
    assert doc.block(b.id).provenance.verified  # warn only, I1+I2 still pass


@pytest.mark.parametrize("make", [
    lambda b, w, h: (w + 10, b[1], w + 60, b[3]),        # entirely right of the page
    lambda b, w, h: (w + 0.4, b[1], w + 0.9, b[3]),      # right of the page, within tol
    lambda b, w, h: (b[0], h + 0.2, b[2], h + 0.8),      # below, within tol
    lambda b, w, h: (-0.9, b[1], -0.2, b[3]),            # left, within tol
    lambda b, w, h: (b[0], -0.9, b[2], -0.3),            # above, within tol
    lambda b, w, h: (b[2], b[1], b[0], b[3]),            # inverted (assigned unvalidated)
    lambda b, w, h: (float("nan"), b[1], b[2], b[3]),     # NaN (assigned unvalidated)
    lambda b, w, h: (b[0], b[1], b[2], float("inf")),
])
def test_i5_box_outside_or_invalid(base, make):
    doc, atoms, _ = base
    b = doc.blocks[0]
    pg = doc.pages[b.page]
    b.bbox = make(b.bbox, pg.width, pg.height)
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"bbox_out_of_page": 1})
    assert diags[0].block_id == b.id


@pytest.mark.parametrize("make", [
    lambda b, w, h: (b[0], b[1], w + 0.9, b[3]),         # sticks out within tol
    lambda b, w, h: (-0.9, -0.9, b[2], b[3]),
    lambda b, w, h: (w, h, w, h),                        # zero-area at the far corner
    lambda b, w, h: (0.0, 0.0, 0.0, 0.0),                # zero-area at the origin
])
def test_i5_box_on_page_ok(base, make):
    doc, atoms, _ = base
    b = doc.blocks[0]
    pg = doc.pages[b.page]
    b.bbox = make(b.bbox, pg.width, pg.height)
    assert problems(verify(doc, atoms)) == Counter()


def test_reverify_resets_verified(base):
    doc, atoms, _ = base
    b = doc.blocks[0]
    good = b.text
    b.text = good + "?"
    verify(doc, atoms)
    assert not b.provenance.verified
    b.text = good
    assert verify(doc, atoms) == [] and b.provenance.verified


# ---------------------------------------------------------------- quality summary and stage

def test_quality_summary_keys_and_counts(base):
    doc, atoms, _ = base
    for b in doc.blocks:  # rule roles (pkg 17) label headings; start from a known state
        if b.role == "heading":
            b.role = "paragraph"
    doc.blocks[0].role_alt = "paragraph"
    doc.blocks[1].role = "heading"
    doc.tables.append(make_table([]))
    doc.equations.append(Equation(id="eq-001", page=0, bbox=doc.blocks[2].bbox,
                                  block_id=doc.blocks[2].id, number=None, glyphs="",
                                  latex=None, latex_source=None, validation_score=None))
    doc.references.append(Reference(id="ref-001", index=0, label=None, block_ids=[],
                                    raw="x", fields=RefFields(), field_spans={},
                                    parse_source="llm", flags=["ungrounded:title"]))
    doc.citations.append(cit(doc.blocks[3], 0, 1, doc.blocks[3].text[0], []))
    doc.pages[1].text_layer = "suspect"
    doc.pages[1].layout_source = "vlm"
    s = quality_summary(doc)
    assert set(s) == SUMMARY_KEYS
    assert s["n_blocks"] == len(doc.blocks)
    assert s["role_counts"]["heading"] == 1
    assert sum(s["role_counts"].values()) == len(doc.blocks)
    assert s["role_disagreement_share"] == pytest.approx(1 / len(doc.blocks))
    assert s["table_cells_total"] == 0 and s["tables_inconsistent"] == 0
    assert s["derived_text_errors"] == 0
    assert s["equations_unvalidated"] == 1
    assert s["citations_unresolved"] == 1
    assert s["references_ungrounded"] == 1
    assert s["pages_layout_rules"] == 1
    assert s["pages_text_layer_not_native"] == 1
    json.dumps(s)


def test_quality_summary_counts_diagnostics(base):
    doc, atoms, _ = base
    doc.blocks[0].text += "!"
    doc.diagnostics = []  # count verify's own diagnostics, not the no-LLM stage warnings
    doc.diagnostics.extend(verify(doc, atoms))
    s = quality_summary(doc)
    assert s["n_error"] == 1 and s["n_warn"] == 0


def test_stage_emits_summary(synth_base):
    doc, _, _ = synth_base
    assert doc.pipeline.stage_methods["verify"] == "rules"
    qs = [d for d in doc.diagnostics if d.code == "quality_summary"]
    assert len(qs) == 1 and qs[0].severity == "info" and qs[0].stage == "verify"
    s = json.loads(qs[0].message)
    assert set(s) == SUMMARY_KEYS and s["n_error"] == 0


# ---------------------------------------------------------------- CLI

def test_cli_verify_clean_and_mutated(synth_two_col, synth_base, tmp_path, capsys):
    pdf, _ = synth_two_col
    doc, _, _ = synth_base
    clean = tmp_path / "clean.json"
    doc.to_json(clean)
    assert cli.main(["verify", str(clean), str(pdf), "--quiet"]) == 0

    bad = doc.model_copy(deep=True)
    bad.blocks[2].text = "tampered " + bad.blocks[2].text
    mutated = tmp_path / "bad.json"
    bad.to_json(mutated)
    out = tmp_path / "reverified.json"
    capsys.readouterr()
    assert cli.main(["verify", str(mutated), str(pdf), "-o", str(out)]) == 2
    assert "text_mismatch" in capsys.readouterr().err
    re = Document.from_json(out)
    assert [d.code for d in re.diagnostics if d.stage == "verify"] == [
        "text_mismatch", "quality_summary"]
    assert not re.blocks[2].provenance.verified


def test_cli_verify_subprocess(synth_two_col, synth_base, tmp_path):
    import subprocess
    import sys

    pdf, _ = synth_two_col
    doc, _, _ = synth_base
    p = tmp_path / "d.json"
    doc.to_json(p)
    r = subprocess.run([sys.executable, "-m", "paperparse.cli", "verify", str(p), str(pdf)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "0 errors" in r.stdout


# ================================================================ package 40: derived strings,
# ids, flow completeness, source binding (addendum §23.4)

def _sp(raw: str, s: str) -> tuple[int, int]:
    i = raw.index(s)
    return (i, i + len(s))


def _table_cells(doc: Document, atoms: DocAtoms) -> list[Cell]:
    """Grounded cells of the synthetic results table: one column per body block group."""
    words = {w.line_id: [] for p in atoms.pages for w in p.words}
    for p in atoms.pages:
        for w in p.words:
            words[w.line_id].append(w)
    header = ["p001-b010", "p001-b011", "p001-b012"]
    body = ["p001-b013", "p001-b014", "p001-b015"]
    cells: list[Cell] = []
    for c, bid in enumerate(header):
        lid = doc.block(bid).line_ids[0]
        cells.append(Cell(r=0, c=c, text=" ".join(w.text for w in words[lid]), bbox=None,
                          is_header=True, word_ids=[w.id for w in words[lid]]))
    for c, bid in enumerate(body):
        for r, lid in enumerate(doc.block(bid).line_ids, start=1):
            cells.append(Cell(r=r, c=c, text=" ".join(w.text for w in words[lid]),
                              bbox=None, word_ids=[w.id for w in words[lid]]))
    return cells


def build_rich(doc: Document, atoms: DocAtoms) -> Document:
    """Naive synth output plus derived objects that are correct by construction."""
    blk = doc.block
    # sections
    doc.sections = [
        Section(id="sec-0001", level=1, number="1", title="Introduction", kind="body",
                heading_block_id="p000-b006", heading_block_ids=["p000-b006"],
                block_ids=["p000-b006", "p000-b007", "p000-b008", "p000-b009", "p000-b011"],
                children=["sec-0002"], parent=None, page_start=0, toc_match=None),
        Section(id="sec-0002", level=2, number="2", title="Method", kind="body",
                heading_block_id="p000-b012", heading_block_ids=["p000-b012"],
                block_ids=["p000-b012", "p000-b013"],
                children=[], parent="sec-0001", page_start=0, toc_match=None),
    ]
    blk("p000-b007").section_id = "sec-0001"
    blk("p000-b013").section_id = "sec-0002"
    # figure and table
    fcap = blk("p001-b004")
    doc.figures = [Figure(id="fig-01", label="Figure 1", number="1", page=1,
                          bbox=(54, 100, 558, 300), bbox_source="vlm",
                          caption_block_ids=[fcap.id], caption_text=fcap.text,
                          text_block_ids=[])]
    fcap.float_anchor = "p001-b002"
    tcap = blk("p001-b009")
    doc.tables = [Table(id="tbl-01", label="Table 1", number="1", page=1,
                        bbox=(54, 400, 300, 500), caption_block_ids=[tcap.id],
                        caption_text=tcap.text,
                        body_block_ids=[f"p001-b0{i}" for i in range(10, 16)],
                        n_rows=4, n_cols=3, header_rows=1, cells=_table_cells(doc, atoms),
                        structure_source="vlm")]
    # footnotes (+ the footnote_ref site "baseline1")
    p7 = blk("p000-b007")
    site = p7.text.index("baseline1") + len("baseline")
    doc.footnotes = [
        Footnote(id="fn-01", page=0, marker="1", block_ids=["p000-b010"],
                 text="This is the first footnote text.", kind="body",
                 ref_sites=[Site(block_id=p7.id, start=site, end=site + 1)]),
        Footnote(id="fn-02", page=0, marker="∗", block_ids=["p000-b014"],
                 text="Equal contribution.", kind="author", ref_sites=[]),
    ]
    p7.anns.append(InlineAnn(start=site, end=site + 1, kind="footnote_ref", target="fn-01"))
    # references
    r1, r2, r3 = (blk(f"p001-b00{i}").text for i in (6, 7, 8))
    doc.references = [
        Reference(id="ref-001", index=0, label="1", block_ids=["p001-b006"], raw=r1,
                  fields=RefFields(authors=["A. Author", "B. Writer"],
                                   title="A first cited paper title",
                                   venue="Proceedings of Something", year="2019"),
                  field_spans={"authors": [_sp(r1, "A. Author"), _sp(r1, "B. Writer")],
                               "title": [_sp(r1, "A first cited paper title")],
                               "venue": [_sp(r1, "Proceedings of Something")],
                               "year": [_sp(r1, "2019")]},
                  parse_source="llm"),
        Reference(id="ref-002", index=1, label="2", block_ids=["p001-b007"], raw=r2,
                  fields=RefFields(authors=["C. Coder"], title="Second paper about parsing",
                                   year="2021"),
                  field_spans={"authors": [_sp(r2, "C. Coder")],
                               "title": [_sp(r2, "Second paper about parsing")],
                               "year": [_sp(r2, "2021")]},
                  parse_source="llm"),
        Reference(id="ref-003", index=2, label="3", block_ids=["p001-b008"], raw=r3,
                  fields=RefFields(authors=["D. Dev"], title="Tools for documents",
                                   arxiv_id="2001.01234", year="2020",
                                   url="https://github.com/example/tools"),
                  field_spans={"authors": [_sp(r3, "D. Dev")],
                               "title": [_sp(r3, "Tools for documents")],
                               "arxiv_id": [_sp(r3, "2001.01234")],
                               "year": [_sp(r3, "2020")],
                               "url": [_sp(r3, "https://github.com/example/tools")]},
                  parse_source="llm"),
    ]
    # citations (+ cite annotations), cross-references
    for k, rid in ((1, "ref-001"), (2, "ref-002")):
        s, e = _sp(p7.text, f"[{k}]")
        doc.citations.append(CitationMention(
            id=f"cit-000{k}", block_id=p7.id, start=s, end=e, text=f"[{k}]",
            style="numeric", ref_ids=[rid], source="marker_match", resolved=True))
        p7.anns.append(InlineAnn(start=s, end=e, kind="cite", target=rid))
    res = blk("p001-b002")
    for label, kind, tid in (("Table 1", "table", "tbl-01"), ("Figure 1", "figure", "fig-01")):
        s, e = _sp(res.text, label)
        doc.xrefs.append(XRef(block_id=res.id, start=s, end=e, text=label,
                              target_kind=kind, target_id=tid))
    # metadata and authors
    title, names, mails = blk("p000-b001"), blk("p000-b002"), blk("p000-b003")
    doc.metadata.title = title.text
    doc.metadata.title_block_ids = [title.id]
    doc.metadata.abstract_block_ids = ["p000-b005"]
    doc.metadata.authors = [
        Author(name="Ada Example", marks=["∗"], affiliations=["Equal contribution."],
               email="ada@example.org",
               spans={"name": (names.id, *_sp(names.text, "Ada Example")),
                      "email": (mails.id, *_sp(mails.text, "ada@example.org"))}),
        # expanded e-mail group: the span covers the local part only
        Author(name="Bob Sample", email="bob.sample@example.org",
               spans={"name": (names.id, *_sp(names.text, "Bob Sample")),
                      "email": (mails.id, *_sp(mails.text, "bob.sample"))}),
    ]
    # an equation spanning a two-block chain
    e1, e2 = blk("p001-b014"), blk("p001-b015")
    e1.role = e2.role = "equation"
    e1.continues_to = e2.id
    doc.equations = [Equation(id="eq-001", page=1, bbox=e1.bbox, block_id=e1.id,
                              number=None, glyphs=e1.text + " " + e2.text, latex=None,
                              latex_source=None, validation_score=None)]
    # insights with block and table evidence
    s, e = _sp(p7.text, "[1]")
    doc.insights = Insights(tldr=Claim(
        statement="s", supported=True, provenance="llm_generated",
        evidence=[Evidence(block_id=p7.id, table_id=None, quote="[1]", start=s, end=e,
                           grounded=True),
                  Evidence(block_id=None, table_id="tbl-01", quote="Big 28.4 213M",
                           start=None, end=None, grounded=True)]))
    return doc


@pytest.fixture(scope="module")
def rich_base(synth_base):
    doc, atoms, lex = synth_base
    return build_rich(doc.model_copy(deep=True), atoms), atoms, lex


@pytest.fixture
def rich(rich_base):
    doc, atoms, lex = rich_base
    return doc.model_copy(deep=True), atoms, lex


NEW_CODES = {"table_cell_ungrounded", "derived_text_mismatch", "duplicate_id",
             "wrong_target_type", "order_missing", "continuation_invalid",
             "source_mismatch"}


def test_rich_document_is_clean(rich):
    doc, atoms, lex = rich
    diags = verify(doc, atoms, lex)
    assert diags == []
    assert not NEW_CODES & {d.code for d in diags}
    assert all(b.provenance.verified for b in doc.blocks)


def test_url_may_equal_a_link_uri_instead_of_a_span(rich):
    doc, atoms, _ = rich
    r3 = doc.references[2]
    del r3.field_spans["url"]
    assert verify(doc, atoms) == []


def test_reference_field_without_span_or_value_is_fine(rich):
    doc, atoms, _ = rich
    doc.references[1].fields.venue = ""
    assert verify(doc, atoms) == []


# ---------------------------------------------------------------- I9 derived_text_mismatch

def _m_fig_caption(d):
    d.figures[0].caption_text += " Extra."


def _m_tbl_caption(d):
    d.tables[0].caption_text = "Table 1: Real results."


def _m_section_title(d):
    d.sections[0].title = "Introductions"


def _m_footnote_word(d):
    d.footnotes[0].text = "This is the very first footnote text."


def _m_ref_raw(d):
    r = d.references[0]
    assert " In " in r.raw
    r.raw = r.raw.replace(" In ", " At ")  # same length: field spans stay valid


def _m_ref_title_no_span(d):
    del d.references[0].field_spans["title"]


def _m_ref_slice_differs(d):
    s, e = d.references[0].field_spans["year"][0]
    d.references[0].field_spans["year"] = [(s - 1, e - 1)]


def _m_ref_two_spans(d):
    sp = d.references[0].field_spans["title"][0]
    d.references[0].field_spans["title"] = [sp, sp]


def _m_ref_url_unlinked(d):
    r = d.references[2]
    r.fields.url = "https://example.org/other"
    del r.field_spans["url"]


def _m_md_title(d):
    d.metadata.title += "!"


def _m_author_name_span(d):
    bid, s, e = d.metadata.authors[0].spans["name"]
    d.metadata.authors[0].spans["name"] = (bid, s, e - 1)


def _m_author_email_slice(d):
    d.metadata.authors[0].email = "ada@example.com"


def _m_author_email_domain(d):
    d.metadata.authors[1].email = "bob.sample@nowhere.net"


def _m_author_affiliation(d):
    d.metadata.authors[0].affiliations = ["Nowhere University"]


def _m_equation_glyphs(d):
    d.equations[0].glyphs += " 1"


def _m_table_evidence(d):
    d.insights.tldr.evidence[1].quote = "Big 99.9 213M"


@pytest.mark.parametrize("mutate", [
    _m_fig_caption, _m_tbl_caption, _m_section_title, _m_footnote_word, _m_ref_raw,
    _m_ref_title_no_span, _m_ref_slice_differs, _m_ref_two_spans, _m_ref_url_unlinked,
    _m_md_title, _m_author_name_span, _m_author_email_slice, _m_author_email_domain,
    _m_author_affiliation, _m_equation_glyphs, _m_table_evidence,
], ids=lambda f: f.__name__[3:])
def test_i9_derived_text_mismatch(rich, mutate):
    doc, atoms, _ = rich
    mutate(doc)
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"derived_text_mismatch": 1})
    assert diags[0].severity == "error"


def test_i9_message_names_object_and_subcheck(rich):
    doc, atoms, _ = rich
    _m_ref_title_no_span(doc)
    (d,) = verify(doc, atoms)
    assert "ref-001" in d.message and "title" in d.message and "no span" in d.message


def test_i9_one_diagnostic_per_object(rich):
    doc, atoms, _ = rich
    _m_ref_raw(doc)
    _m_ref_two_spans(doc)
    _m_ref_slice_differs(doc)
    assert problems(verify(doc, atoms)) == Counter({"derived_text_mismatch": 1})


def test_i9_heading_chain_with_non_heading_block(rich):
    doc, atoms, _ = rich
    s = doc.sections[0]
    nxt = doc.block("p000-b007")
    assert nxt.role != "heading"
    s.heading_block_ids = [s.heading_block_id, nxt.id]
    s.title = f"Introduction {nxt.text}"
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"derived_text_mismatch": 1})
    assert "not a heading" in diags[0].message


def test_i9_heading_chain_of_headings_joined(rich):
    doc, atoms, _ = rich
    s = doc.sections[0]
    nxt = doc.block("p000-b007")
    nxt.role = "heading"
    s.heading_block_ids = [s.heading_block_id, nxt.id]
    s.title = f"Introduction {nxt.text}"
    assert [d for d in verify(doc, atoms) if d.code == "derived_text_mismatch"] == []
    s.title = "Introduction"  # the first block alone no longer matches
    assert [d.code for d in verify(doc, atoms)
            if d.code == "derived_text_mismatch"] == ["derived_text_mismatch"]


@pytest.mark.parametrize("ids", [[], ["p000-b012"], ["p000-b007", "p000-b006"]],
                         ids=["empty", "other", "not_first"])
def test_i9_heading_chain_must_start_with_heading_block_id(rich, ids):
    doc, atoms, _ = rich
    doc.sections[0].heading_block_ids = ids
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"derived_text_mismatch": 1})
    assert "heading_block_ids[0]" in diags[0].message


def test_i9_chain_without_heading_block_id(rich):
    doc, atoms, _ = rich
    doc.sections[0].heading_block_id = None
    assert problems(verify(doc, atoms)) == Counter({"derived_text_mismatch": 1})


def test_i6_dangling_heading_chain_id(rich):
    doc, atoms, _ = rich
    s = doc.sections[0]
    s.heading_block_ids = [s.heading_block_id, "p009-b009"]
    assert problems(verify(doc, atoms)) == Counter({"dangling_id": 1})


def test_i9_unresolved_blocks_are_skipped(rich):
    doc, atoms, _ = rich
    doc.figures[0].caption_block_ids = ["p009-b009"]
    assert problems(verify(doc, atoms)) == Counter({"dangling_id": 1})


def test_i9_footnote_marker_prefix_limit(rich):
    doc, atoms, _ = rich
    fn = doc.footnotes[0]
    fn.text = "first footnote text."  # drops "1 This is the" (> 8 chars)
    assert problems(verify(doc, atoms)) == Counter({"derived_text_mismatch": 1})


# ---------------------------------------------------------------- I3′

def test_i3p_text_differs(rich):
    doc, atoms, _ = rich
    doc.tables[0].cells[1].text = "BLUE"
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"table_cell_ungrounded": 1})
    assert "tbl-01" in diags[0].message


def test_i3p_word_from_other_page(rich):
    doc, atoms, _ = rich
    c = doc.tables[0].cells[2]
    w = atoms.pages[0].words[0]
    c.word_ids = [w.id]
    c.text = w.text
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"table_cell_ungrounded": 1})
    assert "not on page 1" in diags[0].message


def test_i3p_empty_word_ids(rich):
    doc, atoms, _ = rich
    doc.tables[0].cells[0].word_ids = []
    assert problems(verify(doc, atoms)) == Counter({"table_cell_ungrounded": 1})


def test_i3p_word_reuse_is_fine(rich):
    doc, atoms, _ = rich
    t = doc.tables[0]
    src = t.cells[3]
    t.cells.append(Cell(r=4, c=0, text=src.text, bbox=None, word_ids=list(src.word_ids)))
    assert verify(doc, atoms) == []


def test_i3p_ungrounded_cell_counted(rich):
    doc, atoms, _ = rich
    t = doc.tables[0]
    t.cells[9].text = "invented by the model"
    t.cells[9].grounded = False
    t.cells[11].grounded = False
    t.cells[11].word_ids = []
    assert verify(doc, atoms) == []
    s = quality_summary(doc)
    assert s["table_cells_ungrounded"] == 2
    assert s["table_cells_total"] == len(t.cells) == 12


# ---------------------------------------------------------------- duplicate_id

def test_duplicate_block_id(rich):
    doc, atoms, _ = rich
    doc.block("p001-b000").id = "p000-b000"
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"duplicate_id": 1})
    assert "p000-b000" in diags[0].message


def test_duplicate_id_table_and_figure(rich):
    doc, atoms, _ = rich
    doc.figures.append(Figure(id="tbl-01", label=None, number=None, page=1,
                              bbox=(0, 0, 10, 10), bbox_source="vlm", caption_block_ids=[],
                              caption_text="", text_block_ids=[]))
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"duplicate_id": 1})
    assert "tables" in diags[0].message and "figures" in diags[0].message


def test_duplicate_block_id_verified_per_object(rich):
    doc, atoms, _ = rich
    first = doc.blocks[0]
    second = doc.block("p001-b000")
    second.id = first.id
    second.text += "?"
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"duplicate_id": 1, "text_mismatch": 1})
    assert first.provenance.verified
    assert not second.provenance.verified
    # and the other way round: the first object fails, the second passes
    second.text = second.text[:-1]
    first.text += "?"
    verify(doc, atoms)
    assert not first.provenance.verified and second.provenance.verified


# ---------------------------------------------------------------- wrong_target_type

def test_wrong_type_citation_to_table(rich):
    doc, atoms, _ = rich
    doc.citations[0].ref_ids = ["tbl-01"]
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"wrong_target_type": 1})
    assert "tbl-01" in diags[0].message and "references" in diags[0].message


def test_wrong_type_xref_figure_to_table(rich):
    doc, atoms, _ = rich
    xr = next(x for x in doc.xrefs if x.target_kind == "figure")
    xr.target_id = "tbl-01"
    assert problems(verify(doc, atoms)) == Counter({"wrong_target_type": 1})


def test_wrong_type_cite_ann_to_footnote(rich):
    doc, atoms, _ = rich
    ann = next(a for a in doc.block("p000-b007").anns if a.kind == "cite")
    ann.target = "fn-01"
    assert problems(verify(doc, atoms)) == Counter({"wrong_target_type": 1})


def test_wrong_type_vs_dangling(rich):
    doc, atoms, _ = rich
    doc.block("p000-b008").section_id = "p000-b007"  # a block, not a section
    doc.block("p000-b009").section_id = "sec-9999"  # nowhere
    assert problems(verify(doc, atoms)) == Counter({"wrong_target_type": 1,
                                                    "dangling_id": 1})


# ---------------------------------------------------------------- order_missing

def test_order_missing_all_paragraphs(rich):
    doc, atoms, _ = rich
    paras = [b for b in doc.blocks if b.role == "paragraph"]
    for b in paras:
        b.order = None
    diags = verify(doc, atoms)
    c = problems(diags)
    assert c["order_missing"] == len(paras) > 5
    # the remaining orders have gaps; that is reported too, nothing else is
    assert set(c) <= {"order_missing", "order_invalid"}


def test_order_missing_last_ordered_block(rich):
    doc, atoms, _ = rich
    last = doc.flow_blocks()[-1]
    last.order = None
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"order_missing": 1})
    assert diags[0].block_id == last.id


def test_order_missing_unknown_role_exempt(rich):
    doc, atoms, _ = rich
    last = doc.flow_blocks()[-1]
    last.order = None
    last.role = "unknown"
    doc.equations = []  # drop the equation chain that ends in this block
    doc.block("p001-b014").continues_to = None
    assert verify(doc, atoms) == []


# ---------------------------------------------------------------- continuation_invalid

def test_continuation_two_cycle(rich):
    doc, atoms, _ = rich
    a, b = doc.block("p000-b008"), doc.block("p000-b009")
    a.continues_to, b.continues_to = b.id, a.id
    diags = verify(doc, atoms)
    assert set(problems(diags)) == {"continuation_invalid"}
    assert any("cycle" in d.message for d in diags)


def test_continuation_two_predecessors(rich):
    doc, atoms, _ = rich
    doc.block("p000-b007").continues_to = "p000-b009"
    doc.block("p000-b008").continues_to = "p000-b009"
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"continuation_invalid": 1})
    assert "2 predecessors" in diags[0].message


def test_continuation_role_change(rich):
    doc, atoms, _ = rich
    doc.block("p000-b006").continues_to = "p000-b007"  # heading -> paragraph
    assert problems(verify(doc, atoms)) == Counter({"continuation_invalid": 1})


def test_continuation_backwards_order(rich):
    doc, atoms, _ = rich
    doc.block("p000-b009").continues_to = "p000-b008"
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"continuation_invalid": 1})
    assert "not later" in diags[0].message


def test_continuation_self_loop(rich):
    doc, atoms, _ = rich
    doc.block("p000-b009").continues_to = "p000-b009"
    assert set(problems(verify(doc, atoms))) == {"continuation_invalid"}


# ---------------------------------------------------------------- source_mismatch

def test_source_sha_changed(rich):
    doc, atoms, _ = rich
    doc.source.sha256 = "0" * 64
    doc.blocks[0].text += "!"  # would be text_mismatch, but checks are skipped
    diags = verify(doc, atoms)
    assert [(d.code, d.severity) for d in diags] == [("source_mismatch", "error")]
    assert not any(b.provenance.verified for b in doc.blocks)


def test_source_other_pdf(rich, synth_single):
    doc, _, _ = rich
    other = extract(synth_single[0])
    diags = verify(doc, other)
    assert [d.code for d in diags] == ["source_mismatch"]


def test_source_page_count(rich):
    doc, atoms, _ = rich
    doc.source.n_pages = 3
    assert [d.code for d in verify(doc, atoms)] == ["source_mismatch"]


def test_source_page_width(rich):
    doc, atoms, _ = rich
    doc.pages[0].width += 5
    diags = verify(doc, atoms)
    assert problems(diags) == Counter({"source_mismatch": 1})
    assert diags[0].page == 0
    doc.pages[0].width -= 4.7  # within 0.5 pt
    assert verify(doc, atoms) == []


# ---------------------------------------------------------------- quality summary

def test_quality_summary_new_keys(rich):
    doc, atoms, _ = rich
    s = quality_summary(doc)
    assert set(s) == SUMMARY_KEYS and "tables_rules_fallback" not in s
    assert s["table_cells_total"] == 12 and s["table_cells_ungrounded"] == 0
    assert s["tables_inconsistent"] == 0 and s["derived_text_errors"] == 0
    doc.tables[0].flags = ["inconsistent"]
    doc.tables.append(doc.tables[0].model_copy(update={"id": "tbl-02", "flags": ["unverified"]}))
    _m_fig_caption(doc)
    _m_md_title(doc)
    doc.diagnostics.extend(verify(doc, atoms))
    s = quality_summary(doc)
    assert s["tables_inconsistent"] == 1
    assert s["table_cells_total"] == 24
    assert s["derived_text_errors"] == 2


# ---------------------------------------------------------------- I9 Reference.line_ids (PKG-86)

from pathlib import Path  # noqa: E402

from paperparse.context import ParseContext, make_block  # noqa: E402
from paperparse.pdf.atoms import Line, PageAtoms, Span  # noqa: E402
from paperparse.pipeline import _new_document  # noqa: E402

# one page, two reference blocks; invented entries
_BIB = {
    "a": ["[1] A. Able, Counting small things", "in practice, J. Ex. 3, 2001.",
          "[2] C. Cole, Notes on larger things,", "Example Workshop, 2003."],
    "b": ["[3] D. Dale, A survey of middle", "things, Example Press, 2005."],
}


def _bib_ctx() -> tuple[ParseContext, dict[str, list[str]]]:
    page = PageAtoms(index=0, width=612.0, height=792.0, rotation=0, text_layer="native")
    by_block: dict[str, list[Line]] = {}
    y = 60.0
    k = 0
    for key, texts in _BIB.items():
        for t in texts:
            bb = (60.0, y, 60.0 + 4.0 * len(t), y + 10.0)
            sp = Span(text=t, bbox=bb, font="Times-Roman", size=8.0, flags=0, color=0,
                      origin=(60.0, y + 10), chars=[])
            ln = Line(id=f"p000-l{k:04d}", page=0, bbox=bb, spans=[sp], text=t,
                      dir=(1.0, 0.0), baseline_y=y + 10, src_block=0)
            page.lines.append(ln)
            by_block.setdefault(key, []).append(ln)
            y += 12.0
            k += 1
    atoms = DocAtoms(path="bib.pdf", sha256="0" * 64, pages=[page])
    ctx = ParseContext(pdf_path=Path("bib.pdf"), config=NO_LLM, llm=None, atoms=atoms)
    ctx.lexicon = textnorm.build_lexicon(ln.text for ln in page.lines)
    ctx.doc = _new_document(ctx)
    ctx.doc.blocks = []
    for i, key in enumerate(_BIB):
        b = make_block(ctx, 0, i, by_block[key])
        b.role = "reference_entry"
        b.order = i
        ctx.doc.blocks.append(b)
    ids = {key: [ln.id for ln in by_block[key]] for key in _BIB}
    return ctx, ids


def _ref(ctx: ParseContext, k: int, line_ids: list[str], block_ids: list[str],
         raw: str | None = None) -> Reference:
    texts = {ln.id: ln.text for ln in ctx.atoms.pages[0].lines}
    if raw is None:
        raw = textnorm.join_lines([texts.get(i, "") for i in line_ids], ctx.lexicon).text
    return Reference(id=f"ref-{k:03d}", index=k - 1, label=None, block_ids=block_ids,
                     raw=raw, fields=RefFields(), field_spans={}, parse_source="none",
                     line_ids=line_ids)


def _bib_verify(ctx: ParseContext, refs: list[Reference]):
    ctx.doc.references = refs
    diags = verify(ctx.doc, ctx.atoms, ctx.lexicon)
    errs = [d for d in diags if d.code == "derived_text_mismatch"]
    other = [d for d in diags if d.code not in ("derived_text_mismatch", "reference_line_order",
                                                "reference_block_lines_unused")]
    assert all(d.severity != "error" for d in other), other
    return diags, errs


def _good_refs(ctx, ids, first: list[str] | None = None) -> list[Reference]:
    a, b = ids["a"], ids["b"]
    return [_ref(ctx, 1, first if first is not None else a[0:2], ["p000-b000"]),
            _ref(ctx, 2, a[2:4], ["p000-b000"]),
            _ref(ctx, 3, b, ["p000-b001"])]


def _codes_of(diags, code):
    return [d for d in diags if d.code == code]


def test_i9_ref_lines_clean():
    ctx, ids = _bib_ctx()
    diags, errs = _bib_verify(ctx, _good_refs(ctx, ids))
    assert errs == []
    assert not _codes_of(diags, "reference_line_order")
    assert not _codes_of(diags, "reference_block_lines_unused")


def test_i9_ref_lines_non_block_order_passes_and_is_counted():
    ctx, ids = _bib_ctx()
    a = ids["a"]
    diags, errs = _bib_verify(ctx, _good_refs(ctx, ids, first=[a[1], a[0]]))
    assert errs == []
    (d,) = _codes_of(diags, "reference_line_order")
    assert d.severity == "info" and d.message.startswith("1 ")


def _one_error(refs_fn, needle: str):
    ctx, ids = _bib_ctx()
    _, errs = _bib_verify(ctx, refs_fn(ctx, ids))
    assert len(errs) == 1, [e.message for e in errs]
    assert needle in errs[0].message, errs[0].message
    return errs[0]


def test_i9_ref_lines_unknown_id():
    def refs(ctx, ids):
        r = _good_refs(ctx, ids)
        r[0] = _ref(ctx, 1, [*ids["a"][0:2], "p000-l0999"], ["p000-b000"],
                    raw=r[0].raw)
        return r
    e = _one_error(refs, "not in the text layer")
    assert e.message.startswith("reference ref-001")


def test_i9_ref_lines_line_of_unlisted_block():
    def refs(ctx, ids):
        a, b = ids["a"], ids["b"]
        return [_ref(ctx, 1, a[0:2], ["p000-b000"]), _ref(ctx, 2, [*a[2:4], b[0]], ["p000-b000"]),
                _ref(ctx, 3, b[1:], ["p000-b001"])]
    _one_error(refs, "not in a block of block_ids")


def test_i9_ref_lines_listed_block_without_line():
    def refs(ctx, ids):
        a, b = ids["a"], ids["b"]
        return [_ref(ctx, 1, a[0:2], ["p000-b000", "p000-b001"]),
                _ref(ctx, 2, a[2:4], ["p000-b000"]), _ref(ctx, 3, b, ["p000-b001"])]
    _one_error(refs, "blocks contributing no line")


def test_i9_ref_lines_id_twice_in_one_reference():
    def refs(ctx, ids):
        a = ids["a"]
        r = _good_refs(ctx, ids)
        r[0] = _ref(ctx, 1, [a[0], a[1], a[1]], ["p000-b000"])
        return r
    _one_error(refs, "line_ids repeated")


def test_i9_ref_lines_line_in_two_references():
    def refs(ctx, ids):
        a = ids["a"]
        r = _good_refs(ctx, ids)
        r[1] = _ref(ctx, 2, a[1:4], ["p000-b000"])
        return r
    e = _one_error(refs, "also in another reference")
    assert e.message.startswith("reference ref-002") and "ref-001" in e.message


def test_i9_ref_lines_raw_one_char_off():
    def refs(ctx, ids):
        r = _good_refs(ctx, ids)
        r[0].raw = r[0].raw[:-1] + ","
        return r
    _one_error(refs, "!= join of its line_ids")


def test_i9_ref_lines_raw_only_squash_equal():
    def refs(ctx, ids):
        r = _good_refs(ctx, ids)
        joined = r[0].raw
        r[0].raw = joined.replace(" ", "  ", 1)
        assert r[0].raw != joined and textnorm.squash(r[0].raw) == textnorm.squash(joined)
        return r
    _one_error(refs, "!= join of its line_ids")


def test_i9_ref_lines_unused_block_line_counted():
    ctx, ids = _bib_ctx()
    a, b = ids["a"], ids["b"]
    refs = [_ref(ctx, 1, a[0:2], ["p000-b000"]), _ref(ctx, 2, a[2:3], ["p000-b000"]),
            _ref(ctx, 3, b, ["p000-b001"])]
    diags, errs = _bib_verify(ctx, refs)
    assert errs == []
    (d,) = _codes_of(diags, "reference_block_lines_unused")
    assert d.severity == "warn" and d.message.startswith("1 ")


def test_i9_ref_without_line_ids_keeps_containment_clause():
    ctx, ids = _bib_ctx()
    blk = ctx.doc.blocks[0]
    ok = _ref(ctx, 1, [], ["p000-b000"], raw=blk.text[5:40])
    diags, errs = _bib_verify(ctx, [ok])
    assert errs == []
    assert not _codes_of(diags, "reference_block_lines_unused")  # no line_ids: not counted
    bad = _ref(ctx, 1, [], ["p000-b000"], raw="[9] Z. Zed, Nothing printed here, 1999.")
    _, errs = _bib_verify(ctx, [bad])
    assert len(errs) == 1 and "is not in its blocks" in errs[0].message


# ---------------------------------------------------------------- PKG-116 inline LaTeX

def _word_block(doc: Document) -> tuple[Block, int, int]:
    """A flow block and the range of its first alphabetic whitespace word."""
    import re
    for b in doc.blocks:
        if b.order is not None and b.role == "paragraph":
            m = re.search(r"(?<!\S)[A-Za-z]{2,}(?!\S)", b.text)
            if m:
                return b, m.start(), m.end()
    raise AssertionError("no paragraph word")


def _attribute(doc: Document, n: int = 1) -> None:
    from paperparse.model import InlineMathInfo
    doc.pipeline = doc.pipeline.model_copy(update={"inline_math": InlineMathInfo(
        model="ocr-x", license_name="L", license_url="https://x.org/L", n_latex=n)})


def test_inline_latex_valid_and_attributed_is_clean(base):
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=b.text[s:e])]
    _attribute(doc)
    p = problems(verify(doc, atoms, lex))
    assert p["inline_latex_mismatch"] == 0 and p["inline_math_unattributed"] == 0


def test_inline_latex_tampered_is_an_error(base):
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=b.text[s:e] + "2")]
    _attribute(doc)
    diags = [d for d in verify(doc, atoms, lex) if d.code == "inline_latex_mismatch"]
    assert len(diags) == 1 and diags[0].severity == "error" and diags[0].block_id == b.id
    assert "skeleton" in diags[0].message


def test_inline_latex_on_other_kind_or_out_of_range(base):
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="italic", latex=b.text[s:e]),
              InlineAnn(start=len(b.text), end=len(b.text) + 3, kind="math", latex="x")]
    _attribute(doc, 2)
    assert problems(verify(doc, atoms, lex))["inline_latex_mismatch"] == 2


def test_inline_latex_unattributed_is_an_error(base):
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=b.text[s:e])]
    p = problems(verify(doc, atoms, lex))
    assert p["inline_math_unattributed"] == 1 and p["inline_latex_mismatch"] == 0
    from paperparse.model import InlineMathInfo
    doc.pipeline = doc.pipeline.model_copy(update={"inline_math": InlineMathInfo(
        model="ocr-x", license_name="L", license_url=" ", n_latex=1)})
    assert problems(verify(doc, atoms, lex))["inline_math_unattributed"] == 1


def test_no_latex_no_inline_diagnostics(base):
    doc, atoms, lex = base
    codes = {d.code for d in verify(doc, atoms, lex)}
    assert not codes & {"inline_latex_mismatch", "inline_math_unattributed"}


def test_inline_latex_strict_rules_in_verify(base):
    """10b: a string that passes the phase-P guard but fails S0-S5 (here S1, the reviewer's
    first reproduction) forced into an annotation gives inline_latex_mismatch."""
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    w = b.text[s:e]
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=w + r"\text{ привет мир ١٢}")]
    _attribute(doc)
    diags = [d for d in verify(doc, atoms, lex) if d.code == "inline_latex_mismatch"]
    assert len(diags) == 1 and "charset" in diags[0].message


def test_inline_latex_on_a_table_cell(base):
    """The table-cell owner branch: checked against the cell's text."""
    doc, atoms, lex = base
    good = Cell(r=0, c=0, text="x ≤ 3", bbox=None,
                anns=[InlineAnn(start=0, end=5, kind="math", latex=r"x \le 3")])
    bad = Cell(r=0, c=1, text="x ≤ 3", bbox=None,
               anns=[InlineAnn(start=0, end=5, kind="math", latex=r"x \le 4")])
    doc.tables = [make_table([good, bad])]
    _attribute(doc, 2)
    diags = [d for d in verify(doc, atoms, lex) if d.code == "inline_latex_mismatch"]
    assert len(diags) == 1 and "cell [0,1]" in diags[0].message and "skeleton" in diags[0].message


@pytest.mark.parametrize("tmpl,cls", [
    (r"\phantom{{{w}}}", "command"),   # PKG-125 C1
    ("{w}\\ %", "shape"),              # C2
    ("{w}‰", "number"),           # C3
    (r"\neg {w}", "negation"),         # C4
    ("{w}`", "shape"),                 # C5
])
def test_inline_latex_pkg125_rules_in_verify(base, tmpl, cls):
    """PKG-125: a stored string of each new kind (accepted by the phase-P guard) forced into
    an annotation gives inline_latex_mismatch with the rule's class."""
    from paperparse.inline_overlay import guard
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    w = b.text[s:e]
    latex = tmpl.format(w=w)
    assert guard(w, latex, strict=False)[0] == "accepted"
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=latex)]
    _attribute(doc)
    diags = [d for d in verify(doc, atoms, lex) if d.code == "inline_latex_mismatch"]
    assert len(diags) == 1 and cls in diags[0].message


@pytest.mark.parametrize("make", [
    lambda w: w[0] + "&" + w[1:],               # PKG-125c C9
    lambda w: w[0] + "#" + w[1:],               # C9
    lambda w: w[0] + "~" + w[1:],               # C9
    lambda w: w[0] + "^^" + w[1:],              # C10
    lambda w: w + "_",                          # C10
    lambda w: w[0] + "^{" + w[1:] + "}^{}",     # C11
    lambda w: w[0] + "^{" + w[1:] + "}_{}^{}",  # C11
])
def test_inline_latex_pkg125c_rules_in_verify(base, make):
    """PKG-125c: a stored string of each new kind (accepted by the phase-P guard) forced into
    an annotation gives inline_latex_mismatch with the class `shape`."""
    from paperparse.inline_overlay import guard
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    w = b.text[s:e]
    latex = make(w)
    assert guard(w, latex, strict=False)[0] == "accepted"
    assert guard(w, latex)[0] == "shape"
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=latex)]
    _attribute(doc)
    diags = [d for d in verify(doc, atoms, lex) if d.code == "inline_latex_mismatch"]
    assert len(diags) == 1 and "shape" in diags[0].message


@pytest.mark.parametrize("make", [
    lambda w: "{" + w[0] + "^{" + w[1:] + "}^{}}",       # PKG-125d C12
    lambda w: w[0] + r"^\mathrm{" + w[1:] + "}^{}",      # C13
    lambda w: w[0] + "^{" + w[1:] + "}'",                # C14
    lambda w: w + "\\\\,%",                              # renderer kind `3\\,%`: C7 (a)
])
# (`3\ %`, `x^^2`, `x^2^3` are the PKG-125 / PKG-125c verify cases above)
def test_inline_latex_pkg125d_rules_in_verify(base, make):
    """PKG-125d: a stored string of each new kind (accepted by the phase-P guard) forced into
    an annotation gives one inline_latex_mismatch with the class `shape`."""
    from paperparse.inline_overlay import guard
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    w = b.text[s:e]
    latex = make(w)
    assert guard(w, latex, strict=False)[0] == "accepted"
    assert guard(w, latex)[0] == "shape"
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=latex)]
    _attribute(doc)
    diags = [d for d in verify(doc, atoms, lex) if d.code == "inline_latex_mismatch"]
    assert len(diags) == 1 and "shape" in diags[0].message


def test_inline_latex_pkg125d_unbalanced_brace_in_verify(base):
    """PKG-125d: a stored string with an unbalanced brace (refused by the renderer's brace
    check; `shape` already in the guard's pre-strict check) gives one inline_latex_mismatch
    with `shape`."""
    from paperparse.inline_overlay import guard
    doc, atoms, lex = base
    b, s, e = _word_block(doc)
    w = b.text[s:e]
    latex = w[0] + "^{" + w[1:]
    assert guard(w, latex, strict=False)[0] == "shape"
    b.anns = [*b.anns, InlineAnn(start=s, end=e, kind="math", latex=latex)]
    _attribute(doc)
    diags = [d for d in verify(doc, atoms, lex) if d.code == "inline_latex_mismatch"]
    assert len(diags) == 1 and "shape" in diags[0].message
