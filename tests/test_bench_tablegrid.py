"""Tests for paperparse.bench.tablegrid and the testgen/scorer agreement on neighbours
(PKG-20261116-39 items 3 and 4)."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from test_bench_score import cell, mk_doc, table

from paperparse.bench.locate import PdfIndex
from paperparse.bench.predview import PredView
from paperparse.bench.schema import GoldCell, GoldDoc, GoldTable
from paperparse.bench.score import score_test
from paperparse.bench.tablegrid import MAX_POSITIONS, build_grid, neighbour
from paperparse.bench.testgen import align, generate
from paperparse.pdf.extract import extract


def gc(r: int, c: int, text: str, rs: int = 1, cs: int = 1) -> GoldCell:
    return GoldCell(r=r, c=c, rs=rs, cs=cs, text=text, has_math="￼" in text,
                    is_header=False)


# ---------------------------------------------------------------- tablegrid unit tests

def test_neighbour_basic_and_empty_skipped():
    cells = [gc(0, 0, "a"), gc(0, 1, ""), gc(0, 2, "c"), gc(1, 0, "d")]
    g = build_grid(cells, 2, 3)
    assert neighbour(g, cells[0], "right") is cells[2]
    assert neighbour(g, cells[2], "left") is cells[0]
    assert neighbour(g, cells[0], "down") is cells[3]
    assert neighbour(g, cells[3], "up") is cells[0]
    assert neighbour(g, cells[0], "left") is None and neighbour(g, cells[0], "up") is None


def test_neighbour_first_step_decides_lowest_index_wins():
    # A spans rows 0-1; at column 1 both rows hold a cell: the lowest row wins
    a, b, c = gc(0, 0, "A", rs=2), gc(0, 1, "B"), gc(1, 1, "C")
    g = build_grid([a, b, c], 2, 2)
    assert neighbour(g, a, "right") is b
    # only row 1 holds a non-empty cell at the first step: it decides over a farther one
    a, e, c, far = gc(0, 0, "A", rs=2), gc(0, 1, ""), gc(1, 1, "C"), gc(0, 2, "F")
    g = build_grid([a, e, c, far], 2, 3)
    assert neighbour(g, a, "right") is c


def test_build_grid_budget():
    with pytest.raises(ValueError):
        build_grid([gc(0, 0, "x", rs=1000, cs=1000)], 1000, 1000)
    big = [gc(r, 0, "x") for r in range(MAX_POSITIONS)]
    assert len(build_grid(big, MAX_POSITIONS, 1).occ) == MAX_POSITIONS
    with pytest.raises(ValueError):
        build_grid(big + [gc(0, 1, "y")], MAX_POSITIONS, 2)


def test_build_grid_clips_spans_to_grid():
    g = build_grid([gc(0, 0, "x", rs=5, cs=5)], 2, 2)
    assert set(g.occ) == {(0, 0), (0, 1), (1, 0), (1, 1)}


# ---------------------------------------------------------------- testgen <-> scorer

def _pdf(tmp_path: Path, lines: list[str]) -> PdfIndex:
    """One-page PDF with one text line per entry (spaced so each is its own block)."""
    doc = pymupdf.open()
    page = doc.new_page()
    for i, text in enumerate(lines):
        page.insert_text((72, 72 + 28 * i), text, fontsize=10)
    path = tmp_path / "t.pdf"
    doc.save(path)
    doc.close()
    return PdfIndex(extract(path))


def _gold(tables: list[GoldTable]) -> GoldDoc:
    return GoldDoc(paper_id="p", arxiv_id="0000.00000", html_source_url="u", title="T",
                   authors=[], elements=[], tables=tables, figures=[], footnotes=[],
                   equations=[], references=[], citations=[], urls=[], conversion_errors=0)


def _cells_of(index: PdfIndex, gold: GoldDoc) -> dict[str, dict]:
    al = align(gold, index, paper_id="p", pdf_id="arxiv")
    tests, _ = generate(gold, index, al, paper_id="p", pdf_id="arxiv", style="acl",
                        split="dev")
    return {t.params["cell"]: t for t in tests if t.type == "table_cell"}


def _pred(gold_tab: GoldTable, label: str) -> object:
    cells = [cell(c.r, c.c, c.text.replace("￻", ""), rs=c.rs, cs=c.cs)
             for c in gold_tab.cells]
    return table(label, cells, gold_tab.n_rows, gold_tab.n_cols, header_rows=0)


def test_cite_text_kept_in_cells_end_to_end(tmp_path):
    index = _pdf(tmp_path, ["Table 1: Results of the translation models here.",
                            "Model BLEU", "ByteNet [18] 23.75", "Deep-Att 39.2"])
    tab = GoldTable(id="T1", label="Table 1", caption="Results of the translation models here.",
                    n_rows=3, n_cols=2, header_rows=1, in_appendix=False, nested=False,
                    cells=[gc(0, 0, "Model"), gc(0, 1, "BLEU"),
                           gc(1, 0, "ByteNet ￻[18]￻"), gc(1, 1, "23.75"),
                           gc(2, 0, "Deep-Att"), gc(2, 1, "39.2")])
    tests = _cells_of(index, _gold([tab]))
    t = tests["ByteNet [18]"]
    assert t.params["cell"] == "ByteNet [18]"
    assert tests["23.75"].params["left"] == "ByteNet [18]"  # neighbour values keep it too
    assert not any("top_heading" in x.params for x in tests.values())
    view = PredView(mk_doc([], tables=[_pred(tab, "Table 1")]))
    for x in tests.values():
        r = score_test(x, view)
        assert r.passed is True, (x.params, r.detail)


def test_math_cell_is_not_eligible(tmp_path):
    index = _pdf(tmp_path, ["Table 1: Results of the translation models here.",
                            "alpha beta gamma delta"])
    tab = GoldTable(id="T1", label="Table 1", caption="Results of the translation models here.",
                    n_rows=1, n_cols=3, header_rows=0, in_appendix=False, nested=False,
                    cells=[gc(0, 0, "alpha"), gc(0, 1, "beta ￼"), gc(0, 2, "gamma")])
    tests = _cells_of(index, _gold([tab]))
    assert set(tests) == {"alpha", "gamma"}
    assert "right" not in tests["alpha"].params  # the math neighbour gives no value


def test_staggered_neighbours_agree(tmp_path):
    index = _pdf(tmp_path, [
        "Table 1: Staggered cells in a test table.",
        "Anchor Right0 Right1 Far1",
        "Table 2: Spanning header in a test table.",
        "Header Other Below1 Below2 xx9 yy9 zz9",
    ])
    # rs=2 cell: row 0 has an empty cell at column 1, row 1 has "Right1" there
    t1 = GoldTable(id="T1", label="Table 1", caption="Staggered cells in a test table.",
                   n_rows=2, n_cols=3, header_rows=0, in_appendix=False, nested=False,
                   cells=[gc(0, 0, "Anchor", rs=2), gc(0, 1, ""), gc(0, 2, "Right0"),
                          gc(1, 1, "Right1"), gc(1, 2, "Far1")])
    # cs=2 cell: column 0 is empty in row 1, column 1 holds "Below1" there
    t2 = GoldTable(id="T2", label="Table 2", caption="Spanning header in a test table.",
                   n_rows=3, n_cols=3, header_rows=0, in_appendix=False, nested=False,
                   cells=[gc(0, 0, "Header", cs=2), gc(0, 2, "Other"),
                          gc(1, 0, ""), gc(1, 1, "Below1"), gc(1, 2, "xx9"),
                          gc(2, 0, "Below2"), gc(2, 1, "yy9"), gc(2, 2, "zz9")])
    tests = _cells_of(index, _gold([t1, t2]))
    assert tests["Anchor"].params["right"] == "Right1"
    assert tests["Header"].params["down"] == "Below1"
    view = PredView(mk_doc([], tables=[_pred(t1, "Table 1"), _pred(t2, "Table 2")]))
    for x in tests.values():
        r = score_test(x, view)
        assert r.passed is True, (x.params, r.detail)
    # a prediction that puts "Right0" first in the anchor's rows fails the right check
    bad = [cell(0, 0, "Anchor", rs=2), cell(0, 1, "Right0"), cell(1, 1, "Right1"),
           cell(1, 2, "Far1")]
    r = score_test(tests["Anchor"], PredView(mk_doc([], tables=[table("Table 1", bad, 2, 3)])))
    assert r.passed is False and r.subchecks["right"] is False
