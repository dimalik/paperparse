import pytest
from enrich_helpers import HELPER_TABLE, RESULTS, RESULTS_GRID, RESULTS_GRID_RAW, make_enrich_doc

from paperparse_ext.enrich.tables import grid, label, number, numbers, numeric_cells


@pytest.mark.parametrize("text,want", [
    ("**61.2**", "61.2"), ("61,2", "61.2"), ("1,234", "1234"), ("1,234.5", "1234.5"), ("−3.5", "-3.5"),
    ("61.2 ± 0.3", "61.2"), ("BERT4", None), ("F0.5", None), ("GPT-4", None), ("2019a", None), ("", None),
    ("F0.5 61.2", "61.2"), ("$61.2$", "61.2"), ("`7`", "7"), ("1.2.3", None), ("1,23,4", None),
    ("–5", "-5"), (None, None)])
def test_number(text, want):
    assert number(text) == want


def test_numbers():
    assert numbers("F0.5 rose from 50.1 to **61,2** (GPT-4, 1,234 items)") == ["50.1", "61.2", "1234"]


def _table(tid):
    return next(t for t in make_enrich_doc()["tables"] if t["id"] == tid)


def test_grid_html_with_spans():
    assert grid(_table(RESULTS)) == RESULTS_GRID
    assert grid(_table(RESULTS), raw=True) == RESULTS_GRID_RAW


def test_colspan_filled_in_header_rows_only():
    html = ("<table><tr><td>Model</td><td colspan=\"2\">Dev</td></tr>"
            "<tr><td>A</td><td>1.0</td><td>2.0</td></tr>"
            "<tr><td colspan=\"3\">Note: averaged</td></tr>"
            "<tr><td>B</td><td colspan=\"2\">3.0</td></tr></table>")
    g = grid({"html": html, "md": ""})
    assert g == [["Model", "Dev", "Dev"], ["A", "1.0", "2.0"], ["Note: averaged", "", ""], ["B", "3.0", ""]]


def test_grid_pipe_fallback():
    g = grid(_table(HELPER_TABLE))
    assert len(g) == 41 and all(len(r) == 2 for r in g)
    assert g[0] == ["name", "value"] and g[1] == ["row0", "0"]


def test_grid_html_without_rows_falls_back():
    t = dict(_table(HELPER_TABLE), html="<p>no table</p>")
    assert len(grid(t)) == 41


def test_numeric_cells_two_row_header():
    cells = {(c["row"], c["col"]): c for c in numeric_cells(_table(RESULTS))}
    assert len(cells) == 8
    assert cells[(3, 1)] == {"row": 3, "col": 1, "value": "61.2", "row_header": "Ours", "col_header": "Dev / P"}
    assert cells[(2, 3)]["col_header"] == "Test / P"
    # the colspan header "Dev" covers columns 1 and 2
    assert cells[(2, 2)]["col_header"] == "Dev / F0.5"
    assert cells[(3, 4)]["col_header"] == "Test / F0.5"
    assert cells[(3, 4)]["value"] == "1234.5"


def test_label():
    assert label("Table 3: Results") == "Table 3"
    assert label("**Tab. IV** Scores") == "Table IV"
    assert label("Figure 2: x") is None
    assert label(None) is None
