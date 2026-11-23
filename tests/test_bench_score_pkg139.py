"""PKG-20261123-139: scorer tolerances M1 (single-cell table rows), M3 (U+FFFA in expected
table texts), M4 (dotted caption labels). Invented tables and captions only."""

from __future__ import annotations

import random
from typing import Any

import pytest
from test_bench_score import T, cell, figure, mk_doc, run, table

from paperparse.bench import score as S
from paperparse.bench.predview import PredView
from paperparse.bench.tablegrid import build_grid, neighbour, single_cell_rows, vertical_walk

SWITCHES = ("SINGLE_CELL_ROWS", "STRIP_REF_MARK", "DOTTED_CAPTION_LABELS")


@pytest.fixture
def off(monkeypatch):
    """All three PKG-139 switches off (the scorer as before PKG-139)."""
    for k in SWITCHES:
        monkeypatch.setattr(S, k, False)


def _switch(on: bool) -> None:
    for k in SWITCHES:
        setattr(S, k, on)


# ---------------------------------------------------------------- invented tables

N_COLS = 5
TITLE = "Group A"
WIDTH = {"one": 1, "partial": 3, "full": N_COLS}


def _rows(title_cs: int, title_r: int = 2, extra_titles: tuple[tuple[int, str, int], ...] = (),
          blank_below: bool = False) -> list[Any]:
    """5 columns: header row 0, body rows; a title row at `title_r` with column span
    `title_cs`; further title rows from `extra_titles` (row, text, cs)."""
    body = {0: ["Model", "P", "R", "F", "Avg"],
            1: ["base", "1.0", "2.0", "3.0", "2.0x"],
            3: ["ours", "4.0", "5.0", "6.0", "5.0x"],
            4: ["big", "7.0", "8.0", "9.0", "8.0x"]}
    titles = {title_r: (TITLE, title_cs), **{r: (t, cs) for r, t, cs in extra_titles}}
    cells: list[Any] = []
    n_rows = 1 + max(max(body), max(titles))
    k = 0
    for r in range(n_rows):
        if r in titles:
            t, cs = titles[r]
            cells.append(cell(r, 0, t, cs=cs))
            continue
        vals = body.get(r) or [f"v{r}{c}" for c in range(N_COLS)]
        for c, v in enumerate(vals):
            if blank_below and r == title_r + 1 and c == 0:
                v = ""
            cells.append(cell(r, c, v, hdr=(r == 0)))
            k += 1
    return cells


def _gold_tests(cells: list[Any], n_rows: int, label: str = "Table 1") -> list:
    """table_cell tests as test generation writes them: tablegrid.neighbour on the gold
    grid (left / right / up / down) and the first-column cell (left_heading)."""
    grid = build_grid(cells, n_rows, N_COLS)
    out = []
    for c in cells:
        if not c.text:
            continue
        params: dict[str, Any] = {"label": label, "cell": c.text}
        for key in ("left", "right", "up", "down"):
            n = neighbour(grid, c, key)
            if n is not None:
                params[key] = n.text
        if c.c > 0 and grid.at(c.r, 0) is not None and grid.at(c.r, 0).text:
            params["left_heading"] = grid.at(c.r, 0).text
        out.append(T("table_cell", **params))
    return out


def _doc(cells: list[Any], n_rows: int, header_rows: int = 1):
    return mk_doc([], tables=[table("Table 1", cells, n_rows, N_COLS, header_rows=header_rows)])


def _n_rows(cells: list[Any]) -> int:
    return max(c.r + c.rs for c in cells)


@pytest.mark.parametrize("gold_form", list(WIDTH))
@pytest.mark.parametrize("pred_form", list(WIDTH))
def test_title_row_nine_combinations_all_pass(gold_form, pred_form):
    gold, pred = _rows(WIDTH[gold_form]), _rows(WIDTH[pred_form])
    doc = _doc(pred, _n_rows(pred))
    tests = _gold_tests(gold, _n_rows(gold))
    assert len(tests) == 21
    bad = [(t.params, r.detail) for t in tests if not (r := run(t, doc)).passed]
    assert not bad


def test_title_row_mismatched_forms_fail_without_m1(off):
    # the tolerance does something: gold one column, prediction full width
    gold, pred = _rows(1), _rows(N_COLS)
    doc = _doc(pred, _n_rows(pred))
    failed = [t.params["cell"] for t in _gold_tests(gold, _n_rows(gold)) if not run(t, doc).passed]
    assert "5.0" in failed and "2.0" in failed and "ours" not in failed


def test_single_cell_rows_found_at_every_width():
    for cs in (1, 3, N_COLS):
        cells = _rows(cs)
        g = build_grid(cells, _n_rows(cells), N_COLS)
        rows = single_cell_rows(cells, g)
        assert list(rows) == [2] and rows[2].text == TITLE


def test_lone_value_in_later_column_is_not_a_single_cell_row():
    # row 2 holds one value in column 2: its column stays scored
    cells = [c for c in _rows(1) if c.r != 2] + [cell(2, 2, "lone")]
    g = build_grid(cells, 5, N_COLS)
    assert single_cell_rows(cells, g) == {}
    shifted = [c for c in _rows(1) if c.r != 2] + [cell(2, 1, "lone")]
    doc = _doc(shifted, 5)
    for t in _gold_tests(cells, 5):
        if t.params["cell"] in ("lone", "5.0"):
            r = run(t, doc)
            assert r.passed is False, t.params  # a column shift still fails


def test_row_covered_by_row_span_from_above_is_not_a_single_cell_row():
    cells = [cell(0, 0, "Model"), cell(0, 1, "P"), cell(0, 2, "note", rs=2),
             cell(1, 0, "Title"), cell(1, 1, ""),
             cell(2, 0, "a"), cell(2, 1, "b"), cell(2, 2, "c")]
    g = build_grid(cells, 3, 3)
    assert single_cell_rows(cells, g) == {}
    # without the row span it is one
    cells[2] = cell(0, 2, "note")
    g = build_grid(cells, 3, 3)
    assert list(single_cell_rows(cells, g)) == [1]


def test_single_cell_rows_need_two_columns_and_rs_one():
    cells = [cell(0, 0, "a"), cell(1, 0, "b")]
    assert single_cell_rows(cells, build_grid(cells, 2, 1)) == {}
    cells = [cell(0, 0, "a", rs=2), cell(0, 1, "x"), cell(2, 0, "b"), cell(2, 1, "y")]
    assert single_cell_rows(cells, build_grid(cells, 3, 2)) == {}


def test_two_title_rows_in_sequence():
    for gcs in (1, N_COLS):
        for pcs in (1, N_COLS):
            gold = _rows(gcs, title_r=2, extra_titles=((3, "Sub a", gcs),))
            pred = _rows(pcs, title_r=2, extra_titles=((3, "Sub a", pcs),))
            # body row 3 is replaced by the second title; add a body row 5
            gold += [cell(5, c, f"w{c}") for c in range(N_COLS)]
            pred += [cell(5, c, f"w{c}") for c in range(N_COLS)]
            g = build_grid(pred, _n_rows(pred), N_COLS)
            assert list(single_cell_rows(pred, g)) == [2, 3]
            doc = _doc(pred, _n_rows(pred))
            bad = [t.params for t in _gold_tests(gold, _n_rows(gold)) if not run(t, doc).passed]
            assert not bad, (gcs, pcs, bad)
    # the walk notes both titles, nearest first
    pred = _rows(1, title_r=2, extra_titles=((3, "Sub a", 1),))
    g = build_grid(pred, _n_rows(pred), N_COLS)
    x = next(c for c in pred if c.text == "8.0")
    stop, noted = vertical_walk(g, x, "up", single_cell_rows(pred, g))
    assert stop.text == "2.0" and [c.text for c in noted] == ["Sub a", TITLE]


def test_title_row_in_header_is_top_heading_for_every_column(off):
    # row 0: a title in the header; rows 1-4: the body of _rows without its title row
    body = [c for c in _rows(1) if c.r != 2]
    cells = [cell(0, 0, "Results on X")] + [
        cell({0: 1, 1: 2, 3: 3, 4: 4}[c.r], c.c, c.text, hdr=c.is_header) for c in body]
    doc = _doc(cells, _n_rows(cells), header_rows=2)
    t = T("table_cell", label="Table 1", cell="5.0", top_heading="Results on X")
    assert run(t, doc).passed is False  # switches off
    S.SINGLE_CELL_ROWS = True
    for v in ("1.0", "5.0", "9.0", "8.0x"):
        t = T("table_cell", label="Table 1", cell=v, top_heading="Results on X")
        assert run(t, doc).passed is True, v
    # outside the header it is not a top heading
    doc2 = _doc(cells, _n_rows(cells), header_rows=0)
    assert run(T("table_cell", label="Table 1", cell="5.0", top_heading="Results on X"),
               doc2).passed is False


def test_title_cell_own_up_down_at_either_extent(off):
    # gold: the title at full width; the row below has an empty first column
    gold = _rows(N_COLS, blank_below=True)
    pred = _rows(1, blank_below=True)
    t = next(x for x in _gold_tests(gold, 5) if x.params["cell"] == TITLE)
    assert t.params["down"] == "4.0" and t.params["up"] == "base"
    doc = _doc(pred, 5)
    assert run(t, doc).passed is False  # cs 1, down walks column 0 to "big"
    S.SINGLE_CELL_ROWS = True
    assert run(t, doc).passed is True
    # the other way round (gold one column over an empty first column, prediction at
    # full width) is not covered: decision 2 accepts the stored and the full extent only
    gold, pred = _rows(1, blank_below=True), _rows(N_COLS, blank_below=True)
    t = next(x for x in _gold_tests(gold, 5) if x.params["cell"] == TITLE)
    assert t.params["down"] == "big"
    assert run(t, _doc(pred, 5)).passed is False


def test_title_cell_own_up_down_wrong_text_still_fails():
    pred = _rows(1)
    t = T("table_cell", label="Table 1", cell=TITLE, up="nothing", down="ours")
    r = run(t, _doc(pred, 5))
    assert r.passed is False and r.subchecks["up"] is False and r.subchecks["down"] is True


def test_walk_stops_at_first_other_row():
    # a wrong value above the title is not accepted: the walk stops at row 1
    pred = _rows(1)
    t = T("table_cell", label="Table 1", cell="5.0", up="R")
    assert run(t, _doc(pred, 5)).passed is False


# ---------------------------------------------------------------- M3

def test_ref_mark_removed_from_cell_and_relation(off):
    cells = [cell(0, 0, "see Fig. 3"), cell(0, 1, "Sec. 2"), cell(1, 0, "a"), cell(1, 1, "b")]
    doc = mk_doc([], tables=[table("Table 1", cells, 2, 2, header_rows=0)])
    t1 = T("table_cell", label="Table 1", cell="see ￺Fig. 3￺", right="Sec. 2")
    t2 = T("table_cell", label="Table 1", cell="see Fig. 3", right="￺Sec. 2￺",
           down="a")
    assert run(t1, doc).passed is False and run(t2, doc).passed is False
    S.STRIP_REF_MARK = True
    assert run(t1, doc).passed is True
    r = run(t2, doc)
    assert r.passed is True and r.subchecks["right"] is True


# ---------------------------------------------------------------- M4

@pytest.mark.parametrize("caption,start", [
    ("Figure B.2. The training curve", "The training curve"),
    ("Table A.1: Results on the dev set", "Results on the dev set"),
    ("Fig. 3.1.2 Loss per step", "Loss per step"),
])
def test_dotted_caption_labels_tolerated(off, caption, start):
    assert S._caption_starts(caption, "x", start) is False
    S.DOTTED_CAPTION_LABELS = True
    assert S._caption_starts(caption, "x", start) is True


def test_dotted_caption_label_in_figure_test():
    doc = mk_doc([], figures=[figure("Figure B.2", 0, "Figure B.2. The training curve")])
    assert run(T("figure", page=0, label="Figure B.2", caption_start="The training curve"),
               doc).passed is True


def test_undotted_caption_unchanged():
    for on in (False, True):
        S.DOTTED_CAPTION_LABELS = on
        try:
            assert S._caption_starts("Figure 3. 2D maps of the input", "x", "2D maps") is True
            assert S._caption_starts("Figure 3. 2D maps of the input", "x", "maps of") is False
            assert S._caption_starts("Figure 3: The model", "x", "The model") is True
            assert S._caption_starts("Figure B.2. The curve", "x", "Something else") is False
        finally:
            S.DOTTED_CAPTION_LABELS = True


# ---------------------------------------------------------------- property

# PKG-139 phase D: predicted texts may hold U+FFFA too (a mark alone, a marked word)
ALPHA = ["", "", "a", "b", "c", "x y", "Group", "1.0", "\ufffaa\ufffa", "\ufffa"]


def _random_table(rng: random.Random):
    n_rows, n_cols = rng.randint(1, 6), rng.randint(1, 5)
    cells = []
    taken: set[tuple[int, int]] = set()
    for r in range(n_rows):
        if rng.random() < 0.3:  # a title-like row
            cs = rng.randint(1, n_cols)
            cells.append(cell(r, 0, rng.choice(ALPHA[2:]), cs=cs,
                              hdr=rng.random() < 0.3))
            taken |= {(r, k) for k in range(cs)}
            continue
        for c in range(n_cols):
            if (r, c) in taken or rng.random() < 0.15:
                continue
            rs = 1 if rng.random() < 0.8 else rng.randint(1, 3)
            cs = 1 if rng.random() < 0.8 else rng.randint(1, 3)
            cells.append(cell(r, c, rng.choice(ALPHA), rs=rs, cs=cs, hdr=rng.random() < 0.2))
            taken |= {(r + i, c + j) for i in range(rs) for j in range(cs)}
    if not cells:
        cells.append(cell(0, 0, "a"))
    return table("Table 1", cells, n_rows, n_cols, header_rows=rng.randint(0, 2))


def test_property_tolerances_only_add_passes():
    rng = random.Random(139)
    texts = [t for t in ALPHA if t] + ["\ufffa \ufffa", "z"]
    n_true_off = n_more = 0
    try:
        for _ in range(3000):
            tab = _random_table(rng)
            grid = S._pred_grid(tab)
            for c in tab.cells:
                p = {rel: rng.choice(texts) for rel in S._RELATIONS if rng.random() < 0.8}
                _switch(False)
                a = S._cell_relations(tab, grid, c, p, {})
                _switch(True)
                b = S._cell_relations(tab, grid, c, p, single_cell_rows(tab.cells, grid))
                for k, v in a.items():
                    n_true_off += v is True
                    assert v is not True or b[k] is True, (tab, c, p, k)
                    n_more += v is not True and b[k] is True
            # and the pass state of a whole test
            want = rng.choice(tab.cells)
            if want.text:
                params = {"label": "Table 1", "cell": want.text,
                          **{rel: rng.choice(texts) for rel in ("up", "down", "top_heading")
                             if rng.random() < 0.5}}
                doc = mk_doc([], tables=[tab])
                t = T("table_cell", **params)
                _switch(False)
                old = S.score_test(t, PredView(doc)).passed
                _switch(True)
                assert not old or S.score_test(t, PredView(doc)).passed
    finally:
        _switch(True)
    assert n_true_off > 1000 and n_more > 50


# ---------------------------------------------------------------- phase D (amendment a)

def test_m3_mark_in_predicted_text_matches_stored_expectation_on_and_off():
    cells = [cell(0, 0, "see \ufffaFig. 3\ufffa"), cell(0, 1, "b\ufffa"),
             cell(1, 0, "a"), cell(1, 1, "c")]
    doc = mk_doc([], tables=[table("Table 1", cells, 2, 2, header_rows=0)])
    t = T("table_cell", label="Table 1", cell="see \ufffaFig. 3\ufffa", right="b\ufffa", down="a")
    for on in (False, True):
        S.STRIP_REF_MARK = on
        try:
            assert run(t, doc).passed is True, on
        finally:
            S.STRIP_REF_MARK = True


def test_m3_marks_only_expectation_does_not_match_an_empty_cell():
    assert S._expected("\ufffa \ufffa") == ("\ufffa \ufffa",)
    assert S._expected("\ufffaA\ufffa") == ("\ufffaA\ufffa", "A")
    assert S._expected(None) is None
    cells = [cell(0, 0, ""), cell(0, 1, "x"), cell(1, 0, "y"), cell(1, 1, "")]
    doc = mk_doc([], tables=[table("Table 1", cells, 2, 2, header_rows=0)])
    assert run(T("table_cell", label="Table 1", cell="\ufffa"), doc).passed is False
    r = run(T("table_cell", label="Table 1", cell="x", left="\ufffa\ufffa", down="\ufffa"), doc)
    assert r.passed is False and r.subchecks["left"] is False and r.subchecks["down"] is False


def test_m1_grid_wider_than_n_cols():
    # the table says 1 column, its cells reach column 1: the scorer's grid has 2 columns,
    # so row 1 is a single-cell row and full width is cs 2
    cells = [cell(0, 0, "Model"), cell(0, 1, "P"), cell(1, 0, "Title"),
             cell(2, 0, "ours"), cell(2, 1, "4.0")]
    tab = table("Table 1", cells, 3, 1, header_rows=1)
    grid = S._pred_grid(tab)
    assert grid.n_cols == 2 and list(single_cell_rows(cells, grid)) == [1]
    doc = mk_doc([], tables=[tab])
    assert run(T("table_cell", label="Table 1", cell="4.0", up="Title"), doc).passed is True
    assert run(T("table_cell", label="Table 1", cell="4.0", up="P"), doc).passed is True


def test_m1_overlapped_cell_disqualifies_the_row():
    # the title is listed first and wins (2, 1) in the grid, but a non-empty cell from row 1
    # (rs 2) also covers that position: row 2 is not a single-cell row
    cells = [cell(0, 0, "Model"), cell(0, 1, "P"), cell(0, 2, "R"),
             cell(2, 0, "Title", cs=3), cell(1, 0, "base"), cell(1, 1, "x", rs=2),
             cell(1, 2, "1.0"), cell(3, 0, "ours"), cell(3, 1, "4.0"), cell(3, 2, "5.0")]
    g = build_grid(cells, 4, 3)
    assert g.at(2, 1).text == "Title"
    assert single_cell_rows(cells, g) == {}
    doc = mk_doc([], tables=[table("Table 1", cells, 4, 3, header_rows=1)])
    assert run(T("table_cell", label="Table 1", cell="5.0", up="1.0"), doc).passed is False


def test_two_candidate_cells_with_the_same_text():
    cells = [cell(0, 0, "dup"), cell(0, 1, "a"), cell(1, 0, "dup"), cell(1, 1, "b")]
    doc = mk_doc([], tables=[table("Table 1", cells, 2, 2, header_rows=0)])
    for right in ("a", "b"):
        for on in (False, True):
            _switch(on)
            try:
                assert run(T("table_cell", label="Table 1", cell="dup", right=right),
                           doc).passed is True, (right, on)
            finally:
                _switch(True)
    assert run(T("table_cell", label="Table 1", cell="dup", right="c"), doc).passed is False


def test_dotted_label_at_a_token_boundary():
    # today's pattern takes "Figure B." and the rest starts "2D maps": unchanged
    assert S._caption_starts("Figure B.2D maps of the input", "x", "2D maps") is True
    # the dotted id stops at the token boundary: "B.2" is taken and the rest starts "D maps"
    # (a gold caption start never begins inside a token; recorded as the rule's behaviour)
    assert S._caption_starts("Figure B.2D maps of the input", "x", "D maps") is True
    S.DOTTED_CAPTION_LABELS = False
    try:
        assert S._caption_starts("Figure B.2D maps of the input", "x", "D maps") is False
    finally:
        S.DOTTED_CAPTION_LABELS = True
