"""PKG-182: table selection and rendering, to_facts, strict tuple grounding."""

import copy

from enrich_helpers import HELPER_TABLE, PID_A, RESULTS, SHA_A, make_corpus, make_enrich_doc
from results_helpers import facts_answer, grid_lines

from paperparse_ext.enrich import prompt_facts as pf
from paperparse_ext.enrich import store
from paperparse_ext.enrich.schema import validate
from paperparse_ext.enrich.tables import grid, numeric_cells


def _table(doc, oid):
    return next(t for t in doc["tables"] if t["id"] == oid)


def test_selection_largest_first_with_caption():
    doc = make_enrich_doc()
    sel = pf.select_tables(doc)
    assert [t["object_id"] for t in sel] == [HELPER_TABLE, RESULTS]
    assert sel[0]["n_numeric"] == 40 and sel[1]["n_numeric"] == 8
    assert pf.select_tables(doc, max_tables=1) == sel[:1]
    nocap = copy.deepcopy(doc)
    _table(nocap, RESULTS)["caption_id"] = None
    assert [t["object_id"] for t in pf.select_tables(nocap)] == [HELPER_TABLE]


def test_render_is_deterministic_and_coordinates_match_cells():
    doc = make_enrich_doc()
    a, info = pf.render_table_input(doc, RESULTS)
    b, _ = pf.render_table_input(copy.deepcopy(doc), RESULTS)
    assert a == b and not info["windowed"]
    assert a.startswith("Paper: Synthetic Paper on Widgets\nSection: 3 Method › 3.1 Details\n"
                        "Caption: Table 2: Results on WidgetSet (Italian).\nMentions: As Table 2 shows")
    g = grid_lines(a)
    for cell in numeric_cells(_table(doc, RESULTS)):  # every numeric cell is shown at its coordinates
        assert g[cell["row"]][cell["col"]] == grid(_table(doc, RESULTS))[cell["row"]][cell["col"]]
    assert "r3 | c0: Ours | c1: **61.2** | c2: 60.4" in a


def test_window_rule_on_an_oversized_table():
    doc = make_enrich_doc()
    rows = "".join("<tr>" + "".join(f"<td>{r}.{c}</td>" if c else f"<td>sys{r}</td>" for c in range(25)) + "</tr>"
                   for r in range(70))
    t = _table(doc, RESULTS)
    t["html"] = "<table><tr>" + "".join(f"<th>h{c}</th>" for c in range(25)) + "</tr>" + rows + "</table>"
    text, info = pf.render_table_input(doc, RESULTS, max_chars=200_000)
    g = grid_lines(text)
    assert info["windowed"] and info["rows"] == 71 and info["cols"] == 25
    assert max(g) == pf.WINDOW_ROWS - 1 and max(max(r) for r in g.values()) == pf.WINDOW_COLS - 1
    assert "[cut: the table has 71 rows × 25 columns; only rows r0–r59 and columns c0–c19 are shown]" in text
    small, info2 = pf.render_table_input(doc, RESULTS)  # the character budget drops trailing rows, marked
    assert len(small) <= pf.DEFAULT_MAX_CHARS and info2["rows_dropped"] > 0 and "not shown]" in small


def test_to_facts_builds_schema_facts_unrepaired():
    doc = make_enrich_doc()
    g = grid(_table(doc, RESULTS))
    ans = {"facts": [{"row": 3, "col": 2, "value": "60.4", "metric": "F0.5", "task": "", "dataset": "WidgetSet",
                      "language": "", "split": "", "system": "Ours", "is_own": True, "row_header": "Ours",
                      "col_header": "F0.5"},
                     {"row": 2, "col": 1, "value": "50.1", "metric": "P", "task": "", "dataset": "", "language": "",
                      "split": "", "system": "", "is_own": None, "row_header": "", "col_header": ""}]}
    facts = pf.to_facts({"object_id": RESULTS, "grid": g}, ans)
    assert facts[0]["quote"] == "60.4" and facts[0]["locator"] == {
        "object_id": RESULTS, "row": 3, "col": 2, "row_header": "Ours", "col_header": "F0.5"}
    assert facts[0]["is_own"] is True and "task" not in facts[0] and facts[1]["locator"]["row_header"] is None
    rec = pf.make_record(PID_A, facts, pf.profile("m"), {"tokens_in": 1, "tokens_out": 1})
    assert validate(rec) == []
    bad = pf.make_record(PID_A, pf.to_facts({"object_id": RESULTS, "grid": g}, {"rows": []}), pf.profile("m"), None)
    assert validate(bad)  # a malformed answer is rejected, not repaired


def test_short_cell_quote_is_its_row():
    g = [["System", "Acc"], ["Ours", "8"]]
    f = pf.to_facts({"object_id": "t", "grid": g}, {"facts": [dict(row=1, col=1, value="8", metric="Acc", task="",
                                                                    dataset="", language="", split="", system="",
                                                                    is_own=None, row_header="Ours", col_header="Acc")]})
    assert f[0]["quote"] == "Ours 8"


def _put(corpus, items):
    doc, _ = store.load_doc(corpus, PID_A)
    g = grid(_table(doc, RESULTS))
    rec = pf.make_record(PID_A, pf.to_facts({"object_id": RESULTS, "grid": g}, {"facts": items}), pf.profile("m"),
                         {"tokens_in": 1, "tokens_out": 1})
    return store.put(corpus, rec)


def _item(**kw):
    it = {"row": 3, "col": 2, "value": "60.4", "metric": "F0.5", "task": "grammatical error correction",
          "dataset": "WidgetSet", "language": "Italian", "split": "", "system": "Ours", "is_own": True,
          "row_header": "Ours", "col_header": "F0.5"}
    it.update(kw)
    return it


def test_one_grounded_two_ungrounded_only_grounded_indexed(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    rec = _put(corpus, [_item(), _item(value="61.4"), _item(col_header="Test")])
    assert [f["grounded"] for f in rec["facts"]] == [True, False, False]
    assert rec["stats"]["facts_grounded"] == 1
    t = rec["facts"][0]["checks"]["tuple"]
    assert t["ok"] and t["label_source"] == "stated" and t["support"]["task"] == "paper"
    assert rec["facts"][1]["checks"]["tuple"]["why"][:2] == ["ground", "value not verbatim in the cell"]
    assert "column header" in rec["facts"][2]["checks"]["tuple"]["why"]
    got = store.facts(corpus, task="grammatical error correction")
    assert [x["fact_id"] for x in got] == [f"{PID_A}:f001"] and got[0]["label_source"] == "stated"


def test_strict_rule_cases(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    rec = _put(corpus, [
        _item(row=3, col=1, value="61.20", col_header="P", metric="P"),  # numerically equal, not verbatim
        _item(row=3, col=1, value="61.2", col_header="P", metric="P"),   # **61.2**: verbatim after emphasis
        _item(row_header="Our"),                                         # a substring of "Ours" (ground accepts it)
        _item(row_header=""),                                            # the row has a label: it must be stated
        _item(metric="accuracy"),                                        # a metric nobody shows
        _item(dataset="CoNLL-2014"),                                     # a dataset nobody shows
        _item(task="spelling correction"),                               # an inferred task: kept, marked
        _item(row=2, col=4, value="49.9", row_header="Baseline", system="Baseline", col_header="F0.5"),
    ])
    ok = [f["grounded"] for f in rec["facts"]]
    assert ok == [False, True, False, False, False, False, True, True]
    assert rec["facts"][6]["checks"]["tuple"]["label_source"] == "inferred"
    assert rec["facts"][0]["checks"]["tuple"]["value_verbatim"] is False
    t = rec["facts"][7]["checks"]["tuple"]
    assert t["support"]["system"] == "cell" and t["support"]["metric"] == "cell" and t["support"]["dataset"] == "context"
    assert t["row_labels"] == ["Baseline"] and t["col_path"] == ["Test", "F0.5"]  # bare numbers dropped


def test_names_must_belong_to_the_cell_swaps(tmp_path):
    """B1: a label of another row or column is rejected even though the table shows it."""
    corpus = make_corpus(tmp_path, (SHA_A,))
    rec = _put(corpus, [
        _item(row=2, col=2, value="48.0", row_header="Baseline", system="Ours", col_header="F0.5"),   # row swap
        _item(row=2, col=1, value="50.1", row_header="Baseline", system="Baseline", col_header="P",
              metric="F0.5"),                                                                       # column swap
        _item(row=2, col=1, value="50.1", row_header="Baseline", system="Baseline", col_header="P",
              metric="P", dataset="Ours"),                                                          # row label as dataset
        _item(row=2, col=2, value="48.0", row_header="Baseline", system="Baseline", col_header="F0.5"),  # control
        _item(row=2, col=1, value="50.1", row_header="Baseline", system="Baseline", col_header="P", metric="P"),
    ])
    assert [f["grounded"] for f in rec["facts"]] == [False, False, False, True, True]
    assert [f["checks"]["tuple"]["conflicts"] for f in rec["facts"][:3]] == [["system"], ["metric"], ["dataset"]]
    assert "name of another row or column" in rec["facts"][0]["checks"]["tuple"]["why"]


def test_latex_and_subscript_folding_on_both_sides(tmp_path):
    from results_helpers import add_doc
    doc = make_enrich_doc(SHA_A)
    cap = next(b for b in doc["blocks"] if b["id"] == _table(doc, RESULTS)["caption_id"])
    cap["md"] = cap["text"] = "Table 2: CO<sub>2</sub>e and $\\text{Amp}_\\alpha$ on WidgetSet."
    corpus = tmp_path / "corpus"
    add_doc(corpus, tmp_path, doc, "a")
    rec = _put(corpus, [_item(metric="CO2e", task="", language=""),
                        _item(metric="$\\text{Amp}_\\alpha$", task="", language=""),
                        _item(metric="Amp_alpha", task="", language=""),
                        _item(metric="CO3e", task="", language="")])
    assert [f["grounded"] for f in rec["facts"]] == [True, True, True, False]
    from paperparse_ext.enrich.prompt_facts import name_norm
    assert name_norm("CO<sub>2</sub>e") == "co2e" and name_norm("\\textbf{Acc}") == "acc"


def test_facts_answer_helper_grounds_all(tmp_path):
    corpus = make_corpus(tmp_path, (SHA_A,))
    doc, _ = store.load_doc(corpus, PID_A)
    text, _ = pf.render_table_input(doc, RESULTS)
    ans = facts_answer(pf.messages(text)[1]["content"])
    assert len(ans["facts"]) == 8
    rec = _put(corpus, ans["facts"])
    assert rec["stats"]["facts_grounded"] == 8, [f["checks"]["tuple"] for f in rec["facts"] if not f["grounded"]]


def test_profile_and_hash():
    p = pf.profile("Qwen/Qwen3.8-27B")
    assert p["prompt"] == "facts/v1" and p["params"]["temperature"] == 0.0 and p["params"]["tables_per_paper"] == 12
    assert pf.profile("m", tables_per_paper=2)["params"]["tables_per_paper"] == 2
    assert pf.is_facts_profile(p) and pf.is_facts_profile("facts-v1__x") and not pf.is_facts_profile("meta-v1__x")
    assert len(pf.PROMPT_SHA256) == 64
    s = pf.SCHEMA_JSON["properties"]["facts"]
    assert s["maxItems"] == 150 and all("maxLength" in v for v in s["items"]["properties"].values()
                                         if v.get("type") == "string")


def test_numeric_row_label_and_header_path_metric(tmp_path):
    from results_helpers import add_doc
    doc = make_enrich_doc(SHA_A)
    _table(doc, RESULTS)["html"] = ("<table><tr><th>Nodes</th><th>Energy</th></tr><tr><th></th><th>uJ</th></tr>"
                                    "<tr><td>2</td><td>10914</td></tr><tr><td>4</td><td>20031</td></tr></table>")
    corpus = tmp_path / "corpus"
    add_doc(corpus, tmp_path, doc, "a")
    rec = _put(corpus, [_item(row=2, col=1, value="10914", row_header="2", col_header="Energy / uJ",
                              metric="Energy / uJ", task="", dataset="", language="", system="")])
    assert rec["facts"][0]["grounded"], rec["facts"][0]["checks"]


def test_header_path_structure_first_fixtures():
    """B2: non-bare numeric cells are headers only inside the structural header rows (n_head)."""
    from paperparse_ext.enrich.tables import bare_number, header_path
    fx = {  # (grid, n_head) -> header path of the last row's cells
        "all-percent": ([["System", "Acc", "F1"], ["A", "80%", "70%"], ["B", "85%", "75%"], ["C", "90%", "78%"]], 1),
        "plus-minus": ([["System", "Acc"], ["A", "80.1±0.2"], ["B", "85.3±0.1"], ["C", "90.0±0.4"]], 1),
        "paren-std": ([["System", "Acc", "F1"], ["A", "80.1 (0.2)", "70.3 (0.1)"], ["C", "90.0 (0.4)", "77 (1.0)"]], 1),
        "label+value": ([["System", "Params", "Acc"], ["A", "110M", "80%"], ["B", "340M", "85%"], ["C", "12", "90%"]], 1),
        "year header": ([["Model", "2019", "2020"], ["", "BLEU (%)", "top-1 %"], ["A", "27.3", "28.1"],
                         ["B", "30", "31"]], 2),
        "group row": ([["System", "Dev", "Test"], ["A", "80%", "70%"], ["Large models", "", ""], ["B", "85%", "75%"]], 1),
        "k-header": ([["Method", "$k = 0$", "80%"], ["A", "68.1", "5,926"], ["B", "70.2", "6,001"]], 1),
    }
    got = {k: [header_path(g, len(g) - 1, c, nh) for c in range(1, len(g[0]))] for k, (g, nh) in fx.items()}
    assert got == {"all-percent": [["Acc"], ["F1"]], "plus-minus": [["Acc"]], "paren-std": [["Acc"], ["F1"]],
                   "label+value": [["Params"], ["Acc"]], "year header": [["BLEU (%)"], ["top-1 %"]],
                   "group row": [["Dev"], ["Test"]], "k-header": [["$k = 0$"], ["80%"]]}
    assert header_path(fx["year header"][0], 3, 1, 2) == ["BLEU (%)"]  # a bare year is never a header
    assert header_path(fx["all-percent"][0], 3, 1, 0) == ["Acc"]  # n_head 0: no numeric-looking header at all
    assert [bare_number(x) for x in ("61.5", "**90.1**", "5,926", "80%", "$k = 0$", "F0.5")] == [
        True, True, True, False, False, False]


def test_group_heading_rows_count_even_with_a_number():
    from paperparse_ext.enrich.tables import header_path
    g = [["System", "Acc"], ["Results (2019)", ""], ["A", "80.1"], ["Phase 2", ""], ["B", "85.3"],
         ["C 2", "12"], ["D", "90.0"]]
    assert header_path(g, 6, 0, 1) == ["System", "Results (2019)", "A", "Phase 2", "B"]  # headings (+ labels)
    assert "C 2" not in header_path(g, 6, 0, 1)  # a label with a digit in a data row is not a heading
    assert header_path(g, 6, 1, 1) == ["Acc"]  # the headings are in column 0; "12" is data
    g2 = [["System", "Acc"], ["2019", ""], ["A", "80.1"]]
    assert header_path(g2, 2, 0, 1) == ["System"]  # a bare number alone in a row is not a heading
    g3 = [["System", "Acc", "F1"], ["A", "110M", "80%"], ["B", "340M", "85%"]]
    assert header_path(g3, 2, 1, 1) == ["Acc"]  # a value with a unit in a data row stays data


def test_header_rows_from_structure():
    from paperparse_ext.enrich.tables import header_rows
    th = "<table><tr><th>M</th><th>80%</th></tr><tr><th></th><th>$k=0$</th></tr><tr><td>A</td><td>1</td></tr></table>"
    thead = ("<table><thead><tr><td>M</td><td>80%</td></tr></thead><tbody><tr><td>A</td><td>90%</td></tr>"
             "</tbody></table>")
    plain = "<table><tr><td>M</td><td>80%</td></tr><tr><td>A</td><td>90%</td></tr></table>"
    pipe = "| M | 2019 |\n| | BLEU |\n|---|---|\n| A | 27.3 |"
    assert header_rows({"html": th}) == 2 and header_rows({"html": thead}) == 1
    assert header_rows({"html": plain}) == 1 and header_rows({"md": pipe, "html": ""}) == 2
    assert header_rows({"md": "| A | 1 |\n| B | 2 |", "html": ""}) == 1


def test_numeric_looking_column_header_grounds(tmp_path):
    from results_helpers import add_doc
    doc = make_enrich_doc(SHA_A)
    _table(doc, RESULTS)["html"] = ("<table><thead><tr><th>Method</th><th>$k = 0$</th><th>80%</th></tr></thead>"
                                    "<tr><td>FARCH</td><td>68.1</td><td>5,926</td></tr>"
                                    "<tr><td>Other</td><td>70.2</td><td>6,001</td></tr></table>")
    corpus = tmp_path / "corpus"
    add_doc(corpus, tmp_path, doc, "a")
    rec = _put(corpus, [_item(row=1, col=1, value="68.1", row_header="FARCH", col_header="$k = 0$", metric="F0.5",
                              task="", dataset="", language="", system=""),
                        _item(row=1, col=2, value="5,926", row_header="FARCH", col_header="80%", metric="F0.5",
                              task="", dataset="", language="", system="")])
    assert [f["grounded"] for f in rec["facts"]] == [True, True], [f["checks"] for f in rec["facts"]]
