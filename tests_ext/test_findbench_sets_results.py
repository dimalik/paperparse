"""PKG-20261127-180: QS-R / G-d — structure-first cells, values with < 3 significant characters never
sampled, queries never contain their value (retry, then drop), experiments rule, resume."""

from __future__ import annotations

import re

import sets_helpers as sh
from llm_helpers import FakeChat, fake_llm

from paperparse_ext.findbench import set_results as sr
from paperparse_ext.findbench.sets_common import DecisionLog


def test_table_cells_structure_and_sig_rule():
    md = ("| System | BLEU | chrF | Delta |\n|---|---|---|---|\n| baseline | 27.4 | 55.1 | 0.9 |\n"
          "| ours | 29.8 | 57.3 | 1.1 |")
    cells = sr.table_cells({"md": md, "html": ""}, "Table 1: x")
    assert {(c["row_header"], c["col_header"], c["text"]) for c in cells} >= {("baseline", "BLEU", "27.4"),
                                                                              ("ours", "Delta", "1.1")}
    assert sr.sig_chars("0.9") == 1 and sr.sig_chars("0.912") == 3 and sr.sig_chars("1,024") == 4
    nested = '<table><tr><td><table><tr><td>1</td></tr></table></td></tr></table>'
    assert sr.table_cells({"html": nested, "md": ""}, "") == []  # ambiguous: nothing
    assert sr.value_leaks("results with 27.4 BLEU", ["27.4"]) and not sr.value_leaks("ResNet-50 results", ["50.0"])


def test_candidates_never_sample_small_values_and_experiments_rule(tmp_path_factory):
    c = sh.corpus(sh.shared_index(tmp_path_factory))
    for seed in range(20):
        cands, counts = sr.candidates(c, seed)
        assert all(sr.sig_chars(x["cell"]["text"]) >= 3 for x in cands)
        assert all(x["cell"]["col_header"] != "Delta" for x in cands)
    assert counts["papers_experimental"] == 8  # astro-ph.GA papers are not sampled
    assert sr.experimental({"primary_category": "astro-ph.GA", "categories": []},
                           {"meta": {"paper_type": "analysis", "datasets": [{"name": "x"}]}})
    assert not sr.experimental({"primary_category": "math.AG", "categories": []}, None)


def test_queries_never_contain_their_value_retry_then_drop(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))

    def leaky(user, attempt):
        if "Row: " not in user:
            return sh.answer(user, attempt)
        row = user.split("Row: ", 1)[1].split("\n", 1)[0]
        if row == "baseline":  # always leaks a value of the baseline row
            return {"query": "results for the baseline on the widget benchmark, BLEU 27.4 or chrF 55.1"}
        return sh.answer(user, attempt)

    f = FakeChat(answer=leaky)
    with fake_llm(f):
        recs, st = sr.build(c, 20261127, 4, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f, tmp_path), model="M")
    assert len(recs) == 4 and st["dropped"].get("value", 0) >= 1
    for q in recs:
        g = q["gold"]
        assert not sr.value_leaks(q["query"], g["values"]) and g["value"] not in q["query"]
        assert q["source"]["locator"]["object_id"] and q["origin"] == "llm" and q["target"] == "result"
        assert q["gold"]["cell"]["row_header"] in q["query"] and q["gold"]["cell"]["col_header"] in q["query"]
        assert q["gold"]["block_ids"] and q["qid"].startswith("qsr-")
        assert sr.sig_chars(g["value"]) >= 3
    f2 = sh.fake()
    with fake_llm(f2):
        again, _ = sr.build(c, 20261127, 4, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f2, tmp_path), model="M")
    assert again == recs and f2.calls == []


def test_value_equivalents_and_identifiers():
    for q, v, leak in [("accuracy of 58 on x", "58.0", True), ("reaches 91.2% accuracy", "0.912", True),
                       ("about 2048 steps", "2,048", True), ("got .912", "0.912", True), ("gets 80.8", "0.8078", True),
                       ("ResNet-50 results", "50.0", False), ("BLEU-4 on WMT", "4.00", False),
                       ("30 epochs", "29.8", False), ("top 3 systems", "3.12", False)]:
        assert sr.value_leaks(q, sr.value_variants(v)) is leak, (q, v)
    assert sr.redact_value("we reach 58 BLEU (58.0) and 91.2% chrF", "58.0") == "we reach […] BLEU ([…]) and 91.2% chrF"


def test_config_tables_are_rejected():
    cells = [{"row_header": r, "col_header": "Value", "text": "1.0"} for r in ("learning rate", "batch size")]
    assert sr.config_table("Table 3: Training details.", [])
    assert sr.config_table("Table 3: x", cells)
    rows = [{"row_header": r, "col_header": "Setting A", "text": "1.0"} for r in ("Learning rate", "Epochs", "Ours")]
    assert sr.config_table("Table 3: x", rows)
    assert not sr.config_table("Table 1: Translation results.", [{"row_header": "ours", "col_header": "BLEU",
                                                                   "text": "27.4"}])


def test_round_trip_mismatch_drops(tmp_path_factory, tmp_path):
    c = sh.corpus(sh.shared_index(tmp_path_factory))

    def wrong_cell(user, attempt):
        if "Which row and which column does the researcher ask for?" in user:
            return {"row": 1, "col": 1}  # always the first row and column
        return sh.answer(user, attempt)

    f = FakeChat(answer=wrong_cell)
    with fake_llm(f):
        recs, st = sr.build(c, 20261127, 4, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f, tmp_path), model="M")
    assert st["dropped"].get("roundtrip", 0) >= 1
    for q in recs:  # only the cells that really are row 1 / column 1 survive
        assert q["gold"]["cell"]["row_header"] == "baseline" and q["gold"]["cell"]["col_header"] == "BLEU"
    prompts = [b["messages"][1]["content"] for _, b, _ in f.chat_calls if "results for <task>" in b["messages"][1]["content"]]
    assert prompts and all("Name the row's method or model" in p for p in prompts)
    assert all(not re.search(r"\b2\d\.\d\b", p.split("Where the paper mentions")[0].split("Caption:")[1]) for p in prompts)


def test_grouped_first_column_and_repeated_labels():
    md = ("| Group | Model | BLEU | chrF |\n|---|---|---|---|\n| small | base | 27.4 | 55.1 |\n"
          "| small | ours | 29.8 | 57.3 |\n| large | base | 30.4 | 58.1 |\n| large | ours | 31.6 | 59.0 |")
    cells = sr.table_cells({"md": md, "html": ""}, "T")
    assert {c["row_header"] for c in cells} == {"small › base", "small › ours", "large › base", "large › ours"}
    assert all(c["unique_label"] and c["col"] >= 2 for c in cells)
    md2 = ("| Model | BLEU | BLEU |\n|---|---|---|\n| base | 27.4 | 55.1 |\n| base | 29.8 | 57.3 |\n"
           "| ours | 31.2 | 58.8 |")
    cells2 = sr.table_cells({"md": md2, "html": ""}, "T")
    assert cells2 and not any(sr.cell_ok(c) for c in cells2)  # repeated row label "base", column label "BLEU"
    html = ("<table><thead><tr><th>Group</th><th>Model</th><th>BLEU</th></tr></thead><tbody>"
            "<tr><td rowspan='2'>small</td><td>base</td><td>27.4</td></tr><tr><td>ours</td><td>29.8</td></tr>"
            "<tr><td rowspan='2'>large</td><td>base</td><td>30.4</td></tr><tr><td>ours</td><td>31.6</td></tr>"
            "</tbody></table>")
    cells3 = sr.table_cells({"md": "", "html": html}, "T")
    assert sorted(c["row_header"] for c in cells3) == ["large › base", "large › ours", "small › base", "small › ours"]
    assert all(sr.cell_ok(c) for c in cells3)
