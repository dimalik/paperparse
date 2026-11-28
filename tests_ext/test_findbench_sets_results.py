"""PKG-20261127-180: QS-R / G-d — structure-first cells, values with < 3 significant characters never
sampled, queries never contain their value (retry, then drop), experiments rule, resume."""

from __future__ import annotations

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
        assert sr.sig_chars(g["value"]) >= 3
    f2 = sh.fake()
    with fake_llm(f2):
        again, _ = sr.build(c, 20261127, 4, log=DecisionLog(tmp_path / "d.jsonl"), profile="P",
                            pool=sh.pool(f2, tmp_path), model="M")
    assert again == recs and f2.calls == []
