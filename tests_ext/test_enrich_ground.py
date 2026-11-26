import copy

import pytest
from enrich_helpers import PARA_DASH, RESULTS, example_record, make_enrich_doc

from paperparse_ext.enrich.ground import Source, fold, ground, strip_emphasis


@pytest.fixture(scope="module")
def doc():
    return make_enrich_doc()


@pytest.fixture(scope="module")
def src(doc):
    return Source(doc)


def _fact(**kw):
    f = {"metric": "F0.5", "value": "61.2", "quote": "Ours | **61.2**",
         "locator": {"object_id": RESULTS, "row": 3, "col": 1}}
    f.update(kw)
    return f


def _g(doc, *facts):
    r = example_record()
    r["facts"] = [copy.deepcopy(f) for f in facts]
    return ground(r, doc, "sha")


def test_fold():
    assert fold(" a–b­c \n\t d−e ") == "a-bc d-e"
    assert fold("ﬁ") == "fi"
    assert fold("Case") != fold("case")


def test_quote_line_breaks_and_en_dash_found(src):
    q = "rose from 50.1 to 61.2 -\n  a gain of 11.1\npoints"
    assert "–" in PARA_DASH
    assert src.found("b:p001-b014", q)


def test_quote_with_changed_word_not_found(src):
    assert not src.found("b:p001-b014", "rose from 50.1 to 61.2 – a loss of 11.1 points")


def test_short_quote_not_found(src):
    assert src.found("b:p001-b014", "The")
    assert not src.found("b:p001-b014", "Th")


def test_unknown_id_not_found(src):
    assert not src.found("b:p009-b999", "The score")
    assert not src.found("t:p009-b999", "The score")


def test_table_row_quote_with_and_without_pipes(src):
    assert src.found(f"t:{RESULTS}", "Baseline | 50.1 | 48.0 | 51.3 | 49.9")
    assert src.found(f"t:{RESULTS}", "Baseline 50.1 48.0 51.3 49.9")
    assert src.found(f"t:{RESULTS}", "Table 2: Results on WidgetSet")
    assert not src.found(f"t:{RESULTS}", "Baseline 50.1 48.0 51.3 49.8")


def test_value_in_quote(doc):
    ok = _g(doc, _fact(value="61.20"))["facts"][0]["checks"]
    assert ok["value_in_quote"] and ok["cell_match"]
    bad = _g(doc, _fact(value="61.3"))["facts"][0]["checks"]
    assert not bad["value_in_quote"] and not bad["cell_match"]


def test_cell_match_right_cell_not_neighbour(doc):
    r = _g(doc, _fact(), _fact(locator={"object_id": RESULTS, "row": 3, "col": 2}),
           _fact(locator={"object_id": RESULTS, "row": 9, "col": 1}))
    assert [f["checks"]["cell_match"] for f in r["facts"]] == [True, False, False]
    assert [f["grounded"] for f in r["facts"]] == [True, False, False]
    assert r["facts"][0]["page"] == 2 and r["facts"][0]["value_num"] == 61.2
    assert [f["id"] for f in r["facts"]] == ["f001", "f002", "f003"]


def test_header_path_and_component(doc):
    def loc(row, col, ch):
        return _fact(value="60.4" if col == 2 else "61.2", quote="**61.2** | 60.4",
                     locator={"object_id": RESULTS, "row": row, "col": col, "col_header": ch})
    r = _g(doc, loc(3, 2, "Dev / F0.5"), loc(3, 2, "dev/f0.5"), loc(3, 2, "F0.5"), loc(3, 2, "Dev"),
           loc(3, 1, "Dev / P"), loc(3, 2, "Test"), loc(3, 2, "Dev / P"), loc(3, 2, "De"), loc(3, 2, None))
    got = [(f["checks"]["headers_found"], f["checks"]["col_header_match"]) for f in r["facts"]]
    assert got == [(True, "path"), (True, "path"), (True, "component"), (True, "component"), (True, "path"),
                   (False, None), (False, None), (False, None), (True, None)]
    assert [f["grounded"] for f in r["facts"]] == [ok for ok, _ in got]


def test_table_quote_raw_or_filled_header_row(src):
    assert src.found(f"t:{RESULTS}", "System | Dev | Test")       # as stored (span copies empty)
    assert src.found(f"t:{RESULTS}", "System | Dev | Dev | Test")  # as rendered (header colspans filled)


def test_emphasis_folded_for_comparison_only():
    d = make_enrich_doc()
    b = next(x for x in d["blocks"] if x["id"] == "p001-b013")
    b["md"] = "We reach **61.2** F0.5 with *our* model_x and __big__ gains, 2 * 3."
    stored = b["md"]
    s = Source(d)
    for q in ("We reach 61.2 F0.5 with our model_x", "We reach **61.2** F0.5 with *our* model_x",
              "reach *61.2* F0.5", "big gains, 2 * 3"):
        assert s.found("b:p001-b013", q), q
    assert not s.found("b:p001-b013", "with our modelx")
    assert b["md"] == stored
    assert strip_emphasis("**a** _b_ F_1 a * b") == "a b F_1 a * b"
    r = example_record()
    r["facts"] = [_fact(quote="Ours | 61.2"), _fact(quote="Ours | **61.2**"), _fact(quote="Ours | 61.3")]
    g = ground(r, d, "sha")
    assert [f["checks"]["quote_found"] for f in g["facts"]] == [True, True, False]
    assert [f["grounded"] for f in g["facts"]] == [True, True, False]


def test_headers_found(doc):
    good = _fact(locator={"object_id": RESULTS, "row": 3, "col": 1, "row_header": "ours", "col_header": "Dev"})
    bad_row = _fact(locator={"object_id": RESULTS, "row": 3, "col": 1, "row_header": "Baseline"})
    bad_col = _fact(locator={"object_id": RESULTS, "row": 3, "col": 1, "col_header": "Test"})
    r = _g(doc, good, bad_row, bad_col)
    assert [f["checks"]["headers_found"] for f in r["facts"]] == [True, False, False]
    assert [f["grounded"] for f in r["facts"]] == [True, False, False]


def test_block_locator_needs_only_quote_and_value(doc):
    f = {"metric": "F0.5", "value": "61.2", "quote": "Ours reaches 61.2 F0.5", "locator": {"block_id": "p001-b013"},
         "task": "grammatical error correction", "language": "Italian", "dataset": "NoSuchSet", "system": ""}
    r = _g(doc, f, dict(f, quote="Ours reaches 61.3 F0.5"))
    a, b = r["facts"]
    assert a["checks"]["cell_match"] is None and a["checks"]["headers_found"] is None
    assert a["checks"]["quote_found"] and a["checks"]["value_in_quote"] and a["grounded"]
    assert a["checks"]["fields_in_text"] == {"dataset": False, "metric": True, "system": None, "task": True,
                                            "language": True}
    assert a["page"] == 2 and a["norms"]["language"] == "italian"
    assert not b["grounded"]


def test_claimed_grounded_is_ignored(doc):
    f = _fact(quote="this text is nowhere", grounded=True, checks={"quote_found": True})
    r = _g(doc, f)
    assert r["facts"][0]["grounded"] is False and r["facts"][0]["checks"]["quote_found"] is False


def test_meta_keywords_stats(doc):
    r = example_record()
    r["meta"]["methods"] = [{"name": "magic", "evidence": [{"id": "b:p001-b013", "quote": "not in the text"}]}]
    r["keywords"].append({"term": "spelling"})
    g = ground(r, doc, "sha")
    assert g["meta"]["tasks"][0]["grounded"] and g["meta"]["tasks"][0]["evidence"][0]["found"]
    assert g["meta"]["datasets"][0]["grounded"]  # t: evidence from the caption
    assert g["meta"]["methods"][0]["grounded"] is False
    assert g["meta"]["languages"][0]["norm"] == "it"
    assert g["summary"]["tldr"]["grounded"] and g["summary"]["problem"]["grounded"] is False
    assert [k["in_text"] for k in g["keywords"]] == [True, False, False]
    assert g["stats"] == {"facts": 1, "facts_grounded": 1, "meta_items": 5, "meta_grounded": 4, "keywords": 3,
                          "keywords_in_text": 1}
    assert g["profile_id"] == "enrich-v1__hosted-openrouter-test-model-a" and g["bundle_sha256"] == "sha"
    assert "stats" not in r  # input untouched
