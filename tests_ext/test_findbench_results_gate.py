"""PKG-182: G-RES2 (constructed evidence), the query slots, cell_hit@5 / tuple_precision, ladder step 11."""

import json

from enrich_helpers import SHA_A, make_enrich_doc
from results_helpers import LANG_TABLE, PID_LANG, add_doc, lang_doc
from results_helpers import put_lang as _put_lang

from paperparse_ext.corpus.bundle import bundle_dirs, db_path
from paperparse_ext.corpus.chunker import RichConfig, chunk_paper
from paperparse_ext.corpus.db import index_paper, open_db
from paperparse_ext.findbench import gates as G
from paperparse_ext.findbench import ladder
from paperparse_ext.findbench.results_bench import (hit_item, labels_agree, run_step11, score_lines, shown_items,
                                                    slots_of)
from paperparse_ext.findbench.set_results import query_slots


def _prec(ok, n_papers=25, per=2):
    """A filled tuple audit: ``per`` verdicts in each of ``n_papers`` papers; ``ok(k)`` for the k-th."""
    scores, units = {}, {}
    for k in range(n_papers * per):
        scores[f"f{k}"] = {"tuple_ok": 1.0 if ok(k) else 0.0}
        units[f"f{k}"] = f"p{k // per}"
    return {"scores": scores, "units": units, "judged": len(scores), "stale": 0, "invalid": 0}


def _ev(fr: dict, rows: dict, *, n=40, held=None, split=None, prec=None):
    qmap = {f"q{i}": {"qid": f"q{i}", "_sets": ["qs-r"], "target": "result", "type": "T3"} for i in range(n)}
    if held:
        for i in range(held):
            qmap[f"h{i}"] = {"qid": f"h{i}", "_sets": ["qs-r", "core", "G-d"], "target": "result", "type": "T3"}
    units = {q: f"u{q}" for q in qmap}
    return G.Evidence(scored={}, qmap=qmap, units=units, counts={"qs-r": True}, split=split,
                      results={"find-results": fr, "rows": rows}, results_precision=prec)


def _scores(hit, n=40, prefix="q"):
    return {f"{prefix}{i}": {"cell_hit@5": float(hit(i))} for i in range(n)}


def test_gate_pass_with_evidence():
    g = G.g_res2(_ev(_scores(lambda i: i < 32), _scores(lambda i: i < 20), prec=_prec(lambda k: True)))
    assert g["verdict"] == "pass" and g["choice"] == "tuples" and g["n_units"] == 40
    assert abs(g["value"] - 0.30) < 1e-9 and g["details"]["tuple_precision"]["mean"] == 1.0
    assert g["details"]["tuple_precision"]["papers"] == 25 and g["details"]["tuple_precision"]["unit"] == "paper"
    assert g["details"]["cell_hit@5"]["find-results"] == 0.8 and g["details"]["cell_hit@5"]["rows"] == 0.5


def test_gate_fails_on_precision():
    g = G.g_res2(_ev(_scores(lambda i: i < 32), _scores(lambda i: i < 20), prec=_prec(lambda k: k % 4 != 0)))
    assert g["verdict"] == "fail" and g["choice"] == "rows" and "audited precision 0.740" in g["why"]


def test_gate_fails_on_insufficient_gain():
    g = G.g_res2(_ev(_scores(lambda i: i < 24), _scores(lambda i: i < 22), prec=_prec(lambda k: True)))
    assert g["verdict"] == "fail" and "cell_hit@5 gain +0.050 < +0.1" in g["why"] and g["choice"] == "rows"


def test_gate_not_decided_until_the_audit_has_20_papers():
    fr, rows = _scores(lambda i: i < 32), _scores(lambda i: i < 20)
    g = G.g_res2(_ev(fr, rows))
    assert g["verdict"] == "not decided" and g["choice"] == "rows" and "fill bench/gold/results-tuples.tsv" in g["why"]
    g = G.g_res2(_ev(fr, rows, prec=_prec(lambda k: False, n_papers=19)))  # below 20 papers: not a fail
    assert g["verdict"] == "not decided" and "19 paper(s)" in g["why"]


def test_gate_not_decided_until_every_sheet_row_has_a_valid_verdict():
    """D1: 20 filled rows of 150 (20 papers, all ok) is still not decided."""
    fr, rows = _scores(lambda i: i < 32), _scores(lambda i: i < 20)
    sp = _prec(lambda k: True, n_papers=20, per=1) | {"unfilled": 130, "rows": 150, "complete": False}
    g = G.g_res2(_ev(fr, rows, prec=sp))
    assert g["verdict"] == "not decided" and g["choice"] == "rows" and "130 row(s) without a verdict" in g["why"]
    for bad in ({"stale": 1}, {"invalid": 1}):
        sp = _prec(lambda k: True) | {"unfilled": 0, "complete": False, **bad}
        assert G.g_res2(_ev(fr, rows, prec=sp))["verdict"] == "not decided"
    sp = _prec(lambda k: True) | {"unfilled": 0, "rows": 50, "complete": True}
    assert G.g_res2(_ev(fr, rows, prec=sp))["verdict"] == "pass"


def test_gate_unit_minimum_and_gd_never_selects():
    fr, rows = _scores(lambda i: True, n=10), _scores(lambda i: False, n=10)
    g = G.g_res2(_ev(fr, rows, n=10, prec=_prec(lambda k: True)))
    assert g["verdict"] == "not decided" and "10 split unit" in g["why"]
    fr.update(_scores(lambda i: True, n=30, prefix="h"))
    rows.update(_scores(lambda i: False, n=30, prefix="h"))
    g = G.g_res2(_ev(fr, rows, n=10, held=30, prec=_prec(lambda k: True)))  # 30 G-d queries do not count
    assert g["verdict"] == "not decided" and g["n"] == 10
    assert G.g_res2(G.Evidence(scored={}, qmap={}))["verdict"] == "not decided"


def test_gate_held_out_confirmation():
    fr, rows = _scores(lambda i: i < 32), _scores(lambda i: i < 20)
    split = {f"q{i}": "tuning" for i in range(40)}
    fr.update(_scores(lambda i: False, n=12, prefix="h"))
    rows.update(_scores(lambda i: True, n=12, prefix="h"))
    split.update({f"h{i}": "held_out" for i in range(12)})
    g = G.g_res2(_ev(fr, rows, held=12, split=split, prec=_prec(lambda k: True)))
    # no results_root: no held-out precision → "not confirmed" (rows), whatever the gain
    assert g["verdict"] == "not confirmed" and g["choice"] == "rows"
    assert g["confirmation"] == "not confirmed (no held-out precision)"
    split2 = {f"q{i}": "tuning" for i in range(40)} | {f"h{i}": "held_out" for i in range(3)}
    g = G.g_res2(_ev(fr, rows, held=3, split=split2, prec=_prec(lambda k: True)))
    assert g["verdict"] == "not confirmed" and g["confirmation"] == "not confirmed (too few held-out units)"


def test_query_slots():
    s = query_slots("results for grammatical error correction of the GECToR system on Italian, F0.5")
    assert (s["task"], s["language"], s["dataset"], s["metric"], s["system"]) == (
        "grammatical error correction", "Italian", None, "F0.5", "GECToR")
    s = query_slots("results for GECToR grammatical error correction on Italian, F0.5")
    assert s["system"] is None and s["task"] == "GECToR grammatical error correction"  # no gold labels read
    s = query_slots("results for machine translation on WMT14 English-German, BLEU")
    assert s["dataset"] == "WMT14 English-German" and s["language"] is None
    assert query_slots("BLEU of the big model")["slots"] == "unparsed"


def test_cell_hit_rules_need_the_gold_row():
    gold = {"paper_id": "p", "table_id": "t", "row": 2, "col": 1, "values": ["47.9"]}
    assert hit_item({"kind": "tuple", "paper_id": "p", "table_id": "t", "row": 2, "col": 1, "value": "x"}, gold)
    assert hit_item({"kind": "tuple", "paper_id": "p", "table_id": "t", "row": 2, "col": 3, "value": "47.9"}, gold)
    # the same value in another row (another system) is not the gold cell (M7)
    assert not hit_item({"kind": "tuple", "paper_id": "p", "table_id": "t", "row": 9, "col": 1, "value": "47.9"}, gold)
    assert not hit_item({"kind": "tuple", "paper_id": "p", "table_id": "u", "row": 2, "col": 1, "value": "47.9"}, gold)
    assert hit_item({"kind": "row", "paper_id": "p", "table_id": "t", "row": 2, "text": "GECToR 52.3 47.9"}, gold)
    assert not hit_item({"kind": "row", "paper_id": "p", "table_id": "t", "row": 3, "text": "Other 47.9"}, gold)
    assert not hit_item({"kind": "row", "paper_id": "p", "table_id": "t", "row": 2, "text": "GECToR 147.95"}, gold)
    assert not hit_item({"kind": "table", "paper_id": "p", "table_id": "t", "row": None, "text": "47.9"}, gold)
    # a perfect system: the gold item duplicated and padded scores 1.0 at depth 5
    out = {"path": "tuples", "facts": [{"paper_id": "p", "table_id": "t", "row": 2, "col": 1, "value": "47.9"}] * 7}
    items = shown_items(out)
    assert len(items) == 1 and hit_item(items[0], gold)


def test_labels_agree():
    slots = {"task": "grammatical error correction", "dataset": None, "metric": "F0.5"}
    assert labels_agree({"task": "Grammatical Error Correction", "metric": "F0.5"}, slots, {}) is True
    assert labels_agree({"task": "grammatical error correction", "metric": "F1"}, slots, {}) is False
    assert labels_agree({"task": "x"}, {"task": None}, {}) is None


def _index(tmp_path):
    corpus = tmp_path / "corpus"
    add_doc(corpus, tmp_path, lang_doc("b2" * 32), "lang")
    add_doc(corpus, tmp_path, make_enrich_doc(SHA_A), "a")
    st = open_db(db_path(corpus))
    for b in bundle_dirs(corpus):
        index_paper(st, chunk_paper(json.loads((b / "paper.json").read_text()), rich=RichConfig()))
    return corpus, st


def test_step11_runs_scores_and_resumes(tmp_path):
    corpus, st = _index(tmp_path)
    try:
        _put_lang(corpus)
        tchunk = next(c for c in chunk_paper(json.loads((corpus / "papers" / PID_LANG / "paper.json").read_text()))
                      ["chunks"] if c["object_id"] == LANG_TABLE)
        q = {"qid": "qsr-1", "set": "qs-r", "_sets": ["qs-r"], "type": "T3", "target": "result",
             "query": "results for grammatical error correction of the GECToR system on Italian, F0.5",
             "source": {"paper_id": PID_LANG, "chunk_id": tchunk["chunk_id"],
                        "locator": {"object_id": LANG_TABLE, "row": 2, "col": 2},
                        **query_slots("results for grammatical error correction of the GECToR system on Italian, "
                                      "F0.5")},
             "gold": {"paper_ids": [PID_LANG], "chunk_ids": [tchunk["chunk_id"]], "value": "47.9", "values": ["47.9"],
                      "cell": {"row_header": "GECToR", "col_header": "Italian", "row": 2, "col": 2}}}
        assert slots_of(q)["system"] == "GECToR"
        meta = run_step11(corpus, st, [q])
        assert meta["rows"]["n"] == 1 and meta["find-results"]["status"] == "ok"
        lines = {v: {x["qid"]: x for x in map(json.loads, (corpus / "bench/runs/results" / f"{v}.jsonl")
                                                .read_text().splitlines())} for v in ("rows", "find-results")}
        assert lines["find-results"]["qsr-1"]["path"] == "tuples"
        sc = score_lines(lines, [q], corpus)
        assert sc["find-results"]["qsr-1"] == {"cell_hit@5": 1.0}
        rows_items = lines["rows"]["qsr-1"]["items"]
        gold_row = any(it["kind"] == "row" and it["table_id"] == LANG_TABLE and it["row"] == 2 for it in rows_items)
        assert sc["rows"]["qsr-1"]["cell_hit@5"] == (1.0 if gold_row else 0.0)
        rep = json.loads((corpus / "bench/runs/results/meta.json").read_text())
        assert rep["cell_report"]["qs-r"] == {"queries": 1, "cell_coverage": 1.0, "judged": 1, "label_agreement": 1.0}
        assert rep["audit_sheet"]["rows"] == 3 and rep["audit_sheet"]["written"] == "results-tuples.tsv"
        meta2 = run_step11(corpus, st, [q])
        assert meta2["find-results"]["reused"] == 1 and meta2["rows"]["reused"] == 1
        assert ladder.parse_steps("1-11") == list(range(1, 12))
        vs, notes = ladder.plan_step(11, {"results_queries": 1, "tuples": 4, "qvecs": {}}, {"chosen": {}})
        assert [v["name"] for v in vs] == ["rows", "find-results"] and not notes
        assert ladder.plan_step(11, {"results_queries": 0, "qvecs": {}}, {"chosen": {}})[0] == []
    finally:
        st.close()


def test_slot_parser_coverage():
    from paperparse_ext.findbench.results_bench import slot_coverage
    s = query_slots("results for widget translation of the ours plus augmentation system on the WMT widget benchmark, "
                    "chrF")
    assert (s["task"], s["dataset"], s["metric"], s["system"]) == ("widget translation", "WMT widget", "chrF",
                                                                  "ours plus augmentation")
    qs = [{"qid": str(i), "target": "result", "query": t, "source": {"locator": {"object_id": "t"}},
           "gold": {"cell": {"row_header": "X"}}}
          for i, t in enumerate(["results for parsing on Italian, LAS", "results for NER on CoNLL-2003, F1",
                                 "BLEU of X on WMT14", "results for X summarization on CNN/DM"])]
    cov = slot_coverage(qs)
    assert cov == {"n": 4, "parsed": 0.75, "task": 0.75, "dataset": 0.5, "language": 0.25, "metric": 0.5,
                   "system": 0.0, "dataset_or_language": 0.75}


def test_tuple_audit_sheet_binding_and_never_overwritten(tmp_path):
    from paperparse_ext.enrich import prompt_facts as pf
    from paperparse_ext.enrich import store as es
    from paperparse_ext.enrich.tables import grid
    from paperparse_ext.findbench.results_bench import SHEET, sheet_precision, write_tuple_sheet
    from paperparse_ext.findbench.review import read_tsv, write_tsv
    corpus, st = _index(tmp_path)
    st.close()
    _put_lang(corpus)
    out = write_tuple_sheet(corpus, seed=1)
    assert out == {"rows": 3, "papers": 1, "written": "results-tuples.tsv", "kept_existing": False,
                   "not_carried": []}  # at most 3 per table
    path = corpus / SHEET
    head, rows = read_tsv(path)
    rows = [r for _, r in rows]
    rows[0]["verdict"], rows[1]["verdict"], rows[2]["verdict"] = "ok", "wrong_system", "maybe"
    write_tsv(path, head, rows)
    sp = sheet_precision(corpus)
    assert sp["judged"] == 2 and sp["invalid"] == 1 and sp["papers"] == 1 and sp["complete"] is False
    assert sorted(x["tuple_ok"] for x in sp["scores"].values()) == [0.0, 1.0]
    assert write_tuple_sheet(corpus, seed=1)["kept_existing"] is False  # verdicts carried
    assert [r["verdict"] for _, r in read_tsv(path)[1]][:2] == ["ok", "wrong_system"]
    # the labels of a judged tuple change: its verdict is stale, the filled sheet is never overwritten
    doc, _ = es.load_doc(corpus, PID_LANG)
    g = grid(next(x for x in doc["tables"] if x["id"] == LANG_TABLE))
    items = [{"row": r, "col": c, "value": g[r][c], "metric": "F0.5", "task": "spelling correction", "dataset": "",
              "language": "", "split": "", "system": s_, "is_own": None, "row_header": s_, "col_header": h}
             for r, s_ in ((1, "Baseline"), (2, "GECToR")) for c, h in ((1, "English"), (2, "Italian"))]
    es.put(corpus, pf.make_record(PID_LANG, pf.to_facts({"object_id": LANG_TABLE, "grid": g}, {"facts": items}),
                                  pf.profile("m"), None))
    before = path.read_bytes()
    assert sheet_precision(corpus)["stale"] == 2 and sheet_precision(corpus)["judged"] == 0
    out = write_tuple_sheet(corpus, seed=1)
    assert out["kept_existing"] and out["written"] == "results-tuples.new.tsv" and path.read_bytes() == before
