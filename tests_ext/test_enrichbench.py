import json

import pytest
from enrich_helpers import (HELPER_TABLE, PID_A, PID_B, PID_C, RESULTS, SHA_A, SHA_B, SHA_C, example_record,
                            make_corpus, manifest_ok)

from paperparse_ext.enrich.cli import main


def run(capsys, corpus, *args):
    code = main(["--corpus", str(corpus), *args])
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture
def corpus(tmp_path):
    return make_corpus(tmp_path, (SHA_A, SHA_B, SHA_C))


def test_bench_tables(corpus, capsys):
    code, out = run(capsys, corpus, "bench", "tables", PID_A)
    assert code == 0
    t = {x["object_id"]: x for x in out["papers"][0]["tables"]}
    assert t[HELPER_TABLE] == {"object_id": HELPER_TABLE, "page": 2, "caption": "Table 1: CAPTIONWORD results.",
                               "numeric_cells": 40}
    assert t[RESULTS]["numeric_cells"] == 8


def test_gold_init_check_sample(tmp_path, corpus, capsys):
    gold = tmp_path / "gold"
    code, out = run(capsys, corpus, "bench", "gold-init", "--out", str(gold), f"{PID_A[:8]}:{RESULTS}")
    assert code == 0 and out["written"][0]["cells"] == 8
    path = gold / f"{PID_A}.gold.json"
    g = json.loads(path.read_text())
    assert g["cells"][0] == {"object_id": RESULTS, "row": 2, "col": 1, "value": "50.1", "row_header": "Baseline",
                             "col_header": "Dev / P", "exclude": False, "task": "", "dataset": "", "language": "",
                             "metric": "", "system": ""}
    assert g["meta"] == {"tasks": [], "datasets": [], "languages": [], "metrics": []}
    code, _ = run(capsys, corpus, "bench", "gold-init", "--out", str(gold), f"{PID_A}:{RESULTS}")
    assert code == 2
    code, _ = run(capsys, corpus, "bench", "gold-init", "--out", str(tmp_path / "g2"), f"{PID_A}:nope")
    assert code == 3

    code, out = run(capsys, corpus, "bench", "gold-check", str(gold))
    assert code == 1 and not out["ok"] and len(out["files"][0]["unlabelled"]) == 8
    for c in g["cells"]:
        c.update(task="gec", dataset="WidgetSet", metric="F0.5")
    g["cells"][0]["value"] = "50.2"
    g["cells"][1]["exclude"] = True
    g["cells"][1]["task"] = ""
    path.write_text(json.dumps(g))
    code, out = run(capsys, corpus, "bench", "gold-check", str(gold))
    f = out["files"][0]
    assert code == 1 and f["errors"] == [] and f["unlabelled"] == []
    assert [(m["row"], m["col"], m["stored"]) for m in f["value_mismatch"]] == [(2, 1, "50.1")]
    g["cells"][0]["value"] = "50.10"
    path.write_text(json.dumps(g))
    code, out = run(capsys, corpus, "bench", "gold-check", str(gold))
    assert code == 0 and out["ok"]

    s1, s2, s3 = (tmp_path / f"s{i}.tsv" for i in (1, 2, 3))
    run(capsys, corpus, "bench", "sample", str(gold), "--n", "3", "--seed", "7", "--out", str(s1))
    run(capsys, corpus, "bench", "sample", str(gold), "--n", "3", "--seed", "7", "--out", str(s2))
    code, out = run(capsys, corpus, "bench", "sample", str(gold), "--n", "40", "--out", str(s3))
    assert s1.read_text() == s2.read_text()
    lines = s1.read_text().splitlines()
    assert lines[0].split("\t") == ["paper_id", "object_id", "row", "col", "value", "row_header", "col_header",
                                    "task", "dataset", "language", "metric", "system", "verdict", "note"]
    assert len(lines) == 4 and all(x.endswith("\t\t") for x in lines[1:])
    assert out["rows"] == 7 and out["population"] == 7  # all non-excluded cells when fewer than n


def _cell(row, col, value, system, exclude=False, dataset="WidgetSet"):
    return {"object_id": RESULTS, "row": row, "col": col, "value": value, "row_header": "", "col_header": "",
            "exclude": exclude, "task": "GEC", "dataset": dataset, "language": "it", "metric": "F0.5",
            "system": system}


def _gold(pid, cells, meta=None):
    return {"schema": "paperparse-enrichgold/1", "paper_id": pid, "tables": [RESULTS],
            "meta": meta or {"tasks": [], "datasets": [], "languages": [], "metrics": []}, "cells": cells,
            "reviewed_by": None}


def _pred(row, col, value, quote, system, dataset="WidgetSet", task="grammatical error correction"):
    return {"task": task, "dataset": dataset, "language": "it", "metric": "F0.5", "value": value, "system": system,
            "quote": quote, "locator": {"object_id": RESULTS, "row": row, "col": col}}


def _setup_score(tmp_path, corpus, with_c=False):
    (corpus / "enrich").mkdir(exist_ok=True)
    (corpus / "enrich" / "aliases.json").write_text(json.dumps({"task": {"gec": "grammatical error correction"}}))
    gold, pred = tmp_path / "gold", tmp_path / "pred"
    gold.mkdir()
    pred.mkdir()
    ga = _gold(PID_A, [_cell(2, 1, "50.1", "Baseline"), _cell(2, 2, "48.0", "Baseline"), _cell(3, 1, "61.2", "Ours"),
                       _cell(3, 2, "60.4", "Ours", exclude=True)],
               {"tasks": ["GEC"], "datasets": ["WidgetSet", "OtherSet"], "languages": ["it"], "metrics": ["F0.5"]})
    gb = _gold(PID_B, [_cell(2, 3, "51.3", "Baseline"), _cell(3, 3, "62.0", "Ours")])
    for g in (ga, gb) + ((_gold(PID_C, [_cell(2, 1, "50.1", "x"), _cell(2, 2, "48.0", "y")]),) if with_c else ()):
        (gold / f"{g['paper_id']}.gold.json").write_text(json.dumps(g))
    ra = example_record(PID_A)
    ra["meta"]["tasks"] += [{"name": "spelling correction", "evidence": [{"id": "b:p000-b005", "quote": "Widgets are"}]},
                            {"name": "parsing", "evidence": [{"id": "b:p000-b005", "quote": "no such quote"}]}]
    ra["facts"] = [
        _pred(2, 1, "50.1", "Baseline | 50.1", "Baseline"),            # correct tuple
        _pred(2, 2, "48.0", "50.1 | 48.0", "Base"),                    # correct tuple, wrong system
        _pred(3, 1, "61.2", "Ours | **61.2**", "Ours", dataset="OtherSet"),  # matched, wrong dataset
        _pred(3, 2, "60.4", "60.4 | 62.0", "Ours"),                    # on the excluded cell: FP
        _pred(2, 1, "50.1", "Baseline 50.1", "Baseline")]              # second prediction for a1: FP
    rb = example_record(PID_B)
    rb["meta"] = {}
    rb["facts"] = [
        _pred(2, 3, "51.3", "48.0 | 51.3", "Baseline"),                # correct tuple
        _pred(3, 3, "62.5", "Ours 62.5", "Ours"),                      # ungrounded
        {"metric": "F0.5", "value": "61.2", "quote": "Ours reaches 61.2 F0.5",  # grounded, block locator: not in P
         "locator": {"block_id": "p001-b013"}}]
    (pred / f"{PID_A}.json").write_text(json.dumps(ra))
    (pred / f"{PID_B}.json").write_text(json.dumps(rb))
    return gold, pred


def test_score_hand_computed(tmp_path, corpus, capsys):
    gold, pred = _setup_score(tmp_path, corpus)
    out_file = tmp_path / "score.json"
    code, out = run(capsys, corpus, "bench", "score", "--gold", str(gold), "--pred", str(pred), "--out", str(out_file))
    assert code == 0
    res = json.loads(out_file.read_text())
    m = res["pooled"]["metrics"]
    # G = 5 (6 gold cells, 1 excluded); P = 6 grounded table predictions (A: 5, B: 1); matched = 4; tuples = 3
    assert m["cell_recall"] == pytest.approx(4 / 5)
    assert m["cell_precision"] == pytest.approx(4 / 6)
    assert m["tuple_recall"] == pytest.approx(3 / 5)
    assert m["tuple_precision"] == pytest.approx(3 / 6)
    assert m["system_accuracy"] == pytest.approx(3 / 4)
    assert m["grounded_rate"] == pytest.approx(7 / 8)
    # tasks: gold {gec -> grammatical error correction}; grounded pred {grammatical error correction, spelling correction}
    assert m["tasks_precision"] == pytest.approx(1 / 2) and m["tasks_recall"] == 1.0
    assert m["tasks_f1"] == pytest.approx(2 / 3)
    assert m["datasets_f1"] == pytest.approx(2 / 3)   # P 1/1, R 1/2
    assert m["languages_f1"] == 1.0 and m["metrics_f1"] == 1.0
    pa = res["papers"][PID_A]["metrics"]
    assert pa["cell_recall"] == 1.0 and pa["cell_precision"] == pytest.approx(3 / 5)
    assert pa["tuple_recall"] == pytest.approx(2 / 3)
    pb = res["papers"][PID_B]["metrics"]
    assert pb["tasks_f1"] is None and pb["tasks_precision"] is None  # zero denominators -> null
    assert res["usage"] == {"tokens_in": 200, "tokens_out": 40, "cost_usd": pytest.approx(0.02)}
    lo, hi = res["pooled"]["ci95"]["cell_recall"]
    assert 0 <= lo <= m["cell_recall"] <= hi <= 1
    assert out["pooled"] == m
    assert manifest_ok(corpus)


def test_score_gold_paper_without_prediction(tmp_path, corpus, capsys):
    gold, pred = _setup_score(tmp_path, corpus, with_c=True)
    out_file = tmp_path / "score.json"
    code, _ = run(capsys, corpus, "bench", "score", "--gold", str(gold), "--pred", str(pred), "--out", str(out_file))
    res = json.loads(out_file.read_text())
    assert code == 0 and res["n_papers"] == 3
    assert res["pooled"]["metrics"]["cell_recall"] == pytest.approx(4 / 7)
    assert res["pooled"]["metrics"]["cell_precision"] == pytest.approx(4 / 6)
    pc = res["papers"][PID_C]
    assert pc["has_prediction"] is False and pc["metrics"]["cell_recall"] == 0.0
    assert pc["metrics"]["cell_precision"] is None


def test_score_from_store_profile(tmp_path, corpus, capsys):
    gold, pred = _setup_score(tmp_path, corpus)
    run(capsys, corpus, "put", str(pred / f"{PID_A}.json"), str(pred / f"{PID_B}.json"))
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    run(capsys, corpus, "bench", "score", "--gold", str(gold), "--pred", str(pred), "--out", str(a))
    code, _ = run(capsys, corpus, "bench", "score", "--gold", str(gold), "--profile",
                  "enrich-v1__hosted-openrouter-test-model-a", "--out", str(b))
    assert code == 0
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    assert ra["pooled"]["metrics"] == rb["pooled"]["metrics"]
    code, _ = run(capsys, corpus, "bench", "score", "--gold", str(gold), "--out", str(b))
    assert code == 2
