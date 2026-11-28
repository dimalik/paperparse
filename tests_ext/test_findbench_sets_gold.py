"""PKG-20261127-180: G150 — assembly with substitutions, the sheets, ``gold apply`` (2 drops, 1 fix →
edited core and a new sha256; an invalid verdict is an error naming the row)."""

from __future__ import annotations

import json

import pytest

from paperparse_ext.findbench import gold_core, review
from paperparse_ext.findbench.sets_common import make_record, write_set


def _r(qid, set_, type_="T6"):
    return make_record(qid=qid, set_=set_, type_=type_, target="paper", query=f"q {qid}", origin="human",
                       source={"paper_ids": [f"p{qid}"]}, paper_ids=[f"p{qid}"])


def _sets(n_l=1):
    return {"qs-c": [_r(f"c{i}", "qs-c") for i in range(60)], "qs-l": [_r(f"l{i}", "qs-l") for i in range(n_l)],
            "qs-q": [_r(f"q{i}", "qs-q", "T2") for i in range(40)],
            "qs-g": [_r(f"g{i}", "qs-g", "T2") for i in range(5)], "qs-r": [_r(f"r{i}", "qs-r", "T3") for i in range(50)]}


def test_assemble_fills_g_b_from_qs_c_raw_and_records_it():
    sets = _sets(n_l=1)
    sets["qs-c"] = [_r(f"c{i}", "qs-c") for i in range(80)]
    core, info = gold_core.assemble(sets, 20261127)
    assert info["complete"] and len(core) == 150
    assert {b: v["n"] for b, v in info["buckets"].items()} == {"G-a": 40, "G-b": 30, "G-c": 30, "G-d": 50}
    assert info["substitutions"] == [{"bucket": "G-b", "from": "qs-c", "variant": "raw", "n": 29,
                                      "qids": [f"c{i}" for i in range(40, 69)]}]
    assert [q["qid"] for q in core if q["bucket"] == "G-a"] == [f"c{i}" for i in range(40)]
    assert len({q["qid"] for q in core}) == len(core)
    short, info2 = gold_core.assemble(_sets(n_l=1), 20261127)  # qs-c 60: only 20 left after G-a
    assert not info2["complete"] and info2["buckets"]["G-b"] == {"size": 30, "n": 21, "complete": False}


def test_complete_core_and_g_c_from_t2():
    sets = _sets(n_l=40)
    sets["qs-q"] = sets["qs-q"][:25]
    core, info = gold_core.assemble(sets, 20261127)
    assert info["complete"] and info["substitutions"] == [
        {"bucket": "G-c", "from": "qs-g", "variant": "T2", "n": 5, "qids": info["substitutions"][0]["qids"]}]
    assert core == gold_core.assemble(sets, 20261127)[0]


def _built(tmp_path):
    core, _ = gold_core.assemble(_sets(n_l=40), 20261127)
    g = tmp_path / "bench" / "gold"
    g.mkdir(parents=True)
    write_set(g / gold_core.BUILT, core)
    meta = gold_core.freeze(g, core)
    gold_core.write_sheets(g, core, None)
    return g, core, meta


def test_gold_apply_two_drops_one_fix_changes_sha(tmp_path):
    g, core, meta = _built(tmp_path)
    head, rows = review.read_tsv(g / gold_core.AUDIT_SHEET)
    assert head == list(gold_core.AUDIT_COLUMNS) and len(rows) == 150
    lines = (g / gold_core.AUDIT_SHEET).read_text().splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        p = ln.split("\t")
        if p[0] in ("c0", "l5"):
            p[5] = "drop"
        elif p[0] == "c1":
            p[5], p[6] = "fix", "a better query for the cited widget paper"
        elif p[0] == "c2":
            p[5] = "accept"
        out.append("\t".join(p))
    sheet = tmp_path / "filled.tsv"
    sheet.write_text("\n".join(out) + "\n")
    res = gold_core.apply_sheet(tmp_path, sheet)
    assert res["previous_sha256"] == meta["sha256"] and res["sha256"] != meta["sha256"] and res["n"] == 148
    cur = [json.loads(x) for x in (g / gold_core.CORE).read_text().splitlines()]
    by = {q["qid"]: q for q in cur}
    assert "c0" not in by and "l5" not in by and by["c2"]["status"] == "accepted"
    assert by["c1"]["query"] == "a better query for the cited widget paper" and by["c1"]["query_original"] == "q c1"
    assert by["c1"]["status"] == "fixed"
    assert json.loads((g / gold_core.META).read_text())["sha256"] == res["sha256"]
    # the stage re-freezes from built + verdicts: same bytes
    assert gold_core.freeze(g, core)["sha256"] == res["sha256"]


@pytest.mark.parametrize("verdict,fixed,msg", [("maybe", "", "line 4 (qid c2): verdict 'maybe'"),
                                               ("fix", "", "line 4 (qid c2): verdict fix without fixed_query")])
def test_invalid_verdict_names_the_row(tmp_path, verdict, fixed, msg):
    g, core, meta = _built(tmp_path)
    lines = (g / gold_core.AUDIT_SHEET).read_text().splitlines()
    p = lines[3].split("\t")
    p[5], p[6] = verdict, fixed
    lines[3] = "\t".join(p)
    sheet = tmp_path / "bad.tsv"
    sheet.write_text("\n".join(lines) + "\n")
    with pytest.raises(review.SheetError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        gold_core.apply_sheet(tmp_path, sheet)
    assert json.loads((g / gold_core.META).read_text())["sha256"] == meta["sha256"]  # nothing changed


def test_unknown_qid_and_cli_exit(tmp_path, capsys):
    from paperparse_ext.findbench import sets_cli
    g, core, meta = _built(tmp_path)
    sheet = tmp_path / "x.tsv"
    sheet.write_text("qid\tverdict\tfixed_query\nnope\tdrop\t\n")
    assert sets_cli.main(["gold", "apply", "--index", str(tmp_path), "--sheet", str(sheet)]) == 2
    assert "line 2 (qid nope): qid not in the core gold" in capsys.readouterr().out
    labels = review.read_tsv(g / gold_core.LABEL_SHEET)[0]
    assert labels == list(gold_core.LABEL_COLUMNS)
