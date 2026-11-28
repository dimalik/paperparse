"""PKG-20261127-180: G150 — assembly with substitutions, the sheets, ``gold apply`` (2 drops, 1 fix →
edited core and a new sha256; an invalid verdict is an error naming the row)."""

from __future__ import annotations

import json

import pytest

from paperparse_ext.findbench import gold_core, review
from paperparse_ext.findbench.sets_common import hkey, make_record, query_sha256, write_set


def _r(qid, set_, type_="T6", raw_ok=True):
    src = {"paper_ids": [f"p{qid}"], **({"raw_answerable": raw_ok} if set_ == "qs-c" else {})}
    return make_record(qid=qid, set_=set_, type_=type_, target="paper", query=f"q {qid}", origin="human",
                       source=src, paper_ids=[f"p{qid}"])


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


def test_g_a_prefers_answerable_raw_sentences_and_counts_the_fill():
    sets = _sets(n_l=40)
    sets["qs-c"] = [_r(f"c{i}", "qs-c", raw_ok=(i % 2 == 0)) for i in range(60)]
    core, info = gold_core.assemble(sets, 20261127)
    ga = [q["qid"] for q in core if q["bucket"] == "G-a"]
    assert ga == [f"c{i}" for i in range(0, 60, 2)] + [f"c{i}" for i in range(1, 20, 2)]
    assert info["substitutions"][0] == {"bucket": "G-a", "from": "qs-c", "variant": "raw_answerable not true",
                                        "n": 10, "qids": [f"c{i}" for i in range(1, 20, 2)]}


def test_complete_core_and_g_c_from_t2():
    sets = _sets(n_l=40)
    sets["qs-q"] = sets["qs-q"][:25]
    core, info = gold_core.assemble(sets, 20261127)
    expected = sorted(sets["qs-g"], key=lambda q: hkey(20261127, "G-c-fill", q["qid"]))[:5]
    assert info["complete"] and info["substitutions"] == [
        {"bucket": "G-c", "from": "qs-g", "variant": "T2", "n": 5, "qids": [q["qid"] for q in expected]}]
    assert {q["qid"] for q in core if q["bucket"] == "G-c"} == {f"q{i}" for i in range(25)} | {f"g{i}" for i in range(5)}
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


def _fill(g, rows: dict, name=gold_core.AUDIT_SHEET):
    """Fill sheet rows ``{qid: {column: value}}`` in place (through the csv writer)."""
    head, recs = review.read_tsv(g / name)
    out = []
    for _, r in recs:
        r.update(rows.get(r["qid"], {}))
        out.append(r)
    review.write_tsv(g / name, head, out)


def test_verdict_bound_to_query_and_gold_becomes_stale_after_a_rebuild(tmp_path):
    g, core, meta = _built(tmp_path)
    _fill(g, {"c1": {"verdict": "fix", "fixed_query": "a better query for the cited widget paper"},
              "c0": {"verdict": "drop"}})
    res = gold_core.apply_sheet(tmp_path, g / gold_core.AUDIT_SHEET)
    assert res["applied"] == 2 and res["verdicts"]["stale"] == 0
    # rebuild: c1 now holds another query (its source changed); c0 unchanged
    built2 = [dict(q, query="another query entirely") if q["qid"] == "c1" else q for q in core]
    write_set(g / gold_core.BUILT, built2)
    m = gold_core.freeze(g, built2)
    cur = {q["qid"]: q for q in [json.loads(x) for x in (g / gold_core.CORE).read_text().splitlines()]}
    assert m["verdicts"]["stale"] == 1 and m["verdicts"]["stale_qids"] == ["c1"]
    assert cur["c1"]["query"] == "another query entirely" and "query_original" not in cur["c1"]
    assert "c0" not in cur  # still bound: dropped


def test_filled_sheet_is_never_overwritten(tmp_path):
    g, core, meta = _built(tmp_path)
    _fill(g, {"c3": {"note": "check this one"}, "c4": {"verdict": "accept"}})
    before = (g / gold_core.AUDIT_SHEET).read_bytes()
    info = gold_core.write_sheets(g, core, None)  # same core: carried over in place
    assert info["audit"]["carried"] == 2 and not info["audit"]["kept_existing"]
    rows = {r["qid"]: r for _, r in review.read_tsv(g / gold_core.AUDIT_SHEET)[1]}
    assert rows["c3"]["note"] == "check this one" and rows["c4"]["verdict"] == "accept"
    changed = [dict(q, query="changed") if q["qid"] == "c3" else q for q in core]
    info = gold_core.write_sheets(g, changed, None)  # c3's query changed: its note cannot be carried
    assert info["audit"]["kept_existing"] and info["audit"]["written"] == "audit-queries.new.tsv"
    assert (g / "audit-queries.new.tsv").is_file()
    rows = {r["qid"]: r for _, r in review.read_tsv(g / gold_core.AUDIT_SHEET)[1]}
    assert rows["c3"]["note"] == "check this one"  # the filled sheet is untouched


def test_fixed_query_leak_is_refused(tmp_path):
    g, core, meta = _built(tmp_path)
    titles = {"pc1": "Sparse adapters for widgets"}
    check = gold_core.fix_checker(core, titles)
    assert "title" in check("c1", "find Sparse Adapters for Widgets please")
    r = [q for q in core if q["qid"] == "r1"][0]
    r["gold"]["value"], r["gold"]["values"] = "0.912", ["0.912"]
    assert "value" in gold_core.fix_checker(core, {})("r1", "results reaching 91.2% on widgets")
    assert check("c1", "a clean fixed query") is None


def test_tsv_round_trip_quotes_tabs_formulas_bom(tmp_path):
    p = tmp_path / "s.tsv"
    review.write_tsv(p, ["qid", "query", "verdict", "fixed_query"],
                     [{"qid": "a", "query": 'has "quotes"\tand a tab', "verdict": "", "fixed_query": "=HYPERLINK(1)"}])
    head, rows = review.read_tsv(p)
    assert rows[0][1]["query"] == 'has "quotes" and a tab' and rows[0][1]["fixed_query"] == "=HYPERLINK(1)"
    assert "'=HYPERLINK" in p.read_text()  # escaped on disk
    b = tmp_path / "bom.tsv"
    b.write_bytes("\ufeffqid\tverdict\tfixed_query\r\nc1\t Fix \t\"results for x\non dataset y\"\r\n".encode())
    v = review.read_verdicts(b, {"c1"})
    assert v["c1"]["verdict"] == "fix" and v["c1"]["fixed_query"] == "results for x on dataset y"
    b.write_text("qid\tverdict\tfixed_query\nc1\taccept\t\tstray\n")
    with pytest.raises(review.SheetError, match="line 2: 4 cells"):
        review.read_verdicts(b, {"c1"})


def test_gold_apply_waits_for_the_lock(tmp_path):
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import Lock, StageError
    g, core, meta = _built(tmp_path)
    _fill(g, {"c0": {"verdict": "drop"}})
    with Lock(Layout(tmp_path), "benchsets"):
        with pytest.raises(StageError, match="another run holds"):
            gold_core.apply_sheet(tmp_path, g / gold_core.AUDIT_SHEET)
    assert gold_core.apply_sheet(tmp_path, g / gold_core.AUDIT_SHEET)["applied"] == 1
