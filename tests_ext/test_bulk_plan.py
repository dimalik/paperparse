"""Scope rules, dedup, estimates and ``plan`` (PKG-20261126-161)."""

import json
from pathlib import Path

from paperparse_ext.bulk import acl
from paperparse_ext.bulk.cli import main
from paperparse_ext.bulk.plan import DEFAULT_SCOPE, compute_plan, load_scope
from paperparse_ext.bulk.state import State, state_path

FIX = Path(__file__).parent / "bulk_fixtures" / "acl"


def _corpus(tmp_path) -> Path:
    c = tmp_path / "c"
    st = State(state_path(c))
    acl.load(FIX, st)
    st.close()
    return c


def _run(capsys, *args) -> tuple[int, dict]:
    rc = main(list(args))
    return rc, json.loads(capsys.readouterr().out)


def _rows(c: Path) -> dict:
    st = State(state_path(c))
    try:
        return {i["item_id"]: i for i in st.items()}
    finally:
        st.close()


def _scope(tmp_path, **changes) -> Path:
    d = json.loads(DEFAULT_SCOPE.read_text(encoding="utf-8"))
    for r in d["rules"]:
        if r["name"] in changes:
            r.update(changes[r["name"]])
    p = tmp_path / f"scope-{len(list(tmp_path.glob('scope-*')))}.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    return p


def test_plan_without_apply_writes_nothing(tmp_path, capsys):
    c = _corpus(tmp_path)
    db = state_path(c)
    before = db.read_bytes()
    files_before = sorted(p.name for p in db.parent.iterdir())
    rc, out = _run(capsys, "--corpus", str(c), "plan")
    assert rc == 0 and out["applied"] is False
    assert db.read_bytes() == before
    assert sorted(p.name for p in db.parent.iterdir()) == files_before
    assert all(i["state"] == "known" for i in _rows(c).values())
    assert out["changes"]["planned"] == 8


def test_plan_no_state_is_not_found(tmp_path, capsys):
    rc, out = _run(capsys, "--corpus", str(tmp_path / "none"), "plan")
    assert rc == 3 and out["error"]["code"] == "not_found"
    assert not (tmp_path / "none").exists()


def test_apply_assigns_highest_rule(tmp_path, capsys):
    c = _corpus(tmp_path)
    rc, out = _run(capsys, "--corpus", str(c), "plan", "--apply")
    assert rc == 0 and out["applied"] is True
    rows = _rows(c)
    got = {k.split(":", 1)[1]: (v["state"], v["rule"], v["priority"]) for k, v in rows.items()}
    assert got["2023.acl-long.1"] == ("planned", "t1-main", 50)
    assert got["2023.acl-long.2"] == ("planned", "t0-gec-keywords", 90)  # t1 paper that also matches GEC
    assert got["P16-1001"] == ("planned", "t0-gec-keywords", 90)
    assert got["W13-3601"] == ("planned", "t0-shared-tasks", 90)
    assert got["W13-5002"] == ("planned", "t0-bea", 90)
    for i in ("2020.bea-1.1", "2020.bea-1.2", "2020.bea-1.3"):
        assert got[i] == ("planned", "t0-bea", 90)
    # t2-rest is disabled: the 2016 / 2015 papers without another rule stay known
    assert got["P16-1099"] == ("known", None, None) and got["P15-2001"] == ("known", None, None)
    assert out["rules"]["t2-rest"]["items"] == 0 and out["unassigned"] == 2
    # enabling t2-rest picks up the two 2010+ papers that had no rule
    rc, out = _run(capsys, "--corpus", str(c), "plan", "--scope", str(_scope(tmp_path, **{"t2-rest": {"enabled": True}})))
    assert out["rules"]["t2-rest"]["items"] == 2


def test_replan_moves_back_and_never_touches_later_states(tmp_path, capsys):
    c = _corpus(tmp_path)
    _run(capsys, "--corpus", str(c), "plan", "--apply")
    st = State(state_path(c))
    st.set_fetched("acl:2020.bea-1.1", state="fetched", sha256="a" * 64, n_bytes=1, n_pages=7, paper_id="a" * 16)
    st.close()
    scope = _scope(tmp_path, **{"t1-main": {"enabled": False}, "t0-bea": {"enabled": False}})
    _run(capsys, "--corpus", str(c), "plan", "--apply", "--scope", str(scope))
    rows = _rows(c)
    assert (rows["acl:2023.acl-long.1"]["state"], rows["acl:2023.acl-long.1"]["rule"]) == ("known", None)
    assert rows["acl:2020.bea-1.2"]["state"] == "known"
    assert (rows["acl:2020.bea-1.1"]["state"], rows["acl:2020.bea-1.1"]["rule"]) == ("fetched", "t0-bea")
    assert rows["acl:2023.acl-long.2"]["state"] == "planned"


def test_seed_override_priority(tmp_path, capsys):
    c = _corpus(tmp_path)
    ids = tmp_path / "ids.txt"
    ids.write_text("acl:P15-2001\n", encoding="utf-8")
    _run(capsys, "--corpus", str(c), "add-ids", str(ids), "--priority", "95")
    st = State(state_path(c))
    acl.load(FIX, st)  # re-loading keeps set "seeds"
    st.close()
    _run(capsys, "--corpus", str(c), "plan", "--apply")
    r = _rows(c)["acl:P15-2001"]
    assert (r["set_name"], r["state"], r["rule"], r["priority"]) == ("seeds", "planned", "seeds", 95)


def _items(*specs):
    out = []
    for iid, extra in specs:
        src, sid = iid.split(":", 1)
        out.append({"item_id": iid, "source": src, "source_id": sid, "set_name": "seeds", "state": "known",
                    "title": "t", "abstract": None, "doi": None, "arxiv_id": None, "n_pages": None,
                    "priority_override": None, "rule": None, "priority": None, "detail": None, **extra})
    return out


def test_dedup_doi_case_and_arxiv_id():
    scope = load_scope()
    items = _items(
        ("acl:2023.acl-long.5", {"set_name": "acl", "venue": "acl", "year": 2023, "doi": "10.18653/v1/2023.acl-long.5"}),
        ("arxiv:2301.00005", {"doi": "10.18653/V1/2023.ACL-LONG.5", "arxiv_id": "2301.00005"}),  # seeds: 100 > 50
        ("acl:2023.acl-long.9", {"arxiv_id": "2301.09999"}),
        ("arxiv:2301.09999", {"arxiv_id": "2301.09999"}),                                       # tie: acl first
    )
    res = compute_plan(items, scope)
    ch = {c[0]: c for c in res["changes"]}
    assert ch["arxiv:2301.00005"][1] == "planned"
    assert ch["acl:2023.acl-long.5"][1:] == ("skipped", "t1-main", 50, "dup_of:arxiv:2301.00005")
    assert ch["acl:2023.acl-long.9"][1] == "planned"
    assert ch["arxiv:2301.09999"][1:] == ("skipped", "seeds", 100, "dup_of:acl:2023.acl-long.9")
    assert res["report"]["dups"] == 2
    # tie on priority and source: the smaller item_id wins
    res = compute_plan(_items(("arxiv:2301.00002", {"doi": "10.1/X"}), ("arxiv:2301.00001", {"doi": "10.1/x"})),
                       scope)
    assert {c[0]: c[4] for c in res["changes"]}["arxiv:2301.00002"] == "dup_of:arxiv:2301.00001"


def test_dedup_end_to_end(tmp_path, capsys):
    c = _corpus(tmp_path)
    st = State(state_path(c))
    st.upsert_ids([{"item_id": "arxiv:2301.00001", "source": "arxiv", "source_id": "2301.00001",
                    "arxiv_id": "2301.00001", "doi": "10.18653/V1/2023.ACL-LONG.1",
                    "pdf_url": "https://arxiv.org/pdf/2301.00001"}], "seeds", None)
    st.close()
    _, out = _run(capsys, "--corpus", str(c), "plan", "--apply")
    rows = _rows(c)
    assert rows["arxiv:2301.00001"]["state"] == "planned"
    assert (rows["acl:2023.acl-long.1"]["state"], rows["acl:2023.acl-long.1"]["detail"]) == \
        ("skipped", "dup_of:arxiv:2301.00001")
    assert out["dups"] == 1


def test_estimates(tmp_path, capsys):
    c = _corpus(tmp_path)
    _run(capsys, "--corpus", str(c), "plan", "--apply")
    st = State(state_path(c))
    st.set_fetched("acl:2020.bea-1.1", state="fetched", sha256="a" * 64, n_bytes=1, n_pages=7, paper_id="a" * 16)
    st.set_fetched("acl:2020.bea-1.2", state="added", sha256="b" * 64, n_bytes=1, n_pages=30, paper_id="b" * 16)
    st.close()
    _, out = _run(capsys, "--corpus", str(c), "plan", "--ppm", "16")
    bea = out["rules"]["t0-bea"]
    assert bea["items"] == bea["kept"] == 4
    assert bea["by_state"] == {"added": 1, "fetched": 1, "planned": 2}
    pages = 7 + 30 + 2 * 12
    assert bea["est_pages"] == pages
    assert round(bea["est_gb"], 3) == round(4 * 4 / 1024, 3)
    assert bea["est_parse_days_24h"] == round(pages / 16 / 1440, 3)
    tot = out["total"]
    assert tot["items"] == 8 and tot["est_pages"] == pages + 4 * 12
    assert tot["est_gb"] == round(8 * 4 / 1024, 3)
    _, out = _run(capsys, "--corpus", str(c), "plan", "--ppm", "10")
    assert out["total"]["est_parse_days_24h"] == round((pages + 48) / 10 / 1440, 3)


def test_bad_scope(tmp_path, capsys):
    c = _corpus(tmp_path)
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"rules": [{"name": "x", "priority": 1, "where": {"colour": "red"}}]}), encoding="utf-8")
    rc, out = _run(capsys, "--corpus", str(c), "plan", "--scope", str(p))
    assert rc == 2 and out["error"]["code"] == "bad_scope"
    rc, _ = _run(capsys, "--corpus", str(c), "plan", "--scope", str(tmp_path / "missing.json"))
    assert rc == 3
