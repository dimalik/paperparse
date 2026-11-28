"""PKG-20261128-187: guarded identity resolution of external records — the main index (read-only) first,
then the session corpus's catalog. Negative probes (pairs that must not link) and the positive title
rule; the counters the commands echo. Offline."""

from __future__ import annotations

import hashlib
import json

import pytest

from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.guard import Guard
from paperparse_ext.lit.resolve import upsert
from paperparse_ext.refs.tools import open_readonly

P1, P2, P4, P5 = "a1" * 8, "b2" * 8, "d4" * 8, "e5" * 8
T_ALPHA = "Alpha Widgets for Italian Error Correction"
T_BETA = "Beta widget analysis of many things"
T_DUP = "Gamma duplicated title for testing purposes"


@pytest.fixture()
def main(tmp_path):
    path = tmp_path / "corpus" / "catalog.sqlite"
    cat = open_catalog(path)
    rows = [("M1", {"arxiv": "2402.00001"}, T_ALPHA, ["Ada Lovelace"], 2024, P1),
            ("M2", {"arxiv": "2402.00002", "doi": "10.1000/shared"}, T_BETA, ["Grace Hopper"], 2024, P2),
            ("S1", {"doi": "10.1000/stub"}, "A stub work without any corpus paper", ["Al Stub"], 2020, None),
            ("M4", {"arxiv": "2402.00004"}, T_DUP, ["Alan Turing"], 2023, P4),
            ("M5", {"arxiv": "2402.00005"}, T_DUP, ["Alan Turing"], 2023, P5)]
    for _, ids, title, authors, year, pid in rows:
        w = upsert(cat, {"source": "arxiv", "ids": ids, "title": title, "authors": authors, "year": year},
                   title_match=False).work_id
        if pid:
            cat.add_version(w, kind="local", paper_id=pid, fidelity="chandra", pdf_sha256=pid * 4)
    cat.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    ro = open_readonly(path)
    yield ro
    ro.close()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before  # never written


@pytest.fixture()
def side(tmp_path):
    cat = open_catalog(tmp_path / "side" / "catalog.sqlite")
    yield cat
    cat.close()


def _guard(side, tmp_path, main=None):
    return Guard(side, tmp_path / "side" / "merge-candidates.jsonl", main)


def _pairs(tmp_path):
    p = tmp_path / "side" / "merge-candidates.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def _works(cat):
    return cat.conn.execute("SELECT count(*) FROM work WHERE merged_into IS NULL").fetchone()[0]


def test_arxiv_a_with_the_doi_of_arxiv_b_main_path(side, main, tmp_path):
    g = _guard(side, tmp_path, main)
    r = g.resolve({"source": "s2", "ids": {"arxiv": "2501.00009", "doi": "10.1000/shared"}, "title": "Other work",
                   "year": 2025})
    assert r.where == "side" and r.key == f"x:{r.work_id}" and "doi" not in r.ids
    assert side.idents(r.work_id) == {"arxiv": ["2501.00009"]}  # the DOI is not attached
    assert _pairs(tmp_path) == [{"a": "2402.00002", "b": "2501.00009", "reason": "doi", "doi": "10.1000/shared"}]
    assert g.stats.doi_dropped == 1 and g.stats.side_new == 1 and g.stats.indexed == 0


def test_arxiv_a_with_the_doi_of_arxiv_b_side_path(side, tmp_path):
    g = _guard(side, tmp_path)
    a = g.resolve({"source": "s2", "ids": {"arxiv": "2501.00100", "doi": "10.1000/sidedoi"}, "title": "One"})
    b = g.resolve({"source": "openalex", "ids": {"arxiv": "2501.00200", "doi": "10.1000/sidedoi"}, "title": "Two"})
    assert a.work_id != b.work_id and _works(side) == 2  # never one work
    assert side.idents(b.work_id) == {"arxiv": ["2501.00200"]}
    assert _pairs(tmp_path) == [{"a": "2501.00100", "b": "2501.00200", "reason": "doi", "doi": "10.1000/sidedoi"}]
    g.resolve({"source": "openalex", "ids": {"arxiv": "2501.00200", "doi": "10.1000/sidedoi"}, "title": "Two"})
    assert len(_pairs(tmp_path)) == 1  # one line per pair and reason
    # a DOI deriving another arXiv id than the record's own: dropped before anything else
    c = g.resolve({"source": "s2", "ids": {"arxiv": "2501.00300", "doi": "10.48550/arXiv.2501.00400"}, "title": "Three"})
    assert side.idents(c.work_id) == {"arxiv": ["2501.00300"]} and g.stats.doi_dropped == 3


def test_openalex_and_s2_records_of_one_paper_are_one_candidate(side, main, tmp_path):
    g = _guard(side, tmp_path, main)
    a = g.resolve({"source": "openalex", "ids": {"openalex": "W100", "doi": "10.48550/arxiv.2301.01234"},
                   "title": "Widgets from arXiv", "year": 2023, "authors": ["Ada Lovelace"]})
    b = g.resolve({"source": "s2", "ids": {"s2": "a" * 40, "arxiv": "2301.01234", "doi": "10.1000/widgets"},
                   "title": "Widgets From arXiv: Published Version", "year": 2023})
    assert a.key == b.key and _works(side) == 1 and b.matched_by == "id"
    assert set(side.idents(a.work_id)) == {"openalex", "doi", "arxiv", "s2"}
    assert g.stats.as_dict() == {"indexed": 0, "side_new": 1, "side_matched": 1, "matched_by_title": 0,
                                 "doi_dropped": 0, "refused": 0, "title_refused": 0}


def test_indexed_by_arxiv_creates_no_side_work(side, main, tmp_path):
    g = _guard(side, tmp_path, main)
    r = g.resolve({"source": "s2", "ids": {"s2": "f" * 40, "arxiv": "2402.00001"}, "title": T_ALPHA})
    assert (r.where, r.key, r.paper_id, r.matched_by) == ("indexed", P1, P1, "id")
    assert _works(side) == 0 and g.stats.indexed == 1
    s = g.resolve({"source": "openalex", "ids": {"doi": "10.1000/stub"}, "title": "A stub work without any corpus "
                                                                                   "paper", "year": 2020})
    assert s.where == "side"  # a main hit that is not a corpus paper is not "indexed"


def test_negative_probes(side, main, tmp_path):
    g = _guard(side, tmp_path, main)
    rec = {"source": "s2", "title": "Same title for two arXiv preprints here", "year": 2025, "authors": ["Bo Li"]}
    a = g.resolve({**rec, "ids": {"arxiv": "2501.00011"}})
    b = g.resolve({**rec, "ids": {"arxiv": "2501.00012"}})
    assert a.work_id != b.work_id
    assert {"a": "2501.00011", "b": "2501.00012", "reason": "title",
            "title_key": "same title for two arxiv preprints here"} in _pairs(tmp_path)
    rec2 = {"source": "openalex", "title": "Same title year but other first authors", "year": 2025}
    c = g.resolve({**rec2, "ids": {"openalex": "W9001"}, "authors": ["Ann Smith"]})
    d = g.resolve({**rec2, "ids": {"openalex": "W9002"}, "authors": ["Bob Jones"]})
    assert c.work_id != d.work_id
    # a record with an arXiv id never matches the main index by title
    e = g.resolve({"source": "s2", "ids": {"arxiv": "2501.00013"}, "title": T_ALPHA, "year": 2024,
                   "authors": ["Ada Lovelace"]})
    assert e.where == "side"
    # an identifier disagreeing with the main candidate blocks the title rule
    f = g.resolve({"source": "openalex", "ids": {"doi": "10.1000/another-publisher"}, "title": T_BETA, "year": 2024,
                   "authors": ["Grace Hopper"]})
    assert f.where == "side"
    # two main corpus works fit the title rule: refused, counted
    h = g.resolve({"source": "openalex", "ids": {"doi": "10.1000/dup"}, "title": T_DUP, "year": 2023,
                   "authors": ["A. Turing"]})
    assert h.where == "side" and g.stats.title_refused == 1
    assert _works(side) == 7 and g.stats.indexed == 0


def test_positive_title_rule_on_the_main_index(side, main, tmp_path):
    g = _guard(side, tmp_path, main)
    r = g.resolve({"source": "openalex", "ids": {"doi": "10.1000/pub-alpha", "openalex": "W77"},
                   "title": "Alpha widgets for Italian error-correction", "year": 2025, "authors": ["A. Lovelace"]})
    assert (r.where, r.key, r.matched_by) == ("indexed", P1, "title")
    assert g.stats.matched_by_title == 1 and g.stats.indexed == 1 and _works(side) == 0
    short = g.resolve({"source": "openalex", "ids": {"doi": "10.1000/short"}, "title": "Alpha widgets",
                       "year": 2024, "authors": ["Ada Lovelace"]})
    assert short.where == "side"  # a title key under 25 characters never matches


def test_side_title_match_only_when_unique_and_agreeing(side, tmp_path):
    g = _guard(side, tmp_path)
    t = "A long enough title for the title rule"
    a = g.resolve({"source": "openalex", "ids": {"openalex": "W1"}, "title": t, "year": 2022, "authors": ["Kim Lee"]})
    b = g.resolve({"source": "s2", "ids": {"s2": "1" * 40}, "title": t, "year": 2023, "authors": ["K. Lee"]})
    assert a.work_id == b.work_id and b.matched_by == "title" and g.stats.matched_by_title == 1
    c = g.resolve({"source": "openalex", "ids": {"openalex": "W2"}, "title": t, "year": 2022, "authors": ["Kim Lee"]})
    assert c.work_id != a.work_id  # an OpenAlex id disagreeing with the candidate's blocks the title match
    none = g.resolve({"source": "s2", "ids": {}, "title": ""})
    assert none.refused and g.stats.refused == 1


def test_no_main_catalog_gives_side_keys_only(side, tmp_path):
    g = _guard(side, tmp_path, None)
    r = g.resolve({"source": "s2", "ids": {"arxiv": "2402.00001"}, "title": T_ALPHA})
    assert r.where == "side" and r.key.startswith("x:w")


# --- review fixes ---------------------------------------------------------------------------------

def test_a_record_refused_on_both_paths_counts_once(tmp_path, side):
    path = tmp_path / "m" / "catalog.sqlite"
    cat = open_catalog(path)
    w = upsert(cat, {"source": "arxiv", "ids": {"arxiv": "2402.00001"}, "title": "Main one"}).work_id
    cat.add_version(w, kind="local", paper_id=P1, fidelity="chandra", pdf_sha256=P1 * 4)
    upsert(cat, {"source": "s2", "ids": {"s2": "5" * 40}, "title": "A stub"})
    cat.close()
    main = open_readonly(path)
    try:
        upsert(side, {"source": "s2", "ids": {"arxiv": "2501.00777", "s2": "5" * 40}, "title": "Side work"})
        g = _guard(side, tmp_path, main)
        r = g.resolve({"source": "s2", "ids": {"arxiv": "2402.00001", "s2": "5" * 40}, "title": "Conflicted"})
        assert r.refused and g.stats.refused == 1
    finally:
        main.close()


def test_side_check_and_upsert_are_one_transaction(tmp_path):
    """Two commands resolve conflicting records at once: thread 1 holds the SIDE write transaction from
    its check to its upsert, so thread 2's check sees thread 1's DOI and drops it — two works, never one."""
    import threading
    import time as _t

    from paperparse_ext.lit import guard as G

    path = tmp_path / "side" / "catalog.sqlite"
    open_catalog(path).close()
    in_check, results = threading.Event(), {}
    real = G.Guard._side_safe

    def slow_safe(self, ids):
        res = real(self, ids)
        if getattr(self, "_slow", False):
            in_check.set()
            _t.sleep(0.4)  # thread 2 tries to check meanwhile
        return res

    def run(name, rec, slow):
        cat = open_catalog(path)
        try:
            g = Guard(cat, tmp_path / "side" / "merge-candidates.jsonl")
            g._slow = slow
            results[name] = g.resolve(rec).work_id
        finally:
            cat.close()

    G.Guard._side_safe = slow_safe
    try:
        t1 = threading.Thread(target=run, args=("a", {"source": "s2", "ids": {"arxiv": "2501.01001",
                                                                             "doi": "10.1000/race"}, "title": "A"}, True))
        t1.start()
        assert in_check.wait(5)
        t2 = threading.Thread(target=run, args=("b", {"source": "s2", "ids": {"arxiv": "2501.01002",
                                                                             "doi": "10.1000/race"}, "title": "B"}, False))
        t2.start()
        t1.join(10)
        t2.join(10)
    finally:
        G.Guard._side_safe = real
    cat = open_catalog(path)
    try:
        assert results["a"] != results["b"] and _works(cat) == 2
        assert cat.idents(results["b"]) == {"arxiv": ["2501.01002"]}  # the DOI was dropped, not merged
    finally:
        cat.close()
    assert _pairs(tmp_path)[0]["reason"] == "doi"


def test_append_line_closes_a_torn_line(tmp_path):
    from paperparse_ext.lit.guard import append_line

    p = tmp_path / "x.jsonl"
    append_line(p, b'{"a": 1}\n')
    with open(p, "ab") as f:
        f.write(b'{"a": 2, "b')  # a crash mid-write
    append_line(p, b'{"a": 3}\n')
    lines = p.read_bytes().split(b"\n")
    assert lines[0] == b'{"a": 1}' and lines[2] == b'{"a": 3}' and json.loads(lines[2]) == {"a": 3}
