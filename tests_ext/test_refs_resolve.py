"""PKG-20261127-175: entry → corpus paper resolution (ids first, conservative titles) and the automatic
precision check on a synthetic corpus built from the entry fixture."""

from __future__ import annotations

import json
from pathlib import Path

from paperparse_ext.index import stage_refs
from paperparse_ext.refs import entry
from paperparse_ext.refs.resolve import CorpusIndex, resolve

FIX = Path(__file__).parent / "refs_fixtures" / "entries.jsonl"
ROWS = [json.loads(x) for x in FIX.read_text(encoding="utf-8").splitlines() if x.strip()]

T1 = "Attention is all you need for widget recognition"
T2 = "Deep residual learning for image recognition tasks"


def _rec(pid, aid, title, year=2017, doi=None, authors=("Ashish Vaswani",), found=True):
    return {"paper_id": pid, "arxiv_id": aid, "title": title, "year": year, "doi": doi, "authors": list(authors),
            "found": found}


def _p(**kw):
    base = {"arxiv": None, "doi": None, "year": None, "title": None, "authors_head": None}
    return {**base, **kw}


def test_id_wins_over_title_and_rules():
    idx = CorpusIndex([_rec("p1", "1706.03762", T1, doi="10.5555/aiayn"), _rec("p2", "1512.03385", T2, 2016)])
    # an arXiv id beats a title naming another paper
    assert resolve(_p(arxiv="1512.03385", title=T1, year=2017), idx) == {"status": "in_corpus", "paper_id": "p2",
                                                                        "how": "arxiv"}
    # an arXiv id outside the corpus is never matched by title
    assert resolve(_p(arxiv="2001.00001", title=T1, year=2017), idx)["status"] == "stub"
    assert resolve(_p(doi="10.5555/aiayn"), idx) == {"status": "in_corpus", "paper_id": "p1", "how": "doi"}
    assert resolve(_p(title=T1.upper() + ".", year=2018), idx) == {"status": "in_corpus", "paper_id": "p1",
                                                                  "how": "title"}
    assert resolve(_p(title=T1, year=2019), idx)["status"] == "stub"  # year off by 2
    assert resolve(_p(title=T1, year=None), idx)["status"] == "stub"  # no year, no author
    assert resolve(_p(title=T1, year=None, authors_head="vaswani"), idx)["paper_id"] == "p1"
    assert resolve(_p(title="Short title", year=2017), idx)["status"] == "stub"  # key < 25 characters
    assert resolve(_p(title=T1, year=2017, doi="10.9999/other"), idx)["status"] == "stub"  # DOI disagrees
    assert resolve(_p(), idx) == {"status": "unparsed", "paper_id": None, "how": None}


def test_two_title_candidates_resolve_to_none():
    idx = CorpusIndex([_rec("p1", "1706.03762", T1), _rec("p3", "1706.99999", T1)])
    assert resolve(_p(title=T1, year=2017), idx)["status"] == "stub"
    # a DOI two corpus papers claim is not used
    idx = CorpusIndex([_rec("p1", "1706.03762", T1, doi="10.5555/x"), _rec("p2", "1512.03385", T2, doi="10.5555/x")])
    assert resolve(_p(doi="10.5555/x"), idx)["status"] == "stub"


def test_automatic_precision_on_fixture_corpus():
    """Every fixture entry with a title becomes a corpus paper (synthetic arXiv ids); entries cite them
    by id; the check re-resolves them with the ids removed: precision 1.0."""
    parsed = [entry.parse(r["text"]) for r in ROWS]
    recs, cites = [], []
    for i, (r, p) in enumerate(zip(ROWS, parsed)):
        if not p["title"]:
            continue
        aid = f"2501.{i:05d}"
        recs.append(_rec(f"p{i:03d}", aid, r["title"] or p["title"], year=p["year"], authors=[p["authors_head"] or "x"]))
        cites.append({**p, "arxiv": aid, "paper_id": f"p{i:03d}", "status": "in_corpus", "how": "arxiv"})
    idx = CorpusIndex(recs)
    res = stage_refs.STAGE._precision(cites, idx)
    assert res["n"] == len(cites) and res["precision"] == 1.0
    assert res["recall"] is not None and 0.5 < res["recall"] <= 1.0


def test_review_precision_rules():
    """PKG-175 review: a known first-author disagreement refuses a title match; an entry's arXiv ids are
    never overridden by a DOI or a title; id conflicts never resolve."""
    survey = "A survey of large language models for widgets"
    idx = CorpusIndex([_rec("p2", "2303.18223", survey, 2023, doi="10.1000/j.x.2023.1", authors=["Wayne Xin Zhao"]),
                       _rec("p1", "1706.03762", T1)])
    assert resolve(_p(title=survey, year=2023, authors_head="other"), idx)["status"] == "stub"
    assert resolve(_p(title=survey, year=2023, authors_head="zhao"), idx)["paper_id"] == "p2"
    assert resolve(_p(title=survey, year=2023), idx)["paper_id"] == "p2"  # unknown author: the year rule
    # an entry whose (conflicting) arXiv ids exclude the candidate's never links by DOI or title
    assert resolve(_p(doi="10.1000/j.x.2023.1", arxiv_all=["2009.00009"]), idx)["status"] == "stub"
    assert resolve(_p(title=survey, year=2023, arxiv_all=["2309.99999"]), idx)["status"] == "stub"
    assert resolve(_p(title=survey, year=2023, arxiv_all=["2303.18223"]), idx)["paper_id"] == "p2"
    r = resolve(_p(title=survey, year=2023, arxiv_all=["2303.18223", "2309.99999"], id_conflict=True), idx)
    assert r == {"status": "unparsed", "paper_id": None, "how": "id_conflict"}


def test_negative_probe_on_fixture_corpus():
    """Entries that cite a paper outside the corpus (their own arXiv id) do not link to a corpus paper
    of another arXiv id when resolved without ids, even with a shared title and year."""
    parsed = [entry.parse(r["text"]) for r in ROWS]
    recs = [_rec(f"p{i:03d}", f"2501.{i:05d}", p["title"], year=p["year"], authors=["Someone Else"])
            for i, p in enumerate(parsed) if p["title"]]
    probes = [{**p, "arxiv": f"2601.{i:05d}", "status": "stub"} for i, p in enumerate(parsed)
              if p["title"] and p["authors_head"]]
    res = stage_refs.STAGE._false_links(probes, CorpusIndex(recs))
    assert res["n"] == len(probes) and res["false_links"] == 0 and res["rate"] == 0.0
