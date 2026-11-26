"""PKG-20261126-156: `lit search`, `cites`, `similar`, `providers`, `show` fetch, `sync-local --resolve`
end to end through the CLI, on a temporary corpus, with the fake transport and clock. Offline."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout

import pytest

from corpus_helpers import make_doc, write_parse_dir
from lit_fakes import FakeClock, FakeTransport
from paperparse_ext.corpus import cli as corpus_cli
from paperparse_ext.lit import cli, config
from paperparse_ext.lit import transport as http
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.search import rrf_lists

SHA_ARXIV = "abcdef0123456789" + "1" * 48
SHA_NONE = "1234567890abcdef" + "3" * 48
FAKES = ("s2-secret-AAAA1111", "oa-secret-BBBB2222", "secret.person@example.invalid")
A, B, C, D, E = ("a" * 40, "b" * 40, "c" * 40, "d" * 40, "e" * 40)
S2_HOST = "api.semanticscholar.org"


def _doc(kind: str) -> dict:
    d = make_doc()
    by = {b["id"]: b for b in d["blocks"]}
    if kind == "arxiv":
        stamp = "arXiv:2301.01234v2 [cs.CL] 3 Jan 2023"
        by["p000-b000"]["text"] = by["p000-b000"]["md"] = stamp
        d["furniture"][0]["text"] = stamp
        by["p000-b001"]["text"] = by["p000-b001"]["md"] = "Widgets from arXiv"
    else:
        by["p000-b001"]["text"] = by["p000-b001"]["md"] = "Widgets without identifiers"
    return d


def _env(tmp_path, monkeypatch, *, s2_key=True, oa_key=True):
    for n in ("S2_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "OPENALEX_API_KEY", "UNPAYWALL_EMAIL"):
        monkeypatch.delenv(n, raising=False)
    env = tmp_path / "literature.env"
    lines = ([f"S2_API_KEY={FAKES[0]}"] if s2_key else []) + ([f"OPENALEX_API_KEY={FAKES[1]}"] if oa_key else [])
    env.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setenv("PAPERPARSE_LIT_ENV", str(env))
    monkeypatch.setenv("UNPAYWALL_EMAIL", FAKES[2])


@pytest.fixture()
def world(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch)

    def forbid(*a, **k):
        raise AssertionError("real transport used")

    monkeypatch.setattr(http, "http_transport", forbid)
    c = tmp_path / "corpus"
    for kind, sha in (("arxiv", SHA_ARXIV), ("none", SHA_NONE)):
        out = write_parse_dir(tmp_path / f"out-{kind}", sha=sha, doc=_doc(kind))
        with redirect_stdout(io.StringIO()):
            assert corpus_cli.main(["add", str(out), "--corpus", str(c), "--no-embed"]) == 0
    clock = FakeClock()
    tr = FakeTransport(clock)
    outputs: list[str] = []

    def run(*args):
        o, e = io.StringIO(), io.StringIO()
        with redirect_stdout(o), redirect_stderr(e):
            rc = cli.main(["--corpus", str(c), *[str(x) for x in args]], transport=tr, clock=clock)
        outputs.append(o.getvalue() + e.getvalue())
        return rc, json.loads(o.getvalue())

    class W:
        pass

    w = W()
    w.corpus, w.clock, w.tr, w.run, w.outputs, w.tmp = c, clock, tr, run, outputs, tmp_path
    return w


def _events(corpus, type_=None) -> list[dict]:
    ev = [json.loads(ln) for p in sorted((corpus / "log").glob("events-*.jsonl"))
          for ln in p.read_text().splitlines()]
    return [e for e in ev if type_ is None or e["type"] == type_]


def _by_arxiv(results, aid="2301.01234"):
    return [r for r in results if aid in r["ids"].get("arxiv", [])]


def test_search_merges_local_openalex_s2(world):
    rc, out = world.run("search", "widgets", "--q", "alt", "--need", "how widgets work")
    assert rc == 0
    assert out["sources"] == {"local": "ok", "openalex": "ok", "s2": "ok"}
    assert out["need"] == "how widgets work" and out["phrasings"] == ["widgets", "alt"]
    [hit] = _by_arxiv(out["results"])
    assert {li["source"] for li in hit["lists"]} == {"local", "openalex", "s2"}
    assert hit["have"] == "parsed" and hit is out["results"][0]
    assert {"openalex": ["W100"], "s2": [A], "sha256": [SHA_ARXIV]}.items() <= hit["ids"].items()
    assert set(hit) == {"work_id", "title", "year", "venue", "authors", "abstract", "cited_by_count", "ids", "have",
                        "score", "lists"}
    assert len(hit["abstract"]) <= 400 and hit["year"] == 2023
    assert out["allowance"] == {"openalex_used_usd": 0.002, "openalex_cap_usd": 0.8}
    wids = [r["work_id"] for r in out["results"]]
    assert len(wids) == len(set(wids))


def test_rrf_hand_computed():
    lists = [{"source": "local", "phrasing": 0, "ids": ["A", "B", "C", "D"]},
             {"source": "openalex", "phrasing": 0, "ids": ["D", "B"]},
             {"source": "s2", "phrasing": 1, "ids": ["C"]}]
    got = rrf_lists(lists)
    # A = 1/61; B = 1/62 + 1/62; C = 1/63 + 1/61; D = 1/64 + 1/61
    assert [w for w, _, _ in got] == ["C", "B", "D", "A"]
    s = {w: sc for w, sc, _ in got}
    assert s["C"] == pytest.approx(1 / 63 + 1 / 61) and s["B"] == pytest.approx(2 / 62)
    assert s["D"] == pytest.approx(1 / 64 + 1 / 61) and s["A"] == pytest.approx(1 / 61)
    assert dict((w, li) for w, _, li in got)["B"] == [{"source": "local", "phrasing": 0, "rank": 2},
                                                      {"source": "openalex", "phrasing": 0, "rank": 2}]


def test_exclude_by_other_identifier_and_year_filters(world):
    rc, out = world.run("search", "widgets", "--year-from", "2019", "--year-to", "2023",
                        "--exclude", "doi:10.1000/widgets", "--exclude", "doi:10.9/unknown")
    assert rc == 0
    oa = [c for c in world.tr.calls if c["host"] == "api.openalex.org"][0]["params"]
    s2 = [c for c in world.tr.calls if c["host"] == S2_HOST][0]["params"]
    assert oa["filter"] == "from_publication_date:2019-01-01,to_publication_date:2023-12-31"
    assert s2["year"] == "2019-2023"
    assert _by_arxiv(out["results"]) == []  # excluded by its S2 DOI; hit as arXiv/local/OpenAlex
    titles = {r["title"] for r in out["results"]}
    assert "Gadget theory" in titles and "Old widgets" not in titles  # 2001 dropped after the merge
    assert out["exclude_unknown"] == ["doi:10.9/unknown"]
    rc, out = world.run("search", "widgets", "--sort", "year", "--from", "openalex")
    years = [r["year"] for r in out["results"]]
    assert years == sorted(years, reverse=True) and "Old widgets" in {r["title"] for r in out["results"]}
    assert out["sources"]["s2"] == "not_requested" and out["sources"]["local"] == "not_requested"


def test_no_s2_key(world, monkeypatch):
    _env(world.tmp, monkeypatch, s2_key=False)
    rc, out = world.run("search", "widgets")
    assert rc == 0 and out["sources"]["s2"] == "unavailable: no_key" and out["sources"]["openalex"] == "ok"
    assert world.run("sync-local")[0] == 0
    rc, out = world.run("similar", "arxiv:2301.01234", "--limit", "5")
    assert rc == 0 and out["sources"]["openalex"] == "ok"
    assert [r["title"] for r in out["results"]] == ["Gadget theory", "Old widgets"]
    assert all(r["lists"][0]["source"] == "openalex" for r in out["results"])
    rc, out = world.run("cites", "arxiv:2301.01234", "--direction", "refs")
    assert rc == 0 and out["sources"] == {"openalex": "ok", "s2": "unavailable: no_key"}
    assert world.tr.urls(S2_HOST) == []


def test_s2_degraded_does_not_fail(world):
    world.tr.fail[S2_HOST] = [429, 429, 429]
    rc, out = world.run("search", "widgets")
    assert rc == 0 and out["sources"]["s2"] == "degraded: 429" and out["sources"]["openalex"] == "ok"
    assert len(world.tr.urls(S2_HOST)) == 3 and world.clock.sleeps.count(2.0) == 1
    world.tr.fail["api.openalex.org"] = [503] * 3
    world.tr.fail[S2_HOST] = [500] * 3
    rc, out = world.run("search", "nothing-local-matches", "--from", "openalex,s2", "--fresh")
    assert rc == 1 and out["answered"] == [] and out["results"] == []


def test_allowance_exhausted_lookups_still_sent(world, monkeypatch):
    _env(world.tmp, monkeypatch, s2_key=False)
    cat = open_catalog(config.catalog_path(world.corpus))
    cat.add_usage("openalex", http.utc_day(world.clock.time()), 500, 0.7995)
    cat.close()
    rc, out = world.run("search", "widgets")
    assert rc == 0 and out["sources"]["openalex"] == "allowance_exhausted" and out["sources"]["local"] == "ok"
    assert world.tr.calls == []
    rc, out = world.run("show", "doi:10.1000/old")
    assert rc == 0 and out["work"]["ids"]["openalex"] == ["W300"]
    assert [c["path"] for c in world.tr.calls] == ["/works/doi:10.1000/old"]
    rc, out = world.run("providers")
    assert out["openalex"]["used_usd"] == 0.7995 and out["openalex"]["requests_today"] == 501


def test_cache_and_no_credentials_anywhere(world):
    assert world.run("search", "widgets")[0] == 0
    n = len(world.tr.calls)
    assert n == 2
    assert world.run("search", "widgets")[0] == 0
    assert len(world.tr.calls) == n  # all from the cache
    assert world.run("search", "widgets", "--fresh")[0] == 0
    assert len(world.tr.calls) == 2 * n
    world.tr.fail["api.openalex.org"] = ["network"] * 3
    rc, out = world.run("search", "other", "--from", "openalex")
    assert rc == 1 and out["sources"]["openalex"] == "degraded: network"
    cat = open_catalog(config.catalog_path(world.corpus))
    rows = [dict(r) for r in cat.conn.execute("SELECT request, body FROM provider_cache")]
    cat.close()
    rc, prov = world.run("providers")
    assert prov["openalex"]["key"] is True and prov["s2"]["key"] is True and prov["local"] == {"papers": 2}
    assert set(prov["openalex"]) == {"key", "used_usd", "cap_usd", "requests_today"}
    blob = json.dumps(rows) + "\n".join(world.outputs) + json.dumps(_events(world.corpus))
    for v in FAKES:
        assert v not in blob


def test_cites_refs_with_s2_contexts_and_edges(world):
    assert world.run("sync-local")[0] == 0
    rc, out = world.run("cites", "arxiv:2301.01234", "--direction", "refs")
    assert rc == 0 and out["sources"]["s2"] == "ok"
    by = {r["ids"]["s2"][0]: r for r in out["results"]}
    assert set(by) == {B, C}
    assert by[B]["contexts"] == ["ctx one", "ctx two", "ctx three"] and "contexts" not in by[C]
    assert by[B]["lists"] == [{"source": "s2", "rank": 1}]
    cat = open_catalog(config.catalog_path(world.corpus))
    try:
        wid = cat.find_ident("arxiv", "2301.01234")
        nb = cat.neighbours(wid, "refs")
        assert {e["source"] for e in nb} == {"s2"} and len(nb) == 2
        meta = next(e["meta"] for e in nb if e["work_id"] == by[B]["work_id"])
        assert meta == {"is_influential": True, "intents": ["methodology", "background"],
                        "contexts": ["ctx one", "ctx two", "ctx three"]}
        [f] = cat.edge_fetches(wid)
        assert (f["direction"], f["source"], f["n"], f["complete"]) == ("refs", "s2", 2, True)
    finally:
        cat.close()
    n = len(world.tr.calls)
    rc, again = world.run("cites", "arxiv:2301.01234", "--direction", "refs")
    assert rc == 0 and len(world.tr.calls) == n and again["results"] == out["results"]
    rc, show = world.run("show", "arxiv:2301.01234")
    assert show["edges_fetched"][0]["source"] == "s2"


def test_cites_citing_merges_openalex_and_s2(world):
    assert world.run("sync-local")[0] == 0
    rc, out = world.run("cites", "arxiv:2301.01234", "--direction", "citing")
    assert rc == 0 and out["sources"] == {"openalex": "ok", "s2": "ok"}
    assert [r["title"] for r in out["results"]] == ["Another citing work", "Citing widgets in OpenAlex",
                                                    "Citing widgets with context"]
    assert out["results"][2]["contexts"] == ["As shown by the widget paper, widgets are small."]
    rc, out = world.run("cites", "arxiv:2301.01234", "--direction", "citing", "--year-from", "2020",
                        "--sort", "year")
    assert [r["year"] for r in out["results"]] == [2025, 2024]
    rc, out = world.run("cites", "1234567890", "--direction", "refs")
    assert rc == 1 and out["sources"] == {"openalex": "error: no_provider_id", "s2": "error: no_provider_id"}


def test_similar_with_s2(world):
    assert world.run("sync-local")[0] == 0
    rc, out = world.run("similar", "arxiv:2301.01234", "--not", "s2:" + C)
    assert rc == 0 and out["sources"]["s2"] == "ok"
    assert [r["ids"]["s2"] for r in out["results"]] == [[B]]  # C is a negative, not returned
    post = [c for c in world.tr.calls if c["method"] == "POST"][0]
    assert json.loads(post["body"]) == {"positivePaperIds": [A], "negativePaperIds": [C]}


def test_each_command_appends_one_event(world):
    assert world.run("sync-local")[0] == 0
    world.run("search", "widgets", "--q", "alt", "--year-from", "2010", "--session", "s1")
    [ev] = _events(world.corpus, "search")
    d = ev["data"]
    assert ev["session"] == "s1" and set(d) == {"need", "phrasings", "sources", "filters", "results"}
    assert d["phrasings"] == ["widgets", "alt"] and d["filters"]["year_from"] == 2010
    assert all(set(r) == {"work_id", "lists"} for r in d["results"]) and d["results"]
    world.run("cites", "arxiv:2301.01234", "--direction", "refs")
    [ev] = _events(world.corpus, "expand")
    assert ev["data"]["direction"] == "refs" and ev["data"]["anchor"].startswith("w") and ev["data"]["results"]
    world.run("similar", "arxiv:2301.01234")
    evs = _events(world.corpus, "expand")
    assert len(evs) == 2 and evs[1]["data"]["direction"] == "similar"
    assert len(_events(world.corpus, "search")) == 1


def test_show_fetches_unknown_reference(world):
    assert world.run("sync-local")[0] == 0
    rc, out = world.run("show", "doi:10.1000/gadget")
    assert rc == 0 and out["work"]["ids"]["s2"] == [B] and out["work"]["title"] == "Gadget Theory"
    rc, out = world.run("show", "openalex:W200")
    assert rc == 0 and out["work"]["ids"]["openalex"] == ["W200"] and out["work"]["ids"]["s2"] == [B]
    rc, out = world.run("show", "doi:10.1000/none")
    assert rc == 3 and out["error"]["providers"] == {"s2": "not_found", "openalex": "not_found"}


@pytest.mark.parametrize("match,expect", [(D, "title"), (E, "none")])
def test_sync_local_resolve(world, match, expect):
    world.tr.match = match
    rc, out = world.run("sync-local", "--resolve")
    assert rc == 0
    r = out["resolve"]
    assert r["resolved_by_id"] == 1 and r["sources"] == {"s2": "ok", "openalex": "ok"}
    cat = open_catalog(config.catalog_path(world.corpus))
    try:
        a = cat.get_work(cat.find_ident("arxiv", "2301.01234"))
        ids = cat.idents(a["work_id"])
        assert ids["s2"] == [A] and ids["openalex"] == ["W100"] and "10.1000/widgets" in ids["doi"]
        # the parser's title gives way to the provider's; authors and year come from the provider
        assert a["title"] == "Widgets From arXiv: Published Version"
        assert a["authors"] == ["Ada Lovelace", "Charles Babbage"] and a["year"] == 2023
        n = cat.get_work(cat.find_ident("sha256", SHA_NONE))
        if expect == "title":
            assert (r["resolved_by_title"], r["unresolved"]) == (1, 0)
            assert cat.idents(n["work_id"])["s2"] == [D] and n["authors"] == ["Ada Author"]
            assert n["title"] == "Widgets Without Identifiers"
        else:
            assert (r["resolved_by_title"], r["unresolved"]) == (0, 1) and r["unresolved_works"] == [n["work_id"]]
            assert cat.idents(n["work_id"]) == {"sha256": [SHA_NONE]} and n["authors"] == []
            assert cat.find_ident("s2", E) is None
    finally:
        cat.close()
    n = len(world.tr.calls)
    rc, again = world.run("sync-local", "--resolve")
    assert again["resolve"]["already"] == 1  # the arXiv work has both provider ids: no request for it
    assert all("2301.01234" not in c["path"] and "widgets" not in c["path"] for c in world.tr.calls[n:])


def test_semantic_adds_one_openalex_list(world):
    rc, out = world.run("search", "widgets", "--q", "alt", "--semantic", "--from", "openalex")
    assert rc == 0
    sem = [c for c in world.tr.calls if "search.semantic" in c["params"]]
    assert len(sem) == 1 and sem[0]["params"]["search.semantic"] == "widgets"
    assert world.clock.sleeps.count(1.0) == 1  # the semantic call waits 1 s, the others 0.2 s
    lists = [li for r in out["results"] for li in r["lists"]]
    assert any(li.get("semantic") for li in lists) and out["allowance"]["openalex_used_usd"] == 0.003
