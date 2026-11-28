"""PKG-20261128-187: ``session lookup | newer | fetch`` and the session corpus in ``session search`` on the
hand-built four-paper corpus with a main catalog; fake provider and download transports, an injected
runner (no network, no GPU, no subprocess). The main index files are never written."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout

import pytest

from cards_helpers import PID, build_corpus
from lit_fakes import FakeClock, FakeDownloads, FakeTransport, fake_resolver, pdf_bytes
from test_corpus_sidecorpus import FakeRunner

from paperparse_ext.corpus import session as S
from paperparse_ext.corpus import session_ext as X
from paperparse_ext.corpus.sidecorpus import Side
from paperparse_ext.lit.config import Credentials

A, B, C, D = PID["A"], PID["B"], PID["C"], PID["D"]
NEED = {"need": "widget papers", "criteria": [{"id": "topic", "text": "is about widgets", "must": True},
                                              {"id": "eval", "text": "reports an evaluation"}]}
REL, OUT = {"topic": 2, "eval": 1}, {"topic": 0, "eval": 0}
PDF = pdf_bytes(2, "Widgets")
FAKE_S2, FAKE_OA, FAKE_MAIL = "s2-secret-QQQQ", "oa-secret-RRRR", "who.ever@example.invalid"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    from paperparse_ext.lit.catalog import open_catalog
    from paperparse_ext.lit.resolve import upsert

    c = build_corpus(tmp_path_factory.mktemp("sessext"), citers=("A",))
    cat = open_catalog(c / "catalog.sqlite")
    rows = {"A": ({"arxiv": "2402.00001"}, "Alpha Widgets for Italian", ["Ada Lovelace"], 2024),
            "B": ({"arxiv": "2402.00002", "doi": "10.1000/gadget"}, "Gadget theory", ["Grace Hopper"], 2019),
            "C": ({"arxiv": "2402.00003"}, "Widgets without identifiers", ["Ada Author"], 2022),
            "D": ({"arxiv": "2402.00004"}, "Delta widgets", ["Dee Delta"], 2024)}
    try:
        for n, (ids, title, authors, year) in rows.items():
            w = upsert(cat, {"source": "arxiv", "ids": ids, "title": title, "authors": authors, "year": year},
                       title_match=False).work_id
            cat.add_version(w, kind="local", paper_id=PID[n], fidelity="chandra", pdf_sha256=n.lower() * 64)
    finally:
        cat.close()
    return c


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture()
def fx(corpus, tmp_path, monkeypatch):
    clock = FakeClock()
    tr = FakeTransport(clock)
    dl = FakeDownloads({"https://arxiv.org/pdf/2301.01234": (200, {}, PDF)})
    run = FakeRunner("Widgets From arXiv: Published Version")
    monkeypatch.setenv("PAPERPARSE_SESSION_CORPUS", str(tmp_path / "side"))
    monkeypatch.setenv("PAPERPARSE_LIT_ENV", str(tmp_path / "no-such.env"))
    for k in ("S2_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "OPENALEX_API_KEY", "UNPAYWALL_EMAIL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(X, "TRANSPORT", tr)
    monkeypatch.setattr(X, "DOWNLOAD_TRANSPORT", dl)
    monkeypatch.setattr(X, "RESOLVER", fake_resolver)
    monkeypatch.setattr(X, "CLOCK", clock)
    monkeypatch.setattr(X, "RUNNER", run)
    monkeypatch.setattr(X, "CREDENTIALS", Credentials())
    main = {p: _sha(corpus / p) for p in ("catalog.sqlite", "corpus.sqlite")}
    yield {"corpus": corpus, "tr": tr, "dl": dl, "run": run, "side": tmp_path / "side", "clock": clock,
           "tmp": tmp_path}
    assert {p: _sha(corpus / p) for p in main} == main  # the main index is never written


def _cli(*args, stdin=None):
    from paperparse_ext.corpus import cli

    out, err = io.StringIO(), io.StringIO()
    old = sys.stdin
    if stdin is not None:
        sys.stdin = io.StringIO(stdin)
    try:
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli.main([str(a) for a in args])
    finally:
        sys.stdin = old
    obj = json.loads(out.getvalue())
    assert isinstance(obj, dict)
    return rc, obj, err.getvalue()


def _start(corpus, sid):
    rc, o, _ = _cli("session", "start", "--json", "-", "--session", sid, "--corpus", corpus, stdin=json.dumps(NEED))
    assert rc == 0


def _judge(corpus, sid, grades):
    rc, o, _ = _cli("judge", "--session", sid, "--json", "-", "--corpus", corpus,
                    stdin=json.dumps([{"paper_id": p, "judgments": g} for p, g in grades.items()]))
    assert rc == 0, o
    return o


def _x(o, title_part):
    return next(c["paper_id"] for c in o["candidates"] if title_part.lower() in (c["title"] or "").lower())


def test_lookup_fuses_both_providers_and_resolves_identity(fx):
    corpus = fx["corpus"]
    _start(corpus, "lk")
    rc, o, _ = _cli("session", "search", "widgets", "-k", "1", "--mode", "bm25", "--session", "lk", "--corpus", corpus)
    rc, o, _ = _cli("session", "lookup", "--session", "lk", "--corpus", corpus)  # phrasings of the search round
    assert rc == 0 and o["queries"] == ["widgets"] and o["round"] == 2
    by = {c["paper_id"]: c for c in o["candidates"]}
    x100 = _x(o, "widgets from arxiv")
    assert x100.startswith("x:w") and by[x100]["have"] == "fetchable" and by[x100]["ids"]["arxiv"] == "2301.01234"
    assert sorted(by[x100]["lists"], key=lambda x: x["source"]) == [
        {"source": "openalex", "phrasing": "widgets", "rank": 1}, {"source": "s2", "phrasing": "widgets", "rank": 1}]
    assert by[B]["have"] == "indexed" and by[B]["read"] == {"corpus": str(corpus), "paper_id": B}
    s = S.load(corpus, "lk")
    assert s["candidates"][x100]["sources"] == ["s2", "openalex"]  # one candidate from both providers
    assert s["candidates"][B]["sources"][-2:] == ["s2", "openalex"] and "ext" not in s["candidates"][B]
    assert s["rounds"][-1]["kind"] == "lookup" and s["candidates"][x100]["ext"]["work_id"] == x100[2:]
    assert o["sources"]["s2"]["ran"] and o["sources"]["s2"]["auth"] == "keyless" and o["sources"]["s2"]["status"] == "ok"
    assert o["sources"]["openalex"]["cap_usd"] == 0.1 and o["sources"]["openalex"]["used_usd"] == pytest.approx(0.001)
    assert o["identity"]["indexed"] == 2 and o["identity"]["side_matched"] == 1
    assert o["params"]["phrasings_from"] == "search round 1" and o["params"]["per_source"] == 20
    assert len(by[x100]["abstract"]) <= 600 and "degraded" not in o
    # the main-catalog paper creates no SIDE work: works = W100/aaaa and W300
    cat = Side(corpus).catalog()
    assert cat.conn.execute("SELECT count(*) FROM work").fetchone()[0] == 2
    rc, o2, _ = _cli("session", "lookup", "--session", "lk", "--corpus", corpus)  # nothing new: no round
    assert rc == 0 and o2["round"] is None and o2["pending_rows"] and "no round" in o2["message"]
    assert o2["sources"]["openalex"]["cached"] == 1 and o2["sources"]["openalex"]["requests"] == 0


def test_lookup_rrf_hand_computed_and_judged_never_returned(fx):
    corpus, tr = fx["corpus"], fx["tr"]
    _start(corpus, "rrf")
    tr.oa_search = {"q1": ["W100", "W200", "W300"], "q2": ["W300", "W100"], "q3": ["W300"]}
    rc, o, _ = _cli("session", "lookup", "q1", "--q", "q2", "--q", "q3", "--source", "openalex", "--session", "rrf",
                    "--corpus", corpus)
    assert rc == 0
    x100, x300 = _x(o, "widgets from arxiv"), _x(o, "old widgets")
    want = [(x300, 1 / 63 + 1 / 61 + 1 / 61), (x100, 1 / 61 + 1 / 62), (B, 1 / 62)]
    assert [(c["paper_id"], c["rrf"]) for c in o["candidates"]] == [(p, round(v, 8)) for p, v in want]
    assert o["sources"]["s2"] == {"ran": False, "status": None, "auth": None, "requests": None, "cached": None,
                                  "skipped": None}
    _judge(corpus, "rrf", {x300: OUT})
    tr.oa_search["q4"] = ["W300", "W400"]
    rc, o, _ = _cli("session", "lookup", "q4", "--source", "openalex", "--session", "rrf", "--corpus", corpus)
    assert x300 not in [c["paper_id"] for c in o["candidates"]] and o["round"] == 2


def test_one_source_failing_and_both_failing(fx):
    corpus, tr = fx["corpus"], fx["tr"]
    _start(corpus, "fail")
    tr.fail["api.semanticscholar.org"] = [500] * 5  # keyless S2: 5 tries
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "fail", "--corpus", corpus)
    assert rc == 0 and o["sources"]["s2"]["status"] == "degraded: 500" and o["sources"]["openalex"]["status"] == "ok"
    tr.fail["api.semanticscholar.org"] = [500] * 5
    tr.fail["api.openalex.org"] = [503] * 4  # the /rate-limit sync (one try, ignored), then 3 tries
    rc, o, _ = _cli("session", "lookup", "gadgets", "--fresh", "--session", "fail", "--corpus", corpus)
    assert rc == 5 and o["error"]["code"] == "sources_unavailable"
    assert o["error"]["sources"]["s2"]["ran"] and o["error"]["sources"]["openalex"]["ran"]
    assert len(S.load(corpus, "fail")["rounds"]) == 1


def test_newer_from_relevant_seeds(fx):
    corpus = fx["corpus"]
    _start(corpus, "nw")
    rc, o, _ = _cli("session", "newer", "--session", "nw", "--corpus", corpus)
    assert rc == 0 and o["candidates"] == [] and "relevant" in o["message"] and o["round"] is None
    _cli("session", "search", "widgets", "-k", "4", "--mode", "bm25", "--session", "nw", "--corpus", corpus)
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "nw", "--corpus", corpus)
    x100 = _x(o, "widgets from arxiv")
    s = S.load(corpus, "nw")
    _judge(corpus, "nw", {p: (REL if p in (A, x100) else OUT) for p in s["candidates"]})
    rc, o, _ = _cli("session", "newer", "--session", "nw", "--corpus", corpus)
    assert rc == 0 and set(o["seeds"]) == {A, x100} and o["seeds_without_ids"] == []
    titles = [c["title"] for c in o["candidates"]]
    # two linking seeds first (newest first), then one
    assert titles == ["Citing widgets with context", "Citing widgets in OpenAlex", "Newer widgets in six languages",
                      "Another citing work"]
    first = o["candidates"][0]
    assert first["n_seeds"] == 2 and {x["seed"] for x in first["linked_by"]} == {A, x100}
    assert all(x["direction"] == "cited-by" for x in first["linked_by"])
    assert first["context"]["text"] in ("Alpha widgets [3] showed that Italian widgets are small.",
                                        "As shown by the widget paper, widgets are small.")
    assert o["candidates"][2]["context"] is None
    s = S.load(corpus, "nw")
    assert s["rounds"][-1]["kind"] == "newer" and set(s["newer_tried"]) == {A, x100}
    key = first["paper_id"]
    assert s["candidates"][key]["linked_by"] == first["linked_by"] and s["candidates"][key]["sources"] == ["s2"]
    rc, o2, _ = _cli("session", "newer", "--session", "nw", "--corpus", corpus)  # nothing new: no round
    assert o2["round"] is None and set(S.load(corpus, "nw")["newer_tried"]) == {A, x100}
    st = _cli("session", "status", "--session", "nw", "--corpus", corpus)[1]
    assert st["external"] == {"lookup_rounds": 1, "newer_rounds": 1, "fetched": 0}


def test_fetch_then_session_search_finds_it_in_the_session_corpus(fx):
    corpus, run = fx["corpus"], fx["run"]
    _start(corpus, "ft")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "ft", "--corpus", corpus)
    x100, x300 = _x(o, "widgets from arxiv"), _x(o, "old widgets")
    rc, o, _ = _cli("session", "fetch", x100, B, "--session", "ft", "--corpus", corpus)
    assert rc == 0, o
    r = {x["key"]: x for x in o["results"]}
    assert r[B]["status"] == "indexed" and r[x100]["status"] == "parsed"
    pid = r[x100]["paper_id"]
    assert r[x100]["read"] == {"corpus": str(fx["side"]), "paper_id": pid}
    assert (fx["side"] / "pdfs" / f"{hashlib.sha256(PDF).hexdigest()}.pdf").is_file()
    assert [c[1] for c in run.calls] == ["status", "parse"] and o["chandra"]["was_up"] is True
    assert S.load(corpus, "ft")["fetched"] == [x100]
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "ft", "--corpus", corpus)
    assert o["round"] is None and [c["have"] for c in o["candidates"] if c["paper_id"] == x100] == ["session"]
    rc, o, _ = _cli("session", "search", "PANGOLINWORD", "--mode", "bm25", "--session", "ft", "--corpus", corpus)
    assert rc == 0 and o["session_corpus"] == {"papers": 1, "searched": True}
    assert "session corpus: bm25 only" in o["degraded"]
    hit = next(c for c in o["candidates"] if c["paper_id"] == x100)
    assert hit["record"]["corpus"] == "session" and hit["card"] is None and hit["read"]["paper_id"] == pid
    _judge(corpus, "ft", {x300: OUT})
    rc, o, _ = _cli("session", "fetch", x300, "--session", "ft", "--corpus", corpus)
    assert rc == 0 and o["results"][0] == {"key": x300, "status": "refused", "reason": "judged out"}
    rc, o, _ = _cli("session", "fetch", x100, "--session", "ft", "--corpus", corpus)
    assert o["results"][0]["status"] == "have"
    rc, o, _ = _cli("session", "fetch", "x:w000000000000", "--session", "ft", "--corpus", corpus)
    assert rc == 3 and o["error"]["code"] == "unknown_candidate" and o["error"]["key"] == "x:w000000000000"


def test_fetch_limits(fx):
    corpus = fx["corpus"]
    _start(corpus, "lim")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "lim", "--corpus", corpus)
    keys = [c["paper_id"] for c in o["candidates"]]
    rc, o, _ = _cli("session", "fetch", *keys, keys[0], A, C, "--session", "lim", "--corpus", corpus)
    assert rc == 2 and o["error"]["field"] == "keys"
    x100 = keys[0] if keys[0].startswith("x:") else keys[1]
    items = [{"paper_id": f"x:w{i:012x}", "ext": {"work_id": f"w{i:012x}", "year": None, "ids": {}}}
             for i in range(1, 11)]
    S.add_candidates(corpus, "lim", items, source="s2", queries=["filler"], kind="lookup")
    for it in items:
        S.add_fetched(corpus, "lim", it["paper_id"])
    rc, o, _ = _cli("session", "fetch", x100, "--session", "lim", "--corpus", corpus)
    assert rc == 0 and o["results"][0]["status"] == "refused" and "10" in o["results"][0]["reason"]


def test_fetch_starts_chandra_when_down_and_reports_failure_exit(fx):
    corpus, run = fx["corpus"], fx["run"]
    run.up = False
    _start(corpus, "ch")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "ch", "--corpus", corpus)
    x100 = _x(o, "widgets from arxiv")
    rc, o, _ = _cli("session", "fetch", x100, "--session", "ch", "--corpus", corpus)
    assert rc == 0 and o["chandra"]["started"] is True and "chandra-down.sh" in o["chandra"]["note"]
    assert [c[0].rsplit("/", 1)[1] for c in run.calls] == ["paperparse-chandra", "chandra-up.sh", "paperparse-chandra"]
    s = S.load(corpus, "ch")
    x300 = next(k for k, c in s["candidates"].items() if (c.get("title") or "") == "Old widgets")
    fx["dl"].routes["https://example.org/old.pdf"] = (200, {}, b"<html>not a pdf</html>")
    rc, o, _ = _cli("session", "fetch", x300, "--no-parse", "--session", "ch", "--corpus", corpus)
    assert rc == 0 and o["results"][0]["status"] == "no_open_pdf"
    assert o["results"][0]["tried"] == [{"url_host": "example.org", "reason": "not_pdf"}]
    assert o["results"][0]["landing"] == "https://doi.org/10.1000/old"


def test_credentials_never_leak_and_email_only_to_unpaywall(fx, monkeypatch):
    corpus, tr = fx["corpus"], fx["tr"]
    monkeypatch.setattr(X, "CREDENTIALS", Credentials({"S2_API_KEY": FAKE_S2, "OPENALEX_API_KEY": FAKE_OA,
                                                       "UNPAYWALL_EMAIL": FAKE_MAIL}))
    _start(corpus, "cr")
    tr.fail["api.semanticscholar.org"] = [429]
    rc, o, err = _cli("session", "lookup", "widgets", "--session", "cr", "--corpus", corpus)
    assert rc == 0 and o["sources"]["s2"]["auth"] == "key" and o["sources"]["openalex"]["cap_usd"] == 1.0
    assert all(c["headers"].get("x-api-key") == FAKE_S2 for c in tr.calls if c["host"] == "api.semanticscholar.org")
    assert any(c["path"] == "/rate-limit" for c in tr.calls)
    x300 = _x(o, "old widgets")
    assert next(c for c in o["candidates"] if c["paper_id"] == x300)["have"] == "fetchable"
    fx["dl"].routes["https://example.org/old.pdf"] = (404, {}, b"")
    fx["dl"].routes["https://repo.example.org/old.pdf"] = (404, {}, b"")
    fx["dl"].routes["https://mirror.example.net/old-copy.pdf"] = OSError(f"reset {FAKE_MAIL}")
    rc, o2, err2 = _cli("session", "fetch", x300, "--session", "cr", "--corpus", corpus)
    assert o2["results"][0]["status"] == "no_open_pdf" and len(o2["results"][0]["tried"]) == 3
    for c in tr.calls:
        blob = json.dumps(c)
        assert (FAKE_MAIL in blob) == (c["host"] == "api.unpaywall.org")
        assert FAKE_S2 not in blob or c["host"] == "api.semanticscholar.org"
        assert FAKE_OA not in blob or c["host"] == "api.openalex.org"
    assert all(FAKE_MAIL not in json.dumps(c) for c in fx["dl"].calls)
    side = fx["side"]
    blobs = [json.dumps(o), err, json.dumps(o2), err2, (side / "provider-state.json").read_text(),
             (side / "fetch.jsonl").read_text(),
             json.dumps([dict(r) for r in Side(corpus).catalog().conn.execute("SELECT * FROM provider_cache")])]
    for secret in (FAKE_S2, FAKE_OA, FAKE_MAIL):
        assert not any(secret in b for b in blobs), secret


def test_no_main_catalog_is_degraded_with_x_keys_only(fx, tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    _start(bare, "nc")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "nc", "--corpus", bare)
    assert rc == 0 and o["degraded"] == ["no local catalog: indexed check skipped"]
    assert o["candidates"] and all(c["paper_id"].startswith("x:") for c in o["candidates"])
    assert o["params"]["main_catalog"] is False and o["identity"]["indexed"] == 0


def test_search_and_expand_never_pass_x_keys(fx, monkeypatch):
    from paperparse_ext.corpus import session_cli as SCLI

    corpus = fx["corpus"]
    _start(corpus, "nox")
    _cli("session", "search", "widgets", "-k", "2", "--mode", "bm25", "--session", "nox", "--corpus", corpus)
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "nox", "--corpus", corpus)
    s = S.load(corpus, "nox")
    _judge(corpus, "nox", {p: REL for p in s["candidates"]})
    argvs = []
    real = SCLI._backend

    def spy(argv, corpus_, remote):
        argvs.append(list(argv))
        return real(argv, corpus_, remote)

    monkeypatch.setattr(SCLI, "_backend", spy)
    _cli("session", "search", "widgets", "--mode", "bm25", "--session", "nox", "--corpus", corpus)
    _cli("session", "expand", "--session", "nox", "--corpus", corpus)
    main_calls = [a for a in argvs if a[0] in ("search", "graph") and "--group" not in a]
    assert {a[0] for a in main_calls} == {"search", "graph"}
    assert not any(w.startswith("x:") for a in main_calls for w in a)
    assert any(w.startswith(PID["A"][:4]) or w in PID.values() for a in main_calls for w in a)


def test_bad_inputs(fx):
    corpus = fx["corpus"]
    _start(corpus, "bad")
    rc, o, _ = _cli("session", "lookup", "--session", "bad", "--corpus", corpus)
    assert rc == 2 and o["error"]["field"] == "query"
    for args, field in ((("-k", "0"), "k"), (("-k", "101"), "k"), (("--year-from", "2025", "--year-to", "2020"),
                                                                      "year_to")):
        rc, o, _ = _cli("session", "lookup", "x", *args, "--session", "bad", "--corpus", corpus)
        assert rc == 2 and o["error"]["field"] == field
    rc, o, _ = _cli("session", "newer", "--per-seed", "101", "--session", "bad", "--corpus", corpus)
    assert rc == 2 and o["error"]["field"] == "per_seed"
    rc, o, _ = _cli("session", "lookup", "x", "--source", "google", "--session", "bad", "--corpus", corpus)
    assert rc == 2 and o["error"]["code"] == "usage"
    rc, o, _ = _cli("session", "lookup", "x", "--session", "nope", "--corpus", corpus)
    assert rc == 3


# --- review fixes ---------------------------------------------------------------------------------

def _s2_calls(tr):
    return [c for c in tr.calls if c["host"] == "api.semanticscholar.org"]


def test_repeated_429_skips_s2_for_the_command_and_cools_down_across_commands(fx):
    corpus, tr, clock = fx["corpus"], fx["tr"], fx["clock"]
    _start(corpus, "h429")
    tr.fail["api.semanticscholar.org"] = [429] * 100
    rc, o, _ = _cli("session", "lookup", "q1", "--q", "q2", "--q", "q3", "--q", "q4", "--session", "h429",
                    "--corpus", corpus)
    s2 = o["sources"]["s2"]
    assert rc == 0 and len(_s2_calls(tr)) == 5 and s2["requests"] == 5 and s2["skipped"] == 3
    assert s2["status"] == "degraded: 429" and o["sources"]["openalex"]["status"] == "ok"
    assert any(d.startswith("s2 skipped for the rest of this command") for d in o["degraded"])
    rc, o, _ = _cli("session", "lookup", "q5", "--q", "q6", "--session", "h429", "--corpus", corpus)
    assert len(_s2_calls(tr)) == 5  # the next command sends nothing to S2 within the cooldown
    assert o["sources"]["s2"]["status"].startswith("waiting_until: ") and o["sources"]["s2"]["skipped"] == 1
    clock.advance(121)
    tr.fail["api.semanticscholar.org"] = []
    rc, o, _ = _cli("session", "lookup", "q7", "--session", "h429", "--corpus", corpus)
    assert o["sources"]["s2"]["status"] == "ok"


def test_partial_source_status_has_one_prefix(fx):
    import lit_fakes

    corpus, tr = fx["corpus"], fx["tr"]
    _start(corpus, "part")
    ok_body = json.dumps({"total": 1, "data": [lit_fakes.S2P["papers"]["a" * 40]]}).encode()
    tr.fail["api.semanticscholar.org"] = [(200, {}, ok_body)] + [500] * 5
    rc, o, _ = _cli("session", "lookup", "q1", "--q", "q2", "--source", "s2", "--session", "part", "--corpus", corpus)
    assert rc == 0 and o["sources"]["s2"]["status"] == "degraded: 500"


def test_newer_seed_missing_from_this_session_corpus(fx, monkeypatch, tmp_path):
    corpus = fx["corpus"]
    _start(corpus, "ms")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "ms", "--corpus", corpus)
    x100 = _x(o, "widgets from arxiv")
    _judge(corpus, "ms", {x100: REL})
    monkeypatch.setenv("PAPERPARSE_SESSION_CORPUS", str(tmp_path / "other-side"))
    rc, o, _ = _cli("session", "newer", "--session", "ms", "--corpus", corpus)
    assert rc == 0 and o["seeds_without_ids"] == [x100] and o["candidates"] == []
    rc, o, _ = _cli("session", "fetch", x100, "--session", "ms", "--corpus", corpus)
    assert rc == 1 and o["results"][0]["error_code"] == "unknown_work"


def test_bad_oa_url_is_not_fetchable():
    from types import SimpleNamespace

    env = SimpleNamespace(creds=Credentials())
    assert X._fetchable(env, {}, [{"url": "http://example.org:abc/x.pdf"}]) is False
    assert X._fetchable(env, {}, [{"url": "https://zlibrary.to/x.pdf"}, {"url": "not a url"}]) is False
    assert X._fetchable(env, {}, [{"url": "https://repo.example.org/x.pdf"}]) is True


def test_no_parse_counts_toward_the_limit_and_a_crash_keeps_the_slot(fx, monkeypatch):
    corpus = fx["corpus"]
    _start(corpus, "np")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "np", "--corpus", corpus)
    x100, x300 = _x(o, "widgets from arxiv"), _x(o, "old widgets")
    rc, o, _ = _cli("session", "fetch", x100, "--no-parse", "--session", "np", "--corpus", corpus)
    assert o["results"][0]["status"] == "downloaded" and S.load(corpus, "np")["fetched"] == [x100]
    fx["dl"].routes["https://example.org/old.pdf"] = (404, {}, b"")
    rc, o, _ = _cli("session", "fetch", x300, "--session", "np", "--corpus", corpus)
    assert o["results"][0]["status"] == "no_open_pdf" and S.load(corpus, "np")["fetched"] == [x100]  # released
    items = [{"paper_id": f"x:w{i:012x}", "ext": {"work_id": f"w{i:012x}", "year": None, "ids": {}}}
             for i in range(1, 10)]
    S.add_candidates(corpus, "np", items, source="s2", queries=["filler"], kind="lookup")
    for it in items:
        S.add_fetched(corpus, "np", it["paper_id"])
    rc, o, _ = _cli("session", "fetch", x300, "--no-parse", "--session", "np", "--corpus", corpus)
    assert o["results"][0]["status"] == "refused"  # 10 counted, --no-parse included
    rc, o, _ = _cli("session", "fetch", x100, "--session", "np", "--corpus", corpus)  # already counted: may parse
    assert o["results"][0]["status"] == "parsed" and len(S.load(corpus, "np")["fetched"]) == 10

    def crash(*a, **k):
        raise KeyboardInterrupt

    _start(corpus, "np2")
    _cli("session", "lookup", "widgets", "--session", "np2", "--corpus", corpus)
    monkeypatch.setattr(X, "fetch_work", crash)
    with pytest.raises(KeyboardInterrupt):
        _cli("session", "fetch", x300, "--session", "np2", "--corpus", corpus)
    assert S.load(corpus, "np2")["fetched"] == [x300]  # counted before the work started


def test_fetch_slot_released_after_an_interrupt_when_no_pdf_is_held(fx, monkeypatch):
    from paperparse_ext.corpus import sidecorpus as SC

    corpus = fx["corpus"]
    _start(corpus, "slot")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "slot", "--corpus", corpus)
    x300 = _x(o, "old widgets")
    real = X.fetch_work

    def crash(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(X, "fetch_work", crash)
    with pytest.raises(KeyboardInterrupt):
        _cli("session", "fetch", x300, "--session", "slot", "--corpus", corpus)
    assert S.load(corpus, "slot")["fetched"] == [x300]  # kept by the crash
    monkeypatch.setattr(X, "fetch_work", real)
    fx["dl"].routes["https://example.org/old.pdf"] = (404, {}, b"")
    rc, o, _ = _cli("session", "fetch", x300, "--session", "slot", "--corpus", corpus)
    assert o["results"][0]["status"] == "no_open_pdf"
    assert S.load(corpus, "slot")["fetched"] == []  # the re-run released it: nothing is held


def test_fetch_slot_kept_after_a_parse_failure_with_a_held_pdf(fx):
    corpus, run = fx["corpus"], fx["run"]
    _start(corpus, "slot2")
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", "slot2", "--corpus", corpus)
    x100 = _x(o, "widgets from arxiv")
    run.fail = 1
    rc, o, _ = _cli("session", "fetch", x100, "--session", "slot2", "--corpus", corpus)
    assert rc == 1 and o["results"][0]["error_code"] == "parse_failed"
    assert S.load(corpus, "slot2")["fetched"] == [x100]  # the PDF is held: the slot stays
    rc, o, _ = _cli("session", "fetch", x100, "--session", "slot2", "--corpus", corpus)
    assert o["results"][0]["status"] == "parsed" and S.load(corpus, "slot2")["fetched"] == [x100]


# --- PKG-20261128-190: batching, provider year filter, S2 403, OpenAlex budget echo -----------------

def _newer_setup(corpus, sid):
    _start(corpus, sid)
    _cli("session", "search", "widgets", "-k", "4", "--mode", "bm25", "--session", sid, "--corpus", corpus)
    rc, o, _ = _cli("session", "lookup", "widgets", "--session", sid, "--corpus", corpus)
    x100 = _x(o, "widgets from arxiv")
    s = S.load(corpus, sid)
    _judge(corpus, sid, {p: (REL if p in (A, x100) else OUT) for p in s["candidates"]})
    return x100


def test_newer_batches_s2_ids_and_openalex_cites(fx):
    corpus, tr = fx["corpus"], fx["tr"]
    x100 = _newer_setup(corpus, "nb")
    tr.calls.clear()
    rc, o, _ = _cli("session", "newer", "--year-from", "2018", "--session", "nb", "--corpus", corpus)
    assert rc == 0 and set(o["seeds"]) == {A, x100}
    s2 = [c for c in tr.calls if c["host"] == "api.semanticscholar.org"]
    assert [c["method"] for c in s2] == ["POST", "GET", "GET"]
    assert sorted(s2[0]["body"]["ids"]) == sorted(["ARXIV:2402.00001", "a" * 40])  # both seeds in one batch
    assert sorted(c["path"] for c in s2[1:]) == sorted([f"/graph/v1/paper/{'a' * 40}/citations",
                                                        f"/graph/v1/paper/{'f' * 40}/citations"])
    assert all(c["params"]["publicationDateOrYear"] == "2018:" for c in s2[1:])
    oa = [c for c in tr.calls if c["host"] == "api.openalex.org"]
    cites = [c for c in oa if c["params"].get("filter", "").startswith("cites:")]
    assert len(cites) == 1 and set(cites[0]["params"]["filter"].split(",")[0][6:].split("|")) == {"W100", "W700"}
    assert "referenced_works" in cites[0]["params"]["select"]
    assert [c["path"] for c in oa if c["path"].startswith("/works/")] == ["/works/doi:10.48550/arxiv.2402.00001"]
    assert o["params"]["s2_year_filter"] == {"publicationDateOrYear": "2018:", "local_check": True}
    titles = [c["title"] for c in o["candidates"]]
    assert titles == ["Citing widgets with context", "Citing widgets in OpenAlex", "Newer widgets in six languages",
                      "Another citing work"]
    assert o["sources"]["openalex"]["allowance_from"] == "estimate" and "degraded" not in o


def test_newer_s2_unknown_seed_gets_no_citations_call(fx, monkeypatch):
    import lit_fakes

    corpus, tr = fx["corpus"], fx["tr"]
    x100 = _newer_setup(corpus, "nu")
    monkeypatch.delitem(lit_fakes.S2P["papers"], "f" * 40)  # S2 does not know seed A
    tr.calls.clear()
    rc, o, _ = _cli("session", "newer", "--source", "s2", "--session", "nu", "--corpus", corpus)
    assert rc == 0 and o["params"]["s2_year_filter"] is None
    paths = [c["path"] for c in tr.calls]
    assert paths == ["/graph/v1/paper/batch", f"/graph/v1/paper/{'a' * 40}/citations"]
    assert o["sources"]["s2"]["status"] == "ok" and o["sources"]["openalex"]["ran"] is False


def test_newer_openalex_truncation_note_without_key(fx, monkeypatch):
    from paperparse_ext.lit import sources as SRC

    corpus = fx["corpus"]
    _newer_setup(corpus, "nt")
    monkeypatch.setattr(SRC, "OA_PER_PAGE", 2)
    rc, o, _ = _cli("session", "newer", "--per-seed", "2", "--source", "openalex", "--session", "nt",
                    "--corpus", corpus)
    assert rc == 0 and any(d.startswith("openalex: 2 of 3 citing works read (no OPENALEX_API_KEY")
                           for d in o["degraded"])


def test_newer_s2_key_refused_403_is_a_degraded_note(fx, monkeypatch):
    corpus, tr = fx["corpus"], fx["tr"]
    monkeypatch.setattr(X, "CREDENTIALS", Credentials({"S2_API_KEY": FAKE_S2}))
    _newer_setup(corpus, "n403")
    tr.calls.clear()
    tr.fail["api.semanticscholar.org"] = [403]
    rc, o, err = _cli("session", "newer", "--source", "s2", "--session", "n403", "--corpus", corpus)
    s2 = [c for c in tr.calls if c["host"] == "api.semanticscholar.org"]
    assert rc == 0 and o["sources"]["s2"]["auth"] == "keyless_after_403" and o["sources"]["s2"]["status"] == "ok"
    assert s2[0]["headers"].get("x-api-key") == FAKE_S2 and all("x-api-key" not in c["headers"] for c in s2[1:])
    assert any("403" in d and "without the key" in d for d in o["degraded"])
    assert FAKE_S2 not in json.dumps(o) + err


def test_lookup_echoes_the_server_budget(fx):
    corpus, tr = fx["corpus"], fx["tr"]
    _start(corpus, "bud")
    tr.oa_headers = {"X-RateLimit-Limit": "10000", "X-RateLimit-Remaining": "7500", "X-RateLimit-Reset": "40000"}
    rc, o, _ = _cli("session", "lookup", "widgets", "--source", "openalex", "--session", "bud", "--corpus", corpus)
    st = o["sources"]["openalex"]
    assert rc == 0 and st["allowance_from"] == "server" and st["cap_usd"] == 0.1 and st["used_usd"] == 0.025
    assert [c["path"] for c in tr.calls] == ["/rate-limit", "/works"] and st["requests"] == 2
    tr.oa_headers["X-RateLimit-Remaining"] = "1900"
    tr.calls.clear()
    rc, o, _ = _cli("session", "lookup", "gadgets", "--source", "openalex", "--session", "bud", "--corpus", corpus)
    assert rc == 5 and o["error"]["sources"]["openalex"]["status"] == "allowance_exhausted"
    assert [c["path"] for c in tr.calls] == ["/rate-limit"]  # the sync saw 19 %: the search was not sent
