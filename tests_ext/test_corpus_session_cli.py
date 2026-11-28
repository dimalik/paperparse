"""PKG-20261127-183: ``paperparse-corpus session …`` / ``judge`` on the hand-built four-paper corpus
(cards, rich records, citation contexts) plus a catalog with citation edges; the remote path through a
stub wrapper; the skill reference names only commands that exist. No network, no model call."""

from __future__ import annotations

import io
import json
import os
import re
import stat
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from cards_helpers import PID, build_corpus

from paperparse_ext.corpus import session as S
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import rrf, search

A, B, C, D = PID["A"], PID["B"], PID["C"], PID["D"]
ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "skills" / "papers-corpus" / "references" / "find-papers.md"
NEED = {"need": "error correction of widgets, Italian evaluation",
        "criteria": [{"id": "topic", "text": "is about widget error correction", "must": True},
                     {"id": "eval", "text": "reports an evaluation"}]}
REL = {"topic": 2, "eval": 1}
OUT = {"topic": 0, "eval": 0}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    from paperparse_ext.lit.catalog import open_catalog
    from paperparse_ext.lit.resolve import upsert

    c = build_corpus(tmp_path_factory.mktemp("session"), citers=("A", "B", "D"))
    cat = open_catalog(c / "catalog.sqlite")
    wid = {}
    try:
        for i, n in enumerate(["A", "B", "C", "D", "X1", "X2", "X3"]):
            wid[n] = upsert(cat, {"source": "arxiv", "ids": {"arxiv": f"2402.{i + 1:05d}"}, "title": f"Work {n}",
                                  "year": 2024}).work_id
        for n in "ABCD":
            cat.add_version(wid[n], kind="local", paper_id=PID[n], fidelity="chandra", pdf_sha256=n.lower() * 64)
        edges = [("A", "B"), ("A", "C"), ("B", "C"), ("D", "C"), ("A", "X1"), ("X2", "A"), ("X3", "D")]
        cat.add_edges({"src_work": wid[s], "dst_work": wid[d], "source": "parsed", "meta": {"n_mentions": 1}}
                      for s, d in edges)
    finally:
        cat.close()
    return c


def _cli(*args, stdin: str | None = None):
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
    text = out.getvalue()
    obj = json.loads(text)  # exactly one JSON object
    assert isinstance(obj, dict)
    return rc, obj


def _start(corpus, sid):
    rc, o = _cli("session", "start", "--json", "-", "--session", sid, "--corpus", corpus, stdin=json.dumps(NEED))
    assert rc == 0 and o["session"] == sid, o
    return o


def _judge(corpus, sid, grades: dict):
    rows = [{"paper_id": p, "judgments": g} for p, g in grades.items()]
    return _cli("judge", "--session", sid, "--json", "-", "--corpus", corpus, stdin=json.dumps(rows))


def test_search_fuses_phrasings_by_rrf_and_never_returns_a_judged_paper(corpus):
    _start(corpus, "t-search")
    rc, o = _cli("session", "search", "error correction", "--q", "Italian", "-k", "1", "--mode", "bm25",
                 "--session", "t-search", "--corpus", corpus)
    assert rc == 0 and o["round"] == 1 and o["queries"] == ["error correction", "Italian"]
    st = open_db(corpus / "corpus.sqlite")
    try:  # the independent fusion: search() per phrasing, then rrf over the paper lists
        lists = [[h["paper_id"] for h in search(st, q, target="paper", k=25, mode="bm25")["hits"]]
                 for q in ("error correction", "Italian")]
    finally:
        st.close()
    want = rrf(lists)
    assert [c["paper_id"] for c in o["candidates"]] == [want[0][0]] == [A]
    cand = o["candidates"][0]
    assert cand["rrf"] == round(want[0][1], 8) and cand["new"] is True
    assert cand["query_ranks"] == [lists[0].index(A) + 1, lists[1].index(A) + 1]
    assert len(cand["card"]["text"]) <= 600 and cand["card"]["fidelity"]
    assert cand["record"]["chunk_id"] and len(cand["record"]["text"]) <= 600
    rc, o2 = _cli("session", "search", "error correction", "--q", "Italian", "-k", "1", "--mode", "bm25",
                  "--session", "t-search", "--corpus", corpus)
    assert o2["round"] == 2 and [c["paper_id"] for c in o2["candidates"]] == [A] and o2["candidates"][0]["new"] is False
    rc, j = _judge(corpus, "t-search", {A: REL})
    assert rc == 0 and j["judged"] == [{"paper_id": A, "verdict": "relevant", "mean": 1.5}] and j["relevant"] == 1
    seen = {A}
    for n in range(3, 6):
        rc, o = _cli("session", "search", "error correction", "--q", "Italian", "--q", "widgets", "-k", "2",
                     "--mode", "bm25", "--session", "t-search", "--corpus", corpus)
        got = [c["paper_id"] for c in o["candidates"]]
        assert rc == 0 and o["round"] == n and not (set(got) & seen), (got, seen)
        assert o["seen"] == len(seen)
        _judge(corpus, "t-search", {p: OUT for p in got})
        seen |= set(got)
    s = S.load(corpus, "t-search")
    assert len(s["rounds"]) == 5 and set(s["candidates"]) == {A, B, C, D}
    rc, st = _cli("session", "status", "--session", "t-search", "--corpus", corpus)
    assert st["suggest_stop"] is True and "max_rounds" in st["stop_reasons"]


def test_expand_uses_relevant_seeds_skips_known_and_links(corpus):
    _start(corpus, "t-expand")
    rc, o = _cli("session", "expand", "--session", "t-expand", "--corpus", corpus)
    assert rc == 0 and o["candidates"] == [] and o["round"] is None and "relevant" in o["message"]
    assert S.load(corpus, "t-expand")["rounds"] == []  # no round without a seed
    _cli("session", "search", "error correction", "--q", "Italian", "-k", "2", "--mode", "bm25",
         "--session", "t-expand", "--corpus", corpus)
    s = S.load(corpus, "t-expand")
    assert set(s["candidates"]) == {A, B}
    _judge(corpus, "t-expand", {A: OUT, B: REL})
    rc, o = _cli("session", "expand", "--session", "t-expand", "--corpus", corpus)
    assert rc == 0 and o["seeds"] == [B] and o["round"] == 2
    got = {c["paper_id"]: c for c in o["candidates"]}
    # B's neighbours: A (cites B; known: skipped), C (B cites C). Out-of-corpus works never come back.
    assert set(got) == {C}
    assert got[C]["linked_by"] == [{"seed": B, "direction": "cites"}]
    assert got[C]["context"]["citing_paper_id"] == B and got[C]["context"]["cited_paper_id"] == C
    assert "QUOKKAWORD" in got[C]["context"]["text"]
    assert o["dropped_before_cut"] == {"not_in_corpus": 0, "excluded": 1}
    s = S.load(corpus, "t-expand")
    assert s["candidates"][C]["sources"] == ["expand"] and s["candidates"][C]["linked_by"] == got[C]["linked_by"]
    assert s["rounds"][-1] == {"n": 2, "queries": [], "new_candidates": [C]}
    _judge(corpus, "t-expand", {C: REL})
    rc, o = _cli("session", "expand", "--session", "t-expand", "--corpus", corpus)
    got = {c["paper_id"]: c for c in o["candidates"]}
    assert o["seeds"] == [B, C] or o["seeds"] == [C, B]
    assert set(got) == {D}  # D cites C; A, B, C known
    assert got[D]["linked_by"] == [{"seed": C, "direction": "cited-by"}]
    assert got[D]["context"]["citing_paper_id"] == D
    _judge(corpus, "t-expand", {D: OUT})
    rc, st = _cli("session", "status", "--session", "t-expand", "--corpus", corpus)
    assert st["suggest_stop"] is True and st["stop_reasons"] == ["last_round_no_relevant"]
    rc, rep = _cli("session", "report", "--session", "t-expand", "--corpus", corpus)
    assert rc == 0 and [r["paper_id"] for r in rep["relevant"]] == [B, C]
    assert rep["relevant"][1]["found_by"]["linked_by"] == [{"seed": B, "direction": "cites"}]
    assert rep["stopped"]["reasons"] == ["last_round_no_relevant"]
    assert [r["kind"] for r in rep["rounds"]] == ["search", "expand", "expand"]


def test_errors_exit_codes_and_one_json_object(corpus):
    rc, o = _cli("session", "status", "--session", "nope", "--corpus", corpus)
    assert rc == 3 and o["error"]["code"] == "not_found"
    for args in (("session", "search", "x"), ("session", "expand"), ("session", "report")):
        rc, o = _cli(*args, "--session", "nope", "--corpus", corpus)
        assert rc == 3, args
    rc, o = _cli("judge", "--session", "nope", "--json", "-", "--corpus", corpus, stdin="[]")
    assert rc == 3
    rc, o = _cli("session", "status", "--corpus", corpus)
    assert rc == 2 and o["error"]["field"] == "session"
    _start(corpus, "t-err")
    rc, o = _cli("session", "start", "--json", "-", "--session", "t-err", "--corpus", corpus, stdin=json.dumps(NEED))
    assert rc == 2  # exists
    rc, o = _cli("session", "start", "--json", "-", "--session", "t-err2", "--corpus", corpus,
                 stdin=json.dumps({"need": "x", "criteria": [{"text": "a"}]}))
    assert rc == 2 and o["error"]["field"] == "criteria"
    _cli("session", "search", "widgets", "-k", "1", "--mode", "bm25", "--session", "t-err", "--corpus", corpus)
    pid = next(iter(S.load(corpus, "t-err")["candidates"]))
    rc, o = _cli("judge", "--session", "t-err", "--json", "-", "--corpus", corpus, stdin="{not json")
    assert rc == 2 and o["error"]["field"] == "input"
    rc, o = _cli("judge", "--session", "t-err", "--json", "-", "--corpus", corpus,
                 stdin=json.dumps([{"paper_id": pid, "judgments": {"topic": 5, "eval": 0}}]))
    assert rc == 2 and o["error"]["field"] == "[0].judgments.topic" and "[0].judgments.topic" in o["error"]["message"]
    rc, o = _cli("judge", "--session", "t-err", "--json", "-", "--corpus", corpus,
                 stdin=json.dumps([{"paper_id": pid, "judgments": {"topic": 1}}]))
    assert rc == 2 and o["error"]["field"] == "[0].judgments.eval"
    rc, o = _cli("session", "search", "widgets", "-k", "101", "--session", "t-err", "--corpus", corpus)
    assert rc == 2 and o["error"]["field"] == "k"
    rc, o = _cli("session", "search", "widgets", "--mode", "nope", "--session", "t-err", "--corpus", corpus)
    assert rc == 2 and o["error"]["code"] == "usage"


def test_graph_expand_filters_apply_before_the_cut(corpus):
    rc, o = _cli("graph", "expand", A, "--corpus", corpus)
    assert rc == 0 and {r["paper_id"] for r in o["results"]} == {B, C, None}  # X1, X2 out of corpus
    rc, o = _cli("graph", "expand", A, "--in-corpus", "--exclude-paper", B, "-k", "1", "--corpus", corpus)
    assert rc == 0 and [r["paper_id"] for r in o["results"]] == [C]
    assert o["dropped_before_cut"] == {"not_in_corpus": 2, "excluded": 1}
    rc, o = _cli("graph", "expand", "aaaaaaaaaaaaaaaa", A, "--skip-unknown", "--corpus", corpus)
    assert rc == 0 and o["unknown_seeds"] == ["aaaaaaaaaaaaaaaa"]
    rc, o = _cli("graph", "expand", "aaaaaaaaaaaaaaaa", "--skip-unknown", "--corpus", corpus)
    assert rc == 3


def _stub_wrapper(tmp_path: Path, corpus: Path) -> Path:
    """Stands in for scripts/paperparse-corpus-remote: logs its argv, runs paperparse-corpus on ``corpus``."""
    log = tmp_path / "argv.jsonl"
    w = tmp_path / "paperparse-corpus-remote"
    w.write_text(f"""#!{sys.executable}
import json, sys
sys.path.insert(0, {str(ROOT / 'src')!r})
with open({str(log)!r}, "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
import paperparse_ext.corpus.embed as em
from pathlib import Path
em.KEY_FILE = Path({str(tmp_path / 'no-key.env')!r})
from paperparse_ext.corpus.cli import main
sys.exit(main(["--corpus", {str(corpus)!r}, *sys.argv[1:]]))
""")
    w.chmod(w.stat().st_mode | stat.S_IXUSR)
    return w


def test_remote_records_exactly_as_local(corpus, tmp_path, monkeypatch):
    w = _stub_wrapper(tmp_path, corpus)
    monkeypatch.setenv("PAPERPARSE_REMOTE_WRAPPER", str(w))
    for sid in ("t-local", "t-remote"):
        _start(corpus, sid)
        extra = ["--remote"] if sid == "t-remote" else []
        rc, o = _cli("session", "search", "error correction", "--q", "Italian widgets", "-k", "2", "--mode", "bm25",
                     *extra, "--session", sid, "--corpus", corpus)
        assert rc == 0 and o["backend"] == ("remote" if extra else "local")
        _judge(corpus, sid, {p: (REL if p == B else OUT) for p in S.load(corpus, sid)["candidates"]})
        rc, o = _cli("session", "expand", *extra, "--session", sid, "--corpus", corpus)
        assert rc == 0
    loc, rem = S.load(corpus, "t-local"), S.load(corpus, "t-remote")
    assert rem["candidates"] == loc["candidates"] and rem["rounds"] == loc["rounds"] and len(loc["rounds"]) == 2
    calls = [json.loads(x) for x in (tmp_path / "argv.jsonl").read_text().splitlines()]
    assert [c[:2] for c in calls] == [["search", "error correction"], ["search", "Italian widgets"],
                                      ["graph", "expand"]]  # argv as a list: the phrase stays one argument
    assert "--corpus" not in calls[0]  # the server side knows its corpus
    monkeypatch.setenv("PAPERPARSE_REMOTE_WRAPPER", str(tmp_path / "missing"))
    rc, o = _cli("session", "search", "x", "--remote", "--session", "t-remote", "--corpus", corpus)
    assert rc == 4 and o["error"]["code"] == "remote_unavailable"


# --- the skill reference --------------------------------------------------------------------------

def _fenced_commands(text: str) -> list[list[str]]:
    blocks = re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S)
    out = []
    for b in blocks:
        for line in b.splitlines():
            line = line.strip()
            m = re.search(r"\$(C|F)\s+(.*)$", line)
            if not m:
                continue
            words = []
            for w in m.group(2).split():
                if w.startswith(("-", "\"", "'", "<", "[", "|", "{")):
                    break
                words.append(w)
            out.append([m.group(1), *words])
    return out


def test_reference_names_only_existing_commands():
    from paperparse_ext.corpus import cli
    from paperparse_ext.findbench import sets_cli

    text = REF.read_text(encoding="utf-8")
    assert not text.startswith("---")  # no frontmatter
    assert len(text.splitlines()) <= 80
    assert ".config" not in text and ".env" not in text and "openrouter" not in text.lower()
    cmds = _fenced_commands(text)
    assert {tuple(c[:3]) for c in cmds} >= {("C", "session", "start"), ("C", "session", "search"),
                                            ("C", "judge"), ("C", "session", "expand"), ("C", "session", "status"),
                                            ("C", "session", "report"), ("F", "agent-score")}
    for c in cmds:
        main = cli.main if c[0] == "C" else sets_cli.main
        words = [w for w in c[1:] if re.fullmatch(r"[a-z][a-z-]*", w)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with pytest.raises(SystemExit) as e:
                main([*words, "--help"])
        assert e.value.code == 0, c
    skill = (ROOT / "skills" / "papers-corpus" / "SKILL.md").read_text(encoding="utf-8")
    assert "references/find-papers.md" in skill


# --- PKG-183 rulings: k cap of target=paper; no paid query embedding by default ----------------------

@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """60 papers sharing the word widget (record units only; no cards, no vectors)."""
    from enrich_helpers import make_enrich_doc

    from paperparse_ext.corpus.chunker import chunk_paper
    from paperparse_ext.corpus.db import index_paper

    d = tmp_path_factory.mktemp("big") / "corpus"
    d.mkdir()
    st = open_db(d / "corpus.sqlite")
    try:
        for i in range(60):
            doc = make_enrich_doc(f"{i:02x}" * 32)
            for b in doc["blocks"]:
                if b["role"] == "title":
                    b["text"] = b["md"] = f"Widget study {i}"
            index_paper(st, chunk_paper(doc))
    finally:
        st.close()
    return d


def test_paper_target_k_up_to_100_echoed_and_defaults_unchanged(big):
    st = open_db(big / "corpus.sqlite")
    try:
        r50 = search(st, "widget", target="paper", k=50, mode="bm25")
        assert len(r50["hits"]) == 50 and r50["params"]["k"] == 50 and r50["params"]["pool"] == 50
        r55 = search(st, "widget", target="paper", k=55, mode="bm25")
        assert len(r55["hits"]) == 55 and r55["params"]["pool"] == 55  # the fused pool holds k units
        r200 = search(st, "widget", target="paper", k=200, mode="bm25")
        assert len(r200["hits"]) == 60 and r200["params"]["k"] == 100
        r25 = search(st, "widget", target="paper", k=25, mode="bm25")
        assert len(r25["hits"]) == 25 and "k" not in r25["params"]  # today's sizes: output unchanged
        assert [h["paper_id"] for h in r50["hits"][:25]] == [h["paper_id"] for h in r25["hits"]]
        assert "k" not in search(st, "widget", target="paper", mode="bm25")["params"]
        assert len(search(st, "widget", target="section", k=50, mode="bm25")["hits"]) <= 25  # other targets: 25
        assert len(search(st, "widget", lists=["chunk-bm25"], k=50, mode="bm25")["hits"]) <= 25
    finally:
        st.close()
    rc, o = _cli("search", "widget", "--target", "paper", "-k", "50", "--mode", "bm25", "--corpus", big)
    assert rc == 0 and len(o["hits"]) == 50 and o["params"]["k"] == 50


class _Spy:
    """A query embedder that records its calls (stands in for a hosted one)."""

    def __init__(self, inner, model_id):
        self.inner, self.model_id, self.calls = inner, model_id, 0

    def embed_query(self, text, **kw):
        self.calls += 1
        return self.inner.embed_query(text)


def _fake_qe(monkeypatch, embedder, source, detail):
    import paperparse_ext.corpus.embed as E

    seen = []

    def fake(model_id, **kw):
        seen.append(model_id)
        return E.QueryEmbedder(embedder, source, detail)

    monkeypatch.setattr(E, "query_embedder", fake)
    return seen


def test_session_search_uses_a_local_query_embedder(corpus, monkeypatch):
    from cards_helpers import MODEL, StubEmbedder

    seen = _fake_qe(monkeypatch, StubEmbedder(), "local", "http://127.0.0.1:9/v1")
    _start(corpus, "t-qe-local")
    rc, o = _cli("session", "search", "error correction", "-k", "3", "--session", "t-qe-local", "--corpus", corpus)
    assert rc == 0 and o["mode"] == ["hybrid"] and "degraded" not in o
    assert o["query_embedder"] == {"policy": "local", "model": MODEL, "source": "local",
                                   "detail": "http://127.0.0.1:9/v1", "ran": True}
    assert seen == [MODEL] and len(o["candidates"]) == 3


def test_session_search_without_local_embedder_is_bm25_and_never_paid(corpus, monkeypatch):
    from cards_helpers import MODEL, StubEmbedder

    _fake_qe(monkeypatch, None, None, "no local endpoint for stub/hash-64")
    _start(corpus, "t-qe-none")
    rc, o = _cli("session", "search", "error correction", "-k", "3", "--session", "t-qe-none", "--corpus", corpus)
    assert rc == 0 and o["mode"] == ["bm25"] and o["degraded"] == ["no local query embedder; bm25 only"]
    assert o["query_embedder"]["ran"] is False and len(o["candidates"]) == 3
    spy = _Spy(StubEmbedder(), MODEL)
    _fake_qe(monkeypatch, spy, "hosted_fallback", "some/hosted-model")
    rc, o = _cli("session", "search", "widgets", "-k", "3", "--session", "t-qe-none", "--corpus", corpus)
    assert rc == 0 and o["mode"] == ["bm25"] and o["degraded"] == ["no local query embedder; bm25 only"]
    assert spy.calls == 0 and o["query_embedder"]["source"].startswith("hosted_fallback (refused")
    rc, o = _cli("session", "search", "widgets", "-k", "1", "--allow-hosted-embed", "--session", "t-qe-none",
                 "--corpus", corpus)
    assert rc == 0 and o["mode"] == ["hybrid"] and spy.calls == 1 and o["query_embedder"]["ran"] is True
    assert o["degraded"] == ["hosted query embedder (hosted_fallback: some/hosted-model)"]
    rc, o = _cli("session", "search", "widgets", "-k", "1", "--mode", "bm25", "--session", "t-qe-none",
                 "--corpus", corpus)
    assert rc == 0 and spy.calls == 1 and "query_embedder" not in o  # bm25 asks for no embedder
