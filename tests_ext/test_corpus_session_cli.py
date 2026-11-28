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
    # nothing new: no round, the unjudged row is shown again with a message
    assert o2["round"] is None and [c["paper_id"] for c in o2["candidates"]] == [A] and o2["candidates"][0]["new"] is False
    assert [r["paper_id"] for r in o2["pending_rows"]] == [A] and "no round" in o2["message"]
    assert len(S.load(corpus, "t-search")["rounds"]) == 1
    rc, j = _judge(corpus, "t-search", {A: REL})
    assert rc == 0 and j["judged"] == [{"paper_id": A, "verdict": "relevant", "mean": 1.5}] and j["relevant"] == 1
    seen = {A}
    for n in (2, 3):
        rc, o = _cli("session", "search", "error correction", "--q", "Italian", "--q", "widgets", "-k", "2",
                     "--mode", "bm25", "--session", "t-search", "--corpus", corpus)
        got = [c["paper_id"] for c in o["candidates"]]
        assert rc == 0 and o["round"] == n and got and not (set(got) & seen), (got, seen)
        assert o["seen"] == len(seen)
        _judge(corpus, "t-search", {p: OUT for p in got})
        seen |= set(got)
    rc, o = _cli("session", "search", "error correction", "--q", "widgets", "--mode", "bm25", "--session", "t-search",
                 "--corpus", corpus)  # every paper judged: nothing to show, no round
    assert rc == 0 and o["round"] is None and o["candidates"] == [] and o["pending_rows"] == []
    s = S.load(corpus, "t-search")
    assert len(s["rounds"]) == 3 and set(s["candidates"]) == {A, B, C, D}
    rc, st = _cli("session", "status", "--session", "t-search", "--corpus", corpus)
    assert st["suggest_stop"] is True and st["stop_reasons"] == ["last_round_no_relevant"]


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
    assert o["dropped_before_cut"] == {"not_in_corpus": 0, "excluded": 1, "capped": False}
    assert o["params"]["per_seed"] == 50 and o["params"]["damping"] == 1.0 and o["params"]["hops"] == 1
    s = S.load(corpus, "t-expand")
    assert s["candidates"][C]["sources"] == ["expand"] and s["candidates"][C]["linked_by"] == got[C]["linked_by"]
    assert s["rounds"][-1] == {"n": 2, "kind": "expand", "queries": [], "new_candidates": [C], "seeds": [B]}
    _judge(corpus, "t-expand", {C: REL})
    rc, o = _cli("session", "expand", "--session", "t-expand", "--corpus", corpus)
    got = {c["paper_id"]: c for c in o["candidates"]}
    assert o["seeds"] == [C, B]  # the never-expanded seed first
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
    rc, o = _cli("session", "expand", "--damping", "0", "--hub-percentile", "100", "--session", "t-expand",
                 "--corpus", corpus)  # every corpus neighbour is judged: no round
    assert rc == 0 and o["round"] is None and o["candidates"] == [] and "no round" in o["message"]
    assert o["params"]["damping"] == 0.0 and o["params"]["hub_percentile"] == 100.0
    assert len(S.load(corpus, "t-expand")["rounds"]) == 3


def test_lost_expand_output_is_recovered(corpus):
    _start(corpus, "t-lost")
    _cli("session", "search", "error correction", "--q", "Italian", "-k", "2", "--mode", "bm25",
         "--session", "t-lost", "--corpus", corpus)
    _judge(corpus, "t-lost", {A: OUT, B: REL})
    _cli("session", "expand", "--session", "t-lost", "--corpus", corpus)  # output lost
    rc, o = _cli("session", "pending", "--session", "t-lost", "--corpus", corpus)
    assert rc == 0 and o["n"] == 1
    assert o["pending"] == [{"paper_id": C, "title": o["pending"][0]["title"], "round": 2, "sources": ["expand"],
                             "linked_by": [{"seed": B, "direction": "cites"}]}]
    before = S.session_path(corpus, "t-lost").read_bytes()
    _cli("session", "pending", "--session", "t-lost", "--corpus", corpus)
    assert S.session_path(corpus, "t-lost").read_bytes() == before  # read-only
    rc, o = _cli("session", "expand", "--session", "t-lost", "--corpus", corpus)  # unjudged: shown again
    assert rc == 0 and [c["paper_id"] for c in o["candidates"]] == [C] and o["candidates"][0]["new"] is False
    assert o["round"] is None and [r["paper_id"] for r in o["pending_rows"]] == [C] and "no round" in o["message"]
    assert len(S.load(corpus, "t-lost")["rounds"]) == 2
    st = _cli("session", "status", "--session", "t-lost", "--corpus", corpus)[1]
    assert st["suggest_stop"] is False and st["pending"] == 1


def test_per_seed_capped_and_overfetch_flag(corpus, monkeypatch):
    from paperparse_ext.refs import graph as G

    _start(corpus, "t-cap")
    _cli("session", "search", "error correction", "--q", "Italian", "-k", "2", "--mode", "bm25",
         "--session", "t-cap", "--corpus", corpus)
    _judge(corpus, "t-cap", {A: REL, B: REL})
    rc, o = _cli("session", "expand", "--per-seed", "10000", "--session", "t-cap", "--corpus", corpus)
    assert rc == 0 and o["params"]["per_seed"] == 5000 and o["params"]["per_seed_requested"] == 10000
    monkeypatch.setitem(G.LIMITS, "k", (1, 1))
    rc, o = _cli("graph", "expand", A, "--in-corpus", "-k", "1", "--corpus", corpus)
    assert rc == 0 and o["dropped_before_cut"]["capped"] is True


def test_contexts_read_only_and_degraded_when_unreadable(corpus, tmp_path):
    import shutil

    db = corpus / "corpus.sqlite"
    before = db.read_bytes()
    rc, o = _cli("graph", "expand", B, "--in-corpus", "--contexts", "--corpus", corpus)
    assert rc == 0 and any(r["context"] for r in o["results"]) and "degraded" not in o
    assert db.read_bytes() == before
    bad = tmp_path / "bad"
    bad.mkdir()
    shutil.copy(corpus / "catalog.sqlite", bad / "catalog.sqlite")
    (bad / "corpus.sqlite").write_bytes(b"not a database at all" * 100)
    rc, o = _cli("graph", "expand", B, "--in-corpus", "--contexts", "--corpus", bad)
    assert rc == 0 and all(r["context"] is None for r in o["results"]) and o["results"]
    assert o["degraded"][0].startswith("contexts unavailable")


def test_query_starting_with_a_dash(corpus):
    _start(corpus, "t-dash")
    rc, o = _cli("session", "search", "--mode", "bm25", "-k", "2", "--session", "t-dash", "--corpus", corpus,
                 "--", "-widgets analysis")
    assert rc == 0 and o["queries"] == ["-widgets analysis"] and o["candidates"]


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
    assert o["dropped_before_cut"] == {"not_in_corpus": 2, "excluded": 1, "capped": False}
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


PHRASE = "error correction; echo $(id) | 'x' && `ls` > /tmp/z"


def _strip(o):
    return {k: v for k, v in o.items() if k not in ("session", "backend")}


def test_remote_records_exactly_as_local(corpus, tmp_path, monkeypatch):
    w = _stub_wrapper(tmp_path, corpus)
    monkeypatch.setenv("PAPERPARSE_REMOTE_WRAPPER", str(w))
    outs = {}
    for sid in ("t-local", "t-remote"):
        _start(corpus, sid)
        extra = ["--remote"] if sid == "t-remote" else []
        rc, o1 = _cli("session", "search", PHRASE, "--q", "Italian widgets", "-k", "2", "--mode", "bm25",
                      *extra, "--session", sid, "--corpus", corpus)
        assert rc == 0 and o1["backend"] == ("remote" if extra else "local") and o1["candidates"]
        _judge(corpus, sid, {p: (REL if p == B else OUT) for p in S.load(corpus, sid)["candidates"]})
        rc, o2 = _cli("session", "expand", *extra, "--session", sid, "--corpus", corpus)
        assert rc == 0
        outs[sid] = (_strip(o1), _strip(o2))
    assert outs["t-remote"] == outs["t-local"]  # the same stdout objects
    loc, rem = S.load(corpus, "t-local"), S.load(corpus, "t-remote")
    assert rem["candidates"] == loc["candidates"] and rem["rounds"] == loc["rounds"] and len(loc["rounds"]) == 2
    calls = [json.loads(x) for x in (tmp_path / "argv.jsonl").read_text().splitlines()]
    assert [c[:2] for c in calls] == [["search", "--target"], ["search", "--target"], ["graph", "expand"]]
    assert calls[0][-2:] == ["--", PHRASE] and calls[1][-2:] == ["--", "Italian widgets"]  # one argument each
    assert "--corpus" not in calls[0]  # the server side knows its corpus
    monkeypatch.setenv("PAPERPARSE_REMOTE_WRAPPER", str(tmp_path / "missing"))
    rc, o = _cli("session", "search", "x", "--remote", "--session", "t-remote", "--corpus", corpus)
    assert rc == 4 and o["error"]["code"] == "remote_unavailable"


def _fake_wrapper(tmp_path, name, body, rc=0):
    w = tmp_path / f"w-{name}"
    w.write_text("#!/bin/sh\ncat <<'X'\n%s\nX\nexit %d\n" % (body, rc))
    w.chmod(0o755)
    return w


@pytest.mark.parametrize("name, body, rc, code, exit_code", [
    ("dict-pid", '{"hits": [{"paper_id": {"a": 1}}], "mode": "bm25"}', 0, "remote_bad_output", 4),
    ("empty-pid", '{"hits": [{"paper_id": ""}], "mode": "bm25"}', 0, "remote_bad_output", 4),
    ("str-hit", '{"hits": ["x"], "mode": "bm25"}', 0, "remote_bad_output", 4),
    ("hits-str", '{"hits": "x"}', 0, "remote_bad_output", 4),
    ("title-int", '{"hits": [{"paper_id": "p", "title": 5}]}', 0, "remote_bad_output", 4),
    ("card-str", '{"hits": [{"paper_id": "p", "card": "x"}]}', 0, "remote_bad_output", 4),
    ("list", '[1, 2]', 0, "remote_bad_output", 4),
    ("non-json", 'hello', 0, "remote_bad_output", 4),
    ("rc255", '{"hits": []}', 255, "remote_unavailable", 4),
    ("rc2", '{"error": {"code": "usage", "message": "bad"}}', 2, "backend_error", 2),
    ("rc3", '{"error": {"code": "not_found", "message": "none"}}', 3, "backend_error", 3),
])
def test_remote_output_is_shape_checked(corpus, tmp_path, monkeypatch, name, body, rc, code, exit_code):
    sid = f"t-shape-{name}"
    _start(corpus, sid)
    monkeypatch.setenv("PAPERPARSE_REMOTE_WRAPPER", str(_fake_wrapper(tmp_path, name, body, rc)))
    got, o = _cli("session", "search", "widgets", "--remote", "--mode", "bm25", "--session", sid, "--corpus", corpus)
    assert (got, o["error"]["code"]) == (exit_code, code)
    assert S.load(corpus, sid)["rounds"] == []  # nothing recorded


def test_remote_long_title_is_cut(corpus, tmp_path, monkeypatch):
    _start(corpus, "t-long")
    body = json.dumps({"hits": [{"paper_id": "pZ", "title": "T" * 5000, "text": "x"}], "mode": "bm25"})
    monkeypatch.setenv("PAPERPARSE_REMOTE_WRAPPER", str(_fake_wrapper(tmp_path, "long", body)))
    rc, o = _cli("session", "search", "widgets", "--remote", "--mode", "bm25", "--session", "t-long", "--corpus", corpus)
    assert rc == 0 and len(o["candidates"][0]["title"]) == 300
    assert len(S.load(corpus, "t-long")["candidates"]["pZ"]["title"]) == 300


# --- the skill reference --------------------------------------------------------------------------

def _fenced_commands(text: str) -> list[tuple[str, list[str]]]:
    """Every ``$C …`` / ``$F …`` command of a fenced block, as argv (shlex; a pipe or a heredoc ends it)."""
    import shlex

    out = []
    for b in re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S):
        for line in b.splitlines():
            m = re.search(r"\$(C|F)\s+(.*)$", line.strip())
            if not m:
                continue
            words = []
            for w in shlex.split(m.group(2)):
                if w in ("|", "<", ">") or w.startswith("<<"):
                    break
                words.append(w)
            out.append((m.group(1), words))
    return out


def test_reference_commands_parse_with_the_real_parsers():
    from paperparse_ext.corpus import cli
    from paperparse_ext.findbench import sets_cli

    text = REF.read_text(encoding="utf-8")
    assert not text.startswith("---")  # no frontmatter
    assert len(text.splitlines()) <= 120
    assert ".config" not in text and ".env" not in text and "openrouter" not in text.lower()
    for word in ("literature.env", "S2_API_KEY", "UNPAYWALL_EMAIL", "OPENALEX_API_KEY", "Claude Code", "Codex",
                 "Hermes"):  # no credential path or name, no harness name
        assert word not in text, word
    cmds = _fenced_commands(text)
    names = {(c, *w[:2]) if w[0] == "session" else (c, w[0]) for c, w in cmds}
    assert names >= {("C", "session", "start"), ("C", "session", "search"), ("C", "judge"), ("C", "session", "expand"),
                     ("C", "session", "status"), ("C", "session", "report"), ("C", "session", "pending"),
                     ("F", "agent-score"), ("C", "session", "lookup"), ("C", "session", "newer"),
                     ("C", "session", "fetch")}
    for c, words in cmds:
        if c == "C":
            a = cli._build().parse_args(words)  # raises on any unknown option or missing argument
            assert a.cmd in ("session", "judge"), words
        else:
            a = sets_cli._parser().parse_args(words)
            assert a.group == "agent-score"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with pytest.raises(SystemExit) as e:
                (cli.main if c == "C" else sets_cli.main)([w for w in words if re.fullmatch(r"[a-z][a-z-]*", w)][:2]
                                                         + ["--help"])
        assert e.value.code == 0, words
    for line in text.splitlines():  # phrasings in single quotes; JSON through a quoted heredoc or a file
        if "session search" in line and "$C" in line:
            assert '"' not in line, line
        if "judge" in line and "$C" in line:
            assert "<<'" in line or "--json FILE" in line or "--json JUDGMENTS" in line, line
    skill = (ROOT / "skills" / "papers-corpus" / "SKILL.md").read_text(encoding="utf-8")
    assert "references/find-papers.md" in skill
