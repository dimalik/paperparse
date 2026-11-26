"""PKG-20261126-155: `lit sync-local` and `lit show` on a temporary corpus (offline)."""

from __future__ import annotations

import io
import json
import os
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from corpus_helpers import make_doc, write_parse_dir
from paperparse_ext.corpus import cli as corpus_cli
from paperparse_ext.lit import cli, config
from paperparse_ext.lit.catalog import open_catalog
from paperparse_ext.lit.resolve import upsert

ROOT = Path(__file__).resolve().parents[1]
SHA_ARXIV = "abcdef0123456789" + "1" * 48
SHA_DOI = "abcdef01ffffffff" + "2" * 48
SHA_NONE = "1234567890abcdef" + "3" * 48
FAKES = ("s2-secret-AAAA1111", "oa-secret-BBBB2222", "secret.person@example.invalid")


def run(*args) -> tuple[int, dict, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(out.getvalue()), out.getvalue() + err.getvalue()  # exactly one JSON object


def _doc(kind: str) -> dict:
    d = make_doc()
    by = {b["id"]: b for b in d["blocks"]}
    if kind == "arxiv":
        stamp = "arXiv:2301.01234v2 [cs.CL] 3 Jan 2023"
        by["p000-b000"]["text"] = by["p000-b000"]["md"] = stamp
        d["furniture"][0]["text"] = stamp
        by["p000-b001"]["text"] = by["p000-b001"]["md"] = "Widgets from arXiv"
        d["pipeline"]["escalation"] = {"model": "opus", "blocks": 3}
    elif kind == "doi":
        by["p000-b002"]["text"] = by["p000-b002"]["md"] = "Ada AUTHORWORD. https://doi.org/10.1145/3301.4402."
        by["p000-b001"]["text"] = by["p000-b001"]["md"] = "Widgets with a DOI"
        # a second DOI on a later page is ignored
        by["p003-b001"]["text"] = by["p003-b001"]["md"] = "[1] A. Author. doi:10.9999/other.2020"
    else:
        by["p000-b001"]["text"] = by["p000-b001"]["md"] = "Widgets without identifiers"
    return d


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Provider traffic (``show`` of an unknown id, ``--resolve``) gets 404 from a fake; no network."""
    from paperparse_ext.lit import transport as http

    calls = []

    def fake(method, url, headers, body, timeout):
        calls.append(url)
        return 404, {}, b'{"error": "not found"}'

    monkeypatch.setattr(http, "http_transport", fake)
    return calls


@pytest.fixture()
def corpus(tmp_path, monkeypatch):
    for n in ("S2_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "OPENALEX_API_KEY", "UNPAYWALL_EMAIL"):
        monkeypatch.delenv(n, raising=False)
    env = tmp_path / "literature.env"
    env.write_text(f"S2_API_KEY={FAKES[0]}\nOPENALEX_API_KEY={FAKES[1]}\n", encoding="utf-8")
    monkeypatch.setenv("PAPERPARSE_LIT_ENV", str(env))
    monkeypatch.setenv("UNPAYWALL_EMAIL", FAKES[2])
    c = tmp_path / "corpus"
    for kind, sha in (("arxiv", SHA_ARXIV), ("doi", SHA_DOI), ("none", SHA_NONE)):
        out = write_parse_dir(tmp_path / f"out-{kind}", sha=sha, doc=_doc(kind))
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert corpus_cli.main(["add", str(out), "--corpus", str(c), "--no-embed"]) == 0
    return c


def test_sync_local_creates_works_and_is_idempotent(corpus):
    rc, out, _ = run("--corpus", corpus, "sync-local")
    assert rc == 0
    assert out == {"bundles": 3, "works_new": 3, "works_matched": 0, "with_arxiv": 1, "with_doi": 1, "errors": []}
    cat = open_catalog(config.catalog_path(corpus))
    try:
        before = cat.counts()
        snap = [dict(r) for r in cat.conn.execute("SELECT * FROM work ORDER BY work_id")]
        assert before["work"] == 3 and before["version"] == 3
        a = cat.get_work(cat.find_ident("arxiv", "2301.01234"))
        assert cat.idents(a["work_id"]) == {"arxiv": ["2301.01234"], "sha256": [SHA_ARXIV]}
        assert a["title"] == "Widgets from arXiv"
        [va] = cat.versions(a["work_id"])
        assert (va["kind"], va["label"], va["fidelity"], va["paper_id"], va["pdf_sha256"]) == \
            ("local", "v2", "chandra+opus", SHA_ARXIV[:16], SHA_ARXIV)
        d = cat.find_ident("doi", "10.1145/3301.4402")
        assert cat.idents(d) == {"doi": ["10.1145/3301.4402"], "sha256": [SHA_DOI]}
        assert cat.versions(d)[0]["fidelity"] == "chandra"
        n = cat.find_ident("sha256", SHA_NONE)
        assert cat.idents(n) == {"sha256": [SHA_NONE]}
        assert cat.find_ident("doi", "10.9999/other.2020") is None
    finally:
        cat.close()
    rc, out, _ = run("sync-local", "--corpus", corpus)
    assert rc == 0 and out["works_new"] == 0 and out["works_matched"] == 3
    cat = open_catalog(config.catalog_path(corpus))
    try:
        assert cat.counts() == before
        assert [dict(r) for r in cat.conn.execute("SELECT * FROM work ORDER BY work_id")] == snap
    finally:
        cat.close()


def test_sync_local_resolve_unmatched_stays_local(corpus, _offline):
    rc, out, _ = run("--corpus", corpus, "sync-local", "--resolve")
    assert rc == 0 and out["works_new"] == 3
    r = out["resolve"]
    assert (r["resolved_by_id"], r["resolved_by_title"], r["unresolved"]) == (0, 0, 3)
    assert r["sources"] == {"s2": "ok", "openalex": "ok"} and _offline  # looked up, nothing found


def test_show_by_every_reference_form(corpus):
    assert run("--corpus", corpus, "sync-local")[0] == 0
    rc, by_arxiv, _ = run("--corpus", corpus, "show", "arxiv:2301.01234v1")
    assert rc == 0
    wid = by_arxiv["work"]["work_id"]
    assert set(by_arxiv) == {"work", "versions", "have", "jobs", "edges_fetched"}
    assert set(by_arxiv["work"]) == {"work_id", "title", "year", "venue", "authors", "abstract", "cited_by_count",
                                     "ids", "oa"}
    assert by_arxiv["have"] == "parsed" and by_arxiv["jobs"] == [] and by_arxiv["edges_fetched"] == []
    assert by_arxiv["versions"][0]["paper_id"] == SHA_ARXIV[:16]
    for ref in (wid, wid.upper(), "https://arxiv.org/abs/2301.01234", "https://arxiv.org/pdf/2301.01234v2.pdf",
                "abcdef0123", SHA_ARXIV[:16], "doi:10.48550/arXiv.2301.01234"):
        rc, out, _ = run("show", ref, "--corpus", corpus)
        assert rc == 0 and out == by_arxiv, ref
    for ref in ("doi:10.1145/3301.4402", "https://doi.org/10.1145/3301.4402", "DOI:10.1145/3301.4402"):
        rc, out, _ = run("--corpus", corpus, "show", ref)
        assert rc == 0 and out["work"]["ids"]["doi"] == ["10.1145/3301.4402"], ref
    rc, out, _ = run("--corpus", corpus, "show", "1234567890")
    assert rc == 0 and out["work"]["ids"] == {"sha256": [SHA_NONE]}


def test_show_not_found_ambiguous_and_usage(corpus, tmp_path):
    assert run("--corpus", corpus, "sync-local")[0] == 0
    for ref in ("arxiv:2399.99999", "doi:10.1000/none", "w000000000000", "fedcba", "acl:2020.acl-main.1"):
        rc, out, _ = run("--corpus", corpus, "show", ref)
        assert rc == 3 and out["error"]["code"] == "not_found", ref
    rc, out, _ = run("--corpus", corpus, "show", "abcdef")
    assert rc == 2 and out["error"]["code"] == "ambiguous"
    assert sorted(c["paper_id"] for c in out["error"]["candidates"]) == [SHA_ARXIV[:16], SHA_DOI[:16]]
    assert all(c["work_id"].startswith("w") for c in out["error"]["candidates"])
    rc, out, _ = run("--corpus", corpus, "show", "not a ref")
    assert rc == 2 and out["error"]["code"] == "usage"
    rc, out, _ = run("--corpus", corpus, "frobnicate")
    assert rc == 2 and out["error"]["code"] == "usage"
    empty = tmp_path / "empty"
    rc, out, _ = run("--corpus", empty, "show", "arxiv:2301.01234")
    assert rc == 3 and not empty.exists()  # read-only


def test_merge_keeps_old_id_resolvable_and_no_secrets_leak(corpus):
    outputs = []
    rc, out, text = run("--corpus", corpus, "sync-local", "--session", "sess-1")
    outputs.append(text)
    cat = open_catalog(config.catalog_path(corpus))
    try:
        a = cat.find_ident("arxiv", "2301.01234")
        d = cat.find_ident("doi", "10.1145/3301.4402")
        older, newer = sorted([cat.get_work(a), cat.get_work(d)], key=lambda w: w["first_seen"])
        cat.add_edges([{"src_work": newer["work_id"], "dst_work": cat.find_ident("sha256", SHA_NONE),
                        "source": "parsed"}])
        res = upsert(cat, {"source": "openalex", "ids": {"doi": "10.1145/3301.4402", "arxiv": "2301.01234"},
                           "abstract": "Bridged."}, session="sess-1")
        assert res.status == "merged" and res.work_id == older["work_id"] and res.merged == (newer["work_id"],)
        assert cat.references_to(newer["work_id"]) == {"work_ident": 0, "version": 0, "edge": 0}
    finally:
        cat.close()
    rc, old, text = run("--corpus", corpus, "show", newer["work_id"])
    outputs.append(text)
    assert rc == 0 and old["work"]["work_id"] == older["work_id"] and len(old["versions"]) == 2
    assert old["work"]["ids"]["doi"] == ["10.1145/3301.4402"] and old["work"]["ids"]["arxiv"] == ["2301.01234"]
    for ref in ("arxiv:2301.01234", "doi:10.1145/3301.4402", SHA_DOI[:16], "abcdef0123"):
        rc, out, text = run("--corpus", corpus, "show", ref)
        outputs.append(text)
        assert rc == 0 and out["work"]["work_id"] == older["work_id"]
    rc, out, text = run("--corpus", corpus, "show", "zzz")
    outputs.append(text)
    lines = [ln for p in sorted((corpus / "log").glob("events-*.jsonl")) for ln in p.read_text().splitlines()]
    merges = [json.loads(ln) for ln in lines if json.loads(ln)["type"] == "identity_merge"]
    assert len(merges) == 1 and merges[0]["session"] == "sess-1"
    assert config.credentials()["S2_API_KEY"] == FAKES[0]  # the fakes are really loadable here
    blob = "\n".join(outputs + lines + [repr(config.credentials())])
    for v in FAKES:
        assert v not in blob


def test_wrapper_script(corpus):
    script = ROOT / "scripts" / "lit"
    assert os.access(script, os.X_OK)
    r = subprocess.run([str(script), "--corpus", str(corpus), "sync-local"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["works_new"] == 3
    r = subprocess.run([str(script), "--corpus", str(corpus), "show", "arxiv:2301.01234"], capture_output=True,
                       text=True)
    assert r.returncode == 0 and json.loads(r.stdout)["have"] == "parsed"
    for v in FAKES:
        assert v not in r.stdout + r.stderr
