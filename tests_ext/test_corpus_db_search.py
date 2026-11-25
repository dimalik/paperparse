"""PKG-20261124-148: SQLite store, BM25 search, CLI, import hygiene, e2e smoke."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from corpus_helpers import make_doc
from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import index_paper, open_db
from paperparse_ext.corpus.search import search

SRC = Path(__file__).resolve().parents[1] / "src"
E2E = Path("/home/dimi/dev/paperparse-recovery/chandra-pipeline-e2e")
E2E_FILES = [E2E / "ioffe2015-batchnorm-arxiv/arxiv.json", E2E / "venue/venue.json",
             E2E / "zhang2026-quarkdb-arxiv/arxiv.json"]


@pytest.fixture()
def store(tmp_path):
    s = open_db(tmp_path / "c.sqlite")
    index_paper(s, chunk_paper(make_doc()))
    yield s
    s.close()


def test_schema_meta_and_vector_columns(store):
    assert store.conn.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0] == "paperparse-corpus/1"
    cols = {r[1] for r in store.conn.execute("PRAGMA table_info(vector)")}
    assert {"chunk_id", "model_id", "dim", "text_sha256"} <= cols
    row = store.conn.execute("SELECT parser_name, parser_version, recogniser FROM paper").fetchone()
    assert tuple(row) == ("paperparse-chandra", "1.0.0", "chandra@test")


def test_reindex_no_duplicates(store):
    before = store.counts()
    index_paper(store, chunk_paper(make_doc()))
    assert store.counts() == before
    assert before["chunk"] == before["chunk_fts"] > 0 and before["reference"] == before["reference_fts"] == 1


def test_get_and_delete(store):
    cid = store.conn.execute("SELECT chunk_id FROM chunk WHERE kind='table'").fetchone()[0]
    assert store.get_chunk(cid)["meta"]["rows_truncated"] is True
    store.delete_paper("abcdef0123456789")
    assert all(v == 0 for v in store.counts().values())


def test_body_word_found_and_page_one_based(store):
    hits = search(store, "intro INTROWORD")["hits"]
    top = hits[0]
    assert "INTROWORD" in top["text"] and top["kind"] == "passage" and top["page"] == 1
    assert set(top) >= {"chunk_id", "paper_id", "title", "section_path", "bbox", "object_id", "truncated", "score"}
    hits = search(store, "LIGHTWORD")["hits"]
    assert hits and all(h["page"] == 2 for h in hits)  # JSON page 1 -> 1-based 2


def test_header_outranks_body(tmp_path):
    d = make_doc()
    for b in d["blocks"]:
        if b["id"] == "p000-b004":
            b["text"] = b["md"] = "1 Zebra"
    for b in d["blocks"]:
        if b["id"] == "p001-b001":  # same term count, but in the body
            b["md"] = b["text"] = "The method has two parts zebra."
    d["sections"] = [{**s, "title": "1 Zebra"} if s["block_id"] == "p000-b004" else s for s in d["sections"]]
    s = open_db(tmp_path / "h.sqlite")
    index_paper(s, chunk_paper(d))
    hits = search(s, "zebra", kinds=["passage"])["hits"]
    assert hits[0]["section_path"] == ["1 Zebra"]
    assert any("zebra" in h["text"] for h in hits[1:])
    s.close()


def test_fts_punctuation_and_errors(store):
    search(store, '"x" AND (y* OR -z):')
    with pytest.raises(ValueError):
        search(store, "! ? a")
    for bad in ([], ["nope"], ["reference", "passage"]):
        with pytest.raises(ValueError):
            search(store, "widgets", kinds=bad)


def test_reference_kind_separation(store):
    assert all(h["kind"] != "reference" for h in search(store, "REFWORD widgets")["hits"])
    refs = search(store, "REFWORD", kinds=["reference"])["hits"]
    assert refs and all(h["kind"] == "reference" and "ref_id" in h for h in refs)
    assert refs[0]["page"] == 4


def test_k_clamped_and_truncation(store):
    assert len(search(store, "widgets", k=0)["hits"]) == 1
    n = store.counts()["chunk"]
    assert len(search(store, "widgets", k=100)["hits"]) == min(25, n)
    r = search(store, "sentence talks detail", k=100, max_chars=20)
    assert r["hits"] and r["mode"] == "bm25"
    assert all(len(h["text"]) <= 20 for h in r["hits"]) and any(h["truncated"] for h in r["hits"])


def _run(*args):
    env = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env)


def test_cli_imports_only_stdlib():
    code = ("import sys; import paperparse_ext.corpus.cli; "
            "bad=[m for m in ('paperparse','pymupdf','fitz','pydantic','numpy') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = _run("-c", code)
    assert r.returncode == 0, r.stdout + r.stderr


def test_cli_index_and_search(tmp_path):
    src = tmp_path / "doc.json"
    src.write_text(json.dumps(make_doc()))
    db = str(tmp_path / "c.sqlite")
    r = _run("-m", "paperparse_ext.corpus", "index", str(src), str(tmp_path / "missing.json"), "--db", db)
    out = json.loads(r.stdout)
    assert r.returncode == 1 and len(out["indexed"]) == 1 and len(out["errors"]) == 1
    r = _run("-m", "paperparse_ext.corpus", "search", "widgets", "--db", db, "-k", "2", "--kind", "paper")
    assert r.returncode == 0 and [h["kind"] for h in json.loads(r.stdout)["hits"]] == ["paper"]
    r = _run("-m", "paperparse_ext.corpus", "search", "!!", "--db", db)
    assert r.returncode == 2 and r.stderr


@pytest.mark.skipif(not all(p.exists() for p in E2E_FILES), reason="e2e Chandra outputs absent")
def test_e2e_smoke(tmp_path):
    s = open_db(tmp_path / "e2e.sqlite")
    ioffe = None
    for p in E2E_FILES:
        ch = chunk_paper(json.loads(p.read_text()))
        index_paper(s, ch)
        assert ch["stats"]["passage"] >= 20, p
        if "ioffe" in str(p):
            ioffe = ch["paper"]["paper_id"]
    assert s.counts()["paper"] == 3
    hits = search(s, "batch normalization inference", k=3)["hits"]
    assert ioffe in [h["paper_id"] for h in hits]
    s.close()
