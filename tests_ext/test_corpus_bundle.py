"""PKG-20261124-149: bundles (add), atomic replace, --copy-pdf, add errors, rebuild."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

from corpus_helpers import SHA, write_parse_dir
from paperparse_ext.corpus import cli
from paperparse_ext.corpus.bundle import file_sha256
from paperparse_ext.corpus.db import open_db

PID = SHA[:16]


def run(*args) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(buf.getvalue())  # exactly one JSON object


def counts(corpus: Path) -> dict:
    s = open_db(corpus / "corpus.sqlite")
    try:
        return s.counts()
    finally:
        s.close()


def test_add_creates_verifiable_bundle(tmp_path):
    src = write_parse_dir(tmp_path / "out")
    corpus = tmp_path / "corpus"
    rc, out = run("add", src, "--corpus", corpus)
    assert rc == 0 and out["errors"] == [] and out["added"][0]["paper_id"] == PID
    assert out["added"][0]["pdf"] is None and out["added"][0]["stats"]["passage"] > 0
    b = corpus / "papers" / PID
    man = json.loads((b / "manifest.json").read_text())
    assert man["schema"] == "paperparse-bundle/1" and man["paper_id"] == PID and man["source_sha256"] == SHA
    assert "base_url" not in man["pipeline"] and man["pipeline"]["name"] == "paperparse-chandra"
    assert set(man["files"]) == {"paper.json", "paper.md", "figures/p001-b009.png"}
    for rel, meta in man["files"].items():
        assert meta == {"sha256": file_sha256(b / rel), "bytes": (b / rel).stat().st_size}
    assert list(json.loads((b / "manifest.json").read_text())) == sorted(man)  # keys sorted
    assert counts(corpus)["paper"] == 1


def test_add_twice_is_idempotent(tmp_path):
    src = write_parse_dir(tmp_path / "out")
    corpus = tmp_path / "corpus"
    run("add", src, "--corpus", corpus)
    files1 = json.loads((corpus / "papers" / PID / "manifest.json").read_text())["files"]
    c1 = counts(corpus)
    rc, _ = run("add", src / "paper.json", "--corpus", corpus)  # JSON file form
    assert rc == 0
    assert json.loads((corpus / "papers" / PID / "manifest.json").read_text())["files"] == files1
    assert counts(corpus) == c1
    assert [p.name for p in (corpus / "papers").iterdir()] == [PID]  # no .tmp-* left


def test_copy_pdf_mismatch_and_match(tmp_path):
    corpus = tmp_path / "corpus"
    bad = write_parse_dir(tmp_path / "bad", pdf=b"%PDF-1.4 one", sha="f" * 64)
    rc, out = run("add", bad, "--copy-pdf", "--corpus", corpus)
    assert rc == 0 and out["added"][0]["pdf"] == "sha_mismatch"
    b = corpus / "papers" / ("f" * 16)
    assert not (b / "source.pdf").exists()
    assert "source.pdf" not in json.loads((b / "manifest.json").read_text())["files"]

    good = write_parse_dir(tmp_path / "good", pdf=b"%PDF-1.4 two")
    rc, out = run("add", good, "--copy-pdf", "--corpus", corpus)
    pid = out["added"][0]["paper_id"]
    assert rc == 0 and out["added"][0]["pdf"] == "copied"
    man = json.loads((corpus / "papers" / pid / "manifest.json").read_text())
    assert (corpus / "papers" / pid / "source.pdf").read_bytes() == b"%PDF-1.4 two"
    assert man["files"]["source.pdf"]["bytes"] == len(b"%PDF-1.4 two")

    (tmp_path / "good" / "paper.pdf").unlink()
    rc, out = run("add", good, "--copy-pdf", "--corpus", corpus)
    assert rc == 0 and out["added"][0]["pdf"] == "missing"


def test_add_errors_leave_corpus_unchanged(tmp_path):
    corpus = tmp_path / "corpus"
    two = write_parse_dir(tmp_path / "two")
    write_parse_dir(tmp_path / "two", stem="other", sha="e" * 64)
    nomd = write_parse_dir(tmp_path / "nomd", md=False, sha="d" * 64)
    ok = write_parse_dir(tmp_path / "ok")
    rc, out = run("add", two, nomd, ok, "--corpus", corpus)
    assert rc == 1 and [e["path"] for e in out["errors"]] == [str(two), str(nomd)]
    assert "exactly one" in out["errors"][0]["error"] and ".md" in out["errors"][1]["error"]
    assert len(out["added"]) == 1
    assert sorted(p.name for p in (corpus / "papers").iterdir()) == [PID]
    assert counts(corpus)["paper"] == 1


def test_rebuild_restores_index(tmp_path):
    corpus = tmp_path / "corpus"
    run("add", write_parse_dir(tmp_path / "a"), write_parse_dir(tmp_path / "b", sha="e" * 64), "--corpus", corpus)
    (corpus / "papers" / ".tmp-junk-1").mkdir()  # an interrupted add is skipped
    c1 = counts(corpus)
    _, s1 = run("search", "widgets LIGHTWORD", "--corpus", corpus, "-k", "25")
    _, l1 = run("list", "--corpus", corpus)
    (corpus / "corpus.sqlite").unlink()
    rc, out = run("rebuild", "--corpus", corpus)
    assert rc == 0 and out["indexed"] == 2 and out["errors"] == []
    assert counts(corpus) == c1
    assert run("search", "widgets LIGHTWORD", "--corpus", corpus, "-k", "25")[1] == s1
    assert run("list", "--corpus", corpus)[1] == l1  # added_at comes from the manifest
