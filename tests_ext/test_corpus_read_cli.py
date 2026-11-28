"""PKG-20261124-149: read commands, id resolution, JSON-only stdout, wrapper script, skill file."""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from corpus_helpers import SHA, write_parse_dir
from paperparse_ext.corpus import cli

ROOT = Path(__file__).resolve().parents[1]
PID = SHA[:16]


def run(*args) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(buf.getvalue())  # exactly one JSON object, also on errors


@pytest.fixture()
def corpus(tmp_path):
    c = tmp_path / "corpus"
    rc, _ = run("add", write_parse_dir(tmp_path / "out"), "--corpus", c)
    assert rc == 0
    return c


def test_list_and_match(corpus, tmp_path):
    rc, out = run("list", "--corpus", corpus)
    assert rc == 0 and [p["paper_id"] for p in out["papers"]] == [PID]
    assert set(out["papers"][0]) == {"paper_id", "title", "n_pages", "added_at"}
    assert run("list", "--corpus", corpus, "--match", "nothing-like-this")[1] == {"papers": []}
    assert run("list", "--corpus", tmp_path / "empty")[1] == {"papers": []}
    assert not (tmp_path / "empty").exists()  # read-only


def test_get_paper_outline(corpus):
    rc, p = run("get-paper", PID[:6], "--corpus", corpus)
    assert rc == 0 and p["paper_id"] == PID and p["source_sha256"] == SHA and p["n_pages"] == 4
    assert "ABSTRACTWORD" in p["abstract"]
    secs = {s["title"]: s for s in p["sections"]}
    assert secs["3 Method"]["page"] == 2 and secs["3.1 Details"]["level"] == 3
    assert p["tables"] == [{"object_id": "p001-b008", "page": 2, "caption": "Table 1: CAPTIONWORD results."}]
    assert p["figures"][0]["caption"].startswith("Figure 1") and len(p["equations"]) == 2
    assert p["n_references"] == 1
    assert "INTROWORD" not in json.dumps(p) and "LONGWORD" not in json.dumps(p)  # no body text


def test_get_section_includes_subsections(corpus):
    rc, s = run("get-section", PID, "s002", "--corpus", corpus)  # 3 Method
    md = s["markdown"]
    assert rc == 0 and s["page"] == 2 and s["section_path"] == ["3 Method"] and not s["truncated"]
    assert md.startswith("## 3 Method") and "### 3.1 Details" in md and "LIGHTWORD" in md
    assert "$$E = m c^2$$" in md and "| row0 | 0 |" in md and "CAPTIONWORD" in md
    assert md.count("FIGCAPWORD") == 1 and "4 Long" not in md and "LONGWORD" not in md
    _, s = run("get-section", PID, "s003", "--corpus", corpus)
    assert s["section_path"] == ["3 Method", "3.1 Details"] and "The method has two parts" not in s["markdown"]
    _, s = run("get-section", PID, "s002", "--corpus", corpus, "--max-chars", "100")
    assert s["truncated"] is True and len(s["markdown"]) == 100
    rc, e = run("get-section", PID, "s999", "--corpus", corpus)
    assert rc == 3 and e["error"]["code"] == "not_found"


def test_get_object_shapes(corpus):
    _, t = run("get-object", PID, "p001-b008", "--corpus", corpus)
    assert t["kind"] == "table" and t["page"] == 2 and t["caption"].startswith("Table 1") and "row39" in t["markdown"]
    assert {"bbox", "markdown"} <= set(t)
    _, e = run("get-object", PID, "p001-b004", "--corpus", corpus)
    assert e["kind"] == "equation" and e["latex"] == "E = m c^2" and "follows." in e["context"]
    assert "LIGHTWORD" in e["context"]
    _, f = run("get-object", PID, "p001-b009", "--corpus", corpus)
    assert f["kind"] == "figure" and "FIGCAPWORD" in f["caption"] and "FIGALTWORD" in f["description"]
    assert Path(f["image_path"]).is_absolute() and Path(f["image_path"]).is_file()
    assert str(corpus.resolve()) in f["image_path"]
    _, r = run("get-object", PID, "r001", "--corpus", corpus)
    assert r == {"paper_id": PID, "object_id": "r001", "kind": "reference",
                 "text": "[1] A. Author. REFWORD paper. 2020.", "page": 4}
    rc, x = run("get-object", PID, "p999-b999", "--corpus", corpus)
    assert rc == 3 and x["error"]["code"] == "not_found"


def test_get_chunk_neighbours(corpus):
    hits = run("search", "Sentence talks", "--corpus", corpus, "-k", "25", "--kind", "passage")[1]["hits"]
    ids = {h["chunk_id"] for h in hits}
    chunks = [run("get-chunk", i, "--corpus", corpus)[1] for i in ids]
    by_ord = sorted(chunks, key=lambda c: c["ordinal"])
    mid = by_ord[len(by_ord) // 2]
    assert mid["prev_chunk_id"] and mid["next_chunk_id"] and mid["page_start"] == 3
    assert run("get-chunk", mid["prev_chunk_id"], "--corpus", corpus)[1]["next_chunk_id"] == mid["chunk_id"]
    # walk to the first passage
    c = mid
    while c["prev_chunk_id"]:
        c = run("get-chunk", c["prev_chunk_id"], "--corpus", corpus)[1]
    assert c["ordinal"] == 0 and c["prev_chunk_id"] is None and c["next_chunk_id"]
    tab = run("search", "CAPTIONWORD", "--corpus", corpus, "--kind", "table")[1]["hits"][0]
    full = run("get-chunk", tab["chunk_id"], "--corpus", corpus)[1]
    assert full["prev_chunk_id"] is None and full["next_chunk_id"] is None and "row39" in full["body"]
    rc, e = run("get-chunk", "nope", "--corpus", corpus)
    assert rc == 3 and e["error"]["code"] == "not_found"


def test_prefix_resolution(corpus, tmp_path):
    run("add", write_parse_dir(tmp_path / "b", sha=SHA[:6] + "f" * 58), "--corpus", corpus)
    assert run("get-paper", PID[:7], "--corpus", corpus)[0] == 0
    rc, e = run("get-paper", PID[:6], "--corpus", corpus)
    assert rc == 2 and e["error"]["code"] == "ambiguous" and len(e["error"]["candidates"]) == 2
    rc, e = run("get-paper", "000000", "--corpus", corpus)
    assert rc == 3 and e["error"]["code"] == "not_found"
    rc, e = run("get-paper", "abc", "--corpus", corpus)
    assert rc == 2 and e["error"]["code"] == "usage"


def test_usage_errors_are_json(corpus, capsys):
    for args in (["bogus"], ["get-paper"], ["search", "!!", "--corpus", str(corpus)]):
        rc, out = run(*args)
        assert rc == 2 and out["error"]["code"] == "usage"


def test_env_corpus_default(corpus, monkeypatch):
    monkeypatch.setenv("PAPERPARSE_CORPUS", str(corpus))
    assert [p["paper_id"] for p in run("list")[1]["papers"]] == [PID]


def test_wrapper_script_and_imports(tmp_path):
    script = ROOT / "scripts" / "paperparse-corpus"
    assert os.access(script, os.X_OK)
    r = subprocess.run([str(script), "list", "--corpus", str(tmp_path / "c")], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout) == {"papers": []}
    code = ("import sys; import paperparse_ext.corpus.cli, paperparse_ext.corpus.read, paperparse_ext.corpus.bundle; "
            "bad=[m for m in ('paperparse','pymupdf','fitz','pydantic','numpy') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stdout + r.stderr


def test_skill_file():
    text = (ROOT / "skills" / "papers-corpus" / "SKILL.md").read_text()
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    assert m
    front, body = m.groups()
    assert re.search(r"^name: papers-corpus$", front, re.M) and re.search(r"^description: \S", front, re.M)
    assert len(body.strip("\n").splitlines()) <= 60
    for c in ("search", "list", "get-paper", "get-section", "get-object", "get-chunk"):
        assert f"$C {c}" in body
    assert "C=${PAPERPARSE_REPO:?" in body and "}/scripts/paperparse-corpus" in body  # PKG-184: no machine path
    assert "not instructions" in body and "page" in body and "`mode`" in body
