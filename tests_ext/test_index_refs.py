"""PKG-20261127-175: S5 refs — shards, catalog edges, idempotence, self-citations, stubs once, the
merge guard, checks and reports, golden bytes; no socket; bundle text untouched."""

from __future__ import annotations

import gzip
import hashlib
import json
import socket
from pathlib import Path

import pytest
from corpus_helpers import make_doc
from index_helpers import chandra, init, run, write_snapshot

from paperparse_ext.index import layout, stage_refs
from paperparse_ext.lit.catalog import open_catalog

N = 30
# Golden bytes of refs/shard-0000.jsonl.gz for ``_thirty``'s index. A change means the shard bytes changed:
# bump REFS_FORMAT (shared code) or it was the refs modules / stage_refs.py (hashed whole); then put the
# new sha256 here.
GOLDEN = {"REFS_FORMAT": 1, "shard": "e473cd59b43df0384fec47486fbfda7d071aeb70312e753caabf06f62ba94b16"}


@pytest.fixture(autouse=True)
def _no_socket(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _sha(i: int) -> str:
    return hashlib.sha256(f"paper-{i}".encode()).hexdigest()


def _aid(i: int) -> str:
    return f"2403.{i:05d}"


def _title(i: int) -> str:
    return f"Synthetic study number {i:02d} of widget dynamics"


def _next(i: int, k: int) -> int:
    return (i + k - 1) % N + 1


REF_TEXTS = [
    lambda i: f"[1] A. Lovelace. {_title(_next(i, 1))}. arXiv:{_aid(_next(i, 1))}, 2024.",
    lambda i: f"[2] A. Lovelace, “{_title(_next(i, 2))},” in *Proc. Widgets*, 2024.",
    lambda i: f"[3] B. Babbage. Engines of difference and analysis. arXiv:1901.0000{i % 3 + 1}, 2019.",
    lambda i: "[4] C. Hopper, “Compilers for everyone and their many friends,” *J. Code*, vol. 1, 1952.",
    lambda i: f"[5] A. Lovelace. {_title(i)}. arXiv:{_aid(i)}, 2024.",  # a self-citation
    lambda i: "[6] Ibid.",  # unparsed
    lambda i: "[7] D. Knuth. The art of programming widgets. In *Comm. ACM*, 1974. doi:10.1145/361604.361612",
]
BODY = "We build on prior work [1] and extend [2, 3]. Others [4–5] disagree. A wrong number [9] is ignored."


def _doc(i: int) -> dict:
    d = make_doc()
    for b in d["blocks"]:
        if b["role"] == "title":
            b["text"] = b["md"] = _title(i)
        if b["role"] == "abstract":
            b["text"] = b["md"] = f"We study widget dynamics, case {i}. They are small."
        if b["id"] == "p000-b005":
            b["text"] = b["md"] = BODY
    d["references"] = [{"id": f"r{k + 1:03d}", "text": f(i), "page": 3, "block_id": f"p003-b{k + 1:03d}"}
                       for k, f in enumerate(REF_TEXTS)]
    return d


def _thirty(tmp_path: Path, name: str = "idx") -> Path:
    root = tmp_path / f"{name}-parsed"
    for i in range(1, N + 1):
        chandra(root, _aid(i), sha_=_sha(i), doc=_doc(i))
    idx = tmp_path / name
    init(idx, root)
    for s in ("inventory", "bundle"):
        assert run("run", s, "--index", idx)[0] == 0
    assert run("run", "meta", "--index", idx, "--snapshot", write_snapshot(idx))[0] == 0
    assert run("run", "identity", "--index", idx)[0] == 0
    return idx


def _parsed_edges(idx: Path) -> list[tuple]:
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        return sorted(tuple(r) for r in cat.conn.execute(
            "SELECT src_work, dst_work, meta FROM edge WHERE source = 'parsed'"))
    finally:
        cat.close()


def _counts(idx: Path) -> dict:
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        return cat.counts()
    finally:
        cat.close()


def _bundle_hashes(idx: Path) -> dict:
    return {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((idx / "papers").glob("*/paper.json"))}


def test_refs_stage_edges_idempotent_and_reports(tmp_path):
    idx = _thirty(tmp_path)
    before_bundles = _bundle_hashes(idx)
    works_before = _counts(idx)["work"]
    rc, out, err = run("run", "refs", "--index", idx)
    assert rc == 0, (out, err)
    # one entry in seven is "Ibid.": the advisory id-or-title check warns, the gate passes, exit 0
    assert out["gate"] == "pass" and out["warnings"] == ["id_or_title_share ≥ 0.9: WARN (value 0.8571)"]
    c = {x["name"]: x for x in out["checks"]}
    assert [x["name"] for x in out["checks"]] == ["id_or_title_share", "title_precision", "error_share",
                                                  "coverage_missing", "edges_mismatch"]
    assert c["id_or_title_share"]["advisory"] and c["title_precision"]["advisory"]
    assert not c["coverage_missing"]["advisory"] and not c["edges_mismatch"]["advisory"]
    n = out["numbers"]
    assert n["papers"] == N and n["entries"] == 7 * N
    assert n["in_corpus"] == 3 * N and n["stub"] == 3 * N and n["unparsed"] == N
    assert n["in_corpus_by"] == {"arxiv": 2 * N, "doi": 0, "title": N}
    assert n["self_citations"] == N
    assert n["edges"] == 5 * N and n["edges_in_corpus"] == 2 * N and n["edges_stub"] == 3 * N
    assert n["stubs_new"] == 5  # three arXiv stubs, one title-only stub, one DOI stub
    assert n["mentions_by_style"]["numeric"] == {"papers": N, "found": 6 * N, "mapped": 5 * N,
                                                 "mapped_share": round(5 / 6, 6)}
    assert n["in_corpus_edges_per_paper"] == {"mean": 2.0, "p50": 2, "p90": 2, "max": 2}
    assert n["precision_check"] == {"n": 2 * N, "resolved": 2 * N, "correct": 2 * N, "precision": 1.0,
                                    "recall": 1.0}
    assert n["coverage_missing"] == 0 and n["edges_mismatch"] == 0
    assert {t["count"] for t in n["top_cited"]} == {2} and len(n["top_cited"]) == 20  # cited by i-1 and i-2
    assert _counts(idx)["work"] == works_before + 5

    # shards: one line per paper, the stage's own line, bundle text untouched
    lines = [json.loads(x) for x in gzip.open(idx / "refs" / "shard-0000.jsonl.gz", "rt", encoding="utf-8")]
    assert len(lines) == N
    one = lines[0]
    assert one["style"] == "numeric" and [e["status"] for e in one["entries"]] == [
        "in_corpus", "in_corpus", "stub", "stub", "in_corpus", "unparsed", "stub"]
    assert [e["n_mentions"] for e in one["entries"]] == [1, 1, 1, 1, 1, 0, 0]
    assert {m["ref_id"] for m in one["mentions"]} == {"r001", "r002", "r003", "r004", "r005"}
    assert _bundle_hashes(idx) == before_bundles

    edges = _parsed_edges(idx)
    assert len(edges) == 5 * N and all(s != d for s, d, _ in edges)
    assert all(json.loads(m) in ({"n_mentions": 1}, {"n_mentions": 0}) for _, _, m in edges)

    # reports
    md = (idx / "reports" / "refs.md").read_text()
    assert "entries with id or title ≥ 0.9: WARN (value 0.857143)" in md and "title-resolution precision ≥ 0.97: ok" in md
    assert "in-corpus edges per paper" in md
    tsv = (idx / "reports" / "refs-sample.tsv").read_text().splitlines()
    assert tsv[0].split("\t")[0] == "citing_arxiv_id" and len(tsv) == 101
    assert (idx / "meta" / "merge-candidates-refs.jsonl").read_text() == ""

    # a second run changes nothing
    rc, out2, err = run("run", "refs", "--index", idx)
    assert rc == 0, (out2, err)
    assert out2["numbers"]["stubs_new"] == 0 and out2["numbers"]["papers_rewritten"] == 0
    assert _parsed_edges(idx) == edges and _counts(idx)["work"] == works_before + 5
    rc, v, _ = run("verify", "--index", idx, "--stage", "refs")
    assert rc == 0 and v["shards_bad"] == [] and v["shards_ok"] == 3


def test_refs_redo_replaces_edges_and_golden(tmp_path):
    idx = _thirty(tmp_path)
    assert run("run", "refs", "--index", idx)[0] == 0
    edges = _parsed_edges(idx)
    # an edge the shards do not imply is removed by the next writer pass
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        src, dst, _ = edges[0]
        other = next(d for s, d, _ in edges if s != src and d != src and (src, d) not in {(a, b) for a, b, _ in edges})
        cat.add_edges([{"src_work": src, "dst_work": other, "source": "parsed", "meta": {"n_mentions": 9}}])
    finally:
        cat.close()
    rc, out, _ = run("run", "refs", "--index", idx)
    assert rc == 0 and out["numbers"]["papers_rewritten"] == 1 and _parsed_edges(idx) == edges
    rc, out, _ = run("run", "refs", "--index", idx, "--redo")
    assert rc == 0 and out["numbers"]["stubs_new"] == 0 and _parsed_edges(idx) == edges
    assert layout.REFS_FORMAT == GOLDEN["REFS_FORMAT"]
    got = hashlib.sha256((idx / "refs" / "shard-0000.jsonl.gz").read_bytes()).hexdigest()
    assert got == GOLDEN["shard"], got
    man = json.loads((idx / "state" / "refs.json").read_text())
    assert "REFS_FORMAT" in json.dumps(stage_refs.STAGE.format_versions())
    assert "created" not in man and "time" not in json.dumps(man["shards"])


def test_refs_needs_identity_and_guard(tmp_path):
    root = tmp_path / "p"
    chandra(root, _aid(1), sha_=_sha(1), doc=_doc(1))
    idx = tmp_path / "i"
    init(idx, root)
    for s in ("inventory", "bundle"):
        assert run("run", s, "--index", idx)[0] == 0
    rc, out, _ = run("run", "refs", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "needs"


def test_stub_merge_guard_keeps_arxiv_ids_apart(tmp_path):
    """An entry with arXiv X and a DOI held by a work with arXiv Y: the DOI is not attached, the pair
    is a merge candidate, and X / Y stay in two works."""
    from paperparse_ext.lit.resolve import upsert

    cat = open_catalog(tmp_path / "catalog.sqlite")
    try:
        y = upsert(cat, {"source": "parsed-ref", "ids": {"arxiv": "1901.00009", "doi": "10.1234/shared"},
                         "title": "Other paper"}, title_match=False).work_id
        stubs = stage_refs._Stubs(cat, set(), {"1901.00008": "Mine"})
        x = stubs.work({"arxiv": "1901.00008", "doi": "10.1234/shared", "title": "Mine", "year": 2019})
        assert x != y and cat.find_ident("doi", "10.1234/shared") == y
        assert cat.idents(x) == {"arxiv": ["1901.00008"]}
        assert list(stubs.pairs.values()) == [{"a": "1901.00008", "b": "1901.00009", "reason": "doi",
                                               "title_a": "Mine", "title_b": "Other paper", "doi": "10.1234/shared"}]
        # a corpus work's DOI that resolve did not accept is not attached to a no-arXiv stub
        stubs2 = stage_refs._Stubs(cat, {y}, {})
        z = stubs2.work({"arxiv": None, "doi": "10.1234/shared", "title": "A third title here", "year": 2001})
        assert z not in (x, y) and stubs2.dropped_ids == 1
        # a title-only stub is reused
        t1 = stubs2.work({"arxiv": None, "doi": None, "title": "Only a title for this one", "year": 1999})
        stubs3 = stage_refs._Stubs(cat, set(), {})
        assert stubs3.work({"arxiv": None, "doi": None, "title": "Only a title for this one", "year": 1999}) == t1
        assert stubs3.reused == 1
        assert stubs3.work({"arxiv": None, "doi": None, "title": "Only a title for this one", "year": 2000}) != t1
    finally:
        cat.close()
