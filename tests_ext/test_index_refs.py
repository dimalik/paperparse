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
GOLDEN = {"REFS_FORMAT": 1, "shard": "bae457733f4d604e70bdcdda72aa100eb19e587f0594bd534873cfffaf3ddfad"}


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
    assert [x["name"] for x in out["checks"]] == ["id_or_title_share", "title_precision", "false_link_rate",
                                                  "error_share", "coverage_missing", "edges_mismatch",
                                                  "stub_on_corpus_work"]
    assert c["false_link_rate"]["advisory"] and not c["stub_on_corpus_work"]["advisory"]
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
    assert n["coverage_missing"] == 0 and n["edges_mismatch"] == 0 and n["stub_on_corpus_work"] == 0
    assert n["false_link_check"] == {"n": N, "false_links": 0, "rate": 0.0}  # the three Babbage stubs
    assert n["stale_sources_removed"] == 0 and n["edges_reconciled"] == 0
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


def _kept_works(idx: Path) -> dict:
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        return stage_refs._paper_work(cat)
    finally:
        cat.close()


def test_no_stub_edge_targets_a_kept_paper(tmp_path):
    idx = _thirty(tmp_path)
    assert run("run", "refs", "--index", idx)[0] == 0
    kept = set(_kept_works(idx).values())
    stub_dsts = set()
    pw = _kept_works(idx)
    lines = [json.loads(x) for x in gzip.open(idx / "refs" / "shard-0000.jsonl.gz", "rt", encoding="utf-8")]
    corpus_dsts = {pw[e["paper_id"]] for ln in lines for e in ln["entries"] if e["status"] == "in_corpus"}
    for s, d, _ in _parsed_edges(idx):
        if d not in corpus_dsts:
            stub_dsts.add(d)
    assert stub_dsts and not stub_dsts & kept


def test_error_paper_warns_and_loses_its_edges(tmp_path):
    idx = _thirty(tmp_path)
    assert run("run", "refs", "--index", idx)[0] == 0
    pid = sorted(p.parent.name for p in (idx / "papers").glob("*/paper.json"))[0]
    src = _kept_works(idx)[pid]
    assert any(s == src for s, _, _ in _parsed_edges(idx))
    pj = idx / "papers" / pid / "paper.json"
    pj.unlink()  # a hard link into the parse tree: replace, do not write through it
    pj.write_text("{ not json")
    rc, out, _ = run("run", "refs", "--index", idx, "--redo")
    n = out["numbers"]
    assert rc == 0 and out["gate"] == "pass" and n["errors"] == 1 and n["coverage_missing"] == 0
    assert "error_share ≤ 0.005: WARN (value 0.0333)" in out["warnings"]
    assert not any(s == src for s, _, _ in _parsed_edges(idx))
    assert n["stale_sources_removed"] == 1 and n["edges_mismatch"] == 0 and n["papers_without_work"] == 0
    assert len(_parsed_edges(idx)) == n["edges"]


def test_dropped_paper_loses_its_edges(tmp_path):
    import shutil

    idx = _thirty(tmp_path)
    assert run("run", "refs", "--index", idx)[0] == 0
    gone = _kept_works(idx)[_sha(30)[:16]]
    assert any(s == gone for s, _, _ in _parsed_edges(idx))
    shutil.rmtree(tmp_path / "idx-parsed" / f"{_aid(30)}.chandra")
    for s in ("inventory", "bundle"):
        assert run("run", s, "--index", idx, "--redo")[0] == 0
    assert run("run", "meta", "--index", idx, "--snapshot", write_snapshot(idx), "--redo")[0] == 0
    assert run("run", "identity", "--index", idx, "--redo")[0] == 0
    (idx / "graph.npz").write_bytes(b"stale")
    rc, out, err = run("run", "refs", "--index", idx, "--redo")
    n = out["numbers"]
    assert rc == 0, (out, err)
    assert n["kept_rows"] == N - 1 and n["stale_sources_removed"] == 1 and n["edges_mismatch"] == 0
    assert not any(s == gone for s, _, _ in _parsed_edges(idx)) and len(_parsed_edges(idx)) == n["edges"]
    assert n["graph_cache_dropped"] and not (idx / "graph.npz").exists()


def test_review_stub_scenarios(tmp_path):
    """The reviewer's probes: an id-conflicted entry naming a corpus paper's arXiv DOI, and a corpus DOI
    next to a foreign arXiv id, never make a stub on (or a link to) a corpus work."""
    from paperparse_ext.lit.resolve import upsert
    from paperparse_ext.refs import entry, resolve

    cat = open_catalog(tmp_path / "catalog.sqlite")
    try:
        corpus = set()
        for pid, ax, t, d in (("p1", "1706.03762", "Attention Is All You Need", None),
                              ("p2", "2303.18223", "A Survey of Large Language Models", "10.1000/j.x.2023.1")):
            r = upsert(cat, {"source": "arxiv", "ids": {"arxiv": ax, **({"doi": d} if d else {})}, "title": t,
                             "year": 2017, "authors": ["A B"]}, title_match=False)
            cat.add_version(r.work_id, kind="arxiv", label="v1", paper_id=pid, fidelity="chandra-1")
            corpus.add(r.work_id)
        ix = resolve.CorpusIndex([
            {"paper_id": "p1", "arxiv_id": "1706.03762", "found": True, "title": "Attention Is All You Need",
             "year": 2017, "authors": ["Ashish Vaswani"]},
            {"paper_id": "p2", "arxiv_id": "2303.18223", "found": True, "title": "A Survey of Large Language Models",
             "year": 2023, "authors": ["Wayne Xin Zhao"], "doi": "10.1000/j.x.2023.1"}])
        st = stage_refs._Stubs(cat, corpus, {})
        out = []
        for t in ("X Y. Some thing here now. arXiv:2309.99999, arXiv:2310.11111. doi:10.48550/arXiv.1706.03762",
                  "Z. Zed. Stub citing corpus doi. arXiv:2009.00009. doi:10.1000/j.x.2023.1",
                  "Z. Zed. Another with an arXiv DOI mismatch. arXiv:2009.00009. doi:10.48550/arXiv.1706.03762"):
            p = entry.parse(t)
            r = resolve.resolve(p, ix)
            assert r["status"] != "in_corpus", t
            out.append(st.work({**p, **r}) if r["status"] == "stub" else None)
        assert out[0] is None and out[2] is None  # id conflicts: no work
        assert out[1] is not None and out[1] not in corpus and cat.idents(out[1]) == {"arxiv": ["2009.00009"]}
        assert list(st.pairs.values()) == [{"a": "2009.00009", "b": "2303.18223", "reason": "doi",
                                            "title_a": "Stub citing corpus doi",
                                            "title_b": "A Survey of Large Language Models", "doi": "10.1000/j.x.2023.1"}]
        # transitive: X+D1, Y+D2, X+D2 never joins X and Y
        st = stage_refs._Stubs(cat, corpus, {})
        x = st.work({"arxiv": "2001.11111", "doi": "10.5555/d1", "title": "First paper", "year": 2020})
        y = st.work({"arxiv": "2002.22222", "doi": "10.5555/d2", "title": "Other paper", "year": 2020})
        assert st.work({"arxiv": "2001.11111", "doi": "10.5555/d2", "title": "Third", "year": 2020}) == x
        assert x != y and cat.find_ident("doi", "10.5555/d2") == y
        assert st.pairs[("2001.11111", "2002.22222", "doi")]["title_b"] == "Other paper"
        for w in (x, y):
            assert len(cat.idents(w).get("arxiv")) == 1
    finally:
        cat.close()


def test_title_only_reuse_needs_long_key_and_agreeing_author(tmp_path):
    cat = open_catalog(tmp_path / "catalog.sqlite")
    try:
        st = stage_refs._Stubs(cat, set(), {})
        long_t = "A long enough title for reuse across papers"
        a = st.work({"title": long_t, "year": 2001, "authors_head": "smith"})
        assert (cat.get_work(a)["first_author_norm"], cat.get_work(a)["authors"]) == ("smith", [])
        assert st.work({"title": long_t, "year": 2001, "authors_head": "smith"}) == a
        assert st.work({"title": long_t, "year": 2001, "authors_head": None}) == a
        assert st.work({"title": long_t, "year": 2001, "authors_head": "jones"}) != a  # known disagreement
        # a short key: reused globally when the first authors agree; without a head, no stub
        s1 = st.work({"title": "Introduction", "year": 2019, "authors_head": "que"})
        assert st.work({"title": "Introduction", "year": 2019, "authors_head": "que"}) == s1
        assert st.work({"title": "Introduction", "year": 2019, "authors_head": "arr"}) not in (s1, None)
        assert st.work({"title": "Introduction", "year": 2019, "authors_head": None}) is None
        assert st.skipped_no_author == 1 and st.reused_short == 1 and st.reused == 3
    finally:
        cat.close()


def test_many_citers_of_one_title_terminate_with_few_stubs(tmp_path):
    """PKG-175 delta review: a short title cited by 40 papers is one stub; 40 first authors on one long
    title make at most TITLE_ONLY_CAP stubs; every id is a valid work reference; nothing hangs."""
    from paperparse_ext.lit.ids import WORK_ID_RE
    from paperparse_ext.refs import entry, resolve

    cat = open_catalog(tmp_path / "catalog.sqlite")
    try:
        st = stage_refs._Stubs(cat, set(), {})
        p = entry.parse("Y. LeCun, Y. Bengio, and G. Hinton. Deep learning. Nature, 521(7553):436-444, 2015.")
        r = resolve.resolve(p, resolve.CorpusIndex([]))
        ids = [st.work({**p, **r}) for _ in range(40)]
        assert len(set(ids)) == 1 and WORK_ID_RE.fullmatch(ids[0])
        q = entry.parse("A. Vaswani et al. Attention is all you need. In NeurIPS, 2017.")
        many = [st.work({**q, **r, "authors_head": f"head{i}"}) for i in range(40)]
        made = {w for w in many if w}
        assert len(made) == stage_refs.TITLE_ONLY_CAP and st.capped == 40 - stage_refs.TITLE_ONLY_CAP
        assert all(WORK_ID_RE.fullmatch(w) for w in made)
        assert st.work({**q, **r, "authors_head": "head3"}) in made  # an existing one is still reused
    finally:
        cat.close()


def test_new_work_id_is_bounded(tmp_path):
    from paperparse_ext.lit.ids import WORK_ID_RE
    from paperparse_ext.lit.resolve import WorkIdExhausted, new_work_id, upsert

    cat = open_catalog(tmp_path / "catalog.sqlite")
    try:
        got = [upsert(cat, {"source": "x", "ids": {}, "title": "Same", "year": 2000}, title_match=False).work_id
               for _ in range(5)]
        assert len(set(got)) == 5 and all(WORK_ID_RE.fullmatch(w) for w in got)
        assert sorted(len(w) for w in got) == [13, 15, 17, 19, 21]
        with pytest.raises(WorkIdExhausted, match="no free work id"):
            new_work_id(cat, {}, "same", 2000)
    finally:
        cat.close()


def test_precision_not_measured_passes(tmp_path):
    from paperparse_ext.index.stages import Check

    c = stage_refs._measured("title_precision", None, 0, 0.97, ">=")
    assert c.ok and c.advisory and c.line() == "title_precision ≥ 0.97: ok (value not measured (0 entries))"
    assert not stage_refs._measured("title_precision", None, 5, 0.97, ">=").ok
    assert isinstance(c, Check) and not Check("x", "not measured (0 entries)", 0, "==").ok  # blocking: fails
    d = c.as_dict()  # the CLI rebuilds checks from the report: same verdict
    assert Check(d["name"], d["value"], d["threshold"], d["op"], advisory=d["advisory"]).ok
