"""PKG-20261127-171: S4 identity — catalog works and versions, idempotence, ``lit show``, the parse-quality
proxy (title similarity, abstract F1), its gate and report, determinism and golden bytes. No socket."""

from __future__ import annotations

import hashlib
import io
import json
import socket
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest
from corpus_helpers import make_doc
from index_helpers import chandra, init, run, sha, write_snapshot

from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.index import layout, stage_identity, stages
from paperparse_ext.index import textmatch as tm
from paperparse_ext.lit.catalog import open_catalog

FIX = Path(__file__).parent / "index_fixtures"
SNAPSHOT = FIX / "arxiv-snapshot-sample.jsonl"

# Golden bytes of meta/quality.jsonl and of the catalog shard digest for ``_five``'s index. A change means
# the output bytes changed: bump QUALITY_FORMAT (index/textmatch.py) / CATALOG_FORMAT (lit catalog rules)
# or it was stage_identity.py's own code (hashed whole); then put the new sha256 here.
GOLDEN = {"QUALITY_FORMAT": 1, "CATALOG_FORMAT": 1,
          "quality": "f118c2904818da3f3d5053574728d9d31d9f4d4ab99bd2e6daa387a694f81a8b",
          "catalog": "9c0b2f379aa35e202072aa693212162d0f82bac6e473f9f42ecb114384607a61"}


@pytest.fixture(autouse=True)
def _no_socket(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _doc(title: str, abstract: str, stamp: str | None = None) -> dict:
    d = make_doc()
    for b in d["blocks"]:
        if b["role"] == "title":
            b["text"] = b["md"] = title
        if b["role"] == "abstract":
            b["text"] = b["md"] = abstract
    if stamp:
        d["blocks"].append({"id": "p000-b099", "page": 0, "role": "page_header", "order": None,
                            "text": f"arXiv:{stamp} [cs.CL] 1 Jan 2025", "md": ""})
    return d


FIVE = [  # (stem, sha letter, parsed title, parsed abstract)
    ("2401.00001", "1", "Widgets at Scale", "We study widgets at scale and find they are small."),
    ("2401.00002v2", "2", "Gadgets: a $\\mathcal{O}(n)$ Survey", "Gadgets are surveyed in linear time."),
    ("hep-th_9901001", "3", "Strings and Things", "Strings are things and things are strings."),
    ("2401.00004", "4", "Sprockets for Everyone", "Sprockets help everyone with everything."),
    ("2401.00005", "5", "Cogs in the Machine", "Cogs turn in machines of every size."),
]


def _five(tmp_path: Path, name: str = "idx", *, snap_edit=None, gates=None, docs=None) -> Path:
    root = tmp_path / f"{name}-parsed"
    for stem, c, title, abstract in FIVE:
        chandra(root, stem, sha_=sha(c), doc=(docs or {}).get(stem) or _doc(title, abstract))
    idx = tmp_path / name
    init(idx, root)
    if gates:
        cfg = json.loads((idx / "index.json").read_text())
        cfg["gates"] = gates
        (idx / "index.json").write_text(json.dumps(cfg))
    for s in ("inventory", "bundle"):
        assert run("run", s, "--index", idx)[0] == 0
    snap = write_snapshot(idx)
    rows = [json.loads(x) for x in snap.read_text().splitlines()]
    for r in rows:  # arXiv's own form: other case and punctuation, a DOI on one paper
        r["title"] = r["title"].upper() + "."
        if r["id"] == "2401.00004":
            r["doi"] = "10.1234/Sprockets.2024"
            r["journal-ref"] = "J. Sprockets 1 (2024) 1-10"
    if snap_edit:
        rows = snap_edit(rows)
    snap.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rc, out, err = run("run", "meta", "--index", idx, "--snapshot", snap)
    assert rc in (0, 1), (out, err)
    return idx


def _counts(idx: Path) -> dict:
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        return cat.counts()
    finally:
        cat.close()


def _quality(idx: Path) -> list[dict]:
    return [json.loads(x) for x in (idx / "meta" / "quality.jsonl").read_text().splitlines()]


def _lit(*args) -> tuple[int, dict]:
    from paperparse_ext.lit import cli

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(out.getvalue())


# --- textmatch ----------------------------------------------------------------------------------

def test_title_sim_and_abstract_f1():
    assert tm.title_sim("Attention is all you need: a $\\mathcal{O}(n)$ study",
                        "ATTENTION IS ALL YOU NEED -- A O(N) STUDY") == 1.0
    assert tm.title_sim("Müller's “Widgets”, Revisited", "Muller s widgets revisited") == 1.0
    assert tm.title_sim('M\\"uller widgets', "Müller widgets") == 1.0
    assert tm.title_sim("Deep Residual Learning for Image Recognition",
                        "Observation of a new particle in the search for the Higgs boson") < 0.5
    assert tm.title_sim("", "anything") == 0.0
    assert tm.abstract_f1("", "We study widgets.") == 0.0
    assert tm.abstract_f1("We study widgets.", "We study widgets.") == 1.0
    # parsed: a a b c (4), reference: a b b d e (5); common = a, b = 2 → P 0.5, R 0.4, F1 = 0.4444
    assert tm.abstract_f1("a a b c", "a b b d e") == 0.4444


def test_parsed_title_abstract_equals_chunk_paper():
    d = make_doc()
    p = chunk_paper(d)["paper"]
    assert tm.parsed_title_abstract(d) == (p["title"], p["abstract"])
    # no abstract role: paragraphs under an "Abstract" heading
    d = make_doc()
    for b in d["blocks"]:
        if b["role"] == "abstract":
            b["role"] = "paragraph"
            d["blocks"].insert(d["blocks"].index(b), {**b, "id": "p000-b090", "role": "heading", "text": "Abstract",
                                                      "md": "Abstract", "level": 2, "order": b["order"]})
            break
    for i, b in enumerate(x for x in d["blocks"] if x["order"] is not None):
        b["order"] = i
    p = chunk_paper(d)["paper"]
    assert p["abstract"] and tm.parsed_title_abstract(d) == (p["title"], p["abstract"])


# --- the stage ----------------------------------------------------------------------------------

def test_identity_creates_works_and_versions_idempotently(tmp_path):
    idx = _five(tmp_path)
    rc, out, err = run("run", "identity", "--index", idx)
    assert rc == 0, (out, err)
    n = out["numbers"]
    assert n["works_new"] == 5 and n["versions_added"] == 5 and n["works_total"] == 5 and n["coverage_missing"] == 0
    c = _counts(idx)
    assert c["work"] == 5 and c["version"] == 5
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        inv = [json.loads(x) for x in (idx / "inventory.jsonl").read_text().splitlines()]
        for r in inv:
            wid = cat.find_ident("arxiv", r["arxiv_id"])
            assert wid and cat.find_ident("sha256", r["source_sha256"]) == wid
            vs = cat.versions(wid)
            assert len(vs) == 1 and vs[0]["paper_id"] == r["paper_id"] and vs[0]["kind"] == "local"
            assert vs[0]["label"] == r["version"] and vs[0]["fidelity"] == "chandra" and vs[0]["fetched_at"] is None
        w = cat.get_work(cat.find_ident("arxiv", "2401.00004"))
        assert w["venue"] == "J. Sprockets 1 (2024) 1-10" and w["authors"] == ["Ada Lovelace"] and w["year"] == 2024
        assert "10.1234/sprockets.2024" in cat.idents(w["work_id"])["doi"]
    finally:
        cat.close()
    before = _counts(idx)
    rc, out, _ = run("run", "identity", "--index", idx)
    assert rc == 0 and out["numbers"]["works_new"] == 0 and out["numbers"]["versions_added"] == 0
    assert _counts(idx) == before
    rc, shown = _lit("show", "arxiv:hep-th/9901001", "--corpus", idx)
    assert rc == 0 and shown["work"]["title"] == "STRINGS AND THINGS."
    assert shown["work"]["ids"]["arxiv"] == ["hep-th/9901001"]
    assert shown["versions"][0]["paper_id"] == sha("3")[:16]
    rc, v, _ = run("verify", "--stage", "identity", "--index", idx)
    assert rc == 0 and v["shards_ok"] == 2


def test_quality_proxy_values_and_report(tmp_path):
    idx = _five(tmp_path)
    rc, out, _ = run("run", "identity", "--index", idx)
    assert rc == 0
    q = _quality(idx)
    assert [r["paper_id"] for r in q] == sorted(r["paper_id"] for r in q) and len(q) == 5
    assert all(r["title_sim"] == 1.0 and r["abstract_f1"] == 1.0 for r in q)
    assert set(q[0]) == {"paper_id", "arxiv_id", "title_sim", "abstract_f1", "parsed_title", "n_abstract_tokens"}
    assert {r["arxiv_id"]: r["parsed_title"] for r in q}["2401.00002"] == "Gadgets: a $\\mathcal{O}(n)$ Survey"
    n = out["numbers"]
    assert n["title_sim_share"] == 1.0 and n["abstract_f1_share"] == 1.0
    assert n["title_sim_hist"]["0.9-1.0"] == 5 and sum(n["abstract_f1_hist"].values()) == 5
    md = (idx / "reports" / "identity.md").read_text()
    assert "title_sim ≥ 0.9 share ≥ 0.97: ok" in md and "abstract_f1 ≥ 0.8 share ≥ 0.9: ok" in md
    assert "title_sim_share ≥ 0.97: ok" in md and "coverage_missing = 0: ok" in md
    assert out["params"]["title_sim_min"] == 0.9 and out["params"]["abstract_f1_min"] == 0.8


def test_bad_titles_fail_the_gate_and_are_listed(tmp_path):
    def wrong(rows):
        for r in rows:
            if r["id"] in ("2401.00001", "2401.00005"):
                r["title"] = "A Completely Unrelated Paper About Oceans"
                r["abstract"] = "Oceans are deep."
        return rows

    stamped = {"2401.00005": _doc("Cogs in the Machine", "Cogs turn in machines of every size.", stamp="2501.00009")}
    idx = _five(tmp_path, snap_edit=wrong, docs=stamped, gates={"stamp_mismatch_share": 0.5})
    inv = {json.loads(x)["arxiv_id"]: json.loads(x) for x in (idx / "inventory.jsonl").read_text().splitlines()}
    assert inv["2401.00005"]["status"] == "stamp_mismatch"
    rc, out, _ = run("run", "identity", "--index", idx)
    assert rc == 1 and out["gate"] == "fail"
    n = out["numbers"]
    assert n["title_sim_share"] == 0.6 and n["abstract_f1_share"] == 0.6 and n["stamp_mismatch_low_title"] == 1
    md = (idx / "reports" / "identity.md").read_text()
    assert "title_sim ≥ 0.9 share ≥ 0.97: FAIL" in md and "A Completely Unrelated Paper About Oceans" in md
    assert md.index("Widgets at Scale") < md.index("Strings and Things")  # worst first
    assert "does not stop the build" in out["next"] and "continue with scripts/paperparse-index run" in out["next"]
    assert ("--force" in out["next"]) == ("identity" in stages.ancestors(out["next"].split(" run ")[-1].split()[0]))
    assert n["coverage_missing"] == 0


def test_title_sim_min_knob_moves_the_share(tmp_path):
    def near(rows):
        for r in rows:
            if r["id"] == "2401.00001":
                r["title"] = "Widgets at Scales"
        return rows

    a = _five(tmp_path, "a", snap_edit=near)
    b = _five(tmp_path, "b", snap_edit=near, gates={"title_sim_min": 0.99})
    sim = {r["arxiv_id"]: r["title_sim"] for r in (run("run", "identity", "--index", a), _quality(a))[1]}
    assert 0.9 <= sim["2401.00001"] < 0.99
    out_a = json.loads((a / "reports" / "identity.json").read_text())
    rc, out_b, _ = run("run", "identity", "--index", b)
    assert out_a["numbers"]["title_sim_share"] == 1.0 and out_b["numbers"]["title_sim_share"] == 0.8
    assert out_b["params"]["title_sim_min"] == 0.99 and rc == 1


def test_not_found_papers_get_a_work_from_the_parsed_title(tmp_path):
    def drop(rows):
        return [r for r in rows if r["id"] != "2401.00004"]

    idx = _five(tmp_path, snap_edit=drop, gates={"found_share": 0.5})
    rc, out, _ = run("run", "identity", "--index", idx)
    assert rc == 0 and out["numbers"]["found"] == 4 and _counts(idx)["work"] == 5
    q = {r["arxiv_id"]: r for r in _quality(idx)}
    assert q["2401.00004"]["title_sim"] is None and q["2401.00004"]["abstract_f1"] is None
    cat = open_catalog(idx / "catalog.sqlite")
    try:
        w = cat.get_work(cat.find_ident("arxiv", "2401.00004"))
        assert w["title"] == "Sprockets for Everyone" and set(cat.idents(w["work_id"])) == {"arxiv", "sha256"}
    finally:
        cat.close()


def test_meta_must_be_current_and_catalog_tampering_is_seen(tmp_path, monkeypatch):
    idx = _five(tmp_path)
    assert run("run", "identity", "--index", idx)[0] == 0
    cat = open_catalog(idx / "catalog.sqlite")
    cat.conn.execute("DELETE FROM version WHERE paper_id = ?", (sha("1")[:16],))
    cat.close()
    rc, v, _ = run("verify", "--stage", "identity", "--index", idx)
    assert rc == 1 and [b["shard"] for b in v["shards_bad"]] == ["catalog.sqlite"]
    rc, out, _ = run("run", "identity", "--index", idx)  # rerun repairs: the version is added again
    assert rc == 0 and out["numbers"]["versions_added"] == 1 and _counts(idx)["version"] == 5
    assert run("verify", "--stage", "identity", "--index", idx)[0] == 0
    monkeypatch.setattr(layout, "ARXIV_META_FORMAT", layout.ARXIV_META_FORMAT + 1)  # meta is out of date
    rc, out, _ = run("run", "identity", "--index", idx)
    assert rc == 2 and out["error"]["code"] == "stale" and out["error"]["stale"] == "meta"


def test_two_runs_byte_identical_and_golden(tmp_path):
    a, b = _five(tmp_path, "a"), _five(tmp_path, "b")
    for idx, w in ((a, "1"), (b, "3")):
        assert run("run", "identity", "--index", idx, "--workers", w)[0] == 0
    rel = "meta/quality.jsonl"
    assert (a / rel).read_bytes() == (b / rel).read_bytes()
    ma, mb = (json.loads((x / "state" / "identity.json").read_text())["shards"] for x in (a, b))
    assert ma == mb
    assert (layout.QUALITY_FORMAT, layout.CATALOG_FORMAT) == (GOLDEN["QUALITY_FORMAT"], GOLDEN["CATALOG_FORMAT"]), \
        "QUALITY_FORMAT / CATALOG_FORMAT was bumped: update GOLDEN's sha256 values and its format numbers"
    got = hashlib.sha256((a / rel).read_bytes()).hexdigest()
    assert got == GOLDEN["quality"], (f"output bytes changed: bump QUALITY_FORMAT or the stage's own code "
                                      f"(stage_identity.py); then update GOLDEN['quality'] to {got}")
    got = ma[stage_identity.CATALOG_SHARD]["sha256"]
    assert got == GOLDEN["catalog"], (f"output bytes changed: bump CATALOG_FORMAT or the stage's own code "
                                      f"(stage_identity.py); then update GOLDEN['catalog'] to {got}")


def test_fixture_snapshot_through_both_stages(tmp_path):
    """The three public fixture papers end to end: --snapshot, then identity (titles parsed = arXiv's)."""
    root = tmp_path / "parsed"
    snap = {json.loads(x)["id"]: json.loads(x) for x in SNAPSHOT.read_text().splitlines()}
    for stem, c, aid in (("hep-th_9711200", "1", "hep-th/9711200"), ("1512.03385v1", "2", "1512.03385"),
                         ("1207.7214", "3", "1207.7214")):
        chandra(root, stem, sha_=sha(c), doc=_doc(snap[aid]["title"], snap[aid]["abstract"]))
    idx = tmp_path / "idx"
    init(idx, root)
    for s in ("inventory", "bundle"):
        assert run("run", s, "--index", idx)[0] == 0
    assert run("run", "meta", "--index", idx, "--snapshot", SNAPSHOT)[0] == 0
    rc, out, _ = run("run", "identity", "--index", idx)
    assert rc == 0 and out["numbers"]["title_sim_share"] == 1.0
    rc, shown = _lit("show", "doi:10.1016/j.physletb.2012.08.020", "--corpus", idx)
    assert rc == 0 and shown["work"]["venue"] == "Phys.Lett. B716 (2012) 1-29"
