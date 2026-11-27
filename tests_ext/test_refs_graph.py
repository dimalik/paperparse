"""PKG-20261127-175: graph tools on a hand-made 12-node graph, and the ``paperparse-corpus graph`` CLI."""

from __future__ import annotations

import io
import json
import math
import socket
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pytest

from paperparse_ext.refs.graph import Graph, load

# src cites dst (n_mentions). b is the hub (in-degree 6); at the 90th percentile (nearest rank: 3) it is
# a hub, at the default 99.9th (6) nothing is.
EDGES = [("a", "b", 3), ("a", "c", 1), ("a", "d", 2), ("e", "b", 1), ("e", "c", 1), ("f", "b", 1), ("f", "d", 1),
         ("g", "b", 1), ("g", "c", 1), ("h", "b", 1), ("i", "b", 1), ("c", "j", 1), ("j", "k", 1), ("k", "l", 1),
         ("d", "l", 1)]


@pytest.fixture(autouse=True)
def _no_socket(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to open a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def g():
    return Graph.from_edges(EDGES, in_corpus={"b", "c"})


def _ids(rows):
    return [r["work_id"] for r in rows]


def test_related(g):
    assert [(r["work_id"], r["n_mentions"]) for r in g.related("a", "cites")] == [("b", 3), ("d", 2), ("c", 1)]
    assert _ids(g.related("b", "cited-by")) == ["a", "e", "f", "g", "h", "i"]
    assert _ids(g.related("b", "cited-by", limit=2)) == ["a", "e"]
    assert _ids(g.related("a", "cites", in_corpus=True)) == ["b", "c"]
    assert g.related("zzz") == []
    assert len(g.nodes) == 12


def test_path_and_hub_rule(g):
    assert g.path("h", "l", max_hops=3)["paths"] == []
    p = g.path("h", "l", max_hops=4)["paths"]
    assert [x["nodes"] for x in p] == [["h", "b", "a", "d", "l"], ["h", "b", "f", "d", "l"]]
    assert g.path("h", "l", max_hops=4, hub_percentile=90)["paths"] == []  # h's only way is through b
    assert len(g.path("h", "l", max_hops=4, hub_percentile=90, through_hubs=True)["paths"]) == 2
    full = g.path("e", "d")
    assert [x["nodes"] for x in full["paths"]] == [["e", "b", "a", "d"], ["e", "b", "f", "d"], ["e", "c", "a", "d"]]
    cut = g.path("e", "d", hub_percentile=90)
    assert cut["hub_threshold"] == 3 and [x["nodes"] for x in cut["paths"]] == [["e", "c", "a", "d"]]
    assert [e["direction"] for e in cut["paths"][0]["edges"]] == ["cites", "cited-by", "cites"]
    assert len(g.path("e", "d", limit=1)["paths"]) == 1
    assert g.path("b", "h", hub_percentile=90)["paths"][0]["nodes"] == ["b", "h"]  # a hub may be an end point


def test_co_cited_and_coupled(g):
    cc = g.co_cited("b")
    assert _ids(cc) == ["c", "d"]
    assert cc[0]["score"] == round(1 / math.log(5) + 2 / math.log(4), 6) and cc[0]["n_citing"] == 3
    assert cc[1]["score"] == round(1 / math.log(5) + 1 / math.log(4), 6)
    cp = g.coupled("a")
    assert _ids(cp) == ["f", "e", "g", "h", "i"]
    assert cp[0]["score"] == round(1 / math.log(8) + 1 / math.log(4), 6) and cp[0]["n_shared"] == 2
    assert _ids(g.coupled("a", k=2)) == ["f", "e"]


def _dense_ppr(edges, seeds, alpha, iters=50):
    """An independent dense implementation (adjacency matrix power iteration)."""
    nodes = sorted({x for s, d, _ in edges for x in (s, d)})
    ix = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for s, d, _ in edges:
        A[ix[s], ix[d]] = A[ix[d], ix[s]] = 1
    P = A / A.sum(axis=1, keepdims=True)
    v = np.zeros(len(nodes))
    v[[ix[s] for s in seeds]] = 1 / len(seeds)
    r = v.copy()
    for _ in range(iters):
        r = alpha * v + (1 - alpha) * (P.T @ r)
    return sorted(((n, r[ix[n]]) for n in nodes if n not in seeds), key=lambda x: (-round(x[1], 12), x[0]))


def test_ppr_matches_dense_reference(g):
    for seeds, alpha in ((["a"], 0.15), (["j", "h"], 0.3)):
        want = _dense_ppr(EDGES, seeds, alpha)
        got = g.ppr(seeds, k=20, alpha=alpha)
        assert _ids(got) == [n for n, _ in want]
        assert all(abs(x["score"] - s) < 1e-7 for x, (_, s) in zip(got, want))
    assert g.ppr(["a"], k=3)[0]["work_id"] == "b" and "a" not in _ids(g.ppr(["a"]))


def test_expand_scores_caps_damping_and_hops(g):
    one = g.expand(["a"])
    assert _ids(one) == ["d", "c", "b"]
    assert one[0]["score"] == round(1 / math.log(4), 8) and one[0]["direction"] == "cites"
    assert one[0]["via"] == [{"seed": "a", "direction": "cites", "hop": 1}]
    assert _ids(g.expand(["a"], per_seed=2)) == ["d", "b"]  # a's neighbours by n_mentions: b 3, d 2, c 1
    assert _ids(g.expand(["a"], hub_percentile=90)) == ["d", "c"]  # the hub is cut
    # two seeds link the hub: undamped it ranks first; damping 2 pushes it below d
    two = g.expand(["e", "f"], damping=0)
    assert _ids(two) == ["b", "c", "d"] and two[0]["score"] == 2.0 and two[0]["n_seeds"] == 2
    assert _ids(g.expand(["e", "f"], damping=2)) == ["d", "b", "c"]
    # two hops from j: k and c first, then their neighbours weighted by the parents' scores
    h2 = g.expand(["j"], hops=2)
    assert _ids(h2) == ["k", "a", "e", "g", "l", "c"]
    assert h2[1]["score"] == round((1 / math.log(5)) * (1 / math.log(2)), 8) and h2[1]["hop"] == 2
    assert h2[1]["direction"] == "cited-by" and h2[1]["via"] == [{"parent": "c", "direction": "cited-by", "hop": 2}]
    assert _ids(g.expand(["j"], hops=1)) == ["k", "c"]
    with pytest.raises(ValueError):
        g.expand(["a"], per_seed=0)
    with pytest.raises(ValueError):
        g.expand(["a"], hops=3)


def test_stats(g):
    s = g.stats()
    assert (s["nodes"], s["edges"], s["in_corpus_nodes"], s["in_corpus_share"]) == (12, 15, 2, round(2 / 12, 6))
    assert s["indegree"]["max"] == 6 and s["hub_threshold"] == 6 and g.stats(90)["hub_threshold"] == 3


# --- CLI ----------------------------------------------------------------------------------------

def _corpus(tmp_path):
    from paperparse_ext.lit.catalog import open_catalog
    from paperparse_ext.lit.resolve import upsert

    corpus = tmp_path / "corpus"
    cat = open_catalog(corpus / "catalog.sqlite")
    wid = {}
    try:
        for i, n in enumerate("abcdefghijkl"):
            wid[n] = upsert(cat, {"source": "arxiv", "ids": {"arxiv": f"2401.{i + 1:05d}"}, "title": f"Paper {n}",
                                  "year": 2024}).work_id
        for n in "bc":
            cat.add_version(wid[n], kind="local", paper_id=f"{n * 16}", fidelity="chandra", pdf_sha256=n * 64)
        cat.add_edges({"src_work": wid[s], "dst_work": wid[d], "source": "parsed", "meta": {"n_mentions": k}}
                      for s, d, k in EDGES)
    finally:
        cat.close()
    return corpus, wid


def _cli(*args):
    from paperparse_ext.corpus import cli

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main([str(a) for a in args])
    return rc, json.loads(out.getvalue())


def test_cli_each_subcommand_one_json_and_exit_3(tmp_path):
    corpus, wid = _corpus(tmp_path)
    rev = {v: k for k, v in wid.items()}
    rc, o = _cli("graph", "related", "arxiv:2401.00001", "--corpus", corpus)
    assert rc == 0 and [rev[r["work_id"]] for r in o["neighbours"]] == ["b", "d", "c"]
    assert o["neighbours"][0]["have"] == "parsed" and o["neighbours"][0]["in_corpus"] is True
    assert o["neighbours"][0]["title"] == "Paper b" and o["params"]["limit"] == 40
    rc, o = _cli("--corpus", corpus, "graph", "related", "bbbbbbbbbbbbbbbb", "--direction", "cited-by",
                 "--in-corpus")  # paper id prefix; --corpus before the command
    assert rc == 0 and o["neighbours"] == [] and o["work"]["work_id"] == wid["b"]
    rc, o = _cli("graph", "path", "arxiv:2401.00005", "arxiv:2401.00004", "--hub-percentile", "90", "--corpus", corpus)
    assert rc == 0 and [[rev[n] for n in p["nodes"]] for p in o["paths"]] == [["e", "c", "a", "d"]]
    assert o["params"] == {"max_hops": 3, "limit": 5, "through_hubs": False, "hub_percentile": 90.0}
    rc, o = _cli("graph", "co-cited", wid["b"], "-k", "1", "--corpus", corpus)
    assert rc == 0 and [rev[r["work_id"]] for r in o["results"]] == ["c"]
    rc, o = _cli("graph", "coupled", wid["a"], "--corpus", corpus)
    got = [rev[r["work_id"]] for r in o["results"]]  # equal scores are ordered by work id
    assert rc == 0 and got[0] == "f" and set(got[1:3]) == {"e", "g"} and set(got[3:]) == {"h", "i"}
    rc, o = _cli("graph", "ppr", wid["a"], "--corpus", corpus)
    assert rc == 0 and rev[o["results"][0]["work_id"]] == "b" and o["params"]["alpha"] == 0.15
    rc, o = _cli("graph", "expand", wid["e"], wid["f"], "--damping", "0", "--corpus", corpus)
    got = [rev[r["work_id"]] for r in o["results"]]
    assert rc == 0 and got[0] == "b" and set(got[1:]) == {"c", "d"} and o["results"][0]["n_seeds"] == 2
    assert o["params"] == {"hops": 1, "per_seed": 50, "damping": 0.0, "hub_percentile": 99.9, "k": 30}
    rc, o = _cli("graph", "stats", "--corpus", corpus)
    assert rc == 0 and o["stats"]["nodes"] == 12 and o["stats"]["edges"] == 15
    assert (corpus / "graph.npz").is_file()
    for args in (("related", "arxiv:2499.99999"), ("path", wid["a"], "arxiv:2499.99999"), ("co-cited", "w" + "0" * 12),
                 ("coupled", "doi:10.1234/nothing"), ("ppr", "arxiv:2499.99999"), ("expand", "arxiv:2499.99999")):
        rc, o = _cli("graph", *args, "--corpus", corpus)
        assert rc == 3 and o["error"]["code"] == "not_found", args
    rc, o = _cli("graph", "stats", "--corpus", tmp_path / "empty")
    assert rc == 3 and not (tmp_path / "empty" / "catalog.sqlite").exists()
    rc, o = _cli("graph", "expand", wid["a"], "--per-seed", "0", "--corpus", corpus)
    assert rc == 2 and o["error"]["code"] == "usage"
    rc, o = _cli("graph", "related", "not a ref", "--corpus", corpus)
    assert rc == 2


def test_cache_keyed_by_content(tmp_path):
    """PKG-175 review: a meta-only update, a merge, and delete + insert at an equal count all rebuild."""
    from paperparse_ext.lit.catalog import open_catalog
    from paperparse_ext.refs.graph import _edge_key

    corpus, wid = _corpus(tmp_path)
    cat = open_catalog(corpus / "catalog.sqlite")
    try:
        g1 = load(cat)
        assert len(g1.src) == 15 and (corpus / "graph.npz").is_file()
        g2 = load(cat)  # from the cache
        assert g2.nodes == g1.nodes and g2.src.tolist() == g1.src.tolist()
        k = _edge_key(cat)
        # 1. meta only: same pairs, new n_mentions
        cat.add_edges([{"src_work": wid["a"], "dst_work": wid["c"], "source": "parsed", "meta": {"n_mentions": 77}}])
        assert _edge_key(cat) != k
        assert [r["n_mentions"] for r in load(cat).related(wid["a"]) if r["work_id"] == wid["c"]] == [77]
        # 2. delete one edge and insert another: equal count, other content
        k = _edge_key(cat)
        n = cat.conn.execute("SELECT count(*) FROM edge").fetchone()[0]
        with cat.transaction():
            cat.conn.execute("DELETE FROM edge WHERE src_work = ? AND dst_work = ?", (wid["k"], wid["l"]))
            cat.add_edges([{"src_work": wid["l"], "dst_work": wid["k"], "source": "parsed", "meta": {"n_mentions": 1}}])
        assert cat.conn.execute("SELECT count(*) FROM edge").fetchone()[0] == n and _edge_key(cat) != k
        g = load(cat)
        assert [r["work_id"] for r in g.related(wid["l"])] == [wid["k"]] and g.related(wid["k"]) == []
        # 3. a merge re-points edges
        k = _edge_key(cat)
        cat.merge_works(wid["h"], wid["i"])
        assert _edge_key(cat) != k
        g = load(cat)
        assert wid["i"] not in g and [r["work_id"] for r in g.related(wid["h"])] == [wid["b"]]
        assert load(cat).nodes == load(cat, use_cache=False).nodes
    finally:
        cat.close()


def test_graph_commands_do_not_write_the_catalog(tmp_path):
    corpus, wid = _corpus(tmp_path)
    db = corpus / "catalog.sqlite"
    before = db.read_bytes()
    db.chmod(0o444)
    try:
        rc, o = _cli("graph", "stats", "--corpus", corpus)
        assert rc == 0 and o["stats"]["edges"] == 15
        rc, o = _cli("graph", "related", wid["a"], "--corpus", corpus)
        assert rc == 0 and o["neighbours"][0]["in_corpus"] is True and o["work"]["in_corpus"] is False
    finally:
        db.chmod(0o644)
    assert db.read_bytes() == before


def test_locked_catalog_gives_a_clean_json_error(tmp_path, monkeypatch):
    import sqlite3

    from paperparse_ext.refs import tools

    corpus, wid = _corpus(tmp_path)
    monkeypatch.setattr(tools, "BUSY_TIMEOUT_S", 0.1)
    holder = sqlite3.connect(corpus / "catalog.sqlite", isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        rc, o = _cli("graph", "stats", "--corpus", corpus)
        assert rc == 1 and o["error"]["code"] == "catalog_error" and "locked" in o["error"]["message"]
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert _cli("graph", "stats", "--corpus", corpus)[0] == 0
