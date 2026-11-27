"""PKG-20261127-174: incremental adds — delta parts, tombstones, provenance, guards, ``compact``.

Searches are compared with a live-row oracle: the exact top list over the vectors every live record
should have now (recomputed independently from the record texts)."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

import numpy as np
import pytest

from ann_helpers import VecEmbedder, chunk_shards, records, write_db, write_vectors
from embed_helpers import LOCK_VERSION, FakeEndpoint, vec

from paperparse_ext.corpus import cli as corpus_cli
from paperparse_ext.corpus import embed as embed_mod
from paperparse_ext.corpus import vindex
from paperparse_ext.corpus.search import search
from paperparse_ext.corpus.vecstore import VecStore
from paperparse_ext.index.layout import Layout, new_config, write_json_atomic

MODEL = "qwen3-embedding-0.6b"
DIM = 1024
N = 3000
QW = "query words"


def unit(text):
    v = vec(text, DIM)
    return v / np.linalg.norm(v)


class Emb(VecEmbedder):
    model_id = MODEL


def _corpus(root):
    root.mkdir(parents=True)
    write_json_atomic(Layout(root).config, new_config(parsed_roots=[str(root)]))  # an index directory
    recs = records(N)
    s = write_db(root / "corpus.sqlite", recs)
    vecs = np.stack([unit(r["text_embed"]) for r in recs])  # what the (fake) model gives for these texts
    write_vectors(root / "vectors" / MODEL, recs, vecs, shard_rows=1000, model_id=MODEL, provider="local")
    chunk_shards(root, recs, per_shard=1000)  # what the vectors were made from (the row map's source)
    return s, recs, vecs


def _embed(root, *extra):
    out = io.StringIO()
    with redirect_stdout(out):
        rc = corpus_cli.main(["embed", "--corpus", str(root), "--model", MODEL, *extra])
    return rc, json.loads(out.getvalue())


def _live(s) -> dict:
    """The oracle: every current record's chunk id → its expected unit vector (float16-rounded)."""
    out = {}
    for c, t in s.conn.execute("SELECT chunk_id, text_embed FROM chunk"):
        out[c] = unit(t).astype(np.float16).astype(np.float32)
    return out


def _oracle(live: dict, q, k):
    ids = sorted(live)
    m = np.stack([live[c] for c in ids])
    sc = m @ q
    o = sorted(range(len(ids)), key=lambda i: (-float(sc[i]), ids[i]))[:k]
    return [ids[i] for i in o], [float(sc[i]) for i in o]


def _same(out, live, q, k, tol=1e-4):
    want, ws = _oracle(live, q, k)
    got = [h["chunk_id"] for h in out["hits"]]
    gs = [h["score"] for h in out["hits"]]
    assert set(got) == set(want) and np.allclose(sorted(gs), sorted(ws), atol=tol), (got, want)


@pytest.fixture()
def changed(tmp_path, monkeypatch):
    """A corpus whose SQLite gained a paper, changed one record and lost another after the shards
    were written; a fake local endpoint for the 0.6B model."""
    root = tmp_path / "c"
    s, recs, vecs = _corpus(root)
    new = records(20, tag="n")
    write_db(root / "corpus.sqlite", new).close()
    with s.conn:
        s.conn.execute("UPDATE chunk SET text_embed = 'changed five', text_sha256 = ? WHERE chunk_id = ?",
                       ("f" * 64, recs[5]["chunk_id"]))
        s.conn.execute("DELETE FROM chunk WHERE chunk_id = ?", (recs[7]["chunk_id"],))
    fake = FakeEndpoint(DIM)
    monkeypatch.setenv(embed_mod.ENDPOINT_ENV, "http://fake-embed/v1")
    monkeypatch.setattr(embed_mod, "_http_transport", lambda url, body, key, timeout=None: fake(url, body, key))
    yield root, s, recs, new, fake
    s.close()
    vindex.clear_cache()


def test_delta_embed_tombstones_provenance_and_search_before_compact(changed):
    root, s, recs, new, fake = changed
    pytest.importorskip("faiss")
    di = vindex.open_index(root, MODEL, store=s)  # a first stage built before the delta
    vindex.build_first_stage("hnsw", di.shards, vindex.ann_dir(root, MODEL) / "hnsw" / "M32-efc200",
                             {"M": 32, "efConstruction": 200}, seed=1)
    rc, dry = _embed(root, "--dry-run")
    assert rc == 0 and dry["dry_run"] and dry["missing"] == 21 and not fake.embed_calls
    assert dry["tombstone_by_reason"] == {"changed": 1, "deleted": 1}
    rc, out = _embed(root)
    assert rc == 0 and out["stored"] == 21 and out["tombstoned"] == 2 and out["delta"]["name"] == "delta-0001"
    assert out["source"] == "local" and out["cost_usd"] == 0
    assert sorted(fake.texts()) == sorted(["changed five"] + [r["text_embed"] for r in new])
    vs = VecStore(root / "vectors" / MODEL)
    entry = vs.meta()["deltas"][0]
    assert (entry["source"], entry["endpoint"], entry["model"], entry["server_version"]) == (
        "local", "http://fake-embed/v1", "Qwen/Qwen3-Embedding-0.6B", LOCK_VERSION)
    assert vs.rows_total() == N + 21 and vs.meta()["n"] == N and len(vs.tombstones()) == 2
    live = _live(s)
    for fs in ("flat", "hnsw"):
        p = {"first_stage": fs, "ef_search": 512, "rescore": 2000}
        out = search(s, QW, mode="dense", embedder=Emb(unit(new[3]["text_embed"])), k=10, params=p)
        assert out["hits"][0]["chunk_id"] == new[3]["chunk_id"] and out["hits"][0]["score"] > 0.999
        assert out["params"]["dense"]["delta_rows"] == (21 if fs == "hnsw" else 0)
        _same(out, live, unit(new[3]["text_embed"]), 10)
        rep = search(s, QW, mode="dense", embedder=Emb(unit("changed five")), k=3, params=p)  # the replacement
        assert rep["hits"][0]["chunk_id"] == recs[5]["chunk_id"] and rep["hits"][0]["score"] > 0.999
        old = search(s, QW, mode="dense", embedder=Emb(unit(recs[5]["text_embed"])), k=10, params=p)
        assert recs[5]["chunk_id"] not in {h["chunk_id"] for h in old["hits"]}  # the old vector is tombstoned
        gone = search(s, QW, mode="dense", embedder=Emb(unit(recs[7]["text_embed"])), k=10, params=p)
        assert recs[7]["chunk_id"] not in {h["chunk_id"] for h in gone["hits"]}
        _same(gone, live, unit(recs[7]["text_embed"]), 10)
    rc, again = _embed(root)
    assert rc == 0 and again["missing"] == 0 and again["delta"] is None and again["tombstoned"] == 0


def test_a_hosted_fallback_needs_an_explicit_flag(changed, monkeypatch):
    root, *_ = changed
    real = embed_mod.query_embedder

    def hosted(model_id, **kw):
        qe = real(model_id, **kw)
        return embed_mod.QueryEmbedder(qe.embedder, "hosted_fallback", "qwen/qwen3-embedding-4b")

    monkeypatch.setattr(embed_mod, "query_embedder", hosted)
    names = lambda: sorted(p.name for p in (root / "vectors" / MODEL).iterdir() if p.name != "rowmap.npz")  # noqa
    before = names()
    rc, out = _embed(root)
    assert rc == 2 and out["error"]["code"] == "hosted_delta" and "--allow-hosted-delta" in out["error"]["message"]
    assert names() == before
    rc, out = _embed(root, "--allow-hosted-delta")
    assert rc == 0 and out["provenance"]["source"] == "hosted_fallback"
    assert VecStore(root / "vectors" / MODEL).meta()["deltas"][0]["source"] == "hosted_fallback"


def test_mass_tombstoning_needs_an_explicit_flag(changed):
    root, s, recs, _, _ = changed
    with s.conn:
        s.conn.executemany("DELETE FROM chunk WHERE chunk_id = ?", [(r["chunk_id"],) for r in recs[1000:2101]])
    vs = VecStore(root / "vectors" / MODEL)
    meta_before = vs.meta_path.read_bytes()
    rc, out = _embed(root)
    assert rc == 2 and out["error"]["code"] == "mass_tombstone"
    assert out["error"]["tombstone_by_reason"] == {"changed": 1, "deleted": 1102}
    assert out["error"]["mass_tombstone_bound"] == 1000 and vs.meta_path.read_bytes() == meta_before
    rc, out = _embed(root, "--allow-mass-tombstone")
    assert rc == 0 and out["tombstoned"] == 1103


def test_no_endpoint_is_an_error_and_writes_nothing(changed, monkeypatch):
    root, *_ = changed
    monkeypatch.delenv(embed_mod.ENDPOINT_ENV)
    monkeypatch.setattr(embed_mod, "serve_status", lambda *a, **k: [])
    d = root / "vectors" / MODEL
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    rc, out = _embed(root)
    assert rc == 1 and out["error"]["code"] == "no_embedder" and "no local endpoint" in out["error"]["message"]
    after = {p.name: p.read_bytes() for p in d.iterdir()}
    assert {k: v for k, v in after.items() if k != "rowmap.npz"} == {k: v for k, v in before.items() if k != "rowmap.npz"}


def _assoc(root, s, live):
    """Every live row of the set: its vector, id, kind, paper and text hash match the records."""
    vs = VecStore(root / "vectors" / MODEL)
    rm = vindex.load_rowmap(vs)
    sh = vindex.ShardSet(vs)
    tomb = set(vs.tombstones().tolist())
    cur = {c: (p, k, h) for c, p, k, h in s.conn.execute("SELECT chunk_id, paper_id, kind, text_sha256 FROM chunk")}
    seen = set()
    for r in range(rm.n):
        if r in tomb:
            continue
        c = rm.chunk_id(r)
        assert c in cur and c not in seen, c
        seen.add(c)
        p, k, h = cur[c]
        assert rm.papers[rm.paper[r]] == p and rm.kinds[rm.kind[r]] == k and int(rm.sha8[r]) == int(h[:16], 16)
        assert np.allclose(sh.gather(np.array([r]))[0], live[c], atol=1e-3)
    assert seen == set(live)


def test_compact_with_builds_renumbers_and_keeps_every_association(changed):
    from paperparse_ext.index.stage_ann import compact

    root, s, recs, new, _ = changed
    pytest.importorskip("faiss")
    assert _embed(root)[0] == 0  # delta-0001: 21 rows
    di = vindex.open_index(root, MODEL, store=s)
    for t, key, p in (("hnsw", "M32-efc200", {"M": 32, "efConstruction": 200}), ("binary", "sign", {})):
        vindex.build_first_stage(t, di.shards, vindex.ann_dir(root, MODEL) / t / key, p, seed=1)  # cover the delta
    with s.conn:  # second update: delta rows at several positions re-parsed or deleted, a base row too
        for i, r in enumerate((new[0], new[9], new[19])):
            s.conn.execute("UPDATE chunk SET text_embed = ?, text_sha256 = ? WHERE chunk_id = ?",
                           (f"again {i}", f"{i:x}" * 64, r["chunk_id"]))
        s.conn.execute("DELETE FROM chunk WHERE chunk_id = ?", (new[4]["chunk_id"],))
        s.conn.execute("DELETE FROM chunk WHERE chunk_id = ?", (recs[2]["chunk_id"],))
    rc, out = _embed(root)
    assert rc == 0 and out["stored"] == 3 and out["tombstoned"] == 5
    live = _live(s)
    probes = [unit(t) for t in ("again 1", new[5]["text_embed"], recs[1]["text_embed"], recs[2500]["text_embed"])]
    for q in probes:
        _same(search(s, QW, mode="dense", embedder=Emb(q), k=10, params={"first_stage": "flat"}), live, q, 10)
    res = compact(root, MODEL, record_queries=50)
    assert res["folded_rows"] == 24 - 4 and res["dropped_rows"] == 4 and res["delta_rows_after"] == 0
    acts = {b["type"]: b for b in res["builds"]}
    assert acts["hnsw"]["action"] == "rebuilt" and acts["binary"]["action"] == "rebuilt"  # coverage changed
    for b in acts.values():
        assert b["n"] == N + 20 and 0.0 <= b["recall_at_10"] <= 1.0 and 0.0 <= b["recall_at_100"] <= 1.0
    vs = VecStore(root / "vectors" / MODEL)
    m = vs.meta()
    assert "deltas" not in m and [e["name"] for e in m["extra"]] == ["extra-0001"] and m["extra"][0]["n"] == 20
    assert not list(vs.dir.glob("delta-*")) and vs.tombstones().max() < N  # only base tombstones remain
    vindex.clear_cache()
    _assoc(root, s, live)
    for fs in ("flat", "hnsw", "binary"):
        for q in probes:
            out = search(s, QW, mode="dense", embedder=Emb(q), k=10,
                         params={"first_stage": fs, "ef_search": 512, "rescore": 3000})
            _same(out, live, q, 10)
            assert out["params"]["dense"]["delta_rows"] == 0
    top = json.loads((vindex.ann_dir(root, MODEL) / "meta.json").read_text())
    assert top["rows"] == N + 20 and top["gate"]["g_ann"] in ("ok", "fail") and set(top["tuned"]) == {
        "hnsw/M32-efc200", "binary/sign"}


@pytest.mark.parametrize("tomb_delta", [False, True])
def test_compact_after_a_build_that_covered_the_delta(changed, tomb_delta):
    from paperparse_ext.index.stage_ann import compact

    root, s, recs, new, _ = changed
    pytest.importorskip("faiss")
    assert _embed(root)[0] == 0
    di = vindex.open_index(root, MODEL, store=s)
    vindex.build_first_stage("binary", di.shards, vindex.ann_dir(root, MODEL) / "binary" / "sign", {}, seed=1)
    if tomb_delta:
        with s.conn:
            s.conn.execute("DELETE FROM chunk WHERE chunk_id = ?", (new[2]["chunk_id"],))
        assert _embed(root)[1]["tombstoned"] == 1
    res = compact(root, MODEL, record_queries=30)
    b = res["builds"][0]
    assert b["action"] == "rebuilt" and b["n"] == N + 21 - int(tomb_delta)  # never "current" on another numbering
    vindex.clear_cache()
    di = vindex.open_index(root, MODEL, prefer="binary", store=s)
    assert di.kind == "binary" and di.first.covered == N + 21 - int(tomb_delta)
    live = _live(s)
    q = unit(new[3]["text_embed"])
    _same(search(s, QW, mode="dense", embedder=Emb(q), k=10, params={"first_stage": "binary", "rescore": 3000}),
          live, q, 10)


def test_compact_without_builds_drops_tombstoned_delta_rows(changed):
    from paperparse_ext.index.stage_ann import compact

    root, s, recs, new, _ = changed
    assert _embed(root)[0] == 0
    with s.conn:
        s.conn.execute("UPDATE chunk SET text_embed = 'twice', text_sha256 = ? WHERE chunk_id = ?",
                       ("e" * 64, new[0]["chunk_id"]))
    rc, out = _embed(root)
    assert rc == 0 and out["stored"] == 1 and out["tombstoned"] == 1 and out["delta"]["name"] == "delta-0002"
    res = compact(root, MODEL)
    assert res["folded_rows"] == 21 and res["dropped_rows"] == 1 and res["builds"] == []
    vs = VecStore(root / "vectors" / MODEL)
    assert vs.rows_total() == N + 21 and vs.tombstones().max() < N
    _assoc(root, s, _live(s))
    hit = search(s, QW, mode="dense", embedder=Emb(unit("twice")), k=1)["hits"][0]
    assert hit["chunk_id"] == new[0]["chunk_id"] and hit["score"] > 0.999
