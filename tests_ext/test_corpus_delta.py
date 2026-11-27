"""PKG-20261127-174: incremental adds — delta parts, tombstones, ``compact``."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

import numpy as np
import pytest

from ann_helpers import VecEmbedder, chunk_shards, records, write_db, write_vectors
from embed_helpers import FakeEndpoint, vec

from paperparse_ext.corpus import cli as corpus_cli
from paperparse_ext.corpus import embed as embed_mod
from paperparse_ext.corpus import vindex
from paperparse_ext.corpus.search import search
from paperparse_ext.corpus.vecstore import VecStore
from paperparse_ext.index.layout import Layout, new_config, write_json_atomic

MODEL = "qwen3-embedding-0.6b"
DIM = 1024
N = 3000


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
    write_vectors(root / "vectors" / MODEL, recs, vecs, shard_rows=1000, model_id=MODEL)
    chunk_shards(root, recs, per_shard=1000)  # what the vectors were made from (the row map's source)
    return s, recs, vecs


def _embed(root, *extra):
    out = io.StringIO()
    with redirect_stdout(out):
        rc = corpus_cli.main(["embed", "--corpus", str(root), "--model", MODEL, *extra])
    return rc, json.loads(out.getvalue())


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


def test_delta_embed_tombstones_and_search_before_compact(changed):
    root, s, recs, new, fake = changed
    pytest.importorskip("faiss")
    di = vindex.open_index(root, MODEL, store=s)  # a first stage built before the delta
    vindex.build_first_stage("hnsw", di.shards, vindex.ann_dir(root, MODEL) / "hnsw" / "M32-efc200",
                             {"M": 32, "efConstruction": 200}, seed=1)
    rc, dry = _embed(root, "--dry-run")
    assert rc == 0 and dry["dry_run"] and dry["missing"] == 21 and dry["tombstone"] == 2 and not fake.embed_calls
    rc, out = _embed(root)
    assert rc == 0 and out["stored"] == 21 and out["tombstoned"] == 2 and out["delta"]["name"] == "delta-0001"
    assert out["source"].startswith("local") and out["cost_usd"] == 0
    assert sorted(fake.texts()) == sorted(["changed five"] + [r["text_embed"] for r in new])
    vs = VecStore(root / "vectors" / MODEL)
    assert vs.rows_total() == N + 21 and vs.meta()["n"] == N and len(vs.tombstones()) == 2
    for fs in ("flat", "hnsw"):
        out = search(s, "query", mode="dense", embedder=Emb(unit(new[3]["text_embed"])), k=5, params={"first_stage": fs})
        assert out["hits"][0]["chunk_id"] == new[3]["chunk_id"] and out["hits"][0]["score"] > 0.999
        assert out["params"]["dense"]["delta_rows"] == (21 if fs == "hnsw" else 0)
        gone = search(s, "query", mode="dense", embedder=Emb(unit(recs[7]["text_embed"])), k=25, params={"first_stage": fs})
        assert recs[7]["chunk_id"] not in {h["chunk_id"] for h in gone["hits"]}  # deleted: tombstoned
        old = search(s, "query", mode="dense", embedder=Emb(unit(recs[5]["text_embed"])), k=25, params={"first_stage": fs})
        assert all(h["score"] < 0.5 for h in old["hits"] if h["chunk_id"] == recs[5]["chunk_id"])  # only the new text
    rc, again = _embed(root)
    assert rc == 0 and again["missing"] == 0 and again["delta"] is None and again["tombstoned"] == 0


def test_compact_leaves_results_unchanged_and_empties_the_delta(changed):
    from paperparse_ext.index.stage_ann import compact

    root, s, recs, new, _ = changed
    pytest.importorskip("faiss")
    di = vindex.open_index(root, MODEL, store=s)
    vindex.build_first_stage("binary", di.shards, vindex.ann_dir(root, MODEL) / "binary" / "sign", {}, seed=1)
    assert _embed(root)[0] == 0
    queries = [unit(new[i]["text_embed"]) for i in (0, 9)] + [unit(recs[i]["text_embed"]) for i in (1, 5, 7, 2500)]

    def results():
        out = []
        for fs in ("flat", "binary"):
            for q in queries:
                o = search(s, "query", mode="dense", embedder=Emb(q), k=10, params={"first_stage": fs, "rescore": 5000})
                out.append([(h["chunk_id"], round(h["score"], 4)) for h in o["hits"]])
        return out

    before = results()
    res = compact(root, MODEL, record_queries=50)
    assert res["folded_rows"] == 21 and res["dropped_rows"] == 0 and res["delta_rows_after"] == 0
    assert res["builds"] == [{"type": "binary", "key": "sign", "action": "added", "n": N + 21,
                              "recall_at_10": res["builds"][0]["recall_at_10"],
                              "recall_at_100": res["builds"][0]["recall_at_100"]}]
    vs = VecStore(root / "vectors" / MODEL)
    m = vs.meta()
    assert "deltas" not in m and [e["name"] for e in m["extra"]] == ["extra-0001"] and m["n"] == N
    assert not list(vs.dir.glob("delta-*")) and vs.rows_total() == N + 21 and len(vs.tombstones()) == 2
    assert results() == before
    out = search(s, "query", mode="dense", embedder=Emb(queries[0]), k=3, params={"first_stage": "binary"})
    assert out["params"]["dense"]["delta_rows"] == 0  # everything is in the index now


def test_compact_drops_tombstoned_delta_rows(changed):
    from paperparse_ext.index.stage_ann import compact

    root, s, recs, new, _ = changed
    assert _embed(root)[0] == 0
    with s.conn:  # a delta record re-parsed again: its delta row is tombstoned by the next embed
        s.conn.execute("UPDATE chunk SET text_embed = 'twice', text_sha256 = ? WHERE chunk_id = ?",
                       ("e" * 64, new[0]["chunk_id"]))
    rc, out = _embed(root)
    assert rc == 0 and out["stored"] == 1 and out["tombstoned"] == 1 and out["delta"]["name"] == "delta-0002"
    res = compact(root, MODEL)
    assert res["folded_rows"] == 21 and res["dropped_rows"] == 1 and res["builds"] == []
    vs = VecStore(root / "vectors" / MODEL)
    assert vs.rows_total() == N + 21 and vs.tombstones().max() < N
    rm = vindex.load_rowmap(vs)  # rewritten by compact: matches the parts without a record source
    assert rm.n == N + 21
    assert sorted(rm.chunk_id(i) for i in range(N, N + 21)) == sorted([recs[5]["chunk_id"]] + [r["chunk_id"] for r in new])
    hit = search(s, "query", mode="dense", embedder=Emb(unit("twice")), k=1)["hits"][0]
    assert hit["chunk_id"] == new[0]["chunk_id"] and hit["score"] > 0.999


def test_no_endpoint_is_an_error_and_writes_nothing(changed, monkeypatch):
    root, *_ = changed
    monkeypatch.delenv(embed_mod.ENDPOINT_ENV)
    monkeypatch.setattr(embed_mod, "serve_status", lambda *a, **k: [])
    rc, out = _embed(root)
    assert rc == 1 and out["error"]["code"] == "no_embedder" and "no local endpoint" in out["error"]["message"]
    assert "deltas" not in VecStore(root / "vectors" / MODEL).meta()
