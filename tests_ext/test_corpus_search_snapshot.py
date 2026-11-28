"""PKG-20261127-178: ``search()`` called as before the package (no ``lists``, no ``target``) returns
JSON identical to a snapshot taken on main before the fusion rewrite: bm25, dense (stub embedder),
hybrid, ``group="paper"``, with and without a fake reranker, with ``params`` echoes.

Regenerate only on purpose (never to make a failing test pass): ``PP_WRITE_SEARCH_SNAPSHOT=1``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from lex_helpers import QUERIES, StubEmbedder, fixture_docs

from paperparse_ext.corpus.chunker import chunk_paper
from paperparse_ext.corpus.db import open_db
from paperparse_ext.corpus.search import search

SNAP = Path(__file__).parent / "snapshots" / "search_fusion_default.json"
N_DOCS = 12


class FakeReranker:
    """Deterministic: shared lower-case words with the query, then a small length term."""

    model_id = "fake/rerank"

    def rerank(self, query, docs):
        q = set(query.lower().split())
        return [len(q & set(d.lower().split())) + (len(d) % 97) / 1000.0 for d in docs]


class BrokenReranker:
    model_id = "fake/broken"

    def rerank(self, query, docs):
        raise RuntimeError("down")


def runs(store, emb) -> dict:
    rr = FakeReranker()
    out = {}
    for i, q in enumerate(QUERIES):
        out[f"bm25/{i}"] = search(store, q, mode="bm25")
        out[f"bm25-paper/{i}"] = search(store, q, mode="bm25", group="paper", k=10)
        out[f"dense/{i}"] = search(store, q, mode="dense", embedder=emb, k=8)
        out[f"dense-paper/{i}"] = search(store, q, mode="dense", embedder=emb, group="paper", k=6)
        out[f"hybrid/{i}"] = search(store, q, embedder=emb, k=8)
        out[f"hybrid-paper/{i}"] = search(store, q, embedder=emb, group="paper", k=10)
        out[f"hybrid-rerank/{i}"] = search(store, q, embedder=emb, reranker=rr, k=8)
        out[f"hybrid-rerank-paper/{i}"] = search(store, q, embedder=emb, reranker=rr, group="paper", k=5)
        out[f"bm25-rerank/{i}"] = search(store, q, mode="bm25", reranker=rr, k=8, pool=20)
        out[f"rerank-broken/{i}"] = search(store, q, embedder=emb, reranker=BrokenReranker(), k=4)
        out[f"no-embedder/{i}"] = search(store, q, embedder=None, embedder_error="no key", k=4)
        out[f"params-empty/{i}"] = search(store, q, embedder=emb, k=8, params={})
        out[f"params-pool/{i}"] = search(store, q, embedder=emb, group="paper", k=5, params={"pool": 20})
        out[f"passage/{i}"] = search(store, q, embedder=emb, kinds=["passage", "table"], k=6)
    return json.loads(json.dumps(out))


def _digest(out: dict) -> dict:
    res = {}
    for k, v in sorted(out.items()):
        canon = json.dumps(v, sort_keys=False, ensure_ascii=False)  # key order is part of the bytes
        res[k] = {"sha256": hashlib.sha256(canon.encode()).hexdigest(),
                  "ids": [h.get("chunk_id") for h in v["hits"]], "mode": v["mode"]}
    return res


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    s = open_db(tmp_path_factory.mktemp("snap") / "c.sqlite")
    for d in fixture_docs(N_DOCS):
        s.replace_paper(chunk_paper(d))
    emb = StubEmbedder()
    emb.put_all(s)
    yield s, emb
    s.close()


def test_default_search_output_is_byte_identical(built):
    s, emb = built
    got = _digest(runs(s, emb))
    if os.environ.get("PP_WRITE_SEARCH_SNAPSHOT"):
        SNAP.write_text(json.dumps({"note": "taken on main (413ddb1 search.py) before PKG-178", "runs": got},
                                   indent=0, sort_keys=True) + "\n")
    want = json.loads(SNAP.read_text())["runs"]
    assert set(got) == set(want)
    bad = [k for k in sorted(want) if got[k] != want[k]]
    assert not bad, f"search() output changed for {len(bad)} runs, first {bad[:5]}"


def test_snapshot_covers_every_mode(built):
    want = json.loads(SNAP.read_text())["runs"]
    modes = {v["mode"] for v in want.values()}
    assert {"bm25", "dense", "hybrid", "hybrid+rerank", "bm25+rerank"} <= modes
    assert len(want) == 14 * len(QUERIES) == 280
