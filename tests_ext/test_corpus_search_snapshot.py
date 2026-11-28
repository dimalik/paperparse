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


def runs(store, emb, knob: dict | None = None) -> dict:
    """Every snapshot arm; ``knob``: params merged into every call (a fusion knob at its default value
    sends the call down the list path, which must give the same ids)."""
    rr = FakeReranker()
    out = {}

    def kw(params=None):
        if knob is None:
            return {} if params is None else {"params": params}
        return {"params": {**(params or {}), **knob}}

    for i, q in enumerate(QUERIES):
        out[f"bm25/{i}"] = search(store, q, mode="bm25", **kw())
        out[f"bm25-paper/{i}"] = search(store, q, mode="bm25", group="paper", k=10, **kw())
        out[f"dense/{i}"] = search(store, q, mode="dense", embedder=emb, k=8, **kw())
        out[f"dense-paper/{i}"] = search(store, q, mode="dense", embedder=emb, group="paper", k=6, **kw())
        out[f"hybrid/{i}"] = search(store, q, embedder=emb, k=8, **kw())
        out[f"hybrid-paper/{i}"] = search(store, q, embedder=emb, group="paper", k=10, **kw())
        out[f"hybrid-rerank/{i}"] = search(store, q, embedder=emb, reranker=rr, k=8, **kw())
        out[f"hybrid-rerank-paper/{i}"] = search(store, q, embedder=emb, reranker=rr, group="paper", k=5, **kw())
        out[f"bm25-rerank/{i}"] = search(store, q, mode="bm25", reranker=rr, k=8, pool=20, **kw())
        out[f"rerank-broken/{i}"] = search(store, q, embedder=emb, reranker=BrokenReranker(), k=4, **kw())
        out[f"no-embedder/{i}"] = search(store, q, embedder=None, embedder_error="no key", k=4, **kw())
        out[f"params-empty/{i}"] = search(store, q, embedder=emb, k=8, **kw({}))
        out[f"params-pool/{i}"] = search(store, q, embedder=emb, group="paper", k=5, **kw({"pool": 20}))
        out[f"passage/{i}"] = search(store, q, embedder=emb, kinds=["passage", "table"], k=6, **kw())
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


def _without_fused_score(out: dict) -> dict:
    """PKG-179 (C-rule): a reranked search adds ``fused_score`` beside ``score`` on every hit; every other
    byte stays as in the snapshot. Checked here, then removed before the comparison."""
    for name, v in out.items():
        reranked = "+rerank" in v["mode"]
        assert all(("fused_score" in h) == reranked for h in v["hits"]), name
        for h in v["hits"]:
            h.pop("fused_score", None)
    return out


def test_default_search_output_is_byte_identical(built):
    s, emb = built
    got = _digest(_without_fused_score(runs(s, emb)))
    if os.environ.get("PP_WRITE_SEARCH_SNAPSHOT"):
        SNAP.write_text(json.dumps({"note": "taken on main (413ddb1 search.py) before PKG-178", "runs": got},
                                   indent=0, sort_keys=True) + "\n")
        pytest.skip("snapshot written; nothing compared against it")
    want = json.loads(SNAP.read_text())["runs"]
    assert set(got) == set(want)
    bad = [k for k in sorted(want) if got[k] != want[k]]
    assert not bad, f"search() output changed for {len(bad)} runs, first {bad[:5]}"


def test_snapshot_covers_every_mode(built):
    want = json.loads(SNAP.read_text())["runs"]
    modes = {v["mode"] for v in want.values()}
    assert {"bm25", "dense", "hybrid", "hybrid+rerank", "bm25+rerank"} <= modes
    assert len(want) == 14 * len(QUERIES) == 280


KNOBS = [{"rrf_k": 60}, {"fusion": "rrf"}, {"agg": "max"}, {"list_weights": {"chunk-bm25": 1, "chunk-dense": 1}}]


@pytest.mark.parametrize("knob", KNOBS, ids=[next(iter(x)) for x in KNOBS])
def test_a_default_valued_knob_gives_the_snapshot_ids(built, knob):
    """The list path (any fusion knob in params) at default values = today's ids on every arm: record
    targets and ``group="paper"`` (scores differ only where a single list ran: the list path gives the
    RRF score)."""
    s, emb = built
    want = json.loads(SNAP.read_text())["runs"]
    got = runs(s, emb, knob)
    bad = [x for x in sorted(want) if [h.get("chunk_id") for h in got[x]["hits"]] != want[x]["ids"]]
    assert not bad, f"{len(bad)} arms differ, first {bad[:5]}"
    assert {x: got[x]["mode"] for x in want} == {x: want[x]["mode"] for x in want}  # what ran, as today
    assert all("paper_hits" in h for x in got if "paper" in x for h in got[x]["hits"])
