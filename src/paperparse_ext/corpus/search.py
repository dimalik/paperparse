"""Search over the corpus store: BM25, dense, hybrid (RRF) and optional rerank. Backend-neutral.

Hybrid (default): BM25 top ``pool`` + dense top ``pool`` -> reciprocal rank fusion (k = 60)
-> optional rerank of the fused pool -> top k. Every degradation is explicit: ``mode`` is what
actually ran (e.g. ``bm25`` when there is no key or no vectors), ``degraded`` says why.
``group="paper"`` returns the best record per paper (k papers), with the paper's hit count in the pool.
"""

from __future__ import annotations

import re
from typing import Sequence

from .chunker import KINDS

__all__ = ["search", "fts_query", "rrf", "DEFAULT_KINDS", "MODES", "RRF_K"]

DEFAULT_KINDS = KINDS
MODES = ("bm25", "dense", "hybrid")
RRF_K = 60


def fts_query(query: str) -> str:
    toks = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1 or t.isdigit()]
    if not toks:
        raise ValueError(f"query has no searchable words: {query!r}")
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(toks))


def _cut(text: str, n: int) -> tuple[str, bool]:
    text = text or ""
    return (text, False) if len(text) <= n else (text[:n], True)


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: ``sum 1/(k + rank)`` (rank 1-based), best first, ties by id."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for r, cid in enumerate(ranking, 1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r)
    return sorted(score.items(), key=lambda x: (-x[1], x[0]))


def _chunk_hit(c: dict, max_chars: int) -> dict:
    text, cut = _cut(c["body"], max_chars)
    return {"chunk_id": c["chunk_id"], "paper_id": c["paper_id"], "title": c["title"],
            "kind": c["kind"], "section_path": c["section_path"],
            "page": None if c["page_start"] is None else c["page_start"] + 1, "bbox": c["bbox"],
            "object_id": c["object_id"], "text": text, "truncated": cut}


def _check_kinds(kinds):
    kinds = list(DEFAULT_KINDS) if kinds is None else list(kinds)
    if not kinds:
        raise ValueError("kinds is empty")
    unknown = [x for x in kinds if x not in (*KINDS, "reference")]
    if unknown:
        raise ValueError(f"unknown kind(s): {unknown}")
    if "reference" in kinds and len(set(kinds)) > 1:
        raise ValueError("'reference' cannot be mixed with other kinds")
    return list(dict.fromkeys(kinds))


def _group(order: list[str], chunks: dict, k: int) -> tuple[list[str], dict]:
    best: list[str] = []
    count: dict[str, int] = {}
    seen: set[str] = set()
    for cid in order:
        pid = chunks[cid]["paper_id"]
        count[pid] = count.get(pid, 0) + 1
        if pid not in seen:
            seen.add(pid)
            best.append(cid)
    return best[:k], count


def search(store, query: str, *, k: int = 8, kinds: Sequence[str] | None = None, paper_id: str | None = None,
           pool: int = 50, max_chars: int = 1200, mode: str = "hybrid", embedder=None,
           embedder_error: str | None = None, reranker=None, group: str | None = None) -> dict:
    """``embedder``: object with ``model_id`` and ``embed_query(text) -> unit vector`` (None: dense
    unavailable, reason in ``embedder_error``). ``reranker``: ``Reranker`` or None (no rerank)."""
    kinds = _check_kinds(kinds)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if group not in (None, "paper"):
        raise ValueError(f"unknown group {group!r}")
    k = max(1, min(25, int(k)))
    q = fts_query(query)

    if kinds == ["reference"]:
        hits = []
        for r in store.bm25_references(q, paper_id=paper_id, limit=k):
            text, cut = _cut(r["text"], max_chars)
            hits.append({"ref_id": r["ref_id"], "paper_id": r["paper_id"], "title": r["title"], "kind": "reference",
                         "page": None if r["page"] is None else r["page"] + 1, "text": text, "truncated": cut,
                         "score": -r["bm25"]})
        out = {"mode": "bm25", "query": query, "hits": hits}
        if mode != "bm25":
            out["requested_mode"] = mode
            out["note"] = "references are lexical only"
        return out

    degraded: list[str] = []
    want_lex = mode in ("bm25", "hybrid")
    want_dense = mode in ("dense", "hybrid")
    wide = group == "paper" or reranker is not None or mode == "hybrid"
    lex_limit = pool if wide else k

    chunks: dict[str, dict] = {}
    lex: list[str] = []
    bm25_score: dict[str, float] = {}
    if want_lex:
        for c in store.bm25_chunks(q, kinds=kinds, paper_id=paper_id, limit=lex_limit):
            chunks[c["chunk_id"]] = c
            lex.append(c["chunk_id"])
            bm25_score[c["chunk_id"]] = -c["bm25"]

    dense: list[str] = []
    cos: dict[str, float] = {}
    model_id = None
    if want_dense:
        if embedder is None:
            degraded.append(f"dense unavailable: {embedder_error or 'no embedder'}")
        else:
            model_id = embedder.model_id
            rows = store.load_vectors(model_id, kinds=kinds, paper_id=paper_id)
            if not rows:
                degraded.append(f"dense unavailable: no vectors for {model_id}")
            else:
                try:
                    qv = embedder.embed_query(query)
                    from .vectors import dense_top
                    top = dense_top(rows, qv, pool if (wide or mode == "dense") else k)
                    dense = [cid for cid, _ in top]
                    cos = dict(top)
                except Exception as e:  # EmbedError, CapExceeded, dimension mismatch: degrade, say why
                    degraded.append(f"dense unavailable: {type(e).__name__}: {e}")
        if not dense and mode == "dense" and not degraded:
            degraded.append("dense returned nothing")
        if degraded and mode == "dense":  # dense requested but not available: lexical instead
            for c in store.bm25_chunks(q, kinds=kinds, paper_id=paper_id, limit=pool):
                chunks[c["chunk_id"]] = c
                lex.append(c["chunk_id"])
                bm25_score[c["chunk_id"]] = -c["bm25"]

    missing = [cid for cid in dense if cid not in chunks]
    if missing:
        chunks.update(store.get_chunks(missing))
    dense = [cid for cid in dense if cid in chunks]

    if lex and dense:
        ran = "hybrid"
        fused = rrf([lex, dense])
        order = [cid for cid, _ in fused][:pool]
        score = dict(fused)
    elif dense:
        ran = "dense"
        order, score = dense, cos
    else:
        ran = "bm25"
        order, score = lex, bm25_score

    rr_score: dict[str, float] = {}
    rerank_model = None
    if reranker is not None and order:
        cand = order[:pool]
        docs = [f"{chunks[c]['header'] or ''}\n{chunks[c]['body'] or ''}" for c in cand]
        try:
            s = reranker.rerank(query, docs)
            rr_score = dict(zip(cand, s))
            order = sorted(cand, key=lambda c: (-rr_score[c], cand.index(c)))
            rerank_model = reranker.model_id
            ran += "+rerank"
        except Exception as e:  # unavailable reranker: fused order stands
            degraded.append(f"rerank unavailable: {type(e).__name__}: {e}")

    pool_count: dict[str, int] = {}
    if group == "paper":
        order, pool_count = _group(order, chunks, k)
    else:
        order = order[:k]

    lex_rank = {c: i + 1 for i, c in enumerate(lex)}
    dense_rank = {c: i + 1 for i, c in enumerate(dense)}
    hits = []
    for cid in order:
        h = _chunk_hit(chunks[cid], max_chars)
        h["score"] = rr_score[cid] if rr_score else score.get(cid)
        ranks = {}
        if cid in lex_rank:
            ranks["bm25"] = lex_rank[cid]
        if cid in dense_rank:
            ranks["dense"] = dense_rank[cid]
            ranks["cosine"] = round(cos[cid], 5)
        if ranks and ran != "bm25":
            h["ranks"] = ranks
        if group == "paper":
            h["paper_hits"] = pool_count[chunks[cid]["paper_id"]]
        hits.append(h)
    out = {"mode": ran, "query": query, "hits": hits}
    if ran.split("+")[0] != mode or degraded:
        out["requested_mode"] = mode
    if degraded:
        out["degraded"] = degraded
    if model_id and dense:
        out["model"] = model_id
    if rerank_model:
        out["rerank_model"] = rerank_model
    if group:
        out["group"] = group
    return out
