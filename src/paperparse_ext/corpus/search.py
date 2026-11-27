"""Search over the corpus store: BM25, dense, hybrid (RRF) and optional rerank. Backend-neutral.

Hybrid (default): BM25 top ``pool`` + dense top ``pool`` -> reciprocal rank fusion (k = 60)
-> optional rerank of the fused pool -> top k. Every degradation is explicit: ``mode`` is what
actually ran (e.g. ``bm25`` when there is no key or no vectors), ``degraded`` says why.
``group="paper"`` returns the best record per paper (k papers), with the paper's hit count in the pool.

PKG-20261127-172: every lexical tunable is a named parameter (``params``, defaults = today's
behaviour, ``PARAM_DEFAULTS``) and is echoed as ``params`` in the output when ``params`` is given;
the query planner (``planner="auto"``: on from ``planner_min_records`` records) bounds the postings
FTS5 scores and is reported as ``planner``; ``filters`` restrict hits by arXiv year and category.

PKG-20261127-174: the dense list comes from ``store.dense_search``. A store with vector shards for the
model searches them through ``vindex`` (exact shards or a first stage, always re-scored exactly;
``filters`` applied inside, no post-filter); otherwise the stored vectors are searched exactly as
before and the dense list is post-filtered. Dense knobs (``first_stage``, ``ann_key``, ``ef_search``,
``nprobe``, ``rescore``, ``vector_set``) are ``params``; their effective values and the path taken are
echoed under ``params`` (top-level keys and ``params.dense``) when ``params`` is given.
"""

from __future__ import annotations

import math
import re
import time
from typing import Sequence

from . import ftsplan
from .chunker import BASE_KINDS, KINDS, OWN_FTS_KINDS

__all__ = ["search", "lexical", "fts_query", "rrf", "resolve_params", "check_filters", "DEFAULT_KINDS", "MODES",
           "RRF_K", "PARAM_DEFAULTS", "FILTER_KEYS", "PLANNERS", "FIRST_STAGES", "DENSE_KEYS"]

# PKG-176: the five base kinds + ``section``; ``cite_context`` and ``table_row`` have their own FTS
# tables and are reached through ``store.context_search`` / ``store.row_search`` (fusion: PKG-178).
DEFAULT_KINDS = BASE_KINDS + ("section",)
MODES = ("bm25", "dense", "hybrid")
RRF_K = 60
PLANNERS = ("auto", "on", "off")
MAX_ROWS = 32_000  # bound of every caller-given size (pool, re-score depth): SQLite's variable limit
FILTER_KEYS = ("year_from", "year_to", "categories")
PARAM_DEFAULTS = {
    "bm25_weights": dict(ftsplan.DEFAULT_WEIGHTS),
    "bm25_k1": ftsplan.BM25_K1,
    "bm25_b": ftsplan.BM25_B,
    "bm25_rescore_depth": ftsplan.RESCORE_DEPTH,
    "planner_budget": ftsplan.DEFAULT_BUDGET,  # or "off"
    "planner_max_df": ftsplan.DEFAULT_MAX_DF,
    "planner_min_terms": ftsplan.DEFAULT_MIN_TERMS,
    "planner_min_records": ftsplan.PLANNER_MIN_RECORDS,
    "pool": None,  # None: the ``pool`` argument (50)
    # PKG-174 dense first stage (None: the built index's tuned value / the type's default)
    "first_stage": "auto",  # auto | flat (exact shards: the ground truth) | hnsw | binary | ivfpq
    "ann_key": None,        # a build under ann/<set>/<type>/<key>/ (None: the type's default build)
    "ef_search": None,      # hnsw efSearch
    "nprobe": None,         # ivfpq nprobe
    "rescore": None,        # exact-rescoring depth after the first stage
    "vector_set": None,     # vectors/<name>/ (None: the model's slug; e.g. a derived <slug>@256 set)
}
FIRST_STAGES = ("auto", "flat", "hnsw", "binary", "ivfpq")  # = vindex.FIRST_STAGES (no NumPy import here)
DENSE_KEYS = ("first_stage", "ann_key", "ef_search", "nprobe", "rescore", "vector_set")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=@+~-]{0,127}$")


def fts_query(query: str, tokenizer: str | None = None) -> str:
    toks = ftsplan.query_tokens(query, tokenizer)
    if not toks:
        raise ValueError(f"query has no searchable words: {query!r}")
    return ftsplan.fts_string(toks)


def _num(v, name, *, lo=None, hi=None, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
        raise ValueError(f"params.{name} must be a{'n integer' if integer else ' number'}, not {v!r}")
    if not math.isfinite(v):
        raise ValueError(f"params.{name} must be finite, not {v!r}")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"params.{name} = {v!r} is out of range [{lo}, {hi}]")
    return v


def resolve_params(params: dict | None) -> dict:
    """Defaults overlaid with ``params``; unknown keys and bad values raise ValueError."""
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PARAM_DEFAULTS.items()}
    if not params:
        return p
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    unknown = sorted(set(params) - set(PARAM_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown params {unknown}; known: {sorted(PARAM_DEFAULTS)}")
    for k, v in params.items():
        if k == "bm25_weights":
            if not isinstance(v, dict) or set(v) - set(ftsplan.WEIGHT_COLUMNS):
                raise ValueError(f"params.bm25_weights must be an object with keys from "
                                 f"{list(ftsplan.WEIGHT_COLUMNS)}")
            for c, w in v.items():
                p["bm25_weights"][c] = float(_num(w, f"bm25_weights.{c}", lo=0))
        elif k == "bm25_k1":
            p[k] = float(_num(v, k, lo=0))
        elif k == "bm25_b":
            p[k] = float(_num(v, k, lo=0, hi=1))
        elif k == "planner_budget":
            p[k] = "off" if v == "off" else _num(v, k, lo=1, integer=True)
        elif k == "planner_max_df":
            p[k] = float(_num(v, k, lo=0, hi=1))
        elif k == "bm25_rescore_depth":
            p[k] = _num(v, k, lo=1, hi=MAX_ROWS, integer=True)
        elif k == "planner_min_terms":
            p[k] = _num(v, k, lo=1, integer=True)
        elif k == "planner_min_records":
            p[k] = _num(v, k, lo=0, integer=True)
        elif k == "pool":
            p[k] = None if v is None else _num(v, k, lo=1, hi=MAX_ROWS, integer=True)
        elif k == "first_stage":
            if v not in FIRST_STAGES:
                raise ValueError(f"params.first_stage must be one of {list(FIRST_STAGES)}, not {v!r}")
            p[k] = v
        elif k in ("ann_key", "vector_set"):
            if v is not None and (not isinstance(v, str) or not _NAME_RE.match(v)):
                raise ValueError(f"params.{k} must be a directory name, not {v!r}")
            p[k] = v
        elif k == "ef_search":
            p[k] = None if v is None else _num(v, k, lo=1, hi=4096, integer=True)
        elif k == "nprobe":
            p[k] = None if v is None else _num(v, k, lo=1, hi=65_536, integer=True)
        elif k == "rescore":
            p[k] = None if v is None else _num(v, k, lo=1, hi=MAX_ROWS, integer=True)
    return p


def check_filters(filters: dict | None) -> dict | None:
    """``{"year_from": int?, "year_to": int?, "categories": [str]?}``; unknown keys raise ValueError."""
    if filters is None:
        return None
    if not isinstance(filters, dict):
        raise ValueError("filters must be an object")
    unknown = sorted(set(filters) - set(FILTER_KEYS))
    if unknown:
        raise ValueError(f"unknown filter key(s) {unknown}; known: {list(FILTER_KEYS)}")
    out: dict = {}
    for k in ("year_from", "year_to"):
        v = filters.get(k)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"filters.{k} must be an integer year, not {v!r}")
            out[k] = v
    cats = filters.get("categories")
    if cats is not None:
        if not isinstance(cats, (list, tuple)) or not all(isinstance(c, str) and c for c in cats):
            raise ValueError("filters.categories must be a list of category names")
        if cats:
            out["categories"] = list(dict.fromkeys(cats))
    return out or None


def lexical(store, query: str, *, kinds: Sequence[str], paper_id: str | None, limit: int,
            filters: dict | None = None, planner: str = "auto", params: dict | None = None,
            resolved: dict | None = None) -> tuple[list[dict], dict]:
    """The lexical (BM25) list: planner, FTS5 query, optional re-scoring with other ``k1`` / ``b``.
    Returns ``(rows best first, info)``; ``info`` has ``planner_ran`` and ``rescored`` and may hold
    ``planner``, ``timings``, ``degraded``.
    ``filters`` must already be checked (``check_filters``) and available."""
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}; expected one of {PLANNERS}")
    p = resolved if resolved is not None else resolve_params(params)
    tok = getattr(store, "tokenizer", None)
    toks = ftsplan.query_tokens(query, tok)
    if not toks:
        raise ValueError(f"query has no searchable words: {query!r}")
    limit = max(1, min(int(limit), MAX_ROWS))
    info: dict = {"planner_ran": False, "rescored": False}
    can_plan = hasattr(store, "term_stats") and hasattr(store, "n_chunks")
    on = can_plan and planner != "off" and p["planner_budget"] != "off"
    n_docs = None
    if on and planner == "auto":
        n_docs = store.n_chunks()
        on = n_docs >= p["planner_min_records"]
    stats = None
    terms = toks
    if on:
        n_docs = store.n_chunks() if n_docs is None else n_docs
        stats = store.term_stats(toks)
        pl = ftsplan.plan(query, stats, n_docs, budget=p["planner_budget"], max_df_share=p["planner_max_df"],
                          min_terms=p["planner_min_terms"], tokenizer=tok)
        info["planner"] = {"kept": pl.kept, "dropped": pl.dropped, "postings": pl.postings}
        info["planner_ran"] = True
        if not pl.kept:
            return [], info
        fts, terms = pl.fts, pl.kept
    else:
        fts = ftsplan.fts_string(toks)
    kw: dict = {}
    if filters:
        kw["filters"] = filters
    if p["bm25_weights"] != PARAM_DEFAULTS["bm25_weights"]:
        kw["weights"] = p["bm25_weights"]
    if (p["bm25_k1"], p["bm25_b"]) == (ftsplan.BM25_K1, ftsplan.BM25_B):  # FTS5's own constants: no re-score
        return store.bm25_chunks(fts, kinds=kinds, paper_id=paper_id, limit=limit, **kw), info
    if not hasattr(store, "exact_bm25_inputs"):
        info["degraded"] = ["bm25 re-scoring unavailable: the store has no exact BM25 inputs; built-in "
                            "k1 1.2 / b 0.75 used"]
        return store.bm25_chunks(fts, kinds=kinds, paper_id=paper_id, limit=limit, **kw), info
    t0 = time.perf_counter()
    rows = store.bm25_chunks(fts, kinds=kinds, paper_id=paper_id, limit=max(limit, p["bm25_rescore_depth"]),
                             with_fts=True, **kw)
    inputs = store.exact_bm25_inputs(rows, terms)
    rows = ftsplan.rescore(rows, terms, inputs, k1=p["bm25_k1"], b=p["bm25_b"],
                           weights=store.column_weights(p["bm25_weights"]))
    n_cand = len(rows)
    rows = rows[:limit]
    for r in rows:
        r.pop("_fts", None)
        r.pop("_rid", None)
    info["rescored"] = True
    info["timings"] = {"rescore_ms": round((time.perf_counter() - t0) * 1000, 3), "rescore_candidates": n_cand}
    return rows, info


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
    own = [x for x in kinds if x in OWN_FTS_KINDS]
    if own:
        raise ValueError(f"kind(s) {own} have their own FTS tables: use store.context_search / store.row_search")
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
           embedder_error: str | None = None, reranker=None, group: str | None = None,
           filters: dict | None = None, planner: str = "auto", params: dict | None = None) -> dict:
    """``embedder``: object with ``model_id`` and ``embed_query(text) -> unit vector`` (None: dense
    unavailable, reason in ``embedder_error``). ``reranker``: ``Reranker`` or None (no rerank).
    ``filters``: see ``check_filters``; ``planner``: ``auto`` | ``on`` | ``off``; ``params``: see
    ``PARAM_DEFAULTS`` (echoed in the output when given)."""
    kinds = _check_kinds(kinds)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if group not in (None, "paper"):
        raise ValueError(f"unknown group {group!r}")
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}; expected one of {PLANNERS}")
    k = max(1, min(25, int(k)))
    rp = resolve_params(params)
    filters = check_filters(filters)
    if rp["pool"] is not None:
        pool = rp["pool"]
    pool = max(1, min(int(pool), MAX_ROWS))
    tok = getattr(store, "tokenizer", None)
    q = fts_query(query, tok)

    if kinds == ["reference"]:
        if filters:
            raise ValueError("filters do not apply to references")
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
    if filters and not store.has_attrs():
        degraded.append("filters unavailable: no paper_attr")
        filters = None
    extra: dict = {}
    ran_flags = {"planner_ran": False, "rescored": False}

    def lex_list(limit):
        rows, info = lexical(store, query, kinds=kinds, paper_id=paper_id, limit=limit, filters=filters,
                             planner=planner, resolved=rp)
        for key in ("planner", "timings"):
            if key in info:
                extra[key] = info[key]
        for key in ran_flags:
            ran_flags[key] = ran_flags[key] or bool(info.get(key))
        degraded.extend(d for d in info.get("degraded", []) if d not in degraded)
        return rows

    want_lex = mode in ("bm25", "hybrid")
    want_dense = mode in ("dense", "hybrid")
    wide = group == "paper" or reranker is not None or mode == "hybrid"
    lex_limit = pool if wide else k

    chunks: dict[str, dict] = {}
    lex: list[str] = []
    bm25_score: dict[str, float] = {}
    if want_lex:
        for c in lex_list(lex_limit):
            chunks[c["chunk_id"]] = c
            lex.append(c["chunk_id"])
            bm25_score[c["chunk_id"]] = -c["bm25"]

    dense: list[str] = []
    cos: dict[str, float] = {}
    model_id = None
    dense_info: dict = {}
    dense_notes: list[str] = []
    if want_dense:
        n_before = len(degraded)  # notes from here on are about dense
        if embedder is None:
            degraded.append(f"dense unavailable: {embedder_error or 'no embedder'}")
        else:
            model_id = embedder.model_id
            dlimit = pool if (wide or mode == "dense") else k
            if hasattr(store, "dense_search"):
                from .store import DenseRefused
                qcache: dict = {}

                def qvec():  # embedded only when the store has something to search
                    if "v" not in qcache:
                        qcache["v"] = embedder.embed_query(query)
                    return qcache["v"]

                dp = {key: rp[key] for key in DENSE_KEYS}
                try:
                    top = store.dense_search(model_id, qvec, kinds=kinds, paper_id=paper_id, filters=filters,
                                             limit=dlimit, params=dp, info=dense_info)
                    if dense_info.get("unavailable"):
                        degraded.append(f"dense unavailable: {dense_info['unavailable']}")
                    else:
                        dense = [cid for cid, _ in top]
                        cos = dict(top)
                except DenseRefused:
                    raise
                except Exception as e:  # EmbedError, CapExceeded, dimension mismatch: degrade, say why
                    degraded.append(f"dense unavailable: {type(e).__name__}: {e}")
                dense_notes = list(dense_info.get("notes") or [])
            else:  # a store without dense_search: the stored vectors, exactly (as before PKG-174)
                rows = store.load_vectors(model_id, kinds=kinds, paper_id=paper_id)
                if not rows:
                    degraded.append(f"dense unavailable: no vectors for {model_id}")
                else:
                    try:
                        qv = embedder.embed_query(query)
                        from .vectors import dense_top
                        top = dense_top(rows, qv, dlimit)
                        dense = [cid for cid, _ in top]
                        cos = dict(top)
                    except Exception as e:  # EmbedError, CapExceeded, dimension mismatch: degrade, say why
                        degraded.append(f"dense unavailable: {type(e).__name__}: {e}")
        if filters and dense_info.get("filtered"):  # filtered inside dense_search (vector shards)
            if not dense and len(degraded) == n_before:
                degraded.append("dense unavailable: no dense hit matches the filters")
        elif filters and dense:  # stored vectors: post-filter; an emptied list is unavailable dense
            missing = [cid for cid in dense if cid not in chunks]
            if missing:
                chunks.update(store.get_chunks(missing))
            keep = store.filter_papers([chunks[c]["paper_id"] for c in dense if c in chunks], filters)
            dense = [cid for cid in dense if cid in chunks and chunks[cid]["paper_id"] in keep]
            if not dense:
                degraded.append("dense unavailable: no dense hit matches the filters")
        if not dense and mode == "dense" and len(degraded) == n_before:
            degraded.append("dense returned nothing")
        if len(degraded) > n_before and mode == "dense":  # dense requested but not available: lexical instead
            for c in lex_list(pool):
                chunks[c["chunk_id"]] = c
                lex.append(c["chunk_id"])
                bm25_score[c["chunk_id"]] = -c["bm25"]
        degraded.extend(n for n in dense_notes if n not in degraded)  # dense ran another way (e.g. exact)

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
    if filters:
        out["filters"] = filters
    out.update(extra)
    if params is not None:  # the values in effect (C-rule), and what was asked for
        eff = {**rp, "pool": pool, "planner": planner, "tokenizer": tok, "planner_ran": ran_flags["planner_ran"],
               "bm25_rescored": ran_flags["rescored"], "requested": dict(params)}
        if not ran_flags["rescored"]:
            eff["bm25_k1"], eff["bm25_b"] = ftsplan.BM25_K1, ftsplan.BM25_B
        if hasattr(store, "column_weights"):
            eff["bm25_column_weights"] = store.column_weights(rp["bm25_weights"])
        for key in DENSE_KEYS:  # what the dense list actually used (None: dense did not run)
            eff[key] = dense_info.get(key) if dense_info else None
        if dense_info:
            eff["dense"] = {key: v for key, v in dense_info.items() if key not in DENSE_KEYS and key != "notes"}
        out["params"] = eff
    return out
