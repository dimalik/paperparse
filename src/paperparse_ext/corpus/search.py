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

PKG-20261127-178: search as a fusion of named ranked lists (``LISTS``: ``chunk-bm25``, ``chunk-dense``,
``card-bm25``, ``card-dense``, ``cited-bm25``, ``cited-dense``, ``row-bm25``, ``row-dense``, ``facet``)
grouped for a ``target`` (``TARGETS``); see ``_fused_search``. Called as before (no ``lists``,
``target``, ``exclude``, ``card_profile``, ``return_pool``, non-default ``agg`` and no fusion knob in
``params``) ``search()`` runs the code path of PKG-172/174 unchanged and its output is byte-identical
(``tests_ext/test_corpus_search_snapshot.py``). Fusion knobs (``FUSION_KEYS``, addendum Part B):
``fusion`` (``rrf`` | ``wrrf`` | ``convex_minmax`` | ``convex_z``), ``rrf_k``, ``list_weights``,
``list_depth``, ``agg`` (``max`` | ``sum3`` | ``mean3`` | ``sumlog``), ``facet_score``,
``facet_kind_weights``, ``card_keywords``.

PKG-20261127-179: rerank knobs (``RERANK_KEYS``, kept out of ``PARAM_DEFAULTS``): ``rerank_pool`` (also the
``rerank_pool`` argument; None = ``pool``, today's behaviour) — the fused order is cut to it before the
reranker, the units beyond it keep their fused order after the reranked block (``reranked: false``), and a
pool smaller than it is raised to it (``params.pool_raised``; PKG-186 sets ``pool`` to the largest rerank pool
of a sweep for every S-R arm, R-0 included, so that all arms share one first stage — addendum C-rules
PKG-179); ``rerank_doc_chars`` (None = the reranker's own cut, 2 000 for the rerankers of
``corpus.rerank``) is passed to the reranker per call (``doc_chars=``) and cuts every rerank document; for
paper units the card and body parts get 60 % / 40 % of it (1 200 / 800 at 2 000) before the whole document is cut at it. When a reranker is given or a
rerank knob is asked for, ``params`` echoes the effective ``reranked`` (bool), ``rerank_model``,
``rerank_source``, ``rerank_pool``, ``rerank_docs``, ``rerank_doc_chars`` (null when no rerank ran; asked
values stay under ``requested``) and ``pool_raised``. When a rerank ran every hit carries ``fused_score``
beside ``score``; the output gains ``rerank_pool`` when it was set, ``rerank_source`` and
``rerank_requested_model`` for rerankers from ``query_reranker``; a hosted fallback's note and a pool the
candidates did not fill go into ``degraded``.

PKG-20261127-181: ``timings=True`` adds ``timings`` to the output: milliseconds per stage (``planner``,
``fts``, ``embed``, ``dense``, ``rescore``, ``lists``, ``fusion``, ``rerank``, ``other``) and ``total``,
measured with ``_clock`` (exclusive: a stage nested in another — the query embedding inside the dense
search — is not counted twice, so the stages sum to ``total``); the keys the lexical re-score already
reported (``rescore_ms``, ``rescore_candidates``) are kept beside them. Without it the output is unchanged.
"""

from __future__ import annotations

import math
import re
import time
from contextlib import contextmanager, nullcontext
from typing import Sequence

from . import ftsplan
from .chunker import BASE_KINDS, KINDS, OWN_FTS_KINDS

__all__ = ["search", "lexical", "fts_query", "rrf", "resolve_params", "check_filters", "DEFAULT_KINDS", "MODES",
           "RRF_K", "PARAM_DEFAULTS", "FILTER_KEYS", "PLANNERS", "FIRST_STAGES", "DENSE_KEYS", "LISTS", "TARGETS",
           "TARGET_KINDS", "TARGET_LISTS", "FUSIONS", "AGGS", "FUSION_KEYS", "fuse", "PAPER_DOC_CARD_CHARS",
           "PAPER_DOC_BODY_CHARS", "RERANK_KEYS", "RERANK_PARAM_DEFAULTS"]

# PKG-176: the five base kinds + ``section``; ``cite_context`` and ``table_row`` have their own FTS
# tables and are reached through ``store.context_search`` / ``store.row_search`` (fusion: PKG-178).
DEFAULT_KINDS = BASE_KINDS + ("section",)
MODES = ("bm25", "dense", "hybrid")
RRF_K = 60
PLANNERS = ("auto", "on", "off")
MAX_K_PAPER = 100  # PKG-183: k bound of target="paper" (other targets and records: 25, as before)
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
    # PKG-178 fusion over named lists (echoed only when one of them is given or the list path runs)
    "fusion": "rrf",        # rrf | wrrf | convex_minmax | convex_z
    "rrf_k": RRF_K,
    "list_weights": {},     # {list: weight}; missing = 1 (every form multiplies; 0 removes the list)
    "list_depth": {},       # {list: depth}; missing = pool
    "agg": "max",           # record -> unit: max | sum3 | mean3 | sumlog
    "facet_score": "idf",   # idf | count | idf_kind
    "facet_kind_weights": {},  # {kind: weight} for idf_kind; missing = task / dataset 2, others 1
    "card_keywords": "all",  # card1 keywords: all | in_text (card profile card1-intext)
    "facet_keywords": "in_text",  # facet list keywords: in_text (found in the paper's text) | all
}
RERANK_PARAM_DEFAULTS = {"rerank_pool": None, "rerank_doc_chars": None}  # PKG-179 (query-time only)
RERANK_KEYS = tuple(RERANK_PARAM_DEFAULTS)
MAX_RERANK_DOC_CHARS = 100_000
FUSION_KEYS = ("fusion", "rrf_k", "list_weights", "list_depth", "agg", "facet_score", "facet_kind_weights",
               "card_keywords", "facet_keywords")
LISTS = ("chunk-bm25", "chunk-dense", "card-bm25", "card-dense", "cited-bm25", "cited-dense", "row-bm25",
         "row-dense", "facet")
_LEXICAL = {"chunk-bm25", "card-bm25", "cited-bm25", "row-bm25", "facet"}
_PAPER_LISTS = {"card-bm25", "card-dense", "facet"}  # native unit: paper
_ROW_LISTS = {"row-bm25", "row-dense"}
_CITED_LISTS = {"cited-bm25", "cited-dense"}
TARGETS = ("paper", "section", "passage", "table", "figure", "equation")
# chunk-* kinds per target when ``kinds`` is not given: findbench.run.BY_TARGET (passage: the defaults),
# section adds the section records, table = table records.
TARGET_KINDS = {"paper": ("paper", "passage", "table", "figure"),
                "section": ("passage", "table", "equation", "figure", "section"),
                "passage": None, "table": ("table",), "figure": ("figure",), "equation": ("equation",)}
TARGET_LISTS = {None: ("chunk-bm25", "chunk-dense"), "paper": LISTS, "section": ("chunk-bm25", "chunk-dense"),
                "passage": ("chunk-bm25", "chunk-dense"), "table": ("chunk-bm25", "chunk-dense", "row-bm25"),
                "figure": ("chunk-bm25", "chunk-dense"), "equation": ("chunk-bm25", "chunk-dense")}
_APPLIES = {None: {"chunk-bm25", "chunk-dense"}, "passage": {"chunk-bm25", "chunk-dense"},
            "figure": {"chunk-bm25", "chunk-dense"}, "equation": {"chunk-bm25", "chunk-dense"},
            "section": {"chunk-bm25", "chunk-dense", "row-bm25", "row-dense"},
            "table": {"chunk-bm25", "chunk-dense", "row-bm25", "row-dense"}, "paper": set(LISTS)}
FUSIONS = ("rrf", "wrrf", "convex_minmax", "convex_z")
AGGS = ("max", "sum3", "mean3", "sumlog")
CARD_KEYWORDS = ("all", "in_text")
CARD_PROFILE_ARGS = ("card0", "card1")
PAPER_DOC_CARD_CHARS = 1200  # rerank document of a paper unit: card text, then the best record's header + body
PAPER_DOC_BODY_CHARS = 800
_FACET_KINDS = ("task", "dataset", "method", "metric", "model_family", "language", "keyword")
FIRST_STAGES = ("auto", "flat", "hnsw", "binary", "ivfpq")  # = vindex.FIRST_STAGES (no NumPy import here)
DENSE_KEYS = ("first_stage", "ann_key", "ef_search", "nprobe", "rescore", "vector_set")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=@+~-]{0,127}$")
TIMING_STAGES = ("planner", "fts", "embed", "dense", "rescore", "lists", "fusion", "rerank", "other")
_clock = time.perf_counter  # the timings' clock (a fake one in tests)


class _Timer:
    """Exclusive milliseconds per stage: entering a nested stage pauses the enclosing one."""

    def __init__(self):
        self.ms = {k: 0.0 for k in TIMING_STAGES}
        self.stack: list[list] = []
        self.t0 = _clock()

    @contextmanager
    def __call__(self, name: str):
        now = _clock()
        if self.stack:
            self.ms[self.stack[-1][0]] += (now - self.stack[-1][1]) * 1000.0
        self.stack.append([name, now])
        try:
            yield
        finally:
            now = _clock()
            n, start = self.stack.pop()
            self.ms[n] += (now - start) * 1000.0
            if self.stack:
                self.stack[-1][1] = now

    def result(self, extra: dict | None = None) -> dict:
        total = (_clock() - self.t0) * 1000.0
        named = sum(v for k, v in self.ms.items() if k != "other")
        out = {k: round(v, 3) for k, v in self.ms.items()}
        out["other"] = round(max(0.0, total - named), 3)
        out["total"] = round(total, 3)
        return {**(extra or {}), **out}


def _no_timer(name: str):
    return nullcontext()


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
    p.update(RERANK_PARAM_DEFAULTS)
    if not params:
        return p
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    unknown = sorted(set(params) - set(PARAM_DEFAULTS) - set(RERANK_KEYS))
    if unknown:
        raise ValueError(f"unknown params {unknown}; known: {sorted(set(PARAM_DEFAULTS) | set(RERANK_KEYS))}")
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
        elif k == "fusion":
            if v not in FUSIONS:
                raise ValueError(f"params.fusion must be one of {list(FUSIONS)}, not {v!r}")
            p[k] = v
        elif k == "rrf_k":
            p[k] = _num(v, k, lo=0, hi=100_000)
        elif k in ("list_weights", "list_depth"):
            if not isinstance(v, dict) or set(v) - set(LISTS):
                raise ValueError(f"params.{k} must be an object with keys from {list(LISTS)}")
            for name, w in v.items():
                p[k][name] = float(_num(w, f"{k}.{name}", lo=0, hi=1e6)) if k == "list_weights" \
                    else _num(w, f"{k}.{name}", lo=1, hi=MAX_ROWS, integer=True)
        elif k == "agg":
            if v not in AGGS:
                raise ValueError(f"params.agg must be one of {list(AGGS)}, not {v!r}")
            p[k] = v
        elif k == "facet_score":
            if v not in ("idf", "count", "idf_kind"):
                raise ValueError(f"params.facet_score must be idf, count or idf_kind, not {v!r}")
            p[k] = v
        elif k == "facet_kind_weights":
            if not isinstance(v, dict) or set(v) - set(_FACET_KINDS):
                raise ValueError(f"params.facet_kind_weights must be an object with keys from {list(_FACET_KINDS)}")
            for kind, w in v.items():
                p[k][kind] = float(_num(w, f"facet_kind_weights.{kind}", lo=0, hi=1e6))
        elif k == "facet_keywords":
            if v not in ("in_text", "all"):
                raise ValueError(f"params.facet_keywords must be in_text or all, not {v!r}")
            p[k] = v
        elif k == "card_keywords":
            if v not in CARD_KEYWORDS:
                raise ValueError(f"params.card_keywords must be one of {list(CARD_KEYWORDS)}, not {v!r}")
            p[k] = v
        elif k == "rerank_pool":
            p[k] = None if v is None else _num(v, k, lo=1, hi=MAX_ROWS, integer=True)
        elif k == "rerank_doc_chars":
            p[k] = None if v is None else _num(v, k, lo=1, hi=MAX_RERANK_DOC_CHARS, integer=True)
    return p


def _rerank_setup(rp: dict, rerank_pool, params, reranker, pool: int) -> tuple[int, int | None, bool, bool]:
    """``(pool, rerank_pool, echo, pool_raised)``: the ``rerank_pool`` argument and ``params.rerank_pool``
    must agree; with a reranker a pool below ``rerank_pool`` is raised to it. ``echo``: the rerank knobs go
    into the ``params`` echo (a reranker is given or a knob was asked for)."""
    if rerank_pool is not None:
        rpool = _num(rerank_pool, "rerank_pool", lo=1, hi=MAX_ROWS, integer=True)
        if rp["rerank_pool"] is not None and rp["rerank_pool"] != rpool:
            raise ValueError(f"rerank_pool {rpool} and params.rerank_pool {rp['rerank_pool']} disagree")
        rp["rerank_pool"] = rpool
    rpool = rp["rerank_pool"]
    raised = reranker is not None and rpool is not None and rpool > pool
    if raised:
        pool = rpool
    asked = rerank_pool is not None or (isinstance(params, dict) and any(key in params for key in RERANK_KEYS))
    return pool, rpool, reranker is not None or asked, raised


def _rerank_echo(info: dict, pool_raised: bool) -> dict:
    """The effective rerank values: nulls when no rerank ran (asked values are under ``requested``)."""
    ran = bool(info)
    return {"reranked": ran, "rerank_model": info.get("model"), "rerank_source": info.get("source"),
            "rerank_pool": info.get("pool"), "rerank_docs": info.get("docs"),
            "rerank_doc_chars": info.get("doc_chars"), "pool_raised": pool_raised}


def _requested(params, rerank_pool) -> dict:
    req = dict(params or {})
    if rerank_pool is not None:
        req.setdefault("rerank_pool", rerank_pool)
    return req


def _run_rerank(reranker, query: str, docs: list[str], doc_chars: int | None) -> tuple[list[float], int | None]:
    """``(scores, effective document cut)``: ``reranker.rerank`` with ``params.rerank_doc_chars`` passed per
    call (``doc_chars=``, never by changing the shared reranker); a reranker that does not take it gets the
    documents cut and keeps its own cut (the smaller one is effective). One finite score per document, else
    ``ValueError`` (``search`` reports it as ``rerank unavailable``)."""
    from .rerank import accepts_doc_chars, doc_chars_of
    own = doc_chars_of(reranker)
    if doc_chars is None:
        s, eff = list(reranker.rerank(query, docs)), own
    elif accepts_doc_chars(reranker):
        s, eff = list(reranker.rerank(query, [d[:doc_chars] for d in docs], doc_chars=doc_chars)), doc_chars
    else:
        s, eff = list(reranker.rerank(query, [d[:doc_chars] for d in docs])), min(doc_chars, own or doc_chars)
    if len(s) != len(docs):
        raise ValueError(f"the reranker returned {len(s)} scores for {len(docs)} documents")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in s):
        raise ValueError("the reranker returned a non-finite or non-numeric score")
    return s, eff


def _rerank_notes(degraded: list, reranker, rpool, n_cand: int) -> None:
    note = getattr(reranker, "degraded_note", None)
    if note and note not in degraded:
        degraded.append(note)  # the hosted fallback of query_reranker
    if rpool is not None and n_cand < rpool:
        degraded.append(f"rerank: {n_cand} of rerank_pool {rpool} candidates reached the reranker")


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
            resolved: dict | None = None, timer=None) -> tuple[list[dict], dict]:
    """The lexical (BM25) list: planner, FTS5 query, optional re-scoring with other ``k1`` / ``b``.
    Returns ``(rows best first, info)``; ``info`` has ``planner_ran`` and ``rescored`` and may hold
    ``planner``, ``timings``, ``degraded``.
    ``filters`` must already be checked (``check_filters``) and available. ``timer``: the stage timer of
    ``search(timings=True)`` (planner, fts, rescore)."""
    tm = timer or _no_timer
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
        with tm("planner"):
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
        with tm("fts"):
            return store.bm25_chunks(fts, kinds=kinds, paper_id=paper_id, limit=limit, **kw), info
    if not hasattr(store, "exact_bm25_inputs"):
        info["degraded"] = ["bm25 re-scoring unavailable: the store has no exact BM25 inputs; built-in "
                            "k1 1.2 / b 0.75 used"]
        with tm("fts"):
            return store.bm25_chunks(fts, kinds=kinds, paper_id=paper_id, limit=limit, **kw), info
    t0 = time.perf_counter()
    with tm("fts"):
        rows = store.bm25_chunks(fts, kinds=kinds, paper_id=paper_id, limit=max(limit, p["bm25_rescore_depth"]),
                                 with_fts=True, **kw)
    with tm("rescore"):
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
           filters: dict | None = None, planner: str = "auto", params: dict | None = None,
           lists: Sequence[str] | None = None, target: str | None = None, card_profile: str | None = None,
           exclude: dict | None = None, return_pool: bool = False, agg: str | None = None,
           rerank_pool: int | None = None, timings: bool = False) -> dict:
    """``embedder``: object with ``model_id`` and ``embed_query(text) -> unit vector`` (None: dense
    unavailable, reason in ``embedder_error``). ``reranker``: ``Reranker`` or None (no rerank).
    ``filters``: see ``check_filters``; ``planner``: ``auto`` | ``on`` | ``off``; ``params``: see
    ``PARAM_DEFAULTS`` (echoed in the output when given).
    PKG-178: ``lists`` (names of ``LISTS``), ``target`` (``TARGETS``), ``card_profile`` (``card0`` |
    ``card1``), ``exclude`` (``{"paper_ids": [...], "citing_paper_ids": [...]}``), ``return_pool``
    (the fused unit order beyond ``k``), ``agg`` (``best`` = ``max`` | ``sum3`` | ``mean3`` | ``sumlog``;
    an alias of ``params.agg``): any of them, or a fusion knob in ``params``, runs the list path
    (``_fused_search``). PKG-179: ``rerank_pool`` (alias of ``params.rerank_pool``; None = ``pool``).
    PKG-181: ``timings`` (milliseconds per stage in the output; see the module notes)."""
    tm = _Timer() if timings else None
    out = _search(store, query, k=k, kinds=kinds, paper_id=paper_id, pool=pool, max_chars=max_chars, mode=mode,
                  embedder=embedder, embedder_error=embedder_error, reranker=reranker, group=group, filters=filters,
                  planner=planner, params=params, lists=lists, target=target, card_profile=card_profile,
                  exclude=exclude, return_pool=return_pool, agg=agg, rerank_pool=rerank_pool, tm=tm)
    if tm is not None:
        out["timings"] = tm.result(out.get("timings"))
    return out


def _search(store, query: str, *, k, kinds, paper_id, pool, max_chars, mode, embedder, embedder_error, reranker,
            group, filters, planner, params, lists, target, card_profile, exclude, return_pool, agg, rerank_pool,
            tm) -> dict:
    timer = tm
    tm = tm or _no_timer
    fusion_asked = bool(params) and isinstance(params, dict) and any(key in params for key in FUSION_KEYS)
    if (lists is not None or target is not None or card_profile is not None or exclude is not None or return_pool
            or (agg is not None and agg not in ("best", "max")) or fusion_asked):
        return _fused_search(store, query, k=k, kinds=kinds, paper_id=paper_id, pool=pool, max_chars=max_chars,
                             mode=mode, embedder=embedder, embedder_error=embedder_error, reranker=reranker,
                             group=group, filters=filters, planner=planner, params=params, lists=lists,
                             target=target, card_profile=card_profile, exclude=exclude, return_pool=return_pool,
                             agg=agg, rerank_pool=rerank_pool, timer=timer)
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
    pool, rpool, rerank_echo, pool_raised = _rerank_setup(rp, rerank_pool, params, reranker, pool)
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
                             planner=planner, resolved=rp, timer=timer)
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
                        with tm("embed"):
                            qcache["v"] = embedder.embed_query(query)
                    return qcache["v"]

                dp = {key: rp[key] for key in DENSE_KEYS}
                try:
                    with tm("dense"):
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
                        with tm("embed"):
                            qv = embedder.embed_query(query)
                        from .vectors import dense_top
                        with tm("dense"):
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
        with tm("fusion"):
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
    rr_info: dict = {}
    if reranker is not None and order:
        rcut = pool if rpool is None else rpool
        cand = order[:rcut]
        _rerank_notes(degraded, reranker, rpool, len(cand))
        docs = [f"{chunks[c]['header'] or ''}\n{chunks[c]['body'] or ''}" for c in cand]
        try:
            with tm("rerank"):
                s, eff_chars = _run_rerank(reranker, query, docs, rp["rerank_doc_chars"])
            rr_score = dict(zip(cand, s))
            ranked = sorted(cand, key=lambda c: (-rr_score[c], cand.index(c)))
            order = ranked if rpool is None else ranked + order[rcut:]  # beyond the rerank pool: fused order
            rerank_model = reranker.model_id
            rr_info = {"model": reranker.model_id, "source": getattr(reranker, "source", None), "pool": rcut,
                       "docs": len(cand), "doc_chars": eff_chars}
            ran += "+rerank"
        except Exception as e:  # unavailable reranker: fused order stands
            degraded.append(f"rerank unavailable: {type(e).__name__}: {e}")
            rr_score = {}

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
        h["score"] = rr_score[cid] if rr_score and cid in rr_score else score.get(cid)
        if rr_score:
            h["fused_score"] = score.get(cid)  # the fused scale, beside the reranker's (C-rule PKG-179)
            if cid not in rr_score:
                h["reranked"] = False  # beyond the rerank pool: score is the fused score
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
    _rerank_out(out, reranker, rpool, bool(rerank_model))
    if group:
        out["group"] = group
    if filters:
        out["filters"] = filters
    out.update(extra)
    if params is not None:  # the values in effect (C-rule), and what was asked for
        eff = {**{key: v for key, v in rp.items() if key not in FUSION_KEYS and key not in RERANK_KEYS},
               "pool": pool, "planner": planner,
               "tokenizer": tok, "planner_ran": ran_flags["planner_ran"], "bm25_rescored": ran_flags["rescored"],
               "requested": _requested(params, rerank_pool)}
        if not ran_flags["rescored"]:
            eff["bm25_k1"], eff["bm25_b"] = ftsplan.BM25_K1, ftsplan.BM25_B
        if hasattr(store, "column_weights"):
            eff["bm25_column_weights"] = store.column_weights(rp["bm25_weights"])
        for key in DENSE_KEYS:  # what the dense list actually used (None: dense did not run)
            eff[key] = dense_info.get(key) if dense_info else None
        if dense_info:
            eff["dense"] = {key: v for key, v in dense_info.items() if key not in DENSE_KEYS and key != "notes"}
        if rerank_echo:
            eff.update(_rerank_echo(rr_info, pool_raised))
        out["params"] = eff
    return out


def _rerank_out(out: dict, reranker, rpool, ran: bool) -> None:
    """Top-level rerank fields (PKG-179): ``rerank_requested_model`` for a reranker from ``query_reranker``
    (also when it did not run); ``rerank_pool`` and ``rerank_source`` when it ran."""
    if reranker is None:
        return
    req = getattr(reranker, "requested_model", None)
    if isinstance(req, str):
        out["rerank_requested_model"] = req
    if not ran:
        return
    if rpool is not None:
        out["rerank_pool"] = rpool
    src = getattr(reranker, "source", None)
    if src in ("local", "hosted"):
        out["rerank_source"] = src


# --- PKG-178: fusion over named lists, grouped for a target -------------------------------------------

def _normalise(scores: list[float], form: str) -> list[float]:
    """Convex forms: each list's scores over its fetched depth. One score maps to 1; more than one
    score, all equal (no information), map to 0."""
    if not scores:
        return []
    n = len(scores)
    if form == "convex_minmax":
        lo, hi = min(scores), max(scores)
        if hi == lo:
            return [1.0] if n == 1 else [0.0] * n
        return [(x - lo) / (hi - lo) for x in scores]
    mean = math.fsum(scores) / n
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in scores) / n)
    if n == 1:
        return [1.0]
    return [0.0] * n if sd == 0 else [(x - mean) / sd for x in scores]


def _agg_terms(terms: list[float], agg: str) -> float:
    """``terms`` of one unit in one list, best first (its records' contributions)."""
    if agg == "max":
        return terms[0]
    if agg == "sum3":
        return math.fsum(terms[:3])
    if agg == "mean3":
        return math.fsum(terms[:3]) / len(terms[:3])
    return math.fsum(t / math.log2(i + 2) for i, t in enumerate(terms))  # sumlog: DCG-style discount


def _tie_ranks(scores: list[float]) -> list[float]:
    """1-based ranks where equal scores (a block of consecutive equal values) share the block's mean rank."""
    out: list[float] = []
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[j + 1] == scores[i]:
            j += 1
        out += [(i + 1 + j + 1) / 2.0] * (j - i + 1)
        i = j + 1
    return out


def fuse(ranked: dict, *, form: str = "rrf", k: float = RRF_K, weights: dict | None = None,
         agg: str = "max", tied=()) -> tuple[list[tuple[str, float]], dict]:
    """Fuse named lists. ``ranked``: ``{list: [(unit, raw score), …]}`` best first, one entry per raw
    item (a unit repeats when several records of it are in the list). Per list and unit: ``rrf`` /
    ``wrrf`` terms ``1 / (k + rank)`` — with ``agg = max`` the rank is the unit's first occurrence among
    the list's units (a collapsed list), otherwise the raw ranks of its records; convex forms use the
    list's normalised raw scores; with ``convex_z`` a unit absent from a list of several items gets that
    list's lowest z (0 would rank it above the list's own weaker items).
    ``agg`` combines a unit's terms in one list (``max`` the best, ``sum3`` / ``mean3`` its three best,
    ``sumlog`` all with a ``1 / log2(i + 1)`` discount). Every form multiplies a list's terms by its
    weight (1: bit-identical to no weight; 0: the list is left out). ``tied``: lists whose equal raw
    scores share one rank, the block's mean (the facet list). Returns ``([(unit, score)] best first —
    float64, ties by unit id), {list: {unit: rank in the collapsed list}}``."""
    if form not in FUSIONS:
        raise ValueError(f"unknown fusion {form!r}")
    if agg not in AGGS:
        raise ValueError(f"unknown agg {agg!r}")
    weights = weights or {}
    score: dict[str, float] = {}
    ranks: dict[str, dict] = {}
    floors: list[tuple[set, float]] = []
    for name, items in ranked.items():
        w = float(weights.get(name, 1.0))
        tr = _tie_ranks([float(sc) for _, sc in items]) if name in tied else None
        lr: dict = {}
        for i, (u, _) in enumerate(items):
            if u not in lr:
                lr[u] = tr[i] if tr is not None else len(lr) + 1
        ranks[name] = lr
        if w == 0.0:
            continue
        if form in ("rrf", "wrrf"):
            if agg == "max":
                contrib = {u: 1.0 / (k + r) for u, r in lr.items()}
            else:
                per: dict[str, list] = {}
                for i, (u, _) in enumerate(items):
                    per.setdefault(u, []).append(1.0 / (k + (tr[i] if tr is not None else i + 1)))
                contrib = {u: _agg_terms(t, agg) for u, t in per.items()}
        else:
            norm = _normalise([float(sc) for _, sc in items], form)
            per = {}
            for (u, _), x in zip(items, norm):
                per.setdefault(u, []).append(x)
            contrib = {u: _agg_terms(t, agg) for u, t in per.items()}
            if form == "convex_z" and len(norm) > 1:  # a unit the list did not return: its lowest z, not 0
                floors.append((set(lr), w * min(norm)))
        for u in lr:
            score[u] = score.get(u, 0.0) + (contrib[u] if w == 1.0 else w * contrib[u])
    for present, floor in floors:  # convex: a unit a list did not return gets the list's minimum
        if floor != 0.0:
            for u in score:
                if u not in present:
                    score[u] += floor
    return sorted(score.items(), key=lambda x: (-x[1], x[0])), ranks


def _check_exclude(exclude) -> tuple[set, list]:
    if exclude is None:
        return set(), []
    if not isinstance(exclude, dict) or set(exclude) - {"paper_ids", "citing_paper_ids"}:
        raise ValueError('exclude must be an object with keys "paper_ids" and / or "citing_paper_ids"')
    out = []
    for key in ("paper_ids", "citing_paper_ids"):
        v = exclude.get(key) or []
        if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) and x for x in v):
            raise ValueError(f"exclude.{key} must be a list of paper ids")
        if len(v) > MAX_ROWS:
            raise ValueError(f"exclude.{key} holds {len(v)} ids; at most {MAX_ROWS}")
        out.append(list(dict.fromkeys(v)))
    return set(out[0]), out[1]


def _refill(fetch, pid_of, depth: int, allowed, post=None) -> tuple[list, bool]:
    """Restrictions applied before the cut: ``fetch(limit)`` deeper (× 4, up to ``MAX_ROWS``) until
    ``depth`` items survive ``post(raw items)`` and ``allowed(paper ids) -> set``, or the source runs out
    (it returned fewer than asked; the survivors never decide that). ``(kept, capped)``: ``capped`` when
    ``MAX_ROWS`` candidates still left fewer than ``depth``."""
    lim = depth
    while True:
        raw = fetch(lim)
        items = post(raw) if post is not None else raw
        if allowed is not None:
            ok = allowed([pid_of(x) for x in items])
            items = [x for x in items if pid_of(x) in ok]
        if len(items) >= depth or len(raw) < lim:
            return items[:depth], False
        if lim >= MAX_ROWS:
            return items[:depth], True
        lim = min(MAX_ROWS, lim * 4)


def _fused_search(store, query: str, *, k, kinds, paper_id, pool, max_chars, mode, embedder, embedder_error,
                  reranker, group, filters, planner, params, lists, target, card_profile, exclude, return_pool,
                  agg, rerank_pool=None, timer=None) -> dict:
    """Every requested list is fetched to its depth (``params.list_depth``; default ``pool``, and for
    record units today's depths: ``k`` for a lone lexical / non-dense list, ``pool`` when fused,
    grouped or reranked) with every restriction applied before the cut (filters, ``paper_id``,
    ``exclude``, papers of this file; deeper fetches when a source cannot apply them itself); a list that
    cannot run is skipped with a ``degraded`` note (requested lists) or listed under ``skipped`` (lists a
    target adds by default when their data is absent); the others are fused (``fuse``) into units of the
    target, cut to ``pool`` when several lists ran (as today), optionally reranked, cut to ``k`` (≤ 25;
    ≤ ``MAX_K_PAPER`` = 100 for ``target="paper"``, where a ``k`` above 25 and ``pool`` raises ``pool`` to ``k``;
    the effective ``k`` is echoed as ``params.k`` when it is above 25, PKG-183).
    Scores are the fused (RRF / convex) scores, also when a single list ran.

    Units: ``target`` None / passage / figure / equation → records (only ``chunk-*``; paper-level and row
    lists do not apply); ``section`` → ``(paper, section_id)``; ``table`` → ``(paper, table id)`` from
    ``row-*`` and ``table`` records; ``paper`` → papers (every list). ``group="paper"`` without a target or
    lists keeps today's meaning: the record lists fused per record, then the best record per paper. A
    hit is the unit's best supporting record (today's hit fields; for a paper without one of its own
    records in the lists, its ``paper`` record) plus ``unit``, ``support`` (≤ 3 record ids), ``ranks``
    (per list) and, for papers, ``card`` (text cut to ``max_chars``, ``fidelity``: model-written card text
    is never put in ``text``) and ``facets_matched``. The facet list boosts only: it scores papers some
    other list returned, and its tied scores share one rank."""
    tm = timer or _no_timer
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}; expected one of {PLANNERS}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if target is not None and target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")
    if group not in (None, "paper"):
        raise ValueError(f"unknown group {group!r}")
    legacy_group = group == "paper" and target is None and lists is None
    if group == "paper" and not legacy_group:
        if target not in (None, "paper"):
            raise ValueError(f"group 'paper' conflicts with target {target!r}")
        target = "paper"
    if card_profile is not None and card_profile not in CARD_PROFILE_ARGS:
        raise ValueError(f"card_profile must be one of {CARD_PROFILE_ARGS}, not {card_profile!r}")
    rp = resolve_params(params)
    if agg is not None:
        a = "max" if agg == "best" else agg
        if a not in AGGS:
            raise ValueError(f"unknown agg {agg!r}; expected best or one of {AGGS}")
        if params and "agg" in params and rp["agg"] != a:
            raise ValueError(f"agg {agg!r} and params.agg {params['agg']!r} disagree")
        rp["agg"] = a
    if lists is not None:
        if isinstance(lists, str):
            lists = [x.strip() for x in lists.split(",") if x.strip()]
        lists = list(dict.fromkeys(lists))
        bad = [x for x in lists if x not in LISTS]
        if bad or not lists:
            raise ValueError(f"unknown list(s) {bad}; known: {list(LISTS)}" if bad else "lists is empty")
    kinds_given = kinds is not None
    if kinds_given:
        kinds = _check_kinds(kinds)
        if kinds == ["reference"]:
            raise ValueError("references are searched without lists or a target")
    else:
        tk = TARGET_KINDS.get(target) if target else None
        kinds = list(tk) if tk else list(DEFAULT_KINDS)
    ex_papers, ex_citing = _check_exclude(exclude)
    k = max(1, min(MAX_K_PAPER if target == "paper" else 25, int(k)))
    filters = check_filters(filters)
    if rp["pool"] is not None:
        pool = rp["pool"]
    pool = max(1, min(int(pool), MAX_ROWS))
    if k > 25 and k > pool:  # only target=paper allows k > 25: the fused pool must hold k units
        pool = k
    pool, rpool, rerank_echo, pool_raised = _rerank_setup(rp, rerank_pool, params, reranker, pool)
    tok = getattr(store, "tokenizer", None)
    q = fts_query(query, tok)
    record_units = target is None or target in ("passage", "figure", "equation")

    degraded: list[str] = []
    skipped: dict[str, str] = {}
    if filters and not store.has_attrs():
        degraded.append("filters unavailable: no paper_attr")
        filters = None
    explicit = lists is not None
    if explicit:
        want = list(lists)
    else:
        allowed_modes = {"bm25": _LEXICAL, "dense": set(LISTS) - _LEXICAL, "hybrid": set(LISTS)}[mode]
        want = [x for x in TARGET_LISTS[target] if x in allowed_modes]
    applies = set(_APPLIES[target])
    if kinds_given and "table" not in kinds:  # table rows belong to tables: the caller's kinds exclude them
        applies -= _ROW_LISTS
    for name in [x for x in want if x not in applies]:
        degraded.append(f"{name} unavailable: it does not apply to target {target or 'record'}"
                        + (" and these kinds" if name in _ROW_LISTS and kinds_given else ""))
    want = [x for x in want if x in applies]
    if "facet" in want:  # the facet list scores the papers the other lists found: it comes last
        want = [x for x in want if x != "facet"] + ["facet"]

    # --- restrictions -------------------------------------------------------------------------------
    restricted = bool(ex_papers) or paper_id is not None or bool(filters)
    fcache: dict = {}
    pcache: dict = {}

    def allowed(pids):
        todo = [p for p in dict.fromkeys(pids) if p not in fcache]
        if todo:
            ok = store.filter_papers(todo, filters) if filters else set(todo)
            for p in todo:
                fcache[p] = p in ok and p not in ex_papers and (paper_id is None or p == paper_id)
        return {p for p in pids if fcache[p]}

    def allowed_paper(pids):  # paper-level lists: also only papers of this file
        todo = [p for p in dict.fromkeys(pids) if p not in pcache]
        if todo:
            here = store.papers_present(todo) if hasattr(store, "papers_present") else set(todo)
            for p in todo:
                pcache[p] = p in here
        return {p for p in allowed(pids) if pcache[p]}

    # --- the query vector, embedded at most once ------------------------------------------------------
    qcache: dict = {}

    def qvec():
        if "v" not in qcache:
            try:
                with tm("embed"):
                    qcache["v"] = embedder.embed_query(query)
            except Exception as e:  # EmbedError, CapExceeded: every dense list degrades, says why
                qcache["e"] = e
                qcache["v"] = None
        if qcache["v"] is None:
            raise _Unavailable(f"{type(qcache['e']).__name__}: {qcache['e']}")
        return qcache["v"]

    # --- card profile ---------------------------------------------------------------------------------
    have_cards = store.card_profiles() if hasattr(store, "card_profiles") else []
    if card_profile is None:
        cp = "card1" if "card1" in have_cards else "card0"
        if "card0" in have_cards and cp == "card0" and any(x in ("card-bm25", "card-dense") for x in want):
            degraded.append("card1 not built: card0 used")
    else:
        cp = card_profile
    card_store_profile = "card1-intext" if (cp == "card1" and rp["card_keywords"] == "in_text") else cp

    chunks: dict[str, dict] = {}
    ranked: dict[str, list] = {}
    counts: dict[str, int] = {}
    extra: dict = {}
    ran_flags = {"planner_ran": False, "rescored": False}
    dense_info: dict = {}
    cosine: dict[str, float] = {}
    facet_why: dict[str, list] = {}
    depth_eff: dict[str, int] = {}
    model_id = embedder.model_id if embedder is not None else None
    wide = legacy_group or reranker is not None or mode == "hybrid" or not record_units or return_pool

    def depth_of(name):
        if name in rp["list_depth"]:
            d = int(rp["list_depth"][name])
        elif record_units or legacy_group:  # today's depths (search() before PKG-178)
            d = pool if (wide or (name == "chunk-dense" and mode == "dense")) else k
        else:
            d = pool
        depth_eff[name] = d
        return d

    def capped_note(name, n, depth):
        degraded.append(f"{name}: the restrictions left {n} of {depth} after {MAX_ROWS} candidates")

    def take_chunks(items):
        missing = [c for c, _ in items if c not in chunks]
        if missing:
            chunks.update(store.get_chunks(missing))
        return [(c, s) for c, s in items if c in chunks]

    def dense_records(name, kind_sel, depth):
        if embedder is None:
            raise _Unavailable(embedder_error or "no embedder")
        own_kind = kind_sel in (["cite_context"], ["table_row"])
        if hasattr(store, "dense_search"):
            from .store import DenseRefused
            dp = {key: rp[key] for key in DENSE_KEYS}
            info: dict = {}

            def fetch(lim):
                inf: dict = {}
                try:
                    got = store.dense_search(model_id, qvec, kinds=kind_sel, paper_id=paper_id, filters=filters,
                                             limit=lim, params=dp, info=inf)
                except (DenseRefused, _Unavailable, _Absent):
                    raise
                except Exception as e:  # EmbedError, dimension mismatch: degrade, say why
                    raise _Unavailable(f"{type(e).__name__}: {e}")
                info.clear()
                info.update(inf)
                if inf.get("unavailable"):
                    if own_kind:  # rich records not embedded for this model: data absent
                        raise _Absent(f"no {kind_sel[0]} vectors for {model_id}")
                    raise _Unavailable(inf["unavailable"])
                if not got and own_kind and not filters and paper_id is None:
                    raise _Absent(f"no {kind_sel[0]} vectors for {model_id}")
                return got

            hold = set(ex_citing) if name in _CITED_LISTS else set()

            def post(got):
                got = take_chunks(got)
                if hold:
                    got = [(c, s) for c, s in got if (chunks[c].get("meta") or {}).get("citing_paper_id") not in hold]
                return got

            items, capped = _refill(fetch, lambda x: chunks[x[0]]["paper_id"], depth,
                                    allowed if restricted else None, post=post)
            if capped:
                capped_note(name, len(items), depth)
            for n in info.get("notes") or []:
                if n not in degraded:
                    degraded.append(n)
            if name == "chunk-dense":
                dense_info.update(info)
            return items
        # a store without dense_search: the stored vectors, exactly; restrictions before the cut
        rows = store.load_vectors(model_id, kinds=kind_sel, paper_id=paper_id)
        if not rows:
            if own_kind:
                raise _Absent(f"no {kind_sel[0]} vectors for {model_id}")
            raise _Unavailable(f"no vectors for {model_id}")
        if restricted:
            ok = allowed([r["paper_id"] for r in rows])
            rows = [r for r in rows if r["paper_id"] in ok]
        if name in _CITED_LISTS and ex_citing:
            raise _Unavailable("the citing-paper hold-out needs dense_search")
        from .vectors import dense_top
        try:
            items = dense_top(rows, qvec(), depth) if rows else []
        except _Unavailable:
            raise
        except Exception as e:
            raise _Unavailable(f"{type(e).__name__}: {e}")
        return take_chunks(items)

    def own_fts(name, search_fn, depth):
        rows, capped = _refill(search_fn, lambda r: r["paper_id"], depth, allowed if restricted else None)
        if capped:
            capped_note(name, len(rows), depth)
        for r in rows:
            chunks.setdefault(r["chunk_id"], r)
        return [(r["chunk_id"], -r["bm25"]) for r in rows]

    def lex_rows(lim):
        rows, info = lexical(store, query, kinds=kinds, paper_id=paper_id, limit=lim, filters=filters,
                             planner=planner, resolved=rp, timer=timer)
        for key in ("planner", "timings"):
            if key in info:
                extra[key] = info[key]
        for key in ran_flags:
            ran_flags[key] = ran_flags[key] or bool(info.get(key))
        degraded.extend(d for d in info.get("degraded", []) if d not in degraded)
        return rows

    def chunk_bm25(depth):
        rows, capped = _refill(lex_rows, lambda r: r["paper_id"], depth, allowed if ex_papers else None)
        if capped:
            capped_note("chunk-bm25", len(rows), depth)
        for r in rows:
            chunks[r["chunk_id"]] = r
        return [(r["chunk_id"], -r["bm25"]) for r in rows]

    def unit_of(name, raw):
        if name in _PAPER_LISTS:
            return raw
        c = chunks[raw]
        pid = c["paper_id"]
        if target == "paper":
            return pid
        if target == "section":
            return f"{pid}#{c['section_id']}" if c.get("section_id") else None
        if target == "table":
            if c["kind"] == "table_row":
                oid = (c.get("meta") or {}).get("table_object_id")
            elif c["kind"] == "table":
                oid = c.get("object_id")
            else:
                oid = None
            return f"{pid}#{oid}" if oid else None
        return raw

    from .db import CardsUnavailable
    for name in want:
        if rp["list_weights"].get(name, 1.0) == 0.0:  # weight 0: the list is off (not fetched)
            counts[name] = 0
            depth_eff[name] = int(rp["list_depth"].get(name, pool))
            continue
        depth = depth_of(name)
        stage_name = "dense" if name == "chunk-dense" else ("fts" if name == "chunk-bm25" else "lists")
        try:
            with tm(stage_name):
                if name == "chunk-bm25":
                    items = chunk_bm25(depth)
                elif name == "chunk-dense":
                    items = dense_records(name, kinds, depth)
                    cosine.update(dict(items))
                elif name == "cited-bm25":
                    if not store.has_kind("cite_context"):
                        raise _Absent("no citation contexts in the index")
                    items = own_fts(name, lambda lim: store.context_search(q, limit=lim, exclude_citing=ex_citing or None),
                                    depth)
                elif name == "row-bm25":
                    if not store.has_kind("table_row"):
                        raise _Absent("no table rows in the index")
                    items = own_fts(name, lambda lim: store.row_search(q, limit=lim, paper_id=paper_id), depth)
                elif name == "cited-dense":
                    items = dense_records(name, ["cite_context"], depth)
                elif name == "row-dense":
                    items = dense_records(name, ["table_row"], depth)
                elif name == "card-bm25":
                    if card_store_profile not in have_cards:
                        raise _Absent(f"no {card_store_profile} cards")
                    cq = ftsplan.fts_string(ftsplan.query_tokens(query, ftsplan.DEFAULT_TOKENIZER))
                    rows, capped = _refill(lambda lim: store.card_search(cq, profile=card_store_profile, limit=lim,
                                                                         paper_id=paper_id),
                                           lambda r: r["paper_id"], depth, allowed_paper)
                    if capped:
                        capped_note(name, len(rows), depth)
                    items = [(r["paper_id"], -r["bm25"]) for r in rows]
                elif name == "card-dense":
                    if embedder is None:
                        raise _Unavailable(embedder_error or "no embedder")
                    if card_store_profile not in have_cards or store.cards_dir() is None:
                        raise _Absent(f"no {card_store_profile} cards")
                    from .cards import DenseCardsUnavailable, card_vector_dir, dense_cards
                    vdir = card_vector_dir(store.path.parent, card_store_profile, model_id)
                    if not vdir.is_dir():
                        raise _Absent(f"no {card_store_profile} card vectors for {model_id}")
                    keep = None
                    if restricted:
                        ok_set = set(store.papers_matching(filters)) if filters else None

                        def keep(p, ok_set=ok_set):
                            return p not in ex_papers and (paper_id is None or p == paper_id) and \
                                (ok_set is None or p in ok_set)
                    digest = store.card_digest(card_store_profile)
                    try:
                        items, capped = _refill(lambda lim: dense_cards(vdir, qvec, lim, digest=digest, keep=keep),
                                                lambda x: x[0], depth, allowed_paper)
                    except DenseCardsUnavailable as e:
                        raise _Unavailable(str(e))
                    if capped:
                        capped_note(name, len(items), depth)
                else:  # facet: boost-only, over the papers the other lists found
                    from . import facetmatch
                    m = facetmatch.match(store, query)
                    if m is None:
                        raise _Absent("no facet table (no enrich profile)")
                    cands = {unit_of(n, raw) for n, its in ranked.items() for raw, _ in its}
                    cands.discard(None)
                    cands = allowed_paper(sorted(cands))
                    ranked_p, notes = facetmatch.rank(store, m, cands, score=rp["facet_score"],
                                                      kind_weights=rp["facet_kind_weights"],
                                                      keywords=rp["facet_keywords"])
                    degraded.extend(x for x in notes if x not in degraded)
                    if want == ["facet"]:
                        degraded.append("facet list is boost-only; combine with another list")
                    # not cut at a depth: the candidates bound it, and a cut would split a block of tied scores
                    depth_eff[name] = len(ranked_p)
                    for p, _, why in ranked_p:
                        facet_why[p] = [dict(w, fidelity=f"enrich:{m.get('profile_id')}") for w in why]
                    items = [(p, s) for p, s, _ in ranked_p]
        except CardsUnavailable as e:
            degraded.append(f"{name} unavailable: {e}")
            continue
        except (_Unavailable, _Absent) as e:
            note = f"{name} unavailable: {e}"
            if explicit or isinstance(e, _Unavailable):
                degraded.append(note)
            else:
                skipped[name] = str(e)
            continue
        ranked[name] = items
        counts[name] = len(items)

    if mode == "dense" and not explicit and not any(counts.get(x) for x in ranked if x not in _LEXICAL):
        if "chunk-bm25" in applies and "chunk-bm25" not in ranked:
            degraded.append("dense lists returned nothing: lexical lists instead")
            depth_eff["chunk-bm25"] = pool
            ranked["chunk-bm25"] = chunk_bm25(pool)
            counts["chunk-bm25"] = len(ranked["chunk-bm25"])

    # --- units of the target -----------------------------------------------------------------------
    by_unit: dict[str, list] = {}  # unit -> [(raw rank in a list, record id)]
    unit_ranked: dict[str, list] = {}
    for name, items in ranked.items():
        out_items = []
        for r, (raw, sc) in enumerate(items, 1):
            u = unit_of(name, raw) if not legacy_group else raw
            if u is None:
                continue
            out_items.append((u, sc))
            if name not in _PAPER_LISTS:
                by_unit.setdefault(u, []).append((r, raw))
        unit_ranked[name] = out_items
    weights = {name: rp["list_weights"].get(name, 1.0) for name in unit_ranked}
    with tm("fusion"):
        fused, list_ranks = fuse(unit_ranked, form=rp["fusion"], k=rp["rrf_k"], weights=weights, agg=rp["agg"],
                                 tied=("facet",))
    order = [u for u, _ in fused]
    pool_order = order[:pool * max(1, len(unit_ranked))]
    if sum(1 for x in unit_ranked if unit_ranked[x]) > 1:
        order = order[:pool]  # as today's hybrid: the fused pool
    score = dict(fused)

    # --- the best record of each unit ----------------------------------------------------------------
    def support(u):
        recs = sorted(set(by_unit.get(u, [])), key=lambda x: (x[0], x[1]))
        return list(dict.fromkeys(cid for _, cid in recs))

    def best_record(u, sup):
        if legacy_group or record_units:
            return chunks.get(u)
        own = [c for c in sup if chunks[c]["kind"] != "cite_context"]
        if target == "table":
            pid, oid = u.split("#", 1)
            for c in own:
                if chunks[c]["kind"] == "table" and chunks[c].get("object_id") == oid:
                    return chunks[c]
            got = store.object_records("table", [(pid, oid)]) if hasattr(store, "object_records") else {}
            if (pid, oid) in got:
                return got[(pid, oid)]
        if own:
            return chunks[own[0]]
        if target == "paper":
            got = store.paper_records([u]) if hasattr(store, "paper_records") else {}
            return got.get(u)
        return chunks[sup[0]] if sup else None

    def unit_records(units):
        out = {}
        for u in units:
            sup = support(u)
            out[u] = (best_record(u, sup), sup)
        return out

    cards_shown: dict = {}

    def cards_for(pids):
        prof = card_store_profile if card_store_profile in have_cards else ("card0" if "card0" in have_cards else None)
        if prof is None or not pids:
            return {}
        try:
            got = store.get_cards(pids, prof)
        except CardsUnavailable as e:
            note = f"cards unavailable: {e}"
            if note not in degraded:
                degraded.append(note)
            return {}
        cards_shown.update({p: prof for p in got})
        return got

    rr_score: dict[str, float] = {}
    rerank_model = None
    recs_cache: dict = {}
    rr_info: dict = {}
    if reranker is not None and order:
        rcut = pool if rpool is None else rpool
        cand = order[:rcut]
        tail = order[rcut:]
        recs_cache.update(unit_records(cand))
        cand = [u for u in cand if recs_cache[u][0] is not None]
        _rerank_notes(degraded, reranker, rpool, len(cand))
        cards = cards_for(cand) if target == "paper" else {}
        card_chars, body_chars = _paper_doc_budget(rp["rerank_doc_chars"])
        docs = []
        for u in cand:
            b = recs_cache[u][0]
            if target == "paper":
                card = (cards.get(u) or {}).get("text") or ""
                docs.append((card[:card_chars] + "\n" if card else "") + f"{b['header'] or ''}\n"
                            + (b["body"] or "")[:body_chars])
            else:
                docs.append(f"{b['header'] or ''}\n{b['body'] or ''}")
        try:
            with tm("rerank"):
                sc, eff_chars = _run_rerank(reranker, query, docs, rp["rerank_doc_chars"])
            rr_score = dict(zip(cand, sc))
            pos = {u: i for i, u in enumerate(cand)}
            order = sorted(cand, key=lambda u: (-rr_score[u], pos[u]))
            if rpool is not None:
                order += tail  # beyond the rerank pool: fused order
            rerank_model = reranker.model_id
            rr_info = {"model": reranker.model_id, "source": getattr(reranker, "source", None), "pool": rcut,
                       "docs": len(cand), "doc_chars": eff_chars}
        except Exception as e:  # unavailable reranker: fused order stands
            degraded.append(f"rerank unavailable: {type(e).__name__}: {e}")
            rr_score = {}

    paper_count: dict[str, int] = {}
    if legacy_group:
        order, paper_count = _group([u for u in order if u in chunks], chunks, k)
    top = order[:k]
    recs = {u: recs_cache[u] for u in top if u in recs_cache}
    recs.update(unit_records([u for u in top if u not in recs]))
    top = [u for u in top if recs[u][0] is not None]
    cards = cards_for(top) if target == "paper" else {}
    hits = []
    for u in top:
        b, sup = recs[u]
        h = _chunk_hit(b, max_chars)
        h["score"] = rr_score[u] if rr_score and u in rr_score else score.get(u)
        if rr_score:
            h["fused_score"] = score.get(u)  # the fused scale, beside the reranker's (C-rule PKG-179)
            if u not in rr_score:
                h["reranked"] = False  # beyond the rerank pool: score is the fused score
        h["ranks"] = {name: list_ranks[name][u] for name in unit_ranked if u in list_ranks[name]}
        if record_units or legacy_group:
            if u in cosine:
                h["ranks"]["cosine"] = round(cosine[u], 5)
            if legacy_group:
                h["paper_hits"] = paper_count[chunks[u]["paper_id"]]
        else:
            h["unit"] = target
            h["unit_id"] = u
            h["support"] = sup[:3]
        if target == "section":
            h["section_id"] = u.split("#", 1)[1]
        if target == "table":
            h["table_id"] = u.split("#", 1)[1]
        if target == "paper":
            h["paper_hits"] = len(sup)
            if u in cards:
                text, cut = _cut(cards[u]["text"], max_chars)
                h["card"] = {"text": text, "truncated": cut, "fidelity": cards[u]["fidelity"],
                             "profile": cards_shown[u]}
            if u in facet_why:
                h["facets_matched"] = facet_why[u]
        hits.append(h)

    ran_names = [x for x in ranked if rp["list_weights"].get(x, 1.0) > 0 and ranked[x]]  # fetched, weighted, non-empty
    ran_lex = any(x in _LEXICAL for x in ran_names)
    ran_dense = any(x not in _LEXICAL for x in ran_names)
    ran = "hybrid" if ran_lex and ran_dense else ("dense" if ran_dense else "bm25")
    if rerank_model:
        ran += "+rerank"
    out = {"mode": ran, "query": query, "target": target, "hits": hits, "lists": counts}
    if ran.split("+")[0] != mode or degraded:
        out["requested_mode"] = mode
    if degraded:
        out["degraded"] = degraded
    if skipped:
        out["skipped"] = skipped
    if model_id and ran_dense:
        out["model"] = model_id
    if rerank_model:
        out["rerank_model"] = rerank_model
    _rerank_out(out, reranker, rpool, bool(rerank_model))
    if group:
        out["group"] = group
    if filters:
        out["filters"] = filters
    if ex_papers or ex_citing:
        out["exclude"] = {"paper_ids": len(ex_papers), "citing_paper_ids": len(ex_citing)}
    if any(x.startswith("card") for x in ranked) or cards_shown:
        out["card_profile"] = card_store_profile
    out.update(extra)
    if return_pool:
        out["pool"] = pool_order
    eff = {**{key: v for key, v in rp.items() if key not in RERANK_KEYS}, "pool": pool, "planner": planner,
           "tokenizer": tok, "planner_ran": ran_flags["planner_ran"],
           "bm25_rescored": ran_flags["rescored"], "requested": _requested(params, rerank_pool), "lists": list(want),
           "target": target, "card_profile": card_store_profile,
           "card_keywords": rp["card_keywords"] if cp == "card1" else None,
           "facet_keywords": rp["facet_keywords"] if "facet" in want else None,
           "list_weights": {name: float(rp["list_weights"].get(name, 1.0)) for name in want},
           "list_depth": {name: depth_eff.get(name, pool) for name in want},
           "facet_kind_weights": ({**_facet_weights(), **rp["facet_kind_weights"]}
                                  if rp["facet_score"] == "idf_kind" else None)}
    if not ran_flags["rescored"]:
        eff["bm25_k1"], eff["bm25_b"] = ftsplan.BM25_K1, ftsplan.BM25_B
    if hasattr(store, "column_weights"):
        eff["bm25_column_weights"] = store.column_weights(rp["bm25_weights"])
    for key in DENSE_KEYS:
        eff[key] = dense_info.get(key) if dense_info else None
    if dense_info:
        eff["dense"] = {key: v for key, v in dense_info.items() if key not in DENSE_KEYS and key != "notes"}
    if rerank_echo:
        eff.update(_rerank_echo(rr_info, pool_raised))
    if k > 25:
        eff["k"] = k  # the effective k (PKG-183); absent at today's sizes so default outputs stay byte-identical
    out["params"] = eff
    return out


def _paper_doc_budget(doc_chars: int | None) -> tuple[int, int]:
    """Card and body characters of a paper unit's rerank document: 60 % / 40 % of ``params.rerank_doc_chars``
    when it is set (1 200 / 800 at 2 000), else today's ``PAPER_DOC_CARD_CHARS`` / ``PAPER_DOC_BODY_CHARS``."""
    if doc_chars is None:
        return PAPER_DOC_CARD_CHARS, PAPER_DOC_BODY_CHARS
    card = round(doc_chars * 0.6)
    return card, doc_chars - card


def _facet_weights() -> dict:
    from .facetmatch import DEFAULT_KIND_WEIGHTS
    return dict(DEFAULT_KIND_WEIGHTS)


class _Unavailable(Exception):
    """A list that cannot run as asked (no embedder, embedding failed, stale vectors): ``degraded``."""


class _Absent(Exception):
    """A list whose data is not in the index (no cards, contexts, rows, facets): ``degraded`` when the
    list was requested, ``skipped`` when a target added it by default."""
