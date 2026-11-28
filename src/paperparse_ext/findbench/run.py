"""findbench runner: search variants over the frozen queries -> one run file per variant.

Sequential and deterministic: every variant sees the non-dropped queries in the same seeded
order, so a variant that stops early has scored an unbiased subset. Resumable per (variant, qid).
A result whose mode differs from the requested one (degraded) is never written.

PKG-20261127-181: variants files ``findbench-variants/3`` (``findbench-variants/2`` still loads and runs
exactly as before through ``run``). A v3 variant is ``{name, step, target_from_query, lists, mode, embedder,
vector_form: {dims, dtype} | null, text_form, first_stage, card_profile, agg, rerank: {model,
endpoint_profile | hosted, pool, input} | null, sets, baseline}`` plus the optional sweep hooks ``params``
(passed to ``search()`` unchanged), ``db``, ``chunk_variant``, ``vector_set``, ``pool``, ``add_kinds`` and
``paper_mode`` (the derived ``<name>@paper`` variant: evidence queries searched inside their gold paper).
``run_variants`` runs them over the queries: the query's ``exclude`` is passed to ``search()`` (citation
hold-out), the target comes from the query (``LADDER_TARGETS``), ``k`` = 25 hits are scored and
``return_pool`` gives the fused unit order for Recall@pool / Recall@100 (with ``gold_units``: the gold
expressed as this variant's units), ``timings`` gives the per-stage milliseconds. Query vectors come from
``QvecCache`` (``bench/sets/qvecs/<slug>.npy`` + ``<slug>.ids.json``, keyed by the sha256 of the text
sent), so no embedder is needed once they are cached. A variant whose effective embedder or reranker is
not the requested local model, or whose result degrades (a requested list unavailable, another mode),
is a failed variant: its lines stop there and ``run-meta.json`` says why.

PKG-20261128-191: ``paper_subset`` (a path relative to the index, e.g. ``bench/hosted-subset.json``; exact search
only: ``first_stage`` ``exact`` / ``flat``) scores the variant on the papers of that subset only. Every other paper is
passed to ``search()`` as excluded, so the restriction is applied before the cut (``corpus.search._refill`` fetches
deeper until the depth is filled with subset papers; with an exact first stage the result is the exact ranking over
the subset). Queries with a gold paper outside the subset are not planned (``subset_skipped`` in ``run-meta.json``).
The subset's sha256 is part of the variant's content signature.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

__all__ = ["load_queries", "load_variants", "kinds_for", "query_text", "query_order", "run",
           "missing_gold", "BY_TARGET", "RETRIES", "RETRY_PAUSE_S", "VARIANTS_SCHEMA", "VARIANTS_SCHEMA_V3",
           "run_variants", "check_variant_v3", "LADDER_TARGETS", "QvecCache", "CachedEmbedder", "vector_set_of",
           "lists_for", "target_for", "SCORE_K", "POOL_KEEP", "subset_ids"]

VARIANTS_SCHEMA = "findbench-variants/2"
# Bump when run.py, metrics.py, report.py or judge.py change what a ladder run line holds or how it is scored
# (the bench stage's code hash reads it instead of hashing these shared modules whole).
FINDBENCH_FORMAT = 1
VARIANTS_SCHEMA_V3 = "findbench-variants/3"
RETRIES = 3
RETRY_PAUSE_S = 20.0
BY_TARGET = {
    "passage": None,
    "result": ["table", "passage"],
    "figure": ["figure"],
    "equation": ["equation"],
    "table": ["table"],  # PKG-180: QS-S questions about a table
    "section": ["passage", "table", "equation", "figure"],
    "paper": ["paper", "passage", "table", "figure"],
}

_sleep: Callable[[float], None] = time.sleep   # patched in tests


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_queries(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def load_variants(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["variants"] if isinstance(data, dict) else data
    if isinstance(data, dict) and data.get("schema") == VARIANTS_SCHEMA_V3:
        names = [v["name"] for v in rows]
        if len(set(names)) != len(names):
            raise ValueError("duplicate variant names")
        return [check_variant_v3(v) for v in rows]
    if isinstance(data, dict) and data.get("schema") not in (None, VARIANTS_SCHEMA):
        raise ValueError(f"variants schema {data.get('schema')!r}, expected {VARIANTS_SCHEMA} or {VARIANTS_SCHEMA_V3}")
    names = [v["name"] for v in rows]
    if len(set(names)) != len(names):
        raise ValueError("duplicate variant names")
    for v in rows:
        if v["mode"] not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"{v['name']}: unknown mode {v['mode']!r}")
        if v.get("kinds", "all") not in ("all", "by_target"):
            raise ValueError(f"{v['name']}: kinds must be 'all' or 'by_target'")
        rr = v.get("rerank")
        if rr is not None and rr.get("input", "plain") not in ("plain", "labelled", "alex"):
            raise ValueError(f"{v['name']}: unknown rerank input {rr.get('input')!r}")
    return rows


def kinds_for(variant: dict, q: dict) -> list[str] | None:
    if variant.get("kinds", "all") == "all":
        return None
    target = q.get("target") or "passage"
    if target not in BY_TARGET:
        raise ValueError(f"{q.get('qid')}: unknown target {target!r}")
    k = BY_TARGET[target]
    return None if k is None else list(k)


def query_text(variant: dict, q: dict) -> str | None:
    field = variant.get("query_field", "query")
    if field == "query":
        return q.get("query")
    if field.startswith("variants."):
        return (q.get("variants") or {}).get(field.split(".", 1)[1]) or None
    raise ValueError(f"{variant['name']}: unknown query_field {field!r}")


def query_order(queries: Sequence[dict], seed: int) -> list[dict]:
    """Non-dropped queries, sorted by qid, then shuffled with ``seed``."""
    keep = sorted((q for q in queries if q.get("status") != "dropped"), key=lambda q: q["qid"])
    random.Random(seed).shuffle(keep)
    return keep


def missing_gold(store, queries: Sequence[dict]) -> list[str]:
    miss: list[str] = []
    seen: set[str] = set()
    for q in queries:
        if q.get("status") == "dropped":
            continue
        for cid in (q.get("gold") or {}).get("chunk_ids") or []:
            if cid not in seen:
                seen.add(cid)
                if store.get_chunk(cid) is None:
                    miss.append(cid)
    return miss


def _done_qids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.add(json.loads(line)["qid"])
            except (ValueError, KeyError):
                continue
    return out


def _embed_cfg(store):
    import os
    from paperparse_ext.corpus.embed import embed_config
    have = list(store.vector_models())
    if not os.environ.get("PAPERPARSE_EMBED_MODEL") and len(have) == 1:  # the model the corpus was embedded with
        model, _, dim = have[0].partition("@")
        return embed_config(model, int(dim) if dim else None)
    return embed_config()


def _is_v3(path: Path) -> bool:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return isinstance(data, dict) and data.get("schema") == VARIANTS_SCHEMA_V3


def _run_v3_file(*, db, queries, vrows, out, only, max_chars, order_seed, log) -> int:
    """``run`` with a v3 file: cached query vectors (``<db dir>/bench/sets/qvecs``) and local rerankers only."""
    from paperparse_ext.corpus.db import open_db
    from paperparse_ext.corpus.rerank import query_reranker
    if only:
        vrows = [v for v in vrows if v["name"] in set(only)]
    store = open_db(db)
    try:
        cache = QvecCache(Path(db).parent / "bench" / "sets" / "qvecs")
        embs = {v["name"]: (CachedEmbedder(cache, v["embedder"], dims=(v.get("vector_form") or {}).get("dims")), "")
                for v in vrows if v.get("embedder")}
        rrs = {}
        for v in vrows:
            if v.get("rerank"):
                rr, src, why = query_reranker(v["rerank"]["model"], allow_fallback=False)
                rrs[v["name"]] = (rr, src, why)
        run_variants(store, load_queries(queries), vrows, Path(out), embedders=embs, rerankers=rrs,
                     max_chars=max_chars, order_seed=order_seed, log=log)
        return 0
    finally:
        store.close()


def run(*, db: Path, queries: Path, variants: Path, out: Path, only: Sequence[str] | None = None,
        k: int = 25, max_chars: int = 1200, max_usd: float = 0.50, order_seed: int = 20261125,
        transport=None, ledger: Path | None = None, log=None) -> int:
    """Run the variants; returns the exit code (0 ok, 2 usage / missing gold)."""
    from paperparse_ext.corpus.db import EmbedCache, open_db
    from paperparse_ext.corpus.embed import Embedder, OpenRouterClient, default_cache_path, load_key
    from paperparse_ext.corpus.rerank import OpenRouterReranker
    from paperparse_ext.corpus.search import search
    from paperparse_ext.corpus.spend import Budget

    from .rerank_input import InputFormReranker

    def say(msg: str) -> None:
        if log:
            log(msg)

    out = Path(out)
    vrows = load_variants(variants)
    if _is_v3(variants):
        return _run_v3_file(db=db, queries=queries, vrows=vrows, out=out, only=only, max_chars=max_chars,
                            order_seed=order_seed, log=log)
    if only:
        unknown = [n for n in only if n not in {v["name"] for v in vrows}]
        if unknown:
            say(f"unknown variant(s): {unknown}")
            return 2
        vrows = [v for v in vrows if v["name"] in set(only)]
    qs = load_queries(queries)
    store = open_db(db)
    try:
        miss = missing_gold(store, qs)
        if miss:
            say(f"{len(miss)} gold chunk id(s) not in the db (re-parsed corpus?): {miss[:10]}")
            return 2
        order = query_order(qs, order_seed)
        out.mkdir(parents=True, exist_ok=True)
        meta_path = out / "run-meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        meta.update({"schema": "findbench-run/1", "variants_file": str(variants),
                     "variants_sha256": sha256_file(variants), "queries_file": str(queries),
                     "queries_sha256": sha256_file(queries), "db": str(db), "counts": store.counts(),
                     "k": k, "max_chars": max_chars, "order_seed": order_seed,
                     "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        meta.setdefault("variants", {})

        budget = Budget(ledger, command_cap=max_usd)
        key = load_key()
        client = OpenRouterClient(key, transport=transport) if key else None
        embedder = None
        if key and any(v["mode"] != "bm25" for v in vrows):
            embedder = Embedder(_embed_cfg(store), client, budget, EmbedCache(default_cache_path()))
        rerankers: dict[tuple, InputFormReranker] = {}
        sections: dict[str, str | None] = {}

        def section_of(cid: str) -> str | None:
            if cid not in sections:
                c = store.get_chunk(cid)
                sections[cid] = c.get("section_id") if c else None
            return sections[cid]

        for v in vrows:
            name = v["name"]
            rr = v.get("rerank")
            vm = {"status": "ok", "n_done": 0, "reason": None, "cost_usd": 0.0,
                  "rerank_model": rr["model"] if rr else None, "input": rr.get("input", "plain") if rr else None,
                  "max_hits": 0}
            meta["variants"][name] = vm
            needs_key = v["mode"] != "bm25" or rr is not None
            if needs_key and not key:
                vm.update(status="unavailable", reason="no key")
                say(f"{name}: unavailable (no key)")
                continue
            reranker = None
            if rr:
                rk = (rr["model"], rr.get("input", "plain"))
                if rk not in rerankers:
                    rerankers[rk] = InputFormReranker(OpenRouterReranker(client, budget, rr["model"]), rk[1])
                reranker = rerankers[rk]
            expected = v["mode"] + ("+rerank" if reranker else "")
            emb = embedder if v["mode"] != "bm25" else None
            path = out / f"{name}.jsonl"
            done = _done_qids(path)
            vm["n_done"] = len(done)
            spent0 = budget.spent
            types = v.get("types")
            for q in order:
                if types and q.get("type") not in types:
                    continue
                text = query_text(v, q)
                if not text or q["qid"] in done:
                    continue
                tries = 0
                while True:
                    t0 = time.perf_counter()
                    try:
                        res = search(store, text, k=k, max_chars=max_chars, kinds=kinds_for(v, q),
                                     pool=int(v.get("pool", 50)), mode=v["mode"], embedder=emb,
                                     embedder_error=None if emb else "no embedder", reranker=reranker)
                    except ValueError as e:  # e.g. a query without searchable words
                        res = {"mode": expected, "hits": [], "error": str(e)}
                    latency = (time.perf_counter() - t0) * 1000.0
                    if res["mode"] == expected:
                        break
                    if reranker is not None and tries < RETRIES:
                        tries += 1
                        _sleep(RETRY_PAUSE_S)
                        continue
                    break
                if res["mode"] != expected:
                    vm.update(status="partial",
                              reason=f"returned {res['mode']!r} at {q['qid']}: " + "; ".join(res.get("degraded") or []))
                    say(f"{name}: partial after {vm['n_done']} ({vm['reason']})")
                    break
                hits = [{"rank": i, "chunk_id": h["chunk_id"], "paper_id": h["paper_id"],
                         "section_id": section_of(h["chunk_id"]), "kind": h["kind"], "object_id": h.get("object_id"),
                         "score": h.get("score"), "text": h.get("text")}
                        for i, h in enumerate(res["hits"], 1)]
                line = {"qid": q["qid"], "variant": name, "mode": res["mode"], "latency_ms": round(latency, 3),
                        "hits": hits}
                if res.get("error"):
                    line["error"] = res["error"]
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                vm["n_done"] += 1
                vm["max_hits"] = max(vm["max_hits"], len(hits))
            vm["cost_usd"] = round(budget.spent - spent0, 8)
            say(f"{name}: {vm['status']} n={vm['n_done']}")
        meta["deep"] = 25
        meta["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta["cost_usd"] = round(budget.spent, 8)
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        return 0
    finally:
        store.close()


# --- findbench-variants/3 (PKG-20261127-181) ---------------------------------------------------------

SCORE_K = 25          # hits scored per query
POOL_KEEP = 200       # fused units kept per line for Recall@pool / Recall@100
V3_MODES = ("bm25", "dense", "hybrid")
V3_KEYS = {"name", "step", "target_from_query", "target", "lists", "mode", "embedder", "vector_form", "text_form",
           "first_stage", "card_profile", "agg", "rerank", "sets", "baseline", "params", "db", "chunk_variant",
           "vector_set", "pool", "add_kinds", "paper_mode", "planner", "query_field", "note", "derived_from",
           "query_template", "paper_subset"}
TEXT_FORMS = ("hdr", "nohdr", "hdr_llm", "hdr_ctx")
FIRST_STAGE_TYPES = (None, "exact", "flat", "hnsw", "binary", "ivfpq")
# query target -> (search target, kinds); kinds None = the target's own (corpus.search.TARGET_KINDS)
LADDER_TARGETS = {
    "passage": (None, ("paper", "passage", "table", "equation", "figure")),
    "result": ("table", None),
    "table": ("table", None),
    "figure": ("figure", None),
    "equation": ("equation", None),
    "section": ("section", ("passage", "table", "equation", "figure")),
    "paper": ("paper", None),
}
_LEXICAL_LISTS = {"chunk-bm25", "card-bm25", "cited-bm25", "row-bm25", "facet"}
_ROW_LISTS = {"row-bm25", "row-dense"}


def check_variant_v3(v: dict) -> dict:
    """A v3 variant, validated (ValueError naming the field)."""
    from paperparse_ext.corpus.search import AGGS, LISTS
    name = v.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("a variant needs a name")
    bad = set(v) - V3_KEYS
    if bad:
        raise ValueError(f"{name}: unknown field(s) {sorted(bad)}")
    if v.get("mode") not in V3_MODES:
        raise ValueError(f"{name}: unknown mode {v.get('mode')!r}")
    lists = v.get("lists")
    if not isinstance(lists, list) or not lists or any(x not in LISTS for x in lists):
        raise ValueError(f"{name}: lists must be a non-empty list of {list(LISTS)}")
    if any(x not in _LEXICAL_LISTS for x in lists) and not v.get("embedder"):
        raise ValueError(f"{name}: dense lists need an embedder")
    vf = v.get("vector_form")
    if vf is not None:
        if not isinstance(vf, dict) or set(vf) - {"dims", "dtype"} or vf.get("dtype", "float16") not in ("float16", "int8"):
            raise ValueError(f"{name}: vector_form must be {{dims, dtype: float16 | int8}} or null")
        if vf.get("dims") is not None and (not isinstance(vf["dims"], int) or vf["dims"] <= 0):
            raise ValueError(f"{name}: vector_form.dims must be a positive integer")
    if v.get("text_form", "hdr") not in TEXT_FORMS:
        raise ValueError(f"{name}: text_form must be one of {TEXT_FORMS}")
    if v.get("first_stage") not in FIRST_STAGE_TYPES:
        raise ValueError(f"{name}: first_stage must be one of {FIRST_STAGE_TYPES}")
    if v.get("card_profile") not in (None, "card0", "card1"):
        raise ValueError(f"{name}: card_profile must be card0, card1 or null")
    if v.get("agg") not in (None, "best", *AGGS):
        raise ValueError(f"{name}: agg must be one of {AGGS}")
    rr = v.get("rerank")
    if rr is not None:
        if not isinstance(rr, dict) or not rr.get("model"):
            raise ValueError(f"{name}: rerank needs a model")
        if rr.get("input", "plain") not in ("plain", "labelled", "alex"):
            raise ValueError(f"{name}: unknown rerank input {rr.get('input')!r}")
        if not isinstance(rr.get("pool", 100), int) or rr.get("pool", 100) <= 0:
            raise ValueError(f"{name}: rerank.pool must be a positive integer")
    if v.get("params") is not None and not isinstance(v["params"], dict):
        raise ValueError(f"{name}: params must be an object")
    if v.get("sets") is not None and not (isinstance(v["sets"], list) and all(isinstance(x, str) for x in v["sets"])):
        raise ValueError(f"{name}: sets must be a list of set names or null")
    if v.get("paper_subset") is not None:
        if not isinstance(v["paper_subset"], str) or not v["paper_subset"]:
            raise ValueError(f"{name}: paper_subset must be a file path relative to the index")
        if v.get("first_stage") not in ("exact", "flat"):
            raise ValueError(f"{name}: paper_subset needs an exact first stage (first_stage exact)")
    return dict(v)


def subset_ids(store, v: dict) -> tuple[set, str]:
    """``(paper ids, sha256)`` of a variant's ``paper_subset`` file (relative to the store's index directory)."""
    from .hosted_subset import load_subset
    root = Path(getattr(store, "path", None) or ".").parent
    p = Path(v["paper_subset"])
    rec = load_subset(p if p.is_absolute() else root / p)
    return set(rec["paper_ids"]), rec["sha256"]


def _subset_vectors_mismatch(store, v: dict, sha: str) -> str | None:
    """A hosted arm on the subset must read vectors made for exactly that subset (``meta.json papers.sha256``)."""
    from paperparse_ext.corpus import models
    if not v.get("embedder"):
        return None
    sp = models.spec(v["embedder"])
    if sp.local or not sp.known:
        return None  # local arms hold every pilot paper (an id outside the registry is not a comparison arm)
    vset = vector_set_of(v)
    mp = Path(getattr(store, "path", None) or ".").parent / "vectors" / vset / "meta.json"
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"vectors/{vset}/meta.json unreadable"
    got = (meta.get("papers") or {}).get("sha256")
    if got != sha:
        return (f"vectors/{vset} were made for {'another subset' if got else 'no subset'} ({str(got)[:12]}), not "
                f"{sha[:12]}: embed the arm again for the current bench/hosted-subset.json")
    return None


def _all_papers(store) -> list[str]:
    conn = getattr(store, "conn", None)
    if conn is None:
        raise ValueError("paper_subset needs a SQLite store (its paper table)")
    return [r[0] for r in conn.execute("SELECT paper_id FROM paper ORDER BY paper_id")]


def vector_set_of(v: dict) -> str | None:
    """The vector set a v3 variant searches: ``vector_set`` when given, else ``<slug>[~form][@dims][.i8]``."""
    if v.get("vector_set"):
        return v["vector_set"]
    if not v.get("embedder"):
        return None
    from paperparse_ext.corpus.vectors import slug
    name = slug(v["embedder"])
    form = v.get("text_form") or "hdr"
    if form != "hdr":
        name += f"~{form}"
    if v.get("chunk_variant"):
        name += f"+{v['chunk_variant']}"
    vf = v.get("vector_form") or {}
    if vf.get("dims"):
        name += f"@{vf['dims']}"
    if vf.get("dtype") == "int8":
        name += ".i8"
    return name


def target_for(v: dict, q: dict) -> tuple[str | None, list[str] | None]:
    """``(search target, kinds)`` for a query under a v3 variant."""
    if v.get("target_from_query", True):
        t = q.get("target") or "passage"
        if t not in LADDER_TARGETS:
            raise ValueError(f"{q.get('qid')}: unknown target {t!r}")
        target, kinds = LADDER_TARGETS[t]
    else:
        target, kinds = v.get("target"), None
    if kinds is not None or v.get("add_kinds"):
        from paperparse_ext.corpus.search import DEFAULT_KINDS, TARGET_KINDS
        base = list(kinds) if kinds is not None else list(TARGET_KINDS.get(target) or DEFAULT_KINDS)
        if target in (None, "section", "paper"):
            base += [k for k in (v.get("add_kinds") or []) if k not in base]
        kinds = base
    return target, kinds


def lists_for(v: dict, target: str | None, kinds: list[str] | None) -> list[str]:
    """The variant's lists that apply to this target (``corpus.search``'s rules)."""
    from paperparse_ext.corpus.search import _APPLIES
    ok = set(_APPLIES[target])
    if kinds is not None and "table" not in kinds:
        ok -= _ROW_LISTS
    return [x for x in v["lists"] if x in ok]


def _expected_mode(lists: Sequence[str]) -> str:
    lex = any(x in _LEXICAL_LISTS for x in lists)
    dense = any(x not in _LEXICAL_LISTS for x in lists)
    return "hybrid" if lex and dense else ("dense" if dense else "bm25")


def _gold_units(store, q: dict, target: str | None, cache: dict, chunk_ids=None) -> list[str]:
    """The query's gold as unit ids of ``target`` (records, ``pid#sid``, ``pid#oid`` or papers); ``chunk_ids``:
    the gold records in this store (mapped through ``gold.block_ids`` for a chunk / db variant)."""
    g = q.get("gold") or {}
    cids = list(g.get("chunk_ids") or []) if chunk_ids is None else list(chunk_ids)
    if target == "paper":
        return list(g.get("paper_ids") or [])
    if target == "section":
        return [f"{p}#{s}" for p, s in (g.get("sections") or [])]
    if target == "table":
        out = []
        for cid in cids:
            if cid not in cache:
                cache[cid] = store.get_chunk(cid)
            c = cache[cid]
            if c and c.get("kind") == "table" and c.get("object_id"):
                out.append(f"{c['paper_id']}#{c['object_id']}")
            elif c and c.get("kind") == "table_row":
                oid = (c.get("meta") or {}).get("table_object_id")
                if oid:
                    out.append(f"{c['paper_id']}#{oid}")
        return list(dict.fromkeys(out))
    return cids


class BlockMap:
    """``gold.block_ids`` → the records of another chunking (a ``chunk_variant`` / ``db`` store) whose parser
    blocks overlap them, restricted to the kinds the query searches (addendum C-rules PKG-180/181)."""

    def __init__(self, store):
        self.store = store
        self._by_paper: dict[str, list[tuple[str, str, set]]] = {}

    def _paper(self, pid: str):
        if pid not in self._by_paper:
            rows = self.store.conn.execute("SELECT chunk_id, kind, block_ids FROM chunk WHERE paper_id = ? "
                                           "ORDER BY chunk_id", (pid,)).fetchall()
            self._by_paper[pid] = [(r[0], r[1], set(json.loads(r[2] or "[]"))) for r in rows]
        return self._by_paper[pid]

    def gold(self, q: dict, kinds: Sequence[str] | None) -> list[str] | None:
        """The mapped gold records; None when the query has record gold that does not map (no ``block_ids``,
        or no record of this chunking overlaps them): the arm is refused, never scored against empty gold."""
        g = q.get("gold") or {}
        if not g.get("chunk_ids"):
            return []
        blocks = set(g.get("block_ids") or [])
        if not blocks:
            return None
        out = []
        for pid in g.get("paper_ids") or []:
            for cid, kind, bl in self._paper(pid):
                if bl & blocks and (kinds is None or kind in kinds) and kind not in ("paper", "section"):
                    out.append(cid)
        return out or None


def _model_tag(model_id: str) -> str:
    """What makes a query vector of ``model_id``: the id, the weights revision of its serve profile (local)
    or the API model (hosted), the input limit (truncation)."""
    from paperparse_ext.corpus import models
    sp = models.spec(model_id)
    rev = None
    if sp.serve_profile:
        try:
            from paperparse_ext.index.layout import repo_root
            prof = json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))
            rev = ((prof.get("profiles") or {}).get(sp.serve_profile) or {}).get("revision")
        except (OSError, ValueError, ImportError):
            rev = None
    tag = f"{sp.model_id}|{rev or sp.api_model}|max_tokens={sp.max_tokens}"
    return tag + (f"|query_task={sp.query_task_type}" if sp.query_task_type else "")  # PKG-191 (Gemini)


class QvecCache:
    """Query vectors per model: ``<dir>/<slug>.npy`` (float32 [n, dim], unit rows) and ``<slug>.ids.json``
    (``{model_id, tag, dim, keys}``; a key is the sha256 of the model tag — id, weights revision, input limit
    — and the text sent). A file of another model, tag or width is ignored (not reused) and rewritten."""

    def __init__(self, dir: Path):
        self.dir = Path(dir)
        self._sets: dict[str, tuple[dict, np.ndarray]] = {}

    def key(self, text_sent: str, model_id: str | None = None) -> str:
        tag = _model_tag(model_id) if model_id else ""
        return hashlib.sha256((tag + "\nquery\n" + text_sent).encode("utf-8")).hexdigest()

    def _paths(self, model_id: str) -> tuple[Path, Path]:
        from paperparse_ext.corpus.vectors import slug
        return self.dir / f"{slug(model_id)}.npy", self.dir / f"{slug(model_id)}.ids.json"

    def load(self, model_id: str) -> tuple[dict, np.ndarray]:
        if model_id not in self._sets:
            from paperparse_ext.corpus import models

            from .sets_common import guard_path, read_text
            vp, ip = self._paths(model_id)
            self._sets[model_id] = ({}, np.zeros((0, 0), dtype=np.float32))
            if vp.is_file() and ip.is_file():
                ids = json.loads(read_text(ip))
                m = np.load(guard_path(vp), allow_pickle=False)
                if m.shape[0] != len(ids.get("keys") or []):
                    raise ValueError(f"{vp}: {m.shape[0]} vectors for {len(ids.get('keys') or [])} keys")
                width = models.spec(model_id).out_dim
                ok = (ids.get("model_id") == model_id and ids.get("tag") == _model_tag(model_id)
                      and (not m.size or width is None or m.shape[1] == width) and ids.get("dim") in (None, m.shape[1]))
                if ok:
                    self._sets[model_id] = ({k: i for i, k in enumerate(ids["keys"])}, m)
        return self._sets[model_id]

    def text_sent(self, model_id: str, text: str, template: str | None = None) -> str:
        from paperparse_ext.corpus import models
        return models.spec(model_id).query_text(text, template)

    def key_for(self, model_id: str, text: str, template: str | None = None) -> str:
        return self.key(self.text_sent(model_id, text, template), model_id)

    def get(self, model_id: str, text: str, template: str | None = None) -> np.ndarray | None:
        idx, m = self.load(model_id)
        i = idx.get(self.key_for(model_id, text, template))
        return None if i is None else np.asarray(m[i], dtype=np.float32)

    def has(self, model_id: str) -> int:
        return len(self.load(model_id)[0])

    def add(self, model_id: str, vecs: dict[str, np.ndarray]) -> int:
        """Add ``{key: vector}`` (rows normalised); rewrites both files atomically. Returns the new count."""
        from paperparse_ext.index.layout import write_bytes_atomic

        from .sets_common import guard_path
        idx, m = self.load(model_id)
        new = [(k, np.asarray(v, dtype=np.float32)) for k, v in sorted(vecs.items()) if k not in idx]
        if not new:
            return 0
        width = {v.shape[0] for _, v in new} | ({m.shape[1]} if m.size else set())
        if len(width) != 1:
            raise ValueError(f"query vectors of {model_id} with different widths {sorted(width)}")
        keys = sorted(idx, key=idx.get) + [k for k, _ in new]
        add = np.stack([v / max(float(np.linalg.norm(v)), 1e-12) for _, v in new])
        mm = add if m.size == 0 else np.concatenate([m, add.astype(m.dtype)])
        vp, ip = self._paths(model_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        import io
        buf = io.BytesIO()
        np.save(buf, mm.astype(np.float32), allow_pickle=False)
        write_bytes_atomic(guard_path(vp), buf.getvalue())
        write_bytes_atomic(guard_path(ip), (json.dumps({"model_id": model_id, "tag": _model_tag(model_id),
                                                        "dim": int(mm.shape[1]), "keys": keys}) + "\n").encode())
        self._sets[model_id] = ({k: i for i, k in enumerate(keys)}, mm)
        return len(new)


class CachedEmbedder:
    """The query embedder of a dense variant: cached vectors of ``base_model`` (optionally a ``live``
    embedder for misses), cut to ``dims`` and renormalised for a derived set. ``model_id`` is the base
    model (the store finds the vector set through ``params.vector_set``)."""

    def __init__(self, cache: QvecCache, base_model: str, *, dims: int | None = None, live=None,
                 template: str | None = None):
        self.cache, self.model_id, self.dims, self.live, self.template = cache, base_model, dims, live, template
        self.misses = 0

    def embed_query(self, text: str, **kw) -> np.ndarray:
        if kw:  # a template or target asked here would not be what the cache holds
            raise TypeError(f"CachedEmbedder.embed_query takes no {sorted(kw)}; the template is set on the embedder")
        v = self.cache.get(self.model_id, text, self.template)
        if v is None:
            if self.live is None:
                self.misses += 1
                from paperparse_ext.corpus.embed import EmbedError
                raise EmbedError(f"no cached query vector for {self.model_id} (run bench --steps qvecs)")
            v = np.asarray(self.live.embed_query(text, template=self.template), dtype=np.float32)
            self.cache.add(self.model_id, {self.cache.key_for(self.model_id, text, self.template): v})
        if self.dims and v.shape[0] > self.dims:
            v = v[:self.dims]
        return v / max(float(np.linalg.norm(v)), 1e-12)


def _degraded_reason(res: dict, lists: Sequence[str], expected: str) -> str | None:
    """Why a result is not what the variant asked for (None: it is)."""
    mode = res.get("mode") or ""
    if mode != expected:
        return f"returned {mode!r} instead of {expected!r}: " + "; ".join(res.get("degraded") or [])
    for note in res.get("degraded") or []:
        head = note.split(" ", 1)[0].rstrip(":")
        if head in lists and " unavailable" in note:
            return note
        if note.startswith("card1 not built") or note.startswith("rerank unavailable") or "hosted fallback" in note:
            return note
    return None


def _wrap_reranker(inner, form: str):
    if form == "plain":
        return inner
    from .rerank_input import InputFormReranker
    w = InputFormReranker(inner, form)
    for attr in ("source", "requested_model", "doc_chars"):
        if hasattr(inner, attr):
            setattr(w, attr, getattr(inner, attr))
    return w


_FP_SKIP = ("name", "step", "note", "baseline", "derived_from", "sets")
NO_WORDS = "no searchable words"


def _sha(obj) -> str:
    from paperparse_ext.index.layout import dumps_line
    return hashlib.sha256(dumps_line(obj).encode("utf-8")).hexdigest()


V3_DEFAULTS = {"target_from_query": True, "text_form": "hdr", "pool": 100, "planner": "auto", "query_field": "query",
               "paper_mode": False, "add_kinds": [], "sets": None}


def _norm(x):
    """Canonical form for hashing: integral floats as ints, other floats rounded, None-valued keys dropped,
    keys sorted (by ``dumps_line``)."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        f = float(x)
        return int(f) if f.is_integer() else round(f, 12)
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items() if v is not None}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    return x


def content_signature(store, v: dict, vset: str | None) -> dict:
    """What the arm reads, by content: the lexical index (``lex`` manifest shards; without one the database
    file's size and mtime), the vector set's ``meta.json`` (shard / delta / tombstone hashes) for dense lists,
    the first stage's build metadata, the cards / enrich manifests for card and facet lists, the query-vector
    tag and ``FINDBENCH_FORMAT`` (C-rules PKG-181: a changed index under the same names is re-run)."""
    root = Path(getattr(store, "path", None) or ".").parent

    def manifest(name):
        p = root / "state" / f"{name}.json"
        if not p.is_file():
            return None
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "unreadable"
        return _sha({k: (x or {}).get("sha256") for k, x in sorted((m.get("shards") or {}).items())})

    def file_sig(p: Path):
        if not p.is_file():
            return None
        st = p.stat()
        return [st.st_size, st.st_mtime_ns]

    lists = set(v.get("lists") or [])
    sig: dict = {"format": FINDBENCH_FORMAT}
    if getattr(store, "path", None):  # a db variant reads its own file: its own manifest ``lex.<name>``
        db = v.get("db")
        sig["lex"] = (manifest(f"lex.{db}") if db else manifest("lex")) or file_sig(Path(store.path))
        if v.get("chunk_variant"):
            sig["chunk_variant"] = manifest(f"chunk.{v['chunk_variant']}")
    else:
        sig["lex"] = None
    dense = {x for x in lists if x.endswith("-dense")}
    if dense and v.get("embedder"):
        name = vset or vector_set_of({"embedder": v["embedder"]})
        sig["vectors"] = vector_content_signature(root / "vectors" / name)
        sig["qvec_tag"] = _model_tag(v["embedder"])
        if v.get("query_template"):
            sig["query_template"] = v["query_template"]
        fs = v.get("first_stage")
        if fs and fs not in ("exact", "flat"):
            d = root / "ann" / name / fs
            sig["ann"] = _sha({p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(d.rglob("meta.json"))}) if d.is_dir() else None
    if lists & {"card-bm25", "card-dense"}:
        sig["cards"] = manifest("cards")
    if "facet" in lists or v.get("card_profile") == "card1":
        sig["enrich"] = manifest("enrich")
    if lists & {"cited-bm25", "cited-dense", "row-bm25", "row-dense"}:
        sig["chunk"] = manifest("chunk")
    if v.get("paper_subset"):
        try:
            sig["paper_subset"] = subset_ids(store, v)[1]
        except ValueError as e:
            sig["paper_subset"] = f"unreadable: {e}"
    return sig


def vector_content_signature(vdir: Path) -> str | None:
    """What a vector set holds by content: its shard, delta and tombstone hashes, width and dtype (not the
    whole ``meta.json``: a price, template or profile note edited there never forces a rerun)."""
    mp = Path(vdir) / "meta.json"
    if not mp.is_file():
        return None
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unreadable"

    def parts(key):
        return [{x: e.get(x) for x in ("name", "n", "sha256", "ids_sha256", "rows_sha256")}
                for e in (m.get(key) or []) if isinstance(e, dict)]
    tomb = m.get("tombstones")
    if isinstance(tomb, dict):
        tomb = {x: tomb.get(x) for x in ("n", "sha256", "file") if x in tomb}
    return _sha(_norm({"shards": parts("shards"), "deltas": parts("deltas"), "extra": parts("extra"),
                       "tombstones": tomb, "dim": m.get("dim"), "dtype": m.get("dtype"),
                       "derived_from": m.get("derived_from")}))


def space_db(root: Path, space: str | None) -> Path:
    """The SQLite file of a run line's ``space`` (PKG-186 convention): ``default`` → ``corpus.sqlite``; a chunk
    variant ``chunk:<NAME>`` → ``corpus.chunks.<NAME>.sqlite`` (its records, loaded from ``chunks.<NAME>/`` by
    ``sweep_index.ensure_chunk_db``); a lexical db variant ``<NAME>`` → ``corpus.<NAME>.sqlite`` (``run lex
    --variant NAME``; a variant name never contains a dot, so the two never collide)."""
    root = Path(root)
    if not space or space == "default":
        return root / "corpus.sqlite"
    if space.startswith("chunk:"):
        return root / f"corpus.chunks.{space.split(':', 1)[1]}.sqlite"
    return root / f"corpus.{space}.sqlite"


def open_space_stores(root: Path, spaces) -> dict:
    """``{space: store}`` for every non-default space whose file exists (``space_db``)."""
    from paperparse_ext.corpus.db import open_db
    out = {}
    for sp in sorted({s for s in spaces if s and s != "default"}):
        f = space_db(root, sp)
        if f.is_file():
            out[sp] = open_db(f)
    return out


def variant_fingerprint(v: dict, resolved: dict, vset: str | None, build_id, *, k: int, max_chars: int,
                        content: dict | None = None) -> str:
    """The effective variant: its definition with defaults made explicit (not its name, bookkeeping or raw
    ``params``), the resolved search params, the vector set, the index build, what it reads by content
    (``content_signature``) and the scoring depth; numbers and empty keys normalised (``_norm``)."""
    d = {**V3_DEFAULTS, **{key: x for key, x in v.items() if x is not None}}
    d = {key: x for key, x in d.items() if key not in _FP_SKIP and key != "params"}
    return _sha(_norm({"def": d, "params": resolved, "vector_set": vset, "build": build_id, "content": content,
                       "k": k, "max_chars": max_chars, "pool_keep": POOL_KEEP}))


def line_fingerprint(vfp: str, text: str, exclude, paper_id, target=None, gold=None) -> str:
    return _sha(_norm({"variant": vfp, "query_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                       "exclude": exclude, "paper_id": paper_id, "target": target,
                       "gold_sha256": _sha(_norm(gold or {}))}))


def _build_id(store):
    p = getattr(store, "path", None)
    if p is None:
        return None
    f = Path(p).parent / "index.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("build_id") if f.is_file() else None
    except (OSError, ValueError):
        return None


def _keep_lines(path: Path, keep: dict[str, str]) -> set[str]:
    """Rewrite ``path`` with only the lines whose fingerprint is the planned one for their qid (a torn last
    line and stale lines go); returns the qids kept."""
    if not path.is_file():
        return set()
    kept, seen = [], set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            ln = json.loads(raw)
        except ValueError:
            continue
        q = ln.get("qid")
        if q in keep and ln.get("fp") == keep[q] and q not in seen:
            kept.append(raw)
            seen.add(q)
    data = "".join(x + "\n" for x in kept)
    if data != path.read_text(encoding="utf-8"):
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, path)
    return seen


def effective_variant(st, v: dict, *, k: int = SCORE_K, max_chars: int = 600) -> tuple[dict, dict, str]:
    """``(params passed to search(), resolved params, variant fingerprint)`` of a v3 variant on store ``st``
    (what ``run_variants`` plans with; PKG-186 keys its decisions on the same fingerprint). ValueError for a bad
    knob value."""
    from paperparse_ext.corpus.search import resolve_params
    params = dict(v.get("params") or {})
    if v.get("embedder"):
        vs = vector_set_of(v)
        if vs and vs != vector_set_of({"embedder": v["embedder"]}):
            params["vector_set"] = vs
    if v.get("first_stage") and v["first_stage"] != "exact":
        params["first_stage"] = v["first_stage"]
    elif v.get("first_stage") == "exact":
        params["first_stage"] = "flat"
    if v.get("agg"):
        params["agg"] = "max" if v["agg"] == "best" else v["agg"]
    params.setdefault("pool", int(v.get("pool") or 100))  # explicit, so the fingerprint sees one value
    resolved = resolve_params(params or None)
    vfp = variant_fingerprint(v, resolved, vector_set_of(v), _build_id(st), k=k, max_chars=max_chars,
                              content=content_signature(st, v, vector_set_of(v)))
    return params, resolved, vfp


def run_variants(store, queries: Sequence[dict], variants: Sequence[dict], out: Path, *,
                 embedders: dict | None = None, rerankers: dict | None = None, stores: dict | None = None,
                 k: int = SCORE_K, max_chars: int = 600, order_seed: int = 20261125, log=None,
                 clock: Callable[[], float] | None = None, only_qids: set | None = None) -> dict:
    """Run v3 variants; one ``<out>/<variant>.jsonl`` each, resumable per (variant, qid): a line is reused only
    when its fingerprint (``variant_fingerprint`` + the query text, exclude and in-paper scope) is the planned
    one. ``embedders``: ``{variant name: (embedder | None, reason)}``; ``rerankers``: ``{variant name:
    (reranker | None, source, reason)}``; ``stores``: ``{db name | "chunk:<variant>": store}`` for variants with
    ``db`` / ``chunk_variant`` (their gold is mapped through ``gold.block_ids``). A query without searchable
    words gets an empty scored line; any other error fails the variant (no line). Returns the per-variant
    meta (also merged into ``run-meta.json``)."""
    from paperparse_ext.corpus import ftsplan
    from paperparse_ext.corpus.search import resolve_params, search

    clock = clock or time.perf_counter
    embedders, rerankers, stores = embedders or {}, rerankers or {}, stores or {}

    def say(msg: str) -> None:
        if log:
            log(msg)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    meta.update({"schema": "findbench-run/2", "k": k, "max_chars": max_chars, "order_seed": order_seed})
    meta.setdefault("variants", {})
    order = query_order(queries, order_seed)
    chunk_cache: dict = {}
    sections: dict = {}
    result: dict = {}
    for v in variants:
        name = v["name"]
        skey = v["db"] if v.get("db") else (f"chunk:{v['chunk_variant']}" if v.get("chunk_variant") else None)
        st = stores.get(skey) if skey else store
        vm = {"status": "ok", "n_done": 0, "n_planned": 0, "reason": None, "step": v.get("step"),
              "baseline": v.get("baseline"), "embedder": None, "rerank": None, "space": skey or "default"}
        prev_vm = meta["variants"].get(name) or {}
        meta["variants"][name] = vm
        result[name] = vm
        if st is None:
            vm.update(status="skipped", reason=f"no store for {skey!r}")
            continue
        try:  # the variant's knobs, checked once (a bad value fails the variant before any query)
            params, resolved, vfp = effective_variant(st, v, k=k, max_chars=max_chars)
        except ValueError as e:
            vm.update(status="failed", reason=f"params: {e}")
            say(f"{name}: failed ({vm['reason']})")
            continue
        vm["fingerprint"] = vfp
        emb = None
        if v.get("embedder"):
            emb, why = embedders.get(name, (None, "no query embedder given"))
            vm["embedder"] = {"requested": v["embedder"], "model": getattr(emb, "model_id", None),
                              "source": "cache" if isinstance(emb, CachedEmbedder) else getattr(emb, "source", None),
                              "vector_set": vector_set_of(v)}
            if emb is None:
                vm.update(status="failed", reason=f"embedder: {why}")
                say(f"{name}: failed ({vm['reason']})")
                continue
            if getattr(emb, "model_id", None) != v["embedder"]:
                vm.update(status="failed", reason=f"embedder {getattr(emb, 'model_id', None)!r} is not the requested "
                                                  f"{v['embedder']!r} (no substituted model)")
                continue
            if v.get("query_template") and getattr(emb, "template", None) != v["query_template"]:
                vm.update(status="failed", reason=f"embedder template {getattr(emb, 'template', None)!r} is not the "
                                                  f"requested {v['query_template']!r}")
                continue
            vm["embedder"]["template"] = getattr(emb, "template", None)
        rr = v.get("rerank")
        reranker = None
        if rr:
            reranker, source, why = rerankers.get(name, (None, None, "no reranker given"))
            vm["rerank"] = {"requested": rr["model"], "model": getattr(reranker, "model_id", None), "source": source,
                            "pool": rr.get("pool", 100), "doc_chars": None, "input": rr.get("input", "plain"),
                            "ran": False}
            if reranker is None or source != "local" or getattr(reranker, "model_id", None) != rr["model"]:
                vm.update(status="failed", reason=f"reranker: {why or ''} (source {source!r}, model "
                                                  f"{getattr(reranker, 'model_id', None)!r}; a local "
                                                  f"{rr['model']} is required)")
                say(f"{name}: failed ({vm['reason']})")
                continue
            reranker = _wrap_reranker(reranker, rr.get("input", "plain"))
            if prev_vm.get("fingerprint") == vfp and prev_vm.get("rerank"):
                vm["rerank"].update({x: prev_vm["rerank"].get(x) for x in ("ran", "doc_chars", "pool")})
        bmap = BlockMap(st) if skey else None
        sets = set(v["sets"]) if v.get("sets") else None
        sub_ids, outside = None, None
        if v.get("paper_subset"):
            try:
                sub_ids, sub_sha = subset_ids(st, v)
                outside = [p for p in _all_papers(st) if p not in sub_ids]
            except (ValueError, OSError) as e:
                vm.update(status="failed", reason=f"paper_subset: {e}")
                say(f"{name}: failed ({vm['reason']})")
                continue
            from paperparse_ext.corpus.search import MAX_ROWS
            if len(outside) > MAX_ROWS:
                vm.update(status="failed", reason=f"paper_subset: {len(outside)} papers outside the subset; at most "
                                                  f"{MAX_ROWS} can be excluded")
                continue
            why = _subset_vectors_mismatch(st, v, sub_sha)
            if why:
                vm.update(status="failed", reason=f"paper_subset: {why}")
                say(f"{name}: failed ({vm['reason']})")
                continue
            vm["paper_subset"] = {"file": v["paper_subset"], "n": len(sub_ids), "excluded": len(outside),
                                  "sha256": sub_sha}
            vm["subset_skipped"] = 0
        owners: dict = {}

        def gold_inside(q) -> bool:
            from .hosted_subset import gold_papers

            def owner(cids):
                miss = [c for c in cids if c not in owners]
                if miss:
                    got = st.get_chunks(miss)
                    owners.update({c: (got.get(c) or {}).get("paper_id") for c in miss})
                return {c: owners[c] for c in cids}
            g = gold_papers(q, owner)
            return bool(g) and g <= sub_ids
        # the plan: every query this variant scores, with its fingerprint
        plan = []
        for q in order:
            if sets is not None and not (set(q.get("_sets") or [q.get("set")]) & sets):
                continue
            g = q.get("gold") or {}
            paper_id = None
            if v.get("paper_mode"):
                gp = g.get("paper_ids") or []
                if len(gp) != 1 or q.get("target") == "paper":
                    continue
                paper_id = gp[0]
            if sub_ids is not None and not gold_inside(q):
                vm["subset_skipped"] += 1
                continue
            text = query_text(v, q)
            if not text:
                continue
            target, kinds = target_for(v, q)
            lists = lists_for(v, target, kinds)
            if not lists:  # none of the variant's lists applies to this target
                continue
            ex = q.get("exclude") or {}
            exclude = ({key: list(ex.get(key) or []) for key in ("paper_ids", "citing_paper_ids") if ex.get(key)}
                       or None)
            plan.append((q, text, target, kinds, lists, exclude, paper_id,
                         line_fingerprint(vfp, text, exclude, paper_id, target, g)))
        if bmap is not None:
            unmapped = [q["qid"] for q, _, _, kinds, *_ in plan if bmap.gold(q, kinds) is None]
            if unmapped:
                vm.update(status="failed", reason=f"refused: {len(unmapped)} queries have record gold that does not map "
                                                  f"to {skey} (no gold.block_ids, or no record of it overlaps them; "
                                                  f"e.g. {unmapped[:3]}); such an arm is scored only through block ids")
                say(f"{name}: failed ({vm['reason']})")
                continue
        vm["n_planned"] = len(plan)
        path = out / f"{name}.jsonl"
        done = _keep_lines(path, {p[0]["qid"]: p[-1] for p in plan})
        vm["n_done"] = len(done)
        tok = getattr(st, "tokenizer", None)
        for q, text, target, kinds, lists, exclude, paper_id, fp in plan:
            if q["qid"] in done or (only_qids is not None and q["qid"] not in only_qids):
                continue
            expected = _expected_mode(lists) + ("+rerank" if reranker else "")
            gold_cids = bmap.gold(q, kinds) if bmap is not None else None
            if not ftsplan.query_tokens(text, tok):  # every arm scores such a query alike: an empty line
                res, err, latency = {"mode": expected, "hits": [], "pool": []}, NO_WORDS, 0.0
            else:
                ex_run = exclude
                if outside is not None:  # the subset: every other paper excluded, before the cut
                    ex_run = dict(exclude or {})
                    ex_run["paper_ids"] = list(dict.fromkeys(list(ex_run.get("paper_ids") or []) + outside))
                kw = dict(k=k, max_chars=max_chars, kinds=kinds, target=target, lists=lists,
                          mode=_expected_mode(lists), embedder=emb, embedder_error=None if emb else "no embedder",
                          reranker=reranker, card_profile=v.get("card_profile"), exclude=ex_run, return_pool=True,
                          timings=True, paper_id=paper_id, planner=v.get("planner") or "auto", params=params or None,
                          pool=int(v.get("pool") or 100))
                if rr:
                    kw["rerank_pool"] = int(rr.get("pool", 100))
                t0 = clock()
                try:
                    res = search(st, text, **kw)
                except Exception as e:  # noqa: BLE001 - any error fails the arm (C-rules PKG-181)
                    vm.update(status="failed" if vm["n_done"] == 0 else "partial",
                              reason=f"{q['qid']}: {type(e).__name__}: {e}")
                    say(f"{name}: {vm['status']} after {vm['n_done']} ({vm['reason']})")
                    break
                latency = (clock() - t0) * 1000.0
                err = None
            why = None if err else _degraded_reason(res, lists, expected)
            if why is None and rr and err is None:
                pe = res.get("params") or {}
                if pe.get("rerank_source") != "local" or pe.get("rerank_model") != rr["model"]:
                    why = (f"rerank ran as {pe.get('rerank_model')!r} from {pe.get('rerank_source')!r}, not the local "
                           f"{rr['model']}")
                else:
                    vm["rerank"].update(ran=True, doc_chars=pe.get("rerank_doc_chars"), pool=pe.get("rerank_pool"))
            if why is not None:
                vm.update(status="failed" if vm["n_done"] == 0 else "partial", reason=f"{q['qid']}: {why}")
                say(f"{name}: {vm['status']} after {vm['n_done']} ({vm['reason']})")
                break
            hits = []
            for i, h in enumerate(res.get("hits") or [], 1):
                cid = h.get("chunk_id")
                if (skey, cid) not in sections:
                    c = st.get_chunk(cid) if cid else None
                    sections[(skey, cid)] = c.get("section_id") if c else None
                hits.append({"rank": i, "chunk_id": cid, "paper_id": h.get("paper_id"),
                             "section_id": h.get("section_id") or sections[(skey, cid)], "kind": h.get("kind"),
                             "object_id": h.get("object_id"), "unit_id": h.get("unit_id"),
                             "support": h.get("support"),
                             "score": h.get("score"), "fused_score": h.get("fused_score", h.get("score")),
                             "text": (h.get("text") or "")[:max_chars]})
            line = {"qid": q["qid"], "variant": name, "fp": fp, "mode": res.get("mode"),
                    "latency_ms": round(latency, 3), "timings": res.get("timings"), "target": target, "hits": hits,
                    "pool": list((res.get("pool") or [])[:POOL_KEEP]), "pool_size": POOL_KEEP,
                    "gold_units": _gold_units(st, q, target, chunk_cache.setdefault(skey, {}), gold_cids)}
            if gold_cids is not None:
                line["gold_chunk_ids"] = gold_cids
                line["space"] = skey
            if res.get("degraded"):
                line["degraded"] = res["degraded"]
            if v.get("params"):  # the effective values of the variant's own knobs (search()'s echo)
                eff = res.get("params") or {}
                line["params"] = {key: eff.get(key) for key in sorted(v["params"])}
            if err:
                line["error"] = err
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                f.flush()
            vm["n_done"] += 1
        say(f"{name}: {vm['status']} n={vm['n_done']}/{vm['n_planned']}")
    tmp = meta_path.with_name(f".{meta_path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, meta_path)
    return result
