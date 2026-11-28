"""``paperparse-corpus`` / ``python -m paperparse_ext.corpus`` — one JSON object on stdout.

Maintenance: add, rebuild, index (PKG-148, explicit ``--db``), embed, spend. On a corpus with vector
shards for the model (an index directory), ``embed`` writes the records that lack a current vector
as a delta part of the shards, through the query-side embedder (a local endpoint first; PKG-174).
Reads: list, search, get-paper, get-section, get-object, get-chunk, facets (PKG-178).
``search --lists A,B --target T --card-profile P --agg A`` fuses named lists (PKG-178, ``search.LISTS``).
Citation graph (PKG-175): graph related | path | co-cited | coupled | ppr | expand | stats (``refs.tools``).
Paid calls (embed, query embedding, rerank) share hard caps: $0.50 per command, $2 per month.
Exit codes: 0 ok, 1 partial failure (add, rebuild, index), 2 usage, 3 not found.
Corpus directory: ``--corpus DIR``, else ``$PAPERPARSE_CORPUS``, else ``~/.local/share/paperparse/corpus``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bundle import AddError, add_paper, corpus_dir, db_path, rebuild
from .chunker import chunk_paper
from .db import index_paper, open_db
from .read import CorpusError, get_chunk, get_object, get_paper, get_section, list_papers, open_index
from .search import LISTS, MODES, TARGETS, search
from .spend import COMMAND_CAP, MONTH_CAP, Budget, default_ledger, month_spent

__all__ = ["main"]


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # JSON on stdout instead of argparse's usage text
        raise _UsageError(f"{self.prog}: {message}")


def _fail(code: str, message: str, exit_code: int, **extra) -> int:
    print(f"error: {message}", file=sys.stderr)
    _print({"error": {"code": code, "message": message, **extra}})
    return exit_code


def _build() -> argparse.ArgumentParser:
    ap = _Parser(prog="paperparse-corpus", description="Parsed-paper corpus: bundles, BM25 index, reads.")
    ap.add_argument("--corpus", dest="corpus_top", help=argparse.SUPPRESS)  # also accepted before the command
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--corpus", help="corpus directory (default $PAPERPARSE_CORPUS or "
                                        "~/.local/share/paperparse/corpus)")
        return p

    def model_args(p):
        p.add_argument("--model", help="embedding model (default $PAPERPARSE_EMBED_MODEL or "
                                       "the corpus's only model or openai/text-embedding-3-small)")
        p.add_argument("--dimensions", type=int, help="truncate embeddings to this width (Matryoshka)")

    p = cmd("add", "bundle parser output directories (or their JSON) into the corpus and index them")
    p.add_argument("paths", nargs="+")
    p.add_argument("--copy-pdf", action="store_true", help="also copy the source PDF if its sha256 matches")
    p.add_argument("--no-embed", action="store_true", help="do not embed (default: embed when a key is found)")
    model_args(p)
    cmd("rebuild", "delete corpus.sqlite and re-index every bundle (vectors are reloaded from the bundles)")
    p = cmd("embed", "embed records that lack a current vector (cache, batching, caps, ledger)")
    p.add_argument("--paper", help="only this paper id")
    p.add_argument("--allow-mass-tombstone", action="store_true",
                   help="vector shards: allow tombstoning more than max(1000, 5%% of live rows) at once")
    p.add_argument("--allow-hosted-delta", action="store_true",
                   help="vector shards embedded locally: allow the hosted fallback to write the delta")
    p.add_argument("--dry-run", action="store_true", help="count records and estimate the cost; no key, no call")
    model_args(p)
    cmd("spend", "this month's paid spend (embed + rerank) and the caps")
    p = cmd("index", "chunk parser JSON files and (re)index them (no bundle)")
    p.add_argument("json", nargs="+")
    p.add_argument("--db", help="index file (default <corpus>/corpus.sqlite)")
    p = cmd("search", "hybrid (BM25 + dense, RRF) search; `mode` in the output says what ran")
    p.add_argument("query")
    p.add_argument("--db", help="index file (default <corpus>/corpus.sqlite)")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--rerank", nargs="?", const="", default=None, metavar="MODEL",
                   help="rerank the fused pool (off by default; default model $PAPERPARSE_RERANK_MODEL "
                        "or cohere/rerank-v3.5)")
    p.add_argument("--group", choices=["paper"], help="best record per paper")
    p.add_argument("--pool", type=int, default=50, help="candidates per list before fusion")
    model_args(p)
    p.add_argument("--kind", action="append", dest="kinds")
    p.add_argument("--paper")
    p.add_argument("--max-chars", type=int, default=1200)
    p.add_argument("--year-from", type=int, help="only papers published in or after this year (arXiv metadata)")
    p.add_argument("--year-to", type=int, help="only papers published in or before this year")
    p.add_argument("--category", action="append", dest="categories", metavar="C",
                   help="only papers in this arXiv category (repeatable: any of them)")
    p.add_argument("--filters", help="filters as a JSON object (merged with the options above)")
    p.add_argument("--planner", choices=["auto", "off"], default="auto",
                   help="lexical query planner (auto: on from 200 000 records)")
    p.add_argument("--params", help="search parameters as a JSON object (sweep knobs; echoed in the output)")
    p.add_argument("--lists", metavar="A,B", help=f"fuse these named lists ({', '.join(LISTS)})")
    p.add_argument("--target", choices=TARGETS, help="group hits into units of this target")
    p.add_argument("--card-profile", choices=["card0", "card1"], help="card lists: this card profile "
                                                                       "(default card1 when built, else card0)")
    p.add_argument("--agg", choices=["best", "max", "sum3", "mean3", "sumlog"],
                   help="records -> unit inside one list (alias of params.agg; default best)")
    p = cmd("facets", "facet values of one kind (model-written, grounded; from enrich.sqlite)")
    p.add_argument("--kind", required=True, help="task, dataset, language, method, metric, model_family, keyword "
                                                 "or paper_type")
    p.add_argument("--match", help="only values containing this text (normalised)")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--db", help="index file whose directory holds enrich.sqlite (default the corpus)")
    p = cmd("list", "papers in the corpus, newest first")
    p.add_argument("--match", help="title substring")
    p.add_argument("--limit", type=int, default=50)
    p = cmd("get-paper", "metadata, abstract and outline of one paper (no body)")
    p.add_argument("paper")
    p = cmd("get-section", "Markdown of one section including its subsections")
    p.add_argument("paper")
    p.add_argument("section_id")
    p.add_argument("--max-chars", type=int, default=20_000)
    p = cmd("get-object", "a table, equation, figure or reference by id")
    p.add_argument("paper")
    p.add_argument("object_id")
    p = cmd("get-chunk", "one indexed record in full, with neighbouring passage ids")
    p.add_argument("chunk_id")
    _graph_parsers(cmd("graph", "citation graph tools (candidates for an agent to judge; never a ranking)"))
    return ap


def _graph_parsers(gp) -> None:
    gsub = gp.add_subparsers(dest="graph_cmd", required=True, parser_class=_Parser)

    def g(name, help_, *, works="one"):
        p = gsub.add_parser(name, help=help_)
        p.add_argument("--corpus", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        if works == "one":
            p.add_argument("works", nargs=1, metavar="WORK")
        elif works == "two":
            p.add_argument("works", nargs=2, metavar="WORK")
        elif works == "many":
            p.add_argument("works", nargs="+", metavar="WORK")
        return p

    p = g("related", "works WORK cites, or that cite it")
    p.add_argument("--direction", choices=["cites", "cited-by"], default="cites")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--in-corpus", action="store_true", help="only works with a corpus bundle")
    p = g("path", "shortest citation paths between two works (undirected; hubs not traversed)", works="two")
    p.add_argument("--max-hops", type=int, default=3)
    p.add_argument("--limit", dest="path_limit", type=int, default=5)
    p.add_argument("--through-hubs", action="store_true")
    p.add_argument("--hub-percentile", type=float, default=99.9)
    for name, help_ in (("co-cited", "works cited together with WORK"), ("coupled", "works sharing references")):
        p = g(name, help_)
        p.add_argument("-k", type=int, default=20)
    p = g("ppr", "personalised PageRank from the seeds (seeds excluded)", works="many")
    p.add_argument("-k", type=int, default=20)
    p.add_argument("--alpha", type=float, default=0.15)
    p = g("expand", "damped one-hop (or two-hop) expansion from the seeds", works="many")
    p.add_argument("-k", type=int, default=30)
    p.add_argument("--per-seed", type=int, default=50)
    p.add_argument("--hops", type=int, default=1)
    p.add_argument("--damping", type=float, default=1.0)
    p.add_argument("--hub-percentile", type=float, default=99.9)
    p = g("stats", "nodes, edges, in-corpus share, degree percentiles", works="none")
    p.add_argument("--hub-percentile", type=float, default=99.9)


def _graph(a, corpus: Path) -> int:
    from ..lit.cli import RefError
    from ..refs.tools import run_graph

    try:
        res = run_graph(a, corpus)
    except RefError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except ValueError as e:
        return _fail("usage", str(e), 2)
    _print(res)
    return 0


def _index(a, corpus: Path) -> int:
    db = Path(a.db) if a.db else db_path(corpus)
    db.parent.mkdir(parents=True, exist_ok=True)
    store = open_db(db)
    out = {"indexed": [], "errors": []}
    try:
        for path in a.json:
            try:
                with open(path, encoding="utf-8") as f:
                    ch = chunk_paper(json.load(f))
                index_paper(store, ch)
                out["indexed"].append({"paper_id": ch["paper"]["paper_id"], "title": ch["paper"]["title"],
                                       "stats": ch["stats"]})
            except (OSError, ValueError, KeyError, TypeError) as e:
                out["errors"].append({"path": path, "error": f"{type(e).__name__}: {e}"})
    finally:
        store.close()
    _print(out)
    return 1 if out["errors"] else 0


def _config(a, store=None):
    from .embed import embed_config
    import os
    if a.model or os.environ.get("PAPERPARSE_EMBED_MODEL") or store is None:
        return embed_config(a.model, a.dimensions)
    have = list(store.vector_models())
    if len(have) == 1 and a.dimensions is None:  # use the model the corpus was embedded with
        model, _, dim = have[0].partition("@")
        return embed_config(model, int(dim) if dim else None)
    return embed_config(None, a.dimensions)


def _embedder(a, budget, store=None):
    """``(Embedder | None, reason)``; None when there is no key."""
    from .embed import Embedder, OpenRouterClient, default_cache_path, load_key
    from .db import EmbedCache
    cfg = _config(a, store)
    key = load_key()
    if not key:
        return None, "no OpenRouter key (OPENROUTER_API_KEY or ~/.config/paperparse/openrouter.env)", cfg
    return Embedder(cfg, OpenRouterClient(key), budget, EmbedCache(default_cache_path())), None, cfg


def _embed_into(store, corpus: Path, emb, paper_ids=None) -> dict:
    from .embed import embed_store
    from .vectors import export_bundles
    res = {"model_id": emb.model_id, "stored": 0, "embedded": 0, "cached": 0, "tokens": 0, "cost_usd": 0.0,
           "error": None}
    for pid in (paper_ids or [None]):
        r = embed_store(store, emb, paper_id=pid)
        for k in ("stored", "embedded", "cached", "tokens", "cost_usd"):
            res[k] += r[k]
        if r["error"]:
            res["error"] = r["error"]
            break
    res["cost_usd"] = round(res["cost_usd"], 8)
    res["bundles_written"] = export_bundles(store, corpus, emb.model_id, paper_ids)
    return res


def _add(a, corpus: Path) -> int:
    corpus.mkdir(parents=True, exist_ok=True)
    out = {"added": [], "errors": []}
    store = open_db(db_path(corpus))
    try:
        for path in a.paths:
            try:
                out["added"].append(add_paper(corpus, Path(path), copy_pdf=a.copy_pdf, store=store))
            except AddError as e:
                out["errors"].append({"path": path, "error": str(e)})
        if not a.no_embed and out["added"]:
            budget = Budget()
            emb, why, _ = _embedder(a, budget, store)
            if emb is None:
                out["embed"] = {"skipped": why}
            else:
                out["embed"] = _embed_into(store, corpus, emb, [x["paper_id"] for x in out["added"]])
                out["embed"]["month_spent_usd"] = round(budget.month_total(), 6)
    finally:
        store.close()
    _print(out)
    return 1 if out["errors"] else 0


MASS_TOMBSTONE_MIN = 1000      # a delta embed never tombstones more than max(this, share × live rows) …
MASS_TOMBSTONE_SHARE = 0.05    # … without --allow-mass-tombstone


def _vector_sets(corpus: Path) -> dict:
    """``{model_id: directory}`` of the corpus's vector sets with shards (``vectors/<slug>/``, hdr form)."""
    out = {}
    root = corpus / "vectors"
    if not root.is_dir():
        return out
    for m in sorted(root.glob("*/meta.json")):
        try:
            meta = json.loads(m.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and meta.get("shards") and meta.get("model_id") and \
                (meta.get("text_form") or "hdr") == "hdr" and not meta.get("variant"):
            out[meta["model_id"]] = m.parent
    return out


def _embed_delta(a, corpus: Path, store, model_id: str, vdir: Path) -> int:
    """PKG-174: a corpus with vector shards for the model gets new rows as a delta part
    (``vectors/<slug>/delta-NNNN``), embedded through ``query_embedder`` (a local endpoint first).
    In an index directory the index lock is held (exit 4 when a stage or ``compact`` runs)."""
    lock = None
    if (corpus / "index.json").is_file():  # an index directory: never beside a stage run or compact
        from ..index.layout import Layout
        from ..index.stages import Lock, StageError
        lock = Lock(Layout(corpus), "embed-delta")
        try:
            lock.acquire()
        except StageError as e:
            return _fail(e.code, str(e), 4)
    try:
        return _embed_delta_locked(a, corpus, store, model_id, vdir)
    finally:
        if lock is not None:
            lock.release()


def _embed_delta_locked(a, corpus: Path, store, model_id: str, vdir: Path) -> int:
    import numpy as np

    from . import vindex
    from .db import EmbedCache
    from .embed import _est_tokens, default_cache_path, query_embedder
    from .vecstore import VecStore

    vs = VecStore(vdir)
    src = vindex.record_sources(corpus, vs, store)
    rm = vindex.load_rowmap(vs, **src)
    try:
        cfg_idx = json.loads((corpus / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg_idx = {}
    from ..index.stage_embed import DEFAULT_DENSE_KINDS
    kinds = cfg_idx.get("dense_kinds") or list(DEFAULT_DENSE_KINDS)
    eq = cfg_idx.get("equation_dense") or "all"
    records = store.chunks_for_delta(paper_id=a.paper)
    todo, why = vindex.delta_plan(vs, rm, records, kinds=kinds, equation_dense=eq, paper_id=a.paper)
    dead = np.unique(np.concatenate([why["changed"], why["deleted"]])).astype(np.int64)
    tomb = vs.tombstones()
    live = rm.known().copy()
    live[tomb[tomb < rm.n]] = False
    n_live = int(live.sum())
    bound = max(MASS_TOMBSTONE_MIN, int(MASS_TOMBSTONE_SHARE * n_live))
    base = {"model_id": model_id, "vector_set": vdir.name, "missing": len(todo), "tombstone": int(dead.size),
            "tombstone_by_reason": {k: int(v.size) for k, v in why.items()}, "live_rows": n_live,
            "mass_tombstone_bound": bound}
    if dead.size > bound and not getattr(a, "allow_mass_tombstone", False):
        return _fail("mass_tombstone", f"{dead.size} rows would be tombstoned ({base['tombstone_by_reason']}), above "
                                       f"max({MASS_TOMBSTONE_MIN}, {MASS_TOMBSTONE_SHARE:.0%} of {n_live} live rows) = "
                                       f"{bound}. A wrong --corpus or a re-chunked corpus looks like this; give "
                                       f"--allow-mass-tombstone if it is intended", 2, **base)
    if a.dry_run:
        tok = sum(_est_tokens(r["text_embed"]) for r in todo)
        _print({**base, "dry_run": True, "est_tokens": tok, "note": "local endpoints cost nothing; cached texts neither"})
        return 0
    budget = Budget()
    qe = query_embedder(model_id, budget=budget, cache=EmbedCache(default_cache_path()), index=str(corpus))
    if todo and qe.embedder is None:
        return _fail("no_embedder", f"no embedder for {model_id}: {qe.detail}", 1, **base)
    set_provider = vs.meta().get("provider")
    if todo and qe.source != "local" and set_provider == "local" and not getattr(a, "allow_hosted_delta", False):
        return _fail("hosted_delta", f"vectors/{vdir.name} was embedded locally, but no local endpoint answers for "
                                     f"{model_id}; the query-side embedder is the hosted fallback {qe.detail}. Start "
                                     f"the local server (scripts/serve-model.sh), or give --allow-hosted-delta to "
                                     f"write hosted vectors into this set", 2, **base)
    vecs = np.zeros((0, int(vs.meta().get("dim") or 0)), dtype=np.float16)
    stats, prov = {}, {}
    if todo:
        emb = qe.embedder
        got = emb.embed([(r["text_sha256"], r["text_embed"]) for r in todo])
        vecs = np.stack([np.asarray(got[r["text_sha256"]], dtype=np.float16) for r in todo])
        dim = int(vs.meta().get("dim") or 0)
        if vecs.shape[1] != dim:
            return _fail("dimension", f"{model_id} answered width {vecs.shape[1]}; vectors/{vdir.name} holds {dim}",
                         1, **base)
        stats = {k: emb.stats[k] for k in ("embedded", "cached", "tokens")}
        version = None
        if qe.source == "local":
            from ..index.refvec import server_version
            version = server_version(qe.detail)
        prov = {"source": qe.source, "endpoint": qe.detail, "model": emb.spec.api_model, "model_id": emb.model_id,
                "server_version": version}
    entry = vindex.append_delta(vs, todo, vecs, dead, **src, **prov)
    res = {**base, "delta": {"name": entry["name"], "n": entry["n"]} if entry else None, "stored": len(todo),
           "tombstoned": int(dead.size), "source": qe.source if todo else None, "provenance": prov or None, **stats,
           "cost_usd": round(budget.spent, 8), "month_spent_usd": round(budget.month_total(), 6),
           "rows": vs.rows_total(), "error": None}
    _print(res)
    return 0


def _embed_cmd(a, corpus: Path) -> int:
    from .embed import _est_tokens
    store = open_index(corpus)
    try:
        sets = _vector_sets(corpus)
        if a.model is None and a.dimensions is None and not store.vector_models() and len(sets) == 1:
            model_id = next(iter(sets))  # the corpus's only vector set
        else:
            model_id = _config(a, store).model_id
        if model_id in sets:
            return _embed_delta(a, corpus, store, model_id, sets[model_id])
        cfg = _config(a, store)
        todo = [r for r in store.chunks_for_embedding(cfg.model_id, paper_id=a.paper) if (r["text_embed"] or "").strip()]
        if a.dry_run:
            tok = sum(_est_tokens(r["text_embed"]) for r in todo)
            _print({"model_id": cfg.model_id, "dry_run": True, "missing": len(todo), "est_tokens": tok,
                    "est_cost_usd": round(tok * cfg.price, 6), "note": "cached texts cost nothing"})
            return 0
        budget = Budget()
        emb, why, _ = _embedder(a, budget, store)
        if emb is None:
            return _fail("no_key", why, 1)
        res = _embed_into(store, corpus, emb, [a.paper] if a.paper else None)
        res["month_spent_usd"] = round(budget.month_total(), 6)
        res["vectors"] = store.vector_models()
    finally:
        store.close()
    _print(res)
    return 1 if res["error"] else 0


def _json_arg(text: str | None, name: str):
    if text is None:
        return None
    try:
        v = json.loads(text)
    except ValueError as e:
        raise ValueError(f"--{name} is not JSON: {e}")
    if not isinstance(v, dict):
        raise ValueError(f"--{name} must be a JSON object")
    return v


def _search_filters(a) -> dict | None:
    f = _json_arg(a.filters, "filters") or {}
    for key, v in (("year_from", a.year_from), ("year_to", a.year_to), ("categories", a.categories)):
        if v is not None:
            f[key] = v
    return f or None


def _search(a, corpus: Path) -> int:
    try:
        filters, params = _search_filters(a), _json_arg(a.params, "params")
    except ValueError as e:
        return _fail("usage", str(e), 2)
    if a.db:
        store = open_db(a.db)
    else:
        store = open_index(corpus)
    try:
        emb = why = reranker = None
        budget = Budget()
        if a.mode != "bm25" or a.rerank is not None:
            emb, why, _ = _embedder(a, budget, store)
        if a.mode == "bm25":
            emb, why = None, None
        if a.rerank is not None:
            from .embed import OpenRouterClient, load_key
            from .rerank import OpenRouterReranker
            key = load_key()
            if key:
                reranker = OpenRouterReranker(OpenRouterClient(key), budget, a.rerank or None)
        try:
            res = search(store, a.query, k=a.k, kinds=a.kinds, paper_id=a.paper, max_chars=a.max_chars,
                         mode=a.mode, embedder=emb, embedder_error=why, reranker=reranker, group=a.group,
                         pool=max(1, a.pool), filters=filters, planner=a.planner, params=params,
                         lists=[x.strip() for x in a.lists.split(",") if x.strip()] if a.lists else None,
                         target=a.target, card_profile=a.card_profile, agg=a.agg)
        except ValueError as e:
            return _fail("usage", str(e), 2)
        if a.rerank is not None and reranker is None:
            res.setdefault("degraded", []).append("rerank unavailable: no OpenRouter key")
        if budget.spent:
            res["cost_usd"] = round(budget.spent, 8)
    finally:
        store.close()
    _print(res)
    return 0


def _facets(a, corpus: Path) -> int:
    from ..enrich.store import FACET_KINDS, current_profile, facet_values
    if a.kind not in FACET_KINDS:
        return _fail("usage", f"unknown facet kind {a.kind!r}; known: {list(FACET_KINDS)}", 2)
    root = Path(a.db).parent if a.db else corpus
    vals = facet_values(root, a.kind, a.match, a.limit)
    if vals is None:
        return _fail("not_found", f"no enrich.sqlite in {root} (no enrich profile)", 3)
    _print({"kind": a.kind, "match": a.match, "fidelity": f"enrich:{current_profile(root)}",
            "note": "model-written facet values (grounded items), not paper text", "values": vals})
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        a = _build().parse_args(argv)
    except _UsageError as e:
        return _fail("usage", str(e), 2)
    corpus = corpus_dir(getattr(a, "corpus", None) or a.corpus_top)
    try:
        if a.cmd == "graph":
            return _graph(a, corpus)
        if a.cmd == "add":
            return _add(a, corpus)
        if a.cmd == "rebuild":
            out = rebuild(corpus)
            _print(out)
            return 1 if out["errors"] else 0
        if a.cmd == "index":
            return _index(a, corpus)
        if a.cmd == "search":
            return _search(a, corpus)
        if a.cmd == "facets":
            return _facets(a, corpus)
        if a.cmd == "embed":
            return _embed_cmd(a, corpus)
        if a.cmd == "spend":
            led = default_ledger()
            _print({"ledger": str(led), "month_spent_usd": round(month_spent(led), 6),
                    "month_cap_usd": MONTH_CAP, "command_cap_usd": COMMAND_CAP})
            return 0
        if a.cmd == "list":
            res = list_papers(corpus, match=a.match, limit=a.limit)
        elif a.cmd == "get-paper":
            res = get_paper(corpus, a.paper)
        elif a.cmd == "get-section":
            res = get_section(corpus, a.paper, a.section_id, max_chars=a.max_chars)
        elif a.cmd == "get-object":
            res = get_object(corpus, a.paper, a.object_id)
        else:
            res = get_chunk(corpus, a.chunk_id)
    except CorpusError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except (OSError, ValueError) as e:
        return _fail("error", f"{type(e).__name__}: {e}", 1)
    _print(res)
    return 0
