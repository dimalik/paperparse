"""``paperparse-corpus`` / ``python -m paperparse_ext.corpus`` — one JSON object on stdout.

Maintenance: add, rebuild, index (PKG-148, explicit ``--db``), embed, spend. On a corpus with vector
shards for the model (an index directory), ``embed`` writes the records that lack a current vector
as a delta part of the shards, through the query-side embedder (a local endpoint first; PKG-174).
Reads: list, search, get-paper, get-section, get-object, get-chunk, facets (PKG-178), find-results (PKG-182:
grounded result tuples of ``enrich.sqlite``, else table rows; ``corpus.results``).
``search --lists A,B --target T --card-profile P --agg A`` fuses named lists (PKG-178, ``search.LISTS``).
Citation graph (PKG-175): graph related | path | co-cited | coupled | ppr | expand | stats (``refs.tools``).
Find sessions (PKG-183, ``session_cli``): session start | search | expand | status | report, judge — the
bookkeeping of the agent's find-papers protocol (criteria, per-criterion judgments, citation chasing from
relevant papers); ``--remote`` runs the search / graph call through ``scripts/paperparse-corpus-remote`` (SSH;
not available in the current setup, PKG-20261128-189).
Rerank (PKG-179): ``search --rerank [MODEL]`` resolves through ``rerank.query_reranker`` — a local server
first (``--rerank-endpoint URL``, ``$PAPERPARSE_RERANK_ENDPOINT``, ``serve-model.sh`` status), else the model's
hosted fallback (named in ``degraded``; ``--no-rerank-fallback`` refuses it), else none; an explicit hosted model
id (not a local arm of ``rerank.RERANK_MODELS``) behaves as before. Plain ``--rerank`` now means the local
qwen3-reranker-0.6b, whose hosted fallback is qwen/qwen3-reranker-8b (before PKG-179 it meant
cohere/rerank-v3.5; ``PAPERPARSE_RERANK_MODEL=cohere/rerank-v3.5`` restores that). ``--rerank-pool N`` reranks
the fused top N. ``rerank-parity`` compares a local reranker's scores (a benchmark run file) with a hosted
fallback's on the same documents; exit 0 pass, 1 the pass rule failed, 4 no key or the hosted call failed,
5 unusable hosted scores (non-finite or constant).
Paid calls (embed, query embedding, rerank) share hard caps: $0.50 per command, $2 per month.
Exit codes: 0 ok, 1 partial failure (add, rebuild, index; rerank-parity: the pass rule failed), 2 usage, 3 not found,
4 (rerank-parity) no OpenRouter key or the hosted call failed, 5 (rerank-parity) unusable hosted scores.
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

QE_POLICIES = ("local", "allow-hosted")
NO_LOCAL_QE = "no local query embedder; bm25 only"
DEFAULT_DOC_CHARS = 2000  # corpus.rerank.DOC_CHARS (not imported here: it pulls NumPy)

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
    p.add_argument("-k", type=int, default=8, help="hits (at most 25; 100 with --target paper)")
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--query-embedder", choices=QE_POLICIES, metavar="POLICY",
                   help="opt-in (PKG-183): resolve the query embedder local-first (embed.query_embedder) for the "
                        "corpus's vectors. 'local': never a hosted model; with no local endpoint the search is "
                        "bm25 with a degraded note. 'allow-hosted': its hosted fallback is accepted. Default: "
                        "today's path")
    p.add_argument("--rerank", nargs="?", const="", default=None, metavar="MODEL",
                   help="rerank the fused pool (off by default). MODEL: a local arm (qwen3-reranker-0.6b|-4b|-8b, "
                        "nemotron-3.5-rerank-8b; default $PAPERPARSE_RERANK_MODEL, else the index's reranker, else "
                        "qwen3-reranker-0.6b) served locally, else its hosted fallback (for plain --rerank: "
                        "qwen/qwen3-reranker-8b, a different model); or a hosted id as before. Before PKG-179 plain "
                        "--rerank meant cohere/rerank-v3.5: PAPERPARSE_RERANK_MODEL=cohere/rerank-v3.5 restores it")
    p.add_argument("--no-rerank-fallback", action="store_true",
                   help="never substitute the hosted fallback for a local reranker (no local server: no rerank)")
    p.add_argument("--rerank-fallback", choices=["allow-hosted"], default=None, metavar="POLICY",
                   help="allow-hosted: on an index directory or release, accept the reranker's hosted fallback for "
                        "this call (a paid call; otherwise denied unless a human set defaults.rerank_hosted_fallback)")
    p.add_argument("--no-rerank", action="store_true", help="no rerank, also when the release names a default one")
    p.add_argument("--rerank-pool", type=int, metavar="N", help="rerank the fused top N (default: --pool)")
    p.add_argument("--rerank-endpoint", action="append", metavar="URL",
                   help="a running local rerank server (base URL …/v1; repeatable)")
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
    p.add_argument("--exclude-paper", action="append", metavar="ID",
                   help="leave this paper out of every list before the cut (repeatable; PKG-183)")
    p = cmd("rerank-parity", "a local reranker's scores against its hosted fallback on the same documents "
                             "(at most --n hosted calls; pass: mean top-10 overlap >= 0.8)")
    p.add_argument("--queries", required=True, metavar="FILE", help="JSON lines with qid and query (file order)")
    p.add_argument("--local-scores", required=True, metavar="FILE",
                   help='JSON lines {"qid", "items": [{"id", "score", "doc"?}]} (doc: the text reranked; '
                        'without it the record\'s header and body are read from the corpus)')
    p.add_argument("--hosted", required=True, metavar="MODEL", help="the hosted reranker, e.g. nvidia/nemotron-3.5-rerank-8b:free")
    p.add_argument("--n", type=int, default=20, help="queries (default 20)")
    p.add_argument("--depth", type=int, default=50,
                   help="documents per query, best local first (default 50; more than 10, the overlap's k)")
    p.add_argument("--doc-chars", type=int, metavar="N",
                   help="the document cut the local scores used (default: the scores file's doc_chars, else 2000); "
                        "the hosted call uses the same cut")
    p.add_argument("--db", help="index file (default <corpus>/corpus.sqlite)")
    p = cmd("facets", "facet values of one kind (model-written, grounded; from enrich.sqlite)")
    p.add_argument("--kind", required=True, help="task, dataset, language, method, metric, model_family, keyword "
                                                 "or paper_type")
    p.add_argument("--match", help="only values containing this text (normalised)")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--db", help="index file whose directory holds enrich.sqlite (default the corpus)")
    p = cmd("find-results", "results for a task (on a dataset / language): grounded result tuples, else table rows "
                            "(PKG-182)")
    p.add_argument("--task", help="optional; at least one of --task, --metric, --dataset, --system")
    p.add_argument("--dataset")
    p.add_argument("--language", help="a language name or ISO 639 code")
    p.add_argument("--metric")
    p.add_argument("--system")
    p.add_argument("-k", type=int, default=20, help="tables (default 20; every matching tuple of a table is shown)")
    p.add_argument("--rows-too", action="store_true", help="also the table-row retrieval when tuples were found")
    p.add_argument("--results", choices=["tuples", "rows"],
                   help="tuples (grounded tuples, else rows) or rows only; default: the release's defaults.results, "
                        "else tuples")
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
    from .session_cli import add_parsers as _session_parsers
    _session_parsers(sub, cmd)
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
    p.add_argument("--in-corpus", action="store_true", help="only works with a corpus paper (before the -k cut)")
    p.add_argument("--exclude-paper", action="append", metavar="ID",
                   help="skip candidates that are this corpus paper (repeatable; before the -k cut)")
    p.add_argument("--skip-unknown", action="store_true",
                   help="list seeds that resolve to no work under unknown_seeds instead of failing")
    p.add_argument("--contexts", action="store_true",
                   help="each result gains one citation context between it and a linking seed (or null)")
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
        if not a.no_embed and out["added"] and _index_like(corpus):
            out["embed"] = {"skipped": "this corpus has vector shards (an index directory or a release): new records "
                                       "are embedded by `paperparse-corpus embed` (local query embedder first)"}
        elif not a.no_embed and out["added"]:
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


def _qe_model(a, corpus: Path, store) -> str | None:
    """The model whose vectors the query embedder must match: ``--model`` (``@--dimensions``), else the
    corpus's only vector set (``vectors/<slug>/``), else the only model of the store's vectors."""
    if a.model:
        return f"{a.model}@{a.dimensions}" if a.dimensions else a.model
    sets = {} if a.db else _vector_sets(corpus)
    if len(sets) == 1:
        return next(iter(sets))
    have = list(store.vector_models())
    return have[0] if len(have) == 1 else None


def _no_paths(text):
    """``text`` without parenthesised notes that name environment variables or key files (never echoed)."""
    import re
    return re.sub(r"\s*\([^()]*(?:\.env|\.config|_KEY)[^()]*\)", "", text) if isinstance(text, str) else text


def _index_like(corpus: Path) -> bool:
    """An index directory, a release copy, or a corpus with vector shards: query models resolve local first."""
    return (corpus / "index.json").is_file() or (corpus / "release.json").is_file() or bool(_vector_sets(corpus))


def _local_first_embedder(a, corpus: Path, store, budget, *, model: str | None = None, policy: str | None = None):
    """``(embedder, why, mode, degraded note, echo)``: the local-first ``query_embedder`` (PKG-183, PKG-184). Policy
    ``local`` (``--query-embedder local``, and the default on index directories): never a hosted model; ``allow-hosted``
    (``--query-embedder allow-hosted``) or ``release`` with ``release.json: defaults.hosted_fallback`` set: the
    hosted fallback is accepted and named in ``degraded``; ``release`` with ``hosted_fallback: null``: never.
    None available → bm25 with ``NO_LOCAL_QE``."""
    from . import embed as E
    from .db import EmbedCache
    policy = policy or a.query_embedder
    model = model or _qe_model(a, corpus, store)
    echo = {"policy": "release" if policy.startswith("release") else policy, "model": model, "source": None,
            "detail": None, "ran": False}
    if policy.startswith("release"):
        echo["hosted_fallback_allowed"] = policy == "release-hosted-fallback"
    if model is None:
        echo["detail"] = "no single vector model in the corpus (give --model)"
        return None, None, "bm25", NO_LOCAL_QE, echo
    idx = str(corpus) if not a.db and ((corpus / "index.json").is_file() or (corpus / "release.json").is_file()) \
        else None
    try:
        qe = E.query_embedder(model, budget=budget, cache=EmbedCache(E.default_cache_path()), index=idx)
    except ValueError as e:
        echo["detail"] = f"{type(e).__name__}: {e}"
        return None, None, "bm25", NO_LOCAL_QE, echo
    echo["source"], echo["detail"] = qe.source, _no_paths(qe.detail)
    allowed = policy == "allow-hosted" or policy == "release-hosted-fallback"
    if qe.embedder is None or (qe.source != "local" and not allowed):
        refused = {"release": "release.json defaults.hosted_fallback is null"}.get(policy, "--query-embedder local")
        echo["source"] = None if qe.embedder is None else f"{qe.source} (refused: {refused})"
        return None, None, "bm25", NO_LOCAL_QE, echo
    echo["ran"] = True
    note = None if qe.source == "local" else f"hosted query embedder ({qe.source}: {qe.detail})"
    return qe.embedder, None, a.mode, note, echo


def _set_width(corpus: Path, vset: str | None) -> int | None:
    """The width (``meta.json: dim``) of the vector set ``vectors/<vset>/`` the search reads (None: no set named, or
    none here). ``_WidthCut`` only cuts a query that is wider, so a stored set at its own width is unchanged."""
    if not vset or "/" in vset or vset.startswith("."):
        return None
    try:
        d = json.loads((Path(corpus) / "vectors" / vset / "meta.json").read_text(encoding="utf-8")).get("dim")
    except (OSError, ValueError):
        return None
    return int(d) if isinstance(d, int) and d > 0 else None


class _WidthCut:
    """A query embedder whose vectors are cut to the first ``dims`` columns and renormalised: the query side of a
    derived vector set (``vectors/<set>@<dims>``, the Matryoshka cut of ``ladder.derive_vector_set``); the model id
    stays the base model's, so the vector set is still recognised as the model's (PKG-188)."""

    def __init__(self, inner, dims: int):
        self.inner, self.dims = inner, int(dims)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def embed_query(self, text: str, **kw):
        import numpy as np
        v = np.asarray(self.inner.embed_query(text, **kw), dtype=np.float32)
        if v.shape[0] > self.dims:
            v = v[:self.dims]
            v = v / max(float(np.linalg.norm(v)), 1e-12)
        return v


def _release_defaults(a, corpus: Path, rel: dict | None, params):
    """PKG-184: the release's query-time defaults for every option the caller did not give. Returns
    ``(model, params, lists, card_profile, rerank, rerank_pool, applied)``; ``applied`` names what was taken."""
    lists = [x.strip() for x in a.lists.split(",") if x.strip()] if a.lists else None
    out = [None, params, lists, a.card_profile, a.rerank, a.rerank_pool, {}]
    d = (rel or {}).get("defaults") if rel else None
    if not isinstance(d, dict):
        return tuple(out)
    applied = out[6]
    model = d.get("embedder")
    own_model = a.model is None and a.dimensions is None  # an explicit --model / --dimensions wins over every default
    if own_model and model and a.mode != "bm25":
        out[0] = applied["embedder"] = model
    if params is None and isinstance(d.get("params"), dict) and d["params"]:
        out[1] = applied["params"] = dict(d["params"])
    fs = d.get("first_stage")
    if isinstance(fs, str) and fs and a.mode != "bm25" and own_model and "first_stage" not in (params or {}):
        kind, _, key = fs.partition("/")
        out[1] = {**(out[1] or {}), "first_stage": kind, **({"ann_key": key} if key else {})}
        applied["first_stage"] = fs
    if model and own_model and a.mode != "bm25" and (d.get("text_form") not in (None, "hdr") or
                                                       d.get("vector_form")):
        vf = d.get("vector_form") or {}
        # the rule of index.adopted.vector_set / findbench.run.vector_set_of (a test keeps the three equal)
        vset = model.replace("/", "--").replace(":", "_") + (f"~{d['text_form']}" if d.get("text_form") not in
                                                             (None, "hdr") else "")
        vset += (f"@{vf['dims']}" if vf.get("dims") else "") + (".i8" if vf.get("dtype") == "int8" else "")
        if not (out[1] or {}).get("vector_set"):
            if (corpus / "vectors" / vset / "meta.json").is_file():
                out[1] = {**(out[1] or {}), "vector_set": vset}
                applied["vector_set"] = vset
            else:  # PKG-188: never silent — the search names it in ``degraded``
                applied["vector_set_missing"] = vset
    by_target = d.get("lists") if isinstance(d.get("lists"), dict) else None
    if lists is None and by_target and not (a.group == "paper" and a.target is None):
        got = by_target.get(a.target or "record")
        if got:
            out[2] = applied["lists"] = list(got)
    if a.card_profile is None and d.get("card_profile") in ("card0", "card1"):
        out[3] = applied["card_profile"] = d["card_profile"]
    rr = d.get("rerank")
    if a.rerank is None and not a.no_rerank and isinstance(rr, dict) and rr.get("model"):
        out[4] = applied["rerank"] = rr["model"]
        if a.rerank_pool is None and isinstance(rr.get("pool"), int):
            out[5] = applied["rerank_pool"] = rr["pool"]
    return tuple(out)


def _search(a, corpus: Path) -> int:
    try:
        filters, params = _search_filters(a), _json_arg(a.params, "params")
    except ValueError as e:
        return _fail("usage", str(e), 2)
    rel = present = None
    if not a.db:
        from .read import release_tiers
        rel, present = release_tiers(corpus)
    partial_note = None
    if a.db:
        store = open_db(a.db)
    elif rel is not None and "T2" not in (present or set()):  # a copy without a verified T2: never open it
        from .partial import PARTIAL_NOTE, PartialStore
        store, partial_note = PartialStore(corpus), PARTIAL_NOTE
    else:
        store = open_index(corpus)
    try:
        d_model, params, lists, card_profile, rerank_arg, rerank_pool, applied = _release_defaults(a, corpus, rel,
                                                                                                   params)
        emb = why = reranker = None
        budget = Budget()
        mode, qe_echo, qe_note = a.mode, None, None
        # the consent rule also holds for --db FILE inside an index directory or release (review nit)
        index_like = _index_like(corpus) or (bool(a.db) and _index_like(Path(a.db).resolve().parent))
        if a.query_embedder:
            if a.mode != "bm25":
                emb, why, mode, qe_note, qe_echo = _local_first_embedder(a, corpus, store, budget, model=d_model)
            else:
                qe_echo = {"policy": a.query_embedder, "model": None, "source": None, "detail": "mode bm25",
                           "ran": False}
        elif a.mode != "bm25" and index_like:
            # PKG-184: index directories and releases never pay a hosted query embedding silently: local first;
            # a release's own hosted fallback (defaults.hosted_fallback, checked by parity) is named in degraded
            # consent, deny by default: only a value a human set on this copy (defaults set) allows it; missing = deny
            hf = ((rel or {}).get("defaults") or {}).get("hosted_fallback") if rel else None
            policy = ("release-hosted-fallback" if hf else "release") if rel else "local"
            emb, why, mode, qe_note, qe_echo = _local_first_embedder(a, corpus, store, budget, model=d_model,
                                                                     policy=policy)
        elif a.mode != "bm25" or rerank_arg is not None:
            emb, why, _ = _embedder(a, budget, store)
        if a.mode == "bm25":
            emb, why = None, None
        cut = _set_width(corpus, (params or {}).get("vector_set"))
        if emb is not None and cut:  # the effective set (release default or --params): the query is cut to its width
            emb = _WidthCut(emb, cut)
        rerank_why = "no OpenRouter key"
        requested_rerank = None
        if a.no_rerank:
            if a.rerank is not None:
                return _fail("usage", "--no-rerank and --rerank contradict each other", 2)
            rerank_arg = None
        if rerank_arg is not None:
            from .rerank import RERANK_MODELS
            if rerank_arg and rerank_arg not in RERANK_MODELS and a.rerank is None:
                rerank_why = (f"the release's default reranker {rerank_arg} is a hosted model: give --rerank "
                              f"{rerank_arg} explicitly to pay for it")  # consent: a default never calls a hosted model
            elif rerank_arg and rerank_arg not in RERANK_MODELS:  # an explicit hosted id: as before PKG-179
                if a.rerank_endpoint:
                    return _fail("usage", f"--rerank-endpoint is for local rerankers ({', '.join(RERANK_MODELS)}), "
                                          f"not the hosted {rerank_arg}", 2)
                from .embed import OpenRouterClient, load_key
                from .rerank import OpenRouterReranker
                key = load_key()
                if key:
                    reranker = OpenRouterReranker(OpenRouterClient(key), budget, rerank_arg)
            else:
                from .rerank import query_reranker
                idx = corpus if not a.db and ((corpus / "index.json").is_file() or
                                              (corpus / "release.json").is_file()) else None
                # PKG-184 consent, deny by default on index directories and releases: the hosted fallback only with
                # --rerank-fallback allow-hosted or a value a human set (defaults.rerank_hosted_fallback); missing = deny
                if index_like:
                    human = ((rel or {}).get("defaults") or {}).get("rerank_hosted_fallback") if rel else None
                    no_fb = a.no_rerank_fallback or not (a.rerank_fallback == "allow-hosted" or human)
                else:
                    no_fb = a.no_rerank_fallback
                try:
                    reranker, _, rerank_why = query_reranker(rerank_arg or None, budget=budget, index=idx,
                                                             endpoints=a.rerank_endpoint,
                                                             allow_fallback=not no_fb)
                except ValueError as e:  # a --rerank-endpoint that is not local
                    return _fail("usage", str(e), 2)
                if reranker is None:
                    from .rerank import default_query_reranker
                    requested_rerank = rerank_arg or default_query_reranker(idx)
        if rerank_pool is not None and rerank_pool < 1:
            return _fail("usage", "--rerank-pool must be a positive integer", 2)
        try:
            res = search(store, a.query, k=a.k, kinds=a.kinds, paper_id=a.paper, max_chars=a.max_chars,
                         mode=mode, embedder=emb, embedder_error=why, reranker=reranker, group=a.group,
                         pool=max(1, a.pool), filters=filters, planner=a.planner, params=params,
                         lists=lists, target=a.target, card_profile=card_profile, agg=a.agg, rerank_pool=rerank_pool,
                         exclude={"paper_ids": list(a.exclude_paper)} if a.exclude_paper else None)
        except ValueError as e:
            return _fail("usage", str(e), 2)
        if partial_note:
            res.setdefault("degraded", []).insert(0, partial_note)
        if applied.get("vector_set_missing"):
            res.setdefault("degraded", []).append(
                f"the release's default vector set vectors/{applied['vector_set_missing']} is absent from this copy: "
                f"dense search used the model's own set (pull it, e.g. pull --model {applied['vector_set_missing']})")
        if rel is not None:
            res["release_defaults"] = {"release": rel.get("release"), "applied": applied}
        if qe_echo is not None:
            qe_echo["ran"] = bool(qe_echo["ran"]) and res.get("mode", "").split("+")[0] in ("dense", "hybrid")
            res["query_embedder"] = qe_echo
        if qe_note:
            res.setdefault("degraded", []).append(qe_note)
            if mode != a.mode:
                res["requested_mode"] = a.mode
        if rerank_arg is not None and reranker is None:
            res.setdefault("degraded", []).append(f"rerank unavailable: {rerank_why}")
            if requested_rerank:
                res["rerank_requested_model"] = requested_rerank
        if budget.spent:
            res["cost_usd"] = round(budget.spent, 8)
    finally:
        store.close()
    _print(res)
    return 0


def _jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                v = json.loads(line)
                if not isinstance(v, dict):
                    raise ValueError(f"{path}:{n} is not a JSON object")
                out.append(v)
    return out


PARITY_K = 10
EXIT_PARITY_FAILED, EXIT_NO_SERVICE, EXIT_BAD_SCORES = 1, 4, 5


def _rerank_parity(a, corpus: Path) -> int:
    """At most ``--n`` hosted calls of ``--depth`` documents cut at the local run's ``doc_chars`` (caps and ledger as
    every paid call; the worst case scales with the cut). Queries with no more than ``PARITY_K`` scored documents
    are skipped (overlap at k is trivially 1 there). Hosted scores that are non-finite or constant fail (exit 5)."""
    import math
    from .embed import EmbedError, OpenRouterClient, load_key
    from .rerank import OpenRouterReranker, check_doc_chars, parity
    from .spend import CapExceeded
    if not 1 <= a.n <= 200 or not PARITY_K < a.depth <= 1000:
        return _fail("usage", f"--n must be in 1..200 and --depth in {PARITY_K + 1}..1000", 2)
    try:
        queries = _jsonl(a.queries)
        local = {str(r.get("qid")): r for r in _jsonl(a.local_scores)}
        cuts = {r.get("doc_chars") for r in local.values() if r.get("doc_chars") is not None}
        if len(cuts) > 1:
            raise ValueError(f"--local-scores holds several doc_chars values {sorted(cuts)}")
        file_cut = next(iter(cuts)) if cuts else None
        if a.doc_chars is not None and file_cut is not None and a.doc_chars != file_cut:
            raise ValueError(f"--doc-chars {a.doc_chars} differs from the scores file's doc_chars {file_cut}")
        doc_chars = check_doc_chars(a.doc_chars if a.doc_chars is not None else (file_cut or DEFAULT_DOC_CHARS))
    except (OSError, ValueError) as e:
        return _fail("usage", f"{type(e).__name__}: {e}", 2)
    todo, short = [], 0
    for q in queries:
        r = local.get(str(q.get("qid")))
        items = r.get("items") if r else None
        if isinstance(items, list) and items and q.get("query"):
            if len(items) <= PARITY_K:
                short += 1
                continue
            try:
                items = sorted(items, key=lambda x: -float(x["score"]))[:a.depth]
            except (KeyError, TypeError, ValueError) as e:
                return _fail("usage", f"--local-scores {q.get('qid')}: bad item ({e})", 2)
            if not all(math.isfinite(float(x["score"])) for x in items):
                return _fail("usage", f"--local-scores {q.get('qid')}: non-finite local score", 2)
            todo.append((q, items))
        if len(todo) == a.n:
            break
    if not todo:
        return _fail("not_found", f"no query of --queries has more than {PARITY_K} local scores in --local-scores "
                                  f"({short} with too few)", 3)
    need = sorted({str(x["id"]) for _, items in todo for x in items if not isinstance(x.get("doc"), str)})
    chunks: dict = {}
    if need:
        store = open_db(a.db) if a.db else open_index(corpus)
        try:
            chunks = store.get_chunks(need)
        finally:
            store.close()
        missing = [i for i in need if i not in chunks]
        if missing:
            return _fail("not_found", f"{len(missing)} scored records are not in the corpus (first {missing[0]}); "
                                      f"give their text as items[].doc", 3)
    key = load_key()
    if not key:
        return _fail("no_key", "no OpenRouter key (OPENROUTER_API_KEY or ~/.config/paperparse/openrouter.env)",
                     EXIT_NO_SERVICE)
    budget = Budget()
    rr = OpenRouterReranker(OpenRouterClient(key), budget, a.hosted)
    rows = []
    for q, items in todo:
        docs = [x["doc"] if isinstance(x.get("doc"), str) else
                f"{chunks[str(x['id'])]['header'] or ''}\n{chunks[str(x['id'])]['body'] or ''}" for x in items]
        try:
            hosted = rr.rerank(q["query"], [d[:doc_chars] for d in docs], doc_chars=doc_chars)
        except (EmbedError, CapExceeded) as e:
            return _fail("hosted_failed", f"{type(e).__name__}: {e}", EXIT_NO_SERVICE, done=len(rows))
        if not all(math.isfinite(x) for x in hosted):
            return _fail("hosted_scores", f"{q.get('qid')}: the hosted reranker returned non-finite or missing "
                                          f"scores", EXIT_BAD_SCORES, done=len(rows))
        if len(set(hosted)) == 1:
            return _fail("hosted_scores", f"{q.get('qid')}: the hosted scores are constant (no ranking)",
                         EXIT_BAD_SCORES, done=len(rows))
        rows.append({"qid": q.get("qid"), **parity([float(x["score"]) for x in items], hosted, k=PARITY_K)})
    taus = [r["kendall_tau"] for r in rows if r["kendall_tau"] is not None]
    overlaps = [r["top10_overlap"] for r in rows if r["top10_overlap"] is not None]
    mean_overlap = round(sum(overlaps) / len(overlaps), 6) if overlaps else None
    out = {"hosted": a.hosted, "queries": len(rows), "skipped_short": short, "depth": a.depth,
           "doc_chars": doc_chars, "mean_kendall_tau": round(sum(taus) / len(taus), 6) if taus else None,
           "mean_top10_overlap": mean_overlap,
           "pass_rule": "mean top-10 overlap >= 0.8 (ties count fractionally, never by input order)",
           "pass": mean_overlap is not None and mean_overlap >= 0.8, "cost_usd": round(budget.spent, 8),
           "per_query": rows}
    _print(out)
    return 0 if out["pass"] else EXIT_PARITY_FAILED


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
        if a.cmd in ("session", "judge"):
            from .session_cli import run as _session_run
            return _session_run(a, corpus)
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
        if a.cmd == "find-results":
            from .read import release_tiers
            from .results import find_results
            rel, _ = release_tiers(corpus)
            dflt = ((rel or {}).get("defaults") or {}).get("results")
            mode = a.results or (dflt if dflt in ("tuples", "rows") else "tuples")
            res = find_results(corpus, task=a.task, dataset=a.dataset, language=a.language, metric=a.metric,
                               system=a.system, k=a.k, rows_too=a.rows_too, results=mode)
            if rel is not None:
                res["release_defaults"] = {"release": rel.get("release"),
                                           "applied": {"results": mode} if a.results is None and dflt else {}}
            _print(res)
            return 0
        if a.cmd == "rerank-parity":
            return _rerank_parity(a, corpus)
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
