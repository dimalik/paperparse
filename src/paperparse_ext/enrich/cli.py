"""``paperparse-enrich`` / ``python -m paperparse_ext.enrich`` — one JSON object on stdout.

render, validate, put, get, status, rebuild, use, facets, papers, facts,
bench {tables, gold-init, gold-check, sample, score}: no model call.
run-meta, run-context (PKG-177), run-facts (PKG-182, result tuples per table): passes through a *local*
OpenAI-compatible chat endpoint (``--endpoint``; any non-local URL is refused before a request).
Exit codes: 0 ok, 1 invalid file (validate) / gold not ok / error, 2 usage or invalid record, 3 not found,
5 the endpoint is not answering.
Corpus directory: ``--corpus DIR``, else ``$PAPERPARSE_CORPUS``, else ``~/.local/share/paperparse/corpus``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..corpus.bundle import bundle_dirs, corpus_dir
from . import bench, store
from .render import flow_text, table_text
from .schema import validate
from .store import FACET_KINDS, StoreError

__all__ = ["main"]


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(f"{self.prog}: {message}")


def _fail(code: str, message: str, exit_code: int, **extra) -> int:
    print(f"error: {message}", file=sys.stderr)
    _print({"error": {"code": code, "message": message, **extra}})
    return exit_code


def _build() -> argparse.ArgumentParser:
    ap = _Parser(prog="paperparse-enrich", description="Enrichment records: verify, store, query, enrichbench.")
    ap.add_argument("--corpus", help="corpus directory (default $PAPERPARSE_CORPUS or "
                                     "~/.local/share/paperparse/corpus)")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    p = sub.add_parser("render", help="a paper's reading flow (or one table) as model input")
    p.add_argument("paper")
    p.add_argument("--table", help="table object id")
    p.add_argument("--max-chars", type=int)
    p = sub.add_parser("validate", help="schema errors and computed stats per record file; nothing stored")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("put", help="verify and store record files (all or nothing)")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("get", help="a stored record")
    p.add_argument("paper")
    p.add_argument("--profile")
    sub.add_parser("status", help="bundles, records per profile, stale and missing records")
    sub.add_parser("rebuild", help="delete enrich.sqlite and index the current profile's records")
    p = sub.add_parser("use", help="make a profile current and rebuild the index")
    p.add_argument("profile")
    p = sub.add_parser("facets", help="facet values of one kind with paper counts")
    p.add_argument("--kind", required=True, choices=FACET_KINDS)
    p.add_argument("--match")
    p.add_argument("--limit", type=int, default=100)
    p = sub.add_parser("papers", help="papers having all given facets")
    p.add_argument("--facet", action="append", required=True, metavar="KIND=VALUE")
    p.add_argument("--limit", type=int, default=100)
    p = sub.add_parser("facts", help="grounded result facts")
    for k in ("task", "dataset", "language", "metric", "paper", "text"):
        p.add_argument(f"--{k}")
    p.add_argument("-k", type=int, default=50)
    b = sub.add_parser("bench", help="enrichbench tooling")
    bs = b.add_subparsers(dest="bcmd", required=True, parser_class=_Parser)
    p = bs.add_parser("tables", help="every table of the papers with its number of numeric cells")
    p.add_argument("papers", nargs="+")
    p = bs.add_parser("gold-init", help="gold stubs, one cell per numeric cell of the named tables")
    p.add_argument("--out", required=True)
    p.add_argument("specs", nargs="+", metavar="PAPER:OID[,OID]")
    p = bs.add_parser("gold-check", help="schema, stored-value and labelling check of a gold directory")
    p.add_argument("dir")
    p = bs.add_parser("sample", help="seeded review sample (TSV)")
    p.add_argument("dir")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p = bs.add_parser("score", help="score records against gold")
    p.add_argument("--gold", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pred")
    g.add_argument("--profile")
    p.add_argument("--out", required=True)
    p = sub.add_parser("run-meta", help="meta pass (keywords, facets, summary) through a local chat endpoint")
    p.add_argument("--endpoint", action="append", required=True, metavar="URL",
                   help="a local OpenAI-compatible base URL, e.g. http://127.0.0.1:9931/v1 (repeatable)")
    p.add_argument("--model", help="served model name (default: the first of GET /models)")
    p.add_argument("--workers", type=int, default=24, help="threads per endpoint (default 24)")
    p.add_argument("--paper", action="append", help="only this paper (id or unique prefix; repeatable)")
    p.add_argument("--max-papers", type=int)
    p.add_argument("--max-chars", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p = sub.add_parser("run-facts", help="result tuples per results table (facts/v1) through a local chat endpoint")
    p.add_argument("--endpoint", action="append", required=True, metavar="URL",
                   help="a local OpenAI-compatible base URL, e.g. http://127.0.0.1:9931/v1 (repeatable)")
    p.add_argument("--model", help="served model name (default: the first of GET /models)")
    p.add_argument("--workers", type=int, default=24, help="threads per endpoint (default 24)")
    p.add_argument("--paper", action="append", help="only this paper (id or unique prefix; repeatable)")
    p.add_argument("--max-tables", type=int, help="ask at most this many tables in this run (whole papers)")
    p.add_argument("--tables-per-paper", type=int, help="tables per paper (profile parameter; default 12)")
    p.add_argument("--max-chars", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p = sub.add_parser("run-context", help="pilot only: one context sentence per chunk record of an index")
    p.add_argument("--index", required=True, help="the index directory (its chunks/)")
    p.add_argument("--endpoint", action="append", required=True, metavar="URL")
    p.add_argument("--model")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--allow-full", action="store_true", help="run on an index without sample")
    return ap


def resolve_paper(corpus: Path, ref: str) -> str:
    ids = [b.name for b in bundle_dirs(corpus)]
    if ref in ids:
        return ref
    cands = [i for i in ids if i.startswith(ref)] if ref else []
    if len(cands) == 1:
        return cands[0]
    if cands:
        raise StoreError("ambiguous", f"ambiguous paper prefix {ref!r}", 2, candidates=cands)
    raise StoreError("not_found", f"unknown paper: {ref}", 3, paper_id=ref)


def _read_record(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _validate(a, corpus: Path) -> int:
    out, bad = [], False
    for path in a.files:
        e = {"path": path, "paper_id": None, "errors": [], "stats": None}
        try:
            rec = _read_record(path)
        except (OSError, ValueError) as x:
            e["errors"] = [f"$: cannot read: {type(x).__name__}: {x}"]
        else:
            e["paper_id"] = rec.get("paper_id") if isinstance(rec, dict) else None
            e["errors"] = validate(rec)
            if not e["errors"]:
                try:
                    doc, sha = store.load_doc(corpus, rec["paper_id"])
                    e["stats"] = store.ground_record(rec, doc, sha)["stats"]
                except StoreError as x:
                    e["errors"] = [f"paper_id: {x}"]
        bad = bad or bool(e["errors"])
        out.append(e)
    _print({"ok": not bad, "files": out})
    return 1 if bad else 0


def _put(a, corpus: Path) -> int:
    computed, errors, code = [], [], 0
    for path in a.files:  # verify all first: an invalid file stores nothing
        try:
            computed.append((path, store.compute(corpus, _read_record(path))))
        except (OSError, ValueError) as x:
            errors.append({"path": path, "code": "invalid", "errors": [f"$: cannot read: {x}"]})
            code = 2
        except StoreError as x:
            errors.append({"path": path, "code": x.code, "message": str(x), **x.extra})
            code = x.exit_code if code == 0 else min(code, x.exit_code)
    if errors:
        print(f"error: {len(errors)} file(s) rejected; nothing stored", file=sys.stderr)
        _print({"stored": [], "errors": errors})
        return code
    stored = []
    for path, rec in computed:
        r = store.put(corpus, rec)
        stored.append({"path": path, "paper_id": r["paper_id"], "profile_id": r["profile_id"], "stats": r["stats"]})
    _print({"stored": stored, "errors": [], "current": store.current_profile(corpus)})
    return 0


def _bench(a, corpus: Path) -> int:
    if a.bcmd == "tables":
        res = {"papers": [{"paper_id": pid, "tables": bench.tables_info(corpus, pid)}
                          for pid in (resolve_paper(corpus, p) for p in a.papers)]}
    elif a.bcmd == "gold-init":
        specs = []
        for s in a.specs:
            ref, sep, oids = s.partition(":")
            ids = [o for o in oids.split(",") if o]
            if not sep or not ids:
                return _fail("usage", f"expected PAPER:OID[,OID], got {s!r}", 2)
            specs.append((resolve_paper(corpus, ref), ids))
        res = {"written": bench.gold_init(corpus, Path(a.out), specs)}
    elif a.bcmd == "gold-check":
        res = bench.gold_check(corpus, Path(a.dir))
        _print(res)
        return 0 if res["ok"] else 1
    elif a.bcmd == "sample":
        res = bench.sample(Path(a.dir), a.n, a.seed, Path(a.out))
    else:
        res = bench.score(corpus, Path(a.gold), Path(a.pred) if a.pred else None, a.profile)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        res = {"out": str(out), "n_papers": res["n_papers"], "pooled": res["pooled"]["metrics"],
               "errors": res["errors"]}
    _print(res)
    return 0


def _served_model(endpoint: str, given: str | None) -> str:
    from . import llm
    if given:
        return given
    ids = llm.ChatClient(endpoint, transport=llm.TRANSPORT).models()
    if not ids:
        raise llm.LLMError(f"{endpoint} lists no model under /models; give --model")
    return ids[0]


def _llm(a, corpus: Path) -> int:
    """run-meta / run-context. On a plain corpus: the given endpoint, no version rule. On an index
    directory (``index.json`` present) both take the index lock and run the stage's preflight (served
    model, vLLM = lock), write the stage's run facts and reuse only what the stage would reuse; the
    model is the stage's (``index.json: enrich``), ``--model`` must agree."""
    import contextlib
    from . import context, llm
    from .run import measure, run_meta
    root = Path(a.index) if a.cmd == "run-context" else corpus
    on_index = (root / "index.json").is_file()
    try:
        for u in a.endpoint:
            llm.check_local(u)
        if a.workers < 1:
            return _fail("usage", "--workers must be ≥ 1", 2)
        kw = {}
        guard = contextlib.nullcontext()
        if on_index:
            from ..index.layout import Layout
            from ..index.stage_enrich import llm_preflight, llm_require, llm_settings, run_facts
            from ..index.stages import Lock, StageError, load_config
            try:
                s = llm_settings(load_config(Layout(root)))
                if a.model and a.model != s["served_model"]:
                    return _fail("usage", f"{root} is an index: its model is {s['served_model']} (index.json enrich), "
                                          f"not {a.model}", 2)
                guard = Lock(Layout(root), f"enrich-cli-{a.cmd}")
                guard.acquire()
                pre = llm_preflight(a.endpoint, s, lambda m: print(m, file=sys.stderr))
            except StageError as e:
                if isinstance(guard, Lock):
                    guard.release()
                return _fail(e.code, f"{e} (an index directory: the CLI runs the stage's preflight)", e.exit_code)
            model = s["served_model"]
            kw = {"provenance": run_facts(pre), "require": llm_require(s)}
            if a.cmd == "run-meta":
                from ..index.stage_inventory import kept_rows
                kw.update(max_model_len=pre["max_model_len"], universe=[r["paper_id"] for r in kept_rows(Layout(root))],
                          max_chars=s["max_chars"], max_tokens=s["max_tokens"], sampling=s["sampling"])
            elif a.cmd == "run-facts":
                from ..index.stage_inventory import kept_rows
                from ..index.stage_results import results_params
                rp = results_params(load_config(Layout(root)))
                kw.update(max_model_len=pre["max_model_len"], universe=[r["paper_id"] for r in kept_rows(Layout(root))],
                          max_chars=rp["max_chars"], max_tokens=rp["max_tokens"], sampling=rp["sampling"])
                if a.tables_per_paper is None:
                    a.tables_per_paper = rp["tables_per_paper"]
            else:
                kw["max_tokens"] = s["ctx_max_tokens"]
        else:
            model = _served_model(a.endpoint[0], a.model)
            kw = {"provenance": {"backend": "cli", "vllm_version": None, "weights_revision": None}}
        try:
            if a.cmd == "run-meta":
                ids = sorted({resolve_paper(corpus, p) for p in a.paper}) if a.paper else None
                for k, v in (("max_chars", a.max_chars), ("max_tokens", a.max_tokens)):
                    if v is not None:
                        kw[k] = v
                res = run_meta(corpus, endpoints=a.endpoint, model_name=model, workers=a.workers, paper_ids=ids,
                               max_papers=a.max_papers, transport=llm.TRANSPORT,
                               log=lambda m: print(m, file=sys.stderr), **kw)
                sel = ids if ids is not None else [b.name for b in bundle_dirs(corpus)]
                if a.max_papers is not None:
                    sel = sel[:max(0, a.max_papers)]
                m = measure(corpus, res["profile"], sel, require=kw.get("require"))
                res["measure"] = {k: v for k, v in m.items() if k != "facets_top"}
            elif a.cmd == "run-facts":
                from .run import current_records, measure_facts, run_facts
                ids = sorted({resolve_paper(corpus, p) for p in a.paper}) if a.paper else None
                for k, v in (("max_chars", a.max_chars), ("max_tokens", a.max_tokens)):
                    if v is not None:
                        kw[k] = v
                res = run_facts(corpus, endpoints=a.endpoint, model_name=model, workers=a.workers, paper_ids=ids,
                                max_tables=a.max_tables, tables_per_paper=a.tables_per_paper, transport=llm.TRANSPORT,
                                log=lambda m: print(m, file=sys.stderr), **kw)
                sel = ids if ids is not None else [b.name for b in bundle_dirs(corpus)]
                recs = current_records(corpus, res["profile"], sel, kw.get("require"))
                m = measure_facts(corpus, res["profile"], sorted(recs), recs)
                res["measure"] = m
            else:
                res = context.run_context(root, endpoints=a.endpoint, model_name=model, workers=a.workers,
                                          allow_full=a.allow_full, transport=llm.TRANSPORT,
                                          log=lambda m: print(m, file=sys.stderr), **kw)
        finally:
            if hasattr(guard, "release"):
                guard.release()
    except llm.NotLocal as e:
        return _fail("not_local", str(e), 2)
    except context.ContextRefused as e:
        return _fail("usage", str(e), 2)
    except llm.ConfigError as e:
        return _fail("config_error", str(e), 2)
    except (llm.ServiceDown, llm.LLMError) as e:
        return _fail("service", str(e), 5)
    _print(res)
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        a = _build().parse_args(argv)
    except _UsageError as e:
        return _fail("usage", str(e), 2)
    corpus = corpus_dir(a.corpus)
    try:
        if a.cmd == "render":
            pid = resolve_paper(corpus, a.paper)
            doc, _ = store.load_doc(corpus, pid)
            if a.table:
                try:
                    text = table_text(doc, a.table)
                except KeyError:
                    return _fail("not_found", f"unknown table {a.table} in {pid}", 3)
            else:
                text = flow_text(doc, a.max_chars)
            res = {"paper_id": pid, "text": text}
        elif a.cmd == "validate":
            return _validate(a, corpus)
        elif a.cmd == "put":
            return _put(a, corpus)
        elif a.cmd == "get":
            res = store.get(corpus, resolve_paper(corpus, a.paper), a.profile)
        elif a.cmd == "status":
            res = store.status(corpus)
        elif a.cmd == "rebuild":
            res = store.rebuild(corpus)
        elif a.cmd == "use":
            res = store.use(corpus, a.profile)
        elif a.cmd == "facets":
            res = {"kind": a.kind, "facets": store.facets(corpus, a.kind, a.match, a.limit)}
        elif a.cmd == "papers":
            filters = []
            for f in a.facet:
                kind, sep, value = f.partition("=")
                if not sep or kind not in FACET_KINDS or not value:
                    return _fail("usage", f"expected KIND=VALUE with KIND in {', '.join(FACET_KINDS)}, got {f!r}", 2)
                filters.append((kind, value))
            res = {"filters": [f"{k}={v}" for k, v in filters], "papers": store.papers(corpus, filters, a.limit)}
        elif a.cmd in ("run-meta", "run-context", "run-facts"):
            return _llm(a, corpus)
        elif a.cmd == "facts":
            paper = resolve_paper(corpus, a.paper) if a.paper else None
            res = {"facts": store.facts(corpus, task=a.task, dataset=a.dataset, language=a.language,
                                        metric=a.metric, paper=paper, text=a.text, limit=a.k)}
        else:
            return _bench(a, corpus)
    except StoreError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except (OSError, ValueError) as e:
        return _fail("error", f"{type(e).__name__}: {e}", 1)
    _print(res)
    return 0
