"""findbench evaluation CLI: ``python -m paperparse_ext.findbench.eval_cli run | pool | judge | score | report``.

- ``run``: search variants -> ``<out>/<variant>.jsonl`` + ``run-meta.json`` (paid calls only through
  the corpus client, budget and ledger; ``--max-usd`` is the per-command cap).
- ``pool``: top ``--depth`` of every variant + gold, minus judged pairs -> pool.jsonl.
- ``judge``: local Qwen grades the pool -> judgments.jsonl (resumable) + flags.tsv;
  ``--sample-agreement N`` writes the human agreement sheet instead.
- ``score``: per-query scores and means; Cohen's kappa from a filled agreement sheet.
- ``report``: Markdown + JSON with tables, gates, rerank comparison and validity.

The queries file and db default to those recorded in ``<runs>/run-meta.json``.

PKG-20261127-181 (on an index directory; also ``scripts/paperparse-findbench <command>``):

- ``ladder --index DIR [--steps S] [--rerank-profile P] [--model ID] [--endpoint URL]…``: the index stage
  ``bench`` (same as ``paperparse-index run bench``); its exit code.
- ``bakeoff --index DIR [--max-usd 1]``: the embedder bake-off → ``reports/bakeoff.{json,md}``.
- ``hosted-subset --index DIR [--min N] [--out FILE]`` (PKG-191): the gold-anchored paper subset the hosted arms are
  embedded and scored on → ``bench/hosted-subset.json`` (``findbench.hosted_subset``).
- ``regress --index DIR [--update]``: the regression pack against its baseline (exit 0 / 1; 2 no baseline or
  another build's).
- ``audit-apply --index DIR --pools SHEET --agreement SHEET``: the user's audit (kappa, corrections,
  ``reviewed``, flipped choices).
- ``add-set --index DIR --file FILE --name QS-U [--endpoint URL]… [--judge-endpoint URL]…``: a new query set,
  frozen, run, judged, gates side by side.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROMPT_FILE = Path(__file__).resolve().parents[3] / "findbench/v0/prompts/judge.txt"


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _meta(runs: Path | None) -> dict:
    p = Path(runs) / "run-meta.json" if runs else None
    return json.loads(p.read_text()) if p and p.is_file() else {}


def _queries(a, meta: dict) -> list[dict]:
    from .run import load_queries
    path = getattr(a, "queries", None) or meta.get("queries_file")
    if not path:
        raise SystemExit("no queries file: pass --queries (or --runs with a run-meta.json)")
    return load_queries(Path(path))


def _store(path):
    from paperparse_ext.corpus.db import open_db
    if not path:
        return None
    if not Path(path).is_file():
        raise SystemExit(f"db not found: {path}")
    return open_db(path)


def cmd_run(a) -> int:
    from .run import run
    return run(db=Path(a.db), queries=Path(a.queries), variants=Path(a.variants), out=Path(a.out), only=a.only,
               k=a.k, max_chars=a.max_chars, max_usd=a.max_usd, order_seed=a.order_seed, log=_err)


def cmd_pool(a) -> int:
    from .judge import build_pool
    meta = _meta(a.runs)
    rows = build_pool(Path(a.runs), _queries(a, meta), depth=a.depth,
                      judgments=Path(a.judgments) if a.judgments else None)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"pairs": len(rows), "queries": len({r["qid"] for r in rows}), "out": str(out)}))
    return 0


def cmd_judge(a) -> int:
    from .judge import JUDGE_PROMPT, judge_pool, sample_agreement
    store = _store(a.db)
    try:
        if a.sample_agreement:
            if not a.judgments:
                raise SystemExit("--sample-agreement needs --judgments")
            meta = _meta(a.runs)
            n = sample_agreement(Path(a.judgments), _queries(a, meta), store, Path(a.out), n=a.sample_agreement)
            print(json.dumps({"sampled": n, "out": a.out}))
            return 0
        prompt = PROMPT_FILE.read_text(encoding="utf-8") if PROMPT_FILE.is_file() else JUDGE_PROMPT
        pool = [json.loads(x) for x in Path(a.pool).read_text(encoding="utf-8").splitlines() if x.strip()]
        res = judge_pool(pool, store, Path(a.out), max_pairs=a.max_pairs, prompt=prompt, log=_err)
        print(json.dumps(res))
        return 0
    finally:
        if store is not None:
            store.close()


def cmd_score(a) -> int:
    from .judge import load_judgments, load_runs, read_agreement
    from .metrics import aggregate
    from .report import score_runs
    out: dict = {}
    if a.runs:
        meta = _meta(a.runs)
        store = _store(a.db or meta.get("db"))
        try:
            scored = score_runs(load_runs(Path(a.runs)), _queries(a, meta),
                                load_judgments(Path(a.judgments) if a.judgments else None), store)
        finally:
            if store is not None:
                store.close()
        if a.out:
            with Path(a.out).open("w", encoding="utf-8") as f:
                for v, sc in scored.items():
                    for qid, s in sc.items():
                        f.write(json.dumps({"variant": v, **s}) + "\n")
        out["means"] = {v: aggregate(sc.values()) for v, sc in scored.items()}
    if a.agreement:
        if not a.judgments:
            raise SystemExit("--agreement needs --judgments")
        out["agreement"] = read_agreement(Path(a.agreement), Path(a.judgments))
    print(json.dumps(out, indent=1))
    return 0


def cmd_report(a) -> int:
    from .judge import load_judgments, load_runs, read_agreement
    from .report import build_report, write_report
    meta = _meta(a.runs)
    queries = _queries(a, meta)
    judgments = Path(a.judgments) if a.judgments else None
    flags = judgments.parent / "flags.tsv" if judgments else None
    n_flags = (len(flags.read_text().splitlines()) - 1) if flags and flags.is_file() else None
    kappa = read_agreement(Path(a.agreement), judgments) if (a.agreement and judgments) else None
    store = _store(a.db or meta.get("db"))
    try:
        rep = build_report(load_runs(Path(a.runs)), queries, load_judgments(judgments), meta=meta, store=store,
                           n_flags=n_flags, kappa=kappa, label=Path(a.out).name)
    finally:
        if store is not None:
            store.close()
    md, js = write_report(rep, Path(a.out))
    print(json.dumps({"md": str(md), "json": str(js)}))
    return 0


def _open_index(index) -> tuple[Path, object]:
    from paperparse_ext.corpus.db import open_db
    root = Path(index)
    if not (root / "corpus.sqlite").is_file():
        raise SystemExit(f"not an index with corpus.sqlite: {root}")
    return root, open_db(root / "corpus.sqlite")


def cmd_ladder(a) -> int:
    from paperparse_ext.index.layout import Layout
    from paperparse_ext.index.stages import StageError, run_stage
    try:
        code, rep = run_stage(Layout(a.index), "bench", redo=a.redo,
                              options={"steps": a.steps, "rerank_profile": a.rerank_profile, "model": a.model,
                                       "endpoint": a.endpoint})
    except StageError as e:
        print(json.dumps({"error": {"code": e.code, "message": str(e)}}))
        return e.exit_code
    print(json.dumps({"gate": rep["gate"], "warnings": rep["warnings"], "next": rep["next"]}, ensure_ascii=False))
    return code


def cmd_bakeoff(a) -> int:
    from .bakeoff import bakeoff
    root, store = _open_index(a.index)
    try:
        code, rep = bakeoff(root, store, max_usd=a.max_usd, log=_err)
    finally:
        store.close()
    print(json.dumps({k: rep.get(k) for k in ("first_line", "choice", "cost_usd", "notes", "error")}, ensure_ascii=False))
    return code


def cmd_hosted_subset(a) -> int:
    from paperparse_ext.corpus.db import open_db

    from .hosted_subset import build_subset, write_subset
    root = Path(a.index)
    if not (root / "index.json").is_file():
        print(json.dumps({"error": {"code": "not_found", "message": f"no index at {root}"}}))
        return 3
    store = open_db(root / "corpus.sqlite") if (root / "corpus.sqlite").is_file() else None  # record gold → papers
    try:
        rec = build_subset(root, subset_min=a.min, store=store)
    except ValueError as e:
        print(json.dumps({"error": {"code": "usage", "message": str(e)}}))
        return 2
    finally:
        if store is not None:
            store.close()
    if not rec["counts"]["gold"]:
        print(json.dumps({"error": {"code": "no_gold", "message": "no gold paper of the read sets is a pilot paper "
                                                                  "(build the query sets first: sets build)"}}))
        return 2
    path = write_subset(root, rec, Path(a.out) if a.out else None)
    print(json.dumps({"file": str(path), "sha256": rec["sha256"], "counts": rec["counts"], "rule": rec["rule"]},
                     ensure_ascii=False))
    return 0


def cmd_regress(a) -> int:
    from .regress import regress
    root, store = _open_index(a.index)
    try:
        code, rep = regress(root, store, update=a.update, log=_err)
    finally:
        store.close()
    out = {k: v for k, v in rep.items() if k not in ("now", "baseline")}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    for f in rep.get("failures") or []:
        _err(f"REGRESSION {f}")
    return code


def cmd_audit_apply(a) -> int:
    from .report import audit_apply
    root, store = _open_index(a.index)
    try:
        rep = audit_apply(root, Path(a.pools), Path(a.agreement), store=store)
    finally:
        store.close()
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 2 if rep.get("error") else 0


def cmd_add_set(a) -> int:
    from .ladder import add_set
    root, store = _open_index(a.index)
    try:
        code, rep = add_set(root, store, Path(a.file), a.name, embed_endpoints=a.endpoint,
                            judge_endpoints=a.judge_endpoint, log=_err)
    finally:
        store.close()
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return code


def _sweep_cfg(a):
    from paperparse_ext.index.layout import repo_root

    from .sweep import DEFAULT_FILE, load
    return load(Path(a.sweeps_file or (repo_root() / DEFAULT_FILE)))


def cmd_sweep(a) -> int:
    """``sweep run | status | plan | emit-config | bundle`` (PKG-20261127-186)."""
    from . import sweep as S
    from . import sweep_report as R
    from . import sweep_run as SR
    if a.sweep_cmd == "run":
        code, out = SR.drive(Path(a.index), sweeps_file=a.sweeps_file, only=a.only, where=a.where, judge=a.judge,
                             judge_endpoints=a.endpoint, allow_hosted=a.allow_hosted, max_usd=a.max_usd or 0.0,
                             log=_err)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return code
    root = Path(a.index)
    if not (root / "index.json").is_file():
        print(json.dumps({"error": {"code": "not_found", "message": f"no index.json in {root}"}}))
        return SR.EXIT_NOT_FOUND
    try:
        cfg = _sweep_cfg(a)
    except S.SweepError as e:
        print(json.dumps({"error": {"code": "usage", "message": str(e)}}))
        return S.EXIT_USAGE
    if a.sweep_cmd == "status":
        st = S.load_state(root)
        rows = [{"id": s["id"], "status": (st["sweeps"].get(s["id"]) or {}).get("status", "not run"),
                 "why": (st["sweeps"].get(s["id"]) or {}).get("why")} for s in cfg["sweeps"]]
        for r in rows:
            _err(f"{r['id']:6} {r['status']:14} {r['why'] or ''}")
        print(json.dumps({"sweeps_sha256": cfg["sha256"], "sweeps": rows, "adopted": st.get("adopted")},
                         ensure_ascii=False, indent=1))
        return 0
    if a.sweep_cmd == "plan":
        out = SR.plan(root, cfg, where=a.where, allow_hosted=a.allow_hosted, max_usd=a.max_usd or 0.0, only=a.only)
        for r in out["sweeps"]:
            _err(f"{r['id']:6} {r['where']:2} {r['status']:14} arms {r['arms']:4} gpu-h {r['est_gpu_hours']:5} "
                 f"cpu-s {r['est_cpu_seconds']}  needs {r['needs']}" + (f"  next: {r['commands'][0]}"
                                                                         if r['commands'] else ""))
        _err(f"total [est.]: {out['est_gpu_hours_total']} GPU-h, {out['est_cpu_hours_total']} CPU-h; "
             f"preflight errors: {len(out['preflight']['errors'])}")
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return S.EXIT_USAGE if out["preflight"]["errors"] else 0
    if a.sweep_cmd == "emit-config":
        tpl = json.loads(Path(a.template).read_text(encoding="utf-8"))
        state = S.load_state(root)
        try:
            from paperparse_ext.corpus.db import open_db
            store = open_db(root / "corpus.sqlite")
            try:  # @base defaults resolve on the configuration the sweeps started from
                base, _ = SR.base_variant(root, store, state.get("start") or {})
            finally:
                store.close()
            out = R.emit_config(cfg, state, tpl, base=base, allow_incomplete=a.allow_incomplete)
        except ValueError as e:
            print(json.dumps({"error": {"code": "usage", "message": str(e)}}))
            return S.EXIT_USAGE
        from paperparse_ext.index.layout import write_json_atomic
        write_json_atomic(Path(a.out), out)
        print(json.dumps({"out": a.out, "sweeps_sha256": out["sweeps_sha256"], "resweep": out["resweep"]}))
        return 0
    if a.sweep_cmd == "bundle":
        try:
            print(json.dumps(SR.bundle(root, Path(a.out)), ensure_ascii=False, indent=1))
        except ValueError as e:
            print(json.dumps({"error": {"code": "usage", "message": str(e)}}))
            return S.EXIT_USAGE
        return 0
    return S.EXIT_USAGE


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="findbench-eval", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run search variants over the queries")
    r.add_argument("--db", required=True)
    r.add_argument("--queries", required=True)
    r.add_argument("--variants", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--only", action="append", default=None)
    r.add_argument("--k", type=int, default=25)
    r.add_argument("--max-chars", type=int, default=1200)
    r.add_argument("--max-usd", type=float, default=0.50)
    r.add_argument("--order-seed", type=int, default=20261125)
    r.set_defaults(fn=cmd_run)
    po = sub.add_parser("pool", help="pool the top hits of all variants for judging")
    po.add_argument("--runs", required=True)
    po.add_argument("--depth", type=int, default=5)
    po.add_argument("--out", required=True)
    po.add_argument("--judgments", default=None, help="pairs already judged are left out")
    po.add_argument("--queries", default=None)
    po.set_defaults(fn=cmd_pool)
    j = sub.add_parser("judge", help="grade pooled pairs with the local Qwen")
    j.add_argument("--pool")
    j.add_argument("--db", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--max-pairs", type=int, default=2000)
    j.add_argument("--sample-agreement", type=int, default=0)
    j.add_argument("--judgments", default=None)
    j.add_argument("--runs", default=None)
    j.add_argument("--queries", default=None)
    j.set_defaults(fn=cmd_judge)
    s = sub.add_parser("score", help="per-query scores; kappa from an agreement sheet")
    s.add_argument("--runs", default=None)
    s.add_argument("--judgments", default=None)
    s.add_argument("--queries", default=None)
    s.add_argument("--db", default=None)
    s.add_argument("--agreement", default=None)
    s.add_argument("--out", default=None)
    s.set_defaults(fn=cmd_score)
    rp = sub.add_parser("report", help="Markdown + JSON report with gates")
    rp.add_argument("--runs", required=True)
    rp.add_argument("--judgments", default=None)
    rp.add_argument("--out", required=True)
    rp.add_argument("--queries", default=None)
    rp.add_argument("--db", default=None)
    rp.add_argument("--agreement", default=None)
    rp.set_defaults(fn=cmd_report)
    la = sub.add_parser("ladder", help="the bench stage: ladder steps, judging, report")
    la.add_argument("--index", required=True)
    la.add_argument("--steps", default=None)
    la.add_argument("--rerank-profile", default=None)
    la.add_argument("--model", default=None)
    la.add_argument("--endpoint", action="append", default=None)
    la.add_argument("--redo", action="store_true")
    la.set_defaults(fn=cmd_ladder)
    bo = sub.add_parser("bakeoff", help="embedder bake-off (hosted arms' query vectors under --max-usd)")
    bo.add_argument("--index", required=True)
    bo.add_argument("--max-usd", type=float, default=1.0)
    bo.set_defaults(fn=cmd_bakeoff)
    hs = sub.add_parser("hosted-subset", help="the gold-anchored paper subset of the hosted comparison arms")
    hs.add_argument("--index", required=True)
    hs.add_argument("--min", type=int, default=None, help="at least this many papers (default index.json "
                                                          "hosted.subset_min, else 2000)")
    hs.add_argument("--out", default=None, help="default bench/hosted-subset.json in the index")
    hs.set_defaults(fn=cmd_hosted_subset)
    rg = sub.add_parser("regress", help="the regression pack against its baseline")
    rg.add_argument("--index", required=True)
    rg.add_argument("--update", action="store_true", help="rewrite the baseline (explicit)")
    rg.set_defaults(fn=cmd_regress)
    au = sub.add_parser("audit-apply", help="apply the user's audit sheets")
    au.add_argument("--index", required=True)
    au.add_argument("--pools", required=True)
    au.add_argument("--agreement", required=True)
    au.set_defaults(fn=cmd_audit_apply)
    ad = sub.add_parser("add-set", help="add a user query set (e.g. QS-U)")
    ad.add_argument("--index", required=True)
    ad.add_argument("--file", required=True)
    ad.add_argument("--name", required=True)
    ad.add_argument("--endpoint", action="append", default=None, help="local embed endpoint for the arms in use")
    ad.add_argument("--judge-endpoint", action="append", default=None, help="local chat endpoint(s) for judging")
    ad.set_defaults(fn=cmd_add_set)
    sw = sub.add_parser("sweep", help="pre-registered parameter sweeps (configs/sweeps-85k.json)")
    swsub = sw.add_subparsers(dest="sweep_cmd", required=True)
    for name, help_ in (("run", "run the sweeps (resumable; builds what the servers allow)"),
                        ("status", "every sweep's status"), ("plan", "order, needs, estimates, preflight"),
                        ("emit-config", "the full-run config from the adopted state"),
                        ("bundle", "the results to copy back (no vectors, no run lines)")):
        x = swsub.add_parser(name, help=help_)
        x.add_argument("--index", required=True)
        x.add_argument("--sweeps-file", default=None)
        if name in ("run", "plan"):
            x.add_argument("--only", action="append", default=None)
            x.add_argument("--where", choices=["L", "Lg", "S"], default="S")
            x.add_argument("--allow-hosted", action="store_true")
            x.add_argument("--max-usd", type=float, default=None)
        if name == "run":
            x.add_argument("--judge", choices=["auto", "require", "off"], default=None,
                           help="default: require with --where S, else auto")
            x.add_argument("--endpoint", action="append", default=None, help="judge chat endpoint(s)")
        if name == "emit-config":
            x.add_argument("--template", required=True)
            x.add_argument("--allow-incomplete", action="store_true", help="emit although a sweep is not final")
            x.add_argument("--out", required=True)
        if name == "bundle":
            x.add_argument("--out", required=True)
        x.set_defaults(fn=cmd_sweep)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "judge" and not a.sample_agreement and not a.pool:
        _err("judge needs --pool (or --sample-agreement N)")
        return 2
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
