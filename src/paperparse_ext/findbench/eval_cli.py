"""findbench evaluation CLI: ``python -m paperparse_ext.findbench.eval_cli run | pool | judge | score | report``.

- ``run``: search variants -> ``<out>/<variant>.jsonl`` + ``run-meta.json`` (paid calls only through
  the corpus client, budget and ledger; ``--max-usd`` is the per-command cap).
- ``pool``: top ``--depth`` of every variant + gold, minus judged pairs -> pool.jsonl.
- ``judge``: local Qwen grades the pool -> judgments.jsonl (resumable) + flags.tsv;
  ``--sample-agreement N`` writes the human agreement sheet instead.
- ``score``: per-query scores and means; Cohen's kappa from a filled agreement sheet.
- ``report``: Markdown + JSON with tables, gates, rerank comparison and validity.

The queries file and db default to those recorded in ``<runs>/run-meta.json``.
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
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "judge" and not a.sample_agreement and not a.pool:
        _err("judge needs --pool (or --sample-agreement N)")
        return 2
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
