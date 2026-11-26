"""``python -m paperparse_ext.findbench build-corpus | generate | review-sheet | apply-review | validate``.

Benchmark construction (PKG-151). Evaluation commands live in ``eval_cli.py``. One JSON object
on stdout; progress on stderr. Exit codes: 0 ok, 1 failure / problems, 2 usage, 3 Qwen down.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import BENCH_CORPUS, SRC

__all__ = ["main", "DEFAULT_OUT"]

DEFAULT_OUT = SRC.parent / "findbench" / "v0"


def _say(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="findbench", description="findbench v0 construction")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="benchmark directory (default findbench/v0)")
        p.add_argument("--corpus", type=Path, default=BENCH_CORPUS, help="bench corpus directory")
        p.add_argument("--seed", type=int, default=20261125)
        return p

    p = cmd("build-corpus", "guard, parse from transcripts, add --no-embed, write corpus.json")
    p.add_argument("--skip-parse", action="store_true", help="reuse existing parse directories")
    p = cmd("generate", "generate queries with local Qwen (resumable)")
    p.add_argument("--types", help="comma-separated subset, e.g. T2,T1")
    cmd("review-sheet", "write review.tsv (5 per type, seeded)")
    p = cmd("apply-review", "apply review.tsv verdicts to queries.jsonl")
    p.add_argument("--sheet", type=Path, help="default <out>/review.tsv")
    cmd("validate", "check queries.jsonl against the format and the corpus")
    return ap


def _store(corpus: Path):
    from paperparse_ext.corpus.db import open_db
    db = Path(corpus) / "corpus.sqlite"
    if not db.is_file():
        raise FileNotFoundError(f"{db} missing; run build-corpus first")
    return open_db(db)


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    out: Path = a.out
    if a.cmd == "build-corpus":
        from .corpus import build_corpus
        man = build_corpus(out=out, corpus=a.corpus, skip_parse=a.skip_parse, log=_say)
        bad = [p for p in man["papers"] if p.get("error")]
        _print({"corpus_json": str(out / "corpus.json"), "n_papers": man["n_papers"],
                "failed": [{"work": p["work"], "error": p["error"]} for p in bad]})
        return 1 if bad else 0

    store = _store(a.corpus)
    try:
        if a.cmd == "generate":
            from . import qwen as qw
            from .generate import Generator, load_corpus
            if not qw.healthy():
                _print({"error": "Qwen on :9931 is not healthy; not starting or stopping any service"})
                return 3
            man = json.loads((out / "corpus.json").read_text(encoding="utf-8"))
            pids = [p["paper_id"] for p in man["papers"] if p.get("paper_id")]
            gen = Generator(store, load_corpus(store, pids), qw.Qwen(), out, seed=a.seed,
                            generator_id=qw.model_id(), log=_say)
            types = [t.strip().upper() for t in a.types.split(",")] if a.types else None
            stats = gen.run(types)
            _print({k: {"target": v["target"], "produced": v["produced"], "dropped": v["dropped"],
                        "shortfall": v["shortfall"]} for k, v in stats["types"].items()}
                   | {"qwen_calls_total": stats.get("qwen_calls_total"), "wall_s_total": stats.get("wall_s_total")})
            return 0
        from .review import apply_review, read_queries, write_sheet
        qpath = out / "queries.jsonl"
        if a.cmd == "review-sheet":
            n = write_sheet(read_queries(qpath), store, out / "review.tsv", seed=a.seed)
            _print({"review_tsv": str(out / "review.tsv"), "rows": n})
            return 0
        if a.cmd == "apply-review":
            res = apply_review(a.sheet or out / "review.tsv", qpath)
            _print(res)
            return 1 if res["problems"] else 0
        from .generate import validate_file
        qs = read_queries(qpath)
        probs = validate_file(qs, store, out)
        by_type: dict[str, int] = {}
        for q in qs:
            by_type[q["type"]] = by_type.get(q["type"], 0) + 1
        _print({"queries": len(qs), "by_type": dict(sorted(by_type.items())), "problems": probs})
        return 1 if probs else 0
    finally:
        store.close()
