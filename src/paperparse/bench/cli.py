"""``paperparse-bench``: run systems over the benchmark, compare runs, show gold status.

* ``paperparse-bench run --system S [--split dev|dev2|test|gen|shadow] [--paper ID ...]
  [--pdf arxiv|venue] [--run-id X] [--config cfg.yaml]
  [--cache-mode rw|ro|refresh|off] [--llm-concurrency N]
  [--llm-cache-prompt on|off] [--paper-concurrency N]
  [--max-pages N] [--overwrite]``
  (one split per run; ``--paper`` only for the open splits ``dev``/``dev2``;
  ``test``/``gen`` report aggregates
  only, addendum §27.1)
* ``paperparse-bench compare RUN_A RUN_B``
* ``paperparse-bench status``
* ``paperparse-bench gap RUN_DEV RUN_TEST [RUN_GEN]`` (§28 item 4; writes ``gap.md``)
* ``paperparse-bench milestone-check PREV_DEV PREV_TEST PREV_GEN NEW_DEV NEW_TEST NEW_GEN``
  (§28 item 5; prints ``overfit: yes|no``)

Papers and splits come from the active set (``bench/active.yaml``), falling back to the
manifest's core entries.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from paperparse.bench.baselines import SYSTEMS
from paperparse.bench.manifest import BLIND_SPLITS, SPLITS, active_entries, load_manifest
from paperparse.bench.report import compare, gap, load_results, milestone_check
from paperparse.config import Config
from paperparse.llm.client import LLMRunAborted

__all__ = ["main", "status_table"]

USABLE_COVERAGE = 0.85  # on coverage_body, as in testgen
BODY_ONLY_APPENDIX = 0.5


def _roots(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--manifest", type=Path, default=Path("bench/papers.yaml"))
    ap.add_argument("--active", type=Path, default=None,
                    help="active set (default: active.yaml next to the manifest)")
    ap.add_argument("--gold-root", type=Path, default=None,
                    help="default: bench/gold, bench/gold_gen for gen, bench/gold_shadow for shadow")
    ap.add_argument("--papers-root", type=Path, default=Path("papers"))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="paperparse-bench",
                                 description="Benchmark runner for paperparse.")
    sub = ap.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a system over the benchmark and score it")
    r.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    r.add_argument("--split", choices=list(SPLITS), default="dev")
    r.add_argument("--paper", action="append", dest="papers", metavar="ID",
                   help="paper id of an open split, dev or dev2 (repeatable); rejected for test/gen/shadow")
    r.add_argument("--pdf", action="append", dest="pdf_ids", choices=["arxiv", "venue"],
                   help="pdf id (repeatable; default both)")
    r.add_argument("--run-id")
    r.add_argument("--config", type=Path, help="YAML config file")
    r.add_argument("--cache-mode", choices=["rw", "ro", "refresh", "off"])
    r.add_argument("--llm-concurrency", type=int, metavar="N",
                   help="LLM requests in flight per server (overrides llm.max_concurrency)")
    r.add_argument("--llm-cache-prompt", choices=["on", "off"],
                   help="llama.cpp cache_prompt of the request body (overrides "
                        "llm.cache_prompt)")
    r.add_argument("--paper-concurrency", type=int, default=1, metavar="N",
                   help="pairs processed at once (default 1)")
    r.add_argument("--max-pages", type=int)
    r.add_argument("--overwrite", action="store_true",
                   help="delete an existing run directory with the same run id first")
    r.add_argument("--reports-root", type=Path, default=Path("bench/reports"))
    _roots(r)

    c = sub.add_parser("compare", help="per-type/per-tag deltas between two runs")
    c.add_argument("run_a", type=Path)
    c.add_argument("run_b", type=Path)
    c.add_argument("--reports-root", type=Path, default=Path("bench/reports"),
                   help="where to look for bare run ids")

    s = sub.add_parser("status", help="gold/test availability per paper and pdf")
    _roots(s)

    g = sub.add_parser("gap", help="dev-test / dev-gen pass-rate gaps of a milestone")
    g.add_argument("run_dev", type=Path)
    g.add_argument("run_test", type=Path)
    g.add_argument("run_gen", type=Path, nargs="?")
    g.add_argument("--reports-root", type=Path, default=Path("bench/reports"))

    m = sub.add_parser("milestone-check", help="overfitting flag between two milestones")
    for name in ("prev_dev", "prev_test", "prev_gen", "new_dev", "new_test", "new_gen"):
        m.add_argument(name, type=Path)
    m.add_argument("--reports-root", type=Path, default=Path("bench/reports"))
    return ap


def _resolve_run(p: Path, reports_root: Path) -> Path:
    if p.exists():
        return p
    alt = reports_root / p
    return alt if alt.exists() else p


def _cov(x: object) -> str:
    return f"{x:.3f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else "—"


def status_table(manifest_path: Path, gold_root: Path | None, papers_root: Path,
                 active_path: Path | None = None) -> str:
    """Markdown table over the active set: paper x pdf with PDF/gold presence, coverage
    (all, body, appendix), #tests, usable (coverage_body >= 0.85) and body_only
    (usable, coverage_appendix < 0.5). `gold_root` None: the split's default root."""
    from paperparse.bench.runner import default_gold_root

    load_manifest(manifest_path)
    L = ["| paper | split | pdf | pdf present | gold | coverage | coverage_body | "
         "coverage_appendix | tests | usable | body_only |",
         "|---|---|---|---|---|---:|---:|---:|---:|---|---|"]
    n_usable = 0
    for p in active_entries(manifest_path, active_path):
        root = gold_root if gold_root is not None else default_gold_root(p.split)
        gold = (root / p.paper_id / "gold.json").is_file()
        for pdf_id in ("arxiv", "venue"):
            pdf = (papers_root / p.paper_id / f"{pdf_id}.pdf").is_file()
            data: dict = {}
            al = root / p.paper_id / f"alignment.{pdf_id}.json"
            if al.is_file():
                try:
                    data = json.loads(al.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    data = {}
            cov, body, app = (data.get("coverage"), data.get("coverage_body"),
                              data.get("coverage_appendix"))
            tp = root / p.paper_id / f"tests.{pdf_id}.jsonl"
            n_tests = (sum(1 for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip())
                       if tp.is_file() else 0)
            usable = isinstance(body, (int, float)) and body >= USABLE_COVERAGE
            b_only = usable and isinstance(app, (int, float)) and app < BODY_ONLY_APPENDIX
            n_usable += usable
            L.append(f"| {p.paper_id} | {p.split} | {pdf_id} | {'yes' if pdf else 'no'} | "
                     f"{'yes' if gold else 'no'} | {_cov(cov)} | {_cov(body)} | {_cov(app)} | "
                     f"{n_tests} | {'yes' if usable else 'no'} | {'yes' if b_only else 'no'} |")
    L += ["", f"{n_usable} usable pairs (coverage_body >= {USABLE_COVERAGE})."]
    return "\n".join(L)


def _concurrency_warnings(meta: dict) -> None:
    """stderr warnings: context overflows; more requests in flight than server slots."""
    k = int(meta.get("context_overflows") or 0)
    if k > 0:
        print(f"warning: {k} LLM request(s) overflowed the server's context slot; see "
              f"docs/CONCURRENCY.md (--parallel splits --ctx-size across slots)",
              file=sys.stderr)
    slots = (meta.get("server") or {}).get("total_slots")
    n = int(meta.get("llm_max_concurrency") or 1)
    if isinstance(slots, int) and n > slots:
        print(f"warning: llm.max_concurrency={n} exceeds the server's {slots} slot(s); "
              f"extra requests queue at the server", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "run":
        from paperparse.bench.runner import run

        if args.papers and args.split in BLIND_SPLITS:
            print(f"error: --paper is not allowed for the blind split {args.split!r}",
                  file=sys.stderr)
            return 2
        cfg = Config.load(args.config)
        if args.cache_mode or args.llm_concurrency is not None or args.llm_cache_prompt:
            data = cfg.model_dump()
            if args.cache_mode:
                data["llm"]["cache_mode"] = args.cache_mode
            if args.llm_concurrency is not None:
                data["llm"]["max_concurrency"] = args.llm_concurrency
            if args.llm_cache_prompt:
                data["llm"]["cache_prompt"] = args.llm_cache_prompt == "on"
            try:
                cfg = Config.model_validate(data)
            except ValueError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        try:
            run_dir = run(args.system, split=args.split, papers=args.papers,
                          pdf_ids=tuple(args.pdf_ids) if args.pdf_ids else ("arxiv", "venue"),
                          run_id=args.run_id, config=cfg, max_pages=args.max_pages,
                          gold_root=args.gold_root, papers_root=args.papers_root,
                          reports_root=args.reports_root, manifest_path=args.manifest,
                          overwrite=args.overwrite, active_path=args.active,
                          paper_concurrency=args.paper_concurrency)
        except FileExistsError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except LLMRunAborted as exc:
            print(f"error: run stopped: {exc}", file=sys.stderr)
            return 3
        data = load_results(run_dir)
        meta = data["run_meta"]
        _concurrency_warnings(meta)
        o = data["aggregates"]["all"]["overall"]
        rate = "—" if o["rate"] is None else f"{100 * o['rate']:.1f}%"
        if data.get("blind"):
            n_err = sum(e["count"] for e in meta.get("error_counts", []))
            print(f"{run_dir}: blind split {meta['split']}: {meta.get('n_pairs', 0)} pairs, "
                  f"{o['n']} tests, pass rate {rate}, {n_err} pairs with errors "
                  f"(aggregates only)")
            return 0
        crashes = meta.get("crashes", [])
        errors = meta.get("pair_errors", [])
        print(f"{run_dir}: {len(meta.get('pairs', {}))} pairs, {o['n']} tests, "
              f"pass rate {rate}, {len(crashes)} crashed pairs, "
              f"{len(errors)} pairs with input/scoring errors")
        return 0
    if args.command == "compare":
        print(compare(_resolve_run(args.run_a, args.reports_root),
                      _resolve_run(args.run_b, args.reports_root)))
        return 0
    if args.command == "status":
        print(status_table(args.manifest, args.gold_root, args.papers_root, args.active))
        return 0
    if args.command == "gap":
        rr = args.reports_root
        try:
            print(gap(_resolve_run(args.run_dev, rr), _resolve_run(args.run_test, rr),
                      _resolve_run(args.run_gen, rr) if args.run_gen else None))
        except (ValueError, OSError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "milestone-check":
        rr = args.reports_root
        try:
            _, _, text = milestone_check(*(_resolve_run(getattr(args, n), rr) for n in (
                "prev_dev", "prev_test", "prev_gen", "new_dev", "new_test", "new_gen")))
        except (ValueError, OSError, KeyError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(text)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
