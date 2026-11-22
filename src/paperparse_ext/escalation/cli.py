"""``python -m paperparse_ext.escalation estimate|mock-run`` . Never contacts a provider."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from .budget import Budget, BudgetExceeded
from .estimate import estimate
from .overlay import OverlayStore
from .pricing import NoValidPrice, UnknownModel, load_pricebook, resolve
from .providers.mock import MockProvider
from .results import ResultStore
from .runner import EscalationRunError, run_escalation
from .models import requests_from_manifest

DEFAULT_MODELS = "opus,fable,astra,argon,flash"


def _today() -> date:
    return datetime.now(timezone.utc).date()


def _cmd_estimate(args: argparse.Namespace) -> int:
    book = load_pricebook()
    on = date.fromisoformat(args.date) if args.date else _today()
    reqs = []
    for d in args.paper_dirs:
        reqs.extend(requests_from_manifest(Path(d), min_priority=args.min_priority))
    print(f"{len(reqs)} requests, mode {args.mode}, prices on {on.isoformat()}")
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        try:
            provider, bare = resolve(book, name)
        except UnknownModel:
            print(f"{name:<34}  unknown model")
            continue
        full = f"{provider}/{bare}"
        try:
            est = estimate(reqs, name, mode=args.mode, on=on, book=book)
        except NoValidPrice:
            print(f"{full:<34}  {len(reqs):>4}  no valid price")
            continue
        except ValueError as exc:
            print(f"{full:<34}  {len(reqs):>4}  {exc}")
            continue
        flag = "" if est.verified else "  unverified"
        print(f"{full:<34}  {len(reqs):>4}  in {est.input_tokens:>9}  "
              f"out {est.output_tokens:>8}  ${est.total_usd:.4f}{flag}")
    return 0


def _cmd_mock_run(args: argparse.Namespace) -> int:
    book = load_pricebook()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    reqs = requests_from_manifest(Path(args.paper_dir))
    budget = Budget(work / "ledger.jsonl")
    try:
        res = run_escalation(reqs, provider=MockProvider(book), model="mock", mode=args.mode,
                             book=book, budget=budget,
                             results=ResultStore(work / "results.jsonl"),
                             overlays=OverlayStore(work / "overlays.jsonl"), on=_today())
    except BudgetExceeded as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except EscalationRunError as exc:
        print(f"error: {' '.join(str(exc).split())}", file=sys.stderr)
        return 1
    counts = Counter(r.status for r in res)
    parts = ", ".join(f"{k} {counts[k]}" for k in ("ok", "error", "refused"))
    print(f"{len(res)} results: {parts}")
    print(f"ledger total ${budget.spent()['total']:.6f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse_ext.escalation",
                                 description="Escalation dry runs (no provider contacted).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="estimate the cost of escalating flagged items")
    e.add_argument("paper_dirs", nargs="+", metavar="PAPER_DIR")
    e.add_argument("--models", default=DEFAULT_MODELS)
    e.add_argument("--mode", choices=["batch", "sync"], default="batch")
    e.add_argument("--min-priority", choices=["high", "normal", "low"], default="low")
    e.add_argument("--date", default=None, help="YYYY-MM-DD (default: today, UTC)")
    m = sub.add_parser("mock-run", help="run the flagged items through the mock provider")
    m.add_argument("paper_dir", metavar="PAPER_DIR")
    m.add_argument("--work", required=True)
    m.add_argument("--mode", choices=["batch", "sync"], default="batch")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "estimate":
            return _cmd_estimate(args)
        return _cmd_mock_run(args)
    except (OSError, ValueError) as exc:
        print(f"error: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
