"""Command line: `paperparse parse <pdf> -o <out.json> [options]` and
`paperparse verify <document.json> <pdf> [-o <out.json>]`.

Also runnable as `python -m paperparse.cli`.
"""

from __future__ import annotations

import argparse
import json
import sys

from paperparse.config import Config
from paperparse.pipeline import parse

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="paperparse",
                                 description="Parse academic PDFs into Document JSON.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("parse", help="parse one PDF into Document JSON")
    p.add_argument("pdf", help="input PDF")
    p.add_argument("-o", "--output", required=True, help="output JSON path")
    p.add_argument("--config", help="YAML config file")
    p.add_argument("--no-llm", action="store_true", help="do not use the LLM (use_llm=False)")
    p.add_argument("--cache-mode", choices=["rw", "ro", "refresh", "off"],
                   help="LLM cache mode (llm.cache_mode)")
    p.add_argument("--llm-concurrency", type=int, metavar="N",
                   help="LLM requests in flight (llm.max_concurrency)")
    p.add_argument("--llm-cache-prompt", choices=["on", "off"],
                   help="llama.cpp cache_prompt of the request body (llm.cache_prompt)")
    p.add_argument("--skip", default="", help="comma-separated stage names to skip")
    p.add_argument("--strict", action="store_true",
                   help="exit with code 2 when the document has an error diagnostic")
    p.add_argument("--quiet", action="store_true", help="no per-stage progress on stderr")

    v = sub.add_parser("verify", help="re-verify a Document JSON against its PDF "
                                      "(exit 2 on error diagnostics)")
    v.add_argument("document", help="Document JSON")
    v.add_argument("pdf", help="the PDF the document was parsed from")
    v.add_argument("-o", "--output",
                   help="write the document with fresh verify diagnostics to this path")
    v.add_argument("--quiet", action="store_true", help="print only the summary line")
    return ap


def _config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config.load(args.config)
    data = cfg.model_dump()
    if args.no_llm:
        data["use_llm"] = False
    if args.cache_mode:
        data["llm"]["cache_mode"] = args.cache_mode
    if args.llm_concurrency is not None:
        data["llm"]["max_concurrency"] = args.llm_concurrency
    if args.llm_cache_prompt:
        data["llm"]["cache_prompt"] = args.llm_cache_prompt == "on"
    extra = [s.strip() for s in args.skip.split(",") if s.strip()]
    data["stages"]["skip"] = list(data["stages"]["skip"]) + [
        s for s in extra if s not in data["stages"]["skip"]]
    if args.strict:
        data["strict"] = True
    return Config.model_validate(data)


def _print_progress(name: str, secs: float, method: str) -> None:
    print(f"{name:<12} {secs:7.2f}s  {method}", file=sys.stderr, flush=True)


def _verify_main(args: argparse.Namespace) -> int:
    from paperparse.model import Diagnostic, Document
    from paperparse.pdf.extract import extract
    from paperparse.verify import quality_summary, verify

    doc = Document.from_json(args.document)
    atoms = extract(args.pdf)
    diags = verify(doc, atoms)
    n_err = sum(1 for d in diags if d.severity == "error")
    n_warn = sum(1 for d in diags if d.severity == "warn")
    if not args.quiet:
        for d in diags:
            print(f"{d.severity:<5} {d.code:<26} {d.message}", file=sys.stderr)
    if args.output:
        doc.diagnostics = [d for d in doc.diagnostics if d.stage != "verify"] + diags
        doc.diagnostics.append(Diagnostic(
            severity="info", code="quality_summary", stage="verify",
            message=json.dumps(quality_summary(doc), sort_keys=True), page=None,
            block_id=None))
        doc.to_json(args.output)
    print(f"verify: {n_err} errors, {n_warn} warnings, {len(doc.blocks)} blocks, "
          f"{sum(1 for b in doc.blocks if b.provenance.verified)} verified")
    return 2 if n_err else 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "verify":
        return _verify_main(args)
    cfg = _config_from_args(args)
    from paperparse.llm.client import LLMRunAborted

    try:
        doc = parse(args.pdf, cfg, progress=None if args.quiet else _print_progress)
    except LLMRunAborted as exc:
        print(f"error: run stopped: {exc}", file=sys.stderr)
        return 3
    doc.to_json(args.output)
    if cfg.strict and any(d.severity == "error" for d in doc.diagnostics):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
