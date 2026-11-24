"""``python -m paperparse_ext.chandra`` / ``scripts/paperparse-chandra``.

  parse PDF [PDF ...] -o OUTDIR   parse with Chandra 2 (server: scripts/chandra-up.sh)
  status                          is the Chandra server up?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ocr import DEFAULT_CACHE, ChandraClient, PageCache, RawDirSource, Settings
from .pipeline import parse_pdf, prefetch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="paperparse-chandra", description="Chandra-first academic PDF parser")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse", help="parse PDF(s) to <stem>.md + <stem>.json")
    p.add_argument("pdfs", nargs="+", type=Path)
    p.add_argument("-o", "--outdir", type=Path, default=None,
                   help="output directory (default: ./<stem>.chandra/ per PDF)")
    p.add_argument("--pages", default=None, help="1-based page list, e.g. 1-3,7")
    p.add_argument("-j", "--concurrency", type=int, default=32, help="pages in flight (default 32)")
    p.add_argument("--base-url", default=Settings.base_url)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--from-raw", type=Path, default=None,
                   help="offline: read pkg114 transcripts <dir>/p0000.json instead of the server")
    p.add_argument("--escalate", choices=["opus"], default=None,
                   help="re-read flagged prose blocks with Opus (OpenRouter; $0.50/request, $2/paper caps)")
    p.add_argument("--dry-run", action="store_true", help="with --escalate: list flagged blocks + cost, no call")
    p.add_argument("--floats", choices=["inline", "after"], default="inline",
                   help="inline: figures/tables stay where printed (default); after: re-join a "
                        "paragraph split by a float and move the float after it")
    p.add_argument("--no-images", action="store_true", help="do not crop figure images")
    p.add_argument("--quiet", action="store_true")
    s = sub.add_parser("status", help="check the Chandra server")
    s.add_argument("--base-url", default=Settings.base_url)
    a = ap.parse_args(argv)

    if a.cmd == "status":
        ok = ChandraClient(Settings(base_url=a.base_url)).health()
        print(f"chandra server {a.base_url}: {'up' if ok else 'DOWN (scripts/chandra-up.sh)'}")
        return 0 if ok else 1

    if a.dry_run and not a.escalate:
        ap.error("--dry-run needs --escalate opus")
    st = Settings(base_url=a.base_url)
    log = (lambda *x, **k: None) if a.quiet else (lambda *x, **k: print(*x, **k, flush=True))
    rc = 0
    if len(a.pdfs) > 1 and not a.from_raw and not a.no_cache:
        # one shared page pool across papers, then assemble each from the cache
        prefetch([p for p in a.pdfs if p.exists()], st, PageCache(a.cache_dir), a.concurrency, a.pages, log)
    for pdf in a.pdfs:
        if not pdf.exists():
            print(f"no such file: {pdf}", file=sys.stderr)
            rc = 2
            continue
        out = a.outdir if a.outdir else Path.cwd() / f"{pdf.stem}.chandra"
        if a.outdir and len(a.pdfs) > 1:
            dup = sum(1 for q in a.pdfs if q.stem == pdf.stem) > 1
            out = a.outdir / (f"{pdf.parent.name}-{pdf.stem}" if dup else pdf.stem)
        src = RawDirSource(a.from_raw) if a.from_raw else None
        summ = parse_pdf(pdf, out, floats=a.floats, settings=st, cache_dir=a.cache_dir, no_cache=a.no_cache, source=src,
                         concurrency=a.concurrency, page_spec=a.pages, escalate=a.escalate,
                         dry_run=a.dry_run, images=not a.no_images, log=log)
        if not a.quiet:
            print(json.dumps({k: v for k, v in summ.items() if k != "escalation" or not a.dry_run}, indent=1))
        if summ["page_errors"]:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
