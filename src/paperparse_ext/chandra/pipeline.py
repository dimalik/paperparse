"""PDF -> pages (concurrent, cached) -> checks -> optional Opus escalation -> assembly -> files."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf as fitz

from . import __version__
from .assemble import assemble, prepare
from .escalate import Escalator
from .ocr import DEFAULT_CACHE, ChandraClient, PageCache, PageResult, Settings, _RENDER_LOCK, pdf_sha256
from .output import save_figures, write
from .textcheck import TextLayer

__all__ = ["parse_pdf", "prefetch", "parse_pages", "text_layers", "parse_page_range"]


def parse_page_range(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(n))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a) - 1, min(n, int(b))))
        else:
            out.add(int(part) - 1)
    return sorted(p for p in out if 0 <= p < n)


def text_layers(pdf: Path, pages: list[int]) -> list[TextLayer]:
    with _RENDER_LOCK, fitz.open(pdf) as d:
        return [TextLayer.from_page(d[p]) for p in pages]


def parse_pages(pdf: Path, sha: str, pages: list[int], source, concurrency: int, log=print) -> list[PageResult]:
    t0 = time.time()
    done = [0]

    def one(p: int) -> PageResult:
        r = source.page(pdf, sha, p)
        done[0] += 1
        tag = "cached" if r.cached else f"{r.seconds:.1f}s {r.token_count} tok" + (f" retries={r.retries}" if r.retries else "")
        log(f"  page {p + 1:>3}/{len(pages)}: {len(r.chunks)} blocks, {tag}" + (f" ERROR {r.error}" if r.error else ""))
        return r

    with ThreadPoolExecutor(max(1, concurrency)) as ex:
        res = list(ex.map(one, pages))
    log(f"  recognition: {len(pages)} pages in {time.time() - t0:.1f}s")
    if any((r.error or "").startswith("server_down") for r in res):
        raise SystemExit("Chandra server went down during the run; see ~/dev/chandra-server-30114.log")
    return res


def prefetch(pdfs: list[Path], settings: Settings, cache: PageCache, concurrency: int,
             page_spec: str | None = None, log=print) -> dict:
    """Recognise the pages of several PDFs through one shared pool (fills the page cache), so the
    server stays busy across paper boundaries. Returns {"pages", "seconds", "pages_per_min"}."""
    client = ChandraClient(settings, cache)
    jobs = []
    for pdf in pdfs:
        sha = pdf_sha256(pdf)
        with _RENDER_LOCK, fitz.open(pdf) as d:
            n = d.page_count
        jobs += [(pdf, sha, p) for p in parse_page_range(page_spec, n) if cache.get(sha, p, settings) is None]
    if not jobs:
        return {"pages": 0, "seconds": 0.0, "pages_per_min": None}
    if not client.health():
        raise SystemExit(f"Chandra server not reachable at {settings.base_url}. Start it: scripts/chandra-up.sh")
    t0 = time.time()
    done = [0]

    def one(j):
        r = client.page(*j)
        done[0] += 1
        log(f"  [{done[0]}/{len(jobs)}] {Path(j[0]).name} p{j[2] + 1}: {r.seconds:.1f}s {r.token_count} tok"
            + (f" ERROR {r.error}" if r.error else ""))
        return r

    with ThreadPoolExecutor(max(1, concurrency)) as ex:
        res = list(ex.map(one, jobs))
    dt = time.time() - t0
    ok = sum(1 for r in res if not r.error)
    log(f"prefetch: {ok}/{len(jobs)} pages in {dt:.1f}s = {60 * ok / dt:.2f} pages/min"
        + (f"; {len(jobs) - ok} failed (not cached, re-run to retry)" if ok < len(jobs) else ""))
    if any((r.error or "").startswith("server_down") for r in res):
        raise SystemExit("Chandra server went down during the run; see ~/dev/chandra-server-30114.log")
    return {"pages": ok, "failed": len(jobs) - ok, "seconds": round(dt, 1), "pages_per_min": round(60 * ok / dt, 2)}


def parse_pdf(pdf: str | Path, outdir: str | Path, *, settings: Settings = Settings(),
              cache_dir: Path | None = None, no_cache: bool = False, source=None,
              concurrency: int = 32, page_spec: str | None = None, escalate: str | None = None,
              dry_run: bool = False, images: bool = True, escalator_kw: dict | None = None,
              floats: str = "inline", log=print) -> dict:
    pdf = Path(pdf)
    outdir = Path(outdir)
    t0 = time.time()
    sha = pdf_sha256(pdf)
    with _RENDER_LOCK, fitz.open(pdf) as d:
        n = d.page_count
    pages = parse_page_range(page_spec, n)
    cache = PageCache(None if no_cache else (cache_dir or PageCache().root))
    if source is None:
        source = ChandraClient(settings, cache)
        uncached = [p for p in pages if cache.get(sha, p, settings) is None]
        if uncached and not source.health():
            raise SystemExit(f"Chandra server not reachable at {settings.base_url} and {len(uncached)} "
                             f"page(s) are not cached. Start it: scripts/chandra-up.sh")
    log(f"{pdf.name}: {len(pages)} page(s), sha {sha[:12]}")
    results = parse_pages(pdf, sha, pages, source, concurrency, log)
    t_rec = time.time() - t0
    layers = text_layers(pdf, pages)
    blocks, repairs = prepare(results, layers)

    esc_info = None
    if escalate == "opus":
        # the Opus cache and spend ledger always live on disk, even with --no-cache
        esc = Escalator(pdf, sha, cache_root=cache_dir or DEFAULT_CACHE, **(escalator_kw or {}))
        if dry_run:
            esc_info = esc.dry_run(blocks)
            log(f"  escalation dry run: {esc_info['flagged_blocks']} flagged, {esc_info['to_call']} to call, "
                f"est ${esc_info['est_usd']:.4f} (worst ${esc_info['worst_usd']:.4f}); caps "
                f"${esc_info['request_cap']:.2f}/request, ${esc_info['paper_cap']:.2f}/paper; "
                f"already spent on this paper ${esc_info['already_spent_on_paper']:.4f}")
            for r in esc_info["rows"]:
                log(f"    p{r['page']:>3} {r['block_id']} {r['role']:<15} score={r['score']} {','.join(r['flags'])} "
                    f"${r['est_usd']:.4f}{' cached' if r['cached'] else ''}  {r['text'][:70]!r}")
        else:
            recs = esc.run(blocks)
            esc_info = {"model": esc.model, "records": recs,
                        "spent_usd": round(sum(r.get("cost", 0.0) for r in recs), 4)}
            log(f"  escalation: {sum(r['status'] in ('ok', 'cached') for r in recs)}/{len(recs)} applied, "
                f"${esc_info['spent_usd']:.4f}")
            for r in recs:
                if r["status"] not in ("ok", "cached"):
                    log(f"    {r['block_id']}: {r['status']}")

    asm = assemble(results, layers, prepared=(blocks, repairs), floats=floats)
    if images:
        save_figures(asm, pdf, outdir)
    uncached = [r for r in results if not r.cached]
    source_info = {"path": str(pdf.resolve()), "sha256": sha, "page_count": n, "pages_parsed": [p for p in pages]}
    pipe = {"name": "paperparse-chandra", "version": __version__, "recognition": settings.key_dict(),
            "base_url": settings.base_url, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "escalation": esc_info, "seconds_total": round(time.time() - t0, 2),
            "seconds_recognition": round(t_rec, 2), "pages_recognised_live": len(uncached)}
    md, js = write(asm, outdir, pdf.stem, source_info, pipe)
    errs = [r.page for r in results if r.error]
    summary = {"md": str(md), "json": str(js), "pages": len(pages), "live_pages": len(uncached),
               "seconds_recognition": round(t_rec, 2),
               "pages_per_min": round(60 * sum(1 for r in uncached if not r.error) / t_rec, 2)
               if uncached and t_rec > 0 else None,
               "flags": {k: v for k, v in sorted(_flag_counts(asm).items())},
               "repairs": len(asm.repairs), "joins": len(asm.joins), "demoted": len(asm.demoted),
               "page_errors": errs, "escalation": esc_info if esc_info and dry_run else
               (None if esc_info is None else {"spent_usd": esc_info["spent_usd"]})}
    log(f"  wrote {md} and {js} ({time.time() - t0:.1f}s)")
    return summary


def _flag_counts(asm) -> dict:
    from collections import Counter
    return dict(Counter(f for b in asm.all_blocks() for f in b.flags))
