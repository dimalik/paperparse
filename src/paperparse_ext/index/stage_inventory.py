"""S1 ``inventory``: find the ``<stem>.chandra`` directories, validate them, name each paper.

Walks every parsed root to depth 3 (``root/X.chandra``, ``root/a/X.chandra``, ``root/a/b/X.chandra``;
never inside a ``*.chandra`` directory). Per directory: the one schema-matching JSON
(``corpus.bundle.find_parse_json``), the Markdown beside it, ``figures/``, the arXiv id from the stem
(``lit.ids.norm_arxiv``; ``hep-th_9901001`` and ``hep-th9901001`` read as ``hep-th/9901001``) and the
first-page stamp (``lit.local.first_page_ids``).

Row statuses: ``ok``; ``bad_json``; ``bad_stem``; ``no_md``; ``stamp_mismatch`` (kept, flagged);
``dup_version`` (a lower version of a kept arXiv id; excluded); ``dup_sha`` (the same ``paper_id`` as
an earlier row, i.e. duplicate content; excluded). ``valid_share`` = (ok + stamp_mismatch + dup_version
+ dup_sha) / directories, counted before sampling; a second check fails when more than 5 % of the
directories are ``stamp_mismatch`` (directory naming broken). Rows are sorted by ``paper_id`` (then arXiv id, version, path), so the
output does not depend on the walk order or the worker count. ``keep`` marks the rows later stages
use: kept statuses, and with ``sample`` only the ``sample`` rows with the smallest
``sha256(seed|paper_id)``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from ..corpus.bundle import AddError, find_parse_json
from ..lit.ids import norm_arxiv
from ..lit.local import first_page_ids
from .layout import dumps_line, write_text_atomic
from .stages import Check, Context, Stage, StageResult, file_sha256, parallel

__all__ = ["STAGE", "find_chandra_dirs", "stem_arxiv", "scan_dir", "classify", "sample_key", "kept_rows",
           "read_inventory", "KEPT_STATUSES", "STATUSES", "MAX_DEPTH"]

MAX_DEPTH = 3
SUFFIX = ".chandra"
STATUSES = ("ok", "stamp_mismatch", "bad_json", "no_md", "bad_stem", "dup_version", "dup_sha")
KEPT_STATUSES = ("ok", "stamp_mismatch")
# A valid directory holds a usable parse: kept, or excluded only as a duplicate (before sampling).
VALID_STATUSES = ("ok", "stamp_mismatch", "dup_version", "dup_sha")
VALID_SHARE_MIN = 0.99
MAX_STAMP_MISMATCH_SHARE = 0.05  # more would mean the directory naming is broken
EXPECTED_TOLERANCE = 0.01
_OLD_GLUED = re.compile(r"([a-z][a-z\-]*(?:\.[a-z]{2})?)(\d{7}(?:v\d+)?)")


def find_chandra_dirs(root: Path, max_depth: int = MAX_DEPTH) -> list[Path]:
    """``*.chandra`` directories at depth 1..max_depth below ``root``, sorted."""
    out: list[Path] = []

    def walk(d: Path, depth: int):
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            return
        for e in entries:
            if e.name.startswith(".") or not e.is_dir():
                continue
            if e.name.endswith(SUFFIX):
                out.append(Path(e.path))
            elif depth < max_depth:
                walk(Path(e.path), depth + 1)

    walk(Path(root), 1)
    return out


def stem_arxiv(stem: str) -> tuple[str | None, str | None]:
    """``(arxiv_id, version)`` from a directory stem; ``(None, None)`` when it is not an arXiv id."""
    s = stem.strip().lower()
    aid, ver = norm_arxiv(s)
    if aid:
        return aid, ver
    if "_" in s:
        aid, ver = norm_arxiv(s.replace("_", "/", 1))
        if aid:
            return aid, ver
    m = _OLD_GLUED.fullmatch(s)
    if m:
        return norm_arxiv(f"{m.group(1)}/{m.group(2)}")
    return None, None


def _vnum(ver: str | None) -> int:
    return int(ver[1:]) if ver else 0


def scan_dir(path: str) -> dict:
    """One inventory row (before the duplicate pass). Runs in a worker process."""
    d = Path(path)
    stem = d.name[: -len(SUFFIX)] if d.name.endswith(SUFFIX) else d.name
    aid, ver = stem_arxiv(stem)
    row = {"arxiv_id": aid, "version": ver, "stem": stem, "dir": str(d), "paper_id": None,
           "source_sha256": None, "json": None, "md": None, "figures": (d / "figures").is_dir(), "n_pages": None,
           "bytes_json": None, "pipeline_version": None, "stamp_arxiv": None, "status": "ok"}
    try:
        jpath, doc = find_parse_json(d)
        src = doc.get("source") or {}
        sha = src.get("sha256") or ""
        if not isinstance(sha, str) or len(sha) < 16:
            raise AddError("source.sha256 missing")
        pages = doc.get("pages")
        row.update(paper_id=sha[:16], source_sha256=sha, json=str(jpath), bytes_json=jpath.stat().st_size,
                   n_pages=src.get("page_count") or (len(pages) if isinstance(pages, list) else None),
                   pipeline_version=(doc.get("pipeline") or {}).get("version"),
                   stamp_arxiv=first_page_ids(doc).get("arxiv"))
    except (AddError, AttributeError, TypeError, OSError):  # unreadable or malformed parser JSON
        row.update(status="bad_json", paper_id=None, source_sha256=None, json=None)
        return row
    md = jpath.with_suffix(".md")
    if md.is_file():
        row["md"] = str(md)
    if aid is None:
        row["status"] = "bad_stem"
    elif row["md"] is None:
        row["status"] = "no_md"
    elif row["stamp_arxiv"] and row["stamp_arxiv"] != aid:
        row["status"] = "stamp_mismatch"
    return row


def _sort_key(r: dict):
    return (r["paper_id"] or "", r["arxiv_id"] or "", _vnum(r["version"]), r["dir"])


def classify(rows: list[dict]) -> list[dict]:
    """Duplicate pass (deterministic): highest version of an arXiv id wins (ties: the first row in
    sort order), then the first row of each ``paper_id`` wins. Returns the rows sorted."""
    rows = sorted(rows, key=_sort_key)
    cand = [r for r in rows if r["status"] in KEPT_STATUSES]
    best: dict[str, dict] = {}
    for r in cand:
        b = best.get(r["arxiv_id"])
        if b is None or _vnum(r["version"]) > _vnum(b["version"]):
            best[r["arxiv_id"]] = r
    for r in cand:
        if best[r["arxiv_id"]] is not r:
            r["status"] = "dup_version"
    seen: set[str] = set()
    for r in rows:
        if r["status"] in KEPT_STATUSES:
            if r["paper_id"] in seen:
                r["status"] = "dup_sha"
            else:
                seen.add(r["paper_id"])
    return rows


def sample_key(seed: int, paper_id: str) -> str:
    return hashlib.sha256(f"{seed}|{paper_id}".encode()).hexdigest()


def mark_keep(rows: list[dict], sample: int | None, seed: int) -> None:
    kept = [r for r in rows if r["status"] in KEPT_STATUSES]
    if sample:
        chosen = {r["paper_id"] for r in sorted(kept, key=lambda r: sample_key(seed, r["paper_id"]))[:sample]}
    else:
        chosen = {r["paper_id"] for r in kept}
    for r in rows:
        r["keep"] = r["status"] in KEPT_STATUSES and r["paper_id"] in chosen


def read_inventory(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def kept_rows(ctx_or_root) -> list[dict]:
    """The rows later stages use, in inventory order (sorted by ``paper_id``)."""
    root = ctx_or_root.root if hasattr(ctx_or_root, "root") else Path(ctx_or_root)
    return [r for r in read_inventory(root / "inventory.jsonl") if r.get("keep")]


def id_line(r: dict) -> str:
    return f"{r['arxiv_id']}{r['version'] or ''}"


class InventoryStage(Stage):
    name = "inventory"
    order = 10
    needs: list[str] = []
    config_keys = ("parsed_roots", "sample", "seed")

    def outputs(self, ctx):
        return [ctx.layout.inventory, ctx.layout.ids]

    def run(self, ctx: Context) -> StageResult:
        L = ctx.layout
        names = ("inventory.jsonl", "ids.txt")
        if not all(ctx.shard(n) and (ctx.root / n).is_file() for n in names):
            dirs: list[str] = []
            for root in ctx.cfg["parsed_roots"]:
                if not Path(root).is_dir():
                    raise FileNotFoundError(f"parsed root does not exist: {root}")
                found = find_chandra_dirs(Path(root))
                ctx.log(f"{root}: {len(found)} directories")
                dirs += [str(p) for p in found]
            ctx.set_shards_total(len(names))
            rows = []
            for i, (_, row) in enumerate(parallel(scan_dir, dirs, ctx.workers), 1):
                rows.append(row)
                if i % 5000 == 0:
                    ctx.log(f"scanned {i} / {len(dirs)}")
            rows = classify(rows)
            mark_keep(rows, ctx.cfg.get("sample"), ctx.cfg.get("seed"))
            write_text_atomic(L.inventory, "".join(dumps_line(r) + "\n" for r in rows))
            ids = [id_line(r) for r in rows if r["keep"]]
            write_text_atomic(L.ids, "".join(x + "\n" for x in ids))
            ctx.record_shard("inventory.jsonl", file_sha256(L.inventory), len(rows))
            ctx.record_shard("ids.txt", file_sha256(L.ids), len(ids))
        rows = read_inventory(L.inventory)
        by_status = {s: 0 for s in STATUSES}
        pv: dict[str, int] = {}
        pages = 0
        for r in rows:
            by_status[r["status"]] = by_status.get(r["status"], 0) + 1
            if r["status"] in KEPT_STATUSES:
                pv[str(r.get("pipeline_version"))] = pv.get(str(r.get("pipeline_version")), 0) + 1
                pages += r.get("n_pages") or 0
        kept = [r for r in rows if r.get("keep")]
        nums = {"directories": len(rows), "by_status": by_status, "kept": len(kept),
                "kept_pages": sum(r.get("n_pages") or 0 for r in kept), "pages_total": pages,
                "pipeline_version": dict(sorted(pv.items())), "expected_papers": ctx.cfg.get("expected_papers"),
                "valid": sum(by_status[x] for x in VALID_STATUSES),
                "valid_share": round(sum(by_status[x] for x in VALID_STATUSES) / len(rows), 6) if rows else 0.0,
                "shares": {x: round(by_status[x] / len(rows), 6) if rows else 0.0
                           for x in ("dup_version", "dup_sha", "stamp_mismatch")}}
        exp = ctx.cfg.get("expected_papers")
        summary = (f"count: directories {len(rows)}; ok {by_status['ok']}; valid {nums['valid']}; "
                   f"dup_version {by_status['dup_version']}; dup_sha (same content) {by_status['dup_sha']}; "
                   f"stamp_mismatch {by_status['stamp_mismatch']}; kept {len(kept)}"
                   + (f"; expected {exp}" if exp else "") + (f"; sample {ctx.cfg['sample']}" if ctx.cfg.get("sample")
                                                             else ""))
        examples = [{"stem": r["stem"], "status": r["status"], "arxiv_id": r["arxiv_id"], "version": r["version"],
                     "stamp_arxiv": r["stamp_arxiv"], "paper_id": r["paper_id"], "dir": r["dir"]}
                    for r in rows if r["status"] != "ok"]
        return StageResult(numbers=nums, examples=examples, summary=summary,
                           params={k: ctx.cfg.get(k) for k in ("parsed_roots", "sample", "seed", "workers")})

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        out = [Check("valid_share", n["valid_share"], VALID_SHARE_MIN, ">="),
               Check("stamp_mismatch_share", n["shares"]["stamp_mismatch"], MAX_STAMP_MISMATCH_SHARE, "<=")]
        exp = ctx.cfg.get("expected_papers")
        if exp:
            dev = abs(n["by_status"]["ok"] - exp) / exp
            out.append(Check("count_vs_expected", round(dev, 6), EXPECTED_TOLERANCE, "<="))
        return out


STAGE = InventoryStage()
