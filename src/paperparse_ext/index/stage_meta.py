"""S3 ``meta``: arXiv metadata for every kept inventory row → ``meta/arxiv-meta.jsonl``.

Three sources, one record shape (``index.arxivmeta``), one line per kept row sorted by ``paper_id``:

- default: the public arXiv API, through the id-indexed cache ``meta/cache`` (``arxivmeta.Cache``):
  1. every kept id (``arxiv_id`` + parsed version) that no cached response was asked for is asked in
     batches of ``batch_size`` (inventory order), spaced ≥ ``min_interval_s`` from the end of the
     previous response; one added paper costs one request;
  2. a batch the API *rejects* (HTTP 400: one malformed id makes arXiv refuse the whole batch; or a
     feed answering none of its ids after all retries) sends its ids to the singles pass and does not
     count as a failure; a *failed* batch (429 / 5xx / other 4xx / network after ``retry_waits_s``)
     does, is never cached, and ``max_failed_in_a_row`` failures in a row stop the stage with exit 5;
  3. singles: every id asked but not answered is asked alone (a refused single is cached as a
     negative answer); a versioned id that is still unanswered (arXiv silently omits a version that
     does not exist) falls back to the unversioned id, which shows as a version mismatch.
     Negative single answers are final unless ``--refetch-missing``.
  The records are then resolved from the cache alone, so a rerun writes the same bytes.
- ``--snapshot FILE``: the arXiv metadata snapshot (JSON lines), streamed once; no request.
- ``--adopt``: an ``arxiv-meta.jsonl`` produced elsewhere is validated against the inventory; no request.

Tunables: ``index.json: arxiv_api`` (``arxivmeta.DEFAULTS``); none changes an output byte. Checks:
``found_share`` ≥ 0.995, ``coverage_missing`` = 0 (one record per kept row).
"""

from __future__ import annotations

import json
import os
import shlex
import time
from pathlib import Path

from . import arxivmeta as am
from .layout import dumps_line, write_text_atomic
from .stage_inventory import id_line, kept_rows
from .stages import (EXIT_NOT_FOUND, EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult,
                     file_sha256)

__all__ = ["STAGE", "META_FILE", "CACHE_DIR", "make_client", "UNREACHABLE", "fetch_api", "resolve", "adopt"]

NAME = "meta"
ORDER = 30
NEEDS = ["inventory"]

META_FILE = "meta/arxiv-meta.jsonl"
CACHE_DIR = "meta/cache"
FOUND_SHARE_MIN = 0.995
LIST_MAX = 50  # missing / mismatched ids listed in the report
TOP_CATEGORIES = 30
UNREACHABLE = ("arXiv API not reachable; rerun the same command later (answered requests are cached), "
               "or run this stage on a machine that reaches it and bring the file with --adopt (see runbook)")
_STR_OR_NONE = ("version_requested", "version_returned", "title", "abstract", "primary_category", "published",
                "updated", "doi", "journal_ref", "comment")


def make_client(params: dict, log) -> am.Client:
    """The API client (tests replace this to inject a transport and a clock)."""
    return am.Client(am.urllib_transport, clock=time.monotonic, sleep=time.sleep, wall=time.time,
                     api_url=params["api_url"], min_interval_s=params["min_interval_s"],
                     retry_waits_s=params["retry_waits_s"], timeout_s=params["timeout_s"], log=log)


def _wanted(rows: list[dict]) -> list[tuple[str, str, str | None]]:
    return [(r["paper_id"], r["arxiv_id"], r.get("version")) for r in rows]


class _Fails:
    def __init__(self, limit: int):
        self.limit, self.in_a_row, self.items = limit, 0, []

    def ok(self) -> None:
        self.in_a_row = 0

    def fail(self, ids: list[str], err: str | None) -> None:
        self.items.append({"n_ids": len(ids), "first_id": ids[0], "error": err})
        self.in_a_row += 1
        if self.in_a_row >= self.limit:
            raise StageError("service_unreachable", f"{self.in_a_row} arXiv API requests failed in a row "
                             f"(last: {err})", EXIT_SERVICE, next=UNREACHABLE, failed=self.items[-self.limit:])


def resolve(cache: am.Cache, r: dict) -> dict | None:
    """The fields for a kept row from the cache alone (what a fresh run and a rerun both write)."""
    ident = id_line(r)
    if ident in cache.answered:
        return cache.answered[ident]
    if r.get("version") and ident in cache.negative:  # the version does not exist: the unversioned answer
        return cache.answered.get(r["arxiv_id"])
    return None


def fetch_api(ctx: Context, rows: list[dict], params: dict, *, refetch_missing: bool = False) -> tuple[dict, dict]:
    """``({paper_id: fields}, numbers)`` from the cache and the API."""
    cache = am.Cache(ctx.root / CACHE_DIR)
    client = make_client(params, ctx.log)
    fails = _Fails(params["max_failed_in_a_row"])
    size = max(1, params["batch_size"])
    n = {"cache_files": cache.files, "answered_from_cache": sum(1 for r in rows if resolve(cache, r) is not None),
         "batches": 0, "batches_rejected": 0, "singles": 0, "fallbacks": 0}
    idents = [id_line(r) for r in rows]
    # parse_atom keys entries by id without version: one version per id per request
    assert len({r["arxiv_id"] for r in rows}) == len(rows), "kept rows must be unique per arXiv id"
    todo = [i for i in idents if i not in cache.answered and i not in cache.asked]
    rejected: set[str] = set()
    for k in range(0, len(todo), size):
        ids = todo[k:k + size]
        n["batches"] += 1
        res = client.fetch(ids, size)
        if res.kind == "ok":
            cache.add(ids, res.body)
            fails.ok()
        elif res.kind == "rejected":
            n["batches_rejected"] += 1
            rejected.update(ids)
            ctx.log(f"batch of {len(ids)} ids from {ids[0]} refused ({res.error}); asking them singly")
        else:
            fails.fail(ids, res.error)
            ctx.log(f"batch of {len(ids)} ids from {ids[0]} failed ({res.error})")
        if n["batches"] % 50 == 0:
            ctx.log(f"{k + len(ids)} / {len(todo)} ids asked; {client.requests} requests")
    if params["single_retry"]:
        done: set[str] = set()

        def single(ident: str) -> None:
            done.add(ident)
            n["singles"] += 1
            res = client.fetch([ident], 1)
            if res.kind == "failed":
                fails.fail([ident], res.error)
                return
            cache.add([ident], res.body if res.kind == "ok" else am.NEGATIVE_BODY)
            fails.ok()

        for r, ident in zip(rows, idents):
            if ident in cache.answered:
                continue
            asked = ident in cache.asked or ident in rejected
            if asked and (ident not in cache.negative or refetch_missing) and ident not in done:
                single(ident)
            base = r["arxiv_id"]
            if (r.get("version") and ident in cache.negative and base not in cache.answered
                    and (base not in cache.negative or refetch_missing) and base not in done):
                n["fallbacks"] += 1
                single(base)
    found = {r["paper_id"]: f for r in rows if (f := resolve(cache, r)) is not None}
    n["requests"] = client.requests
    n["failed_requests"] = len(fails.items)
    n["failed"] = fails.items[:LIST_MAX]
    return found, n


def _type_problem(rec: dict) -> str | None:
    for k in ("paper_id", "arxiv_id"):
        if not isinstance(rec[k], str):
            return f"{k} is not a string"
    for k in _STR_OR_NONE:
        if rec[k] is not None and not isinstance(rec[k], str):
            return f"{k} is not a string or null"
    for k in ("authors", "categories"):
        if not isinstance(rec[k], list) or not all(isinstance(x, str) for x in rec[k]):
            return f"{k} is not a list of strings"
    if rec["year"] is not None and (isinstance(rec["year"], bool) or not isinstance(rec["year"], int)):
        return "year is not an integer or null"
    if rec["source"] not in ("api", "snapshot"):
        return "source is not api / snapshot"
    if not isinstance(rec["found"], bool):
        return "found is not a boolean"
    return None


def adopt(ctx: Context, rows: list[dict]) -> dict:
    """Validate an existing ``arxiv-meta.jsonl`` against the kept rows; raise StageError (exit 2)."""
    path = ctx.root / META_FILE
    if not path.is_file():
        raise StageError("adopt_missing", f"--adopt: {path} does not exist; copy it there first", EXIT_USAGE)
    problems: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    want = _wanted(rows)
    if len(lines) != len(want):
        problems.append(f"{len(lines)} lines for {len(want)} kept inventory rows")
    for i, (line, (pid, aid, ver)) in enumerate(zip(lines, want), 1):
        try:
            rec = json.loads(line)
        except ValueError:
            problems.append(f"line {i}: not JSON")
            continue
        if not isinstance(rec, dict) or tuple(sorted(rec)) != tuple(sorted(am.RECORD_KEYS)):
            problems.append(f"line {i}: keys differ from the record shape")
            continue
        if dumps_line(rec) != line:
            problems.append(f"line {i}: not canonical JSON (written by another program?)")
        bad = _type_problem(rec)
        if bad:
            problems.append(f"line {i}: {bad}")
        elif (rec["paper_id"], rec["arxiv_id"], rec["version_requested"]) != (pid, aid, ver):
            problems.append(f"line {i}: {rec['paper_id']} {rec['arxiv_id']} {rec['version_requested']} "
                            f"≠ inventory {pid} {aid} {ver}")
        if len(problems) >= 20:
            break
    if problems:
        raise StageError("adopt_invalid", f"--adopt: {path} does not match this index's inventory "
                         f"({len(problems)} problems; first: {problems[0]})", EXIT_USAGE, problems=problems)
    return {}


def summarise(recs: list[dict], kept: int) -> dict:
    found = [r for r in recs if r["found"]]
    miss = [r["arxiv_id"] + (r["version_requested"] or "") for r in recs if not r["found"]]
    mism = [r for r in found if r["version_requested"] and r["version_requested"] != r["version_returned"]]
    cats: dict[str, int] = {}
    years: dict[str, int] = {}
    for r in found:
        c = r["primary_category"] or "(none)"
        cats[c] = cats.get(c, 0) + 1
        y = str(r["year"]) if r["year"] is not None else "(none)"
        years[y] = years.get(y, 0) + 1
    top = sorted(cats.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_CATEGORIES]
    return {"kept_rows": kept, "records": len(recs), "found": len(found), "missing": len(miss),
            "found_share": round(len(found) / len(recs), 6) if recs else 0.0,
            "missing_ids": miss[:LIST_MAX], "version_mismatches": len(mism),
            "version_mismatch_ids": [f"{r['arxiv_id']} {r['version_requested']}→{r['version_returned']}"
                                     for r in mism[:LIST_MAX]],
            "by_primary_category": dict(top), "by_year": dict(sorted(years.items()))}


class MetaStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    formats = ("SHARD_FORMAT", "INVENTORY_FORMAT", "IDS_FORMAT", "ARXIV_META_FORMAT")
    options = ("snapshot", "adopt", "refetch_missing")

    def validate_options(self, options: dict, cfg: dict) -> None:
        modes = [k for k in ("snapshot", "adopt") if options.get(k)]
        if len(modes) > 1:
            raise StageError("usage", "--snapshot and --adopt exclude each other", EXIT_USAGE)
        if modes and options.get("refetch_missing"):
            raise StageError("usage", f"--refetch-missing applies to the API only, not --{modes[0]}", EXIT_USAGE)
        snap = options.get("snapshot")
        if snap and not Path(snap).is_file():
            raise StageError("not_found", f"--snapshot: no file {os.path.abspath(snap)}", EXIT_NOT_FOUND)

    def outputs(self, ctx):
        return [ctx.root / META_FILE]  # meta/cache survives --redo: it is indexed by id

    def run(self, ctx: Context) -> StageResult:
        rows = kept_rows(ctx)
        params = am.api_params(ctx.cfg)
        snap, adopting = ctx.options.get("snapshot"), bool(ctx.options.get("adopt"))
        refetch = bool(ctx.options.get("refetch_missing"))
        ctx.set_shards_total(1)
        nums: dict = {}
        if adopting:
            mode = "adopt"
            adopt(ctx, rows)
        else:
            if snap:
                mode = "snapshot"
                snap = os.path.abspath(snap)
                ctx.log(f"reading the snapshot {snap}")
                by_id = am.read_snapshot(snap, {r["arxiv_id"] for r in rows})
                fields = {r["paper_id"]: by_id[r["arxiv_id"]] for r in rows if r["arxiv_id"] in by_id}
            else:
                mode = "api"
                fields, nums = fetch_api(ctx, rows, params, refetch_missing=refetch)
            source = "snapshot" if snap else "api"
            recs = [am.make_record(pid, aid, ver, fields.get(pid), source) for pid, aid, ver in _wanted(rows)]
            write_text_atomic(ctx.root / META_FILE, "".join(dumps_line(r) + "\n" for r in recs))
        path = ctx.root / META_FILE
        recs = am.read_records(path)
        ctx.record_shard(META_FILE, file_sha256(path), len(recs))
        # coverage: exactly one record per kept row
        got = [(r.get("paper_id"), r.get("arxiv_id")) for r in recs]
        want = [(pid, aid) for pid, aid, _ in _wanted(rows)]
        ws, gs = set(want), set(got)
        out = summarise(recs, len(rows))
        out["coverage_missing"] = len(ws - gs) + len(gs - ws) + (len(got) - len(gs))  # missing, extra, doubled
        out["source"] = mode
        out.update(nums)
        examples = [{"missing": x} for x in out["missing_ids"]]
        summary = (f"meta ({mode}): {out['found']} of {out['records']} found (share {out['found_share']}); "
                   f"missing {out['missing']}; version mismatches {out['version_mismatches']}"
                   + (f"; requests {nums['requests']}; failed {nums['failed_requests']}" if nums else ""))
        p = {"source": mode, **({"snapshot": snap} if snap else {}),
             **({"arxiv_api": params, "refetch_missing": refetch} if mode == "api" else {})}
        return StageResult(numbers=out, examples=examples, summary=summary, params=p)

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        return [Check("found_share", n["found_share"], ctx.gate("found_share", FOUND_SHARE_MIN), ">="),
                Check("coverage_missing", n["coverage_missing"], ctx.gate("coverage_missing", 0), "==")]

    def next_text(self, ctx: Context, gate: str) -> str:
        failed = (ctx.result.numbers if ctx.result else {}).get("failed_requests") or 0
        if gate != "pass" and failed:
            idx = shlex.quote(str(ctx.root))
            return (f"rerun: scripts/paperparse-index run meta --index {idx} ({failed} requests failed; "
                    f"answered requests are cached and not asked again)")
        return super().next_text(ctx, gate)


STAGE = MetaStage()
