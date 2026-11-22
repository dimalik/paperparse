"""Benchmark runner: run one system over the benchmark papers and score it (DESIGN §17.1–17.2).

``run(system, ...)`` produces a Document per (paper, pdf_id) pair, scores the pair's
tests, computes document metrics and finally writes ``results.json`` + ``summary.md`` via
``report.write_report``. A run covers exactly one split; papers and their (effective)
splits come from the active set (``bench/active.yaml``, falling back to the manifest's
core entries).

Blind reporting is enforced by split (addendum §27.1):

* ``dev`` and ``dev2`` (open folds): ``<run_dir>/<paper_id>/<pdf_id>/{document.json, document.md, failures.md}``
  and per-test results; a Markdown rendering exception is recorded as the pair's
  ``render_error`` (the pair keeps its status).
* ``test`` / ``gen`` / ``shadow``: aggregates only. Documents are produced in a temporary directory
  that is deleted at the end of the run; no ``document.json``, ``failures.md``, per-test
  or per-paper results are written; crashes are reported as (stage, exception class)
  counts without paper ids; ``papers`` (``--paper``) is rejected.
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import shutil
import tempfile
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from rapidfuzz import fuzz

from paperparse.bench import baselines
from paperparse.bench.manifest import BLIND_SPLITS, SPLITS, active_entries, load_manifest
from paperparse.bench.metrics import document_metrics
from paperparse.bench.predview import PredView
from paperparse.bench.report import write_report
from paperparse.bench.schema import BenchTest, GoldDoc, load_tests
from paperparse.bench.score import TestResult, score_document
from paperparse.config import Config
from paperparse.model import Document
from paperparse.render_md import render_markdown
from paperparse.textnorm import squash

__all__ = ["run", "select_pairs", "failures_markdown", "nearest_context", "build_llm_for",
           "SPLITS", "default_gold_root"]

PDF_IDS = ("arxiv", "venue")
CONTEXT_CHARS = 200
_FUZZY_NEEDLE = 64  # squash chars of the needle used for the nearest-match search
_FUZZY_CUTOFF = 60.0


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def default_gold_root(split: str) -> Path:
    """`bench/gold_gen` for the generalization split, `bench/gold_shadow` for the shadow
    fold, else `bench/gold` (relative)."""
    return {"gen": Path("bench/gold_gen"), "shadow": Path("bench/gold_shadow")}.get(
        split, Path("bench/gold"))


def select_pairs(*, split: str, papers: list[str] | None, pdf_ids: tuple[str, ...],
                 gold_root: Path, papers_root: Path,
                 manifest_path: Path, active_path: Path | None = None) -> list[tuple[str, str]]:
    """(paper_id, pdf_id) pairs of `split` that have both the PDF and the tests file.

    Papers and splits come from the active set. `papers` restricts the selection to
    those papers, which must all be active papers of `split` (and `split` must not be
    blind)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, not {split!r}")
    manifest = load_manifest(manifest_path)
    active = active_entries(manifest_path, active_path)
    ids_in_split = [e.paper_id for e in active if e.split == split]
    if papers:
        if split in BLIND_SPLITS:
            raise ValueError(f"--paper is not allowed for the blind split {split!r}")
        known = {p.paper_id for p in manifest.papers}
        unknown = [p for p in papers if p not in known]
        if unknown:
            raise KeyError(f"papers not in the manifest: {', '.join(unknown)}")
        other = [p for p in papers if p not in ids_in_split]
        if other:
            raise ValueError(f"papers not in the active {split} split: {', '.join(other)}")
        ids = list(dict.fromkeys(papers))
    else:
        ids = ids_in_split
    out = []
    for pid in ids:
        for pdf_id in pdf_ids:
            if ((papers_root / pid / f"{pdf_id}.pdf").is_file()
                    and (gold_root / pid / f"tests.{pdf_id}.jsonl").is_file()):
                out.append((pid, pdf_id))
    return out


def build_llm_for(config: Config) -> Any:
    """An LLMClient from `config.llm` (no ping; failures surface per call)."""
    from paperparse.llm import LLMCache, LLMClient

    c = config.llm
    return LLMClient.from_config(c, LLMCache(c.cache_dir, c.cache_mode))


# ---------------------------------------------------------------- failures.md

def _first_str_param(t: BenchTest) -> str | None:
    for v in t.params.values():
        if isinstance(v, str) and v.strip():
            return v
    return None


def nearest_context(view: PredView, needle: str, width: int = CONTEXT_CHARS) -> str | None:
    """Up to `width` chars of predicted flow text around the nearest match of `needle`."""
    q = squash(needle)
    if not q or not view.flow_squash:
        return None
    hits = view.find(needle)
    if hits:
        off = hits[0].flow_offset
    else:
        part = q[:_FUZZY_NEEDLE]
        al = fuzz.partial_ratio_alignment(part, view.flow_squash, score_cutoff=_FUZZY_CUTOFF)
        if al is None:
            return None
        off = al.dest_start
    off = min(off, len(view.flow_squash) - 1)
    hit = view.hit_at(off, 1)
    block, boff = view.blocks[hit.block_id], hit.block_offset
    text = block.text
    start = max(0, boff - width // 4)
    end = min(len(text), start + width)
    start = max(0, end - width)
    snippet = text[start:end]
    if len(snippet) < width:  # extend into the next flow blocks
        i = view.flow_index[block.id] + 1
        while len(snippet) < width and i < len(view.flow):
            snippet += " ¶ " + view.flow[i].text
            i += 1
        snippet = snippet[:width]
    return " ".join(snippet.split())


def failures_markdown(paper_id: str, pdf_id: str, system: str, tests: list[BenchTest],
                      results: list[TestResult], doc: Document | None,
                      crash: str | None = None) -> str:
    by_id = {t.id: t for t in tests}
    failed = [r for r in results if r.passed is False]
    L = [f"# Failures: {paper_id}/{pdf_id} ({system})", ""]
    if crash is not None:
        L += ["**System crashed; every test of this pair counts as failed.**", "",
              "```", crash.rstrip(), "```", ""]
    L += [f"{len(failed)} of {len(results)} tests failed.", ""]
    view = PredView(doc) if doc is not None else None
    for r in failed:
        t = by_id.get(r.id)
        L.append(f"## {r.id} · {r.type}")
        L.append("")
        if t is not None:
            L.append(f"- params: `{json.dumps(t.params, ensure_ascii=False)}`")
            if t.tags:
                L.append(f"- tags: {', '.join(t.tags)}")
        if r.detail:
            L.append(f"- detail: {r.detail}")
        needle = _first_str_param(t) if t is not None else None
        ctx = nearest_context(view, needle) if (view is not None and needle) else None
        L.append(f"- predicted: «{ctx}»" if ctx else "- predicted: no match")
        L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------- run

def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _sum_stats(acc: dict[str, Any], stats: Any) -> None:
    """Add the numeric leaves of `stats` into `acc` (per-stage LLM stats, summed)."""
    if not isinstance(stats, dict):
        return
    for k, v in stats.items():
        if isinstance(v, dict):
            _sum_stats(acc.setdefault(k, {}), v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            acc[k] = acc.get(k, 0) + v


def run(system: str, *, split: Literal["dev", "dev2", "test", "gen", "shadow"] = "dev",
        papers: list[str] | None = None, pdf_ids: tuple[str, ...] = PDF_IDS,
        run_id: str | None = None, config: Config | None = None,
        max_pages: int | None = None, gold_root: Path | None = None,
        papers_root: Path = Path("papers"), reports_root: Path = Path("bench/reports"),
        manifest_path: Path = Path("bench/papers.yaml"), llm: Any = None,
        overwrite: bool = False, active_path: Path | None = None,
        paper_concurrency: int = 1) -> Path:
    """Run `system` over one split of the benchmark and write the report; return the run
    directory.

    `gold_root` defaults to ``bench/gold_gen`` for ``gen``, ``bench/gold_shadow`` for
    ``shadow`` and ``bench/gold`` otherwise.
    An existing run directory raises ``FileExistsError`` unless `overwrite` is True (it
    is then deleted first). Each pair's whole lifecycle is guarded; its status is one of

    * ``ok``;
    * ``input_error`` — PDF preparation, test, gold or alignment loading failed; the
      system is not run and the pair contributes no results;
    * ``crash`` — the system raised; every test of the pair fails;
    * ``scoring_error`` — serialization, scoring, metrics or the failure report raised;
      results already computed are kept, otherwise the pair's tests are recorded as n/a
      (``passed=None``), which keeps a benchmark bug out of the system's pass rate.

    For the open splits (``dev``, ``dev2``) the statuses are stored per pair in ``run_meta["pairs"]``; for the blind
    splits only their counts and the (stage, exception class) crash counts are stored.
    The run always writes its report.

    `paper_concurrency` > 1 runs that many pairs at once (threads); outcomes are merged
    in pair order, so reports do not depend on completion order. LLM requests of all
    pairs share one limit, `llm.max_concurrency` (per server)."""
    if system not in baselines.SYSTEMS:
        raise KeyError(f"unknown system {system!r}; choose from {sorted(baselines.SYSTEMS)}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}, not {split!r}")
    blind = split in BLIND_SPLITS
    if blind and papers:
        raise ValueError(f"--paper is not allowed for the blind split {split!r}")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be >= 1")
    if paper_concurrency < 1:
        raise ValueError("paper_concurrency must be >= 1")
    config = config or Config()
    gold_root = Path(gold_root) if gold_root is not None else default_gold_root(split)
    papers_root = Path(papers_root)
    started = _now()
    run_id = run_id or f"{system}-{_dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(reports_root) / run_id
    pairs = select_pairs(split=split, papers=papers, pdf_ids=pdf_ids, gold_root=gold_root,
                         papers_root=papers_root, manifest_path=Path(manifest_path),
                         active_path=active_path)
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory {run_dir} already exists "
                                  f"(use --overwrite to replace it)")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    # blind splits: every per-pair file goes to a temporary directory deleted at the end
    work = Path(tempfile.mkdtemp(prefix="paperparse-blind-")) if blind else run_dir
    try:
        return _run_pairs(system, split, blind, pairs, run_dir, work, run_id, started,
                          config=config, max_pages=max_pages, gold_root=gold_root,
                          papers_root=papers_root, papers=papers, pdf_ids=pdf_ids, llm=llm,
                          paper_concurrency=paper_concurrency)
    finally:
        if blind:
            shutil.rmtree(work, ignore_errors=True)


@dataclass
class _PairOutcome:
    """Everything one pair contributes to the run; merged in `pairs` order."""

    key: str
    tests: list[BenchTest] = field(default_factory=list)
    results: list[TestResult] = field(default_factory=list)
    metrics: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    crash: dict[str, str] | None = None
    pair_error: dict[str, str] | None = None
    blind_errors: Counter[tuple[str, str]] = field(default_factory=Counter)
    prompt_versions: dict[str, str] = field(default_factory=dict)
    model_tag: str | None = None
    clients: list[Any] = field(default_factory=list)  # for unconsumed prefetch stats


def _run_pair(system: str, blind: bool, paper_id: str, pdf_id: str, work: Path, *,
              client: Any, config: Config, max_pages: int | None, gold_root: Path,
              papers_root: Path) -> _PairOutcome:
    """One pair's whole lifecycle (inputs, system, scoring, failure report)."""
    fn = baselines.SYSTEMS[system]
    key = f"{paper_id}/{pdf_id}"
    out = _PairOutcome(key=key)
    out_dir = work / paper_id / pdf_id
    status, error = "ok", None
    tests: list[BenchTest] = []
    results: list[TestResult] = []
    doc: Document | None = None
    crash: str | None = None
    wall: float | None = None
    llm_stats: dict[str, Any] = {}
    render_error: str | None = None

    # 1. inputs
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        tests = load_tests(gold_root / paper_id / f"tests.{pdf_id}.jsonl",
                           expect=(paper_id, pdf_id))
        gold_path = gold_root / paper_id / "gold.json"
        gold = (GoldDoc.model_validate_json(gold_path.read_text(encoding="utf-8"))
                if gold_path.is_file() else None)
        alignment = _load_json(gold_root / paper_id / f"alignment.{pdf_id}.json")
        pdf = papers_root / paper_id / f"{pdf_id}.pdf"
        if max_pages is not None:
            pdf = baselines.first_pages_copy(pdf, out_dir / f"input.first{max_pages}.pdf",
                                             max_pages)
    except Exception as exc:  # recorded per pair; the run continues
        status, error = "input_error", _err(exc)
        out.blind_errors[("input", type(exc).__name__)] += 1
        out.pair_error = {"pair": key, "status": status, "error": error}
        out.meta = {"status": status, "error": error, "wall_secs": None,
                    "llm_stats": {}, "n_tests": 0, "n_passed": 0, "n_pages": None}
        return out

    # 2. system (a shared client is used through a per-pair session when it has one)
    session = client.session() if client is not None and hasattr(client, "session") \
        else None
    pair_client = session if session is not None else client
    if pair_client is not None:
        out.clients.append(pair_client)
    before = (baselines.stats_snapshot(pair_client)
              if pair_client is not None and session is None else {})

    def pair_stats() -> dict[str, Any]:
        return baselines.stats_delta(before, baselines.stats_snapshot(pair_client))

    call = fn
    if fn is baselines._paperparse_full and pair_client is None:
        call = functools.partial(fn, on_client=out.clients.append)
    t0 = time.perf_counter()
    try:
        doc = call(pdf, config, pair_client)
    except Exception as exc:  # recorded per pair; the run continues
        crash = "".join(traceback.format_exception(exc))
        status, error = "crash", _err(exc)
        out.blind_errors[("system", type(exc).__name__)] += 1
        out.crash = {"pair": key, "error": error}
    wall = round(time.perf_counter() - t0, 3)

    # 3. serialization, scoring, metrics
    if doc is None:
        llm_stats = pair_stats() if pair_client is not None else {}
        results = [TestResult(id=t.id, type=t.type, passed=False,
                              detail=f"system crashed: {error}") for t in tests]
    else:
        try:
            if pair_client is not None:  # a shared client: keep only this pair's calls
                doc.pipeline.llm_stats = pair_stats()
            llm_stats = dict(doc.pipeline.llm_stats)
            out.prompt_versions.update(doc.pipeline.prompt_versions)
            out.model_tag = doc.pipeline.model_tag or None
            if not blind:
                doc.to_json(out_dir / "document.json", indent=1)
                try:  # dev only: a rendering bug is recorded, never a pair failure
                    (out_dir / "document.md").write_text(render_markdown(doc),
                                                         encoding="utf-8")
                except Exception as exc:
                    render_error = _err(exc)
            results = score_document(doc, tests)
        except Exception as exc:
            status, error = "scoring_error", _err(exc)
            out.blind_errors[("scoring", type(exc).__name__)] += 1
            results = [TestResult(id=t.id, type=t.type, passed=None,
                                  detail=f"n/a: scoring error: {error}") for t in tests]
        if status == "ok":
            try:
                m = document_metrics(doc, gold, alignment, tests=tests)
                m["wall_secs"] = wall
                out.metrics = m
            except Exception as exc:
                status, error = "scoring_error", f"metrics: {_err(exc)}"
                out.blind_errors[("metrics", type(exc).__name__)] += 1
    out.tests, out.results = tests, results

    # 4. failure report (dev only)
    if not blind:
        try:
            (out_dir / "failures.md").write_text(
                failures_markdown(paper_id, pdf_id, system, tests, results, doc, crash),
                encoding="utf-8")
        except Exception as exc:
            if status == "ok":
                status, error = "scoring_error", f"failures.md: {_err(exc)}"
    if status in ("input_error", "scoring_error"):
        out.pair_error = {"pair": key, "status": status, "error": error or ""}
    out.meta = {
        "status": status, "error": error,
        "wall_secs": wall, "llm_stats": llm_stats, "n_tests": len(tests),
        "n_passed": sum(1 for r in results if r.passed is True),
        "n_pages": len(doc.pages) if doc is not None else None,
        "render_error": render_error,
    }
    return out


def _server_info(system: str, config: Config, client: Any) -> dict[str, int | None]:
    """`server_info()` of the held client; for an LLM system without one, of the
    configured server (never for a read-only cache, which does not talk to it)."""
    from paperparse.llm.client import fetch_server_info

    if config.llm.cache_mode == "ro":  # replay: never the client, never the server
        return {"total_slots": None, "n_ctx_slot": config.llm.context_size}
    if client is not None:
        fn = getattr(client, "server_info", None)
        return fn() if fn is not None else {"total_slots": None, "n_ctx_slot": None}
    if config.llm.provider == "openrouter":  # hosted: no /props; never the local server
        return {"total_slots": None, "n_ctx_slot": config.llm.context_size}
    if (system in baselines.LLM_SYSTEMS and config.use_llm
            and config.llm.cache_mode != "ro"):
        return fetch_server_info(config.llm.base_url)
    return {"total_slots": None, "n_ctx_slot": None}


def _openrouter_preflight(system: str, config: Config) -> dict[str, Any] | None:
    """provider=openrouter (and the run may call the API): report the account credits
    (stderr) and stop before any request when none remain. Returns the start state."""
    c = config.llm
    if (system not in baselines.LLM_SYSTEMS or not config.use_llm
            or c.provider != "openrouter" or c.cache_mode == "ro"):
        return None
    import sys

    from paperparse.llm.client import LLMRunAborted, openrouter_credits, openrouter_meter

    credits = openrouter_credits(c.api_key_env)
    print(f"OpenRouter credits: total ${credits['total_credits']:.4f}, used "
          f"${credits['total_usage']:.4f}, remaining ${credits['remaining']:.4f}; "
          f"budget_usd {c.budget_usd}", file=sys.stderr, flush=True)
    if credits["remaining"] <= 0:
        raise LLMRunAborted("OpenRouter: no credits remaining; run not started")
    return {"credits_start": credits, "meter_start": openrouter_meter(c.budget_usd).snapshot()}


def _openrouter_postflight(start: dict[str, Any], config: Config) -> dict[str, Any]:
    """Run-level OpenRouter accounting: cost / requests / tokens / retries of this run
    (meter delta) and the credits after the run (best effort)."""
    from paperparse.llm.client import openrouter_credits, openrouter_meter

    s0, s1 = start["meter_start"], openrouter_meter().snapshot()
    out: dict[str, Any] = {"model": config.llm.model, "credits_start": start["credits_start"]}
    for k in ("cost_usd", "requests", "prompt_tokens", "completion_tokens",
              "reasoning_tokens", "retries_exhausted"):
        out[k] = round(s1[k] - s0[k], 6) if k == "cost_usd" else s1[k] - s0[k]
    out["retries"] = {k: v - s0["retries"].get(k, 0) for k, v in s1["retries"].items()
                      if v - s0["retries"].get(k, 0)}
    out["budget_usd"], out["aborted"] = s1["budget_usd"], s1["aborted"]
    try:
        out["credits_end"] = openrouter_credits(config.llm.api_key_env)
    except Exception as exc:  # best effort
        out["credits_end"] = {"error": type(exc).__name__}
    return out


def _overflows(stats: Any) -> int:
    if not isinstance(stats, dict):
        return 0
    return sum(int(v.get("context_overflows", 0) or 0) for v in stats.values()
               if isinstance(v, dict))


def _run_pairs(system: str, split: str, blind: bool, pairs: list[tuple[str, str]],
               run_dir: Path, work: Path, run_id: str, started: str, *, config: Config,
               max_pages: int | None, gold_root: Path, papers_root: Path,
               papers: list[str] | None, pdf_ids: tuple[str, ...], llm: Any,
               paper_concurrency: int = 1) -> Path:
    t_run = time.monotonic()
    openrouter = _openrouter_preflight(system, config) if llm is None else None
    client = llm
    if client is None and system == "vlm_markdown":
        client = build_llm_for(config)

    def one(pair: tuple[str, str]) -> _PairOutcome:
        return _run_pair(system, blind, pair[0], pair[1], work, client=client,
                         config=config, max_pages=max_pages, gold_root=gold_root,
                         papers_root=papers_root)

    if paper_concurrency <= 1:
        outcomes = [one(p) for p in pairs]
    else:
        with ThreadPoolExecutor(max_workers=paper_concurrency,
                                thread_name_prefix="paperparse-pair") as ex:
            outcomes = list(ex.map(one, pairs))  # results in `pairs` order

    all_results: list[TestResult] = []
    all_tests: list[BenchTest] = []
    metrics: dict[str, dict[str, Any]] = {}
    pair_meta: dict[str, dict[str, Any]] = {}
    crashes: list[dict[str, str]] = []
    pair_errors: list[dict[str, str]] = []
    # blind: (stage, exception class) -> count; never a paper id or a message
    blind_errors: Counter[tuple[str, str]] = Counter()
    prompt_versions: dict[str, str] = {}
    model_tags: list[str] = []
    unconsumed: dict[str, Any] = {}
    overflows = 0
    for o in outcomes:  # merged in `pairs` order, never in completion order
        all_tests.extend(o.tests)
        all_results.extend(o.results)
        if o.metrics is not None:
            metrics[o.key] = o.metrics
        if o.crash is not None:
            crashes.append(o.crash)
        if o.pair_error is not None:
            pair_errors.append(o.pair_error)
        blind_errors.update(o.blind_errors)
        prompt_versions.update(o.prompt_versions)
        if o.model_tag:
            model_tags.append(o.model_tag)
        pair_meta[o.key] = o.meta
        overflows += _overflows(o.meta.get("llm_stats"))
        for c in o.clients:
            settle = getattr(c, "settle", None)
            if settle is not None:
                settle(60)
            u = getattr(c, "unconsumed", None)
            if isinstance(u, dict):
                _sum_stats(unconsumed, u)
                overflows += _overflows(u)

    llm_max = int(getattr(client, "max_concurrency", 0) or config.llm.max_concurrency)
    run_meta: dict[str, Any] = {
        "run_id": run_id,
        "system": system,
        "split": split,
        "blind": blind,
        "papers": papers,
        "pdf_ids": list(pdf_ids),
        "config": config.model_dump(mode="json"),
        "config_hash": config.config_hash(),
        "prompt_versions": prompt_versions,
        "model_tag": (model_tags[0] if model_tags
                      else getattr(client, "model_tag", None) if client is not None
                      else None),
        "started": started,
        "ended": _now(),
        "partial": max_pages is not None,
        "max_pages": max_pages,
        "llm_max_concurrency": llm_max,
        "llm_cache_prompt": bool(getattr(client, "cache_prompt", config.llm.cache_prompt)),
        "paper_concurrency": max(1, int(paper_concurrency)),
        "wall_secs_elapsed": round(time.monotonic() - t_run, 3),
        "server": _server_info(system, config, client),
        "llm_stats_unconsumed": unconsumed,
        "context_overflows": overflows,
    }
    if openrouter is not None:
        run_meta["openrouter"] = _openrouter_postflight(openrouter, config)
    if blind:
        llm_total: dict[str, Any] = {}
        for pm in pair_meta.values():
            _sum_stats(llm_total, pm.get("llm_stats"))
        run_meta.update({
            "papers": None,
            "n_pairs": len(pair_meta),
            "n_pages": sum(pm["n_pages"] or 0 for pm in pair_meta.values()),
            "pair_status_counts": dict(sorted(Counter(pm["status"]
                                                      for pm in pair_meta.values()).items())),
            "error_counts": [{"stage": st, "exception": ex, "count": n}
                             for (st, ex), n in sorted(blind_errors.items())],
            "wall_secs_total": round(sum(pm["wall_secs"] or 0.0
                                         for pm in pair_meta.values()), 3),
            "llm_stats_total": llm_total,
        })
    else:
        run_meta.update({"pairs": pair_meta, "crashes": crashes, "pair_errors": pair_errors})
    write_report(run_dir, all_results, all_tests, metrics=metrics, run_meta=run_meta)
    return run_dir
