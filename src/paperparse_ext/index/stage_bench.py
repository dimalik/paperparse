"""S14 ``bench``: the ladder, judging, gates, latency and the regression pack (design §9.4, §9.5; PKG-20261127-181).

``run bench --index DIR [--steps S] [--rerank-profile P] [--model ID] [--endpoint URL]…``. ``--steps`` is a
comma list of ``qvecs``, ladder steps ``1``–``11`` (ranges like ``1-9``; 11 = results layer, PKG-182), ``judge`` and ``report``
(default ``1-9,report``). Every step resumes per (variant, query).

- ``qvecs`` (``--model``, a local arm): embeds the queries of every set through that arm's local endpoint
  (``--endpoint`` or the serve profile's running servers) into ``bench/sets/qvecs/``; a hosted fallback is
  refused (no substituted model). Afterwards no embed server is needed.
- ``1``–``10``: ``findbench.ladder.run_ladder`` → ``bench/runs/<variant>.jsonl`` (+ ``run-meta.json``) and
  ``bench/ladder.json`` (planned variants, notes, gates, the mechanical choices). Step 10 needs
  ``--rerank-profile`` and that profile's local server (exit 5 when it is down).
- ``judge``: pools the top 5 of every variant (top 20 for G150) and grades them with the local LLM
  (``--endpoint`` chat URLs, one worker each; default the laptop's Qwen) → ``bench/judgments.jsonl``;
  exit 5 when no endpoint answers.
- ``report``: every gate re-decided on the judged numbers (a changed choice is named), the audit sheets
  (``bench/gold/audit-pools.tsv``, ``agreement.tsv``), the regression pack (``bench/regress/``: ``bm25``,
  ``hybrid`` and the adopted configuration as ``adopted``; frozen only while it has no baseline; the
  baseline by ``paperparse-findbench regress --update``), and this stage's report: ``reports/bench.md`` opens with the
  gate table (summary), ``reports/bench-ladder.json`` holds the full report.

``benchsets`` is checked in ``preflight`` like ``cards`` checks ``enrich``: it must have run to the end and be
current (its gate may have failed: G150 incomplete on a small corpus warns), else exit 2.

Order (runbook): ``qvecs`` per arm; ``1-9``; ``judge,report`` — the step-10 base (``R-0``) is built from the
choices re-decided on the judged numbers; then ``10 --rerank-profile P`` per profile; then ``judge,report``
again. A step planned after a stale step is refused (rerun the stale step first); ``bench/ladder.json:
chosen`` is always the choices after the last step that is not stale.

Sets absent from ``bench/sets/`` (QS-U before the user wrote it, published sets below their minimum) are
skipped with a note and never fail a gate or the stage. Gates choose defaults; they never block: the
stage's blocking check is ``run_lines_unaccounted`` = 0 (every planned (variant, query) has a run line or
its variant is marked failed / partial / skipped); ``variants_failed`` = 0 is advisory (a failed variant is
named in the report, the others continue).

Code hash: this module and the ladder's private modules (``findbench/ladder.py``, ``gates.py``, ``regress.py``, ``results_bench.py``,
``bakeoff.py``) whole; the shared findbench modules (``run``, ``metrics``, ``report``, ``judge``) through
``findbench.run.FINDBENCH_FORMAT`` (bumped by hand when they change run lines or scores).
"""

from __future__ import annotations

import json
from pathlib import Path

from .stages import EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult, load_manifest

__all__ = ["STAGE", "DEFAULT_STEPS", "output_shards", "refresh_manifest"]

NAME = "bench"
ORDER = 95
NEEDS = ["lex"]

DEFAULT_STEPS = "1-9,report"
_FB = ("ladder.py", "gates.py", "regress.py", "bakeoff.py", "results_bench.py")  # the ladder's private modules, hashed whole
OUTPUT_FILES = ("bench/runs/run-meta.json", "bench/ladder.json", "bench/judgments.jsonl", "bench/judgments.human.jsonl",
                "bench/added-sets.json", "bench/audit.json", "reports/bench-ladder.json")
_OPTIONAL_UPSTREAM = ("benchsets", "embed", "ann", "cards", "enrich", "results")  # what the ladder reads


class BenchStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    options = ("steps", "rerank_profile", "model", "endpoint")

    def gate_role(self, cfg: dict) -> str:
        return "ran"

    def validate_options(self, options: dict, cfg: dict) -> None:
        from ..findbench.ladder import parse_steps
        try:
            steps = parse_steps(options.get("steps") or DEFAULT_STEPS)
        except ValueError as e:
            raise StageError("usage", str(e), EXIT_USAGE)
        kinds = [k for k, on in (("embed (qvecs)", "qvecs" in steps), ("rerank (step 10)", 10 in steps),
                                 ("chat (judge)", "judge" in steps)) if on]
        if options.get("endpoint") and len(kinds) > 1:
            raise StageError("usage", f"--endpoint is ambiguous: these steps need different servers ({', '.join(kinds)}); "
                                      f"run them separately", EXIT_USAGE)
        if "qvecs" in steps and not options.get("model"):
            raise StageError("usage", "--steps qvecs needs --model ID (a local arm)", EXIT_USAGE)
        if options.get("model"):
            from ..corpus import models
            if not models.spec(options["model"]).local:
                raise StageError("usage", f"{options['model']} is a hosted arm: its query vectors come from "
                                          f"`paperparse-findbench bakeoff --max-usd`", EXIT_USAGE)

    def preflight(self, layout, cfg: dict, options: dict) -> None:
        from .stages import stage_hashes
        man = load_manifest(layout, "benchsets")
        if not man or man.get("status") != "done":
            raise StageError("needs", "stage bench needs a finished benchsets run first (run benchsets)", EXIT_USAGE,
                             missing=["benchsets"])
        from .stages import load_stage
        st = load_stage(layout, cfg, "benchsets")
        ins, code = stage_hashes(layout, cfg, st)
        if man.get("inputs_sha256") != ins or man.get("code_sha256") != code:
            raise StageError("stale", "benchsets is out of date; run benchsets first", EXIT_USAGE, stale="benchsets")

    def code_files(self):
        import paperparse_ext.findbench as fb
        d = Path(fb.__file__).parent
        return super().code_files() + [d / n for n in _FB]

    def format_versions(self) -> dict:
        from ..findbench.run import FINDBENCH_FORMAT  # shared findbench modules (run, metrics, report, judge)
        return {**super().format_versions(), "FINDBENCH_FORMAT": FINDBENCH_FORMAT}

    def inputs(self, ctx: Context) -> dict:
        ins = super().inputs(ctx)
        opt = {}
        state = ctx.root / "state"
        for p in sorted(state.glob("*.json")) if state.is_dir() else []:
            name = p.stem
            if name.split(".")[0] in _OPTIONAL_UPSTREAM:
                man = load_manifest(ctx.layout, name) or {}
                if man.get("status") == "done":  # the split is read at report time, never a reason to rerun
                    opt[name] = {k: v.get("sha256") for k, v in sorted((man.get("shards") or {}).items())
                                 if not k.startswith("bench/sets/split")}
        ins["optional"] = opt
        return ins

    def outputs(self, ctx: Context) -> list[Path]:
        r = ctx.root
        # run lines survive a redo: each carries the fingerprint of what produced it and is reused only on a match
        return [r / "bench" / "ladder.json", r / "reports" / "bench-ladder.json"]

    def run(self, ctx: Context) -> StageResult:
        from ..findbench import ladder
        from ..findbench.ladder import load_bench, parse_steps
        root = ctx.root
        steps = parse_steps(ctx.options.get("steps") or DEFAULT_STEPS)
        queries, info = load_bench(root)
        for k, why in sorted(info["skipped"].items()):
            ctx.log(f"set {k} skipped: {why}")
        from ..corpus.db import open_db
        store = open_db(root / "corpus.sqlite")
        numbers: dict = {"steps_run": [str(s) for s in steps], "queries": len(queries),
                         "sets": {k: {"n": v["n"], "counts": v["counts"]} for k, v in info["sets"].items()},
                         "skipped_sets": info["skipped"]}
        summary = ""
        try:
            links = _links(root, ctx)
            if "qvecs" in steps:
                try:
                    numbers["qvecs"] = ladder.embed_qvecs(root, ctx.options["model"], queries,
                                                          endpoints=ctx.options.get("endpoint"), index=str(root),
                                                          log=ctx.log)
                except LookupError as e:
                    raise StageError("service", f"{e}; start it (scripts/serve-model.sh <profile> start) and rerun",
                                     EXIT_SERVICE)
            nums = [s for s in steps if isinstance(s, int)]
            if nums:
                if 10 in nums and ctx.options.get("rerank_profile"):
                    _check_rerank(ctx.options["rerank_profile"], ctx.options.get("endpoint"), root)
                res = ladder.run_ladder(root, store, nums, queries=queries,
                                        rerank_profile=ctx.options.get("rerank_profile"),
                                        rerank_endpoints=ctx.options.get("endpoint") if 10 in nums else None,
                                        links=links, log=ctx.log)
                numbers["ladder"] = {str(k): {"status": st["status"], "notes": st["notes"],
                                              "gates": {g["gate"]: g["verdict"] for g in st["gates"]}}
                                     for k, st in res.items()}
            if "judge" in steps:
                numbers["judge"] = _judge(root, store, queries, ctx)
            if "report" in steps:
                numbers["report"], summary = _report(root, store, queries, info, links, ctx)
        finally:
            store.close()
        state = ladder.load_state(root)
        numbers["chosen"] = state.get("chosen") or {}
        numbers["stale_steps"] = state.get("stale_steps") or []
        numbers["warnings"] = list(getattr(ctx, "result_warnings", []) or [])
        _set_outputs(ctx.manifest, root)
        ctx.save()
        return StageResult(numbers=numbers, summary=summary or _short(numbers),
                           params={"steps": [str(s) for s in steps], "rerank_profile": ctx.options.get("rerank_profile"),
                                   "model": ctx.options.get("model")})

    def checks(self, ctx: Context) -> list[Check]:
        meta_p = ctx.root / "bench" / "runs" / "run-meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        unacc, failed = 0, []
        runs = ctx.root / "bench" / "runs"
        for v, m in sorted((meta.get("variants") or {}).items()):
            st = m.get("status")
            if st in ("failed", "partial", "skipped"):
                failed.append(v)
                continue
            p = runs / f"{v}.jsonl"
            n = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()) if p.is_file() else 0
            if n < int(m.get("n_planned") or 0):
                unacc += int(m.get("n_planned") or 0) - n
        ctx.log(f"failed variants: {failed}" if failed else "no failed variant")
        links_warn = len((ctx.result.numbers or {}).get("warnings") or [])
        return [Check("run_lines_unaccounted", unacc, 0, "=="),
                Check("variants_failed", len(failed), 0, "==", advisory=True),
                Check("split_links_unavailable", links_warn, 0, "==", advisory=True),
                Check("stale_steps", len((ctx.result.numbers or {}).get("stale_steps") or []), 0, "==",
                      advisory=True)]


def _owned_files(root: Path) -> list[str]:
    """Every file the ladder and its tools write (relative paths)."""
    root = Path(root)
    rels: list[str] = []

    def add_dir(rel: str, pattern: str = "*", recursive: bool = False):
        d = root / rel
        if d.is_dir():
            it = d.rglob(pattern) if recursive else d.glob(pattern)
            rels.extend(sorted(p.relative_to(root).as_posix() for p in it if p.is_file() and not p.name.startswith(".")))

    add_dir("bench/runs", "*.jsonl")
    add_dir("bench/runs/results")  # step 11 (PKG-182)
    rels += [r for r in OUTPUT_FILES if (root / r).is_file()]
    add_dir("bench/sets/qvecs")
    add_dir("bench/sets/added")
    for n in ("queries.jsonl", "variants.json", "judgments.jsonl", "baseline.json"):
        if (root / "bench" / "regress" / n).is_file():
            rels.append(f"bench/regress/{n}")
    add_dir("bench/regress/qvecs")
    for n in ("audit-pools.tsv", "agreement.tsv", "audit-pools.new.tsv", "agreement.new.tsv",
              "results-tuples.tsv", "results-tuples.new.tsv"):  # PKG-182: the tuple audit (step 11)
        if (root / "bench" / "gold" / n).is_file():
            rels.append(f"bench/gold/{n}")
    for n in ("bakeoff.json", "bakeoff.md"):
        if (root / "reports" / n).is_file():
            rels.append(f"reports/{n}")
    vdir = root / "vectors"
    for d in sorted(vdir.iterdir()) if vdir.is_dir() else []:  # derived sets (@dims / .i8) are the ladder's
        try:
            derived = "derived_from" in json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            derived = False
        if derived:
            add_dir(f"vectors/{d.name}")
    return list(dict.fromkeys(rels))


def output_shards(root: Path) -> dict:
    """``{relative path: {status, sha256, n}}`` of every file the ladder and its tools write (run files,
    books, query vectors, the regression pack, added sets, audit sheets, the bake-off, derived vector sets),
    so ``verify`` covers them."""
    from .stages import file_sha256
    out = {}
    for rel in _owned_files(root):
        p = Path(root) / rel
        n = sum(1 for _ in p.open("rb")) if rel.endswith(".jsonl") else 0
        out[rel] = {"status": "done", "sha256": file_sha256(p), "n": n}
    return out


def _set_outputs(man: dict, root: Path) -> None:
    man["shards"] = output_shards(root)  # the bench manifest holds only the ladder's own files


def refresh_manifest(root: Path) -> None:
    """After ``add-set`` / ``audit-apply`` changed ladder files outside a stage run: the bench manifest
    records their new hashes (the caller holds the index lock)."""
    from .layout import Layout, write_json_atomic
    L = Layout(root)
    man = load_manifest(L, NAME)
    if man is not None:
        _set_outputs(man, Path(root))
        write_json_atomic(L.manifest(NAME), man)


def _links(root: Path, ctx: Context) -> list:
    from ..findbench.gates import _links as load_links
    links, warn = load_links(root)
    if warn:
        ctx.log(f"warning: {warn}")
        ctx.result_warnings = [warn]
    return links


def _check_rerank(profile: str, endpoints, root: Path) -> None:
    from ..corpus.rerank import RERANK_MODELS, query_reranker
    model = next((m for m, s in RERANK_MODELS.items() if s.serve_profile == profile), None)
    if model is None:
        raise StageError("usage", f"unknown rerank profile {profile!r}; known: "
                                  f"{sorted(s.serve_profile for s in RERANK_MODELS.values())}", EXIT_USAGE)
    rr, src, why = query_reranker(model, allow_fallback=False, endpoints=endpoints, index=str(root))
    if rr is None or src != "local":
        raise StageError("service", f"rerank server {profile} is down ({why}): scripts/serve-model.sh {profile} start, "
                                    f"then rerun", EXIT_SERVICE)


def _judge(root: Path, store, queries, ctx: Context) -> dict:
    from ..findbench.judge import QWEN_URL, JudgeDown, JudgeSystematic, build_pool, http_transport, judge_pool
    from ..findbench.ladder import RUNS_DIR
    depths = {q["qid"]: 20 for q in queries if "core" in (q.get("_sets") or [])}
    out = root / "bench" / "judgments.jsonl"
    pool = build_pool(root / RUNS_DIR, queries, depth=5, depths=depths)  # judge_pool reuses same-prompt pairs
    eps = [e.rstrip("/") + ("/chat/completions" if not e.rstrip("/").endswith("/chat/completions") else "")
           for e in (ctx.options.get("endpoint") or [])] or [QWEN_URL]
    if pool:
        down = []
        for e in eps:  # every endpoint answers before any pair is sent
            try:
                http_transport({"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}, e, timeout=30)
            except OSError as x:
                down.append(f"{e} ({x})")
        if down:
            raise StageError("service", f"judge server(s) not answering: {'; '.join(down)}: start them and rerun "
                                        f"`run bench --steps judge`", EXIT_SERVICE)
    from ..findbench.run import open_space_stores
    # a chunk / db variant's records from its own file (findbench.run.space_db: corpus.<name>.sqlite,
    # corpus.chunks.<name>.sqlite)
    stores = open_space_stores(root, {r["space"] for r in pool if r.get("space")})
    try:
        res = judge_pool(pool, store, out, max_pairs=10 ** 9, endpoints=eps, log=ctx.log, stores=stores)
    except JudgeDown as e:
        raise StageError("service", f"{e}; the judgments so far are kept: restart the servers and rerun", EXIT_SERVICE)
    except JudgeSystematic as e:
        raise StageError("config", f"{e}: check the judge server's model and settings", EXIT_USAGE)
    finally:
        for st in stores.values():
            st.close()
    return {"pool": len(pool), **res}


def pack_variants(state: dict, inv: dict) -> list[dict]:
    """The regression pack's variants: ``bm25``, ``hybrid`` (as planned) and the final chosen configuration
    (``adopted``), never a rerank arm."""
    from ..findbench import ladder
    out = []
    for st in (state.get("steps") or {}).values():
        out += [dict(v) for v in st.get("variants") or [] if v["name"] in ("bm25", "hybrid")]
    if state.get("chosen"):
        b = ladder._base({"chosen": state["chosen"]}, inv)
        out.append(ladder._from_base(b, "adopted", None))
    return [v for v in out if not v.get("rerank")]


def _report(root: Path, store, queries, info, links, ctx: Context) -> tuple[dict, str]:
    from ..findbench import ladder, regress
    from ..findbench.gates import Evidence, all_gates
    from ..findbench.judge import load_runs
    from ..findbench.report import build_bench_report, render_bench_md, write_audit_sheets
    from ..findbench.sets_common import read_jsonl
    from .layout import write_json_atomic
    state = ladder.load_state(root)
    inv = ladder.inventory(root, store)
    runs = load_runs(root / ladder.RUNS_DIR)
    ev = Evidence.load(root, queries, runs=runs, info=info, links=links, store=store)
    ev.census = {"table_row": _count_kind(store, "table_row")}
    for w in ev.warnings:
        ctx.log(f"warning: {w}")
    changes, stale = ladder.replay(ev, state, inv)  # every choice re-decided on the judged numbers, persisted
    ladder.save_state(root, state)
    flips = changes + ([f"stale steps (planned on other choices; rerun them): {stale}"] if stale else [])
    gates = all_gates(ev, state)
    jl = root / "bench" / "judgments.jsonl"
    sheets = write_audit_sheets(root, queries, read_jsonl(jl) if jl.is_file() else [], store,
                                seed=int(ctx.cfg.get("seed") or 0))
    pv = pack_variants(state, inv)
    pack = regress.freeze_pack(root, queries, pv, seed=int(ctx.cfg.get("seed") or 0), judgments=jl) if pv \
        else {"note": "no variant to freeze"}
    added_p = root / ladder.ADDED_REPORT
    added = json.loads(added_p.read_text()) if added_p.is_file() else None
    notes = [f"{k}: {v}" for k, v in sorted(info["skipped"].items())]
    rep = build_bench_report(root, ev, runs, state, info, gates, notes=notes, added=added, flipped=flips)
    rep["audit_sheets"] = sheets
    rep["regress_pack"] = pack
    write_json_atomic(root / "reports" / "bench-ladder.json", rep)
    md = render_bench_md(rep)
    compact = {"gates": {g["gate"]: g["verdict"] for g in gates}, "flipped": flips, "stale_steps": stale,
               "label": rep["label"], "audit_sheets": sheets,
               "regress_pack": {k: v for k, v in pack.items() if k != "qvecs"}}
    return compact, md


def _count_kind(store, kind: str) -> int | None:
    try:
        return int(store.conn.execute("SELECT count(*) FROM chunk WHERE kind = ?", (kind,)).fetchone()[0])
    except Exception:  # noqa: BLE001 - a store without the table: unknown
        return None


def _short(numbers: dict) -> str:
    lines = ["## bench", "", f"steps run: {', '.join(numbers.get('steps_run') or [])}", ""]
    for k, st in sorted((numbers.get("ladder") or {}).items(), key=lambda x: int(x[0])):
        lines.append(f"- step {k}: " + ", ".join(f"{v} {s}" for v, s in st["status"].items())
                     + ("; " + "; ".join(st["notes"]) if st["notes"] else ""))
    lines.append("")
    lines.append("Run `--steps judge,report` for the gate table.")
    return "\n".join(lines)


STAGE = BenchStage()
