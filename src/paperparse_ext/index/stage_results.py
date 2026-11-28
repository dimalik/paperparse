"""S12 ``results``: grounded result tuples per results table through a local chat model (design §6c, gate
G-RES1; PKG-20261127-182).

``run results [--endpoint URL]…`` — every kept paper's selected tables (``enrich.prompt_facts``: ≥ 4 numeric
cells and a caption, ≤ 12 per paper, largest first) go through ``enrich.run.run_facts``: one request per
table, resumable per (paper, table, profile, bundle sha), one record per paper in
``enrich/<paper_id>/<facts profile>.json`` (prompt ``facts/v1``; a separate profile: the meta profile's
records are never touched), grounded by ``ground`` plus the strict tuple rule (the value verbatim in its
cell, headers exact, names supported by the shown input; ``prompt_facts.strict_ground``). Nothing is written
under ``papers/``. At the end of every run the tuples of exactly the current records of the kept papers are
indexed in ``enrich.sqlite`` (``fact`` with ``source = 'facts'``, ``fact_source``; ``enrich/profile.json:
current_facts``), next to the meta profile's facets. Outputs: ``enrich/failed-<profile>.jsonl``,
``reports/results.{json,md}`` (the framework's), ``reports/results-sample.tsv`` (60 seeded grounded tuples
with query-ready fields, page and quote, for the user's eye). ``run results --smoke``: the first kept papers
up to 10 tables, no manifest; prints the grounded share; exit 0 when every asked table gave a valid answer.

Settings: ``index.json: results`` (every key optional): ``mode`` [``rows``] — ``tuples`` is the committed
decision that the full run's tuple pass happens: on an index without ``sample`` (the full run) the stage
refuses (exit 2, ``preflight``) unless ``mode`` is ``tuples``; a pilot (``sample`` set) and ``--smoke`` always may run; ``threads`` per
endpoint [24], ``max_chars`` per table input [6 000], ``max_tokens`` [12 288], ``tables_per_paper`` [12]
(a profile parameter: part of the record's identity). Model, serve profile and sampling come from ``index.json: enrich`` (``stage_enrich.llm_settings``);
endpoints and preflight as the enrich stage (``--endpoint``, ``$PAPERPARSE_LLM_ENDPOINT``, the serve
profile's running servers; served model and vLLM version checked before the first request, else exit 5).
``gate_role``: ``ran`` when ``mode`` is ``tuples``, else ``optional`` (not run: nothing; failed: a warning).

Input hash: the bundle shards, the profile (prompt + ``PROMPT_SHA256``, model, sampling, seed, max_chars,
max_tokens, tables_per_paper; ``PROMPT_SHA256`` covers ``prompt_facts.CONTEXT_FORMAT`` and ``TABLE_GRID_FORMAT``)
and ``enrich.run.FACTS_GROUND_FORMAT`` (a change grounds stored records again
without a model call). Manifest shards: ``results-NNNN`` (digest of each kept paper's current record file)
, ``results-sqlite`` (content digest of the tuple rows), ``reports/results-sample.tsv`` and the failed list
(file digests), so ``verify`` covers every written file.

Checks (blocking): ``coverage_id_mismatch`` = 0 (every kept paper has a current record or a failed entry,
never both), ``facts_table_mismatch`` = 0 (tuple rows == what the current records imply),
``schema_valid_share`` ≥ 0.99 (asked tables with a schema-valid answer), ``grounded_share`` ≥ 0.90 (grounded
tuples / emitted tuples). Advisory: ``tables_failed_share`` ≤ 0.01, ``negative_probe_grounded_share`` ≤ 0.02
(tuples grounded against another paper's bundle). Numbers: tables processed / selected, tuples per table
(mean, p90), share with task / dataset / metric filled, share ``inferred``, the 30 most frequent normalised
tasks, datasets and metrics (alias candidates), tokens, tables per minute. Exit 1 (a gate failed): the
release proceeds with ``results = rows``; send the report and the sample.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .layout import Layout, write_text_atomic
from .stages import EXIT_GATE, EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult

__all__ = ["STAGE", "results_params", "SAMPLE_ROWS", "SMOKE_TABLES", "TABLE_SHARD", "MODES"]

NAME = "results"
ORDER = 94
NEEDS = ["bundle"]

MODES = ("rows", "tuples")
DEFAULT_THREADS = 24
SAMPLE_ROWS = 60
SMOKE_TABLES = 10
MIN_VALID_SHARE = 0.99
MIN_GROUNDED_SHARE = 0.90
MAX_FAILED_SHARE = 0.01
MAX_PROBE_SHARE = 0.02
TABLE_SHARD = "results-sqlite"
_BOUNDS = {"threads": (1, 256), "max_chars": (1_000, 50_000), "max_tokens": (256, 32_768), "tables_per_paper": (1, 100)}


def results_params(cfg: dict) -> dict:
    """The effective ``index.json: results`` settings plus the LLM settings of ``enrich`` (StageError 2)."""
    from ..enrich import prompt_facts
    from .stage_enrich import llm_params
    raw = cfg.get("results")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise StageError("usage", "index.json results must be an object", EXIT_USAGE)
    bad = sorted(set(raw) - {"mode", *_BOUNDS})
    if bad:
        raise StageError("usage", f"index.json results has unknown keys {bad}; known: {sorted({'mode', *_BOUNDS})}",
                         EXIT_USAGE)
    out = {"mode": raw.get("mode", "rows"), "threads": DEFAULT_THREADS, "max_chars": prompt_facts.DEFAULT_MAX_CHARS,
           "max_tokens": prompt_facts.DEFAULT_MAX_TOKENS, "tables_per_paper": prompt_facts.MAX_TABLES}
    if out["mode"] not in MODES:
        raise StageError("usage", f"index.json results.mode must be one of {list(MODES)}", EXIT_USAGE)
    for k, (lo, hi) in _BOUNDS.items():
        if k in raw:
            v = raw[k]
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                raise StageError("usage", f"index.json results.{k} must be an integer in [{lo}, {hi}]", EXIT_USAGE)
            out[k] = v
    lp = llm_params(cfg)
    out.update(serve_profile=lp["serve_profile"], served_model=lp["served_model"], sampling=lp["sampling"])
    return out


def _tsv(v) -> str:
    return " ".join(str(v if v is not None else "").split())


class ResultsStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    options = ("endpoint",)
    formats = ("TABLE_GRID_FORMAT",)  # shared grid code (enrich.tables via chandra.htmlmd.table_grid)

    def gate_role(self, cfg: dict) -> str:
        try:
            return "ran" if results_params(cfg)["mode"] == "tuples" else "optional"
        except StageError:
            return "optional"

    def validate_options(self, options: dict, cfg: dict) -> None:
        from .stage_enrich import llm_settings
        llm_settings(cfg)
        results_params(cfg)

    def preflight(self, layout: Layout, cfg: dict, options: dict) -> None:
        """A run (not ``--smoke``) on a full index (no ``sample``) needs ``results.mode = "tuples"``."""
        p = results_params(cfg)
        if not cfg.get("sample") and p["mode"] != "tuples":
            raise StageError("usage", "the full run's tuple pass needs the committed decision index.json results.mode = "
                                      "\"tuples\" (this index has no sample); the release uses results = rows "
                                      "otherwise", EXIT_USAGE)

    def _profile(self, cfg: dict) -> dict:
        from ..enrich import prompt_facts
        p = results_params(cfg)
        return prompt_facts.profile(p["served_model"], max_chars=p["max_chars"], max_tokens=p["max_tokens"],
                                    sampling=p["sampling"], tables_per_paper=p["tables_per_paper"])

    def _profile_id(self, cfg) -> str:
        from ..enrich.schema import profile_id
        return profile_id(self._profile(cfg))

    def _require(self, cfg) -> dict:
        from .stage_enrich import llm_require, llm_settings
        return llm_require(llm_settings(cfg))

    def inputs(self, ctx: Context) -> dict:
        from ..enrich.run import FACTS_GROUND_FORMAT
        ins = super().inputs(ctx)
        try:
            ins["profile"] = self._profile(ctx.cfg)
        except StageError as e:
            ins["profile"] = {"invalid": str(e)}
        ins["ground_format"] = FACTS_GROUND_FORMAT
        from ..enrich.prompt_facts import CONTEXT_FORMAT
        ins["context_format"] = CONTEXT_FORMAT  # the chunker's table record (section path, mention context)
        return ins

    def outputs(self, ctx):
        from ..enrich.run import failed_path
        out = [ctx.layout.reports / "results-sample.tsv"]
        try:
            out.append(failed_path(ctx.layout.root, self._profile_id(ctx.cfg)))
        except StageError:
            pass
        return out

    def _groups(self, ctx) -> list[tuple[str, list[dict]]]:
        from .stage_inventory import kept_rows
        rows = kept_rows(ctx)
        size = int(ctx.cfg.get("shard_papers") or 1000)
        return [(f"results-{i // size:04d}", rows[i:i + size]) for i in range(0, len(rows), size)]

    @staticmethod
    def _group_digest(rows, recs: dict) -> tuple[str, int]:
        h = hashlib.sha256()
        n = 0
        for r in rows:
            got = recs.get(r["paper_id"])
            n += got is not None
            h.update(f"{r['paper_id']}\t{got[1] if got else '-'}\n".encode("utf-8"))
        return h.hexdigest(), n

    def shard_sha256(self, ctx, name):
        from ..enrich.run import current_records, facts_table_digest
        if name == TABLE_SHARD:
            return facts_table_digest(ctx.root)["sha256"]
        prof = self._profile(ctx.cfg)
        for n, rows in self._groups(ctx):
            if n == name:
                recs = current_records(ctx.root, prof, [r["paper_id"] for r in rows], self._require(ctx.cfg))
                return self._group_digest(rows, recs)[0]
        return super().shard_sha256(ctx, name)  # the sample and the failed list (files under the index)

    # --- the pass -----------------------------------------------------------------------------

    def _facts_pass(self, root: Path, options: dict, cfg: dict, pids: list[str], log, universe=None,
                    max_tables: int | None = None) -> dict | None:
        from ..corpus.bundle import file_sha256
        from ..enrich import llm
        from ..enrich.run import FACTS_GROUND_FORMAT, current_record, reground, run_facts
        from .stage_enrich import llm_endpoints, llm_preflight, llm_settings, run_facts as provenance_of
        s = llm_settings(cfg)
        p = results_params(cfg)
        prof = self._profile(cfg)
        req = self._require(cfg)
        L = Layout(root)
        pending = [x for x in pids if not (L.papers / x / "paper.json").is_file()
                   or current_record(root, x, prof, file_sha256(L.papers / x / "paper.json"), req) is None]
        stale: list = []
        n = 0
        if not pending:
            n = reground(root, prof, pids, req, invalid=stale, fmt=FACTS_GROUND_FORMAT)
        if not pending and not stale:
            log(f"all {len(pids)} papers have a current record for {self._profile_id(cfg)}; nothing to ask"
                + (f"; {n} grounded again (FACTS_GROUND_FORMAT changed)" if n else ""))
            return {"tables_requested": 0, "regrounded": n} if n else None
        urls = llm_endpoints(options, s, root)
        pre = llm_preflight(urls, s, log)
        try:
            out = run_facts(root, endpoints=urls, model_name=s["served_model"], workers=p["threads"], paper_ids=pids,
                            max_tables=max_tables, tables_per_paper=p["tables_per_paper"],
                            max_chars=p["max_chars"], max_tokens=p["max_tokens"],
                            sampling=p["sampling"], transport=llm.TRANSPORT, provenance=provenance_of(pre),
                            require=req, max_model_len=pre["max_model_len"],
                            universe=universe if universe is not None else pids, log=log)
            return out | {"provenance": pre, "regrounded": out.get("regrounded", 0) + n}
        except llm.ServiceDown as e:
            raise StageError("service", f"{e}. Check the servers (scripts/serve-model.sh {s['serve_profile']} status), "
                                        f"restart them and rerun the same command", EXIT_SERVICE)
        except llm.ConfigError as e:
            raise StageError("config_error", f"{e}; nothing more asked. Check index.json enrich / results and the "
                                             f"serve profile, then rerun", EXIT_USAGE)
        except llm.NotLocal as e:
            raise StageError("usage", str(e), EXIT_USAGE)

    def _write_sample(self, ctx, loaded: dict) -> int:
        """``SAMPLE_ROWS`` grounded tuples sampled by table: seeded table order, one tuple per table in turn
        (a seeded pick within it), so one large table never fills the sample."""
        from ..enrich import store
        from ..enrich.prompt_facts import title_of
        seed = int(ctx.cfg.get("seed") or 0)
        by_table: dict = {}
        for pid in sorted(loaded):
            for f in loaded[pid][0].get("facts") or []:
                if f.get("grounded"):
                    by_table.setdefault((pid, (f.get("locator") or {}).get("object_id")), []).append(f)
        rng = random.Random(seed)
        keys = sorted(by_table)
        rng.shuffle(keys)
        pools = {k: rng.sample(by_table[k], len(by_table[k])) for k in keys}
        picked: list = []
        while len(picked) < SAMPLE_ROWS and any(pools.values()):
            for k in keys:
                if pools[k] and len(picked) < SAMPLE_ROWS:
                    picked.append((k[0], pools[k].pop()))
        head = ["paper_id", "title", "page", "table_id", "row", "col", "value", "metric", "task", "dataset", "language",
                "split", "system", "is_own (unverified)", "label_source", "row_labels", "col_path", "quote"]
        lines = ["# result tuples (facts/v1, local LLM): value, quote, row labels and column path are verbatim from the "
                 "table; task, dataset, metric, system, language, split are model-written labels checked against the "
                 "cell's own labels and context; is_own is not verified; label_source inferred = task or language "
                 "not found in the paper's text; sampled by table", "\t".join(head)]
        titles: dict = {}
        for pid, f in picked:
            if pid not in titles:
                try:
                    titles[pid] = title_of(store.load_doc(ctx.root, pid)[0])
                except Exception:  # noqa: BLE001
                    titles[pid] = ""
            loc = f.get("locator") or {}
            t = (f.get("checks") or {}).get("tuple") or {}
            lines.append("\t".join(_tsv(x) for x in (
                pid, titles[pid], f.get("page"), loc.get("object_id"), loc.get("row"), loc.get("col"), f.get("value"),
                f.get("metric"), f.get("task"), f.get("dataset"), f.get("language"), f.get("split"), f.get("system"),
                f.get("is_own"), t.get("label_source"), " | ".join(t.get("row_labels") or []),
                " / ".join(t.get("col_path") or []), f.get("quote"))))
        write_text_atomic(ctx.layout.reports / "results-sample.tsv", "\n".join(lines) + "\n")
        return len(picked)

    def run(self, ctx: Context) -> StageResult:
        from ..enrich.run import (FACTS_GROUND_FORMAT, current_records, facts_negative_probe, facts_table_mismatch,
                                  failed_path, measure_facts, read_jsonl, rebuild_facts_exact)
        p = results_params(ctx.cfg)
        prof = self._profile(ctx.cfg)
        req = self._require(ctx.cfg)
        groups = self._groups(ctx)
        rows = [r for _, g in groups for r in g]
        pids = [r["paper_id"] for r in rows]
        ctx.set_shards_total(len(groups) + 1)
        run = self._facts_pass(ctx.root, ctx.options, ctx.cfg, pids, ctx.log)
        loaded = current_records(ctx.root, prof, pids, req)
        table = rebuild_facts_exact(ctx.root, prof, pids, req, loaded)
        for name, g in groups:
            digest, n = self._group_digest(g, loaded)
            ctx.record_shard(name, digest, n)
        ctx.record_shard(TABLE_SHARD, table["sha256"], table["rows"])
        ctx.manifest["ground_format"] = FACTS_GROUND_FORMAT
        ctx.save()
        n_sample = self._write_sample(ctx, loaded)
        from .stages import file_sha256
        fp0 = failed_path(ctx.root, self._profile_id(ctx.cfg))
        for f in (ctx.layout.reports / "results-sample.tsv", fp0):  # verify covers every file the stage writes
            if f.is_file():
                with open(f, "rb") as fh:
                    n_lines = sum(1 for _ in fh)
                ctx.record_shard(f.relative_to(ctx.root).as_posix(), file_sha256(f), n_lines)
        ctx.set_shards_total(len(ctx.manifest.get("shards") or {}))
        m = measure_facts(ctx.root, prof, pids, loaded)
        tpm = (run or {}).get("tables_per_minute")
        nums = {**m, "profile_id": self._profile_id(ctx.cfg), "served_model": p["served_model"], "mode": p["mode"],
                "require": req, "ground_format": FACTS_GROUND_FORMAT, "table": table,
                "facts_table_mismatch": facts_table_mismatch(ctx.root, loaded),
                "negative_probe": facts_negative_probe(ctx.root, loaded), "sample_rows": n_sample,
                "tables_per_minute": tpm,
                "run": {k: run.get(k) for k in ("tables_requested", "tables_ok", "tables_ok_after_retry",
                                                "tables_failed", "failed_by_code", "cut_at_max_tokens", "regrounded",
                                                "records_written", "tokens_in", "tokens_out", "seconds",
                                                "seconds_per_table", "tables_per_minute")} if run else None}
        fp = failed_path(ctx.root, nums["profile_id"])
        sel = set(pids)
        failed = [r for r in read_jsonl(fp) if r.get("paper_id") in sel and r["paper_id"] not in loaded]
        vs, gs = m["schema_valid_share"], m["grounded_share"]

        def ok(v, thr):
            return "ok" if v is not None and v >= thr else ("not measured" if v is None else "FAIL")

        summary = (f"facts pass {nums['profile_id']}: {m['records']} records / {m['papers']} papers, {m['failed']} "
                   f"failed; tables processed {m['tables_processed']} / selected {m['tables_selected']}\n"
                   f"schema-valid ≥ 99 %: {ok(vs if m['tables_selected'] else 1.0, MIN_VALID_SHARE)} ({vs})\n"
                   f"grounded share ≥ 90 %: {ok(gs, MIN_GROUNDED_SHARE)} ({m['tuples_grounded']} / "
                   f"{m['tuples_emitted']} tuples)\n"
                   f"tables per minute: {tpm if tpm is not None else 'no request in this run'}\n"
                   f"tuples per table: mean {m['tuples_per_table']['mean']}, p90 {m['tuples_per_table']['p90']}; "
                   f"filled {m['filled_share']}; inferred {m['inferred_share']}")
        rel = fp.relative_to(ctx.root).as_posix()
        return StageResult(numbers=nums, examples=failed[:50], summary=summary, errors_file=rel,
                           params={"mode": p["mode"], "serve_profile": p["serve_profile"],
                                   "served_model": p["served_model"], "threads_per_endpoint": p["threads"],
                                   "max_chars": p["max_chars"], "max_tokens": p["max_tokens"],
                                   "tables_per_paper": p["tables_per_paper"], "sampling": p["sampling"],
                                   "temperature": prof["params"]["temperature"], "seed": prof["params"]["seed"],
                                   "prompt": prof["prompt"], "prompt_sha256": prof["prompt_sha256"],
                                   "ground_format": FACTS_GROUND_FORMAT,
                                   "max_model_len": ((run or {}).get("provenance") or {}).get("max_model_len")})

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        mismatch = len(n["missing"]) + len(n["both"])
        sel = n["tables_selected"]
        probe = (n.get("negative_probe") or {}).get("other_bundle_grounded_share")
        return [Check("coverage_id_mismatch", mismatch, 0, "=="),
                Check("facts_table_mismatch", n["facts_table_mismatch"], 0, "=="),
                Check("schema_valid_share", n["schema_valid_share"] if sel else 1.0, MIN_VALID_SHARE, ">="),
                Check("grounded_share", n["grounded_share"] if n["tuples_emitted"] else "not measured (0 tuples)",
                      MIN_GROUNDED_SHARE, ">="),
                Check("tables_failed_share", round(n["tables_failed"] / sel, 6) if sel else 0.0, MAX_FAILED_SHARE,
                      "<=", advisory=True),
                Check("negative_probe_grounded_share", probe if probe is not None else "not measured", MAX_PROBE_SHARE,
                      "<=", advisory=True)]

    # --- smoke (no manifest) ------------------------------------------------------------------

    def smoke(self, layout: Layout, cfg: dict, options: dict, log) -> tuple[int, dict]:
        """The first kept papers up to ``SMOKE_TABLES`` tables through the facts pass; exit 0 when every asked
        table gave a valid answer. The tuple table is rebuilt over every kept paper (as a run would)."""
        from .stage_inventory import kept_rows
        kept = [r["paper_id"] for r in kept_rows(layout)]
        run = self._facts_pass(layout.root, options, cfg, kept, log, universe=kept, max_tables=SMOKE_TABLES) or {}
        from ..enrich.run import current_records, measure_facts
        prof = self._profile(cfg)
        recs = current_records(layout.root, prof, kept, self._require(cfg))
        m = measure_facts(layout.root, prof, sorted(recs), recs)
        ok = (run.get("tables_failed") or 0) == 0 and bool(kept)
        log(f"grounded share: {m['grounded_share']} ({m['tuples_grounded']} / {m['tuples_emitted']} tuples)")
        return (0 if ok else EXIT_GATE), {"smoke": NAME, "tables_requested": run.get("tables_requested", 0),
                                          "tables_ok": run.get("tables_ok", 0),
                                          "tables_failed": run.get("tables_failed", 0),
                                          "grounded_share": m["grounded_share"],
                                          "tuples_emitted": m["tuples_emitted"],
                                          "seconds_per_table": run.get("seconds_per_table"), "ok": ok}


STAGE = ResultsStage()
