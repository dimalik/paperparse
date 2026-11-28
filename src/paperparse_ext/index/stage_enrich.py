"""S10 ``enrich``: the per-paper meta pass (keywords, facets, one-line summary; prompt ``meta/v1``)
through a local chat model (design §6, gate G-KW1; PKG-177).

``run enrich [--endpoint URL]…`` — every kept paper's bundle goes through ``enrich.run.run_meta``:
one grounded ``paperparse-enrich/1`` record per paper in ``enrich/<paper_id>/<profile_id>.json``
(grounded by ``enrich.store.compute``; nothing is written under ``papers/``: model-written text is a
separate, labelled layer and never enters a bundle), ``enrich/failed-<profile_id>.jsonl`` (one
code per failed paper), ``enrich/runs-<profile_id>.jsonl`` (appended with each record: timing and
provenance; information only, never needed), ``enrich.sqlite`` rebuilt at the end of **every** run
from exactly the current records of the kept papers (``enrich/profile.json`` set to the profile),
``reports/enrich-sample.tsv`` (40 seeded papers, labelled model-written, ungrounded items marked) and
``reports/facet-check.jsonl`` (200 seeded papers with their facet items and evidence quotes: the
input of G-KW3). ``run enrich --smoke``: the first 5 papers, no manifest; exit 0 when all 5 are valid.

Settings (``index.json: enrich``, every key optional; defaults in brackets): ``serve_profile``
[``llm-qwen3.8-27b``, ``serve/profiles.json``: endpoints, backend, weights revision], ``model`` (the
served model name, written into every record; [``Qwen/Qwen3.8-27B``], must equal the profile's
``served_model_name``), ``threads`` per endpoint [24], ``max_chars`` of the model input [24 000],
``max_tokens`` of the answer [4 096], ``sampling`` [``greedy`` = temperature 0; ``card`` = the model
card's non-thinking set], ``ctx_max_tokens`` [120]; seed 20261127. Effective values under ``params``.

Endpoints: ``--endpoint`` URLs, else ``$PAPERPARSE_LLM_ENDPOINT`` (comma-separated), else the running
servers of the serve profile (``scripts/serve-model.sh <profile> status``). Local URLs only (allow-list,
no proxy, no redirect: ``enrich.llm``). Before the first request (only when a paper needs one): every
endpoint must serve the profile's model (``GET /v1/models``, which also gives ``max_model_len``) and,
for a ``vllm`` profile, report the version of ``serve/vllm.lock`` (``GET /version``), else exit 5.

Current records and resume: a record is reused when it was made from the current ``paper.json``,
under this profile, and its run facts (``profile.params.run``) match the serve profile — backend and,
for vLLM, the locked version. Any other record (another backend, another vLLM, an older bundle, the
CLI on a plain corpus) is asked again: no state needs hand-deleting files. ``--redo`` deletes only the
manifest, the reports and the failed list; records are reused by that rule. A change of
``enrich.run.GROUND_FORMAT`` (hashed) grounds every reused record again without a model call.

Per-paper failures are bounded (3 attempts across endpoints, then ``endpoint_error``; see
``enrich.run``); the first 20 answers all the same HTTP 400 stop the stage with ``config_error``
(exit 2); every endpoint down → exit 5 (finished papers kept; rerun the same command).

Input hash: the bundle shards, the profile (prompt version + ``PROMPT_SHA256``; served model;
sampling, seed, max_chars, max_tokens) and ``GROUND_FORMAT``. Threads, endpoints, weights revision
and the vLLM lock are run facts checked per record, not hashed. Manifest shards: ``enrich-NNNN``
(``shard_papers`` kept rows: digest of each paper's record file) and ``enrich-sqlite`` (content digest
of the facet table), so ``verify`` sees an edited table.

Checks (blocking): ``coverage_id_mismatch`` = 0 (every kept paper has a current record or a failed
entry, never both), ``facet_table_mismatch`` = 0 (table rows == rows the current records imply),
``valid_share`` ≥ 0.99, ``failed_share`` ≤ 0.01, for a vLLM profile ``records_vllm_version_not_lock``
= 0. Advisory: ``meta_grounded_share`` ≥ 0.90, ``cut_share`` ≤ 0.02 (answers cut at ``max_tokens``),
``backends`` ≤ 1 (one backend per stage). Numbers: negative probes of grounding (another paper's
bundle, quotes under 3 words, names unsupported by quote and block) and the projected full-run
GPU-hours from this run's papers per minute per endpoint. For ``gate pilot`` this stage must have run
to the end and be current; a failed gate is a warning (design §2.4). Exit 1 (gate failed): continue
the build and send the report.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .layout import Layout, repo_root, write_text_atomic
from .stages import EXIT_GATE, EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult

__all__ = ["STAGE", "llm_params", "llm_settings", "llm_require", "run_facts", "FULL_PAPERS", "llm_endpoints",
           "llm_preflight", "serve_profile", "DEFAULT_SERVE_PROFILE", "ENDPOINT_ENV", "SAMPLE_ROWS",
           "FACET_CHECK_PAPERS", "SMOKE_PAPERS", "TABLE_SHARD"]

NAME = "enrich"
ORDER = 92
NEEDS = ["bundle"]

DEFAULT_SERVE_PROFILE = "llm-qwen3.8-27b"
DEFAULT_MODEL = "Qwen/Qwen3.8-27B"  # = served_model_name of DEFAULT_SERVE_PROFILE (checked before a run)
ENDPOINT_ENV = "PAPERPARSE_LLM_ENDPOINT"
DEFAULT_THREADS = 24
SAMPLE_ROWS = 40
FACET_CHECK_PAPERS = 200
SMOKE_PAPERS = 5
MIN_VALID_SHARE = 0.99
MAX_FAILED_SHARE = 0.01
MIN_GROUNDED_SHARE = 0.90
MAX_CUT_SHARE = 0.02
FULL_PAPERS = 85_000  # the full run's size when index.json has no expected_papers (GPU-hour projection)
TABLE_SHARD = "enrich-sqlite"  # the manifest entry of enrich.sqlite (content digest; verify re-hashes it)
_BOUNDS = {"threads": (1, 256), "max_chars": (2_000, 200_000), "max_tokens": (256, 16_384),
           "ctx_max_tokens": (32, 1_024)}
_FACET_LISTS = ("tasks", "datasets", "languages", "methods", "metrics", "model_families")


# --- shared with stage_ctx ----------------------------------------------------------------------

def serve_profile(name: str) -> dict:
    try:
        return json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"].get(name) or {}
    except (OSError, ValueError, KeyError):
        return {}


def lock_version() -> str | None:
    try:
        return json.loads((repo_root() / "serve" / "vllm.lock").read_text(encoding="utf-8")).get("vllm")
    except (OSError, ValueError):
        return None


def llm_params(cfg: dict) -> dict:
    """The effective ``index.json: enrich`` settings (no file read: what the input hash uses); StageError 2."""
    raw = cfg.get("enrich")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise StageError("usage", "index.json enrich must be an object", EXIT_USAGE)
    known = {"serve_profile", "model", "sampling", *_BOUNDS}
    bad = sorted(set(raw) - known)
    if bad:
        raise StageError("usage", f"index.json enrich has unknown keys {bad}; known: {sorted(known)}", EXIT_USAGE)
    from ..enrich import context, prompt_meta
    for k in ("serve_profile", "model"):
        if k in raw and (not isinstance(raw[k], str) or not raw[k].strip()):
            raise StageError("usage", f"index.json enrich.{k} must be a non-empty string", EXIT_USAGE)
    out = {"serve_profile": raw.get("serve_profile") or DEFAULT_SERVE_PROFILE,
           "served_model": raw.get("model") or DEFAULT_MODEL, "threads": DEFAULT_THREADS,
           "max_chars": prompt_meta.DEFAULT_MAX_CHARS, "max_tokens": prompt_meta.DEFAULT_MAX_TOKENS,
           "ctx_max_tokens": context.MAX_TOKENS, "sampling": raw.get("sampling", "greedy")}
    if out["sampling"] not in prompt_meta.SAMPLING:
        raise StageError("usage", f"index.json enrich.sampling must be one of {sorted(prompt_meta.SAMPLING)}", EXIT_USAGE)
    for k, (lo, hi) in _BOUNDS.items():
        if k in raw:
            v = raw[k]
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                raise StageError("usage", f"index.json enrich.{k} must be an integer in [{lo}, {hi}]", EXIT_USAGE)
            out[k] = v
    return out


def llm_settings(cfg: dict) -> dict:
    """``llm_params`` plus the serve profile's facts (backend, revision); StageError 2 when the profile
    is not an llm profile or serves another model than ``enrich.model``."""
    out = llm_params(cfg)
    prof = serve_profile(out["serve_profile"])
    if prof.get("role") != "llm" or not prof.get("served_model_name"):
        raise StageError("usage", f"serve profile {out['serve_profile']!r} is not an llm profile with a "
                                  f"served_model_name in serve/profiles.json", EXIT_USAGE)
    if prof["served_model_name"] != out["served_model"]:
        raise StageError("usage", f"serve profile {out['serve_profile']} serves {prof['served_model_name']}, but "
                                  f"index.json enrich.model is {out['served_model']}", EXIT_USAGE)
    out.update(backend=prof.get("backend", "vllm"), weights_revision=prof.get("revision"), hf_id=prof.get("hf_id"))
    return out


def llm_require(s: dict) -> dict:
    """Run facts a reused record or sentence must have: the serve profile's backend and, for vLLM, the
    locked version (a record made elsewhere is asked again, never a permanent failure)."""
    req = {"backend": s["backend"]}
    if s["backend"] == "vllm":
        req["vllm_version"] = lock_version()
    return req


def llm_endpoints(options: dict, s: dict, root: Path) -> list[str]:
    urls = list(options.get("endpoint") or [])
    if not urls:
        env = os.environ.get(ENDPOINT_ENV, "").strip()
        urls = [u.strip() for u in env.split(",") if u.strip()]
    if not urls:
        from ..corpus.embed import serve_status
        urls = [r.get("url") for r in serve_status(s["serve_profile"], index=str(root)) if r.get("up") and r.get("url")]
    if not urls:
        raise StageError("service", f"no endpoint: start the servers with scripts/serve-model.sh {s['serve_profile']} "
                                    f"start, or give --endpoint URL", EXIT_SERVICE)
    return urls


def llm_preflight(urls: list[str], s: dict, log) -> dict:
    """Every endpoint serves the profile's model and (vLLM) the locked version; StageError 5 / 2."""
    from ..enrich import llm
    from .refvec import server_version
    lock = lock_version()
    versions = set()
    lens = []
    for u in urls:
        try:
            c = llm.ChatClient(u, transport=llm.TRANSPORT)
        except llm.NotLocal as e:
            raise StageError("usage", str(e), EXIT_USAGE)
        if s["backend"] == "vllm":
            v = server_version(u, llm.TRANSPORT)
            if v is None or v != lock:
                raise StageError("version", f"{u} reports vLLM {v or 'no /version'}; serve/vllm.lock pins {lock}. Start "
                                            f"the servers with scripts/serve-model.sh {s['serve_profile']} start; "
                                            f"nothing asked", EXIT_SERVICE, found=v, lock=lock)
            versions.add(v)
        try:
            info = c.models_info()
            served = [str(m.get("id")) for m in info if m.get("id")]
        except llm.LLMError as e:
            raise StageError("service", f"{u} does not answer GET /models: {e}; nothing asked", EXIT_SERVICE)
        if s["served_model"] not in served:
            raise StageError("model", f"{u} serves {served}, not {s['served_model']} (serve profile "
                                      f"{s['serve_profile']}); nothing asked", EXIT_SERVICE, served=served)
        lens += [m["max_model_len"] for m in info if m.get("id") == s["served_model"]
                 and isinstance(m.get("max_model_len"), int)]
        log(f"endpoint {u}: {s['served_model']}" + (f", vLLM {lock}" if s["backend"] == "vllm" else f", {s['backend']}"))
    return {"backend": s["backend"], "vllm_version": sorted(versions)[0] if versions else None,
            "weights_revision": s["weights_revision"], "max_model_len": min(lens) if lens else None}


def run_facts(pre: dict) -> dict:
    """What every record / sentence of this run stores under ``run`` (no timing, no host)."""
    return {"backend": pre["backend"], "vllm_version": pre["vllm_version"], "weights_revision": pre["weights_revision"]}


def _tsv(v) -> str:
    return " ".join(str(v if v is not None else "").split())


# --- the stage ----------------------------------------------------------------------------------

class EnrichStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    options = ("endpoint",)

    def gate_role(self, cfg: dict) -> str:
        return "ran"

    def validate_options(self, options: dict, cfg: dict) -> None:
        llm_settings(cfg)

    def _profile(self, cfg: dict) -> dict:
        from ..enrich import prompt_meta
        s = llm_params(cfg)
        return prompt_meta.profile(s["served_model"], max_chars=s["max_chars"], max_tokens=s["max_tokens"],
                                   sampling=s["sampling"])

    def inputs(self, ctx: Context) -> dict:
        from ..enrich.run import GROUND_FORMAT
        ins = super().inputs(ctx)
        try:
            ins["profile"] = self._profile(ctx.cfg)
        except StageError as e:
            ins["profile"] = {"invalid": str(e)}
        ins["ground_format"] = GROUND_FORMAT  # a change grounds stored records again (no model call)
        return ins

    def _profile_id(self, cfg) -> str:
        from ..enrich.schema import profile_id
        return profile_id(self._profile(cfg))

    def _require(self, cfg) -> dict:
        return llm_require(llm_settings(cfg))

    def outputs(self, ctx):
        from ..enrich.run import failed_path
        L = ctx.layout
        out = [L.reports / "enrich-sample.tsv", L.reports / "facet-check.jsonl"]
        try:
            out.append(failed_path(L.root, self._profile_id(ctx.cfg)))
        except StageError:
            pass
        return out

    def _groups(self, ctx) -> list[tuple[str, list[dict]]]:
        from .stage_inventory import kept_rows
        rows = kept_rows(ctx)
        size = int(ctx.cfg.get("shard_papers") or 1000)
        return [(f"enrich-{i // size:04d}", rows[i:i + size]) for i in range(0, len(rows), size)]

    @staticmethod
    def _group_digest(rows, recs: dict) -> tuple[str, int]:
        """sha256 over ``paper_id <tab> record file sha256`` (``-`` without a current record)."""
        h = hashlib.sha256()
        n = 0
        for r in rows:
            got = recs.get(r["paper_id"])
            n += got is not None
            h.update(f"{r['paper_id']}\t{got[1] if got else '-'}\n".encode("utf-8"))
        return h.hexdigest(), n

    def shard_sha256(self, ctx, name):
        from ..enrich.run import current_records, table_digest
        if name == TABLE_SHARD:
            return table_digest(ctx.root)["sha256"]
        prof = self._profile(ctx.cfg)
        for n, rows in self._groups(ctx):
            if n == name:
                recs = current_records(ctx.root, prof, [r["paper_id"] for r in rows], self._require(ctx.cfg))
                return self._group_digest(rows, recs)[0]
        return None

    # --- run ----------------------------------------------------------------------------------

    def _meta_pass(self, root: Path, options: dict, cfg: dict, pids: list[str], log, universe=None) -> dict | None:
        from ..corpus.bundle import file_sha256
        from ..enrich import llm
        from ..enrich.run import current_record, reground, run_meta
        s = llm_settings(cfg)
        prof = self._profile(cfg)
        req = llm_require(s)
        L = Layout(root)
        pending = [p for p in pids if not (L.papers / p / "paper.json").is_file()
                   or current_record(root, p, prof, file_sha256(L.papers / p / "paper.json"), req) is None]
        stale: list = []
        n = 0
        if not pending:
            n = reground(root, prof, pids, req, invalid=stale)
        if not pending and not stale:  # (records that no longer validate are asked again by run_meta)
            log(f"all {len(pids)} papers have a current record for {self._profile_id(cfg)}; nothing to ask"
                + (f"; {n} grounded again (GROUND_FORMAT changed)" if n else ""))
            return {"requested": 0, "regrounded": n} if n else None
        urls = llm_endpoints(options, s, root)
        pre = llm_preflight(urls, s, log)
        try:
            out = run_meta(root, endpoints=urls, model_name=s["served_model"], workers=s["threads"], paper_ids=pids,
                           max_chars=s["max_chars"], max_tokens=s["max_tokens"], sampling=s["sampling"],
                           transport=llm.TRANSPORT, provenance=run_facts(pre), require=req,
                           max_model_len=pre["max_model_len"], universe=universe if universe is not None else pids,
                           log=log)
            return out | {"provenance": pre, "regrounded": out.get("regrounded", 0) + n}
        except llm.ServiceDown as e:
            raise StageError("service", f"{e}. Check the servers (scripts/serve-model.sh {s['serve_profile']} status "
                                        f"and the last 50 lines of their logs), restart them and rerun the same "
                                        f"command", EXIT_SERVICE)
        except llm.ConfigError as e:
            raise StageError("config_error", f"{e}; nothing more asked. Check index.json enrich and the serve "
                                             f"profile, then rerun", EXIT_USAGE)
        except llm.NotLocal as e:
            raise StageError("usage", str(e), EXIT_USAGE)

    def _write_samples(self, ctx, rows, loaded: dict) -> None:
        from ..enrich import store
        from .stage_inventory import sample_key
        seed = ctx.cfg.get("seed")
        recs = sorted(((sample_key(seed, r["paper_id"]), r, loaded[r["paper_id"]][0]) for r in rows
                       if r["paper_id"] in loaded), key=lambda x: x[0])

        def title(pid):
            doc, _ = store.load_doc(ctx.root, pid)
            t = next((b for b in doc.get("blocks") or [] if b.get("role") == "title"), None)
            return _tsv((t or {}).get("md"))

        def names(rec, key):
            return "; ".join(_tsv(i.get("name")) + ("" if i.get("grounded") else " [ungrounded]")
                             for i in (rec.get("meta") or {}).get(key) or [])

        head = ["arxiv_id", "paper_id", "title", "keywords", "tasks", "datasets", "methods", "languages", "tldr"]
        lines = ["# model-written (meta/v1, local LLM), not the paper's text; [ungrounded] = no verbatim quote found "
                 "in the cited block (kept, not indexed); title = the paper's", "\t".join(head)]
        for _, r, rec in recs[:SAMPLE_ROWS]:
            tl = (rec.get("summary") or {}).get("tldr") or {}
            lines.append("\t".join([_tsv(r.get("arxiv_id")), r["paper_id"], title(r["paper_id"]),
                                    "; ".join(_tsv(k.get("term")) for k in rec.get("keywords") or []),
                                    names(rec, "tasks"), names(rec, "datasets"), names(rec, "methods"),
                                    names(rec, "languages"),
                                    _tsv(tl.get("text")) + ("" if tl.get("grounded") else " [ungrounded]")]))
        write_text_atomic(ctx.layout.reports / "enrich-sample.tsv", "\n".join(lines) + "\n")
        out = []
        for _, r, rec in recs[:FACET_CHECK_PAPERS]:
            items = []
            for key in _FACET_LISTS:
                for it in (rec.get("meta") or {}).get(key) or []:
                    items.append({"list": key, "name": it.get("name"), "code": it.get("code"), "norm": it.get("norm"),
                                  "grounded": it.get("grounded"),
                                  "evidence": [{"id": e.get("id"), "quote": e.get("quote"), "found": e.get("found")}
                                               for e in it.get("evidence") or []]})
            out.append({"paper_id": r["paper_id"], "arxiv_id": r.get("arxiv_id"), "title": title(r["paper_id"]),
                        "profile_id": rec.get("profile_id"), "layer": "model-written facets (meta/v1), not paper text",
                        "paper_type": (rec.get("meta") or {}).get("paper_type"), "items": items})
        write_text_atomic(ctx.layout.reports / "facet-check.jsonl",
                          "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in out))

    @staticmethod
    def _projection(cfg: dict, run: dict | None, papers: int) -> dict | None:
        """Full-run GPU-hours from this run's papers per minute per endpoint (one endpoint = one GPU)."""
        if not run or not run.get("endpoints"):
            return None
        eps = [e for e in run["endpoints"] if e.get("items")]
        if not eps:
            return None
        busy = sum(e["busy_seconds"] for e in eps)
        ppm = [e["items_per_minute"] for e in eps if e.get("items_per_minute")]
        full = int(cfg.get("expected_papers") or FULL_PAPERS)
        per_gpu = sum(ppm) / len(ppm) if ppm else None
        secs = run.get("seconds") or 0
        return {"full_papers": full, "papers_per_minute_per_endpoint": round(per_gpu, 3) if per_gpu else None,
                "tokens_out_per_second_per_endpoint": round(run.get("tokens_out", 0) / secs / len(eps), 1) if secs else None,
                "tokens_in_per_second_per_endpoint": round(run.get("tokens_in", 0) / secs / len(eps), 1) if secs else None,
                "gpu_hours_full": round(full / per_gpu / 60.0, 1) if per_gpu else None,
                "busy_seconds": round(busy, 1), "basis": f"this run: {run.get('requested')} papers on {len(eps)} "
                                                         f"endpoint(s); one endpoint = one GPU"}

    def run(self, ctx: Context) -> StageResult:
        from ..enrich.run import (GROUND_FORMAT, current_records, failed_path, measure, negative_probes, read_jsonl,
                                  rebuild_exact, table_mismatch)
        s = llm_settings(ctx.cfg)
        prof = self._profile(ctx.cfg)
        req = llm_require(s)
        groups = self._groups(ctx)
        rows = [r for _, g in groups for r in g]
        pids = [r["paper_id"] for r in rows]
        ctx.set_shards_total(len(groups) + 1)
        run = self._meta_pass(ctx.root, ctx.options, ctx.cfg, pids, ctx.log)
        loaded = current_records(ctx.root, prof, pids, req)  # one read of every paper.json and record from here on
        table = rebuild_exact(ctx.root, prof, pids, req, loaded)  # always: exactly the current records of kept papers
        for name, g in groups:
            digest, n = self._group_digest(g, loaded)
            ctx.record_shard(name, digest, n)
        ctx.record_shard(TABLE_SHARD, table["sha256"], table["rows"])
        ctx.manifest["ground_format"] = GROUND_FORMAT
        ctx.save()
        self._write_samples(ctx, rows, loaded)
        m = measure(ctx.root, prof, pids, loaded)
        eps = (run or {}).get("endpoints") or []
        nums = {**m, "profile_id": self._profile_id(ctx.cfg), "served_model": s["served_model"],
                "backend": s["backend"], "weights_revision": s["weights_revision"], "require": req,
                "ground_format": GROUND_FORMAT, "table": table,
                "facet_table_mismatch": table_mismatch(ctx.root, loaded),
                "records_not_lock": sum(1 for rec, _ in loaded.values()
                                        if (rec["profile"]["params"].get("run") or {}).get("vllm_version")
                                        != req.get("vllm_version")) if s["backend"] == "vllm" else 0,
                "negative_probes": negative_probes(ctx.root, loaded),
                "run": {k: run.get(k) for k in ("requested", "ok", "ok_first_try", "ok_after_retry", "ok_after_cut",
                                                "failed", "failed_by_code", "input_rejected", "cut_at_max_tokens",
                                                "regrounded", "tokens_in", "tokens_out", "seconds",
                                                "seconds_per_paper")} if run else None,
                "papers_per_minute": {e["url"]: e["items_per_minute"] for e in eps},
                "projection": self._projection(ctx.cfg, run, len(pids))}
        fp = failed_path(ctx.root, nums["profile_id"])
        sel = set(pids)
        failed = [r for r in read_jsonl(fp) if r.get("paper_id") in sel and r["paper_id"] not in loaded]
        ppm = ", ".join(f"{u} {v}" for u, v in nums["papers_per_minute"].items()) or "no request in this run"
        pj = nums["projection"]
        summary = (f"meta pass {nums['profile_id']}: {m['records']} records / {m['papers']} papers, {m['failed']} failed "
                   f"{m['failed_by_code']}; grounded meta items {m['meta_grounded']} / {m['meta_items']}; keywords per "
                   f"paper {m['keywords_per_paper']['mean']}\npapers per minute: {ppm}"
                   + (f"\nprojected full run ({pj['full_papers']} papers): {pj['gpu_hours_full']} GPU-hours at "
                      f"{pj['papers_per_minute_per_endpoint']} papers/min per endpoint" if pj else ""))
        rel = fp.relative_to(ctx.root).as_posix()
        return StageResult(numbers=nums, examples=failed[:50], summary=summary, errors_file=rel,
                           params={"serve_profile": s["serve_profile"], "served_model": s["served_model"],
                                   "backend": s["backend"], "threads_per_endpoint": s["threads"],
                                   "max_chars": s["max_chars"], "max_tokens": s["max_tokens"],
                                   "sampling": s["sampling"], "temperature": prof["params"]["temperature"],
                                   "seed": prof["params"]["seed"], "prompt": prof["prompt"],
                                   "prompt_sha256": prof["prompt_sha256"], "ground_format": GROUND_FORMAT,
                                   "max_model_len": ((run or {}).get("provenance") or {}).get("max_model_len"),
                                   "endpoints": len(eps) or None})

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        mismatch = len(n["missing"]) + len(n["both"])
        out = [Check("coverage_id_mismatch", mismatch, 0, "=="),  # id sets, fixed threshold
               Check("facet_table_mismatch", n["facet_table_mismatch"], 0, "=="),  # table == rows of current records
               Check("valid_share", n["valid_share"] if n["papers"] else 1.0, MIN_VALID_SHARE, ">="),
               Check("failed_share", n["failed_share"] if n["papers"] else 0.0, MAX_FAILED_SHARE, "<="),
               Check("meta_grounded_share", n["meta_grounded_share"] if n["meta_items"] else "not measured (0 items)",
                     MIN_GROUNDED_SHARE, ">=", advisory=True),
               Check("cut_share", n["cut_share"] if n["papers"] else 0.0, MAX_CUT_SHARE, "<=", advisory=True),
               Check("backends", len(n["backends"]), 1, "<=", advisory=True)]  # one backend per stage
        if n["backend"] == "vllm":
            out.append(Check("records_vllm_version_not_lock", n["records_not_lock"], 0, "=="))
        return out

    # --- smoke (no manifest) ------------------------------------------------------------------

    def smoke(self, layout: Layout, cfg: dict, options: dict, log) -> tuple[int, dict]:
        """The first ``SMOKE_PAPERS`` kept papers through the meta pass; exit 0 when all are valid.
        The facet table is rebuilt over every kept paper (as a run would)."""
        from ..enrich.run import measure
        from .stage_inventory import kept_rows
        kept = [r["paper_id"] for r in kept_rows(layout)]
        pids = kept[:SMOKE_PAPERS]
        run = self._meta_pass(layout.root, options, cfg, pids, log, universe=kept)
        m = measure(layout.root, self._profile(cfg), pids, require=self._require(cfg))
        ok = m["records"] == len(pids) and bool(pids)
        return (0 if ok else EXIT_GATE), {"smoke": NAME, "papers": len(pids), "valid_records": m["records"],
                                          "failed": m["failed"], "meta_grounded_share": m["meta_grounded_share"],
                                          "seconds_per_paper": (run or {}).get("seconds_per_paper"), "ok": ok}


STAGE = EnrichStage()
