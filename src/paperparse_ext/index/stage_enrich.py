"""S10 ``enrich``: the per-paper meta pass (keywords, facets, one-line summary; prompt ``meta/v1``)
through a local chat model (design §6, gate G-KW1; PKG-177).

``run enrich [--endpoint URL]…`` — every kept paper's bundle goes through
``enrich.run.run_meta``: one grounded ``paperparse-enrich/1`` record per paper in
``enrich/<paper_id>/<profile_id>.json`` (written by ``enrich.store.put``, which grounds every item;
nothing is written under ``papers/``: model-written text is a separate, labelled layer and never
enters a bundle), ``enrich/failed-<profile_id>.jsonl``, ``enrich/runs-<profile_id>.jsonl``
(per-attempt timing and provenance, never hashed), ``enrich.sqlite`` rebuilt for the profile
(``enrich/profile.json`` set to it), ``reports/enrich-sample.tsv`` (40 seeded papers: arXiv id,
title, keywords, tasks, datasets, methods, languages, tldr — for the user) and
``reports/facet-check.jsonl`` (200 seeded papers with their facet items and evidence quotes: the
input of G-KW3, judged on the laptop). ``run enrich --smoke``: the first 5 papers, no manifest;
exit 0 when all 5 give valid records.

Settings (``index.json: enrich``, every key optional; defaults in brackets): ``serve_profile``
[``llm-qwen3.8-27b``, ``serve/profiles.json``: endpoints, backend, weights revision], ``model`` (the
served model name, written into every record; [``Qwen/Qwen3.8-27B``], must equal the profile's
``served_model_name``), ``threads`` per endpoint [24], ``max_chars`` of the model input [24 000],
``max_tokens`` of the answer [4 096], ``ctx_max_tokens`` [120]. Temperature 0, seed 20261127. The
effective values are echoed under ``params``.

Endpoints: ``--endpoint`` URLs, else ``$PAPERPARSE_LLM_ENDPOINT`` (comma-separated), else the running
servers of the serve profile (``scripts/serve-model.sh <profile> status``). Local URLs only (the
client refuses any other host). Before the first paper (only when a paper needs a request): every
endpoint must serve the profile's ``served_model_name`` (``GET /v1/models``) and, for a ``vllm``
profile, report the version of ``serve/vllm.lock`` (``GET /version``), else exit 5 with nothing
asked. Provenance (backend, vLLM version, served model, weights revision) is logged per paper and
summarised per shard (``enrich-NNNN`` = ``shard_papers`` consecutive kept rows) in the manifest.

Resume: a paper whose record was made from the current ``paper.json`` under exactly this profile is
skipped, so an interrupted run continues with the same command. ``--redo`` deletes only the
manifest, the reports and the failed list: records are kept and reused by that rule (their bytes are
a function of the bundle and the profile), so a redo after an edit of this module or after a bundle
change asks again only for the papers whose input changed.

Input hash: the bundle shards and the profile (prompt version + ``PROMPT_SHA256``, which covers the
prompt, the schema and ``META_INPUT_FORMAT``; the served model; temperature, seed, max_chars,
max_tokens). Threads, endpoints and the weights revision are information only.

Checks: ``coverage_id_mismatch`` = 0 (every kept paper has a current record or a failed entry,
never both; blocking), ``valid_share`` ≥ 0.99 and ``failed_share`` ≤ 0.01 (blocking), for a vLLM
profile ``shards_vllm_version_not_lock`` = 0 (blocking), ``meta_grounded_share`` ≥ 0.90 (advisory).
For ``gate pilot`` this stage must have run to the end and be current; a failed gate is a warning
(design §2.4: S10–S14 do not stop the pilot). Exit 1 (gate failed): continue the build (cards fall
back to title + abstract) and send the report; exit 5: check the servers and rerun.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .layout import Layout, repo_root, write_text_atomic
from .stages import EXIT_GATE, EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult

__all__ = ["STAGE", "llm_params", "llm_settings", "llm_endpoints", "llm_preflight", "serve_profile", "DEFAULT_SERVE_PROFILE",
           "ENDPOINT_ENV", "SAMPLE_ROWS", "FACET_CHECK_PAPERS", "SMOKE_PAPERS"]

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
    known = {"serve_profile", "model", *_BOUNDS}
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
           "ctx_max_tokens": context.MAX_TOKENS}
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
            served = c.models()
        except llm.LLMError as e:
            raise StageError("service", f"{u} does not answer GET /models: {e}; nothing asked", EXIT_SERVICE)
        if s["served_model"] not in served:
            raise StageError("model", f"{u} serves {served}, not {s['served_model']} (serve profile "
                                      f"{s['serve_profile']}); nothing asked", EXIT_SERVICE, served=served)
        log(f"endpoint {u}: {s['served_model']}" + (f", vLLM {lock}" if s["backend"] == "vllm" else f", {s['backend']}"))
    return {"backend": s["backend"], "vllm_version": sorted(versions)[0] if versions else None,
            "lock_version": lock if s["backend"] == "vllm" else None, "served_model": s["served_model"],
            "weights_revision": s["weights_revision"], "serve_profile": s["serve_profile"]}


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
        return prompt_meta.profile(s["served_model"], max_chars=s["max_chars"], max_tokens=s["max_tokens"])

    def inputs(self, ctx: Context) -> dict:
        ins = super().inputs(ctx)
        try:
            ins["profile"] = self._profile(ctx.cfg)
        except StageError as e:
            ins["profile"] = {"invalid": str(e)}
        return ins

    def _profile_id(self, cfg) -> str:
        from ..enrich.schema import profile_id
        return profile_id(self._profile(cfg))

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
        from ..enrich.run import current_records
        prof = self._profile(ctx.cfg)
        for n, rows in self._groups(ctx):
            if n == name:
                return self._group_digest(rows, current_records(ctx.root, prof, [r["paper_id"] for r in rows]))[0]
        return None

    # --- run ----------------------------------------------------------------------------------

    @staticmethod
    def _pending(root: Path, pids, prof) -> list[str]:
        from ..corpus.bundle import file_sha256
        from ..enrich.run import current_record
        out = []
        for p in pids:
            pj = Layout(root).papers / p / "paper.json"
            if not pj.is_file() or current_record(root, p, prof, file_sha256(pj)) is None:
                out.append(p)
        return out

    def _meta_pass(self, ctx_root: Path, options: dict, cfg: dict, pids: list[str], log) -> dict | None:
        from ..enrich import llm, store
        from ..enrich.run import run_meta
        s = llm_settings(cfg)
        prof = self._profile(cfg)
        pid_prof = self._profile_id(cfg)
        L = Layout(ctx_root)
        pending = self._pending(L.root, pids, prof)
        if not pending:
            log(f"all {len(pids)} papers have a current record for {pid_prof}; nothing to ask")
            if store.records(L.root, pid_prof) and store.current_profile(L.root) != pid_prof:
                store.use(L.root, pid_prof)
            return None
        urls = llm_endpoints(options, s, L.root)
        prov = llm_preflight(urls, s, log)
        try:
            return run_meta(L.root, endpoints=urls, model_name=s["served_model"], workers=s["threads"], paper_ids=pids,
                            max_chars=s["max_chars"], max_tokens=s["max_tokens"], transport=llm.TRANSPORT,
                            provenance=prov, log=log) | {"provenance": prov}
        except llm.ServiceDown as e:
            raise StageError("service", f"{e}. Check the servers (scripts/serve-model.sh {s['serve_profile']} status "
                                        f"and the last 50 lines of their logs), restart them and rerun the same "
                                        f"command", EXIT_SERVICE)
        except llm.NotLocal as e:
            raise StageError("usage", str(e), EXIT_USAGE)

    def _shard_provenance(self, ctx, groups, recs: dict) -> dict:
        from ..enrich.run import _read_jsonl, runs_path
        last: dict = {}
        for r in _read_jsonl(runs_path(ctx.root, self._profile_id(ctx.cfg))):
            if r.get("ok"):
                last[(r["paper_id"], r.get("bundle_sha256"))] = r.get("provenance") or {}
        out = {}
        for name, rows in groups:
            vers, backends, models = set(), set(), set()
            for row in rows:
                got = recs.get(row["paper_id"])
                if got is None:
                    continue
                p = last.get((row["paper_id"], got[0].get("bundle_sha256")))
                if p is None:  # a record without a logged run: its provenance is unknown
                    vers.add("unknown")
                    backends.add("unknown")
                    continue
                vers.add(str(p.get("vllm_version")))
                backends.add(str(p.get("backend")))
                models.add(str(p.get("served_model")))
            out[name] = {"vllm_versions": sorted(vers), "backends": sorted(backends), "served_models": sorted(models)}
        return out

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
            return "; ".join(_tsv(i.get("name")) for i in (rec.get("meta") or {}).get(key) or [])

        head = ["arxiv_id", "paper_id", "title", "keywords", "tasks", "datasets", "methods", "languages", "tldr"]
        lines = ["\t".join(head)]
        for _, r, rec in recs[:SAMPLE_ROWS]:
            tldr = ((rec.get("summary") or {}).get("tldr") or {}).get("text")
            lines.append("\t".join([_tsv(r.get("arxiv_id")), r["paper_id"], title(r["paper_id"]),
                                    "; ".join(_tsv(k.get("term")) for k in rec.get("keywords") or []),
                                    names(rec, "tasks"), names(rec, "datasets"), names(rec, "methods"),
                                    names(rec, "languages"), _tsv(tldr)]))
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

    def run(self, ctx: Context) -> StageResult:
        from ..enrich.run import current_records, measure
        s = llm_settings(ctx.cfg)
        prof = self._profile(ctx.cfg)
        groups = self._groups(ctx)
        rows = [r for _, g in groups for r in g]
        pids = [r["paper_id"] for r in rows]
        ctx.set_shards_total(len(groups))
        run = self._meta_pass(ctx.root, ctx.options, ctx.cfg, pids, ctx.log)
        loaded = current_records(ctx.root, prof, pids)  # one read of every paper.json and record from here on
        for name, g in groups:
            digest, n = self._group_digest(g, loaded)
            ctx.record_shard(name, digest, n)
        ctx.manifest["shard_provenance"] = self._shard_provenance(ctx, groups, loaded)
        ctx.save()
        self._write_samples(ctx, rows, loaded)
        m = measure(ctx.root, prof, pids, loaded)
        eps = (run or {}).get("endpoints") or []
        nums = {**m, "profile_id": self._profile_id(ctx.cfg), "served_model": s["served_model"],
                "backend": s["backend"], "weights_revision": s["weights_revision"],
                "lock_vllm_version": lock_version(),
                "run": {k: run.get(k) for k in ("requested", "ok", "ok_first_try", "ok_after_retry", "failed",
                                                "input_rejected", "tokens_in", "tokens_out", "seconds",
                                                "seconds_per_paper")} if run else None,
                "papers_per_minute": {e["url"]: e["items_per_minute"] for e in eps},
                "shard_provenance": ctx.manifest["shard_provenance"]}
        from ..enrich.run import _read_jsonl, failed_path
        fp = failed_path(ctx.root, nums["profile_id"])
        sel = set(pids)
        failed = [r for r in _read_jsonl(fp) if r.get("paper_id") in sel]
        ppm = ", ".join(f"{u} {v}" for u, v in nums["papers_per_minute"].items()) or "no request in this run"
        summary = (f"meta pass {nums['profile_id']}: {m['records']} records / {m['papers']} papers, {m['failed']} failed; "
                   f"grounded meta items {m['meta_grounded']} / {m['meta_items']}; keywords per paper "
                   f"{m['keywords_per_paper']['mean']}\npapers per minute: {ppm}")
        rel = fp.relative_to(ctx.root).as_posix()
        return StageResult(numbers=nums, examples=failed[:50], summary=summary, errors_file=rel,
                           params={"serve_profile": s["serve_profile"], "served_model": s["served_model"],
                                   "backend": s["backend"], "threads_per_endpoint": s["threads"],
                                   "max_chars": s["max_chars"], "max_tokens": s["max_tokens"],
                                   "temperature": prof["params"]["temperature"], "seed": prof["params"]["seed"],
                                   "prompt": prof["prompt"], "prompt_sha256": prof["prompt_sha256"],
                                   "endpoints": len(eps) or None})

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        mismatch = len(n["missing"]) + len(n["both"])
        out = [Check("coverage_id_mismatch", mismatch, 0, "=="),  # id sets, fixed threshold
               Check("valid_share", n["valid_share"] if n["papers"] else 1.0, MIN_VALID_SHARE, ">="),
               Check("failed_share", n["failed_share"] if n["papers"] else 0.0, MAX_FAILED_SHARE, "<="),
               Check("meta_grounded_share", n["meta_grounded_share"] if n["meta_items"] else "not measured (0 items)",
                     MIN_GROUNDED_SHARE, ">=", advisory=True)]
        if n["backend"] == "vllm":
            lock = n["lock_vllm_version"]
            bad = sum(1 for p in (n["shard_provenance"] or {}).values()
                      if p["vllm_versions"] and p["vllm_versions"] != [lock])
            out.append(Check("shards_vllm_version_not_lock", bad, 0, "=="))
        return out

    # --- smoke (no manifest) ------------------------------------------------------------------

    def smoke(self, layout: Layout, cfg: dict, options: dict, log) -> tuple[int, dict]:
        """The first ``SMOKE_PAPERS`` kept papers through the meta pass; exit 0 when all are valid."""
        from ..enrich.run import measure
        from .stage_inventory import kept_rows
        pids = [r["paper_id"] for r in kept_rows(layout)][:SMOKE_PAPERS]
        run = self._meta_pass(layout.root, options, cfg, pids, log)
        m = measure(layout.root, self._profile(cfg), pids)
        ok = m["records"] == len(pids) and bool(pids)
        return (0 if ok else EXIT_GATE), {"smoke": NAME, "papers": len(pids), "valid_records": m["records"],
                                          "failed": m["failed"], "meta_grounded_share": m["meta_grounded_share"],
                                          "seconds_per_paper": (run or {}).get("seconds_per_paper"), "ok": ok}


STAGE = EnrichStage()
