"""S10b ``ctx``: one model-written context sentence per base chunk record, for the header ablation
(``hdr_llm``, design §4.2 C31, sweep S-H; PKG-177). Pilot only.

``run ctx [--endpoint URL]… [--allow-full]`` runs ``enrich.context.run_context`` over the chunk
shards: ``chunks/ctx-shard-NNNN.jsonl.gz`` (``{chunk_id, text_sha256, sentence}`` per base record of
``chunks/shard-NNNN``) and ``chunks/ctx-shard-NNNN.failed.jsonl``. The embed stage reads them only
for ``run embed --text-form hdr_llm`` (vector set ``vectors/<model>~hdr_llm``): ``header + "\n" +
sentence + "\n" + body``; a record without a current sentence keeps its ``hdr`` text, so the set is
complete and comparable with ``hdr``. The sentences never enter a bundle, a chunk record or the
lexical index.

Runs only when ``index.json: text_forms`` lists ``hdr_llm``, and refuses (exit 2) unless
``index.json: sample`` is set or ``--allow-full`` is given. For ``gate pilot`` it is required to have
run to the end on a pilot index whose ``text_forms`` list ``hdr_llm`` (a failed gate warns); on any
other index it is optional (not run: nothing; failing or stale: a warning).

Settings: ``index.json: enrich`` (``serve_profile``, ``threads``, ``ctx_max_tokens``; see
``stage_enrich``); same endpoints, local-only rule and preflight (served model, vLLM = lock) before
the first request. Resume by ``(chunk_id, text_sha256)``: a finished sentence is never asked again,
also after ``--redo`` (which deletes only the manifest and reports); sentences made under another
profile are deleted first. Provenance (backend, vLLM version, served model) is recorded per shard.

Input hash: the chunk paper shards and the profile (``ctx/v1`` + ``PROMPT_SHA256``, served model,
temperature, seed, max tokens). Checks: ``coverage_id_mismatch`` = 0 (per shard, the base records'
keys = sentences ∪ failed, disjoint; blocking), ``failed_share`` ≤ 0.01 (blocking), for a vLLM
profile ``shards_vllm_version_not_lock`` = 0 (blocking). Numbers: records, sentences, failures,
mean words.
"""

from __future__ import annotations

import json
import re

from .stages import EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult, file_sha256, load_manifest

__all__ = ["STAGE", "FORM"]

NAME = "ctx"
ORDER = 94
NEEDS = ["chunk"]

FORM = "hdr_llm"
MAX_FAILED_SHARE = 0.01
_SHARD = re.compile(r"^shard-\d+$")


def _forms(cfg: dict) -> list:
    f = cfg.get("text_forms")
    return list(f) if isinstance(f, list) else []


class CtxStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    options = ("endpoint", "allow_full")

    def gate_role(self, cfg: dict) -> str:
        return "ran" if (cfg.get("sample") and FORM in _forms(cfg)) else "optional"

    def validate_options(self, options: dict, cfg: dict) -> None:
        from .stage_enrich import llm_settings
        if FORM not in _forms(cfg):
            raise StageError("usage", f"index.json text_forms does not list {FORM}: the context-sentence arm is off "
                                      f"(nothing to do)", EXIT_USAGE)
        if not cfg.get("sample") and not options.get("allow_full"):
            raise StageError("usage", "the context-sentence pass is pilot-only: index.json has no sample (give "
                                      "--allow-full to run it on a full index anyway)", EXIT_USAGE)
        llm_settings(cfg)

    def _profile(self, cfg: dict) -> dict:
        from ..enrich import context
        from .stage_enrich import llm_params
        s = llm_params(cfg)
        return context.profile(s["served_model"], max_tokens=s["ctx_max_tokens"])

    def _chunk_shards(self, ctx) -> dict:
        man = load_manifest(ctx.layout, "chunk") or {}
        return {k: v for k, v in sorted((man.get("shards") or {}).items()) if _SHARD.match(k)}

    def inputs(self, ctx: Context) -> dict:
        ins = {"config": {}, "needs": {"chunk": {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                                                 for k, v in self._chunk_shards(ctx).items()}}}
        try:
            ins["profile"] = self._profile(ctx.cfg)
        except StageError as e:
            ins["profile"] = {"invalid": str(e)}
        return ins

    def shard_sha256(self, ctx, name):
        p = ctx.layout.chunks / f"{name}.jsonl.gz"
        return file_sha256(p) if p.is_file() else None

    def _pending(self, ctx, names, prof) -> int:
        from ..enrich import context
        L = ctx.layout
        try:
            meta = json.loads((L.chunks / context.META_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
        n = 0
        for name in names:
            recs = context.shard_records(L.chunks / f"{name}.jsonl.gz")
            have = context.read_ctx_shard(L.chunks / f"{context.ctx_name(name)}.jsonl.gz") \
                if meta == {"profile": prof} else {}
            n += sum(1 for r in recs if (r["chunk_id"], r["text_sha256"]) not in have)
        return n

    def run(self, ctx: Context) -> StageResult:
        from ..enrich import context, llm
        from .stage_enrich import llm_endpoints, llm_preflight, llm_settings, lock_version
        s = llm_settings(ctx.cfg)
        prof = self._profile(ctx.cfg)
        names = [k for k, v in self._chunk_shards(ctx).items() if v.get("status") == "done"]
        ctx.set_shards_total(len(names))
        prov_now: dict = {}
        if self._pending(ctx, names, prof):
            urls = llm_endpoints(ctx.options, s, ctx.root)
            prov_now = llm_preflight(urls, s, ctx.log)
        else:
            urls = ["http://127.0.0.1:1/v1"]  # nothing to ask: the pool is never used
            ctx.log("every base record has a current sentence; nothing to ask")
        def on_shard(res):
            ctx.record_shard(res["name"], res["sha256"], res["n"])

        try:
            out = context.run_context(ctx.root, endpoints=urls, model_name=s["served_model"], workers=s["threads"],
                                      allow_full=bool(ctx.options.get("allow_full")), shards=names,
                                      max_tokens=s["ctx_max_tokens"], transport=llm.TRANSPORT, provenance=prov_now,
                                      log=ctx.log, on_shard=on_shard)
        except llm.ServiceDown as e:
            raise StageError("service", f"{e}. Check the servers (scripts/serve-model.sh {s['serve_profile']} status) "
                                        f"and rerun the same command (finished sentences are kept)", EXIT_SERVICE)
        except context.ContextRefused as e:
            raise StageError("usage", str(e), EXIT_USAGE)
        tot = out["totals"]
        pv = context.read_provenance(ctx.root)
        ctx.manifest["shard_provenance"] = {context.ctx_name(n): pv.get(context.ctx_name(n)) for n in names}
        ctx.save()
        nums = {"records": tot["records"], "sentences": tot["sentences"], "failed": tot["failed"],
                "failed_share": round(tot["failed"] / tot["records"], 6) if tot["records"] else 0.0,
                "requested_now": tot["requested"], "input_rejected_now": tot["input_rejected"],
                "mean_words": tot["mean_words"], "tokens_in_now": tot["tokens_in"], "tokens_out_now": tot["tokens_out"],
                "seconds_now": tot["seconds"], "endpoints": tot["endpoints"] if prov_now else [],
                "served_model": s["served_model"], "backend": s["backend"], "lock_vllm_version": lock_version(),
                "shard_provenance": ctx.manifest.get("shard_provenance") or {}}
        summary = (f"context sentences ({FORM}): {tot['sentences']} / {tot['records']} base records, {tot['failed']} "
                   f"failed, mean {tot['mean_words']} words")
        return StageResult(numbers=nums, summary=summary,
                           params={"serve_profile": s["serve_profile"], "served_model": s["served_model"],
                                   "threads_per_endpoint": s["threads"], "max_tokens": s["ctx_max_tokens"],
                                   "temperature": prof["params"]["temperature"], "seed": prof["params"]["seed"],
                                   "prompt": prof["prompt"], "prompt_sha256": prof["prompt_sha256"],
                                   "kinds": list(context.BASE_KINDS), "max_words": context.MAX_WORDS,
                                   "allow_full": bool(ctx.options.get("allow_full"))})

    @staticmethod
    def _has_sentences(L, ctx_shard: str) -> bool:
        from ..enrich import context
        return bool(context.read_ctx_shard(L.chunks / f"{ctx_shard}.jsonl.gz"))

    def checks(self, ctx: Context) -> list[Check]:
        from ..enrich import context
        L = ctx.layout
        mismatch = 0
        for name in [k for k, v in self._chunk_shards(ctx).items() if v.get("status") == "done"]:
            keys = {(r["chunk_id"], r["text_sha256"]) for r in context.shard_records(L.chunks / f"{name}.jsonl.gz")}
            have = set(context.read_ctx_shard(L.chunks / f"{context.ctx_name(name)}.jsonl.gz"))
            fp = L.chunks / f"{context.ctx_name(name)}.failed.jsonl"
            failed = {(r["chunk_id"], r["text_sha256"]) for r in
                      (json.loads(x) for x in (fp.read_text(encoding="utf-8").splitlines() if fp.is_file() else [])
                       if x.strip())}
            mismatch += len(keys ^ (have | failed)) + len(have & failed)
        n = ctx.result.numbers
        out = [Check("coverage_id_mismatch", mismatch, 0, "=="),
               Check("failed_share", n["failed_share"], MAX_FAILED_SHARE, "<=")]
        if n["backend"] == "vllm":
            lock = n["lock_vllm_version"]
            bad = sum(1 for name, p in n["shard_provenance"].items()
                      if (p or {}).get("vllm_versions") != [lock] and self._has_sentences(L, name))
            out.append(Check("shards_vllm_version_not_lock", bad, 0, "=="))
        return out


STAGE = CtxStage()
