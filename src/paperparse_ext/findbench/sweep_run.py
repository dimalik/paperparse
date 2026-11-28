"""Running the sweeps (PKG-20261127-186): ``evaluate`` (under the index lock, as the ``sweeps`` stage),
``drive`` (the one command: evaluation rounds + the builds between them) and ``plan`` (order, needs,
estimates, preflight).

**Evaluate** walks the sweeps of the file in order (coordinate-wise: each uses what the earlier ones adopted).
A sweep is skipped when it is final and its currency key (sweep definition, the base configuration it starts
from, the split, the judging mode, ``where``) is unchanged — so a killed run resumes where it stopped; run
lines are reused per (variant, query) by fingerprint. Per sweep: unknown knob → ``blocked``; a dependency not
final → ``pending``; then every arm's prerequisites are checked: CPU artefacts that need no other stage are built
in place (derived vector forms, binary codes, a chunk variant's database, the split), query vectors are embedded
when the model's local server is up, artefacts of another stage (``lex`` / ``chunk`` / ``embed`` / ``ann``
variants) are returned as **build requests**; a selectable arm whose prerequisite is missing leaves the sweep
``pending: needs <what>`` (with the server to start and the command). Hosted comparison arms run only with
``allow_hosted`` (vectors and query vectors under ``max_usd`` ≤ ``HOSTED_CEILING_USD``), else they are listed as
not run. Then every arm runs through ``findbench.run.run_variants`` on all queries (``bench/sweeps/runs``), the
new pools are judged (top 5; top 20 for G150) when a judge endpoint answers (``judge = require``: else pending;
``auto``: else gold-only, labelled ``judged: false``), and ``sweep.select`` / ``sweep.confirm`` decide. A failed
arm is never scored; a failed default arm makes the sweep ``failed`` (retried by the next run).

After the last sweep the sweeps marked ``recheck`` (S-E at the adopted dimension and precision, S-F1) are scored
again under the final state; a different winner is reported (``interaction: winner changed``) and the sweep is
re-run once.

**Drive**: rounds of (evaluate as ``run_stage("sweeps")`` → perform the build requests whose server is up, each
through ``run_stage`` of its own stage) until nothing more can be built. Exit 0: every sweep in scope is final;
5: something waits for a server (the plan names it); 1: an arm, a build or a sweep failed; 2: usage / preflight.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from . import sweep as S

__all__ = ["Services", "evaluate", "drive", "plan", "preflight", "hosted_estimate", "bundle"]

WHERE_RANK = {"L": 0, "Lg": 1, "S": 2}
BYTES_MARGIN = 1 << 30
TEST_SERVICES: dict | None = None   # tests: keyword overrides for ``Services`` inside the stage


# --- services -------------------------------------------------------------------------------------

@dataclass
class Services:
    """What the run may call. ``where`` L: no model at all (cached query vectors, stored vectors); Lg: also a
    small local model; S: every local server that is up. Endpoints given here win over ``serve-model.sh
    status``; ``status_fn(profile)`` replaces that call (tests)."""
    root: Path
    where: str = "S"
    judge: str = "auto"                        # auto | require | off
    judge_endpoints: list | None = None
    judge_transport: Callable | None = None
    embed_endpoints: dict | None = None        # {model_id: [base urls]}
    embed_transport: Callable | None = None
    rerank_endpoints: list | None = None
    rerank_transport: Callable | None = None
    status_fn: Callable | None = None
    allow_hosted: bool = False
    max_usd: float = 0.0
    hosted_transport: Callable | None = None
    ledger: Path | None = None
    log: Callable | None = None
    _budget: object = None
    _status_cache: dict = field(default_factory=dict)

    def say(self, msg: str) -> None:
        if self.log:
            self.log(msg)

    @property
    def models(self) -> bool:
        return self.where != "L"

    def _status(self, profile: str) -> list[dict]:
        """``serve-model.sh <profile> status`` (cached for this run's evaluation round)."""
        if profile not in self._status_cache:
            if self.status_fn is not None:
                self._status_cache[profile] = self.status_fn(profile)
            else:
                from paperparse_ext.corpus.embed import serve_status
                self._status_cache[profile] = serve_status(profile, index=str(self.root))
        return self._status_cache[profile]

    def embed_urls(self, model_id: str) -> list[str]:
        if not self.models:
            return []
        from paperparse_ext.corpus import models
        if self.embed_endpoints and self.embed_endpoints.get(model_id):
            return list(self.embed_endpoints[model_id])
        sp = models.spec(model_id)
        if not sp.local or not sp.serve_profile:
            return []
        return [r.get("url") for r in self._status(sp.serve_profile) if r.get("up") and r.get("url")]

    def reranker(self, model_id: str):
        if not self.models:
            return None, None, "no model is called with --where L"
        from paperparse_ext.corpus.rerank import query_reranker
        return query_reranker(model_id, allow_fallback=False, endpoints=self.rerank_endpoints, index=str(self.root),
                              transport=self.rerank_transport, status_fn=self._status)

    def judge_urls(self) -> list[str]:
        if self.judge == "off" or not self.models:
            return []
        from .judge import QWEN_URL, http_transport
        urls = list(self.judge_endpoints or [])
        if not urls:
            try:
                from paperparse_ext.index.layout import read_config
                from paperparse_ext.index.stage_enrich import llm_params
                prof = llm_params(read_config(self.root)).get("serve_profile")
                urls = [r["url"] for r in self._status(prof) if r.get("up") and r.get("url")] if prof else []
            except Exception:  # noqa: BLE001 - no llm profile configured: the laptop's default
                urls = []
            urls = urls or [QWEN_URL]
        urls = [u.rstrip("/") + ("" if u.rstrip("/").endswith("/chat/completions") else "/chat/completions")
                for u in urls]
        send = self.judge_transport
        up = []
        for u in urls:
            try:
                if send is not None:
                    send({"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1})
                else:
                    http_transport({"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}, u,
                                   timeout=30)
                up.append(u)
            except OSError:
                continue
        return up

    def budget(self):
        if self._budget is None:
            from paperparse_ext.corpus.spend import Budget
            self._budget = Budget(self.ledger, scope="bulk", command_cap=float(self.max_usd or 0.0))
        return self._budget


# --- the base configuration ------------------------------------------------------------------------

def base_variant(root: Path, store, state: dict) -> tuple[dict, dict]:
    """``(variant, inventory)``: the ladder's published choices (``bench/ladder.json``) with every value the
    sweeps adopted so far applied."""
    from . import ladder
    inv = ladder.inventory(root, store)
    inv["sweeps"] = None  # the adopted values are applied below, knob by knob
    lstate = ladder.load_state(root)
    b = ladder._base({"chosen": lstate.get("chosen") or {}}, inv)
    v = ladder._from_base(b, "base", None)
    vals = ((state.get("adopted") or {}).get("values") or {})
    if vals:
        pseudo = {"id": "S-BASE", "params": {p: [x] for p, x in vals.items()}, "default": dict(vals), "base": {}}
        nv, why = S.make_variant(pseudo, {"name": "base", "values": dict(vals)}, v, _native(inv))
        if nv is not None:
            v = nv
    extra = (state.get("adopted") or {}).get("params") or {}
    if extra:
        v["params"] = {**(v.get("params") or {}), **{k: x for k, x in extra.items() if k not in (v.get("params") or {})}}
    return v, inv


def _native(inv: dict) -> dict:
    return {mid: (a.get("dim") or a.get("native_dim")) for mid, a in (inv.get("arms") or {}).items()}


# --- prerequisites ---------------------------------------------------------------------------------

@dataclass
class Need:
    what: str                     # human-readable
    server: str | None = None     # a serve profile to start
    command: str | None = None    # the command that builds it (operator text)
    build: dict | None = None     # a build request for ``drive``
    hosted: bool = False
    fatal: bool = False           # a configuration problem (blocked)


def _set_name(v: dict, *, form: bool = True) -> str:
    from paperparse_ext.index.stage_embed import vector_dir_name
    return vector_dir_name(v["embedder"], (v.get("text_form") or "hdr") if form else "hdr", v.get("chunk_variant"))


def _qvec_missing(root: Path, model_id: str, template: str | None, texts: Sequence[str]) -> int:
    from .ladder import QVECS_DIR
    from .run import QvecCache
    cache = QvecCache(Path(root) / QVECS_DIR)
    idx, _ = cache.load(model_id)
    return sum(1 for t in texts if cache.key_for(model_id, t, template) not in idx)


def prerequisites(root: Path, v: dict, services: Services, texts: Sequence[str], *, sweep_where: str,
                  build_now: bool = True) -> list[Need]:
    """What ``v`` lacks; CPU artefacts that need no other stage are built here (``build_now``)."""
    from paperparse_ext.corpus import models

    from . import sweep_index as SI
    root = Path(root)
    needs: list[Need] = []
    idx = shlex_index(root)
    if v.get("db") and (not (root / f"corpus.{v['db']}.sqlite").is_file() or not _lex_current(root, v["db"])):
        needs.append(Need(f"lexical variant corpus.{v['db']}.sqlite", None,
                          f"paperparse-index run lex --variant {v['db']} --index {idx}",
                          {"kind": "lex", "name": v["db"], "tokenizer": _tokenizer_of(v["db"]), "where": sweep_where}))
    cv = v.get("chunk_variant")
    if cv:
        if SI._chunk_key(root, cv) is None:
            mt, ov = _chunk_params(cv)
            needs.append(Need(f"chunk variant chunks.{cv}/", None,
                              f"paperparse-index run chunk --variant {cv} --index {idx}",
                              {"kind": "chunk", "name": cv, "max_tokens": mt, "overlap": ov, "where": sweep_where}))
        elif build_now:
            SI.ensure_chunk_db(root, cv, log=services.log)
    if v.get("embedder"):
        mid = v["embedder"]
        sp = models.spec(mid)
        base_set = _set_name(v)
        if not (root / "vectors" / base_set / "meta.json").is_file():
            if sp.local:
                prof = sp.serve_profile
                cmd = (f"paperparse-index run embed --model {mid}" + (f" --variant {cv}" if cv else "")
                       + (f" --text-form {v.get('text_form')}" if (v.get("text_form") or "hdr") != "hdr" else "")
                       + f" --index {idx}")
                up = bool(services.embed_urls(mid))
                form = v.get("text_form") or "hdr"
                if form == "hdr_llm":  # needs the ctx stage's sentences first (embed would fall back to hdr)
                    cmd = f"paperparse-index run ctx --index {idx}; " + cmd
                needs.append(Need(f"vector set vectors/{base_set}/", prof, cmd,
                                  {"kind": "embed", "model": mid, "variant": cv, "text_form": form,
                                   "server": prof, "up": up, "where": sweep_where} if form != "hdr_llm" else None))
            else:
                needs.append(Need(f"hosted vector set vectors/{base_set}/ (paid)", None,
                                  f"paperparse-index run embed --model {mid} --max-usd X --index {idx}",
                                  {"kind": "embed_hosted", "model": mid, "where": "S"}, hosted=True))
            return needs
        vf = v.get("vector_form") or {}
        if (vf.get("dims") or vf.get("dtype") == "int8") and build_now:
            SI.derive_vectors(root, base_set, dims=vf.get("dims"), int8=vf.get("dtype") == "int8")
        if v.get("first_stage") == "binary" and build_now:
            from .run import vector_set_of
            SI.ensure_binary(root, vector_set_of(v), log=services.log)
        miss = _qvec_missing(root, mid, v.get("query_template"), texts)
        if miss:
            from paperparse_ext.corpus.spend import CapExceeded

            from .ladder import embed_qvecs
            if sp.local:
                urls = services.embed_urls(mid)
                err = None
                if urls and build_now:
                    try:
                        embed_qvecs(root, mid, [{"query": t} for t in texts], endpoints=urls, index=str(root),
                                    transport=services.embed_transport, log=services.log,
                                    template=v.get("query_template"))
                    except (OSError, LookupError, ValueError) as e:  # the server answered badly: wait, named
                        err = f"{type(e).__name__}: {e}"
                if not (urls and build_now) or err:
                    needs.append(Need(f"{miss} query vectors of {mid} (template {v.get('query_template') or 'default'})"
                                      + (f" — {err}" if err else ""), sp.serve_profile,
                                      f"scripts/serve-model.sh {sp.serve_profile} start"))
            elif services.allow_hosted and build_now:
                try:
                    embed_qvecs(root, mid, [{"query": t} for t in texts], allow_hosted=True,
                                budget=services.budget(), transport=services.hosted_transport, log=services.log)
                except (CapExceeded, OSError, LookupError, ValueError) as e:
                    needs.append(Need(f"hosted query vectors of {mid} stopped ({type(e).__name__}: {e})", None, None,
                                      hosted=True))
            else:
                needs.append(Need(f"{miss} hosted query vectors of {mid} (paid: --allow-hosted --max-usd)", None,
                                  None, hosted=True))
    rr = v.get("rerank")
    if rr:
        r, src, why = services.reranker(rr["model"])
        if r is None or src != "local":
            needs.append(Need(f"local reranker {rr['model']} ({why})", rr.get("endpoint_profile"),
                              f"scripts/serve-model.sh {rr.get('endpoint_profile')} start"))
    return needs  # a missing card profile fails the arm in the runner (named in its reason), never scored


def _lex_current(root: Path, name: str) -> bool:
    try:
        from paperparse_ext.index.layout import Layout, read_config
        from paperparse_ext.index.stages import stage_current
        return stage_current(Layout(root), read_config(root), f"lex.{name}")[0]
    except Exception:  # noqa: BLE001 - no manifest / config: not current
        return False


def _tokenizer_of(name: str) -> str:
    from paperparse_ext.corpus.ftsplan import TOKENIZERS
    for t in TOKENIZERS:
        if S.lex_variant_name(t) == name:
            return t
    raise ValueError(f"no tokenizer for lexical variant {name!r}")


def _chunk_params(name: str) -> tuple[int, float]:
    a, _, b = name[1:].partition("-o")
    return int(a), int(b) / 100.0


def shlex_index(root: Path) -> str:
    import shlex
    return shlex.quote(str(root))


# --- one sweep ------------------------------------------------------------------------------------

def _currency(sweep: dict, base: dict, ref: dict, split_sha, judge: str, extra=None) -> str:
    return hashlib.sha256(S._canon({"sweep": S.sweep_sha256(sweep), "base": base, "ref": ref, "split": split_sha,
                                    "judge": judge, "extra": extra}).encode()).hexdigest()


def _status(state: dict, sid: str) -> str | None:
    return ((state.get("sweeps") or {}).get(sid) or {}).get("status")


def _rebuild_adopted(cfg: dict, state: dict) -> None:
    """The adopted values, rebuilt in sweep order from every sweep's own adoption (never only appended)."""
    vals: dict = {}
    params: dict = {}
    for s in cfg["sweeps"]:
        st = (state["sweeps"].get(s["id"]) or {})
        if st.get("status") == "adopted":
            vals.update(st.get("adopted_values") or {})
            params.update(st.get("adopted_params") or {})
    state["adopted"] = {"values": vals, "params": {**S.adopted_params(vals), **params},
                        "variant": S.adopted_variant(vals)}


class _Ctx:
    def __init__(self, root, store, queries, info, links, services, state, cfg, split_doc):
        self.root, self.store, self.queries, self.info, self.links = Path(root), store, queries, info, links
        self.services, self.state, self.cfg, self.split = services, state, cfg, split_doc
        self.texts = sorted({q["query"] for q in queries if q.get("query")})
        self.builds: list[dict] = []
        self.runs_dir = self.root / S.RUNS_DIR


def _embedders(ctx: _Ctx, variants):
    from .ladder import QVECS_DIR
    from .run import CachedEmbedder, QvecCache
    cache = QvecCache(ctx.root / QVECS_DIR)
    return {v["name"]: (CachedEmbedder(cache, v["embedder"], dims=(v.get("vector_form") or {}).get("dims"),
                                       template=v.get("query_template")), "")
            for v in variants if v.get("embedder")}


def _rerankers(ctx: _Ctx, variants):
    out, made = {}, {}
    for v in variants:
        rr = v.get("rerank")
        if rr:
            if rr["model"] not in made:
                made[rr["model"]] = ctx.services.reranker(rr["model"])
            out[v["name"]] = made[rr["model"]]
    return out


def _judge(ctx: _Ctx, names: Sequence[str]) -> tuple[str, dict | None]:
    """``(mode, note)``: ``judged`` (pools of ``names`` graded), ``gold`` (no endpoint, auto), ``pending``."""
    if ctx.services.judge == "off":
        return "gold", None
    urls = ctx.services.judge_urls()
    if not urls:
        return ("pending", None) if ctx.services.judge == "require" else ("gold", None)
    from paperparse_ext.index.stage_bench import refresh_manifest

    from .judge import build_pool, judge_pool
    from .run import open_space_stores
    tmp = ctx.runs_dir / ".pool"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("*.jsonl"):
        f.unlink()
    for n in names:  # only this sweep's arms
        src = ctx.runs_dir / f"{n}.jsonl"
        if src.is_file():
            shutil.copyfile(src, tmp / src.name)
    depths = {q["qid"]: 20 for q in ctx.queries if "core" in (q.get("_sets") or [])}
    pool = build_pool(tmp, ctx.queries, depth=5, depths=depths, judgments=ctx.root / "bench" / "judgments.jsonl")
    shutil.rmtree(tmp, ignore_errors=True)
    stores = open_space_stores(ctx.root, {r["space"] for r in pool if r.get("space")})
    try:
        res = judge_pool(pool, ctx.store, ctx.root / "bench" / "judgments.jsonl", max_pairs=10 ** 9, endpoints=urls,
                         transport=ctx.services.judge_transport, log=ctx.services.log, stores=stores)
    finally:
        for st in stores.values():
            st.close()
    refresh_manifest(ctx.root)
    return "judged", {"pool": len(pool), **{k: res.get(k) for k in ("judged", "errors")}}


def _evidence(ctx: _Ctx, names: Sequence[str], judged_mode: str):
    from .gates import Evidence
    from .judge import load_all_judgments, load_runs
    runs = {k: v for k, v in load_runs(ctx.runs_dir).items() if k in set(names)}
    judged = load_all_judgments(ctx.root / "bench") if judged_mode == "judged" else {}
    ev = Evidence.load(ctx.root, ctx.queries, judged=judged, links=ctx.links, store=ctx.store, runs=runs,
                       info=ctx.info, meta_path=ctx.runs_dir / "run-meta.json")
    if judged_mode != "judged":
        ev.coverage = None  # gold-only metrics (labelled judged: false); no judged pool is assumed
    return ev, runs


def _ref_agree(ev, runs: dict, ref: str, arms: Sequence[str], k: int = 50) -> None:
    from .metrics import recall_at
    rl = runs.get(ref) or {}
    for a in arms:
        for qid, line in (runs.get(a) or {}).items():
            r = rl.get(qid)
            if r is None or qid not in (ev.scored.get(a) or {}):
                continue
            truth = list(dict.fromkeys(r.get("pool") or []))[:k]
            ev.scored[a][qid]["ref_agree@50"] = recall_at(line.get("pool") or [], truth, k) if truth else None


def _finish(ctx, sweep, rec: dict, sel: dict | None, adoption: dict | None, arms, judged_mode) -> dict:
    rec.update(selection=sel, adoption=adoption, judged=judged_mode == "judged")
    if adoption is None:
        return rec
    rec["status"] = adoption["status"]
    rec["why"] = adoption.get("why")
    if adoption["status"] == "adopted":
        w = next(a for a in arms if a["name"] == sel["winner"])
        rec["adopted_values"] = {p: w["values"][p] for p in sweep["params"]}
        rec["adopted_arm"] = w["name"]
    else:
        rec.pop("adopted_values", None)
        rec.pop("adopted_arm", None)
    return rec


def _eval_search(ctx: _Ctx, sweep: dict, base: dict, inv: dict, *, fix=None) -> dict:
    """One search / index sweep (see the module notes)."""
    from .run import run_variants
    rec: dict = {"arms": [], "not_applicable": {}, "not_run": {}}
    if (sweep.get("requires") or {}).get("rerank") and not base.get("rerank"):
        return {**rec, "status": "default kept", "why": "no reranker is adopted (S-R): nothing to tune here"}
    arms = S.expand(sweep, ctx.state, fix=fix, base=base)
    if fix:
        arms = [a for a in arms if not a.get("comparison")]
    variants, kept = [], []
    pend: list[Need] = []
    same: dict = {}
    for a in arms:
        v, why = S.make_variant(sweep, a, base, _native(inv))
        if v is None:
            if a.get("default"):
                return {**rec, "status": "blocked", "why": f"default arm: {why}"}
            rec["not_applicable"][a["name"]] = why
            continue
        vk = S._canon({k: x for k, x in v.items() if k != "name"})
        if vk in same:  # e.g. 1 024 dimensions of a 1 024-wide arm = its native width
            rec["not_applicable"][a["name"]] = f"the same variant as {same[vk]}"
            continue
        same[vk] = a["name"]
        a["variant"] = v
        needs = prerequisites(ctx.root, v, ctx.services, ctx.texts, sweep_where=sweep["where"])
        hosted_only = all(n.hosted for n in needs)
        if needs and (not a["selectable"] and hosted_only):
            rec["not_run"][a["name"]] = "; ".join(n.what for n in needs)
            continue
        if needs:
            pend += needs
            continue
        variants.append(v)
        kept.append(a)
    if pend:
        for n in pend:
            if n.build:
                ctx.builds.append({**n.build, "sweep": sweep["id"]})
        servers = sorted({n.server for n in pend if n.server})
        return {**rec, "status": "pending", "why": "needs " + "; ".join(dict.fromkeys(n.what for n in pend)),
                "servers": servers, "commands": list(dict.fromkeys(n.command for n in pend if n.command))}
    rec["arms"] = [a["name"] for a in kept]
    from .run import open_space_stores
    spaces = {v["db"] if v.get("db") else f"chunk:{v['chunk_variant']}" for v in variants
              if v.get("db") or v.get("chunk_variant")}
    stores = open_space_stores(ctx.root, spaces)
    try:
        meta = run_variants(ctx.store, ctx.queries, variants, ctx.runs_dir, embedders=_embedders(ctx, variants),
                            rerankers=_rerankers(ctx, variants), stores=stores, log=ctx.services.log)
    finally:
        for st in stores.values():
            st.close()
    rec["arm_status"] = {k: {"status": m.get("status"), "reason": m.get("reason")} for k, m in meta.items()}
    dflt = next(a for a in kept if a.get("default"))
    if (meta.get(dflt["name"]) or {}).get("status") != "ok":
        return {**rec, "status": "failed", "why": f"default arm {dflt['name']}: {(meta.get(dflt['name']) or {}).get('reason')}"}
    jm, jn = _judge(ctx, [a["name"] for a in kept])
    if jm == "pending":
        return {**rec, "status": "pending", "why": "needs the judge (llm server) for the added arms' pools",
                "servers": ["llm"]}
    rec["judge"] = jn
    ev, runs = _evidence(ctx, [a["name"] for a in kept], jm)
    if sweep.get("reference"):
        ref = next((a["name"] for a in kept if a.get("reference")), None)
        if ref:
            _ref_agree(ev, runs, ref, [a["name"] for a in kept])
    sel = S.select(sweep, ev, kept)
    adoption = S.confirm(sweep, sel, ev)
    for a in kept:
        a.pop("variant", None)
    return _finish(ctx, sweep, rec, sel, adoption, kept, jm)


def _eval_first_stage(ctx: _Ctx, sweep: dict, base: dict, inv: dict) -> dict:
    """S-N: the ``ann`` recall table over the sweep's grid on the adopted arm's vector set."""
    from . import sweep_index as SI
    arm = base.get("embedder") or (((ctx.state.get("adopted") or {}).get("values") or {}).get("embedder"))
    if not arm:
        return {"status": "pending", "why": "needs an adopted dense arm (S-E) for its vector set"}
    vset = _set_name({"embedder": arm, "text_form": base.get("text_form")})
    grid = _ann_grid(sweep)
    types = list(sweep["params"].get("ann.type") or ["hnsw"])
    rows = SI.ann_table(ctx.root, vset)
    want = _grid_rows_present(rows, grid, types)
    if not want:
        ctx.builds.append({"kind": "ann", "model": arm, "grid": grid, "types": types,
                           "text_form": base.get("text_form") or "hdr", "where": sweep["where"], "sweep": sweep["id"]})
        return {"status": "pending", "why": f"needs the ann recall table of vectors/{vset} over the sweep's grid",
                "commands": [f"paperparse-index run ann --model {arm} --types {','.join(types)} --index "
                             f"{shlex_index(ctx.root)} (index.json ann_grid = the sweep's grid)"]}
    floors = sweep.get("floors") or {"recall_at_100": 0.95, "recall_at_10": 0.97}
    order = {t: i for i, t in enumerate(types)}
    table = []
    for i, r in enumerate(rows):
        if r.get("type") not in types:
            continue
        ok = all((r.get(k) or 0) >= v for k, v in floors.items())
        table.append({**{k: r.get(k) for k in ("type", "key", "ef_search", "nprobe", "rescore", "recall_at_10",
                                               "recall_at_100", "p95_ms", "rank_ms", "open_ms")},
                      "meets_floor": ok, "_i": i})
    passing = [r for r in table if r["meets_floor"]]
    dflt = sweep["default"]
    rec = {"arms": [f"{r['type']}/{r['key']}/ef{r.get('ef_search')}/np{r.get('nprobe')}/rs{r.get('rescore')}"
                    for r in table], "table": table, "vector_set": vset}
    if not passing:
        return {**rec, "status": "default kept", "why": f"no first-stage combination meets the floors {floors}",
                "selection": {"rule": "first_stage", "status": "default"}, "adoption": None}

    def cost(r):
        return r.get("rank_ms") if r.get("rank_ms") is not None else r.get("p95_ms") or 0.0
    low = min(cost(r) for r in passing)
    tied = sorted((r for r in passing if cost(r) <= low * S.P95_TIE + 1e-9), key=lambda r: (order.get(r["type"], 99),
                                                                                         r["_i"]))
    w = tied[0]
    for r in table:
        r.pop("_i", None)
    vals = {"ann.type": w["type"]}
    params = {"first_stage": w["type"], "ann_key": w["key"]}
    if w.get("ef_search") is not None:
        params["ef_search"] = w["ef_search"]
    if w.get("nprobe") is not None:
        params["nprobe"] = w["nprobe"]
    if w.get("rescore") is not None:
        params["rescore"] = w["rescore"]
    is_default = w["type"] == dflt.get("ann.type", "hnsw") and all(
        str(dflt.get(f"ann.{w['type']}.{k}")) in w["key"] for k in ("M", "efConstruction", "nlist", "m")
        if f"ann.{w['type']}.{k}" in dflt)
    sel = {"rule": "first_stage", "status": "selected", "winner": f"{w['type']}/{w['key']}", "metric": "recall",
           "why": f"meets {floors} with the lowest p95 (+ open cost unless resident): {cost(w):.2f} ms"}
    rec.update(status="adopted", why=sel["why"] + ("; equals the default build" if is_default else ""),
               selection=sel, adoption={"status": "adopted", "confirmation": "advisory (non-inferiority choice: "
                                                                            "recall against exact search)"},
               adopted_values=vals, adopted_params=params, adopted_arm=sel["winner"])
    return rec


def _ann_grid(sweep: dict) -> dict:
    p = sweep["params"]
    g: dict = {}
    for k, vals in p.items():
        parts = k.split(".")
        if len(parts) == 3:
            g.setdefault(parts[1], {})[parts[2]] = list(vals)
        elif k == "ann.rescore":
            g["rescore"] = list(vals)
    return g


def _grid_rows_present(rows, grid, types) -> bool:
    if not rows:
        return False
    have = {r.get("type") for r in rows}
    return all(t in have for t in types)


def _eval_graph(ctx: _Ctx, sweep: dict, base: dict, inv: dict) -> dict:
    """S-X: candidates = the base arm's ranked papers (top ``graph.seeds`` as seeds) + their expansion, cut at
    100; Recall@100 of the relevant papers (gold + judged 2) and precision@20 per query."""
    from . import sweep_index as SI
    from .gates import Evidence
    from .metrics import recall_at
    from .run import run_variants
    try:
        g = SI.GraphAdapter(ctx.root)
    except Exception as e:  # noqa: BLE001 - no catalog / graph: the sweep waits for refs
        return {"status": "pending", "why": f"needs the citation graph ({type(e).__name__}: {e})"}
    try:
        bv = dict(base, name=f"{sweep['id']}:base", target_from_query=True)
        needs = prerequisites(ctx.root, bv, ctx.services, ctx.texts, sweep_where=sweep["where"])
        if needs:
            return {"status": "pending", "why": "needs " + "; ".join(n.what for n in needs)}
        meta = run_variants(ctx.store, ctx.queries, [bv], ctx.runs_dir, embedders=_embedders(ctx, [bv]),
                            log=ctx.services.log)
        if (meta.get(bv["name"]) or {}).get("status") != "ok":
            return {"status": "failed", "why": f"base arm: {(meta.get(bv['name']) or {}).get('reason')}"}
        from .judge import load_all_judgments, load_runs
        lines = load_runs(ctx.runs_dir).get(bv["name"]) or {}
        judged = load_all_judgments(ctx.root / "bench")
        arms = S.expand(sweep, ctx.state, base=base)
        scored: dict = {}
        for a in arms:
            val = a["values"]
            sc = scored.setdefault(a["name"], {})
            for qid, line in lines.items():
                if line.get("target") != "paper":
                    continue
                q = next((x for x in ctx.queries if x["qid"] == qid), None)
                if q is None:
                    continue
                ranked = [u for u in line.get("pool") or []]
                rel = set((q.get("gold") or {}).get("paper_ids") or [])
                for cid, gr in (judged.get(qid) or {}).items():
                    if int(gr) >= 2:
                        hit = next((h for h in line["hits"] if h.get("chunk_id") == cid), None)
                        if hit:
                            rel.add(hit.get("paper_id"))
                ex = set(((q.get("exclude") or {}).get("paper_ids") or [])) | set(
                    ((q.get("exclude") or {}).get("citing_paper_ids") or []))
                if val.get("graph.enabled", True):
                    seeds = ranked[: int(val.get("graph.seeds", 10))]
                    more = g.expand(seeds, hops=int(val.get("graph.hops", 1)), per_seed=int(val.get("graph.per_seed", 50)),
                                    damping=float(val.get("graph.damping", 1.0)),
                                    hub_percentile=float(val.get("graph.hub_percentile", 99.9)), k=100)
                    cand = list(dict.fromkeys(seeds + [p for p in more if p not in ex] + ranked))[:100]
                else:
                    cand = ranked[:100]
                if not rel:
                    continue
                sc[qid] = {"graph_recall@100": recall_at(cand, rel, 100),
                           "graph_precision@20": sum(1 for p in cand[:20] if p in rel) / 20.0}
    finally:
        g.close()
    from .metrics import unit_components
    units = unit_components(ctx.queries, ctx.links)
    from .report import _split
    split, su = _split(ctx.root)
    if su:
        units.update({k: u for k, u in su.items() if k in units})
    ev = Evidence(scored=scored, qmap={q["qid"]: q for q in ctx.queries}, units=units,
                  counts={k: v["counts"] for k, v in ctx.info["sets"].items()}, ops={}, split=split,
                  held_only={k for k, v in (ctx.info.get("sets") or {}).items() if v.get("held_out_only")} | {"qs-u"})
    sel = S.select(sweep, ev, arms)
    adoption = S.confirm(sweep, sel, ev)
    return _finish(ctx, sweep, {"arms": [a["name"] for a in arms]}, sel, adoption, arms, "gold")


def _eval_check(ctx: _Ctx, sweep: dict) -> dict:
    """S-J: the judge's agreement with the human sheet (``bench/audit.json``: kappa ≥ ``threshold``)."""
    p = ctx.root / "bench" / "audit.json"
    if not p.is_file():
        return {"status": "pending", "why": "needs the audit sheets applied (paperparse-findbench audit-apply)"}
    a = json.loads(p.read_text(encoding="utf-8"))
    k = a.get("kappa")
    thr = float(sweep.get("threshold", 0.6))
    ok = k is not None and float(k) >= thr
    return {"status": "checked", "why": f"kappa {k} {'≥' if ok else '<'} {thr}", "kappa": k, "passed": ok}


def evaluate(root: Path, store, cfg: dict, services: Services, *, only: Sequence[str] | None = None,
             queries=None, info=None, links=None, recheck: bool = True) -> dict:
    """Evaluate the sweeps (module notes); returns ``{sweeps: {id: record}, builds: [...], state}``."""
    from . import split as SP
    from .ladder import load_bench
    root = Path(root)
    if queries is None or info is None:
        q2, i2 = load_bench(root)
        queries = q2 if queries is None else queries
        info = i2 if info is None else info
    if links is None:
        from .gates import _links
        links, w = _links(root)
        if w:
            services.say(f"warning: {w}")
    split_doc = SP.build(root, links=links, queries=queries, info=info)
    state = S.load_state(root)
    state["sweeps_sha256"] = cfg.get("sha256")
    state["split_sha256"] = split_doc["sha256"]
    ctx = _Ctx(root, store, queries, info, links, services, state, cfg, split_doc)
    wr = WHERE_RANK[services.where]
    scope = [s for s in cfg["sweeps"] if (not only or s["id"] in only)]
    for sweep in cfg["sweeps"]:
        sid = sweep["id"]
        if sweep not in scope:
            continue
        old = state["sweeps"].get(sid) or {}
        if WHERE_RANK[sweep["where"]] > wr:
            if old.get("status") not in S.FINAL:
                state["sweeps"][sid] = {**old, "status": "pending",
                                        "why": f"runs where {sweep['where']} (this run: --where {services.where})",
                                        "servers": []}
            continue
        bad = S.unknown_knobs(sweep)
        if bad:
            state["sweeps"][sid] = {"status": "blocked", "why": f"knob missing {', '.join(bad)}"}
            S.save_state(root, state)
            continue
        deps = [d for d in sweep["depends_on"] if _status(state, d) not in S.FINAL]
        if deps:
            state["sweeps"][sid] = {**old, "status": "pending", "why": f"needs {', '.join(deps)} first"}
            continue
        base, inv = base_variant(root, store, state)
        key = _currency(sweep, base, S.reference_values(sweep, state, base), split_doc["sha256"], services.judge)
        if old.get("key") == key and old.get("status") in S.FINAL:
            services.say(f"{sid}: {old['status']} (current; not re-run)")
            continue
        services.say(f"{sid}: {sweep['title']}")
        rec = _run_one(ctx, sweep, base, inv)
        rec["key"] = key
        rec["title"] = sweep["title"]
        rec["sweep_sha256"] = S.sweep_sha256(sweep)
        rec.setdefault("judged", False)
        state["sweeps"][sid] = rec
        _rebuild_adopted(cfg, state)
        S.save_state(root, state)
        services.say(f"{sid}: {rec['status']} — {rec.get('why')}")
    if recheck and not only:
        _recheck(ctx)
    _rebuild_adopted(cfg, state)
    S.save_state(root, state)
    return {"sweeps": state["sweeps"], "builds": ctx.builds, "state": state, "split": {
        k: split_doc.get(k) for k in ("sha256", "counts", "components", "largest_component_share")}}


def _run_one(ctx: _Ctx, sweep: dict, base: dict, inv: dict) -> dict:
    kind, rule = sweep["kind"], sweep.get("rule", "gain")
    if kind == "check":
        return _eval_check(ctx, sweep)
    if rule == "first_stage":
        return _eval_first_stage(ctx, sweep, base, inv)
    if rule == "graph":
        return _eval_graph(ctx, sweep, base, inv)
    rec = _eval_search(ctx, sweep, base, inv)
    passes = int(sweep.get("passes", 1))
    if passes > 1 and rec.get("status") in S.FINAL:
        ctx.state["sweeps"][sweep["id"]] = rec
        _rebuild_adopted(ctx.cfg, ctx.state)
        base2, inv2 = base_variant(ctx.root, ctx.store, ctx.state)
        rec2 = _eval_search(ctx, sweep, base2, inv2)
        rec2["passes"] = [{k: rec.get(k) for k in ("status", "adopted_arm", "why")}]
        if rec2.get("status") not in S.FINAL:  # the second pass cannot run now: keep the first
            rec["second_pass"] = rec2.get("why")
            return rec
        if rec.get("status") == "adopted" and rec2.get("status") != "adopted":
            rec2.update(status="adopted", adopted_values=rec.get("adopted_values"), adopted_arm=rec.get("adopted_arm"),
                        why=f"pass 1: {rec.get('why')}; pass 2: {rec2.get('why')}")
        return rec2
    return rec


def _recheck(ctx: _Ctx) -> None:
    """Rule 6: the ``recheck`` sweeps scored again under the final state once every sweep is final."""
    st = ctx.state
    if st.get("recheck_done") or any(_status(st, s["id"]) not in S.FINAL for s in ctx.cfg["sweeps"]):
        return
    out = {}
    for sweep in [s for s in ctx.cfg["sweeps"] if s.get("recheck")]:
        sid = sweep["id"]
        prev = st["sweeps"].get(sid) or {}
        fix = {p: ((st.get("adopted") or {}).get("values") or {}).get(p, sweep["default"][p])
               for p in (sweep.get("recheck_fix") or [])}
        base, inv = base_variant(ctx.root, ctx.store, st)
        rec = _eval_search(ctx, sweep, base, inv, fix=fix or None)
        if rec.get("status") not in S.FINAL:
            out[sid] = {"status": "not run", "why": rec.get("why")}
            continue
        before = (prev.get("adopted_values") or S.reference_values(sweep, {"adopted": {"values": {}}}, base))
        after = rec.get("adopted_values") or S.reference_values(sweep, st, base)
        changed = S._canon(before) != S._canon(after) and rec.get("status") == "adopted"
        out[sid] = {"winner_before": before, "winner_after": after, "interaction": "winner changed" if changed
                    else "same winner"}
        if changed:
            rerun = _eval_search(ctx, sweep, base, inv)
            rerun["interaction"] = "winner changed (re-run once under the final state)"
            rerun["key"] = prev.get("key")
            rerun["title"] = sweep["title"]
            st["sweeps"][sid] = rerun
            _rebuild_adopted(ctx.cfg, st)
    st["recheck"] = out
    st["recheck_done"] = True


# --- builds (drive) --------------------------------------------------------------------------------

def perform_build(root: Path, b: dict, services: Services) -> str:
    """Run one build request; returns a short note. ``BuildRefused`` / ``StageError`` reach the caller."""
    from . import sweep_index as SI
    k = b["kind"]
    if k == "lex":
        r = SI.lex_variant(root, b["name"], b["tokenizer"])
    elif k == "chunk":
        r = SI.chunk_variant(root, b["name"], b["max_tokens"], b["overlap"])
    elif k == "embed":
        r = SI.chunk_vectors(root, b["model"], b.get("variant"), endpoints=services.embed_urls(b["model"]) or None,
                             text_form=b.get("text_form") or "hdr")
    elif k == "ann":
        r = SI.ann_grid(root, b["model"], b["grid"], types=b.get("types"), text_form=b.get("text_form") or "hdr")
        r = {"vector_set": r["vector_set"], "rows": len(r["rows"])}
    elif k == "embed_hosted":
        from paperparse_ext.index.layout import Layout
        from paperparse_ext.index.stages import run_stage
        code, _ = run_stage(Layout(root), "embed", options={"model": b["model"], "max_usd": services.max_usd})
        r = {"exit": code}
    else:
        raise ValueError(f"unknown build {k!r}")
    return f"{k} {b.get('name') or b.get('model')}: {r}"


def _build_runnable(b: dict, services: Services) -> tuple[bool, str]:
    if WHERE_RANK[b.get("where") or "S"] > WHERE_RANK[services.where]:
        return False, f"runs where {b.get('where')}"
    if b["kind"] == "embed" and not services.embed_urls(b["model"]):
        from paperparse_ext.corpus import models
        return False, f"needs scripts/serve-model.sh {models.spec(b['model']).serve_profile} start"
    if b["kind"] == "embed_hosted" and not services.allow_hosted:
        return False, "hosted (paid): --allow-hosted --max-usd X"
    return True, ""


def drive(root: Path, *, sweeps_file: Path | None = None, only=None, where: str = "S", judge: str = "auto",
          judge_endpoints=None, allow_hosted: bool = False, max_usd: float = 0.0, rounds: int = 8,
          log: Callable | None = None, check_preflight: bool = True) -> tuple[int, dict]:
    """The one command (module notes). Returns ``(exit code, summary)``."""
    from paperparse_ext.index.layout import Layout, repo_root
    from paperparse_ext.index.stages import StageError, run_stage
    root = Path(root)
    say = log or (lambda m: None)
    sweeps_file = Path(sweeps_file or (repo_root() / S.DEFAULT_FILE))
    try:
        cfg = S.load(sweeps_file)
    except S.SweepError as e:
        return S.EXIT_USAGE, {"error": {"code": "usage", "message": str(e)}}
    if allow_hosted and not (0 < max_usd <= S.HOSTED_CEILING_USD):
        return S.EXIT_USAGE, {"error": {"code": "usage", "message": f"--allow-hosted needs 0 < --max-usd ≤ "
                                                                    f"{S.HOSTED_CEILING_USD:g}"}}
    if check_preflight:
        pf = preflight(root, cfg, where=where, allow_hosted=allow_hosted, max_usd=max_usd, only=only)
        for w in pf["warnings"]:
            say(f"preflight warning: {w}")
        if pf["errors"]:
            return S.EXIT_USAGE, {"error": {"code": "preflight", "message": "; ".join(pf["errors"])}, "preflight": pf}
    opts = {"file": str(sweeps_file), "only": list(only) if only else None, "where": where, "judge": judge,
            "endpoint": list(judge_endpoints) if judge_endpoints else None, "allow_hosted": bool(allow_hosted),
            "max_usd": float(max_usd) if allow_hosted else None}
    services = Services(root, **{**dict(where=where, allow_hosted=allow_hosted, max_usd=max_usd, log=say),
                                 **(TEST_SERVICES or {})})
    built, refused, failed_builds = [], [], []
    rep: dict = {}
    for _ in range(max(1, rounds)):
        try:
            code, rep = run_stage(Layout(root), "sweeps", redo=True, options=opts)
        except StageError as e:
            return e.exit_code, {"error": {"code": e.code, "message": str(e)}}
        builds = ((rep.get("numbers") or {}).get("builds") or [])
        did = False
        seen = set()
        for b in builds:
            bk = S._canon({k: v for k, v in b.items() if k != "sweep"})
            if bk in seen:
                continue
            seen.add(bk)
            ok, why = _build_runnable(b, services)
            if not ok:
                refused.append({"build": b, "why": why})
                continue
            try:
                note = perform_build(root, b, services)
                built.append(note)
                say(f"built: {note}")
                did = True
            except Exception as e:  # noqa: BLE001 - a failed build is reported, the run continues
                failed_builds.append({"build": b, "error": f"{type(e).__name__}: {e}"})
                say(f"build failed: {b['kind']} {b.get('name') or b.get('model')}: {e}")
        if not did:
            break
    state = S.load_state(root)
    scope = [s["id"] for s in cfg["sweeps"] if not only or s["id"] in only]
    statuses = {sid: (state["sweeps"].get(sid) or {}).get("status", "pending") for sid in scope}
    pending = [sid for sid, st in statuses.items() if st == "pending"]
    failed = [sid for sid, st in statuses.items() if st == "failed"]
    nxt = next_server(state, scope)
    summary = {"statuses": statuses, "built": built, "builds_waiting": refused, "builds_failed": failed_builds,
               "next": nxt, "report": "reports/sweeps.md"}
    if failed or failed_builds:
        return S.EXIT_FAILED, summary
    if pending:
        return S.EXIT_PENDING, summary
    return S.EXIT_OK, summary


def next_server(state: dict, scope: Sequence[str]) -> str | None:
    for sid in scope:
        st = state["sweeps"].get(sid) or {}
        if st.get("status") == "pending" and st.get("servers"):
            return f"{sid}: scripts/serve-model.sh {st['servers'][0]} start"
        if st.get("status") == "pending" and st.get("commands"):
            return f"{sid}: {st['commands'][0]}"
    return None


# --- plan, preflight, estimates ---------------------------------------------------------------------

def hosted_estimate(root: Path, cfg: dict, *, only=None) -> dict:
    """Dollars to embed the hosted comparison arms that lack vectors or query vectors (corpus characters / 4
    tokens × the registry price × 1.25), per arm."""
    from paperparse_ext.corpus import models
    from paperparse_ext.corpus.vectors import slug
    root = Path(root)
    chars = 0
    try:
        import sqlite3
        con = sqlite3.connect(f"file:{root / 'corpus.sqlite'}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT coalesce(sum(length(coalesce(header,'')) + length(coalesce(body,''))), 0) "
                              "FROM chunk").fetchone()
            chars = int(row[0] or 0)
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - no database: no estimate
        chars = 0
    out = {}
    for s in cfg["sweeps"]:
        if only and s["id"] not in only:
            continue
        for c in s.get("comparison") or []:
            mid = c.get("embedder")
            if not mid or models.spec(mid).local:
                continue
            have = (root / "vectors" / slug(mid) / "meta.json").is_file()
            price = models.spec(mid).price_per_token
            usd = 0.0 if have else chars / 4.0 * price * 1.25
            out[mid] = {"vectors_present": have, "usd": round(usd, 4), "price_per_token": price}
    return {"arms": out, "total_usd": round(sum(x["usd"] for x in out.values()), 4), "corpus_chars": chars,
            "ceiling_usd": S.HOSTED_CEILING_USD}


def preflight(root: Path, cfg: dict, *, where: str = "S", allow_hosted: bool = False, max_usd: float = 0.0,
              only=None) -> dict:
    """Checks before a run: benchsets passed (the split's input), the ladder's first pass (C-rules PKG-181 run
    order; a warning on the laptop), ``serve/vllm.lock``, the reference vectors of every local embedder a sweep
    may embed with, the rerank smoke references, free disk, the hosted spend estimate and flag."""
    from paperparse_ext.corpus import models
    from paperparse_ext.index.layout import Layout, repo_root
    from paperparse_ext.index.stages import load_manifest
    root = Path(root)
    errors, warnings, checks = [], [], {}
    L = Layout(root)
    bs = load_manifest(L, "benchsets") or {}
    checks["benchsets"] = bs.get("status")
    if bs.get("status") != "done":
        errors.append("benchsets has not run to the end (run benchsets)")
    ladder_ok = (root / "bench" / "ladder.json").is_file()
    checks["ladder_first_pass"] = ladder_ok
    if not ladder_ok:
        (errors if where == "S" else warnings).append(
            "no bench/ladder.json: run the ladder's first pass first (run bench --steps 1-9,judge,report; C-rules "
            "PKG-181 run order)")
    scope = [s for s in cfg["sweeps"] if not only or s["id"] in only]
    scope = [s for s in scope if WHERE_RANK[s["where"]] <= WHERE_RANK[where]]
    if where == "S":
        lock = repo_root() / "serve" / "vllm.lock"
        try:
            ver = json.loads(lock.read_text(encoding="utf-8")).get("vllm")
        except (OSError, ValueError):
            ver = None
        checks["vllm_lock"] = ver
        if not ver:
            errors.append("serve/vllm.lock is missing or unreadable")
        if os.environ.get("PP_VLLM"):
            import subprocess
            try:
                r = subprocess.run([str(Path(os.environ["PP_VLLM"]) / "bin" / "vllm"), "--version"],
                                   capture_output=True, text=True, timeout=120)
                got = (r.stdout or "").strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None
            except (OSError, subprocess.SubprocessError):
                got = None
            checks["vllm_installed"] = got
            if got != ver:
                errors.append(f"$PP_VLLM vllm --version {got!r} != serve/vllm.lock {ver!r}")
        else:
            warnings.append("PP_VLLM is not set: the server's vLLM version is checked by serve-model.sh at start")
        from paperparse_ext.index.refvec import refvec_path
        embedders = sorted({m for s in scope for m in (s["params"].get("embedder") or []) if models.spec(m).local}
                           | {n.split(":", 1)[1] for s in scope for n in (s["needs"] if isinstance(s["needs"], list)
                                                                           else [s["needs"]]) if n.startswith("embed:")})
        miss = [m for m in embedders if m in models.MODELS and not refvec_path(m).is_file()]
        checks["refvec_missing"] = miss
        for m in miss:
            errors.append(f"no reference vectors for {m}: paperparse-index refvec make --model {m} --weights <dir>")
        rr_models = sorted({m for s in scope for m in (s["params"].get("rerank_model") or []) if m not in (None, "none")})
        try:
            from paperparse_ext.index.rerank_smoke import load_smoke, reference_supported
            smoke = load_smoke()
            refs = smoke.get("reference") or {}
        except Exception as e:  # noqa: BLE001 - no smoke file: every rerank model lacks its reference
            refs, smoke = {}, None
            warnings.append(f"rerank smoke file unreadable ({e})")
        from paperparse_ext.index.rerank_smoke import reference_supported
        nref = [m for m in rr_models if reference_supported(m) and m not in refs]
        checks["rerank_reference_missing"] = nref
        for m in nref:
            errors.append(f"no rerank smoke reference for {m}: paperparse-index rerank-smoke --profile <p> "
                          f"--make-reference --weights <dir>")
    need_bytes = _disk_estimate(root, scope)
    free = shutil.disk_usage(root).free
    checks["disk"] = {"free_bytes": free, "needed_bytes": need_bytes}
    if free < need_bytes + BYTES_MARGIN:
        errors.append(f"free disk {free / 1e9:.1f} GB < estimated {need_bytes / 1e9:.1f} GB + 1 GB margin")
    est = hosted_estimate(root, cfg, only=only)
    checks["hosted"] = est
    if est["total_usd"] > 0:
        if not allow_hosted:
            warnings.append(f"hosted comparison arms need ${est['total_usd']:.2f} [est.]; they are not run without "
                            f"--allow-hosted --max-usd X (≤ ${S.HOSTED_CEILING_USD:g})")
        elif est["total_usd"] > max_usd:
            errors.append(f"hosted estimate ${est['total_usd']:.2f} > --max-usd {max_usd:g}")
    return {"errors": errors, "warnings": warnings, "checks": checks}


def _disk_estimate(root: Path, scope) -> int:
    """Bytes the derived artefacts may add: vector forms (rows × dims × 2 per derived width / precision), a
    database copy per lexical or chunk variant (the size of ``corpus.sqlite``)."""
    root = Path(root)
    db = (root / "corpus.sqlite").stat().st_size if (root / "corpus.sqlite").is_file() else 0
    rows = 0
    vdir = root / "vectors"
    for d in vdir.iterdir() if vdir.is_dir() else []:
        try:
            rows = max(rows, int(json.loads((d / "meta.json").read_text()).get("n") or 0))
        except (OSError, ValueError):
            continue
    total = 0
    for s in scope:
        p = s["params"]
        for d in p.get("dims") or []:
            if isinstance(d, int):
                total += rows * d * 2 * (1 + ("int8" in (p.get("precision") or [])))
        total += db * (len(p.get("tokenizer") or []) - 1 if p.get("tokenizer") else 0)
        if "chunk.max_tokens" in p:
            total += db * 2 * len(p["chunk.max_tokens"]) * len(p.get("chunk.overlap") or [0])
    return int(total)


def plan(root: Path, cfg: dict, *, where: str = "S", allow_hosted: bool = False, max_usd: float = 0.0,
         only=None) -> dict:
    """The ordered list: sweep, status, arms, what it needs, estimated CPU seconds (measured ladder latency ×
    arms × queries) and GPU-hours (the design's estimate), plus the preflight."""
    from . import sweep as _S
    from .judge import load_runs
    root = Path(root)
    state = _S.load_state(root)
    lat = []
    for lines in load_runs(root / "bench" / "runs").values() if (root / "bench" / "runs").is_dir() else []:
        lat += [float(x.get("latency_ms") or 0.0) for x in lines.values() if x.get("latency_ms") is not None]
    p50 = sorted(lat)[len(lat) // 2] if lat else None
    nq = 0
    try:
        from .ladder import load_bench
        nq = len(load_bench(root)[0])
    except Exception:  # noqa: BLE001 - no sets: no estimate
        nq = 0
    rows = []
    gpu_total = cpu_total = 0.0
    for s in cfg["sweeps"]:
        if only and s["id"] not in only:
            continue
        arms = _S.expand(s, state)
        st = state["sweeps"].get(s["id"]) or {}
        cpu = (len(arms) * nq * p50 / 1000.0) if p50 is not None else None
        gpu = float(s.get("est_gpu_hours") or 0.0)
        gpu_total += gpu
        cpu_total += cpu or 0.0
        rows.append({"id": s["id"], "title": s["title"], "where": s["where"], "kind": s["kind"],
                     "status": st.get("status", "not run"), "why": st.get("why"), "arms": len(arms),
                     "needs": s["needs"], "servers": st.get("servers") or [], "commands": st.get("commands") or [],
                     "est_cpu_seconds": None if cpu is None else round(cpu, 1), "est_gpu_hours": gpu,
                     "runs_here": WHERE_RANK[s["where"]] <= WHERE_RANK[where],
                     "unknown_knobs": _S.unknown_knobs(s)})
    pf = preflight(root, cfg, where=where, allow_hosted=allow_hosted, max_usd=max_usd, only=only)
    return {"sweeps_sha256": cfg.get("sha256"), "where": where, "queries": nq, "measured_p50_ms": p50,
            "est_gpu_hours_total": round(gpu_total, 2), "est_cpu_hours_total": round(cpu_total / 3600.0, 3),
            "estimates_note": "GPU-hours are the design's [est.] figures; CPU seconds = arms × queries × the "
                              "ladder's measured p50 latency (none measured: null)",
            "sweeps": rows, "preflight": pf, "next": next_server(state, [r["id"] for r in rows])}


def bundle(root: Path, out: Path) -> dict:
    """The results to copy back (no vectors, no run lines): the sweep reports, the state, the split, the
    sweep runs' meta and the stage manifest — a tar.gz."""
    import tarfile
    root = Path(root)
    rels = ["reports/sweeps.md", "reports/sweeps.json", "reports/sweeps-detail.json", S.STATE_FILE,
            "bench/sets/split.json", f"{S.RUNS_DIR}/run-meta.json", "state/sweeps.json", "reports/bench.md"]
    have = [r for r in rels if (root / r).is_file()]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    with tarfile.open(tmp, "w:gz") as tf:
        for r in have:
            info = tf.gettarinfo(str(root / r), arcname=r)
            info.mtime = 0
            with open(root / r, "rb") as fh:
                tf.addfile(info, fh)
    os.replace(tmp, out)
    return {"file": str(out), "files": have, "bytes": out.stat().st_size}
