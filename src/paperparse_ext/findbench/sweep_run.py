"""Running the sweeps (PKG-20261127-186): ``evaluate`` (under the index lock, as the ``sweeps`` stage),
``drive`` (the one command: evaluation rounds + the builds between them) and ``plan`` (order, needs,
estimates, preflight).

**State (C-rules PKG-186).** The sweeps are walked in file order with an accumulator of adoptions: a sweep's
base variant, reference values and currency key come from the ladder's published base plus the adoptions of the
sweeps **before** it (never its own or a later outcome). The starting accumulator is empty, or — on a full build
whose ``index.json`` holds what ``sweep emit-config`` wrote — the emitted ``sweeps_adopted`` values, with the
grids of ``index.json: resweep`` replacing those sweeps' grids (visit 2). The currency key holds the sweep
definition, base, reference, split, the query set's digest, the effective judging mode, every arm's variant
fingerprint (``run.effective_variant``: definition, resolved params, vector set, content signature) and the digest
of the judgments; a final record whose key is unchanged is kept, so a killed run resumes where it stopped (run
lines are reused per (variant, query) by fingerprint).

**Per sweep.** Unknown knob → ``blocked``; a dependency not final → ``pending``. Every arm's prerequisites are
checked: CPU artefacts needing no other stage are built in place (derived vector forms, binary codes, a chunk
variant's database, the split), local query vectors are embedded when the model's server is up, artefacts of
another stage (``lex`` / ``chunk`` / ``ctx`` / ``embed`` / ``ann``) are returned as **build requests**; a
selectable arm missing a prerequisite leaves the sweep ``pending: needs <what>`` (the server to start, or the
exact command when it already runs). Arms whose lists or kinds the index does not have are ``not applicable``
(named). Hosted comparison arms are never embedded here: they read vectors and query vectors made beforehand by
``embed-batch prepare / ingest`` (or the embed stage's OpenRouter path) and the bake-off (own $ cap), and run
only with ``allow_hosted``. Every arm runs
through ``_execute`` (stores, embedders, rerankers: one helper for every sweep, S-X included). Any selectable arm
that failed, stopped part-way or was skipped makes the sweep ``failed`` (exit 1; its lines kept, retried on the
next run). New pools are judged (top 5; top 20 for G150) when a judge answers; ``--where S`` requires one; without
one the existing judgments are used and coverage below 100 % makes the sweep ``pending`` (a "not decided" caused
by a missing judge or judge errors is never final).

**Re-check (rule 6).** Once every sweep is final, the sweeps marked ``recheck`` (S-E at the adopted width and
precision, S-F1) are scored under the final state; the record is keyed by the hash of the final adopted state and
is done only when every re-check ran. A flip (an adopted winner with values) replaces the sweep's record and the
later sweeps are re-evaluated once in the same run; an adoption is never replaced by a record without values.

**Build defaults and unsupported profiles (PKG-20261128-188).** The build's default output (``index.adopted``: the
adopted tokenizer and chunking of ``index.json: sweeps_adopted``) is read once per evaluation: an arm whose tokenizer
/ chunking equals it needs no ``db`` / ``chunk_variant`` (R6). A serve profile marked unsupported
(``index.unsupported``: ``serve/profiles.json`` status or ``index.json: unsupported_profiles``) drops every non-default
arm that actually waits for it (a prerequisite whose server, or whose build's server, is that profile) as ``not
applicable (profile P unsupported: REASON)``, recorded under ``dropped`` — the sweep becomes final on the other arms;
a default arm waiting for it makes the sweep ``blocked`` (R12); an arm whose artefacts exist runs as before. A sweep's
key gains the sorted marked profiles its variants reference (only when there are any; R14). S-N on a derived adopted
set queues ``derive`` then ``ann`` with the set's width / int8 (R7).

**Hosted subset (PKG-20261128-191).** When ``bench/hosted-subset.json`` exists, a sweep's hosted comparison arms (S-E,
``--allow-hosted``) are scored on that subset H only (``findbench.run`` ``paper_subset``: exact search restricted before
the cut; their vectors cover H only) and the default arm is re-scored on H beside them (``<default>@H``, never
selectable); the record's ``hosted_subset`` holds each comparison arm against the default on H (the full-pilot
default never meets a subset-only arm). ``hosted_estimate`` counts only the ``chunk-dense`` kinds (base kinds and
``section``) of the subset's papers (all papers without one) at the price of the mode the embed stage would use
(``index.json: hosted.mode``, default ``batch``: the harness skill's batch through ``embed-batch``).

**Drive**: rounds of (evaluate as ``run_stage("sweeps")`` → perform the build requests whose server is up, each
through ``run_stage`` of its own stage) until nothing more can be built. Exit 0: every sweep in scope is final;
5: something waits for a server (``next`` names it); 1: an arm, a build or a sweep failed; 2: usage / preflight;
3: no index.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from . import sweep as S

__all__ = ["Services", "evaluate", "drive", "plan", "preflight", "hosted_estimate", "bundle", "base_variant",
           "starting_state"]

WHERE_RANK = {"L": 0, "Lg": 1, "S": 2}
BYTES_MARGIN = 1 << 30
EXIT_NOT_FOUND = 3
RECHECK_PREFIX = "recheck:"
TEST_SERVICES: dict | None = None   # tests: keyword overrides for ``Services`` inside the stage


def default_judge(where: str) -> str:
    """C-rules PKG-186: a server run requires the judge; the laptop judges when one answers."""
    return "require" if where == "S" else "auto"


# --- services -------------------------------------------------------------------------------------

@dataclass
class Services:
    """What the run may call. ``where`` L: no model at all (cached query vectors, stored vectors); Lg: also a
    small local model; S: every local server that is up. Endpoints given here win over ``serve-model.sh
    status``; ``status_fn(profile)`` replaces that call (tests). ``allow_hosted``: hosted comparison arms take
    part (their vectors and query vectors must exist; nothing hosted is embedded here)."""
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
    log: Callable | None = None
    unsupported_profiles: dict | None = None   # tests: {profile: {reason, source}} instead of index.unsupported
    _status_cache: dict = field(default_factory=dict)
    _judge_cache: list | None = None
    _unsupported_cache: dict | None = None

    def say(self, msg: str) -> None:
        if self.log:
            self.log(msg)

    @property
    def models(self) -> bool:
        return self.where != "L"

    def _status(self, profile: str) -> list[dict]:
        """``serve-model.sh <profile> status`` (cached for this evaluation round)."""
        if profile not in self._status_cache:
            if self.status_fn is not None:
                self._status_cache[profile] = self.status_fn(profile)
            else:
                from paperparse_ext.corpus.embed import serve_status
                self._status_cache[profile] = serve_status(profile, index=str(self.root))
        return self._status_cache[profile]

    def up(self, profile: str | None) -> bool:
        return bool(profile) and self.models and any(r.get("up") for r in self._status(profile))

    def unsupported(self) -> dict:
        """``{profile: {reason, source}}`` marked unsupported (``index.unsupported``; cached for this round)."""
        if self.unsupported_profiles is not None:
            return dict(self.unsupported_profiles)
        if self._unsupported_cache is None:
            try:
                from paperparse_ext.index.unsupported import unsupported_profiles
                self._unsupported_cache = unsupported_profiles(self.root)
            except Exception as e:  # noqa: BLE001 - unreadable marks: none (named in the log)
                self.say(f"warning: unsupported profiles unreadable ({type(e).__name__}: {e})")
                self._unsupported_cache = {}
        return dict(self._unsupported_cache)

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

    def llm_profile(self) -> str | None:
        try:
            from paperparse_ext.index.layout import read_config
            from paperparse_ext.index.stage_enrich import llm_params
            return llm_params(read_config(self.root)).get("serve_profile")
        except Exception:  # noqa: BLE001 - no llm settings: no profile
            return None

    def llm_urls(self) -> list[str]:
        """Base URLs of the llm profile's running servers (ctx, judge)."""
        if not self.models:
            return []
        if self.judge_endpoints:
            return [u.rstrip("/").removesuffix("/chat/completions") for u in self.judge_endpoints]
        prof = self.llm_profile()
        return [r["url"] for r in self._status(prof) if r.get("up") and r.get("url")] if prof else []

    def judge_urls(self) -> list[str]:
        """Judge endpoints that answer a ping (cached for the round)."""
        if self.judge == "off" or not self.models:
            return []
        if self._judge_cache is not None:
            return list(self._judge_cache)
        from .judge import QWEN_URL, http_transport
        urls = self.llm_urls() or ([] if self.where == "S" else [QWEN_URL])
        urls = [u.rstrip("/") + ("" if u.rstrip("/").endswith("/chat/completions") else "/chat/completions")
                for u in urls]
        up = []
        for u in urls:
            try:
                body = {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}
                if self.judge_transport is not None:
                    self.judge_transport(body)
                else:
                    http_transport(body, u, timeout=30)
                up.append(u)
            except OSError:
                continue
        self._judge_cache = up
        return list(up)


# --- the base configuration ------------------------------------------------------------------------

def build_defaults(root: Path) -> dict | None:
    """``{tokenizer, chunking}`` of the build's default output (``index.adopted``, R6); None when ``index.json`` is
    unreadable or its adopted values are refused (today's defaults then apply)."""
    try:
        from paperparse_ext.index.adopted import build_settings
        from paperparse_ext.index.layout import read_config
        b = build_settings(read_config(Path(root)))
    except (OSError, ValueError):
        return None
    return {"tokenizer": b["tokenizer"], "chunking": dict(b["chunking"])}


_UNSET = object()


def apply_values(v: dict, values: dict, params: dict | None, inv: dict | None, build: dict | None = None) -> dict:
    """``v`` with adopted knob ``values`` (and extra search ``params``, e.g. the tuned first stage) applied
    (``build``: the build's default output, ``build_defaults``)."""
    out = v
    if values:
        pseudo = {"id": S.BASE_ID, "params": {p: [x] for p, x in values.items()}, "default": dict(values), "base": {}}
        nv, _ = S.make_variant(pseudo, {"name": v.get("name", "base"), "values": dict(values)}, v,
                               _native(inv or {}), build=build)
        if nv is not None:
            out = nv
    if params:
        out = dict(out)
        out["params"] = {**(out.get("params") or {}), **params}
    return out


def base_variant(root: Path, store, acc: dict | None = None, build=_UNSET) -> tuple[dict, dict]:
    """``(variant, inventory)``: the ladder's published choices (``bench/ladder.json``) with the accumulated
    adoptions ``acc`` (``{values, params}``: the sweeps before this one) applied, on the build's default output
    (``build``; default: ``build_defaults(root)``)."""
    if build is _UNSET:
        build = build_defaults(root)
    from . import ladder
    inv = ladder.inventory(root, store)
    inv["sweeps"] = None  # adoptions come from ``acc`` only (C-rules PKG-186: preceding sweeps)
    lstate = ladder.load_state(root)
    b = ladder._base({"chosen": lstate.get("chosen") or {}}, inv)
    v = ladder._from_base(b, "base", None)
    acc = acc or {}
    return apply_values(v, acc.get("values") or {}, acc.get("params") or {}, inv, build), inv


def _native(inv: dict) -> dict:
    return {mid: (a.get("dim") or a.get("native_dim")) for mid, a in (inv.get("arms") or {}).items()}


def starting_state(root: Path, cfg: dict) -> tuple[dict, dict]:
    """``(accumulator, cfg)``: the emitted adoptions and resweep grids of ``index.json`` (visit 2), else empty and
    ``cfg`` unchanged. A resweep grid replaces its sweep's grid, with the emitted value as the default."""
    try:
        from paperparse_ext.index.layout import read_config
        ic = read_config(root)
    except (OSError, ValueError):
        return {"values": {}, "params": {}}, cfg
    sa = ic.get("sweeps_adopted") or {}
    acc = {"values": dict(sa.get("values") or {}),
           "params": {k: v for k, v in (sa.get("params") or {}).items() if k not in S.ANN_TUNED}}
    res = ic.get("resweep") or {}
    if not res:
        return acc, cfg
    cfg = copy.deepcopy(cfg)
    for s in cfg["sweeps"]:
        grid = res.get(s["id"])
        if not grid:
            continue
        s["params"] = {p: list(vals) for p, vals in grid.items()}
        s["default"] = {p: (acc["values"][p] if p in acc["values"] and S._canon(acc["values"][p]) in
                            {S._canon(x) for x in vals} else vals[len(vals) // 2]) for p, vals in grid.items()}
        s["resweep"] = True
        s.pop("constraints", None)
    return acc, cfg


# --- prerequisites ---------------------------------------------------------------------------------

@dataclass
class Need:
    what: str                     # human-readable
    server: str | None = None     # a serve profile to start
    command: str | None = None    # the command that builds it (operator text)
    build: list | None = None     # build requests for ``drive`` (in order)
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


def applicable(v: dict, inv: dict) -> str | None:
    """Why ``v`` cannot run on this index (a list or kind it does not have), or None."""
    lists = set(v.get("lists") or [])
    prof = v.get("card_profile")
    if lists & {"card-bm25", "card-dense"} and (not prof or prof not in (inv.get("cards") or [])):
        return f"no {prof or 'card'} cards in this index (run cards)"
    if "card-dense" in lists and v.get("embedder") not in ((inv.get("card_vectors") or {}).get(prof) or []):
        return f"no {prof} card vectors for {v.get('embedder')}"
    if "facet" in lists and not inv.get("facets"):
        return "no facet table (run enrich)"
    kinds = inv.get("kinds") or {}
    if lists & {"cited-bm25", "cited-dense"} and not kinds.get("cite_context"):
        return "no citation contexts"
    if lists & {"row-bm25", "row-dense"} and not kinds.get("table_row"):
        return "no table rows"
    if "section" in (v.get("add_kinds") or []) and not kinds.get("section"):
        return "no section records"
    dk = (((inv.get("arms") or {}).get(v.get("embedder")) or {}).get("dense_kinds") or {})
    if "row-dense" in lists and not dk.get("table_row"):
        return f"no table_row vectors for {v.get('embedder')}"
    if "cited-dense" in lists and not dk.get("cite_context"):
        return f"no cite_context vectors for {v.get('embedder')}"
    if prof == "card1" and "card1" not in (inv.get("cards") or []):
        return "no card1 cards (enrich + cards)"
    return None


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
                          [{"kind": "lex", "name": v["db"], "tokenizer": _tokenizer_of(v["db"]), "where": sweep_where}]))
    cv = v.get("chunk_variant")
    if cv:
        if SI._chunk_key(root, cv) is None:
            mt, ov = _chunk_params(cv)
            needs.append(Need(f"chunk variant chunks.{cv}/", None,
                              f"paperparse-index run chunk --variant {cv} --index {idx}",
                              [{"kind": "chunk", "name": cv, "max_tokens": mt, "overlap": ov, "where": sweep_where}]))
        elif build_now:
            SI.ensure_chunk_db(root, cv, log=services.log)
    if v.get("embedder"):
        mid = v["embedder"]
        sp = models.spec(mid)
        base_set = _set_name(v)
        if not (root / "vectors" / base_set / "meta.json").is_file():
            if not sp.local:  # never embedded here (C-rules PKG-186): embed-batch (or run embed), own cap
                from .hosted_subset import subset_path
                papers = f" --papers {idx}/bench/hosted-subset.json" if subset_path(root).is_file() else ""
                needs.append(Need(f"hosted vector set vectors/{base_set}/ (made beforehand)", None,
                                  f"paperparse-index embed-batch prepare --model {mid}{papers} --max-usd X --index {idx}"
                                  f" (then the harness skill, then embed-batch ingest)", hosted=True))
                return needs
            prof = sp.serve_profile
            form = v.get("text_form") or "hdr"
            emb_opts = (f" --text-form {form}" if form != "hdr" else "") + (f" --variant {cv}" if cv else "")
            cmd = f"paperparse-index run embed --model {mid}{emb_opts} --index {idx}"
            builds = []
            if form == "hdr_llm" and not _stage_current(root, "ctx"):
                builds.append({"kind": "ctx", "where": sweep_where, "server": services.llm_profile()})
                cmd = f"paperparse-index run ctx --index {idx} && " + cmd
            builds.append({"kind": "embed", "model": mid, "variant": cv, "text_form": form, "server": prof,
                           "where": sweep_where})
            servers = [prof] + ([services.llm_profile() or "llm"] if form == "hdr_llm" else [])
            needs.append(Need(f"vector set vectors/{base_set}/", servers[-1] if len(servers) > 1 and
                              not services.up(servers[-1]) else prof, cmd, builds))
            return needs
        vf = v.get("vector_form") or {}
        if (vf.get("dims") or vf.get("dtype") == "int8") and build_now:
            SI.derive_vectors(root, base_set, dims=vf.get("dims"), int8=vf.get("dtype") == "int8")
        if v.get("first_stage") == "binary" and build_now:
            from .run import vector_set_of
            SI.ensure_binary(root, vector_set_of(v), log=services.log)
        miss = _qvec_missing(root, mid, v.get("query_template"), texts)
        if miss:
            if not sp.local:
                needs.append(Need(f"{miss} hosted query vectors of {mid} (made beforehand)", None,
                                  f"paperparse-findbench bakeoff --index {idx} --max-usd X", hosted=True))
            else:
                urls = services.embed_urls(mid)
                err = None
                if urls and build_now:
                    from .ladder import embed_qvecs
                    try:
                        embed_qvecs(root, mid, [{"query": t} for t in texts], endpoints=urls, index=str(root),
                                    transport=services.embed_transport, log=services.log,
                                    template=v.get("query_template"))
                    except (OSError, LookupError, ValueError) as e:  # the server answered badly: wait, named
                        err = f"{type(e).__name__}: {e}"
                if not (urls and build_now) or err:
                    needs.append(Need(f"{miss} query vectors of {mid} (template {v.get('query_template') or 'default'})"
                                      + (f" — {err}" if err else ""), sp.serve_profile,
                                      f"paperparse-index run sweeps --index {idx}"))
    rr = v.get("rerank")
    if rr:
        r, src, why = services.reranker(rr["model"])
        if r is None or src != "local":
            needs.append(Need(f"local reranker {rr['model']} ({why})", rr.get("endpoint_profile"),
                              f"paperparse-index run sweeps --index {idx}"))
    return needs


def _stage_current(root: Path, name: str) -> bool:
    try:
        from paperparse_ext.index.layout import Layout, read_config
        from paperparse_ext.index.stages import stage_current
        return stage_current(Layout(root), read_config(root), name)[0]
    except Exception:  # noqa: BLE001 - no manifest / config: not current
        return False


def _lex_current(root: Path, name: str) -> bool:
    return _stage_current(root, f"lex.{name}")


def _tokenizer_of(name: str) -> str:
    from paperparse_ext.corpus.ftsplan import DEFAULT_TOKENIZER, TOKENIZERS
    if name == S.STOCK_TOKENIZER_VARIANT:  # the stock tokenizer on a build whose default is another (PKG-188)
        return DEFAULT_TOKENIZER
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


# --- digests --------------------------------------------------------------------------------------

def _file_digest(*paths: Path):
    out = []
    for p in paths:
        try:
            out.append(hashlib.sha256(Path(p).read_bytes()).hexdigest())
        except OSError:
            out.append(None)
    return out


def _queries_digest(queries) -> str:
    rows = [(q["qid"], q.get("query"), q.get("target"), q.get("type"), q.get("gold"), q.get("exclude"),
             q.get("_sets")) for q in sorted(queries, key=lambda q: q["qid"])]
    return hashlib.sha256(S._canon(rows).encode()).hexdigest()


def _key(**parts) -> str:
    return hashlib.sha256(S._canon(parts).encode()).hexdigest()


# --- evaluation context ---------------------------------------------------------------------------

def _status(state: dict, sid: str) -> str | None:
    return ((state.get("sweeps") or {}).get(sid) or {}).get("status")


def _acc_add(acc: dict, rec: dict) -> dict:
    if rec.get("status") != "adopted" or not rec.get("adopted_values"):
        return acc
    return {"values": {**acc.get("values", {}), **rec["adopted_values"]},
            "params": {**acc.get("params", {}), **(rec.get("adopted_params") or {})}}


def _publish(cfg: dict, state: dict, acc0: dict) -> None:
    """The adopted state, rebuilt in sweep order from every sweep's own adoption over the starting state."""
    acc = {"values": dict(acc0.get("values") or {}), "params": dict(acc0.get("params") or {})}
    for s in cfg["sweeps"]:
        acc = _acc_add(acc, state["sweeps"].get(s["id"]) or {})
    state["adopted"] = {"values": acc["values"], "params": {**S.adopted_params(acc["values"]), **acc["params"]},
                        "variant": S.adopted_variant(acc["values"])}


class _Ctx:
    def __init__(self, root, store, queries, info, links, services, state, cfg, split_doc, acc0):
        self.root, self.store, self.queries, self.info, self.links = Path(root), store, queries, info, links
        self.services, self.state, self.cfg, self.split, self.acc0 = services, state, cfg, split_doc, acc0
        self.texts = sorted({q["query"] for q in queries if q.get("query")})
        self.qmap = {q["qid"]: q for q in queries}
        self.builds: list[dict] = []
        self.runs_dir = self.root / S.RUNS_DIR
        self.qdigest = _queries_digest(queries)
        self._judged = None  # all judgments, loaded once per evaluation (refreshed after judging)
        self.build = build_defaults(self.root)  # the build's default output, read once per evaluation (R6)


def _space(v: dict) -> str | None:
    return v["db"] if v.get("db") else (f"chunk:{v['chunk_variant']}" if v.get("chunk_variant") else None)


class _Stores:
    """The variant stores (``run.space_db``) of a set of variants, opened once."""

    def __init__(self, ctx: _Ctx, variants):
        from .run import open_space_stores
        self.ctx = ctx
        self.stores = open_space_stores(ctx.root, {_space(v) for v in variants if _space(v)})

    def of(self, v):
        sp = _space(v)
        return self.stores.get(sp) if sp else self.ctx.store

    def close(self):
        for s in self.stores.values():
            s.close()


def _fingerprints(ctx: _Ctx, variants) -> dict:
    from .run import effective_variant
    st = _Stores(ctx, variants)
    try:
        out = {}
        for v in variants:
            store = st.of(v)
            try:
                out[v["name"]] = None if store is None else effective_variant(store, v)[2]
            except ValueError as e:
                out[v["name"]] = f"invalid: {e}"
        return out
    finally:
        st.close()


def _execute(ctx: _Ctx, variants) -> dict:
    """Every evaluation's runner (one helper: stores, cached query embedders, local rerankers)."""
    from .ladder import QVECS_DIR
    from .run import CachedEmbedder, QvecCache, run_variants
    cache = QvecCache(ctx.root / QVECS_DIR)
    embs = {v["name"]: (CachedEmbedder(cache, v["embedder"], dims=(v.get("vector_form") or {}).get("dims"),
                                       template=v.get("query_template")), "")
            for v in variants if v.get("embedder")}
    rrs, made = {}, {}
    for v in variants:
        rr = v.get("rerank")
        if rr:
            if rr["model"] not in made:
                made[rr["model"]] = ctx.services.reranker(rr["model"])
            rrs[v["name"]] = made[rr["model"]]
    st = _Stores(ctx, variants)
    try:
        return run_variants(ctx.store, ctx.queries, variants, ctx.runs_dir, embedders=embs, rerankers=rrs,
                            stores={k: x for k, x in st.stores.items()}, log=ctx.services.log)
    finally:
        st.close()


def _judge_mode(ctx: _Ctx) -> str:
    """The effective judging mode: ``judged`` (a judge answers), ``gold`` (none, allowed: existing judgments
    only) or ``pending`` (``require`` and none answers)."""
    if ctx.services.judge == "off":
        return "gold"
    if ctx.services.judge_urls():
        return "judged"
    return "pending" if ctx.services.judge == "require" else "gold"


def _judge(ctx: _Ctx, names: Sequence[str]) -> dict:
    """Grade the unjudged pairs of the pools of ``names`` (top 5; top 20 for G150)."""
    from paperparse_ext.index.stage_bench import refresh_manifest

    from .judge import build_pool, judge_pool
    from .run import open_space_stores
    urls = ctx.services.judge_urls()
    tmp = ctx.runs_dir / ".pool"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for n in names:  # only this sweep's arms
        src = ctx.runs_dir / f"{n}.jsonl"
        if src.is_file():
            shutil.copyfile(src, tmp / src.name)
    depths = {q["qid"]: 20 for q in ctx.queries if "core" in (q.get("_sets") or [])}
    pool = build_pool(tmp, ctx.queries, depth=5, depths=depths, judgments=ctx.root / "bench" / "judgments.jsonl")
    shutil.rmtree(tmp, ignore_errors=True)
    from .judge import JudgeDown, JudgeSystematic
    stores = open_space_stores(ctx.root, {r["space"] for r in pool if r.get("space")})
    try:
        res = judge_pool(pool, ctx.store, ctx.root / "bench" / "judgments.jsonl", max_pairs=10 ** 9, endpoints=urls,
                         transport=ctx.services.judge_transport, log=ctx.services.log, stores=stores)
    except (JudgeDown, JudgeSystematic) as e:  # the judgments so far are kept; the sweep waits (exit 5)
        res = {"judged": None, "errors": 1, "down": f"{type(e).__name__}: {e}"}
    finally:
        for st in stores.values():
            st.close()
    refresh_manifest(ctx.root)
    ctx._judged = None
    return {"pool": len(pool), **{k: res.get(k) for k in ("judged", "errors", "down")}}


def _evidence(ctx: _Ctx, names: Sequence[str]):
    """Scores of ``names`` with every judgment there is; coverage is always enforced (an unjudged pair is
    never grade 0)."""
    from .gates import Evidence
    from .judge import load_runs
    runs = {k: v for k, v in load_runs(ctx.runs_dir).items() if k in set(names)}
    ev = Evidence.load(ctx.root, ctx.queries, judged=_judged_all(ctx), links=ctx.links,
                       store=ctx.store, runs=runs, info=ctx.info, meta_path=ctx.runs_dir / "run-meta.json")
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


def _pending(rec: dict, needs: list[Need], ctx: _Ctx, sid: str) -> dict:
    for n in needs:
        for b in n.build or []:
            ctx.builds.append({**b, "sweep": sid})
    servers = list(dict.fromkeys(n.server for n in needs if n.server))
    return {**rec, "status": "pending", "why": "needs " + "; ".join(dict.fromkeys(n.what for n in needs)),
            "servers": servers, "servers_up": [s for s in servers if ctx.services.up(s)],
            "commands": list(dict.fromkeys(n.command for n in needs if n.command))}


def _finish(rec: dict, sel: dict | None, adoption: dict | None, arms, judged_mode: str, sweep: dict) -> dict:
    rec.update(selection=sel, adoption=adoption, judged=judged_mode == "judged", judge_mode=judged_mode)
    if adoption is None:
        return rec
    rec["status"] = adoption["status"]
    rec["why"] = adoption.get("why")
    if adoption["status"] == "adopted":
        w = next(a for a in arms if a["name"] == sel["winner"])
        rec["adopted_values"] = {p: w["values"][p] for p in sweep["params"]}
        if w.get("variant") is not None and "rerank_model" in sweep["params"] and w["values"].get("rerank_model") \
                not in (None, "none"):
            rec["adopted_values"]["pool"] = int(w["variant"]["pool"])  # the shared first stage it was measured on
        rec["adopted_arm"] = w["name"]
    return rec


def _not_final_judge(rec: dict, sel: dict, jm: str, note: dict | None, *, required: bool = False) -> dict:
    """C-rules PKG-186: any judge error makes the sweep pending; a "not decided" caused by a missing judge is never
    final; held-out pools not fully judged wait while the judge is required."""
    errs = (note or {}).get("errors") or 0
    if errs or (note or {}).get("down"):
        return {**rec, "status": "pending", "servers": ["llm"], "servers_up": [],
                "why": f"{errs} judge error(s) ({(note or {}).get('down') or 'pairs not graded'}); rerun when the "
                       f"judge answers"}
    if sel.get("status") == "not decided" and "judged coverage" in (sel.get("why") or "") and jm != "judged":
        return {**rec, "status": "pending", "servers": ["llm"], "servers_up": [],
                "why": "needs the judge: " + (sel.get("why") or "")}
    conf = (rec.get("adoption") or {}).get("confirmation") or ""
    if required and "not fully judged" in conf:
        return {**rec, "status": "pending", "servers": ["llm"], "servers_up": [],
                "why": "held-out pools not fully judged (the judge is required): " + conf}
    return rec


# --- search sweeps ----------------------------------------------------------------------------------

def _subset_arms(ctx: _Ctx, kept: list, variants: list) -> dict | None:
    """PKG-191: the comparison arms among ``kept`` are scored on the hosted subset (when its file exists) and the
    default arm is added again on it (``<default>@H``, never selectable); ``kept`` and ``variants`` are extended in
    step. None when there is nothing to do."""
    comp = [a for a in kept if a.get("comparison") and (a.get("variant") or {}).get("first_stage") in ("exact", "flat")]
    if not comp:
        return None
    from .hosted_subset import SUBSET_FILE, load_subset, subset_path
    p = subset_path(ctx.root)
    if not p.is_file():
        return None
    try:
        sub = load_subset(p)
    except ValueError as e:
        ctx.services.say(f"warning: hosted subset not used: {e}")
        return None
    d = next((a for a in kept if a.get("default")), None)
    for a in comp:
        a["variant"]["paper_subset"] = SUBSET_FILE
    info = {"file": SUBSET_FILE, "sha256": sub["sha256"], "n": len(sub["paper_ids"]), "arms": [a["name"] for a in comp],
            "default_on_subset": None, "_subset": sub}
    if d is not None and (d.get("variant") or {}).get("first_stage") in ("exact", "flat"):
        dv = {**copy.deepcopy(d["variant"]), "name": d["name"] + "@H", "paper_subset": SUBSET_FILE}
        kept.append({"name": dv["name"], "values": dict(d["values"]), "changed": [], "default": False,
                     "selectable": False, "comparison": False, "on_subset": True, "variant": dv})
        variants.append(dv)
        info["default_on_subset"] = dv["name"]
    return info


def _subset_rows(sweep: dict, ev, info: dict, meta: dict | None = None, ctx=None) -> dict:
    """Each comparison arm against the default re-scored on the hosted subset (primary metric, selection queries);
    ``stale``: why H no longer anchors the comparison (then labelled not comparable)."""
    info = dict(info)
    sub = info.pop("_subset", None)
    if sub is not None and ctx is not None:
        from .hosted_subset import stale_reasons
        names = info["arms"] + ([info["default_on_subset"]] if info.get("default_on_subset") else [])
        info["stale"] = stale_reasons(ctx.root, sub, store=ctx.store, queries=ctx.queries,
                                      skipped={k: ((meta or {}).get(k) or {}).get("subset_skipped") for k in names})
    metric = sweep.get("primary_metric")
    qids = S._primary_qids(sweep, ev)
    ref = info.get("default_on_subset")
    rows = {}
    for a in info["arms"] + ([ref] if ref else []):
        if not ev.has(a):
            rows[a] = {"status": "absent"}
            continue
        m = ev.mean(a, metric, qids)
        r = {"mean": m.get("mean"), "n": m.get("n"), "n_units": m.get("n_units")}
        if ref and a != ref and ev.has(ref):
            c = ev.cmp(a, ref, metric, qids)
            r["vs_default_on_subset"] = {"diff": c.get("diff"), "interval": [c.get("lo"), c.get("hi")],
                                         "excludes_zero": c.get("excludes_zero"), "n_units": c.get("n_units")}
        rows[a] = r
    return {**info, "metric": metric, "rows": rows}


def _variants_of(ctx: _Ctx, sweep: dict, base: dict, inv: dict, arms) -> tuple[list, list, dict]:
    """``(arms kept, variants, notes)``: each arm's variant (twins included); not applicable / duplicates named."""
    notes = {"not_applicable": {}}
    kept, variants, same = [], [], {}
    for a in arms:
        v, why = S.make_variant(sweep, a, base, _native(inv), build=ctx.build)
        if v is None and "cannot be composed" in (why or ""):
            notes["blocked"] = why
        if v is not None:
            why = applicable(v, inv)
            if why and a.get("default"):
                notes["blocked"] = f"default arm: {why}"
        if v is None or why:
            if a.get("default"):
                notes.setdefault("blocked", f"default arm: {why}")
                return [], [], notes
            notes["not_applicable"][a["name"]] = why
            continue
        vk = S._canon({k: x for k, x in v.items() if k != "name"})
        if vk in same:  # e.g. 1 024 dimensions of a 1 024-wide arm = its native width
            notes["not_applicable"][a["name"]] = f"the same variant as {same[vk]}"
            continue
        same[vk] = a["name"]
        a["variant"] = v
        kept.append(a)
        variants.append(v)
        if sweep.get("twin") and a.get("selectable"):
            tw = {**copy.deepcopy(v), **copy.deepcopy(sweep["twin"].get("variant") or {}), "name": a["name"] + S.TWIN_SUFFIX}
            tw["mode"] = S._mode(tw["lists"])
            if tw["mode"] == "bm25":
                tw.update(embedder=None, vector_form=None, first_stage=None)
            variants.append(tw)
    return kept, variants, notes


def _judged_all(ctx: _Ctx) -> dict:
    if ctx._judged is None:
        from .judge import load_all_judgments
        ctx._judged = load_all_judgments(ctx.root / "bench")
    return ctx._judged


def _pool_digest(ctx: _Ctx, names: Sequence[str]) -> str:
    """The grades of this sweep's pooled pairs only (each arm's top 5, top 20 for G150, and the gold records):
    a judgment of another sweep's pair never changes this sweep's key (C-rules PKG-186 delta)."""
    from .judge import load_runs
    runs = load_runs(ctx.runs_dir)
    judged = _judged_all(ctx)
    pairs = set()
    for n in names:
        for qid, line in (runs.get(n) or {}).items():
            q = ctx.qmap.get(qid)
            if q is None:
                continue
            depth = 20 if "core" in (q.get("_sets") or []) else 5
            for h in line.get("hits", [])[:depth]:
                pairs.add((qid, h.get("chunk_id")))
            for cid in line.get("gold_chunk_ids") or (q.get("gold") or {}).get("chunk_ids") or []:
                pairs.add((qid, cid))
    return _key(grades=sorted((q, c, (judged.get(q) or {}).get(c)) for q, c in pairs))


def _referenced_profiles(ctx: _Ctx, variants) -> set:
    """The serve profiles the variants reference statically: the embedder's, the reranker's ``endpoint_profile``,
    the llm profile of ``text_form`` ``hdr_llm``."""
    from paperparse_ext.corpus import models
    out = set()
    for v in variants:
        if v.get("embedder"):
            try:
                sp = models.spec(v["embedder"])
                if sp.local and sp.serve_profile:
                    out.add(sp.serve_profile)
            except ValueError:
                pass
        if (v.get("rerank") or {}).get("endpoint_profile"):
            out.add(v["rerank"]["endpoint_profile"])
        if v.get("text_form") == "hdr_llm":
            out.add(ctx.services.llm_profile() or "llm")
    return out


def _search_key(ctx: _Ctx, sweep: dict, base: dict, ref: dict, variants, jm: str) -> str:
    parts = dict(kind="search", sweep=S.sweep_sha256(sweep), base=base, ref=ref, split=ctx.split["sha256"],
                 queries=ctx.qdigest, judge=jm, judgments=_pool_digest(ctx, [v["name"] for v in variants]),
                 arms=_fingerprints(ctx, variants))
    marked = sorted(_referenced_profiles(ctx, variants) & set(ctx.services.unsupported()))
    if marked:  # R14: profile names only (a reworded reason re-runs nothing); absent without marks
        parts["unsupported"] = marked
    return _key(**parts)


def _waits_for_unsupported(needs: list, uns: dict) -> str | None:
    """The first (by name) marked profile a prerequisite waits for: its ``server`` or a build's ``server`` (R11)."""
    hit = sorted({p for n in needs for p in [n.server, *[(b or {}).get("server") for b in n.build or []]]
                  if p and p in uns})
    return hit[0] if hit else None


def _eval_search(ctx: _Ctx, sweep: dict, base: dict, inv: dict, acc: dict, *, fix=None, old: dict | None = None,
                 pass_ref: dict | None = None, prefix: str = "") -> dict:
    """One search / index sweep (see the module notes)."""
    rec: dict = {"arms": [], "not_applicable": {}, "not_run": {}}
    if (sweep.get("requires") or {}).get("rerank") and not base.get("rerank"):
        return {**rec, "status": "default kept", "why": "no reranker is adopted (S-R): nothing to tune here",
                "key": _key(kind="requires", sweep=S.sweep_sha256(sweep), base=base)}
    state_like = {"adopted": {"values": pass_ref if pass_ref is not None else acc.get("values") or {}}}
    ref = S.reference_values(sweep, state_like, base)
    arms = S.expand(sweep, state_like, fix=fix, base=base)
    if fix is not None:
        arms = [a for a in arms if not a.get("comparison")]
    for a in arms:  # a re-check runs under its own names: the walk's run files (and keys) are never touched
        a["name"] = prefix + a["name"]
    if not ctx.services.allow_hosted:
        for a in [a for a in arms if a.get("comparison")]:
            rec["not_run"][a["name"]] = "hosted comparison arm: run with --allow-hosted (vectors made beforehand)"
        arms = [a for a in arms if not a.get("comparison")]
    kept, variants, notes = _variants_of(ctx, sweep, base, inv, arms)
    rec["not_applicable"] = notes["not_applicable"]
    if notes.get("blocked"):
        return {**rec, "status": "blocked", "why": notes["blocked"],
                "key": _key(kind="blocked", sweep=S.sweep_sha256(sweep), base=base, why=notes["blocked"])}
    sub_info = _subset_arms(ctx, kept, variants)
    jm = _judge_mode(ctx)
    key = _search_key(ctx, sweep, base, ref, variants, jm)
    if old is not None and old.get("status") in S.FINAL and old.get("key") in (
            key, _search_key(ctx, sweep, base, ref, variants, "judged")):  # a judged decision outlives a down judge
        return {**old, "_current": True}
    if jm == "pending":
        return {**rec, "status": "pending", "why": "needs the judge (llm server): --judge require", "servers": ["llm"],
                "servers_up": [], "commands": [f"scripts/serve-model.sh {ctx.services.llm_profile() or 'llm-qwen3.8-27b'} "
                                               f"start"]}
    pend: list[Need] = []
    run_v, run_a = [], []
    uns = ctx.services.unsupported()
    for a, v in zip(kept, [x for x in variants if not x["name"].endswith(S.TWIN_SUFFIX)]):
        needs = prerequisites(ctx.root, v, ctx.services, ctx.texts, sweep_where=sweep["where"])
        prof = _waits_for_unsupported(needs, uns) if needs and uns else None
        if prof:  # R11–R13: the arm waits for a profile marked unsupported
            reason = uns[prof].get("reason") or ""
            if a.get("default"):  # R12: a default arm is never dropped
                why = f"default arm needs profile {prof} (unsupported: {reason})"
                return {**rec, "status": "blocked", "why": why,
                        "key": _key(kind="blocked", sweep=S.sweep_sha256(sweep), base=base,
                                    why=f"default arm needs profile {prof}")}
            rec["not_applicable"][a["name"]] = f"not applicable (profile {prof} unsupported: {reason})"
            rec.setdefault("dropped", {})[a["name"]] = {"profile": prof, "reason": reason}
            continue  # neither its needs nor its builds are queued; its twin is left out with it
        if needs and not a["selectable"]:
            rec["not_run"][a["name"]] = "; ".join(n.what for n in needs)
            continue
        if needs:
            pend += needs
            continue
        run_a.append(a)
    if pend:
        return _pending(rec, pend, ctx, sweep["id"])
    names = {a["name"] for a in run_a}
    run_v = [v for v in variants if v["name"] in names or v["name"].removesuffix(S.TWIN_SUFFIX) in names]
    rec["arms"] = [a["name"] for a in run_a]
    meta = _execute(ctx, run_v)
    rec["arm_status"] = {k: {"status": m.get("status"), "reason": m.get("reason")} for k, m in meta.items()}
    bad = {k: m for k, m in rec["arm_status"].items() if m["status"] != "ok" and
           (k.endswith(S.TWIN_SUFFIX) or any(a["name"] == k and (a["selectable"] or a.get("reference"))
                                            for a in run_a))}
    if bad:
        return {**rec, "status": "failed", "why": "arm(s) did not run to the end (lines kept; retried by the next run): "
                + "; ".join(f"{k} {m['status']}: {m['reason']}" for k, m in bad.items())}
    note = _judge(ctx, sorted(n for n in meta)) if jm == "judged" else None
    rec["judge"] = note
    ev, runs = _evidence(ctx, list(meta))
    if sweep.get("reference"):
        refn = next((a["name"] for a in run_a if a.get("reference")), None)
        if refn:
            _ref_agree(ev, runs, refn, [a["name"] for a in run_a])
    for a in [a for a in run_a if not a["selectable"]]:
        if not ev.has(a["name"]):
            rec["not_run"][a["name"]] = (meta.get(a["name"]) or {}).get("reason") or "did not run"
    twins = [{"name": n, "values": {}, "selectable": False} for n in meta if n.endswith(S.TWIN_SUFFIX)]
    sel = S.select(sweep, ev, run_a + twins)
    adoption = S.confirm(sweep, sel, ev)
    rec = _finish(rec, sel, adoption, run_a, jm, sweep)
    if sub_info:
        rec["hosted_subset"] = _subset_rows(sweep, ev, sub_info, meta, ctx)
    if rec.get("dropped") and not any(a["selectable"] and not a.get("default") for a in run_a) and \
            rec.get("status") in (None, "default kept"):
        rec.update(status="default kept", why=f"no candidate left: {len(rec['not_applicable'])} arm(s) not applicable, "
                                              f"{len(rec['dropped'])} of them dropped (profile unsupported)")
    rec = _not_final_judge(rec, sel, jm, note, required=ctx.services.judge == "require")
    for a in run_a:
        a.pop("variant", None)
    # the key after the run (artefacts and judgments may have been made by it)
    rec["key"] = _search_key(ctx, sweep, base, ref, variants, jm)
    return rec


# --- S-N ------------------------------------------------------------------------------------------

def _clamp_nlist(nl: int, n: int) -> int:
    """An IVF list count for ``n`` rows: at most ≈ 4 √n (a power of two; ``vindex.resolve_nlist``) below 2 M rows."""
    from paperparse_ext.corpus import vindex
    if n and n < 2_000_000:
        return int(min(nl, vindex.resolve_nlist(n)))
    return int(nl)


def _ann_grid(sweep: dict, n_rows: int) -> tuple[dict, dict]:
    """``(index.json ann_grid, clamped)`` for the sweep's grid."""
    p = sweep["params"]
    g: dict = {}
    clamped = {}
    for k, vals in p.items():
        parts = k.split(".")
        if len(parts) == 3:
            vals = list(vals)
            if parts[1:] == ["ivfpq", "nlist"]:
                new = list(dict.fromkeys(_clamp_nlist(int(x), n_rows) for x in vals))
                if new != vals:
                    clamped["ann.ivfpq.nlist"] = {"grid": vals, "used": new, "rows": n_rows}
                vals = new
            g.setdefault(parts[1], {})[parts[2]] = vals
        elif k == "ann.rescore":
            g["rescore"] = list(vals)
    return g, clamped


def _combos(grid: dict, types) -> list[dict]:
    """Every (build, search) combination of the grid: ``{type, key, ef_search, nprobe, rescore}``."""
    out = []
    rescore = grid.get("rescore") or [None]
    for t in types:
        g = grid.get(t) or {}
        if t == "hnsw":
            for m in g.get("M", [32]):
                for efc in g.get("efConstruction", [200]):
                    for efs in g.get("efSearch", [64]):
                        for r in rescore:
                            out.append({"type": t, "key": f"M{m}-efc{efc}", "ef_search": efs, "nprobe": None,
                                        "rescore": r, "M": m, "efConstruction": efc})
        elif t == "ivfpq":
            for nl in g.get("nlist", [None]):
                for m in g.get("m", [None]):
                    for npb in g.get("nprobe", [64]):
                        for r in rescore:
                            out.append({"type": t, "key": None if nl is None or m is None else f"nlist{nl}-m{m}",
                                        "ef_search": None, "nprobe": npb, "rescore": r, "nlist": nl, "m": m})
        elif t == "binary":
            for r in g.get("rescore", [1000]):
                out.append({"type": t, "key": "sign", "ef_search": None, "nprobe": None, "rescore": r})
    return out


def _row_of(rows, c):
    for r in rows:
        if r.get("type") == c["type"] and (c["key"] is None or r.get("key") == c["key"]) and \
                r.get("ef_search") == c["ef_search"] and r.get("nprobe") == c["nprobe"] and \
                r.get("rescore") == c["rescore"]:
            return r
    return None


def _eval_first_stage(ctx: _Ctx, sweep: dict, base: dict, inv: dict, acc: dict, old=None) -> dict:
    """S-N: the ``ann`` recall table of every (build, search) combination of the grid on the adopted
    configuration's own vector set; selection among exactly those rows."""
    from paperparse_ext.corpus.vecstore import VecStore

    from . import sweep_index as SI
    from .run import vector_content_signature, vector_set_of
    if not base.get("embedder"):
        return {"status": "pending", "why": "needs an adopted dense arm (S-E / ladder step 2) for its vector set"}
    vset = vector_set_of(base)
    vf = base.get("vector_form") or {}
    dims, int8 = vf.get("dims") or None, vf.get("dtype") == "int8"
    derived = bool(dims or int8)
    form, cv = base.get("text_form") or "hdr", base.get("chunk_variant")
    if derived:  # R7: the derive stage writes it (a set derive_vectors made already is adopted, not rewritten)
        src = _set_name(base)
        smeta = VecStore(ctx.root / "vectors" / src).meta() if (ctx.root / "vectors" / src).is_dir() else {}
        if not smeta.get("shards"):
            return {"status": "pending", "why": f"needs the vector set vectors/{src} (its derived form vectors/{vset})"}
        if not _stage_current(ctx.root, f"derive.{vset}"):
            ctx.builds.append({"kind": "derive", "model": base["embedder"], "text_form": form, "variant": cv,
                               "dims": dims, "int8": int8, "where": sweep["where"], "sweep": sweep["id"]})
    meta = VecStore(ctx.root / "vectors" / vset).meta() if (ctx.root / "vectors" / vset).is_dir() else {}
    if not meta.get("shards") and not derived:
        return {"status": "pending", "why": f"needs the vector set vectors/{vset}"}
    if not meta.get("shards"):
        meta = smeta  # the derived set has the source's rows
    n_rows = int(meta.get("n") or 0)
    grid, clamped = _ann_grid(sweep, n_rows)
    types = list(sweep["params"].get("ann.type") or ["hnsw"])
    combos = _combos(grid, types)
    rows = SI.ann_table(ctx.root, vset)
    found = [(_row_of(rows, c), c) for c in combos]
    inst = f"ann.{vset}+sn"  # the sweep instance (review E12): the plain ann.<set> is never invalidated
    current = _stage_current(ctx.root, inst)
    key = _key(kind="ann", sweep=S.sweep_sha256(sweep), vset=vset, grid=grid,
               table=_file_digest(ctx.root / "ann" / vset / SI.SWEEP_TABLE), current=current,
               vectors=vector_content_signature(ctx.root / "vectors" / vset))
    if old is not None and old.get("key") == key and old.get("status") in S.FINAL:
        return {**old, "_current": True}
    missing = [c for r, c in found if r is None]
    if missing or not current:
        ctx.builds.append({"kind": "ann", "model": base["embedder"], "grid": grid, "types": types,
                           "text_form": form, "variant": cv, "dims": dims, "int8": int8,
                           "where": sweep["where"], "sweep": sweep["id"]})
        opt = (f" --text-form {form}" if form != "hdr" else "") + (f" --variant {cv}" if cv else "") + \
            (f" --dims {dims}" if dims else "") + (" --int8" if int8 else "")
        import shlex as _sh
        cmds = [f"paperparse-index run ann --model {base['embedder']} --types {','.join(types)}{opt} --sweep-grid "
                f"{_sh.quote(json.dumps(grid, sort_keys=True))} --index {shlex_index(ctx.root)}"]
        if derived and not _stage_current(ctx.root, f"derive.{vset}"):
            cmds.insert(0, f"paperparse-index run derive --model {base['embedder']}{opt} --index "
                           f"{shlex_index(ctx.root)}")
        return {"status": "pending", "clamped": clamped,
                "why": f"needs the ann recall table of vectors/{vset} over every combination of the sweep's grid "
                       f"({len(missing)} of {len(combos)} missing" + ("" if current else f"; {inst} not current") + ")",
                "commands": cmds}
    floors = sweep.get("floors") or {"recall_at_100": 0.95, "recall_at_10": 0.97}
    order = {t: i for i, t in enumerate(types)}
    table = []
    for i, (r, c) in enumerate(found):
        ok = all((r.get(k) or 0) >= v for k, v in floors.items())
        table.append({**{k: r.get(k) for k in ("type", "key", "ef_search", "nprobe", "rescore", "recall_at_10",
                                               "recall_at_100", "p95_ms", "rank_ms", "open_ms")},
                      "meets_floor": ok, "_i": i, "_c": c})
    rec = {"arms": [f"{r['type']}/{r['key']}/ef{r.get('ef_search')}/np{r.get('nprobe')}/rs{r.get('rescore')}"
                    for r in table], "vector_set": vset, "clamped": clamped, "key": key}
    passing = [r for r in table if r["meets_floor"]]

    def clean(t):
        return [{k: x for k, x in r.items() if not k.startswith("_")} for r in t]
    if not passing:
        return {**rec, "table": clean(table), "status": "default kept",
                "why": f"no first-stage combination meets the floors {floors}",
                "selection": {"rule": "first_stage", "status": "default", "table": clean(table)}, "adoption": None}

    def cost(r):
        return r.get("rank_ms") if r.get("rank_ms") is not None else r.get("p95_ms") or 0.0
    low = min(cost(r) for r in passing)
    tied = sorted((r for r in passing if cost(r) <= low * S.P95_TIE + 1e-9), key=lambda r: (order.get(r["type"], 99),
                                                                                         r["_i"]))
    w = tied[0]
    c = w["_c"]
    ref = S.reference_values(sweep, {"adopted": {"values": acc.get("values") or {}}}, base)
    vals = dict(ref)
    vals["ann.type"] = c["type"]
    if c["type"] == "hnsw":
        vals.update({"ann.hnsw.M": c["M"], "ann.hnsw.efConstruction": c["efConstruction"],
                     "ann.hnsw.efSearch": c["ef_search"]})
    elif c["type"] == "ivfpq":
        vals.update({"ann.ivfpq.nlist": c["nlist"], "ann.ivfpq.m": c["m"], "ann.ivfpq.nprobe": c["nprobe"]})
        grid_nl = list(sweep["params"].get("ann.ivfpq.nlist") or [])
        if c["nlist"] not in grid_nl:  # clamped to this set's size: never emitted; the full build re-sweeps
            dflt = sweep["default"].get("ann.ivfpq.nlist")  # around the design default (16 384) instead
            vals["ann.ivfpq.nlist"] = dflt if dflt in grid_nl else (grid_nl[len(grid_nl) // 2] if grid_nl else None)
            clamped["adopted_nlist"] = {"used_here": c["nlist"], "recorded": vals["ann.ivfpq.nlist"]}
    elif c["type"] == "binary":
        vals["ann.binary.rescore"] = c["rescore"]
    if "ann.rescore" in sweep["params"] and c["type"] != "binary":
        vals["ann.rescore"] = c["rescore"]
    params = {"ann_key": w["key"]}
    for k in ("ef_search", "nprobe", "rescore"):
        if w.get(k) is not None:
            params[k] = w[k]
    is_default = all(S._canon(vals.get(p)) == S._canon(ref.get(p)) for p in sweep["params"])
    sel = {"rule": "first_stage", "status": "selected", "winner": f"{w['type']}/{w['key']}", "metric": "recall",
           "table": clean(table),
           "why": f"meets {floors} with the lowest p95 (+ open cost unless resident): {cost(w):.2f} ms"}
    vals["first_stage"] = c["type"]
    rec.update(table=clean(table), status="adopted", why=sel["why"] + ("; equals the default" if is_default else ""),
               selection=sel, adoption={"status": "adopted", "confirmation": "advisory (non-inferiority choice: "
                                                                            "recall against exact search)"},
               adopted_values=vals, adopted_params=params, adopted_arm=sel["winner"])
    return rec


# --- S-X, S-J -------------------------------------------------------------------------------------

def _eval_graph(ctx: _Ctx, sweep: dict, base: dict, inv: dict, acc: dict, old=None) -> dict:
    """S-X: candidates = the base arm's ranked papers (top ``graph.seeds`` as seeds) + their expansion, cut at
    100; Recall@100 of the relevant papers (gold + judged 2) and precision@20 per query."""
    from . import sweep_index as SI
    from .gates import Evidence
    from .judge import load_all_judgments, load_runs
    from .metrics import recall_at, unit_components
    from .report import _split
    bv = dict(base, name=f"{sweep['id']}:base", target_from_query=True)
    jm = "gold"
    key = _key(kind="graph", sweep=S.sweep_sha256(sweep), base=base, split=ctx.split["sha256"], queries=ctx.qdigest,
               judgments=_pool_digest(ctx, [bv["name"]]), arms=_fingerprints(ctx, [bv]),
               graph=_file_digest(ctx.root / "refs" / "graph.npz"))
    if old is not None and old.get("key") == key and old.get("status") in S.FINAL:
        return {**old, "_current": True}
    try:
        g = SI.GraphAdapter(ctx.root)
    except Exception as e:  # noqa: BLE001 - no catalog / graph: the sweep waits for refs
        return {"status": "pending", "why": f"needs the citation graph ({type(e).__name__}: {e})"}
    try:
        needs = prerequisites(ctx.root, bv, ctx.services, ctx.texts, sweep_where=sweep["where"])
        uns = ctx.services.unsupported()
        prof = _waits_for_unsupported(needs, uns) if needs and uns else None
        if prof:  # R12: the base arm is the default arm here
            return {"status": "blocked", "why": f"default arm needs profile {prof} (unsupported: "
                                                f"{uns[prof].get('reason') or ''})",
                    "key": _key(kind="blocked", sweep=S.sweep_sha256(sweep), base=base,
                                why=f"default arm needs profile {prof}")}
        if needs:
            return _pending({}, needs, ctx, sweep["id"])
        meta = _execute(ctx, [bv])
        if (meta.get(bv["name"]) or {}).get("status") != "ok":
            return {"status": "failed", "why": f"base arm: {(meta.get(bv['name']) or {}).get('reason')}"}
        lines = load_runs(ctx.runs_dir).get(bv["name"]) or {}
        judged = load_all_judgments(ctx.root / "bench")
        arms = S.expand(sweep, {"adopted": {"values": acc.get("values") or {}}}, base=base)
        scored: dict = {}
        for a in arms:
            val = a["values"]
            sc = scored.setdefault(a["name"], {})
            for qid, line in lines.items():
                if line.get("target") != "paper":
                    continue
                q = ctx.qmap.get(qid)
                if q is None:
                    continue
                ranked = list(line.get("pool") or [])
                rel = set((q.get("gold") or {}).get("paper_ids") or [])
                hits = {h.get("chunk_id"): h for h in line["hits"]}
                for cid, gr in (judged.get(qid) or {}).items():
                    if int(gr) >= 2 and cid in hits:
                        rel.add(hits[cid].get("paper_id"))
                ex = set(((q.get("exclude") or {}).get("paper_ids") or [])) | set(
                    ((q.get("exclude") or {}).get("citing_paper_ids") or []))
                if val.get("graph.enabled", True):
                    seeds = ranked[: int(val.get("graph.seeds", 10))]
                    more = g.expand(seeds, hops=int(val.get("graph.hops", 1)),
                                    per_seed=int(val.get("graph.per_seed", 50)),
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
    units = unit_components(ctx.queries, ctx.links)
    split, su = _split(ctx.root)
    if su:
        units.update({k: u for k, u in su.items() if k in units})
    ev = Evidence(scored=scored, qmap=ctx.qmap, units=units,
                  counts={k: v["counts"] for k, v in ctx.info["sets"].items()}, ops={}, split=split,
                  held_only={k for k, v in (ctx.info.get("sets") or {}).items() if v.get("held_out_only")} | {"qs-u"})
    sel = S.select(sweep, ev, arms)
    adoption = S.confirm(sweep, sel, ev)
    rec = _finish({"arms": [a["name"] for a in arms]}, sel, adoption, arms, jm, sweep)
    rec["key"] = key
    return rec


def _eval_check(ctx: _Ctx, sweep: dict, old=None) -> dict:
    """S-J: the judge's agreement with the human sheet (``bench/audit.json``: kappa ≥ ``threshold``)."""
    p = ctx.root / "bench" / "audit.json"
    if not p.is_file():
        return {"status": "pending", "why": "needs the audit sheets applied (paperparse-findbench audit-apply)"}
    a = json.loads(p.read_text(encoding="utf-8"))
    k = a.get("kappa")
    thr = float(sweep.get("threshold", 0.6))
    ok = k is not None and float(k) >= thr
    return {"status": "checked", "why": f"kappa {k} {'≥' if ok else '<'} {thr}", "kappa": k, "passed": ok,
            "key": _key(kind="check", audit=_file_digest(p))}


# --- the walk -------------------------------------------------------------------------------------

def _run_one(ctx: _Ctx, sweep: dict, base: dict, inv: dict, acc: dict, old: dict | None) -> dict:
    kind, rule = sweep["kind"], sweep.get("rule", "gain")
    if kind == "check":
        return _eval_check(ctx, sweep, old)
    if rule == "first_stage":
        return _eval_first_stage(ctx, sweep, base, inv, acc, old)
    if rule == "graph":
        return _eval_graph(ctx, sweep, base, inv, acc, old)
    if sweep.get("iterate"):
        return _iterate(ctx, sweep, base, inv, acc, old)
    rec = _eval_search(ctx, sweep, base, inv, acc, old=old if int(sweep.get("passes", 1)) == 1 else None)
    passes = int(sweep.get("passes", 1))
    if passes > 1:
        if old is not None and old.get("key") == rec.get("key") and old.get("status") in S.FINAL:
            return {**old, "_current": True}
        if rec.get("status") not in S.FINAL:
            return rec
        first = rec
        if rec.get("status") == "adopted":  # pass 2 around pass 1's winner
            base2 = apply_values(base, rec["adopted_values"], None, inv, ctx.build)
            rec2 = _eval_search(ctx, sweep, base2, inv, acc, pass_ref=rec["adopted_values"])
            if rec2.get("status") not in S.FINAL:
                return rec2  # pass 2 cannot finish now: the sweep stays pending / failed
            if rec2.get("status") != "adopted":  # pass 2 keeps pass 1's winner
                rec2.update(status="adopted", adopted_values=rec["adopted_values"], adopted_arm=rec["adopted_arm"],
                            adoption=rec["adoption"], why=f"pass 1: {rec.get('why')}; pass 2: {rec2.get('why')}")
            rec2["passes"] = [{k: first.get(k) for k in ("status", "adopted_arm", "why")},
                              {k: rec2.get(k) for k in ("status", "adopted_arm", "why")}]
            if first.get("dropped"):  # review: pass 1's dropped arms stay in the final record (S-F2)
                rec2["dropped"] = {**first["dropped"], **(rec2.get("dropped") or {})}
                rec2["not_applicable"] = {**(first.get("not_applicable") or {}), **(rec2.get("not_applicable") or {})}
            rec2["key"] = first["key"]
            return rec2
        rec["passes"] = [{k: rec.get(k) for k in ("status", "adopted_arm", "why")}]
    return rec


def _iterate(ctx: _Ctx, sweep: dict, base: dict, inv: dict, acc: dict, old: dict | None) -> dict:
    """S-T (ruling): adopt the first passing switch, then evaluate again around the new state with that switch held,
    until no candidate passes; each switch toggled at most once per run, at most ``MAX_ITERATE`` steps. Every
    evaluated step (the last, non-adopting one included) keeps its own key; the record's key hashes them all, so a
    change that touches only a later step's arms re-runs the sweep."""
    olds = list((old or {}).get("step_records") or [])

    def step(i, b_, **kw):
        prev = olds[i] if i < len(olds) else None
        r = _eval_search(ctx, sweep, b_, inv, acc, old=prev, **kw)
        cur = r.pop("_current", False)
        return r, cur
    first, cur = step(0, base)
    currents = [cur]
    records = [first]
    if first.get("status") != "adopted":
        if all(currents) and old and len(olds) == 1:
            return {**old, "_current": True}
        first["step_records"] = [{k: first.get(k) for k in ("key", "status", "adopted_values", "adopted_arm", "why")}]
        first["key"] = _key(kind="iterate", steps=[first.get("key")])
        return first
    values = dict(first["adopted_values"])
    ref0 = S.reference_values(sweep, {"adopted": {"values": acc.get("values") or {}}}, base)
    held = {p: values[p] for p in sweep["params"] if S._canon(values[p]) != S._canon(ref0[p])}
    steps = [{k: first.get(k) for k in ("adopted_arm", "why")}]
    last = first
    while len(records) < MAX_ITERATE and len(held) < len(sweep["params"]):
        base2 = apply_values(base, values, None, inv, ctx.build)
        rec, cur = step(len(records), base2, pass_ref=values, fix=dict(held))
        currents.append(cur)
        records.append(rec)
        if rec.get("status") not in S.FINAL:
            return rec  # a later step cannot finish now: the sweep stays pending / failed (retried)
        if rec.get("status") != "adopted":
            break
        new = {p: rec["adopted_values"][p] for p in sweep["params"]
               if S._canon(rec["adopted_values"][p]) != S._canon(values[p])}
        if not new:
            break
        values.update(new)
        held.update(new)
        steps.append({k: rec.get(k) for k in ("adopted_arm", "why")})
        last = rec
    if all(currents) and old and len(olds) == len(records):
        return {**old, "_current": True}
    out = dict(last)
    out.update(status="adopted", adopted_values=values, adopted_arm=steps[-1]["adopted_arm"], steps=steps,
               step_records=[{k: r.get(k) for k in ("key", "status", "adopted_values", "adopted_arm", "why")}
                             for r in records],
               key=_key(kind="iterate", steps=[r.get("key") for r in records]),
               why="; ".join(f"step {i + 1}: {st['adopted_arm']}" for i, st in enumerate(steps)))
    return out


MAX_ITERATE = 8


def _walk(ctx: _Ctx, scope: set, services: Services) -> None:
    """One pass over the sweeps in order (module notes)."""
    wr = WHERE_RANK[services.where]
    st = ctx.state
    acc = {"values": dict(ctx.acc0.get("values") or {}), "params": dict(ctx.acc0.get("params") or {})}
    for sweep in ctx.cfg["sweeps"]:
        sid = sweep["id"]
        old = st["sweeps"].get(sid)
        if sid not in scope:
            acc = _acc_add(acc, old or {})
            continue
        old = old or {}
        if WHERE_RANK[sweep["where"]] > wr:
            if old.get("status") not in S.FINAL:
                st["sweeps"][sid] = {**old, "status": "pending", "servers": [],
                                     "why": f"runs where {sweep['where']} (this run: --where {services.where})"}
            acc = _acc_add(acc, st["sweeps"][sid])
            continue
        bad = S.unknown_knobs(sweep)
        if bad:
            st["sweeps"][sid] = {"status": "blocked", "why": f"knob missing {', '.join(bad)}", "title": sweep["title"]}
            S.save_state(ctx.root, st)
            continue
        deps = [d for d in sweep["depends_on"] if _status(st, d) not in S.FINAL]
        if deps:
            st["sweeps"][sid] = {**old, "status": "pending", "why": f"needs {', '.join(deps)} first"}
            acc = _acc_add(acc, st["sweeps"][sid])
            continue
        base, inv = base_variant(ctx.root, ctx.store, acc, ctx.build)
        services.say(f"{sid}: {sweep['title']}")
        rec = _run_one(ctx, sweep, base, inv, acc, old)
        if rec.pop("_current", False):
            services.say(f"{sid}: {rec['status']} (current; not re-run)")
        else:
            rec.update(title=sweep["title"], sweep_sha256=S.sweep_sha256(sweep))
            rec.setdefault("judged", False)
            st["sweeps"][sid] = rec
            S.save_state(ctx.root, st)
            services.say(f"{sid}: {rec['status']} — {rec.get('why')}")
        acc = _acc_add(acc, st["sweeps"][sid])
    _publish(ctx.cfg, st, ctx.acc0)


def _recheck(ctx: _Ctx, services: Services) -> bool:
    """Rule 6 (module notes). Returns whether an adoption flipped (the walk is then repeated once)."""
    st = ctx.state
    if any(_status(st, s["id"]) not in S.FINAL for s in ctx.cfg["sweeps"]):
        return False
    _publish(ctx.cfg, st, ctx.acc0)
    final = {"values": st["adopted"]["values"], "params": st["adopted"]["params"]}
    rkey = _key(kind="recheck", state=final, sweeps=ctx.cfg.get("sha256"))
    if (st.get("recheck") or {}).get("key") == rkey and (st.get("recheck") or {}).get("done"):
        return False
    out, done, flipped = {}, True, False
    for sweep in [s for s in ctx.cfg["sweeps"] if s.get("recheck")]:
        sid = sweep["id"]
        prev = st["sweeps"].get(sid) or {}
        fix = {p: final["values"].get(p, sweep["default"][p]) for p in (sweep.get("recheck_fix") or [])}
        base, inv = base_variant(ctx.root, ctx.store, final, ctx.build)
        rec = _eval_search(ctx, sweep, base, inv, final, fix=fix, prefix=RECHECK_PREFIX)
        if rec.get("status") not in S.FINAL:
            out[sid] = {"status": "not run", "why": rec.get("why")}
            done = False
            continue
        before = prev.get("adopted_values") if prev.get("status") == "adopted" else None
        after = rec.get("adopted_values") if rec.get("status") == "adopted" else None
        changed = after is not None and S._canon(after) != S._canon(before)
        out[sid] = {"winner_before": before, "winner_after": after,
                    "interaction": "winner changed" if changed else
                    ("same winner" if after is not None or before is None else
                     "default kept under the final state (the adoption stands: never replaced without values)")}
        if changed:  # the re-run's winner replaces the record; later sweeps follow in the same run
            rec.update(interaction="winner changed (re-run under the final state)", key=prev.get("key"),
                       title=sweep["title"], sweep_sha256=S.sweep_sha256(sweep))
            st["sweeps"][sid] = rec
            flipped = True
    _publish(ctx.cfg, st, ctx.acc0)
    st["recheck"] = {"key": rkey if done and not flipped else None, "done": done and not flipped, "sweeps": out}
    S.save_state(ctx.root, st)
    return flipped


def evaluate(root: Path, store, cfg: dict, services: Services, *, only: Sequence[str] | None = None,
             queries=None, info=None, links=None, recheck: bool = True) -> dict:
    """Evaluate the sweeps (module notes); returns ``{sweeps: {id: record}, builds: [...], state, split}``."""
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
    acc0, cfg = starting_state(root, cfg)
    split_doc = SP.build(root, links=links, queries=queries, info=info)
    state = S.load_state(root)
    state["sweeps_sha256"] = cfg.get("sha256")
    state["split_sha256"] = split_doc["sha256"]
    state["start"] = acc0
    state["unsupported_profiles"] = services.unsupported()  # the marks in effect for this evaluation (R15)
    ctx = _Ctx(root, store, queries, info, links, services, state, cfg, split_doc, acc0)
    scope = {s["id"] for s in cfg["sweeps"] if not only or s["id"] in only}
    _walk(ctx, scope, services)
    if recheck and not only and _recheck(ctx, services):
        _walk(ctx, scope, services)  # dependents of a flipped sweep, once in this run
        st = ctx.state
        if all(_status(st, s["id"]) in S.FINAL for s in cfg["sweeps"]):
            _publish(cfg, st, acc0)
            st["recheck"] = {**(st.get("recheck") or {}), "key": _key(kind="recheck", state={
                "values": st["adopted"]["values"], "params": st["adopted"]["params"]}, sweeps=cfg.get("sha256")),
                "done": True}
    _publish(cfg, state, acc0)
    S.save_state(root, state)
    return {"sweeps": state["sweeps"], "builds": ctx.builds, "state": state, "cfg": cfg, "split": {
        k: split_doc.get(k) for k in ("sha256", "counts", "components", "largest_component_share")}}


# --- builds (drive) --------------------------------------------------------------------------------

def perform_build(root: Path, b: dict, services: Services) -> str:
    """Run one build request; returns a short note. ``BuildRefused`` / ``StageError`` reach the caller."""
    from . import sweep_index as SI
    k = b["kind"]
    if k == "lex":
        r = SI.lex_variant(root, b["name"], b["tokenizer"])
    elif k == "chunk":
        r = SI.chunk_variant(root, b["name"], b["max_tokens"], b["overlap"])
    elif k == "ctx":
        from paperparse_ext.index.layout import Layout
        from paperparse_ext.index.stages import run_stage
        code, _ = run_stage(Layout(root), "ctx", options={"endpoint": services.llm_urls() or None})
        if code != 0:
            raise SI.BuildRefused(f"run ctx ended with exit {code}")
        r = {"built": True}
    elif k == "embed":
        r = SI.chunk_vectors(root, b["model"], b.get("variant"), endpoints=services.embed_urls(b["model"]) or None,
                             text_form=b.get("text_form") or "hdr")
    elif k == "derive":
        r = SI.derive_stage(root, b["model"], text_form=b.get("text_form") or "hdr", variant=b.get("variant"),
                            dims=b.get("dims"), int8=bool(b.get("int8")))
    elif k == "ann":
        r = SI.ann_grid(root, b["model"], b["grid"], types=b.get("types"), text_form=b.get("text_form") or "hdr",
                        variant=b.get("variant"), dims=b.get("dims"), int8=bool(b.get("int8")))
        r = {"vector_set": r["vector_set"], "rows": len(r["rows"])}
    else:
        raise ValueError(f"unknown build {k!r}")
    return f"{k} {b.get('name') or b.get('model') or ''}: {r}"


def _build_runnable(b: dict, services: Services, root: Path) -> tuple[bool, str]:
    if WHERE_RANK[b.get("where") or "S"] > WHERE_RANK[services.where]:
        return False, f"runs where {b.get('where')}"
    if b["kind"] == "ctx" and not services.llm_urls():
        return False, f"needs scripts/serve-model.sh {services.llm_profile() or 'llm-qwen3.8-27b'} start"
    if b["kind"] == "embed":
        from paperparse_ext.corpus import models
        if not services.embed_urls(b["model"]):
            return False, f"needs scripts/serve-model.sh {models.spec(b['model']).serve_profile} start"
        if b.get("text_form") == "hdr_llm" and not _stage_current(root, "ctx"):
            return False, "needs run ctx first (its sentences)"
    return True, ""


def drive(root: Path, *, sweeps_file: Path | None = None, only=None, where: str = "S", judge: str | None = None,
          judge_endpoints=None, allow_hosted: bool = False, max_usd: float = 0.0, rounds: int = 8,
          log: Callable | None = None, check_preflight: bool = True) -> tuple[int, dict]:
    """The one command (module notes). Returns ``(exit code, summary)``."""
    from paperparse_ext.index.layout import Layout, repo_root
    from paperparse_ext.index.stages import StageError, run_stage
    root = Path(root)
    say = log or (lambda m: None)
    if not (root / "index.json").is_file():
        return EXIT_NOT_FOUND, {"error": {"code": "not_found", "message": f"no index.json in {root}"}}
    judge = judge or default_judge(where)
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
    built, refused, failed_builds = [], [], []
    for _ in range(max(1, rounds)):
        services = Services(root, **{**dict(where=where, judge=judge, judge_endpoints=judge_endpoints,
                                            allow_hosted=allow_hosted, max_usd=max_usd, log=say),
                                     **(TEST_SERVICES or {})})
        try:
            code, rep = run_stage(Layout(root), "sweeps", redo=True, options=opts)
        except StageError as e:
            return e.exit_code, {"error": {"code": e.code, "message": str(e)}}
        builds = ((rep.get("numbers") or {}).get("builds") or [])
        did = False
        seen = set()
        refused = []
        for b in builds:
            bk = S._canon({k: v for k, v in b.items() if k != "sweep"})
            if bk in seen:
                continue
            seen.add(bk)
            ok, why = _build_runnable(b, services, root)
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
    summary = {"statuses": statuses, "built": built, "builds_waiting": refused, "builds_failed": failed_builds,
               "next": _gpu_next(root, next_server(state, scope)), "report": "reports/sweeps.md"}
    if failed or failed_builds:
        return S.EXIT_FAILED, summary
    if pending:
        return S.EXIT_PENDING, summary
    return S.EXIT_OK, summary


def _gpu_next(root: Path, cmd: str | None) -> str | None:
    """``cmd`` with the ``PP_GPUS=…`` prefix of ``index.json: gpu_layout`` on a ``serve-model.sh … start`` (PKG-185)."""
    try:
        from paperparse_ext.index.config import with_gpu_prefix
        from paperparse_ext.index.layout import read_config
        return with_gpu_prefix(cmd, read_config(root))
    except (OSError, ValueError):
        return cmd


def next_server(state: dict, scope: Sequence[str]) -> str | None:
    """The next action: start the first pending sweep's server, or — when that server already runs — the
    exact command it waits for. A profile marked unsupported (``state.unsupported_profiles``) is never named."""
    marked = set(state.get("unsupported_profiles") or {})
    for sid in scope:
        st = state["sweeps"].get(sid) or {}
        if st.get("status") != "pending":
            continue
        down = [s for s in st.get("servers") or [] if s not in (st.get("servers_up") or []) and s not in marked]
        if down:
            prof = down[0] if down[0] != "llm" else "llm-qwen3.8-27b"
            return f"{sid}: scripts/serve-model.sh {prof} start"
        if st.get("commands"):
            return f"{sid}: {st['commands'][0]}"
    return None


# --- plan, preflight, estimates ---------------------------------------------------------------------

def hosted_estimate(root: Path, cfg: dict, *, only=None, strict: bool = False) -> dict:
    """Dollars to embed the hosted comparison arms that lack vectors (characters of the ``chunk-dense`` kinds of the
    hosted subset's papers — every paper without a subset file — / 4 tokens × the price of the mode the embed stage
    would use × 1.25), per arm. ``strict``: an unreadable corpus raises (never a silent $0)."""
    from paperparse_ext.corpus import models
    from paperparse_ext.corpus.search import DEFAULT_KINDS
    from paperparse_ext.corpus.vectors import slug

    from .hosted_subset import hosted_config, load_subset, subset_path
    root = Path(root)
    sub, sub_note = None, None
    if subset_path(root).is_file():
        try:
            sub = set(load_subset(subset_path(root))["paper_ids"])
        except ValueError as e:
            sub_note = str(e)
    try:
        import sqlite3
        con = sqlite3.connect(f"file:{root / 'corpus.sqlite'}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT paper_id, coalesce(sum(length(coalesce(header,'')) + length(coalesce(body,''))), 0) "
                               f"FROM chunk WHERE kind IN ({','.join('?' * len(DEFAULT_KINDS))}) GROUP BY paper_id",
                               list(DEFAULT_KINDS)).fetchall()
            chars = int(sum(int(n or 0) for p, n in rows if sub is None or p in sub))
        finally:
            con.close()
    except Exception as e:  # noqa: BLE001 - no database: no estimate
        if strict:
            raise ValueError(f"hosted estimate: corpus.sqlite unreadable ({type(e).__name__}: {e})")
        chars = 0
    try:
        mode = hosted_config(_index_cfg(root))["mode"]
    except ValueError:
        mode = "batch"
    out = {}
    for s in cfg["sweeps"]:
        if only and s["id"] not in only:
            continue
        for c in s.get("comparison") or []:
            mid = c.get("embedder")
            if not mid or models.spec(mid).local:
                continue
            sp = models.spec(mid)
            have = (root / "vectors" / slug(mid) / "meta.json").is_file()
            batch = bool(sp.batch_price_per_token) and (mode == "batch" or not sp.openrouter_ok)
            price = sp.batch_price_per_token if batch else sp.price_per_token
            usd = 0.0 if have else chars / 4.0 * price * 1.25
            idx = shlex_index(root)
            papers = f" --papers {idx}/bench/hosted-subset.json" if sub is not None else ""
            cmd = (f"paperparse-index embed-batch prepare --model {mid}{papers} --max-usd X --index {idx} (then the "
                   f"harness skill, then embed-batch ingest)" if batch else
                   f"paperparse-index run embed --model {mid}{papers} --max-usd X --index {idx}")
            out[mid] = {"vectors_present": have, "usd": round(usd, 4), "price_per_token": price,
                        "mode": "batch" if batch else "interactive", "command": None if have else cmd}
    return {"arms": out, "total_usd": round(sum(x["usd"] for x in out.values()), 4), "corpus_chars": chars,
            "kinds": list(DEFAULT_KINDS), "subset_papers": len(sub) if sub is not None else None,
            "subset_note": sub_note, "ceiling_usd": S.HOSTED_CEILING_USD}


def _index_cfg(root: Path) -> dict:
    try:
        return json.loads((Path(root) / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def free_bytes(root: Path) -> int:
    """Free bytes on the index's filesystem (the preflight's disk probe; tests replace it)."""
    return shutil.disk_usage(root).free


def preflight(root: Path, cfg: dict, *, where: str = "S", allow_hosted: bool = False, max_usd: float = 0.0,
              only=None) -> dict:
    """Checks before a run: benchsets passed, the ladder's first pass (C-rules PKG-181 run order; a warning on
    the laptop), ``serve/vllm.lock``, the reference vectors of every local embedder a sweep may embed with, the
    rerank smoke references, free disk, the hosted estimate (``--allow-hosted``: hosted arms read vectors made
    beforehand by the embed stage under its own cap)."""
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
        from paperparse_ext.index.refvec import refvec_source
        embedders = sorted({m for s in scope for m in (s["params"].get("embedder") or []) if models.spec(m).local}
                           | {n.split(":", 1)[1] for s in scope for n in (s["needs"] if isinstance(s["needs"], list)
                                                                           else [s["needs"]]) if n.startswith("embed:")})
        # an MRL width cut ``<base>@<dims>`` is smoked against the base model's file (index.refvec)
        src = {m: refvec_source(m) for m in embedders if m in models.MODELS or refvec_source(m)[1]}
        miss = [m for m, (p, _) in src.items() if not p.is_file()]
        checks["refvec_missing"] = miss
        for m in miss:
            mk = m if src[m][1] is None else models.split_id(m)[0]
            errors.append(f"no reference vectors for {m}: paperparse-index refvec make --model {mk} --weights <dir>")
        rr_models = sorted({m for s in scope for m in (s["params"].get("rerank_model") or []) if m not in (None, "none")})
        from paperparse_ext.index.rerank_smoke import load_smoke, reference_supported
        try:
            refs = load_smoke().get("reference") or {}
        except Exception as e:  # noqa: BLE001 - no smoke file: every rerank model lacks its reference
            refs = {}
            warnings.append(f"rerank smoke file unreadable ({e})")
        nref = [m for m in rr_models if reference_supported(m) and m not in refs]
        checks["rerank_reference_missing"] = nref
        for m in nref:
            errors.append(f"no rerank smoke reference for {m}: paperparse-index rerank-smoke --profile <p> "
                          f"--make-reference --weights <dir>")
    try:
        from paperparse_ext.index.unsupported import unsupported_profiles
        marked = unsupported_profiles(root)
    except Exception:  # noqa: BLE001 - unreadable marks: none
        marked = {}
    checks["unsupported_profiles"] = marked
    for p_, m in marked.items():
        warnings.append(f"profile {p_} is marked unsupported ({m.get('source')}): {m.get('reason')} — the arms that "
                        f"wait for it are dropped (not applicable); it is never started")
    need_bytes = _disk_estimate(root, scope)
    free = free_bytes(root)
    checks["disk"] = {"free_bytes": free, "needed_bytes": need_bytes}
    if free < need_bytes + BYTES_MARGIN:
        errors.append(f"free disk {free / 1e9:.1f} GB < estimated {need_bytes / 1e9:.1f} GB + 1 GB margin")
    try:
        est = hosted_estimate(root, cfg, only=only, strict=allow_hosted)
    except ValueError as e:
        errors.append(str(e))
        est = {"arms": {}, "total_usd": None}
    checks["hosted"] = est
    if est.get("total_usd"):
        missing = [m for m, x in est["arms"].items() if not x["vectors_present"]]
        scope = ("the hosted subset's papers" if est.get("subset_papers") else
                 "the full pilot (no bench/hosted-subset.json yet: the subset cuts it)")
        cmds = sorted({(x.get("command") or "").split(" --model")[0] for x in est["arms"].values() if x.get("command")})
        how = " or ".join(cmds) or "paperparse-index embed-batch prepare"
        if not allow_hosted:
            warnings.append(f"hosted comparison arms are not run without --allow-hosted; their vectors would cost "
                            f"${est['total_usd']:.2f} [est., {scope}] through {how}")
        else:
            errors.append(f"hosted comparison arms {missing} have no vectors: make them first ("
                          f"{'; '.join(x['command'] for m, x in sorted(est['arms'].items()) if x.get('command'))}; "
                          f"estimate ${est['total_usd']:.2f} for {scope}), or drop --allow-hosted if that exceeds the cap")
            if est["total_usd"] > max_usd:
                errors.append(f"hosted estimate ${est['total_usd']:.2f} > --max-usd {max_usd:g}: drop --allow-hosted")
    return {"errors": errors, "warnings": warnings, "checks": checks}


def _adopted_arm(root: Path) -> str | None:
    """The dense arm the sweeps work on: the sweeps' adoption, else the ladder's choice."""
    try:
        v = (S.load_state(root).get("adopted") or {}).get("values") or {}
        if v.get("embedder"):
            return v["embedder"]
        from .ladder import load_state
        return (load_state(root).get("chosen") or {}).get("arm")
    except Exception:  # noqa: BLE001 - no state: unknown
        return None


def _disk_estimate(root: Path, scope) -> int:
    """Bytes the sweeps' artefacts may add, without those that exist and counting each directory once: derived
    vector forms per expanded (embedder, width, precision), binary codes, lexical variant databases, chunk-variant
    shards, databases and vectors (the arm's own width; rows scaled by 400 / passage size and the overlap), and
    ann builds (the adopted set's own rows and width)."""
    from paperparse_ext.corpus import models
    from paperparse_ext.corpus.vectors import slug
    root = Path(root)
    db = (root / "corpus.sqlite").stat().st_size if (root / "corpus.sqlite").is_file() else 0
    meta: dict = {}
    vdir = root / "vectors"
    for d in vdir.iterdir() if vdir.is_dir() else []:
        try:
            m = json.loads((d / "meta.json").read_text())
            meta[d.name] = (int(m.get("n") or 0), int(m.get("dim") or 0))
        except (OSError, ValueError):
            continue
    n_any = max((n for n, _ in meta.values()), default=0)
    arm = _adopted_arm(root) or models.LOCAL_ARMS[0]
    build = build_defaults(root) or {}
    bck = build.get("chunking") or {"max_tokens": 400, "overlap": 0.0}
    seen: set = set()
    total = 0

    def add(key: str, nbytes: int, exists: bool):
        nonlocal total
        if key in seen or exists:
            return
        seen.add(key)
        total += int(nbytes)
    for s in scope:
        p = s["params"]
        if "embedder" in p or "dims" in p or "precision" in p:
            for a in S.expand(s, {}):
                v = a["values"]
                mid = v.get("embedder", arm)
                if not mid or not models.spec(mid).local:
                    continue
                n, width = meta.get(slug(mid), (n_any, models.spec(mid).native_dim or 1024))
                width = width or models.spec(mid).native_dim or 1024
                dims = v.get("dims")
                dims = width if dims in (None, "native") or int(dims) >= width else int(dims)
                prec = v.get("precision", "float16")
                name = slug(mid) + (f"@{dims}" if dims != width else "")
                if prec == "binary":
                    add(f"ann/{name}/binary", n * dims // 8, (root / "ann" / name / "binary" / "sign").is_dir())
                    if name != slug(mid):
                        add(f"vectors/{name}", n * dims * 2, (vdir / name).is_dir())
                else:
                    name += ".i8" if prec == "int8" else ""
                    if name != slug(mid):
                        add(f"vectors/{name}", n * dims * 2, (vdir / name).is_dir())
        for t in p.get("tokenizer") or []:
            nm = S.lex_variant_name(t, build.get("tokenizer"))
            if nm:
                add(f"corpus.{nm}.sqlite", db, (root / f"corpus.{nm}.sqlite").is_file())
        if "chunk.max_tokens" in p:
            n, width = meta.get(slug(arm), (n_any, models.spec(arm).native_dim or 1024))
            width = width or models.spec(arm).native_dim or 1024
            for mt in p["chunk.max_tokens"]:
                for ov in p.get("chunk.overlap") or [0.0]:
                    nm = S.chunk_variant_name(mt, ov)
                    if nm == S.chunk_variant_name(bck["max_tokens"], bck["overlap"]):  # the build's own chunks/
                        continue
                    scale = 400.0 / float(mt) * (1.0 + float(ov))
                    add(f"chunks.{nm}", db * scale, (root / f"chunks.{nm}").is_dir())
                    add(f"corpus.chunks.{nm}.sqlite", db * scale, (root / f"corpus.chunks.{nm}.sqlite").is_file())
                    add(f"vectors/{slug(arm)}+{nm}", n * scale * width * 2, (vdir / f"{slug(arm)}+{nm}").is_dir())
        if s.get("rule") == "first_stage":
            n, dim = meta.get(slug(arm), (n_any, models.spec(arm).native_dim or 1024))
            dim = dim or 1024
            for t in p.get("ann.type") or []:
                if t == "hnsw":
                    for m in p.get("ann.hnsw.M") or [32]:
                        for efc in p.get("ann.hnsw.efConstruction") or [200]:
                            key = f"M{m}-efc{efc}"
                            add(f"ann/{slug(arm)}/hnsw/{key}", n * (dim + 2 * int(m) * 4),
                                (root / "ann" / slug(arm) / "hnsw" / key).is_dir())
                elif t == "ivfpq":
                    for nl in p.get("ann.ivfpq.nlist") or [16384]:
                        for m in p.get("ann.ivfpq.m") or [128]:
                            key = f"nlist{nl}-m{m}"
                            add(f"ann/{slug(arm)}/ivfpq/{key}", n * int(m) + int(nl) * dim * 4,
                                (root / "ann" / slug(arm) / "ivfpq" / key).is_dir())
                else:
                    add(f"ann/{slug(arm)}/binary", n * dim // 8, (root / "ann" / slug(arm) / "binary" / "sign").is_dir())
    return int(total)


def plan(root: Path, cfg: dict, *, where: str = "S", allow_hosted: bool = False, max_usd: float = 0.0,
         only=None) -> dict:
    """The ordered list: sweep, status, arms, what it needs, estimated CPU seconds (measured ladder latency ×
    arms × queries) and GPU-hours (the design's estimate), plus the preflight."""
    from .judge import load_runs
    root = Path(root)
    state = S.load_state(root)
    _, cfg = starting_state(root, cfg)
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
        arms = S.expand(s, state)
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
                     "unknown_knobs": S.unknown_knobs(s)})
    pf = preflight(root, cfg, where=where, allow_hosted=allow_hosted, max_usd=max_usd, only=only)
    return {"sweeps_sha256": cfg.get("sha256"), "where": where, "queries": nq, "measured_p50_ms": p50,
            "est_gpu_hours_total": round(gpu_total, 2), "est_cpu_hours_total": round(cpu_total / 3600.0, 3),
            "estimates_note": "GPU-hours are the design's [est.] figures; CPU seconds = arms × queries × the "
                              "ladder's measured p50 latency (none measured: null)",
            "sweeps": rows, "preflight": pf, "unsupported_profiles": pf["checks"].get("unsupported_profiles") or {},
            "next": _gpu_next(root, next_server({**state, "unsupported_profiles": {
                **(state.get("unsupported_profiles") or {}), **(pf["checks"].get("unsupported_profiles") or {})}},
                [r["id"] for r in rows]))}


def bundle(root: Path, out: Path) -> dict:
    """The results to copy back (no vectors, no run lines): the sweep reports, the state, the split, the sweep
    runs' meta, the stage manifest and log — a tar.gz. ValueError when there is no sweep state to bundle."""
    import tarfile
    root = Path(root)
    if not (root / S.STATE_FILE).is_file():
        raise ValueError(f"nothing to bundle: no {S.STATE_FILE} in {root} (run sweeps first)")
    rels = ["reports/sweeps.md", "reports/sweeps.json", "reports/sweeps-detail.json", S.STATE_FILE,
            "bench/sets/split.json", f"{S.RUNS_DIR}/run-meta.json", "state/sweeps.json", "reports/bench.md",
            "logs/sweeps.log"]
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
