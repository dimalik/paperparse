"""S8 ``embed``: chunk-stage records → float16 vector shards through OpenAI-compatible endpoints
(design §4.3, gate G-EMB; PKG-173).

``run embed --model ID [--text-form FORM] [--endpoint URL]… [--workers N] [--max-usd X] [--variant NAME]``

One run per configuration (``INSTANCES``): the instance ``embed.<dir>`` writes ``vectors/<dir>/``
with ``<dir>`` = ``slug(model_id)`` [``+<form>`` unless ``hdr``] [``+<variant>``], and has its own
manifest, report and log (``state/embed.<dir>.json``, ``reports/embed.<dir>.{json,md}``).
``index.json: embedders`` (model ids) lists the instances ``gate pilot`` requires.

Input: the shards the ``chunk`` manifest lists (``chunks/shard-NNNN.jsonl.gz``, one line per paper
with its records; ``--variant NAME``: ``chunks.<NAME>/`` and manifest ``chunk.<NAME>``). Per record
the text is ``text_embed`` (form ``hdr``) or ``text_forms.<form>``; kinds are ``index.json:
dense_kinds`` (default every base kind) and, for equations, ``equation_dense`` (``all`` |
``numbered`` | ``none``). Empty texts are skipped and counted. Within a shard texts are de-duplicated
by sha256 and sorted by length into requests of ≤ 64 texts and ≤ 60 000 estimated tokens; vectors
go back in record order: ``vectors/<dir>/shard-NNNN.{f16,ids}.npy`` (``corpus.vecstore``).

Endpoints: ``--endpoint`` URLs, else the running servers of the model's serve profile
(``$PAPERPARSE_EMBED_ENDPOINT`` or ``scripts/serve-model.sh <profile> status``); ``workers`` threads
per endpoint (local ≤ 32, hosted ≤ 4). An endpoint failing 3 requests in a row is dropped; none
left → exit 5 (finished shards stay; rerun the same command). HTTP 429 waits and retries; HTTP 400
on a batch splits it. Local endpoints get the registry's token limit as ``truncate_prompt_tokens``;
hosted texts are cut by characters (limit × 3, ≤ 16 000).

Hosted comparison arms (OpenAI 3-small / 3-large, gemini-embedding-001 — no other hosted model) run
only with ``--max-usd`` (≤ the arm's approved cap), a key, and an ``index.json`` with ``sample`` set
(no flag overrides this). The live price is read first; it must not exceed the registry price ×
1.2, and the estimate must not exceed ``--max-usd`` (exit 2 otherwise). Spend books to
``Budget(scope="bulk")``; a cap reached mid-run stops the stage (exit 2), finished shards kept.

Smoke (local): before the first shard each endpoint embeds ``serve/refvec/<slug>.json``; the
smallest cosine must be ≥ 0.99, else exit 5 before any shard is written. The vLLM version each
endpoint reports must equal ``serve/vllm.lock``.

Checks: vectors account for exactly the selected non-empty records (id sets and order per shard;
blocking); norms within 1 ± 0.001; no NaN / inf; smoke ≥ 0.99 and the vLLM version = the lock
(local; blocking); identical texts in different shards give (nearly) identical vectors (sampled;
advisory). Numbers: texts and tokens per second per endpoint, cut inputs, seconds, versions, spend.

Heavy modules (NumPy, the embedding client) are imported inside functions. The code hash is this
module plus ``VECTORS_FORMAT`` and ``EMBED_FORMAT``; the model's registry fields are inputs.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import queue
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path

from .layout import Layout, repo_root
from .stages import (EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult, load_manifest,
                     stage_current)

__all__ = ["STAGE", "BATCH_TEXTS", "BATCH_TOKENS", "HOSTED_CAPS", "vector_dir_name", "iter_records",
           "make_batches", "lock_version", "TRANSPORT"]

NAME = "embed"
ORDER = 80
NEEDS = ["chunk"]
INSTANCES = True

BATCH_TEXTS = 64
BATCH_TOKENS = 60_000
MAX_CONSECUTIVE_FAILURES = 3
MAX_429_WAITS = 20
LOCAL_THREADS_MAX = 32
HOSTED_THREADS_MAX = 4
PRICE_TOLERANCE = 1.2
NORM_TOL = 0.001
MIN_DUP_COSINE = 0.999
DUP_SAMPLE = 1000
DEFAULT_DENSE_KINDS = ("paper", "passage", "table", "equation", "figure")
EQUATION_MODES = ("all", "numbered", "none")
# Hosted comparison arms and their approved per-command caps (design §0.5, user decision U2).
HOSTED_CAPS = {"openai/text-embedding-3-small": 4.0, "openai/text-embedding-3-large": 22.0,
               "google/gemini-embedding-001": 26.0}
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
TRANSPORT = None  # tests: a fake ``(url, body | None, key | None) -> (status, json)``; None = HTTP


def vector_dir_name(model_id: str, text_form: str = "hdr", variant: str | None = None) -> str:
    from .refvec import slug
    d = slug(model_id)
    if text_form != "hdr":
        d += f"+{text_form}"
    if variant:
        d += f"+{variant}"
    return d


def lock_version() -> str | None:
    try:
        return json.loads((repo_root() / "serve" / "vllm.lock").read_text(encoding="utf-8")).get("vllm")
    except (OSError, ValueError):
        return None


def _text(c: dict, form: str) -> str:
    if form == "hdr":
        return c.get("text_embed") or ""
    return ((c.get("text_forms") or {}).get(form)) or ""


def iter_records(path: Path, kinds, equation_dense: str, form: str):
    """``(chunk_id, text_sha256, text)`` of every selected record of a chunk shard, in order
    (empty texts included: the caller counts and skips them)."""
    kinds = set(kinds)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            for c in json.loads(line).get("chunks") or []:
                k = c.get("kind")
                if k not in kinds:
                    continue
                if k == "equation" and (equation_dense == "none" or
                                        (equation_dense == "numbered" and not (c.get("meta") or {}).get("number"))):
                    continue
                t = _text(c, form)
                sha = c.get("text_sha256") if form == "hdr" and c.get("text_sha256") else \
                    hashlib.sha256(t.encode("utf-8")).hexdigest()
                yield c["chunk_id"], sha, t


def make_batches(items: list[tuple[str, str]], est, max_texts: int = BATCH_TEXTS,
                 max_tokens: int = BATCH_TOKENS) -> list[list[tuple[str, str]]]:
    """``[(sha, text)]`` sorted by length → requests of ≤ ``max_texts`` texts and ≤ ``max_tokens``."""
    out, cur, tok = [], [], 0
    for sha, text in items:
        t = est(text)
        if cur and (len(cur) >= max_texts or tok + t > max_tokens):
            out.append(cur)
            cur, tok = [], 0
        cur.append((sha, text))
        tok += t
    if cur:
        out.append(cur)
    return out


# --- endpoint pool ------------------------------------------------------------------------------

class _Endpoint:
    def __init__(self, url: str, embedder):
        self.url = url
        self.embedder = embedder
        self.fails = 0
        self.dropped = False
        self.texts = 0
        self.tokens0 = 0
        self.busy = 0.0
        self.requests = 0
        self.last_error = ""


class _Stop(Exception):
    pass


def _run_pool(endpoints: list[_Endpoint], batches: list[list[tuple[str, str]]], threads: int, log) -> dict:
    """Embed every batch; ``{sha: float32 vector}``. Raises ``StageError`` (exit 5) when every endpoint
    was dropped, re-raises ``CapExceeded``."""
    from ..corpus.embed import EmbedError
    from ..corpus.spend import CapExceeded

    work: queue.Queue = queue.Queue()
    for b in batches:
        work.put(b)
    out: dict = {}
    lock = threading.Lock()
    pending = [len(batches)]
    errors: list[BaseException] = []
    stop = threading.Event()

    def worker(ep: _Endpoint):
        waits = 0
        while not stop.is_set():
            if ep.dropped:
                return
            try:
                b = work.get(timeout=0.05)
            except queue.Empty:
                with lock:
                    if pending[0] == 0:
                        return
                continue
            t0 = time.monotonic()
            try:
                m = ep.embedder.embed_texts([t for _, t in b])
            except CapExceeded as e:
                with lock:
                    errors.append(e)
                stop.set()
                return
            except EmbedError as e:
                st = getattr(e, "status", None)
                if st == 400 and len(b) > 1:  # one bad input: split, retry the halves
                    h = len(b) // 2
                    with lock:
                        pending[0] += 1
                    work.put(b[:h])
                    work.put(b[h:])
                    continue
                if st == 429 and waits < MAX_429_WAITS:
                    waits += 1
                    work.put(b)
                    time.sleep(min(60.0, 2.0 ** min(waits, 6)) / 4)
                    continue
                with lock:
                    ep.fails += 1
                    ep.last_error = str(e)[:300]
                    if ep.fails >= MAX_CONSECUTIVE_FAILURES and not ep.dropped:
                        ep.dropped = True
                        log(f"endpoint {ep.url} dropped after {ep.fails} failed requests in a row: {ep.last_error}")
                work.put(b)
                continue
            dt = time.monotonic() - t0
            with lock:
                waits = 0
                ep.fails = 0
                ep.requests += 1
                ep.texts += len(b)
                ep.busy += dt
                for i, (sha, _) in enumerate(b):
                    out[sha] = m[i]
                pending[0] -= 1
                if pending[0] == 0:
                    stop.set()

    ths = [threading.Thread(target=worker, args=(ep,), daemon=True, name=f"embed-{i}-{j}")
           for i, ep in enumerate(endpoints) for j in range(threads)]
    for t in ths:
        t.start()
    while any(t.is_alive() for t in ths):
        for t in ths:
            t.join(timeout=0.2)
        with lock:
            if all(ep.dropped for ep in endpoints) and pending[0] > 0:
                stop.set()
    if errors:
        raise errors[0]
    if pending[0] > 0:
        raise StageError("service", "every endpoint failed 3 requests in a row; finished shards are kept. Check "
                                    "the servers (serve-model.sh <profile> status, logs) and rerun the same command. "
                                    f"Last errors: {[ep.last_error for ep in endpoints]}", EXIT_SERVICE)
    return out


# --- the stage ----------------------------------------------------------------------------------

class EmbedStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    config_keys = ("dense_kinds", "equation_dense")
    formats = ("VECTORS_FORMAT", "EMBED_FORMAT")
    options = ("model", "text_form", "endpoint", "max_usd", "variant")

    model_id: str | None = None
    text_form = "hdr"
    variant: str | None = None
    endpoints_opt: list | None = None
    max_usd: float | None = None

    # --- configuration ------------------------------------------------------------------------

    @staticmethod
    def _spec(model: str):
        from ..corpus import models
        try:
            sp = models.spec(model)
        except ValueError as e:
            raise StageError("usage", str(e), EXIT_USAGE)
        if not sp.known:
            raise StageError("usage", f"model {model!r} is not in the registry (corpus/models.py); known: "
                                      f"{sorted(models.MODELS)}", EXIT_USAGE)
        return sp

    def validate_options(self, options: dict, cfg: dict) -> None:
        model = options.get("model") or self.model_id
        if not model:
            raise StageError("usage", "embed needs --model ID (e.g. qwen3-embedding-0.6b)", EXIT_USAGE)
        sp = self._spec(model)
        form = options.get("text_form") or "hdr"
        if not _NAME_RE.match(form):
            raise StageError("usage", f"bad text form {form!r}", EXIT_USAGE)
        var = options.get("variant")
        if var is not None and (not _NAME_RE.match(var) or var == "hdr"):
            raise StageError("usage", f"bad variant name {var!r} (lower case letters, digits, '-', '_')", EXIT_USAGE)
        kinds = cfg.get("dense_kinds")
        if kinds is not None and (not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds)):
            raise StageError("usage", "index.json dense_kinds must be a list of record kinds", EXIT_USAGE)
        if (cfg.get("equation_dense") or "all") not in EQUATION_MODES:
            raise StageError("usage", f"index.json equation_dense must be one of {list(EQUATION_MODES)}", EXIT_USAGE)
        if sp.local:
            if options.get("max_usd") is not None:
                raise StageError("usage", f"{model} is local ($0); --max-usd is for hosted comparison arms", EXIT_USAGE)
            return
        # hosted: a comparison arm on a sample index, an explicit cap within the approved one, a key
        cap = HOSTED_CAPS.get(sp.name)
        if cap is None:
            raise StageError("usage", f"{model} is not a hosted comparison arm; allowed: {sorted(HOSTED_CAPS)}",
                             EXIT_USAGE)
        mx = options.get("max_usd")
        if mx is None:
            raise StageError("usage", f"{model} is a paid hosted arm: give --max-usd (at most {cap:g})", EXIT_USAGE)
        if not (0 < float(mx) <= cap):
            raise StageError("usage", f"--max-usd {mx:g} is outside (0, {cap:g}], the approved cap for {sp.name}",
                             EXIT_USAGE)
        if not cfg.get("sample"):
            raise StageError("usage", "hosted arms run only on a sample index (index.json sample is not set); "
                                      "embedding the full corpus with a hosted model is not in the plan", EXIT_USAGE)
        if options.get("endpoint"):
            raise StageError("usage", "--endpoint is for local servers; a hosted arm always uses OpenRouter",
                             EXIT_USAGE)
        from ..corpus.embed import load_key
        if not load_key():
            raise StageError("usage", "no OpenRouter key (OPENROUTER_API_KEY or the key file) for a hosted arm",
                             EXIT_USAGE)

    def instance(self, options: dict, cfg: dict) -> "EmbedStage":
        model = options.get("model")
        if not model:
            raise StageError("usage", "embed needs --model ID", EXIT_USAGE)
        sp = self._spec(model)
        st = copy.copy(self)
        st.model_id = sp.model_id
        st.text_form = options.get("text_form") or "hdr"
        st.variant = options.get("variant") or None
        st.endpoints_opt = list(options.get("endpoint") or []) or None
        st.max_usd = float(options["max_usd"]) if options.get("max_usd") is not None else None
        st.vecdir = vector_dir_name(st.model_id, st.text_form, st.variant)
        st.name = f"{NAME}.{st.vecdir}"
        st.variant_of = NAME
        st.instance_options = {"model": st.model_id, "text_form": st.text_form, "variant": st.variant}
        return st

    def required_instances(self, cfg: dict) -> list[str]:
        from ..corpus import models
        out = []
        for m in cfg.get("embedders") or []:
            try:
                out.append(f"{NAME}.{vector_dir_name(models.spec(m).model_id)}")
            except ValueError:
                out.append(f"{NAME}.{m}")
        return out

    @property
    def spec(self):
        return self._spec(self.model_id)

    @property
    def chunk_stage(self) -> str:
        return "chunk" if not self.variant else f"chunk.{self.variant}"

    def chunk_dir(self, L: Layout) -> Path:
        return L.chunks if not self.variant else L.root / f"chunks.{self.variant}"

    def inputs(self, ctx: Context) -> dict:
        ins = {"config": {k: ctx.cfg.get(k) for k in self.config_keys}, "needs": {}}
        man = load_manifest(ctx.layout, self.chunk_stage) or {}
        ins["needs"][self.chunk_stage] = {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                                          for k, v in sorted((man.get("shards") or {}).items())}
        if self.model_id:
            sp = asdict(self.spec)
            sp.pop("note", None)
            ins["instance"] = {"model": sp, "text_form": self.text_form, "variant": self.variant}
        return ins

    def outputs(self, ctx):
        return [ctx.layout.vectors / self.vecdir] if self.model_id else []

    def shard_sha256(self, ctx, name):
        from ..corpus.vecstore import VecStore
        vs = VecStore(ctx.layout.vectors / self.vecdir)
        s = vs.shard(name)
        if s is None:
            return None
        from .stages import file_sha256
        return _pair_sha(file_sha256(vs.vec_path(name)), file_sha256(vs.ids_path(name)))

    # --- run ----------------------------------------------------------------------------------

    def _selection(self, cfg):
        return list(cfg.get("dense_kinds") or DEFAULT_DENSE_KINDS), cfg.get("equation_dense") or "all"

    def _shard_names(self, ctx) -> list[str]:
        man = load_manifest(ctx.layout, self.chunk_stage)
        if man is None:
            raise StageError("needs", f"no {self.chunk_stage} manifest; run it first", EXIT_USAGE)
        return sorted(k for k, v in (man.get("shards") or {}).items() if v.get("status") == "done")

    def _make_embedders(self, ctx, budget):
        from ..corpus.embed import API_BASE, EmbedConfig, Embedder, EndpointClient, OpenRouterClient, load_key, \
            local_endpoints
        from ..corpus import models
        sp = self.spec
        base, dims = models.split_id(self.model_id)
        cfg = EmbedConfig(base, dims)
        if not sp.local:
            client = OpenRouterClient(load_key(), TRANSPORT)
            return [_Endpoint(API_BASE, Embedder(cfg, client, budget))]
        urls = self.endpoints_opt or local_endpoints(sp.serve_profile)
        if not urls:
            raise StageError("service", f"no endpoint for {self.model_id}: start one with "
                                        f"scripts/serve-model.sh {sp.serve_profile} start, or give --endpoint URL",
                             EXIT_SERVICE)
        return [_Endpoint(u, Embedder(cfg, EndpointClient(u, None, TRANSPORT), None)) for u in urls]

    def _live_price(self, ep: _Endpoint) -> float:
        from ..corpus.embed import EmbedError
        sp = self.spec
        for path in ("embeddings/models", "models"):
            try:
                status, resp = ep.embedder.client.get(path)
            except EmbedError:
                continue
            if status != 200 or not isinstance(resp, dict):
                continue
            for m in resp.get("data") or []:
                if isinstance(m, dict) and m.get("id") == sp.api_model:
                    try:
                        return float((m.get("pricing") or {}).get("prompt"))
                    except (TypeError, ValueError):
                        break
        raise StageError("price", f"cannot read the live price of {sp.api_model} from OpenRouter; not starting",
                         EXIT_USAGE)

    def run(self, ctx: Context) -> StageResult:
        import numpy as np

        from ..corpus.embed import _est_tokens
        from ..corpus.spend import Budget, CapExceeded
        from ..corpus.vecstore import VecStore
        from .refvec import RefvecMissing, load_refvec, server_version, smoke

        L = ctx.layout
        sp = self.spec
        if self.variant:
            ok, why = stage_current(L, ctx.cfg, self.chunk_stage)
            if not ok:
                raise StageError("stale", f"chunk variant {self.variant}: {why}", EXIT_USAGE, stale=self.chunk_stage)
        vs = VecStore(L.vectors / self.vecdir, create=True)
        names = self._shard_names(ctx)
        ctx.set_shards_total(len(names))
        cdir = self.chunk_dir(L)
        kinds, eq = self._selection(ctx.cfg)
        todo = [n for n in names if not (ctx.shard(n) and vs.shard(n))]
        ctx.log(f"{self.model_id} ({sp.provider}), form {self.text_form}: {len(names)} shards, {len(todo)} to do")
        numbers: dict = {"model_id": self.model_id, "provider": sp.provider, "text_form": self.text_form,
                         "variant": self.variant, "dim": sp.out_dim, "shards": len(names), "shards_done_now": 0,
                         "requests": 0, "texts_embedded_now": 0, "cut_inputs_now": 0, "lock_vllm_version": lock_version()}
        meta = vs.meta()
        run_info = {"endpoints": [], "smoke_min_cosine": meta.get("smoke_min_cosine"),
                    "vllm_versions": meta.get("vllm_versions") or []}
        t_start = time.monotonic()
        budget = None
        if todo:
            if not sp.local:
                budget = Budget(scope="bulk", command_cap=self.max_usd)
            eps = self._make_embedders(ctx, budget)
            if not sp.local:
                live = self._live_price(eps[0])
                est_tok = 0
                for n in todo:
                    seen = set()
                    for _, sha, t in iter_records(cdir / f"{n}.jsonl.gz", kinds, eq, self.text_form):
                        if t.strip() and sha not in seen:
                            seen.add(sha)
                            est_tok += _est_tokens(t[:sp.max_chars])
                est = round(est_tok * live, 4)
                numbers.update(live_price_per_mtok=round(live * 1e6, 6), estimate_tokens=est_tok, estimate_usd=est,
                               max_usd=self.max_usd)
                ctx.log(f"live price ${live * 1e6:.4f}/M tokens (registry ${sp.price_per_token * 1e6:.4f}/M); "
                        f"estimate {est_tok} tokens = ${est:.4f}; cap ${self.max_usd:g}")
                if live > sp.price_per_token * PRICE_TOLERANCE:
                    raise StageError("price", f"live price ${live * 1e6:.4f}/M is above the registry's "
                                              f"${sp.price_per_token * 1e6:.4f}/M × {PRICE_TOLERANCE}; not starting",
                                     EXIT_USAGE, live_price=live)
                if est > self.max_usd:
                    raise StageError("estimate", f"estimate ${est:.4f} exceeds --max-usd {self.max_usd:g}; not starting",
                                     EXIT_USAGE, estimate_usd=est)
            else:
                versions = [server_version(ep.url, TRANSPORT) for ep in eps]
                run_info["vllm_versions"] = sorted({v for v in versions if v} | ({"none"} if None in versions else set()))
                try:
                    ref = load_refvec(self.model_id)
                except RefvecMissing as e:
                    raise StageError("no_refvec", str(e), EXIT_USAGE)
                vals = []
                for ep in eps:
                    try:
                        v = smoke(ep.embedder, ref)
                    except Exception as e:  # noqa: BLE001 - any failure to answer the smoke is a service failure
                        raise StageError("service", f"smoke failed on {ep.url}: {type(e).__name__}: {e}", EXIT_SERVICE)
                    vals.append(v)
                    ctx.log(f"smoke {ep.url}: min cosine {v}")
                    if v < 0.99:
                        raise StageError("smoke", f"smoke on {ep.url}: min cosine {v} < 0.99 against "
                                                  f"serve/refvec/{vector_dir_name(self.model_id)}.json (wrong model, "
                                                  f"pooling or template?); no shard written", EXIT_SERVICE,
                                         smoke_min_cosine=v)
                run_info["smoke_min_cosine"] = min(vals)
            vs.set_meta(model_id=self.model_id, dim=sp.out_dim, text_form=self.text_form, variant=self.variant,
                        vllm_version=",".join(run_info["vllm_versions"]) if sp.local else None,
                        vllm_versions=run_info["vllm_versions"], smoke_min_cosine=run_info["smoke_min_cosine"],
                        provider=sp.provider)
            threads = max(1, min(ctx.workers, LOCAL_THREADS_MAX if sp.local else HOSTED_THREADS_MAX))
            try:
                for n in todo:
                    recs = list(iter_records(cdir / f"{n}.jsonl.gz", kinds, eq, self.text_form))
                    keep = [(cid, sha, t) for cid, sha, t in recs if t.strip()]
                    uniq: dict = {}
                    for _, sha, t in keep:
                        uniq.setdefault(sha, t)
                    items = sorted(uniq.items(), key=lambda kv: (len(kv[1]), kv[0]))
                    batches = make_batches(items, lambda t: _est_tokens(t[:sp.max_chars]))
                    cut0 = sum(ep.embedder.stats["cut"] for ep in eps)
                    vec = _run_pool(eps, batches, threads, ctx.log) if batches else {}
                    cut = sum(ep.embedder.stats["cut"] for ep in eps) - cut0
                    mat = (np.stack([vec[sha] for _, sha, _ in keep]).astype(np.float16) if keep
                           else np.zeros((0, sp.out_dim or 0), dtype=np.float16))
                    e = vs.write_shard(n, [cid for cid, _, _ in keep], mat, selected=len(recs),
                                       empty=len(recs) - len(keep), unique=len(uniq), cut=cut)
                    ctx.record_shard(n, _pair_sha(e["sha256"], e["ids_sha256"]), e["n"])
                    numbers["shards_done_now"] += 1
                    numbers["requests"] += len(batches)
                    numbers["texts_embedded_now"] += len(uniq)
                    numbers["cut_inputs_now"] += cut
                    ctx.log(f"{n}: {e['n']} vectors ({len(uniq)} unique texts, {e['empty']} empty, {cut} cut)")
            except CapExceeded as e:
                raise StageError("cap", f"spend cap reached: {e}; finished shards are kept", EXIT_USAGE)
            finally:
                secs = time.monotonic() - t_start
                for ep in eps:
                    st = ep.embedder.stats
                    run_info["endpoints"].append({
                        "url": ep.url, "requests": ep.requests, "texts": ep.texts, "tokens": st["tokens"],
                        "dropped": ep.dropped, "busy_seconds": round(ep.busy, 3),
                        "texts_per_second": round(ep.texts / secs, 2) if secs > 0 else None,
                        "tokens_per_second": round(st["tokens"] / secs, 2) if secs > 0 else None})
                if budget is not None:
                    numbers["spent_usd"] = round(budget.spent, 6)
                    numbers["bulk_total_usd"] = round(budget.bulk_total(), 6)
                    ctx.log(f"spent ${budget.spent:.4f} (bulk ledger total ${budget.bulk_total():.4f})")
        meta = vs.meta()
        shards = {s["name"]: s for s in meta.get("shards") or []}
        numbers.update(
            vectors=sum(int(shards[n]["n"]) for n in names if n in shards),
            selected_records=sum(int(shards[n].get("selected", 0)) for n in names if n in shards),
            empty_texts=sum(int(shards[n].get("empty", 0)) for n in names if n in shards),
            unique_texts=sum(int(shards[n].get("unique", 0)) for n in names if n in shards),
            cut_inputs=sum(int(shards[n].get("cut", 0)) for n in names if n in shards),
            seconds_embedding=round(time.monotonic() - t_start, 3),
            endpoints=run_info["endpoints"], vllm_versions=meta.get("vllm_versions") or [],
            smoke_min_cosine=meta.get("smoke_min_cosine"))
        summary = (f"{self.model_id} → vectors/{self.vecdir}: {numbers['vectors']} vectors in {len(names)} shards; "
                   f"vLLM {', '.join(numbers['vllm_versions']) or '-'} (lock {numbers['lock_vllm_version']})")
        return StageResult(numbers=numbers, summary=summary,
                           params={"model_id": self.model_id, "text_form": self.text_form, "variant": self.variant,
                                   "dense_kinds": kinds, "equation_dense": eq, "batch_texts": BATCH_TEXTS,
                                   "batch_tokens": BATCH_TOKENS, "max_tokens": sp.max_tokens,
                                   "query_template": sp.query_template, "workers": ctx.workers})

    # --- checks -------------------------------------------------------------------------------

    def checks(self, ctx: Context) -> list[Check]:
        import numpy as np

        from ..corpus.vecstore import VecStore

        L = ctx.layout
        sp = self.spec
        vs = VecStore(L.vectors / self.vecdir)
        kinds, eq = self._selection(ctx.cfg)
        cdir = self.chunk_dir(L)
        id_diff = order_bad = nonfinite = 0
        max_dev = 0.0
        first_vec: dict = {}
        dup_cos: list[float] = []
        for n in self._shard_names(ctx):
            want = [(cid, sha) for cid, sha, t in iter_records(cdir / f"{n}.jsonl.gz", kinds, eq, self.text_form)
                    if t.strip()]
            if vs.shard(n) is None:
                id_diff += len(want)
                continue
            ids, vecs = vs.open_shard(n)
            got = [i.decode("ascii") for i in ids.tolist()]
            want_ids = [c for c, _ in want]
            # ids missing or extra, plus ids stored more than once
            id_diff += len(set(want_ids) ^ set(got)) + (len(got) - len(set(got)))
            order_bad += want_ids != got
            v = np.asarray(vecs, dtype=np.float32)
            if v.size:
                fin = np.isfinite(v).all(axis=1)
                nonfinite += int((~fin).sum())
                if fin.any():
                    max_dev = max(max_dev, float(np.max(np.abs(np.linalg.norm(v[fin], axis=1) - 1.0))))
                if want_ids == got:
                    for row, (_, sha) in enumerate(want):
                        if sha in first_vec:
                            if len(dup_cos) < DUP_SAMPLE and first_vec[sha][0] != n:
                                a, b = first_vec[sha][1], v[row]
                                dup_cos.append(float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))
                        elif len(first_vec) < 200_000:
                            first_vec[sha] = (n, v[row].copy())
        nums = ctx.result.numbers
        nums.update(max_norm_deviation=round(max_dev, 6), nonfinite_vectors=nonfinite,
                    duplicate_pairs_sampled=len(dup_cos),
                    duplicate_min_cosine=round(min(dup_cos), 6) if dup_cos else None)
        checks = [
            # every selected non-empty record has exactly one vector, in record order (blocking)
            Check("coverage_id_mismatch", id_diff, 0, "=="),
            Check("shards_out_of_order", order_bad, 0, "=="),
            Check("max_norm_deviation", round(max_dev, 6), NORM_TOL, "<="),
            Check("nonfinite_vectors", nonfinite, 0, "=="),
            Check("duplicate_min_cosine", round(min(dup_cos), 6) if dup_cos else 1.0, MIN_DUP_COSINE, ">=",
                  advisory=True),
        ]
        if sp.local:
            sm = nums.get("smoke_min_cosine")
            checks.append(Check("smoke_min_cosine", sm, 0.99, ">="))
            lock = nums.get("lock_vllm_version")
            vers = nums.get("vllm_versions") or []
            if vers != ["none"]:  # a llama.cpp backend reports no vLLM version
                checks.append(Check("vllm_version_equals_lock", int(bool(lock) and vers == [lock]), 1, "=="))
        return checks


def _pair_sha(vec_sha: str, ids_sha: str) -> str:
    return hashlib.sha256(f"{vec_sha}\n{ids_sha}\n".encode()).hexdigest()


STAGE = EmbedStage()
