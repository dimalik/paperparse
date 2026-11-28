"""S8 ``embed``: chunk-stage records → float16 vector shards through OpenAI-compatible endpoints
(design §4.3, gate G-EMB; PKG-173).

``run embed --model ID [--text-form FORM] [--endpoint URL]… [--workers N] [--max-usd X] [--variant NAME]``

One run per configuration (``INSTANCES``): the instance ``embed.<dir>`` writes ``vectors/<dir>/``
with ``<dir>`` = ``slug(model_id)`` [``~<form>`` unless ``hdr``] [``+<variant>``], and has its own
manifest, report and log (``state/embed.<dir>.json``, ``reports/embed.<dir>.{json,md}``).
``index.json: embedders`` (model ids) lists the instances ``gate pilot`` requires; when it is set,
other instances only warn.

Input: the shards the ``chunk`` manifest lists (``chunks/shard-NNNN.jsonl.gz``, one line per paper
with its records; ``--variant NAME``: ``chunks.<NAME>/`` and manifest ``chunk.<NAME>``). Per record
the text is ``text_embed`` (form ``hdr``) or ``text_forms.<form>``; kinds are ``index.json:
dense_kinds`` (default every base kind; known kinds only, never empty) and, for equations,
``equation_dense`` (``all`` | ``numbered`` | ``none``). Form ``hdr_ctx`` (PKG-176): a record without a
mention context falls back to ``text_embed`` (its ``hdr`` text), so an ``hdr_ctx`` vector set covers
the same records as ``hdr`` and is directly comparable. Form ``hdr_llm`` (PKG-177, pilot): ``header + "\n" +
sentence + "\n" + body`` with the model-written context sentence of ``chunks/ctx-shard-NNNN.jsonl.gz``
(stage ``ctx``, which this instance then needs and whose shards it hashes) when its ``text_sha256``
equals the record's; any other record falls back to its ``hdr`` text (never with a chunk variant).
The citation contexts in
``chunks/cite-shard-NNNN.jsonl.gz`` are read (and hashed as inputs) only when ``cite_context`` is in
``dense_kinds``, and a context whose cited paper is not loadable (a chunk error) is skipped, as the
lex loader does. Empty texts are skipped and counted. Within a
shard texts are de-duplicated by sha256 and sorted by length into requests of ≤ 64 texts and ≤ 60 000
estimated tokens; vectors go back in record order: ``vectors/<dir>/shard-NNNN.{f16,ids}.npy``.

Endpoints: ``--endpoint`` URLs, else the running servers of the model's serve profile
(``$PAPERPARSE_EMBED_ENDPOINT`` or ``scripts/serve-model.sh <profile> status``); ``workers`` threads
per endpoint, clamped (local ≤ 32, hosted ≤ 4; the effective value is echoed). An endpoint failing
3 requests in a row is dropped; none left → exit 5 (finished shards stay; rerun the same command).
HTTP 429 waits for ``Retry-After`` (≤ 600 s) or backs off exponentially; HTTP 400 on a batch splits
it; a single input refused is an input error (exit 1, ``error.code`` ``input_rejected``, naming the
chunk ids) — after one retry with half the character cut on hosted arms. Every worker catches
everything, records it and stops the pool; the main thread re-raises it.

Local endpoints get the registry's token limit as ``truncate_prompt_tokens`` (tokenizer-side, EOS
kept; the cut count is an estimate); hosted texts are cut by characters (limit × 3, ≤ 16 000).

Before the first shard (local, profile backend ``vllm``): every endpoint's ``/version`` must equal
``serve/vllm.lock`` (a missing ``/version`` is a failure) and the reference-vector smoke
(``serve/refvec/<slug>.json``, made by an independent transformers run) must reach a cosine of 0.99
and the reference width, else exit 5 before any shard is written. Each shard records the vLLM
version, the lock version and the smoke value it was made with; the checks cover all shards. The
sha256 of the lock and the reference file are provenance in the manifest: when either changes, a
rerun only re-smokes (``status`` warns), it never re-embeds.

Hosted comparison arms (OpenAI 3-small / 3-large, gemini-embedding-001 — no other hosted model) run
only with ``--max-usd`` (≤ the arm's approved cap), a key, and an ``index.json`` with ``sample`` set
(no flag overrides this). The live price is read first; it must be > 0 and not above the registry
price × 1.2, and the estimate must not exceed ``--max-usd`` (exit 2 otherwise). Spend books to
``Budget(scope="bulk")``; vectors go through the embedding cache, so a rerun after a stop does not
pay twice; a cap reached mid-run stops the stage (exit 2), finished shards kept.

Checks: vectors account for exactly the selected non-empty records (id sets and order per shard;
blocking); norms within 1 ± 0.001; no NaN / inf; per shard smoke ≥ 0.99 and vLLM version = the lock
it was made with (local; blocking); provenance current and identical texts in different shards with
(nearly) identical vectors (advisory). Numbers: texts and tokens per second per endpoint, cut inputs,
seconds, versions, spend.

PKG-20261128-191, cheaper hosted arms: ``--mode interactive|batch|auto`` (default ``index.json: hosted.mode``, else
``auto``), ``--papers FILE`` (the hosted subset of ``paperparse-findbench hosted-subset``; a path inside the index is
recorded relative to it) and ``--wave-tokens N`` (the enqueued-token budget of one provider batch). A hosted arm embeds
only the kinds ``chunk-dense`` searches (``corpus.search.DEFAULT_KINDS``: the base kinds and ``section``; never
``table_row`` or ``cite_context``) of ``dense_kinds``, and with ``--papers`` only the records of those papers (coverage
is checked by id set over them). ``batch``: the provider's batch API (``corpus/batch_embed.py``; key and base URL from
``OPENAI_API_KEY`` / ``GEMINI_API_KEY``, ``OPENAI_BASE_URL`` / ``GEMINI_BASE_URL``; refused without the key) at the
registry's batch price (no live price exists there; the date it was checked is logged), its state in
``state/embed.<dir>.batch.jsonl`` (a rerun resumes the jobs, never creating one twice), spend as committed
reservations settled on completion; vectors go through the embedding cache, then into the shards as usual.
``interactive``: OpenRouter as before (live price), or for an arm with task types (Gemini) its direct provider at the
registry price (OpenRouter cannot send a task type). ``auto``: ``batch`` when the provider's key is present, else
OpenRouter interactive, named as degraded in the log and report (an arm with task types and no provider key is
refused). The mode is recorded in ``meta.json`` and the report only (it changes no stored byte within the parity
tolerance); the subset's digest and the trimmed kinds are part of the input hash.

The input hash covers only what changes stored bytes: the chunk shards, the selection keys, the text
form and variant, and the model's ``provider, api_model, native_dim, dims, doc_template, max_tokens,
send_dimensions`` (plus ``doc_task_type`` / ``query_task_type`` when set). Query templates, prices and serve profiles are written to ``meta.json`` as
information. Heavy modules are imported inside functions. The code hash is this module plus
``VECTORS_FORMAT`` and ``EMBED_FORMAT``.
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
from pathlib import Path

from .layout import Layout, repo_root
from .stages import (EXIT_GATE, EXIT_SERVICE, EXIT_USAGE, Check, Context, Stage, StageError, StageResult,
                     load_manifest, stage_current)

__all__ = ["STAGE", "BATCH_TEXTS", "BATCH_TOKENS", "HOSTED_CAPS", "vector_dir_name", "iter_records",
           "make_batches", "lock_version", "TRANSPORT", "HASHED_SPEC_FIELDS", "KNOWN_KINDS", "InputRejected"]

NAME = "embed"
ORDER = 80
NEEDS = ["chunk"]
INSTANCES = True

BATCH_TEXTS = 64
BATCH_TOKENS = 60_000
MAX_CONSECUTIVE_FAILURES = 3
MAX_429_WAITS = 20
MAX_RETRY_AFTER = 600.0
LOCAL_THREADS_MAX = 32
HOSTED_THREADS_MAX = 4
PRICE_TOLERANCE = 1.2
MIN_SMOKE = 0.99
NORM_TOL = 0.001
MIN_DUP_COSINE = 0.999
DUP_SAMPLE = 1000
DUP_KEEP_BYTES = 256 << 20   # memory for remembered first vectors in the duplicate check
CHECK_BLOCK_ROWS = 8192
DEFAULT_DENSE_KINDS = ("paper", "passage", "table", "equation", "figure")
# base kinds (corpus/chunker.py) and the rich records PKG-176 / 178 add (design §4.2)
KNOWN_KINDS = DEFAULT_DENSE_KINDS + ("section", "context", "cite_context", "table_row", "card0", "card1")
EQUATION_MODES = ("all", "numbered", "none")
HASHED_SPEC_FIELDS = ("provider", "api_model", "native_dim", "dims", "doc_template", "max_tokens", "send_dimensions",
                      "doc_task_type", "query_task_type")
_OPTIONAL_HASHED = ("doc_task_type", "query_task_type")  # hashed only when set: other arms keep their input hash
MODES = ("interactive", "batch", "auto")
# Hosted comparison arms and their approved per-command caps (design §0.5, user decision U2).
HOSTED_CAPS = {"openai/text-embedding-3-small": 4.0, "openai/text-embedding-3-large": 22.0,
               "google/gemini-embedding-001": 26.0}
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
TRANSPORT = None  # tests: a fake ``(url, body | None, key | None) -> (status, json)``; None = HTTP
BATCH_TRANSPORT = None  # tests: a fake ``(method, url, headers, data) -> (status, headers, bytes)`` (batch + direct)
BATCH_POLL_S = None     # tests: the poll interval (None: batch_embed.POLL_S)
_sleep = time.sleep  # tests replace it


def vector_dir_name(model_id: str, text_form: str = "hdr", variant: str | None = None) -> str:
    """``slug`` [``~<form>``] [``+<variant>``]: forms and variants can never collide."""
    from .refvec import slug
    d = slug(model_id)
    if text_form != "hdr":
        d += f"~{text_form}"
    if variant:
        d += f"+{variant}"
    return d


def _file_sha(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(repo_root()).as_posix()
    except ValueError:
        return str(p)


def lock_path() -> Path:
    return repo_root() / "serve" / "vllm.lock"


def lock_version() -> str | None:
    try:
        return json.loads(lock_path().read_text(encoding="utf-8")).get("vllm")
    except (OSError, ValueError):
        return None


def profile(name: str | None) -> dict:
    try:
        return json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"].get(
            name or "", {})
    except (OSError, ValueError, KeyError):
        return {}


FORM_LLM = "hdr_llm"  # header + model-written context sentence + body (stage ctx)


def _with_sentence(c: dict, sentence: str) -> str:
    """``text_embed`` with the sentence as its second line: ``header + "\n" + sentence + "\n" + body``."""
    te = c.get("text_embed") or ""
    body = (c.get("text_forms") or {}).get("nohdr")
    if body is not None and te.endswith("\n" + body):
        head = te[:len(te) - len(body) - 1]
    else:
        head, _, body = te.partition("\n")
    return f"{head}\n{sentence}\n{body}"


def _text(c: dict, form: str, ctx: dict | None = None) -> str:
    if form == "hdr":
        return c.get("text_embed") or ""
    if form == FORM_LLM:  # a record without a current sentence: its hdr text (a complete, comparable set)
        got = (ctx or {}).get(c.get("chunk_id"))
        if got and got[0] == c.get("text_sha256") and got[1]:
            return _with_sentence(c, got[1])
        return c.get("text_embed") or ""
    t = (c.get("text_forms") or {}).get(form)
    if form == "hdr_ctx" and not t:  # no mention context: the record's hdr text (a complete, comparable set)
        return c.get("text_embed") or ""
    return t or ""


_PAPER_SHARD = re.compile(r"^shard-\d+$")
_CITE_SHARD = re.compile(r"^cite-shard-\d+$")


def chunk_shard_names(names, kinds) -> list[str]:
    """The chunk-manifest shards embed reads: ``shard-NNNN``, plus ``cite-shard-NNNN`` only when
    ``cite_context`` is selected."""
    cite = "cite_context" in set(kinds)
    return sorted(n for n in names if _PAPER_SHARD.match(n) or (cite and _CITE_SHARD.match(n)))


def ctx_sentences(chunk_dir: Path, shard: str) -> dict:
    """``{chunk_id: (text_sha256, sentence)}`` of ``ctx-<shard>.jsonl.gz`` (stage ``ctx``); empty when absent."""
    p = Path(chunk_dir) / f"ctx-{shard}.jsonl.gz"
    if not p.is_file():
        return {}
    out = {}
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["chunk_id"]] = (r.get("text_sha256"), r.get("sentence"))
    return out


def iter_records(path: Path, kinds, equation_dense: str, form: str, owners: set | None = None,
                 ctx: dict | None = None, papers: set | None = None):
    """``(chunk_id, text_sha256, text)`` of every selected record of a chunk shard, in order
    (empty texts included: the caller counts and skips them). ``owners``: the loadable paper ids; a
    ``cite_context`` record whose cited paper is not one of them is skipped. ``ctx``: the context
    sentences of the shard (form ``hdr_llm``). ``papers``: only the records of these papers (PKG-191)."""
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
                if k == "cite_context" and owners is not None and c.get("paper_id") not in owners:
                    continue
                if papers is not None and c.get("paper_id") not in papers:
                    continue
                t = _text(c, form, ctx)
                sha = c.get("text_sha256") if t == c.get("text_embed") and c.get("text_sha256") else \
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

class InputRejected(Exception):
    """One input the endpoint refuses (HTTP 400 for a single text)."""

    def __init__(self, sha: str, message: str):
        super().__init__(message)
        self.sha = sha


class _Endpoint:
    def __init__(self, url: str, embedder):
        self.url = url
        self.embedder = embedder
        self.fails = 0
        self.dropped = False
        self.texts = 0
        self.busy = 0.0
        self.requests = 0
        self.last_error = ""


def _wait(e, waits: int) -> float:
    ra = getattr(e, "retry_after", None)
    return min(MAX_RETRY_AFTER, float(ra)) if ra is not None else min(60.0, 2.0 ** min(waits, 6)) / 4


def _run_pool(endpoints: list[_Endpoint], batches: list[list[tuple[str, str]]], threads: int, log) -> dict:
    """Embed every batch; ``{sha: float32 vector}``. Every worker catches everything, records it and
    stops the pool; the first error is re-raised here (``CapExceeded``, ``InputRejected``, anything
    unexpected). Every endpoint dropped → ``StageError`` exit 5."""
    from ..corpus.embed import EmbedError

    work: queue.Queue = queue.Queue()
    for b in batches:
        work.put(b)
    out: dict = {}
    lock = threading.Lock()
    pending = [len(batches)]
    errors: list[BaseException] = []
    stop = threading.Event()

    def fail(e: BaseException):
        with lock:
            errors.append(e)
        stop.set()

    def worker(ep: _Endpoint):
        waits = 0
        try:
            while not stop.is_set() and not ep.dropped:
                try:
                    b = work.get(timeout=0.05)
                except queue.Empty:
                    with lock:
                        if pending[0] == 0:
                            return
                    continue
                t0 = time.monotonic()
                try:
                    m = ep.embedder.embed_items(b)
                except EmbedError as e:
                    st = e.status
                    if st == 400:
                        if len(b) > 1:  # one bad input: split, retry the halves
                            h = len(b) // 2
                            with lock:
                                pending[0] += 1
                            work.put(b[:h])
                            work.put(b[h:])
                            continue
                        raise InputRejected(b[0][0], str(e)) from e  # never an endpoint failure
                    if st == 429 and waits < MAX_429_WAITS:
                        work.put(b)
                        _sleep(_wait(e, waits))
                        waits += 1
                        continue
                    with lock:
                        ep.fails += 1
                        ep.last_error = str(e)[:300]
                        if ep.fails >= MAX_CONSECUTIVE_FAILURES and not ep.dropped:
                            ep.dropped = True
                            log(f"endpoint {ep.url} dropped after {ep.fails} failed requests in a row: "
                                f"{ep.last_error}")
                    work.put(b)
                    if st in (503, 429):
                        _sleep(_wait(e, waits))
                    continue
                if getattr(m, "shape", (0,))[0] != len(b):
                    raise RuntimeError(f"embedder returned {getattr(m, 'shape', None)} for {len(b)} texts")
                dt = time.monotonic() - t0
                waits = 0
                with lock:
                    ep.fails = 0
                    ep.requests += 1
                    ep.texts += len(b)
                    ep.busy += dt
                    for i, (sha, _) in enumerate(b):
                        out[sha] = m[i]
                    pending[0] -= 1
                    if pending[0] == 0:
                        stop.set()
        except BaseException as e:  # noqa: BLE001 - recorded, re-raised by the main thread
            fail(e)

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


class _LockedCache:
    """The embedding cache (SQLite) shared by the worker threads."""

    def __init__(self, path: Path):
        from ..corpus.db import EmbedCache
        self._c = EmbedCache(path, check_same_thread=False)  # every use is under self._lock
        self._lock = threading.Lock()

    def get_many(self, *a):
        with self._lock:
            return self._c.get_many(*a)

    def put_many(self, *a):
        with self._lock:
            return self._c.put_many(*a)

    def has_many(self, *a):
        with self._lock:
            return self._c.has_many(*a)


# --- the stage ----------------------------------------------------------------------------------

class EmbedStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    config_keys = ("dense_kinds", "equation_dense")
    formats = ("VECTORS_FORMAT", "EMBED_FORMAT")
    options = ("model", "text_form", "endpoint", "max_usd", "variant", "mode", "papers", "wave_tokens")

    model_id: str | None = None
    text_form = "hdr"
    variant: str | None = None
    endpoints_opt: list | None = None
    max_usd: float | None = None
    vecdir = ""
    mode: str | None = None          # requested (None: index.json hosted.mode); meta only
    papers_file: str | None = None   # the hosted subset file (relative to the index when inside it)
    wave_tokens: int | None = None
    _papers_cache: tuple | None = None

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
        if var == "sn":  # reserved: ann.<set>+sn is the S-N sweep instance (stage_chunk.RESERVED_VARIANTS)
            raise StageError("usage", "the variant name 'sn' is reserved (the ann sweep instance)", EXIT_USAGE)
        if var is not None and not _NAME_RE.match(var):
            raise StageError("usage", f"bad variant name {var!r} (lower case letters, digits, '-', '_')", EXIT_USAGE)
        if form == FORM_LLM and var is not None:
            raise StageError("usage", f"form {FORM_LLM} reads the context sentences of the base chunk set; it has no "
                                      f"chunk variant", EXIT_USAGE)
        kinds = cfg.get("dense_kinds")
        if kinds is not None:
            if not isinstance(kinds, list) or not kinds or not all(isinstance(k, str) for k in kinds):
                raise StageError("usage", "index.json dense_kinds must be a non-empty list of record kinds",
                                 EXIT_USAGE)
            bad = sorted(set(kinds) - set(KNOWN_KINDS))
            if bad:
                raise StageError("usage", f"index.json dense_kinds has unknown kinds {bad}; known: {list(KNOWN_KINDS)}",
                                 EXIT_USAGE)
        if (cfg.get("equation_dense") or "all") not in EQUATION_MODES:
            raise StageError("usage", f"index.json equation_dense must be one of {list(EQUATION_MODES)}", EXIT_USAGE)
        if sp.local:
            if options.get("max_usd") is not None:
                raise StageError("usage", f"{model} is local ($0); --max-usd is for hosted comparison arms", EXIT_USAGE)
            for o in ("mode", "papers", "wave_tokens"):
                if options.get(o) is not None:
                    raise StageError("usage", f"--{o.replace('_', '-')} is for hosted comparison arms; {model} is "
                                              f"local (local arms embed the whole pilot)", EXIT_USAGE)
            return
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
        wt = options.get("wave_tokens")
        if wt is not None and (isinstance(wt, bool) or not isinstance(wt, int) or wt <= 0):
            raise StageError("usage", "--wave-tokens must be a positive integer", EXIT_USAGE)
        mode = self._requested_mode(options.get("mode"), cfg)
        self.resolve_mode(sp, mode)  # refuses a mode this machine cannot run (no key)

    @staticmethod
    def _requested_mode(mode: str | None, cfg: dict) -> str:
        from ..findbench.hosted_subset import hosted_config
        try:
            hc = hosted_config(cfg)
        except ValueError as e:
            raise StageError("usage", f"index.json {e}", EXIT_USAGE)
        mode = mode or hc["mode"]
        if mode not in MODES:
            raise StageError("usage", f"--mode must be one of {list(MODES)}, not {mode!r}", EXIT_USAGE)
        return mode

    @staticmethod
    def resolve_mode(sp, mode: str) -> tuple[str, str | None]:
        """``(how, degraded note)``: ``batch`` (the provider's batch API), ``openrouter`` (interactive, live price) or
        ``direct`` (the provider's interactive API: an arm with task types). StageError (exit 2) when this machine
        lacks what the mode needs; keys are only tested for presence, never shown."""
        from ..corpus.batch_embed import PROVIDER_ENV, provider_available
        from ..corpus.embed import load_key
        env = PROVIDER_ENV[sp.direct_provider][0] if sp.direct_provider in PROVIDER_ENV else None
        have = provider_available(sp)
        if mode == "batch":
            if not have:
                raise StageError("usage", f"--mode batch needs the provider key {env or '(no direct provider)'} in "
                                          f"the environment (the provider's batch API); none is set", EXIT_USAGE)
            return "batch", None
        if mode == "auto" and have:
            return "batch", None
        if not sp.openrouter_ok:
            if mode == "interactive" and have:
                return "direct", None
            raise StageError("usage", f"{sp.model_id} has task types ({sp.doc_task_type} / {sp.query_task_type}) "
                                      f"that OpenRouter cannot send: it needs the provider key {env} in the "
                                      f"environment (batch or direct interactive); none is set", EXIT_USAGE)
        if not load_key():
            if mode == "auto":
                raise StageError("usage", f"no provider key ({env}) for batch and no OpenRouter key "
                                          f"(OPENROUTER_API_KEY or the key file) for a hosted arm", EXIT_USAGE)
            raise StageError("usage", "no OpenRouter key (OPENROUTER_API_KEY or the key file) for a hosted arm",
                             EXIT_USAGE)
        note = (f"auto: no {env} in the environment: OpenRouter interactive at the standard price (degraded: "
                f"batch would cost half)") if mode == "auto" else None
        return "openrouter", note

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
        st.mode = options.get("mode") or None
        st.papers_file = str(options["papers"]) if options.get("papers") else None
        st.wave_tokens = int(options["wave_tokens"]) if options.get("wave_tokens") else None
        st._papers_cache = None
        st.instance_options = {"model": st.model_id, "text_form": st.text_form, "variant": st.variant}
        if st.papers_file:  # identifies the instance's input (status / verify rebuild it from the manifest)
            st.instance_options["papers"] = st.papers_file
        return st

    def config_needs(self, cfg: dict) -> list[str]:
        return ["ctx"] if self.text_form == FORM_LLM else []

    def _ctx(self, L: Layout, shard: str) -> dict | None:
        return ctx_sentences(L.chunks, shard) if self.text_form == FORM_LLM else None

    def required_instances(self, cfg: dict) -> list[str]:
        """One instance per ``embedders`` entry: the adopted embedder's in the adopted text form
        (``index.adopted``; ``hdr`` without an adoption), every other entry's ``hdr`` form."""
        from ..corpus import models
        from .adopted import build_settings
        try:
            ad = build_settings(cfg)
        except ValueError:
            ad = {"embedder": None, "text_form": "hdr"}
        out = []
        for m in cfg.get("embedders") or []:
            try:
                mid = models.spec(m).model_id
            except ValueError:
                out.append(f"{NAME}.{m}")
                continue
            out.append(f"{NAME}.{vector_dir_name(mid, ad['text_form'] if mid == ad['embedder'] else 'hdr')}")
        if ad["embedder"] and ad["embedder"] not in {models.spec(m).model_id for m in cfg.get("embedders") or []
                                                     if _known(m)}:
            out.insert(0, f"{NAME}.{vector_dir_name(ad['embedder'], ad['text_form'])}")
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
        shards = man.get("shards") or {}
        ins["needs"][self.chunk_stage] = {k: {"sha256": shards[k].get("sha256"), "n": shards[k].get("n")}
                                          for k in chunk_shard_names(shards, self._selection(ctx.cfg)[0])}
        if self.text_form == FORM_LLM:  # the context sentences this form reads
            cm = load_manifest(ctx.layout, "ctx") or {}
            ins["needs"]["ctx"] = {k: {"sha256": v.get("sha256"), "n": v.get("n")}
                                   for k, v in sorted((cm.get("shards") or {}).items())}
        if self.model_id:
            sp = self.spec
            ins["instance"] = {"model": {f: getattr(sp, f) for f in HASHED_SPEC_FIELDS
                                         if f not in _OPTIONAL_HASHED or getattr(sp, f) is not None},
                               "text_form": self.text_form, "variant": self.variant}
            kinds = self._selection(ctx.cfg)[0]
            if kinds != list(ctx.cfg.get("dense_kinds") or DEFAULT_DENSE_KINDS):
                ins["instance"]["kinds"] = kinds  # a hosted arm: chunk-dense kinds only
            if self.papers_file:
                sub = self._subset(ctx.layout)
                ins["instance"]["papers"] = {"sha256": sub["sha256"], "n": len(sub["paper_ids"])}
        return ins

    def _subset_path(self, L: Layout) -> Path:
        p = Path(self.papers_file)
        return p if p.is_absolute() else L.root / p

    def _subset(self, L: Layout) -> dict:
        """The ``--papers`` subset file (digest re-checked); StageError exit 2 when it is unusable."""
        from ..findbench.hosted_subset import load_subset
        path = self._subset_path(L)
        if self._papers_cache is None or self._papers_cache[0] != str(path):
            try:
                self._papers_cache = (str(path), load_subset(path))
            except ValueError as e:
                raise StageError("usage", f"--papers: {e}", EXIT_USAGE)
        return self._papers_cache[1]

    def _papers(self, L: Layout) -> set | None:
        return set(self._subset(L)["paper_ids"]) if self.papers_file else None

    def outputs(self, ctx):
        return [ctx.layout.vectors / self.vecdir] if self.model_id else []

    def shard_sha256(self, ctx, name):
        from ..corpus.vecstore import VecStore
        from .stages import file_sha256
        vs = VecStore(ctx.layout.vectors / self.vecdir)
        if vs.shard(name) is None:
            return None
        return _pair_sha(file_sha256(vs.vec_path(name)), file_sha256(vs.ids_path(name)))

    # --- run helpers --------------------------------------------------------------------------

    def _selection(self, cfg):
        kinds = list(cfg.get("dense_kinds") or DEFAULT_DENSE_KINDS)
        if self.model_id and not self.spec.local:  # PKG-191: only the kinds chunk-dense searches
            from ..corpus.search import DEFAULT_KINDS
            kinds = [k for k in kinds if k in DEFAULT_KINDS]
            if not kinds:
                raise StageError("usage", f"dense_kinds has none of the kinds chunk-dense searches "
                                          f"({list(DEFAULT_KINDS)}): nothing for a hosted arm", EXIT_USAGE)
        return kinds, cfg.get("equation_dense") or "all"

    def _shard_names(self, ctx) -> list[str]:
        man = load_manifest(ctx.layout, self.chunk_stage)
        if man is None:
            raise StageError("needs", f"no {self.chunk_stage} manifest; run it first", EXIT_USAGE)
        done = [k for k, v in (man.get("shards") or {}).items() if v.get("status") == "done"]
        return chunk_shard_names(done, self._selection(ctx.cfg)[0])

    def _owners(self, ctx) -> set | None:
        """Loadable paper ids (kept rows minus chunk errors) when citation contexts are selected."""
        if "cite_context" not in self._selection(ctx.cfg)[0]:
            return None
        from .stage_inventory import kept_rows
        ep = self.chunk_dir(ctx.layout) / "errors.jsonl"
        errs = {json.loads(x)["paper_id"] for x in ep.read_text(encoding="utf-8").splitlines() if x.strip()} \
            if ep.is_file() else set()
        return {r["paper_id"] for r in kept_rows(ctx)} - errs

    @property
    def backend(self) -> str:
        return profile(self.spec.serve_profile).get("backend", "vllm") if self.spec.local else "hosted"

    def provenance(self) -> dict:
        """``{file: sha256}`` of the lock and the reference file (paths relative to the checkout when
        inside it); ``status`` recomputes them to warn when they changed."""
        from .refvec import refvec_source
        files = [lock_path()] + ([refvec_source(self.model_id)[0]] if self.spec.local else [])
        return {_rel(f): _file_sha(f) for f in files}

    def _make_embedders(self, budget, how: str | None = None):
        from ..corpus import models
        from ..corpus.embed import (API_BASE, EmbedConfig, Embedder, EndpointClient, OpenRouterClient,
                                    default_cache_path, load_key, local_endpoints)
        sp = self.spec
        base, dims = models.split_id(self.model_id)
        cfg = EmbedConfig(base, dims)
        if how == "batch":  # no interactive endpoint: the provider's batch API (_run_batch)
            return []
        if how == "direct":
            from ..corpus.batch_embed import direct_embedder, provider_base
            emb = direct_embedder(self.model_id, budget, cache=_LockedCache(default_cache_path()),
                                  transport=BATCH_TRANSPORT)
            return [_Endpoint(provider_base(sp.direct_provider), emb)]
        if not sp.local:
            client = OpenRouterClient(load_key(), TRANSPORT)
            return [_Endpoint(API_BASE, Embedder(cfg, client, budget, _LockedCache(default_cache_path())))]
        urls = self.endpoints_opt or local_endpoints(sp.serve_profile, index=str(self._root))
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
                        price = float((m.get("pricing") or {}).get("prompt"))
                    except (TypeError, ValueError):
                        break
                    if price > 0:
                        return price
                    break
        raise StageError("price", f"cannot read a positive live price of {sp.api_model} from OpenRouter; "
                                  f"not starting", EXIT_USAGE)

    def _preflight_local(self, ctx, eps) -> dict:
        """Version lock and smoke on every endpoint, before any shard (exit 5 on failure)."""
        from .refvec import RefvecMissing, load_refvec, server_version, smoke
        lock = lock_version()
        ver = None
        if self.backend == "vllm":
            for ep in eps:
                v = server_version(ep.url, TRANSPORT)
                if v is None or v != lock:
                    raise StageError("version", f"{ep.url} reports vLLM {v or 'no /version'}; serve/vllm.lock pins "
                                                f"{lock}. Start the servers with scripts/serve-model.sh (it refuses "
                                                f"another version); no shard written", EXIT_SERVICE, found=v, lock=lock)
            ver = lock
        try:
            ref = load_refvec(self.model_id)
        except RefvecMissing as e:
            raise StageError("no_refvec", str(e), EXIT_USAGE)
        ref_file = ref.get("derived_from") or f"{vector_dir_name(self.model_id)}.json"
        ref_info = {"file": ref_file, "derived_dims": ref.get("derived_dims")}
        if int(ref.get("dim") or 0) != self.spec.out_dim:
            raise StageError("no_refvec", f"reference width {ref.get('dim')} differs from {self.model_id}'s "
                                          f"{self.spec.out_dim}; make the reference again", EXIT_USAGE)
        vals = []
        for ep in eps:
            try:
                v = smoke(ep.embedder, ref)
            except Exception as e:  # noqa: BLE001 - any failure to answer the smoke is a service failure
                raise StageError("service", f"smoke failed on {ep.url}: {type(e).__name__}: {e}", EXIT_SERVICE)
            vals.append(v)
            ctx.log(f"smoke {ep.url}: min cosine {v}")
            if v < MIN_SMOKE:
                raise StageError("smoke", f"smoke on {ep.url}: min cosine {v} < {MIN_SMOKE} against "
                                          f"serve/refvec/{ref_file}"
                                          f"{' cut to %d' % ref_info['derived_dims'] if ref_info['derived_dims'] else ''}"
                                          f" (wrong model, "
                                          f"pooling, template or truncation?); no shard written", EXIT_SERVICE,
                                 smoke_min_cosine=v)
        return {"vllm_version": ver, "lock_version": lock if self.backend == "vllm" else None,
                "smoke_min_cosine": min(vals), "backend": self.backend, "refvec": ref_info}

    def _meta_info(self) -> dict:
        from ..corpus.embed import TRUNCATION_RULE
        sp = self.spec
        prof = profile(sp.serve_profile) if sp.local else {}
        return {"model_id": self.model_id, "provider": sp.provider, "api_model": sp.api_model,
                "native_dim": sp.native_dim, "dim": sp.out_dim, "doc_template": sp.doc_template,
                "max_tokens": sp.max_tokens, "text_form": self.text_form, "variant": self.variant,
                "truncation": TRUNCATION_RULE if sp.local else f"characters: first {sp.max_chars} (max_tokens × 3, "
                                                                f"≤ 16 000)",
                "weights_revision": prof.get("revision"), "serve_profile": sp.serve_profile,
                # information only (query time; never part of the input hash)
                "query_template": sp.query_template, "query_templates": dict(sp.query_templates),
                "price_per_token": sp.price_per_token}

    # --- run ----------------------------------------------------------------------------------

    def run(self, ctx: Context) -> StageResult:
        import numpy as np

        from ..corpus.embed import _est_tokens
        from ..corpus.spend import Budget, CapExceeded
        from ..corpus.vecstore import VecStore

        L = ctx.layout
        sp = self.spec
        if self.variant:
            try:
                ok, why = stage_current(L, ctx.cfg, self.chunk_stage)
            except StageError as e:  # e.g. the chunk stage has no variants yet (PKG-176)
                ok, why = False, str(e)
            if not ok:
                raise StageError("stale", f"chunk variant {self.variant}: {why}", EXIT_USAGE, stale=self.chunk_stage)
        vs = VecStore(L.vectors / self.vecdir, create=True)
        names = self._shard_names(ctx)
        ctx.set_shards_total(len(names))
        cdir = self.chunk_dir(L)
        kinds, eq = self._selection(ctx.cfg)
        owners = self._owners(ctx)
        todo = [n for n in names if not (ctx.shard(n) and vs.shard(n))]
        prov = self.provenance()
        old_prov = (ctx.previous or {}).get("provenance") or {}
        resmoke = bool(names) and not todo and sp.local and bool(old_prov) and old_prov != prov
        ctx.log(f"{self.model_id} ({sp.provider}), form {self.text_form}: {len(names)} shards, {len(todo)} to do"
                + ("; provenance changed: re-smoke only" if resmoke else ""))
        threads = max(1, min(ctx.workers, LOCAL_THREADS_MAX if sp.local else HOSTED_THREADS_MAX))
        local_cut_key = "cut_inputs_estimated" if sp.local else "cut_inputs"
        numbers: dict = {"model_id": self.model_id, "provider": sp.provider, "text_form": self.text_form,
                         "variant": self.variant, "dim": sp.out_dim, "shards": len(names), "shards_done_now": 0,
                         "requests": 0, "texts_embedded_now": 0, f"{local_cut_key}_now": 0,
                         "lock_vllm_version": lock_version(), "backend": self.backend, "resmoked": resmoke}
        endpoints_info: list = []
        t_start = time.monotonic()
        budget = None
        how, note, papers = None, None, self._papers(L)
        if not sp.local:
            requested = self._requested_mode(self.mode, ctx.cfg)
            how, note = self.resolve_mode(sp, requested)
            numbers.update(mode_requested=requested, mode={"batch": "batch", "openrouter": "interactive (OpenRouter)",
                                                           "direct": "interactive (direct)"}[how], kinds=kinds)
            if note:
                numbers["degraded"] = [note]
                ctx.log(f"degraded: {note}")
            if papers is not None:
                sub = self._subset(L)
                numbers["papers"] = {"file": self.papers_file, "sha256": sub["sha256"], "n": len(papers)}
        vs.set_meta(**self._meta_info(), **({"mode": numbers.get("mode"), "mode_requested": numbers.get("mode_requested"),
                                             "kinds": kinds, "papers": numbers.get("papers")} if not sp.local else {}))
        cache = None
        if todo or resmoke:
            if not sp.local:
                budget = Budget(scope="bulk", command_cap=self.max_usd)
            self._root = L.root
            eps = self._make_embedders(budget, how)
            pre: dict = {}
            if not sp.local:
                if how == "openrouter":
                    price = live = self._live_price(eps[0])
                    numbers["live_price_per_mtok"] = round(live * 1e6, 6)
                    ctx.log(f"live price ${live * 1e6:.4f}/M tokens (registry ${sp.price_per_token * 1e6:.4f}/M)")
                    if live > sp.price_per_token * PRICE_TOLERANCE:
                        raise StageError("price", f"live price ${live * 1e6:.4f}/M is above the registry's "
                                                  f"${sp.price_per_token * 1e6:.4f}/M × {PRICE_TOLERANCE}; not starting",
                                         EXIT_USAGE, live_price=live)
                else:  # the provider's own price (no live price there): the registry's, with the date it was checked
                    price = sp.batch_price_per_token if how == "batch" else sp.price_per_token
                    if not price or price <= 0:
                        raise StageError("price", f"no registry {how} price for {sp.name}; not starting", EXIT_USAGE)
                    numbers["price_per_mtok"] = round(price * 1e6, 6)
                    numbers["price_checked"] = sp.price_checked
                    ctx.log(f"{how} price ${price * 1e6:.4f}/M tokens (registry, checked {sp.price_checked})")
                est_tok = 0
                for n in todo:
                    seen = set()
                    for _, sha, t in iter_records(cdir / f"{n}.jsonl.gz", kinds, eq, self.text_form, owners,
                                                  self._ctx(L, n), papers):
                        if t.strip() and sha not in seen:
                            seen.add(sha)
                            est_tok += _est_tokens(t[:sp.max_chars])
                est = round(est_tok * price, 4)
                numbers.update(estimate_tokens=est_tok, estimate_usd=est, max_usd=self.max_usd)
                ctx.log(f"estimate {est_tok} tokens = ${est:.4f}; cap ${self.max_usd:g}")
                if est > self.max_usd:
                    raise StageError("estimate", f"estimate ${est:.4f} exceeds --max-usd {self.max_usd:g}; not starting",
                                     EXIT_USAGE, estimate_usd=est)
            else:
                pre = self._preflight_local(ctx, eps)
                vs.set_meta(vllm_version=pre["vllm_version"], backend=pre["backend"],
                            smoke_min_cosine=pre["smoke_min_cosine"], refvec=pre["refvec"])
                numbers["refvec"] = pre["refvec"]
                ctx.manifest["refvec"] = pre["refvec"]
            ctx.manifest["provenance"] = prov
            ctx.save()
            shard_info = {"vllm_version": pre.get("vllm_version"), "lock_version": pre.get("lock_version"),
                          "smoke_min_cosine": pre.get("smoke_min_cosine")} if sp.local else {}
            try:
                if how == "batch":
                    from ..corpus.embed import default_cache_path
                    cache = _LockedCache(default_cache_path())
                    numbers["batch"] = self._run_batch(ctx, todo, kinds, eq, owners, papers, budget, price, cache)
                for n in todo:
                    recs = list(iter_records(cdir / f"{n}.jsonl.gz", kinds, eq, self.text_form, owners, self._ctx(L, n),
                                             papers))
                    keep = [(cid, sha, t) for cid, sha, t in recs if t.strip()]
                    uniq: dict = {}
                    for _, sha, t in keep:
                        uniq.setdefault(sha, t)
                    items = sorted(uniq.items(), key=lambda kv: (len(kv[1]), kv[0]))
                    if how == "batch":
                        vec = self._from_cache(cache, n, list(uniq))
                        batches = []
                        cut = sum(1 for t in uniq.values() if len(sp.doc_text(t)) > sp.max_chars)
                    else:
                        batches = make_batches(items, lambda t: _est_tokens(t[:sp.max_chars]))
                        cut0 = sum(ep.embedder.stats["cut"] for ep in eps)
                        try:
                            vec = _run_pool(eps, batches, threads, ctx.log) if batches else {}
                        except InputRejected as e:
                            ids = [cid for cid, sha, _ in keep if sha == e.sha]
                            raise StageError("input_rejected", f"{n}: the endpoint refuses the text of chunk(s) {ids} "
                                                               f"({e}); finished shards are kept. A rerun will not help: "
                                                               f"send this JSON and logs/{self.name}.log",
                                             EXIT_GATE, chunk_ids=ids, shard=n)
                        cut = sum(ep.embedder.stats["cut"] for ep in eps) - cut0
                    mat = (np.stack([vec[sha] for _, sha, _ in keep]).astype(np.float16) if keep
                           else np.zeros((0, sp.out_dim or 0), dtype=np.float16))
                    e = vs.write_shard(n, [cid for cid, _, _ in keep], mat, selected=len(recs),
                                       empty=len(recs) - len(keep), unique=len(uniq), cut=cut, **shard_info)
                    ctx.record_shard(n, _pair_sha(e["sha256"], e["ids_sha256"]), e["n"])
                    numbers["shards_done_now"] += 1
                    numbers["requests"] += len(batches)
                    numbers["texts_embedded_now"] += len(uniq)
                    numbers[f"{local_cut_key}_now"] += cut
                    ctx.log(f"{n}: {e['n']} vectors ({len(uniq)} unique texts, {e['empty']} empty, {cut} cut"
                            f"{' (estimate)' if sp.local else ''})")
            except CapExceeded as e:
                raise StageError("cap", f"spend cap reached: {e}; finished shards are kept", EXIT_USAGE)
            except _batch_errors() as e:
                from ..corpus.batch_embed import BatchPending
                if isinstance(e, BatchPending):
                    raise StageError("batch_pending", f"{e}; finished shards are kept", EXIT_SERVICE)
                raise StageError("batch", f"{e}; finished shards are kept, the state is in "
                                          f"state/{self.name}.batch.jsonl (rerun the same command)", EXIT_GATE)
            finally:
                secs = time.monotonic() - t_start
                for ep in eps:
                    st = ep.embedder.stats
                    endpoints_info.append({
                        "url": ep.url, "requests": ep.requests, "texts": ep.texts, "tokens": st["tokens"],
                        "cached": st["cached"], "dropped": ep.dropped, "busy_seconds": round(ep.busy, 3),
                        "texts_per_second": round(ep.texts / secs, 2) if secs > 0 else None,
                        "tokens_per_second": round(st["tokens"] / secs, 2) if secs > 0 else None})
                if budget is not None:
                    numbers["spent_usd"] = round(budget.spent, 6)
                    if budget.committed:
                        numbers["pending_reservations_usd"] = round(budget.committed, 6)
                    numbers["bulk_total_usd"] = round(budget.bulk_total(), 6)
                    ctx.log(f"spent ${budget.spent:.4f} (bulk ledger total ${budget.bulk_total():.4f})")
        elif old_prov:
            ctx.manifest["provenance"] = old_prov
        meta = vs.meta()
        shards = {s["name"]: s for s in meta.get("shards") or []}
        mine = [shards[n] for n in names if n in shards]
        numbers.update(
            vectors=sum(int(s["n"]) for s in mine), selected_records=sum(int(s.get("selected", 0)) for s in mine),
            empty_texts=sum(int(s.get("empty", 0)) for s in mine), unique_texts=sum(int(s.get("unique", 0)) for s in mine),
            seconds_embedding=round(time.monotonic() - t_start, 3), endpoints=endpoints_info,
            vllm_versions=sorted({str(s.get("vllm_version")) for s in mine if s.get("vllm_version")}),
            smoke_min_cosine=min((s["smoke_min_cosine"] for s in mine if s.get("smoke_min_cosine") is not None),
                                 default=None),
            provenance=ctx.manifest.get("provenance"), provenance_now=prov)
        numbers[local_cut_key] = sum(int(s.get("cut", 0)) for s in mine)
        if sp.local:
            numbers.setdefault("refvec", meta.get("refvec"))  # a no-op rerun: the reference of the last smoke
        if resmoke:
            numbers["resmoke_min_cosine"] = meta.get("smoke_min_cosine")
        summary = (f"{self.model_id} → vectors/{self.vecdir}: {numbers['vectors']} vectors in {len(names)} shards; "
                   f"vLLM {', '.join(numbers['vllm_versions']) or '-'} (lock {numbers['lock_vllm_version']})")
        return StageResult(numbers=numbers, summary=summary,
                           params={"model_id": self.model_id, "text_form": self.text_form, "variant": self.variant,
                                   "dense_kinds": kinds, "equation_dense": eq, "batch_texts": BATCH_TEXTS,
                                   "batch_tokens": BATCH_TOKENS, "max_tokens": sp.max_tokens,
                                   "query_template": sp.query_template, "workers": ctx.workers,
                                   "threads_per_endpoint": threads,
                                   "endpoints": len(endpoints_info) or None})

    def batch_state_path(self, L: Layout) -> Path:
        return L.root / "state" / f"{self.name}.batch.jsonl"

    def _run_batch(self, ctx, todo, kinds, eq, owners, papers, budget, price, cache) -> dict:
        """Every text of the shards to do that the cache lacks, through the provider's batch API (waves, state,
        reservations, resume: ``corpus.batch_embed.run_batches``); the vectors land in the cache."""
        import numpy as np

        from ..corpus.batch_embed import WaveState, batch_client, run_batches
        from ..corpus.embed import DTYPE, _est_tokens
        sp = self.spec
        L = ctx.layout
        client = batch_client(sp, BATCH_TRANSPORT)
        texts: dict = {}
        for n in todo:
            for _, sha, t in iter_records(self.chunk_dir(L) / f"{n}.jsonl.gz", kinds, eq, self.text_form, owners,
                                          self._ctx(L, n), papers):
                if t.strip() and sha not in texts:
                    texts[sha] = sp.doc_text(t)[:sp.max_chars]
        cid = sp.cache_id

        def put(vecs: dict) -> None:
            cache.put_many(cid, [(s_, int(v.shape[0]), DTYPE, np.asarray(v, dtype=np.float16).tobytes())
                                 for s_, v in vecs.items()])

        kw = {"poll_s": BATCH_POLL_S} if BATCH_POLL_S is not None else {}
        ctx.log(f"batch: {len(texts)} unique texts for {self.model_id} through {sp.direct_provider} "
                f"(state state/{self.name}.batch.jsonl)")
        st = run_batches(client, sorted(texts.items()), state=WaveState(self.batch_state_path(L)), budget=budget,
                         have=lambda shas: cache.has_many(cid, shas), put=put, price=price,
                         wave_tokens=self.wave_tokens, est=_est_tokens, log=ctx.log, sleep=_sleep, **kw)
        return st

    def _from_cache(self, cache, shard: str, shas: list) -> dict:
        import numpy as np
        got = cache.get_many(self.spec.cache_id, shas)
        miss = [s_ for s_ in shas if s_ not in got]
        if miss:
            raise StageError("batch", f"{shard}: {len(miss)} text(s) have no vector after the batches (e.g. "
                                      f"{miss[:3]}); rerun the same command", EXIT_GATE)
        return {s_: np.frombuffer(b, dtype=dt).reshape(d).astype(np.float32) for s_, (d, dt, b) in got.items()}

    # --- checks -------------------------------------------------------------------------------

    def checks(self, ctx: Context) -> list[Check]:
        import numpy as np

        from ..corpus.vecstore import VecStore

        L = ctx.layout
        sp = self.spec
        vs = VecStore(L.vectors / self.vecdir)
        kinds, eq = self._selection(ctx.cfg)
        owners = self._owners(ctx)
        cdir = self.chunk_dir(L)
        id_diff = order_bad = nonfinite = 0
        max_dev = 0.0
        first_vec: dict = {}  # sha -> (shard, float16 row copy); bounded by DUP_KEEP_BYTES
        kept_bytes = 0
        dup_cos: list[float] = []
        smoke_vals, version_bad = [], 0
        meta_shards = {s["name"]: s for s in vs.meta().get("shards") or []}
        papers = self._papers(L)
        for n in self._shard_names(ctx):
            want = [(cid, sha) for cid, sha, t in
                    iter_records(cdir / f"{n}.jsonl.gz", kinds, eq, self.text_form, owners, self._ctx(L, n), papers)
                    if t.strip()]
            if vs.shard(n) is None:
                id_diff += len(want)
                continue
            info = meta_shards.get(n) or {}
            if sp.local:
                smoke_vals.append(info.get("smoke_min_cosine"))
                if self.backend == "vllm":
                    version_bad += not (info.get("vllm_version") and info.get("vllm_version") == info.get("lock_version"))
            ids, vecs = vs.open_shard(n)
            got = [i.decode("ascii") for i in ids.tolist()]
            want_ids = [c for c, _ in want]
            id_diff += len(set(want_ids) ^ set(got)) + (len(got) - len(set(got)))  # missing/extra + doubles
            order_bad += want_ids != got
            for a in range(0, vecs.shape[0], CHECK_BLOCK_ROWS):  # float32 only one block at a time
                blk = np.asarray(vecs[a:a + CHECK_BLOCK_ROWS], dtype=np.float32)
                fin = np.isfinite(blk).all(axis=1)
                nonfinite += int((~fin).sum())
                if fin.any():
                    max_dev = max(max_dev, float(np.max(np.abs(np.linalg.norm(blk[fin], axis=1) - 1.0))))
            if want_ids == got and vecs.shape[0]:
                for row, (_, sha) in enumerate(want):
                    if sha in first_vec:
                        if len(dup_cos) < DUP_SAMPLE and first_vec[sha][0] != n:
                            x = first_vec[sha][1].astype(np.float32)
                            y = np.asarray(vecs[row], dtype=np.float32)
                            dup_cos.append(float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-12)))
                    elif kept_bytes < DUP_KEEP_BYTES:
                        r = np.array(vecs[row], dtype=np.float16)
                        first_vec[sha] = (n, r)
                        kept_bytes += r.nbytes + 120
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
            sm = None if (not smoke_vals or None in smoke_vals) else min(smoke_vals)
            checks.append(Check("smoke_min_cosine", sm, MIN_SMOKE, ">="))  # over every shard
            if self.backend == "vllm":
                checks.append(Check("shards_vllm_version_not_lock", version_bad, 0, "=="))
            prov = nums.get("provenance") or {}
            checks.append(Check("provenance_current", int(prov == nums.get("provenance_now")), 1, "==",
                                advisory=True))
        return checks


def _batch_errors() -> tuple:
    from ..corpus.batch_embed import BatchError, BatchPending
    return (BatchError, BatchPending)


def _known(m) -> bool:
    from ..corpus import models
    try:
        models.spec(m)
        return True
    except ValueError:
        return False


def _pair_sha(vec_sha: str, ids_sha: str) -> str:
    return hashlib.sha256(f"{vec_sha}\n{ids_sha}\n".encode()).hexdigest()


STAGE = EmbedStage()
