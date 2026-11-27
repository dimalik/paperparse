"""Embeddings for the corpus: hosted models through OpenRouter (phase I2) and local
OpenAI-compatible endpoints (vLLM / llama.cpp, PKG-173).

- The model is configurable (``--model`` / ``$PAPERPARSE_EMBED_MODEL``; ``--dimensions`` /
  ``$PAPERPARSE_EMBED_DIM`` for Matryoshka truncation). A vector is stored under a *model id*
  ``<model>`` or ``<model>@<dim>``, so two models (or two widths) can sit side by side.
- Vectors are L2-normalised and kept as float16 (store, bundle, cache).
- Texts are embedded in batches; a cache keyed by (model id, ``text_sha256``) makes re-adds,
  rebuilds and repeated queries free.
- Every paid call goes through ``spend.Budget`` (hard caps $2/month, $0.50/command) and the ledger.
- The key: ``$OPENROUTER_API_KEY`` or ``~/.config/paperparse/openrouter.env``, loaded into the
  process environment only. It is never printed or logged.
- Per model, templates, widths, token limits and prices come from ``models.MODELS`` (``spec``);
  an id that is not in the registry behaves as before. A *local* endpoint (``EndpointClient``
  without a key) gets no ``Authorization`` header, books $0 and writes no ledger line; its inputs
  are truncated by the server (``truncate_prompt_tokens``), a wider response than the stored width
  is cut and re-normalised here.
- ``query_embedder(model_id)``: a running local endpoint for the model's serve profile
  (``$PAPERPARSE_EMBED_ENDPOINT`` or ``scripts/serve-model.sh <profile> status``), else the
  registry's hosted fallback when a key exists, else the reason (the search layer reports it).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import models as _models
from .spend import Budget, CapExceeded

__all__ = ["DEFAULT_MODEL", "DEFAULT_DIM", "PRICES", "EmbedConfig", "EmbedError", "EndpointClient", "OpenRouterClient",
           "Embedder", "load_key", "embed_config", "embed_store", "default_cache_path", "KEY_FILE", "API_BASE",
           "query_embedder", "QueryEmbedder", "ENDPOINT_ENV", "TRUNCATE_PARAM"]

API_BASE = "https://openrouter.ai/api/v1"
KEY_FILE = Path.home() / ".config/paperparse/openrouter.env"
DEFAULT_MODEL = "openai/text-embedding-3-small"
DEFAULT_DIM: int | None = None            # native width (1536 for -small)
PRICES = {k: m.price_per_token for k, m in _models.MODELS.items()   # USD per input token
          if m.provider == "openrouter"}  # (OpenRouter models list 2026-11-25; registry)
UNKNOWN_PRICE = _models.UNKNOWN_PRICE     # conservative worst case for a model not in PRICES
BATCH_SIZE = 128
BATCH_TOKENS = 100_000                    # estimated tokens per request
MAX_INPUT_CHARS = _models.DEFAULT_MAX_CHARS  # far below the 8 191-token input limit for prose
DTYPE = "float16"
ENDPOINT_ENV = "PAPERPARSE_EMBED_ENDPOINT"  # a running local endpoint (base URL, e.g. http://127.0.0.1:8100/v1)
TRUNCATE_PARAM = "truncate_prompt_tokens"   # the pinned vLLM's per-request truncation (serve/vllm.lock)


class EmbedError(RuntimeError):
    def __init__(self, message: str = "", status: int | None = None):
        super().__init__(message)
        self.status = status  # the HTTP status when the endpoint answered


Transport = Callable[[str, dict, str], "tuple[int, dict]"]


def default_cache_path() -> Path:
    env = os.environ.get("PAPERPARSE_EMBED_CACHE")
    return Path(env) if env else Path.home() / ".cache/paperparse/corpus/embed-cache.sqlite"


def load_key(key_file: Path | None = None) -> str | None:
    """``$OPENROUTER_API_KEY``, else the key file (exported into this process's env). None if absent."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    path = key_file or KEY_FILE
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith("OPENROUTER_API_KEY="):
            key = line.split("=", 1)[1].strip().strip("'\"")
            if key:
                os.environ["OPENROUTER_API_KEY"] = key
                return key
    return None


def _http_transport(url: str, body: dict | None, key: str | None, timeout: float = 120) -> tuple[int, dict]:
    """POST ``body`` as JSON (``body=None``: GET). No ``Authorization`` header without a key."""
    headers = {"Content-Type": "application/json", "X-Title": "paperparse"}
    if key:
        headers = {"Authorization": f"Bearer {key}", **headers}
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


class EndpointClient:
    """An OpenAI-compatible ``/v1`` endpoint. ``key=None``: a local server (no ``Authorization``
    header, no spend). The transport is ``(url, body | None, key | None) -> (status, json)``."""

    def __init__(self, base: str, key: str | None = None, transport: Transport | None = None):
        self._key = key
        self._transport = transport or _http_transport
        self.base = base.rstrip("/")

    @property
    def local(self) -> bool:
        return not self._key

    def __repr__(self) -> str:  # never show the key
        return f"{type(self).__name__}(base={self.base!r})"

    def _url(self, path: str) -> str:
        return f"{self.base}/{path.lstrip('/')}"

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        try:
            return self._transport(self._url(path), body, self._key)
        except (OSError, ValueError) as e:  # network error / bad JSON: the call may have been billed
            raise EmbedError(f"request failed: {type(e).__name__}: {e}") from e

    def get(self, path: str) -> tuple[int, dict]:
        try:
            return self._transport(self._url(path), None, self._key)
        except (OSError, ValueError) as e:
            raise EmbedError(f"request failed: {type(e).__name__}: {e}") from e


class OpenRouterClient(EndpointClient):
    def __init__(self, key: str, transport: Transport | None = None, base: str = API_BASE):
        super().__init__(base, key, transport)


@dataclass(frozen=True)
class EmbedConfig:
    model: str = DEFAULT_MODEL
    dimensions: int | None = DEFAULT_DIM
    query_template: str | None = None  # a name of the model's ``query_templates`` (None: its default)

    @property
    def spec(self) -> _models.ModelSpec:
        return _models.spec(self.model, self.dimensions)

    @property
    def model_id(self) -> str:
        return self.spec.model_id

    @property
    def price(self) -> float:
        return PRICES.get(self.model, UNKNOWN_PRICE) if not self.spec.local else 0.0


def embed_config(model: str | None = None, dimensions: int | None = None) -> EmbedConfig:
    model = model or os.environ.get("PAPERPARSE_EMBED_MODEL") or DEFAULT_MODEL
    base, at = _models.split_id(model)
    model, dimensions = base, dimensions or at
    if dimensions is None:
        env = os.environ.get("PAPERPARSE_EMBED_DIM")
        dimensions = int(env) if env else (DEFAULT_DIM if model == DEFAULT_MODEL else None)
    return EmbedConfig(model, dimensions or None)


def _est_tokens(text: str) -> int:
    return math.ceil(len(text) / 3) + 4   # pessimistic (LaTeX and numbers tokenise densely)


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def fit_width(m: np.ndarray, spec: "_models.ModelSpec") -> np.ndarray:
    """Check the response width against the spec; cut a wider (Matryoshka) response to the stored
    width when the endpoint does not truncate. Re-normalised by the caller."""
    want = spec.dims if spec.dims else (spec.native_dim if spec.local else None)
    if want is None or m.shape[1] == want:
        return m
    if m.shape[1] > want and (spec.local or not spec.send_dimensions):
        return m[:, :want]
    raise EmbedError(f"expected dimension {want}, got {m.shape[1]}")


class Embedder:
    """Embeds texts for one ``EmbedConfig`` with cache, batching, caps and ledger."""

    def __init__(self, cfg: EmbedConfig, client: EndpointClient, budget: Budget | None, cache=None, *,
                 batch_size: int = BATCH_SIZE, batch_tokens: int = BATCH_TOKENS, source: str | None = None):
        self.cfg = cfg
        self.spec = cfg.spec
        self.client = client
        self.budget = budget
        self.cache = cache
        self.batch_size = batch_size
        self.batch_tokens = batch_tokens
        self.source = source  # how ``query_embedder`` found it (None: built directly)
        self.stats = {"cached": 0, "embedded": 0, "calls": 0, "tokens": 0, "cost_usd": 0.0, "cut": 0}
        self._stats_lock = threading.Lock()

    @property
    def local(self) -> bool:
        """No spend: the client is a local endpoint (no key)."""
        return bool(getattr(self.client, "local", False))

    @property
    def model_id(self) -> str:
        return self.cfg.model_id

    def _batches(self, items: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
        out, cur, tok = [], [], 0
        for sha, text in items:
            t = _est_tokens(text)
            if cur and (len(cur) >= self.batch_size or tok + t > self.batch_tokens):
                out.append(cur)
                cur, tok = [], 0
            cur.append((sha, text))
            tok += t
        if cur:
            out.append(cur)
        return out

    def _local_call(self, batch: list[tuple[str, str]]) -> np.ndarray:
        sp = self.spec
        texts = [t for _, t in batch]
        cut = sum(1 for t in texts if _est_tokens(t) > sp.max_tokens)  # an estimate: the server truncates
        body = {"model": sp.api_model, "input": texts, "encoding_format": "float", TRUNCATE_PARAM: sp.max_tokens}
        status, resp = self.client.post("embeddings", body)
        if status != 200 or not isinstance(resp.get("data"), list):
            msg = (resp.get("error") or {}).get("message") if isinstance(resp.get("error"), dict) else None
            raise EmbedError(f"HTTP {status}: {msg or 'unexpected embeddings response'}", status)
        data = sorted(resp["data"], key=lambda d: d.get("index", 0))
        if len(data) != len(texts):
            raise EmbedError(f"expected {len(texts)} vectors, got {len(data)}")
        usage = resp.get("usage") or {}
        tokens = usage.get("prompt_tokens") or usage.get("total_tokens")
        with self._stats_lock:
            self.stats["calls"] += 1
            self.stats["tokens"] += int(tokens or 0)
            self.stats["cut"] += cut
        m = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        return _normalise(fit_width(m, sp))

    def _call(self, batch: list[tuple[str, str]], purpose: str) -> np.ndarray:
        if self.local:
            return self._local_call(batch)
        sp = self.spec
        texts = [t[:sp.max_chars] for _, t in batch]
        cut = sum(1 for _, t in batch if len(t) > sp.max_chars)
        est = sum(_est_tokens(t) for t in texts)
        worst = est * self.cfg.price * 1.5 + 1e-5
        self.budget.reserve(worst)
        body = {"model": sp.api_model, "input": texts, "encoding_format": "float"}
        if sp.dims and sp.send_dimensions:
            body["dimensions"] = sp.dims
        try:
            status, resp = self.client.post("embeddings", body)
        except EmbedError:
            self.budget.record(worst, worst, kind="embed", model=self.model_id, n=len(texts), tokens=None,
                               purpose=purpose, note="uncertain: request failed, worst case booked")
            raise
        if status != 200 or not isinstance(resp.get("data"), list):
            self.budget.release(worst)
            msg = (resp.get("error") or {}).get("message") if isinstance(resp.get("error"), dict) else None
            if status == 402:
                raise EmbedError("HTTP 402: OpenRouter credit exhausted", 402)
            raise EmbedError(f"HTTP {status}: {msg or 'unexpected embeddings response'}", status)
        data = sorted(resp["data"], key=lambda d: d.get("index", 0))
        if len(data) != len(texts):
            self.budget.record(worst, worst, kind="embed", model=self.model_id, n=len(texts), tokens=None,
                               purpose=purpose, note="uncertain: wrong number of vectors")
            raise EmbedError(f"expected {len(texts)} vectors, got {len(data)}")
        usage = resp.get("usage") or {}
        tokens = usage.get("prompt_tokens") or usage.get("total_tokens")
        cost = usage.get("cost")
        if cost is None:
            cost = (tokens or est) * self.cfg.price
        cost = float(cost)
        self.budget.record(worst, cost, kind="embed", model=self.model_id, n=len(texts), tokens=tokens,
                           purpose=purpose)
        with self._stats_lock:
            self.stats["calls"] += 1
            self.stats["tokens"] += int(tokens or 0)
            self.stats["cost_usd"] += cost
            self.stats["cut"] += cut
        m = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        return _normalise(fit_width(m, sp))

    def embed(self, items: Sequence[tuple[str, str]], *, purpose: str = "records") -> dict:
        """``[(text_sha256, text)]`` -> ``{text_sha256: float16 vector}``. Raises ``EmbedError`` /
        ``CapExceeded`` on the first failing batch; vectors of earlier batches are already cached."""
        want = list(dict.fromkeys(items))
        out: dict = {}
        if self.cache is not None and want:
            for sha, (dim, dtype, blob) in self.cache.get_many(self.model_id, [s for s, _ in want]).items():
                out[sha] = np.frombuffer(blob, dtype=dtype).reshape(dim)
        self.stats["cached"] += len(out)
        todo = [(s, self.spec.doc_text(t) if purpose != "query" else t) for s, t in want if s not in out]
        for batch in self._batches(todo):
            m = self._call(batch, purpose).astype(np.float16)
            new = {sha: m[i] for i, (sha, _) in enumerate(batch)}
            if self.cache is not None:
                self.cache.put_many(self.model_id, [(s, v.shape[0], DTYPE, v.tobytes()) for s, v in new.items()])
            out.update(new)
            with self._stats_lock:
                self.stats["embedded"] += len(batch)
        return out

    def embed_texts(self, texts: Sequence[str], *, purpose: str = "records") -> np.ndarray:
        """One request for ``texts`` (documents; the model's document template applied), no cache:
        ``[n, dim]`` float32, L2-normalised. Local: no spend; hosted: caps and ledger as ``embed``."""
        return self._call([("", self.spec.doc_text(t)) for t in texts], purpose)

    def query_text(self, text: str, *, template: str | None = None, target: str | None = None) -> str:
        """The text sent for a query: the model's query template applied (raw for today's default)."""
        return self.spec.query_text(text, template or self.cfg.query_template, target)

    def embed_query(self, text: str, *, template: str | None = None, target: str | None = None) -> np.ndarray:
        import hashlib
        q = self.query_text(text, template=template, target=target)
        sha = hashlib.sha256(("query\n" + q).encode("utf-8")).hexdigest()
        v = self.embed([(sha, q)], purpose="query")[sha]
        return _normalise(v.astype(np.float32)[None, :])[0]


def embed_store(store, embedder: Embedder, *, paper_id: str | None = None) -> dict:
    """Embed every record of the store (or one paper) that lacks a current vector for the model."""
    todo = [r for r in store.chunks_for_embedding(embedder.model_id, paper_id=paper_id)
            if (r["text_embed"] or "").strip()]
    before = dict(embedder.stats)
    error = None
    vecs: dict = {}
    try:
        vecs = embedder.embed([(r["text_sha256"], r["text_embed"]) for r in todo])
    except (EmbedError, CapExceeded) as e:
        error = str(e)
        # keep whatever the cache got before the failure
        if embedder.cache is not None:
            got = embedder.cache.get_many(embedder.model_id, [r["text_sha256"] for r in todo])
            vecs = {s: np.frombuffer(b, dtype=dt).reshape(d) for s, (d, dt, b) in got.items()}
    rows = [{"chunk_id": r["chunk_id"], "paper_id": r["paper_id"], "model_id": embedder.model_id,
             "dim": int(vecs[r["text_sha256"]].shape[0]), "dtype": DTYPE, "text_sha256": r["text_sha256"],
             "vec": np.asarray(vecs[r["text_sha256"]], dtype=np.float16).tobytes()}
            for r in todo if r["text_sha256"] in vecs]
    store.put_vectors(rows)
    papers = sorted({r["paper_id"] for r in rows})
    return {"model_id": embedder.model_id, "missing": len(todo), "stored": len(rows),
            "embedded": embedder.stats["embedded"] - before["embedded"],
            "cached": embedder.stats["cached"] - before["cached"],
            "tokens": embedder.stats["tokens"] - before["tokens"],
            "cost_usd": round(embedder.stats["cost_usd"] - before["cost_usd"], 8),
            "papers": papers, "error": error}


# --- query-time embedder ------------------------------------------------------------------------

@dataclass
class QueryEmbedder:
    """What ``query_embedder`` found: ``embedder`` (None when nothing is available), ``source``
    (``local`` | ``hosted`` | ``hosted_fallback`` | None), ``detail`` (the endpoint, the fallback's
    model id, or the reason nothing is available; for the search layer's ``degraded``)."""
    embedder: "Embedder | None"
    source: str | None
    detail: str


def serve_status(profile: str, *, timeout: float = 20) -> list[dict]:
    """``scripts/serve-model.sh <profile> status`` as a list of ``{gpu, port, up, url}``; ``[]``
    when the script is missing, the environment is not set up, or it fails."""
    from pathlib import Path as _P
    script = _P(__file__).resolve().parents[3] / "scripts" / "serve-model.sh"
    if not script.is_file():
        return []
    try:
        r = subprocess.run(["bash", str(script), profile, "status"], capture_output=True, text=True, timeout=timeout)
        out = json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else []
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    return [e for e in out if isinstance(e, dict)] if isinstance(out, list) else []


def local_endpoints(profile: str | None, status_fn=None) -> list[str]:
    """Base URLs of running local endpoints for ``profile``: ``$PAPERPARSE_EMBED_ENDPOINT``
    (comma-separated) first, else the ``up`` entries of ``serve-model.sh <profile> status``."""
    env = os.environ.get(ENDPOINT_ENV, "").strip()
    if env:
        return [u.strip() for u in env.split(",") if u.strip()]
    if not profile:
        return []
    rows = (status_fn or serve_status)(profile)
    return [r.get("url") or f"http://127.0.0.1:{r['port']}/v1" for r in rows if r.get("up") and (r.get("url") or r.get("port"))]


def query_embedder(model_id: str, *, budget: Budget | None = None, cache=None, transport: Transport | None = None,
                   status_fn=None, query_template: str | None = None) -> QueryEmbedder:
    """The embedder for queries against vectors of ``model_id`` (design §8, U5): a running local
    endpoint for the model's ``serve_profile``, else the registry's ``hosted_fallback`` (a hosted
    model itself for hosted ids) when a key exists, else ``QueryEmbedder(None, None, reason)``.
    A local embedder writes no ledger line."""
    base, dims = _models.split_id(model_id)
    sp = _models.spec(model_id)
    cfg = EmbedConfig(base, dims, query_template)
    if sp.local:
        urls = local_endpoints(sp.serve_profile, status_fn)
        if urls:
            client = EndpointClient(urls[0], None, transport)
            return QueryEmbedder(Embedder(cfg, client, None, cache, source=f"local {urls[0]}"), "local", urls[0])
        fb = sp.hosted_fallback
        if not fb:
            return QueryEmbedder(None, None, f"no local endpoint for {model_id} (serve profile {sp.serve_profile}: "
                                             f"scripts/serve-model.sh {sp.serve_profile} start, or set {ENDPOINT_ENV}) "
                                             f"and no hosted fallback in the registry")
        key = load_key()
        if not key:
            return QueryEmbedder(None, None, f"no local endpoint for {model_id} and no OpenRouter key for the "
                                             f"hosted fallback {fb}")
        fbase, fdims = _models.split_id(fb)
        emb = Embedder(EmbedConfig(fbase, fdims or dims, query_template), OpenRouterClient(key, transport),
                       budget or Budget(), cache, source=f"hosted fallback {fb}")
        return QueryEmbedder(emb, "hosted_fallback", fb)
    key = load_key()
    if not key:
        return QueryEmbedder(None, None, f"no OpenRouter key for the hosted model {model_id} "
                                         f"(OPENROUTER_API_KEY or ~/.config/paperparse/openrouter.env)")
    emb = Embedder(cfg, OpenRouterClient(key, transport), budget or Budget(), cache, source=f"hosted {model_id}")
    return QueryEmbedder(emb, "hosted", model_id)
