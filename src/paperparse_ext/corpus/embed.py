"""Hosted embeddings for the corpus (phase I2): OpenAI text-embedding-3 models through OpenRouter.

- The model is configurable (``--model`` / ``$PAPERPARSE_EMBED_MODEL``; ``--dimensions`` /
  ``$PAPERPARSE_EMBED_DIM`` for Matryoshka truncation). A vector is stored under a *model id*
  ``<model>`` or ``<model>@<dim>``, so two models (or two widths) can sit side by side.
- Vectors are L2-normalised and kept as float16 (store, bundle, cache).
- Texts are embedded in batches; a cache keyed by (model id, ``text_sha256``) makes re-adds,
  rebuilds and repeated queries free.
- Every paid call goes through ``spend.Budget`` (hard caps $2/month, $0.50/command) and the ledger.
- The key: ``$OPENROUTER_API_KEY`` or ``~/.config/paperparse/openrouter.env``, loaded into the
  process environment only. It is never printed or logged.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .spend import Budget, CapExceeded

__all__ = ["DEFAULT_MODEL", "DEFAULT_DIM", "PRICES", "EmbedConfig", "EmbedError", "OpenRouterClient",
           "Embedder", "load_key", "embed_config", "embed_store", "default_cache_path", "KEY_FILE", "API_BASE"]

API_BASE = "https://openrouter.ai/api/v1"
KEY_FILE = Path.home() / ".config/paperparse/openrouter.env"
DEFAULT_MODEL = "openai/text-embedding-3-small"
DEFAULT_DIM: int | None = None            # native width (1536 for -small)
PRICES = {                                # USD per input token, OpenRouter models list 2026-11-25
    "openai/text-embedding-3-small": 0.02e-6,
    "openai/text-embedding-3-large": 0.13e-6,
}
UNKNOWN_PRICE = 0.20e-6                   # conservative worst case for a model not in PRICES
BATCH_SIZE = 128
BATCH_TOKENS = 100_000                    # estimated tokens per request
MAX_INPUT_CHARS = 16_000                  # far below the 8 191-token input limit for prose
DTYPE = "float16"


class EmbedError(RuntimeError):
    pass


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


def _http_transport(url: str, body: dict, key: str, timeout: float = 120) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "X-Title": "paperparse"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


class OpenRouterClient:
    def __init__(self, key: str, transport: Transport | None = None, base: str = API_BASE):
        self._key = key
        self._transport = transport or _http_transport
        self.base = base

    def __repr__(self) -> str:  # never show the key
        return f"OpenRouterClient(base={self.base!r})"

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        try:
            return self._transport(f"{self.base}/{path.lstrip('/')}", body, self._key)
        except (OSError, ValueError) as e:  # network error / bad JSON: the call may have been billed
            raise EmbedError(f"request failed: {type(e).__name__}: {e}") from e


@dataclass(frozen=True)
class EmbedConfig:
    model: str = DEFAULT_MODEL
    dimensions: int | None = DEFAULT_DIM

    @property
    def model_id(self) -> str:
        return f"{self.model}@{self.dimensions}" if self.dimensions else self.model

    @property
    def price(self) -> float:
        return PRICES.get(self.model, UNKNOWN_PRICE)


def embed_config(model: str | None = None, dimensions: int | None = None) -> EmbedConfig:
    model = model or os.environ.get("PAPERPARSE_EMBED_MODEL") or DEFAULT_MODEL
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


class Embedder:
    """Embeds texts for one ``EmbedConfig`` with cache, batching, caps and ledger."""

    def __init__(self, cfg: EmbedConfig, client: OpenRouterClient, budget: Budget, cache=None, *,
                 batch_size: int = BATCH_SIZE, batch_tokens: int = BATCH_TOKENS):
        self.cfg = cfg
        self.client = client
        self.budget = budget
        self.cache = cache
        self.batch_size = batch_size
        self.batch_tokens = batch_tokens
        self.stats = {"cached": 0, "embedded": 0, "calls": 0, "tokens": 0, "cost_usd": 0.0}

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

    def _call(self, batch: list[tuple[str, str]], purpose: str) -> np.ndarray:
        texts = [t[:MAX_INPUT_CHARS] for _, t in batch]
        est = sum(_est_tokens(t) for t in texts)
        worst = est * self.cfg.price * 1.5 + 1e-5
        self.budget.reserve(worst)
        body = {"model": self.cfg.model, "input": texts, "encoding_format": "float"}
        if self.cfg.dimensions:
            body["dimensions"] = self.cfg.dimensions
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
                raise EmbedError("HTTP 402: OpenRouter credit exhausted")
            raise EmbedError(f"HTTP {status}: {msg or 'unexpected embeddings response'}")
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
        self.stats["calls"] += 1
        self.stats["tokens"] += int(tokens or 0)
        self.stats["cost_usd"] += cost
        m = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        if self.cfg.dimensions and m.shape[1] != self.cfg.dimensions:
            raise EmbedError(f"expected dimension {self.cfg.dimensions}, got {m.shape[1]}")
        return _normalise(m)

    def embed(self, items: Sequence[tuple[str, str]], *, purpose: str = "records") -> dict:
        """``[(text_sha256, text)]`` -> ``{text_sha256: float16 vector}``. Raises ``EmbedError`` /
        ``CapExceeded`` on the first failing batch; vectors of earlier batches are already cached."""
        want = list(dict.fromkeys(items))
        out: dict = {}
        if self.cache is not None and want:
            for sha, (dim, dtype, blob) in self.cache.get_many(self.model_id, [s for s, _ in want]).items():
                out[sha] = np.frombuffer(blob, dtype=dtype).reshape(dim)
        self.stats["cached"] += len(out)
        todo = [(s, t) for s, t in want if s not in out]
        for batch in self._batches(todo):
            m = self._call(batch, purpose).astype(np.float16)
            new = {sha: m[i] for i, (sha, _) in enumerate(batch)}
            if self.cache is not None:
                self.cache.put_many(self.model_id, [(s, v.shape[0], DTYPE, v.tobytes()) for s, v in new.items()])
            out.update(new)
            self.stats["embedded"] += len(batch)
        return out

    def embed_query(self, text: str) -> np.ndarray:
        import hashlib
        sha = hashlib.sha256(("query\n" + text).encode("utf-8")).hexdigest()
        v = self.embed([(sha, text)], purpose="query")[sha]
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
