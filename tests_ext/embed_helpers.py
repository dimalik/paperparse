"""A fake OpenAI-compatible embeddings endpoint (local vLLM or OpenRouter) for the embed tests.

Vectors are a deterministic function of the text (seeded by its sha256), so equal texts give
equal vectors on every call; ``rotate=True`` returns them under a fixed rotation (a "wrong model").
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path

import numpy as np

LOCK_VERSION = json.loads((Path(__file__).resolve().parents[1] / "serve" / "vllm.lock").read_text())["vllm"]
PRICES = {"openai/text-embedding-3-small": "0.00000002", "openai/text-embedding-3-large": "0.00000013",
          "google/gemini-embedding-001": "0.00000015"}


def vec(text: str, dim: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed).standard_normal(dim).astype(np.float32)


class FakeEndpoint:
    """``(url, body | None, key | None) -> (status, json)``. Records every call."""

    def __init__(self, dim: int = 1024, *, rotate: bool = False, version: str | None = LOCK_VERSION,
                 status: int = 200, prices: dict | None = None, fail_after: int | None = None, fail_if=None):
        self.dim = dim
        self.rotate = rotate
        self.version = version
        self.status = status
        self.prices = dict(PRICES if prices is None else prices)
        self.fail_after = fail_after
        self.fail_if = fail_if  # a predicate on a text: a request holding such a text answers 503
        self.calls: list[tuple[str, dict | None, str | None]] = []
        self.lock = threading.Lock()
        self._rot = None

    @property
    def embed_calls(self):
        return [c for c in self.calls if c[0].endswith("/embeddings") and c[1] is not None]

    def texts(self) -> list[str]:
        return [t for _, b, _ in self.embed_calls for t in b["input"]]

    def _vec(self, t: str, dim: int) -> list[float]:
        v = vec(t, dim)
        if self.rotate:
            if self._rot is None or self._rot.shape[0] != dim:
                q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((dim, dim)))
                self._rot = q.astype(np.float32)
            v = self._rot @ v
        return v.tolist()

    def __call__(self, url, body, key):
        with self.lock:
            self.calls.append((url, body, key))
            n_embed = len(self.embed_calls)
        if body is None:
            if url.endswith("/version"):
                return (200, {"version": self.version}) if self.version else (404, {})
            if url.endswith("/models"):
                return 200, {"data": [{"id": k, "pricing": {"prompt": v}} for k, v in self.prices.items()]}
            return 404, {}
        if self.fail_after is not None and n_embed > self.fail_after:
            return 503, {"error": {"message": "server down"}}
        if self.fail_if is not None and any(self.fail_if(t) for t in body["input"]):
            return 503, {"error": {"message": "server down"}}
        if self.status != 200:
            return self.status, {"error": {"message": f"HTTP {self.status}"}}
        dim = body.get("dimensions") or self.dim
        data = [{"index": i, "embedding": self._vec(t, dim)} for i, t in enumerate(body["input"])]
        tok = sum(len(t.split()) for t in body["input"])
        usage = {"prompt_tokens": tok, "total_tokens": tok}
        if key:
            usage["cost"] = tok * float(self.prices.get(body["model"], "0.0000001"))
        return 200, {"data": data, "usage": usage}


@contextlib.contextmanager
def fake_embed_env(fake: FakeEndpoint, refvec_dir: Path | None = None, model: str = "qwen3-embedding-0.6b"):
    """Point ``stage_embed`` at ``fake`` and the smoke at reference vectors made from it."""
    from paperparse_ext.index import refvec, stage_embed

    d = Path(refvec_dir) if refvec_dir else Path(tempfile.mkdtemp(prefix="refvec-"))
    old_env = os.environ.get(refvec.REFVEC_ENV)
    old_t = stage_embed.TRANSPORT
    os.environ[refvec.REFVEC_ENV] = str(d)
    try:
        if not refvec.refvec_path(model).exists():
            from paperparse_ext.corpus import models
            maker = FakeEndpoint(models.spec(model).native_dim)  # a clean (unrotated) fake is the known-good server
            refvec.make_refvec(model, "http://fake-embed/v1", transport=maker)
        stage_embed.TRANSPORT = fake
        yield d
    finally:
        stage_embed.TRANSPORT = old_t
        if old_env is None:
            os.environ.pop(refvec.REFVEC_ENV, None)
        else:
            os.environ[refvec.REFVEC_ENV] = old_env
