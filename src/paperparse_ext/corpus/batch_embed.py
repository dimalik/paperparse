"""Provider batch formats for the hosted comparison arms (PKG-20261128-191). No HTTP here: the server's harness skill
submits the request files and writes the provider's result files back (``index/embed_batch.py``: ``embed-batch
prepare`` / ``ingest``). This module only builds request lines, cuts them into waves and parses / validates results.

**OpenAI** ``/v1/batches`` input line: ``{"custom_id": text_sha256, "method": "POST", "url": "/v1/embeddings",
"body": {"model", "input", "dimensions", "encoding_format": "float"}}``; output line ``{"custom_id", "response":
{"status_code", "body": {"data": [{"embedding"}], "usage": {"prompt_tokens"}}}, "error"}`` (the error file has the same
shape with ``error`` or a status other than 200). The output order is not guaranteed: results are mapped by
``custom_id``. Limits: ≤ 50 000 requests and 200 MB per file.

**Gemini** batch (``asyncBatchEmbedContent``) input line: ``{"key": text_sha256, "request": {"content": {"parts":
[{"text"}]}, "output_dimensionality": 1536, "task_type": "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY"}}``; output line
``{"key", "response": {"embedding": {"values"}}}`` or ``{"key", "error"}``. A vector narrower than 3 072 is
re-normalised here (as is a 3 072-wide answer cut to the stored width). **[unverified field names]** ``task_type`` /
``output_dimensionality`` in a batch line are the ``GEMINI_*`` constants below (snake_case as in the research report;
the REST form is camelCase): adjust them here if the harness reports a rejected field.
"""

from __future__ import annotations

import json
import math
from typing import Iterable, Sequence

import numpy as np

__all__ = ["MAX_REQUESTS", "MAX_BYTES", "GEMINI_TASK_FIELD", "GEMINI_DIM_FIELD", "request_line", "waves",
           "parse_line", "validate_vector", "est_tokens", "FORMATS", "with_text"]

MAX_REQUESTS = 50_000
MAX_BYTES = 190 << 20       # below OpenAI's 200 MB file limit (Gemini's is 2 GB)
GEMINI_TASK_FIELD = "task_type"
GEMINI_DIM_FIELD = "output_dimensionality"
FORMATS = {"openai": "OpenAI /v1/batches JSONL (custom_id = text_sha256)",
           "gemini": "Gemini asyncBatchEmbedContent JSONL (key = text_sha256)"}


def est_tokens(text: str) -> int:
    return math.ceil(len(text) / 3) + 4  # pessimistic, as the embed stage


def request_line(spec, sha: str, text: str, *, query: bool = False) -> dict:
    """One provider batch line for ``text`` (already templated and cut) under id ``sha``."""
    if spec.direct_provider == "openai":
        body = {"model": spec.direct_model, "input": text, "encoding_format": "float"}
        if spec.dims:
            body["dimensions"] = spec.dims
        return {"custom_id": sha, "method": "POST", "url": "/v1/embeddings", "body": body}
    if spec.direct_provider == "gemini":
        req: dict = {"content": {"parts": [{"text": text}]}}
        if spec.dims:
            req[GEMINI_DIM_FIELD] = spec.dims
        tt = spec.query_task_type if query else spec.doc_task_type
        if tt:
            req[GEMINI_TASK_FIELD] = tt
        return {"key": sha, "request": req}
    raise ValueError(f"{spec.model_id} has no batch provider")


def waves(lines: Iterable[tuple[dict, int]], wave_tokens: int, *, max_requests: int = MAX_REQUESTS,
          max_bytes: int = MAX_BYTES) -> list[list[dict]]:
    """``[(line, estimated tokens)]`` → waves of ≤ ``max_requests`` lines, ≤ ``max_bytes`` and ≤ ``wave_tokens``."""
    out, cur, tok, size = [], [], 0, 0
    for line, t in lines:
        b = len(json.dumps(line, ensure_ascii=False).encode()) + 1
        if cur and (len(cur) >= max_requests or tok + t > wave_tokens or size + b > max_bytes):
            out.append(cur)
            cur, tok, size = [], 0, 0
        cur.append(line)
        tok += t
        size += b
    if cur:
        out.append(cur)
    return out


def line_id(line: dict) -> str | None:
    return line.get("custom_id") or line.get("key")


def line_text(line: dict) -> str:
    if "body" in line:
        return line["body"]["input"]
    return line["request"]["content"]["parts"][0]["text"]


def with_text(line: dict, text: str) -> dict:
    """A copy of a request line with another text (a retry with a shorter cut)."""
    x = json.loads(json.dumps(line))
    if "body" in x:
        x["body"]["input"] = text
    else:
        x["request"]["content"]["parts"][0]["text"] = text
    return x


def parse_line(x: dict) -> tuple[str | None, list | None, int | None, str | None, str | None]:
    """A result line of either provider: ``(id, vector | None, usage tokens | None, error | None, model | None)``
    (``model``: the model the provider names in its answer, OpenAI only)."""
    if not isinstance(x, dict):
        return None, None, None, "not an object", None
    if "custom_id" in x:  # OpenAI output / error file
        r = x.get("response") if isinstance(x.get("response"), dict) else {}
        body = r.get("body") if isinstance(r.get("body"), dict) else {}
        if x.get("error") or r.get("status_code") not in (200, None) or not body.get("data"):
            e = x.get("error") or body.get("error") or {}
            return x["custom_id"], None, None, str((e.get("message") if isinstance(e, dict) else e)
                                                    or f"status {r.get('status_code')}"), None
        d = body["data"][0] if isinstance(body["data"], list) and body["data"] else {}
        u = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        tok = u.get("prompt_tokens") or u.get("total_tokens")
        return (x["custom_id"], d.get("embedding") if isinstance(d, dict) else None,
                int(tok) if isinstance(tok, (int, float)) and not isinstance(tok, bool) else None, None,
                body.get("model") if isinstance(body.get("model"), str) else None)
    key = x.get("key")
    if key is None and isinstance(x.get("metadata"), dict):
        key = x["metadata"].get("key")
    r = x.get("response") if isinstance(x.get("response"), dict) else {}
    emb = r.get("embedding") if isinstance(r.get("embedding"), dict) else None
    if emb is None and isinstance(r.get("embeddings"), list) and r["embeddings"] and isinstance(r["embeddings"][0], dict):
        emb = r["embeddings"][0]
    if x.get("error") or not emb:
        e = x.get("error") or x.get("status") or {}
        return key, None, None, str((e.get("message") if isinstance(e, dict) else e) or "no embedding"), None
    u = r.get("usageMetadata") or x.get("usageMetadata") or {}
    tok = u.get("promptTokenCount") if isinstance(u, dict) else None
    return key, emb.get("values"), int(tok) if isinstance(tok, int) else None, None, None


def validate_vector(v, spec) -> np.ndarray | str:
    """A unit float32 vector of the arm's stored width, or why it is unusable. A provider's native-width answer is
    cut to the stored width (Matryoshka) before the norm."""
    if not isinstance(v, list) or not v:
        return "no vector"
    try:
        a = np.asarray(v, dtype=np.float32)
    except (TypeError, ValueError):
        return "non-numeric vector"
    if a.ndim != 1:
        return "not a flat vector"
    want = spec.out_dim
    if a.shape[0] != want:
        if spec.native_dim and a.shape[0] == spec.native_dim and want and want < spec.native_dim:
            a = a[:want]
        else:
            return f"width {a.shape[0]} instead of {want}"
    if not np.isfinite(a).all():
        return "non-finite values"
    n = float(np.linalg.norm(a))
    if not n > 0:
        return "zero vector"
    return a / n


def read_jsonl(data: bytes) -> list:
    out = []
    for line in (data or b"").decode("utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append(None)  # counted as a malformed line
    return out


def ids_of(lines: Sequence[dict]) -> list[str]:
    return [line_id(x) for x in lines]
