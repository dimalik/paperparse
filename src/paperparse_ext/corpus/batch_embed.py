"""Provider batch embeddings for the hosted comparison arms (PKG-20261128-191): half price, results within 24 h
(OpenAI) / 48 h (Gemini). Standard library only (plus NumPy for the vectors).

**Keys and endpoints** come from the process environment only, never from a file, an argument or a log:
``OPENAI_API_KEY`` / ``GEMINI_API_KEY``, with optional base-URL overrides ``OPENAI_BASE_URL`` (default
``https://api.openai.com/v1``) and ``GEMINI_BASE_URL`` (default ``https://generativelanguage.googleapis.com``), so a
server can point them at its own gateway. A key is sent only to its configured base (an upload URL on another host
gets no key header); redirects are refused; no ``repr`` and no message here contains a key.

**OpenAI** (``OpenAIBatch``): one JSONL line per text, ``{"custom_id": text_sha256, "method": "POST", "url":
"/v1/embeddings", "body": {model, input, dimensions, encoding_format}}``; the file is uploaded (``POST /files``,
``purpose=batch``), the job created (``POST /batches``, ``endpoint=/v1/embeddings``, ``completion_window=24h``,
``metadata.paperparse_wave``) and polled (``GET /batches/{id}``); ``output_file_id`` / ``error_file_id`` are
downloaded (``GET /files/{id}/content``). The output order is not guaranteed: results are mapped by ``custom_id``.
Limits: ≤ 50 000 requests and 200 MB per file (and per embeddings batch ≤ 50 000 inputs).

**Gemini** (``GeminiBatch``): the JSONL file goes through the Files API (resumable upload,
``/upload/v1beta/files``), the job is created with ``POST /v1beta/models/{model}:asyncBatchEmbedContent`` (header
``x-goog-api-key``), polled (``GET /v1beta/{batches/…}``, states PENDING / RUNNING / SUCCEEDED / FAILED / CANCELLED /
EXPIRED, prefixes such as ``BATCH_STATE_`` / ``JOB_STATE_`` are stripped), and its ``responsesFile`` downloaded
(``/download/v1beta/{file}:download?alt=media``; ``inlinedResponses`` are read too). Each line: ``{"key":
text_sha256, "request": {"content": {"parts": [{"text": …}]}, "output_dimensionality": 1536, "task_type":
"RETRIEVAL_DOCUMENT", "auto_truncate": true}}``; vectors narrower than 3 072 are re-normalised here. A line without
``key`` in the answer is mapped by input order (results come in input order). Expired jobs (48 h) have no results.
**[unverified field names]** ``task_type`` / ``output_dimensionality`` in a batch line, the ``auto_truncate`` field
and its default, and the exact shape of the create / poll answers are not checked against a live call: they are the
``GEMINI_*`` constants below (easy to adjust); the parity line of the runbook (200 texts) shows a mismatch for cents.

**Waves and state** (``run_batches``): texts not yet cached are cut into waves of ≤ ``max_requests`` lines, ≤
``max_bytes`` and ≤ ``wave_tokens`` estimated tokens (the provider's enqueued-token budget; configurable), one wave in
flight at a time. Per wave, in this order, each step appended to the state file (JSONL, fsync'd) before the next:
the wave and its text list (``waves/<wave>.shas``) with a **committed worst-case reservation** in the spend ledger
(``Budget.commit``), the uploaded file id, the **job id (before any poll)**. A rerun reads the state and resumes every
unfinished wave by polling its job — a job is never created twice for a wave (before creating, a lost create is
looked for by the wave's tag). On a terminal state the output and error files are downloaded, **every vector is
validated** (a list of finite numbers of the stored width, non-zero norm; re-normalised), the reservation is
**settled** with the actual cost (usage tokens when the provider reports them, else the estimate, × the batch
price), and **every uploaded and produced file is deleted**. Failed lines, invalid vectors and the texts of an
expired or cancelled job are submitted again in a later wave, up to ``max_attempts`` times; a job that ``failed``
as a whole stops with ``BatchError`` (its file is deleted, its reservation settled).

**Direct interactive clients** (``direct_client``): OpenAI ``/v1/embeddings`` with the provider's model name, Gemini
``:batchEmbedContents`` with the task type; both answer in the OpenAI shape ``corpus.embed.Embedder`` reads. They make
query vectors of the hosted arms and the parity check (``parity``: the same texts through batch and interactive,
cosine ≥ ``PARITY_MIN_COSINE``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

__all__ = ["PROVIDER_ENV", "provider_key", "provider_base", "provider_available", "BatchError", "BatchPending",
           "OpenAIBatch", "GeminiBatch", "batch_client", "WaveState", "run_batches", "direct_client",
           "GeminiDirectClient", "OpenAIDirectClient", "parity", "PARITY_MIN_COSINE", "STATES", "TERMINAL",
           "http_transport", "DEFAULT_WAVE_TOKENS", "validate_vector"]

OPENAI_BASE = "https://api.openai.com/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com"
PROVIDER_ENV = {"openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL", OPENAI_BASE),
                "gemini": ("GEMINI_API_KEY", "GEMINI_BASE_URL", GEMINI_BASE)}
STATES = ("pending", "running", "succeeded", "failed", "cancelled", "expired")
TERMINAL = ("succeeded", "failed", "cancelled", "expired")
# the providers' enqueued-token budgets differ by account tier (Gemini 500 k / 5 M / 10 M); one wave stays below
DEFAULT_WAVE_TOKENS = {"openai": 3_000_000, "gemini": 5_000_000}
MAX_REQUESTS = 50_000
OPENAI_MAX_BYTES = 190 << 20        # below the 200 MB file limit
GEMINI_MAX_BYTES = 1900 << 20       # below the 2 GB Files API limit
POLL_S = 30.0
MAX_WAIT_S = 50 * 3600.0            # longer than either completion window
MAX_ATTEMPTS = 3
WORST_FACTOR = 1.5                  # the reservation: estimated tokens × batch price × this
PARITY_MIN_COSINE = 0.999
HTTP_TIMEOUT = 300.0
# Gemini batch-line field names [unverified against a live call; adjust here]
GEMINI_TASK_FIELD = "task_type"
GEMINI_DIM_FIELD = "output_dimensionality"
GEMINI_TRUNCATE_FIELD = "auto_truncate"   # explicit: inputs beyond 2 048 tokens are truncated, never refused
GEMINI_TRUNCATE_VALUE = True
GEMINI_API = "v1beta"

HttpTransport = Callable[[str, str, dict, "bytes | None"], "tuple[int, dict, bytes]"]


class BatchError(RuntimeError):
    """A batch that cannot finish (a failed job, lines failing ``max_attempts`` times, a broken answer)."""


class BatchPending(RuntimeError):
    """A job still runs after ``max_wait_s``: rerun the same command to resume it (it is never created again)."""


def provider_key(provider: str | None) -> str | None:
    if provider not in PROVIDER_ENV:
        return None
    return os.environ.get(PROVIDER_ENV[provider][0]) or None


def provider_base(provider: str) -> str:
    _, env, default = PROVIDER_ENV[provider]
    return (os.environ.get(env) or default).rstrip("/")


def provider_available(spec) -> bool:
    """The arm's direct provider has its key in the environment."""
    return bool(getattr(spec, "direct_provider", None)) and provider_key(spec.direct_provider) is not None


# --- HTTP ------------------------------------------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # a key is never sent elsewhere
        raise urllib.error.URLError(f"HTTP {code} redirect refused")


_OPENER = urllib.request.build_opener(_NoRedirect())


def http_transport(method: str, url: str, headers: dict, data: bytes | None,
                   timeout: float = HTTP_TIMEOUT) -> tuple[int, dict, bytes]:
    """One HTTP exchange: ``(status, lower-case headers, body)``; an HTTP error status is returned, not raised."""
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        hdrs = {k.lower(): v for k, v in (e.headers.items() if e.headers is not None else [])}
        return e.code, hdrs, e.read() or b""


class _Http:
    """Auth headers on requests to the configured base only; the key never appears in a message or ``repr``."""

    def __init__(self, provider: str, key: str, base: str, transport: HttpTransport | None):
        self.provider = provider
        self._key = key
        self.base = base.rstrip("/")
        self._transport = transport or http_transport

    def __repr__(self) -> str:
        return f"_Http(provider={self.provider!r}, base={self.base!r})"

    def _auth(self, url: str) -> dict:
        if not url.startswith(self.base + "/") and url != self.base:
            return {}
        return {"Authorization": f"Bearer {self._key}"} if self.provider == "openai" else {"x-goog-api-key": self._key}

    def request(self, method: str, url: str, *, data: bytes | None = None, headers: dict | None = None
                ) -> tuple[int, dict, bytes]:
        url = url if url.startswith(("http://", "https://")) else f"{self.base}/{url.lstrip('/')}"
        h = {**(headers or {}), **self._auth(url)}
        try:
            st, rh, body = self._transport(method, url, h, data)
        except (OSError, ValueError) as e:
            raise BatchError(f"{self.provider} {method} {_path(url)} failed: {type(e).__name__}: {_scrub(str(e))}") from e
        return int(st), {str(k).lower(): v for k, v in (rh or {}).items()}, body or b""

    def json(self, method: str, url: str, body: dict | None = None, *, ok=(200,)) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        st, _, raw = self.request(method, url, data=data, headers={"Content-Type": "application/json"} if data else {})
        try:
            out = json.loads(raw or b"{}")
        except ValueError:
            out = {}
        if st not in ok:
            msg = ((out.get("error") or {}).get("message") if isinstance(out, dict) and isinstance(out.get("error"),
                                                                                                 dict) else None)
            raise BatchError(f"{self.provider} {method} {_path(url)}: HTTP {st}: {_scrub(msg or 'unexpected answer')}")
        return out if isinstance(out, dict) else {"_value": out}


def _path(url: str) -> str:
    """The path of a URL without its query (an upload URL may carry tokens)."""
    return urllib.parse.urlsplit(url).path or url


def _scrub(msg: str) -> str:
    """Remove any key of the environment from a message (a provider may echo a header)."""
    for env, _, _ in PROVIDER_ENV.values():
        k = os.environ.get(env)
        if k and k in msg:
            msg = msg.replace(k, "<key>")
    return msg[:500]


def _multipart(fields: dict, file_name: str, data: bytes) -> tuple[bytes, str]:
    b = "pp" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\n"
                 f"Content-Type: application/jsonl\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def _jsonl(data: bytes) -> list[dict]:
    out = []
    for line in (data or b"").decode("utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                x = json.loads(line)
            except ValueError:
                continue
            if isinstance(x, dict):
                out.append(x)
    return out


def validate_vector(v, dim: int | None) -> np.ndarray | str:
    """A unit float32 vector, or the reason it is unusable."""
    if not isinstance(v, list) or not v:
        return "no vector"
    try:
        a = np.asarray(v, dtype=np.float32)
    except (TypeError, ValueError):
        return "non-numeric vector"
    if a.ndim != 1:
        return "not a flat vector"
    if dim and a.shape[0] != dim:
        return f"width {a.shape[0]} instead of {dim}"
    if not np.isfinite(a).all():
        return "non-finite values"
    n = float(np.linalg.norm(a))
    if not n > 0:
        return "zero vector"
    return a / n


# --- provider clients ------------------------------------------------------------------------------------------

@dataclass
class JobStatus:
    state: str                 # one of STATES
    raw: str                   # the provider's own state name
    output_files: list         # file ids / names to download
    error_files: list
    inline: list | None = None  # Gemini inlinedResponses
    message: str = ""


class OpenAIBatch:
    provider = "openai"
    max_requests = MAX_REQUESTS
    max_bytes = OPENAI_MAX_BYTES

    def __init__(self, spec, key: str, base: str | None = None, transport: HttpTransport | None = None):
        self.spec = spec
        self.http = _Http("openai", key, base or provider_base("openai"), transport)
        self.dim = spec.out_dim

    def __repr__(self) -> str:
        return f"OpenAIBatch({self.spec.model_id!r}, base={self.http.base!r})"

    def line(self, sha: str, text: str) -> dict:
        body = {"model": self.spec.direct_model, "input": text, "encoding_format": "float"}
        if self.spec.dims:
            body["dimensions"] = self.spec.dims
        return {"custom_id": sha, "method": "POST", "url": "/v1/embeddings", "body": body}

    def upload(self, data: bytes, name: str) -> str:
        body, ctype = _multipart({"purpose": "batch"}, name, data)
        st, _, raw = self.http.request("POST", "files", data=body, headers={"Content-Type": ctype})
        out = _loads(raw)
        if st != 200 or not out.get("id"):
            raise BatchError(f"openai file upload: HTTP {st}: {_err(out)}")
        return out["id"]

    def create(self, file_id: str, tag: str) -> str:
        out = self.http.json("POST", "batches", {"input_file_id": file_id, "endpoint": "/v1/embeddings",
                                                 "completion_window": "24h", "metadata": {"paperparse_wave": tag}})
        if not out.get("id"):
            raise BatchError("openai batch create: no id in the answer")
        return out["id"]

    def find(self, tag: str) -> str | None:
        """A job created for ``tag`` whose create answer was lost (best effort; None when the list fails)."""
        try:
            out = self.http.json("GET", "batches?limit=100")
        except BatchError:
            return None
        for b in out.get("data") or []:
            if isinstance(b, dict) and (b.get("metadata") or {}).get("paperparse_wave") == tag and b.get("id"):
                return b["id"]
        return None

    _MAP = {"validating": "pending", "in_progress": "running", "finalizing": "running", "cancelling": "running",
            "completed": "succeeded", "failed": "failed", "expired": "expired", "cancelled": "cancelled"}

    def poll(self, job_id: str) -> JobStatus:
        out = self.http.json("GET", f"batches/{job_id}")
        raw = str(out.get("status") or "")
        errs = out.get("errors") if isinstance(out.get("errors"), dict) else {}
        msg = "; ".join(str((e or {}).get("message")) for e in (errs.get("data") or [])[:3] if isinstance(e, dict))
        return JobStatus(self._MAP.get(raw, "running"), raw, [x for x in [out.get("output_file_id")] if x],
                         [x for x in [out.get("error_file_id")] if x], None, msg)

    def download(self, file_id: str) -> bytes:
        st, _, raw = self.http.request("GET", f"files/{file_id}/content")
        if st != 200:
            raise BatchError(f"openai download of {file_id}: HTTP {st}")
        return raw

    def delete(self, file_id: str) -> bool:
        try:
            st, _, _ = self.http.request("DELETE", f"files/{file_id}")
        except BatchError:
            return False
        return st in (200, 204, 404)

    def parse(self, data: bytes, order: Sequence[str]) -> tuple[dict, dict]:
        """``({sha: (vector list, tokens | None)}, {sha: error})`` of an output or error file."""
        res, errs = {}, {}
        for x in _jsonl(data):
            sha = x.get("custom_id")
            if not sha:
                continue
            r = x.get("response") if isinstance(x.get("response"), dict) else {}
            body = r.get("body") if isinstance(r.get("body"), dict) else {}
            if x.get("error") or r.get("status_code") not in (200, None) or not body.get("data"):
                e = x.get("error") or body.get("error") or {}
                errs[sha] = str((e.get("message") if isinstance(e, dict) else e) or f"status {r.get('status_code')}")
                continue
            d = body["data"][0] if isinstance(body["data"], list) and body["data"] else {}
            u = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            tok = u.get("prompt_tokens") or u.get("total_tokens")
            res[sha] = (d.get("embedding") if isinstance(d, dict) else None,
                        int(tok) if isinstance(tok, (int, float)) else None)
        return res, errs


class GeminiBatch:
    provider = "gemini"
    max_requests = MAX_REQUESTS
    max_bytes = GEMINI_MAX_BYTES

    def __init__(self, spec, key: str, base: str | None = None, transport: HttpTransport | None = None):
        self.spec = spec
        self.http = _Http("gemini", key, base or provider_base("gemini"), transport)
        self.dim = spec.out_dim

    def __repr__(self) -> str:
        return f"GeminiBatch({self.spec.model_id!r}, base={self.http.base!r})"

    def line(self, sha: str, text: str) -> dict:
        req: dict = {"content": {"parts": [{"text": text}]}}
        if self.spec.dims:
            req[GEMINI_DIM_FIELD] = self.spec.dims
        if self.spec.doc_task_type:
            req[GEMINI_TASK_FIELD] = self.spec.doc_task_type
        if GEMINI_TRUNCATE_FIELD:
            req[GEMINI_TRUNCATE_FIELD] = GEMINI_TRUNCATE_VALUE
        return {"key": sha, "request": req}

    def upload(self, data: bytes, name: str) -> str:
        st, hdr, raw = self.http.request(
            "POST", f"upload/{GEMINI_API}/files", data=json.dumps({"file": {"display_name": name}}).encode(),
            headers={"X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                     "X-Goog-Upload-Header-Content-Length": str(len(data)),
                     "X-Goog-Upload-Header-Content-Type": "application/jsonl", "Content-Type": "application/json"})
        url = hdr.get("x-goog-upload-url")
        if st != 200 or not url:
            raise BatchError(f"gemini upload start: HTTP {st}: {_err(_loads(raw))}")
        st, _, raw = self.http.request("POST", url, data=data, headers={
            "Content-Length": str(len(data)), "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize"})
        out = _loads(raw)
        f = out.get("file") if isinstance(out.get("file"), dict) else out
        if st != 200 or not (f or {}).get("name"):
            raise BatchError(f"gemini upload: HTTP {st}: {_err(out)}")
        return f["name"]

    def create(self, file_id: str, tag: str) -> str:
        out = self.http.json("POST", f"{GEMINI_API}/models/{self.spec.direct_model}:asyncBatchEmbedContent",
                             {"batch": {"display_name": tag, "input_config": {"file_name": file_id}}})
        b = out.get("batch") if isinstance(out.get("batch"), dict) else {}
        name = out.get("name") or b.get("name")
        if not name:
            raise BatchError("gemini batch create: no name in the answer")
        return name

    def find(self, tag: str) -> str | None:
        try:
            out = self.http.json("GET", f"{GEMINI_API}/batches?pageSize=100")
        except BatchError:
            return None
        for b in (out.get("batches") or out.get("operations") or []):
            if not isinstance(b, dict):
                continue
            md = b.get("metadata") if isinstance(b.get("metadata"), dict) else b
            if (md.get("displayName") or md.get("display_name")) == tag and b.get("name"):
                return b["name"]
        return None

    def poll(self, job_id: str) -> JobStatus:
        out = self.http.json("GET", f"{GEMINI_API}/{job_id}")
        md = out.get("metadata") if isinstance(out.get("metadata"), dict) else {}
        raw = str(md.get("state") or out.get("state") or (out.get("batch") or {}).get("state") or "")
        st = raw.rsplit("_", 1)[-1].lower() if raw else ""
        if st not in STATES:
            st = "failed" if out.get("done") and out.get("error") else ("succeeded" if out.get("done") else "running")
        files = [x for x in [_find(out, ("responsesFile", "responses_file"))] if isinstance(x, str) and x]
        inline = _find(out, ("inlinedResponses", "inlined_responses"))
        if isinstance(inline, dict):
            inline = inline.get("inlinedResponses") or inline.get("inlined_responses")
        err = out.get("error") if isinstance(out.get("error"), dict) else {}
        return JobStatus(st, raw, files, [], inline if isinstance(inline, list) else None, str(err.get("message") or ""))

    def download(self, file_id: str) -> bytes:
        st, _, raw = self.http.request("GET", f"download/{GEMINI_API}/{file_id}:download?alt=media")
        if st != 200:
            raise BatchError(f"gemini download of {file_id}: HTTP {st}")
        return raw

    def delete(self, file_id: str) -> bool:
        try:
            st, _, _ = self.http.request("DELETE", f"{GEMINI_API}/{file_id}")
        except BatchError:
            return False
        return st in (200, 204, 404)

    def parse(self, data: bytes, order: Sequence[str], lines: list | None = None) -> tuple[dict, dict]:
        res, errs = {}, {}
        rows = _jsonl(data) if lines is None else [x for x in lines if isinstance(x, dict)]
        for i, x in enumerate(rows):
            sha = x.get("key") or ((x.get("metadata") or {}).get("key") if isinstance(x.get("metadata"), dict)
                                   else None) or (order[i] if i < len(order) else None)
            if not sha:
                continue
            r = x.get("response") if isinstance(x.get("response"), dict) else {}
            emb = r.get("embedding") if isinstance(r.get("embedding"), dict) else None
            if emb is None and isinstance(r.get("embeddings"), list) and r["embeddings"]:
                emb = r["embeddings"][0] if isinstance(r["embeddings"][0], dict) else None
            if x.get("error") or not emb:
                e = x.get("error") or x.get("status") or {}
                errs[sha] = str((e.get("message") if isinstance(e, dict) else e) or "no embedding")
                continue
            res[sha] = (emb.get("values"), None)
        return res, errs


def _find(obj, names):
    """The first value under any of ``names`` anywhere in ``obj`` (breadth-first)."""
    todo = [obj]
    while todo:
        x = todo.pop(0)
        if isinstance(x, dict):
            for n in names:
                if n in x:
                    return x[n]
            todo.extend(v for v in x.values() if isinstance(v, (dict, list)))
        elif isinstance(x, list):
            todo.extend(v for v in x if isinstance(v, (dict, list)))
    return None


def _loads(raw: bytes) -> dict:
    try:
        out = json.loads(raw or b"{}")
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


def _err(out: dict) -> str:
    e = out.get("error")
    return _scrub(str((e.get("message") if isinstance(e, dict) else e) or "unexpected answer"))


def batch_client(spec, transport: HttpTransport | None = None):
    """The batch client of the arm's direct provider (its key from the environment); None without the key."""
    key = provider_key(spec.direct_provider)
    if not key:
        return None
    cls = {"openai": OpenAIBatch, "gemini": GeminiBatch}[spec.direct_provider]
    return cls(spec, key, provider_base(spec.direct_provider), transport)


# --- state ---------------------------------------------------------------------------------------------------

class WaveState:
    """The append-only state of one vector set's batches: ``<path>`` (JSONL events) and ``<path stem>.waves/``
    (one text-hash list per wave). Every append is flushed and fsync'd before the next provider call."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.dir = self.path.with_name(self.path.name.removesuffix(".jsonl") + ".waves")

    def events(self) -> list[dict]:
        return _jsonl(self.path.read_bytes()) if self.path.is_file() else []

    def append(self, ev: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        e = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **ev}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def write_shas(self, wave: str, shas: Sequence[str]) -> str:
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / f"{wave}.shas"
        data = "".join(s + "\n" for s in shas)
        tmp = p.with_name(f".{p.name}.tmp-{os.getpid()}")
        tmp.write_text(data, encoding="ascii")
        os.replace(tmp, p)
        return hashlib.sha256(data.encode()).hexdigest()

    def read_shas(self, wave: str) -> list[str]:
        p = self.dir / f"{wave}.shas"
        return [x for x in p.read_text(encoding="ascii").splitlines() if x] if p.is_file() else []

    def waves(self) -> dict:
        """``{wave: {wave, n, tokens, reservation_id, attempt, file_id, job_id, done (event | None)}}`` in order."""
        out: dict = {}
        for e in self.events():
            w = e.get("wave")
            if not w:
                continue
            if e.get("ev") == "wave":
                out[w] = {**e, "file_id": None, "job_id": None, "done": None}
            elif w in out and e.get("ev") == "uploaded":
                out[w]["file_id"] = e.get("file_id")
            elif w in out and e.get("ev") == "submitted":
                out[w]["job_id"] = e.get("job_id")
            elif w in out and e.get("ev") == "done":
                out[w]["done"] = e
        return out


# --- the driver ----------------------------------------------------------------------------------------------

def _est_tokens(text: str) -> int:
    return math.ceil(len(text) / 3) + 4


def _first_wave(todo: Sequence[str], texts: dict, client, wave_tokens: int, est) -> list[tuple[str, str]]:
    """The next wave: texts of ``todo`` in order up to ``max_requests`` lines, ``max_bytes`` and ``wave_tokens``."""
    cur, tok, size = [], 0, 0
    for sha in todo:
        text = texts[sha]
        t = est(text)
        b = len(json.dumps(client.line(sha, text), ensure_ascii=False).encode()) + 1
        if cur and (len(cur) >= client.max_requests or tok + t > wave_tokens or size + b > client.max_bytes):
            break
        cur.append((sha, text))
        tok += t
        size += b
    return cur


def run_batches(client, items: Sequence[tuple[str, str]], *, state: WaveState, budget, have: Callable,
                put: Callable, price: float, wave_tokens: int | None = None, est=_est_tokens, log=None,
                sleep: Callable[[float], None] = time.sleep, poll_s: float = POLL_S, max_wait_s: float = MAX_WAIT_S,
                max_attempts: int = MAX_ATTEMPTS, purpose: str = "records", clock: Callable[[], float] = time.monotonic
                ) -> dict:
    """Embed ``items`` (``[(text_sha256, text exactly as sent)]``) through provider batches. ``have(shas) -> set``:
    the hashes already stored (the embedding cache); ``put({sha: float32 unit vector})`` stores fresh vectors.
    Resumes the unfinished waves of ``state`` first (never creating their jobs again). Returns counts and spend.
    Raises ``BatchError`` (a failed job, lines failing ``max_attempts`` times), ``BatchPending`` (still running
    after ``max_wait_s``) or ``spend.CapExceeded`` (before a wave is submitted)."""
    say = log or (lambda m: None)
    texts = dict(items)
    stats = {"waves_submitted": 0, "waves_resumed": 0, "jobs_created": 0, "embedded": 0, "failed_lines": 0,
             "tokens": 0, "cost_usd": 0.0, "files_deleted": 0, "files_not_deleted": 0, "provider": client.provider}
    wave_tokens = int(wave_tokens or DEFAULT_WAVE_TOKENS.get(client.provider, 3_000_000))
    attempts: dict[str, int] = {}
    waves = state.waves()
    for w in waves.values():
        for s in state.read_shas(w["wave"]):
            attempts[s] = attempts.get(s, 0) + 1
    # 1. unfinished waves of an earlier run: poll (create only when no job was ever recorded)
    for w in [w for w in waves.values() if w["done"] is None]:
        stats["waves_resumed"] += 1
        say(f"batch {w['wave']}: resuming ({'job ' + w['job_id'] if w['job_id'] else 'no job recorded yet'})")
        _finish(client, w, state, texts, budget, put, price, est, say, sleep, poll_s, max_wait_s, stats, purpose,
                clock)
    # 2. what is still missing (never cached, failed lines, expired jobs)
    want = list(texts)
    got = have(want)
    todo = [s for s in want if s not in got]
    while todo:
        over = [s for s in todo if attempts.get(s, 0) >= max_attempts]
        if over:
            raise BatchError(f"{len(over)} text(s) failed in {max_attempts} batch attempts (e.g. {over[:3]}); "
                             f"see the state file {state.path.name}")
        chunk = _first_wave(todo, texts, client, wave_tokens, est)  # one wave in flight at a time
        n = len(state.waves()) + 1
        wave = f"w{n:04d}-{uuid.uuid4().hex[:8]}"
        shas = [s for s, _ in chunk]
        tok = sum(est(t) for _, t in chunk)
        worst = tok * price * WORST_FACTOR + 1e-5
        rid = budget.commit(worst, kind="embed-batch", model=client.spec.model_id, provider=client.provider,
                            wave=wave, n=len(chunk), tokens_est=tok, purpose=purpose)
        digest = state.write_shas(wave, shas)
        state.append({"ev": "wave", "wave": wave, "n": len(chunk), "tokens_est": tok, "reservation_id": rid,
                      "reserved_usd": round(worst, 8), "shas_sha256": digest, "provider": client.provider,
                      "model_id": client.spec.model_id})
        for s in shas:
            attempts[s] = attempts.get(s, 0) + 1
        stats["waves_submitted"] += 1
        say(f"batch {wave}: {len(chunk)} texts, ≈{tok} tokens, reserved ${worst:.4f}")
        good = _finish(client, state.waves()[wave], state, texts, budget, put, price, est, say, sleep, poll_s,
                       max_wait_s, stats, purpose, clock)
        todo = [s for s in todo if s not in good]
    stats["cost_usd"] = round(stats["cost_usd"], 8)
    return stats


def _finish(client, w: dict, state: WaveState, texts: dict, budget, put, price, est, say, sleep, poll_s, max_wait_s,
            stats, purpose, clock) -> set:
    wave = w["wave"]
    shas = state.read_shas(wave)
    job = w.get("job_id")
    file_id = w.get("file_id")
    if not job:
        job = client.find(wave)  # a create whose answer was lost before it was recorded
        if job:
            say(f"batch {wave}: found the job created before the stop: {job}")
        else:
            if not file_id:
                miss = [s for s in shas if s not in texts]
                if miss:
                    raise BatchError(f"batch {wave}: {len(miss)} of its texts are no longer among the inputs; "
                                     f"cannot rebuild its file")
                data = "".join(json.dumps(client.line(s, texts[s]), ensure_ascii=False) + "\n" for s in shas).encode()
                file_id = client.upload(data, f"{wave}.jsonl")
                state.append({"ev": "uploaded", "wave": wave, "file_id": file_id, "bytes": len(data)})
            job = client.create(file_id, wave)
            stats["jobs_created"] += 1
        state.append({"ev": "submitted", "wave": wave, "job_id": job})  # before any poll
    t0 = clock()
    last = None
    while True:
        st = client.poll(job)
        if st.raw != last:
            say(f"batch {wave}: {st.raw or st.state}")
            last = st.raw
        if st.state in TERMINAL:
            break
        if clock() - t0 > max_wait_s:
            raise BatchPending(f"batch {wave} (job {job}) still {st.raw or st.state} after {max_wait_s / 3600:.1f} h; "
                               f"rerun the same command to resume it")
        sleep(poll_s)
    res, errs = {}, {}
    produced = list(st.output_files) + list(st.error_files)
    for f in st.output_files:
        r, e = client.parse(client.download(f), shas)
        res.update(r)
        errs.update(e)
    for f in st.error_files:
        _, e = client.parse(client.download(f), shas)
        errs.update({k: v for k, v in e.items() if k not in res})
    if st.inline:
        r, e = client.parse(b"", shas, lines=st.inline)
        res.update(r)
        errs.update(e)
    good, tokens = {}, 0
    want = set(shas)
    for sha, (vec, tok) in res.items():
        if sha not in want:
            continue
        v = validate_vector(vec, client.dim)
        if isinstance(v, str):
            errs[sha] = f"invalid vector: {v}"
            continue
        good[sha] = v
        tokens += int(tok) if tok else est(texts.get(sha, ""))
    if good:
        put(good)
    failed = sorted((want - set(good)))
    cost = tokens * price
    budget.settle(w["reservation_id"], cost, kind="embed-batch", model=client.spec.model_id, provider=client.provider,
                  wave=wave, n=len(good), tokens=tokens, purpose=purpose, job_state=st.state)
    deleted = 0
    for f in [x for x in [file_id or w.get("file_id")] if x] + produced:
        if client.delete(f):
            deleted += 1
        else:
            stats["files_not_deleted"] += 1
            say(f"batch {wave}: could not delete file {f} (delete it in the provider console)")
    stats["files_deleted"] += deleted
    stats["embedded"] += len(good)
    stats["failed_lines"] += len(failed)
    stats["tokens"] += tokens
    stats["cost_usd"] += cost
    sample = [f"{s[:12]}: {errs.get(s, 'no result')}" for s in failed[:3]]
    state.append({"ev": "done", "wave": wave, "state": st.state, "raw_state": st.raw, "ok": len(good),
                  "failed": len(failed), "failed_sample": sample, "tokens": tokens, "cost_usd": round(cost, 8),
                  "files_deleted": deleted})
    say(f"batch {wave}: {st.state}: {len(good)} vectors, {len(failed)} failed, {tokens} tokens, ${cost:.4f}")
    if st.state == "failed":
        raise BatchError(f"batch {wave} (job {job}) failed: {_scrub(st.message) or 'no reason given'}"
                         + (f"; e.g. {sample}" if sample else ""))
    return set(good)


# --- direct interactive clients --------------------------------------------------------------------------------

class OpenAIDirectClient:
    """``EndpointClient``-like (``post(path, body)``) for OpenAI's own ``/v1/embeddings``: the provider's model name."""

    local = False

    def __init__(self, spec, key: str, base: str | None = None, transport: HttpTransport | None = None):
        self.spec = spec
        self.http = _Http("openai", key, base or provider_base("openai"), transport)
        self.base = self.http.base

    def __repr__(self) -> str:
        return f"OpenAIDirectClient(base={self.base!r})"

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        from .embed import EmbedError
        b = dict(body, model=self.spec.direct_model)
        try:
            st, _, raw = self.http.request("POST", "embeddings", data=json.dumps(b).encode(),
                                           headers={"Content-Type": "application/json"})
        except BatchError as e:
            raise EmbedError(str(e)) from e
        return st, _loads(raw)

    def get(self, path: str) -> tuple[int, dict]:
        return 404, {}


class GeminiDirectClient:
    """``post("embeddings", openai-shaped body)`` through Gemini's ``:batchEmbedContents`` with the task type; the
    answer in the OpenAI shape (``data[*].embedding``, no ``usage``)."""

    local = False

    def __init__(self, spec, key: str, task_type: str | None, base: str | None = None,
                 transport: HttpTransport | None = None):
        self.spec = spec
        self.task_type = task_type
        self.http = _Http("gemini", key, base or provider_base("gemini"), transport)
        self.base = self.http.base

    def __repr__(self) -> str:
        return f"GeminiDirectClient(base={self.base!r}, task_type={self.task_type!r})"

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        from .embed import EmbedError
        m = self.spec.direct_model
        reqs = []
        for t in body.get("input") or []:
            r: dict = {"model": f"models/{m}", "content": {"parts": [{"text": t}]}}
            if self.task_type:
                r["taskType"] = self.task_type
            if body.get("dimensions"):
                r["outputDimensionality"] = body["dimensions"]
            reqs.append(r)
        try:
            st, _, raw = self.http.request("POST", f"{GEMINI_API}/models/{m}:batchEmbedContents",
                                           data=json.dumps({"requests": reqs}).encode(),
                                           headers={"Content-Type": "application/json"})
        except BatchError as e:
            raise EmbedError(str(e)) from e
        out = _loads(raw)
        if st != 200:
            return st, out
        embs = out.get("embeddings")
        if not isinstance(embs, list):
            return st, {"data": None}
        return st, {"data": [{"index": i, "embedding": (e or {}).get("values")} for i, e in enumerate(embs)]}

    def get(self, path: str) -> tuple[int, dict]:
        return 404, {}


def direct_client(spec, purpose: str = "records", transport: HttpTransport | None = None):
    """The direct interactive client of the arm's provider (documents: the document task type; ``purpose="query"``:
    the query task type), or None without the key."""
    key = provider_key(spec.direct_provider)
    if not key:
        return None
    if spec.direct_provider == "openai":
        return OpenAIDirectClient(spec, key, provider_base("openai"), transport)
    tt = spec.query_task_type if purpose == "query" else spec.doc_task_type
    return GeminiDirectClient(spec, key, tt, provider_base("gemini"), transport)


def direct_embedder(model_id: str, budget, *, purpose: str = "records", cache=None,
                    transport: HttpTransport | None = None):
    """An ``Embedder`` for ``model_id`` over its direct interactive client (the width asked of the provider, as in
    the batch lines); None without the key."""
    from dataclasses import replace

    from . import models
    from .embed import EmbedConfig, Embedder
    sp = models.spec(model_id)
    client = direct_client(sp, purpose, transport)
    if client is None:
        return None
    base, dims = models.split_id(model_id)
    emb = Embedder(EmbedConfig(base, dims), client, budget, cache, source=f"direct {sp.direct_provider}")
    emb.spec = replace(sp, send_dimensions=True)  # the provider is asked for the stored width (batch lines too)
    return emb


# --- parity ----------------------------------------------------------------------------------------------------

def parity(spec, texts: Sequence[str], *, batch, interactive, state: WaveState, budget, log=None,
           sleep: Callable[[float], None] = time.sleep, poll_s: float = POLL_S) -> dict:
    """The same texts (document template applied, cut as the stage cuts) through ``batch`` (a batch client) and
    ``interactive`` (an ``Embedder`` over the direct client): per-text cosine. ``ok``: the minimum ≥
    ``PARITY_MIN_COSINE``."""
    sent = [spec.doc_text(t)[:spec.max_chars] for t in texts if t.strip()]
    items = list(dict.fromkeys((hashlib.sha256(t.encode("utf-8")).hexdigest(), t) for t in sent))
    got: dict = {}
    st = run_batches(batch, items, state=state, budget=budget, have=lambda shas: set(got) & set(shas),
                     put=got.update, price=spec.batch_price_per_token or spec.price_per_token, log=log, sleep=sleep,
                     poll_s=poll_s, purpose="parity")
    m = interactive.embed_raw([t for _, t in items], purpose="parity")
    b = np.stack([np.asarray(got[s], dtype=np.float32) for s, _ in items])
    cos = np.sum(b * m, axis=1)
    out = {"model_id": spec.model_id, "provider": spec.direct_provider, "n": len(items),
           "min_cosine": round(float(cos.min()), 6) if len(cos) else None,
           "median_cosine": round(float(np.median(cos)), 6) if len(cos) else None,
           "threshold": PARITY_MIN_COSINE, "batch_cost_usd": st["cost_usd"],
           "interactive_cost_usd": round(float(interactive.stats.get("cost_usd", 0.0)), 8)}
    out["ok"] = bool(len(cos)) and out["min_cosine"] >= PARITY_MIN_COSINE
    return out
