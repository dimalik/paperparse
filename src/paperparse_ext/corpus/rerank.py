"""Optional rerank of the fused candidate pool. Off by default (design gate G3 must pass first).

``Reranker`` is the plug-in interface: ``rerank(query, docs) -> [score per doc]`` (higher = better).

- ``OpenRouterReranker`` uses OpenRouter's ``POST /api/v1/rerank`` (Cohere-style body: ``model, query,
  documents, top_n``; response ``results[{index, relevance_score}]``, ``usage.cost``), the same key and
  the same spend caps as the embeddings.
- ``EndpointReranker`` (PKG-179) talks to local vLLM servers (``scripts/serve-model.sh rerank-*``):
  local URLs only (``enrich.llm.check_local``: no proxy, no redirect, no key), $0, no ledger line,
  round-robin over the endpoints, one retry on the next endpoint. The request shape is the one the
  pinned vLLM (``serve/vllm.lock``) serves for the model, recorded per serve profile as ``api`` /
  ``path``: ``rerank`` (``{model, query, documents}`` → ``results[{index, relevance_score}]``),
  ``score`` (``{model, text_1, text_2}`` → ``data[{index, score}]``) or ``classify`` (one
  ``{model, messages: [query, document]}`` request per document → ``data[0].probs[0]``; the request
  shape of the Nemotron model card).
- ``RERANK_MODELS``: the local arms (Qwen3-Reranker 0.6B / 4B / 8B, Nemotron-3.5-Rerank-8B) with their
  serve profile, served name, API shape and hosted fallback.
- ``query_reranker(model_id, allow_fallback=True)``: a configured local endpoint (``--rerank-endpoint`` /
  ``$PAPERPARSE_RERANK_ENDPOINT``, taken as given and not probed) or one ``serve-model.sh <profile> status``
  reports up → else, when ``allow_fallback`` and an OpenRouter key exists, the model's hosted fallback
  (``degraded`` names the requested model and the substitute, and says "different model" unless the twin is
  the same model) → else none (the reason is returned). A configured endpoint that then does not answer
  degrades the search to no rerank; it does not switch to the hosted fallback. Sweeps pass
  ``allow_fallback=False`` (addendum, C-rules PKG-179).
- ``rerank(query, docs, *, doc_chars=None)``: every reranker here takes the document cut per call (no
  shared state is changed; wrappers forward it).
- ``parity(a, b)``: Kendall tau-b and the tie-aware top-10 overlap of two score lists over the same
  documents (ties never resolved by input order).

Model facts (model cards at the pinned revisions; vLLM 0.34.0): Qwen3-Reranker is a causal LM scored by
P(yes) = softmax over the ``no`` / ``yes`` logits of the last token, on the prompt of the checkpoint's own
``chat_template.jinja`` (the default instruction "Given a web search query, retrieve relevant passages that
answer the query"). vLLM serves it as a sequence classifier (``--hf-overrides`` with
``is_original_qwen3_reranker`` and ``classifier_from_token: [no, yes]`` → ``from_2_way_softmax``) and
applies the template only when given with ``--chat-template``; both are in the serve profile.
"""

from __future__ import annotations

import concurrent.futures as _cf
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from .embed import EmbedError, OpenRouterClient, load_key, serve_status
from .spend import Budget

__all__ = ["Reranker", "OpenRouterReranker", "EndpointReranker", "RerankError", "RerankInputError",
           "DEFAULT_RERANK_MODEL", "DEFAULT_QUERY_RERANKER", "RERANK_WORST", "RERANK_MODELS", "RerankSpec",
           "API_SHAPES", "ENDPOINT_ENV", "DOC_CHARS", "rerank_model", "query_reranker", "default_query_reranker",
           "parity", "doc_chars_of", "accepts_doc_chars", "check_doc_chars"]

DEFAULT_RERANK_MODEL = "cohere/rerank-v3.5"
# Worst-case USD per call (<= 50 docs of <= 2 000 chars), used for the cap check before the call.
# Probed 2026-11-25: cohere = $0.001 per search unit (1 query + <=100 docs of <=500 tokens);
# qwen3-reranker-8b = $0.20/M tokens (about $0.005 for 50 x 2 000 chars). Actual cost: usage.cost.
RERANK_WORST = {"cohere/rerank-v3.5": 0.004, "cohere/rerank-4-fast": 0.004, "cohere/rerank-4-pro": 0.006,
                "qwen/qwen3-reranker-8b": 0.01, "nvidia/nemotron-3.5-rerank-8b:free": 0.0}
UNKNOWN_WORST = 0.02
DOC_CHARS = 2000
WORST_DOCS = 50  # RERANK_WORST is per <= 50 documents of <= DOC_CHARS characters
ENDPOINT_ENV = "PAPERPARSE_RERANK_ENDPOINT"  # running local endpoints (base URLs, comma-separated)
MODEL_ENV = "PAPERPARSE_RERANK_MODEL"
LOCAL_TIMEOUT = 300.0
API_SHAPES = ("rerank", "score", "classify")
DEFAULT_PATHS = {"rerank": "rerank", "score": "score", "classify": "/classify"}  # "/x": from the host root
MAX_BATCH = 1024
MAX_DOC_CHARS = 100_000


class RerankError(EmbedError):
    """A rerank request failed (``search()`` catches it: the fused order stands, ``degraded`` says why)."""


class RerankInputError(RerankError):
    """HTTP 400: this input was refused (an input error, never retried on another endpoint)."""


class Reranker(Protocol):
    model_id: str

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]: ...
    # optional: ``rerank(query, docs, *, doc_chars=None)`` (the cut for this call) and a ``doc_chars`` attribute


def rerank_model(model: str | None = None) -> str:
    return model or os.environ.get(MODEL_ENV) or DEFAULT_RERANK_MODEL


class OpenRouterReranker:
    def __init__(self, client: OpenRouterClient, budget: Budget, model: str | None = None):
        self.client = client
        self.budget = budget
        self.model_id = rerank_model(model)
        self.cost_usd = 0.0
        self.doc_chars = DOC_CHARS

    def rerank(self, query: str, docs: Sequence[str], *, doc_chars: int | None = None) -> list[float]:
        if not docs:
            return []
        cut = self.doc_chars if doc_chars is None else check_doc_chars(doc_chars)
        worst = RERANK_WORST.get(self.model_id, UNKNOWN_WORST)
        if cut > DOC_CHARS or len(docs) > WORST_DOCS:  # longer or more documents: scaled
            worst *= math.ceil(cut / DOC_CHARS) * math.ceil(len(docs) / WORST_DOCS)
        self.budget.reserve(worst)
        body = {"model": self.model_id, "query": query, "documents": [d[:cut] for d in docs],
                "top_n": len(docs)}
        try:
            status, resp = self.client.post("rerank", body)
        except EmbedError:
            self.budget.record(worst, worst, kind="rerank", model=self.model_id, n=len(docs),
                               note="uncertain: request failed, worst case booked")
            raise
        results = resp.get("results") if isinstance(resp, dict) else None
        if status != 200 or not isinstance(results, list):
            self.budget.release(worst)
            err = resp.get("error") if isinstance(resp, dict) else None
            msg = err.get("message") if isinstance(err, dict) else None
            raise EmbedError(f"rerank HTTP {status}: {msg or 'unexpected rerank response'}")
        usage = resp.get("usage") or {}
        cost = float(usage["cost"]) if usage.get("cost") is not None else worst
        self.budget.record(worst, cost, kind="rerank", model=self.model_id, n=len(docs),
                           search_units=(usage.get("search_units") or (resp.get("meta") or {}).get(
                               "billed_units", {}).get("search_units")))
        self.cost_usd += cost
        scores = [float("-inf")] * len(docs)
        for r in results:
            i = r.get("index")
            if isinstance(i, int) and 0 <= i < len(docs):
                scores[i] = float(r.get("relevance_score", r.get("score", float("-inf"))))
        return scores


# --- local arms ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RerankSpec:
    model_id: str
    hf_id: str
    serve_profile: str
    served_model_name: str
    api: str = "rerank"
    hosted_fallback: str | None = None
    fallback_exact: bool = False  # the hosted fallback is the same model (else: the family's hosted twin)
    note: str = ""


RERANK_MODELS: dict[str, RerankSpec] = {
    "qwen3-reranker-0.6b": RerankSpec(
        "qwen3-reranker-0.6b", "Qwen/Qwen3-Reranker-0.6B", "rerank-qwen3-0.6b", "Qwen/Qwen3-Reranker-0.6B",
        "rerank", "qwen/qwen3-reranker-8b", False, "laptop development arm; hosted fallback = the family's 8B"),
    "qwen3-reranker-4b": RerankSpec(
        "qwen3-reranker-4b", "Qwen/Qwen3-Reranker-4B", "rerank-qwen3-4b", "Qwen/Qwen3-Reranker-4B",
        "rerank", "qwen/qwen3-reranker-8b", False, "arm R-Q4; hosted fallback = the family's 8B"),
    "qwen3-reranker-8b": RerankSpec(
        "qwen3-reranker-8b", "Qwen/Qwen3-Reranker-8B", "rerank-qwen3-8b", "Qwen/Qwen3-Reranker-8B",
        "rerank", "qwen/qwen3-reranker-8b", True, "arm R-Q8"),
    "nemotron-3.5-rerank-8b": RerankSpec(
        "nemotron-3.5-rerank-8b", "nvidia/Nemotron-3.5-Rerank-8B-BF16", "rerank-nemotron-8b",
        "nvidia/Nemotron-3.5-Rerank-8B-BF16", "classify", "nvidia/nemotron-3.5-rerank-8b:free", True,
        "arm R-N8; the model card serves it through /classify (one pair per request, raw logit)"),
}
DEFAULT_QUERY_RERANKER = "qwen3-reranker-0.6b"  # the co-resident development pair (design §5.3) until a
#                                                 release names defaults.reranker


def _transport_default():
    from ..enrich import llm as _llm
    return _llm._http


class EndpointReranker:
    """Scores through local vLLM endpoints. ``base_urls``: one URL or a list (``…/v1``); each must be
    local (``ValueError`` / ``NotLocal`` at construction). No key, no spend, no ledger line."""

    def __init__(self, base_urls, model_id: str, *, api: str = "rerank", batch: int = 32,
                 doc_chars: int = DOC_CHARS, served_model: str | None = None, path: str | None = None,
                 transport=None, timeout: float = LOCAL_TIMEOUT, concurrency: int = 8):
        from ..enrich.llm import check_local
        urls = [base_urls] if isinstance(base_urls, str) else list(base_urls or [])
        if not urls:
            raise ValueError("EndpointReranker needs at least one base URL")
        self.bases = [check_local(u) for u in urls]  # before anything else: never a request elsewhere
        if api not in API_SHAPES:
            raise ValueError(f"unknown rerank api {api!r}; expected one of {API_SHAPES}")
        if not isinstance(batch, int) or isinstance(batch, bool) or not 1 <= batch <= MAX_BATCH:
            raise ValueError(f"batch must be an integer in 1..{MAX_BATCH}")
        self.doc_chars = check_doc_chars(doc_chars)
        spec = RERANK_MODELS.get(model_id)
        self.model_id = model_id
        self.api = api
        self.batch = batch
        self.served_model = served_model or (spec.served_model_name if spec else model_id)
        self.path = path or DEFAULT_PATHS[api]
        self.timeout = timeout
        self.concurrency = max(1, int(concurrency))
        self._transport = transport
        self._rr = 0
        self._lock = threading.Lock()
        self.cost_usd = 0.0
        self.source = "local"
        self.stats = {"requests": 0, "docs": 0, "retries": 0, "seconds": 0.0}

    def __repr__(self) -> str:
        return f"EndpointReranker(bases={self.bases!r}, model={self.model_id!r}, api={self.api!r})"

    # -- HTTP ----------------------------------------------------------------------------------------
    def _url(self, base: str) -> str:
        if self.path.startswith("/"):  # from the host root (vLLM's /classify has no /v1 prefix)
            from urllib.parse import urlsplit
            u = urlsplit(base)
            return f"{u.scheme}://{u.netloc}{self.path}"
        return f"{base}/{self.path}"

    def _post(self, base: str, body: dict) -> dict:
        t = self._transport or _transport_default()
        url = self._url(base)
        try:
            if self._transport is None:
                status, resp = t(url, body, None, timeout=self.timeout)
            else:
                status, resp = t(url, body, None)
        except (OSError, ValueError) as e:
            raise RerankError(f"rerank request to {base} failed: {type(e).__name__}: {e}") from e
        if not isinstance(resp, dict):
            raise RerankError(f"rerank answer from {base} is not a JSON object")
        if status == 400:
            raise RerankInputError(f"rerank HTTP 400 from {base}: {_message(resp)}", 400)
        if status != 200:
            raise RerankError(f"rerank HTTP {status} from {base}: {_message(resp)}", status)
        return resp

    def _call(self, body: dict, parse):
        """One request: the next endpoint in turn, then once more on the endpoint after it."""
        with self._lock:
            start = self._rr
            self._rr = (self._rr + 1) % len(self.bases)
        err: RerankError | None = None
        for attempt in range(2):
            base = self.bases[(start + attempt) % len(self.bases)]
            try:
                out = parse(self._post(base, body))
                with self._lock:
                    self.stats["requests"] += 1
                return out
            except RerankInputError:
                raise
            except RerankError as e:
                err = e
                if attempt == 0:
                    with self._lock:
                        self.stats["retries"] += 1
        assert err is not None
        raise err

    # -- shapes --------------------------------------------------------------------------------------
    def _batch_body(self, query: str, docs: list[str]) -> dict:
        if self.api == "rerank":
            return {"model": self.served_model, "query": query, "documents": docs, "top_n": len(docs)}
        return {"model": self.served_model, "text_1": query, "text_2": docs}

    def _parse_batch(self, n: int):
        key, field = ("results", "relevance_score") if self.api == "rerank" else ("data", "score")

        def parse(resp: dict) -> list[float]:
            rows = resp.get(key)
            if not isinstance(rows, list):
                raise RerankError(f"rerank answer has no {key} list")
            out: list[float | None] = [None] * n
            for r in rows:
                i = r.get("index") if isinstance(r, dict) else None
                if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < n or out[i] is not None:
                    raise RerankError(f"rerank answer index {i!r} is not one of 0..{n - 1} (or repeats)")
                out[i] = _finite(r.get(field), f"{key}[{i}].{field}")
            if any(x is None for x in out):  # the indices must be exactly 0..n-1
                raise RerankError(f"rerank answer has {sum(x is not None for x in out)} of {n} indices")
            return out
        return parse

    def _classify_one(self, query: str, doc: str) -> float:
        body = {"model": self.served_model,
                "messages": [{"role": "query", "content": [{"type": "text", "text": query}]},
                             {"role": "document", "content": [{"type": "text", "text": doc}]}],
                "add_special_tokens": False, "use_activation": False}

        def parse(resp: dict) -> float:
            data = resp.get("data")
            if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
                raise RerankError("classify answer has no single data entry")
            probs = data[0].get("probs")
            if not isinstance(probs, list) or len(probs) != 1:
                raise RerankError("classify answer: data[0].probs is not a single score")
            return _finite(probs[0], "data[0].probs[0]")
        return self._call(body, parse)

    def rerank(self, query: str, docs: Sequence[str], *, doc_chars: int | None = None) -> list[float]:
        if not docs:
            return []
        cut = self.doc_chars if doc_chars is None else check_doc_chars(doc_chars)
        texts = [d[:cut] for d in docs]
        t0 = time.perf_counter()
        if self.api == "classify":
            with _cf.ThreadPoolExecutor(min(self.concurrency, len(texts))) as ex:
                futs = [ex.submit(self._classify_one, query, d) for d in texts]
                try:
                    scores = [f.result() for f in futs]
                except BaseException:
                    for f in futs:
                        f.cancel()
                    raise
        else:
            scores = []
            for i in range(0, len(texts), self.batch):
                part = texts[i:i + self.batch]
                scores += self._call(self._batch_body(query, part), self._parse_batch(len(part)))
        with self._lock:
            self.stats["docs"] += len(texts)
            self.stats["seconds"] += time.perf_counter() - t0
        return scores


def _message(resp: dict) -> str:
    e = resp.get("error") if isinstance(resp, dict) else None
    if isinstance(e, dict):
        return str(e.get("message") or "")[:300]
    return str(e or resp.get("detail") or "unexpected rerank response")[:300]


def _finite(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise RerankError(f"rerank answer: {where} is not a finite number ({v!r})")
    return float(v)


def check_doc_chars(n) -> int:
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_DOC_CHARS:
        raise ValueError(f"doc_chars must be an integer in 1..{MAX_DOC_CHARS}, not {n!r}")
    return n


# --- the document cut through wrappers (InputFormReranker etc.) --------------------------------------

def _chain(reranker):
    r, seen = reranker, 0
    while r is not None and seen < 8:
        yield r
        r, seen = getattr(r, "inner", None), seen + 1


def doc_chars_of(reranker) -> int | None:
    """The document cut a reranker applies by itself (None when it does not say)."""
    for r in _chain(reranker):
        if isinstance(getattr(r, "doc_chars", None), int):
            return int(r.doc_chars)
    return None


def accepts_doc_chars(reranker) -> bool:
    """``reranker.rerank`` takes ``doc_chars=`` all the way down: a wrapper whose ``rerank`` only forwards
    ``**kwargs`` accepts it when the reranker it wraps (``.inner``) does."""
    import inspect
    for r in _chain(reranker):
        try:
            params = inspect.signature(r.rerank).parameters
        except (TypeError, ValueError, AttributeError):
            return False
        if "doc_chars" in params:
            return True
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return False
        if getattr(r, "inner", None) is None:
            return True  # **kwargs and nothing wrapped: it takes the keyword itself
    return False


# --- query-time resolution ----------------------------------------------------------------------------

def default_query_reranker(index: str | os.PathLike | None = None) -> str:
    """``$PAPERPARSE_RERANK_MODEL``, else the index's ``release.json defaults.reranker``, else its
    ``index.json reranker``, else ``DEFAULT_QUERY_RERANKER``."""
    env = os.environ.get(MODEL_ENV)
    if env:
        return env
    if index:
        for name, path in (("release.json", ("defaults", "reranker")), ("index.json", ("reranker",))):
            try:
                v = json.loads((Path(index) / name).read_text(encoding="utf-8"))
                for p in path:
                    v = v.get(p) if isinstance(v, dict) else None
            except (OSError, ValueError):
                v = None
            if isinstance(v, str) and v:
                return v
    return DEFAULT_QUERY_RERANKER


def local_rerank_endpoints(profile: str | None, *, endpoints=None, status_fn=None, index=None) -> list[str]:
    """Explicit ``endpoints``, else ``$PAPERPARSE_RERANK_ENDPOINT`` (comma-separated), else the ``up``
    servers of ``serve-model.sh <profile> status`` (servers started through the composite ``query``
    profile are found there too: it starts the member profiles)."""
    if endpoints:
        return [u.strip() for u in ([endpoints] if isinstance(endpoints, str) else endpoints) if u and u.strip()]
    env = os.environ.get(ENDPOINT_ENV, "").strip()
    if env:
        return [u.strip() for u in env.split(",") if u.strip()]
    if not profile:
        return []
    rows = status_fn(profile) if status_fn else serve_status(profile, index=str(index) if index else None)
    return [r.get("url") or f"http://127.0.0.1:{r['port']}/v1" for r in rows
            if isinstance(r, dict) and r.get("up") and (r.get("url") or r.get("port"))]


def query_reranker(model_id: str | None = None, *, budget: Budget | None = None, transport=None,
                   status_fn=None, index=None, endpoints=None, doc_chars: int = DOC_CHARS,
                   allow_fallback: bool = True):
    """``(reranker | None, source, reason)`` for query time (design §5.3, U5). ``source``: ``local``
    (a configured endpoint, or one the model's serve profile reports up; not probed), ``hosted`` (the
    registry's hosted fallback when there is no local endpoint, ``allow_fallback`` is true and an
    OpenRouter key exists — the reranker carries the ``degraded`` note; or a hosted model id asked for
    explicitly), ``None`` (nothing available; ``reason`` says why). Every reranker returned carries
    ``requested_model`` and ``source``. A local reranker writes no ledger line."""
    model_id = model_id or default_query_reranker(index)
    spec = RERANK_MODELS.get(model_id)
    if spec is None:  # an explicit hosted id (today's behaviour)
        key = load_key()
        if not key:
            return None, None, ("no OpenRouter key for the hosted reranker "
                                f"{model_id} (OPENROUTER_API_KEY or ~/.config/paperparse/openrouter.env)")
        rr = OpenRouterReranker(OpenRouterClient(key, transport), budget or Budget(), model_id)
        rr.doc_chars = doc_chars
        rr.source = "hosted"
        rr.requested_model = model_id
        return rr, "hosted", f"hosted {model_id}"
    urls = local_rerank_endpoints(spec.serve_profile, endpoints=endpoints, status_fn=status_fn, index=index)
    if urls:
        rr = EndpointReranker(urls, model_id, api=spec.api, transport=transport, doc_chars=doc_chars)
        rr.requested_model = model_id
        return rr, "local", f"local {', '.join(rr.bases)}"
    why = (f"no local endpoint for {model_id} (scripts/serve-model.sh {spec.serve_profile} start, "
           f"--rerank-endpoint URL or ${ENDPOINT_ENV})")
    fb = spec.hosted_fallback
    if not allow_fallback:
        return None, None, f"{why}; the hosted fallback is not allowed (allow_fallback=False / --no-rerank-fallback)"
    if not fb:
        return None, None, f"{why} and no hosted fallback in the registry"
    key = load_key()
    if not key:
        return None, None, f"{why} and no OpenRouter key for the hosted fallback {fb}"
    rr = OpenRouterReranker(OpenRouterClient(key, transport), budget or Budget(), fb)
    rr.doc_chars = doc_chars
    rr.source = "hosted"
    rr.requested_model = model_id
    rr.degraded_note = (f"rerank: no local endpoint for {model_id}; hosted fallback {fb}"
                        + ("" if spec.fallback_exact else f" (a different model than the requested {model_id})"))
    return rr, "hosted", f"local endpoint unavailable ({why}); hosted fallback {fb}"


# --- parity -------------------------------------------------------------------------------------------

def _topk_weights(scores: Sequence[float], k: int) -> list[float]:
    """The probability that each document is in the top ``k`` when ties are broken at random: 1 above
    the k-th score, (places left) / (tied documents) at it, 0 below. Input order never decides."""
    n = len(scores)
    k = min(k, n)
    desc = sorted(scores, reverse=True)
    t = desc[k - 1]
    above = sum(1 for x in scores if x > t)
    tied = sum(1 for x in scores if x == t)
    w_tied = (k - above) / tied
    return [1.0 if x > t else (w_tied if x == t else 0.0) for x in scores]


def parity(a_scores: Sequence[float], b_scores: Sequence[float], *, k: int = 10) -> dict:
    """Agreement of two rerankers over the same documents: Kendall tau-b of the scores and the tie-aware
    share of the top ``k`` both put there: per document the smaller of its two top-k weights (1 above the
    k-th score, a fractional share when tied at it, 0 below), summed, over ``min(k, n)``. Identical lists
    give 1.0 (also when constant); a constant list against a ranked one gives k / n.
    Scores must be finite."""
    a, b = [float(x) for x in a_scores], [float(x) for x in b_scores]
    if len(a) != len(b):
        raise ValueError(f"parity needs scores of the same documents ({len(a)} vs {len(b)})")
    if not all(math.isfinite(x) for x in a + b):
        raise ValueError("parity needs finite scores")
    n = len(a)
    if n == 0:
        return {"kendall_tau": None, "top10_overlap": None, "n": 0}
    conc = disc = ties_a = ties_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                ties_a += 1
            elif db == 0:
                ties_b += 1
            elif (da > 0) == (db > 0):
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + ties_a) * (conc + disc + ties_b))
    tau = (conc - disc) / denom if denom else None  # a constant list has no order to compare
    kk = min(k, n)
    wa, wb = _topk_weights(a, kk), _topk_weights(b, kk)
    overlap = math.fsum(min(x, y) for x, y in zip(wa, wb)) / kk
    return {"kendall_tau": None if tau is None else round(tau, 6), "top10_overlap": round(overlap, 6), "n": n}
