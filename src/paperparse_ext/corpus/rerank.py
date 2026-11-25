"""Optional rerank of the fused candidate pool. Off by default (design gate G3 must pass first).

``Reranker`` is the plug-in interface: ``rerank(query, docs) -> [score per doc]`` (higher = better).
``OpenRouterReranker`` uses OpenRouter's ``POST /api/v1/rerank`` (Cohere-style body:
``model, query, documents, top_n``; response ``results[{index, relevance_score}]``,
``usage.cost``), the same key and the same spend caps as the embeddings.
"""

from __future__ import annotations

import os
from typing import Protocol, Sequence

from .embed import EmbedError, OpenRouterClient
from .spend import Budget

__all__ = ["Reranker", "OpenRouterReranker", "DEFAULT_RERANK_MODEL", "RERANK_WORST", "rerank_model"]

DEFAULT_RERANK_MODEL = "cohere/rerank-v3.5"
# Worst-case USD per call (<= 50 docs of <= 2 000 chars), used for the cap check before the call.
# Probed 2026-11-25: cohere = $0.001 per search unit (1 query + <=100 docs of <=500 tokens);
# qwen3-reranker-8b = $0.20/M tokens (about $0.005 for 50 x 2 000 chars). Actual cost: usage.cost.
RERANK_WORST = {"cohere/rerank-v3.5": 0.004, "cohere/rerank-4-fast": 0.004, "cohere/rerank-4-pro": 0.006,
                "qwen/qwen3-reranker-8b": 0.01, "nvidia/nemotron-3.5-rerank-8b:free": 0.0}
UNKNOWN_WORST = 0.02
DOC_CHARS = 2000


class Reranker(Protocol):
    model_id: str

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]: ...


def rerank_model(model: str | None = None) -> str:
    return model or os.environ.get("PAPERPARSE_RERANK_MODEL") or DEFAULT_RERANK_MODEL


class OpenRouterReranker:
    def __init__(self, client: OpenRouterClient, budget: Budget, model: str | None = None):
        self.client = client
        self.budget = budget
        self.model_id = rerank_model(model)
        self.cost_usd = 0.0

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        worst = RERANK_WORST.get(self.model_id, UNKNOWN_WORST)
        self.budget.reserve(worst)
        body = {"model": self.model_id, "query": query, "documents": [d[:DOC_CHARS] for d in docs],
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
