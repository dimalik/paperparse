"""Reference vectors for the embed smoke (design §4.3, PKG-173).

``serve/refvec/<slug>.json`` holds 8 fixed texts (documents, the model's document template) and 2
fixed queries (the model's default query template) with the vectors a known-good server produced
(``refvec make``, on the laptop). Before the first shard of ``run embed`` every endpoint embeds them
again; the smallest cosine against the stored vectors must be ≥ ``MIN_COSINE`` or the stage stops
with exit 5. A wrong model, pooling, template or a broken server shows up here before hours of GPU.

The directory is ``serve/refvec/`` of this checkout, or ``$PAPERPARSE_REFVEC_DIR`` (tests).
Vectors are stored as float lists rounded to 6 decimals; no wall-clock value is written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .layout import repo_root, write_text_atomic

__all__ = ["TEXTS", "QUERIES", "MIN_COSINE", "REFVEC_ENV", "refvec_dir", "refvec_path", "load_refvec", "make_refvec",
           "smoke", "RefvecMissing"]

MIN_COSINE = 0.99
REFVEC_ENV = "PAPERPARSE_REFVEC_DIR"
SCHEMA = "paperparse-refvec/1"

TEXTS = (
    "Attention Is All You Need › Abstract\n\nThe dominant sequence transduction models are based on complex "
    "recurrent or convolutional neural networks that include an encoder and a decoder. We propose a new simple "
    "network architecture, the Transformer, based solely on attention mechanisms.",
    "Results › Table 2\n\nTable 2: BLEU scores on newstest2014. | Model | EN-DE | EN-FR | | Transformer (base) | "
    "27.3 | 38.1 | | Transformer (big) | 28.4 | 41.8 |",
    "Method › Scaled dot-product attention › Equation\n\nWe compute the matrix of outputs as\n$$\\mathrm{Attention}"
    "(Q,K,V)=\\mathrm{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$\nwhere $d_k$ is the key dimension.",
    "Experiments › Figure 3\n\nFigure 3: Validation perplexity against training steps for three model sizes; "
    "larger models reach a lower loss with fewer tokens.",
    "Related work\n\nRetrieval-augmented generation conditions a language model on passages fetched from a large "
    "corpus with a dense retriever, which improves factual accuracy on knowledge-intensive tasks.",
    "Introduction\n\nGraph neural networks propagate information along edges; over-smoothing makes node "
    "representations indistinguishable as depth grows.",
    "Quantum error correction › Surface codes\n\nThe surface code encodes a logical qubit in a two-dimensional "
    "lattice of physical qubits and tolerates error rates up to about one percent.",
    "Ablation\n\nRemoving the contrastive loss lowers recall@10 from 71.2 to 64.5, while removing hard negatives "
    "costs only 1.3 points.",
)
QUERIES = (
    "which architecture relies only on attention for machine translation",
    "error threshold of the surface code",
)


class RefvecMissing(LookupError):
    pass


def slug(model_id: str) -> str:
    """The same rule as ``corpus.vectors.slug`` (that module imports NumPy)."""
    return model_id.replace("/", "--").replace(":", "_")


def refvec_dir() -> Path:
    env = os.environ.get(REFVEC_ENV)
    return Path(env) if env else repo_root() / "serve" / "refvec"


def refvec_path(model_id: str) -> Path:
    return refvec_dir() / f"{slug(model_id)}.json"


def load_refvec(model_id: str) -> dict:
    p = refvec_path(model_id)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RefvecMissing(f"no reference vectors {p}; make them on the laptop: "
                            f"scripts/paperparse-index refvec make --model {model_id} --endpoint URL")
    if not isinstance(d, dict) or d.get("schema") != SCHEMA or d.get("model_id") != model_id:
        raise RefvecMissing(f"{p} is not a {SCHEMA} file for {model_id}")
    return d


def _embed_all(embedder, texts, queries):
    import numpy as np

    docs = embedder.embed_texts(list(texts))
    qs = np.stack([embedder.embed_query(q) for q in queries]) if queries else np.zeros((0, docs.shape[1]))
    return docs, qs


def smoke(embedder, ref: dict) -> float:
    """The smallest cosine between ``embedder``'s vectors for the reference texts and queries and
    the stored ones (−1.0 when the widths differ)."""
    import numpy as np

    docs, qs = _embed_all(embedder, ref["texts"], ref["queries"])
    want = np.asarray(ref["vectors"], dtype=np.float32)
    got = np.concatenate([docs, qs]).astype(np.float32)
    if got.shape != want.shape:
        return -1.0
    want /= np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-12)
    got /= np.maximum(np.linalg.norm(got, axis=1, keepdims=True), 1e-12)
    return round(float(np.min(np.sum(want * got, axis=1))), 6)


def make_refvec(model_id: str, endpoint: str, *, out: Path | None = None, backend: str = "vllm",
                transport=None) -> dict:
    """Embed the fixed texts through a local ``endpoint`` and write the reference file."""
    from ..corpus import models
    from ..corpus.embed import EmbedConfig, Embedder, EndpointClient

    sp = models.spec(model_id)
    if not sp.local:
        raise ValueError(f"{model_id} is hosted; reference vectors are made from a local endpoint only")
    base, dims = models.split_id(model_id)
    emb = Embedder(EmbedConfig(base, dims), EndpointClient(endpoint, None, transport), None)
    docs, qs = _embed_all(emb, TEXTS, QUERIES)
    vecs = [[round(float(x), 6) for x in row] for row in list(docs) + list(qs)]
    version = server_version(endpoint, transport) if backend == "vllm" else None
    d = {"schema": SCHEMA, "model_id": sp.model_id, "api_model": sp.api_model, "dim": len(vecs[0]),
         "query_template": sp.query_template, "texts": list(TEXTS), "queries": list(QUERIES),
         "query_texts": [sp.query_text(q) for q in QUERIES], "vectors": vecs,
         "made_with": {"backend": backend, "vllm_version": version}}
    path = Path(out) if out else refvec_path(sp.model_id)
    write_text_atomic(path, json.dumps(d, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return {"file": str(path), "model_id": sp.model_id, "dim": d["dim"], "n_texts": len(TEXTS),
            "n_queries": len(QUERIES), "made_with": d["made_with"]}


def server_version(endpoint: str, transport=None) -> str | None:
    """``GET <server>/version`` of a vLLM server (``endpoint`` is its ``…/v1`` base); None if absent."""
    from ..corpus.embed import EmbedError, EndpointClient

    root = endpoint.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        status, resp = EndpointClient(root, None, transport).get("version")
    except EmbedError:
        return None
    v = resp.get("version") if status == 200 and isinstance(resp, dict) else None
    return str(v) if v else None
