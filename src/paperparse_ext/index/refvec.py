"""Reference vectors for the embed smoke (design §4.3, PKG-173).

``serve/refvec/<slug>.json`` holds 9 fixed documents (one above the model's 8 192-token limit, so
truncation is checked too) and 2 fixed queries, the exact texts sent (``query_texts``: the model's
default query template applied) and their vectors from an **independent** implementation: the
model card's transformers code (left padding, last-token pooling, L2 normalisation, float32) on the
weights at the profile's pinned revision (``refvec make --backend transformers``). Before the first
shard of ``run embed`` every endpoint embeds the documents and the stored ``query_texts`` (raw, no
template); the smallest cosine must be ≥ ``MIN_COSINE`` and the width must equal ``dim``, or the
stage stops with exit 5. A wrong model, pooling, template, truncation or a broken server shows up
here before hours of GPU.

Where the files are made: 0.6B on the laptop CPU; 4B / 8B on the server (GPU) with the same
command, before their first ``run embed`` (which stops with exit 2 ``no_refvec`` until then).
``--backend vllm`` (from a running endpoint) exists for diagnosis only; the stage accepts it but the
file records it in ``made_with``.

Width-cut (Matryoshka) arms ``<base>@<dims>`` need no file of their own: when
``<slug(base@dims)>.json`` is absent, the reference is the base model's file with every row cut to
the first ``dims`` components and re-normalised -- the rule the stored vectors follow
(``corpus.embed.fit_width``, ``findbench.ladder.derive_vector_set``, ``corpus.cli._WidthCut``). The
loaded reference then carries ``derived_from`` / ``derived_dims`` and the embed stage records
``refvec: {file, derived_dims}`` in its manifest numbers and ``meta.json``. The registry has no MRL
flag (``corpus.models``: "MRL" appears only in the qwen3 notes), so the fallback is allowed only for
local arms of the ``MRL_FAMILIES`` (the qwen3-embedding family, whose cards state MRL support) and
only for an integer width below the native one; an int8 or other non-width form, a hosted id or
another family still stops with ``no_refvec``.

The directory is ``serve/refvec/`` of this checkout, or ``$PAPERPARSE_REFVEC_DIR`` (tests).
Vectors are stored as float lists rounded to 6 decimals; no wall-clock value is written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .layout import repo_root, write_text_atomic

__all__ = ["TEXTS", "QUERIES", "MIN_COSINE", "REFVEC_ENV", "refvec_dir", "refvec_path", "load_refvec", "make_refvec",
           "make_refvec_transformers", "weights_revision", "smoke", "RefvecMissing", "LONG_TEXT", "MRL_FAMILIES",
           "mrl_cut_ok", "refvec_source", "cut_refvec"]

MIN_COSINE = 0.99
REFVEC_ENV = "PAPERPARSE_REFVEC_DIR"
SCHEMA = "paperparse-refvec/2"
# Base-model name prefixes whose model cards support Matryoshka (MRL) width cuts. The registry has no
# MRL field, so this list is the authority for the derived-reference fallback (see the module doc).
MRL_FAMILIES = ("qwen3-embedding-",)

# far above 8 192 tokens (≈ 19 k): the server must truncate exactly as the reference does
LONG_TEXT = "Appendix › Proofs\n\n" + " ".join(
    f"Lemma {i}: the bound holds for n = {i} with constant {(i * 7) % 13}." for i in range(1400))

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
    LONG_TEXT,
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


def mrl_cut_ok(model_id: str) -> tuple[str, int] | None:
    """``(base, dims)`` when ``model_id`` is a width cut ``<base>@<dims>`` of a local MRL-capable model
    (``MRL_FAMILIES``) with ``dims`` below the native width; else None (no derived reference)."""
    from ..corpus import models

    try:
        base, dims = models.split_id(model_id)
    except ValueError:  # ``@int8`` or another non-width form
        return None
    sp = models.MODELS.get(base)
    if dims is None or sp is None or not sp.local or not base.startswith(MRL_FAMILIES):
        return None
    if not sp.native_dim or dims >= sp.native_dim:
        return None
    return base, dims


def refvec_source(model_id: str) -> tuple[Path, int | None]:
    """The file the reference of ``model_id`` is read from and the width it is cut to (None: as is).
    The model's own file wins; a missing file of an MRL width cut falls back to the base model's."""
    own = refvec_path(model_id)
    cut = None if own.exists() else mrl_cut_ok(model_id)
    return (refvec_path(cut[0]), cut[1]) if cut else (own, None)


def _read(p: Path, model_id: str, make_id: str) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RefvecMissing(f"no reference vectors {p}; make them (laptop for 0.6B, server for 4B / 8B): "
                            f"scripts/paperparse-index refvec make --backend transformers --model {make_id} "
                            f"--weights $PP_MODELS/<dir>")
    if not isinstance(d, dict) or d.get("schema") != SCHEMA or d.get("model_id") != model_id:
        raise RefvecMissing(f"{p} is not a {SCHEMA} file for {model_id}; make it again")
    return d


def cut_refvec(ref: dict, dims: int, model_id: str, source: Path) -> dict:
    """``ref`` with every row cut to the first ``dims`` components and re-normalised (the width cut of
    the stored vectors), relabelled as ``model_id`` and marked ``derived_from`` / ``derived_dims``."""
    import numpy as np

    m = np.asarray(ref["vectors"], dtype=np.float32)
    if m.ndim != 2 or m.shape[1] < dims:
        raise RefvecMissing(f"{source}: width {m.shape[-1] if m.ndim else '?'} cannot be cut to {dims}")
    m = m[:, :dims]
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    return dict(ref, model_id=model_id, dim=dims, vectors=m.tolist(), derived_from=source.name, derived_dims=dims)


def load_refvec(model_id: str) -> dict:
    """The reference of ``model_id``: its own file, or (MRL width cut, own file absent) the base model's
    file cut to the width and re-normalised (``derived_dims`` set)."""
    p, dims = refvec_source(model_id)
    if dims is None:
        return _read(p, model_id, model_id)
    base, _ = mrl_cut_ok(model_id)
    from ..corpus import models
    ref = _read(p, base, base)
    if int(ref.get("dim") or 0) != models.MODELS[base].native_dim:
        raise RefvecMissing(f"{p} has width {ref.get('dim')}, not {base}'s native "
                            f"{models.MODELS[base].native_dim}; cannot derive the {model_id} reference")
    return cut_refvec(ref, dims, model_id, p)


def smoke(embedder, ref: dict) -> float:
    """The smallest cosine between ``embedder``'s vectors for the reference documents and the stored
    ``query_texts`` (sent raw) and the stored vectors; −1.0 when a width differs from ``ref["dim"]``."""
    import numpy as np

    docs = embedder.embed_texts(list(ref["texts"]), purpose="smoke")
    qs = embedder.embed_raw(list(ref["query_texts"]), purpose="smoke")
    want = np.asarray(ref["vectors"], dtype=np.float32)
    got = np.concatenate([docs, qs]).astype(np.float32)
    if got.shape != want.shape or got.shape[1] != int(ref["dim"]):
        return -1.0
    want /= np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-12)
    got /= np.maximum(np.linalg.norm(got, axis=1, keepdims=True), 1e-12)
    return round(float(np.min(np.sum(want * got, axis=1))), 6)


def weights_revision(weights: Path) -> str | None:
    """The commit a ``hf download --local-dir`` recorded for ``config.json`` (None when unknown)."""
    p = Path(weights) / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        first = p.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    return first or None


def _profile(sp) -> dict:
    try:
        return json.loads((repo_root() / "serve" / "profiles.json").read_text(encoding="utf-8"))["profiles"].get(
            sp.serve_profile or "", {})
    except (OSError, ValueError, KeyError):
        return {}


def _write(sp, vecs, made_with: dict, out: Path | None) -> dict:
    d = {"schema": SCHEMA, "model_id": sp.model_id, "api_model": sp.api_model, "dim": len(vecs[0]),
         "query_template": sp.query_template, "max_tokens": sp.max_tokens, "texts": list(TEXTS),
         "queries": list(QUERIES), "query_texts": [sp.query_text(q) for q in QUERIES],
         "vectors": [[round(float(x), 6) for x in row] for row in vecs], "made_with": made_with}
    path = Path(out) if out else refvec_path(sp.model_id)
    write_text_atomic(path, json.dumps(d, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return {"file": str(path), "model_id": sp.model_id, "dim": d["dim"], "n_texts": len(TEXTS),
            "n_queries": len(QUERIES), "made_with": made_with}


def make_refvec_transformers(model_id: str, weights: Path, *, out: Path | None = None, device: str = "cpu",
                             allow_revision: bool = False) -> dict:
    """The model card's code: left padding, last token, L2 (float32), truncation to the registry's
    ``max_tokens`` keeping the first tokens; the weights must be at the profile's revision."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModel, AutoTokenizer

    from ..corpus import models

    sp = models.spec(model_id)
    if not sp.local:
        raise ValueError(f"{model_id} is hosted; reference vectors are made for local arms only")
    want = _profile(sp).get("revision")
    have = weights_revision(Path(weights))
    if want and have != want and not allow_revision:
        raise ValueError(f"weights in {weights} are at revision {have or 'unknown'}, the profile pins {want}")
    tok = AutoTokenizer.from_pretrained(str(weights), padding_side="left")
    model = AutoModel.from_pretrained(str(weights), dtype=torch.float32).to(device).eval()
    texts = [sp.doc_text(t) for t in TEXTS] + [sp.query_text(q) for q in QUERIES]
    rows = []
    for t in texts:  # one at a time: no padding effects
        b = tok([t], padding=True, truncation=True, max_length=sp.max_tokens, return_tensors="pt").to(device)
        with torch.no_grad():
            h = model(**b).last_hidden_state
        v = h[:, -1].float()
        if sp.dims and sp.native_dim and sp.dims < sp.native_dim:
            v = v[:, :sp.dims]
        rows.append(F.normalize(v, p=2, dim=1).cpu().numpy()[0])
    made = {"backend": "transformers", "transformers": transformers.__version__, "torch": torch.__version__,
            "torch_dtype": "float32", "revision": have, "pooling": "last token, left padding, L2",
            "truncation": f"first {sp.max_tokens} tokens"}
    return _write(sp, np.stack(rows), made, out)


def make_refvec(model_id: str, endpoint: str, *, out: Path | None = None, backend: str = "vllm",
                transport=None) -> dict:
    """Diagnosis only: embed the fixed texts through a running local ``endpoint``."""
    import numpy as np

    from ..corpus import models
    from ..corpus.embed import EmbedConfig, Embedder, EndpointClient

    sp = models.spec(model_id)
    if not sp.local:
        raise ValueError(f"{model_id} is hosted; reference vectors are made for local arms only")
    base, dims = models.split_id(model_id)
    emb = Embedder(EmbedConfig(base, dims), EndpointClient(endpoint, None, transport), None)
    vecs = np.concatenate([emb.embed_texts(list(TEXTS)), emb.embed_raw([sp.query_text(q) for q in QUERIES])])
    made = {"backend": backend, "vllm_version": server_version(endpoint, transport) if backend == "vllm" else None,
            "revision": _profile(sp).get("revision")}
    return _write(sp, vecs, made, out)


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
