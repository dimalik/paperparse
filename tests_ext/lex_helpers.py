"""Fixture papers, queries and a stub embedder for the lexical-store tests (PKG-20261127-172).

``fixture_docs(n)`` returns ``n`` distinct ``paperparse-chandra/1`` dicts (own sha256, title,
section names and vocabulary, some diacritics and Markdown emphasis), deterministic for a given
``n``. ``QUERIES`` are the 20 snapshot queries; ``StubEmbedder`` gives hashed unit vectors so the
hybrid path can be pinned without a key.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from corpus_helpers import make_doc

ADJ = ["Sparse", "Robust", "Scalable", "Bayesian", "Contrastive", "Efficient", "Causal", "Spectral", "Neural",
       "Adaptive", "Stochastic", "Quantum", "Hierarchical", "Federated", "Differentiable", "Latent"]
NOUN = ["Attention", "Retrieval", "Graphs", "Kernels", "Transformers", "Diffusion", "Embeddings", "Forests",
        "Solvers", "Operators", "Estimators", "Codes", "Lattices", "Agents"]
TOPIC = ["Protein Folding", "Galaxy Surveys", "Speech", "Tabular Data", "Robotics", "Turbulence", "Ranking",
         "Genomics", "Climate", "Chemistry", "Vision", "Finance", "Epidemics", "Materials", "Music"]
WORDS = ("model data training loss gradient sample prior posterior kernel matrix vector layer token query "
         "document index score rank baseline benchmark ablation dataset encoder decoder attention head "
         "spectrum energy field particle lattice graph node edge walk cluster manifold entropy noise "
         "signal filter channel protocol latency throughput cache shard budget planner posting term").split()
ACCENTED = ["café", "naïve", "résumé", "Schrödinger", "Erdős", "façade"]


def _sha(i: int) -> str:
    return hashlib.sha256(f"lex-fixture-{i}".encode()).hexdigest()


def _sentence(rng: random.Random, n: int = 9) -> str:
    w = [rng.choice(WORDS) for _ in range(n)]
    if rng.random() < 0.2:
        w[rng.randrange(n)] = rng.choice(ACCENTED)
    if rng.random() < 0.15:
        j = rng.randrange(n)
        w[j] = f"**{w[j][:1].upper()}**{w[j][1:]}"
    return " ".join(w).capitalize() + "."


def title_of(i: int) -> str:
    return f"{ADJ[i % len(ADJ)]} {NOUN[(i * 3) % len(NOUN)]} for {TOPIC[(i * 7) % len(TOPIC)]} {i}"


def fixture_doc(i: int) -> dict:
    rng = random.Random(1000 + i)
    d = make_doc()
    d["source"]["sha256"] = _sha(i)
    title = title_of(i)
    for b in d["blocks"]:
        role, bid = b["role"], b["id"]
        if role == "title":
            b["text"] = b["md"] = title
        elif role == "heading" and bid not in ("p003-b000",):
            b["text"] = b["md"] = f"{b['md'].split()[0]} {rng.choice(WORDS).capitalize()} {rng.choice(WORDS)}"
        elif role in ("paragraph", "abstract") and bid != "p002-b001":
            b["text"] = b["md"] = " ".join(_sentence(rng) for _ in range(rng.randint(1, 4)))
        elif role == "table_caption":
            b["text"] = b["md"] = f"Table 1: {_sentence(rng, 6)}"
        elif role == "figure_caption":
            b["text"] = b["md"] = f"Figure 1: {_sentence(rng, 6)}"
    for s in d["sections"]:
        blk = next(b for b in d["blocks"] if b["id"] == s["block_id"])
        s["title"] = blk["md"]
    d["references"][0]["text"] = f"[1] A. Author. {_sentence(rng, 5)} 20{10 + i % 15}."
    return d


def fixture_docs(n: int) -> list[dict]:
    return [fixture_doc(i) for i in range(n)]


QUERIES = [
    "widgets", "intro INTROWORD", title_of(3), "naive cafe", "cafe naïve résumé", "Bidirectional encoder",
    "energy defined", "CAPTIONWORD results table", "2020", "attention head token query", "gradient loss",
    "LIGHTWORD speed mass", "planner posting budget", "graph node edge walk", "noise signal filter",
    "Schrodinger lattice energy", title_of(11), "long sentence talks detail LONGWORD", "FOOTWORD note",
    "spectrum particle field cluster manifold entropy",
]


class StubEmbedder:
    """Deterministic unit vectors from hashed word counts (no network)."""

    model_id = "stub/hash-64"
    dim = 64

    def _vec(self, text: str):
        import numpy as np
        v = np.zeros(self.dim, dtype=np.float32)
        for w in (text or "").lower().split():
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = float(np.linalg.norm(v)) or 1.0
        return v / n

    def embed_query(self, text: str):
        return self._vec(text)

    def put_all(self, store) -> int:
        import numpy as np
        rows = []
        for r in store.chunks_for_embedding(self.model_id):
            rows.append({"chunk_id": r["chunk_id"], "paper_id": r["paper_id"], "model_id": self.model_id,
                         "dim": self.dim, "dtype": "float16", "text_sha256": r["text_sha256"],
                         "vec": self._vec(r["text_embed"]).astype(np.float16).tobytes()})
        return store.put_vectors(rows)


def snapshot_runs(store, emb: StubEmbedder | None = None) -> dict:
    """Every snapshot call: ``{label: search output}`` (JSON-ready)."""
    from paperparse_ext.corpus.search import search

    pid = store.conn.execute("SELECT paper_id FROM paper ORDER BY paper_id LIMIT 1").fetchone()[0]
    out = {}
    for i, q in enumerate(QUERIES):
        out[f"bm25/{i}"] = search(store, q, mode="bm25")
        out[f"bm25-k25/{i}"] = search(store, q, mode="bm25", k=25)
        out[f"paper/{i}"] = search(store, q, mode="bm25", group="paper", k=10)
        out[f"passage/{i}"] = search(store, q, mode="bm25", kinds=["passage"], k=5)
        out[f"inpaper/{i}"] = search(store, q, mode="bm25", paper_id=pid, k=5)
        out[f"ref/{i}"] = search(store, q, mode="bm25", kinds=["reference"], k=5)
        if emb is not None:
            out[f"hybrid/{i}"] = search(store, q, embedder=emb, k=8)
            out[f"dense/{i}"] = search(store, q, mode="dense", embedder=emb, k=8)
    return json.loads(json.dumps(out))


def write_meta(path: Path, docs: list[dict], *, skip: int | None = None) -> list[dict]:
    """A PKG-171-shaped ``meta/arxiv-meta.jsonl`` for chunked ``docs`` (arXiv title = parsed title)."""
    from paperparse_ext.corpus.chunker import chunk_paper

    rows = []
    for i, d in enumerate(docs):
        p = chunk_paper(d)["paper"]
        if skip is not None and i == skip:
            continue
        cats = ["cs.IR", "cs.CL"] if i % 3 == 0 else (["astro-ph.GA"] if i % 3 == 1 else ["q-bio.BM", "cs.LG"])
        year = 2015 + i % 10
        rows.append({"paper_id": p["paper_id"], "arxiv_id": f"24{i:02d}.{i:05d}", "version_requested": None,
                     "version_returned": "v1", "title": p["title"], "abstract": p["abstract"],
                     "authors": [f"Author {i}"], "primary_category": cats[0], "categories": cats,
                     "published": f"{year}-01-0{1 + i % 9}T00:00:00Z", "updated": f"{year}-02-01T00:00:00Z",
                     "year": year, "doi": None, "journal_ref": None, "comment": None, "source": "api",
                     "found": True})
    rows.sort(key=lambda r: r["paper_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return rows
