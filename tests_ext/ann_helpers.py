"""Synthetic vector corpora for the PKG-174 tests: clustered unit vectors in vector shards, with the
records in ``corpus.sqlite`` (direct inserts, no chunker) and optional arXiv attributes."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL = "test/syn"          # vector set vectors/test--syn/
KINDS5 = ("paper", "passage", "table", "equation", "figure")


def clustered(n: int, d: int, *, seed: int = 0, clusters: int = 200, spread: float = 0.6) -> np.ndarray:
    """``n`` unit vectors around ``clusters`` random centres (float32)."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((clusters, d)).astype(np.float32)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    a = rng.integers(0, clusters, size=n)
    v = c[a] + spread * rng.standard_normal((n, d)).astype(np.float32) / np.sqrt(d)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def cid(row: int, tag: str = "") -> str:
    return hashlib.sha1(f"{tag}{row}".encode()).hexdigest()[:24]


def text_sha(row: int, tag: str = "") -> str:
    return hashlib.sha256(f"text {tag}{row}".encode()).hexdigest()


def records(n: int, *, rows_per_paper: int = 50, tag: str = "") -> list[dict]:
    """One record per row: paper ``p00000…`` (``rows_per_paper`` rows each), kinds cycling."""
    out = []
    for i in range(n):
        pid = f"p{tag}{i // rows_per_paper:07d}"
        out.append({"chunk_id": cid(i, tag), "paper_id": pid, "kind": KINDS5[i % 5], "ordinal": i % rows_per_paper,
                    "text_embed": f"text {tag}{i}", "text_sha256": text_sha(i, tag)})
    return out


def write_db(path: Path, recs: list[dict], *, attrs: dict | None = None):
    """``corpus.sqlite`` with ``recs`` as chunks (and their papers); ``attrs``: ``{paper_id: (year, [cats])}``."""
    from paperparse_ext.corpus.db import open_db

    s = open_db(path)
    papers = sorted({r["paper_id"] for r in recs})
    with s.conn:
        s.conn.executemany("INSERT OR REPLACE INTO paper(paper_id, source_sha256, title) VALUES (?,?,?)",
                           [(p, "0" * 64, f"Paper {p}") for p in papers])
        s.conn.executemany("INSERT OR REPLACE INTO chunk(chunk_id, paper_id, kind, ordinal, header, body, text_embed, "
                           "text_sha256, meta) VALUES (?,?,?,?,?,?,?,?,?)",
                           [(r["chunk_id"], r["paper_id"], r["kind"], r["ordinal"], f"Paper {r['paper_id']}",
                             r["text_embed"], r["text_embed"], r["text_sha256"], json.dumps(r.get("meta") or {}))
                            for r in recs])
        for p, (year, cats) in (attrs or {}).items():
            s.conn.execute("INSERT OR REPLACE INTO paper_attr(paper_id, year, categories) VALUES (?,?,?)",
                           (p, year, json.dumps(cats)))
            s.conn.executemany("INSERT OR REPLACE INTO paper_cat(paper_id, category) VALUES (?,?)",
                               [(p, c) for c in cats])
    return s


def write_vectors(vdir: Path, recs: list[dict], vecs: np.ndarray, *, shard_rows: int = 50_000, model_id: str = MODEL,
                  **meta):
    from paperparse_ext.corpus.vecstore import VecStore

    vs = VecStore(vdir, create=True)
    vs.set_meta(model_id=model_id, dim=int(vecs.shape[1]), text_form="hdr", variant=None, **meta)
    for k, a in enumerate(range(0, len(recs), shard_rows)):
        vs.write_shard(f"shard-{k:04d}", [r["chunk_id"] for r in recs[a:a + shard_rows]], vecs[a:a + shard_rows])
    return vs


def make_corpus(root: Path, n: int, d: int, *, seed: int = 0, rows_per_paper: int = 50, shard_rows: int = 50_000,
                attrs: bool = False, clusters: int = 200):
    """A corpus directory with ``corpus.sqlite`` and ``vectors/test--syn/``. Returns
    ``(store, recs, vecs float32)``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    recs = records(n, rows_per_paper=rows_per_paper)
    vecs = clustered(n, d, seed=seed, clusters=clusters)
    at = None
    if attrs:
        papers = sorted({r["paper_id"] for r in recs})
        at = {p: (2015 + i % 10, ["cs.IR"] if i % 3 == 0 else (["cs.CL", "cs.LG"] if i % 3 == 1 else ["astro-ph.GA"]))
              for i, p in enumerate(papers)}
    s = write_db(root / "corpus.sqlite", recs, attrs=at)
    write_vectors(root / "vectors" / "test--syn", recs, vecs, shard_rows=shard_rows)
    return s, recs, vecs


class VecEmbedder:
    """``embed_query`` returns a fixed vector (set ``.q``)."""

    model_id = MODEL

    def __init__(self, q=None):
        self.q = q
        self.calls = 0

    def embed_query(self, text):
        self.calls += 1
        return np.asarray(self.q, dtype=np.float32)


def exact_top(vecs: np.ndarray, q: np.ndarray, limit: int, rows=None):
    """Reference: float16-rounded rows (as stored) · q, best first, ties by row."""
    m = vecs.astype(np.float16).astype(np.float32)
    rows = np.arange(len(vecs)) if rows is None else np.asarray(rows)
    s = m[rows] @ q.astype(np.float32)
    o = np.lexsort((rows, -s))[:limit]
    return [(int(rows[i]), float(s[i])) for i in o]


def chunk_shards(index: Path, recs: list[dict], *, per_shard: int = 10_000) -> list[str]:
    """Chunk-stage shards (``chunks/shard-NNNN.jsonl.gz``, one line per paper) and a passing ``chunk``
    manifest, for the ann stage's row map."""
    from paperparse_ext.index.layout import Layout, write_json_atomic
    from paperparse_ext.index.stages import file_sha256

    L = Layout(index)
    L.chunks.mkdir(parents=True, exist_ok=True)
    names, shards = [], {}
    for k, a in enumerate(range(0, len(recs), per_shard)):
        name = f"shard-{k:04d}"
        by: dict = {}
        for r in recs[a:a + per_shard]:
            by.setdefault(r["paper_id"], []).append(r)
        p = L.chunks / f"{name}.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for pid, rs in by.items():
                f.write(json.dumps({"paper": {"paper_id": pid}, "chunks": rs}) + "\n")
        shards[name] = {"status": "done", "sha256": file_sha256(p), "n": len(by)}
        names.append(name)
    write_json_atomic(L.manifest("chunk"), {"stage": "chunk", "status": "done", "gate": "pass", "shards": shards})
    return names


def ann_index(tmp: Path, n: int, d: int, *, seed: int = 0, model: str = "qwen3-embedding-0.6b", per_shard: int = 10_000,
              clusters: int = 200, extra_cfg: dict | None = None):
    """An index directory with ``index.json``, chunk shards, vector shards and a passing
    ``embed.<slug>`` manifest (no embedding run). Returns ``(index, recs, vecs)``."""
    from paperparse_ext.index.layout import Layout, new_config, write_json_atomic

    index = Path(tmp) / "idx"
    L = Layout(index)
    L.ensure()
    cfg = new_config(parsed_roots=[str(tmp)])
    cfg["created"] = "2026-11-27T00:00:00Z"
    cfg.update(extra_cfg or {})
    write_json_atomic(L.config, cfg)
    recs = records(n)
    vecs = clustered(n, d, seed=seed, clusters=clusters)
    chunk_shards(index, recs, per_shard=per_shard)
    vs = write_vectors(L.vectors / model.replace("/", "--"), recs, vecs, shard_rows=per_shard, model_id=model)
    shards = {s["name"]: {"status": "done", "sha256": s["sha256"], "n": s["n"]} for s in vs.meta()["shards"]}
    write_json_atomic(L.manifest(f"embed.{model}"), {
        "stage": f"embed.{model}", "status": "done", "gate": "pass", "shards": shards,
        "instance": {"model": model, "text_form": "hdr", "variant": None}})
    return index, recs, vecs
