"""Vectors outside the backend: bundle files and exact cosine search (NumPy).

Bundle layout (per model id)::

    papers/<paper_id>/vectors/<slug>.f16.npy    float16 [n, dim], L2-normalised rows
    papers/<paper_id>/vectors/<slug>.json       {model_id, dim, dtype, n, chunk_ids, text_sha256, created}

and ``manifest.json`` gets ``vectors: {model_id: {file, dim, n}}`` (file hashes in ``files``).
A rebuild loads these rows when the record's ``text_sha256`` still matches, so mirrors and
rebuilds never re-embed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np

__all__ = ["slug", "write_bundle_vectors", "load_bundle_vectors", "dense_top", "export_bundles"]

DTYPE = "float16"


def slug(model_id: str) -> str:
    return model_id.replace("/", "--").replace(":", "_")


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(path)


def _npy_bytes(m: np.ndarray) -> bytes:
    import io
    buf = io.BytesIO()
    np.save(buf, m, allow_pickle=False)
    return buf.getvalue()


def write_bundle_vectors(bundle: Path, model_id: str, rows: Sequence[dict]) -> dict | None:
    """Write the paper's current vectors of one model into its bundle and refresh the manifest.
    ``rows`` as returned by ``Store.load_vectors``. Returns the manifest entry (None if no rows)."""
    from .bundle import file_sha256  # local: bundle imports this module lazily too
    if not rows:
        return None
    vdir = bundle / "vectors"
    vdir.mkdir(exist_ok=True)
    dim = int(rows[0]["dim"])
    m = np.stack([np.frombuffer(r["vec"], dtype=r["dtype"]).astype(np.float16) for r in rows])
    s = slug(model_id)
    meta = {"model_id": model_id, "dim": dim, "dtype": DTYPE, "n": len(rows),
            "chunk_ids": [r["chunk_id"] for r in rows], "text_sha256": [r["text_sha256"] for r in rows],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    old = vdir / f"{s}.json"
    if old.is_file():
        try:
            prev = json.loads(old.read_text(encoding="utf-8"))
            if (prev.get("chunk_ids") == meta["chunk_ids"] and prev.get("text_sha256") == meta["text_sha256"]
                    and (vdir / f"{s}.f16.npy").is_file()):
                return {"file": f"vectors/{s}.f16.npy", "dim": dim, "n": len(rows), "unchanged": True}
        except ValueError:
            pass
    _atomic_write(vdir / f"{s}.f16.npy", _npy_bytes(m))
    _atomic_write(old, (json.dumps(meta, indent=1) + "\n").encode())
    man_path = bundle / "manifest.json"
    try:
        man = json.loads(man_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        man = None
    if man is not None:
        files = man.get("files") or {}
        for f in (vdir / f"{s}.f16.npy", old):
            rel = f.relative_to(bundle).as_posix()
            files[rel] = {"sha256": file_sha256(f), "bytes": f.stat().st_size}
        man["files"] = dict(sorted(files.items()))
        vec = man.get("vectors") or {}
        vec[model_id] = {"file": f"vectors/{s}.f16.npy", "dim": dim, "n": len(rows)}
        man["vectors"] = dict(sorted(vec.items()))
        _atomic_write(man_path, (json.dumps(man, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode())
    return {"file": f"vectors/{s}.f16.npy", "dim": dim, "n": len(rows)}


def load_bundle_vectors(bundle: Path, chunked: dict) -> list[dict]:
    """Rows for ``Store.put_vectors`` from every vector file of the bundle whose records still match."""
    vdir = bundle / "vectors"
    if not vdir.is_dir():
        return []
    cur = {c["chunk_id"]: c["text_sha256"] for c in chunked["chunks"]}
    pid = chunked["paper"]["paper_id"]
    rows: list[dict] = []
    for meta_path in sorted(vdir.glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            m = np.load(vdir / meta_path.name.replace(".json", ".f16.npy"), allow_pickle=False)
        except (OSError, ValueError):
            continue
        if m.ndim != 2 or m.shape[0] != len(meta.get("chunk_ids", [])):
            continue
        for i, (cid, sha) in enumerate(zip(meta["chunk_ids"], meta["text_sha256"])):
            if cur.get(cid) == sha:
                rows.append({"chunk_id": cid, "paper_id": pid, "model_id": meta["model_id"], "dim": int(m.shape[1]),
                             "dtype": DTYPE, "text_sha256": sha, "vec": m[i].astype(np.float16).tobytes()})
    return rows


def export_bundles(store, corpus: Path, model_id: str, paper_ids: Sequence[str] | None = None) -> int:
    """Write bundle vector files for the given papers (default: all papers with vectors)."""
    from .bundle import papers_dir
    rows = store.load_vectors(model_id)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["paper_id"], []).append(r)
    n = 0
    for pid in (paper_ids if paper_ids is not None else sorted(by)):
        b = papers_dir(corpus) / pid
        if b.is_dir() and by.get(pid):
            e = write_bundle_vectors(b, model_id, by[pid])
            n += 1 if e and not e.get("unchanged") else 0
    return n


def dense_top(rows: Sequence[dict], qvec: np.ndarray, limit: int) -> list[tuple[str, float]]:
    """Exact cosine: ``[(chunk_id, cosine)]`` best first (ties by chunk id)."""
    if not rows:
        return []
    dims = {int(r["dim"]) for r in rows}
    if len(dims) != 1 or qvec.shape[0] not in dims:
        raise ValueError(f"vector dimension mismatch: stored {sorted(dims)}, query {qvec.shape[0]}")
    m = np.stack([np.frombuffer(r["vec"], dtype=r["dtype"]) for r in rows]).astype(np.float32)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    sims = m @ qvec.astype(np.float32)
    ids = [r["chunk_id"] for r in rows]
    order = sorted(range(len(ids)), key=lambda i: (-float(sims[i]), ids[i]))[:limit]
    return [(ids[i], float(sims[i])) for i in order]
