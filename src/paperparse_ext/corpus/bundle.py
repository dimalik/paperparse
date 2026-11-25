"""Corpus directory and bundles (``paperparse-bundle/1``). Standard library only.

Layout::

    <corpus>/corpus.sqlite                      derived index (``rebuild`` recreates it)
    <corpus>/papers/<paper_id>/manifest.json    + paper.json, paper.md, figures/*.png, [source.pdf],
                                                [vectors/<model slug>.f16.npy + .json]  (phase I2)

Bundles are the source of truth; the index is always rebuildable from ``papers/*/paper.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from .chunker import SCHEMAS, chunk_paper
from .db import index_paper, open_db

__all__ = ["BUNDLE_SCHEMA", "DB_NAME", "default_corpus", "corpus_dir", "db_path", "papers_dir", "bundle_dirs",
           "find_parse_json", "add_paper", "index_bundle", "rebuild", "file_sha256", "AddError"]

BUNDLE_SCHEMA = "paperparse-bundle/1"
DB_NAME = "corpus.sqlite"
TMP_PREFIX = ".tmp-"


class AddError(Exception):
    pass


def default_corpus() -> Path:
    env = os.environ.get("PAPERPARSE_CORPUS")
    return Path(env) if env else Path.home() / ".local/share/paperparse/corpus"


def corpus_dir(arg: str | Path | None) -> Path:
    return Path(arg).expanduser() if arg else default_corpus()


def db_path(corpus: Path) -> Path:
    return corpus / DB_NAME


def papers_dir(corpus: Path) -> Path:
    return corpus / "papers"


def bundle_dirs(corpus: Path) -> list[Path]:
    """Complete bundle directories (temporary ones skipped), sorted by paper_id."""
    p = papers_dir(corpus)
    if not p.is_dir():
        return []
    return sorted(d for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")
                  and (d / "paper.json").is_file())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _load_schema_json(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("schema") in SCHEMAS else None


def find_parse_json(path: Path) -> tuple[Path, dict]:
    """A parser output directory (exactly one schema-matching ``*.json``) or such a JSON file."""
    if path.is_file():
        doc = _load_schema_json(path)
        if doc is None:
            raise AddError(f"not a parser JSON ({sorted(SCHEMAS)}): {path}")
        return path, doc
    if not path.is_dir():
        raise AddError(f"no such file or directory: {path}")
    found = [(p, d) for p in sorted(path.glob("*.json")) if (d := _load_schema_json(p)) is not None]
    if len(found) != 1:
        raise AddError(f"expected exactly one parser JSON in {path}, found {len(found)}")
    return found[0]


def _manifest(bundle: Path, doc: dict, chunked: dict, created: str) -> dict:
    files = {}
    for f in sorted(bundle.rglob("*")):
        rel = f.relative_to(bundle).as_posix()
        if f.is_file() and rel != "manifest.json":
            files[rel] = {"sha256": file_sha256(f), "bytes": f.stat().st_size}
    p = chunked["paper"]
    pipeline = {k: v for k, v in (doc.get("pipeline") or {}).items() if k != "base_url"}
    man = {"schema": BUNDLE_SCHEMA, "paper_id": p["paper_id"], "source_sha256": p["source_sha256"],
           "title": p["title"], "n_pages": p["n_pages"], "pipeline": pipeline, "files": files, "created": created}
    vectors = {}
    for mp in sorted((bundle / "vectors").glob("*.json")):
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            vectors[meta["model_id"]] = {"file": f"vectors/{mp.name[:-5]}.f16.npy", "dim": meta["dim"],
                                         "n": meta["n"]}
        except (OSError, ValueError, KeyError):
            continue
    if vectors:
        man["vectors"] = vectors
    return man


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def add_paper(corpus: Path, path: Path, *, copy_pdf: bool = False, store=None) -> dict:
    """Build the bundle for one parser output, swap it into place, index it.

    Returns ``{paper_id, title, stats, pdf}``; ``pdf`` is None unless ``copy_pdf``, then
    ``"copied" | "missing" | "sha_mismatch"``. Raises AddError (corpus unchanged for that paper).
    """
    jpath, doc = find_parse_json(Path(path))
    md = jpath.with_suffix(".md")
    if not md.is_file():
        raise AddError(f"missing Markdown next to the JSON: {md}")
    try:
        chunked = chunk_paper(doc)
    except (ValueError, KeyError, TypeError) as e:
        raise AddError(f"cannot chunk {jpath}: {type(e).__name__}: {e}") from e
    pid = chunked["paper"]["paper_id"]
    papers = papers_dir(corpus)
    papers.mkdir(parents=True, exist_ok=True)
    tmp = papers / f"{TMP_PREFIX}{pid}-{os.getpid()}"
    old = papers / f"{TMP_PREFIX}old-{pid}-{os.getpid()}"
    dest = papers / pid
    pdf_status = None
    try:
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        shutil.copyfile(jpath, tmp / "paper.json")
        shutil.copyfile(md, tmp / "paper.md")
        figs = jpath.parent / "figures"
        if figs.is_dir():
            shutil.copytree(figs, tmp / "figures")
        if (dest / "vectors").is_dir():  # keep earlier vectors; stale rows are filtered by text hash
            shutil.copytree(dest / "vectors", tmp / "vectors")
        if copy_pdf:
            src = Path((doc.get("source") or {}).get("path") or "")
            if not src.is_file():
                pdf_status = "missing"
            elif file_sha256(src) != chunked["paper"]["source_sha256"]:
                pdf_status = "sha_mismatch"
            else:
                shutil.copyfile(src, tmp / "source.pdf")
                pdf_status = "copied"
        created = time.strftime("%Y-%m-%dT%H:%M:%S")
        _write_json(tmp / "manifest.json", _manifest(tmp, doc, chunked, created))
        if dest.exists():
            dest.rename(old)
        tmp.rename(dest)
    except OSError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        if old.exists() and not dest.exists():
            old.rename(dest)
        raise AddError(f"cannot write bundle for {pid}: {e}") from e
    shutil.rmtree(old, ignore_errors=True)

    chunked["paper"]["added_at"] = created
    own = store is None
    store = open_db(db_path(corpus)) if own else store
    try:
        index_paper(store, chunked)
        _load_vectors(store, dest, chunked)
    finally:
        if own:
            store.close()
    return {"paper_id": pid, "title": chunked["paper"]["title"], "stats": chunked["stats"], "pdf": pdf_status}


def _load_vectors(store, bundle: Path, chunked: dict) -> int:
    if not (bundle / "vectors").is_dir():
        return 0
    from .vectors import load_bundle_vectors  # numpy only when a bundle has vectors
    return store.put_vectors(load_bundle_vectors(bundle, chunked))


def index_bundle(store, bundle: Path) -> dict:
    with open(bundle / "paper.json", encoding="utf-8") as f:
        chunked = chunk_paper(json.load(f))
    try:
        man = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        chunked["paper"]["added_at"] = man.get("created")
    except (OSError, ValueError):
        pass
    index_paper(store, chunked)
    _load_vectors(store, bundle, chunked)
    return chunked


def rebuild(corpus: Path) -> dict:
    """Delete the index and re-index every bundle."""
    db = db_path(corpus)
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    corpus.mkdir(parents=True, exist_ok=True)
    store = open_db(db)
    out: dict = {"indexed": 0, "errors": []}
    try:
        for b in bundle_dirs(corpus):
            try:
                index_bundle(store, b)
                out["indexed"] += 1
            except (OSError, ValueError, KeyError, TypeError) as e:
                out["errors"].append({"path": str(b), "error": f"{type(e).__name__}: {e}"})
        out["counts"] = store.counts()
    finally:
        store.close()
    return out
