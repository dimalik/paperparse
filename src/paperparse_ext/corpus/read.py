"""Read commands over a corpus directory. Every function returns one JSON-able dict.

Paper-level reads (``get_paper``, ``get_section``, ``get_object``) use the bundle's
``paper.json`` (the source of truth); ``list_papers`` and ``get_chunk`` use the index through
the ``Store`` protocol. Pages are 1-based in every output.
"""

from __future__ import annotations

import json
from pathlib import Path

from .bundle import bundle_dirs, db_path
from .chunker import chunk_paper
from .db import open_db

__all__ = ["CorpusError", "NotFound", "Ambiguous", "TierMissing", "release_tiers", "resolve_paper", "list_papers", "get_paper", "get_section",
           "get_object", "get_chunk", "open_index"]

CAPTION_CHARS = 200
MIN_PREFIX = 6


class CorpusError(Exception):
    code = "error"
    exit_code = 1

    def __init__(self, message: str, **extra):
        super().__init__(message)
        self.extra = extra


class NotFound(CorpusError):
    code = "not_found"
    exit_code = 3


class Ambiguous(CorpusError):
    code = "ambiguous"
    exit_code = 2


class Usage(CorpusError):
    code = "usage"
    exit_code = 2


class TierMissing(CorpusError):
    """A pulled copy of a release without its text tier (T4): the paper's text is on the server only."""
    code = "tier_missing"
    exit_code = 3


def release_tiers(corpus: Path) -> tuple[dict | None, set | None]:
    """``(release.json, tiers present)`` of a release copy: the tiers ``pulled.json`` lists (a pulled copy), else
    every tier (the build itself); ``(None, None)`` when the corpus is not a release (PKG-184)."""
    try:
        rel = json.loads((Path(corpus) / "release.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(rel, dict) or rel.get("schema") != "paperparse-release/1":
        return None, None
    try:
        pulled = json.loads((Path(corpus) / "pulled.json").read_text(encoding="utf-8"))
        present = set(pulled.get("tiers_present") or []) if isinstance(pulled, dict) else set()
    except (OSError, ValueError):
        present = {(f"T3:{e['slug']}" if e.get("tier") == "T3" and e.get("slug") else e.get("tier"))
                   for e in rel.get("files") or [] if isinstance(e, dict)}
    return rel, present


def _text_tier_missing(corpus: Path) -> bool:
    rel, present = release_tiers(corpus)
    if rel is None:
        return False
    lists_text = any(isinstance(e, dict) and str(e.get("path", "")).startswith("text/shard-")
                     for e in rel.get("files") or [])
    return lists_text and "T4" not in present


def _p1(page):
    return None if page is None else page + 1


def open_index(corpus: Path):
    rel, present = release_tiers(corpus)
    if rel is not None and "T2" not in present:  # a copy without a verified T2 (absent, or a pull not finished)
        raise TierMissing(f"this copy of the release has no verified record index (tier T2): pull it "
                          f"(paperparse-index pull --tier T2) or use scripts/paperparse-corpus-remote", tier="T2")
    db = db_path(corpus)
    if not db.is_file():
        raise NotFound(f"no index at {db}; run `add` or `rebuild`")
    return open_db(db)


def resolve_paper(corpus: Path, ref: str) -> Path:
    """Bundle directory for a full paper_id or a unique prefix of at least 6 characters."""
    ref = (ref or "").strip().lower()
    if len(ref) < MIN_PREFIX:
        raise Usage(f"paper id prefix must have at least {MIN_PREFIX} characters: {ref!r}")
    hits = [d for d in bundle_dirs(corpus) if d.name.startswith(ref)]
    if not hits:
        if _text_tier_missing(corpus):
            raise TierMissing(f"no text for {ref!r} here: this copy of the release has no text tier (T4); pull it "
                              f"(paperparse-index pull --tier T4) or read the full corpus through "
                              f"scripts/paperparse-corpus-remote", tier="T4")
        raise NotFound(f"no paper matches {ref!r}")
    if len(hits) > 1:
        raise Ambiguous(f"{len(hits)} papers match {ref!r}", candidates=[d.name for d in hits])
    return hits[0]


def _load(bundle: Path) -> dict:
    with open(bundle / "paper.json", encoding="utf-8") as f:
        return json.load(f)


def _flow(doc: dict) -> list[dict]:
    return sorted((b for b in doc.get("blocks") or [] if b.get("order") is not None and not b.get("merged_into")),
                  key=lambda b: b["order"])


def _caption(by_id: dict, cid) -> str:
    b = by_id.get(cid) if cid else None
    return (b.get("md") or b.get("text") or "").strip() if b else ""


def list_papers(corpus: Path, *, match: str | None = None, limit: int = 50) -> dict:
    rel, present = release_tiers(corpus)
    if rel is not None and "T2" not in present:
        from .partial import PartialStore
        st = PartialStore(corpus)
        try:
            return {"papers": st.list_papers(match=match, limit=max(1, int(limit))),
                    "degraded": ["partial corpus: titles from arXiv metadata (no record index in this copy)"]}
        finally:
            st.close()
    if not db_path(corpus).is_file():
        return {"papers": []}
    store = open_index(corpus)
    try:
        return {"papers": store.list_papers(match=match, limit=max(1, int(limit)))}
    finally:
        store.close()


def get_paper(corpus: Path, ref: str) -> dict:
    bundle = resolve_paper(corpus, ref)
    doc = _load(bundle)
    p = chunk_paper(doc)["paper"]
    by_id = {b["id"]: b for b in doc.get("blocks") or []}

    def obj(o):
        return {"object_id": o["id"], "page": _p1(o.get("page")),
                "caption": _caption(by_id, o.get("caption_id"))[:CAPTION_CHARS]}

    return {"paper_id": p["paper_id"], "title": p["title"], "abstract": p["abstract"], "n_pages": p["n_pages"],
            "source_sha256": p["source_sha256"],
            "sections": [{"section_id": s["id"], "level": s.get("level"), "number": s.get("number"),
                          "title": s.get("title"), "page": _p1(s.get("page"))} for s in doc.get("sections") or []],
            "tables": [obj(t) for t in doc.get("tables") or []],
            "figures": [obj(f) for f in doc.get("figures") or []],
            "equations": [{"object_id": e["id"], "page": _p1(e.get("page"))} for e in doc.get("equations") or []],
            "n_references": len(doc.get("references") or [])}


def _level(b: dict) -> int:
    if b.get("role") == "title":
        return 1
    return b.get("level") or 2  # the chunker's default for a heading without a level


def get_section(corpus: Path, ref: str, section_id: str, *, max_chars: int = 20_000) -> dict:
    bundle = resolve_paper(corpus, ref)
    doc = _load(bundle)
    sec = next((s for s in doc.get("sections") or [] if s.get("id") == section_id), None)
    if sec is None:
        raise NotFound(f"no section {section_id!r} in paper {bundle.name}")
    flow = _flow(doc)
    start = next((i for i, b in enumerate(flow) if b["id"] == sec.get("block_id")), None)
    if start is None:
        raise NotFound(f"section {section_id!r} has no heading in the reading order")
    lvl = sec.get("level") or _level(flow[start])
    by_id = {b["id"]: b for b in doc.get("blocks") or []}
    fig_caps = {f.get("caption_id") for f in doc.get("figures") or [] if f.get("caption_id")}
    parts: list[str] = []
    for i, b in enumerate(flow[start:]):
        role = b.get("role")
        if role in ("heading", "title"):
            if i > 0 and _level(b) <= lvl:
                break
            parts.append("#" * _level(b) + " " + (b.get("text") or b.get("md") or "").strip())
        elif role == "table_body":
            parts.append((b.get("md") or "").strip())
        elif role == "figure":
            parts.append(_caption(by_id, b.get("caption_id")) or "[Figure]")
        elif b["id"] in fig_caps:
            continue  # printed with its figure
        elif role == "equation" and (b.get("latex") or "").strip():
            parts.append(f"$${b['latex'].strip()}$$")
        else:
            parts.append((b.get("md") or "").strip())
    md = "\n\n".join(x for x in parts if x)
    truncated = len(md) > max_chars
    path = next((s["path"] for s in chunk_paper(doc)["sections"] if s["id"] == section_id), [])
    return {"paper_id": bundle.name, "section_id": section_id, "section_path": path or [sec.get("title")],
            "page": _p1(sec.get("page")), "markdown": md[:max_chars] if truncated else md, "truncated": truncated}


def get_object(corpus: Path, ref: str, object_id: str) -> dict:
    bundle = resolve_paper(corpus, ref)
    doc = _load(bundle)
    by_id = {b["id"]: b for b in doc.get("blocks") or []}
    head = {"paper_id": bundle.name, "object_id": object_id}
    for t in doc.get("tables") or []:
        if t["id"] == object_id:
            return {**head, "kind": "table", "page": _p1(t.get("page")), "bbox": t.get("bbox"),
                    "caption": _caption(by_id, t.get("caption_id")), "markdown": t.get("md") or ""}
    for e in doc.get("equations") or []:
        if e["id"] == object_id:
            rec = next((c for c in chunk_paper(doc)["chunks"] if c["kind"] == "equation" and c["object_id"] == object_id),
                       None)
            return {**head, "kind": "equation", "page": _p1(e.get("page")), "bbox": e.get("bbox"),
                    "latex": e.get("latex"), "context": rec["body"] if rec else None}
    for f in doc.get("figures") or []:
        if f["id"] == object_id:
            img = bundle / f["image"] if f.get("image") else None
            return {**head, "kind": "figure", "page": _p1(f.get("page")), "bbox": f.get("bbox"),
                    "caption": _caption(by_id, f.get("caption_id")), "description": f.get("alt"),
                    "image_path": str(img.resolve()) if img and img.is_file() else None}
    for r in doc.get("references") or []:
        if r.get("id") == object_id:
            return {**head, "kind": "reference", "text": r.get("text"), "page": _p1(r.get("page"))}
    raise NotFound(f"no table, equation, figure or reference {object_id!r} in paper {bundle.name}")


def get_chunk(corpus: Path, chunk_id: str) -> dict:
    store = open_index(corpus)
    try:
        c = store.get_chunk(chunk_id)
        if c is None:
            raise NotFound(f"no chunk {chunk_id!r}")
        prev = nxt = None
        if c["kind"] == "passage":
            prev, nxt = store.passage_neighbours(c["paper_id"], c["ordinal"])
    finally:
        store.close()
    c["page_start"], c["page_end"] = _p1(c["page_start"]), _p1(c["page_end"])
    return {**c, "prev_chunk_id": prev, "next_chunk_id": nxt}
