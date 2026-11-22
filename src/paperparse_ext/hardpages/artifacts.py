"""Persist the artefacts of flagged items so a stronger model can be asked later (§4.3).

Layout under ``paper_dir(out_root, sha)`` (manifest paths are relative, POSIX)::

    manifest.json
    pages/p{page:03d}.png   page image, only for pages with >= 1 item
    pages/p{page:03d}.txt   the page's text layer, block by block
    crops/{item_id}.png     equation/table items with a real bbox
    local/{item_id}.json    the local model's answer
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from paperparse.model import Document
from paperparse.pdf.render import render_crop, render_page

from .config import HardPageConfig
from .signals import FlagItem

__all__ = ["PageArtifact", "ItemArtifact", "Manifest", "write_artifacts", "load_manifest",
           "is_stale", "paper_dir"]

MANIFEST = "manifest.json"
_MANAGED_SUFFIXES = {".png", ".txt", ".json"}


class PageArtifact(BaseModel, extra="forbid"):
    page: int
    image: str | None
    text: str
    dpi: float | None
    width_px: int | None
    height_px: int | None
    image_sha256: str | None


class ItemArtifact(FlagItem):
    crop: str | None
    crop_sha256: str | None
    local_output: str


class Manifest(BaseModel, extra="forbid"):
    schema_version: Literal["1.0"] = "1.0"
    source_sha256: str
    source_path: str
    n_pages: int
    model_tag: str | None
    config_hash: str
    hard_config_hash: str
    pages: list[PageArtifact]
    items: list[ItemArtifact]


def paper_dir(out_root: str | Path, source_sha256: str) -> Path:
    return Path(out_root) / source_sha256[:16]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _dumps(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False).encode("utf-8")


def _page_text(doc: Document, page: int) -> str:
    parts: list[str] = []
    for b in doc.blocks:
        if b.page == page:
            parts.append(f"[{b.id} {b.role}]\n{b.text}\n\n")
    return "".join(parts)


def write_artifacts(doc: Document, pdf_path: str | Path, items: list[FlagItem],
                    out_root: str | Path, cfg: HardPageConfig = HardPageConfig(), *,
                    images: bool = True, allow_sha_mismatch: bool = False) -> Manifest:
    """Write page images/text, crops and local answers of `items`; return the manifest."""
    pdf_path = Path(pdf_path)
    pdf_sha = _sha256(pdf_path.read_bytes())
    if pdf_sha != doc.source.sha256 and not allow_sha_mismatch:
        raise ValueError(f"sha256 of {pdf_path} ({pdf_sha[:16]}…) does not match the "
                         f"document source ({doc.source.sha256[:16]}…)")

    root = paper_dir(out_root, doc.source.sha256)
    root.mkdir(parents=True, exist_ok=True)
    pages_by_index = {p.index: p for p in doc.pages}
    referenced: set[str] = {MANIFEST}

    page_arts: list[PageArtifact] = []
    for pg in sorted({it.page for it in items}):
        text_rel = f"pages/p{pg:03d}.txt"
        _write_atomic(root / text_rel, _page_text(doc, pg).encode("utf-8"))
        referenced.add(text_rel)
        image_rel = dpi_used = w = h = image_sha = None
        if images:
            p = pages_by_index.get(pg)
            dpi = cfg.page_dpi
            if p is not None:
                dpi = min(cfg.page_dpi,
                          math.floor(72 * cfg.page_max_side_px / max(p.width, p.height)))
            png, (w, h), dpi_used = render_page(pdf_path, pg, dpi=dpi)
            image_rel = f"pages/p{pg:03d}.png"
            _write_atomic(root / image_rel, png)
            referenced.add(image_rel)
            image_sha = _sha256(png)
        page_arts.append(PageArtifact(page=pg, image=image_rel, text=text_rel, dpi=dpi_used,
                                      width_px=w, height_px=h, image_sha256=image_sha))

    eqs = {e.id: e for e in doc.equations}
    tbls = {t.id: t for t in doc.tables}
    item_arts: list[ItemArtifact] = []
    for it in items:
        crop_rel = crop_sha = None
        if images and it.kind in ("equation", "table") and it.bbox is not None:
            try:
                png, _wh, _box, _dpi = render_crop(
                    pdf_path, it.page, it.bbox, dpi=cfg.crop_dpi, pad_pt=cfg.crop_pad_pt,
                    max_side_px=cfg.crop_max_side_px)
            except ValueError:
                png = None
            if png is not None:
                crop_rel = f"crops/{it.item_id}.png"
                _write_atomic(root / crop_rel, png)
                referenced.add(crop_rel)
                crop_sha = _sha256(png)

        if it.kind == "equation" and it.target_id in eqs:
            local = eqs[it.target_id].model_dump(mode="json")
        elif it.kind == "table" and it.target_id in tbls:
            local = tbls[it.target_id].model_dump(mode="json")
        elif it.kind == "page":
            local = {
                "diagnostics": [d.model_dump(mode="json") for d in doc.diagnostics
                                if d.page == it.page],
                "equation_ids": [e.id for e in doc.equations if e.page == it.page],
                "table_ids": [t.id for t in doc.tables if t.page == it.page],
            }
        else:
            local = None
        local_rel = f"local/{it.item_id}.json"
        _write_atomic(root / local_rel, _dumps(local))
        referenced.add(local_rel)
        item_arts.append(ItemArtifact(**it.model_dump(), crop=crop_rel, crop_sha256=crop_sha,
                                      local_output=local_rel))

    manifest = Manifest(
        source_sha256=doc.source.sha256, source_path=doc.source.path,
        n_pages=doc.source.n_pages, model_tag=doc.pipeline.model_tag,
        config_hash=doc.pipeline.config_hash, hard_config_hash=cfg.config_hash(),
        pages=page_arts, items=item_arts,
    )
    _write_atomic(root / MANIFEST, manifest.model_dump_json(indent=2).encode("utf-8"))

    # Remove artefacts of an earlier run that this manifest no longer references.
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.suffix not in _MANAGED_SUFFIXES:
            continue
        rel = f.relative_to(root).as_posix()
        if rel not in referenced:
            f.unlink()
    return manifest


def load_manifest(paper_dir: str | Path) -> Manifest:
    return Manifest.model_validate_json(
        (Path(paper_dir) / MANIFEST).read_text(encoding="utf-8"))


def is_stale(manifest: Manifest, doc: Document) -> bool:
    return (manifest.source_sha256 != doc.source.sha256
            or manifest.model_tag != doc.pipeline.model_tag
            or manifest.config_hash != doc.pipeline.config_hash)
