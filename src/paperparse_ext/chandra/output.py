"""Write ``<stem>.md`` (reading-order Markdown) and ``<stem>.json`` (blocks + flags)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pymupdf as fitz

from .assemble import Assembled, Block
from .ocr import _RENDER_LOCK

__all__ = ["to_markdown", "to_json", "save_figures", "SCHEMA"]

SCHEMA = "paperparse-chandra/1"


def save_figures(asm: Assembled, pdf: Path, outdir: Path, dpi: int = 150) -> None:
    figs = [b for b in asm.flow if b.role == "figure"]
    if not figs:
        return
    fdir = outdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    with _RENDER_LOCK, fitz.open(pdf) as d:
        for b in figs:
            r = fitz.Rect(*b.bbox) & d[b.page].rect
            if r.is_empty or r.width < 4 or r.height < 4:
                continue
            name = f"{b.id}.png"
            d[b.page].get_pixmap(dpi=dpi, clip=r, alpha=False).save(fdir / name)
            b.image = f"figures/{name}"


def _block_md(b: Block) -> str:
    r = b.role
    if r == "title":
        return f"# {b.md}"
    if r == "heading":
        return "#" * (b.level or 2) + " " + b.md
    if r == "figure":
        cap = "Figure"
        parts = [f"![{cap}]({b.image})" if b.image else f"<!-- figure p.{b.page + 1} -->"]
        if b.subcaptions:
            parts.append("  \n".join(b.subcaptions))
        return "\n\n".join(parts)
    if r == "reference_entry":
        return "\n".join(f"- {_one_line(e)}" for e in b.items)
    return b.md


def _one_line(s: str) -> str:
    s = re.sub(r"\s*\n\s*", " ", s).strip()
    return re.sub(r"^(<sup>[^<]{1,4}</sup>|[*†‡§¶])(?=\S)", r"\1 ", s)


def to_markdown(asm: Assembled) -> str:
    parts: list[str] = []
    for b in asm.flow:
        s = _block_md(b).strip()
        if s:
            parts.append(s)
    if asm.footnotes:
        parts.append("## Footnotes")
        parts.append("\n".join(f"- {_one_line(b.note or b.md)}" for b in asm.footnotes if (b.note or b.md).strip()))
    return "\n\n".join(parts).strip() + "\n"


def _bjson(b: Block, order: int | None) -> dict:
    d = {"id": b.id, "page": b.page, "bbox": [round(x, 2) for x in b.bbox], "label": b.label,
         "role": b.role, "order": order, "text": b.text, "md": b.md, "html": b.html, "flags": b.flags}
    if b.level is not None:
        d["level"] = b.level
    if b.number:
        d["number"] = b.number
    if b.latex is not None:
        d["latex"] = b.latex
    if b.check is not None:
        d["check"] = {"score": b.check.score, "fold_score": b.check.fold_score, "flags": b.check.flags}
        if b.check.repairs:
            d["check"]["repairs"] = b.check.repairs
    for k in ("spans", "subcaptions", "items"):
        v = getattr(b, k)
        if v:
            d[k] = v
    for k in ("caption_id", "float_id", "image", "escalation"):
        v = getattr(b, k)
        if v:
            d[k] = v
    if b.alt:
        d["alt"] = b.alt
    if b.note and b.note.startswith("merged_into:"):
        d["merged_into"] = b.note.split(":", 1)[1]
    return d


def to_json(asm: Assembled, source: dict, pipeline: dict) -> dict:
    order = {b.id: i for i, b in enumerate(asm.flow)}
    blocks = [_bjson(b, order.get(b.id)) for b in asm.all_blocks()]
    flow = asm.flow
    sections = [{"id": f"s{i:03d}", "block_id": b.id, "title": b.text, "level": b.level or 1,
                 "number": b.number, "page": b.page}
                for i, b in enumerate(x for x in flow if x.role in ("title", "heading"))]
    tables = [{"id": b.id, "page": b.page, "bbox": b.bbox, "caption_id": b.caption_id, "md": b.md,
               "html": b.html} for b in flow if b.role == "table_body"]
    figures = [{"id": b.id, "page": b.page, "bbox": b.bbox, "caption_id": b.caption_id, "image": b.image,
                "alt": b.alt, "subcaptions": b.subcaptions} for b in flow if b.role == "figure"]
    equations = [{"id": b.id, "page": b.page, "bbox": b.bbox, "latex": b.latex}
                 for b in flow if b.role == "equation"]
    footnotes = [{"id": b.id, "page": b.page, "bbox": b.bbox, "text": b.note or b.md} for b in asm.footnotes]
    furniture = [{"id": b.id, "page": b.page, "bbox": b.bbox, "role": b.role, "text": b.text}
                 for b in asm.furniture]
    fl = Counter(f for b in asm.all_blocks() for f in b.flags)
    return {"schema": SCHEMA, "source": source, "pipeline": pipeline, "pages": asm.pages,
            "blocks": blocks, "sections": sections, "tables": tables, "figures": figures,
            "equations": equations, "footnotes": footnotes, "references": asm.references,
            "furniture": furniture, "repairs": asm.repairs, "demoted_headings": asm.demoted,
            "joins": asm.joins, "flag_counts": dict(fl)}


def write(asm: Assembled, outdir: Path, stem: str, source: dict, pipeline: dict) -> tuple[Path, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    md = outdir / f"{stem}.md"
    js = outdir / f"{stem}.json"
    md.write_text(to_markdown(asm))
    js.write_text(json.dumps(to_json(asm, source, pipeline), ensure_ascii=False, indent=1))
    return md, js
