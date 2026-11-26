"""A paper (reading flow with ids) and a table (coordinate grid + mentions) as model input."""

from __future__ import annotations

import re

from .tables import grid, label

__all__ = ["flow_blocks", "flow_text", "table_text", "TRUNCATED"]

TRUNCATED = "[truncated]"
_SKIP = {"reference_entry", "figure"}


def flow_blocks(doc: dict) -> list[dict]:
    """Reading-flow blocks in order (``order`` set, not merged away)."""
    return sorted((b for b in doc.get("blocks") or [] if b.get("order") is not None and not b.get("merged_into")),
                  key=lambda b: b["order"])


def _tables(doc: dict) -> dict:
    return {t["id"]: t for t in doc.get("tables") or []}


def _block_text(b: dict, tables: dict) -> str | None:
    role, md = b.get("role"), b.get("md") or ""
    if role in _SKIP:
        return None
    if role == "title":
        return f"# {md}"
    if role == "heading":
        return f"## {md}"
    if role == "table_body":
        t = tables.get(b["id"])
        body = (t.get("md") if t else None) or md
        return f"[t:{b['id']}]\n{body}"
    if not md.strip():
        return None
    return f"[b:{b['id']}] {md}"


def flow_text(doc: dict, max_chars: int | None = None) -> str:
    tables = _tables(doc)
    parts = [p for b in flow_blocks(doc) if (p := _block_text(b, tables)) is not None]
    text = "\n\n".join(parts)
    if max_chars is None or len(text) <= max_chars:
        return text
    while parts and len("\n\n".join(parts + [TRUNCATED])) > max_chars:
        parts.pop()
    return "\n\n".join(parts + [TRUNCATED])


def table_text(doc: dict, table_id: str) -> str:
    t = _tables(doc).get(table_id)
    if t is None:
        raise KeyError(table_id)
    by = {b["id"]: b for b in doc.get("blocks") or []}
    lines = []
    cap = by.get(t.get("caption_id") or "")
    if cap is not None:
        lines.append(f"[b:{cap['id']}] {cap.get('md') or ''}")
    for r, row in enumerate(grid(t)):
        lines.append(" | ".join([f"r{r}"] + [f"c{c}: {cell}" for c, cell in enumerate(row)]))
    lab = label(cap.get("md") if cap else None)
    if lab:
        pat = re.compile(re.escape(lab) + r"(?!\d)")
        for b in flow_blocks(doc):
            if b.get("role") in ("paragraph", "list_item") and pat.search(b.get("md") or ""):
                lines.append(f"[b:{b['id']}] {b['md']}")
    return "\n".join(lines)
