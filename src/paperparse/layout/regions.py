"""Figure/table regions (DESIGN §6.5, §15.2) — reduced to trivial hints.

`Region` is the contract type of `ParseContext.regions`.  Figures and tables come
entirely from the VLM page-layout stage (DESIGN §20 P11): there is NO geometry-based
candidate detection (no drawing clusters, rule lines or image fusion).

The only hints the rule stage provides are:

* `caption_hints(doc)` — blocks whose text starts with a caption label
  (`layout.rules.caption_kind`), with kind, label, page and position;
* `image_counts(atoms)` — the number of embedded images placed on each page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from paperparse.model import BBox, Document
from paperparse.pdf.atoms import DocAtoms

__all__ = ["Region", "CaptionHint", "caption_hints", "image_counts"]


@dataclass
class Region:
    kind: Literal["figure", "table", "algorithm"]
    label: str | None
    page: int
    bbox_vlm: BBox | None
    caption_ids: list[str]
    content_ids: list[str]
    candidate_ids: list[str] = field(default_factory=list)
    panels: list[str] = field(default_factory=list)


@dataclass
class CaptionHint:
    block_id: str
    page: int
    kind: Literal["figure", "table", "algorithm"]
    label: str          # "Figure 3", "Table A.1"
    number: str
    bbox: BBox


def caption_hints(doc: Document) -> dict[int, list[CaptionHint]]:
    """Caption-regex blocks per page (top-down), whatever role they were given."""
    from paperparse.layout.rules import caption_kind  # local: rules imports this module

    out: dict[int, list[CaptionHint]] = {}
    for b in doc.blocks:
        ck = caption_kind(b.text)
        if ck is None:
            continue
        kind, label, number = ck
        out.setdefault(b.page, []).append(
            CaptionHint(block_id=b.id, page=b.page, kind=kind,  # type: ignore[arg-type]
                        label=label, number=number, bbox=b.bbox))
    for hints in out.values():
        hints.sort(key=lambda h: (h.bbox[1], h.bbox[0]))
    return out


def image_counts(atoms: DocAtoms) -> dict[int, int]:
    """Number of embedded image placements on each page (0 when none)."""
    return {p.index: len(p.images) for p in atoms.pages}
