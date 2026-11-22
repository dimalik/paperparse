"""Stage `figures`: Figure objects from the VLM's floats (DESIGN §23.1, §20 P11).

Every figure is assembled from what stage `page_layout` left in `ctx.regions` (which
caption blocks, which content blocks, panel labels, a rough box) plus the exact
text-layer text of the caption blocks. Nothing here is geometric: no image or drawing
clustering, no box fusion, no IoU; the rough VLM box is copied as metadata only.

Per page, in region order:

1. each `figure` region -> one Figure. Its caption blocks are the region's caption ids
   whose role is `figure_caption` (a caption block serves at most one figure, first come
   first served); `label`/`number` come from the caption text (`caption_label`), else
   from the region's label (itself derived from caption text by stage 4). Content blocks
   that still have a flow role become `figure_text` (`role_source="merged"`, old role in
   `role_alt`) and leave `ctx.page_order` -- unless the role policy or a protected rule
   role (P7) keeps them in the flow, in which case they are not figure text either.
2. each `figure_caption` block no region used -> a Figure with that caption only.
3. a region with neither caption block, label nor content is dropped (`float_dropped`).
4. a second figure with the same label on the same page is merged into the first
   (`figure_duplicate_label`).

Ids are `fig-01`, `fig-02`, ... in (page, order of appearance).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from paperparse.context import ParseContext
from paperparse.layout.regions import Region
from paperparse.layout.rules import caption_kind
from paperparse.model import FLOW_ROLES, BBox, Block, Figure, Panel
from paperparse.stages.page_layout import PROTECTED_ROLES

__all__ = ["NAME", "caption_label", "run"]

NAME = "figures"

ZERO_BOX: BBox = (0.0, 0.0, 0.0, 0.0)


def caption_label(text: str) -> tuple[str, str] | None:
    """(label, number) when `text` starts with a caption label, e.g. ("Figure 3", "3").

    Uses the one caption recognizer (`layout.rules.caption_kind`); "Fig." is
    normalized to "Figure" in the label.
    """
    ck = caption_kind(text)
    if ck is None:
        return None
    return ck[1], ck[2]


def _label_number(label: str | None) -> tuple[str | None, str | None]:
    """(label, number) of a bare label such as "Figure 3" (a region label)."""
    if not label:
        return None, None
    parsed = caption_label(label.strip() + ":")
    if parsed is None:
        return label, None
    return parsed


@dataclass
class _Draft:
    page: int
    label: str | None
    number: str | None
    caption_block_ids: list[str]
    caption_text: str
    text_block_ids: list[str] = field(default_factory=list)
    panels: list[str] = field(default_factory=list)
    bbox: BBox = ZERO_BOX
    from_vlm: bool = False  # came from a region with content or panels


def _may_convert(ctx: ParseContext, b: Block) -> bool:
    """True where the role policy lets float content replace the flow role of `b`.

    Mirrors stage 4's gate on float content (decision Q5 of PKG-18): a protected rule
    role (P7) is never replaced; under `hybrid` only rule confidences below
    `page_layout.hybrid_conf`, under `rules` only `unknown`. A role the VLM already set
    (`role_source == "vlm"`) passed that gate in stage 4.
    """
    if b.role_source == "vlm":
        return True
    role, conf = b.role, b.role_conf
    cfg = ctx.config
    if role in PROTECTED_ROLES and conf is not None and conf >= cfg.page_layout.protect_conf:
        return False
    if role == "unknown" or conf is None:
        return True
    if cfg.role_policy == "vlm":
        return True
    if cfg.role_policy == "hybrid":
        return conf < cfg.page_layout.hybrid_conf
    return False


def _from_region(ctx: ParseContext, r: Region, used_captions: set[str],
                 used_content: set[str]) -> _Draft:
    doc = ctx.doc
    assert doc is not None
    caps: list[str] = []
    for cid in r.caption_ids:
        if cid in used_captions or doc.block(cid).role != "figure_caption":
            continue
        used_captions.add(cid)
        caps.append(cid)
    caption_text = " ".join(doc.block(c).text for c in caps)
    parsed = caption_label(caption_text) if caps else None
    label, number = parsed if parsed is not None else _label_number(r.label)

    content: list[str] = []
    for cid in r.content_ids:
        if cid in used_content or cid in caps:
            continue
        b = doc.block(cid)
        if b.role in FLOW_ROLES:
            if not _may_convert(ctx, b):
                continue  # the block stays in the flow, so it is not figure text
            b.role_alt = b.role
            b.role = "figure_text"
            b.role_source = "merged"
            b.level = None
            order = ctx.page_order.get(b.page)
            if order is not None and cid in order:
                order.remove(cid)
        used_content.add(cid)
        content.append(cid)

    return _Draft(page=r.page, label=label, number=number, caption_block_ids=caps,
                  caption_text=caption_text, text_block_ids=content,
                  panels=list(r.panels),
                  bbox=r.bbox_vlm if r.bbox_vlm is not None else ZERO_BOX,
                  from_vlm=bool(r.content_ids or r.panels))


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    used_captions: set[str] = set()
    used_content: set[str] = set()
    per_page: dict[int, list[_Draft]] = {}

    # 1 + 3: figure regions
    for page in sorted(ctx.regions):
        for r in ctx.regions[page]:
            if r.kind != "figure":
                continue
            d = _from_region(ctx, r, used_captions, used_content)
            if not d.caption_block_ids and d.label is None and not d.text_block_ids:
                ctx.diag("info", "float_dropped",
                         "figure float with no caption block, label or content dropped",
                         stage=NAME, page=r.page)
                continue
            per_page.setdefault(d.page, []).append(d)

    # 2: figure captions no region claimed (block order)
    for b in doc.blocks:
        if b.role != "figure_caption" or b.id in used_captions:
            continue
        used_captions.add(b.id)
        parsed = caption_label(b.text)
        label, number = parsed if parsed is not None else (None, None)
        per_page.setdefault(b.page, []).append(
            _Draft(page=b.page, label=label, number=number, caption_block_ids=[b.id],
                   caption_text=b.text))

    # 4: duplicate labels on one page; ids in (page, order of appearance)
    figures: list[Figure] = []
    any_vlm = False
    for page in sorted(per_page):
        kept: list[_Draft] = []
        by_label: dict[str, _Draft] = {}
        for d in per_page[page]:
            first = by_label.get(d.label) if d.label is not None else None
            if first is not None:
                first.text_block_ids.extend(i for i in d.text_block_ids
                                            if i not in first.text_block_ids)
                first.from_vlm = first.from_vlm or d.from_vlm
                ctx.diag("info", "figure_duplicate_label",
                         f"second figure labelled {d.label!r} on this page merged into "
                         f"the first", stage=NAME, page=page)
                continue
            if d.label is not None:
                by_label[d.label] = d
            kept.append(d)
        for d in kept:
            any_vlm = any_vlm or d.from_vlm
            figures.append(Figure(
                id=f"fig-{len(figures) + 1:02d}", label=d.label, number=d.number,
                page=d.page, bbox=d.bbox, bbox_source="vlm",
                caption_block_ids=d.caption_block_ids, caption_text=d.caption_text,
                text_block_ids=d.text_block_ids,
                panels=[Panel(label=p, bbox=ZERO_BOX) for p in d.panels]))

    doc.figures = figures
    ctx.stage_methods[NAME] = "vlm" if any_vlm else "rules"
