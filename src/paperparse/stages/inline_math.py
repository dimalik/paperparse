"""Stage `inline_math` (PKG-116): LaTeX for inline math ranges from cached proposals.

A no-op unless `inline_math.source == "proposal"` (then nothing in the document changes and
no diagnostic is written). Otherwise, per page, the proposal record
`<proposal_dir>/<pdf sha256>/<proposal_model>/pNNNN.json` is read from disk (the pipeline
never calls an OCR model) and its inline math items are anchored on our blocks by the
text-layer guard (`paperparse.inline_overlay`, PKG-118 D1'-D4' with the 10a-1 variants in
force and the strict content rules S0-S5 of amendment 10b). An accepted item sets `latex` on the `math` annotation with the same range, or adds
one; `Block.text` and every other field stay as they are. Accepted ranges that partly
overlap, or contain, a `cite` / `link` / `footnote_ref` / `xref` annotation are rejected
(`ann_conflict`); a range lying inside one is allowed.

The stage runs after `insights` and directly before `verify`, so no LLM stage reads its
output. Diagnostics: `inline_math_no_proposal` (info; one document-level diagnostic, no
page, and nothing else when the document has no proposal directory or no page record at
all (PKG-127); otherwise one per page without a readable record),
`inline_math_no_manifest` (warn; page records exist but `manifest.json` is missing, names
another model, or lacks `model` / `license_name` / `license_url`: nothing is accepted),
`inline_math_overlay` (info, one per document: items, accepted and every reject class).
A page record whose `model` or `revision` differs from the manifest's counts as missing.
`pipeline.inline_math` (the manifest + `n_latex`) is set iff >= 1 overlay was accepted.

Re-entry (PKG-132, full-diff review finding 4): when an annotation of the document already
has `latex` or `pipeline.inline_math` is set (e.g. `paperparse_ext.proposer.apply` on a
document parsed with the stage on), the stage writes one document-level
`inline_math_already_applied` (info) and changes nothing else. A fresh parse has neither,
so its output is unchanged.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from paperparse.context import ParseContext
from paperparse.inline_overlay import _MATH_SPANS, evaluate_page, resolve_overlaps
from paperparse.model import Block, InlineAnn, InlineMathInfo

NAME = "inline_math"

CONFLICT_KINDS = frozenset({"cite", "link", "footnote_ref", "xref"})
REJECT_CLASSES = ("context", "cross_block", "empty", "brackets", "unverifiable", "shape",
                  "skeleton", "ops", "charset", "command", "number", "negation", "order",
                  "overlap", "ann_conflict")
MANIFEST_FIELDS = ("model", "display_name", "source", "revision", "license_name",
                   "license_url", "license_sha256")
REQUIRED_MANIFEST = ("model", "license_name", "license_url")


def proposal_root(ctx: ParseContext) -> Path:
    cfg = ctx.config.inline_math
    assert ctx.doc is not None and cfg.proposal_model is not None
    return Path(cfg.proposal_dir) / ctx.doc.source.sha256 / cfg.proposal_model


def load_manifest(root: Path, model: str) -> dict[str, Any] | None:
    """The manifest when it is readable, names `model` and has the required fields."""
    try:
        m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(m, dict) or m.get("model") != model:
        return None
    for k in REQUIRED_MANIFEST:
        if not isinstance(m.get(k), str) or not m[k].strip():
            return None
    for k in MANIFEST_FIELDS:
        if m.get(k) is not None and not isinstance(m[k], str):
            return None
    return m


_ANY = object()  # load_page: no model / revision check


def load_page(root: Path, page: int, model: Any = _ANY,
              revision: Any = _ANY) -> list[dict[str, str]] | None:
    """Elements of one page record, or None when it is missing, malformed, or (when given)
    written by another model or revision than the manifest names (a manifest without a
    revision matches only records without one)."""
    try:
        rec = json.loads((root / f"p{page:04d}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or rec.get("page") != page:
        return None
    if model is not _ANY and rec.get("model") != model:
        return None
    if revision is not _ANY and rec.get("revision") != revision:
        return None
    els = rec.get("elements")
    if not isinstance(els, list):
        return None
    out = []
    for e in els:
        if not isinstance(e, dict) or not isinstance(e.get("cat"), str) \
                or not isinstance(e.get("text"), str):
            return None
        out.append({"cat": e["cat"], "text": e["text"]})
    return out


def ann_conflict(block: Block, start: int, end: int) -> bool:
    """True when [start, end) partly overlaps or contains a cite / link / footnote_ref /
    xref annotation of `block` (lying inside one is allowed)."""
    for a in block.anns:
        if a.kind not in CONFLICT_KINDS or a.end <= a.start:
            continue
        if max(start, a.start) < min(end, a.end) and not (a.start <= start and end <= a.end):
            return True
    return False


def run(ctx: ParseContext) -> None:
    cfg = ctx.config.inline_math
    if cfg.source != "proposal":
        return
    doc = ctx.doc
    assert doc is not None and cfg.proposal_model is not None
    if doc.pipeline.inline_math is not None or any(
            a.latex is not None for b in doc.blocks for a in b.anns):
        ctx.diag("info", "inline_math_already_applied",
                 "the document already carries inline LaTeX; nothing taken", stage=NAME)
        return
    root = proposal_root(ctx)
    has_pages = root.is_dir() and any(root.glob("p*.json"))
    if not has_pages:  # PKG-127: no proposal directory or no page record at all
        ctx.diag("info", "inline_math_no_proposal",
                 f"no proposals of {cfg.proposal_model!r} for this document", stage=NAME)
        return
    manifest = load_manifest(root, cfg.proposal_model)
    if manifest is None:
        ctx.diag("warn", "inline_math_no_manifest",
                 f"proposals of {cfg.proposal_model!r} have no usable manifest.json "
                 f"(model, license_name, license_url); no inline LaTeX taken", stage=NAME)
        return

    items = []
    for p in doc.pages:
        els = load_page(root, p.index, manifest["model"], manifest.get("revision"))
        if els is None:
            ctx.diag("info", "inline_math_no_proposal",
                     f"no readable proposal of {cfg.proposal_model!r} for page {p.index}",
                     stage=NAME, page=p.index)
            continue
        items += evaluate_page(doc, p.index, els, _MATH_SPANS, cfg.context_tokens)
    resolve_overlaps(items)

    counts = Counter(it.cls for it in items)
    todo: list[tuple[Block, int, int, str]] = []
    for it in sorted((it for it in items if it.cls == "accepted"),
                     key=lambda x: (x.block_id, x.start, x.end)):
        b = doc.block(it.block_id)
        if ann_conflict(b, it.start, it.end):
            it.cls = "ann_conflict"
            counts["accepted"] -= 1
            counts["ann_conflict"] += 1
            continue
        todo.append((b, it.start, it.end, it.latex))

    if todo:
        assert manifest is not None
        doc.pipeline.inline_math = InlineMathInfo(
            **{k: manifest.get(k) for k in MANIFEST_FIELDS}, n_latex=len(todo))
        new: dict[str, list[InlineAnn]] = {}
        for b, s, e, latex in todo:
            same = next((a for a in b.anns if a.kind == "math" and a.start == s and a.end == e
                         and a.latex is None), None)
            if same is not None:
                same.latex = latex
            else:
                new.setdefault(b.id, []).append(InlineAnn(start=s, end=e, kind="math",
                                                          latex=latex))
        for bid, anns in new.items():
            b = doc.block(bid)
            b.anns = [*b.anns, *anns]

    summary = {"items": len(items), "accepted": counts["accepted"],
               **{c: counts[c] for c in REJECT_CLASSES}}
    ctx.diag("info", "inline_math_overlay", json.dumps(summary, sort_keys=True), stage=NAME)
