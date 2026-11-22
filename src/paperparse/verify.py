"""Verification invariants and the quality summary (DESIGN §12, addendum §23.4).

`verify` only reports: it never repairs a Document. The one thing it writes is
`block.provenance.verified`, which is set per block object to whether the block
passes I1 and I2 (False for every block when the document is not bound to the PDF).

Codes (severity): `source_mismatch` (error; on a sha or page-count mismatch it is the
only diagnostic), `text_mismatch` (error, I1), `line_unassigned` / `line_duplicated`
(error, I2), `table_cell_ungrounded` (error, I3′), `order_invalid` / `order_missing`
(error, I4), `continuation_invalid` (error), `bbox_out_of_page` (warn, I5),
`duplicate_id` / `dangling_id` / `wrong_target_type` (error, I6), `span_mismatch`
(error, I7), `generated_text_unlabelled` (error, I8), `derived_text_mismatch`
(error, I9), `equation_group_inconsistent` (error, records of one display),
`inline_latex_mismatch` (error, PKG-116: an annotation with `latex` that is not a `math`
annotation or fails the text-layer guard, strict rules S0-S5 of amendment 10b included,
against its owner's `text[start:end]`),
`inline_math_unattributed` (error, PKG-116: `latex` annotations without a
`pipeline.inline_math` naming the model and its licence).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any, Literal

from paperparse import textnorm
from paperparse.inline_overlay import guard as _inline_guard
from paperparse.model import (
    FLOAT_ROLES,
    FLOW_ROLES,
    FURNITURE_ROLES,
    BBox,
    Block,
    Claim,
    Diagnostic,
    Document,
    InlineAnn,
    inline_math_attributed,
)
from paperparse.pdf.atoms import DocAtoms, Word

__all__ = ["verify", "quality_summary", "BBOX_TOL", "PAGE_SIZE_TOL", "STAGE"]

STAGE = "verify"
BBOX_TOL = 1.0  # points a bbox may stick out of its page before I5 warns
PAGE_SIZE_TOL = 0.5  # points a page size may differ from the atoms' page size
FOOTNOTE_MARKER_MAX = 8  # squash chars a footnote's text may drop in front (the marker)

Severity = Literal["info", "warn", "error"]

# Ann kinds whose `target` is a document id (I6), with the expected collection.
_ANN_TARGET = {"cite": "references", "footnote_ref": "footnotes", "xref": None}
_XREF_KIND = {"figure": "figures", "table": "tables", "equation": "equations",
              "section": "sections", "footnote": "footnotes", "other": None}
_COLLECTIONS = ("blocks", "sections", "tables", "figures", "equations", "footnotes",
                "references", "citations")
_REF_FIELDS = ("authors", "title", "venue", "year", "volume", "pages", "doi",
               "arxiv_id", "url")


class _Out:
    """Diagnostic collector."""

    def __init__(self) -> None:
        self.items: list[Diagnostic] = []

    def add(self, severity: Severity, code: str, message: str, *,
            page: int | None = None, block_id: str | None = None) -> None:
        self.items.append(Diagnostic(severity=severity, code=code, stage=STAGE,
                                     message=message, page=page, block_id=block_id))


def _block_map(doc: Document) -> dict[str, Block]:
    """Block id -> first block with that id."""
    m: dict[str, Block] = {}
    for b in doc.blocks:
        m.setdefault(b.id, b)
    return m


# ---------------------------------------------------------------- source binding

def _check_source(doc: Document, atoms: DocAtoms, out: _Out) -> bool:
    """Source binding; False when the sha or the page count differ (stop verifying)."""
    src = doc.source
    if src.sha256 != atoms.sha256:
        out.add("error", "source_mismatch",
                f"source.sha256 {src.sha256[:12]}… != PDF sha256 {atoms.sha256[:12]}…")
        return False
    if not src.n_pages == len(atoms.pages) == len(doc.pages):
        out.add("error", "source_mismatch",
                f"page counts differ: source.n_pages={src.n_pages}, "
                f"PDF pages={len(atoms.pages)}, document pages={len(doc.pages)}")
        return False
    for dp, ap in zip(doc.pages, atoms.pages):
        if (dp.index != ap.index or abs(dp.width - ap.width) > PAGE_SIZE_TOL
                or abs(dp.height - ap.height) > PAGE_SIZE_TOL):
            out.add("error", "source_mismatch",
                    f"page {dp.index}: {dp.width:.2f} x {dp.height:.2f} != PDF page "
                    f"{ap.index} {ap.width:.2f} x {ap.height:.2f}", page=dp.index)
    return True


# ---------------------------------------------------------------- I1 / I2

def _check_block_text(b: Block, atoms_lines: dict[str, Any], lexicon: set[str],
                      out: _Out) -> bool:
    """I1 for one block; True when it passes."""
    problems: list[str] = []
    if len(b.line_ids) != len(b.raw_lines):
        problems.append(f"{len(b.line_ids)} line_ids vs {len(b.raw_lines)} raw_lines")
    for lid, raw in zip(b.line_ids, b.raw_lines):
        ln = atoms_lines.get(lid)
        if ln is None:
            problems.append(f"line {lid} is not in the text layer")
        elif ln.text != raw:
            problems.append(f"raw line {lid} differs from the text layer")
    jr = textnorm.join_lines(b.raw_lines, lexicon)
    if jr.text != b.text:
        problems.append("text does not equal join_lines(raw_lines)")
    else:
        if jr.line_starts != b.line_starts:
            problems.append("line_starts do not match join_lines(raw_lines)")
        if jr.dehyph != b.dehyph:
            problems.append("dehyph does not match join_lines(raw_lines)")
    for p in problems:
        out.add("error", "text_mismatch", f"block {b.id}: {p}", page=b.page, block_id=b.id)
    return not problems


def _check_lines(doc: Document, atoms: DocAtoms, out: _Out) -> set[int]:
    """I2; returns the positions (in `doc.blocks`) of blocks holding a duplicated line."""
    owners: dict[str, list[int]] = {}
    for i, b in enumerate(doc.blocks):
        for lid in b.line_ids:
            owners.setdefault(lid, []).append(i)
    bad_blocks: set[int] = set()
    for p in atoms.pages:
        for ln in p.lines:
            bs = owners.get(ln.id)
            if not bs:
                out.add("error", "line_unassigned",
                        f"text-layer line {ln.id} ({ln.text[:40]!r}) is in no block",
                        page=p.index)
            elif len(bs) > 1:
                ids = [doc.blocks[i].id for i in bs]
                bad_blocks.update(bs)
                out.add("error", "line_duplicated",
                        f"text-layer line {ln.id} is in {len(bs)} blocks: {', '.join(ids)}",
                        page=p.index, block_id=ids[0])
    return bad_blocks


# ---------------------------------------------------------------- I3′

def _cell_words_text(words: list[Word], line_rank: dict[str, int],
                     lexicon: set[str]) -> str:
    by_line: dict[str, list[Word]] = {}
    for w in words:
        by_line.setdefault(w.line_id, []).append(w)
    lines = sorted(by_line, key=lambda lid: line_rank.get(lid, 1 << 30))
    texts = [" ".join(w.text for w in sorted(by_line[lid], key=lambda w: w.char_start))
             for lid in lines]
    return textnorm.join_lines(texts, lexicon).text


def _check_tables(doc: Document, word_index: dict[str, tuple[Word, int]],
                  line_rank: dict[str, int], lexicon: set[str], out: _Out) -> None:
    """I3′: grounded cells are the line-aware join of their words (words may be reused)."""
    for t in doc.tables:
        for cell in t.cells:
            if not cell.grounded:
                continue
            where = f"table {t.id} cell [{cell.r},{cell.c}]"
            if not cell.word_ids:
                out.add("error", "table_cell_ungrounded",
                        f"{where}: grounded but has no word_ids", page=t.page)
                continue
            missing = [w for w in cell.word_ids if w not in word_index]
            if missing:
                out.add("error", "table_cell_ungrounded",
                        f"{where}: unknown word ids {missing[:5]}", page=t.page)
                continue
            off_page = [w for w in cell.word_ids if word_index[w][1] != t.page]
            if off_page:
                out.add("error", "table_cell_ungrounded",
                        f"{where}: words {off_page[:5]} are not on page {t.page}",
                        page=t.page)
                continue
            expect = _cell_words_text([word_index[w][0] for w in cell.word_ids],
                                      line_rank, lexicon)
            if expect != cell.text:
                out.add("error", "table_cell_ungrounded",
                        f"{where}: text {cell.text[:40]!r} != words {expect[:40]!r}",
                        page=t.page)


# ---------------------------------------------------------------- I4

def _check_order(doc: Document, out: _Out) -> None:
    for b in doc.blocks:
        if b.order is None and b.role in FLOW_ROLES:
            out.add("error", "order_missing",
                    f"block {b.id} has flow role {b.role} but no order",
                    page=b.page, block_id=b.id)
    ordered = [b for b in doc.blocks if b.order is not None]
    for b in ordered:
        if b.role in FURNITURE_ROLES or b.role in FLOAT_ROLES:
            out.add("error", "order_invalid",
                    f"block {b.id} has role {b.role} but order {b.order}",
                    page=b.page, block_id=b.id)
    counts = Counter(b.order for b in ordered)
    n = len(ordered)
    dups = sorted(o for o, c in counts.items() if c > 1)  # type: ignore[type-var]
    if dups:
        out.add("error", "order_invalid", f"duplicated order values: {dups[:10]}")
    bad = sorted(o for o in counts if not 0 <= o < n)  # type: ignore[operator, type-var]
    if bad:
        out.add("error", "order_invalid", f"order values outside 0..{n - 1}: {bad[:10]}")


def _check_continuations(doc: Document, out: _Out) -> None:
    """`continues_to` forms disjoint, acyclic, role-preserving, order-increasing chains."""
    id_count = Counter(b.id for b in doc.blocks)
    by_id = {b.id: b for b in doc.blocks if id_count[b.id] == 1}
    succ: dict[str, str] = {}
    preds: dict[str, list[str]] = {}
    for b in doc.blocks:
        if b.continues_to is None or b.id not in by_id:
            continue
        t = by_id.get(b.continues_to)
        if t is None:
            continue  # dangling / wrong type / ambiguous: reported by I6
        succ[b.id] = t.id
        preds.setdefault(t.id, []).append(b.id)
        if t.role != b.role:
            out.add("error", "continuation_invalid",
                    f"block {b.id} ({b.role}) continues to {t.id} ({t.role})",
                    page=b.page, block_id=b.id)
        if b.order is not None and t.order is not None and t.order <= b.order:
            out.add("error", "continuation_invalid",
                    f"block {b.id} (order {b.order}) continues to {t.id} "
                    f"(order {t.order}, not later)", page=b.page, block_id=b.id)
    for tid, ps in preds.items():
        if len(ps) > 1:
            t = by_id[tid]
            out.add("error", "continuation_invalid",
                    f"block {tid} has {len(ps)} predecessors: {', '.join(ps)}",
                    page=t.page, block_id=tid)
    state: dict[str, int] = {}  # 1 = on the current path, 2 = done
    for start in succ:
        if start in state:
            continue
        path: list[str] = []
        cur: str | None = start
        while cur is not None and cur not in state:
            state[cur] = 1
            path.append(cur)
            cur = succ.get(cur)
        if cur is not None and state[cur] == 1:
            cyc = path[path.index(cur):]
            out.add("error", "continuation_invalid",
                    f"continuation cycle: {' -> '.join(cyc + [cur])}",
                    page=by_id[cur].page, block_id=cur)
        for x in path:
            state[x] = 2


# ---------------------------------------------------------------- I5

def _check_bboxes(doc: Document, out: _Out) -> None:
    sizes = {p.index: (p.width, p.height) for p in doc.pages}

    def chk(what: str, page: int, bbox: BBox | None, block_id: str | None = None) -> None:
        if bbox is None:
            return
        size = sizes.get(page)
        if size is None:
            out.add("warn", "bbox_out_of_page", f"{what}: page {page} does not exist",
                    page=page, block_id=block_id)
            return
        w, h = size
        x0, y0, x1, y1 = bbox
        # Explicit comparisons (a NaN fails every `<=`): the box must be finite and
        # ordered, stick out of the page by at most BBOX_TOL, and not lie entirely
        # outside it (e.g. x0 > page width, even within the tolerance band).
        inside = (
            -BBOX_TOL <= x0 <= x1 <= w + BBOX_TOL
            and -BBOX_TOL <= y0 <= y1 <= h + BBOX_TOL
            and x0 <= w and y0 <= h and x1 >= 0 and y1 >= 0
        )
        if not inside:
            out.add("warn", "bbox_out_of_page",
                    f"{what}: bbox {tuple(round(v, 2) for v in bbox)} outside page "
                    f"{page} ({w:.2f} x {h:.2f})", page=page, block_id=block_id)

    for b in doc.blocks:
        chk(f"block {b.id}", b.page, b.bbox, b.id)
    for t in doc.tables:
        chk(f"table {t.id}", t.page, t.bbox)
        for c in t.cells:
            chk(f"table {t.id} cell [{c.r},{c.c}]", t.page, c.bbox)
    for f in doc.figures:
        chk(f"figure {f.id}", f.page, f.bbox)
        for pn in f.panels:
            chk(f"figure {f.id} panel {pn.label}", f.page, pn.bbox)
    for e in doc.equations:
        chk(f"equation {e.id}", e.page, e.bbox, e.block_id)
    for lk in doc.links:
        chk(f"link {lk.url[:40]}", lk.page, lk.bbox, lk.block_id)


# ---------------------------------------------------------------- I6

def _collection_ids(doc: Document) -> dict[str, list[str]]:
    return {name: [x.id for x in getattr(doc, name)] for name in _COLLECTIONS}


# (where, referenced id, expected collection or None for "any collection")
_Ref = tuple[str, str, str | None]


def _id_refs(doc: Document) -> Iterator[_Ref]:
    """Every id-valued field of the Document (DESIGN §3) with its expected collection."""
    for s in doc.sections:
        for bid in s.block_ids:
            yield f"section {s.id}.block_ids", bid, "blocks"
        for cid in s.children:
            yield f"section {s.id}.children", cid, "sections"
        if s.parent is not None:
            yield f"section {s.id}.parent", s.parent, "sections"
        if s.heading_block_id is not None:
            yield f"section {s.id}.heading_block_id", s.heading_block_id, "blocks"
        for bid in s.heading_block_ids:
            yield f"section {s.id}.heading_block_ids", bid, "blocks"
    for t in doc.tables:
        for bid in t.caption_block_ids:
            yield f"table {t.id}.caption_block_ids", bid, "blocks"
        for bid in t.body_block_ids:
            yield f"table {t.id}.body_block_ids", bid, "blocks"
        for c in t.cells:
            yield from _ann_refs(f"table {t.id} cell [{c.r},{c.c}]", c.anns)
    for f in doc.figures:
        for bid in f.caption_block_ids:
            yield f"figure {f.id}.caption_block_ids", bid, "blocks"
        for bid in f.text_block_ids:
            yield f"figure {f.id}.text_block_ids", bid, "blocks"
    for e in doc.equations:
        yield f"equation {e.id}.block_id", e.block_id, "blocks"
    for fn in doc.footnotes:
        for bid in fn.block_ids:
            yield f"footnote {fn.id}.block_ids", bid, "blocks"
        for site in fn.ref_sites:
            yield f"footnote {fn.id}.ref_sites", site.block_id, "blocks"
    for r in doc.references:
        for bid in r.block_ids:
            yield f"reference {r.id}.block_ids", bid, "blocks"
    for cm in doc.citations:
        yield f"citation {cm.id}.block_id", cm.block_id, "blocks"
        for rid in cm.ref_ids:
            yield f"citation {cm.id}.ref_ids", rid, "references"
    for i, x in enumerate(doc.xrefs):
        yield f"xref #{i}.block_id", x.block_id, "blocks"
        if x.target_id is not None:
            yield (f"xref #{i}.target_id ({x.target_kind})", x.target_id,
                   _XREF_KIND[x.target_kind])
    for i, lk in enumerate(doc.links):
        if lk.block_id is not None:
            yield f"link #{i}.block_id", lk.block_id, "blocks"
    for i, rs in enumerate(doc.resources):
        for bid in rs.block_ids:
            yield f"resource #{i}.block_ids", bid, "blocks"
    md = doc.metadata
    for bid in md.title_block_ids:
        yield "metadata.title_block_ids", bid, "blocks"
    for bid in md.abstract_block_ids:
        yield "metadata.abstract_block_ids", bid, "blocks"
    for i, a in enumerate(md.authors):
        for fld, (bid, _, _) in a.spans.items():
            yield f"author #{i}.spans[{fld}]", bid, "blocks"
    for where, ev in _evidence(doc):
        if ev.block_id is not None:
            yield f"{where}.block_id", ev.block_id, "blocks"
        if ev.table_id is not None:
            yield f"{where}.table_id", ev.table_id, "tables"
    for b in doc.blocks:
        if b.continues_to is not None:
            yield f"block {b.id}.continues_to", b.continues_to, "blocks"
        if b.section_id is not None:
            yield f"block {b.id}.section_id", b.section_id, "sections"
        if b.float_anchor is not None:
            yield f"block {b.id}.float_anchor", b.float_anchor, "blocks"
        yield from _ann_refs(f"block {b.id}", b.anns)


def _ann_refs(where: str, anns: Iterable[InlineAnn]) -> Iterator[_Ref]:
    for a in anns:
        if a.kind in _ANN_TARGET and a.target is not None:
            yield f"{where} ann {a.kind}@{a.start}", a.target, _ANN_TARGET[a.kind]


def _check_ids(doc: Document, out: _Out) -> None:
    colls = _collection_ids(doc)
    where_is: dict[str, list[str]] = {}
    for name, ids in colls.items():
        for x in ids:
            where_is.setdefault(x, []).append(name)
    for x, names in where_is.items():
        if len(names) > 1:
            out.add("error", "duplicate_id",
                    f"id {x!r} is used {len(names)} times ({', '.join(names)})")
    sets = {name: set(ids) for name, ids in colls.items()}
    for where, ref, expected in _id_refs(doc):
        if ref not in where_is:
            out.add("error", "dangling_id", f"{where} -> {ref!r} does not resolve")
        elif expected is not None and ref not in sets[expected]:
            out.add("error", "wrong_target_type",
                    f"{where} -> {ref!r} is not in {expected} "
                    f"(found in {', '.join(sorted(set(where_is[ref])))})")


def _check_equation_groups(doc: Document, out: _Out) -> None:
    """Records of one display (`group_id`, PKG-66): same block, page, bbox and glyphs,
    the first carries the display id, and they are consecutive in `doc.equations`."""
    idx: dict[str, list[int]] = {}
    for i, e in enumerate(doc.equations):
        if e.group_id is not None:
            idx.setdefault(e.group_id, []).append(i)
    for gid, pos in idx.items():
        recs = [doc.equations[i] for i in pos]
        first = recs[0]
        probs = []
        if first.id != gid:
            probs.append(f"first record is {first.id}")
        if pos != list(range(pos[0], pos[0] + len(pos))):
            probs.append("records not consecutive")
        for f in ("block_id", "page", "bbox", "glyphs"):
            if any(getattr(r, f) != getattr(first, f) for r in recs[1:]):
                probs.append(f"{f} differs")
        if probs:
            out.add("error", "equation_group_inconsistent",
                    f"equation group {gid!r}: {'; '.join(probs)}", page=first.page,
                    block_id=first.block_id)


# ---------------------------------------------------------------- I7

def _claims(doc: Document) -> Iterator[tuple[str, Claim]]:
    ins = doc.insights
    if ins is None:
        return
    if ins.tldr is not None:
        yield "insights.tldr", ins.tldr
    if ins.problem is not None:
        yield "insights.problem", ins.problem
    for name in ("contributions", "methods", "results", "limitations"):
        for i, c in enumerate(getattr(ins, name)):
            yield f"insights.{name}[{i}]", c


def _evidence(doc: Document) -> Iterator[tuple[str, Any]]:
    for where, c in _claims(doc):
        for j, ev in enumerate(c.evidence):
            yield f"{where}.evidence[{j}]", ev


def _in_bounds(start: int | None, end: int | None, n: int) -> bool:
    return start is not None and end is not None and 0 <= start <= end <= n


def _check_spans(doc: Document, out: _Out) -> None:
    blocks = _block_map(doc)

    def bad(msg: str, block_id: str | None = None, page: int | None = None) -> None:
        out.add("error", "span_mismatch", msg, page=page, block_id=block_id)

    def slice_check(what: str, block_id: str, start: int | None, end: int | None,
                    text: str | None) -> None:
        b = blocks.get(block_id)
        if b is None:
            return  # reported by I6
        if not _in_bounds(start, end, len(b.text)):
            bad(f"{what}: span ({start}, {end}) outside block text "
                f"(len {len(b.text)})", block_id, b.page)
        elif text is not None and b.text[start:end] != text:
            bad(f"{what}: text {text[:40]!r} != block text "
                f"{b.text[start:end][:40]!r}", block_id, b.page)

    for cm in doc.citations:
        slice_check(f"citation {cm.id}", cm.block_id, cm.start, cm.end, cm.text)
    for i, x in enumerate(doc.xrefs):
        slice_check(f"xref #{i}", x.block_id, x.start, x.end, x.text)
    for i, lk in enumerate(doc.links):
        if lk.block_id is not None:
            if lk.start is None and lk.end is None:
                continue
            slice_check(f"link #{i}", lk.block_id, lk.start, lk.end, None)
    for fn in doc.footnotes:
        for site in fn.ref_sites:
            slice_check(f"footnote {fn.id} site", site.block_id, site.start, site.end,
                        None)
    for b in doc.blocks:
        for a in b.anns:
            if not _in_bounds(a.start, a.end, len(b.text)):
                bad(f"block {b.id} ann {a.kind}: span ({a.start}, {a.end}) outside text",
                    b.id, b.page)
    for t in doc.tables:
        for c in t.cells:
            for a in c.anns:
                if not _in_bounds(a.start, a.end, len(c.text)):
                    bad(f"table {t.id} cell [{c.r},{c.c}] ann {a.kind}: span "
                        f"({a.start}, {a.end}) outside text", page=t.page)
    for i, a in enumerate(doc.metadata.authors):
        for fld, (bid, s, e) in a.spans.items():
            slice_check(f"author #{i}.spans[{fld}]", bid, s, e, None)
    for r in doc.references:
        for fld, spans in r.field_spans.items():
            where = f"reference {r.id}.field_spans[{fld}]"
            if fld not in _REF_FIELDS:
                bad(f"{where}: unknown field")
            elif any(not _in_bounds(s, e, len(r.raw)) for s, e in spans):
                bad(f"{where}: span outside raw (len {len(r.raw)})")
    for where, ev in _evidence(doc):
        if not ev.grounded:
            continue
        if ev.table_id is not None:
            continue  # table evidence: quote checked against the table by I9
        if ev.block_id is None:
            bad(f"{where}: grounded evidence without block_id or table_id")
            continue
        slice_check(where, ev.block_id, ev.start, ev.end, ev.quote)


# ---------------------------------------------------------------- PKG-116 inline LaTeX

def _check_inline_latex(doc: Document, out: _Out) -> None:
    """Every annotation with `latex` is a `math` annotation whose range passes the guard
    (PKG-118 D4' with the 10a-1 variants in force) against its owner's text, and the
    document names the model and licence of those strings (`pipeline.inline_math`)."""
    n = 0

    def check(where: str, text: str, a: InlineAnn, page: int | None,
              block_id: str | None) -> None:
        nonlocal n
        if a.latex is None:
            return
        n += 1
        if a.kind != "math":
            out.add("error", "inline_latex_mismatch", f"{where}: latex on a {a.kind} annotation",
                    page=page, block_id=block_id)
        elif not _in_bounds(a.start, a.end, len(text)):
            out.add("error", "inline_latex_mismatch",
                    f"{where}: span ({a.start}, {a.end}) outside text", page=page,
                    block_id=block_id)
        else:
            cls = _inline_guard(text[a.start:a.end], a.latex)[0]
            if cls != "accepted":
                out.add("error", "inline_latex_mismatch",
                        f"{where} ({a.start}, {a.end}): guard class {cls}", page=page,
                        block_id=block_id)

    for b in doc.blocks:
        for a in b.anns:
            check(f"block {b.id} math", b.text, a, b.page, b.id)
    for t in doc.tables:
        for c in t.cells:
            for a in c.anns:
                check(f"table {t.id} cell [{c.r},{c.c}] math", c.text, a, t.page, None)
    if n:
        if not inline_math_attributed(doc.pipeline.inline_math):
            out.add("error", "inline_math_unattributed",
                    f"{n} inline LaTeX string(s) without the model and licence in "
                    f"pipeline.inline_math")


# ---------------------------------------------------------------- I8

def _check_generated(doc: Document, out: _Out) -> None:
    for e in doc.equations:
        if e.latex is not None and e.latex_source is None:
            out.add("error", "generated_text_unlabelled",
                    f"equation {e.id} has latex but no latex_source", page=e.page,
                    block_id=e.block_id)
    for where, c in _claims(doc):
        if getattr(c, "provenance", None) != "llm_generated":
            out.add("error", "generated_text_unlabelled",
                    f"{where} has no llm_generated provenance")


# ---------------------------------------------------------------- I9

def _resolve(blocks: dict[str, Block], ids: Iterable[str]) -> list[Block] | None:
    """The blocks for `ids`, or None when one of them does not resolve."""
    out: list[Block] = []
    for x in ids:
        b = blocks.get(x)
        if b is None:
            return None
        out.append(b)
    return out


def _ref_field_problems(r: Any, link_uris: set[str]) -> list[str]:
    raw: str = r.raw
    probs: list[str] = []
    for fld in _REF_FIELDS:
        value = getattr(r.fields, fld)
        spans = r.field_spans.get(fld, [])
        if any(not _in_bounds(s, e, len(raw)) for s, e in spans):
            continue  # reported by I7
        if fld == "authors":
            if len(spans) != len(value):
                probs.append(f"field authors: {len(spans)} spans for {len(value)} authors")
                continue
            for (s, e), name in zip(spans, value):
                if raw[s:e] != name:
                    probs.append(f"field authors: {name[:40]!r} != raw {raw[s:e][:40]!r}")
            continue
        if not value:
            if spans:
                probs.append(f"field {fld}: spans given but the field is empty")
            continue
        if fld == "url" and value in link_uris:
            continue
        if not spans:
            probs.append(f"field {fld}: {value[:40]!r} has no span")
        elif len(spans) > 1:
            probs.append(f"field {fld}: {len(spans)} spans for a scalar field")
        else:
            s, e = spans[0]
            if raw[s:e] != value:
                probs.append(f"field {fld}: {value[:40]!r} != raw {raw[s:e][:40]!r}")
    return probs


def _author_problems(a: Any, blocks: dict[str, Block],
                     aff_pool: list[str]) -> list[str] | None:
    """Problems of one author; None when a span's block does not resolve."""
    for bid, _, _ in a.spans.values():
        if bid not in blocks:
            return None
    probs: list[str] = []

    def sliced(fld: str) -> str | None:
        bid, s, e = a.spans[fld]
        text = blocks[bid].text
        return text[s:e] if _in_bounds(s, e, len(text)) else None

    if "name" not in a.spans:
        probs.append("name has no span")
    else:
        got = sliced("name")
        if got is not None and got != a.name:
            probs.append(f"name {a.name[:40]!r} != block slice {got[:40]!r}")
    if a.email is not None:
        if "email" not in a.spans:
            probs.append("email has no span")
        else:
            got = sliced("email")
            local, _, domain = a.email.partition("@")
            if got is None or got == a.email:
                pass
            elif got == local and domain:
                if domain not in blocks[a.spans["email"][0]].text:
                    probs.append(f"email domain {domain!r} not in block "
                                 f"{a.spans['email'][0]}")
            else:
                probs.append(f"email {a.email[:40]!r} != block slice {got[:40]!r}")
    for aff in a.affiliations:
        sq = textnorm.squash(aff)
        if not any(sq in pool for pool in aff_pool):
            probs.append(f"affiliation {aff[:40]!r} not in any author_info or "
                         f"page-0 footnote block")
    return probs


def _equation_chain_text(start: Block, blocks: dict[str, Block]) -> str:
    texts = [start.text]
    seen = {start.id}
    cur = start
    while cur.continues_to is not None and cur.continues_to not in seen:
        nxt = blocks.get(cur.continues_to)
        if nxt is None or nxt.role != "equation":
            break
        texts.append(nxt.text)
        seen.add(nxt.id)
        cur = nxt
    return " ".join(texts)


class _RefLines:
    """I9 for `Reference.raw` by line provenance (PKG-86, DESIGN §23.4): `raw` is the
    `join_lines` of the text-layer lines named in `line_ids`; those lines come from the
    reference's blocks, each block contributes, and no line is used twice. A block's line
    order need not be the entry's (column-collapsed blocks); that is counted, not an error."""

    def __init__(self, doc: Document, atoms: DocAtoms, lexicon: set[str]) -> None:
        self.doc = doc
        self.lexicon = lexicon
        self.lines = {ln.id: ln for p in atoms.pages for ln in p.lines}
        self.owner: dict[str, str] = {}  # line id -> block id (first owner; I2 reports dups)
        self.rank: dict[str, int] = {}  # line id -> position in its owner block
        for b in doc.blocks:
            for i, lid in enumerate(b.line_ids):
                if lid not in self.owner:
                    self.owner[lid], self.rank[lid] = b.id, i
        self.used: dict[str, str] = {}  # line id -> first reference using it
        self.n_out_of_order = 0

    def check(self, r: Any) -> list[str]:
        if not r.line_ids:
            return []
        probs: list[str] = []
        # a. every id is a text-layer line
        unknown = [lid for lid in r.line_ids if lid not in self.lines]
        if unknown:
            probs.append(f"line_ids not in the text layer: {', '.join(unknown[:5])}")
        # b. lines from the listed blocks; every listed block contributes
        listed = set(r.block_ids)
        foreign = [lid for lid in r.line_ids
                   if lid in self.lines and self.owner.get(lid) not in listed]
        if foreign:
            probs.append(f"lines not in a block of block_ids: {', '.join(foreign[:5])}")
        owners = {self.owner.get(lid) for lid in r.line_ids}
        idle = [bid for bid in r.block_ids if bid not in owners]
        if idle:
            probs.append(f"blocks contributing no line: {', '.join(idle[:5])}")
        # c. no line twice in the reference, none in two references
        seen: set[str] = set()
        twice: list[str] = []
        shared: list[str] = []
        for lid in r.line_ids:
            if lid in seen:
                twice.append(lid)
                continue
            seen.add(lid)
            other = self.used.setdefault(lid, r.id)
            if other != r.id:
                shared.append(f"{lid} ({other})")
        if twice:
            probs.append(f"line_ids repeated: {', '.join(twice[:5])}")
        if shared:
            probs.append(f"lines also in another reference: {', '.join(shared[:5])}")
        # d. raw is exactly the join of the named lines
        if not unknown:
            expect = textnorm.join_lines([self.lines[lid].text for lid in r.line_ids],
                                         self.lexicon).text
            if r.raw != expect:
                probs.append(f"raw {r.raw[:40]!r} != join of its line_ids {expect[:40]!r}")
        # order relative to the blocks' line order (diagnostic only)
        last: dict[str, int] = {}
        for lid in r.line_ids:
            b = self.owner.get(lid)
            if b is None:
                continue
            if b in last and self.rank[lid] <= last[b]:
                self.n_out_of_order += 1
                break
            last[b] = self.rank[lid]
        return probs

    def diagnostics(self, out: _Out) -> None:
        if self.n_out_of_order:
            out.add("info", "reference_line_order",
                    f"{self.n_out_of_order} references use lines of a block in another "
                    f"order than the block's")
        with_lines = [r for r in self.doc.references if r.line_ids]
        if not with_lines:
            return
        listed = {bid for r in with_lines for bid in r.block_ids}
        used = {lid for r in with_lines for lid in r.line_ids}
        n_unused = sum(1 for b in self.doc.blocks if b.id in listed
                       for lid in b.line_ids if lid in self.lines and lid not in used)
        if n_unused:
            out.add("warn", "reference_block_lines_unused",
                    f"{n_unused} text-layer lines of reference blocks are in no reference")


def _check_derived(doc: Document, atoms: DocAtoms, lexicon: set[str], out: _Out) -> None:
    """I9: every string derived from blocks is still derivable from the text layer."""
    blocks = _block_map(doc)
    sq = textnorm.squash

    def report(what: str, probs: list[str], bs: list[Block] | None = None,
               page: int | None = None) -> None:
        if probs:
            b0 = bs[0] if bs else None
            out.add("error", "derived_text_mismatch", f"{what}: {'; '.join(probs)}",
                    page=b0.page if b0 is not None else page,
                    block_id=b0.id if b0 is not None else None)

    for kind, coll in (("figure", doc.figures), ("table", doc.tables)):
        for x in coll:
            bs = _resolve(blocks, x.caption_block_ids)
            if bs is None:
                continue
            expect = " ".join(b.text for b in bs)
            if x.caption_text != expect:
                report(f"{kind} {x.id}", [f"caption_text {x.caption_text[:40]!r} != "
                                          f"caption blocks {expect[:40]!r}"], bs, x.page)
    for s in doc.sections:
        # the title is made from the heading block chain (`heading_block_ids`, the first
        # being `heading_block_id`), joined by one space
        first = s.heading_block_ids[0] if s.heading_block_ids else None
        if first != s.heading_block_id:
            hb0 = blocks.get(s.heading_block_id) if s.heading_block_id is not None else None
            report(f"section {s.id}", [f"heading_block_ids[0] {first!r} != heading_block_id "
                                       f"{s.heading_block_id!r}"],
                   [hb0] if hb0 is not None else None, s.page_start)
            continue
        if s.heading_block_id is None:
            continue
        hbs = _resolve(blocks, s.heading_block_ids)
        if hbs is None:
            continue  # dangling id: I6
        if s.title_span is not None:
            # run-in section (PKG-58): number + title are a slice of its one block
            title = f"{s.number} {s.title}" if s.number else s.title
            st, en = s.title_span
            hb = hbs[0]
            if len(hbs) != 1 or not _in_bounds(st, en, len(hb.text)):
                report(f"section {s.id}", [f"title_span {s.title_span} is not a slice of "
                                           f"its one heading block"], hbs)
            elif sq(title) != sq(hb.text[st:en]):
                report(f"section {s.id}", [f"title {title[:40]!r} != title span "
                                           f"{hb.text[st:en][:40]!r}"], hbs)
            continue
        bad = [b.id for b in hbs if b.role != "heading"]
        if bad:
            report(f"section {s.id}", [f"heading chain block {bid} is not a heading"
                                       for bid in bad], hbs)
            continue
        title = f"{s.number} {s.title}" if s.number else s.title
        expect = " ".join(b.text for b in hbs)
        if sq(title) != sq(expect):
            report(f"section {s.id}", [f"title {title[:40]!r} != heading blocks "
                                       f"{expect[:40]!r}"], hbs)
    for fn in doc.footnotes:
        bs = _resolve(blocks, fn.block_ids)
        if bs is None:
            continue
        src, txt = sq(" ".join(b.text for b in bs)), sq(fn.text)
        if not src.endswith(txt) or len(src) - len(txt) > FOOTNOTE_MARKER_MAX:
            report(f"footnote {fn.id}", [f"text {fn.text[:40]!r} is not its blocks' text "
                                         f"minus a marker"], bs, fn.page)
    link_uris = {lk.uri for p in atoms.pages for lk in p.links if lk.uri}
    ref_lines = _RefLines(doc, atoms, lexicon)
    for r in doc.references:
        line_probs = ref_lines.check(r)  # PKG-86: [] when r.line_ids is empty
        bs = _resolve(blocks, r.block_ids)
        if bs is None:
            continue
        probs = []
        if r.line_ids:
            probs.extend(line_probs)
        elif sq(r.raw) not in sq(" ".join(b.text for b in bs)):
            probs.append(f"raw {r.raw[:40]!r} is not in its blocks")
        probs.extend(_ref_field_problems(r, link_uris))
        report(f"reference {r.id}", probs, bs)
    ref_lines.diagnostics(out)
    md = doc.metadata
    if md.title is not None or md.title_block_ids:
        bs = _resolve(blocks, md.title_block_ids)
        if bs is not None:
            expect = textnorm.join_lines([b.text for b in bs], lexicon).text
            if md.title != expect:
                report("metadata.title", [f"{str(md.title)[:40]!r} != title blocks "
                                          f"{expect[:40]!r}"], bs)
    if md.authors:
        aff_pool = [sq(b.text) for b in doc.blocks
                    if b.role == "author_info" or (b.role == "footnote" and b.page == 0)]
        for i, a in enumerate(md.authors):
            probs_a = _author_problems(a, blocks, aff_pool)
            if probs_a:
                bid = a.spans.get("name", next(iter(a.spans.values()), (None,)))[0]
                report(f"author #{i} ({a.name[:30]!r})", probs_a,
                       [blocks[bid]] if bid in blocks else None)
    for e in doc.equations:
        b = blocks.get(e.block_id)
        if b is None:
            continue
        expect = _equation_chain_text(b, blocks)
        if sq(e.glyphs) != sq(expect):
            report(f"equation {e.id}", [f"glyphs {e.glyphs[:40]!r} != block chain "
                                        f"{expect[:40]!r}"], [b])
    tables = {}
    for t in doc.tables:
        tables.setdefault(t.id, t)
    table_sq: dict[str, str] = {}
    for where, ev in _evidence(doc):
        if not ev.grounded or ev.table_id is None or ev.table_id not in tables:
            continue
        if ev.table_id not in table_sq:
            t = tables[ev.table_id]
            cells = sorted(t.cells, key=lambda c: (c.r, c.c))  # row-major
            table_sq[t.id] = sq(" ".join([t.caption_text] + [c.text for c in cells]))
        if sq(ev.quote) not in table_sq[ev.table_id]:
            report(where, [f"quote {ev.quote[:40]!r} is not in table {ev.table_id}"],
                   page=tables[ev.table_id].page)


# ---------------------------------------------------------------- entry points

def verify(doc: Document, atoms: DocAtoms, lexicon: set[str] | None = None) -> list[Diagnostic]:
    """Check `doc` against its atoms; returns new diagnostics (stage "verify").

    Sets `block.provenance.verified` (per block object) to whether the block passes
    I1 and I2. When the document is not bound to these atoms (sha or page count), only
    `source_mismatch` is returned and no block is marked verified.
    """
    out = _Out()
    if not _check_source(doc, atoms, out):
        for b in doc.blocks:
            b.provenance.verified = False
        return out.items
    if lexicon is None:
        lexicon = textnorm.build_lexicon(ln.text for p in atoms.pages for ln in p.lines)
    atoms_lines = {ln.id: ln for p in atoms.pages for ln in p.lines}

    text_ok = [_check_block_text(b, atoms_lines, lexicon, out) for b in doc.blocks]
    dup_blocks = _check_lines(doc, atoms, out)
    for i, b in enumerate(doc.blocks):
        b.provenance.verified = text_ok[i] and i not in dup_blocks

    if doc.tables:
        word_index = {w.id: (w, p.index) for p in atoms.pages for w in p.words}
        line_rank = {lid: i for i, lid in enumerate(atoms_lines)}
        _check_tables(doc, word_index, line_rank, lexicon, out)
    _check_order(doc, out)
    _check_continuations(doc, out)
    _check_bboxes(doc, out)
    _check_ids(doc, out)
    _check_equation_groups(doc, out)
    _check_spans(doc, out)
    _check_generated(doc, out)
    _check_derived(doc, atoms, lexicon, out)
    _check_inline_latex(doc, out)
    return out.items


def quality_summary(doc: Document) -> dict[str, Any]:
    """Quality counters for a Document (DESIGN §12, addendum §23.4, §32.2)."""
    n_blocks = len(doc.blocks)
    role_counts = dict(sorted(Counter(b.role for b in doc.blocks).items()))
    n_alt = sum(1 for b in doc.blocks if b.role_alt is not None)
    sev = Counter(d.severity for d in doc.diagnostics)
    return {
        "n_blocks": n_blocks,
        "role_counts": role_counts,
        "role_disagreement_share": (n_alt / n_blocks) if n_blocks else 0.0,
        "table_cells_total": sum(len(t.cells) for t in doc.tables),
        "table_cells_ungrounded": sum(
            1 for t in doc.tables for c in t.cells if not c.grounded),
        "tables_inconsistent": sum(1 for t in doc.tables if "inconsistent" in t.flags),
        "derived_text_errors": sum(
            1 for d in doc.diagnostics if d.code == "derived_text_mismatch"),
        # displays, not records: the records of one display share `group_id` (PKG-66)
        "equations_unvalidated": len({e.group_id or e.id for e in doc.equations
                                      if not e.validated}),
        "citations_unresolved": sum(1 for c in doc.citations if not c.resolved),
        "references_ungrounded": sum(
            1 for r in doc.references if any(f.startswith("ungrounded:") for f in r.flags)),
        "pages_layout_rules": sum(1 for p in doc.pages if p.layout_source == "rules"),
        "pages_text_layer_not_native": sum(1 for p in doc.pages if p.text_layer != "native"),
        "n_error": sev.get("error", 0),
        "n_warn": sev.get("warn", 0),
    }
