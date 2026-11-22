"""Schema-object chunker: one parsed `Document` -> `ChunkSet`.

Pure and deterministic. Never calls a model, never mutates the document. Escalated content
(LaTeX, table grids) arrives through the ``overrides`` mapping keyed by equation / table id.

PKG-129 (dual form): with ``ChunkConfig.inline_math == "latex"`` and an attributed document,
the ``text_embed`` of passage and paper chunks carries each guard-verified inline math range
as ``$latex$``; ``body`` stays the exact text layer, and every size decision is made on the
exact text, so chunk ids are equal under ``"text"`` and ``"latex"``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from typing import Any

from paperparse.model import (
    Block, Document, Equation, InlineAnn, Section, Table, inline_math_attributed,
)
from paperparse.render_md import latex_renderable
from paperparse_ext.store.records import (
    CHUNK_KINDS, Chunk, ChunkConfig, ChunkOverride, ChunkSet, CitationEdge, PaperRecord,
)

__all__ = ["chunk_document", "est_tokens", "inline_latex_form", "split_sentences"]

SEP = " › "
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")
PASSAGE_SECTION_KINDS = frozenset({"front", "body", "acknowledgments", "appendix"})
TEXT_ROLES = frozenset({"paragraph", "list_item", "other", "algorithm", "code"})
CONTEXT_ROLES = frozenset({"paragraph", "list_item", "other"})

BBoxT = tuple[float, float, float, float]


def est_tokens(s: str) -> int:
    return math.ceil(len(s) / 4)


def split_sentences(text: str) -> list[str]:
    return _SENT_RE.split(text.strip())


def _sentence_at(text: str, offset: int) -> str:
    """The sentence (same regex as `split_sentences`) whose span contains `offset`."""
    stripped = text.strip()
    lead = len(text) - len(text.lstrip())
    off = offset - lead
    start = 0
    for m in _SENT_RE.finditer(stripped):
        if off < m.end():
            return stripped[start:m.start()]
        start = m.end()
    return stripped[start:]


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _nonzero(bbox: BBoxT | None) -> BBoxT | None:
    if bbox is None:
        return None
    if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) == 0:
        return None
    return tuple(bbox)  # type: ignore[return-value]


def inline_latex_form(text: str, anns: list[InlineAnn]) -> tuple[str, int]:
    """PKG-129: `text` with each `math` annotation that has a `latex_renderable` `latex`
    replaced by ``$`` + latex + ``$``, and the number of replacements.

    Annotations are taken in start order; one that overlaps an earlier taken one is skipped,
    as is one whose range is not inside `text`. No escaping; no other annotation is rendered.
    The caller checks the document's attribution (`inline_math_attributed`)."""
    cands = sorted(((a.start, a.end, a.latex) for a in anns
                    if a.kind == "math" and a.latex is not None and latex_renderable(a.latex)
                    and 0 <= a.start < a.end <= len(text)),
                   key=lambda t: (t[0], t[1]))
    parts: list[str] = []
    cur = 0
    n = 0
    for start, end, latex in cands:
        if start < cur:
            continue
        parts.append(text[cur:start])
        parts.append("$" + latex + "$")  # type: ignore[operator]
        cur = end
        n += 1
    if n == 0:
        return text, 0
    parts.append(text[cur:])
    return "".join(parts), n


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split at whitespace into pieces of at most `max_chars` (a longer word stays whole)."""
    pieces: list[str] = []
    cur = ""
    for word in text.split():
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= max_chars:
            cur = cur + " " + word
        else:
            pieces.append(cur)
            cur = word
    if cur:
        pieces.append(cur)
    return pieces


class _Ctx:
    def __init__(self, doc: Document, overrides: Mapping[str, ChunkOverride],
                 inline_latex: bool = False):
        self.doc = doc
        self.overrides = overrides
        # PKG-129: substitute inline LaTeX into `text_embed` (key "latex" and attribution)
        self.inline_latex = inline_latex and inline_math_attributed(doc.pipeline.inline_math)
        info = doc.pipeline.inline_math
        self.inline_latex_model = info.model if info is not None else None
        self.inline_latex_skipped_long = 0
        self.paper_id = doc.source.sha256[:16]
        self.title = doc.metadata.title or ""
        self.sections: dict[str, Section] = {s.id: s for s in doc.sections}
        self.eq_by_block: dict[str, list[Equation]] = {}
        for e in doc.equations:
            self.eq_by_block.setdefault(e.block_id, []).append(e)

    def block(self, bid: str) -> Block:
        return self.doc.block(bid)

    def section_path(self, sid: str | None) -> list[str]:
        path: list[str] = []
        seen: set[str] = set()
        while sid is not None and sid in self.sections and sid not in seen:
            seen.add(sid)
            s = self.sections[sid]
            path.append(f"{s.number} {s.title}" if s.number else s.title)
            sid = s.parent
        path.reverse()
        return path

    def header(self, path: list[str], label: str | None = None, *, extra: list[str] | None = None
               ) -> str:
        parts = [self.title, *(extra or []), *path, label or ""]
        return SEP.join(p for p in parts if p)

    def embed_text(self, block: Block) -> tuple[str, int]:
        """The embed form of `block` (PKG-129) and its number of substitutions."""
        if not self.inline_latex:
            return block.text, 0
        return inline_latex_form(block.text, block.anns)

    def inline_latex_meta(self, n: int) -> dict:
        return {"inline_latex": {"n": n, "model": self.inline_latex_model}} if n else {}

    def latex_of(self, eq: Equation) -> tuple[str | None, bool]:
        ov = self.overrides.get(eq.id)
        if ov is not None and ov.value.get("latex"):
            return ov.value["latex"], True
        return eq.latex, False

    def make(self, *, kind: str, key: str, header: str, body: str,
             section_id: str | None = None, section_path: list[str] | None = None,
             pages: list[int] | None = None, bbox: BBoxT | None = None,
             object_id: str | None = None, block_ids: list[str] | None = None,
             content_source: str = "local", generated: bool = False,
             needs_image_vector: bool = False, meta: dict | None = None,
             embed_body: str | None = None) -> Chunk:
        text_embed = header + "\n" + (embed_body if embed_body is not None else body)
        pages = pages or []
        return Chunk(
            chunk_id=_sha(f"{self.paper_id}|{kind}|{key}")[:24],
            paper_id=self.paper_id, kind=kind, ordinal=0,  # set at the end
            section_id=section_id, section_path=list(section_path or []),
            page_start=min(pages) if pages else None, page_end=max(pages) if pages else None,
            bbox=tuple(bbox) if bbox is not None else None,  # type: ignore[arg-type]
            object_id=object_id, block_ids=list(block_ids or []),
            header=header, body=body, text_embed=text_embed, text_sha256=_sha(text_embed),
            n_tokens_est=est_tokens(text_embed), content_source=content_source,
            generated=generated, needs_image_vector=needs_image_vector, meta=dict(meta or {}),
        )


def _check_overrides(doc: Document, overrides: Mapping[str, ChunkOverride]) -> None:
    known = {t.id for t in doc.tables} | {e.id for e in doc.equations}
    unknown = sorted(k for k in overrides if k not in known)
    if unknown:
        raise ValueError(f"overrides for unknown table/equation ids: {unknown}")


# ---------------------------------------------------------------- kinds

def _paper(ctx: _Ctx) -> tuple[PaperRecord, Chunk]:
    doc = ctx.doc
    bids = list(doc.metadata.abstract_block_ids)
    blocks = [ctx.block(b) for b in bids]
    abstract = " ".join(b.text for b in blocks)
    forms = [ctx.embed_text(b) for b in blocks]
    n_latex = sum(n for _, n in forms)
    rec = PaperRecord(
        paper_id=ctx.paper_id, source_sha256=doc.source.sha256, title=ctx.title,
        authors=[a.name for a in doc.metadata.authors], abstract=abstract,
        n_pages=doc.source.n_pages, model_tag=doc.pipeline.model_tag,
        config_hash=doc.pipeline.config_hash, pipeline_version=doc.pipeline.version,
    )
    chunk = ctx.make(kind="paper", key="paper", header=ctx.header([]), body=abstract,
                     pages=[b.page for b in blocks], block_ids=bids,
                     meta=ctx.inline_latex_meta(n_latex),
                     embed_body=" ".join(t for t, _ in forms) if n_latex else None)
    return rec, chunk


def _insights(ctx: _Ctx) -> list[Chunk]:
    ins = ctx.doc.insights
    if ins is None:
        return []
    items: list[tuple[str, int, Any]] = []
    if ins.tldr is not None:
        items.append(("tldr", 0, ins.tldr))
    if ins.problem is not None:
        items.append(("problem", 0, ins.problem))
    for field in ("contributions", "methods", "results", "limitations"):
        for i, claim in enumerate(getattr(ins, field)):
            items.append((field, i, claim))
    out = []
    for field, i, claim in items:
        bids: list[str] = []
        for ev in claim.evidence:
            if ev.block_id is not None and ev.block_id not in bids:
                bids.append(ev.block_id)
        out.append(ctx.make(
            kind="insight", key=f"{field}:{i}", header=ctx.header([], extra=["LLM summary"]),
            body=claim.statement, block_ids=bids, generated=True,
            meta={"field": field, "supported": claim.supported},
        ))
    return out


def _passages(ctx: _Ctx, cfg: ChunkConfig) -> list[Chunk]:
    out: list[Chunk] = []
    max_chars = cfg.max_tokens * 4
    for sec in ctx.doc.sections:
        if sec.kind not in PASSAGE_SECTION_KINDS:
            continue
        path = ctx.section_path(sec.id)
        header = ctx.header(path)
        in_sec = set(sec.block_ids)
        consumed: set[str] = set()

        # units: (text, embed text, n inline LaTeX, block_ids, overridden_eq_ids)
        units: list[tuple[str, str, int, list[str], list[str]]] = []
        for bid in sec.block_ids:
            if bid in consumed:
                continue
            block = ctx.block(bid)
            if block.role in TEXT_ROLES:
                consumed.add(bid)
                text = block.text
                emb, n_lx = ctx.embed_text(block)
                ids = [bid]
                nxt = block.continues_to
                while nxt is not None and nxt in in_sec and nxt not in consumed:
                    nb = ctx.block(nxt)
                    consumed.add(nxt)
                    text = text + " " + nb.text
                    nb_emb, nb_n = ctx.embed_text(nb)
                    emb = emb + " " + nb_emb
                    n_lx += nb_n
                    ids.append(nxt)
                    nxt = nb.continues_to
                units.append((text, emb, n_lx, ids, []))
            elif block.role == "equation":
                latexes: list[str] = []
                ov_ids: list[str] = []
                for eq in ctx.eq_by_block.get(bid, []):
                    latex, overridden = ctx.latex_of(eq)
                    if latex:
                        latexes.append(latex)
                        if overridden:
                            ov_ids.append(eq.id)
                if not latexes:
                    continue
                consumed.add(bid)
                eq_text = "$$" + " \\\\ ".join(latexes) + "$$"
                units.append((eq_text, eq_text, 0, [bid], ov_ids))

        def emit(texts: list[str], ids: list[str], ov_ids: list[str], piece: int,
                 embeds: list[str] | None = None, n_lx: int = 0) -> None:
            blocks = [ctx.block(b) for b in ids]
            meta = {"overridden_equations": list(ov_ids)} if ov_ids else {}
            meta.update(ctx.inline_latex_meta(n_lx))
            out.append(ctx.make(
                kind="passage", key=f"{ids[0]}#{piece}", header=header, body="\n\n".join(texts),
                section_id=sec.id, section_path=path, pages=[b.page for b in blocks],
                bbox=blocks[0].bbox, block_ids=ids, meta=meta,
                embed_body="\n\n".join(embeds) if (embeds is not None and n_lx) else None,
            ))

        cur_texts: list[str] = []
        cur_embeds: list[str] = []
        cur_n = 0
        cur_ids: list[str] = []
        cur_ov: list[str] = []

        def flush() -> None:
            nonlocal cur_texts, cur_embeds, cur_n, cur_ids, cur_ov
            if cur_texts:
                emit(cur_texts, cur_ids, cur_ov, 0, cur_embeds, cur_n)
            cur_texts, cur_embeds, cur_n, cur_ids, cur_ov = [], [], 0, [], []

        # every size decision is made on the exact text (PKG-129: equal ids under both forms)
        for text, emb, n_lx, ids, ov_ids in units:
            if est_tokens(text) > cfg.hard_max_tokens:
                flush()
                ctx.inline_latex_skipped_long += n_lx  # a split unit keeps the exact text
                for n, piece in enumerate(_split_long(text, max_chars)):
                    emit([piece], ids, ov_ids, n)
                continue
            if cur_texts and est_tokens("\n\n".join(cur_texts) + "\n\n" + text) > cfg.max_tokens:
                flush()
            cur_texts.append(text)
            cur_embeds.append(emb)
            cur_n += n_lx
            cur_ids.extend(ids)
            cur_ov.extend(ov_ids)
        flush()
    return out


def _table_markdown(n_rows: int, n_cols: int, header_rows: int, cells: list[dict],
                    max_rows: int) -> str:
    grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    for c in cells:
        r, col = c["r"], c["c"]
        if 0 <= r < n_rows and 0 <= col < n_cols:
            grid[r][col] = _WS_RE.sub(" ", str(c.get("text", "")).replace("|", "\\|"))
    n_body = n_rows - header_rows
    extra = 0
    if n_body > max_rows:
        extra = n_body - max_rows
        grid = grid[: header_rows + max_rows]
    lines: list[str] = []
    for i, row in enumerate(grid):
        lines.append("| " + " | ".join(row) + " |")
        if header_rows > 0 and i == header_rows - 1:
            lines.append("| " + " | ".join(["---"] * n_cols) + " |")
    if extra:
        lines.append(f"… ({extra} more rows)")
    return "\n".join(lines)


def _table(ctx: _Ctx, cfg: ChunkConfig, table: Table) -> Chunk:
    ov = ctx.overrides.get(table.id)
    if ov is not None:
        v = ov.value
        n_rows, n_cols, header_rows = int(v["n_rows"]), int(v["n_cols"]), int(v["header_rows"])
        cells = [dict(c) for c in v["cells"]]
        ungrounded = 0
        source = ov.source
    else:
        n_rows, n_cols, header_rows = table.n_rows, table.n_cols, table.header_rows
        cells = [{"r": c.r, "c": c.c, "rs": c.rs, "cs": c.cs, "text": c.text}
                 for c in table.cells]
        ungrounded = sum(1 for c in table.cells if not c.grounded)
        source = "local"
    if n_rows == 0:
        body = table.caption_text
    else:
        md = _table_markdown(n_rows, n_cols, header_rows, cells, cfg.table_max_rows)
        body = table.caption_text + "\n" + md if table.caption_text else md
    sid = ctx.block(table.caption_block_ids[0]).section_id if table.caption_block_ids else None
    path = ctx.section_path(sid)
    return ctx.make(
        kind="table", key=table.id, header=ctx.header(path, table.label or "Table"), body=body,
        section_id=sid, section_path=path, pages=[table.page], bbox=_nonzero(table.bbox),
        object_id=table.id, block_ids=[*table.caption_block_ids, *table.body_block_ids],
        content_source=source, needs_image_vector=True,
        meta={"n_rows": n_rows, "n_cols": n_cols, "flags": list(table.flags),
              "ungrounded_cells": ungrounded},
    )


def _equation(ctx: _Ctx, eq: Equation) -> Chunk | None:
    ov = ctx.overrides.get(eq.id)
    latex, overridden = ctx.latex_of(eq)
    if not latex:
        return None
    number = (ov.value.get("number") if ov is not None else None) or eq.number
    label = f"Eq. ({number})" if number else "Equation"
    eq_line = "$$" + latex + "$$" + (f" ({number})" if number else "")
    sid = ctx.block(eq.block_id).section_id
    sec = ctx.sections.get(sid) if sid is not None else None
    if sec is None:
        lines = [eq_line]
    else:
        prev_t = next_t = ""
        if eq.block_id in sec.block_ids:
            i = sec.block_ids.index(eq.block_id)
            if i > 0:
                pb = ctx.block(sec.block_ids[i - 1])
                if pb.role in CONTEXT_ROLES:
                    prev_t = split_sentences(pb.text)[-1]
            if i + 1 < len(sec.block_ids):
                nb = ctx.block(sec.block_ids[i + 1])
                if nb.role in CONTEXT_ROLES:
                    next_t = split_sentences(nb.text)[0]
        lines = [prev_t, eq_line, next_t]
    body = "\n".join(line for line in lines if line)
    path = ctx.section_path(sid)
    return ctx.make(
        kind="equation", key=eq.id, header=ctx.header(path, label), body=body,
        section_id=sid, section_path=path, pages=[eq.page], bbox=_nonzero(eq.bbox),
        object_id=eq.id, block_ids=[eq.block_id],
        content_source=ov.source if (ov is not None and overridden) else "local",
        meta={"validated": eq.validated, "validation_score": eq.validation_score,
              "number": number},
    )


def _figures(ctx: _Ctx) -> list[Chunk]:
    out = []
    for fig in ctx.doc.figures:
        sid = ctx.block(fig.caption_block_ids[0]).section_id if fig.caption_block_ids else None
        path = ctx.section_path(sid)
        text = " ".join(ctx.block(b).text for b in fig.text_block_ids)
        body = "\n".join(p for p in (fig.caption_text, text) if p)
        out.append(ctx.make(
            kind="figure", key=fig.id, header=ctx.header(path, fig.label or "Figure"), body=body,
            section_id=sid, section_path=path, pages=[fig.page], bbox=_nonzero(fig.bbox),
            object_id=fig.id, block_ids=[*fig.caption_block_ids, *fig.text_block_ids],
            needs_image_vector=True,
        ))
    return out


def _citations(ctx: _Ctx) -> tuple[list[Chunk], int]:
    refs = {r.id: r for r in ctx.doc.references}
    out: list[Chunk] = []
    skipped = 0
    for m in ctx.doc.citations:
        if not (m.resolved and m.ref_ids):
            skipped += 1
            continue
        block = ctx.block(m.block_id)
        sentence = _sentence_at(block.text, m.start)
        titles = [refs[r].fields.title or refs[r].raw[:120] for r in m.ref_ids if r in refs]
        body = sentence + "\nCites: " + "; ".join(titles)
        sid = block.section_id
        path = ctx.section_path(sid)
        out.append(ctx.make(
            kind="citation_context", key=m.id, header=ctx.header(path), body=body,
            section_id=sid, section_path=path, pages=[block.page], bbox=block.bbox,
            block_ids=[m.block_id], meta={"ref_ids": list(m.ref_ids), "mention": m.text},
        ))
    return out, skipped


def _references(ctx: _Ctx) -> list[Chunk]:
    out = []
    for ref in ctx.doc.references:
        f = ref.fields
        if f.title:
            parts = [", ".join(f.authors), f.title, f.venue or "", f.year or ""]
            body = ". ".join(p for p in parts if p)
        else:
            body = ref.raw
        first = ctx.block(ref.block_ids[0]) if ref.block_ids else None
        out.append(ctx.make(
            kind="reference", key=ref.id, header=ctx.header([], extra=["References"]), body=body,
            pages=[first.page] if first else [], bbox=first.bbox if first else None,
            object_id=ref.id, block_ids=ref.block_ids,
            meta={"doi": f.doi, "arxiv_id": f.arxiv_id, "index": ref.index},
        ))
    return out


def _edges(ctx: _Ctx) -> list[CitationEdge]:
    return [
        CitationEdge(
            paper_id=ctx.paper_id, ref_id=ref.id, ref_index=ref.index, title=ref.fields.title,
            doi=ref.fields.doi, arxiv_id=ref.fields.arxiv_id,
            n_mentions=sum(1 for m in ctx.doc.citations if ref.id in m.ref_ids),
        )
        for ref in ctx.doc.references
    ]


# ---------------------------------------------------------------- entry point

def chunk_document(doc: Document, cfg: ChunkConfig = ChunkConfig(),
                   overrides: Mapping[str, ChunkOverride] | None = None) -> ChunkSet:
    """Turn one parsed `Document` into a `ChunkSet` (paper record, chunks, citation edges)."""
    overrides = dict(overrides or {})
    _check_overrides(doc, overrides)
    ctx = _Ctx(doc, overrides, inline_latex=cfg.inline_math == "latex")

    paper, paper_chunk = _paper(ctx)
    chunks: list[Chunk] = [paper_chunk]
    chunks += _insights(ctx)
    chunks += _passages(ctx, cfg)
    chunks += [_table(ctx, cfg, t) for t in doc.tables]
    eq_skipped = 0
    for eq in doc.equations:
        c = _equation(ctx, eq)
        if c is None:
            eq_skipped += 1
        else:
            chunks.append(c)
    chunks += _figures(ctx)
    cit_chunks, cit_skipped = _citations(ctx)
    chunks += cit_chunks
    chunks += _references(ctx)

    for i, c in enumerate(chunks):
        c.ordinal = i

    stats: dict[str, int] = {f"chunks_{k}": 0 for k in CHUNK_KINDS}
    for c in chunks:
        stats[f"chunks_{c.kind}"] += 1
    stats["equations_skipped_no_latex"] = eq_skipped
    stats["citations_skipped_unresolved"] = cit_skipped
    if cfg.inline_math == "latex":  # PKG-129; absent under "text" (byte-identical output)
        lx = [c.meta["inline_latex"]["n"] for c in chunks if "inline_latex" in c.meta]
        stats["inline_latex_chunks"] = len(lx)
        stats["inline_latex_strings"] = sum(lx)
        stats["inline_latex_skipped_long"] = ctx.inline_latex_skipped_long
    return ChunkSet(paper=paper, chunks=chunks, edges=_edges(ctx), stats=stats)
