"""Decide which equations, tables and pages are hard, and how much they matter.

Difficulty uses only facts the pipeline recorded (validation, grounding, diagnostics, page
text layer, densities). Importance uses cross-reference counts, equation numbers, section
kind and the VLM's insight evidence. No keyword matching on captions or text (design C2).
"""

from __future__ import annotations

from collections.abc import Iterable

from paperparse.model import Document, Equation, Evidence, Table

from .config import HardPageConfig
from .signals import FlagItem, Reason

__all__ = ["flag"]

_KIND_ORDER = {"equation": 0, "table": 1, "page": 2}


def _bbox(b: tuple[float, float, float, float] | None
          ) -> tuple[float, float, float, float] | None:
    if b is None:
        return None
    x0, y0, x1, y1 = b
    if x0 == x1 or y0 == y1:
        return None
    return (x0, y0, x1, y1)


def _distinct(codes: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for c in codes:
        if c not in seen:
            seen.append(c)
    return seen


def _evidence(doc: Document) -> tuple[list[Evidence], list[Evidence]]:
    """(all evidence, result evidence) of the document's insights."""
    ins = doc.insights
    if ins is None:
        return [], []
    claims = []
    if ins.tldr is not None:
        claims.append(ins.tldr)
    if ins.problem is not None:
        claims.append(ins.problem)
    claims.extend(ins.contributions)
    claims.extend(ins.methods)
    claims.extend(ins.results)
    claims.extend(ins.limitations)
    all_ev = [e for c in claims for e in c.evidence]
    res_ev = [e for c in ins.results for e in c.evidence]
    return all_ev, res_ev


def _eq_difficulty(doc: Document, e: Equation, cfg: HardPageConfig) -> list[Reason]:
    out: list[Reason] = []
    if e.latex is None:
        out.append(Reason(code="eq_no_latex", detail="no LaTeX transcription"))
    if e.latex is not None and not e.validated:
        out.append(Reason(code="eq_unvalidated",
                          detail="LaTeX not validated against the text layer"))
    if e.validation_score is not None and e.validation_score < cfg.eq_min_score:
        out.append(Reason(code="eq_low_score",
                          detail=f"validation score below {cfg.eq_min_score}",
                          value=e.validation_score))
    codes = _distinct(d.code for d in doc.diagnostics
                      if d.code in cfg.eq_diag_codes and d.block_id == e.block_id)
    for c in codes:
        out.append(Reason(code=f"eq_diag:{c}", detail=f"diagnostic {c}"))
    return out


def _tbl_difficulty(t: Table, cfg: HardPageConfig) -> list[Reason]:
    out: list[Reason] = []
    if t.n_rows == 0 or not t.cells:
        out.append(Reason(code="tbl_empty", detail="table has no rows or cells"))
    if "inconsistent" in t.flags:
        out.append(Reason(code="tbl_inconsistent",
                          detail="transcription views disagree"))
    if "requeried" in t.flags:
        out.append(Reason(code="tbl_requeried", detail="table needed a re-query"))
    if t.cells:
        frac = sum(1 for c in t.cells if c.grounded is False) / len(t.cells)
        if frac > cfg.tbl_max_ungrounded_frac:
            out.append(Reason(code="tbl_ungrounded",
                              detail=f"share of ungrounded cells above "
                                     f"{cfg.tbl_max_ungrounded_frac}",
                              value=frac))
    return out


def _page_difficulty(doc: Document, index: int, text_layer: str,
                     cfg: HardPageConfig) -> list[Reason]:
    out: list[Reason] = []
    codes = _distinct(d.code for d in doc.diagnostics
                      if d.code in cfg.page_diag_codes and d.page == index)
    for c in codes:
        out.append(Reason(code=f"page_diag:{c}", detail=f"diagnostic {c}"))
    if text_layer != "native":
        out.append(Reason(code="page_text_layer", detail=text_layer))
    n_eq = sum(1 for e in doc.equations if e.page == index)
    if n_eq >= cfg.eq_dense_count:
        out.append(Reason(code="page_eq_density",
                          detail=f"at least {cfg.eq_dense_count} equations on the page",
                          value=float(n_eq)))
    n_cells = sum(len(t.cells) for t in doc.tables if t.page == index)
    if n_cells >= cfg.tbl_dense_cells:
        out.append(Reason(code="page_table_cells",
                          detail=f"at least {cfg.tbl_dense_cells} table cells on the page",
                          value=float(n_cells)))
    return out


def _section_kind(doc: Document, block_id: str | None) -> str | None:
    if block_id is None:
        return None
    try:
        sid = doc.block(block_id).section_id
    except KeyError:
        return None
    if sid is None:
        return None
    for s in doc.sections:
        if s.id == sid:
            return s.kind
    return None


def _importance(doc: Document, kind: str, target_id: str | None, *,
                block_id: str | None, number: str | None, page: int,
                caption_block_id: str | None,
                all_ev: list[Evidence], res_ev: list[Evidence]) -> list[Reason]:
    out: list[Reason] = []
    if kind in ("equation", "table"):
        n = sum(1 for x in doc.xrefs if x.target_id == target_id)
        if n > 0:
            out.append(Reason(code="xref_count", detail="cross-references to the object",
                              value=float(n)))
    if kind == "equation" and number is not None:
        out.append(Reason(code="numbered", detail=f"equation ({number})"))

    if kind == "table":
        def match(ev: Evidence) -> bool:
            return ev.table_id == target_id
    elif kind == "equation":
        def match(ev: Evidence) -> bool:
            return ev.block_id is not None and ev.block_id == block_id
    else:
        page_blocks = {b.id for b in doc.blocks if b.page == page}
        page_tables = {t.id for t in doc.tables if t.page == page}

        def match(ev: Evidence) -> bool:
            return ((ev.block_id is not None and ev.block_id in page_blocks)
                    or (ev.table_id is not None and ev.table_id in page_tables))

    if any(match(ev) for ev in all_ev):
        out.append(Reason(code="insight_evidence",
                          detail="cited as evidence for an insight"))
    if any(match(ev) for ev in res_ev):
        out.append(Reason(code="result_evidence",
                          detail="cited as evidence for a result"))

    if kind == "equation" and _section_kind(doc, block_id) == "appendix":
        out.append(Reason(code="in_appendix", detail="in an appendix section"))
    elif kind == "table" and _section_kind(doc, caption_block_id) == "appendix":
        out.append(Reason(code="in_appendix", detail="caption in an appendix section"))
    return out


def _priority(importance: list[Reason], cfg: HardPageConfig) -> str:
    codes = {r.code for r in importance}
    xref = next((r for r in importance if r.code == "xref_count"), None)
    if ("insight_evidence" in codes or "result_evidence" in codes
            or (xref is not None and xref.value is not None
                and xref.value >= cfg.high_xref_count)):
        return "high"
    if "in_appendix" in codes and xref is None:
        return "low"
    return "normal"


def flag(doc: Document, cfg: HardPageConfig = HardPageConfig()) -> list[FlagItem]:
    """Flag hard equations, tables and pages of `doc`. Pure; never mutates `doc`."""
    all_ev, res_ev = _evidence(doc)
    items: list[FlagItem] = []

    def emit(kind: str, item_id: str, page: int, target_id: str | None, bbox,
             difficulty: list[Reason], importance: list[Reason]) -> None:
        items.append(FlagItem(item_id=item_id, kind=kind, page=page, target_id=target_id,
                              bbox=bbox, difficulty=difficulty, importance=importance,
                              priority=_priority(importance, cfg)))

    for e in doc.equations:
        diff = _eq_difficulty(doc, e, cfg)
        if diff:
            imp = _importance(doc, "equation", e.id, block_id=e.block_id, number=e.number,
                              page=e.page, caption_block_id=None,
                              all_ev=all_ev, res_ev=res_ev)
            emit("equation", e.id, e.page, e.id, _bbox(e.bbox), diff, imp)

    for t in doc.tables:
        diff = _tbl_difficulty(t, cfg)
        if diff:
            cap = t.caption_block_ids[0] if t.caption_block_ids else None
            imp = _importance(doc, "table", t.id, block_id=None, number=None, page=t.page,
                              caption_block_id=cap, all_ev=all_ev, res_ev=res_ev)
            emit("table", t.id, t.page, t.id, _bbox(t.bbox), diff, imp)

    for p in doc.pages:
        diff = _page_difficulty(doc, p.index, p.text_layer, cfg)
        if diff:
            imp = _importance(doc, "page", None, block_id=None, number=None, page=p.index,
                              caption_block_id=None, all_ev=all_ev, res_ev=res_ev)
            emit("page", f"page-{p.index:03d}", p.index, None, None, diff, imp)

    items.sort(key=lambda it: (it.page, _KIND_ORDER[it.kind], it.item_id))
    return items
