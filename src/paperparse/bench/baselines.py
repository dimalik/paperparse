"""Baseline adapters that emit minimal `Document`s (DESIGN §16.7).

* ``markdown_to_document`` — generic per-page Markdown -> Document adapter.
* ``baseline_pymupdf_raw`` — ``page.get_text("blocks")`` in PyMuPDF order.
* ``baseline_pymupdf4llm`` — ``pymupdf4llm.to_markdown(..., page_chunks=True)``.
* ``baseline_vlm_markdown`` — image-only page transcription by the VLM (the
  "model as-is" baseline), via the cached LLM client.
* ``baseline_paperparse_rules`` — the pipeline with ``use_llm=False``.

``SYSTEMS`` maps a system name to ``fn(pdf_path, config, llm) -> Document``.

This module is the one place outside ``paperparse.pdf`` that imports ``pymupdf``
directly, and the only module that may use ``pymupdf4llm`` (imported lazily inside
``baseline_pymupdf4llm`` so it never affects other code paths).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pymupdf

import paperparse
from paperparse.config import Config
from paperparse.llm import image_part
from paperparse.model import (
    BBox,
    Block,
    Cell,
    Document,
    Figure,
    FontSummary,
    Footnote,
    Page,
    PipelineInfo,
    Provenance,
    Section,
    SourceInfo,
    Table,
)
from paperparse.pdf import PDF_LOCK, pdf_locked
from paperparse.pdf.render import render_page

__all__ = [
    "VLM_MARKDOWN_PROMPT",
    "VLM_STAGE",
    "VLM_PROMPT_VERSION",
    "SYSTEMS",
    "LLM_SYSTEMS",
    "clean_markdown_text",
    "markdown_to_document",
    "baseline_pymupdf_raw",
    "baseline_pymupdf4llm",
    "baseline_vlm_markdown",
    "baseline_paperparse_rules",
    "first_pages_copy",
    "stats_delta",
    "stats_snapshot",
]

# Verbatim from scripts/probes/smoke.py (`prompt`).
VLM_MARKDOWN_PROMPT = (
    "Transcribe this page of an academic paper into Markdown, exactly and completely. "
    "Use # headings, LaTeX for math ($...$), Markdown tables for tables, and for each figure write "
    "[FIGURE: caption]. Put footnotes at the end as [^n]: text. Do not summarize or omit anything.")
VLM_STAGE = "baseline_vlm_markdown"
VLM_PROMPT_VERSION = "baseline_vlm_markdown/v1"

ZERO_BOX: BBox = (0.0, 0.0, 0.0, 0.0)
_NO_FONT = FontSummary(name="", size=0.0, bold=False, italic=False)

# ---------------------------------------------------------------- text cleanup

_BOLD_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.S)
_STAR_RE = re.compile(r"(?<![\w*\\])\*(?=[^\s*])(.+?)(?<=[^\s*\\])\*(?![\w*])", re.S)
_UNDER_RE = re.compile(r"(?<![\w\\])_(?=[^\s_])(.+?)(?<=[^\s_\\])_(?!\w)", re.S)
_DOLLAR_RE = re.compile(r"(?<!\\)\$+")


def clean_markdown_text(s: str) -> str:
    """Remove Markdown emphasis markers (``**``, ``*``, ``_`` around words) and ``$``."""
    prev = None
    while prev != s:  # nested emphasis (***x***, **_x_**)
        prev = s
        s = _BOLD_RE.sub(r"\2", s)
        s = _STAR_RE.sub(r"\1", s)
        s = _UNDER_RE.sub(r"\1", s)
    s = _DOLLAR_RE.sub("", s)
    return s.replace("\\$", "$").strip()


# ---------------------------------------------------------------- markdown parsing

_HEADING_RE = re.compile(r"^(#{1,6})(?:\s+(.*?))?\s*#*\s*$")
_FOOTNOTE_RE = re.compile(r"^\[\^(\w+)\]:\s*(.*)")
_FIGURE_RE = re.compile(r"^\[FIGURE:\s*(.*)\]$", re.S)
_SEP_RE = re.compile(r"^\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$")
_TABLE_LABEL_RE = re.compile(r"\bTable\s+(\d+)")
_TABLE_CAPTION_RE = re.compile(r"^\s*Table\s+(\d+)")
_FIGURE_LABEL_RE = re.compile(r"^\s*(?:Figure|Fig\.?)\s*(\d+)", re.I)
_FENCE_RE = re.compile(r"^\s*```[\w-]*\s*\n(.*?)\n\s*```\s*$", re.S)


def _is_pipe(line: str) -> bool:
    return line.lstrip().startswith("|")


def _units(block: str) -> list[tuple[str, Any]]:
    """Split one blank-line block into typed units.

    Unit kinds: ("heading", (level, text)), ("footnote", (marker, text)),
    ("figure", caption), ("table", [row lines]), ("text", text).
    Headings, footnote lines, ``[FIGURE: ...]`` and pipe tables become their own
    units even when no blank line separates them from neighbouring text.
    """
    lines = [ln.rstrip() for ln in block.split("\n")]
    out: list[tuple[str, Any]] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            text = "\n".join(buf).strip()
            if text:
                out.append(("text", text))
            buf.clear()

    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        m = _HEADING_RE.match(s)
        if m:
            flush()
            out.append(("heading", (len(m.group(1)), m.group(2) or "")))
            i += 1
            continue
        m = _FOOTNOTE_RE.match(s)
        if m:
            flush()
            text = [m.group(2)]
            i += 1
            while i < len(lines) and lines[i][:1] in (" ", "\t") and lines[i].strip():
                text.append(lines[i].strip())  # indented continuation line
                i += 1
            out.append(("footnote", (m.group(1), " ".join(text))))
            continue
        if s.startswith("[FIGURE:"):
            j = i
            while j < len(lines) and not lines[j].strip().endswith("]"):
                j += 1
            if j < len(lines):
                cand = "\n".join(x.strip() for x in lines[i:j + 1])
                fm = _FIGURE_RE.match(cand)
                if fm:
                    flush()
                    out.append(("figure", " ".join(fm.group(1).split())))
                    i = j + 1
                    continue
        if (_is_pipe(ln) and i + 1 < len(lines) and _is_pipe(lines[i + 1])
                and _SEP_RE.match(lines[i + 1].strip())):
            flush()
            j = i
            while j < len(lines) and _is_pipe(lines[j]):
                j += 1
            out.append(("table", lines[i:j]))
            i = j
            continue
        buf.append(ln)
        i += 1
    flush()
    return out


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [clean_markdown_text(c.replace("\\|", "|")) for c in cells]


def _table_grid(rows: list[str]) -> list[list[str]]:
    grid = [_split_row(r) for k, r in enumerate(rows) if k != 1]  # drop the |---| line
    n_cols = max((len(r) for r in grid), default=0)
    return [r + [""] * (n_cols - len(r)) for r in grid]


def _table_label(prev: str | None, nxt: str | None) -> tuple[str | None, str | None]:
    """``Table N`` from the neighbouring text unit; a caption-like start wins."""
    for rx in (_TABLE_CAPTION_RE, _TABLE_LABEL_RE):
        for t in (prev, nxt):
            if t is None:
                continue
            m = rx.search(t)
            if m:
                return f"Table {m.group(1)}", m.group(1)
    return None, None


def _strip_fence(md: str) -> str:
    m = _FENCE_RE.match(md.strip())
    return m.group(1) if m else md


@pdf_locked
def _pdf_info(pdf_path: str | Path) -> tuple[SourceInfo, list[Page]]:
    p = Path(pdf_path)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    with pymupdf.open(p) as doc:
        pages = []
        has_text = False
        for pg in doc:
            native = bool(pg.get_text("text").strip())
            has_text = has_text or native
            r = pg.rect
            pages.append(Page(index=pg.number, width=r.width, height=r.height,
                              rotation=pg.rotation, text_layer="native" if native else "none",
                              zones=[], layout_source="rules"))
        meta = {str(k): str(v) for k, v in (doc.metadata or {}).items()
                if v is not None and v != ""}
        src = SourceInfo(path=str(p), sha256=sha, n_pages=doc.page_count,
                         pdf_metadata=meta, has_text_layer=has_text)
    return src, pages


def _pipeline_info(system: str, model_tag: str | None = None,
                   prompt_versions: dict[str, str] | None = None,
                   llm_stats: dict[str, dict[str, Any]] | None = None) -> PipelineInfo:
    return PipelineInfo(version=paperparse.__version__, model_tag=model_tag,
                        config_hash=f"baseline:{system}",
                        prompt_versions=dict(prompt_versions or {}),
                        stage_methods={"baseline": system},
                        llm_stats=dict(llm_stats or {}))


def _block(page: int, idx: int, text: str, *, role: str, order: int | None,
           level: int | None = None, bbox: BBox = ZERO_BOX,
           source: str = "text_layer") -> Block:
    return Block(id=f"p{page:03d}-b{idx:03d}", page=page, bbox=bbox, role=role,  # type: ignore[arg-type]
                 level=level, text=text, raw_lines=[text], line_ids=[], line_starts=[0],
                 font=_NO_FONT, order=order,
                 provenance=Provenance(source=source, verified=False))  # type: ignore[arg-type]


def _sections_from_headings(doc: Document) -> None:
    """Build ``doc.sections`` from the flow's heading blocks: level = number of ``#``;
    parent/children by a level stack; ``block_ids`` = the flow blocks after the heading
    up to the next heading; ``Block.section_id`` set (the heading block belongs to its
    own section). Blocks before the first heading belong to no section."""
    stack: list[Section] = []
    current: Section | None = None
    for b in doc.flow_blocks():
        if b.role == "heading":
            level = max(1, b.level or 1)
            while stack and stack[-1].level >= level:
                stack.pop()
            parent = stack[-1] if stack else None
            sec = Section(id=f"sec-{len(doc.sections) + 1:04d}", level=level, number=None,
                          title=b.text, kind="body", heading_block_id=b.id,
                          heading_block_ids=[b.id], block_ids=[],
                          children=[], parent=parent.id if parent else None,
                          page_start=b.page, toc_match=None)
            if parent is not None:
                parent.children.append(sec.id)
            doc.sections.append(sec)
            stack.append(sec)
            current = sec
            b.section_id = sec.id
        elif current is not None:
            current.block_ids.append(b.id)
            b.section_id = current.id


def markdown_to_document(md_pages: list[str], pdf_path: str | Path, *,
                         system: str = "markdown", model_tag: str | None = None,
                         prompt_versions: dict[str, str] | None = None,
                         llm_stats: dict[str, dict[str, Any]] | None = None,
                         source: str = "text_layer") -> Document:
    """Build a minimal Document from one Markdown string per PDF page.

    `source` is the blocks' provenance: ``"text_layer"`` for Markdown derived from the
    PDF text layer, ``"ocr"`` for text read from page images. Sections are built from
    the heading blocks (``_sections_from_headings``)."""
    src, pages = _pdf_info(pdf_path)
    if len(md_pages) > len(pages):
        raise ValueError(f"{len(md_pages)} Markdown pages for a {len(pages)}-page PDF")
    doc = Document.empty(src, _pipeline_info(system, model_tag, prompt_versions, llm_stats))
    doc.pages = pages
    order = 0
    for pno, md in enumerate(md_pages):
        md = _strip_fence((md or "").replace("\r\n", "\n"))
        units: list[tuple[str, Any]] = []
        for raw in re.split(r"\n[ \t]*\n", md):
            if raw.strip():
                units.extend(_units(raw))
        idx = 0
        for k, (kind, val) in enumerate(units):
            if kind == "heading":
                level, text = val
                text = clean_markdown_text(text)
                if text:
                    doc.blocks.append(_block(pno, idx, text, role="heading", order=order,
                                             level=level, source=source))
                    idx += 1
                    order += 1
            elif kind == "text":
                text = clean_markdown_text(val)
                if text:
                    doc.blocks.append(_block(pno, idx, text, role="paragraph", order=order,
                                             source=source))
                    idx += 1
                    order += 1
            elif kind == "footnote":
                marker, text = val
                doc.footnotes.append(Footnote(
                    id=f"fn-{len(doc.footnotes) + 1:02d}", page=pno, marker=marker,
                    block_ids=[], text=clean_markdown_text(text), kind="body", ref_sites=[]))
            elif kind == "figure":
                caption = clean_markdown_text(val)
                m = _FIGURE_LABEL_RE.match(caption)
                doc.figures.append(Figure(
                    id=f"fig-{len(doc.figures) + 1:02d}",
                    label=f"Figure {m.group(1)}" if m else None,
                    number=m.group(1) if m else None, page=pno, bbox=ZERO_BOX,
                    bbox_source="vlm", caption_block_ids=[], caption_text=caption,
                    text_block_ids=[]))
            elif kind == "table":
                grid = _table_grid(val)
                prev = units[k - 1][1] if k > 0 and units[k - 1][0] == "text" else None
                nxt = (units[k + 1][1] if k + 1 < len(units) and units[k + 1][0] == "text"
                       else None)
                label, number = _table_label(prev, nxt)
                cells = [Cell(r=r, c=c, text=t, bbox=None, is_header=(r == 0), grounded=False)
                         for r, row in enumerate(grid) for c, t in enumerate(row)]
                doc.tables.append(Table(
                    id=f"tbl-{len(doc.tables) + 1:02d}", label=label, number=number, page=pno,
                    bbox=ZERO_BOX, caption_block_ids=[], caption_text="", body_block_ids=[],
                    n_rows=len(grid), n_cols=len(grid[0]) if grid else 0, header_rows=1,
                    cells=cells, structure_source="rules"))
    _sections_from_headings(doc)
    return doc


# ---------------------------------------------------------------- baselines

@pdf_locked
def baseline_pymupdf_raw(pdf_path: str | Path) -> Document:
    """One flow paragraph per PyMuPDF text block, in PyMuPDF order, with real bboxes."""
    src, pages = _pdf_info(pdf_path)
    doc = Document.empty(src, _pipeline_info("pymupdf_raw"))
    doc.pages = pages
    order = 0
    with pymupdf.open(pdf_path) as pdf:
        for pg in pdf:
            idx = 0
            for x0, y0, x1, y1, text, _bno, btype in pg.get_text("blocks"):
                if btype != 0:
                    continue
                text = " ".join(text.split())
                if not text:
                    continue
                doc.blocks.append(_block(pg.number, idx, text, role="paragraph", order=order,
                                         bbox=(x0, y0, x1, y1)))
                idx += 1
                order += 1
    return doc


@pdf_locked
def baseline_pymupdf4llm(pdf_path: str | Path) -> Document:
    """pymupdf4llm 2.1 per-page Markdown (``page_chunks=True``) -> Document."""
    import pymupdf4llm  # lazy: only this baseline may use it (and pymupdf_layout)

    chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    with pymupdf.open(pdf_path) as pdf:
        n = pdf.page_count
    md_pages = [""] * n
    for k, ch in enumerate(chunks):
        if isinstance(ch, str):
            text, pno = ch, k
        else:
            text = ch.get("text", "") or ""
            pno = int((ch.get("metadata") or {}).get("page_number", k + 1)) - 1
        if 0 <= pno < n:
            md_pages[pno] = (md_pages[pno] + "\n\n" + text) if md_pages[pno] else text
    return markdown_to_document(md_pages, pdf_path, system="pymupdf4llm",
                                prompt_versions={"pymupdf4llm": pymupdf4llm.__version__})


def stats_delta(before: dict[str, dict[str, Any]],
                after: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-stage difference of two LLM ``stats`` snapshots. A stage is kept when it has
    calls or attempts in the interval (so a stage whose attempts all failed shows up)."""
    out: dict[str, dict[str, Any]] = {}
    for stage, st in after.items():
        b = before.get(stage, {})
        d = {k: (v - b.get(k, 0)) if isinstance(v, (int, float)) else v for k, v in st.items()}
        if isinstance(d.get("secs"), float):
            d["secs"] = round(d["secs"], 3)
        if d.get("calls", 0) or d.get("attempts", 0):
            out[stage] = d
    return out


def stats_snapshot(llm: Any) -> dict[str, dict[str, Any]]:
    return {k: dict(v) for k, v in getattr(llm, "stats", {}).items()}


def baseline_vlm_markdown(pdf_path: str | Path, llm: Any, dpi: int = 144) -> Document:
    """Image-only transcription: one VLM call per page with the smoke-probe prompt."""
    with PDF_LOCK, pymupdf.open(pdf_path) as pdf:
        n = pdf.page_count
    before = stats_snapshot(llm)
    md_pages: list[str] = []
    for pno in range(n):
        png, _, _ = render_page(pdf_path, pno, dpi=dpi)
        msgs = [{"role": "user", "content": [
            image_part(png), {"type": "text", "text": VLM_MARKDOWN_PROMPT}]}]
        r = llm.chat(msgs, stage=VLM_STAGE, prompt_version=VLM_PROMPT_VERSION, think=False,
                     max_tokens=8192, temperature=0.0)
        md_pages.append(r.content or "")
    # the characters were read from the page image, not from the text layer
    return markdown_to_document(md_pages, pdf_path, system="vlm_markdown",
                                model_tag=getattr(llm, "model_tag", None),
                                prompt_versions={VLM_STAGE: VLM_PROMPT_VERSION},
                                llm_stats=stats_delta(before, stats_snapshot(llm)),
                                source="ocr")


def baseline_paperparse_rules(pdf_path: str | Path, config: Config | None = None) -> Document:
    """The pipeline without the LLM (``use_llm=False``; other knobs from `config`)."""
    from paperparse.pipeline import parse

    cfg = (config or Config()).model_copy(update={"use_llm": False})
    return parse(pdf_path, cfg, llm=None)


def _paperparse_full(pdf_path: str | Path, config: Config | None, llm: Any,
                     on_client: Callable[[Any], None] | None = None) -> Document:
    from paperparse.pipeline import parse

    return parse(pdf_path, config or Config(), llm=llm if llm is not None else "auto",
                 on_client=on_client)


@pdf_locked
def first_pages_copy(src: str | Path, dst: str | Path, n: int) -> Path:
    """Write a copy of `src` holding only its first `n` pages to `dst`."""
    if n < 1:
        raise ValueError("max_pages must be >= 1")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(src) as pdf:
        pdf.select(list(range(min(n, pdf.page_count))))
        pdf.save(dst, garbage=3)
    return dst


SystemFn = Callable[[Path, Config, Any], Document]

SYSTEMS: dict[str, SystemFn] = {
    "pymupdf_raw": lambda pdf, config, llm: baseline_pymupdf_raw(pdf),
    "pymupdf4llm": lambda pdf, config, llm: baseline_pymupdf4llm(pdf),
    "vlm_markdown": lambda pdf, config, llm: baseline_vlm_markdown(pdf, llm),
    "paperparse_rules": lambda pdf, config, llm: baseline_paperparse_rules(pdf, config),
    "paperparse": _paperparse_full,
}

# Systems that talk to the LLM (the runner builds one client for them when none is given).
LLM_SYSTEMS: frozenset[str] = frozenset({"vlm_markdown", "paperparse"})
