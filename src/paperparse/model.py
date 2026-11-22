"""Output data contract: the `Document` model (DESIGN §3).

Conventions: pages are 0-based; ``BBox = (x0, y0, x1, y1)`` in PDF points with a
top-left origin (rotation applied), rounded to 2 decimals on serialization. Every
model forbids unknown fields. Ids are plain strings, unique within a document.

This module must not import any other paperparse module.

``python -m paperparse.model --schema`` prints the JSON Schema of `Document`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PlainSerializer, PrivateAttr

__all__ = [
    "BBox",
    "Role",
    "FLOW_ROLES",
    "FLOAT_ROLES",
    "FURNITURE_ROLES",
    "InlineAnn",
    "FontSummary",
    "Provenance",
    "Block",
    "Zone",
    "Page",
    "Section",
    "Cell",
    "Table",
    "Panel",
    "Figure",
    "Equation",
    "Site",
    "Footnote",
    "RefFields",
    "Reference",
    "CitationMention",
    "XRef",
    "Link",
    "Resource",
    "Author",
    "Metadata",
    "Evidence",
    "Claim",
    "ResultClaim",
    "Insights",
    "Diagnostic",
    "SourceInfo",
    "InlineMathInfo",
    "inline_math_attributed",
    "PipelineInfo",
    "Document",
]


def _round_bbox(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2))


def _check_bbox(b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if not all(math.isfinite(v) for v in b):
        raise ValueError(f"bbox {b} has a non-finite coordinate")
    if b[0] > b[2] or b[1] > b[3]:
        raise ValueError(f"bbox {b} is not ordered (need x0 <= x1 and y0 <= y1)")
    return b


# (x0, y0, x1, y1) in PDF points, top-left origin. Validated: all four numbers finite,
# x0 <= x1 and y0 <= y1 (zero-area boxes are legal; negative coordinates are not
# rejected here, I5 reports them). Rounded to 2 decimals on serialization.
BBox = Annotated[
    tuple[float, float, float, float],
    AfterValidator(_check_bbox),
    PlainSerializer(_round_bbox, return_type=tuple[float, float, float, float]),
]

Role = Literal[
    "title", "author_info", "abstract", "heading", "paragraph", "list_item",
    "equation", "algorithm", "code", "reference_entry",
    "figure_caption", "table_caption", "table_body", "figure_text", "footnote",
    "page_header", "page_footer", "page_number", "watermark",
    "other", "unknown",
]

FLOW_ROLES: frozenset[str] = frozenset({
    "title", "author_info", "abstract", "heading", "paragraph", "list_item",
    "equation", "algorithm", "code", "reference_entry", "other",
})
FLOAT_ROLES: frozenset[str] = frozenset({
    "figure_caption", "table_caption", "table_body", "figure_text", "footnote",
})
FURNITURE_ROLES: frozenset[str] = frozenset({
    "page_header", "page_footer", "page_number", "watermark",
})


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- blocks

class InlineAnn(_Model):
    start: int  # offset into the owning text
    end: int  # exclusive
    kind: Literal["sup", "sub", "bold", "italic", "mono", "math", "link", "cite",
                  "footnote_ref", "xref"]
    target: str | None = None
    # PKG-116: LaTeX of a `math` range taken from an inline-math proposal and accepted by the
    # text-layer guard (stage `inline_math`); the owner's text is unchanged. Omitted from the
    # JSON when None.
    latex: str | None = Field(default=None, exclude_if=lambda v: v is None)


class FontSummary(_Model):
    name: str
    size: float
    bold: bool
    italic: bool


class Provenance(_Model):
    source: Literal["text_layer", "ocr"]
    verified: bool = False


class Block(_Model):
    id: str  # "p{page:03d}-b{idx:03d}"
    page: int
    bbox: BBox
    role: Role = "unknown"
    role_source: Literal["none", "rules", "vlm", "merged"] = "none"
    role_alt: Role | None = None
    role_conf: float | None = None
    level: int | None = None
    text: str
    raw_lines: list[str]
    line_ids: list[str]
    line_starts: list[int]
    dehyph: list[int] = []
    anns: list[InlineAnn] = []
    font: FontSummary
    column: int | None = None
    order: int | None = None
    continues_to: str | None = None
    section_id: str | None = None
    float_anchor: str | None = None
    provenance: Provenance
    # run-in head (PKG-58, `page_layout.runin`): offsets of the section title at the start
    # of this block's text (the leading style run). Omitted from the JSON when None.
    runin_span: tuple[int, int] | None = Field(default=None, exclude_if=lambda v: v is None)


# ---------------------------------------------------------------- pages, sections

class Zone(_Model):
    bbox: BBox
    columns: list[BBox]


class Page(_Model):
    index: int
    width: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    height: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    rotation: int
    text_layer: Literal["native", "suspect", "none", "ocr"]
    zones: list[Zone]
    layout_source: Literal["rules", "vlm", "hybrid"] = "rules"


class Section(_Model):
    id: str  # "sec-0007"
    level: int
    number: str | None
    title: str
    kind: Literal["front", "abstract", "body", "acknowledgments", "references", "appendix"]
    heading_block_id: str | None
    # the heading block chain: heading_block_id, then its `continues_to` heading blocks
    # in the order the title joins them; [] for sections without a heading
    heading_block_ids: list[str] = []
    block_ids: list[str]
    children: list[str]
    parent: str | None
    page_start: int
    toc_match: bool | None
    # run-in section (PKG-58): number + title are `block.text[s:e]` of the heading block,
    # which keeps its role (paragraph / list_item) and its full text. Omitted when None.
    title_span: tuple[int, int] | None = Field(default=None, exclude_if=lambda v: v is None)


# ---------------------------------------------------------------- floats

class Cell(_Model):
    r: int
    c: int
    rs: int = 1
    cs: int = 1
    text: str
    bbox: BBox | None
    is_header: bool = False
    anns: list[InlineAnn] = []
    word_ids: list[str] = []
    grounded: bool = True


class Table(_Model):
    id: str  # "tbl-01"
    label: str | None
    number: str | None
    page: int
    bbox: BBox
    caption_block_ids: list[str]
    caption_text: str
    body_block_ids: list[str]
    n_rows: int
    n_cols: int
    header_rows: int
    cells: list[Cell]
    structure_source: Literal["vlm", "rules"]
    flags: list[str] = []


class Panel(_Model):
    label: str | None
    bbox: BBox


class Figure(_Model):
    id: str  # "fig-01"
    label: str | None
    number: str | None
    page: int
    bbox: BBox
    bbox_source: Literal["image", "drawings", "vlm", "fused"]
    caption_block_ids: list[str]
    caption_text: str
    text_block_ids: list[str]
    panels: list[Panel] = []


class Equation(_Model):
    id: str  # "eq-001"
    page: int
    bbox: BBox
    block_id: str
    number: str | None
    glyphs: str
    latex: str | None
    latex_source: Literal["vlm"] | None
    validation_score: float | None
    validated: bool = False
    # PKG-66 (`equations.number_rows`): a display read as several numbered rows yields
    # one record per numbered row; all of them carry the id of the display's first record.
    # None (omitted) for a display that yields one record.
    group_id: str | None = Field(default=None, exclude_if=lambda v: v is None)


class Site(_Model):
    block_id: str
    start: int
    end: int


class Footnote(_Model):
    id: str  # "fn-01"
    page: int
    marker: str
    block_ids: list[str]
    text: str
    kind: Literal["body", "author", "table"]
    ref_sites: list[Site]


# ---------------------------------------------------------------- references, citations, links

class RefFields(_Model):
    authors: list[str] = []
    title: str | None = None
    venue: str | None = None
    year: str | None = None
    volume: str | None = None
    pages: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    url: str | None = None


class Reference(_Model):
    id: str  # "ref-012"
    index: int  # 0-based order in the bibliography
    label: str | None
    block_ids: list[str]
    raw: str
    fields: RefFields
    field_spans: dict[str, list[tuple[int, int]]]  # offsets into raw
    parse_source: Literal["llm", "regex", "none"]
    flags: list[str] = []
    # PKG-86: the text-layer line ids of the entry, in the order they were joined into
    # `raw` (empty for documents not built by the references stage)
    line_ids: list[str] = []


class CitationMention(_Model):
    id: str
    block_id: str
    start: int
    end: int
    text: str
    style: Literal["numeric", "author_year", "other"]
    ref_ids: list[str]
    source: Literal["pdf_link", "marker_match"]
    resolved: bool


class XRef(_Model):
    block_id: str
    start: int
    end: int
    text: str
    target_kind: Literal["figure", "table", "equation", "section", "footnote", "other"]
    target_id: str | None


class Link(_Model):
    url: str
    page: int
    bbox: BBox | None
    block_id: str | None
    start: int | None
    end: int | None
    source: Literal["annotation", "text"]


class Resource(_Model):
    kind: Literal["code_repo", "dataset", "model", "demo", "project_page", "paper", "other"]
    url: str
    host: str
    block_ids: list[str]
    in_footnote: bool
    own: bool | None


# ---------------------------------------------------------------- metadata, insights

class Author(_Model):
    name: str
    marks: list[str] = []
    affiliations: list[str] = []
    email: str | None
    spans: dict[str, tuple[str, int, int]]  # field -> (block_id, start, end)


class Metadata(_Model):
    title: str | None = None
    title_block_ids: list[str] = []
    authors: list[Author] = []
    abstract_block_ids: list[str] = []
    keywords: list[str] = []


class Evidence(_Model):
    block_id: str | None
    table_id: str | None
    quote: str
    start: int | None
    end: int | None
    grounded: bool


class Claim(_Model):
    statement: str
    evidence: list[Evidence]
    supported: bool
    provenance: Literal["llm_generated"]


class ResultClaim(Claim):
    metric: str | None
    value: str | None
    dataset: str | None
    baseline: str | None
    numbers_supported: bool


class Insights(_Model):
    tldr: Claim | None = None
    problem: Claim | None = None
    contributions: list[Claim] = []
    methods: list[Claim] = []
    results: list[ResultClaim] = []
    limitations: list[Claim] = []
    datasets: list[str] = []
    own_code: list[str] = []


# ---------------------------------------------------------------- document

class Diagnostic(_Model):
    severity: Literal["info", "warn", "error"]
    code: str
    stage: str
    message: str
    page: int | None
    block_id: str | None


class SourceInfo(_Model):
    path: str
    sha256: str
    n_pages: int
    pdf_metadata: dict[str, str]
    has_text_layer: bool


class InlineMathInfo(_Model):
    """Attribution of the inline-math LaTeX of a document (PKG-116 amendment 10a-3): the
    proposal manifest of the one model that wrote it, and the number of `latex` strings."""
    model: str
    display_name: str | None = None
    source: str | None = None
    revision: str | None = None
    license_name: str
    license_url: str
    license_sha256: str | None = None
    n_latex: int


def inline_math_attributed(info: InlineMathInfo | None) -> bool:
    """PKG-116: True when `pipeline.inline_math` names the model and its licence (non-empty
    `model`, `license_name` and `license_url` after strip). Shared by verify
    (`inline_math_unattributed`) and the renderer (LaTeX is printed only then)."""
    return info is not None and all((getattr(info, k) or "").strip()
                                    for k in ("model", "license_name", "license_url"))


class PipelineInfo(_Model):
    version: str
    model_tag: str | None
    config_hash: str
    prompt_versions: dict[str, str]
    stage_methods: dict[str, str]  # stage -> "vlm"|"llm"|"rules"|"fallback"|"skipped"
    llm_stats: dict[str, dict[str, Any]]  # stage -> {calls, cached, prompt_tokens, ...}
    # PKG-116: set iff the document has >= 1 accepted inline-math overlay. Omitted from the
    # JSON when None.
    inline_math: InlineMathInfo | None = Field(default=None, exclude_if=lambda v: v is None)


class Document(_Model):
    schema_version: Literal["1.0"]
    source: SourceInfo
    pipeline: PipelineInfo
    pages: list[Page]
    blocks: list[Block]  # ALL blocks, sorted (page, idx)
    sections: list[Section]
    tables: list[Table]
    figures: list[Figure]
    equations: list[Equation]
    footnotes: list[Footnote]
    references: list[Reference]
    citations: list[CitationMention]
    xrefs: list[XRef]
    links: list[Link]
    resources: list[Resource]
    metadata: Metadata
    insights: Insights | None
    diagnostics: list[Diagnostic]

    # block id -> position in `blocks`; private, never serialized, lazily (re)built.
    _block_index: dict[str, int] | None = PrivateAttr(default=None)
    _block_index_len: int = PrivateAttr(default=-1)

    def __eq__(self, other: object) -> bool:
        # Compare data only: the private block index is a cache, not content.
        if not isinstance(other, Document):
            return NotImplemented
        return self.__dict__ == other.__dict__

    __hash__ = None  # type: ignore[assignment]

    def _rebuild_index(self) -> dict[str, int]:
        self._block_index = {b.id: i for i, b in enumerate(self.blocks)}
        self._block_index_len = len(self.blocks)
        return self._block_index

    def block(self, id: str) -> Block:
        """Return the block with this id (O(1)); raise KeyError if absent."""
        idx = self._block_index
        if idx is None or self._block_index_len != len(self.blocks):
            idx = self._rebuild_index()
        pos = idx.get(id)
        if pos is None or pos >= len(self.blocks) or self.blocks[pos].id != id:
            # Stale index (blocks replaced in place): rebuild once, then decide.
            pos = self._rebuild_index().get(id)
            if pos is None:
                raise KeyError(id)
        return self.blocks[pos]

    def flow_blocks(self) -> list[Block]:
        """Blocks with `order` set, ascending by `order`."""
        return sorted((b for b in self.blocks if b.order is not None),
                      key=lambda b: b.order)  # type: ignore[arg-type, return-value]

    def flow_text(self, sep: str = "\n\n") -> str:
        return sep.join(b.text for b in self.flow_blocks())

    def to_json(self, path: str | Path | None = None, indent: int | None = None) -> str:
        """Serialize to JSON; also write it to `path` (UTF-8) when given."""
        s = self.model_dump_json(indent=indent)
        if path is not None:
            Path(path).write_text(s, encoding="utf-8")
        return s

    @classmethod
    def from_json(cls, src: str | Path) -> Document:
        """Load from a Path, a str naming an existing file, or a JSON string."""
        if isinstance(src, Path):
            return cls.model_validate_json(src.read_text(encoding="utf-8"))
        try:
            is_file = Path(src).is_file()
        except (OSError, ValueError):  # e.g. name too long, NUL byte
            is_file = False
        if is_file:
            return cls.model_validate_json(Path(src).read_text(encoding="utf-8"))
        return cls.model_validate_json(src)

    @classmethod
    def empty(cls, source: SourceInfo, pipeline: PipelineInfo) -> Document:
        return cls(
            schema_version="1.0", source=source, pipeline=pipeline,
            pages=[], blocks=[], sections=[], tables=[], figures=[], equations=[],
            footnotes=[], references=[], citations=[], xrefs=[], links=[], resources=[],
            metadata=Metadata(), insights=None, diagnostics=[],
        )


def document_schema_json() -> str:
    """JSON Schema of `Document` (indent 2, sorted keys)."""
    return json.dumps(Document.model_json_schema(), indent=2, sort_keys=True,
                      ensure_ascii=False)


def _main(argv: list[str]) -> int:
    if argv == ["--schema"]:
        print(document_schema_json())
        return 0
    print("usage: python -m paperparse.model --schema", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
