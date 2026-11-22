"""Retrieval records derived from a parsed `Document` (DESIGN-retrieval §1.2, §1.3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

__all__ = ["ChunkKind", "CHUNK_KINDS", "PaperRecord", "Chunk", "CitationEdge", "ChunkSet",
           "ChunkOverride", "ChunkConfig"]

ChunkKind = Literal["paper", "insight", "passage", "table", "equation", "figure",
                    "citation_context", "reference"]

CHUNK_KINDS: tuple[str, ...] = ("paper", "insight", "passage", "table", "equation", "figure",
                                "citation_context", "reference")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PaperRecord(_Model):
    paper_id: str
    source_sha256: str
    title: str
    authors: list[str]
    abstract: str
    n_pages: int
    model_tag: str | None
    config_hash: str
    pipeline_version: str


class Chunk(_Model):
    chunk_id: str
    paper_id: str
    kind: ChunkKind
    ordinal: int
    section_id: str | None
    section_path: list[str]
    page_start: int | None
    page_end: int | None
    bbox: tuple[float, float, float, float] | None
    object_id: str | None
    block_ids: list[str]
    header: str
    body: str
    text_embed: str
    text_sha256: str
    n_tokens_est: int
    content_source: str  # "local" or "escalated:<provider>/<model>"
    generated: bool
    needs_image_vector: bool
    meta: dict


class CitationEdge(_Model):
    paper_id: str
    ref_id: str
    ref_index: int
    title: str | None
    doi: str | None
    arxiv_id: str | None
    n_mentions: int


class ChunkSet(_Model):
    paper: PaperRecord
    chunks: list[Chunk]
    edges: list[CitationEdge]
    stats: dict[str, int]


class ChunkOverride(_Model):
    """Escalated content for one table or equation."""

    value: dict
    source: str  # e.g. "escalated:anthropic/claude-opus-5-5"


class ChunkConfig(_Model):
    max_tokens: int = 400
    hard_max_tokens: int = 1200
    table_max_rows: int = 30
    # PKG-129 (CP10b clause 8, dual form): "latex" writes each guard-verified inline math
    # range as `$latex$` in `text_embed` of passage and paper (abstract) chunks; `body` stays
    # the exact text layer and chunk ids are equal under both values. "text" reproduces the
    # pre-PKG-129 `ChunkSet` byte for byte. A prior, not a measurement: N9's retrieval eval
    # runs both values and decides the default.
    inline_math: Literal["text", "latex"] = "latex"
