"""Postgres + pgvector DDL for the retrieval store (DESIGN-retrieval §1.3).

All statements are idempotent (`CREATE ... IF NOT EXISTS`). The embedding-model slug is the
only identifier ever interpolated into SQL, and only after `slug_ok`.
"""

from __future__ import annotations

import re

__all__ = ["slug_ok", "core_ddl", "embedding_ddl", "embedding_table"]

_SLUG_RE = re.compile(r"[a-z][a-z0-9_]{0,39}")
MAX_DIM = 4000


def slug_ok(slug: str) -> bool:
    return isinstance(slug, str) and _SLUG_RE.fullmatch(slug) is not None


def _check_slug(slug: str) -> None:
    if not slug_ok(slug):
        raise ValueError(f"invalid embedding model slug {slug!r} (expected ^[a-z][a-z0-9_]{{0,39}}$)")


def embedding_table(slug: str) -> str:
    _check_slug(slug)
    return "chunk_embedding_" + slug


def core_ddl() -> list[str]:
    """Core schema statements, in execution order."""
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CREATE TABLE IF NOT EXISTS paper ("
        "paper_id text PRIMARY KEY, "
        "source_sha256 text NOT NULL UNIQUE, "
        "title text NOT NULL, "
        "authors jsonb NOT NULL, "
        "abstract text NOT NULL, "
        "n_pages int NOT NULL, "
        "model_tag text, "
        "config_hash text NOT NULL, "
        "pipeline_version text NOT NULL, "
        "document jsonb NOT NULL, "
        "ingested_at timestamptz NOT NULL DEFAULT now())",
        "CREATE TABLE IF NOT EXISTS chunk ("
        "chunk_id text PRIMARY KEY, "
        "paper_id text NOT NULL REFERENCES paper ON DELETE CASCADE, "
        "kind text NOT NULL, "
        "ordinal int NOT NULL, "
        "section_id text, "
        "section_path text[] NOT NULL, "
        "page_start int, "
        "page_end int, "
        "bbox real[], "
        "object_id text, "
        "block_ids text[] NOT NULL, "
        "header text NOT NULL, "
        "body text NOT NULL, "
        "text_embed text NOT NULL, "
        "text_sha256 text NOT NULL, "
        "n_tokens_est int NOT NULL, "
        "content_source text NOT NULL, "
        "generated boolean NOT NULL, "
        "needs_image_vector boolean NOT NULL, "
        "meta jsonb NOT NULL, "
        "tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text_embed)) STORED)",
        "CREATE INDEX IF NOT EXISTS chunk_tsv_idx ON chunk USING gin (tsv)",
        "CREATE INDEX IF NOT EXISTS chunk_paper_kind_idx ON chunk (paper_id, kind)",
        "CREATE TABLE IF NOT EXISTS reference_edge ("
        "paper_id text NOT NULL REFERENCES paper ON DELETE CASCADE, "
        "ref_id text NOT NULL, "
        "ref_index int NOT NULL, "
        "title text, "
        "doi text, "
        "arxiv_id text, "
        "n_mentions int NOT NULL, "
        "cited_paper_id text REFERENCES paper ON DELETE SET NULL, "
        "PRIMARY KEY (paper_id, ref_id))",
        "CREATE TABLE IF NOT EXISTS embedding_model ("
        "slug text PRIMARY KEY, "
        "model_tag text NOT NULL, "
        "dim int NOT NULL, "
        "created_at timestamptz NOT NULL DEFAULT now())",
    ]


def embedding_ddl(slug: str, dim: int) -> list[str]:
    """Per-model embedding table + HNSW cosine index."""
    t = embedding_table(slug)
    if isinstance(dim, bool) or not isinstance(dim, int) or not 1 <= dim <= MAX_DIM:
        raise ValueError(f"embedding dim must be an int in 1..{MAX_DIM}, got {dim!r}")
    return [
        f"CREATE TABLE IF NOT EXISTS {t} ("
        "chunk_id text NOT NULL REFERENCES chunk ON DELETE CASCADE, "
        "modality text NOT NULL CHECK (modality IN ('text', 'image')), "
        f"embedding halfvec({dim}) NOT NULL, "
        "text_sha256 text NOT NULL, "
        "embedded_at timestamptz NOT NULL DEFAULT now(), "
        "PRIMARY KEY (chunk_id, modality))",
        f"CREATE INDEX IF NOT EXISTS {t}_hnsw_idx ON {t} USING hnsw (embedding halfvec_cosine_ops)",
    ]
