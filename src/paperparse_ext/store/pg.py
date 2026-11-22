"""Loader for the Postgres retrieval store (DESIGN-retrieval §1.3).

`conn` is any psycopg-3-shaped DB-API connection: `cursor()` returns a context manager whose
cursor has `execute(sql, params=None)`, `executemany(sql, seq)` and `fetchall()`; the
connection has `commit()` and `rollback()`. `psycopg` itself is only imported lazily by
`connect_from_env`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any, Literal

from paperparse_ext.store.ddl import MAX_DIM, core_ddl, embedding_ddl, embedding_table
from paperparse_ext.store.records import ChunkSet

__all__ = ["apply_ddl", "register_embedding_model", "upsert_paper", "pending_embeddings_sql",
           "store_embeddings", "vector_literal", "connect_from_env", "PAPER_COLUMNS",
           "CHUNK_COLUMNS", "EDGE_COLUMNS"]

Modality = Literal["text", "image"]
_MODALITIES = ("text", "image")

PAPER_COLUMNS: tuple[str, ...] = (
    "paper_id", "source_sha256", "title", "authors", "abstract", "n_pages", "model_tag",
    "config_hash", "pipeline_version", "document",
)
CHUNK_COLUMNS: tuple[str, ...] = (
    "chunk_id", "paper_id", "kind", "ordinal", "section_id", "section_path", "page_start",
    "page_end", "bbox", "object_id", "block_ids", "header", "body", "text_embed",
    "text_sha256", "n_tokens_est", "content_source", "generated", "needs_image_vector", "meta",
)
EDGE_COLUMNS: tuple[str, ...] = (
    "paper_id", "ref_id", "ref_index", "title", "doi", "arxiv_id", "n_mentions",
)
_JSONB = {"authors", "meta", "document"}


def _placeholders(cols: Sequence[str]) -> str:
    return ", ".join("%s::jsonb" if c in _JSONB else "%s" for c in cols)


def _upsert_sql(table: str, cols: Sequence[str], key: str, extra_set: str = "") -> str:
    sets = [f"{c} = EXCLUDED.{c}" for c in cols if c != key]
    if extra_set:
        sets.append(extra_set)
    return (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({_placeholders(cols)}) "
            f"ON CONFLICT ({key}) DO UPDATE SET {', '.join(sets)}")


_PAPER_UPSERT = _upsert_sql("paper", PAPER_COLUMNS, "paper_id", "ingested_at = now()")
_CHUNK_DELETE = "DELETE FROM chunk WHERE paper_id = %s AND NOT (chunk_id = ANY(%s))"
_CHUNK_UPSERT = _upsert_sql("chunk", CHUNK_COLUMNS, "chunk_id")
_EDGE_DELETE = "DELETE FROM reference_edge WHERE paper_id = %s"
_EDGE_INSERT = (f"INSERT INTO reference_edge ({', '.join(EDGE_COLUMNS)}) "
                f"VALUES ({_placeholders(EDGE_COLUMNS)})")
_MODEL_SELECT = "SELECT model_tag, dim FROM embedding_model WHERE slug = %s"
_MODEL_INSERT = ("INSERT INTO embedding_model (slug, model_tag, dim) VALUES (%s, %s, %s) "
                 "ON CONFLICT (slug) DO NOTHING")


def apply_ddl(conn: Any, *, embedding: tuple[str, int] | None = None) -> None:
    stmts = core_ddl()
    if embedding is not None:
        stmts += embedding_ddl(*embedding)
    try:
        with conn.cursor() as cur:
            for s in stmts:
                cur.execute(s)
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def register_embedding_model(conn: Any, slug: str, model_tag: str, dim: int) -> None:
    """Record (slug, model_tag, dim); idempotent for the same values, refuses different ones.

    Every path ends the transaction: commit on success/no-op, rollback on conflict or error.
    """
    embedding_table(slug)  # validates the slug
    if isinstance(dim, bool) or not isinstance(dim, int) or not 1 <= dim <= MAX_DIM:
        raise ValueError(f"embedding dim must be an int in 1..{MAX_DIM}, got {dim!r}")
    try:
        with conn.cursor() as cur:
            cur.execute(_MODEL_SELECT, (slug,))
            rows = cur.fetchall()
            if rows:
                old_tag, old_dim = rows[0][0], rows[0][1]
                if old_dim != dim or old_tag != model_tag:
                    raise ValueError(
                        f"embedding model {slug!r} already registered as ({old_tag!r}, "
                        f"dim={old_dim}); refusing ({model_tag!r}, dim={dim})")
            else:
                cur.execute(_MODEL_INSERT, (slug, model_tag, dim))
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


def _paper_params(cs: ChunkSet, document_json: str) -> tuple:
    p = cs.paper
    return (p.paper_id, p.source_sha256, p.title, json.dumps(p.authors), p.abstract, p.n_pages,
            p.model_tag, p.config_hash, p.pipeline_version, document_json)


def _chunk_params(c) -> tuple:
    return (c.chunk_id, c.paper_id, c.kind, c.ordinal, c.section_id, list(c.section_path),
            c.page_start, c.page_end, None if c.bbox is None else list(c.bbox), c.object_id,
            list(c.block_ids), c.header, c.body, c.text_embed, c.text_sha256, c.n_tokens_est,
            c.content_source, c.generated, c.needs_image_vector, json.dumps(c.meta))


def _edge_params(e) -> tuple:
    return (e.paper_id, e.ref_id, e.ref_index, e.title, e.doi, e.arxiv_id, e.n_mentions)


def upsert_paper(conn: Any, cs: ChunkSet, document_json: str) -> dict[str, int]:
    """Upsert one paper with its chunks and citation edges in a single transaction."""
    pid = cs.paper.paper_id
    chunk_rows = [_chunk_params(c) for c in cs.chunks]
    edge_rows = [_edge_params(e) for e in cs.edges]
    try:
        with conn.cursor() as cur:
            cur.execute(_PAPER_UPSERT, _paper_params(cs, document_json))
            cur.execute(_CHUNK_DELETE, (pid, [c.chunk_id for c in cs.chunks]))
            cur.executemany(_CHUNK_UPSERT, chunk_rows)
            cur.execute(_EDGE_DELETE, (pid,))
            cur.executemany(_EDGE_INSERT, edge_rows)
    except BaseException:
        conn.rollback()
        raise
    conn.commit()
    return {"chunks": len(chunk_rows), "edges": len(edge_rows)}


def _check_modality(modality: str) -> None:
    if modality not in _MODALITIES:
        raise ValueError(f"modality must be one of {_MODALITIES}, got {modality!r}")


def pending_embeddings_sql(slug: str, modality: Modality) -> str:
    """Chunks with no embedding for `modality`, or one computed from different text."""
    t = embedding_table(slug)
    _check_modality(modality)
    extra = " AND c.needs_image_vector" if modality == "image" else ""
    return (
        "SELECT c.chunk_id, c.text_embed, c.text_sha256 FROM chunk c "
        f"LEFT JOIN {t} e ON e.chunk_id = c.chunk_id AND e.modality = '{modality}' "
        f"WHERE (e.chunk_id IS NULL OR e.text_sha256 <> c.text_sha256){extra} "
        "ORDER BY c.paper_id, c.ordinal"
    )


def vector_literal(v: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


def store_embeddings(conn: Any, slug: str, modality: Modality,
                     rows: Sequence[tuple[str, str, Sequence[float]]]) -> int:
    t = embedding_table(slug)
    _check_modality(modality)
    sql = (f"INSERT INTO {t} (chunk_id, modality, embedding, text_sha256) "
           "VALUES (%s, %s, %s::halfvec, %s) "
           "ON CONFLICT (chunk_id, modality) DO UPDATE SET embedding = EXCLUDED.embedding, "
           "text_sha256 = EXCLUDED.text_sha256, embedded_at = now()")
    params = [(cid, modality, vector_literal(vec), sha) for cid, sha, vec in rows]
    try:
        with conn.cursor() as cur:
            cur.executemany(sql, params)
    except BaseException:
        conn.rollback()
        raise
    conn.commit()
    return len(params)


def connect_from_env(env_name: str):
    """Connect with the DSN held in environment variable `env_name`. Never prints the DSN."""
    dsn = os.environ.get(env_name)
    if not dsn:
        raise RuntimeError(f"environment variable {env_name} is not set")
    try:
        import psycopg  # noqa: PLC0415
    except ImportError:
        raise RuntimeError("psycopg is not installed; see the design doc §9 D4") from None
    try:
        return psycopg.connect(dsn)
    except Exception as exc:
        raise RuntimeError(
            f"could not connect using the DSN in environment variable {env_name}: "
            f"{type(exc).__name__}") from None
