"""Document JSON -> retrieval records (paper, chunks, citation edges)."""

from paperparse_ext.store.chunker import chunk_document, est_tokens
from paperparse_ext.store.ddl import core_ddl, embedding_ddl, embedding_table, slug_ok
from paperparse_ext.store.pg import (
    apply_ddl, connect_from_env, pending_embeddings_sql, register_embedding_model,
    store_embeddings, upsert_paper, vector_literal,
)
from paperparse_ext.store.records import (
    CHUNK_KINDS, Chunk, ChunkConfig, ChunkKind, ChunkOverride, ChunkSet, CitationEdge,
    PaperRecord,
)
from paperparse_ext.store.search import (
    HYBRID_PARAMS, hnsw_settings_sql, hybrid_search_sql, rrf_fuse,
)

__all__ = ["chunk_document", "est_tokens", "CHUNK_KINDS", "Chunk", "ChunkConfig", "ChunkKind",
           "ChunkOverride", "ChunkSet", "CitationEdge", "PaperRecord",
           "core_ddl", "embedding_ddl", "embedding_table", "slug_ok",
           "apply_ddl", "connect_from_env", "pending_embeddings_sql", "register_embedding_model",
           "store_embeddings", "upsert_paper", "vector_literal",
           "HYBRID_PARAMS", "hnsw_settings_sql", "hybrid_search_sql", "rrf_fuse"]
