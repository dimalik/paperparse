"""Hybrid (lexical tsvector + dense halfvec) search with reciprocal-rank fusion.

HNSW usage (``hnsw.ef_search`` guidance):

- An HNSW scan returns at most ``hnsw.ef_search`` candidates. Run the statements of
  ``hnsw_settings_sql(k_dense)`` in the **same transaction**, before the hybrid query;
  otherwise ``k_dense > 40`` silently yields at most 40 dense candidates.
- The ``WHERE`` conditions of ``dense_nn`` (modality, stale hash, kinds, papers) are applied
  **after** the index scan, so a selective filter can leave fewer than ``k_dense`` rows. Use
  ``iterative=True`` whenever ``kinds`` or ``paper_ids`` is used. It needs pgvector >= 0.8.0;
  on an older version the ``SET`` fails, so the caller passes ``iterative=False`` there.
  ``relaxed_order`` is correct here because ``dense`` re-sorts the candidates by distance.
- Not verified on a live server yet (design doc §8, gate "At N2").
"""

from __future__ import annotations

from collections.abc import Sequence

from paperparse_ext.store.ddl import embedding_table
from paperparse_ext.store.records import CHUNK_KINDS

__all__ = ["rrf_fuse", "hybrid_search_sql", "hnsw_settings_sql", "HYBRID_PARAMS"]

HYBRID_PARAMS: tuple[str, ...] = ("query_text", "query_vec", "k_lex", "k_dense", "rrf_k", "limit")


def rrf_fuse(rankings: Sequence[Sequence[str]], *, k: int = 60, limit: int | None = None
             ) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        rank = 0
        for cid in ranking:
            rank += 1
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    out = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return out if limit is None else out[:limit]


def hybrid_search_sql(slug: str, *, kinds: Sequence[str] | None = None,
                      paper_ids: bool = False) -> str:
    """Hybrid lexical + dense query with RRF fusion; parameters are `HYBRID_PARAMS`.

    The dense side is split in two CTEs: `dense_nn` is the plain
    `ORDER BY embedding <=> query LIMIT k_dense` shape an HNSW index scan can serve (and skips
    embeddings whose `text_sha256` no longer matches the chunk); `dense` ranks those candidates
    by `(dist, chunk_id)`. Known limit: rows with an exactly equal distance at the `k_dense`
    cut are chosen by the index, not by `chunk_id`. Run `hnsw_settings_sql(k_dense)` first in
    the same transaction (see the module docstring).
    """
    t = embedding_table(slug)
    filters = ""
    if kinds is not None:
        kinds = list(kinds)
        if not kinds:
            raise ValueError("kinds must be None or non-empty")
        for kd in kinds:
            if kd not in CHUNK_KINDS:
                raise ValueError(f"unknown chunk kind {kd!r}")
        filters += " AND c.kind = ANY(ARRAY[" + ",".join(f"'{kd}'" for kd in kinds) + "])"
    if paper_ids:
        filters += " AND c.paper_id = ANY(%(paper_ids)s)"
    return f"""WITH lex AS (
  SELECT c.chunk_id,
         row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q) DESC, c.chunk_id) AS rank
  FROM chunk c, websearch_to_tsquery('english', %(query_text)s) q
  WHERE c.tsv @@ q{filters}
  ORDER BY rank LIMIT %(k_lex)s),
dense_nn AS MATERIALIZED (
  SELECT e.chunk_id, e.embedding <=> %(query_vec)s::halfvec AS dist
  FROM {t} e JOIN chunk c ON c.chunk_id = e.chunk_id
  WHERE e.modality = 'text' AND e.text_sha256 = c.text_sha256{filters}
  ORDER BY e.embedding <=> %(query_vec)s::halfvec
  LIMIT %(k_dense)s),
dense AS (
  SELECT chunk_id, row_number() OVER (ORDER BY dist, chunk_id) AS rank
  FROM dense_nn),
fused AS (
  SELECT chunk_id,
         coalesce(1.0 / (%(rrf_k)s + lex.rank), 0) + coalesce(1.0 / (%(rrf_k)s + dense.rank), 0) AS score
  FROM lex FULL OUTER JOIN dense USING (chunk_id))
SELECT c.chunk_id, c.paper_id, c.kind, c.header, c.body, c.page_start, c.bbox,
       c.object_id, c.content_source, f.score
FROM fused f JOIN chunk c USING (chunk_id)
ORDER BY f.score DESC, c.chunk_id LIMIT %(limit)s"""


_EF_SEARCH_DEFAULT = 40  # pgvector's default hnsw.ef_search; never lowered
_EF_SEARCH_MAX = 1000    # upper bound of hnsw.ef_search


def hnsw_settings_sql(k_dense: int, *, iterative: bool = False) -> list[str]:
    """`SET LOCAL` statements to run in the hybrid query's transaction, before it."""
    if isinstance(k_dense, bool) or not isinstance(k_dense, int) \
            or not 1 <= k_dense <= _EF_SEARCH_MAX:
        raise ValueError(f"k_dense must be an int in 1..{_EF_SEARCH_MAX}, got {k_dense!r}")
    out = [f"SET LOCAL hnsw.ef_search = {max(k_dense, _EF_SEARCH_DEFAULT)}"]
    if iterative:
        out.append("SET LOCAL hnsw.iterative_scan = relaxed_order")
    return out
