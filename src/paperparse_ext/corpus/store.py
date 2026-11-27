"""Backend-neutral storage interface. All SQL lives in a backend module (``db.py`` = SQLite).

A second backend (e.g. Postgres) implements this protocol; the chunker and the CLI only talk
to it through these methods.
"""

from __future__ import annotations

from typing import Iterable, Protocol, Sequence

__all__ = ["Store", "DenseRefused"]


class DenseRefused(ValueError):
    """A dense-search request that cannot be served as asked (a first stage, build key or vector set
    that does not exist): refused, never replaced by something else (PKG-174)."""


class Store(Protocol):
    def replace_paper(self, chunked: dict) -> dict:
        """Delete every row of ``chunked['paper']['paper_id']`` and insert the new rows, atomically.
        Citation contexts other papers wrote about it stay; the ones it writes
        (``chunked['cite_contexts']``) replace its earlier ones. Returns row counts per table."""

    def delete_paper(self, paper_id: str) -> None:
        """Every row of the paper, including the citation contexts where it is cited or citing."""

    def bm25_chunks(self, fts_query: str, *, kinds: Sequence[str], paper_id: str | None,
                    limit: int, filters: dict | None = None, weights: dict | None = None,
                    with_fts: bool = False) -> list[dict]:
        """Rows ordered best first; each has the chunk fields, ``title`` and ``bm25`` (lower = better).
        ``filters``: ``{year_from?, year_to?, categories?}`` against ``paper_attr`` (papers without
        attributes never match); ``weights``: ``{title, path, body, context}`` column weights;
        ``with_fts``: rows also carry ``_fts`` (indexed column texts) and ``_rid`` (FTS row id)."""

    # PKG-172: planner statistics, attributes, re-scoring.
    def term_stats(self, terms: Sequence[str]) -> dict:
        """``{term: number of records containing it}``; unknown terms absent."""

    def n_chunks(self) -> int: ...

    def exact_bm25_inputs(self, rows: list[dict], terms: Sequence[str]) -> dict:
        """What the engine's own BM25 reads for these candidate rows (``N``, ``avgdl``, ``dl``, ``freq``,
        ``df``); a backend that cannot give them exactly omits the method (re-scoring then degrades)."""

    def column_weights(self, weights: dict | None) -> dict: ...

    def has_attrs(self) -> bool: ...

    def set_attrs(self, rows: Iterable[dict]) -> int: ...

    def filter_papers(self, paper_ids: Sequence[str], filters: dict | None) -> set: ...

    def bulk_load(self, chunked_iter: Iterable[dict]) -> dict:
        """Insert into a fresh store (raises when it has papers); one transaction per call."""

    def finish_bulk(self, *, loaded_at: str | None = None) -> dict: ...

    def bm25_references(self, fts_query: str, *, paper_id: str | None, limit: int) -> list[dict]: ...

    def get_chunk(self, chunk_id: str) -> dict | None: ...

    # PKG-176: rich records with their own FTS tables (``cite_context``, ``table_row``).
    def bulk_load_cites(self, records: Iterable[dict]) -> int:
        """Citation-context records (``paper_id`` = the cited paper, already in the store)."""

    def context_search(self, fts_query: str, *, limit: int, exclude_citing=None) -> list[dict]:
        """Citation contexts best first (``bm25``, then chunk id); ``exclude_citing``: paper id(s) whose
        contexts are left out (the citation hold-out)."""

    def row_search(self, fts_query: str, *, limit: int, paper_id: str | None = None) -> list[dict]:
        """Table rows best first (``bm25``, then chunk id)."""

    def list_papers(self, *, match: str | None, limit: int) -> list[dict]:
        """``{paper_id, title, n_pages, added_at}`` newest first; ``match`` = case-insensitive title substring."""

    def passage_neighbours(self, paper_id: str, ordinal: int) -> tuple[str | None, str | None]:
        """Chunk ids of the previous and next ``passage`` of the paper by ordinal (None at the ends)."""

    # Vectors (phase I2). ``vec`` is raw bytes of a ``dtype`` array of length ``dim``; numpy stays
    # outside the backend.
    def chunks_for_embedding(self, model_id: str, *, paper_id: str | None = None) -> list[dict]:
        """``{chunk_id, paper_id, text_embed, text_sha256}`` of records lacking a current vector."""

    def put_vectors(self, rows: Iterable[dict]) -> int: ...

    def load_vectors(self, model_id: str, *, kinds: Sequence[str] | None = None,
                     paper_id: str | None = None) -> list[dict]:
        """Current vectors only (record text hash == vector text hash)."""

    def vector_models(self) -> dict: ...

    # PKG-174: dense search over vector shards (``corpus/vindex.py``) or the vectors above.
    def dense_search(self, model_id: str, qvec, *, kinds: Sequence[str], paper_id: str | None = None,
                     filters: dict | None = None, limit: int = 50, params: dict | None = None,
                     info: dict | None = None) -> list[tuple[str, float]]:
        """``[(chunk_id, cosine)]`` best first. ``qvec``: the unit query vector or a callable returning
        it (called only when there is something to search). With vector shards for the model the
        search runs through ``vindex`` and applies ``filters`` itself (``info['filtered']``);
        otherwise it is the exact search over ``load_vectors`` and ``filters`` are left to the caller.
        ``info`` receives the effective parameters and, when dense is unavailable, ``unavailable``."""

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict:
        """``{chunk_id: chunk fields + title}``."""

    def counts(self) -> dict: ...

    def close(self) -> None: ...
