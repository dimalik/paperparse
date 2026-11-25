"""Backend-neutral storage interface. All SQL lives in a backend module (``db.py`` = SQLite).

A second backend (e.g. Postgres) implements this protocol; the chunker and the CLI only talk
to it through these methods.
"""

from __future__ import annotations

from typing import Iterable, Protocol, Sequence

__all__ = ["Store"]


class Store(Protocol):
    def replace_paper(self, chunked: dict) -> dict:
        """Delete every row of ``chunked['paper']['paper_id']`` and insert the new rows, atomically.
        Returns row counts per table."""

    def delete_paper(self, paper_id: str) -> None: ...

    def bm25_chunks(self, fts_query: str, *, kinds: Sequence[str], paper_id: str | None,
                    limit: int) -> list[dict]:
        """Rows ordered best first; each has the chunk fields, ``title`` and ``bm25`` (lower = better)."""

    def bm25_references(self, fts_query: str, *, paper_id: str | None, limit: int) -> list[dict]: ...

    def get_chunk(self, chunk_id: str) -> dict | None: ...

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

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict:
        """``{chunk_id: chunk fields + title}``."""

    def counts(self) -> dict: ...

    def close(self) -> None: ...
