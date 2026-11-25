"""SQLite backend of the corpus store (FTS5 BM25). The only module that contains SQL."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Iterable, Sequence

from .chunker import index_text

__all__ = ["SCHEMA", "SqliteStore", "EmbedCache", "open_db", "index_paper"]

SCHEMA = "paperparse-corpus/1"
_TOK = "tokenize='unicode61 remove_diacritics 2'"

_DDL = f"""
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS paper(
  paper_id TEXT PRIMARY KEY, source_sha256 TEXT NOT NULL, title TEXT, abstract TEXT, n_pages INTEGER,
  schema TEXT, parser_name TEXT, parser_version TEXT, recogniser TEXT, pipeline TEXT, indexed_at TEXT, added_at TEXT);
CREATE TABLE IF NOT EXISTS section(
  paper_id TEXT NOT NULL, section_id TEXT NOT NULL, block_id TEXT, title TEXT, level INTEGER,
  number TEXT, page INTEGER, path TEXT, PRIMARY KEY(paper_id, section_id));
CREATE TABLE IF NOT EXISTS chunk(
  chunk_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, kind TEXT NOT NULL, ordinal INTEGER NOT NULL,
  section_id TEXT, section_path TEXT, page_start INTEGER, page_end INTEGER, bbox TEXT, object_id TEXT,
  block_ids TEXT, header TEXT, body TEXT, text_embed TEXT, text_sha256 TEXT, n_tokens_est INTEGER, meta TEXT);
CREATE INDEX IF NOT EXISTS chunk_paper ON chunk(paper_id, kind, ordinal);
CREATE TABLE IF NOT EXISTS reference(
  paper_id TEXT NOT NULL, ref_id TEXT NOT NULL, ordinal INTEGER, text TEXT, page INTEGER, block_id TEXT,
  PRIMARY KEY(paper_id, ref_id));
-- One row per (record, embedder). Filled in phase I2; model id and dimension are kept per vector
-- so a change of embedder is visible and two models can coexist.
CREATE TABLE IF NOT EXISTS vector(
  chunk_id TEXT NOT NULL, paper_id TEXT NOT NULL, model_id TEXT NOT NULL, dim INTEGER NOT NULL,
  dtype TEXT NOT NULL, text_sha256 TEXT NOT NULL, vec BLOB NOT NULL, created TEXT,
  PRIMARY KEY(chunk_id, model_id));
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
  chunk_id UNINDEXED, paper_id UNINDEXED, kind UNINDEXED, header, body, {_TOK});
CREATE VIRTUAL TABLE IF NOT EXISTS reference_fts USING fts5(
  paper_id UNINDEXED, ref_id UNINDEXED, text, {_TOK});
"""

_TABLES = ("paper", "section", "chunk", "reference", "vector", "chunk_fts", "reference_fts")
_CHUNK_COLS = ("chunk_id", "paper_id", "kind", "ordinal", "section_id", "section_path", "page_start",
               "page_end", "bbox", "object_id", "block_ids", "header", "body", "text_embed", "text_sha256",
               "n_tokens_est", "meta")
_JSON_COLS = {"section_path", "bbox", "block_ids", "meta"}


def _j(v) -> str | None:
    return None if v is None else json.dumps(v, ensure_ascii=False)


def _row_to_chunk(row: sqlite3.Row) -> dict:
    d = dict(row)
    for k in _JSON_COLS & d.keys():
        if d[k] is not None:
            d[k] = json.loads(d[k])
    return d


class SqliteStore:
    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_DDL)
        if "added_at" not in {r[1] for r in self.conn.execute("PRAGMA table_info(paper)")}:  # PKG-148 files
            self.conn.execute("ALTER TABLE paper ADD COLUMN added_at TEXT")
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema', ?)", (SCHEMA,))

    def close(self) -> None:
        self.conn.close()

    def counts(self) -> dict:
        return {t: self.conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in _TABLES}

    def _delete(self, paper_id: str, *, keep_vectors: bool = False) -> None:
        for t in _TABLES:
            if keep_vectors and t == "vector":
                continue
            self.conn.execute(f"DELETE FROM {t} WHERE paper_id = ?", (paper_id,))

    def delete_paper(self, paper_id: str) -> None:
        with self.conn:
            self._delete(paper_id)

    def replace_paper(self, chunked: dict) -> dict:
        p = chunked["paper"]
        pid = p["paper_id"]
        c = self.conn
        with c:
            self._delete(pid, keep_vectors=True)
            # A vector survives a re-index only if its record still exists with the same embedded text.
            c.execute("CREATE TEMP TABLE IF NOT EXISTS _keep(chunk_id TEXT, text_sha256 TEXT)")
            c.execute("DELETE FROM _keep")
            c.executemany("INSERT INTO _keep VALUES (?,?)",
                          [(ch["chunk_id"], ch["text_sha256"]) for ch in chunked["chunks"]])
            c.execute("DELETE FROM vector WHERE paper_id = ? AND NOT EXISTS (SELECT 1 FROM _keep k "
                      "WHERE k.chunk_id = vector.chunk_id AND k.text_sha256 = vector.text_sha256)", (pid,))
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            c.execute("INSERT INTO paper(paper_id, source_sha256, title, abstract, n_pages, schema, parser_name, "
                      "parser_version, recogniser, pipeline, indexed_at, added_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (pid, p["source_sha256"], p["title"], p["abstract"], p.get("n_pages"), p.get("schema"),
                       p.get("parser_name"), p.get("parser_version"), p.get("recogniser"),
                       _j(p.get("pipeline")), now, p.get("added_at") or now))
            c.executemany("INSERT INTO section VALUES (?,?,?,?,?,?,?,?)",
                          [(pid, s["id"], s.get("block_id"), s.get("title"), s.get("level"), s.get("number"),
                            s.get("page"), _j(s.get("path", []))) for s in chunked["sections"]])
            rows = [tuple(_j(ch[k]) if k in _JSON_COLS else ch[k] for k in _CHUNK_COLS) for ch in chunked["chunks"]]
            c.executemany(f"INSERT INTO chunk VALUES ({','.join('?' * len(_CHUNK_COLS))})", rows)
            c.executemany("INSERT INTO chunk_fts(chunk_id, paper_id, kind, header, body) VALUES (?,?,?,?,?)",
                          [(ch["chunk_id"], pid, ch["kind"], index_text(ch["header"] or ""), index_text(ch["body"] or ""))
                           for ch in chunked["chunks"]])
            c.executemany("INSERT INTO reference VALUES (?,?,?,?,?,?)",
                          [(pid, r["ref_id"], r["ordinal"], r["text"], r["page"], r["block_id"])
                           for r in chunked["references"]])
            c.executemany("INSERT INTO reference_fts(paper_id, ref_id, text) VALUES (?,?,?)",
                          [(pid, r["ref_id"], r["text"]) for r in chunked["references"]])
        return {"paper": 1, "section": len(chunked["sections"]), "chunk": len(chunked["chunks"]),
                "reference": len(chunked["references"])}

    def bm25_chunks(self, fts_query: str, *, kinds: Sequence[str], paper_id: str | None,
                    limit: int) -> list[dict]:
        sql = ("SELECT c.*, p.title AS title, bm25(chunk_fts, 0, 0, 0, 2.0, 1.0) AS bm25 "
               "FROM chunk_fts JOIN chunk c ON c.chunk_id = chunk_fts.chunk_id "
               "JOIN paper p ON p.paper_id = c.paper_id "
               f"WHERE chunk_fts MATCH ? AND chunk_fts.kind IN ({','.join('?' * len(kinds))})")
        args: list = [fts_query, *kinds]
        if paper_id is not None:
            sql += " AND chunk_fts.paper_id = ?"
            args.append(paper_id)
        sql += " ORDER BY bm25, c.chunk_id LIMIT ?"
        args.append(limit)
        return [_row_to_chunk(r) for r in self.conn.execute(sql, args)]

    def bm25_references(self, fts_query: str, *, paper_id: str | None, limit: int) -> list[dict]:
        sql = ("SELECT r.*, p.title AS title, bm25(reference_fts) AS bm25 FROM reference_fts "
               "JOIN reference r ON r.paper_id = reference_fts.paper_id AND r.ref_id = reference_fts.ref_id "
               "JOIN paper p ON p.paper_id = r.paper_id WHERE reference_fts MATCH ?")
        args: list = [fts_query]
        if paper_id is not None:
            sql += " AND reference_fts.paper_id = ?"
            args.append(paper_id)
        sql += " ORDER BY bm25, r.paper_id, r.ref_id LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.conn.execute(sql, args)]

    def get_chunk(self, chunk_id: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM chunk WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return _row_to_chunk(r) if r else None


    def list_papers(self, *, match: str | None, limit: int) -> list[dict]:
        sql = "SELECT paper_id, title, n_pages, added_at FROM paper"
        args: list = []
        if match:
            sql += " WHERE instr(lower(coalesce(title, '')), lower(?)) > 0"
            args.append(match)
        sql += " ORDER BY added_at DESC, paper_id LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.conn.execute(sql, args)]

    def passage_neighbours(self, paper_id: str, ordinal: int) -> tuple[str | None, str | None]:
        q = ("SELECT chunk_id FROM chunk WHERE paper_id = ? AND kind = 'passage' AND ordinal {} ? "
             "ORDER BY ordinal {} LIMIT 1")
        prev = self.conn.execute(q.format("<", "DESC"), (paper_id, ordinal)).fetchone()
        nxt = self.conn.execute(q.format(">", "ASC"), (paper_id, ordinal)).fetchone()
        return (prev[0] if prev else None, nxt[0] if nxt else None)


    # ------------------------------------------------------------------ vectors (phase I2)
    def chunks_for_embedding(self, model_id: str, *, paper_id: str | None = None) -> list[dict]:
        """Records (not references) with no vector for ``model_id`` or a vector of an older text."""
        sql = ("SELECT c.chunk_id, c.paper_id, c.text_embed, c.text_sha256 FROM chunk c "
               "LEFT JOIN vector v ON v.chunk_id = c.chunk_id AND v.model_id = ? "
               "WHERE (v.chunk_id IS NULL OR v.text_sha256 != c.text_sha256)")
        args: list = [model_id]
        if paper_id is not None:
            sql += " AND c.paper_id = ?"
            args.append(paper_id)
        sql += " ORDER BY c.paper_id, c.kind, c.ordinal"
        return [dict(r) for r in self.conn.execute(sql, args)]

    def put_vectors(self, rows: Iterable[dict]) -> int:
        """Rows: ``chunk_id, paper_id, model_id, dim, dtype, text_sha256, vec`` (bytes). Upsert."""
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        data = [(r["chunk_id"], r["paper_id"], r["model_id"], r["dim"], r["dtype"], r["text_sha256"],
                 r["vec"], now) for r in rows]
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO vector VALUES (?,?,?,?,?,?,?,?)", data)
        return len(data)

    def load_vectors(self, model_id: str, *, kinds: Sequence[str] | None = None,
                     paper_id: str | None = None) -> list[dict]:
        """Current vectors (text hash matches the record) as ``chunk_id, paper_id, dim, dtype, vec``."""
        sql = ("SELECT v.chunk_id, v.paper_id, v.dim, v.dtype, v.text_sha256, v.vec FROM vector v "
               "JOIN chunk c ON c.chunk_id = v.chunk_id AND c.text_sha256 = v.text_sha256 WHERE v.model_id = ?")
        args: list = [model_id]
        if kinds:
            sql += f" AND c.kind IN ({','.join('?' * len(kinds))})"
            args.extend(kinds)
        if paper_id is not None:
            sql += " AND v.paper_id = ?"
            args.append(paper_id)
        sql += " ORDER BY v.paper_id, c.kind, c.ordinal"
        return [dict(r) for r in self.conn.execute(sql, args)]

    def vector_models(self) -> dict:
        """``{model_id: count}`` of stored vectors."""
        return {r[0]: r[1] for r in self.conn.execute(
            "SELECT model_id, count(*) FROM vector GROUP BY model_id ORDER BY model_id")}

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict:
        """``{chunk_id: chunk + title}`` for the given ids (missing ids are absent)."""
        out: dict = {}
        ids = list(dict.fromkeys(chunk_ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in self.conn.execute(
                    "SELECT c.*, p.title AS title FROM chunk c JOIN paper p ON p.paper_id = c.paper_id "
                    f"WHERE c.chunk_id IN ({','.join('?' * len(part))})", part):
                out[r["chunk_id"]] = _row_to_chunk(r)
        return out


class EmbedCache:
    """Process-independent embedding cache keyed by (model_id, text_sha256); float16 blobs.

    Lives outside any corpus (default ``~/.cache/paperparse/corpus/embed-cache.sqlite``), so a
    re-add, a second corpus or a repeated query never pays twice.
    """

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("CREATE TABLE IF NOT EXISTS emb(model_id TEXT NOT NULL, text_sha256 TEXT NOT NULL, "
                          "dim INTEGER NOT NULL, dtype TEXT NOT NULL, vec BLOB NOT NULL, created TEXT, "
                          "PRIMARY KEY(model_id, text_sha256))")
        self.conn.commit()

    def get_many(self, model_id: str, shas: Sequence[str]) -> dict:
        out: dict = {}
        ids = list(dict.fromkeys(shas))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for sha, dim, dtype, vec in self.conn.execute(
                    "SELECT text_sha256, dim, dtype, vec FROM emb WHERE model_id = ? "
                    f"AND text_sha256 IN ({','.join('?' * len(part))})", [model_id, *part]):
                out[sha] = (dim, dtype, vec)
        return out

    def put_many(self, model_id: str, items: Iterable[tuple[str, int, str, bytes]]) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO emb VALUES (?,?,?,?,?,?)",
                                  [(model_id, sha, dim, dtype, vec, now) for sha, dim, dtype, vec in items])

    def close(self) -> None:
        self.conn.close()


def open_db(path: str | Path) -> SqliteStore:
    return SqliteStore(path)


def index_paper(store, chunked: dict) -> dict:
    return store.replace_paper(chunked)
