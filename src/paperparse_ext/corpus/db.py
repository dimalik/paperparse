"""SQLite backend of the corpus store (FTS5 BM25). The only module that contains SQL.

FTS layouts. A database created by this version has ``chunk_fts(chunk_id, paper_id, kind UNINDEXED,
title, path, body, context)``: the record header ``title › section path › label`` is split into
the paper title and the rest (same tokens, so with weights title 2, path 2, body 1, context 1 the
scores equal the older two-column ``header, body`` layout with weights 2 / 1, which keeps working).
``context`` holds the mention context of table and figure records (PKG-176; ``chunk.context``, a
column added with ``ALTER`` on the first write to an older file). The tokenizer is chosen when the
file is created (``TOKENIZERS``; stored in ``meta.fts_tokenizer``).

Rich records (PKG-20261127-176) with their own FTS tables, never in ``chunk_fts`` (``OWN_FTS_KINDS``):
``cite_context`` rows live in ``chunk`` under the **cited** paper and in ``cite_fts(chunk_id, paper_id,
citing_paper_id, body)`` (``context_search``; ``exclude_citing`` drops the contexts written by given
citing papers, the citation hold-out); ``table_row`` rows in ``chunk`` and ``row_fts(chunk_id,
paper_id, table_object_id, body)`` (``row_search``). ``delete_paper`` removes the contexts where the
paper is cited or citing; ``replace_paper`` keeps the contexts other papers wrote about it (and
their vectors) and replaces the ones it writes (``chunked["cite_contexts"]``, inserted only when the
cited paper is in the file). That order dependence is intended: a context about a paper that is not
in the file yet is dropped, and comes in with the citing paper's next ``replace_paper`` (the bulk
path loads every paper first, then ``bulk_load_cites``). ``cite_src(citing_paper_id, chunk_id,
fts_rowid)`` is the indexed ownership map: deletes go through it (and ``cite_src_chunk``), never a
scan of ``cite_fts``. Deleting a context row deletes its vectors by chunk id. ``meta.n_chunks``,
``meta.kinds`` and the ``n_chunks`` count describe ``chunk_fts`` only (the planner's record count).

Scale (PKG-20261127-172): ``bulk_load`` + ``finish_bulk`` fill a fresh file in one pass;
``chunk_vocab`` (``fts5vocab``, row type) gives document frequencies for the query planner;
``chunk_df`` freezes the frequencies of common terms (doc ≥ ``DF_MIN_DOC``) at the bulk load and
is dropped on the first later change; ``paper_attr`` / ``paper_cat`` hold arXiv metadata for year
and category filters. BM25 re-scoring with other ``k1`` / ``b`` reads exactly what FTS5's own
``bm25()`` reads (``exact_bm25_inputs``): row lengths from ``chunk_fts_docsize``, the row count and
total length from the averages record, term positions from the file's own tokenizer.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Sequence

from .chunker import OWN_FTS_KINDS, SEP, index_text
from .ftsplan import DEFAULT_TOKENIZER, DEFAULT_WEIGHTS, TOKENIZERS

__all__ = ["SCHEMA", "SqliteStore", "EmbedCache", "open_db", "index_paper", "TOKENIZERS", "FTS_COLUMNS",
           "LEGACY_FTS_COLUMNS", "split_header", "QueryTimeout", "CARDS_DIR", "CARD_DB", "CARD_SCHEMA", "CARD_FILE_FORMAT",
           "card_db_path", "check_card_profile", "CardsUnavailable", "card_rows_digest", "write_card_db", "read_card_db", "read_card_texts", "card_db_content"]

SCHEMA = "paperparse-corpus/1"
FTS_COLUMNS = ("title", "path", "body", "context")
LEGACY_FTS_COLUMNS = ("header", "body")
_TOK = f"tokenize='{DEFAULT_TOKENIZER}'"  # used by lit/catalog.py

_DDL = """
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
  block_ids TEXT, header TEXT, body TEXT, text_embed TEXT, text_sha256 TEXT, n_tokens_est INTEGER, meta TEXT,
  context TEXT);
CREATE INDEX IF NOT EXISTS chunk_paper ON chunk(paper_id, kind, ordinal);
-- PKG-176: who wrote each citation context (cite_fts.citing_paper_id is UNINDEXED: no lookup by it).
CREATE TABLE IF NOT EXISTS cite_src(
  citing_paper_id TEXT NOT NULL, chunk_id TEXT NOT NULL, fts_rowid INTEGER NOT NULL,
  PRIMARY KEY(citing_paper_id, chunk_id)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS cite_src_chunk ON cite_src(chunk_id);
CREATE TABLE IF NOT EXISTS reference(
  paper_id TEXT NOT NULL, ref_id TEXT NOT NULL, ordinal INTEGER, text TEXT, page INTEGER, block_id TEXT,
  PRIMARY KEY(paper_id, ref_id));
-- One row per (record, embedder). Filled in phase I2; model id and dimension are kept per vector
-- so a change of embedder is visible and two models can coexist.
CREATE TABLE IF NOT EXISTS vector(
  chunk_id TEXT NOT NULL, paper_id TEXT NOT NULL, model_id TEXT NOT NULL, dim INTEGER NOT NULL,
  dtype TEXT NOT NULL, text_sha256 TEXT NOT NULL, vec BLOB NOT NULL, created TEXT,
  PRIMARY KEY(chunk_id, model_id));
-- PKG-172: arXiv metadata (meta/arxiv-meta.jsonl of PKG-171) for deterministic filters.
CREATE TABLE IF NOT EXISTS paper_attr(
  paper_id TEXT PRIMARY KEY, arxiv_id TEXT, version TEXT, year INTEGER, published TEXT, updated TEXT,
  primary_category TEXT, categories TEXT, authors TEXT, doi TEXT, journal_ref TEXT);
CREATE INDEX IF NOT EXISTS paper_attr_year ON paper_attr(year);
CREATE TABLE IF NOT EXISTS paper_cat(paper_id TEXT NOT NULL, category TEXT NOT NULL, PRIMARY KEY(paper_id, category));
CREATE INDEX IF NOT EXISTS paper_cat_category ON paper_cat(category);
"""


def _fts_ddl(tokenizer: str) -> str:
    tok = "tokenize=" + "'" + tokenizer.replace("'", "''") + "'"
    return (f"CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(chunk_id UNINDEXED, paper_id UNINDEXED, "
            f"kind UNINDEXED, title, path, body, context, {tok});\n"
            f"CREATE VIRTUAL TABLE IF NOT EXISTS reference_fts USING fts5(paper_id UNINDEXED, ref_id UNINDEXED, "
            f"text, {tok});\n"
            f"CREATE VIRTUAL TABLE IF NOT EXISTS cite_fts USING fts5(chunk_id UNINDEXED, paper_id UNINDEXED, "
            f"citing_paper_id UNINDEXED, body, {tok});\n"
            f"CREATE VIRTUAL TABLE IF NOT EXISTS row_fts USING fts5(chunk_id UNINDEXED, paper_id UNINDEXED, "
            f"table_object_id UNINDEXED, body, {tok});\n")


_VOCAB_DDL = "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vocab USING fts5vocab(chunk_fts, 'row');"

_TABLES = ("paper", "section", "chunk", "reference", "vector", "chunk_fts", "reference_fts", "paper_attr",
           "paper_cat", "cite_fts", "row_fts")
_ATTR_TABLES = ("paper_attr", "paper_cat")
_CHUNK_COLS = ("chunk_id", "paper_id", "kind", "ordinal", "section_id", "section_path", "page_start",
               "page_end", "bbox", "object_id", "block_ids", "header", "body", "text_embed", "text_sha256",
               "n_tokens_est", "meta", "context")
_JSON_COLS = {"section_path", "bbox", "block_ids", "meta"}
DF_MIN_DOC = 1000  # chunk_df keeps terms in at least this many records (rarer ones: chunk_vocab, cheap)
MAX_ROWS = 32_000  # bound of every caller-given size (SQLite variable limit)
_OWN_SQL = "(" + ",".join(f"'{k}'" for k in OWN_FTS_KINDS) + ")"  # kinds outside chunk_fts
_BULK_PRAGMAS = ("PRAGMA journal_mode=OFF", "PRAGMA synchronous=OFF", "PRAGMA cache_size=-2000000",
                 "PRAGMA temp_store=MEMORY")


class CardsUnavailable(Exception):
    """A card file that cannot be read as one (not SQLite, wrong schema, damaged): the card lists degrade."""


class QueryTimeout(Exception):
    """A query ran past the deadline set with ``SqliteStore.deadline``."""


def _j(v) -> str | None:
    return None if v is None else json.dumps(v, ensure_ascii=False)


def _row_to_chunk(row: sqlite3.Row) -> dict:
    d = dict(row)
    for k in _JSON_COLS & d.keys():
        if d[k] is not None:
            d[k] = json.loads(d[k])
    return d


def split_header(header: str, title: str) -> tuple[str, str]:
    """Indexed ``(title, path)`` columns of a record header (``index_text`` applied to the whole header
    first, so the two parts hold exactly the header's tokens)."""
    h = index_text(header or "")
    t = index_text(title or "")
    if t and h == t:
        return t, ""
    if t and h.startswith(t + SEP):
        return t, h[len(t) + len(SEP):]
    return "", h


class SqliteStore:
    PROGRESS_OPS = 1000  # VM steps between deadline checks
    def __init__(self, path: str | Path, *, tokenizer: str | None = None):
        if tokenizer is not None and tokenizer not in TOKENIZERS:
            raise ValueError(f"unknown tokenizer {tokenizer!r}; accepted: {list(TOKENIZERS)}")
        self.path = None if str(path) == ":memory:" else Path(path)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_DDL)
        if "added_at" not in {r[1] for r in self.conn.execute("PRAGMA table_info(paper)")}:  # PKG-148 files
            self.conn.execute("ALTER TABLE paper ADD COLUMN added_at TEXT")
        fresh = self.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'chunk_fts'").fetchone() is None
        stored = self.conn.execute("SELECT value FROM meta WHERE key = 'fts_tokenizer'").fetchone()
        if fresh:
            self.tokenizer = tokenizer or DEFAULT_TOKENIZER
        else:
            self.tokenizer = stored[0] if stored else DEFAULT_TOKENIZER
            if tokenizer is not None and tokenizer != self.tokenizer:
                raise ValueError(f"{path} was built with tokenizer {self.tokenizer!r}, not {tokenizer!r}")
        self.conn.executescript(_fts_ddl(self.tokenizer) + _VOCAB_DDL)  # IF NOT EXISTS: only what is missing
        self.fts_columns = tuple(r[1] for r in self.conn.execute("PRAGMA table_info(chunk_fts)"))[3:]
        self.legacy_fts = self.fts_columns == LEGACY_FTS_COLUMNS
        with self.conn:  # written only when different: opening a finished file leaves its bytes alone
            if self._meta("schema") != SCHEMA:
                self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema', ?)", (SCHEMA,))
            if fresh:
                self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('fts_tokenizer', ?)",
                                  (self.tokenizer,))
        self._bulk = False
        self._tok_ready = False
        self._ct_ready = False
        self._deadline: float | None = None
        self._has_df = self.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'chunk_df'").fetchone() is not None
        self._has_context = "context" in {r[1] for r in self.conn.execute("PRAGMA table_info(chunk)")}

    def close(self) -> None:
        self.conn.close()

    def counts(self) -> dict:
        return {t: self.conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in _TABLES}

    # ------------------------------------------------------------------ meta
    def _meta(self, key: str) -> str | None:
        r = self._execute("SELECT value FROM meta WHERE key = ?", (key,))
        return r[0][0] if r else None

    def _bump_meta(self, d_chunks: int) -> None:
        if d_chunks:
            self.conn.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT) WHERE key = 'n_chunks'",
                              (d_chunks,))

    def _drop_df(self) -> None:
        """Frozen statistics go on the first change of the file (C-rule): later lookups use chunk_vocab."""
        if self._has_df:
            self.conn.execute("DROP TABLE IF EXISTS chunk_df")
            self._has_df = False

    def kinds_present(self) -> set | None:
        """Record kinds in the file (``meta.kinds``, written by ``finish_bulk`` and kept up to date by
        ``replace_paper``); None when unknown (files not bulk-loaded)."""
        v = self._meta("kinds")
        return None if v is None else set(json.loads(v))

    def n_chunks(self) -> int:
        """Records in the index: ``meta.n_chunks`` (bulk-loaded files) or a count."""
        v = self._meta("n_chunks")
        if v is not None:
            return int(v)
        return self.conn.execute(f"SELECT count(*) FROM chunk WHERE kind NOT IN {_OWN_SQL}").fetchone()[0]

    # ------------------------------------------------------------------ writes
    def _delete_cites(self, rows: list) -> None:
        """Citation contexts ``[(chunk_id, fts_rowid)]``: chunk, vector, cite_fts and cite_src rows."""
        c = self.conn
        for i in range(0, len(rows), 500):
            part = rows[i:i + 500]
            ids = [r[0] for r in part]
            q = ",".join("?" * len(part))
            c.execute(f"DELETE FROM chunk WHERE chunk_id IN ({q})", ids)
            c.execute(f"DELETE FROM vector WHERE chunk_id IN ({q})", ids)
            c.execute(f"DELETE FROM cite_fts WHERE rowid IN ({q})", [r[1] for r in part])
            c.execute(f"DELETE FROM cite_src WHERE chunk_id IN ({q})", ids)

    def _delete(self, paper_id: str, *, keep_vectors: bool = False, keep_attrs: bool = False,
                keep_cited: bool = False) -> None:
        """Every row of the paper, and the citation contexts it wrote about other papers;
        ``keep_cited``: the contexts other papers wrote about it stay (a re-index of the paper)."""
        c = self.conn
        self._drop_df()
        if self._meta("n_chunks") is not None:
            n = c.execute(f"SELECT count(*) FROM chunk WHERE paper_id = ? AND kind NOT IN {_OWN_SQL}",
                          (paper_id,)).fetchone()[0]
            self._bump_meta(-n)
        # contexts it wrote (citing), then, unless kept, the contexts about it (cited): indexed lookups
        self._delete_cites(c.execute("SELECT chunk_id, fts_rowid FROM cite_src WHERE citing_paper_id = ?",
                                     (paper_id,)).fetchall())
        if not keep_cited:
            self._delete_cites(c.execute(
                "SELECT s.chunk_id, s.fts_rowid FROM chunk k CROSS JOIN cite_src s ON s.chunk_id = k.chunk_id "
                "WHERE k.paper_id = ? AND k.kind = 'cite_context'", (paper_id,)).fetchall())
        for t in _TABLES:
            if (keep_vectors and t == "vector") or (keep_attrs and t in _ATTR_TABLES) or t == "cite_fts":
                continue
            if keep_cited and t == "chunk":
                c.execute("DELETE FROM chunk WHERE paper_id = ? AND kind != 'cite_context'", (paper_id,))
            else:
                c.execute(f"DELETE FROM {t} WHERE paper_id = ?", (paper_id,))

    def delete_paper(self, paper_id: str) -> None:
        with self.conn:
            self._delete(paper_id)

    def _fts_row(self, ch: dict, pid: str, title: str) -> tuple:
        body = index_text(ch["body"] or "")
        if self.legacy_fts:  # no context column: the mention context is not searchable in these files
            return (ch["chunk_id"], pid, ch["kind"], index_text(ch["header"] or ""), body)
        t, p = split_header(ch["header"] or "", title)
        return (ch["chunk_id"], pid, ch["kind"], t, p, body, index_text(ch.get("context") or ""))

    def _insert_chunk_rows(self, chunks: list[dict]) -> None:
        if not self._has_context:  # a file written before PKG-176
            self.conn.execute("ALTER TABLE chunk ADD COLUMN context TEXT")
            self._has_context = True
        rows = [tuple(_j(ch.get(k)) if k in _JSON_COLS else ch.get(k) for k in _CHUNK_COLS) for ch in chunks]
        self.conn.executemany(f"INSERT INTO chunk({', '.join(_CHUNK_COLS)}) VALUES "
                              f"({','.join('?' * len(_CHUNK_COLS))})", rows)

    def _insert_cites(self, records: list[dict]) -> int:
        """Citation-context records (``paper_id`` = the cited paper) into ``chunk`` and ``cite_fts``."""
        if not records:
            return 0
        c = self.conn
        self._insert_chunk_rows(records)
        top = c.execute("SELECT rowid FROM cite_fts ORDER BY rowid DESC LIMIT 1").fetchone()
        base = top[0] if top else 0
        rows = [(base + 1 + i, r["chunk_id"], r["paper_id"], (r.get("meta") or {}).get("citing_paper_id"),
                 index_text(r["body"] or "")) for i, r in enumerate(records)]
        c.executemany("INSERT INTO cite_fts(rowid, chunk_id, paper_id, citing_paper_id, body) VALUES (?,?,?,?,?)", rows)
        c.executemany("INSERT INTO cite_src(citing_paper_id, chunk_id, fts_rowid) VALUES (?,?,?)",
                      [(x[3], x[1], x[0]) for x in rows])
        return len(records)

    def _insert(self, chunked: dict, now: str | None) -> int:
        """The inserts of one chunked paper (no delete, no vector step). Returns the record count."""
        p = chunked["paper"]
        pid = p["paper_id"]
        c = self.conn
        c.execute("INSERT INTO paper(paper_id, source_sha256, title, abstract, n_pages, schema, parser_name, "
                  "parser_version, recogniser, pipeline, indexed_at, added_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                  (pid, p["source_sha256"], p["title"], p["abstract"], p.get("n_pages"), p.get("schema"),
                   p.get("parser_name"), p.get("parser_version"), p.get("recogniser"),
                   _j(p.get("pipeline")), now, p.get("added_at") or now))
        c.executemany("INSERT INTO section VALUES (?,?,?,?,?,?,?,?)",
                      [(pid, s["id"], s.get("block_id"), s.get("title"), s.get("level"), s.get("number"),
                        s.get("page"), _j(s.get("path", []))) for s in chunked["sections"]])
        self._insert_chunk_rows(chunked["chunks"])
        main = [ch for ch in chunked["chunks"] if ch["kind"] not in OWN_FTS_KINDS]
        fts = [self._fts_row(ch, pid, p.get("title") or "") for ch in main]
        cols = ", ".join(("chunk_id", "paper_id", "kind", *self.fts_columns))
        c.executemany(f"INSERT INTO chunk_fts({cols}) VALUES ({','.join('?' * (3 + len(self.fts_columns)))})", fts)
        c.executemany("INSERT INTO row_fts(chunk_id, paper_id, table_object_id, body) VALUES (?,?,?,?)",
                      [(ch["chunk_id"], pid, (ch.get("meta") or {}).get("table_object_id"),
                        index_text(ch["body"] or "")) for ch in chunked["chunks"] if ch["kind"] == "table_row"])
        c.executemany("INSERT INTO reference VALUES (?,?,?,?,?,?)",
                      [(pid, r["ref_id"], r["ordinal"], r["text"], r["page"], r["block_id"])
                       for r in chunked["references"]])
        c.executemany("INSERT INTO reference_fts(paper_id, ref_id, text) VALUES (?,?,?)",
                      [(pid, r["ref_id"], r["text"]) for r in chunked["references"]])
        return len(main)

    def replace_paper(self, chunked: dict) -> dict:
        p = chunked["paper"]
        pid = p["paper_id"]
        c = self.conn
        with c:
            self._delete(pid, keep_vectors=True, keep_attrs=True, keep_cited=True)
            # A vector survives a re-index only if its record still exists with the same embedded text.
            c.execute("CREATE TEMP TABLE IF NOT EXISTS _keep(chunk_id TEXT, text_sha256 TEXT)")
            c.execute("DELETE FROM _keep")
            c.executemany("INSERT INTO _keep VALUES (?,?)",
                          [(ch["chunk_id"], ch["text_sha256"]) for ch in chunked["chunks"]])
            c.execute("INSERT INTO _keep SELECT chunk_id, text_sha256 FROM chunk WHERE paper_id = ? "
                      "AND kind = 'cite_context'", (pid,))  # contexts about it stay, and so do their vectors
            c.execute("DELETE FROM vector WHERE paper_id = ? AND NOT EXISTS (SELECT 1 FROM _keep k "
                      "WHERE k.chunk_id = vector.chunk_id AND k.text_sha256 = vector.text_sha256)", (pid,))
            n = self._insert(chunked, time.strftime("%Y-%m-%dT%H:%M:%S"))
            cites = [r for r in chunked.get("cite_contexts") or [] if self._has_paper(r["paper_id"])]
            n_cites = self._insert_cites(cites)
            if self._meta("n_chunks") is not None:
                self._bump_meta(n)
            kinds = self.kinds_present()
            new = {ch["kind"] for ch in chunked["chunks"] if ch["kind"] not in OWN_FTS_KINDS}
            if kinds is not None and not new <= kinds:  # a superset is always safe (see bm25_chunks)
                c.execute("UPDATE meta SET value = ? WHERE key = 'kinds'", (json.dumps(sorted(kinds | new)),))
        return {"paper": 1, "section": len(chunked["sections"]), "chunk": len(chunked["chunks"]),
                "reference": len(chunked["references"]), "cite_context": n_cites}

    def _has_paper(self, paper_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM paper WHERE paper_id = ?", (paper_id,)).fetchone() is not None

    def bulk_load_cites(self, records: Iterable[dict]) -> int:
        """Insert citation-context records (after every paper is loaded; the caller keeps only those
        whose cited paper is in the file). One transaction per call. Returns the count."""
        with self.conn:
            return self._insert_cites(list(records))

    def bulk_load(self, chunked_iter: Iterable[dict]) -> dict:
        """Insert chunked papers into a fresh file, one transaction per call (journal off, no fsync).
        No wall-clock value is written (``indexed_at`` / ``added_at`` stay empty), so equal input
        gives equal content. Raises ValueError when the file already has papers."""
        c = self.conn
        if not self._bulk:
            if c.execute("SELECT 1 FROM paper LIMIT 1").fetchone():
                raise ValueError("bulk_load needs a fresh database (paper has rows); use replace_paper")
            c.commit()
            for p in _BULK_PRAGMAS:
                c.execute(p)
            self._bulk = True
        out = {"paper": 0, "chunk": 0, "reference": 0, "section": 0}
        with c:
            for ch in chunked_iter:
                self._insert(ch, None)
                out["paper"] += 1
                out["chunk"] += len(ch["chunks"])
                out["reference"] += len(ch["references"])
                out["section"] += len(ch["sections"])
        return out

    def finish_bulk(self, *, loaded_at: str | None = None) -> dict:
        """FTS ``optimize``, the vocabulary table, ``meta`` counts, ``journal_mode=DELETE``, ``ANALYZE``.
        ``loaded_at`` (optional) is stored as ``meta.bulk_loaded_at``; the index stage passes none
        (no wall-clock value in its output)."""
        c = self.conn
        c.commit()
        t0 = time.monotonic()
        with c:
            c.execute("INSERT INTO chunk_fts(chunk_fts) VALUES('optimize')")
            c.execute("INSERT INTO reference_fts(reference_fts) VALUES('optimize')")
            c.execute("INSERT INTO cite_fts(cite_fts) VALUES('optimize')")
            c.execute("INSERT INTO row_fts(row_fts) VALUES('optimize')")
        t1 = time.monotonic()
        c.executescript(_VOCAB_DDL)
        n = c.execute(f"SELECT count(*) FROM chunk WHERE kind NOT IN {_OWN_SQL}").fetchone()[0]
        kinds = [r[0] for r in c.execute(f"SELECT DISTINCT kind FROM chunk WHERE kind NOT IN {_OWN_SQL} "
                                         "ORDER BY kind")]
        t3 = time.monotonic()
        with c:  # document frequencies as a table: fts5vocab counts a term by reading its whole doclist
            c.execute("DROP TABLE IF EXISTS chunk_df")
            c.execute("CREATE TABLE chunk_df(term TEXT PRIMARY KEY, doc INTEGER NOT NULL) WITHOUT ROWID")
            c.execute("INSERT INTO chunk_df SELECT term, doc FROM chunk_vocab WHERE doc >= ?", (DF_MIN_DOC,))
        df_s = time.monotonic() - t3
        self._has_df = True
        with c:
            c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('n_chunks', ?)", (str(n),))
            c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('kinds', ?)", (json.dumps(kinds),))
            if loaded_at is not None:
                c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('bulk_loaded_at', ?)", (loaded_at,))
        c.execute("PRAGMA journal_mode=DELETE")
        c.execute("PRAGMA synchronous=FULL")
        t2 = time.monotonic()
        c.execute("ANALYZE")
        c.commit()
        self._bulk = False
        return {"optimize_seconds": round(t1 - t0, 3), "analyze_seconds": round(time.monotonic() - t2, 3),
                "df_seconds": round(df_s, 3), "n_chunks": n}

    def journal_mode(self) -> str:
        return self.conn.execute("PRAGMA journal_mode").fetchone()[0]

    def set_attrs(self, rows: Iterable[dict]) -> int:
        """Upsert ``paper_attr`` / ``paper_cat`` from PKG-171 metadata records
        (``paper_id, arxiv_id, version_returned, year, published, updated, primary_category,
        categories, authors, doi, journal_ref``). One transaction."""
        n = 0
        c = self.conn
        with c:
            for r in rows:
                pid = r["paper_id"]
                cats = list(dict.fromkeys(x for x in (r.get("categories") or []) if x))
                c.execute("INSERT OR REPLACE INTO paper_attr VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          (pid, r.get("arxiv_id"), r.get("version_returned") or r.get("version"), r.get("year"),
                           r.get("published"), r.get("updated"), r.get("primary_category"), _j(cats),
                           _j(list(r.get("authors") or [])), r.get("doi"), r.get("journal_ref")))
                c.execute("DELETE FROM paper_cat WHERE paper_id = ?", (pid,))
                c.executemany("INSERT INTO paper_cat VALUES (?,?)", [(pid, x) for x in cats])
                n += 1
        return n

    def has_attrs(self) -> bool:
        return self.conn.execute("SELECT 1 FROM paper_attr LIMIT 1").fetchone() is not None

    def paper_attrs(self, paper_ids: Sequence[str]) -> dict:
        out: dict = {}
        ids = list(dict.fromkeys(paper_ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in self.conn.execute(f"SELECT * FROM paper_attr WHERE paper_id IN ({','.join('?' * len(part))})",
                                       part):
                d = dict(r)
                for k in ("categories", "authors"):
                    d[k] = json.loads(d[k]) if d[k] else []
                out[d["paper_id"]] = d
        return out

    @staticmethod
    def _filter_sql(filters: dict | None, col: str) -> tuple[str, list]:
        if not filters:
            return "", []
        sql, args = "", []
        yf, yt = filters.get("year_from"), filters.get("year_to")
        if yf is not None or yt is not None:
            cond, a = [], []
            if yf is not None:
                cond.append("year >= ?")
                a.append(int(yf))
            if yt is not None:
                cond.append("year <= ?")
                a.append(int(yt))
            sql += f" AND {col} IN (SELECT paper_id FROM paper_attr WHERE {' AND '.join(cond)})"
            args += a
        cats = filters.get("categories")
        if cats:
            sql += f" AND {col} IN (SELECT paper_id FROM paper_cat WHERE category IN ({','.join('?' * len(cats))}))"
            args += list(cats)
        return sql, args

    def filter_papers(self, paper_ids: Sequence[str], filters: dict | None) -> set:
        """The subset of ``paper_ids`` that matches ``filters`` (papers without ``paper_attr`` never match)."""
        ids = list(dict.fromkeys(paper_ids))
        if not filters:
            return set(ids)
        out: set = set()
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            fsql, fargs = self._filter_sql(filters, "a.paper_id")
            out |= {r[0] for r in self.conn.execute(
                f"SELECT a.paper_id FROM paper_attr a WHERE a.paper_id IN ({','.join('?' * len(part))}){fsql}",
                [*part, *fargs])}
        return out

    # ------------------------------------------------------------------ lexical reads
    def bm25_args(self, weights: dict | None) -> list[float]:
        """The ``bm25(chunk_fts, …)`` weights for this file's layout (UNINDEXED columns get 0)."""
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        if self.legacy_fts:
            if float(w["title"]) != float(w["path"]):
                raise ValueError("this index has the two-column FTS layout (header, body): bm25_weights "
                                 "title and path must be equal; rebuild it for separate weights")
            return [0.0, 0.0, 0.0, float(w["title"]), float(w["body"])]
        return [0.0, 0.0, 0.0, *(float(w[c]) for c in FTS_COLUMNS)]

    def column_weights(self, weights: dict | None) -> dict:
        """``{fts column: weight}`` for re-scoring."""
        return dict(zip(self.fts_columns, self.bm25_args(weights)[3:]))

    def bm25_chunks(self, fts_query: str, *, kinds: Sequence[str], paper_id: str | None,
                    limit: int, filters: dict | None = None, weights: dict | None = None,
                    with_fts: bool = False) -> list[dict]:
        # Rank inside chunk_fts alone, then fetch only the top rows; the order is bm25, then chunk_id,
        # as when joining first. Reading an UNINDEXED column (kind, chunk_id, paper_id) costs one
        # content-row lookup per match, most of the time of a large query; so when the requested kinds
        # cover every kind in the file (``meta.kinds``) the kind test is skipped and the top ``limit``
        # rows are ranked by bm25 alone. If the scores at the cut tie, the exact query decides.
        wargs = self.bm25_args(weights)
        rank = f"bm25(chunk_fts, {','.join('?' * len(wargs))})"
        where, wa = "chunk_fts MATCH ?", [fts_query]
        if paper_id is not None:
            where += " AND chunk_fts.paper_id = ?"
            wa.append(paper_id)
        fsql, fargs = self._filter_sql(filters, "chunk_fts.paper_id")
        where += fsql
        wa += fargs
        present = self.kinds_present()
        top = None
        if present is not None and present <= set(kinds):
            got = self._execute(f"SELECT chunk_fts.rowid, {rank} AS bm25 FROM chunk_fts WHERE {where} "
                                "ORDER BY bm25 LIMIT ?", [*wargs, *wa, limit + 1])
            if len(got) <= limit or got[limit - 1][1] != got[limit][1]:
                top = [(r[0], r[1]) for r in got[:limit]]
            else:  # a tie at the cut: every row with the cut score, then the smallest chunk ids of them
                cut = got[limit - 1][1]
                head = [(r[0], r[1]) for r in got if r[1] < cut]
                tied = [r[0] for r in self._execute(
                    f"SELECT rid FROM (SELECT chunk_fts.rowid AS rid, {rank} AS b FROM chunk_fts WHERE {where}) "
                    "WHERE b = ?", [*wargs, *wa, cut])]
                ids = []
                for i in range(0, len(tied), 500):
                    part = tied[i:i + 500]
                    ids += self._execute(f"SELECT chunk_id, rowid FROM chunk_fts WHERE rowid IN "
                                         f"({','.join('?' * len(part))})", part)
                top = head + [(rid, cut) for _, rid in sorted((r[0], r[1]) for r in ids)[:limit - len(head)]]
        if top is None:
            top = [(r[0], r[1]) for r in self._execute(
                f"SELECT chunk_fts.rowid, {rank} AS bm25, chunk_fts.chunk_id AS cid FROM chunk_fts WHERE {where} "
                f"AND chunk_fts.kind IN ({','.join('?' * len(kinds))}) ORDER BY bm25, cid LIMIT ?",
                [*wargs, *wa, *kinds, limit])]
        if not top:
            return []
        score = dict(top)
        sel = "f.rowid AS _rid, c.*, p.title AS title"
        if with_fts:
            sel += "".join(f", f.{col} AS _fts_{col}" for col in self.fts_columns)
        rows = []
        rids = list(score)
        for i in range(0, len(rids), 500):
            part = rids[i:i + 500]
            for r in self._execute(f"SELECT {sel} FROM chunk_fts f JOIN chunk c ON c.chunk_id = f.chunk_id "
                                   f"JOIN paper p ON p.paper_id = c.paper_id WHERE f.rowid IN "
                                   f"({','.join('?' * len(part))})", part):
                d = _row_to_chunk(r)
                d["bm25"] = score[d["_rid"]]
                if with_fts:
                    d["_fts"] = {col: d.pop(f"_fts_{col}") or "" for col in self.fts_columns}
                else:
                    d.pop("_rid")
                rows.append(d)
        rows.sort(key=lambda d: (d["bm25"], d["chunk_id"]))
        return rows

    # ------------------------------------------------------------------ exact BM25 inputs
    @staticmethod
    def _varints(blob: bytes) -> list[int]:
        out, v = [], 0
        for x in blob or b"":
            v = (v << 7) | (x & 0x7F)
            if not x & 0x80:
                out.append(v)
                v = 0
        return out

    def fts_totals(self) -> tuple[int, int]:
        """``(rows, tokens over all columns)`` of ``chunk_fts`` as FTS5's ``bm25()`` sees them: the
        averages record (``chunk_fts_data`` id 1: row count, then the total size of each column)."""
        r = self._execute("SELECT block FROM chunk_fts_data WHERE id = 1", ())
        v = self._varints(r[0][0]) if r else []
        return (v[0], sum(v[1:])) if v else (0, 0)

    def _phrase_doc(self, toks: list[str]) -> int:
        """Records containing the phrase (tokens adjacent, in one column), as FTS5 counts it for IDF."""
        q = '"' + " ".join(t.replace('"', '""') for t in toks) + '"'
        return self._execute("SELECT count(*) FROM chunk_fts WHERE chunk_fts MATCH ?", (q,))[0][0]

    def _token_doc(self, tok: str) -> int | None:
        r = None
        if self._has_df:  # frozen at finish_bulk for terms in >= DF_MIN_DOC records; dropped on any change
            try:
                r = self._execute("SELECT doc FROM chunk_df WHERE term = ?", (tok,))
            except sqlite3.OperationalError:  # another connection changed the file and dropped it
                self._has_df = False
                r = None
        if not r:
            r = self._execute("SELECT doc FROM chunk_vocab WHERE term = ?", (tok,))
        return r[0][0] if r else None

    def exact_bm25_inputs(self, rows: list[dict], terms: Sequence[str]) -> dict:
        """What FTS5's ``bm25()`` reads, for candidate ``rows`` (from ``bm25_chunks(with_fts=True)``) and
        query ``terms`` (each one phrase of the FTS query): ``N`` and ``avgdl`` from the averages record,
        ``dl`` = ``{rowid: tokens}`` from ``chunk_fts_docsize``, ``freq`` = ``{rowid: {term: {column:
        phrase count}}}`` from the rows' indexed text put through this file's tokenizer (a temporary FTS5
        table and its ``fts5vocab`` instance table; several tokens count only when adjacent), and ``df``
        = ``{term: records with the phrase}``."""
        c = self.conn
        terms = list(terms)
        qt = self._tokenize_terms(list(dict.fromkeys(terms)))
        n, total = self.fts_totals()
        cols = self.fts_columns
        if not self._ct_ready:
            tok = self.tokenizer.replace("'", "''")
            c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS temp._ct USING fts5({', '.join(cols)}, tokenize='{tok}')")
            c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp._ctv USING fts5vocab(temp, _ct, 'instance')")
            self._ct_ready = True
        rids = [r["_rid"] for r in rows]
        dl: dict = {}
        for i in range(0, len(rids), 500):
            part = rids[i:i + 500]
            for rid, sz in self._execute(f"SELECT id, sz FROM chunk_fts_docsize WHERE id IN "
                                         f"({','.join('?' * len(part))})", part):
                dl[rid] = sum(self._varints(sz))
        want = sorted({t for ts in qt.values() for t in ts})
        pos: dict = {}
        with c:
            c.execute("DELETE FROM temp._ct")
            c.executemany(f"INSERT INTO temp._ct(rowid, {', '.join(cols)}) VALUES (?{',?' * len(cols)})",
                          [(r["_rid"], *(r["_fts"][col] for col in cols)) for r in rows])
            for i in range(0, len(want), 500):
                part = want[i:i + 500]
                for term, doc, col, off in c.execute(
                        f"SELECT term, doc, col, offset FROM temp._ctv WHERE term IN ({','.join('?' * len(part))})",
                        part):
                    pos.setdefault((doc, col, term), set()).add(off)
            c.execute("DELETE FROM temp._ct")
        freq: dict = {}
        for rid in rids:
            fr = {}
            for term in dict.fromkeys(terms):
                ts = qt.get(term) or []
                if not ts:
                    continue
                per = {}
                for col in cols:
                    first = pos.get((rid, col, ts[0]), ())
                    k = sum(1 for o in first if all((o + j) in pos.get((rid, col, ts[j]), ()) for j in range(1, len(ts))))
                    if k:
                        per[col] = k
                if per:
                    fr[term] = per
            freq[rid] = fr
        df: dict = {}
        for term in dict.fromkeys(terms):
            ts = qt.get(term) or []
            if ts:
                d = self._token_doc(ts[0]) if len(ts) == 1 else self._phrase_doc(ts)
                df[term] = min(max(int(d or 0), 0), n)
        return {"N": n, "avgdl": (total / n) if n else 0.0, "dl": dl, "freq": freq, "df": df}

    def _tokenize_terms(self, terms: Sequence[str]) -> dict:
        """``{term: [FTS tokens]}``: each term put through this file's FTS5 tokenizer."""
        c = self.conn
        if not self._tok_ready:
            c.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS temp._qtok USING fts5(x, tokenize='"
                      f"{self.tokenizer.replace(chr(39), chr(39) * 2)}')")
            c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp._qtokv USING fts5vocab(temp, _qtok, 'instance')")
            self._tok_ready = True
        out: dict = {t: [] for t in terms}
        with c:
            c.executemany("INSERT INTO temp._qtok(rowid, x) VALUES (?, ?)", [(i + 1, t) for i, t in enumerate(terms)])
            for term, doc in c.execute("SELECT term, doc FROM temp._qtokv ORDER BY doc, offset"):
                out[terms[doc - 1]].append(term)
            c.execute("DELETE FROM temp._qtok")
        return out

    def term_stats(self, terms: Sequence[str]) -> dict:
        """``{term: doc}`` = records containing the term after the file's tokenizer (``chunk_df`` while
        valid, else ``chunk_vocab``); a term the tokenizer splits into several tokens (a phrase) gets the
        sum of its tokens' counts (the postings FTS5 reads for it; the exact phrase count is only needed by
        ``exact_bm25_inputs``). Each count is clamped to the record count; unknown terms are absent."""
        terms = list(dict.fromkeys(terms))
        if not terms:
            return {}
        toks = self._tokenize_terms(terms)
        n = self.n_chunks()
        cache: dict = {}
        out: dict = {}
        for t in terms:
            ts = toks[t]
            if not ts:
                continue
            if len(ts) == 1:
                if ts[0] not in cache:
                    cache[ts[0]] = self._token_doc(ts[0])
                d = cache[ts[0]]
            else:  # a phrase: the planner's cost is the postings of all its tokens (exact count: exact_bm25_inputs)
                docs = []
                for x in ts:
                    if x not in cache:
                        cache[x] = self._token_doc(x)
                    docs.append(cache[x])
                d = sum(min(int(x), n) for x in docs) if all(docs) else None
            if d:
                out[t] = int(d) if len(ts) > 1 else min(int(d), n)
        return out

    def vocab_summary(self, top: int = 20) -> dict:
        """``{size, top: [{term, doc}]}`` over ``chunk_vocab`` (one pass)."""
        import heapq
        n = [0]

        def rows():
            for term, doc in self.conn.execute("SELECT term, doc FROM chunk_vocab ORDER BY term"):
                n[0] += 1
                yield term, doc

        # nlargest equals sorted(..., reverse=True)[:top]: ties keep vocabulary (term) order
        best = heapq.nlargest(top, rows(), key=lambda x: x[1])
        return {"size": n[0], "top": [{"term": t, "doc": d} for t, d in best]}

    # ------------------------------------------------------------------ timeouts
    @contextmanager
    def deadline(self, seconds: float):
        """Queries inside the block raise ``QueryTimeout`` after ``seconds`` (sqlite progress handler)."""
        end = time.monotonic() + seconds
        self._deadline = end
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, self.PROGRESS_OPS)
        try:
            yield
        finally:
            self.conn.set_progress_handler(None, 0)
            self._deadline = None

    def _execute(self, sql: str, args) -> list:
        """All rows of a read query; an interrupt by ``deadline`` (at execute or fetch) is ``QueryTimeout``."""
        try:
            return self.conn.execute(sql, args).fetchall()
        except sqlite3.OperationalError as e:
            if getattr(self, "_deadline", None) is not None and "interrupted" in str(e):
                raise QueryTimeout(str(e)) from e
            raise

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

    def _own_fts(self, table: str, fts_query: str, where: str, args: list, limit: int) -> list[dict]:
        """Top ``limit`` rows of ``cite_fts`` / ``row_fts`` by ``bm25``, then chunk id (ranked inside the
        FTS table first; a tie at the cut is decided by chunk id), joined to ``chunk`` and ``paper``."""
        limit = max(1, min(int(limit), MAX_ROWS))
        base = f"FROM {table} WHERE {table} MATCH ?{where}"
        got = self._execute(f"SELECT rowid, bm25({table}) AS b {base} ORDER BY b LIMIT ?", [fts_query, *args, limit + 1])
        if len(got) > limit and got[limit - 1][1] == got[limit][1]:
            cut = got[limit - 1][1]
            head = [(r[0], r[1]) for r in got if r[1] < cut]
            tied = [r[0] for r in self._execute(f"SELECT rid FROM (SELECT rowid AS rid, bm25({table}) AS b {base}) "
                                                "WHERE b = ?", [fts_query, *args, cut])]
            ids = []
            for i in range(0, len(tied), 500):
                part = tied[i:i + 500]
                ids += self._execute(f"SELECT chunk_id, rowid FROM {table} WHERE rowid IN ({','.join('?' * len(part))})",
                                     part)
            top = head + [(rid, cut) for _, rid in sorted((r[0], r[1]) for r in ids)[:limit - len(head)]]
        else:
            top = [(r[0], r[1]) for r in got[:limit]]
        score = dict(top)
        rows = []
        rids = list(score)
        for i in range(0, len(rids), 500):
            part = rids[i:i + 500]
            for r in self._execute(f"SELECT f.rowid AS _rid, c.*, p.title AS title FROM {table} f JOIN chunk c "
                                   f"ON c.chunk_id = f.chunk_id JOIN paper p ON p.paper_id = c.paper_id "
                                   f"WHERE f.rowid IN ({','.join('?' * len(part))})", part):
                d = _row_to_chunk(r)
                d["bm25"] = score[d.pop("_rid")]
                rows.append(d)
        rows.sort(key=lambda d: (d["bm25"], d["chunk_id"]))
        return rows

    def context_search(self, fts_query: str, *, limit: int, exclude_citing=None) -> list[dict]:
        """Citation contexts matching ``fts_query`` (records of the **cited** paper; ``meta`` holds
        ``citing_paper_id``), best first. ``exclude_citing``: a paper id or ids whose contexts are left
        out (at most ``MAX_ROWS``)."""
        ex = [exclude_citing] if isinstance(exclude_citing, str) else list(dict.fromkeys(exclude_citing or []))
        if len(ex) > MAX_ROWS:
            raise ValueError(f"exclude_citing holds {len(ex)} ids; at most {MAX_ROWS}")
        where = f" AND citing_paper_id NOT IN ({','.join('?' * len(ex))})" if ex else ""
        return self._own_fts("cite_fts", fts_query, where, ex, limit)

    def row_search(self, fts_query: str, *, limit: int, paper_id: str | None = None) -> list[dict]:
        """Table-row records matching ``fts_query``, best first (``meta`` holds ``row`` and
        ``table_object_id``); ``paper_id`` restricts to one paper."""
        where, args = (" AND paper_id = ?", [paper_id]) if paper_id is not None else ("", [])
        return self._own_fts("row_fts", fts_query, where, args, limit)

    def get_chunk(self, chunk_id: str) -> dict | None:
        r = self.conn.execute("SELECT * FROM chunk WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return _row_to_chunk(r) if r else None

    def cite_context_between(self, citing_paper_id: str, cited_paper_id: str) -> dict | None:
        """The first citation context (``cite_context`` record; lowest ordinal, then chunk id) that
        ``citing_paper_id`` wrote about ``cited_paper_id``, or None (PKG-183). ``cite_src`` rows of the
        citing paper (its primary-key prefix) joined to ``chunk``."""
        return _cite_context_between(self.conn, citing_paper_id, cited_paper_id)

    def list_papers(self, *, match: str | None, limit: int) -> list[dict]:
        sql = "SELECT paper_id, title, n_pages, added_at FROM paper"
        args: list = []
        if match:
            sql += " WHERE instr(lower(coalesce(title, '')), lower(?)) > 0"
            args.append(match)
        sql += " ORDER BY added_at DESC, paper_id LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.conn.execute(sql, args)]

    def paper_titles(self) -> dict:
        """``{paper_id: title}`` of every paper (for the index stage's checks)."""
        return {r[0]: r[1] or "" for r in self.conn.execute("SELECT paper_id, title FROM paper ORDER BY paper_id")}

    def passages(self, paper_id: str) -> list[dict]:
        """``{chunk_id, body}`` of the paper's passages by ordinal."""
        return [dict(r) for r in self.conn.execute(
            "SELECT chunk_id, body FROM chunk WHERE paper_id = ? AND kind = 'passage' ORDER BY ordinal", (paper_id,))]

    def passage_neighbours(self, paper_id: str, ordinal: int) -> tuple[str | None, str | None]:
        q = ("SELECT chunk_id FROM chunk WHERE paper_id = ? AND kind = 'passage' AND ordinal {} ? "
             "ORDER BY ordinal {} LIMIT 1")
        prev = self.conn.execute(q.format("<", "DESC"), (paper_id, ordinal)).fetchone()
        nxt = self.conn.execute(q.format(">", "ASC"), (paper_id, ordinal)).fetchone()
        return (prev[0] if prev else None, nxt[0] if nxt else None)

    def canonical_lines(self):
        """Every stored row in a fixed order as JSON lines (schema, tables, FTS content, vocabulary):
        the logical content of the file, independent of SQLite's page layout. Golden tests hash it."""
        for r in self.conn.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' "
                                   "ORDER BY name"):
            yield json.dumps(["schema", *r], ensure_ascii=False)
        order = {"meta": "key", "paper": "paper_id", "section": "paper_id, section_id", "chunk": "chunk_id",
                 "reference": "paper_id, ref_id", "vector": "chunk_id, model_id",
                 "paper_attr": "paper_id", "paper_cat": "paper_id, category", "chunk_fts": "rowid",
                 "reference_fts": "rowid", "cite_fts": "rowid", "row_fts": "rowid",
                 "cite_src": "citing_paper_id, chunk_id"}
        self._has_df = self.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'chunk_df'").fetchone() is not None
        if self._has_df:  # checked now: another connection may have dropped it
            order["chunk_df"] = "term"
        for t, o in order.items():
            sel = "rowid, *" if t.endswith("_fts") else "*"
            for r in self.conn.execute(f"SELECT {sel} FROM {t} ORDER BY {o}"):
                yield json.dumps([t, *[x.hex() if isinstance(x, bytes) else x for x in r]], ensure_ascii=False)
        for r in self.conn.execute("SELECT term, doc, cnt FROM chunk_vocab ORDER BY term"):
            yield json.dumps(["chunk_vocab", *r], ensure_ascii=False)

    # ------------------------------------------------------------------ vectors (phase I2)
    def chunks_for_embedding(self, model_id: str, *, paper_id: str | None = None,
                             kinds: Sequence[str] | None = None) -> list[dict]:
        """Records (not references) with no vector for ``model_id`` or a vector of an older text;
        ``kinds`` (default: every kind except ``OWN_FTS_KINDS``, which are not embedded here)."""
        sql = ("SELECT c.chunk_id, c.paper_id, c.text_embed, c.text_sha256 FROM chunk c "
               "LEFT JOIN vector v ON v.chunk_id = c.chunk_id AND v.model_id = ? "
               "WHERE (v.chunk_id IS NULL OR v.text_sha256 != c.text_sha256)")
        args: list = [model_id]
        if kinds is None:
            sql += f" AND c.kind NOT IN {_OWN_SQL}"
        else:
            sql += f" AND c.kind IN ({','.join('?' * len(kinds))})"
            args.extend(kinds)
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

    # ------------------------------------------------------------------ dense search (PKG-174)
    def dense_search(self, model_id: str, qvec, *, kinds: Sequence[str], paper_id: str | None = None,
                     filters: dict | None = None, limit: int = 50, params: dict | None = None,
                     info: dict | None = None) -> list[tuple[str, float]]:
        """Vector shards ``<dir of this file>/vectors/<slug>/`` present: ``vindex`` (first stage or exact
        shards, filters applied); else today's exact search over ``load_vectors`` (filters not applied:
        ``info['filtered']`` is False). See ``Store.dense_search``."""
        info = {} if info is None else info
        p = params or {}
        if self.path is not None:
            from . import vindex  # NumPy only; FAISS is imported only for a first stage
            di = vindex.open_index(self.path.parent, model_id, prefer=p.get("first_stage"), key=p.get("ann_key"),
                                   vector_set=p.get("vector_set"), store=self)
            if di is not None:
                return vindex.dense_search(di, self, qvec, kinds=kinds, paper_id=paper_id, filters=filters,
                                           limit=limit, params=p, info=info)
        elif p.get("vector_set"):
            from .store import DenseRefused
            raise DenseRefused(f"no vector set {p['vector_set']} for an in-memory store")
        if p.get("first_stage") not in (None, "auto", "flat") or p.get("ann_key"):
            from .store import DenseRefused
            raise DenseRefused(f"first stage {p.get('first_stage') or p.get('ann_key')} needs vector shards; "
                               f"{model_id} has only stored vectors")
        info.update(first_stage="table", exact=True, filtered=False, path="exact")
        rows = self.load_vectors(model_id, kinds=kinds, paper_id=paper_id)
        if not rows:
            info["unavailable"] = f"no vectors for {model_id}"
            return []
        q = qvec() if callable(qvec) else qvec
        from .vectors import dense_top
        return dense_top(rows, q, limit)

    def iter_chunk_info(self, batch: int = 100_000):
        """``(chunk_ids, paper_ids, kinds, text_sha256s)`` lists over every record (the row map source)."""
        cur = self.conn.execute("SELECT chunk_id, paper_id, kind, text_sha256 FROM chunk")
        while True:
            rows = cur.fetchmany(batch)
            if not rows:
                return
            yield [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], [r[3] or "" for r in rows]

    def chunk_shas(self, chunk_ids: Sequence[str]) -> dict:
        """``{chunk_id: text_sha256}`` of the records that exist."""
        out: dict = {}
        ids = list(dict.fromkeys(chunk_ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            out.update({r[0]: r[1] for r in self.conn.execute(
                f"SELECT chunk_id, text_sha256 FROM chunk WHERE chunk_id IN ({','.join('?' * len(part))})", part)})
        return out

    def papers_matching(self, filters: dict | None) -> list[str]:
        """Every paper id whose attributes match ``filters`` (papers without ``paper_attr`` never match)."""
        fsql, fargs = self._filter_sql(filters, "a.paper_id")
        return [r[0] for r in self.conn.execute(f"SELECT a.paper_id FROM paper_attr a WHERE 1{fsql} "
                                                "ORDER BY a.paper_id", fargs)]

    def chunks_for_delta(self, *, paper_id: str | None = None) -> list[dict]:
        """Records for a delta embed: ``chunk_id, paper_id, kind, text_embed, text_sha256, meta``."""
        sql = "SELECT chunk_id, paper_id, kind, text_embed, text_sha256, meta FROM chunk"
        args: list = []
        if paper_id is not None:
            sql += " WHERE paper_id = ?"
            args.append(paper_id)
        sql += " ORDER BY paper_id, kind, ordinal"
        out = []
        for r in self.conn.execute(sql, args):
            d = dict(r)
            d["meta"] = json.loads(d["meta"]) if d["meta"] else {}
            out.append(d)
        return out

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

    # ------------------------------------------------------------------ paper cards (PKG-178)
    # A profile's card file (``cards/<profile>/cards.sqlite`` beside this file) is read through its own
    # read-only connection (``file:…?mode=ro``, no DDL, ``card_meta.schema`` checked; reopened when the
    # file is replaced). ``put_cards`` writes through a separate writable connection (in memory for an
    # in-memory store). A file that is not a card file raises ``CardsUnavailable``.
    def cards_dir(self) -> Path | None:
        """``<dir of this file>/cards`` (None for an in-memory store)."""
        return None if self.path is None else self.path.parent / CARDS_DIR

    def _card_conn(self, profile: str, *, create: bool = False) -> sqlite3.Connection | None:
        check_card_profile(profile)
        rw = self.__dict__.setdefault("_card_rw", {})
        if profile in rw:
            return rw[profile]
        if create:
            if self.path is None:
                con = sqlite3.connect(":memory:")
            else:
                p = card_db_path(self.path.parent, profile)
                p.parent.mkdir(parents=True, exist_ok=True)
                con = sqlite3.connect(str(p))
            con.executescript(_card_ddl("main", DEFAULT_TOKENIZER))
            with con:
                con.execute("INSERT OR REPLACE INTO card_meta(key, value) VALUES ('schema', ?)", (CARD_SCHEMA,))
                con.execute("INSERT OR REPLACE INTO card_meta(key, value) VALUES ('profile', ?)", (profile,))
            rw[profile] = con
            return con
        if self.path is None:
            return None
        p = card_db_path(self.path.parent, profile)
        ro = self.__dict__.setdefault("_card_ro", {})
        try:
            st = p.stat()
        except FileNotFoundError:
            old = ro.pop(profile, None)
            if old is not None:
                old[0].close()
            return None
        key = (st.st_ino, st.st_size, st.st_mtime_ns)
        if profile in ro and ro[profile][1] == key:
            return ro[profile][0]
        if profile in ro:
            ro.pop(profile)[0].close()
        try:
            con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            got = con.execute("SELECT value FROM card_meta WHERE key = 'schema'").fetchone()
        except sqlite3.DatabaseError as e:
            raise CardsUnavailable(f"cards/{profile}/{CARD_DB} is not a card file ({e})") from e
        if not got or got[0] != CARD_SCHEMA:
            con.close()
            raise CardsUnavailable(f"cards/{profile}/{CARD_DB}: schema {got[0] if got else None!r}, "
                                   f"expected {CARD_SCHEMA}")
        ro[profile] = (con, key)
        return con

    def _card_query(self, profile: str, sql: str, args) -> list | None:
        con = self._card_conn(profile)
        if con is None:
            return None
        try:
            return con.execute(sql, args).fetchall()
        except sqlite3.DatabaseError as e:
            raise CardsUnavailable(f"cards/{profile}/{CARD_DB}: {e}") from e

    def card_profiles(self) -> list[str]:
        """Card profiles present (files under ``cards/``, or written in memory), sorted."""
        out = set(self.__dict__.get("_card_rw", {}))
        d = self.cards_dir()
        if d is not None and d.is_dir():
            out |= {p.parent.name for p in d.glob(f"*/{CARD_DB}") if CARD_PROFILE_RE.match(p.parent.name)}
        return sorted(out)

    def put_cards(self, rows: Iterable[dict]) -> int:
        """Upsert card rows ``{paper_id, profile, text, text_sha256, fidelity}`` (a paper's earlier card of
        that profile is replaced). The stage writes fresh files with ``write_card_db`` instead."""
        by: dict = {}
        for r in rows:
            by.setdefault(r["profile"], []).append(r)
        n = 0
        for prof, rs in sorted(by.items()):
            con = self._card_conn(prof, create=True)
            with con:
                for r in rs:
                    old = con.execute("SELECT rowid FROM card WHERE paper_id = ?", (r["paper_id"],)).fetchone()
                    if old is not None:
                        con.execute("DELETE FROM card_fts WHERE rowid = ?", (old[0],))
                        con.execute("DELETE FROM card WHERE rowid = ?", (old[0],))
                    cur = con.execute("INSERT INTO card(paper_id, profile, text, text_sha256, fidelity) VALUES (?,?,?,?,?)",
                                      (r["paper_id"], prof, r["text"], r["text_sha256"], r["fidelity"]))
                    con.execute("INSERT INTO card_fts(rowid, paper_id, profile, text) VALUES (?,?,?,?)",
                                (cur.lastrowid, r["paper_id"], prof, r["text"]))
                    n += 1
                con.execute("DELETE FROM card_meta WHERE key = 'digest'")  # no longer the stage's set
        return n

    def card_search(self, fts_query: str, *, profile: str, limit: int, paper_id: str | None = None) -> list[dict]:
        """Cards of ``profile`` matching ``fts_query`` best first: ``{paper_id, bm25, fidelity}`` ordered by
        ``bm25`` then ``paper_id`` (every match is ranked, so a tie at the cut is decided by paper id).
        Filters and the papers of this file are the caller's (the card file is separate). ``[]`` when the
        profile has no cards."""
        limit = max(1, min(int(limit), MAX_ROWS))
        where, args = ("", [fts_query])
        if paper_id is not None:
            where, args = " AND c.paper_id = ?", [fts_query, paper_id]
        got = self._card_query(profile, "SELECT c.paper_id, bm25(card_fts) AS b, c.fidelity FROM card_fts JOIN card c "
                                        f"ON c.rowid = card_fts.rowid WHERE card_fts MATCH ?{where} "
                                        "ORDER BY b, c.paper_id LIMIT ?", [*args, limit])
        return [{"paper_id": r[0], "bm25": r[1], "fidelity": r[2]} for r in got or []]

    def get_cards(self, paper_ids: Sequence[str], profile: str) -> dict:
        """``{paper_id: {text, text_sha256, fidelity}}`` of the given papers' cards of ``profile``."""
        out: dict = {}
        ids = list(dict.fromkeys(paper_ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            got = self._card_query(profile, "SELECT paper_id, text, text_sha256, fidelity FROM card WHERE paper_id "
                                            f"IN ({','.join('?' * len(part))})", part)
            for r in got or []:
                out[r[0]] = {"text": r[1], "text_sha256": r[2], "fidelity": r[3]}
        return out

    def card_digest(self, profile: str) -> str | None:
        """The card set's digest written by ``write_card_db`` (None: no cards, or changed by ``put_cards``)."""
        got = self._card_query(profile, "SELECT value FROM card_meta WHERE key = 'digest'", [])
        return got[0][0] if got else None

    def papers_present(self, paper_ids: Sequence[str]) -> set:
        """The subset of ``paper_ids`` that are papers of this file."""
        out: set = set()
        ids = list(dict.fromkeys(paper_ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            out |= {r[0] for r in self.conn.execute(
                f"SELECT paper_id FROM paper WHERE paper_id IN ({','.join('?' * len(part))})", part)}
        return out

    def papers_for_cards(self) -> list[dict]:
        """``{paper_id, title, abstract}`` of every paper, by paper id (the parsed title and abstract)."""
        return [dict(r) for r in self.conn.execute("SELECT paper_id, title, abstract FROM paper ORDER BY paper_id")]

    # ------------------------------------------------------------------ records by paper / object (PKG-178)
    def paper_records(self, paper_ids: Sequence[str]) -> dict:
        """``{paper_id: the paper's ``paper`` record + title}`` (title and abstract record)."""
        out: dict = {}
        ids = list(dict.fromkeys(paper_ids))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in self.conn.execute(
                    "SELECT c.*, p.title AS title FROM chunk c JOIN paper p ON p.paper_id = c.paper_id "
                    f"WHERE c.kind = 'paper' AND c.paper_id IN ({','.join('?' * len(part))}) "
                    "ORDER BY c.paper_id, c.ordinal", part):
                out.setdefault(r["paper_id"], _row_to_chunk(r))
        return out

    def object_records(self, kind: str, pairs: Sequence[tuple[str, str]]) -> dict:
        """``{(paper_id, object_id): record + title}`` of the ``kind`` record of each object (first by ordinal)."""
        out: dict = {}
        want = list(dict.fromkeys((p, o) for p, o in pairs))
        for pid in sorted({p for p, _ in want}):
            objs = [o for p, o in want if p == pid]
            for i in range(0, len(objs), 500):
                part = objs[i:i + 500]
                for r in self.conn.execute(
                        "SELECT c.*, p.title AS title FROM chunk c JOIN paper p ON p.paper_id = c.paper_id "
                        f"WHERE c.paper_id = ? AND c.kind = ? AND c.object_id IN ({','.join('?' * len(part))}) "
                        "ORDER BY c.ordinal", [pid, kind, *part]):
                    out.setdefault((pid, r["object_id"]), _row_to_chunk(r))
        return out

    def has_kind(self, kind: str) -> bool:
        """Whether any record of ``kind`` exists (own-FTS kinds: their FTS table, no scan of ``chunk``)."""
        own = {"cite_context": "cite_fts", "table_row": "row_fts"}.get(kind)
        if own:
            return self.conn.execute(f"SELECT 1 FROM {own} LIMIT 1").fetchone() is not None
        present = self.kinds_present()
        if present is not None:
            return kind in present
        return self.conn.execute("SELECT 1 FROM chunk WHERE kind = ? LIMIT 1", (kind,)).fetchone() is not None

    # ------------------------------------------------------------------ facets (PKG-178)
    def facet_papers(self, pairs: Sequence[tuple[str, str]], limit: int | None = None) -> dict | None:
        """Matched facet values (stored form, document frequency) of ``(kind, value)`` pairs from
        ``enrich.sqlite`` beside this file, through ``enrich.store.facet_postings``. None when there is no
        facet table (no enrich profile)."""
        if self.path is None:
            return None
        from ..enrich import store as enrich_store
        return enrich_store.facet_postings(self.path.parent, pairs, limit=limit)

    def facet_scores(self, weights: dict, paper_ids: Sequence[str], *, keywords_in_text: bool = False) -> dict | None:
        """``{paper_id: Σ weight of the values it holds}`` (summed in SQL), ``paper_ids`` only;
        ``keywords_in_text``: keyword values only where ``facet.in_text = 1``."""
        if self.path is None:
            return None
        from ..enrich import store as enrich_store
        return enrich_store.facet_paper_scores(self.path.parent, weights, paper_ids, keywords_in_text=keywords_in_text)

    def facet_holdings(self, values, paper_ids: Sequence[str], *, keywords_in_text: bool = False) -> list | None:
        """``(paper_id, kind, norm, name)`` of the values held by ``paper_ids``."""
        if self.path is None:
            return None
        from ..enrich import store as enrich_store
        return enrich_store.facet_paper_rows(self.path.parent, values, paper_ids, keywords_in_text=keywords_in_text)

    def facet_in_text_known(self) -> bool | None:
        if self.path is None:
            return None
        from ..enrich import store as enrich_store
        return enrich_store.facet_in_text_known(self.path.parent)


# --- paper cards (PKG-20261127-178) ----------------------------------------------------------------
# One SQLite file per card profile, ``cards/<profile>/cards.sqlite`` beside ``corpus.sqlite``: the
# lexical stage owns ``corpus.sqlite`` byte for byte (its manifest records the file's sha256), so the
# cards stage never writes into it; ``SqliteStore`` attaches a profile's file when it is searched. One
# file per profile also keeps BM25's statistics (row count, average length) per profile.
CARDS_DIR = "cards"
CARD_DB = "cards.sqlite"
CARD_SCHEMA = "paperparse-cards/1"
CARD_FILE_FORMAT = "2"  # card_meta.format; = index.layout.CARDS_FORMAT (2: no keyword_in_text table)
CARD_PROFILE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def check_card_profile(profile: str) -> str:
    if not isinstance(profile, str) or not CARD_PROFILE_RE.match(profile):
        raise ValueError(f"bad card profile {profile!r}")
    return profile


def card_db_path(corpus: str | Path, profile: str) -> Path:
    return Path(corpus) / CARDS_DIR / check_card_profile(profile) / CARD_DB


def _card_ddl(schema: str, tokenizer: str) -> str:
    tok = "tokenize=" + "'" + tokenizer.replace("'", "''") + "'"
    return (f"CREATE TABLE IF NOT EXISTS {schema}.card_meta(key TEXT PRIMARY KEY, value TEXT);\n"
            f"CREATE TABLE IF NOT EXISTS {schema}.card(paper_id TEXT NOT NULL UNIQUE, profile TEXT NOT NULL, "
            "text TEXT NOT NULL, text_sha256 TEXT NOT NULL, fidelity TEXT NOT NULL);\n"
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {schema}.card_fts USING fts5(paper_id UNINDEXED, "
            f"profile UNINDEXED, text, {tok});\n")


def card_rows_digest(rows: Iterable[dict]) -> str:
    """sha256 over ``paper_id, text_sha256, fidelity`` lines in paper-id order (the content of a card set)."""
    import hashlib
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["paper_id"]):
        h.update(f"{r['paper_id']}\t{r['text_sha256']}\t{r['fidelity']}\n".encode("utf-8"))
    return h.hexdigest()


def write_card_db(path: str | Path, profile: str, rows: Iterable[dict], *,
                  tokenizer: str = DEFAULT_TOKENIZER) -> dict:
    """A fresh card file for one profile (``path`` must not exist): rows in paper-id order, the FTS
    index optimised, ``card_meta`` = schema, profile, tokenizer, n, digest. Equal rows give equal
    bytes (no wall-clock value). Returns ``{n, digest}``."""
    path = Path(path)
    if path.exists():
        raise ValueError(f"{path} exists; write_card_db makes a fresh file")
    rows = sorted(rows, key=lambda r: r["paper_id"])
    if any(r["profile"] != profile for r in rows):
        raise ValueError(f"every row must be of profile {profile}")
    digest = card_rows_digest(rows)
    con = sqlite3.connect(str(path))
    try:
        con.executescript(_card_ddl("main", tokenizer))
        with con:
            for i, r in enumerate(rows, 1):
                con.execute("INSERT INTO card(rowid, paper_id, profile, text, text_sha256, fidelity) VALUES (?,?,?,?,?,?)",
                            (i, r["paper_id"], profile, r["text"], r["text_sha256"], r["fidelity"]))
                con.execute("INSERT INTO card_fts(rowid, paper_id, profile, text) VALUES (?,?,?,?)",
                            (i, r["paper_id"], profile, r["text"]))
            con.execute("INSERT INTO card_fts(card_fts) VALUES ('optimize')")
            con.executemany("INSERT INTO card_meta(key, value) VALUES (?, ?)",
                            [("schema", CARD_SCHEMA), ("format", CARD_FILE_FORMAT), ("profile", profile),
                             ("tokenizer", tokenizer), ("n", str(len(rows))), ("digest", digest)])
        con.execute("VACUUM")
    finally:
        con.close()
    return {"n": len(rows), "digest": digest}


def read_card_db(path: str | Path) -> dict:
    """What a card file holds, for the stage's checks: ``{meta, rows: [{paper_id, text_sha256, fidelity,
    chars}], fts_rows, fts_ids}``."""
    con = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        meta = {r[0]: r[1] for r in con.execute("SELECT key, value FROM card_meta")}
        rows = [{"paper_id": r[0], "text_sha256": r[1], "fidelity": r[2], "chars": r[3]} for r in con.execute(
            "SELECT paper_id, text_sha256, fidelity, length(text) FROM card ORDER BY paper_id")]
        fts = [r[0] for r in con.execute("SELECT paper_id FROM card_fts ORDER BY paper_id")]
    finally:
        con.close()
    return {"meta": meta, "rows": rows, "fts_rows": len(fts), "fts_ids": fts}


def card_db_content(path: str | Path) -> dict:
    """A card file judged by its content, not its ``card_meta``: ``{digest}`` = ``card_rows_digest`` of
    the rows as stored (``text_sha256`` recomputed from the text), ``fts_ok`` (``card_fts`` holds exactly
    the ``card`` rows: same row ids, paper ids and text), ``schema``, ``format``. Raises
    ``sqlite3.DatabaseError`` for a file that is not SQLite."""
    import hashlib
    con = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        meta = {r[0]: r[1] for r in con.execute("SELECT key, value FROM card_meta")}
        rows = [{"paper_id": r[0], "text_sha256": hashlib.sha256((r[1] or "").encode("utf-8")).hexdigest(),
                 "fidelity": r[2]} for r in con.execute("SELECT paper_id, text, fidelity FROM card ORDER BY rowid")]
        card = {r[0]: (r[1], r[2]) for r in con.execute("SELECT rowid, paper_id, text FROM card")}
        fts = {r[0]: (r[1], r[2]) for r in con.execute("SELECT rowid, paper_id, text FROM card_fts")}
    finally:
        con.close()
    return {"digest": card_rows_digest(rows), "fts_ok": card == fts and len(card) == len(rows),
            "schema": meta.get("schema"), "format": meta.get("format")}


def read_card_texts(path: str | Path) -> list[tuple[str, str, str]]:
    """``(paper_id, text_sha256, text)`` of every card of a card file, by paper id."""
    con = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        return [tuple(r) for r in con.execute("SELECT paper_id, text_sha256, text FROM card ORDER BY paper_id")]
    finally:
        con.close()


class EmbedCache:
    """Process-independent embedding cache keyed by (model_id, text_sha256); float16 blobs.

    Lives outside any corpus (default ``~/.cache/paperparse/corpus/embed-cache.sqlite``), so a
    re-add, a second corpus or a repeated query never pays twice.
    """

    def __init__(self, path: str | Path, *, check_same_thread: bool = True):
        """``check_same_thread=False``: the caller serialises every use across threads (a lock)."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=check_same_thread)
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

    def has_many(self, model_id: str, shas: Sequence[str]) -> set:
        """The hashes of ``shas`` with a cached vector (no blob read; PKG-191)."""
        out: set = set()
        ids = list(dict.fromkeys(shas))
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            out.update(r[0] for r in self.conn.execute(
                "SELECT text_sha256 FROM emb WHERE model_id = ? "
                f"AND text_sha256 IN ({','.join('?' * len(part))})", [model_id, *part]))
        return out

    def put_many(self, model_id: str, items: Iterable[tuple[str, int, str, bytes]]) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO emb VALUES (?,?,?,?,?,?)",
                                  [(model_id, sha, dim, dtype, vec, now) for sha, dim, dtype, vec in items])

    def close(self) -> None:
        self.conn.close()


_CITE_BETWEEN = ("SELECT k.* FROM cite_src s CROSS JOIN chunk k ON k.chunk_id = s.chunk_id "
                 "WHERE s.citing_paper_id = ? AND k.paper_id = ? AND k.kind = 'cite_context' "
                 "ORDER BY k.ordinal, k.chunk_id LIMIT 1")


def _cite_context_between(conn, citing_paper_id: str, cited_paper_id: str) -> dict | None:
    try:
        r = conn.execute(_CITE_BETWEEN, (citing_paper_id, cited_paper_id)).fetchone()
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):  # an older file without cite_src
            return None
        raise
    return _row_to_chunk(r) if r else None


class CiteContextReader:
    """Read-only (``mode=ro``) citation-context lookups on an index file: no schema script, no write
    (PKG-183, graph expand --contexts). ``sqlite3.Error`` on open or read reaches the caller."""

    def __init__(self, path: str | Path):
        self.conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=30)
        self.conn.row_factory = sqlite3.Row

    def between(self, citing_paper_id: str, cited_paper_id: str) -> dict | None:
        return _cite_context_between(self.conn, citing_paper_id, cited_paper_id)

    def close(self) -> None:
        self.conn.close()


def open_db(path: str | Path, *, tokenizer: str | None = None) -> SqliteStore:
    return SqliteStore(path, tokenizer=tokenizer)


def index_paper(store, chunked: dict) -> dict:
    return store.replace_paper(chunked)
