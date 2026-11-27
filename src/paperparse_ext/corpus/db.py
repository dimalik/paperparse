"""SQLite backend of the corpus store (FTS5 BM25). The only module that contains SQL.

FTS layouts. A database created by this version has ``chunk_fts(chunk_id, paper_id, kind UNINDEXED,
title, path, body, context)``: the record header ``title › section path › label`` is split into
the paper title and the rest (same tokens, so with weights title 2, path 2, body 1, context 1 the
scores equal the older two-column ``header, body`` layout with weights 2 / 1, which keeps working).
``context`` is empty until PKG-176 fills it. The tokenizer is chosen when the file is created
(``TOKENIZERS``; stored in ``meta.fts_tokenizer``).

Scale (PKG-20261127-172): ``bulk_load`` + ``finish_bulk`` fill a fresh file in one pass;
``chunk_vocab`` (``fts5vocab``, row type) gives document frequencies for the query planner;
``paper_attr`` / ``paper_cat`` hold arXiv metadata for year and category filters; ``chunk_len``
holds per-column token counts for BM25 re-scoring with other ``k1`` / ``b``.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Sequence

from .chunker import SEP, index_text
from .ftsplan import DEFAULT_TOKENIZER, DEFAULT_WEIGHTS, TOKENIZERS, tokens

__all__ = ["SCHEMA", "SqliteStore", "EmbedCache", "open_db", "index_paper", "TOKENIZERS", "FTS_COLUMNS",
           "LEGACY_FTS_COLUMNS", "split_header", "QueryTimeout"]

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
-- PKG-172: token counts per FTS column (the token rule of ftsplan.tokens) for BM25 re-scoring.
CREATE TABLE IF NOT EXISTS chunk_len(
  chunk_id TEXT PRIMARY KEY, n_title INTEGER NOT NULL, n_path INTEGER NOT NULL, n_body INTEGER NOT NULL,
  n_context INTEGER NOT NULL);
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
            f"text, {tok});\n")


_VOCAB_DDL = "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vocab USING fts5vocab(chunk_fts, 'row');"

_TABLES = ("paper", "section", "chunk", "reference", "vector", "chunk_fts", "reference_fts", "chunk_len",
           "paper_attr", "paper_cat")
_ATTR_TABLES = ("paper_attr", "paper_cat")
_CHUNK_COLS = ("chunk_id", "paper_id", "kind", "ordinal", "section_id", "section_path", "page_start",
               "page_end", "bbox", "object_id", "block_ids", "header", "body", "text_embed", "text_sha256",
               "n_tokens_est", "meta")
_JSON_COLS = {"section_path", "bbox", "block_ids", "meta"}
_LEN_COLS = ("n_title", "n_path", "n_body", "n_context")
_BULK_PRAGMAS = ("PRAGMA journal_mode=OFF", "PRAGMA synchronous=OFF", "PRAGMA cache_size=-2000000",
                 "PRAGMA temp_store=MEMORY")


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
        self._len_cache: tuple[int, float] | None = None
        self._deadline: float | None = None
        self._has_df = self.conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'chunk_df'").fetchone() is not None

    def close(self) -> None:
        self.conn.close()

    def counts(self) -> dict:
        return {t: self.conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in _TABLES}

    # ------------------------------------------------------------------ meta
    def _meta(self, key: str) -> str | None:
        r = self._execute("SELECT value FROM meta WHERE key = ?", (key,))
        return r[0][0] if r else None

    def _bump_meta(self, d_chunks: int, d_len: int) -> None:
        for key, d in (("n_chunks", d_chunks), ("chunk_len_sum", d_len)):
            if d:
                self.conn.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + ? AS TEXT) WHERE key = ?",
                                  (d, key))
        self._len_cache = None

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
        return self.conn.execute("SELECT count(*) FROM chunk").fetchone()[0]

    # ------------------------------------------------------------------ writes
    def _paper_len(self, paper_id: str) -> tuple[int, int]:
        r = self.conn.execute(f"SELECT count(*), coalesce(sum({'+'.join('l.' + c for c in _LEN_COLS)}), 0) "
                              "FROM chunk c JOIN chunk_len l ON l.chunk_id = c.chunk_id WHERE c.paper_id = ?",
                              (paper_id,)).fetchone()
        n = self.conn.execute("SELECT count(*) FROM chunk WHERE paper_id = ?", (paper_id,)).fetchone()[0]
        return n, int(r[1])

    def _delete(self, paper_id: str, *, keep_vectors: bool = False, keep_attrs: bool = False) -> None:
        if self._meta("n_chunks") is not None:
            n, ln = self._paper_len(paper_id)
            self._bump_meta(-n, -ln)
        self.conn.execute("DELETE FROM chunk_len WHERE chunk_id IN (SELECT chunk_id FROM chunk WHERE paper_id = ?)",
                          (paper_id,))
        for t in _TABLES:
            if t == "chunk_len" or (keep_vectors and t == "vector") or (keep_attrs and t in _ATTR_TABLES):
                continue
            self.conn.execute(f"DELETE FROM {t} WHERE paper_id = ?", (paper_id,))

    def delete_paper(self, paper_id: str) -> None:
        with self.conn:
            self._delete(paper_id)

    def _fts_row(self, ch: dict, pid: str, title: str) -> tuple:
        body = index_text(ch["body"] or "")
        if self.legacy_fts:
            return (ch["chunk_id"], pid, ch["kind"], index_text(ch["header"] or ""), body)
        t, p = split_header(ch["header"] or "", title)
        return (ch["chunk_id"], pid, ch["kind"], t, p, body, "")

    def _len_row(self, fts_row: tuple) -> tuple:
        cols = fts_row[3:]
        if self.legacy_fts:  # header counts as path
            h, b = cols
            return (fts_row[0], 0, len(tokens(h, self.tokenizer)), len(tokens(b, self.tokenizer)), 0)
        return (fts_row[0], *(len(tokens(x, self.tokenizer)) for x in cols))

    def _insert(self, chunked: dict, now: str | None) -> tuple[int, int]:
        """The inserts of one chunked paper (no delete, no vector step). Returns (chunks, length sum)."""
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
        rows = [tuple(_j(ch[k]) if k in _JSON_COLS else ch[k] for k in _CHUNK_COLS) for ch in chunked["chunks"]]
        c.executemany(f"INSERT INTO chunk VALUES ({','.join('?' * len(_CHUNK_COLS))})", rows)
        fts = [self._fts_row(ch, pid, p.get("title") or "") for ch in chunked["chunks"]]
        cols = ", ".join(("chunk_id", "paper_id", "kind", *self.fts_columns))
        c.executemany(f"INSERT INTO chunk_fts({cols}) VALUES ({','.join('?' * (3 + len(self.fts_columns)))})", fts)
        lens = [self._len_row(r) for r in fts]
        c.executemany("INSERT INTO chunk_len VALUES (?,?,?,?,?)", lens)
        c.executemany("INSERT INTO reference VALUES (?,?,?,?,?,?)",
                      [(pid, r["ref_id"], r["ordinal"], r["text"], r["page"], r["block_id"])
                       for r in chunked["references"]])
        c.executemany("INSERT INTO reference_fts(paper_id, ref_id, text) VALUES (?,?,?)",
                      [(pid, r["ref_id"], r["text"]) for r in chunked["references"]])
        return len(rows), sum(sum(x[1:]) for x in lens)

    def replace_paper(self, chunked: dict) -> dict:
        p = chunked["paper"]
        pid = p["paper_id"]
        c = self.conn
        with c:
            self._delete(pid, keep_vectors=True, keep_attrs=True)
            # A vector survives a re-index only if its record still exists with the same embedded text.
            c.execute("CREATE TEMP TABLE IF NOT EXISTS _keep(chunk_id TEXT, text_sha256 TEXT)")
            c.execute("DELETE FROM _keep")
            c.executemany("INSERT INTO _keep VALUES (?,?)",
                          [(ch["chunk_id"], ch["text_sha256"]) for ch in chunked["chunks"]])
            c.execute("DELETE FROM vector WHERE paper_id = ? AND NOT EXISTS (SELECT 1 FROM _keep k "
                      "WHERE k.chunk_id = vector.chunk_id AND k.text_sha256 = vector.text_sha256)", (pid,))
            n, ln = self._insert(chunked, time.strftime("%Y-%m-%dT%H:%M:%S"))
            if self._meta("n_chunks") is not None:
                self._bump_meta(n, ln)
            kinds = self.kinds_present()
            new = {ch["kind"] for ch in chunked["chunks"]}
            if kinds is not None and not new <= kinds:  # a superset is always safe (see bm25_chunks)
                c.execute("UPDATE meta SET value = ? WHERE key = 'kinds'", (json.dumps(sorted(kinds | new)),))
        self._len_cache = None
        return {"paper": 1, "section": len(chunked["sections"]), "chunk": len(chunked["chunks"]),
                "reference": len(chunked["references"])}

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
        self._len_cache = None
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
        t1 = time.monotonic()
        c.executescript(_VOCAB_DDL)
        n = c.execute("SELECT count(*) FROM chunk").fetchone()[0]
        ln = c.execute(f"SELECT coalesce(sum({'+'.join(_LEN_COLS)}), 0) FROM chunk_len").fetchone()[0]
        kinds = [r[0] for r in c.execute("SELECT DISTINCT kind FROM chunk ORDER BY kind")]
        t3 = time.monotonic()
        with c:  # document frequencies as a table: fts5vocab counts a term by reading its whole doclist
            c.execute("DROP TABLE IF EXISTS chunk_df")
            c.execute("CREATE TABLE chunk_df(term TEXT PRIMARY KEY, doc INTEGER NOT NULL) WITHOUT ROWID")
            c.execute("INSERT INTO chunk_df SELECT term, doc FROM chunk_vocab")
        df_s = time.monotonic() - t3
        self._has_df = True
        with c:
            c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('n_chunks', ?)", (str(n),))
            c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('chunk_len_sum', ?)", (str(int(ln)),))
            c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('kinds', ?)", (json.dumps(kinds),))
            if loaded_at is not None:
                c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('bulk_loaded_at', ?)", (loaded_at,))
        c.execute("PRAGMA journal_mode=DELETE")
        c.execute("PRAGMA synchronous=FULL")
        t2 = time.monotonic()
        c.execute("ANALYZE")
        c.commit()
        self._bulk = False
        self._len_cache = None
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
        join = ""
        if with_fts:
            sel += "".join(f", f.{col} AS _fts_{col}" for col in self.fts_columns)
            sel += "".join(f", l.{col} AS _len_{col}" for col in _LEN_COLS)
            join = " LEFT JOIN chunk_len l ON l.chunk_id = c.chunk_id"
        sql = (f"SELECT {sel} FROM chunk_fts f JOIN chunk c ON c.chunk_id = f.chunk_id "
               f"JOIN paper p ON p.paper_id = c.paper_id{join} WHERE f.rowid IN ({','.join('?' * len(score))})")
        rows = []
        for r in self._execute(sql, list(score)):
            d = _row_to_chunk(r)
            d["bm25"] = score[d.pop("_rid")]
            rows.append(d)
        rows.sort(key=lambda d: (d["bm25"], d["chunk_id"]))
        out = []
        for d in rows:
            if with_fts:
                d["_fts"] = {col: d.pop(f"_fts_{col}") or "" for col in self.fts_columns}
                ln = {col: d.pop(f"_len_{col}") for col in _LEN_COLS}
                if self.legacy_fts:
                    d["_len"] = {"header": ln["n_path"], "body": ln["n_body"]}
                else:
                    d["_len"] = {col: ln[f"n_{col}"] for col in FTS_COLUMNS}
            out.append(d)
        return out

    def len_stats(self) -> tuple[int, float]:
        """``(rows with chunk_len, mean tokens per row)`` for BM25 re-scoring (cached per connection)."""
        if self._len_cache is None:
            n, s = self._meta("n_chunks"), self._meta("chunk_len_sum")
            if n is not None and s is not None:
                n, s = int(n), int(s)
            else:
                r = self.conn.execute(f"SELECT count(*), coalesce(sum({'+'.join(_LEN_COLS)}), 0) "
                                      "FROM chunk_len").fetchone()
                n, s = int(r[0]), int(r[1])
            self._len_cache = (n, s / n if n else 0.0)
        return self._len_cache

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
        """``{term: doc}`` = records containing the term (``chunk_df`` of the bulk load, else ``chunk_vocab``), after the file's tokenizer;
        a term that splits into several tokens (a phrase) gets the smallest of their counts; terms
        not in the vocabulary are absent."""
        terms = list(dict.fromkeys(terms))
        if not terms:
            return {}
        toks = self._tokenize_terms(terms)
        cache: dict = {}
        out: dict = {}
        for t in terms:
            docs = []
            for tok in toks[t]:
                if tok not in cache:
                    r = None
                    if self._has_df:  # frozen at finish_bulk; a term added later is found in the vocabulary
                        r = self._execute("SELECT doc FROM chunk_df WHERE term = ?", (tok,))
                        r = r[0] if r else None
                    if r is None:
                        r = self._execute("SELECT doc FROM chunk_vocab WHERE term = ?", (tok,))
                        r = r[0] if r else None
                    cache[tok] = r[0] if r else None
                docs.append(cache[tok])
            if docs and all(d for d in docs):
                out[t] = min(docs)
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
                 "reference": "paper_id, ref_id", "vector": "chunk_id, model_id", "chunk_len": "chunk_id",
                 "paper_attr": "paper_id", "paper_cat": "paper_id, category", "chunk_fts": "rowid",
                 "reference_fts": "rowid"}
        if self._has_df:
            order["chunk_df"] = "term"
        for t, o in order.items():
            sel = "rowid, *" if t.endswith("_fts") else "*"
            for r in self.conn.execute(f"SELECT {sel} FROM {t} ORDER BY {o}"):
                yield json.dumps([t, *[x.hex() if isinstance(x, bytes) else x for x in r]], ensure_ascii=False)
        for r in self.conn.execute("SELECT term, doc, cnt FROM chunk_vocab ORDER BY term"):
            yield json.dumps(["chunk_vocab", *r], ensure_ascii=False)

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


def open_db(path: str | Path, *, tokenizer: str | None = None) -> SqliteStore:
    return SqliteStore(path, tokenizer=tokenizer)


def index_paper(store, chunked: dict) -> dict:
    return store.replace_paper(chunked)
