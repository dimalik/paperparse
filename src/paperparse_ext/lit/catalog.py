"""Catalog of works (``paperparse-catalog/1``, design §2.3). The only ``lit`` module with SQL.

``Catalog`` is the backend-neutral protocol; ``SqliteCatalog`` the one implementation. Tables of
later packages (provider cache and usage, jobs, quick text, sessions) are created now so the schema
does not change; their methods arrive with those packages.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Protocol

from ..corpus.db import _TOK

__all__ = ["SCHEMA", "CatalogError", "Catalog", "SqliteCatalog", "open_catalog", "now_iso", "WORK_FIELDS", "VERSION_FIELDS"]

SCHEMA = "paperparse-catalog/1"
CatalogError = sqlite3.Error  # what callers catch, without importing the engine

_DDL = f"""
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS work(
  work_id TEXT PRIMARY KEY, title TEXT, title_norm TEXT, year INTEGER, venue TEXT, authors TEXT,
  first_author_norm TEXT, abstract TEXT, abstract_source TEXT, type TEXT, cited_by_count INTEGER, oa TEXT,
  merged_into TEXT, first_seen TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS work_title_norm ON work(title_norm);
CREATE TABLE IF NOT EXISTS work_ident(
  scheme TEXT NOT NULL, value TEXT NOT NULL, work_id TEXT NOT NULL, source TEXT, created TEXT,
  PRIMARY KEY(scheme, value));
CREATE INDEX IF NOT EXISTS work_ident_work ON work_ident(work_id);
CREATE TABLE IF NOT EXISTS version(
  version_id INTEGER PRIMARY KEY AUTOINCREMENT, work_id TEXT NOT NULL, kind TEXT NOT NULL, label TEXT,
  source_url TEXT, license TEXT, pdf_sha256 TEXT, paper_id TEXT, fidelity TEXT, n_pages INTEGER,
  text_layer TEXT, fetched_at TEXT);
CREATE INDEX IF NOT EXISTS version_work ON version(work_id);
CREATE INDEX IF NOT EXISTS version_paper ON version(paper_id);
CREATE INDEX IF NOT EXISTS version_pdf ON version(pdf_sha256);
CREATE TABLE IF NOT EXISTS edge(
  src_work TEXT NOT NULL, dst_work TEXT NOT NULL, source TEXT NOT NULL, meta TEXT, created TEXT,
  PRIMARY KEY(src_work, dst_work, source));
CREATE INDEX IF NOT EXISTS edge_dst ON edge(dst_work);
CREATE TABLE IF NOT EXISTS edge_fetch(
  work_id TEXT NOT NULL, direction TEXT NOT NULL, source TEXT NOT NULL, fetched_at TEXT, n INTEGER,
  complete INTEGER, PRIMARY KEY(work_id, direction, source));
CREATE TABLE IF NOT EXISTS provider_cache(
  provider TEXT NOT NULL, key_sha256 TEXT NOT NULL, request TEXT, fetched_at TEXT, status INTEGER, body TEXT,
  PRIMARY KEY(provider, key_sha256));
CREATE TABLE IF NOT EXISTS provider_usage(
  provider TEXT NOT NULL, day TEXT NOT NULL, requests INTEGER NOT NULL DEFAULT 0,
  cost_units REAL NOT NULL DEFAULT 0, PRIMARY KEY(provider, day));
CREATE TABLE IF NOT EXISTS job(
  job_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, work_id TEXT, version_id INTEGER,
  priority INTEGER, state TEXT NOT NULL, detail TEXT, session_id TEXT, created TEXT, started TEXT,
  finished TEXT, attempts INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS job_work ON job(work_id);
CREATE VIRTUAL TABLE IF NOT EXISTS quick_fts USING fts5(
  pdf_sha256 UNINDEXED, work_id UNINDEXED, page UNINDEXED, text, {_TOK});
CREATE TABLE IF NOT EXISTS session(
  session_id TEXT PRIMARY KEY, title TEXT, need TEXT, created TEXT, status TEXT, path TEXT);
"""

WORK_FIELDS = ("work_id", "title", "title_norm", "year", "venue", "authors", "first_author_norm", "abstract",
               "abstract_source", "type", "cited_by_count", "oa", "merged_into", "first_seen", "updated_at")
VERSION_FIELDS = ("kind", "label", "source_url", "license", "pdf_sha256", "paper_id", "fidelity", "n_pages",
                  "text_layer", "fetched_at")
_WORK_JSON = {"authors", "oa"}
_TABLES = ("work", "work_ident", "version", "edge", "edge_fetch", "provider_cache", "provider_usage", "job",
           "quick_fts", "session")


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _j(v) -> str | None:
    return None if v is None else json.dumps(v, ensure_ascii=False, sort_keys=True)


def _work(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for k in _WORK_JSON:
        d[k] = json.loads(d[k]) if d.get(k) else []
    return d


class Catalog(Protocol):
    corpus: Path | None

    def close(self) -> None: ...

    def transaction(self): """Context manager; nested calls join the outer transaction."""

    # works and identifiers
    def get_work(self, work_id: str, *, follow: bool = True) -> dict | None:
        """The work row (``authors``/``oa`` decoded); ``follow`` walks ``merged_into`` to the survivor."""

    def has_work_id(self, work_id: str) -> bool:
        """Any row with this id, merged or not."""

    def insert_work(self, row: dict) -> None: ...

    def update_work(self, work_id: str, fields: dict) -> None: ...

    def find_ident(self, scheme: str, value: str) -> str | None: ...

    def idents(self, work_id: str) -> dict:
        """``{scheme: [values]}`` in creation order."""

    def add_ident(self, scheme: str, value: str, work_id: str, source: str | None) -> bool: ...

    def title_candidates(self, title_norm: str) -> list[dict]:
        """Live (not merged) works with this title key, oldest first."""

    def merge_works(self, keep: str, gone: str) -> None:
        """``gone.merged_into = keep``; identifiers, versions, edges, edge fetches, jobs and quick text
        of ``gone`` re-pointed to ``keep``."""

    def references_to(self, work_id: str) -> dict:
        """Rows in ``work_ident``, ``version``, ``edge`` that still name ``work_id``."""

    # versions, edges
    def add_version(self, work_id: str, **fields) -> tuple[int, bool]: ...

    def versions(self, work_id: str) -> list[dict]: ...

    def versions_by_paper_prefix(self, prefix: str) -> list[dict]: ...

    def add_edges(self, edges: Iterable[dict]) -> int: ...

    def neighbours(self, work_id: str, direction: str) -> list[dict]: ...

    def edge_fetches(self, work_id: str) -> list[dict]: ...

    def jobs(self, work_id: str) -> list[dict]: ...

    def have(self, work_id: str) -> str: ...

    def counts(self) -> dict: ...

    def ident_sources(self, work_id: str) -> set:
        """The ``source`` values of the work's identifier rows."""

    def local_works(self) -> list[str]:
        """Live work ids that hold a ``local`` version, in version order."""

    # edge fetches, provider cache and usage
    def get_edge_fetch(self, work_id: str, direction: str, source: str) -> dict | None: ...

    def set_edge_fetch(self, work_id: str, direction: str, source: str, n: int, complete: bool,
                       fetched_at: str | None = None) -> None: ...

    def cache_get(self, provider: str, key_sha256: str) -> dict | None:
        """``{request, fetched_at, status, body}`` or None."""

    def cache_put(self, provider: str, key_sha256: str, request: str, status: int, body: str,
                  fetched_at: str) -> None: ...

    def usage(self, provider: str, day: str) -> dict:
        """``{requests, cost_units}`` of one UTC day (zeros when nothing was counted)."""

    def add_usage(self, provider: str, day: str, requests: int, cost_units: float) -> None: ...


class SqliteCatalog:
    def __init__(self, path: str | Path):
        self.path = Path(path) if str(path) != ":memory:" else None
        self.corpus = self.path.parent if self.path else None
        self.conn = sqlite3.connect(str(path), isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self._depth = 0
        self.conn.executescript(_DDL)
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema', ?)", (SCHEMA,))

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._depth == 0:
            self.conn.execute("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self.conn.execute("ROLLBACK")
            raise
        self._depth -= 1
        if self._depth == 0:
            self.conn.execute("COMMIT")

    def counts(self) -> dict:
        return {t: self.conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in _TABLES}

    # works and identifiers
    def get_work(self, work_id: str, *, follow: bool = True) -> dict | None:
        w = _work(self.conn.execute("SELECT * FROM work WHERE work_id = ?", (work_id,)).fetchone())
        seen = set()
        while follow and w and w["merged_into"] and w["work_id"] not in seen:
            seen.add(w["work_id"])
            w = _work(self.conn.execute("SELECT * FROM work WHERE work_id = ?", (w["merged_into"],)).fetchone())
        return w

    def has_work_id(self, work_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM work WHERE work_id = ?", (work_id,)).fetchone() is not None

    def insert_work(self, row: dict) -> None:
        cols = [c for c in WORK_FIELDS if c in row]
        vals = [_j(row[c]) if c in _WORK_JSON else row[c] for c in cols]
        self.conn.execute(f"INSERT INTO work({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)

    def update_work(self, work_id: str, fields: dict) -> None:
        cols = [c for c in fields if c in WORK_FIELDS and c != "work_id"]
        if not cols:
            return
        vals = [_j(fields[c]) if c in _WORK_JSON else fields[c] for c in cols]
        self.conn.execute(f"UPDATE work SET {', '.join(f'{c} = ?' for c in cols)} WHERE work_id = ?",
                          [*vals, work_id])

    def find_ident(self, scheme: str, value: str) -> str | None:
        r = self.conn.execute("SELECT work_id FROM work_ident WHERE scheme = ? AND value = ?",
                              (scheme, value)).fetchone()
        return r[0] if r else None

    def idents(self, work_id: str) -> dict:
        out: dict = {}
        for r in self.conn.execute("SELECT scheme, value FROM work_ident WHERE work_id = ? "
                                   "ORDER BY created, scheme, value", (work_id,)):
            out.setdefault(r[0], []).append(r[1])
        return out

    def add_ident(self, scheme: str, value: str, work_id: str, source: str | None) -> bool:
        cur = self.conn.execute("INSERT OR IGNORE INTO work_ident(scheme, value, work_id, source, created) "
                                "VALUES (?,?,?,?,?)", (scheme, value, work_id, source, now_iso()))
        return cur.rowcount > 0

    def title_candidates(self, title_norm: str) -> list[dict]:
        return [_work(r) for r in self.conn.execute(
            "SELECT * FROM work WHERE title_norm = ? AND merged_into IS NULL ORDER BY first_seen, work_id",
            (title_norm,))]

    def merge_works(self, keep: str, gone: str) -> None:
        c = self.conn
        with self.transaction():
            c.execute("UPDATE work SET merged_into = ?, updated_at = ? WHERE work_id = ?", (keep, now_iso(), gone))
            c.execute("UPDATE work SET merged_into = ? WHERE merged_into = ?", (keep, gone))
            c.execute("UPDATE work_ident SET work_id = ? WHERE work_id = ?", (keep, gone))
            c.execute("UPDATE version SET work_id = ? WHERE work_id = ?", (keep, gone))
            for col in ("src_work", "dst_work"):
                c.execute(f"UPDATE OR IGNORE edge SET {col} = ? WHERE {col} = ?", (keep, gone))
                c.execute(f"DELETE FROM edge WHERE {col} = ?", (gone,))  # duplicates of existing edges
            c.execute("DELETE FROM edge WHERE src_work = dst_work")
            c.execute("UPDATE OR IGNORE edge_fetch SET work_id = ? WHERE work_id = ?", (keep, gone))
            c.execute("DELETE FROM edge_fetch WHERE work_id = ?", (gone,))
            c.execute("UPDATE job SET work_id = ? WHERE work_id = ?", (keep, gone))
            c.execute("UPDATE quick_fts SET work_id = ? WHERE work_id = ?", (keep, gone))

    def references_to(self, work_id: str) -> dict:
        q = self.conn.execute
        return {"work_ident": q("SELECT count(*) FROM work_ident WHERE work_id = ?", (work_id,)).fetchone()[0],
                "version": q("SELECT count(*) FROM version WHERE work_id = ?", (work_id,)).fetchone()[0],
                "edge": q("SELECT count(*) FROM edge WHERE src_work = ? OR dst_work = ?",
                          (work_id, work_id)).fetchone()[0]}

    # versions
    def add_version(self, work_id: str, **fields) -> tuple[int, bool]:
        """Insert a version, or update the matching one (same ``kind`` and ``pdf_sha256`` when a PDF
        is known, else same work, ``kind``, ``label`` and ``source_url``) with the given non-null
        fields. Returns ``(version_id, created)``; nothing is written when nothing changes."""
        f = {k: v for k, v in fields.items() if k in VERSION_FIELDS}
        if not f.get("kind"):
            raise ValueError("version needs a kind")
        c = self.conn
        if f.get("pdf_sha256"):
            row = c.execute("SELECT * FROM version WHERE kind = ? AND pdf_sha256 = ? ORDER BY version_id",
                            (f["kind"], f["pdf_sha256"])).fetchone()
        else:
            row = c.execute("SELECT * FROM version WHERE work_id = ? AND kind = ? AND label IS ? "
                            "AND source_url IS ? AND pdf_sha256 IS NULL ORDER BY version_id",
                            (work_id, f["kind"], f.get("label"), f.get("source_url"))).fetchone()
        if row is None:
            cols = ["work_id", *f]
            cur = c.execute(f"INSERT INTO version({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                            [work_id, *f.values()])
            return cur.lastrowid, True
        old = dict(row)
        upd = {k: v for k, v in f.items() if v is not None and old.get(k) != v}
        if old["work_id"] != work_id:
            upd["work_id"] = work_id
        if upd:
            c.execute(f"UPDATE version SET {', '.join(f'{k} = ?' for k in upd)} WHERE version_id = ?",
                      [*upd.values(), old["version_id"]])
        return old["version_id"], False

    def versions(self, work_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM version WHERE work_id = ? ORDER BY version_id",
                                                   (work_id,))]

    def versions_by_paper_prefix(self, prefix: str) -> list[dict]:
        esc = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return [dict(r) for r in self.conn.execute(
            "SELECT DISTINCT paper_id, work_id FROM version WHERE paper_id LIKE ? ESCAPE '\\' "
            "ORDER BY paper_id", (esc + "%",))]

    # edges
    def add_edges(self, edges: Iterable[dict]) -> int:
        n = 0
        now = now_iso()
        with self.transaction():
            for e in edges:
                if e["src_work"] == e["dst_work"]:
                    continue
                cur = self.conn.execute(
                    "INSERT INTO edge(src_work, dst_work, source, meta, created) VALUES (?,?,?,?,?) "
                    "ON CONFLICT(src_work, dst_work, source) DO UPDATE SET meta = coalesce(excluded.meta, meta)",
                    (e["src_work"], e["dst_work"], e["source"], _j(e.get("meta")), now))
                n += cur.rowcount
        return n

    def neighbours(self, work_id: str, direction: str) -> list[dict]:
        """``refs``: works ``work_id`` cites; ``citing``: works citing it. ``{work_id, source, meta}``."""
        if direction == "refs":
            sql = "SELECT dst_work AS work_id, source, meta FROM edge WHERE src_work = ? ORDER BY created, dst_work"
        elif direction == "citing":
            sql = "SELECT src_work AS work_id, source, meta FROM edge WHERE dst_work = ? ORDER BY created, src_work"
        else:
            raise ValueError(f"direction must be refs or citing: {direction}")
        return [{**dict(r), "meta": json.loads(r["meta"]) if r["meta"] else None}
                for r in self.conn.execute(sql, (work_id,))]

    def edge_fetches(self, work_id: str) -> list[dict]:
        return [{**dict(r), "complete": bool(r["complete"])} for r in self.conn.execute(
            "SELECT direction, source, fetched_at, n, complete FROM edge_fetch WHERE work_id = ? "
            "ORDER BY direction, source", (work_id,))]

    def jobs(self, work_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT job_id, kind, version_id, priority, state, detail, created, started, finished, attempts "
            "FROM job WHERE work_id = ? ORDER BY job_id", (work_id,))]

    def have(self, work_id: str) -> str:
        """``parsed`` | ``quick`` | ``pdf_known`` | ``abstract`` | ``nothing`` (first that holds)."""
        w = self.get_work(work_id)
        if w is None:
            return "nothing"
        wid = w["work_id"]
        q = self.conn.execute
        if q("SELECT 1 FROM version WHERE work_id = ? AND fidelity LIKE 'chandra%'", (wid,)).fetchone():
            return "parsed"
        if q("SELECT 1 FROM version WHERE work_id = ? AND pdf_sha256 IS NOT NULL AND fidelity = 'textlayer'",
             (wid,)).fetchone():
            return "quick"
        if w["oa"] or q("SELECT 1 FROM work_ident WHERE work_id = ? AND scheme IN ('arxiv', 'acl')",
                        (wid,)).fetchone():
            return "pdf_known"
        if (w["abstract"] or "").strip():
            return "abstract"
        return "nothing"

    def ident_sources(self, work_id: str) -> set:
        return {r[0] for r in self.conn.execute("SELECT DISTINCT source FROM work_ident WHERE work_id = ?",
                                                 (work_id,))}

    def local_works(self) -> list[str]:
        out: list[str] = []
        for r in self.conn.execute("SELECT work_id FROM version WHERE kind = 'local' ORDER BY version_id"):
            w = self.get_work(r[0])
            if w and w["work_id"] not in out:
                out.append(w["work_id"])
        return out

    # edge fetches
    def get_edge_fetch(self, work_id: str, direction: str, source: str) -> dict | None:
        r = self.conn.execute("SELECT work_id, direction, source, fetched_at, n, complete FROM edge_fetch "
                              "WHERE work_id = ? AND direction = ? AND source = ?",
                              (work_id, direction, source)).fetchone()
        return None if r is None else {**dict(r), "complete": bool(r["complete"])}

    def set_edge_fetch(self, work_id: str, direction: str, source: str, n: int, complete: bool,
                       fetched_at: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO edge_fetch(work_id, direction, source, fetched_at, n, complete) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(work_id, direction, source) DO UPDATE SET fetched_at = excluded.fetched_at, "
            "n = excluded.n, complete = excluded.complete",
            (work_id, direction, source, fetched_at or now_iso(), int(n), int(bool(complete))))

    # provider cache and usage
    def cache_get(self, provider: str, key_sha256: str) -> dict | None:
        r = self.conn.execute("SELECT request, fetched_at, status, body FROM provider_cache "
                              "WHERE provider = ? AND key_sha256 = ?", (provider, key_sha256)).fetchone()
        return None if r is None else dict(r)

    def cache_put(self, provider: str, key_sha256: str, request: str, status: int, body: str,
                  fetched_at: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO provider_cache(provider, key_sha256, request, fetched_at, status, "
                          "body) VALUES (?,?,?,?,?,?)", (provider, key_sha256, request, fetched_at, status, body))

    def usage(self, provider: str, day: str) -> dict:
        r = self.conn.execute("SELECT requests, cost_units FROM provider_usage WHERE provider = ? AND day = ?",
                              (provider, day)).fetchone()
        return {"requests": r[0], "cost_units": r[1]} if r else {"requests": 0, "cost_units": 0.0}

    def add_usage(self, provider: str, day: str, requests: int, cost_units: float) -> None:
        self.conn.execute(
            "INSERT INTO provider_usage(provider, day, requests, cost_units) VALUES (?,?,?,?) "
            "ON CONFLICT(provider, day) DO UPDATE SET requests = requests + excluded.requests, "
            "cost_units = cost_units + excluded.cost_units", (provider, day, int(requests), float(cost_units)))


def open_catalog(path: str | Path) -> SqliteCatalog:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteCatalog(path)
