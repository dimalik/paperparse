"""Bulk state database ``<corpus>/bulk/bulk.sqlite`` (schema ``paperparse-bulk/1``).

The only module of ``paperparse_ext.bulk`` that contains SQL. One row per item (``item``), one per
download host (``host``), and a key/value ``meta`` table. Every state change of an item is one
committed transaction; re-loading metadata updates descriptive columns only (never ``set_name``,
``state``, ``pdf_sha256`` or the later columns).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

__all__ = ["SCHEMA", "StateError", "State", "state_path", "DESCRIPTIVE", "LATER_STATES"]

SCHEMA = "paperparse-bulk/1"

# Columns that a metadata (re)load may update. ``set_name`` is set on insert only.
DESCRIPTIVE = ("source", "source_id", "title", "year", "venue", "venues", "volume", "authors", "abstract",
               "doi", "arxiv_id", "pdf_url", "pdf_hash", "license")
# States that plan never changes.
LATER_STATES = ("fetched", "skipped", "failed", "added", "parse_failed")

_DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS item (
  item_id TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  source_id TEXT NOT NULL,
  set_name TEXT,
  title TEXT,
  year INTEGER,
  venue TEXT,
  venues TEXT,
  volume TEXT,
  authors TEXT,
  abstract TEXT,
  doi TEXT,
  arxiv_id TEXT,
  pdf_url TEXT,
  pdf_hash TEXT,
  license TEXT,
  priority_override INTEGER,
  rule TEXT,
  priority INTEGER,
  state TEXT NOT NULL DEFAULT 'known',
  detail TEXT,
  pdf_sha256 TEXT,
  bytes INTEGER,
  n_pages INTEGER,
  paper_id TEXT,
  attempts INTEGER NOT NULL DEFAULT 0,
  fetched_at REAL,
  parsed_at REAL,
  parse_seconds REAL,
  updated_at REAL
);
CREATE INDEX IF NOT EXISTS item_state ON item(state, priority);
CREATE TABLE IF NOT EXISTS host (
  host TEXT PRIMARY KEY,
  consecutive_failures INTEGER NOT NULL DEFAULT 0,
  pauses INTEGER NOT NULL DEFAULT 0,
  paused_until REAL,
  halted INTEGER NOT NULL DEFAULT 0
);
"""

_JSON_COLS = ("authors", "venues")


class StateError(Exception):
    pass


def state_path(corpus: Path) -> Path:
    return Path(corpus) / "bulk" / "bulk.sqlite"


def _row(cur, r) -> dict:
    d = {c[0]: v for c, v in zip(cur.description, r)}
    for k in _JSON_COLS:
        if k in d and d[k] is not None:
            d[k] = json.loads(d[k])
    return d


def _enc(col, v):
    return json.dumps(v, ensure_ascii=False) if col in _JSON_COLS and v is not None else v


class State:
    """Thread-safe wrapper (one connection, one lock); fetch workers share it."""

    def __init__(self, path: Path, *, readonly: bool = False, now=time.time):
        self.path = Path(path)
        self.now = now
        self._lock = threading.RLock()
        if readonly:
            if not self.path.is_file():
                raise StateError(f"no state database at {self.path}")
            self.conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False,
                                        timeout=30)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
            with self.conn:
                self.conn.executescript(_DDL)
                self.conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema', ?)", (SCHEMA,))
        schema = self.get_meta("schema")
        if schema != SCHEMA:
            raise StateError(f"{self.path}: schema {schema!r}, expected {SCHEMA!r}")

    def close(self) -> None:
        self.conn.close()

    # ---- meta ---------------------------------------------------------------------------------
    def get_meta(self, key: str):
        with self._lock:
            try:
                r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            except sqlite3.OperationalError:
                return None
        return r[0] if r else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) "
                              "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    # ---- loading ------------------------------------------------------------------------------
    def upsert_metadata(self, items: list[dict], set_name: str) -> dict:
        """Insert new items (state ``known``) and update descriptive columns of existing ones.

        ``set_name`` is used for new rows only. Returns ``{inserted, updated, unchanged}``.
        """
        out = {"inserted": 0, "updated": 0, "unchanged": 0}
        now = self.now()
        with self._lock, self.conn:
            cols = ", ".join(DESCRIPTIVE)
            for it in items:
                cur = self.conn.execute(f"SELECT {cols} FROM item WHERE item_id=?", (it["item_id"],))
                r = cur.fetchone()
                vals = [_enc(c, it.get(c)) for c in DESCRIPTIVE]
                if r is None:
                    self.conn.execute(
                        f"INSERT INTO item(item_id, set_name, {cols}, state, updated_at) "
                        f"VALUES (?, ?, {', '.join('?' * len(DESCRIPTIVE))}, 'known', ?)",
                        (it["item_id"], set_name, *vals, now))
                    out["inserted"] += 1
                elif list(r) != vals:
                    self.conn.execute(
                        f"UPDATE item SET {', '.join(c + '=?' for c in DESCRIPTIVE)}, updated_at=? "
                        f"WHERE item_id=?", (*vals, now, it["item_id"]))
                    out["updated"] += 1
                else:
                    out["unchanged"] += 1
        return out

    def upsert_ids(self, items: list[dict], set_name: str, priority: int | None) -> dict:
        """Id-list items: insert new rows; for existing rows set ``set_name`` and the priority
        override and fill only empty descriptive columns. Returns ``{inserted, updated}``."""
        out = {"inserted": 0, "updated": 0}
        now = self.now()
        with self._lock, self.conn:
            for it in items:
                r = self.conn.execute("SELECT item_id FROM item WHERE item_id=?", (it["item_id"],)).fetchone()
                if r is None:
                    cols = [c for c in DESCRIPTIVE if it.get(c) is not None]
                    self.conn.execute(
                        f"INSERT INTO item(item_id, set_name, priority_override, {', '.join(cols)}, state, "
                        f"updated_at) VALUES (?, ?, ?, {', '.join('?' * len(cols))}, 'known', ?)",
                        (it["item_id"], set_name, priority, *[_enc(c, it[c]) for c in cols], now))
                    out["inserted"] += 1
                else:
                    fill = [c for c in ("pdf_url", "arxiv_id", "license") if it.get(c) is not None]
                    sets = "".join(f", {c}=COALESCE({c}, ?)" for c in fill)
                    self.conn.execute(
                        f"UPDATE item SET set_name=?, priority_override=?{sets}, updated_at=? WHERE item_id=?",
                        (set_name, priority, *[it[c] for c in fill], now, it["item_id"]))
                    out["updated"] += 1
        return out

    # ---- reads --------------------------------------------------------------------------------
    def items(self) -> list[dict]:
        with self._lock:
            cur = self.conn.execute("SELECT * FROM item ORDER BY item_id")
            return [_row(cur, r) for r in cur.fetchall()]

    def light_rows(self) -> list[dict]:
        """The columns ``status`` needs, without titles and abstracts."""
        with self._lock:
            cur = self.conn.execute("SELECT item_id, state, rule, pdf_url, bytes, n_pages, pdf_sha256 FROM item")
            return [_row(cur, r) for r in cur.fetchall()]

    def get(self, item_id: str) -> dict | None:
        with self._lock:
            cur = self.conn.execute("SELECT * FROM item WHERE item_id=?", (item_id,))
            r = cur.fetchone()
            return _row(cur, r) if r else None

    def planned(self, rules: list[str] | None = None) -> list[dict]:
        """``planned`` items: priority desc, then year desc (unknown last), then item_id."""
        q = "SELECT * FROM item WHERE state='planned'"
        args: list = []
        if rules:
            q += f" AND rule IN ({', '.join('?' * len(rules))})"
            args += rules
        q += " ORDER BY priority DESC, year IS NULL, year DESC, item_id"
        with self._lock:
            cur = self.conn.execute(q, args)
            return [_row(cur, r) for r in cur.fetchall()]

    # ---- plan ---------------------------------------------------------------------------------
    def apply_plan(self, changes: list[tuple]) -> None:
        """``changes``: ``(item_id, state, rule, priority, detail)``; applied to items still in
        ``known`` / ``planned`` only, in one transaction (the plan is atomic)."""
        now = self.now()
        with self._lock, self.conn:
            for item_id, state, rule, priority, detail in changes:
                self.conn.execute(
                    "UPDATE item SET state=?, rule=?, priority=?, detail=?, updated_at=? "
                    "WHERE item_id=? AND state IN ('known', 'planned')",
                    (state, rule, priority, detail, now, item_id))

    # ---- fetch transitions (one transaction each) --------------------------------------------
    def set_fetched(self, item_id: str, *, state: str, sha256: str, n_bytes: int, n_pages: int,
                    paper_id: str) -> None:
        now = self.now()
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE item SET state=?, detail=NULL, pdf_sha256=?, bytes=?, n_pages=?, paper_id=?, "
                "fetched_at=?, updated_at=? WHERE item_id=?",
                (state, sha256, n_bytes, n_pages, paper_id, now, now, item_id))

    def set_skipped(self, item_id: str, detail: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("UPDATE item SET state='skipped', detail=?, updated_at=? WHERE item_id=?",
                              (detail, self.now(), item_id))

    def record_failure(self, item_id: str, detail: str, max_attempts: int = 3) -> str:
        """``attempts + 1``; ``failed`` once attempts reach ``max_attempts``. Returns the new state."""
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE item SET attempts=attempts+1, detail=?, updated_at=?, "
                "state=CASE WHEN attempts+1 >= ? THEN 'failed' ELSE state END WHERE item_id=?",
                (detail, self.now(), max_attempts, item_id))
            return self.conn.execute("SELECT state FROM item WHERE item_id=?", (item_id,)).fetchone()[0]

    # ---- hosts --------------------------------------------------------------------------------
    def host(self, host: str) -> dict:
        with self._lock:
            cur = self.conn.execute("SELECT * FROM host WHERE host=?", (host,))
            r = cur.fetchone()
            if r:
                return _row(cur, r)
        return {"host": host, "consecutive_failures": 0, "pauses": 0, "paused_until": None, "halted": 0}

    def hosts(self) -> list[dict]:
        with self._lock:
            cur = self.conn.execute("SELECT * FROM host ORDER BY host")
            return [_row(cur, r) for r in cur.fetchall()]

    def host_success(self, host: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("INSERT INTO host(host) VALUES (?) ON CONFLICT(host) DO UPDATE SET "
                              "consecutive_failures=0", (host,))

    def host_failure(self, host: str, *, threshold: int, pause_s: float, max_pauses: int) -> dict:
        """Count one failure; at ``threshold`` in a row pause the host (``pauses + 1``, counter
        reset); the ``max_pauses``-th pause halts it. Returns the new host row."""
        now = self.now()
        with self._lock, self.conn:
            self.conn.execute("INSERT INTO host(host) VALUES (?) ON CONFLICT(host) DO NOTHING", (host,))
            self.conn.execute("UPDATE host SET consecutive_failures=consecutive_failures+1 WHERE host=?",
                              (host,))
            self.conn.execute(
                "UPDATE host SET pauses=pauses+1, consecutive_failures=0, paused_until=?, "
                "halted=CASE WHEN pauses+1 >= ? THEN 1 ELSE halted END "
                "WHERE host=? AND consecutive_failures >= ?", (now + pause_s, max_pauses, host, threshold))
        return self.host(host)

    def resume_host(self, host: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("UPDATE host SET halted=0, pauses=0, consecutive_failures=0, paused_until=NULL "
                              "WHERE host=?", (host,))
