"""Record files and the derived index ``enrich.sqlite``. The only module of ``enrich`` with SQL.

Layout (design part 2, §15.3)::

    <corpus>/enrich/<paper_id>/<profile_id>.json   records, one per paper and profile
    <corpus>/enrich/profile.json                   {"current": "<profile_id>"[, "current_facts": "<profile_id>"]}
    <corpus>/enrich/aliases.json                   optional {"task": {"gec": "grammatical error correction"}}
    <corpus>/enrich.sqlite                         derived: enrichment, facet, fact, fact_fts

The index holds only records of the current profile and only their grounded items (keywords: all).

Two current profiles (PKG-20261127-182): the meta profile (``current``: facets, keywords, enrichment rows)
and, once a results pass ran, the facts profile (``current_facts``, a ``facts/…`` prompt: result tuples in
``fact`` / ``fact_fts``, one ``fact_source`` row per paper). With ``current_facts`` set, the fact table holds
only that profile's grounded facts (``fact.source = 'facts'``); without it, the facts of the current
profile's records, as before (``source`` null). A single-key ``profile.json`` keeps working unchanged.
Records of a facts profile are grounded with ``prompt_facts.strict_ground`` after ``ground``.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from ..corpus.bundle import bundle_dirs, file_sha256, papers_dir
from .ground import ground
from .schema import lang_norm, norm_term, profile_id, validate

__all__ = ["INDEX_SCHEMA", "DB_NAME", "StoreError", "enrich_dir", "db_path", "load_doc", "load_aliases",
           "alias", "query_norm", "current_profile", "record_path", "compute", "put", "get", "records",
           "rebuild", "use", "status", "facets", "papers", "facts", "FACET_KINDS", "facet_postings", "facet_rows", "facet_values",
           "facet_paper_scores", "facet_paper_rows",
           "facet_in_text_known", "facet_cache_key", "current_facts_profile", "is_facts_profile", "ground_record",
           "index_facts", "FACT_SOURCE_FACTS", "facts_matching", "set_db_facts_profile", "db_facts_profile",
           "facts_record_current"]

INDEX_SCHEMA = "paperparse-enrich-index/1"
DB_NAME = "enrich.sqlite"
_TOK = "tokenize='unicode61 remove_diacritics 2'"  # same tokeniser as corpus/db.py
# meta list -> facet kind
_META_FACETS = {"tasks": "task", "datasets": "dataset", "languages": "language", "methods": "method",
                "metrics": "metric", "model_families": "model_family"}
FACET_KINDS = ("task", "dataset", "language", "method", "metric", "model_family", "keyword", "paper_type")

_DDL = f"""
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS enrichment(
  paper_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, created TEXT, bundle_sha256 TEXT,
  n_facts INTEGER, n_grounded INTEGER);
CREATE TABLE IF NOT EXISTS facet(paper_id TEXT NOT NULL, kind TEXT NOT NULL, norm TEXT NOT NULL, name TEXT,
  in_text INTEGER);
CREATE INDEX IF NOT EXISTS facet_kind_norm ON facet(kind, norm);
CREATE INDEX IF NOT EXISTS facet_paper ON facet(paper_id);
CREATE TABLE IF NOT EXISTS fact(
  fact_id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, task TEXT, dataset TEXT, language TEXT, metric TEXT,
  value TEXT, value_num REAL, unit TEXT, split TEXT, system TEXT, setting TEXT, is_own INTEGER,
  object_id TEXT, block_id TEXT, row INTEGER, col INTEGER, page INTEGER, quote TEXT,
  n_task TEXT, n_dataset TEXT, n_metric TEXT, n_language TEXT, row_header TEXT, col_header TEXT,
  label_source TEXT, source TEXT, n_system TEXT, row_labels TEXT, col_path TEXT);
CREATE TABLE IF NOT EXISTS fact_source(
  paper_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, bundle_sha256 TEXT, n_facts INTEGER, n_grounded INTEGER);
CREATE INDEX IF NOT EXISTS fact_task ON fact(n_task);
CREATE INDEX IF NOT EXISTS fact_dataset ON fact(n_dataset);
CREATE INDEX IF NOT EXISTS fact_language ON fact(n_language);
CREATE INDEX IF NOT EXISTS fact_paper ON fact(paper_id);
CREATE VIRTUAL TABLE IF NOT EXISTS fact_fts USING fts5(
  fact_id UNINDEXED, task, dataset, language, metric, system, setting, quote, {_TOK});
"""

_FACT_COLS = ("fact_id", "paper_id", "task", "dataset", "language", "metric", "value", "value_num", "unit",
              "split", "system", "setting", "is_own", "object_id", "block_id", "row", "col", "page", "quote",
              "n_task", "n_dataset", "n_metric", "n_language", "row_header", "col_header", "label_source", "source",
              "n_system", "row_labels", "col_path")
# PKG-182 columns (ALTER on older files); row_labels / col_path: JSON lists computed from the grid (M9)
_FACT_ADDED = ("row_header", "col_header", "label_source", "source", "n_system", "row_labels", "col_path")
FACT_SOURCE_FACTS = "facts"


class StoreError(Exception):
    """``code`` in usage / invalid / not_found; ``exit_code`` 2 or 3."""

    def __init__(self, code: str, message: str, exit_code: int, **extra):
        super().__init__(message)
        self.code, self.exit_code, self.extra = code, exit_code, extra


def enrich_dir(corpus: Path) -> Path:
    return Path(corpus) / "enrich"


def db_path(corpus: Path) -> Path:
    return Path(corpus) / DB_NAME


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{path.name}-{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _bundle(corpus: Path, paper_id: str) -> Path:
    b = papers_dir(Path(corpus)) / paper_id
    if not (b / "paper.json").is_file():
        raise StoreError("not_found", f"unknown paper: {paper_id}", 3, paper_id=paper_id)
    return b


def load_doc(corpus: Path, paper_id: str) -> tuple[dict, str]:
    """``(paper.json document, its sha256)``; StoreError(3) for an unknown paper."""
    p = _bundle(corpus, paper_id) / "paper.json"
    return _read_json(p), file_sha256(p)


# ---------------------------------------------------------------- aliases and norms

def load_aliases(corpus: Path) -> dict:
    p = enrich_dir(corpus) / "aliases.json"
    if not p.is_file():
        return {}
    d = _read_json(p)
    if not isinstance(d, dict):
        raise StoreError("invalid", f"{p}: must be an object of kind -> {{norm: norm}}", 2)
    return {k: v for k, v in d.items() if isinstance(v, dict)}


def alias(aliases: dict, kind: str, norm: str) -> str:
    return (aliases.get(kind) or {}).get(norm, norm)


def query_norm(aliases: dict, kind: str, value) -> str:
    """A user's value in the form the index stores (normalised, alias applied)."""
    n = lang_norm(value) if kind == "language" else norm_term(value)
    return alias(aliases, kind, n)


# ---------------------------------------------------------------- profiles and record files

def _profiles(corpus: Path) -> dict:
    p = enrich_dir(corpus) / "profile.json"
    if not p.is_file():
        return {}
    d = _read_json(p)
    return d if isinstance(d, dict) else {}


def current_profile(corpus: Path) -> str | None:
    return _profiles(corpus).get("current")


def current_facts_profile(corpus: Path) -> str | None:
    """The facts profile whose tuples the fact table holds (None: the current profile's facts, as before)."""
    return _profiles(corpus).get("current_facts")


def is_facts_profile(prof) -> bool:
    from .prompt_facts import is_facts_profile as f
    return f(prof)


def _set_current(corpus: Path, pid: str) -> None:
    d = {k: v for k, v in _profiles(corpus).items() if k == "current_facts"}  # the other key is kept
    _write_json(enrich_dir(corpus) / "profile.json", {"current": pid, **d})


def _set_current_facts(corpus: Path, pid: str) -> None:
    d = _profiles(corpus)
    out = {"current": d["current"]} if d.get("current") else {}
    _write_json(enrich_dir(corpus) / "profile.json", {**out, "current_facts": pid})


def record_path(corpus: Path, paper_id: str, prof: str) -> Path:
    return enrich_dir(corpus) / paper_id / f"{prof}.json"


def ground_record(record: dict, doc: dict, sha: str | None) -> dict:
    """``ground``; for a facts profile also the strict tuple rule (``prompt_facts.strict_ground``)."""
    rec = ground(record, doc, sha)
    if is_facts_profile(rec.get("profile")):
        from .prompt_facts import strict_ground
        rec = strict_ground(rec, doc)
    return rec


def compute(corpus: Path, record: dict) -> dict:
    """Validate and verify a record against its bundle, nothing written. StoreError 2 (invalid) / 3."""
    errs = validate(record)
    if errs:
        raise StoreError("invalid", f"invalid record: {len(errs)} error(s)", 2, errors=errs)
    doc, sha = load_doc(corpus, record["paper_id"])
    return ground_record(record, doc, sha)


def put(corpus: Path, record: dict) -> dict:
    """Validate → compute → write the file → index it when its profile is current (a facts profile:
    ``current_facts``, set by the first one stored)."""
    rec = compute(corpus, record)
    _write_json(record_path(corpus, rec["paper_id"], rec["profile_id"]), rec)
    if is_facts_profile(rec["profile_id"]):
        cur = current_facts_profile(corpus)
        if cur is None:
            _set_current_facts(corpus, rec["profile_id"])
            rebuild(corpus)  # the fact table switches to the facts profile
            return rec
        if cur == rec["profile_id"]:
            con = _open(corpus)
            try:
                with con:
                    index_facts(con, rec, load_aliases(corpus))
                    set_db_facts_profile(con, cur)
            finally:
                con.close()
        return rec
    cur = current_profile(corpus)
    if cur is None:
        _set_current(corpus, rec["profile_id"])
        cur = rec["profile_id"]
    if cur == rec["profile_id"]:
        con = _open(corpus)
        try:
            with con:
                _index(con, rec, load_aliases(corpus), with_facts=current_facts_profile(corpus) is None)
        finally:
            con.close()
    return rec


def get(corpus: Path, paper_id: str, profile: str | None = None) -> dict:
    prof = profile or current_profile(corpus)
    if prof is None:
        raise StoreError("not_found", "no current profile (nothing stored yet)", 3)
    p = record_path(corpus, paper_id, prof)
    if not p.is_file():
        raise StoreError("not_found", f"no record for {paper_id} with profile {prof}", 3,
                         paper_id=paper_id, profile_id=prof)
    return _read_json(p)


def records(corpus: Path, profile: str | None = None):
    """``(paper_id, profile_id, path)`` for every record file (of one profile when given)."""
    root = enrich_dir(corpus)
    if not root.is_dir():
        return []
    out = []
    for d in sorted(x for x in root.iterdir() if x.is_dir() and not x.name.startswith(".")):
        for f in sorted(d.glob("*.json")):
            if f.name.startswith(".tmp-"):
                continue
            if profile is None or f.stem == profile:
                out.append((d.name, f.stem, f))
    return out


# ---------------------------------------------------------------- index

def _open(corpus: Path) -> sqlite3.Connection:
    Path(corpus).mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path(corpus))
    con.row_factory = sqlite3.Row
    con.executescript(_DDL)
    if "in_text" not in {r[1] for r in con.execute("PRAGMA table_info(facet)")}:  # a file from before PKG-177
        con.execute("ALTER TABLE facet ADD COLUMN in_text INTEGER")
    have = {r[1] for r in con.execute("PRAGMA table_info(fact)")}
    for col in _FACT_ADDED:  # a file from before PKG-182
        if col not in have:
            con.execute(f"ALTER TABLE fact ADD COLUMN {col} TEXT")
    con.execute("CREATE INDEX IF NOT EXISTS fact_system ON fact(n_system)")
    con.execute("CREATE INDEX IF NOT EXISTS fact_source_obj ON fact(source, paper_id, object_id)")
    con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema', ?)", (INDEX_SCHEMA,))
    con.commit()
    return con



def _delete_facts(con: sqlite3.Connection, pid: str, source: str | None) -> None:
    cond = "source = ?" if source else "source IS NULL"
    old = [r[0] for r in con.execute(f"SELECT fact_id FROM fact WHERE paper_id=? AND {cond}",
                                     (pid, source) if source else (pid,))]
    con.executemany("DELETE FROM fact_fts WHERE fact_id=?", [(x,) for x in old])
    con.executemany("DELETE FROM fact WHERE fact_id=?", [(x,) for x in old])


def _index(con: sqlite3.Connection, rec: dict, aliases: dict, with_facts: bool = True) -> None:
    """Index one record of the current (meta) profile; ``with_facts`` False when a facts profile is current
    (its tuples are the fact table's; this record's facts are then not indexed)."""
    pid = rec["paper_id"]
    con.execute("DELETE FROM enrichment WHERE paper_id=?", (pid,))
    con.execute("DELETE FROM facet WHERE paper_id=?", (pid,))
    _delete_facts(con, pid, None)
    st = rec.get("stats") or {}
    con.execute("INSERT INTO enrichment VALUES(?,?,?,?,?,?)",
                (pid, rec["profile_id"], rec.get("created"), rec.get("bundle_sha256"), st.get("facts"),
                 st.get("facts_grounded")))
    rows = set()
    kw_in_text: dict = {}  # keyword norm -> 1 when any keyword with it is in the paper's text (in_text)
    meta = rec.get("meta") or {}
    for key, kind in _META_FACETS.items():
        for it in meta.get(key) or []:
            if it.get("grounded") and it.get("norm"):
                rows.add((kind, alias(aliases, kind, it["norm"]), it["name"]))
    for kw in rec.get("keywords") or []:
        if kw.get("norm"):
            n = alias(aliases, "keyword", kw["norm"])
            rows.add(("keyword", n, kw["term"]))
            kw_in_text[n] = max(kw_in_text.get(n, 0), int(bool(kw.get("in_text"))))
    if meta.get("paper_type"):
        rows.add(("paper_type", alias(aliases, "paper_type", norm_term(meta["paper_type"])), meta["paper_type"]))
    seen = set()
    for kind, norm, name in sorted(rows):
        if (kind, norm) in seen:  # one row per (paper, kind, norm); first display name wins
            continue
        seen.add((kind, norm))
        con.execute("INSERT INTO facet(paper_id, kind, norm, name, in_text) VALUES(?,?,?,?,?)",
                    (pid, kind, norm, name, kw_in_text.get(norm) if kind == "keyword" else None))
    if with_facts:
        _insert_facts(con, rec, aliases, None)


def index_facts(con: sqlite3.Connection, rec: dict, aliases: dict) -> None:
    """Index one record of the current facts profile: its ``fact_source`` row and grounded facts
    (``source = 'facts'``); the paper's earlier tuples are replaced."""
    pid = rec["paper_id"]
    con.execute("DELETE FROM fact_source WHERE paper_id=?", (pid,))
    _delete_facts(con, pid, FACT_SOURCE_FACTS)
    st = rec.get("stats") or {}
    con.execute("INSERT INTO fact_source VALUES(?,?,?,?,?)", (pid, rec["profile_id"], rec.get("bundle_sha256"),
                                                              st.get("facts"), st.get("facts_grounded")))
    _insert_facts(con, rec, aliases, FACT_SOURCE_FACTS)


def _json_list(v) -> str | None:
    return None if v is None else json.dumps(list(v), ensure_ascii=False)


def set_db_facts_profile(con: sqlite3.Connection, pid: str | None) -> None:
    """The facts profile the tuple rows belong to, in the same transaction as the rows (``meta``)."""
    if pid is None:
        con.execute("DELETE FROM meta WHERE key = 'current_facts'")
    else:
        con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('current_facts', ?)", (pid,))


def db_facts_profile(corpus: Path) -> str | None:
    """The facts profile committed with the tuple rows of ``enrich.sqlite`` (None: none, or no file)."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        r = con.execute("SELECT value FROM meta WHERE key = 'current_facts'").fetchone()
        return r[0] if r else None
    except sqlite3.Error:
        return None
    finally:
        con.close()


def facts_record_current(corpus: Path, rec: dict) -> bool:
    """A facts record may be indexed: made from the current ``paper.json`` and grounded under the current
    ``FACTS_GROUND_FORMAT`` (a stale record is left out until the facts pass grounds or re-asks it)."""
    from .run import FACTS_GROUND_FORMAT
    pj = papers_dir(Path(corpus)) / str(rec.get("paper_id")) / "paper.json"
    if not pj.is_file() or rec.get("bundle_sha256") != file_sha256(pj):
        return False
    run = ((rec.get("profile") or {}).get("params") or {}).get("run") or {}
    return "ground_format" not in run or run["ground_format"] == FACTS_GROUND_FORMAT  # (a hand-put record: none)


def _insert_facts(con: sqlite3.Connection, rec: dict, aliases: dict, source: str | None) -> None:
    pid = rec["paper_id"]
    for f in rec.get("facts") or []:
        if not f.get("grounded"):
            continue
        loc = f.get("locator") or {}
        n = f.get("norms") or {}
        is_own = f.get("is_own")
        row = {"fact_id": f"{pid}:{f['id']}", "paper_id": pid, "task": f.get("task"), "dataset": f.get("dataset"),
               "language": f.get("language"), "metric": f.get("metric"), "value": str(f.get("value")),
               "value_num": f.get("value_num"), "unit": f.get("unit"), "split": f.get("split"),
               "system": f.get("system"), "setting": f.get("setting"),
               "is_own": None if is_own is None else int(bool(is_own)),
               "object_id": loc.get("object_id"), "block_id": loc.get("block_id"), "row": loc.get("row"),
               "col": loc.get("col"), "page": f.get("page"), "quote": f.get("quote"),
               "n_task": alias(aliases, "task", n.get("task", "")),
               "n_dataset": alias(aliases, "dataset", n.get("dataset", "")),
               "n_metric": alias(aliases, "metric", n.get("metric", "")),
               "n_language": alias(aliases, "language", n.get("language", "")),
               "row_header": loc.get("row_header"), "col_header": loc.get("col_header"),
               "label_source": ((f.get("checks") or {}).get("tuple") or {}).get("label_source"), "source": source,
               "n_system": alias(aliases, "system", norm_term(f.get("system"))),
               "row_labels": _json_list(((f.get("checks") or {}).get("tuple") or {}).get("row_labels")),
               "col_path": _json_list(((f.get("checks") or {}).get("tuple") or {}).get("col_path"))}
        con.execute(f"INSERT INTO fact({','.join(_FACT_COLS)}) VALUES({','.join('?' * len(_FACT_COLS))})",
                    [row[c] for c in _FACT_COLS])
        con.execute("INSERT INTO fact_fts(fact_id, task, dataset, language, metric, system, setting, quote) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (row["fact_id"], row["task"], row["dataset"], row["language"], row["metric"], row["system"],
                     row["setting"], row["quote"]))


def rebuild(corpus: Path) -> dict:
    """Delete ``enrich.sqlite`` and index every record of the current profile (and, when set, the tuples of
    every record of the current facts profile; ``facts_indexed``)."""
    db = db_path(corpus)
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    cur = current_profile(corpus)
    curf = current_facts_profile(corpus)
    aliases = load_aliases(corpus)
    out = {"profile_id": cur, "indexed": 0, "errors": []}
    if curf:
        out.update(facts_profile_id=curf, facts_indexed=0)
    con = _open(corpus)
    try:
        for prof, key in ((cur, "indexed"), (curf, "facts_indexed")):
            if not prof:
                continue
            for pid, _, path in records(corpus, prof):
                try:
                    rec = _read_json(path)
                    if key == "facts_indexed" and not facts_record_current(corpus, rec):
                        out["facts_skipped_stale"] = out.get("facts_skipped_stale", 0) + 1
                        continue
                    with con:
                        if key == "indexed":
                            _index(con, rec, aliases, with_facts=curf is None)
                        else:
                            index_facts(con, rec, aliases)
                    out[key] += 1
                except (OSError, ValueError, KeyError, TypeError) as e:
                    out["errors"].append({"path": str(path), "error": f"{type(e).__name__}: {e}"})
        if curf:
            with con:
                set_db_facts_profile(con, curf)
    finally:
        con.close()
    return out


def use(corpus: Path, profile: str) -> dict:
    """Make a profile current (a ``facts-…`` profile: ``current_facts``) and rebuild the index."""
    if not records(corpus, profile):
        raise StoreError("not_found", f"no record with profile {profile}", 3, profile_id=profile)
    if is_facts_profile(profile):
        _set_current_facts(corpus, profile)
    else:
        _set_current(corpus, profile)
    return rebuild(corpus)


def status(corpus: Path) -> dict:
    corpus = Path(corpus)
    bundles = {b.name: b for b in bundle_dirs(corpus)}
    per: dict[str, int] = {}
    for _, prof, _ in records(corpus):
        per[prof] = per.get(prof, 0) + 1
    cur = current_profile(corpus)
    stale, have = [], set()
    if cur:
        for pid, _, path in records(corpus, cur):
            have.add(pid)
            b = bundles.get(pid)
            try:
                rec_sha = _read_json(path).get("bundle_sha256")
            except (OSError, ValueError):
                rec_sha = None
            if b is None or rec_sha != file_sha256(b / "paper.json"):
                stale.append(pid)
    out = {"profile_id": cur, "bundles": len(bundles), "enriched": per, "stale": stale,
           "missing": sorted(set(bundles) - have)}
    if current_facts_profile(corpus):
        out["facts_profile_id"] = current_facts_profile(corpus)
    return out


# ---------------------------------------------------------------- queries

def facets(corpus: Path, kind: str, match: str | None = None, limit: int = 100) -> list[dict]:
    con = _open(corpus)
    try:
        sql = "SELECT norm, MIN(name) AS name, COUNT(DISTINCT paper_id) AS papers FROM facet WHERE kind=?"
        args: list = [kind]
        if match:
            sql += " AND instr(norm, ?) > 0"
            args.append(norm_term(match))
        sql += " GROUP BY norm ORDER BY papers DESC, norm LIMIT ?"
        args.append(int(limit))
        return [dict(r) for r in con.execute(sql, args)]
    finally:
        con.close()


def papers(corpus: Path, filters: list[tuple[str, str]], limit: int = 100) -> list[str]:
    aliases = load_aliases(corpus)
    con = _open(corpus)
    try:
        sql = "SELECT paper_id FROM enrichment"
        args: list = []
        conds = []
        for kind, value in filters:
            conds.append("paper_id IN (SELECT paper_id FROM facet WHERE kind=? AND norm=?)")
            args += [kind, query_norm(aliases, kind, value)]
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY paper_id LIMIT ?"
        args.append(int(limit))
        return [r[0] for r in con.execute(sql, args)]
    finally:
        con.close()


def facts(corpus: Path, task=None, dataset=None, language=None, metric=None, paper=None, text=None,
          limit: int = 50) -> list[dict]:
    aliases = load_aliases(corpus)
    con = _open(corpus)
    try:
        conds, args = [], []
        for col, kind, v in (("n_task", "task", task), ("n_dataset", "dataset", dataset),
                             ("n_language", "language", language), ("n_metric", "metric", metric)):
            if v is not None and v != "":
                conds.append(f"f.{col}=?")
                args.append(query_norm(aliases, kind, v))
        if paper:
            conds.append("f.paper_id=?")
            args.append(paper)
        if text:
            conds.append("f.fact_id IN (SELECT fact_id FROM fact_fts WHERE fact_fts MATCH ?)")
            args.append(text)
        sql = "SELECT f.* FROM fact f"
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY f.paper_id, f.fact_id LIMIT ?"
        args.append(int(limit))
        try:
            rows = con.execute(sql, args).fetchall()
        except sqlite3.OperationalError as e:
            raise StoreError("usage", f"bad --text query: {e}", 2) from e
        out = []
        for r in rows:
            d = dict(r)
            d["is_own"] = None if d["is_own"] is None else bool(d["is_own"])
            out.append(d)
        return out
    finally:
        con.close()


# ---------------------------------------------------------------- read-only lookups (PKG-178)

def _open_ro(corpus: Path) -> sqlite3.Connection | None:
    """``enrich.sqlite`` read-only (never created, never written); None when it does not exist."""
    p = db_path(corpus)
    if not p.is_file():
        return None
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


_CODE_LIKE = __import__("re").compile(r"^[a-z]{2,3}$")


_FACET_CACHE: dict = {}  # per process: {corpus: {"key", "lang", "df", "n"}}
FACET_CACHE_MAX = 200_000  # df entries kept per corpus


def facet_cache_key(corpus: Path):
    """The cache key: the ``enrich.sqlite`` file's stat (inode, size, mtime_ns) together with the
    ``enrich-sqlite`` content digest the index's ``state/enrich.json`` records (None without a
    manifest). Never a table digest computed per query (seconds at 85k papers). None without a table."""
    corpus = Path(corpus)
    try:
        st = db_path(corpus).stat()
    except OSError:
        return None
    digest = None
    try:
        man = json.loads((corpus / "state" / "enrich.json").read_text(encoding="utf-8"))
        digest = ((man.get("shards") or {}).get("enrich-sqlite") or {}).get("sha256")
    except (OSError, ValueError, AttributeError):
        digest = None
    return (st.st_ino, st.st_size, st.st_mtime_ns, digest)


def _cache(corpus: Path, con: sqlite3.Connection) -> dict:
    key = facet_cache_key(corpus)
    c = _FACET_CACHE.get(str(corpus))
    if c is None or c["key"] != key or key is None:
        lang: dict = {}
        for r in con.execute("SELECT DISTINCT norm, name FROM facet WHERE kind = 'language' ORDER BY norm, name"):
            lang.setdefault(norm_term(r["name"]), r["norm"])
        c = {"key": key, "lang": lang, "df": {}, "n": con.execute("SELECT count(*) FROM enrichment").fetchone()[0]}
        _FACET_CACHE[str(corpus)] = c
    return c


def facet_postings(corpus: Path, pairs, limit: int | None = None) -> dict | None:
    """For ``(kind, value)`` pairs (query n-grams, as typed): the stored value they name and its
    document frequency. Kinds other than ``language``: ``query_norm`` (normalised, alias applied).
    ``language``: by name only — ``norm_term`` then the alias, or the normalised name of a stored
    language; a bare 2–3 letter token (``it``, ``to``) never matches (free text is full of them).
    Returns ``{"profile_id", "n_papers" (indexed records), "values": {(kind, value): {"norm", "name",
    "df"}}}`` with only the pairs that match; None when there is no ``enrich.sqlite``. Read-only; ``df``
    is counted in SQL. Language names, ``df`` and ``n_papers`` are cached per process, keyed by the
    file's stat and the manifest's content digest (``facet_cache_key``). ``limit`` is accepted for compatibility and unused."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        aliases = load_aliases(corpus)
        cache = _cache(Path(corpus), con)
        want: dict = {}
        for kind, value in pairs:
            if kind == "language":
                v = norm_term(value)
                if not v or _CODE_LIKE.match(v):
                    continue
                cands = {alias(aliases, "language", v)}
                if v in cache["lang"]:
                    cands.add(cache["lang"][v])
                for n in cands:
                    want.setdefault((kind, n), []).append((kind, value))
                continue
            n = query_norm(aliases, kind, value)
            if n:
                want.setdefault((kind, n), []).append((kind, value))
        df = cache["df"]
        todo = sorted(kn for kn in want if kn not in df)
        for i in range(0, len(todo), 400):
            part = todo[i:i + 400]
            cond = " OR ".join("(kind = ? AND norm = ?)" for _ in part)
            got = {(r["kind"], r["norm"]): (r["name"], r["df"]) for r in con.execute(
                f"SELECT kind, norm, MIN(name) AS name, COUNT(DISTINCT paper_id) AS df FROM facet WHERE {cond} "
                f"GROUP BY kind, norm", [x for kn in part for x in kn])}
            if len(df) + len(part) > FACET_CACHE_MAX:
                df.clear()
            for kn in part:
                df[kn] = got.get(kn)  # None: no such value (cached too)
        out: dict = {}
        for kn in sorted(want):
            hit = df.get(kn)
            if hit is None:
                continue
            name, n_df = hit
            for pair in want[kn]:
                if pair not in out or out[pair]["df"] < n_df:
                    out[pair] = {"norm": kn[1], "name": name or kn[1], "df": n_df}
        return {"profile_id": current_profile(corpus), "n_papers": cache["n"], "values": out}
    finally:
        con.close()


def _in_text_known(con: sqlite3.Connection) -> bool:
    return "in_text" in {r[1] for r in con.execute("PRAGMA table_info(facet)")}


def facet_in_text_known(corpus: Path) -> bool | None:
    """Whether the facet table carries the keyword ``in_text`` flag (None: no ``enrich.sqlite``)."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        return _in_text_known(con)
    finally:
        con.close()


def _kw_cond(con: sqlite3.Connection, in_text: bool) -> str:
    """``in_text``: keyword rows count only when found in the paper's text (``facet.in_text = 1``); a
    table without the column keeps no keyword row."""
    if not in_text:
        return ""
    return " AND (kind != 'keyword' OR in_text = 1)" if _in_text_known(con) else " AND kind != 'keyword'"


def facet_paper_scores(corpus: Path, weights: dict, paper_ids, *, keywords_in_text: bool = False) -> dict | None:
    """``{paper_id: Σ weight}`` over the given ``{(kind, norm): weight}`` values each paper holds,
    summed in SQL, for ``paper_ids`` only; ``keywords_in_text``: keyword values count only where the
    keyword is in the paper's text. None when there is no ``enrich.sqlite``. Read-only."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        keys = sorted(weights)
        ids = list(dict.fromkeys(paper_ids))
        out: dict = {}
        if not keys or not ids:
            return out
        kw = _kw_cond(con, keywords_in_text)
        for i in range(0, len(keys), 200):
            kpart = keys[i:i + 200]
            case = " ".join("WHEN kind = ? AND norm = ? THEN ?" for _ in kpart)
            cargs = [x for kn in kpart for x in (*kn, float(weights[kn]))]
            cond = " OR ".join("(kind = ? AND norm = ?)" for _ in kpart)
            kargs = [x for kn in kpart for x in kn]
            for j in range(0, len(ids), 500):
                ipart = ids[j:j + 500]
                for r in con.execute(f"SELECT paper_id, SUM(CASE {case} ELSE 0 END) FROM "
                                     f"(SELECT DISTINCT paper_id, kind, norm FROM facet INDEXED BY facet_paper WHERE ({cond}){kw} AND paper_id IN "
                                     f"({','.join('?' * len(ipart))})) GROUP BY paper_id",
                                     [*cargs, *kargs, *ipart]):
                    out[r[0]] = out.get(r[0], 0.0) + float(r[1])
        return out
    finally:
        con.close()


def facet_paper_rows(corpus: Path, values, paper_ids, *, keywords_in_text: bool = False) -> list[tuple] | None:
    """``(paper_id, kind, norm, name)`` of the given ``(kind, norm)`` values held by ``paper_ids``
    (``keywords_in_text`` as ``facet_paper_scores``), sorted. None when there is no ``enrich.sqlite``."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        keys = sorted(set(values))
        ids = list(dict.fromkeys(paper_ids))
        kw = _kw_cond(con, keywords_in_text)
        out: list = []
        for i in range(0, len(keys), 200):
            kpart = keys[i:i + 200]
            cond = " OR ".join("(kind = ? AND norm = ?)" for _ in kpart)
            for j in range(0, len(ids), 500):
                ipart = ids[j:j + 500]
                out += [tuple(r) for r in con.execute(
                    f"SELECT DISTINCT paper_id, kind, norm, name FROM facet INDEXED BY facet_paper WHERE ({cond}){kw} AND paper_id IN "
                    f"({','.join('?' * len(ipart))})", [x for kn in kpart for x in kn] + ipart)]
        return sorted(out)
    finally:
        con.close()


def facet_rows(corpus: Path) -> int | None:
    """Rows of the facet table (None: no ``enrich.sqlite``). Read-only."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        return con.execute("SELECT count(*) FROM facet").fetchone()[0]
    finally:
        con.close()


def facet_values(corpus: Path, kind: str, match: str | None = None, limit: int = 100) -> list[dict] | None:
    """``facets`` without writing anything (``enrich.sqlite`` opened read-only); None when it does not exist."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        sql = "SELECT norm, MIN(name) AS name, COUNT(DISTINCT paper_id) AS papers FROM facet WHERE kind=?"
        args: list = [kind]
        if match:
            sql += " AND instr(norm, ?) > 0"
            args.append(norm_term(match))
        sql += " GROUP BY norm ORDER BY papers DESC, norm LIMIT ?"
        args.append(max(1, min(int(limit), 32_000)))
        return [dict(r) for r in con.execute(sql, args)]
    finally:
        con.close()


def facts_matching(corpus: Path, *, n_task: str | None = None, n_dataset: str | None = None,
                   n_metric: str | None = None, n_system: str | None = None, source: str | None = FACT_SOURCE_FACTS,
                   columns: str = "*", tables=None, limit: int = 32_000) -> list[dict] | None:
    """Grounded tuples whose stored norms equal the given ones (already normalised, aliases applied; a
    missing one is not a condition), filtered in SQL, read-only, by paper id and fact id; ``source``: only
    rows of that source (``facts``: the facts profile's tuples); ``tables``: only these ``(paper_id,
    object_id)``; at most ``limit`` (≤ 32 000). None without ``enrich.sqlite``."""
    con = _open_ro(corpus)
    if con is None:
        return None
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(fact)")}
        conds, args = ["1 = 1"], []
        for col, v in (("n_task", n_task), ("n_dataset", n_dataset), ("n_metric", n_metric), ("n_system", n_system)):
            if v:
                if col not in cols:
                    return []
                conds.append(f"{col} = ?")
                args.append(v)
        if source is not None:
            if "source" not in cols:
                return []
            conds.append("source = ?")
            args.append(source)
        out: list = []
        lim = max(1, min(int(limit), 32_000))
        if tables is not None:
            tl = sorted(set(tables))
            for i in range(0, len(tl), 400):
                part = tl[i:i + 400]
                cond = " OR ".join("(paper_id = ? AND object_id = ?)" for _ in part)
                out += [dict(r) for r in con.execute(
                    f"SELECT {columns} FROM fact WHERE {' AND '.join(conds)} AND ({cond}) ORDER BY paper_id, fact_id",
                    args + [x for t in part for x in t])]
        else:
            out = [dict(r) for r in con.execute(
                f"SELECT {columns} FROM fact WHERE {' AND '.join(conds)} ORDER BY paper_id, fact_id LIMIT ?",
                args + [lim])]
        for d in out:
            if "is_own" in d:
                d["is_own"] = None if d.get("is_own") is None else bool(d["is_own"])
            for c in ("row_labels", "col_path"):
                if c in d:
                    d[c] = json.loads(d[c]) if d[c] else None
        return out
    finally:
        con.close()
