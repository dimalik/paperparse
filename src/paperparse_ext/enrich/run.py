"""``run_meta``: one resumable meta pass (prompt ``meta/v1``) over the bundles of a corpus (PKG-177).

Selection: papers in ``paper_id`` order (all bundles, or ``paper_ids``; ``max_papers`` keeps the
first N). A paper's record is **current** when (``current_record``) it was made from the current
``paper.json`` (``bundle_sha256``), under the same base profile (prompt, prompt hash, model,
parameters; ``prompt_meta.base_profile``) and its run facts (``profile.params.run``) meet
``require`` — under a vLLM serve profile: backend ``vllm`` and the vLLM version of
``serve/vllm.lock``. Anything else is asked again (a record made by another backend, by another vLLM
version, from an older bundle). A current record whose ``ground_format`` is not ``GROUND_FORMAT`` is
grounded again from its stored answer, without a model call (``regrounded``); when it no longer
validates, it is moved aside (``<record>.json.invalid``) and asked again; a failed re-ask leaves the
paper failed, with no record.

Per paper: ``render_meta_input`` → ``complete_json`` → ``to_record`` → ``schema.validate`` +
``string_errors`` → ``store.compute`` (grounding; outside the lock) → under one lock: the bundle is
checked unchanged (else ``bundle_changed``), the record file is written and its line is appended and
flushed to ``enrich/runs-<profile_id>.jsonl`` (provenance and timing; information only). Retries:
an answer cut at ``max_tokens`` is asked again with ``CUT_RETRY`` sampling and seed + 1 (counted);
an invalid answer is asked once more with its error list (``max_tokens`` capped so prompt + answer
fit ``max_model_len`` when known, else ``context_overflow``). Failures go to
``enrich/failed-<profile_id>.jsonl`` with a code: ``invalid``, ``cut``, ``input_rejected``,
``context_overflow``, ``endpoint_error`` (3 attempts across endpoints failed), ``bundle_changed``,
``internal`` (an exception in rendering, grounding or writing; its type is named). Only a
``BaseException`` that is not an ``Exception`` (Ctrl-C, exit) is fatal. When the first
``CONFIG_K`` (20) answers are all the same HTTP 400, the run stops with ``ConfigError``.

After the pool has ended (also after Ctrl-C or a stop): the failed list is written, then
``enrich.sqlite`` is rebuilt exactly from the current records of the selection's universe
(``universe``; default every bundle) and the profile is made current (``rebuild_exact``). Records
carry no wall-clock value: equal answers give equal bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path

from ..corpus.bundle import bundle_dirs, file_sha256, papers_dir
from . import prompt_meta, store
from .llm import BadOutput, ChatClient, ConfigError, Endpoint, InputRejected, run_pool
from .schema import norm_term, profile_id, validate

__all__ = ["run_meta", "measure", "failed_path", "runs_path", "current_record", "current_records", "TOP_FACETS",
           "GROUND_FORMAT", "rebuild_exact", "table_digest", "table_mismatch", "negative_probes", "read_jsonl",
           "run_facts_ok", "CONFIG_K", "FAILURE_CODES", "reground", "current_fact_records", "run_facts",
           "FACTS_GROUND_FORMAT", "facts_failed_path", "facts_current_records", "rebuild_facts_exact",
           "facts_table_digest", "facts_table_mismatch", "measure_facts", "parts_path", "tables_failed"]

# Bump by hand when ``enrich/ground.py`` (or the norms of ``enrich/schema.py``) change a computed field
# of a stored record: reused records are then grounded again, without a model call.
GROUND_FORMAT = 4  # 3 (PKG-182): non-bare numeric headers only inside structural header rows; 4: group headings
TOP_FACETS = 30
CONFIG_K = 20
MIN_RETRY_TOKENS = 256
FAILURE_CODES = ("invalid", "cut", "input_rejected", "context_overflow", "endpoint_error", "bundle_changed", "internal")
_CONTEXT_MSG = re.compile(r"context length|context window|maximum context|too many tokens|exceed", re.I)
_FACET_OF = {"tasks": "task", "datasets": "dataset", "languages": "language", "methods": "method",
             "metrics": "metric", "model_families": "model_family"}
RUN = prompt_meta.RUN_KEY


def failed_path(corpus: Path, prof_id: str) -> Path:
    return store.enrich_dir(corpus) / f"failed-{prof_id}.jsonl"


def runs_path(corpus: Path, prof_id: str) -> Path:
    return store.enrich_dir(corpus) / f"runs-{prof_id}.jsonl"


def read_jsonl(p: Path) -> list[dict]:
    """The JSON objects of a JSON-lines file; a line that does not parse (a torn last line) is skipped."""
    if not Path(p).is_file():
        return []
    out = []
    for x in Path(p).read_text(encoding="utf-8", errors="replace").splitlines():
        if not x.strip():
            continue
        try:
            r = json.loads(x)
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


_read_jsonl = read_jsonl  # earlier name


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".tmp-{p.name}-{os.getpid()}")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                           for r in rows), encoding="utf-8")
    os.replace(tmp, p)


def _write_record(corpus: Path, rec: dict) -> Path:
    """The record file, as ``store.put`` writes it (atomic, sorted keys)."""
    path = store.record_path(corpus, rec["paper_id"], rec["profile_id"])
    store._write_json(path, rec)
    return path


def run_facts_ok(rec: dict, require: dict | None) -> bool:
    if not require:
        return True
    run = ((rec.get("profile") or {}).get("params") or {}).get(RUN) or {}
    return all(run.get(k) == v for k, v in require.items())


def current_record(corpus: Path, paper_id: str, prof: dict, bundle_sha: str, require: dict | None = None) -> dict | None:
    """The stored record when it was made from this ``paper.json``, under ``prof`` (run facts left
    out) and with run facts meeting ``require``."""
    p = store.record_path(corpus, paper_id, profile_id(prof))
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (isinstance(rec, dict) and rec.get("bundle_sha256") == bundle_sha
            and prompt_meta.base_profile(rec.get("profile")) == prompt_meta.base_profile(prof)
            and run_facts_ok(rec, require)):
        return rec
    return None


def current_records(corpus, prof: dict, paper_ids, require: dict | None = None) -> dict:
    """``{paper_id: (record, record file sha256)}`` of the papers with a current record (one read of
    each ``paper.json`` and each record file)."""
    corpus = Path(corpus)
    pid_prof = profile_id(prof)
    want = prompt_meta.base_profile(prof)
    out = {}
    for p in paper_ids:
        pj = papers_dir(corpus) / p / "paper.json"
        if not pj.is_file():
            continue
        try:
            raw = store.record_path(corpus, p, pid_prof).read_bytes()
            rec = json.loads(raw)
        except (OSError, ValueError):
            continue
        if (isinstance(rec, dict) and prompt_meta.base_profile(rec.get("profile")) == want
                and run_facts_ok(rec, require) and rec.get("bundle_sha256") == file_sha256(pj)):
            out[p] = (rec, hashlib.sha256(raw).hexdigest())
    return out


def _add_usage(a: dict, b: dict) -> dict:
    out = {}
    for k in ("tokens_in", "tokens_out"):
        x, y = a.get(k), b.get(k)
        out[k] = None if x is None and y is None else (x or 0) + (y or 0)
    return out


# --- the exact facet table ----------------------------------------------------------------------

_TABLES = (("enrichment", "paper_id, profile_id, created, bundle_sha256, n_facts, n_grounded"),
           ("facet", "paper_id, kind, norm, name, in_text"),
           ("fact", "fact_id, paper_id, metric, value, quote"))


def _rows(con: sqlite3.Connection) -> dict:
    """The meta profile's rows. Tuples of a facts profile (``fact.source = 'facts'``, PKG-182) are not
    part of them (the results stage's digest covers those): the meta digest is unchanged by a facts pass."""
    has_source = "source" in {r[1] for r in con.execute("PRAGMA table_info(fact)")}
    out = {}
    for t, cols in _TABLES:
        where = " WHERE source IS NOT 'facts'" if t == "fact" and has_source else ""
        out[t] = sorted(tuple(r) for r in con.execute(f"SELECT {cols} FROM {t}{where}"))
    return out


def _implied(corpus: Path, recs: dict) -> dict:
    """The rows ``store._index`` gives for exactly these records (an in-memory database)."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(store._DDL)
        aliases = store.load_aliases(corpus)
        with_facts = store.current_facts_profile(corpus) is None
        for p in sorted(recs):
            store._index(con, recs[p][0], aliases, with_facts=with_facts)
        return _rows(con)
    finally:
        con.close()


def table_digest(corpus) -> dict:
    """Content digest of ``enrich.sqlite`` (``enrichment``, ``facet``, ``fact`` rows, sorted); ``None``
    sha without the file."""
    db = store.db_path(Path(corpus))
    if not db.is_file():
        return {"sha256": None, "rows": 0}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = _rows(con)
    except sqlite3.Error:
        return {"sha256": "unreadable", "rows": 0}
    finally:
        con.close()
    h = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return {"sha256": h.hexdigest(), "rows": sum(len(v) for v in rows.values())}


def table_mismatch(corpus, recs: dict) -> int:
    """Rows in ``enrich.sqlite`` that the current records do not imply, plus rows they imply that are
    missing (``recs``: ``current_records``)."""
    corpus = Path(corpus)
    want = _implied(corpus, recs)
    db = store.db_path(corpus)
    if not db.is_file():
        return sum(len(v) for v in want.values()) or 1
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        have = _rows(con)
    except sqlite3.Error:
        return sum(len(v) for v in want.values()) or 1
    finally:
        con.close()
    return sum(sum(((Counter(want[t]) - Counter(have[t])) + (Counter(have[t]) - Counter(want[t]))).values())
               for t in want)


def rebuild_exact(corpus, prof: dict, paper_ids, require: dict | None = None, recs: dict | None = None) -> dict:
    """Delete ``enrich.sqlite`` and index exactly the current records of ``paper_ids``; the profile
    becomes current. Returns ``{profile_id, indexed, sha256, rows}``."""
    corpus = Path(corpus)
    recs = recs if recs is not None else current_records(corpus, prof, paper_ids, require)
    pid_prof = profile_id(prof)
    db = store.db_path(corpus)
    curf = store.current_facts_profile(corpus)
    kept = _tuple_rows(db) if curf else None  # the facts profile's rows survive a meta rebuild as they are
    kept_prof = _db_meta(db, "current_facts") if kept else None  # … stamped with the profile the old database stated
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    store._set_current(corpus, pid_prof)
    aliases = store.load_aliases(corpus)
    con = store._open(corpus)
    try:
        with con:
            for p in sorted(recs):
                store._index(con, recs[p][0], aliases, with_facts=curf is None)
            if kept:
                _restore_tuple_rows(con, kept)
                store.set_db_facts_profile(con, kept_prof)
    finally:
        con.close()
    return {"profile_id": pid_prof, "indexed": len(recs), **table_digest(corpus)}


def _db_meta(db: Path, key: str) -> str | None:
    if not Path(db).is_file():
        return None
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        r = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return r[0] if r else None
    except sqlite3.Error:
        return None
    finally:
        con.close()


def _tuple_rows(db: Path) -> dict | None:
    """The facts profile's rows of an ``enrich.sqlite`` (``fact`` with ``source = 'facts'``, ``fact_source``)."""
    if not Path(db).is_file():
        return None
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if "source" not in {r[1] for r in con.execute("PRAGMA table_info(fact)")}:
            return None
        return {"fact": [dict(r) for r in con.execute("SELECT * FROM fact WHERE source = 'facts' ORDER BY fact_id")],
                "fact_source": [dict(r) for r in con.execute("SELECT * FROM fact_source ORDER BY paper_id")]}
    except sqlite3.Error:
        return None
    finally:
        con.close()


def _restore_tuple_rows(con: sqlite3.Connection, kept: dict) -> None:
    for r in kept["fact_source"]:
        con.execute("INSERT INTO fact_source(paper_id, profile_id, bundle_sha256, n_facts, n_grounded) VALUES(?,?,?,?,?)",
                    (r["paper_id"], r["profile_id"], r["bundle_sha256"], r["n_facts"], r["n_grounded"]))
    cols = store._FACT_COLS
    for r in kept["fact"]:
        con.execute(f"INSERT INTO fact({','.join(cols)}) VALUES({','.join('?' * len(cols))})", [r.get(c) for c in cols])
        con.execute("INSERT INTO fact_fts(fact_id, task, dataset, language, metric, system, setting, quote) "
                    "VALUES(?,?,?,?,?,?,?,?)", (r["fact_id"], r["task"], r["dataset"], r["language"], r["metric"],
                                               r["system"], r["setting"], r["quote"]))


def current_fact_records(corpus, prof_id: str, paper_ids) -> dict:
    """``{paper_id: record}`` of the facts profile ``prof_id`` made from the current ``paper.json`` (the
    tuples a meta rebuild keeps; the results stage rebuilds them exactly under its own rule)."""
    corpus = Path(corpus)
    out = {}
    for p in paper_ids:
        pj = papers_dir(corpus) / p / "paper.json"
        rp = store.record_path(corpus, p, prof_id)
        if not pj.is_file() or not rp.is_file():
            continue
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and rec.get("bundle_sha256") == file_sha256(pj):
            out[p] = rec
    return out


# --- the pass -----------------------------------------------------------------------------------

def reground(corpus, prof: dict, paper_ids, require: dict | None = None, invalid: list | None = None,
             fmt=None) -> int:
    """Ground again, from their stored answers and without a model call, the current records whose
    ``ground_format`` is not ``GROUND_FORMAT``; returns how many. A record that no longer validates is
    never current: it is moved aside to ``<record>.json.invalid`` (no longer read as a record, not
    indexed, not measured) and its paper id is appended to ``invalid`` (to be asked again)."""
    corpus = Path(corpus)
    fmt = GROUND_FORMAT if fmt is None else fmt  # (read at call time)
    n = 0
    for p, (rec, _) in current_records(corpus, prof, paper_ids, require).items():
        run = rec["profile"]["params"].get(RUN) or {}
        if run.get("ground_format") != fmt:
            rec["profile"]["params"][RUN] = {**run, "ground_format": fmt}
            try:
                computed = store.compute(corpus, rec)
            except store.StoreError as e:
                if e.code != "invalid":
                    raise
                path = store.record_path(corpus, p, profile_id(prof))
                os.replace(path, path.with_name(path.name + ".invalid"))
                if invalid is not None:
                    invalid.append(p)
                continue
            _write_record(corpus, computed)
            n += 1
    return n


def _overflow_cap(max_model_len, usage: dict, note: str, max_tokens: int) -> int | None:
    """``max_tokens`` for a retry that carries the first answer and the error list, or None when it
    cannot fit ``max_model_len``."""
    if not max_model_len:
        return max_tokens
    used = (usage.get("tokens_in") or 0) + (usage.get("tokens_out") or 0) + len(note) // 3 + 64
    cap = min(max_tokens, int(max_model_len) - used)
    return cap if cap >= MIN_RETRY_TOKENS else None


def run_meta(corpus, *, endpoints: list[str], model_name: str, workers: int = 24, paper_ids=None,
             max_papers: int | None = None, max_chars: int = prompt_meta.DEFAULT_MAX_CHARS,
             max_tokens: int = prompt_meta.DEFAULT_MAX_TOKENS, seed: int = prompt_meta.SEED,
             sampling: str = "greedy", transport=None, provenance: dict | None = None, require: dict | None = None,
             max_model_len: int | None = None, universe=None, log=None) -> dict:
    """Run the meta pass; returns the run summary (see the module notes). ``provenance``: the run facts
    written into each record (backend, weights_revision, vllm_version); ``require``: run facts a reused
    record must have; ``universe``: the papers whose current records make the facet table (default:
    every bundle)."""
    corpus = Path(corpus)
    log = log or (lambda m: None)
    if not endpoints:
        raise ValueError("no endpoint given")
    clients = [ChatClient(u, model=model_name, transport=transport) for u in endpoints]  # NotLocal first
    prof = prompt_meta.profile(model_name, max_chars=max_chars, max_tokens=max_tokens, seed=seed, sampling=sampling)
    pid_prof = profile_id(prof)
    have = [b.name for b in bundle_dirs(corpus)]
    if paper_ids is None:
        sel = have
    else:
        hs = set(have)
        sel = sorted(set(paper_ids))
        missing = [p for p in sel if p not in hs]
        if missing:
            raise ValueError(f"no bundle for {len(missing)} paper(s): {missing[:5]}")
    if max_papers is not None:
        sel = sel[:max(0, int(max_papers))]
    universe = list(universe) if universe is not None else have
    facts = {k: v for k, v in (provenance or {}).items()}
    facts["ground_format"] = GROUND_FORMAT
    shas = {p: file_sha256(papers_dir(corpus) / p / "paper.json") for p in sel}
    todo = [p for p in sel if current_record(corpus, p, prof, shas[p], require) is None]
    stale: list = []  # records that no longer validate: not current, asked again
    regrounded = reground(corpus, prof, [p for p in sel if p not in set(todo)], require, invalid=stale)
    if stale:
        todo = [p for p in sel if p in set(todo) | set(stale)]
    log(f"meta pass {pid_prof}: {len(sel)} papers, {len(todo)} to ask, {regrounded} grounded again; "
        f"{len(clients)} endpoint(s) × {workers} threads")
    put_lock = threading.Lock()
    stop = threading.Event()
    results: dict[str, dict] = {}
    rp = runs_path(corpus, pid_prof)
    rp.parent.mkdir(parents=True, exist_ok=True)
    runs_f = open(rp, "a", encoding="utf-8")
    first: list = []

    def failure(paper_id, sha, attempts, code, errors, usage=None, t0=None, sampling_used=None, rejected=None):
        out = {"paper_id": paper_id, "bundle_sha256": sha, "ok": False, "attempts": attempts, "error": code,
               "errors": [str(e)[:500] for e in errors][:20], "usage": usage or {}, "sampling": sampling_used,
               "seconds": round(time.monotonic() - t0, 3) if t0 else None}
        if rejected is not None:
            out["rejected"] = rejected  # the server's HTTP 400 message, without the endpoint URL
        return out

    def one(client: ChatClient, paper_id: str) -> dict:
        t0 = time.monotonic()
        try:
            doc, sha = store.load_doc(corpus, paper_id)
            msgs = prompt_meta.messages(prompt_meta.render_meta_input(doc, max_chars))
        except Exception as e:  # noqa: BLE001 - a per-paper failure, never the pool's
            return failure(paper_id, shas.get(paper_id), 0, "internal", [f"{type(e).__name__}: {e}"], t0=t0)
        usage: dict = {}
        errs: list[str] = []
        code = "invalid"
        rec = None
        samp = dict(prompt_meta.SAMPLING[sampling])
        used = {"name": sampling, "seed": seed}
        cur_msgs, cur_max = msgs, max_tokens
        for attempt in (1, 2):
            extra = {k: v for k, v in samp.items() if k != "temperature"}
            try:
                obj, u = client.complete_json(cur_msgs, prompt_meta.SCHEMA_JSON, cur_max, used["seed"],
                                              temperature=samp["temperature"], sampling=extra or None)
            except InputRejected as e:
                c = "context_overflow" if _CONTEXT_MSG.search(str(e)) else "input_rejected"
                return failure(paper_id, sha, attempt, c, [str(e)], usage, t0, used, rejected=e.server_message)
            except BadOutput as e:
                usage = _add_usage(usage, e.usage)
                errs, code = [f"$: {e.reason}"], ("cut" if e.cut else "invalid")
                if e.cut:  # same question, other sampling (counted)
                    samp = {k: v for k, v in prompt_meta.CUT_RETRY.items() if k != "seed_offset"}
                    used = {"name": "cut_retry", "seed": seed + prompt_meta.CUT_RETRY["seed_offset"]}
                    cur_msgs, cur_max = msgs, max_tokens
                    continue
                raw = e.raw
            else:
                usage = _add_usage(usage, u)
                rec = prompt_meta.to_record(paper_id, obj, prof, usage, {**facts, "sampling": used})
                errs = validate(rec) + prompt_meta.string_errors(rec)
                code = "invalid"
                raw = json.dumps(obj, ensure_ascii=False)
                if not errs:
                    break
                rec = None
            if attempt == 1:
                cur_msgs = prompt_meta.retry_messages(msgs, raw, errs)
                cap = _overflow_cap(max_model_len, usage, cur_msgs[-1]["content"] + raw, max_tokens)
                if cap is None:
                    return failure(paper_id, sha, 1, "context_overflow", errs + ["the retry does not fit the model "
                                                                                "length"], usage, t0, used)
                cur_max = cap
        if rec is None:
            return failure(paper_id, sha, 2, code, errs, usage, t0, used)
        rec["usage"] = {**rec["usage"], **usage}
        try:
            computed = store.compute(corpus, rec)  # grounding, outside the lock
        except Exception as e:  # noqa: BLE001
            return failure(paper_id, sha, attempt, "internal", [f"{type(e).__name__}: {e}"], usage, t0, used)
        out = {"paper_id": paper_id, "bundle_sha256": sha, "attempts": attempt, "usage": usage, "sampling": used}
        with put_lock:
            if stop.is_set():
                return {**out, "ok": False, "error": "aborted"}
            try:
                if file_sha256(papers_dir(corpus) / paper_id / "paper.json") != sha or computed["bundle_sha256"] != sha:
                    return failure(paper_id, sha, attempt, "bundle_changed",
                                   ["paper.json changed while the paper was asked; asked again next run"], usage, t0,
                                   used)
                _write_record(corpus, computed)
                out.update(ok=True, stats=computed["stats"], seconds=round(time.monotonic() - t0, 3),
                           endpoint=client.base)
                runs_f.write(json.dumps({k: out.get(k) for k in ("paper_id", "bundle_sha256", "ok", "attempts", "usage",
                                                                 "seconds", "endpoint", "sampling")}
                                        | {"provenance": facts}, ensure_ascii=False, sort_keys=True) + "\n")
                runs_f.flush()
            except Exception as e:  # noqa: BLE001
                return failure(paper_id, sha, attempt, "internal", [f"{type(e).__name__}: {e}"], usage, t0, used)
        return out

    def done(paper_id, res, ep):
        res.setdefault("endpoint", ep.url)
        if res.get("error") == "aborted":
            return
        results[paper_id] = res
        if len(first) < CONFIG_K:
            first.append(res)
            # the same refusal = the same server message, whichever endpoint gave it
            if len(first) == CONFIG_K and all(r.get("error") in ("input_rejected", "context_overflow") for r in first) \
                    and len({r.get("rejected") for r in first}) == 1 and first[0].get("rejected") is not None:
                raise ConfigError(f"the first {CONFIG_K} papers were all refused with the same HTTP 400 "
                                  f"({str(first[0].get('rejected'))[:200]}): a configuration problem "
                                  f"(model length, request shape), not the papers")

    def fail(paper_id, code, message):
        results[paper_id] = failure(paper_id, shas.get(paper_id), 3, code, [message])

    eps = [Endpoint(c) for c in clients]
    t_start = time.monotonic()
    err = None
    try:
        run_pool(eps, todo, workers, one, done, log, on_fail=fail, stop=stop, key=lambda p: p)
    except BaseException as e:  # noqa: BLE001 - the books below are written first (the pool has ended), then re-raised
        err = e
    finally:
        stop.set()
        with put_lock:
            runs_f.close()
    secs = time.monotonic() - t_start
    old = {r["paper_id"]: r for r in read_jsonl(failed_path(corpus, pid_prof)) if r.get("paper_id")}
    sel_set = set(sel)
    failed_now = {}
    for p, r in old.items():  # papers outside this selection keep their entry while they have no current record
        if p not in sel_set:
            pj = papers_dir(corpus) / p / "paper.json"
            if not pj.is_file() or current_record(corpus, p, prof, file_sha256(pj), require) is None:
                failed_now[p] = r
    for p in sel:
        r = results.get(p)
        if r is not None and not r["ok"]:
            failed_now[p] = {"paper_id": p, "bundle_sha256": r["bundle_sha256"], "error": r["error"],
                             "errors": r.get("errors") or []}
        elif r is None and p in old and current_record(corpus, p, prof, shas[p], require) is None:
            failed_now[p] = old[p]  # not attempted this time (stopped early): still failed
    _write_jsonl(failed_path(corpus, pid_prof), [failed_now[p] for p in sorted(failed_now)])
    rebuilt = rebuild_exact(corpus, prof, universe, require)
    if err is not None:
        raise err
    ok = [r for r in results.values() if r["ok"]]
    summary = {
        "profile": prof, "profile_id": pid_prof, "run_facts": facts, "papers_selected": len(sel),
        "skipped_current": len(sel) - len(todo), "regrounded": regrounded,
        "requested": len(results), "ok": len(ok), "ok_first_try": sum(r["attempts"] == 1 for r in ok),
        "ok_after_retry": sum(r["attempts"] == 2 for r in ok),
        "ok_after_cut": sum((r.get("sampling") or {}).get("name") == "cut_retry" for r in ok),
        "failed": sum(not r["ok"] for r in results.values()),
        "failed_by_code": dict(sorted(Counter(r["error"] for r in results.values() if not r["ok"]).items())),
        "input_rejected": sum(r.get("error") == "input_rejected" for r in results.values()),
        "cut_at_max_tokens": sum((r.get("sampling") or {}).get("name") == "cut_retry" or r.get("error") == "cut"
                                 for r in results.values()),
        "tokens_in": sum((r["usage"] or {}).get("tokens_in") or 0 for r in results.values()),
        "tokens_out": sum((r["usage"] or {}).get("tokens_out") or 0 for r in results.values()),
        "seconds": round(secs, 3),
        "seconds_per_paper": round(secs / len(results), 3) if results else None,
        "endpoints": [ep.info(secs) for ep in eps],
        "failed_file": str(failed_path(corpus, pid_prof)),
        "rebuild": rebuilt}
    log(f"meta pass {pid_prof}: {summary['ok']} ok ({summary['ok_after_retry']} after a retry), "
        f"{summary['failed']} failed, {summary['seconds']} s")
    return summary


# --- numbers ------------------------------------------------------------------------------------

def measure(corpus, prof: dict, paper_ids, records: dict | None = None, require: dict | None = None) -> dict:
    """G-KW1 numbers over ``paper_ids``: current records vs. the failed list, grounding, keywords,
    facets, tokens, answers after a cut. ``records``: ``current_records`` already loaded."""
    corpus = Path(corpus)
    pid_prof = profile_id(prof)
    failed = {r["paper_id"]: r for r in read_jsonl(failed_path(corpus, pid_prof)) if r.get("paper_id")}
    loaded = records if records is not None else current_records(corpus, prof, paper_ids, require)
    recs: dict[str, dict] = {p: v[0] for p, v in loaded.items()}
    n = len(paper_ids)
    items = grounded = summ = summ_ok = 0
    kw_counts: list[int] = []
    kw_in = kw_tot = 0
    t_in = t_out = 0
    after_cut = 0
    backends: Counter = Counter()
    facets: dict[str, Counter] = {k: Counter() for k in (*_FACET_OF.values(), "paper_type")}
    for r in recs.values():
        st = r.get("stats") or {}
        items += st.get("meta_items") or 0
        grounded += st.get("meta_grounded") or 0
        run = (r.get("profile") or {}).get("params", {}).get(RUN) or {}
        after_cut += (run.get("sampling") or {}).get("name") == "cut_retry"
        backends[str(run.get("backend"))] += 1
        for part in (r.get("summary") or {}).values():
            if isinstance(part, dict):
                summ += 1
                summ_ok += bool(part.get("grounded"))
        kws = r.get("keywords") or []
        kw_counts.append(len(kws))
        kw_tot += len(kws)
        kw_in += sum(bool(k.get("in_text")) for k in kws)
        u = r.get("usage") or {}
        t_in += u.get("tokens_in") or 0
        t_out += u.get("tokens_out") or 0
        meta = r.get("meta") or {}
        for key, kind in _FACET_OF.items():
            for it in meta.get(key) or []:
                if it.get("grounded") and it.get("norm"):
                    facets[kind][it["norm"]] += 1
        if meta.get("paper_type"):
            facets["paper_type"][meta["paper_type"]] += 1

    def share(a, b):
        return round(a / b, 6) if b else None

    n_failed = sum(1 for p in paper_ids if p in failed and p not in recs)
    cut_failed = sum(1 for p in paper_ids if p in failed and p not in recs and failed[p].get("error") == "cut")
    return {
        "papers": n, "records": len(recs), "failed": n_failed,
        "failed_by_code": dict(sorted(Counter(failed[p].get("error") for p in paper_ids
                                              if p in failed and p not in recs).items())),
        "valid_share": share(len(recs), n), "failed_share": share(n_failed, n),
        "meta_items": items, "meta_grounded": grounded, "meta_grounded_share": share(grounded, items),
        "summaries": summ, "summaries_grounded": summ_ok, "summaries_grounded_share": share(summ_ok, summ),
        "keywords_per_paper": {"mean": round(sum(kw_counts) / len(kw_counts), 3) if kw_counts else None,
                               "min": min(kw_counts) if kw_counts else None,
                               "max": max(kw_counts) if kw_counts else None},
        "keywords_in_text_share": share(kw_in, kw_tot),
        "cut_share": share(after_cut + cut_failed, n), "records_after_cut": after_cut,
        "backends": dict(sorted(backends.items())),
        "facets_distinct": {k: len(c) for k, c in facets.items()},
        "facets_top": {k: [[v, c[v]] for v in sorted(c, key=lambda x: (-c[x], x))[:TOP_FACETS]]
                       for k, c in facets.items()},
        "tokens_in": t_in, "tokens_out": t_out,
        "missing": sorted(p for p in paper_ids if p not in recs and p not in failed),
        "both": sorted(p for p in paper_ids if p in recs and p in failed),
    }


def negative_probes(corpus, recs: dict, *, n: int = 200, seed: int = 20261127) -> dict:
    """Advisory numbers on how strict grounding is (the rule in ``ground.py`` is not changed):
    ``other_bundle_grounded_share`` — meta items grounded when each record is grounded against
    another paper's bundle (should be near 0); ``short_quote_share`` — grounded evidence quotes of
    fewer than 3 words; ``name_unsupported_share`` — grounded items none of whose name tokens appear in
    the quote or the cited block. Over at most ``n`` seeded records."""
    from .ground import ground
    corpus = Path(corpus)
    ids = sorted(recs)
    pick = sorted(random.Random(seed).sample(ids, min(n, len(ids))))
    other_items = other_ok = ev_ok = ev_short = it_ok = it_unsup = 0
    for i, p in enumerate(pick):
        rec = recs[p][0]
        doc, _ = store.load_doc(corpus, p)
        blocks = {b["id"]: b for b in doc.get("blocks") or []}
        for key in prompt_meta.META_LISTS:
            for it in (rec.get("meta") or {}).get(key) or []:
                if not it.get("grounded"):
                    continue
                it_ok += 1
                toks = set(norm_term(it.get("name")).split())
                seen = False
                for e in it.get("evidence") or []:
                    if not e.get("found"):
                        continue
                    ev_ok += 1
                    ev_short += len(str(e.get("quote") or "").split()) < 3
                    oid = str(e.get("id") or "")[2:]
                    hay = set(norm_term(e.get("quote")).split()) | set(norm_term((blocks.get(oid) or {}).get("md")).split())
                    seen = seen or bool(toks & hay)
                it_unsup += not seen
        if len(pick) > 1:
            other = pick[(i + 1) % len(pick)]
            odoc, osha = store.load_doc(corpus, other)
            g = ground(rec, odoc, osha)
            other_items += g["stats"]["meta_items"]
            other_ok += g["stats"]["meta_grounded"]

    def share(a, b):
        return round(a / b, 6) if b else None

    return {"papers": len(pick), "other_bundle_grounded_share": share(other_ok, other_items),
            "short_quote_share": share(ev_short, ev_ok), "name_unsupported_share": share(it_unsup, it_ok)}


# --- the facts pass (PKG-20261127-182) ---------------------------------------------------------
#
# ``run_facts``: one resumable result-tuple pass (prompt ``facts/v1``) — one request per selected table
# (``prompt_facts.select_tables``, at most the profile's ``tables_per_paper``), thread pool per endpoint
# (``run_pool``: bounded attempts, probes). Resume is per (paper, table, profile, bundle sha, required
# provenance): each table's checked answer is appended and flushed, under the write lock, to
# ``enrich/<paper_id>/.parts-<profile_id>.jsonl`` (a torn last line is skipped and asked again; a part whose
# provenance does not meet ``require`` or differs from this run's on the required keys is dropped and asked
# again). When every selected table of a paper is answered, the record (all its tuples, table order) is
# grounded (``store.compute``: ``ground`` + the strict tuple rule) and written, and the parts file removed. A
# table that fails its bounded attempts does not block the paper's other tables: once every table is settled
# the record is written with the answered tables and ``run.tables_failed`` ({object id: code}); its parts stay,
# and the next run asks only the failed tables. A paper whose record is current (same ``paper.json``, base
# profile, run facts meeting ``require``) and has no failed table is not asked; a record whose
# ``ground_format`` differs from ``FACTS_GROUND_FORMAT`` is grounded again without a model call. A paper without
# a selected table gets a record without facts (no request). Paper-level failures (``internal``,
# ``bundle_changed``) go to ``enrich/failed-<profile_id>.jsonl``. After the pool (also after Ctrl-C) the failed
# list is written, then the tuples of exactly the current records of ``universe`` are indexed and the facts
# profile recorded in the same SQLite transaction (``rebuild_facts_exact``); ``profile.json: current_facts``
# is written after the commit. The meta profile's files and rows are never touched.

def _facts_ground_format() -> list:
    """``[GROUND_FORMAT, prompt_facts.TUPLE_GROUND_FORMAT]``: a change grounds stored tuple records again."""
    from .prompt_facts import TUPLE_GROUND_FORMAT
    return [GROUND_FORMAT, TUPLE_GROUND_FORMAT]


FACTS_GROUND_FORMAT = _facts_ground_format()


def facts_failed_path(corpus: Path, prof_id: str) -> Path:
    return failed_path(corpus, prof_id)


def parts_path(corpus: Path, paper_id: str, prof_id: str) -> Path:
    return store.enrich_dir(corpus) / paper_id / f".parts-{prof_id}.jsonl"


def facts_current_records(corpus, prof: dict, paper_ids, require: dict | None = None) -> dict:
    """``current_records`` of a facts profile."""
    return current_records(corpus, prof, paper_ids, require)


def tables_failed(rec: dict) -> dict:
    return dict((((rec.get("profile") or {}).get("params") or {}).get(RUN) or {}).get("tables_failed") or {})


def _profile_key(prof: dict) -> str:
    return hashlib.sha256(json.dumps(prompt_meta.base_profile(prof), sort_keys=True).encode("utf-8")).hexdigest()


def _part_ok(line: dict, require: dict | None, facts_run: dict | None) -> bool:
    """A part's provenance meets ``require`` and equals this run's on the required keys (M6)."""
    if not require:
        return True
    prov = line.get("provenance") or {}
    return all(prov.get(k) == v for k, v in require.items()) and \
        all(prov.get(k) == (facts_run or {}).get(k) for k in require)


def _parts(corpus: Path, paper_id: str, prof: dict, sha: str, require: dict | None = None,
           facts_run: dict | None = None) -> dict:
    """``{table id: part line}`` of the current answers (this bundle, base profile and provenance)."""
    key = _profile_key(prof)
    out = {}
    for r in read_jsonl(parts_path(corpus, paper_id, profile_id(prof))):
        if r.get("bundle_sha256") == sha and r.get("profile_key") == key and r.get("object_id") \
                and _part_ok(r, require, facts_run):
            out[r["object_id"]] = r
    return out


def _append_line(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":  # a torn last line: the new one starts on its own line
                f.write(b"\n")
        f.write((json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


def _facts_tables(doc: dict, prof: dict):
    from . import prompt_facts
    return prompt_facts.select_tables(doc, prof["params"].get("tables_per_paper", prompt_facts.MAX_TABLES))


def _assemble(corpus: Path, paper_id: str, doc: dict, sha: str, prof: dict, tables: list[dict], parts: dict,
              facts_run: dict, failed: dict | None = None) -> dict:
    """The grounded record of one paper from its answered tables (selection order); ``failed``: the tables
    that failed their bounded attempts (``run.tables_failed``)."""
    from . import prompt_facts
    from .tables import grid
    tabs = {t["id"]: t for t in doc.get("tables") or [] if isinstance(t, dict) and t.get("id")}
    facts: list = []
    usage = {"tokens_in": None, "tokens_out": None}
    cut = 0
    info = []
    for t in tables:
        part = parts.get(t["object_id"])
        if part is None:
            continue
        facts += prompt_facts.to_facts({"object_id": t["object_id"], "grid": grid(tabs[t["object_id"]])},
                                       part["answer"])
        usage = _add_usage(usage, part.get("usage") or {})
        cut += (part.get("sampling") or {}).get("name") == "cut_retry"
        info.append({"object_id": t["object_id"], "n_numeric": t["n_numeric"], **(part.get("input") or {})})
    run = {**facts_run, "tables": info, "cut_retry_tables": cut}
    if failed:
        run["tables_failed"] = dict(sorted(failed.items()))
    rec = prompt_facts.make_record(paper_id, facts, prof, usage, run)
    return store.compute(corpus, rec)


def run_facts(corpus, *, endpoints: list[str], model_name: str, workers: int = 24, paper_ids=None,
              max_tables: int | None = None, tables_per_paper: int | None = None, max_chars: int | None = None,
              max_tokens: int | None = None, seed: int | None = None, sampling: str = "greedy", transport=None,
              provenance: dict | None = None, require: dict | None = None, max_model_len: int | None = None,
              universe=None, log=None) -> dict:
    """Run the facts pass (see the notes above); returns the run summary. ``tables_per_paper``: the profile's
    per-paper selection (default 12); ``max_tables``: the run budget — ask at most this many tables in this
    run (whole papers in ``paper_id`` order; at least one paper)."""
    from . import prompt_facts as pf
    corpus = Path(corpus)
    log = log or (lambda m: None)
    if not endpoints:
        raise ValueError("no endpoint given")
    clients = [ChatClient(u, model=model_name, transport=transport) for u in endpoints]  # NotLocal first
    prof = pf.profile(model_name, max_chars=max_chars or pf.DEFAULT_MAX_CHARS,
                      max_tokens=max_tokens or pf.DEFAULT_MAX_TOKENS, seed=pf.SEED if seed is None else seed,
                      sampling=sampling, tables_per_paper=tables_per_paper or pf.MAX_TABLES)
    mc, mt, sd = prof["params"]["max_chars"], prof["params"]["max_tokens"], prof["params"]["seed"]
    pid_prof = profile_id(prof)
    have = [b.name for b in bundle_dirs(corpus)]
    if paper_ids is None:
        sel = have
    else:
        hs = set(have)
        sel = sorted(set(paper_ids))
        missing = [p for p in sel if p not in hs]
        if missing:
            raise ValueError(f"no bundle for {len(missing)} paper(s): {missing[:5]}")
    universe = list(universe) if universe is not None else have
    facts_run = {k: v for k, v in (provenance or {}).items()}
    facts_run["ground_format"] = FACTS_GROUND_FORMAT
    shas = {p: file_sha256(papers_dir(corpus) / p / "paper.json") for p in sel}

    def complete(p):
        rec = current_record(corpus, p, prof, shas[p], require)
        return rec is not None and not tables_failed(rec)

    pending = [p for p in sel if not complete(p)]
    stale: list = []
    regrounded = reground(corpus, prof, [p for p in sel if p not in set(pending)], require, invalid=stale,
                          fmt=FACTS_GROUND_FORMAT)
    if stale:
        pending = [p for p in sel if p in set(pending) | set(stale)]
    for p in sel:  # leftovers of a record written before its parts file was removed
        if p not in set(pending):
            parts_path(corpus, p, pid_prof).unlink(missing_ok=True)
    plan: dict[str, dict] = {}
    items: list = []
    written_now = 0
    budget = None if max_tables is None else max(0, int(max_tables))
    asked_tables = 0
    put_lock = threading.Lock()
    stop = threading.Event()
    results: dict = {}  # (paper, table) -> result
    paper_fail: dict = {}  # paper -> paper-level code

    def write_record(p: str, rec: dict, keep_parts: bool = False) -> bool:
        if file_sha256(papers_dir(corpus) / p / "paper.json") != plan[p]["sha"]:
            paper_fail[p] = "bundle_changed"
            return False
        _write_record(corpus, rec)
        if not keep_parts:
            parts_path(corpus, p, pid_prof).unlink(missing_ok=True)
        return True

    for p in pending:
        try:
            doc, sha = store.load_doc(corpus, p)
            tables = _facts_tables(doc, prof)
            parts = _parts(corpus, p, prof, sha, require, facts_run)
        except Exception as e:  # noqa: BLE001 - a per-paper failure
            paper_fail[p] = "internal"
            results[(p, "*")] = {"ok": False, "error": "internal", "errors": [f"{type(e).__name__}: {e}"]}
            continue
        todo_t = [t for t in tables if t["object_id"] not in parts]
        if todo_t and budget is not None and asked_tables + len(todo_t) > budget and asked_tables > 0:
            continue  # beyond this run's table budget: not asked, not failed
        if todo_t and budget is not None and asked_tables >= budget:
            continue
        plan[p] = {"doc": doc, "sha": sha, "tables": tables, "parts": parts, "ctx": None, "failed": {}}
        if not todo_t:  # nothing to ask: a record from the answers at hand (or without facts)
            try:
                rec = _assemble(corpus, p, doc, sha, prof, tables, parts, facts_run)
                if write_record(p, rec):
                    written_now += 1
            except Exception as e:  # noqa: BLE001
                paper_fail[p] = "internal"
                results[(p, "*")] = {"ok": False, "error": "internal", "errors": [f"{type(e).__name__}: {e}"]}
            continue
        asked_tables += len(todo_t)
        items += [(p, t["object_id"]) for t in todo_t]
    log(f"facts pass {pid_prof}: {len(sel)} papers, {len(pending)} without a complete current record, {len(items)} "
        f"tables to ask, {regrounded} grounded again; {len(clients)} endpoint(s) × {workers} threads")
    first: list = []
    assembling: set = set()

    def failure(key, attempts, code, errors, usage=None, t0=None, sampling_used=None, rejected=None):
        out = {"paper_id": key[0], "object_id": key[1], "ok": False, "attempts": attempts, "error": code,
               "errors": [str(e)[:500] for e in errors][:20], "usage": usage or {}, "sampling": sampling_used,
               "seconds": round(time.monotonic() - t0, 3) if t0 else None}
        if rejected is not None:
            out["rejected"] = rejected
        return out

    def one(client: ChatClient, key) -> dict:
        p, oid = key
        t0 = time.monotonic()
        pl = plan[p]
        try:
            if pl["ctx"] is None:
                pl["ctx"] = pf.table_contexts(pl["doc"])
            text, info = pf.render_table_input(pl["doc"], oid, max_chars=mc, contexts=pl["ctx"])
            msgs = pf.messages(text)
            from .tables import grid
            tab = next(t for t in pl["doc"].get("tables") or [] if t.get("id") == oid)
            g = grid(tab)
        except Exception as e:  # noqa: BLE001
            return failure(key, 0, "internal", [f"{type(e).__name__}: {e}"], t0=t0)
        usage: dict = {}
        errs: list[str] = []
        code = "invalid"
        obj = None
        samp = dict(pf.SAMPLING[sampling])
        used = {"name": sampling, "seed": sd}
        cur_msgs, cur_max = msgs, mt
        attempt = 0
        for attempt in (1, 2):
            extra = {k: v for k, v in samp.items() if k != "temperature"}
            try:
                got, u = client.complete_json(cur_msgs, pf.SCHEMA_JSON, cur_max, used["seed"],
                                              temperature=samp["temperature"], sampling=extra or None)
            except InputRejected as e:
                c = "context_overflow" if _CONTEXT_MSG.search(str(e)) else "input_rejected"
                return failure(key, attempt, c, [str(e)], usage, t0, used, rejected=e.server_message)
            except BadOutput as e:
                usage = _add_usage(usage, e.usage)
                errs, code = [f"$: {e.reason}"], ("cut" if e.cut else "invalid")
                if e.cut:
                    samp = {k: v for k, v in pf.CUT_RETRY.items() if k != "seed_offset"}
                    used = {"name": "cut_retry", "seed": sd + pf.CUT_RETRY["seed_offset"]}
                    cur_msgs, cur_max = msgs, mt
                    continue
                raw = e.raw
            else:
                usage = _add_usage(usage, u)
                facts = pf.to_facts({"object_id": oid, "grid": g}, got)
                errs = validate(pf.make_record(p, facts, prof, usage)) + pf.string_errors(got)
                code = "invalid"
                raw = json.dumps(got, ensure_ascii=False)
                if not errs:
                    obj = got
                    break
            if attempt == 1:
                cur_msgs = pf.retry_messages(msgs, raw, errs)
                cap = _overflow_cap(max_model_len, usage, cur_msgs[-1]["content"] + raw, mt)
                if cap is None:
                    return failure(key, 1, "context_overflow", errs + ["the retry does not fit the model length"],
                                   usage, t0, used)
                cur_max = cap
        if obj is None:
            return failure(key, 2, code, errs, usage, t0, used)
        line = {"paper_id": p, "object_id": oid, "bundle_sha256": pl["sha"], "profile_key": _profile_key(prof),
                "answer": obj, "usage": usage, "sampling": used, "attempts": attempt,
                "input": {k: info[k] for k in ("windowed", "rows_dropped", "context_cut")}, "provenance": facts_run}
        out = {"paper_id": p, "object_id": oid, "ok": True, "attempts": attempt, "usage": usage, "sampling": used,
               "n_facts": len(obj.get("facts") or [])}
        with put_lock:
            if stop.is_set():
                return {**out, "ok": False, "error": "aborted"}
            try:
                _append_line(parts_path(corpus, p, pid_prof), line)
            except Exception as e:  # noqa: BLE001
                return failure(key, attempt, "internal", [f"{type(e).__name__}: {e}"], usage, t0, used)
            pl["parts"][oid] = line
            whole = all(t["object_id"] in pl["parts"] for t in pl["tables"]) and p not in assembling
            if whole:
                assembling.add(p)
        out["seconds"] = round(time.monotonic() - t0, 3)
        out["endpoint"] = client.base
        if whole:
            try:
                rec = _assemble(corpus, p, pl["doc"], pl["sha"], prof, pl["tables"], pl["parts"], facts_run)
            except Exception as e:  # noqa: BLE001 - the answers stay in the parts file
                out["assemble_error"] = f"{type(e).__name__}: {e}"
                return out
            with put_lock:
                if stop.is_set():
                    return out  # the parts are kept: assembled on the next run without a request
                try:
                    out["record_written"] = write_record(p, rec)
                except Exception as e:  # noqa: BLE001
                    out["assemble_error"] = f"{type(e).__name__}: {e}"
        return out

    def done(key, res, ep):
        res.setdefault("endpoint", ep.url)
        if res.get("error") == "aborted":
            return
        results[key] = res
        if len(first) < CONFIG_K:
            first.append(res)
            if len(first) == CONFIG_K and all(r.get("error") in ("input_rejected", "context_overflow") for r in first) \
                    and len({r.get("rejected") for r in first}) == 1 and first[0].get("rejected") is not None:
                raise ConfigError(f"the first {CONFIG_K} tables were all refused with the same HTTP 400 "
                                  f"({str(first[0].get('rejected'))[:200]}): a configuration problem "
                                  f"(model length, request shape), not the tables")

    def fail(key, code, message):
        results[key] = failure(key, 3, code, [message])

    eps = [Endpoint(c) for c in clients]
    t_start = time.monotonic()
    err = None
    try:
        run_pool(eps, items, workers, one, done, log, on_fail=fail, stop=stop, key=lambda k: k)
    except BaseException as e:  # noqa: BLE001 - the books below are written first, then re-raised
        err = e
    finally:
        stop.set()
    secs = time.monotonic() - t_start
    for (p, oid), r in results.items():
        if oid == "*":
            continue
        if not r["ok"]:
            plan[p]["failed"][oid] = r["error"]
        elif r.get("assemble_error"):
            paper_fail[p] = "internal"
    written_now += sum(1 for r in results.values() if r.get("record_written"))
    # a failed table does not block the others: settled papers with failures get a record of what was answered
    if err is None:
        for p, pl in plan.items():
            if not pl["failed"] or p in paper_fail:
                continue
            if all(t["object_id"] in pl["parts"] or t["object_id"] in pl["failed"] for t in pl["tables"]):
                try:
                    rec = _assemble(corpus, p, pl["doc"], pl["sha"], prof, pl["tables"], pl["parts"], facts_run,
                                    failed=pl["failed"])
                    if write_record(p, rec, keep_parts=True):
                        written_now += 1
                except Exception as e:  # noqa: BLE001
                    paper_fail[p] = "internal"
                    results[(p, "*")] = {"ok": False, "error": "internal", "errors": [f"{type(e).__name__}: {e}"]}
    old = {r["paper_id"]: r for r in read_jsonl(failed_path(corpus, pid_prof)) if r.get("paper_id")}
    sel_set = set(sel)
    failed_now = {}
    for p, r in old.items():
        if p not in sel_set or p not in plan:
            pj = papers_dir(corpus) / p / "paper.json"
            if not pj.is_file() or current_record(corpus, p, prof, file_sha256(pj), require) is None:
                failed_now[p] = r
    for p in sel:
        if p in paper_fail and current_record(corpus, p, prof, shas[p], require) is None:
            errs = [x for (q, _), r in results.items() if q == p and not r["ok"] for x in r.get("errors") or []]
            failed_now[p] = {"paper_id": p, "bundle_sha256": shas.get(p), "error": paper_fail[p], "errors": errs[:20]}
        elif current_record(corpus, p, prof, shas[p], require) is not None:
            failed_now.pop(p, None)
    _write_jsonl(failed_path(corpus, pid_prof), [failed_now[p] for p in sorted(failed_now)])
    rebuilt = rebuild_facts_exact(corpus, prof, universe, require)
    if err is not None:
        raise err
    tab = [r for k, r in results.items() if k[1] != "*"]
    ok = [r for r in tab if r["ok"]]
    summary = {
        "profile": prof, "profile_id": pid_prof, "run_facts": facts_run, "papers_selected": len(sel),
        "papers_planned": len(plan), "skipped_current": len(sel) - len(pending), "regrounded": regrounded,
        "tables_requested": len(tab), "tables_ok": len(ok), "tables_ok_first_try": sum(r["attempts"] == 1 for r in ok),
        "tables_ok_after_retry": sum(r["attempts"] == 2 for r in ok),
        "tables_failed": sum(not r["ok"] for r in tab),
        "failed_by_code": dict(sorted(Counter(r["error"] for r in tab if not r["ok"]).items())),
        "cut_at_max_tokens": sum((r.get("sampling") or {}).get("name") == "cut_retry" or r.get("error") == "cut"
                                 for r in tab),
        "records_written": written_now,
        "tokens_in": sum((r.get("usage") or {}).get("tokens_in") or 0 for r in tab),
        "tokens_out": sum((r.get("usage") or {}).get("tokens_out") or 0 for r in tab),
        "seconds": round(secs, 3),
        "seconds_per_table": round(secs / len(tab), 3) if tab else None,
        "tables_per_minute": round(len(tab) * 60.0 / secs, 3) if tab and secs > 0 else None,
        "endpoints": [ep.info(secs) for ep in eps],
        "failed_file": str(failed_path(corpus, pid_prof)), "rebuild": rebuilt}
    log(f"facts pass {pid_prof}: {summary['tables_ok']} tables ok, {summary['tables_failed']} failed, "
        f"{written_now} records, {summary['seconds']} s")
    return summary


# --- the exact tuple table ----------------------------------------------------------------------

_FTS_COLS = "fact_id, task, dataset, language, metric, system, setting, quote"


def _fact_rows(con: sqlite3.Connection) -> dict:
    """Every queryable tuple row: all ``fact`` rows (any source: an extra legacy row is a mismatch), their FTS
    projection, ``fact_source`` and the facts profile recorded with them."""
    have = {r[1] for r in con.execute("PRAGMA table_info(fact)")}
    cols = ", ".join(c if c in have else f"NULL AS {c}" for c in store._FACT_COLS)
    meta = con.execute("SELECT value FROM meta WHERE key = 'current_facts'").fetchone()
    return {"fact": sorted(tuple(r) for r in con.execute(f"SELECT {cols} FROM fact")),
            "fact_fts": sorted(tuple(r) for r in con.execute(f"SELECT {_FTS_COLS} FROM fact_fts")),
            "fact_source": sorted(tuple(r) for r in con.execute(
                "SELECT paper_id, profile_id, bundle_sha256, n_facts, n_grounded FROM fact_source")),
            "meta": [("current_facts", meta[0])] if meta else []}


def facts_table_digest(corpus) -> dict:
    """Content digest of the tuples in ``enrich.sqlite`` (``fact``, ``fact_fts``, ``fact_source``, the
    recorded facts profile); ``None`` sha without the file."""
    db = store.db_path(Path(corpus))
    if not db.is_file():
        return {"sha256": None, "rows": 0}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = _fact_rows(con)
    except sqlite3.Error:
        return {"sha256": "unreadable", "rows": 0}
    finally:
        con.close()
    h = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return {"sha256": h.hexdigest(), "rows": sum(len(v) for k, v in rows.items() if k != "meta")}


def facts_table_mismatch(corpus, recs: dict, prof_id: str | None = None) -> int:
    """Tuple rows (and FTS rows, source rows, the recorded profile) in ``enrich.sqlite`` that the current
    facts records do not imply, plus implied rows that are missing (``recs``: ``current_records``)."""
    corpus = Path(corpus)
    prof_id = prof_id or store.current_facts_profile(corpus)
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(store._DDL)
        for col in store._FACT_ADDED:
            if col not in {r[1] for r in con.execute("PRAGMA table_info(fact)")}:
                con.execute(f"ALTER TABLE fact ADD COLUMN {col} TEXT")
        aliases = store.load_aliases(corpus)
        for p in sorted(recs):
            store.index_facts(con, recs[p][0], aliases)
        store.set_db_facts_profile(con, prof_id)
        want = _fact_rows(con)
    finally:
        con.close()
    db = store.db_path(corpus)
    if not db.is_file():
        return sum(len(v) for v in want.values()) or 1
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        have = _fact_rows(con)
    except sqlite3.Error:
        return sum(len(v) for v in want.values()) or 1
    finally:
        con.close()
    return sum(sum(((Counter(want[t]) - Counter(have[t])) + (Counter(have[t]) - Counter(want[t]))).values())
               for t in want)


def rebuild_facts_exact(corpus, prof: dict, paper_ids, require: dict | None = None, recs: dict | None = None) -> dict:
    """Replace every tuple in ``enrich.sqlite`` (any source), its FTS rows and ``fact_source`` by exactly those
    of the current facts records of ``paper_ids`` and record the facts profile, in one transaction; then
    ``profile.json: current_facts``. The meta profile's rows are not touched. Returns ``{profile_id,
    indexed, sha256, rows}``."""
    corpus = Path(corpus)
    recs = recs if recs is not None else current_records(corpus, prof, paper_ids, require)
    pid_prof = profile_id(prof)
    aliases = store.load_aliases(corpus)
    con = store._open(corpus)
    try:
        with con:
            con.execute("DELETE FROM fact_fts")
            con.execute("DELETE FROM fact")
            con.execute("DELETE FROM fact_source")
            for p in sorted(recs):
                store.index_facts(con, recs[p][0], aliases)
            store.set_db_facts_profile(con, pid_prof)
    finally:
        con.close()
    store._set_current_facts(corpus, pid_prof)  # after the commit (the database states the committed profile)
    return {"profile_id": pid_prof, "indexed": len(recs), **facts_table_digest(corpus)}


# --- G-RES1 numbers -----------------------------------------------------------------------------

def _p90(xs: list) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return float(s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))])


def measure_facts(corpus, prof: dict, paper_ids, records: dict | None = None, require: dict | None = None,
                  top: int = TOP_FACETS) -> dict:
    """G-RES1 numbers over ``paper_ids`` (see ``index.stage_results``)."""
    corpus = Path(corpus)
    pid_prof = profile_id(prof)
    failed = {r["paper_id"]: r for r in read_jsonl(failed_path(corpus, pid_prof)) if r.get("paper_id")}
    loaded = records if records is not None else current_records(corpus, prof, paper_ids, require)
    recs = {p: v[0] for p, v in loaded.items()}
    n_tab_ok = 0
    tab_bad = Counter()
    per_table: list[int] = []
    emitted = grounded = inferred = 0
    filled = Counter()
    tops = {k: Counter() for k in ("task", "dataset", "metric")}
    t_in = t_out = 0
    windowed = 0
    for r in recs.values():
        run = ((r.get("profile") or {}).get("params") or {}).get(RUN) or {}
        tabs = run.get("tables") or []
        for code in (run.get("tables_failed") or {}).values():
            tab_bad[code] += 1
        n_tab_ok += len(tabs)
        windowed += sum(1 for t in tabs if t.get("windowed"))
        by_t = Counter((f.get("locator") or {}).get("object_id") for f in r.get("facts") or [])
        per_table += [by_t.get(t["object_id"], 0) for t in tabs]
        for f in r.get("facts") or []:
            emitted += 1
            if not f.get("grounded"):
                continue
            grounded += 1
            inferred += ((f.get("checks") or {}).get("tuple") or {}).get("label_source") == "inferred"
            for k in ("task", "dataset", "metric"):
                if f.get(k):
                    filled[k] += 1
                    n = ((f.get("norms") or {}).get(k)) or norm_term(f.get(k))
                    if n:
                        tops[k][n] += 1
        u = r.get("usage") or {}
        t_in += u.get("tokens_in") or 0
        t_out += u.get("tokens_out") or 0

    def share(a, b):
        return round(a / b, 6) if b else None

    asked_bad = tab_bad.get("invalid", 0) + tab_bad.get("cut", 0)
    n = len(paper_ids)
    n_failed = sum(1 for p in paper_ids if p in failed and p not in recs)
    return {
        "papers": n, "records": len(recs), "failed": n_failed,
        "failed_by_code": dict(sorted(Counter(failed[p].get("error") for p in paper_ids
                                              if p in failed and p not in recs).items())),
        "tables_processed": n_tab_ok, "tables_failed": sum(tab_bad.values()),
        "tables_failed_by_code": dict(sorted(tab_bad.items())),
        "tables_selected": n_tab_ok + sum(tab_bad.values()), "tables_windowed": windowed,
        "schema_valid_share": share(n_tab_ok, n_tab_ok + asked_bad),
        "tuples_emitted": emitted, "tuples_grounded": grounded, "grounded_share": share(grounded, emitted),
        "tuples_per_table": {"mean": round(sum(per_table) / len(per_table), 3) if per_table else None,
                             "p90": _p90(per_table)},
        "filled_share": {k: share(filled[k], grounded) for k in ("task", "dataset", "metric")},
        "inferred_share": share(inferred, grounded),
        "top": {k: [[v, c[v]] for v in sorted(c, key=lambda x: (-c[x], x))[:top]] for k, c in tops.items()},
        "tokens_in": t_in, "tokens_out": t_out,
        "missing": sorted(p for p in paper_ids if p not in recs and p not in failed),
        "both": sorted(p for p in paper_ids if p in recs and p in failed),
    }


def facts_negative_probe(corpus, recs: dict, *, n: int = 200, seed: int = 20261127) -> dict:
    """Advisory: the share of tuples grounded when each record is grounded against another paper's
    bundle (``ground`` + the strict tuple rule; should be near 0). Over at most ``n`` seeded records."""
    corpus = Path(corpus)
    ids = sorted(p for p in recs if (recs[p][0].get("facts") or []))
    pick = sorted(random.Random(seed).sample(ids, min(n, len(ids))))
    tot = ok = 0
    for i, p in enumerate(pick):
        if len(pick) < 2:
            break
        other = pick[(i + 1) % len(pick)]
        rec = json.loads(json.dumps(recs[p][0]))
        rec["paper_id"] = other
        odoc, osha = store.load_doc(corpus, other)
        g = store.ground_record(rec, odoc, osha)
        tot += g["stats"]["facts"]
        ok += g["stats"]["facts_grounded"]
    return {"papers": len(pick), "other_bundle_grounded_share": round(ok / tot, 6) if tot else None}
