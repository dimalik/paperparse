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
           "run_facts_ok", "CONFIG_K", "FAILURE_CODES", "reground"]

# Bump by hand when ``enrich/ground.py`` (or the norms of ``enrich/schema.py``) change a computed field
# of a stored record: reused records are then grounded again, without a model call.
GROUND_FORMAT = 1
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
    return {t: sorted(tuple(r) for r in con.execute(f"SELECT {cols} FROM {t}")) for t, cols in _TABLES}


def _implied(corpus: Path, recs: dict) -> dict:
    """The rows ``store._index`` gives for exactly these records (an in-memory database)."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(store._DDL)
        aliases = store.load_aliases(corpus)
        for p in sorted(recs):
            store._index(con, recs[p][0], aliases)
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
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    store._set_current(corpus, pid_prof)
    aliases = store.load_aliases(corpus)
    con = store._open(corpus)
    try:
        with con:
            for p in sorted(recs):
                store._index(con, recs[p][0], aliases)
    finally:
        con.close()
    return {"profile_id": pid_prof, "indexed": len(recs), **table_digest(corpus)}


# --- the pass -----------------------------------------------------------------------------------

def reground(corpus, prof: dict, paper_ids, require: dict | None = None, invalid: list | None = None) -> int:
    """Ground again, from their stored answers and without a model call, the current records whose
    ``ground_format`` is not ``GROUND_FORMAT``; returns how many. A record that no longer validates is
    never current: it is moved aside to ``<record>.json.invalid`` (no longer read as a record, not
    indexed, not measured) and its paper id is appended to ``invalid`` (to be asked again)."""
    corpus = Path(corpus)
    n = 0
    for p, (rec, _) in current_records(corpus, prof, paper_ids, require).items():
        run = rec["profile"]["params"].get(RUN) or {}
        if run.get("ground_format") != GROUND_FORMAT:
            rec["profile"]["params"][RUN] = {**run, "ground_format": GROUND_FORMAT}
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
