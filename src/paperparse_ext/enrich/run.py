"""``run_meta``: one resumable meta pass (prompt ``meta/v1``) over the bundles of a corpus (PKG-177).

Papers are taken in ``paper_id`` order (all bundles, or ``paper_ids``; ``max_papers`` keeps the first
N of that list). A paper is skipped when its record for this profile exists, was made from the
current ``paper.json`` (``bundle_sha256``) and under exactly this profile (prompt, prompt hash,
model, parameters) — ``store.status`` semantics, plus the parameters. For every other paper:
``render_meta_input`` → ``ChatClient.complete_json`` → ``to_record`` → ``schema.validate`` →
``store.put`` (which grounds and writes ``enrich/<paper_id>/<profile_id>.json``; nothing is written
under ``papers/``). An answer that is not JSON, is cut, or fails validation gets one retry with the
error list; then the paper is listed in ``enrich/failed-<profile_id>.jsonl``. HTTP 400 for a paper is
an input error (listed with ``error: input_rejected``, no retry, never an endpoint failure).

``workers`` threads per endpoint; an endpoint failing 3 requests in a row is dropped; none left →
``ServiceDown`` (finished papers are kept; rerun). Records carry no wall-clock value (no
``created``, no seconds): equal answers give equal bytes. Timing and provenance of each attempt go
to ``enrich/runs-<profile_id>.jsonl`` (appended; never hashed). After the run the profile is made
current and ``enrich.sqlite`` rebuilt (``store.use``).

``measure(corpus, profile_id, paper_ids)`` gives the G-KW1 numbers of stored records.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

from ..corpus.bundle import bundle_dirs, file_sha256, papers_dir
from . import prompt_meta, store
from .llm import BadOutput, ChatClient, Endpoint, InputRejected, run_pool
from .schema import META_LISTS, profile_id, validate

__all__ = ["run_meta", "measure", "failed_path", "runs_path", "current_record", "current_records", "TOP_FACETS"]

TOP_FACETS = 30
_FACET_OF = {"tasks": "task", "datasets": "dataset", "languages": "language", "methods": "method",
             "metrics": "metric", "model_families": "model_family"}


def failed_path(corpus: Path, prof_id: str) -> Path:
    return store.enrich_dir(corpus) / f"failed-{prof_id}.jsonl"


def runs_path(corpus: Path, prof_id: str) -> Path:
    return store.enrich_dir(corpus) / f"runs-{prof_id}.jsonl"


def _read_jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".tmp-{p.name}-{os.getpid()}")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                           for r in rows), encoding="utf-8")
    os.replace(tmp, p)


def current_record(corpus: Path, paper_id: str, prof: dict, bundle_sha: str) -> dict | None:
    """The stored record when it was made from this ``paper.json`` under exactly ``prof``."""
    p = store.record_path(corpus, paper_id, profile_id(prof))
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(rec, dict) and rec.get("bundle_sha256") == bundle_sha and rec.get("profile") == prof:
        return rec
    return None


def current_records(corpus, prof: dict, paper_ids) -> dict:
    """``{paper_id: (record, record file sha256)}`` of the papers with a current record (one read of
    each ``paper.json`` and each record file)."""
    import hashlib
    corpus = Path(corpus)
    pid_prof = profile_id(prof)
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
        if isinstance(rec, dict) and rec.get("profile") == prof and rec.get("bundle_sha256") == file_sha256(pj):
            out[p] = (rec, hashlib.sha256(raw).hexdigest())
    return out


def _add_usage(a: dict, b: dict) -> dict:
    out = {}
    for k in ("tokens_in", "tokens_out"):
        x, y = a.get(k), b.get(k)
        out[k] = None if x is None and y is None else (x or 0) + (y or 0)
    return out


def run_meta(corpus, *, endpoints: list[str], model_name: str, workers: int = 24, paper_ids=None,
             max_papers: int | None = None, max_chars: int = prompt_meta.DEFAULT_MAX_CHARS,
             max_tokens: int = prompt_meta.DEFAULT_MAX_TOKENS, seed: int = prompt_meta.SEED,
             transport=None, provenance: dict | None = None, log=None) -> dict:
    """Run the meta pass; returns the run summary (see the module notes)."""
    corpus = Path(corpus)
    log = log or (lambda m: None)
    if not endpoints:
        raise ValueError("no endpoint given")
    clients = [ChatClient(u, model=model_name, transport=transport) for u in endpoints]  # NotLocal first
    prof = prompt_meta.profile(model_name, max_chars=max_chars, max_tokens=max_tokens, seed=seed)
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
    shas = {p: file_sha256(papers_dir(corpus) / p / "paper.json") for p in sel}
    todo = [p for p in sel if current_record(corpus, p, prof, shas[p]) is None]
    log(f"meta pass {pid_prof}: {len(sel)} papers, {len(todo)} to do, {len(clients)} endpoint(s) × {workers} threads")
    put_lock = threading.Lock()
    results: dict[str, dict] = {}
    prov = dict(provenance or {})

    def one(client: ChatClient, paper_id: str) -> dict:
        t0 = time.monotonic()
        doc, sha = store.load_doc(corpus, paper_id)
        msgs = prompt_meta.messages(prompt_meta.render_meta_input(doc, max_chars))
        usage: dict = {}
        errs: list[str] = []
        rec = None
        for attempt in (1, 2):
            try:
                obj, u = client.complete_json(msgs, prompt_meta.SCHEMA_JSON, max_tokens, seed)
            except InputRejected as e:
                return {"paper_id": paper_id, "bundle_sha256": sha, "ok": False, "attempts": attempt,
                        "error": "input_rejected", "errors": [str(e)[:500]], "usage": usage,
                        "seconds": round(time.monotonic() - t0, 3)}
            except BadOutput as e:
                usage = _add_usage(usage, e.usage)
                errs, raw = [f"$: {e.reason}"], e.raw
            else:
                usage = _add_usage(usage, u)
                rec = prompt_meta.to_record(paper_id, obj, prof, usage)
                errs = validate(rec)
                raw = json.dumps(obj, ensure_ascii=False)
            if not errs:
                break
            rec = None
            if attempt == 1:
                msgs = prompt_meta.retry_messages(msgs, raw, errs)
        out = {"paper_id": paper_id, "bundle_sha256": sha, "attempts": attempt, "usage": usage}
        if rec is None:
            out.update(ok=False, error="invalid", errors=errs[:20])
        else:
            rec["usage"] = {**rec["usage"], **usage}
            try:
                with put_lock:  # one writer of enrich.sqlite at a time
                    st = store.put(corpus, rec)["stats"]
            except store.StoreError as e:
                out.update(ok=False, error=e.code, errors=[str(e)] + list(e.extra.get("errors") or [])[:20])
            else:
                out.update(ok=True, stats=st)
        out["seconds"] = round(time.monotonic() - t0, 3)
        return out

    def done(paper_id, res, ep):
        res["endpoint"] = ep.url
        results[paper_id] = res

    eps = [Endpoint(c) for c in clients]
    t_start = time.monotonic()
    err = None
    try:
        run_pool(eps, todo, workers, one, done, log)
    except BaseException as e:  # noqa: BLE001 - the books below are written first, then re-raised
        err = e
    secs = time.monotonic() - t_start
    # attempts log (information, appended) and the failed list (deterministic, for the selection)
    if results:
        rp = runs_path(corpus, pid_prof)
        rp.parent.mkdir(parents=True, exist_ok=True)
        with open(rp, "a", encoding="utf-8") as f:
            for p in sorted(results):
                r = results[p]
                f.write(json.dumps({k: r.get(k) for k in ("paper_id", "bundle_sha256", "ok", "attempts", "error",
                                                         "usage", "seconds", "endpoint")}
                                   | {"provenance": prov}, ensure_ascii=False, sort_keys=True) + "\n")
    old = {r["paper_id"]: r for r in _read_jsonl(failed_path(corpus, pid_prof))}
    sel_set = set(sel)
    failed_now = {}
    for p, r in old.items():  # papers outside this selection keep their entry while they have no record
        if p not in sel_set:
            pj = papers_dir(corpus) / p / "paper.json"
            if not pj.is_file() or current_record(corpus, p, prof, file_sha256(pj)) is None:
                failed_now[p] = r
    for p in sel:
        r = results.get(p)
        if r is not None and not r["ok"]:
            failed_now[p] = {"paper_id": p, "bundle_sha256": r["bundle_sha256"], "error": r["error"],
                             "errors": r.get("errors") or []}
        elif r is None and p in old and current_record(corpus, p, prof, shas[p]) is None:
            failed_now[p] = old[p]  # not attempted this time (stopped early): still failed
    _write_jsonl(failed_path(corpus, pid_prof), [failed_now[p] for p in sorted(failed_now)])
    rebuilt = None
    if store.records(corpus, pid_prof):
        rebuilt = store.use(corpus, pid_prof)
    if err is not None:
        raise err
    ok = [r for r in results.values() if r["ok"]]
    summary = {
        "profile": prof, "profile_id": pid_prof, "papers_selected": len(sel), "skipped_current": len(sel) - len(todo),
        "requested": len(results), "ok": len(ok), "ok_first_try": sum(r["attempts"] == 1 for r in ok),
        "ok_after_retry": sum(r["attempts"] == 2 for r in ok),
        "failed": sum(not r["ok"] for r in results.values()),
        "input_rejected": sum(r.get("error") == "input_rejected" for r in results.values()),
        "tokens_in": sum((r["usage"] or {}).get("tokens_in") or 0 for r in results.values()),
        "tokens_out": sum((r["usage"] or {}).get("tokens_out") or 0 for r in results.values()),
        "seconds": round(secs, 3),
        "seconds_per_paper": round(secs / len(results), 3) if results else None,
        "endpoints": [ep.info(secs) for ep in eps],
        "failed_file": str(failed_path(corpus, pid_prof)),
        "rebuild": {k: rebuilt[k] for k in ("profile_id", "indexed")} | {"errors": len(rebuilt["errors"])}
        if rebuilt else None}
    log(f"meta pass {pid_prof}: {summary['ok']} ok ({summary['ok_after_retry']} after a retry), "
        f"{summary['failed']} failed, {summary['seconds']} s")
    return summary


def measure(corpus, prof: dict, paper_ids, records: dict | None = None) -> dict:
    """G-KW1 numbers over ``paper_ids``: current records vs. the failed list, grounding, keywords,
    facets, tokens. ``records``: ``current_records`` already loaded."""
    corpus = Path(corpus)
    pid_prof = profile_id(prof)
    failed = {r["paper_id"]: r for r in _read_jsonl(failed_path(corpus, pid_prof))}
    loaded = records if records is not None else current_records(corpus, prof, paper_ids)
    recs: dict[str, dict] = {p: v[0] for p, v in loaded.items()}
    n = len(paper_ids)
    items = grounded = summ = summ_ok = 0
    kw_counts: list[int] = []
    kw_in = kw_tot = 0
    t_in = t_out = 0
    facets: dict[str, Counter] = {k: Counter() for k in (*_FACET_OF.values(), "paper_type")}
    for r in recs.values():
        st = r.get("stats") or {}
        items += st.get("meta_items") or 0
        grounded += st.get("meta_grounded") or 0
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

    return {
        "papers": n, "records": len(recs), "failed": sum(1 for p in paper_ids if p in failed and p not in recs),
        "valid_share": share(len(recs), n), "failed_share": share(sum(1 for p in paper_ids if p in failed
                                                                       and p not in recs), n),
        "meta_items": items, "meta_grounded": grounded, "meta_grounded_share": share(grounded, items),
        "summaries": summ, "summaries_grounded": summ_ok, "summaries_grounded_share": share(summ_ok, summ),
        "keywords_per_paper": {"mean": round(sum(kw_counts) / len(kw_counts), 3) if kw_counts else None,
                               "min": min(kw_counts) if kw_counts else None,
                               "max": max(kw_counts) if kw_counts else None},
        "keywords_in_text_share": share(kw_in, kw_tot),
        "facets_distinct": {k: len(c) for k, c in facets.items()},
        "facets_top": {k: [[v, c[v]] for v in sorted(c, key=lambda x: (-c[x], x))[:TOP_FACETS]]
                       for k, c in facets.items()},
        "tokens_in": t_in, "tokens_out": t_out,
        "missing": sorted(p for p in paper_ids if p not in recs and p not in failed),
        "both": sorted(p for p in paper_ids if p in recs and p in failed),
    }
