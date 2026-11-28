"""Ladder step 11 (PKG-20261127-182): ``rows`` against ``find-results`` on the results queries (QS-R, G-d),
and the numbers G-RES2 decides on.

Queries: every query with ``target: result`` and a gold locator (``source.locator``: object id, row, col;
``source.paper_id``; ``gold.value``) — QS-R and its G-d copy (the core bucket; never used for selection,
``gates.Evidence.qids``).

Variants (CPU, no model; one run line per (variant, query) in ``bench/runs/results/<variant>.jsonl``, reused
only while its fingerprint — variant, query, structured form, the tuple table's content digest, the lexical
index build — is unchanged):

- ``rows``: ``corpus.search.search(target="table", mode="bm25")`` with the query text; the items shown are,
  per table hit in order, its matching rows (``table_row`` support records), or the table record itself when
  no row of it matched.
- ``find-results``: ``corpus.results.find_results`` with the query's structured form (``source.task``,
  ``dataset``, ``language``, ``metric``, ``system`` written by ``set_results.query_slots``; parsed from the
  query text the same way for a set built before them); items: its tuples, or on the rows path its rows as
  above. A query whose form was not parsed (no task, metric, dataset or system) gets the rows path with the
  query text, as ``find-results`` would.

Scores per (variant, query): ``cell_hit@5`` — 1 when one of the first 5 distinct items (tuples deduped by
cell, rows by table row) shows the gold cell: a tuple at the gold (paper, table, row, col), a tuple of the
gold table whose value equals the gold value (``set_results.norm_value``), a row of the gold table at the
gold row whose text holds the gold value, or the gold table's record holding it; the same rule and depth
for both variants (a perfect system scores 1.0). ``tuple_precision`` (``find-results`` only, None when no
shown tuple hits the gold cell): the share of shown tuples hitting the gold cell whose task, dataset and
metric agree with the query's structured form (the gold labels; G-d's are human-reviewed queries) after
``enrich.store.query_norm`` — equal, or one's words contained in the other's; an empty gold slot is not
judged.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Sequence

__all__ = ["slot_coverage", "RESULTS_RUNS", "VARIANTS", "K", "result_queries", "slots_of", "run_step11", "load_results",
           "score_lines", "shown_items", "hit_item", "labels_agree"]

RESULTS_RUNS = "bench/runs/results"
VARIANTS = ("rows", "find-results")
K = 5
STEP11_FORMAT = 2  # 2: task optional in find-results


def result_queries(queries: Sequence[dict]) -> list[dict]:
    out = []
    for q in queries:
        src = q.get("source") or {}
        if q.get("target") == "result" and (src.get("locator") or {}).get("object_id") and q.get("status") != "dropped":
            out.append(q)
    return out


def slots_of(q: dict) -> dict:
    from .set_results import query_slots
    src = q.get("source") or {}
    if any(k in src for k in ("task", "dataset", "language", "metric")):
        return {k: src.get(k) for k in ("task", "dataset", "language", "metric", "system")} | {
            "slots": src.get("slots", "parsed")}
    cell = (q.get("gold") or {}).get("cell") or {}
    return query_slots(q.get("query") or "", cell.get("row_header"))


def slot_coverage(queries: Sequence[dict]) -> dict:
    """``{n, parsed, task, dataset, language, metric, system}``: shares of the results queries with each slot
    filled (``slots_of``)."""
    qs = result_queries(queries)
    sl = [slots_of(q) for q in qs]
    n = len(sl)

    def share(f):
        return round(sum(1 for x in sl if f(x)) / n, 4) if n else None

    out = {"n": n, "parsed": share(lambda x: x.get("slots") == "parsed")}
    out.update({k: share(lambda x, k=k: bool(x.get(k))) for k in ("task", "dataset", "language", "metric", "system")})
    out["dataset_or_language"] = share(lambda x: bool(x.get("dataset") or x.get("language")))
    return out


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# --- items ---------------------------------------------------------------------------------------

def _row_items(store, res_rows: dict) -> list[dict]:
    """Items of a rows result (``find_results``' ``rows`` shape)."""
    out = []
    for h in res_rows.get("hits") or []:
        if h.get("rows"):
            for r in h["rows"]:
                out.append({"kind": "row", "paper_id": h["paper_id"], "table_id": h.get("table_id"), "row": r.get("row"),
                            "text": r.get("text") or ""})
        else:
            out.append({"kind": "table", "paper_id": h["paper_id"], "table_id": h.get("table_id"), "row": None,
                        "text": h.get("text") or ""})
    return out


def shown_items(out: dict, store=None) -> list[dict]:
    """The first ``K`` distinct items a variant shows (tuples by cell, rows by table row)."""
    if out.get("path") == "tuples":
        items = [{"kind": "tuple", "paper_id": f["paper_id"], "table_id": f.get("table_id"), "row": f.get("row"),
                  "col": f.get("col"), "value": f.get("value"), "task": f.get("task"), "dataset": f.get("dataset"),
                  "metric": f.get("metric"), "language": f.get("language"), "system": f.get("system")}
                 for f in out.get("facts") or []]
    else:
        items = _row_items(store, out.get("rows") or {})
    seen, keep = set(), []
    for it in items:
        key = (it["kind"], it["paper_id"], it.get("table_id"), it.get("row"), it.get("col"))
        if key in seen:
            continue
        seen.add(key)
        keep.append(it)
        if len(keep) >= K:
            break
    return keep


def _gold(q: dict) -> dict:
    src = q.get("source") or {}
    loc = src.get("locator") or {}
    g = q.get("gold") or {}
    return {"paper_id": src.get("paper_id") or (g.get("paper_ids") or [None])[0], "table_id": loc.get("object_id"),
            "row": loc.get("row"), "col": loc.get("col"), "values": list(g.get("values") or [g.get("value")])}


def _value_in(text: str, values) -> bool:
    import re
    from .set_results import norm_value
    t = norm_value(text or "")
    for v in values:
        v = norm_value(v or "")
        if v and re.search(r"(?<![\d.,])" + re.escape(v) + r"(?![\d])", t):
            return True
    return False


def hit_item(it: dict, gold: dict) -> bool:
    from .set_results import norm_value
    if it["paper_id"] != gold["paper_id"] or it.get("table_id") != gold["table_id"]:
        return False
    if it["kind"] == "tuple":
        if it.get("row") == gold["row"] and it.get("col") == gold["col"]:
            return True
        return norm_value(str(it.get("value") or "")) in {norm_value(v or "") for v in gold["values"] if v}
    if it["kind"] == "row":
        return it.get("row") == gold["row"] and _value_in(it.get("text"), gold["values"])
    return _value_in(it.get("text"), gold["values"])


def labels_agree(fact: dict, slots: dict, aliases: dict) -> bool | None:
    """Task, dataset and metric of a tuple against the gold slots (None: no slot to judge)."""
    from ..enrich.store import query_norm
    judged = False
    for k in ("task", "dataset", "metric"):
        g = slots.get(k)
        if not g:
            continue
        judged = True
        a, b = query_norm(aliases, k, fact.get(k) or ""), query_norm(aliases, k, g)
        if not a or not (a == b or f" {a} " in f" {b} " or f" {b} " in f" {a} "):
            return False
    return True if judged else None


# --- the run -------------------------------------------------------------------------------------

def _store_build(store) -> str | None:
    try:
        from .run import _build_id
        return str(_build_id(store))
    except Exception:  # noqa: BLE001
        return None


def _call(variant: str, root: Path, store, q: dict, slots: dict) -> dict:
    from ..corpus.results import _rows, find_results
    if variant == "rows":
        return {"path": "rows", "rows": _rows(root, store, q["query"], K)}
    if not any(slots.get(x) for x in ("task", "metric", "dataset", "system")):  # unparsed: rows path, as find-results
        return {"path": "rows", "facts": [], "n": 0, "rows": _rows(root, store, q["query"], K)}
    return find_results(root, task=slots.get("task"), dataset=slots.get("dataset"), language=slots.get("language"),
                        metric=slots.get("metric"), system=slots.get("system"), k=K, store=store)


def _read_lines(p: Path) -> dict:
    from .sets_common import read_jsonl
    out = {}
    if p.is_file():
        for r in read_jsonl(p):
            if r.get("qid"):
                out[r["qid"]] = r
    return out


def run_step11(root: Path, store, queries: Sequence[dict], *, log: Callable | None = None, clock=None) -> dict:
    """Run both variants over the results queries; returns ``{variant: {"n", "reused", "ran", "status"}}``."""
    from ..enrich.run import facts_table_digest
    from ..index.layout import write_text_atomic
    from .sets_common import guard_path
    root = Path(root)
    clock = clock or time.perf_counter
    qs = result_queries(queries)
    digest = facts_table_digest(root)["sha256"]
    build = _store_build(store)
    out_dir = root / RESULTS_RUNS
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for v in VARIANTS:
        path = guard_path(out_dir / f"{v}.jsonl")
        old = _read_lines(path)
        lines, reused, ran, errors = [], 0, 0, 0
        for q in qs:
            slots = slots_of(q)
            fp = _sha({"format": STEP11_FORMAT, "variant": v, "query": q["query"], "slots": slots if v != "rows" else None,
                       "facts": digest if v != "rows" else None, "build": build, "k": K})
            prev = old.get(q["qid"])
            if prev and prev.get("fingerprint") == fp:
                lines.append(prev)
                reused += 1
                continue
            t0 = clock()
            try:
                res = _call(v, root, store, q, slots)
                err = None
            except (ValueError, OSError) as e:
                res, err = {"path": "error"}, f"{type(e).__name__}: {e}"
                errors += 1
            items = shown_items(res, store) if err is None else []
            lines.append({"qid": q["qid"], "variant": v, "fingerprint": fp, "path": res.get("path"), "error": err,
                          "slots": slots if v != "rows" else None, "items": items,
                          "n_facts": res.get("n") if v != "rows" else None,
                          "latency_ms": round((clock() - t0) * 1000.0, 3)})
            ran += 1
        write_text_atomic(path, "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in lines))
        meta[v] = {"n": len(lines), "reused": reused, "ran": ran, "errors": errors,
                   "status": "ok" if not errors else "failed"}
        if log:
            log(f"step 11 {v}: {len(lines)} queries ({ran} run, {reused} reused, {errors} errors)")
    cov = slot_coverage(queries)
    if log:
        log(f"step 11 query slots filled: {cov}")
    write_text_atomic(out_dir / "meta.json", json.dumps({"format": STEP11_FORMAT, "facts_digest": digest,
                                                         "variants": meta, "slot_coverage": cov},
                                                        indent=1, sort_keys=True) + "\n")
    return meta


def load_results(root: Path) -> dict | None:
    """``{variant: {qid: line}}`` of step 11, or None when it never ran."""
    d = Path(root) / RESULTS_RUNS
    if not (d / "meta.json").is_file():
        return None
    return {v: _read_lines(d / f"{v}.jsonl") for v in VARIANTS}


def score_lines(lines: dict, queries: Sequence[dict], root: Path | None = None) -> dict:
    """``{variant: {qid: {"cell_hit@5", "tuple_precision"}}}``."""
    from ..enrich import store as es
    aliases = es.load_aliases(root) if root is not None else {}
    qmap = {q["qid"]: q for q in result_queries(queries)}
    out: dict = {}
    for v, by in (lines or {}).items():
        for qid, ln in by.items():
            q = qmap.get(qid)
            if q is None or ln.get("error"):
                continue
            gold = _gold(q)
            items = ln.get("items") or []
            hits = [it for it in items if hit_item(it, gold)]
            s = {"cell_hit@5": 1.0 if hits else 0.0, "tuple_precision": None}
            if v == "find-results":
                slots = ln.get("slots") or slots_of(q)
                judged = [labels_agree(it, slots, aliases) for it in hits if it["kind"] == "tuple"]
                judged = [x for x in judged if x is not None]
                if judged:
                    s["tuple_precision"] = sum(judged) / len(judged)
            out.setdefault(v, {})[qid] = s
    return out
