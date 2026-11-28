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
cell, rows by table row) shows the gold cell: a tuple of the gold table at the gold row whose column is the
gold column or whose value equals the gold value, or a row of the gold table at the gold row whose text holds
the gold value; a value match always needs the gold row (a table record without a row never counts); the same
rule and depth for both variants (a perfect system scores 1.0).

Precision (B3 ruling): automatic numbers are report-only — ``cell_report`` fetches the stored tuple at each
gold locator directly (unfiltered) and reports cell coverage and label agreement with the query's structured
form, QS-R and G-d separately. The deciding precision is the human audit ``bench/gold/results-tuples.tsv``
(``write_tuple_sheet``: grounded tuples stratified by paper, ≤ 3 per table; verdict ``ok | wrong_metric |
wrong_dataset | wrong_system | not_a_result``, bound to fact id + ``label_sha256``; ``sheet_precision``),
bootstrapped by paper in G-RES2; until it holds verdicts from ≥ 20 papers G-RES2 is "not decided" (rows).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Sequence

__all__ = ["slot_coverage", "cell_report", "write_tuple_sheet", "sheet_precision", "label_sha256", "SHEET",
           "VERDICTS", "RESULTS_RUNS", "VARIANTS", "K", "result_queries", "slots_of", "run_step11", "load_results",
           "score_lines", "shown_items", "hit_item", "labels_agree"]

RESULTS_RUNS = "bench/runs/results"
VARIANTS = ("rows", "find-results")
K = 5
STEP11_FORMAT = 3  # 3: hit needs the gold row; task optional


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
    return query_slots(q.get("query") or "")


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
    """The item shows the gold cell: a tuple of the gold table at the gold row whose column is the gold column
    or whose value equals the gold value; a row of the gold table at the gold row holding the gold value. A
    table record without a row never counts (M7: a value match needs the gold row)."""
    from .set_results import norm_value
    if it["paper_id"] != gold["paper_id"] or it.get("table_id") != gold["table_id"] or it.get("row") != gold["row"]:
        return False
    if it["kind"] == "tuple":
        if it.get("col") == gold["col"]:
            return True
        return norm_value(str(it.get("value") or "")) in {norm_value(v or "") for v in gold["values"] if v}
    if it["kind"] == "row":
        return _value_in(it.get("text"), gold["values"])
    return False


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


def run_step11(root: Path, store, queries: Sequence[dict], *, log: Callable | None = None, clock=None,
               seed: int = 0) -> dict:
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
    rep = cell_report(root, queries)
    sheet = write_tuple_sheet(root, seed)
    if log:
        log(f"step 11 query slots filled: {cov}")
        log(f"step 11 tuple at the gold cell (report-only): {rep}")
        log(f"step 11 tuple audit sheet: {sheet}")
    write_text_atomic(out_dir / "meta.json", json.dumps({"format": STEP11_FORMAT, "facts_digest": digest,
                                                         "variants": meta, "slot_coverage": cov,
                                                         "cell_report": rep, "audit_sheet": sheet},
                                                        indent=1, sort_keys=True) + "\n")
    return meta


def load_results(root: Path) -> dict | None:
    """``{variant: {qid: line}}`` of step 11, or None when it never ran."""
    d = Path(root) / RESULTS_RUNS
    if not (d / "meta.json").is_file():
        return None
    return {v: _read_lines(d / f"{v}.jsonl") for v in VARIANTS}


def score_lines(lines: dict, queries: Sequence[dict], root: Path | None = None) -> dict:
    """``{variant: {qid: {"cell_hit@5"}}}``. Precision is not a per-query score: the deciding precision is the
    human tuple audit (``sheet_precision``); ``cell_report`` gives automatic, report-only numbers."""
    qmap = {q["qid"]: q for q in result_queries(queries)}
    out: dict = {}
    for v, by in (lines or {}).items():
        for qid, ln in by.items():
            q = qmap.get(qid)
            if q is None or ln.get("error"):
                continue
            gold = _gold(q)
            hits = [it for it in ln.get("items") or [] if hit_item(it, gold)]
            out.setdefault(v, {})[qid] = {"cell_hit@5": 1.0 if hits else 0.0}
    return out


# --- automatic, report-only: the tuple at the gold cell --------------------------------------------------

def _side(q: dict) -> str:
    return "G-d" if "G-d" in (q.get("_sets") or []) or q.get("bucket") == "G-d" else "qs-r"


def cell_report(root: Path, queries: Sequence[dict], qids=None) -> dict:
    """Per side (QS-R, G-d): ``cell_coverage`` — the share of results queries whose gold cell holds a grounded
    tuple (fetched directly at the gold locator, unfiltered) — and ``label_agreement`` — the share of those
    tuples whose task, dataset and metric agree with the query's structured form (``labels_agree``; queries
    with no slot to judge left out). Report-only (B3)."""
    from ..enrich import store as es
    aliases = es.load_aliases(root)
    qs = [q for q in result_queries(queries) if qids is None or q["qid"] in qids]
    want = sorted({(_gold(q)["paper_id"], _gold(q)["table_id"]) for q in qs})
    rows = es.facts_matching(root, tables=want) if want else []
    at = {}
    for f in rows or []:
        at.setdefault((f["paper_id"], f.get("object_id"), f.get("row"), f.get("col")), []).append(f)
    out: dict = {}
    for side in ("qs-r", "G-d"):
        sq = [q for q in qs if _side(q) == side]
        cov = agree = judged = 0
        for q in sq:
            g = _gold(q)
            fs = at.get((g["paper_id"], g["table_id"], g["row"], g["col"])) or []
            if not fs:
                continue
            cov += 1
            a = [labels_agree(f, slots_of(q), aliases) for f in fs]
            a = [x for x in a if x is not None]
            if a:
                judged += 1
                agree += all(a)
        out[side] = {"queries": len(sq), "cell_coverage": round(cov / len(sq), 4) if sq else None,
                     "judged": judged, "label_agreement": round(agree / judged, 4) if judged else None}
    out["note"] = "report-only: the deciding precision is the human tuple audit (bench/gold/results-tuples.tsv)"
    return out


# --- the human tuple audit (deciding precision, B3 ruling) -----------------------------------------------

SHEET = "bench/gold/results-tuples.tsv"
SHEET_COLUMNS = ("fact_id", "label_sha256", "paper_id", "title", "page", "table_id", "row", "col", "value", "quote",
                 "row_labels", "col_path", "metric", "dataset", "system", "split", "task", "language", "verdict",
                 "note")
VERDICTS = ("ok", "wrong_metric", "wrong_dataset", "wrong_system", "not_a_result")
SHEET_FILLED = ("verdict", "note")
PER_TABLE = 3
MIN_PAPERS = 20
SHEET_SIZE = 150


def label_sha256(f: dict) -> str:
    """The labels a verdict is about: value, cell and every model-written label (a change makes it stale)."""
    keys = ("value", "metric", "dataset", "system", "split", "task", "language", "object_id", "row", "col")
    return hashlib.sha256(json.dumps([f.get(k) for k in keys], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _sheet_row(f: dict, title: str | None) -> dict:
    return {"fact_id": f["fact_id"], "label_sha256": label_sha256(f), "paper_id": f["paper_id"], "title": title,
            "page": f.get("page"), "table_id": f.get("object_id"), "row": f.get("row"), "col": f.get("col"),
            "value": f.get("value"), "quote": f.get("quote"), "row_labels": " | ".join(f.get("row_labels") or []),
            "col_path": " / ".join(f.get("col_path") or []), "metric": f.get("metric"), "dataset": f.get("dataset"),
            "system": f.get("system"), "split": f.get("split"), "task": f.get("task"), "language": f.get("language"),
            "verdict": "", "note": ""}


def write_tuple_sheet(root: Path, seed: int, *, size: int = SHEET_SIZE) -> dict:
    """``bench/gold/results-tuples.tsv``: grounded tuples of the current facts profile, stratified by paper
    (seeded paper order; per paper one seeded table per round, at most ``PER_TABLE`` tuples of a table) until
    ``size`` tuples; every filled row of an existing sheet whose tuple still exists with the same labels is
    kept (carried by fact id + ``label_sha256``). When a filled row cannot be carried the existing sheet is left
    untouched and the new one goes to ``results-tuples.new.tsv`` (never overwritten). TSV cells are made safe
    (``review.write_tsv``)."""
    import random
    from ..enrich import store as es
    from ..enrich.prompt_facts import title_of
    from .review import read_tsv, write_tsv
    root = Path(root)
    path = root / SHEET
    facts = es.facts_matching(root) or []
    if es.current_facts_profile(root) is None or es.db_facts_profile(root) != es.current_facts_profile(root):
        facts = []
    by_id = {f["fact_id"]: f for f in facts}
    by_paper: dict = {}
    for f in facts:
        by_paper.setdefault(f["paper_id"], {}).setdefault(f.get("object_id"), []).append(f)
    rng = random.Random(f"{seed}|results-tuples")
    papers = sorted(by_paper)
    rng.shuffle(papers)
    queues = {}
    for p in papers:
        tabs = sorted(by_paper[p])
        rng.shuffle(tabs)
        queues[p] = [(t, sorted(rng.sample(by_paper[p][t], min(PER_TABLE, len(by_paper[p][t]))),
                                key=lambda f: f["fact_id"])) for t in tabs]
    chosen: list = []
    while len(chosen) < size and any(queues.values()):
        for p in papers:
            if queues[p] and len(chosen) < size:
                chosen += queues[p].pop(0)[1][:size - len(chosen)]
    old: dict = {}
    if path.is_file():
        _, rows = read_tsv(path)
        old = {r.get("fact_id"): r for _, r in rows if any((r.get(k) or "").strip() for k in SHEET_FILLED)}
    ids = [f["fact_id"] for f in chosen]
    lost = []
    for fid, r in old.items():
        f = by_id.get(fid)
        if f is None or label_sha256(f) != r.get("label_sha256"):
            lost.append(fid)
        elif fid not in ids:
            ids.append(fid)  # a filled verdict is never dropped from the sheet
    titles: dict = {}
    out_rows = []
    for fid in ids:
        f = by_id[fid]
        if f["paper_id"] not in titles:
            try:
                titles[f["paper_id"]] = title_of(es.load_doc(root, f["paper_id"])[0])
            except Exception:  # noqa: BLE001
                titles[f["paper_id"]] = None
        row = _sheet_row(f, titles[f["paper_id"]])
        if fid in old and fid not in lost:
            for k in SHEET_FILLED:
                row[k] = old[fid].get(k) or ""
        out_rows.append(row)
    target = path if not lost else path.with_name("results-tuples.new.tsv")
    target.parent.mkdir(parents=True, exist_ok=True)
    n = write_tsv(target, SHEET_COLUMNS, out_rows)
    return {"rows": n, "papers": len({r["paper_id"] for r in out_rows}), "written": target.name,
            "kept_existing": bool(lost), "not_carried": sorted(lost)[:20]}


def sheet_precision(root: Path) -> dict | None:
    """The deciding precision from the filled audit sheet: ``{scores: {fact_id: {"tuple_ok"}}, units:
    {fact_id: paper_id}, judged, stale, invalid}``; a verdict counts only when its ``label_sha256`` equals the
    stored tuple's now. None without a sheet."""
    from ..enrich import store as es
    from .review import read_tsv
    path = Path(root) / SHEET
    if not path.is_file():
        return None
    _, rows = read_tsv(path)
    facts = {f["fact_id"]: f for f in es.facts_matching(Path(root)) or []}
    scores, units = {}, {}
    stale = invalid = empty = 0
    for _, r in rows:
        v = (r.get("verdict") or "").strip()
        if not v:
            empty += 1
            continue
        if v not in VERDICTS:
            invalid += 1
            continue
        f = facts.get(r.get("fact_id"))
        if f is None or label_sha256(f) != r.get("label_sha256"):
            stale += 1
            continue
        scores[r["fact_id"]] = {"tuple_ok": 1.0 if v == "ok" else 0.0}
        units[r["fact_id"]] = f["paper_id"]
    return {"scores": scores, "units": units, "judged": len(scores), "stale": stale, "invalid": invalid,
            "unfilled": empty, "rows": len(rows), "papers": len(set(units.values())),
            "complete": bool(rows) and empty == 0 and stale == 0 and invalid == 0}
