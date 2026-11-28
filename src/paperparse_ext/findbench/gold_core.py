"""G150, the core gold ([D85] §9.2): assembly from the buckets, audit sheets, verdicts, freezing.

Buckets (sizes from ``CORE_BUCKETS``, overridable for tests through ``index.json: benchsets.core``):

- G-a: the first 40 of QS-C (its order is stratified by category) whose raw sentence the local model
  judged answerable from the cited paper's title + abstract (``source.raw_answerable``); a shortfall is
  filled from the other QS-C queries and listed in ``substitutions``;
- G-b: 30 seeded QS-L queries; a shortfall is filled from QS-C raw (the QS-C queries not in G-a, in
  order) and listed in ``substitutions``;
- G-c: 30 seeded QS-Q queries; a shortfall is filled from QS-G T2 (seeded) — "gap filled by generated
  T2" — and listed;
- G-d: the first 50 of QS-R.

A core record is a copy of its set record with ``bucket`` (qid and ``set`` kept, so it traces back;
a QS-Q record keeps its ``scopes``, so a context-dependent QASPER question is used in-paper only).
Files (``bench/gold/``): ``core.built.jsonl`` (what the stage built), ``verdicts.jsonl`` (the
verdicts, each bound to the ``query_sha256`` — query + gold — it was given for; never deleted by the
stage), ``core.jsonl`` = built minus drops, fixes applied (``query_original`` kept, ``status: fixed``),
accepts marked (``status: accepted``); a verdict whose hash no longer matches its record is ``stale``
(counted, listed, not applied) — and ``core.meta.json``. Sheets: ``audit-queries.tsv`` (all core
queries) and ``results-labels.tsv`` (G-d labels), both with a ``query_sha256`` column. A sheet that
holds any filled verdict, fixed query or note is never overwritten: filled cells are carried over by
qid + hash, and when one cannot be carried the new sheet goes to ``<name>.new.tsv``.

``apply_sheet(index, sheet)`` (``paperparse-findbench gold apply``) takes the index lock, reads a
filled sheet (``review.read_verdicts``: an invalid verdict, or a fixed query holding a gold title or
value, is an error naming the row), merges it into ``verdicts.jsonl``, re-freezes ``core.jsonl`` and
records the new hashes of ``core.jsonl`` / ``core.meta.json`` in the stage manifest.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .review import read_tsv, read_verdicts, write_tsv
from .sets_common import (CORE_BUCKETS, hkey, query_sha256, read_bytes, read_jsonl, read_text, set_digest,
                          title_leak, write_set)

__all__ = ["assemble", "apply_verdicts", "freeze", "write_sheets", "apply_sheet", "AUDIT_COLUMNS", "LABEL_COLUMNS",
           "gold_dir", "BUILT", "CORE", "META", "VERDICTS_FILE", "AUDIT_SHEET", "LABEL_SHEET", "fix_checker"]

BUILT, CORE, META, VERDICTS_FILE = "core.built.jsonl", "core.jsonl", "core.meta.json", "verdicts.jsonl"
AUDIT_SHEET, LABEL_SHEET = "audit-queries.tsv", "results-labels.tsv"
AUDIT_COLUMNS = ("qid", "bucket", "set", "query", "gold", "verdict", "fixed_query", "note", "query_sha256")
LABEL_COLUMNS = ("qid", "query", "caption", "row_header", "col_header", "value", "verdict", "fixed_query",
                 "query_sha256")
FILLED = ("verdict", "fixed_query", "note")
_STATUS = {"accept": "accepted", "fix": "fixed"}


def gold_dir(root) -> Path:
    return Path(root) / "bench" / "gold"


def _tag(q: dict, bucket: str) -> dict:
    r = copy.deepcopy(q)
    r["bucket"] = bucket
    return r


def assemble(sets: dict[str, list[dict]], seed, sizes: dict | None = None) -> tuple[list[dict], dict]:
    """``(core records, info)``; info = ``{buckets: {b: {size, n, complete}}, substitutions: [...]}``."""
    sizes = dict(CORE_BUCKETS, **(sizes or {}))
    qc, ql, qq, qr = (list(sets.get(k) or []) for k in ("qs-c", "qs-l", "qs-q", "qs-r"))
    t2 = [q for q in sets.get("qs-g") or [] if q.get("type") == "T2"]
    subs = []
    # G-a: citing sentences judged answerable from the cited paper's title + abstract first (QS-C order),
    # the others only to fill a shortfall (counted as a substitution)
    good = [q for q in qc if (q.get("source") or {}).get("raw_answerable") is True]
    ga = [_tag(q, "G-a") for q in good[:sizes["G-a"]]]
    if len(ga) < sizes["G-a"]:
        taken = {q["qid"] for q in ga}
        fill = [_tag(q, "G-a") for q in qc if q["qid"] not in taken][:sizes["G-a"] - len(ga)]
        if fill:
            subs.append({"bucket": "G-a", "from": "qs-c", "variant": "raw_answerable not true", "n": len(fill),
                         "qids": [q["qid"] for q in fill]})
        ga += fill
    in_ga = {q["qid"] for q in ga}
    gb = [_tag(q, "G-b") for q in sorted(ql, key=lambda q: hkey(seed, "G-b", q["qid"]))[:sizes["G-b"]]]
    if len(gb) < sizes["G-b"]:
        fill = [_tag(q, "G-b") for q in qc if q["qid"] not in in_ga][:sizes["G-b"] - len(gb)]
        if fill:
            subs.append({"bucket": "G-b", "from": "qs-c", "variant": "raw", "n": len(fill),
                         "qids": [q["qid"] for q in fill]})
        gb += fill
    gc = [_tag(q, "G-c") for q in sorted(qq, key=lambda q: hkey(seed, "G-c", q["qid"]))[:sizes["G-c"]]]
    if len(gc) < sizes["G-c"]:
        fill = [_tag(q, "G-c") for q in sorted(t2, key=lambda q: hkey(seed, "G-c-fill", q["qid"]))[:sizes["G-c"] - len(gc)]]
        if fill:
            subs.append({"bucket": "G-c", "from": "qs-g", "variant": "T2", "n": len(fill),
                         "qids": [q["qid"] for q in fill]})
        gc += fill
    gd = [_tag(q, "G-d") for q in qr[:sizes["G-d"]]]
    core = ga + gb + gc + gd
    buckets = {b: {"size": sizes[b], "n": len(x), "complete": len(x) >= sizes[b]}
               for b, x in (("G-a", ga), ("G-b", gb), ("G-c", gc), ("G-d", gd))}
    return core, {"buckets": buckets, "substitutions": subs, "complete": all(v["complete"] for v in buckets.values())}


def apply_verdicts(built: list[dict], verdicts: dict[str, dict]) -> tuple[list[dict], dict]:
    """Core records with the verdicts applied. A verdict applies only when its ``query_sha256`` equals
    the built record's (query + gold): otherwise it is ``stale`` (counted, listed, not applied)."""
    out, counts = [], {"accept": 0, "fix": 0, "drop": 0, "stale": 0}
    stale = []
    have = {q["qid"]: q for q in built}
    for k, v in verdicts.items():
        if k not in have or v.get("query_sha256") != query_sha256(have[k]):
            counts["stale"] += 1
            stale.append(k)
    for q in built:
        v = verdicts.get(q["qid"])
        if v is None or q["qid"] in stale:
            out.append(q)
            continue
        counts[v["verdict"]] += 1
        if v["verdict"] == "drop":
            continue
        r = copy.deepcopy(q)
        r["status"] = _STATUS[v["verdict"]]
        if v["verdict"] == "fix":
            r["query_original"] = q["query"]
            r["query"] = v["fixed_query"]
        out.append(r)
    counts["stale_qids"] = sorted(stale)[:50]
    return out, counts


def _verdicts(gdir: Path) -> dict:
    p = gdir / VERDICTS_FILE
    return {r["qid"]: r for r in read_jsonl(p, skip_torn=False)} if p.is_file() else {}


def freeze(gdir: Path, built: list[dict]) -> dict:
    """Write ``core.jsonl`` from the built records and ``verdicts.jsonl``; returns ``core.meta.json``."""
    from ..index.layout import write_json_atomic
    verdicts = _verdicts(gdir)
    core, counts = apply_verdicts(built, verdicts)
    d = write_set(gdir / CORE, core)
    vp = gdir / VERDICTS_FILE
    meta = {"sha256": d["sha256"], "n": d["n"], "qids_sha256": d["qids_sha256"],
            "built_sha256": set_digest(built)["sha256"],
            "verdicts_sha256": hashlib.sha256(read_bytes(vp)).hexdigest() if vp.is_file() else None,
            "verdicts": counts, "by_bucket": {b: sum(1 for q in core if q.get("bucket") == b) for b in CORE_BUCKETS}}
    write_json_atomic(gdir / META, meta)
    return meta


def _gold_text(q: dict, corpus, chunks: dict) -> str:
    g = q.get("gold") or {}
    titles = "; ".join(corpus.papers.get(p, {}).get("title", p) for p in g.get("paper_ids") or [])
    locs = []
    for cid in g.get("chunk_ids") or []:
        c = chunks.get(cid)
        if c:
            path = " › ".join(c.get("section_path") or [])
            locs.append(f"{c['kind']} p.{(c.get('page_start') or 0) + 1}" + (f" [{path}]" if path else ""))
    if g.get("value") is not None:
        locs.append(f"value {g['value']}")
    return titles + (" — " + ", ".join(locs) if locs else "")


def _filled(path: Path) -> dict[str, dict]:
    """``{qid: row}`` of the rows of an existing sheet that hold a verdict, a fixed query or a note."""
    if not path.is_file():
        return {}
    _, rows = read_tsv(path)
    return {r.get("qid"): r for _, r in rows if any((r.get(k) or "").strip() for k in FILLED)}


def _write_sheet(path: Path, columns, rows: list[dict]) -> dict:
    """Write a sheet; filled cells of the existing sheet are carried over by qid + ``query_sha256``.
    When a filled row cannot be carried (its query changed or left the core), the existing sheet is
    left untouched and the new one goes to ``<name>.new.tsv``."""
    old = _filled(path)
    by = {r["qid"]: r for r in rows}
    lost = []
    for qid, r in old.items():
        new = by.get(qid)
        if new is None or (r.get("query_sha256") and r["query_sha256"] != new["query_sha256"]):
            lost.append(qid)
            continue
        for k in FILLED:
            if k in columns and (r.get(k) or "").strip():
                new[k] = r[k]
    target = path if not lost else path.with_name(path.name[:-len(".tsv")] + ".new.tsv")
    n = write_tsv(target, columns, rows)
    return {"rows": n, "carried": len(old) - len(lost), "kept_existing": bool(lost), "written": target.name,
            "not_carried": sorted(lost)[:20]}


def write_sheets(gdir: Path, core: list[dict], corpus) -> dict:
    want = {p for q in core for p in (q.get("gold") or {}).get("paper_ids") or []}
    loaded = corpus.load(sorted(want)) if corpus is not None else {}
    chunks = {c["chunk_id"]: c for d in loaded.values() for c in d["chunks"]}
    rows = [{"qid": q["qid"], "bucket": q.get("bucket"), "set": q.get("set"), "query": q["query"],
             "gold": _gold_text(q, corpus, chunks) if corpus is not None else "", "verdict": "", "fixed_query": "",
             "note": "", "query_sha256": query_sha256(q)} for q in core]
    a = _write_sheet(gdir / AUDIT_SHEET, AUDIT_COLUMNS, rows)
    lab = []
    for q in core:
        if q.get("bucket") != "G-d":
            continue
        cell = (q.get("gold") or {}).get("cell") or {}
        lab.append({"qid": q["qid"], "query": q["query"], "caption": (q.get("source") or {}).get("caption"),
                    "row_header": cell.get("row_header"), "col_header": cell.get("col_header"),
                    "value": (q.get("gold") or {}).get("value"), "verdict": "", "fixed_query": "",
                    "query_sha256": query_sha256(q)})
    b = _write_sheet(gdir / LABEL_SHEET, LABEL_COLUMNS, lab)
    return {"audit_rows": a["rows"], "label_rows": b["rows"], "audit": a, "labels": b}


def fix_checker(built: list[dict], titles: dict):
    """``check_fix(qid, text)`` for ``review.read_verdicts``: a fixed query must not contain a gold
    title or (results) the gold value in any equivalent form."""
    from .set_results import value_leaks
    by = {q["qid"]: q for q in built}

    def check(qid: str, text: str) -> str | None:
        q = by.get(qid) or {}
        g = q.get("gold") or {}
        for p in g.get("paper_ids") or []:
            if titles.get(p) and title_leak(text, titles[p]):
                return "it contains the gold paper's title"
        if g.get("value") is not None and value_leaks(text, g.get("values") or [g["value"]]):
            return "it contains the gold value"
        return None
    return check


def apply_sheet(root, sheet) -> dict:
    """Under the index lock: merge a filled sheet's verdicts into ``verdicts.jsonl`` (bound to the
    sheet row's ``query_sha256``, else the built record's), re-freeze ``core.jsonl`` and record the new
    file hashes in the stage manifest (``verify`` covers them)."""
    from ..index.layout import Layout, dumps_line, write_json_atomic, write_text_atomic
    from ..index.stages import Lock, file_sha256, load_manifest
    from .sets_common import Corpus
    gdir = gold_dir(root)
    if not (gdir / BUILT).is_file():
        raise FileNotFoundError(f"{gdir / BUILT} missing; run the benchsets stage first")
    L = Layout(root)
    with Lock(L, "gold-apply"):
        built = read_jsonl(gdir / BUILT, skip_torn=False)
        old = json.loads(read_text(gdir / META)).get("sha256") if (gdir / META).is_file() else None
        try:
            titles = {k: v["title"] for k, v in Corpus(root).papers.items()}
        except (OSError, ValueError, KeyError):
            titles = {}
        new = read_verdicts(Path(sheet), known={q["qid"] for q in built}, check_fix=fix_checker(built, titles))
        _, srows = read_tsv(Path(sheet))
        sheet_hash = {r.get("qid"): (r.get("query_sha256") or "").strip() for _, r in srows}
        bh = {q["qid"]: query_sha256(q) for q in built}
        merged = _verdicts(gdir)
        stale_now = []
        for qid, v in new.items():
            h = sheet_hash.get(qid) or bh[qid]
            if h != bh[qid]:
                stale_now.append(qid)
            merged[qid] = {"qid": qid, "verdict": v["verdict"], "fixed_query": v["fixed_query"], "query_sha256": h,
                           "sheet": Path(sheet).name}
        write_text_atomic(gdir / VERDICTS_FILE, "".join(dumps_line(merged[k]) + "\n" for k in sorted(merged)))
        meta = freeze(gdir, built)
        man = load_manifest(L, "benchsets")
        if man and isinstance(man.get("shards"), dict):
            for name in (CORE, META):
                rel = f"bench/gold/{name}"
                man["shards"][rel] = {"status": "done", "sha256": file_sha256(gdir / name),
                                      "n": meta["n"] if name == CORE else 0}
            write_json_atomic(L.manifest("benchsets"), man)
    return {"applied": len(new) - len(stale_now), "stale_in_sheet": sorted(stale_now), "previous_sha256": old,
            "sha256": meta["sha256"], "n": meta["n"], "verdicts": meta["verdicts"]}
