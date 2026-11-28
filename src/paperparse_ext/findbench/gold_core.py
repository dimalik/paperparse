"""G150, the core gold ([D85] §9.2): assembly from the buckets, audit sheets, verdicts, freezing.

Buckets (sizes from ``CORE_BUCKETS``, overridable for tests through ``index.json: benchsets.core``):

- G-a: the first 40 of QS-C (its order is stratified by category);
- G-b: 30 seeded QS-L queries; a shortfall is filled from QS-C raw (the next QS-C queries after G-a)
  and listed in ``substitutions``;
- G-c: 30 seeded QS-Q queries; a shortfall is filled from QS-G T2 (seeded) — "gap filled by generated
  T2" — and listed;
- G-d: the first 50 of QS-R.

A core record is a copy of its set record with ``bucket`` (qid and ``set`` kept, so it traces back).
Files (``bench/gold/``): ``core.built.jsonl`` (what the stage built; hashed), ``verdicts.jsonl`` (the
applied verdicts, canonical, sorted by qid; never deleted by the stage), ``core.jsonl`` = built
minus drops, fixes applied (``query_original`` kept, ``status: fixed``), accepts marked
(``status: accepted``), and ``core.meta.json`` (``sha256`` of core.jsonl, n, the built and verdicts
digests, counts). ``audit-queries.tsv`` (all core queries) and ``results-labels.tsv`` (G-d labels:
``qid, query, caption, row_header, col_header, value, verdict, fixed_query``) are the sheets.

``apply_sheet(index, sheet)`` (``paperparse-findbench gold apply``) reads a filled sheet
(``review.read_verdicts``: an invalid verdict is an error naming the row), merges it into
``verdicts.jsonl`` and re-freezes ``core.jsonl`` with its new sha256.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .review import read_verdicts, write_tsv
from .sets_common import CORE_BUCKETS, hkey, read_jsonl, set_digest, write_set

__all__ = ["assemble", "apply_verdicts", "freeze", "write_sheets", "apply_sheet", "AUDIT_COLUMNS", "LABEL_COLUMNS",
           "gold_dir", "BUILT", "CORE", "META", "VERDICTS_FILE", "AUDIT_SHEET", "LABEL_SHEET"]

BUILT, CORE, META, VERDICTS_FILE = "core.built.jsonl", "core.jsonl", "core.meta.json", "verdicts.jsonl"
AUDIT_SHEET, LABEL_SHEET = "audit-queries.tsv", "results-labels.tsv"
AUDIT_COLUMNS = ("qid", "bucket", "set", "query", "gold", "verdict", "fixed_query", "note")
LABEL_COLUMNS = ("qid", "query", "caption", "row_header", "col_header", "value", "verdict", "fixed_query")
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
    ga = [_tag(q, "G-a") for q in qc[:sizes["G-a"]]]
    gb = [_tag(q, "G-b") for q in sorted(ql, key=lambda q: hkey(seed, "G-b", q["qid"]))[:sizes["G-b"]]]
    if len(gb) < sizes["G-b"]:
        fill = [_tag(q, "G-b") for q in qc[sizes["G-a"]:][:sizes["G-b"] - len(gb)]]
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
    out, counts = [], {"accept": 0, "fix": 0, "drop": 0, "stale": 0}
    have = {q["qid"] for q in built}
    counts["stale"] = sum(1 for k in verdicts if k not in have)
    for q in built:
        v = verdicts.get(q["qid"])
        if v is None:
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
            "verdicts_sha256": hashlib.sha256(vp.read_bytes()).hexdigest() if vp.is_file() else None,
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


def write_sheets(gdir: Path, core: list[dict], corpus) -> dict:
    want = {p for q in core for p in (q.get("gold") or {}).get("paper_ids") or []}
    loaded = corpus.load(sorted(want)) if corpus is not None else {}
    chunks = {c["chunk_id"]: c for d in loaded.values() for c in d["chunks"]}
    rows = [{"qid": q["qid"], "bucket": q.get("bucket"), "set": q.get("set"), "query": q["query"],
             "gold": _gold_text(q, corpus, chunks) if corpus is not None else "", "verdict": "", "fixed_query": "",
             "note": ""} for q in core]
    n_a = write_tsv(gdir / AUDIT_SHEET, AUDIT_COLUMNS, rows)
    lab = []
    for q in core:
        if q.get("bucket") != "G-d":
            continue
        cell = (q.get("gold") or {}).get("cell") or {}
        lab.append({"qid": q["qid"], "query": q["query"], "caption": (q.get("source") or {}).get("caption"),
                    "row_header": cell.get("row_header"), "col_header": cell.get("col_header"),
                    "value": (q.get("gold") or {}).get("value"), "verdict": "", "fixed_query": ""})
    n_l = write_tsv(gdir / LABEL_SHEET, LABEL_COLUMNS, lab)
    return {"audit_rows": n_a, "label_rows": n_l}


def apply_sheet(root, sheet) -> dict:
    """Merge a filled sheet's verdicts into ``verdicts.jsonl`` and re-freeze ``core.jsonl``."""
    from ..index.layout import dumps_line, write_text_atomic
    gdir = gold_dir(root)
    if not (gdir / BUILT).is_file():
        raise FileNotFoundError(f"{gdir / BUILT} missing; run the benchsets stage first")
    built = read_jsonl(gdir / BUILT, skip_torn=False)
    old = json.loads((gdir / META).read_text(encoding="utf-8")).get("sha256") if (gdir / META).is_file() else None
    new = read_verdicts(Path(sheet), known={q["qid"] for q in built})
    merged = _verdicts(gdir)
    for qid, v in new.items():
        merged[qid] = {"qid": qid, "verdict": v["verdict"], "fixed_query": v["fixed_query"], "sheet": Path(sheet).name}
    write_text_atomic(gdir / VERDICTS_FILE, "".join(dumps_line(merged[k]) + "\n" for k in sorted(merged)))
    meta = freeze(gdir, built)
    return {"applied": len(new), "previous_sha256": old, "sha256": meta["sha256"], "n": meta["n"],
            "verdicts": meta["verdicts"]}
