"""enrichbench tooling (design part 2, §15.4): gold templates, gold check, review sample, scoring.

Gold: one ``<paper_id>.gold.json`` per paper (``paperparse-enrichgold/1``). Scoring verifies
predicted records with ``ground`` (``--pred``) or reads stored ones (``--profile``); only grounded
facts count as predictions.
"""

from __future__ import annotations

import csv
import json
import random
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .ground import ground
from .schema import lang_norm, norm_term, validate
from .store import StoreError, record_path, alias, load_aliases, load_doc
from .tables import grid, number, numeric_cells

__all__ = ["GOLD_SCHEMA", "GOLD_META", "SAMPLE_COLUMNS", "validate_gold", "tables_info", "gold_init",
           "gold_check", "sample", "score"]

GOLD_SCHEMA = "paperparse-enrichgold/1"
GOLD_META = ("tasks", "datasets", "languages", "metrics")
_META_KIND = {"tasks": "task", "datasets": "dataset", "languages": "language", "metrics": "metric"}
_CELL_STR = ("value", "row_header", "col_header", "task", "dataset", "language", "metric", "system")
_CELL_KEYS = {"object_id", "row", "col", "exclude", *_CELL_STR}
_GOLD_KEYS = {"schema", "paper_id", "tables", "meta", "cells", "reviewed_by"}
SAMPLE_COLUMNS = ("paper_id", "object_id", "row", "col", "value", "row_header", "col_header", "task", "dataset",
                  "language", "metric", "system", "verdict", "note")
_PAPER_ID = re.compile(r"^[0-9a-f]{16}$")


def _dec(v):
    try:
        return None if v is None else Decimal(v)
    except InvalidOperation:
        return None


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def validate_gold(g) -> list[str]:
    errs: list[str] = []
    if not isinstance(g, dict):
        return ["$: gold must be a JSON object"]
    for k in sorted(set(g) - _GOLD_KEYS):
        errs.append(f"{k}: unknown key")
    if g.get("schema") != GOLD_SCHEMA:
        errs.append(f"schema: must be {GOLD_SCHEMA!r}")
    if not isinstance(g.get("paper_id"), str) or not _PAPER_ID.match(g["paper_id"]):
        errs.append("paper_id: required, 16 lower-case hex characters")
    tabs = g.get("tables")
    if not isinstance(tabs, list) or not all(isinstance(t, str) and t for t in tabs):
        errs.append("tables: required list of table ids")
        tabs = []
    meta = g.get("meta")
    if not isinstance(meta, dict):
        errs.append("meta: required object")
    else:
        for k in sorted(set(meta) - set(GOLD_META)):
            errs.append(f"meta.{k}: unknown key")
        for k in GOLD_META:
            v = meta.get(k, [])
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                errs.append(f"meta.{k}: must be a list of strings")
    cells = g.get("cells")
    if not isinstance(cells, list):
        errs.append("cells: required list")
        cells = []
    seen = set()
    for i, c in enumerate(cells):
        p = f"cells[{i}]"
        if not isinstance(c, dict):
            errs.append(f"{p}: must be an object")
            continue
        for k in sorted(set(c) - _CELL_KEYS):
            errs.append(f"{p}.{k}: unknown key")
        if c.get("object_id") not in tabs:
            errs.append(f"{p}.object_id: must be one of tables")
        for k in ("row", "col"):
            if not _int(c.get(k)) or c[k] < 0:
                errs.append(f"{p}.{k}: must be an integer >= 0")
        for k in _CELL_STR:
            if not isinstance(c.get(k, ""), str):
                errs.append(f"{p}.{k}: must be a string")
        if not isinstance(c.get("value"), str) or not c["value"].strip():
            errs.append(f"{p}.value: required non-empty string")
        if not isinstance(c.get("exclude", False), bool):
            errs.append(f"{p}.exclude: must be true or false")
        key = (c.get("object_id"), c.get("row"), c.get("col"))
        if key in seen:
            errs.append(f"{p}: duplicate cell {key[0]} r{key[1]} c{key[2]}")
        seen.add(key)
    if g.get("reviewed_by") is not None and not isinstance(g["reviewed_by"], str):
        errs.append("reviewed_by: must be a string or null")
    return errs


def _caption(doc: dict, table: dict) -> str:
    for b in doc.get("blocks") or []:
        if b["id"] == table.get("caption_id"):
            return b.get("md") or ""
    return ""


def tables_info(corpus: Path, paper_id: str) -> list[dict]:
    doc, _ = load_doc(corpus, paper_id)
    return [{"object_id": t["id"], "page": (t.get("page") or 0) + 1, "caption": _caption(doc, t)[:120],
             "numeric_cells": len(numeric_cells(t))} for t in doc.get("tables") or []]


def gold_init(corpus: Path, out_dir: Path, specs: list[tuple[str, list[str]]]) -> list[dict]:
    """One stub file per paper; refuses (StoreError 2) when a file exists, 3 for an unknown table."""
    out_dir = Path(out_dir)
    plans = []
    for pid, oids in specs:
        path = out_dir / f"{pid}.gold.json"
        if path.exists():
            raise StoreError("exists", f"refusing to overwrite {path}", 2, path=str(path))
        doc, _ = load_doc(corpus, pid)
        tabs = {t["id"]: t for t in doc.get("tables") or []}
        cells = []
        for oid in oids:
            if oid not in tabs:
                raise StoreError("not_found", f"unknown table {oid} in {pid}", 3, paper_id=pid, object_id=oid)
            for c in numeric_cells(tabs[oid]):
                cells.append({"object_id": oid, "row": c["row"], "col": c["col"], "value": c["value"],
                              "row_header": c["row_header"], "col_header": c["col_header"], "exclude": False,
                              "task": "", "dataset": "", "language": "", "metric": "", "system": ""})
        gold = {"schema": GOLD_SCHEMA, "paper_id": pid, "tables": list(oids),
                "meta": {k: [] for k in GOLD_META}, "cells": cells, "reviewed_by": None}
        plans.append((path, gold))
    out_dir.mkdir(parents=True, exist_ok=True)
    res = []
    for path, gold in plans:
        path.write_text(json.dumps(gold, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        res.append({"paper_id": gold["paper_id"], "path": str(path), "cells": len(gold["cells"])})
    return res


def _gold_files(gold_dir: Path) -> list[Path]:
    return sorted(Path(gold_dir).glob("*.gold.json"))


def _load_gold(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, ValueError) as e:
        return None, f"$: cannot read: {type(e).__name__}: {e}"


def gold_check(corpus: Path, gold_dir: Path) -> dict:
    files = []
    for path in _gold_files(gold_dir):
        g, err = _load_gold(path)
        entry = {"path": str(path), "paper_id": (g or {}).get("paper_id") if isinstance(g, dict) else None,
                 "errors": [err] if err else validate_gold(g), "value_mismatch": [], "unlabelled": []}
        if not entry["errors"]:
            try:
                doc, _ = load_doc(corpus, g["paper_id"])
            except StoreError as e:
                entry["errors"].append(f"paper_id: {e}")
                doc = None
            if doc is not None:
                tabs = {t["id"]: t for t in doc.get("tables") or []}
                grids = {}
                for oid in g["tables"]:
                    if oid in tabs:
                        grids[oid] = grid(tabs[oid])
                    else:
                        entry["errors"].append(f"tables: unknown table {oid}")
                for i, c in enumerate(g["cells"]):
                    gr = grids.get(c["object_id"])
                    stored = None
                    if gr is not None and c["row"] < len(gr) and c["col"] < len(gr[c["row"]]):
                        stored = gr[c["row"]][c["col"]]
                    sv, gv = _dec(number(stored)) if stored is not None else None, _dec(number(c["value"]))
                    if sv is None or gv is None or sv != gv:
                        entry["value_mismatch"].append({"cell": i, "object_id": c["object_id"], "row": c["row"],
                                                        "col": c["col"], "value": c["value"], "stored": stored})
                    if not c.get("exclude") and not all((c.get(k) or "").strip()
                                                        for k in ("task", "dataset", "metric")):
                        entry["unlabelled"].append({"cell": i, "object_id": c["object_id"], "row": c["row"],
                                                    "col": c["col"]})
        files.append(entry)
    ok = bool(files) and all(not (f["errors"] or f["value_mismatch"] or f["unlabelled"]) for f in files)
    return {"ok": ok, "files": files}


def sample(gold_dir: Path, n: int, seed: int, out: Path) -> dict:
    cells = []
    for path in _gold_files(gold_dir):
        g, err = _load_gold(path)
        if err or validate_gold(g):
            raise StoreError("invalid", f"invalid gold file {path} (run gold-check)", 2, path=str(path))
        for c in g["cells"]:
            if not c.get("exclude"):
                cells.append({"paper_id": g["paper_id"], **c})
    cells.sort(key=lambda c: (c["paper_id"], c["object_id"], c["row"], c["col"]))
    picked = cells if len(cells) <= n else random.Random(seed).sample(cells, n)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(SAMPLE_COLUMNS)
        for c in picked:
            w.writerow([c.get(k, "") if k not in ("verdict", "note") else "" for k in SAMPLE_COLUMNS])
    return {"out": str(out), "rows": len(picked), "population": len(cells), "seed": seed}


# ---------------------------------------------------------------- scoring

def _ratio(a, b):
    return None if not b else a / b


def _prf(tp, n_pred, n_gold):
    p, r = _ratio(tp, n_pred), _ratio(tp, n_gold)
    f1 = None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))
    return p, r, f1


def _lang(aliases, v):
    return alias(aliases, "language", lang_norm(v))


def _norm(aliases, kind, v):
    return alias(aliases, kind, norm_term(v))


def _paper_counts(gold: dict, rec: dict | None, aliases: dict) -> dict:
    tables = set(gold["tables"])
    gcells = {(c["object_id"], c["row"], c["col"]): c for c in gold["cells"]}
    G = [k for k, c in gcells.items() if not c.get("exclude")]
    facts = (rec or {}).get("facts") or []
    preds = [f for f in facts if f.get("grounded") and "object_id" in (f.get("locator") or {})
             and f["locator"]["object_id"] in tables]
    matched_keys, pairs = set(), []
    for f in preds:
        loc = f["locator"]
        key = (loc["object_id"], loc["row"], loc["col"])
        c = gcells.get(key)
        if c is None or c.get("exclude") or key in matched_keys:
            continue
        matched_keys.add(key)
        pairs.append((c, f))
    tuples = sys_ok = sys_n = 0
    for c, f in pairs:
        if (_norm(aliases, "task", c.get("task")) == _norm(aliases, "task", f.get("task"))
                and _norm(aliases, "dataset", c.get("dataset")) == _norm(aliases, "dataset", f.get("dataset"))
                and _norm(aliases, "metric", c.get("metric")) == _norm(aliases, "metric", f.get("metric"))
                and _lang(aliases, c.get("language")) == _lang(aliases, f.get("language"))):
            tuples += 1
        if (c.get("system") or "").strip():
            sys_n += 1
            sys_ok += norm_term(c["system"]) == norm_term(f.get("system"))
    out = {"gold_cells": len(G), "predictions": len(preds), "matched": len(pairs), "tuples": tuples,
           "system_n": sys_n, "system_ok": sys_ok, "facts": len(facts),
           "facts_grounded": sum(1 for f in facts if f.get("grounded")), "meta": {}}
    gm = gold.get("meta") or {}
    rm = (rec or {}).get("meta") or {}
    for key in GOLD_META:
        kind = _META_KIND[key]
        gold_set = {(_lang(aliases, x) if kind == "language" else _norm(aliases, kind, x)) for x in gm.get(key) or []}
        gold_set.discard("")
        pred_set = set()
        for it in rm.get(key) or []:
            if it.get("grounded"):
                n = alias(aliases, "language", lang_norm(it.get("name"), it.get("code"))) \
                    if kind == "language" else _norm(aliases, kind, it.get("name"))
                if n:
                    pred_set.add(n)
        out["meta"][key] = {"tp": len(gold_set & pred_set), "pred": len(pred_set), "gold": len(gold_set)}
    return out


def _metrics(c: dict) -> dict:
    m = {"cell_recall": _ratio(c["matched"], c["gold_cells"]),
         "cell_precision": _ratio(c["matched"], c["predictions"]),
         "tuple_recall": _ratio(c["tuples"], c["gold_cells"]),
         "tuple_precision": _ratio(c["tuples"], c["predictions"]),
         "system_accuracy": _ratio(c["system_ok"], c["system_n"]),
         "grounded_rate": _ratio(c["facts_grounded"], c["facts"])}
    for key in GOLD_META:
        x = c["meta"][key]
        p, r, f1 = _prf(x["tp"], x["pred"], x["gold"])
        m[f"{key}_precision"], m[f"{key}_recall"], m[f"{key}_f1"] = p, r, f1
    return m


def _sum_counts(counts: list[dict]) -> dict:
    keys = ("gold_cells", "predictions", "matched", "tuples", "system_n", "system_ok", "facts", "facts_grounded")
    tot = {k: sum(c[k] for c in counts) for k in keys}
    tot["meta"] = {key: {s: sum(c["meta"][key][s] for c in counts) for s in ("tp", "pred", "gold")}
                   for key in GOLD_META}
    return tot


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _bootstrap(counts: list[dict], n: int = 1000) -> dict:
    if not counts:
        return {}
    rng = random.Random(0)
    samples: dict[str, list[float]] = {}
    for _ in range(n):
        res = _metrics(_sum_counts([counts[rng.randrange(len(counts))] for _ in counts]))
        for k, v in res.items():
            if v is not None:
                samples.setdefault(k, []).append(v)
    return {k: [_percentile(v, 2.5), _percentile(v, 97.5)] for k, v in samples.items()}


def score(corpus: Path, gold_dir: Path, pred_dir: Path | None = None, profile: str | None = None) -> dict:
    if (pred_dir is None) == (profile is None):
        raise StoreError("usage", "give exactly one of --pred DIR or --profile ID", 2)
    aliases = load_aliases(corpus)
    per, counts, usage, errors = {}, [], {}, []
    for path in _gold_files(gold_dir):
        g, err = _load_gold(path)
        errs = [err] if err else validate_gold(g)
        if errs:
            raise StoreError("invalid", f"invalid gold file {path} (run gold-check)", 2, errors=errs)
        pid = g["paper_id"]
        rec = None
        if pred_dir is not None:
            rp = Path(pred_dir) / f"{pid}.json"
            if rp.is_file():
                raw = json.loads(rp.read_text(encoding="utf-8"))
                verr = validate(raw)
                if verr:
                    errors.append({"paper_id": pid, "path": str(rp), "errors": verr})
                else:
                    doc, sha = load_doc(corpus, pid)
                    rec = ground(raw, doc, sha)
        else:
            rp = record_path(corpus, pid, profile)
            if rp.is_file():
                rec = json.loads(rp.read_text(encoding="utf-8"))
        c = _paper_counts(g, rec, aliases)
        counts.append(c)
        per[pid] = {"has_prediction": rec is not None, "counts": c, "metrics": _metrics(c)}
        for k, v in ((rec or {}).get("usage") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                usage[k] = usage.get(k, 0) + v
    pooled = _sum_counts(counts) if counts else None
    return {"gold_dir": str(gold_dir), "pred_dir": str(pred_dir) if pred_dir else None, "profile_id": profile,
            "n_papers": len(counts), "papers": per,
            "pooled": {"counts": pooled, "metrics": _metrics(pooled) if pooled else None,
                       "ci95": _bootstrap(counts)},
            "usage": usage or None, "errors": errors}
