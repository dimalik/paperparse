"""Human spot-check (design §5.5 step 4): a seeded 40-row sheet (5 per type) and its verdicts.

``review.tsv`` columns: qid, type, query, paper_title, section_path, page, gold_text (<= 400
chars), gold_value, verdict, fixed_query, note. ``apply_review``: verdict accept -> ``accepted``,
fix -> ``fixed`` (``query`` := ``fixed_query``), drop -> ``dropped``; empty verdicts stay ``auto``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

__all__ = ["COLUMNS", "PER_TYPE", "GOLD_CHARS", "write_sheet", "apply_review", "read_queries", "write_queries"]

COLUMNS = ("qid", "type", "query", "paper_title", "section_path", "page", "gold_text", "gold_value", "verdict",
           "fixed_query", "note")
PER_TYPE = 5
GOLD_CHARS = 400
_STATUS = {"accept": "accepted", "fix": "fixed", "drop": "dropped"}


def _cell(s) -> str:
    return " ".join(str("" if s is None else s).split())


def read_queries(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_queries(path: Path, queries: Sequence[dict]) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in queries), encoding="utf-8")
    tmp.replace(path)


def write_sheet(queries: Sequence[dict], store, out: Path, *, seed: int = 20261125,
                per_type: int = PER_TYPE) -> int:
    """Seeded sheet: ``per_type`` non-dropped queries of every type present. Returns the row count."""
    from .generate import SEP
    rows = []
    for t in sorted({q["type"] for q in queries}, key=lambda x: int(x[1:])):
        pool = sorted((q for q in queries if q["type"] == t and q.get("status") != "dropped"), key=lambda q: q["qid"])
        pick = random.Random(f"{seed}:review:{t}").sample(pool, min(per_type, len(pool)))
        for q in sorted(pick, key=lambda q: q["qid"]):
            cid = (q.get("gold") or {}).get("chunk_ids", [None])[0] or q["source"]["chunk_id"]
            c = store.get_chunks([cid]).get(cid) or {}
            gold_text = f"{c.get('body') or ''}"[:GOLD_CHARS]
            vals = (q.get("gold") or {}).get("values") or []
            rows.append({"qid": q["qid"], "type": t, "query": q["query"], "paper_title": c.get("title") or "",
                         "section_path": SEP.join(c.get("section_path") or []), "page": c.get("page_start"),
                         "gold_text": gold_text, "gold_value": vals[0] if vals else "", "verdict": "",
                         "fixed_query": "", "note": ""})
    with Path(out).open("w", encoding="utf-8") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(_cell(r[k]) for k in COLUMNS) + "\n")
    return len(rows)


def apply_review(sheet: Path, queries_path: Path) -> dict:
    """Apply filled verdicts to ``queries.jsonl`` in place. Returns counts per status and problems."""
    lines = Path(sheet).read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    idx = {k: head.index(k) for k in ("qid", "verdict", "fixed_query")}
    verdicts: dict[str, tuple[str, str]] = {}
    problems: list[str] = []
    for ln in lines[1:]:
        parts = ln.split("\t")
        parts += [""] * (len(head) - len(parts))
        v = parts[idx["verdict"]].strip().lower()
        if not v:
            continue
        if v not in _STATUS:
            problems.append(f"{parts[idx['qid']]}: unknown verdict {v!r}")
            continue
        if v == "fix" and not parts[idx["fixed_query"]].strip():
            problems.append(f"{parts[idx['qid']]}: fix without fixed_query")
            continue
        verdicts[parts[idx["qid"]]] = (v, parts[idx["fixed_query"]].strip())
    qs = read_queries(queries_path)
    counts = {"accepted": 0, "fixed": 0, "dropped": 0}
    seen = set()
    for q in qs:
        if q["qid"] not in verdicts:
            continue
        v, fixed = verdicts[q["qid"]]
        q["status"] = _STATUS[v]
        if v == "fix":
            q.setdefault("query_original", q["query"])
            q["query"] = fixed
        counts[q["status"]] += 1
        seen.add(q["qid"])
    problems += [f"{qid}: not in queries" for qid in sorted(set(verdicts) - seen)]
    write_queries(queries_path, qs)
    return {"applied": counts, "problems": problems}
