"""TSV sheets for people and their verdicts (ported from ``wip/pkg-151-findbench-gold``
``findbench/review.py``; reader and writer rebuilt on ``csv`` in the PKG-180 review).

``write_tsv`` writes with the ``csv`` tab dialect (a cell holding a tab, a newline or a quote is
quoted, so a spreadsheet round trip keeps it whole); a cell starting with ``= + - @`` gets a leading
``'`` so a spreadsheet never runs it as a formula. ``read_tsv`` reads UTF-8 with or without a BOM, any
newline convention, quoted cells; strips that leading ``'``; refuses a duplicate header or a row whose
width differs from the header (``SheetError`` naming the line).

``read_verdicts``: verdict ``accept`` | ``fix`` | ``drop`` (empty = no verdict, case and spaces
ignored); ``fix`` needs ``fixed_query``; each problem raises ``SheetError`` naming the line and the qid
(an unknown verdict, a fix without text, a qid twice, a qid ``known`` does not hold, a missing
column). ``check_fix`` (given by the caller) validates a fixed query (leak checks) the same way.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .sets_common import guard_path, read_bytes

__all__ = ["VERDICTS", "SheetError", "cell", "write_tsv", "read_tsv", "read_verdicts", "FORMULA_LEAD"]

VERDICTS = ("accept", "fix", "drop")
FORMULA_LEAD = ("=", "+", "-", "@")


class SheetError(ValueError):
    pass


def cell(s) -> str:
    t = " ".join(str("" if s is None else s).split())
    return "'" + t if t.startswith(FORMULA_LEAD) else t


def _uncell(s: str) -> str:
    return s[1:] if s.startswith("'") and s[1:2] in FORMULA_LEAD else s


def write_tsv(path: Path, columns: Sequence[str], rows: Iterable[dict]) -> int:
    from ..index.layout import write_text_atomic
    buf = io.StringIO()
    w = csv.writer(buf, dialect="excel-tab", lineterminator="\n")
    w.writerow(list(columns))
    n = 0
    for r in rows:
        w.writerow([cell(r.get(k)) for k in columns])
        n += 1
    write_text_atomic(guard_path(path), buf.getvalue())
    return n


def read_tsv(path: Path) -> tuple[list[str], list[tuple[int, dict]]]:
    """``(header, [(line, {column: text})])``; empty rows skipped."""
    text = read_bytes(path).decode("utf-8-sig")
    rd = csv.reader(io.StringIO(text, newline=""), dialect="excel-tab")
    rows = []
    head: list[str] = []
    for rec in rd:
        line = rd.line_num
        if not head:
            head = [h.strip() for h in rec]
            dup = sorted({h for h in head if head.count(h) > 1})
            if dup:
                raise SheetError(f"{Path(path).name} line {line}: duplicate column(s) {dup}")
            continue
        if not any(x.strip() for x in rec):
            continue
        if len(rec) != len(head):
            raise SheetError(f"{Path(path).name} line {line}: {len(rec)} cells, the header has {len(head)} "
                             f"(a tab inside a cell must be quoted)")
        rows.append((line, {h: _uncell(rec[j].strip()) for j, h in enumerate(head)}))
    return head, rows


def read_verdicts(path: Path, known: Iterable[str] | None = None,
                  check_fix: Callable[[str, str], str | None] | None = None) -> dict[str, dict]:
    """``{qid: {verdict, fixed_query, line}}`` of the rows with a verdict; ``SheetError`` on any problem.
    ``check_fix(qid, fixed_query)`` returns a reason when a fixed query is not acceptable."""
    head, rows = read_tsv(path)
    for k in ("qid", "verdict", "fixed_query"):
        if k not in head:
            raise SheetError(f"{path}: column {k!r} missing (have {head})")
    known = set(known) if known is not None else None
    out: dict = {}
    for line, r in rows:
        qid, v = r["qid"], r["verdict"].strip().lower()
        if not v:
            continue
        where = f"{Path(path).name} line {line} (qid {qid or '?'})"
        if v not in VERDICTS:
            raise SheetError(f"{where}: verdict {r['verdict']!r} is not one of {', '.join(VERDICTS)}")
        fixed = " ".join(r["fixed_query"].split())
        if v == "fix" and not fixed:
            raise SheetError(f"{where}: verdict fix without fixed_query")
        if known is not None and qid not in known:
            raise SheetError(f"{where}: qid not in the core gold")
        if qid in out:
            raise SheetError(f"{where}: qid already has a verdict on line {out[qid]['line']}")
        if v == "fix" and check_fix is not None:
            why = check_fix(qid, fixed)
            if why:
                raise SheetError(f"{where}: fixed_query refused: {why}")
        out[qid] = {"verdict": v, "fixed_query": fixed, "line": line}
    return out
