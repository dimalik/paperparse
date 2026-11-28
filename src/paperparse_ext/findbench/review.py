"""TSV sheets for people and their verdicts (ported from ``wip/pkg-151-findbench-gold``
``findbench/review.py``; the sheet writer and reader are generic, the verdict rules shared).

``write_tsv`` writes a header and rows (tabs and newlines inside a cell become spaces).
``read_verdicts`` reads a filled sheet: verdict ``accept`` | ``fix`` | ``drop`` (empty = no verdict);
``fix`` needs ``fixed_query``. Every problem raises ``SheetError`` naming the line and the qid: an
unknown verdict, a fix without text, a qid twice, a qid ``known`` does not hold, a missing column.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from .sets_common import guard_path, open_text

__all__ = ["VERDICTS", "SheetError", "cell", "write_tsv", "read_tsv", "read_verdicts"]

VERDICTS = ("accept", "fix", "drop")


class SheetError(ValueError):
    pass


def cell(s) -> str:
    return " ".join(str("" if s is None else s).split())


def write_tsv(path: Path, columns: Sequence[str], rows: Iterable[dict]) -> int:
    from ..index.layout import write_text_atomic
    lines = ["\t".join(columns)]
    for r in rows:
        lines.append("\t".join(cell(r.get(k)) for k in columns))
    write_text_atomic(guard_path(path), "\n".join(lines) + "\n")
    return len(lines) - 1


def read_tsv(path: Path) -> tuple[list[str], list[tuple[int, dict]]]:
    with open_text(path) as f:
        lines = f.read().split("\n")
    head = [h.strip() for h in lines[0].split("\t")] if lines else []
    rows = []
    for i, ln in enumerate(lines[1:], 2):
        if not ln.strip():
            continue
        parts = ln.split("\t")
        parts += [""] * (len(head) - len(parts))
        rows.append((i, {h: parts[j].strip() for j, h in enumerate(head)}))
    return head, rows


def read_verdicts(path: Path, known: Iterable[str] | None = None) -> dict[str, dict]:
    """``{qid: {verdict, fixed_query, line}}`` of the rows with a verdict; ``SheetError`` on any problem."""
    head, rows = read_tsv(path)
    for k in ("qid", "verdict", "fixed_query"):
        if k not in head:
            raise SheetError(f"{path}: column {k!r} missing (have {head})")
    known = set(known) if known is not None else None
    out: dict = {}
    for line, r in rows:
        qid, v = r["qid"], r["verdict"].lower()
        if not v:
            continue
        where = f"{Path(path).name} line {line} (qid {qid or '?'})"
        if v not in VERDICTS:
            raise SheetError(f"{where}: verdict {r['verdict']!r} is not one of {', '.join(VERDICTS)}")
        if v == "fix" and not r["fixed_query"]:
            raise SheetError(f"{where}: verdict fix without fixed_query")
        if known is not None and qid not in known:
            raise SheetError(f"{where}: qid not in the core gold")
        if qid in out:
            raise SheetError(f"{where}: qid already has a verdict on line {out[qid]['line']}")
        out[qid] = {"verdict": v, "fixed_query": " ".join(r["fixed_query"].split()), "line": line}
    return out
