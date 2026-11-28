"""QS-U, the user's own queries ([D85] §9.2; addendum Part A, 180): a template and a validator.

No query is written here. ``write_template`` writes ``bench/sets/user-template.tsv`` (columns
``query, target, note``) whose five rows are format examples starting with ``#`` (the validator skips
them). The user's file is ``bench/sets/user.tsv`` in the same format; without it the stage records
``qs-u`` with ``n: 0, counts: false`` and passes (a later file can also enter through
``paperparse-findbench add-set``, PKG-181).

``validate``: 30–50 query rows, ``target`` one of ``TARGETS``, a non-empty query; problems name the
line. ``build``: records with empty gold (judged by pooling, PKG-181), ``origin: human``, held out only.
"""

from __future__ import annotations

from pathlib import Path

from .sets_common import guard_path, make_qid, make_record

__all__ = ["COLUMNS", "TARGETS", "TYPE_OF", "MIN_ROWS", "MAX_ROWS", "write_template", "validate", "build",
           "TEMPLATE_NAME", "USER_NAME"]

COLUMNS = ("query", "target", "note")
TARGETS = ("passage", "result", "figure", "table", "equation", "section", "paper")
TYPE_OF = {"passage": "T2", "result": "T3", "figure": "T4", "table": "T4", "section": "T5", "paper": "T6",
           "equation": "T7"}
MIN_ROWS, MAX_ROWS = 30, 50
TEMPLATE_NAME = "user-template.tsv"
USER_NAME = "user.tsv"
_EXAMPLES = [
    ("# example: a question one passage answers", "passage", "rows starting with # are ignored"),
    ("# example: results for <task> on <dataset or language>, <metric>", "result", "no numbers in the query"),
    ("# example: the figure that shows <what>", "figure", "or target table"),
    ("# example: where do they describe <what>", "section", ""),
    ("# example: papers about <topic>", "paper", "30 to 50 real rows; one per line"),
]


def write_template(path: Path) -> None:
    from ..index.layout import write_text_atomic
    lines = ["\t".join(COLUMNS)] + ["\t".join(r) for r in _EXAMPLES]
    write_text_atomic(guard_path(path), "\n".join(lines) + "\n")


def validate(path: Path) -> tuple[list[dict], list[str]]:
    """``(rows, problems)``; rows are ``{line, query, target, note}`` (``review.read_tsv`` rules: UTF-8
    with or without BOM, quoted cells, equal widths)."""
    from .review import SheetError, read_tsv
    try:
        head, recs = read_tsv(path)
    except SheetError as e:
        return [], [str(e)]
    if head[:3] != list(COLUMNS):
        return [], [f"line 1: header must be {' / '.join(COLUMNS)} (tab-separated)"]
    probs: list[str] = []
    rows = []
    for line, r in recs:
        q, t, note = (" ".join((r.get(k) or "").split()) for k in COLUMNS)
        if q.startswith("#"):
            continue
        if not q:
            probs.append(f"line {line}: empty query")
        if t not in TARGETS:
            probs.append(f"line {line}: target {t!r} is not one of {', '.join(TARGETS)}")
        rows.append({"line": line, "query": q, "target": t, "note": note})
    if not MIN_ROWS <= len(rows) <= MAX_ROWS:
        probs.append(f"{len(rows)} query rows; {MIN_ROWS} to {MAX_ROWS} are needed")
    return rows, probs


def build(rows: list[dict]) -> list[dict]:
    from collections import Counter
    seen: Counter = Counter()
    out = []
    for r in rows:
        k = (r["query"].lower(), r["target"])
        seen[k] += 1
        qid = make_qid("qsu", *k) + ("" if seen[k] == 1 else f"#{seen[k]}")
        out.append(make_record(qid=qid, set_="qs-u", type_=TYPE_OF[r["target"]], target=r["target"], query=r["query"],
                               origin="human", source={"family": "user", "line": r["line"], "note": r["note"],
                                                       "paper_ids": []}, paper_ids=[]))
    return out
