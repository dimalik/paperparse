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

from .sets_common import guard_path, make_record, open_text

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
    """``(rows, problems)``; rows are ``{line, query, target, note}``."""
    with open_text(path) as f:
        lines = f.read().split("\n")
    probs: list[str] = []
    if not lines or [c.strip() for c in lines[0].split("\t")][:3] != list(COLUMNS):
        return [], [f"line 1: header must be {' / '.join(COLUMNS)} (tab-separated)"]
    rows = []
    for i, ln in enumerate(lines[1:], 2):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        parts = ln.split("\t")
        if len(parts) > 3:
            probs.append(f"line {i}: more than 3 columns (a tab inside a field?)")
            continue
        parts += [""] * (3 - len(parts))
        q, t, note = (" ".join(p.split()) for p in parts)
        if not q:
            probs.append(f"line {i}: empty query")
        if t not in TARGETS:
            probs.append(f"line {i}: target {t!r} is not one of {', '.join(TARGETS)}")
        rows.append({"line": i, "query": q, "target": t, "note": note})
    if not MIN_ROWS <= len(rows) <= MAX_ROWS:
        probs.append(f"{len(rows)} query rows; {MIN_ROWS} to {MAX_ROWS} are needed")
    return rows, probs


def build(rows: list[dict]) -> list[dict]:
    return [make_record(qid=f"qsu-{i:04d}", set_="qs-u", type_=TYPE_OF[r["target"]], target=r["target"],
                        query=r["query"], origin="human", source={"family": "user", "line": r["line"],
                                                                  "note": r["note"], "paper_ids": []},
                        paper_ids=[])
            for i, r in enumerate(rows, 1)]
