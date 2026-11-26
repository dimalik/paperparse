"""Table grid (html first, pipe table fallback) and numeric cells."""

from __future__ import annotations

import re

from ..chandra.htmlmd import table_grid

__all__ = ["grid", "number", "numbers", "numeric_cells", "label"]

_SEP_CELL = re.compile(r"^:?-{2,}:?$")
_STRIP = re.compile(r"\*\*|__|[*_`$]")
_DASHES = str.maketrans({"−": "-", "–": "-", "—": "-"})
_CAND = re.compile(r"-?\d+(?:[.,]\d+)*")
_THOUSANDS = re.compile(r",\d{3}(?!\d)")
_LABEL = re.compile(r"^\W*(?:Table|Tab\.)\s*(\d+|[IVXLC]+)")


def _pipe_grid(md: str) -> list[list[str]]:
    rows = []
    for line in (md or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        cells = [c.strip() for c in s.split("|")]
        if all(_SEP_CELL.match(c) for c in cells):
            continue
        rows.append(cells)
    return rows


def grid(table: dict) -> list[list[str]]:
    html = table.get("html") or ""
    if html.strip():
        g = table_grid(html)
        if g:
            return g
    return _pipe_grid(table.get("md") or "")


def _clean(text: str) -> str:
    return _STRIP.sub("", str(text or "")).translate(_DASHES)


def _candidates(text: str):
    s = _clean(text)
    for m in _CAND.finditer(s):
        a, b = m.start(), m.end()
        if (a > 0 and s[a - 1].isalpha()) or (b < len(s) and s[b].isalpha()):
            continue
        yield m.group()


def _convert(c: str) -> str | None:
    if "," in c:
        commas = c.count(",")
        if len(_THOUSANDS.findall(c)) == commas:
            c = c.replace(",", "")
        elif commas == 1 and "." not in c:
            c = c.replace(",", ".")
        else:
            return None
    if c.count(".") > 1:
        return None
    return c


def number(text) -> str | None:
    for c in _candidates(text):
        return _convert(c)
    return None


def numbers(text) -> list[str]:
    return [v for c in _candidates(text) if (v := _convert(c)) is not None]


def numeric_cells(table: dict) -> list[dict]:
    g = grid(table)
    out = []
    for r, row in enumerate(g):
        for c, cell in enumerate(row):
            v = number(cell)
            if v is None:
                continue
            rh = next((x for x in row[:c] if x.strip() and number(x) is None), "")
            above = [g[i][c] for i in range(r) if c < len(g[i])]
            ch = " / ".join(x for x in above if x.strip() and number(x) is None)
            out.append({"row": r, "col": c, "value": v, "row_header": rh, "col_header": ch})
    return out


def label(caption_md) -> str | None:
    m = _LABEL.match(caption_md or "")
    return "Table " + m.group(1) if m else None
