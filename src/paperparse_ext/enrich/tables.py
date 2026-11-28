"""Table grid (html first, pipe table fallback) and numeric cells."""

from __future__ import annotations

import re

from ..chandra.htmlmd import soup_of, table_grid

__all__ = ["grid", "number", "numbers", "numeric_cells", "header_path", "label", "bare_number"]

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


def _span(v) -> int:
    try:
        return max(1, int(v or 1))
    except (TypeError, ValueError):
        return 1


def _origins(html: str) -> tuple[dict, dict]:
    """``(origin, is_th)``: grid position -> the position of the cell that covers it (the same walk
    as ``table_grid``), and per origin whether it is a ``<th>``."""
    t = soup_of(html).find("table")
    origin: dict = {}
    is_th: dict = {}
    if t is None:
        return origin, is_th
    for r, tr in enumerate(t.find_all("tr")):
        c = 0
        for cell in tr.find_all(["td", "th"], recursive=False):
            while (r, c) in origin:
                c += 1
            rs, cs = _span(cell.get("rowspan")), _span(cell.get("colspan"))
            is_th[(r, c)] = cell.name == "th"
            for dr in range(rs):
                for dc in range(cs):
                    origin[(r + dr, c + dc)] = (r, c)
            c += cs
    return origin, is_th


def _fill_header_colspans(g: list[list[str]], html: str) -> list[list[str]]:
    """In header rows only, a colspan header's text is copied into every column it covers. Header rows
    are the leading rows whose own cells are all ``<th>`` or that hold no numeric cell."""
    origin, is_th = _origins(html)
    if not any(o != p and o[0] == p[0] for p, o in origin.items()):
        return g
    header_rows = []
    for r, row in enumerate(g):
        own = [p for p, o in origin.items() if p == o and p[0] == r]
        if (own and all(is_th.get(p) for p in own)) or all(number(x) is None for x in row):
            header_rows.append(r)
        else:
            break
    out = [list(row) for row in g]
    for (r, c), (r0, c0) in origin.items():
        if r in header_rows and r == r0 and c != c0 and r < len(out) and c < len(out[r]):
            out[r][c] = g[r0][c0]
    return out


def grid(table: dict, raw: bool = False) -> list[list[str]]:
    """Rows of cell text. From ``html`` (spans expanded; in header rows a colspan header fills every
    column it covers unless ``raw``) when it gives a row, else from the pipe table in ``md``."""
    html = table.get("html") or ""
    if html.strip():
        g = table_grid(html)
        if g:
            return g if raw else _fill_header_colspans(g, html)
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
            ch = " / ".join(header_path(g, r, c))
            out.append({"row": r, "col": c, "value": v, "row_header": rh, "col_header": ch})
    return out


_BARE = re.compile(r"[-+]?\d+(?:[.,]\d+)*")


def bare_number(text) -> bool:
    """The cell is a bare number (emphasis and ``$`` stripped): no ``=``, unit, sign word or label —
    ``61.5``, ``**90.1**``, ``5,926``; not ``80%``, ``$k = 0$``, ``F0.5``."""
    return bool(_BARE.fullmatch(_clean(text).strip()))


def header_path(g: list[list[str]], row: int, col: int) -> list[str]:
    """The column header components of a cell: non-empty cells above it, top down, that are not numbers.
    A cell holding a number counts as a header (``80%``, ``$k = 0$``) when it is not a bare number
    (``bare_number``) and lies above the first data row (most of its non-empty cells bare numbers); bare numbers
    never do."""
    def data_row(r: list[str]) -> bool:  # most non-empty cells are bare numbers
        cells = [x for x in r if x.strip()]
        return bool(cells) and 2 * sum(bare_number(x) for x in cells) > len(cells)

    first = next((i for i, r in enumerate(g) if data_row(r)), len(g))

    def head(i: int) -> bool:
        x = g[i][col]
        if not x.strip():
            return False
        if number(x) is None:
            return True
        return i < first and not bare_number(x)

    return [g[i][col] for i in range(row) if col < len(g[i]) and head(i)]


def label(caption_md) -> str | None:
    m = _LABEL.match(caption_md or "")
    return "Table " + m.group(1) if m else None
