"""The one span-aware table neighbour rule shared by test generation and scoring
(PKG-20261116-39 item 4).

``build_grid(cells, n_rows, n_cols)`` maps every covered position ``(r, c)`` to the
cell covering it (sparse; spans included; the first cell listed wins a position).
``neighbour(grid, cell, direction)`` returns the nearest non-empty cell in
``direction``: starting from the cell's edge in that direction, step one row/column
at a time; at each step look at every position along the cell's span (its rows for
left/right, its columns for up/down); the first step holding any non-empty cell
decides, and among several cells at that step the one at the lowest row/column index
is returned.

Cells are any objects with ``r``, ``c``, ``rs``, ``cs`` and ``text`` attributes (gold
``GoldCell`` and predicted ``model.Cell`` alike). A cell is non-empty when its
``text`` has a non-whitespace character. Spans below 1 count as 1.

``testgen`` (gold grid) and ``score`` / ``metrics`` (predicted grid) use these
functions and no other neighbour logic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Grid", "build_grid", "neighbour", "MAX_POSITIONS", "DIRECTIONS"]

MAX_POSITIONS = 20_000  # covered positions allowed per table (spans included)
DIRECTIONS = ("left", "right", "up", "down")


@dataclass
class Grid:
    n_rows: int
    n_cols: int
    occ: dict[tuple[int, int], Any] = field(default_factory=dict)

    def at(self, r: int, c: int) -> Any | None:
        return self.occ.get((r, c))


def _span(v: Any) -> int:
    try:
        return max(1, int(v))
    except (TypeError, ValueError):
        return 1


def _rows(cell: Any) -> range:
    return range(cell.r, cell.r + _span(cell.rs))


def _cols(cell: Any) -> range:
    return range(cell.c, cell.c + _span(cell.cs))


def _non_empty(cell: Any) -> bool:
    return bool(str(cell.text or "").strip())


def build_grid(cells: Iterable[Any], n_rows: int, n_cols: int) -> Grid:
    """Sparse occupancy grid over ``[0, n_rows) x [0, n_cols)``.

    Positions of a span that fall outside the grid are ignored. Raises ``ValueError``
    when the cells would cover more than ``MAX_POSITIONS`` positions; the check is
    made from the span sizes before anything is expanded."""
    cells = list(cells)
    n_rows, n_cols = max(0, int(n_rows)), max(0, int(n_cols))
    total = 0
    for c in cells:
        rows = max(0, min(c.r + _span(c.rs), n_rows) - max(c.r, 0))
        cols = max(0, min(c.c + _span(c.cs), n_cols) - max(c.c, 0))
        total += rows * cols
        if total > MAX_POSITIONS:
            raise ValueError(f"table covers more than {MAX_POSITIONS} positions")
    g = Grid(n_rows=n_rows, n_cols=n_cols)
    for c in cells:
        for r in range(max(c.r, 0), min(c.r + _span(c.rs), n_rows)):
            for k in range(max(c.c, 0), min(c.c + _span(c.cs), n_cols)):
                g.occ.setdefault((r, k), c)
    return g


def neighbour(grid: Grid, cell: Any, direction: str) -> Any | None:
    """The nearest non-empty cell in `direction` (see the module docstring), or None."""
    if direction in ("left", "right"):
        step = -1 if direction == "left" else 1
        x = cell.c - 1 if step < 0 else cell.c + _span(cell.cs)
        span, limit = _rows(cell), grid.n_cols
    elif direction in ("up", "down"):
        step = -1 if direction == "up" else 1
        x = cell.r - 1 if step < 0 else cell.r + _span(cell.rs)
        span, limit = _cols(cell), grid.n_rows
    else:
        raise ValueError(f"unknown direction {direction!r}")
    horizontal = direction in ("left", "right")
    while 0 <= x < limit:
        for y in span:  # ascending: the lowest row / column index wins
            o = grid.occ.get((y, x) if horizontal else (x, y))
            if o is not None and o is not cell and _non_empty(o):
                return o
        x += step
    return None
