"""Prompts for the VLM table transcription (DESIGN §23.2, §32.2).

Two views of every table:
  * first view, one call per page — the page image and the page's table caption blocks
    (`id | "caption head"`) -> every table on the page with its structure and cells;
  * second view, one call per table — a crop of the table (or the whole page) and the
    table's label and caption start -> that one table, same cell rules.

The VLM transcribes cell text; the stage then grounds every cell to whole words of the
page's text layer (P1–P3, P8). Prompts are generic; every example is invented, nothing is
taken from a benchmark paper (§28.8).

Two answer encodings (`tables.output`, PKG-70), the same for both views:
  * "cells" (version `tables/v2`) — one object `{"r","c","rs","cs","text"}` per non-empty
    cell plus the declared `n_rows` / `n_cols`;
  * "grid" (version `tables/v3+grid`, PKG-73) — the declared width `n_cols`, then `rows`,
    a list of rows of strings with exactly `n_cols` entries each (an empty position is
    `""`, also at the start of a row); a multicolumn cell (a group title across the table
    included) is written once with `"<<"` in the further positions of its row, a multirow
    cell once with `"^^"` in the positions below. Row and column counts and spans are
    derived from the rows (`stages.tables.structure_from_grid`). An answer with a row
    shorter than its table's width is asked once more with the short rows named
    (`width_reask_messages`).

Prompt variant (`tables.prompt_variant`, PKG-49) of the cells encoding, both views:
  * "v1" — the prompts above, byte for byte;
  * "rows" — the cell rules plus rules on how printed rows map to grid rows (every printed
    text row is one grid row, header lines included; a group title is a full-width row;
    count the printed rows before answering) and a second-view example with a two-line
    header; effective version `tables/v2+rows`. The grid encoding's prompts are not
    changed by the variant (its rules already state the group title).
"""

from __future__ import annotations

import json
from typing import Any, NamedTuple

from paperparse.llm.client import image_part

__all__ = [
    "VERSION", "GRID_VERSION", "OUTPUTS", "SYSTEM", "SYSTEM_ONE", "SYSTEM_GRID",
    "SYSTEM_ONE_GRID", "MAX_TOKENS", "ONE_MAX_TOKENS", "CAPTION_HEAD", "SPAN_LEFT", "SPAN_UP",
    "version", "build_messages", "schema", "build_one_messages", "one_schema",
    "WidthFault", "width_reask_messages", "PROMPT_VARIANTS", "ROWS_SUFFIX", "SYSTEM_ROWS",
    "SYSTEM_ONE_ROWS",
]

VERSION = "tables/v2"
GRID_VERSION = "tables/v3+grid"  # effective version of both views with output "grid"
OUTPUTS = ("cells", "grid")
PROMPT_VARIANTS = ("v1", "rows")  # tables.prompt_variant (PKG-49)
ROWS_SUFFIX = "+rows"  # version suffix of the "rows" variant (cells encoding)
SPAN_LEFT = "<<"  # grid: position covered by the cell to its left (same row)
SPAN_UP = "^^"    # grid: position covered by the cell above (same column)
MAX_TOKENS = 8000      # first view (all tables of a page)
ONE_MAX_TOKENS = 6000  # second view (one table)
CAPTION_HEAD = 60      # characters of caption text shown per caption block

_CELL_RULES = """\
Structure and cells:
1. List the cells first. Then give n_rows and n_cols, the number of rows and columns
   of the table's grid, counted over the cells you listed: every cell must satisfy
   r + rs <= n_rows and c + cs <= n_cols. The grid includes header rows and the stub
   (row label) column. header_rows is the number of rows at the top that hold column
   headings (0 when there are none).
2. List the cells in row-major order (top to bottom, left to right) as
   {"r": row, "c": column, "rs": rows spanned, "cs": columns spanned, "text": ...}.
   Rows and columns are counted from 0. A cell that spans several rows or columns
   (a multirow or multicolumn cell) is listed once, at its top-left position, with its
   rs/cs; the positions it covers are not listed again.
3. Omit empty cells. Never invent a value for an empty position and never shift values
   to fill gaps; keep every value in the row and column where it is printed.
4. Write the cell text exactly as printed, in plain characters: no LaTeX, no Markdown,
   no HTML. Keep signs, decimal points, percent signs, units, symbols such as ± or
   daggers, and capitalization. A superscript or subscript is written inline as plain
   characters right after the characters before it, without ^ or _ or braces.
   A placeholder such as "-" or "–" that is printed in a cell is a cell with that text.
5. A cell whose text wraps onto several printed lines is one cell; write its text with
   single spaces between the lines.
6. Do not summarize, translate, round or correct anything."""

# PKG-49: how printed rows map to grid rows (cells encoding, variant "rows"). Rule 5
# above stays: it is about text wrapping inside one body cell.
_ROW_RULES = """\
Rows:
7. Every printed text row of the table is one row of the grid, header rows included.
   A header printed on two lines one above the other is two rows, and header_rows is 2;
   this holds also when only some columns have a second header line (for example a unit
   printed under its heading). Rule 5 is for text that wraps inside one cell of the
   table body.
8. A header cell that covers several columns is listed once as a spanning cell
   (cs > 1); the headings printed under it are in the next row.
9. Do not merge two printed rows into one row, do not split one printed row into two
   rows, and do not drop a row that holds only dashes or symbols.
10. A label printed across the table between groups of rows (a group title) is its own
    row with one cell: c = 0 and cs = n_cols.
11. n_rows counts all rows of the grid, header rows included. Before answering, count
    the printed rows of the table and check that the count equals n_rows."""

_CELL_RULES_ROWS = _CELL_RULES + "\n\n" + _ROW_RULES

_GRID_RULES = """\
Structure and cells:
1. n_cols is the number of columns of the table's grid, the stub (row label) column
   included, counted where the table is widest. Give n_cols before the rows.
2. rows lists the rows of the grid from top to bottom, header rows included. Every row
   has exactly n_cols entries.
3. An entry is the text of the cell at that position; an empty position is "". Always
   write an empty position, also when it is the first position of a row (a row whose
   label column is blank starts with "") and at the end of a row. Never invent a value
   for an empty position and never shift values to fill gaps; keep every value in the
   row and column where it is printed.
4. A cell that spans several columns (a multicolumn cell) is written once, at its
   leftmost position; each further position it covers in that row is "<<". A line of
   text that runs across the table between groups of rows (a group title) is such a
   cell: its text, then "<<" in every further position of the row.
5. A cell that spans several rows (a multirow cell) is written once, in its top row;
   each position it covers in the rows below is "^^".
6. header_rows is the number of rows at the top that hold column headings (0 when
   there are none).
7. Write the cell text exactly as printed, in plain characters: no LaTeX, no Markdown,
   no HTML. Keep signs, decimal points, percent signs, units, symbols such as ± or
   daggers, and capitalization. A superscript or subscript is written inline as plain
   characters right after the characters before it, without ^ or _ or braces.
   A placeholder such as "-" or "–" that is printed in a cell is an entry with that text.
8. A cell whose text wraps onto several printed lines is one entry; write its text with
   single spaces between the lines.
9. Do not summarize, translate, round or correct anything."""

def _system(rules: str) -> str:
    return f"""\
You transcribe the tables on one page of a scientific document.
You get the page image and the list of table caption blocks found on the page, each as
`id | "start of the caption"`.

Return every table printed on the page, one object per table, in the order the tables
appear on the page. Tie each table to its caption with caption_id (an id from the
list), or "none" when the table has no caption in the list. label is the table's label
as printed (for example "Table 3"), or "" when it has none. Ignore figures, algorithms
and running text; a table is a grid of values in rows and columns.

{rules}

Output: a JSON object. Invented example (a table whose header has a cell spanning two
columns and one empty position):
{{"tables":[{{"caption_id":"b007","label":"Table 5","cells":[{{"r":0,"c":0,"rs":2,"cs":1,"text":"Method"}},
{{"r":0,"c":1,"rs":1,"cs":2,"text":"Accuracy (%)"}},{{"r":1,"c":1,"rs":1,"cs":1,"text":"val"}},
{{"r":1,"c":2,"rs":1,"cs":1,"text":"test"}},{{"r":2,"c":0,"rs":1,"cs":1,"text":"Linear probe"}},
{{"r":2,"c":2,"rs":1,"cs":1,"text":"71.6"}}],"n_rows":3,"n_cols":3,"header_rows":2}}]}}"""


_ONE_HEAD = """\
You transcribe one table from an image of a scientific document.
The request names the table by its label and the start of its caption. The image may
show other tables, figures or text; transcribe only the named table.
label is the table's label as printed, or "" when it has none.
"""

SYSTEM = _system(_CELL_RULES)

SYSTEM_ONE = f"""\
{_ONE_HEAD}
{_CELL_RULES}

Output: a JSON object for the one table. Invented example:
{{"label":"Table 5","cells":[{{"r":0,"c":0,"rs":1,"cs":1,"text":"Setting"}},{{"r":0,"c":1,"rs":1,"cs":1,"text":"F1"}},
{{"r":1,"c":0,"rs":1,"cs":1,"text":"no pretraining"}},{{"r":1,"c":1,"rs":1,"cs":1,"text":"-0.4"}}],
"n_rows":2,"n_cols":2,"header_rows":1}}"""

# PKG-49 variant "rows": the same prompts with the row rules; the first-view example
# already has a two-line header, the second-view example gets one (a unit line under
# two of the headings).
SYSTEM_ROWS = _system(_CELL_RULES_ROWS)

SYSTEM_ONE_ROWS = f"""\
{_ONE_HEAD}
{_CELL_RULES_ROWS}

Output: a JSON object for the one table. Invented example (a header printed on two
lines, units under two of the headings):
{{"label":"Table 5","cells":[{{"r":0,"c":0,"rs":1,"cs":1,"text":"Setting"}},{{"r":0,"c":1,"rs":1,"cs":1,"text":"Params"}},
{{"r":0,"c":2,"rs":1,"cs":1,"text":"F1"}},{{"r":1,"c":1,"rs":1,"cs":1,"text":"(M)"}},{{"r":1,"c":2,"rs":1,"cs":1,"text":"(dev)"}},
{{"r":2,"c":0,"rs":1,"cs":1,"text":"no pretraining"}},{{"r":2,"c":1,"rs":1,"cs":1,"text":"110"}},
{{"r":2,"c":2,"rs":1,"cs":1,"text":"-0.4"}}],"n_rows":3,"n_cols":3,"header_rows":2}}"""


SYSTEM_GRID = f"""\
You transcribe the tables on one page of a scientific document.
You get the page image and the list of table caption blocks found on the page, each as
`id | "start of the caption"`.

Return every table printed on the page, one object per table, in the order the tables
appear on the page. Tie each table to its caption with caption_id (an id from the
list), or "none" when the table has no caption in the list. label is the table's label
as printed (for example "Table 3"), or "" when it has none. Ignore figures, algorithms
and running text; a table is a grid of values in rows and columns.

{_GRID_RULES}

Output: a JSON object. Invented example (a header cell spanning two rows, a header cell
spanning two columns, a group title across the table, an empty position at the end of a
row and one at the start of a row):
{{"tables":[{{"caption_id":"b007","label":"Table 5","n_cols":3,"rows":[["Method","Accuracy (%)","<<"],
["^^","val","test"],["Small models","<<","<<"],["Linear probe","","71.6"],["","72.4","73.0"]],
"header_rows":2}}]}}"""

SYSTEM_ONE_GRID = f"""\
You transcribe one table from an image of a scientific document.
The request names the table by its label and the start of its caption. The image may
show other tables, figures or text; transcribe only the named table.
label is the table's label as printed, or "" when it has none.

{_GRID_RULES}

Output: a JSON object for the one table. Invented example:
{{"label":"Table 5","n_cols":2,"rows":[["Setting","F1"],["no pretraining","-0.4"]],"header_rows":1}}"""


def version(output: str = "cells", variant: str = "v1") -> str:
    """Effective prompt version of both views for `tables.output` and
    `tables.prompt_variant` (the variant applies to the cells encoding only)."""
    if output == "grid":
        return GRID_VERSION
    return VERSION + ROWS_SUFFIX if variant == "rows" else VERSION


def _head(text: str, n: int = CAPTION_HEAD) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[:n].rstrip() + " …"


def build_messages(page_png: bytes, captions: list[tuple[str, str]],
                   output: str = "cells", variant: str = "v1") -> list[dict]:
    """System text, then the page image and the caption list (`b012 | "Table 2: …"`)."""
    if captions:
        lines = [f'{cid} | "{_head(text)}"' for cid, text in captions]
        text = ("Table caption blocks on this page:\n" + "\n".join(lines)
                + "\n\nTranscribe every table on this page.")
    else:
        text = ("No table captions were detected on this page.\n\n"
                "Transcribe every table on this page.")
    return [
        {"role": "system", "content": (SYSTEM_GRID if output == "grid" else
                                       SYSTEM_ROWS if variant == "rows" else SYSTEM)},
        {"role": "user", "content": [image_part(page_png), {"type": "text", "text": text}]},
    ]


def _cell_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["r", "c", "rs", "cs", "text"],
        "properties": {
            "r": {"type": "integer", "minimum": 0},
            "c": {"type": "integer", "minimum": 0},
            "rs": {"type": "integer", "minimum": 1},
            "cs": {"type": "integer", "minimum": 1},
            "text": {"type": "string"},
        },
    }


def _table_props() -> dict:
    # cells before the counts: the model counts rows/columns after listing the cells
    return {
        "label": {"type": "string"},
        "cells": {"type": "array", "items": _cell_schema()},
        "n_rows": {"type": "integer", "minimum": 1},
        "n_cols": {"type": "integer", "minimum": 1},
        "header_rows": {"type": "integer", "minimum": 0},
    }


_TABLE_REQUIRED = ["label", "cells", "n_rows", "n_cols", "header_rows"]


def _grid_props() -> dict:
    # n_cols before rows: the width is declared first and every row is checked against it
    # (PKG-73); rows before header_rows: heading rows are counted after writing the rows.
    # The grammar does not force the row length: a short row stays visible.
    return {
        "label": {"type": "string"},
        "n_cols": {"type": "integer", "minimum": 1},
        "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "header_rows": {"type": "integer", "minimum": 0},
    }


_GRID_REQUIRED = ["label", "n_cols", "rows", "header_rows"]


def _props(output: str) -> tuple[dict, list[str]]:
    if output == "grid":
        return _grid_props(), list(_GRID_REQUIRED)
    return _table_props(), list(_TABLE_REQUIRED)


def schema(caption_ids: list[str], output: str = "cells") -> dict:
    """`{"tables": [...]}`; caption_id is one of `caption_ids` or "none"."""
    ids = list(dict.fromkeys([*caption_ids, "none"]))
    props, required = _props(output)
    table = {
        "type": "object",
        "additionalProperties": False,
        "required": ["caption_id", *required],
        "properties": {"caption_id": {"type": "string", "enum": ids}, **props},
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["tables"],
        "properties": {"tables": {"type": "array", "items": table}},
    }


def build_one_messages(image_png: bytes, label: str, caption_start: str,
                       output: str = "cells", variant: str = "v1") -> list[dict]:
    """System text, then the image and the table's label and caption start."""
    name = label.strip() or "the table"
    cap = " ".join(caption_start.split())
    text = (f'Table: {name}\nCaption starts: "{cap}"' if cap
            else f"Table: {name}\nCaption: none detected")
    text += "\n\nTranscribe this one table."
    return [
        {"role": "system", "content": (SYSTEM_ONE_GRID if output == "grid" else
                                       SYSTEM_ONE_ROWS if variant == "rows" else SYSTEM_ONE)},
        {"role": "user", "content": [image_part(image_png), {"type": "text", "text": text}]},
    ]


def one_schema(output: str = "cells") -> dict:
    """A single table object (the first-view fields minus caption_id)."""
    props, required = _props(output)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": props,
    }


class WidthFault(NamedTuple):
    """A table of an answer with rows shorter than its width (PKG-73).

    `position` is the table's 1-based position in a first-view answer (None for a
    second-view answer, which holds one table); `short_rows` are (1-based row number,
    number of entries written)."""
    position: int | None
    label: str
    width: int
    short_rows: list[tuple[int, int]]


def _fault_lines(f: WidthFault) -> str:
    rows = "; ".join(f"row {r} has {n} {'entry' if n == 1 else 'entries'}"
                     for r, n in f.short_rows)
    return f"{f.width} positions wide; {rows}"


def width_reask_messages(messages: list[dict], answer: Any,
                         faults: list[WidthFault]) -> list[dict]:
    """The re-ask of a grid answer with short rows: the original messages, the model's
    own answer (compact JSON) as the assistant turn, and a user turn naming each short
    row by its row number and entry count. Built only from the answer; deterministic."""
    assert faults
    first_view = faults[0].position is not None
    if first_view:
        lines = []
        for f in faults:
            name = f'"{f.label}"' if f.label else "no label"
            lines.append(f"- table {f.position} of your answer ({name}): {_fault_lines(f)}")
        text = ("In your answer some rows have fewer entries than their table is wide:\n"
                + "\n".join(lines)
                + "\n\nLook at the page image again and return the complete answer again, "
                  "all tables: every row of every table has exactly as many entries as its "
                  "table is wide (n_cols). An empty position is written as \"\", also when "
                  "it is the first position of a row. Do not move any value to another "
                  "column.")
    else:
        (f,) = faults
        text = ("In your answer some rows have fewer entries than the table is wide: the "
                f"table is {_fault_lines(f)}.\n\n"
                "Look at the image again and return the complete table again: every row has "
                "exactly as many entries as the table is wide (n_cols). An empty position is "
                "written as \"\", also when it is the first position of a row. Do not move "
                "any value to another column.")
    return [*messages,
            {"role": "assistant",
             "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))},
            {"role": "user", "content": text}]
