"""Prompt of the column check (stage `column_check`, part of `segment`; DESIGN §6.1, PKG-87).

One call per page that has candidate regions (`layout.columns.column_candidates`): the
whole page image and one row per region; the model answers, per region, `columns` (the
two sides of the line are separate columns, read one after the other) or `across` (the
content is read across the line). No thinking, no retry.

The prompt is generic; the example is invented, nothing is taken from a benchmark paper
(§28.8).
"""

from __future__ import annotations

from paperparse.llm.client import image_part

__all__ = [
    "VERSION", "HEAD_CHARS", "SYSTEM", "LAYOUTS", "region_id", "format_row",
    "build_messages", "schema", "max_tokens",
]

VERSION = "column_check/v1"
HEAD_CHARS = 40  # characters of a text head shown per side
LAYOUTS = ("columns", "across")

SYSTEM = """\
You look at one page of a scientific document. Each row names a region of this page and
one or more vertical lines inside it: region id, the region's box x0 y0 x1 y1 on the page
(0-1000, origin top left), the x of each vertical line, and the start of the first text
line on each side.

For every region, decide from the image how its content is read:
- "columns": the text is printed in separate columns on the two sides of the line. A
  reader finishes the left side from top to bottom before starting the right side. This
  includes running text and lists of entries in any font size.
- "across": the content is read across the line: rows of a table, an equation or an
  array, a grid of names and affiliations, labels inside a figure, or one line with a
  wide gap.

Decide from the image, not from the text heads. Answer once for every region id.

Output: a JSON object. Invented example for a page with two regions:
{"regions":[{"id":"R1","layout":"across"},{"id":"R2","layout":"columns"}]}"""


def region_id(k: int) -> str:
    """Id of the k-th region of a page (0-based k): R1, R2, ..."""
    return f"R{k + 1}"


def _head(text: str) -> str:
    return " ".join(text.split())[:HEAD_CHARS]


def format_row(rid: str, box: tuple[int, int, int, int], splits: list[int],
               heads: list[str]) -> str:
    """`R1 | 80 400 920 900 | split x 500 | left: … | right: …`.

    `heads` = the first line of each column, left to right (2 for one split; with several
    splits the inner columns are shown as `middle:`)."""
    sx = " ".join(str(x) for x in splits)
    labels = ["left"] + ["middle"] * (len(heads) - 2) + ["right"]
    parts = [f"{lab}: {_head(h)}" for lab, h in zip(labels, heads)]
    return f"{rid} | {box[0]} {box[1]} {box[2]} {box[3]} | split x {sx} | " + " | ".join(parts)


def build_messages(page_png: bytes, page_no: int, n_pages: int, rows: list[str]) -> list[dict]:
    """System text (static), then the page image and the page's region rows. `page_no` is
    0-based."""
    text = (f"Page {page_no + 1} of {n_pages}.\n"
            "Regions (id | x0 y0 x1 y1 | split x | first line on each side):\n"
            + "\n".join(rows))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [image_part(page_png), {"type": "text", "text": text}]}]


def schema(region_ids: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["regions"],
        "properties": {
            "regions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "layout"],
                    "properties": {
                        "id": {"type": "string", "enum": list(dict.fromkeys(region_ids))},
                        "layout": {"type": "string", "enum": list(LAYOUTS)},
                    },
                },
            },
        },
    }


def max_tokens(n_regions: int) -> int:
    return 100 + 30 * n_regions
