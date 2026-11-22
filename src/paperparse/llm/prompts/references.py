"""Prompts for the references stage (DESIGN §10.1, §24).

Two calls, no thinking:
  * split — text view (default): the bibliography lines with ids -> the ids of the lines on
    which an entry starts (ids only, never text); image view (`references.split_view:
    image`, PKG-52): one call per bibliography page with the page image and that page's
    lines -> every entry as the ordered list of its line ids (ids only, never text);
  * fields — numbered raw entries -> authors/title/venue/year/volume/pages copied
    verbatim; every returned string is grounded in the entry's raw text by the stage.

Prompts are generic; the examples are invented, nothing is taken from a benchmark paper
(§28.8).
"""

from __future__ import annotations

from paperparse.llm.client import image_part

__all__ = [
    "VERSION", "LINE_CHARS", "SPLIT_SYSTEM", "FIELDS_SYSTEM", "format_split_line",
    "SPLIT_IMAGE_VERSION", "SPLIT_IMAGE_SYSTEM", "RETRY_SENTENCES", "format_image_row",
    "build_split_image_messages", "split_image_schema", "split_image_max_tokens",
    "build_split_messages", "split_schema", "split_max_tokens", "build_fields_messages",
    "fields_schema", "fields_max_tokens",
]

VERSION = "references/v2"
LINE_CHARS = 90  # characters of line text shown per bibliography line

# ---------------------------------------------------------------- split call

SPLIT_SYSTEM = """\
You split the bibliography of a scientific document into its entries.
You get the lines of the bibliography in reading order, one per row, each prefixed by a
line id. Long lines are cut off. A line id followed by * marks a line on which a
rule-based detector believes an entry starts; it may be wrong, in both directions.

Rules:
1. Answer with the ids of the lines on which a new entry starts, in the given order.
2. An entry usually starts with a label such as [12] or 12., or with the author list;
   its remaining lines continue the title, venue, year, pages, identifiers or links.
3. A line that only continues the previous entry is never a start, even when it begins
   with a capital letter or a name.
4. A line that does not belong to the bibliography (for example a section heading,
   a page number or a caption that follows or interrupts it) is never part of the
   entry before it: return its id as a start, so it stays separate.
5. Use only the given line ids. Do not return any text.

Output: a JSON object. Invented example: {"starts":["L000","L003","L005"]}"""


def format_split_line(line_id: str, text: str, hint: bool) -> str:
    """`L017* [12] A. Author …`: id, optional `*`, the text cut to `LINE_CHARS`."""
    t = " ".join(text.split())[:LINE_CHARS]
    return f"{line_id}{'*' if hint else ''} {t}"


def build_split_messages(lines: list[tuple[str, str, bool]]) -> list[dict]:
    """`lines` = (line id, line text, rule-start hint) in bibliography order."""
    body = "Bibliography lines:\n" + "\n".join(format_split_line(i, t, h) for i, t, h in lines)
    return [{"role": "system", "content": SPLIT_SYSTEM},
            {"role": "user", "content": body}]


def split_schema(line_ids: list[str]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["starts"],
        "properties": {
            "starts": {"type": "array",
                       "items": {"type": "string", "enum": list(dict.fromkeys(line_ids))}},
        },
    }


def split_max_tokens(n_lines: int) -> int:
    return 200 + 6 * n_lines


# ---------------------------------------------------------------- split call, image view

SPLIT_IMAGE_VERSION = "references_split_image/v1"

SPLIT_IMAGE_SYSTEM = """\
You split the bibliography of a scientific document into its entries, one page at a time.
You get the image of one page and the text-layer lines of this page that were taken for
bibliography lines, one per row: line id, x and y of the line's top-left corner on the
page (0-1000, origin top left), and the start of the line's text. Long lines are cut off.
A line id followed by * marks a line on which a rule-based detector believes an entry
starts; it may be wrong, in both directions.

Rules:
1. The given order of the rows may be wrong, for example when the list is printed in two
   or more columns. The image decides: read the entries as they are printed.
2. Return every entry as the list of its line ids in reading order, and the entries in
   reading order.
3. A line that is not part of the bibliography (a section heading, a page number, a
   running head, running text of the document, a caption) goes to "other".
4. first_continues is true when the first entry in reading order on this page continues
   an entry that began on the previous page (it has no label and no start of its own).
5. Use every line id exactly once, in "entries" or in "other". Use only the given ids.
   Return ids only, never text.

Output: a JSON object. Invented example for a page printed in two columns:
{"entries":[["L040","L042"],["L044"],["L041","L043","L045"]],"other":["L046"],
"first_continues":false}"""

RETRY_SENTENCES = {
    "I-p": "Every line id must be used exactly once.",
    "I-a": ("The entry labels on this page should be consecutive: an entry is merged, split "
            "or out of order."),
    "I-b": "An entry without letters is not an entry.",
    "I-e": ("Your answer listed no entry, although the lines of this page were read as part "
            "of the bibliography. Look at the page again: if it shows bibliography entries, "
            "list them; put a line in \"other\" only if it is not part of the bibliography."),
}


def format_image_row(line_id: str, hint: bool, x: int, y: int, text: str) -> str:
    """`L017* | 512 | 64 | [12] A. Author …`: id (+ `*`), left, top, text cut to LINE_CHARS."""
    t = " ".join(text.split())[:LINE_CHARS]
    return f"{line_id}{'*' if hint else ''} | {x} | {y} | {t}"


def build_split_image_messages(page_png: bytes, page_no: int, n_pages: int,
                               rows: list[str], retry: list[str] | None = None) -> list[dict]:
    """System text (static), then the page image and the page's rows. `page_no` is 0-based;
    `retry` = invariant names ("I-p", "I-a", "I-b", "I-e") of a re-ask."""
    text = (f"Page {page_no + 1} of {n_pages}.\n"
            "Bibliography lines of this page (id | x | y | text):\n" + "\n".join(rows))
    if retry:
        text += "\n" + " ".join(RETRY_SENTENCES[r] for r in retry)
    return [{"role": "system", "content": SPLIT_IMAGE_SYSTEM},
            {"role": "user", "content": [image_part(page_png), {"type": "text", "text": text}]}]


def split_image_schema(line_ids: list[str]) -> dict:
    ids = {"type": "string", "enum": list(dict.fromkeys(line_ids))}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["entries", "other", "first_continues"],
        "properties": {
            "entries": {"type": "array", "items": {"type": "array", "items": ids}},
            "other": {"type": "array", "items": ids},
            "first_continues": {"type": "boolean"},
        },
    }


def split_image_max_tokens(n_rows: int) -> int:
    return 300 + 8 * n_rows


# ---------------------------------------------------------------- field call

FIELDS_SYSTEM = """\
You extract the fields of bibliography entries of a scientific document.
Each entry is given as [id] followed by its exact text.

Rules:
1. Extract, do not correct or complete. Copy every value verbatim as a substring of the
   entry text: same spelling, same abbreviations, same punctuation inside the value.
2. authors: one string per author, in the given order, exactly as written (for example
   "J. Doe" or "Doe, J."); do not include "and", "et al." or separators.
3. title: the title of the cited work. venue: the journal, conference, book, publisher
   or archive it appeared in. year, volume, pages: as written.
4. Use null (or an empty author list) when a field is absent. Never invent a value.
5. Answer once for every given id.

Output: a JSON array with one object per entry. Invented example:
[{"id":"r1","authors":["J. Doe","K. Roe"],"title":"A study of examples",
"venue":"Journal of Examples","year":"2001","volume":"7","pages":"1-9"}]"""


def build_fields_messages(entries: list[tuple[str, str]]) -> list[dict]:
    """`entries` = (entry id such as "r1", raw text)."""
    body = "Entries:\n" + "\n".join(f"[{i}] {' '.join(raw.split())}" for i, raw in entries)
    return [{"role": "system", "content": FIELDS_SYSTEM},
            {"role": "user", "content": body}]


def fields_schema(ids: list[str]) -> dict:
    s_or_null = {"type": ["string", "null"]}
    return {"type": "array", "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "authors", "title", "venue", "year", "volume", "pages"],
        "properties": {
            "id": {"type": "string", "enum": list(dict.fromkeys(ids))},
            "authors": {"type": "array", "items": {"type": "string"}},
            "title": s_or_null,
            "venue": s_or_null,
            "year": s_or_null,
            "volume": s_or_null,
            "pages": s_or_null,
        },
    }}


def fields_max_tokens(n: int, total_chars: int) -> int:
    return min(6000, 200 + 120 * n + total_chars // 2)
