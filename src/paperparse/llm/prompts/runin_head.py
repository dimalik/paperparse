"""Prompt for the run-in head request (PKG-67, DESIGN §34; `page_layout.runin_extent: vlm`).

One call per page that holds at least one block whose `runin` flag `page_layout` honours:
the page image `page_layout` used for that page plus one row per such block (its id and
the first characters of its text) -> for each id the run-in title as printed. The string
is only used to locate where the title ends in the block's text-layer text
(`layout.runin.ground_head`); it is never stored (P8).

The prompt is generic; the example is invented (§28.8).
"""

from __future__ import annotations

from paperparse.llm.client import image_part

__all__ = ["VERSION", "ROW_CHARS", "SYSTEM", "row_text", "build_messages", "schema",
           "max_tokens"]

VERSION = "runin_head/v1"
ROW_CHARS = 240  # characters of block text shown per row (cut back to white space)

SYSTEM = """\
You read run-in titles on one page of a scientific document.
You get the page image and a list of text blocks of that page, each with its id and the
beginning of its text. Each listed block begins with a run-in title: a short title at the
start of the block, set off from the sentence that follows it on the same line by its
typeface (for example bold or italic), and often closed by a period or a colon.

For each listed id return "head": the run-in title exactly as printed at the start of
the block, from its first character (including a section number or an enumerator such
as "2.3" or "(a)") to the last character of the title, with its closing punctuation if
one is printed, and without the sentence that follows it. Copy the characters as printed;
use the image to see where the title's typeface ends. Return an empty string when the
block does not begin with such a title.

Output: a JSON object. Invented example: for the block
[b007] 4.2 Sample sizes. We draw ten sets of each kind and ...
the answer is {"heads":[{"id":"b007","head":"4.2 Sample sizes."}]}"""


def row_text(text: str, n: int = ROW_CHARS) -> str:
    """The first `n` characters of `text`, cut back to the last white space when the cut
    falls inside a word, with whitespace collapsed."""
    t = text
    if len(t) > n:
        cut = t[:n]
        if not t[n].isspace():
            k = next((i for i in range(n - 1, 0, -1) if cut[i].isspace()), 0)
            if k > 0:
                cut = cut[:k]
        t = cut
    return " ".join(t.split())


def build_messages(png: bytes, rows: list[tuple[str, str]]) -> list[dict]:
    """System text (static), then the page image and one ``[id] text`` row per block."""
    listing = "\n".join(f"[{sid}] {text}" for sid, text in rows)
    text = ("Blocks that begin with a run-in title:\n" + listing
            + "\n\nGive the run-in title of each listed block as printed.")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [image_part(png), {"type": "text", "text": text}]},
    ]


def schema(ids: list[str]) -> dict:
    ids = list(dict.fromkeys(ids))
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["heads"],
        "properties": {
            "heads": {"type": "array", "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "head"],
                "properties": {
                    "id": {"type": "string", "enum": ids},
                    "head": {"type": "string"},
                },
            }},
        },
    }


def max_tokens(n: int) -> int:
    return 100 + 60 * n
