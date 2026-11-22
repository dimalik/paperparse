"""Prompts for the second focused VLM pass (DESIGN §22, §32.2).

Two calls, both answering with block ids only (never text, P1–P3, P8):
  * order check — the page image, the flow blocks (id, exact normalized box, a short
    text head) and two candidate reading orders ("A", "B") -> ``{"order": [ids]}``;
  * role check — a crop of the page around uncertain blocks, every block intersecting
    the crop (id, box relative to the crop, text head, target mark) -> roles (+ level,
    ``cont``) for the target ids only. The caption adjudication (PKG-128) is the same
    request with one added sentence (``CAPTION_QUESTION``, version ``CAPTION_VERSION``).

Prompts are generic; any example is invented, nothing is taken from a benchmark paper
(§28.8).
"""

from __future__ import annotations

from paperparse.llm.client import image_part
from paperparse.llm.prompts.page_layout import ROLES

__all__ = [
    "VERSION", "HEAD_CHARS", "SYSTEM_ORDER", "SYSTEM_ROLE", "head", "format_order_line",
    "format_role_line", "build_order_messages", "order_schema", "order_max_tokens",
    "build_role_messages", "role_schema", "role_max_tokens", "CAPTION_VERSION",
    "CAPTION_QUESTION",
]

VERSION = "second_pass/v1"
# PKG-128: the effective version of a role-check request that adjudicates rule captions
# (the messages of VERSION plus CAPTION_QUESTION); every other request keeps VERSION.
CAPTION_VERSION = VERSION + "+caption"
HEAD_CHARS = 50  # characters of canonical text shown per block (§22: "first 50 characters")

Box = tuple[int, int, int, int]


def head(text: str, n: int = HEAD_CHARS) -> str:
    """First `n` characters of `text` with whitespace collapsed."""
    t = " ".join(text.split())
    return t if len(t) <= n else t[:n].rstrip() + " …"


# ---------------------------------------------------------------- order check

SYSTEM_ORDER = """\
You check the reading order of the running text on one page of a scientific document.
You get the page image, the list of the page's flow blocks (body text, headings,
equations, list items and similar; captions, figure text, tables, footnotes, headers and
footers are not listed), and two candidate reading orders, A and B, that disagree.

Rules:
1. Use only the given block ids and list every one of them exactly once.
2. Never transcribe or rewrite text; the quoted text is a short excerpt to help you find
   the block in the image. Boxes are exact positions on the page, normalized to 0-1000
   (x0,y0,x1,y1).
3. Answer with the order in which a person reads the page: finish a column before
   starting the next one; a block that spans the columns separates the columns above it
   from the columns below it; a boxed float such as an algorithm goes right after the
   paragraph it interrupts.
4. Look at the image to decide. Answer A or B unchanged when one of them is right;
   otherwise give the correct order.

Output: a JSON object. Invented example: {"order":["b003","b001","b002"]}"""


def format_order_line(sid: str, box: Box, text_head: str) -> str:
    """`b012 | x0,y0,x1,y1 | "head …"`."""
    return f'{sid} | {",".join(str(v) for v in box)} | "{text_head}"'


def build_order_messages(page_png: bytes, blocks: list[tuple[str, Box, str]],
                         order_a: list[str], order_b: list[str]) -> list[dict]:
    """System text (static), then the page image, the flow blocks and both candidates."""
    lines = [format_order_line(i, box, h) for i, box, h in blocks]
    text = ("Flow blocks:\n" + "\n".join(lines)
            + "\n\nCandidate A: " + " ".join(order_a)
            + "\nCandidate B: " + " ".join(order_b)
            + "\n\nGive the reading order of these blocks.")
    return [
        {"role": "system", "content": SYSTEM_ORDER},
        {"role": "user", "content": [image_part(page_png), {"type": "text", "text": text}]},
    ]


def order_schema(ids: list[str]) -> dict:
    ids = list(dict.fromkeys(ids))
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["order"],
        "properties": {"order": {"type": "array",
                                 "items": {"type": "string", "enum": ids}}},
    }


def order_max_tokens(n_ids: int) -> int:
    return 200 + 6 * n_ids


# ---------------------------------------------------------------- role check

_ROLE_GLOSSARY = """\
Roles:
- title, author_info (names, affiliations, e-mails, author marks), abstract.
- heading: a section heading on its own line; level 1 = section, 2 = subsection,
  3 = sub-subsection, 4 = paragraph-level heading.
- paragraph: running body text. list_item: one item of a list.
- equation: displayed mathematics, including its equation number.
- algorithm: lines of an algorithm or pseudo-code box. code: a source-code listing.
- reference_entry: one bibliography entry.
- figure_caption / table_caption: the caption of a figure / table.
- table_body: any text inside a table. figure_text: any text that is part of a figure,
  plot or diagram (axis labels, legends, labels inside drawings, panel letters).
- footnote: a note at the bottom of a page or column, usually introduced by a mark.
- page_header / page_footer: running text in the top / bottom margin. page_number.
- watermark: stamps and identifiers printed in the margins, often rotated.
- other: text in the reading flow that fits no other role."""

SYSTEM_ROLE = """\
You check the roles of a few uncertain text blocks on one page of a scientific
document. You get an image of a region of the page and the list of the text blocks that
lie in that region. Blocks marked "target" are uncertain; the others are listed only as
context.

""" + _ROLE_GLOSSARY + """

Rules:
1. Answer for the target blocks only, each once, using their ids.
2. Never transcribe or rewrite text; the quoted text is a short excerpt to help you find
   the block in the image. Boxes are exact positions in the image, normalized to 0-1000
   (x0,y0,x1,y1); a block cut by the image edge has a box clipped to the edge.
3. Decide from the image. Use "other" only when no other role fits.
4. level only for headings. cont: true means the block continues the same logical unit
   as the nearest earlier block of the same role in reading order (a paragraph cut by
   the splitter or by a column break, the pieces of one equation, the lines of one
   algorithm box, a split caption, reference entry or footnote); otherwise leave it out.

Output: a JSON object. Invented example:
{"blocks":[{"id":"b007","role":"equation","cont":true},
 {"id":"b009","role":"heading","level":2}]}"""


CAPTION_QUESTION = (
    "Each target block begins with a figure or table label: decide whether it is the "
    "caption printed with that figure or table (figure_caption, table_caption) or running "
    "text that only begins by mentioning one (paragraph or another body role).")


def format_role_line(sid: str, box: Box, text_head: str, is_target: bool) -> str:
    """`b012 | x0,y0,x1,y1 | target | "head …"` (`context` for non-targets)."""
    mark = "target" if is_target else "context"
    return f'{sid} | {",".join(str(v) for v in box)} | {mark} | "{text_head}"'


def build_role_messages(crop_png: bytes, blocks: list[tuple[str, Box, str, bool]],
                        targets: list[str], caption: bool = False) -> list[dict]:
    """System text (static), then the crop image, the blocks in it and the target ids.
    `caption` (PKG-128 caption adjudication; version `CAPTION_VERSION`) adds the one
    sentence `CAPTION_QUESTION` before the closing instruction; without it the messages
    are byte-identical to `VERSION`'s."""
    lines = [format_role_line(i, box, h, t) for i, box, h, t in blocks]
    text = ("Blocks in this region:\n" + "\n".join(lines)
            + "\n\nTarget blocks: " + " ".join(targets)
            + ("\n\n" + CAPTION_QUESTION if caption else "")
            + "\n\nGive the role of every target block.")
    return [
        {"role": "system", "content": SYSTEM_ROLE},
        {"role": "user", "content": [image_part(crop_png), {"type": "text", "text": text}]},
    ]


def role_schema(target_ids: list[str]) -> dict:
    ids = list(dict.fromkeys(target_ids))
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["blocks"],
        "properties": {"blocks": {"type": "array", "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "role"],
            "properties": {
                "id": {"type": "string", "enum": ids},
                "role": {"type": "string", "enum": ROLES},
                "level": {"type": "integer", "enum": [1, 2, 3, 4]},
                "cont": {"type": "boolean", "enum": [True]},
            },
        }}},
    }


def role_max_tokens(n_targets: int) -> int:
    return 200 + 16 * n_targets
