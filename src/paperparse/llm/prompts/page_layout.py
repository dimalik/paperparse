"""Prompt for the per-page VLM layout pass (DESIGN §21).

The VLM sees the page image and one line per text-layer block (short page-local id,
exact normalized box, column, size, optional rule guess and hints, a short head/tail of
the canonical text). It answers with ids only: roles, reading order, continuation flags
and floats. It never supplies document text (P1–P3, P8).

Variants (`page_layout.variant`):
  * ``prior=role+order`` — rule guesses shown, blocks listed in the rule reading order;
  * ``prior=none`` — no guesses, blocks listed top-to-bottom then left-to-right.
Outputs (`page_layout.output`): ``per_block`` (default) and ``split`` (§21).
The effective prompt version is ``f"{VERSION}+{variant}+{output}"``, plus ``+runin`` when
`page_layout.runin` is on (PKG-58: the VLM flags blocks that begin with a run-in head;
the title itself is cut from the text layer, never taken from the answer).

Any example in this module is invented; nothing is taken from a benchmark paper (§28).
"""

from __future__ import annotations

from typing import get_args

from paperparse.geometry import to_norm1000
from paperparse.llm.client import image_part
from paperparse.model import Block, Role

__all__ = [
    "VERSION", "VARIANTS", "OUTPUTS", "ROLES", "FLOAT_KINDS", "SYSTEM_PER_BLOCK",
    "SYSTEM_SPLIT", "SYSTEM_PER_BLOCK_RUNIN", "SYSTEM_SPLIT_RUNIN", "system_prompt",
    "prompt_version", "check_variant", "short_id", "text_excerpt",
    "size_token", "format_block_line", "build_messages", "schema", "max_tokens",
]

VERSION = "page_layout/v2"
VARIANTS = ("prior=role+order", "prior=none")
OUTPUTS = ("per_block", "split")
ROLES: list[str] = [r for r in get_args(Role) if r != "unknown"]
FLOAT_KINDS = ["figure", "table", "algorithm"]
_DEFAULT_SIZE_TOL = 0.3  # mirror of LayoutConfig.body_size_tol (callers pass the knob)


def check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown page_layout variant {variant!r}; expected one of {VARIANTS}")
    return variant


def _check_output(output: str) -> str:
    if output not in OUTPUTS:
        raise ValueError(f"unknown page_layout output {output!r}; expected one of {OUTPUTS}")
    return output


def prompt_version(variant: str, output: str, runin: bool = False) -> str:
    pv = f"{VERSION}+{check_variant(variant)}+{_check_output(output)}"
    return pv + "+runin" if runin else pv


# ---------------------------------------------------------------- system prompts

_GLOSSARY = """\
Roles:
- title: the document title.
- author_info: author names, affiliations, addresses, e-mails, author marks; every piece of
  an author block or author grid.
- abstract: the text of the abstract (a separate "Abstract" label line is a heading).
- heading: a section or subsection heading on its own line; level 1 = section,
  2 = subsection, 3 = sub-subsection, 4 = paragraph-level heading.
- paragraph: running body text.
- list_item: one item of a bulleted or numbered list.
- equation: displayed mathematics set apart from the text, including its equation number.
- algorithm: the lines of an algorithm or pseudo-code box.
- code: a source-code listing.
- reference_entry: one entry of the bibliography.
- figure_caption / table_caption: the caption of a figure / table (often starts with
  "Figure n" / "Table n").
- table_body: any text inside a table (cells, column and row headers, table notes).
- figure_text: any text that is part of a figure, plot or diagram (axis labels, legends,
  labels inside drawings, panel letters).
- footnote: a note at the bottom of a page or column, usually introduced by a mark
  (number or symbol), including notes attached to author names.
- page_header / page_footer: running text repeated in the top / bottom margin.
- page_number: the page number.
- watermark: stamps and identifiers printed in the margins, often rotated.
- other: text in the reading flow that fits no other role."""

_RULES = """\
Rules:
1. Use only the block ids given in the list. List every id exactly once.
2. Never transcribe, correct or rewrite text: you only refer to blocks by id. The quoted
   text in the list is a short excerpt to help you find the block in the image.
3. The guesses in the list (role and confidence) come from simple rules and may be wrong
   or missing ("?"); decide from the image. Boxes are exact positions on the page,
   normalized to 0-1000 (x0,y0,x1,y1); col = column number within its band, counted from
   the left starting at 1 (absent for blocks that span the columns); size = font size
   relative to the body text (S smaller, M body size, L larger); hints: "math" = many
   mathematical symbols, "sup-start" = starts with a superscript mark.
4. Reading order: put the flow blocks (title, author_info, abstract, heading, paragraph,
   list_item, equation, algorithm, code, reference_entry, other) in the order a person
   reads them: finish a column before starting the next; a block spanning the columns
   separates the columns above it from the columns below it; a boxed float such as an
   algorithm goes right after the paragraph it interrupts.
5. Captions, table text, text inside figures, footnotes, headers, footers, page numbers
   and watermarks are listed with their role too, but they are not part of the reading
   order; their position in the list does not matter.
6. Floats: describe every figure, table and algorithm box on the page: its kind, the ids
   of its caption blocks, and in content_ids the ids of the blocks whose text lies inside
   it (figure text, table text, algorithm lines). Lists may be empty. bbox_2d is an
   optional rough box of the whole float (0-1000)."""

_CONT = """\
Continuation (cont: true) on a block B means: B continues the same logical unit as the
nearest earlier block in your list that has the same role (when B is the first block of
its role on the page: the last block of that role on the previous page). Use it for:
- a paragraph that continues across a column or page break;
- a paragraph that was cut into several blocks, including a bold run-in head that was
  separated from its paragraph: give both role paragraph, and cont to the later piece;
- the pieces of one displayed equation, including a separate equation-number block;
- the lines of one algorithm box;
- a reference entry, footnote or caption that was cut into several blocks.
Otherwise leave cont out.

The block list comes from an automatic splitter that makes these known mistakes; repair
them with roles and cont, never by inventing ids:
- a full-width table read as two text columns: give all its blocks role table_body and
  list them in the table float's content_ids;
- a bold run-in head split from its paragraph: paragraph + cont (see above);
- an author block split into many small pieces by column lanes: all author_info;
- an algorithm box or a multi-line displayed equation split into many blocks: the same
  role for all pieces + cont, plus an algorithm float for an algorithm box;
- text inside a figure listed as separate blocks: figure_text, listed in the figure
  float's content_ids;
- stray one- or two-character fragments of mathematics: the role of the unit they belong
  to (usually equation or paragraph) + cont."""

_EXAMPLE_PER_BLOCK = """\
Output: a JSON object. Invented example:
{"blocks":[{"id":"b000","role":"heading","level":1},
 {"id":"b001","role":"paragraph"},
 {"id":"b004","role":"figure_caption"},
 {"id":"b002","role":"paragraph","cont":true},
 {"id":"b003","role":"figure_text"}],
 "floats":[{"kind":"figure","label":"Figure 2","caption_ids":["b004"],
 "content_ids":["b003"],"panels":["a","b"],"bbox_2d":[80,300,920,610]}]}
"blocks" holds every id once; the order of the flow blocks in it is the reading order.
level only for headings; cont only when true."""

_EXAMPLE_SPLIT = """\
Output: a JSON object. Invented example:
{"order":["b000","b001","b002"],
 "roles":[{"id":"b000","role":"heading","level":1},{"id":"b004","role":"figure_caption"},
 {"id":"b003","role":"figure_text"}],
 "cont":["b002"],
 "floats":[{"kind":"figure","label":"Figure 2","caption_ids":["b004"],
 "content_ids":["b003"],"panels":["a","b"],"bbox_2d":[80,300,920,610]}]}
"order" = the flow blocks in reading order. "roles" = every block whose role is not
paragraph (a block absent from "roles" is a paragraph). "cont" = the ids with cont: true.
Every id must appear in "order" or in "roles" (or both)."""

_INTRO = """\
You analyse the layout of one page of a scientific document. You get the page image and
the list of text blocks found in its text layer. For every block decide its role, put
the flow blocks in reading order, mark continuations, and describe the floats."""

SYSTEM_PER_BLOCK = "\n\n".join([_INTRO, _GLOSSARY, _RULES, _CONT, _EXAMPLE_PER_BLOCK])
SYSTEM_SPLIT = "\n\n".join([_INTRO, _GLOSSARY, _RULES, _CONT, _EXAMPLE_SPLIT])


# ---------------------------------------------------------------- run-in variant (PKG-58)

def _sub(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


_GLOSSARY_RUNIN = _sub(
    _GLOSSARY,
    "- heading: a section or subsection heading on its own line; level 1 = section,\n"
    "  2 = subsection, 3 = sub-subsection, 4 = paragraph-level heading.",
    "- heading: a section or subsection heading that stands on its own line or lines;\n"
    "  level 1 = section, 2 = subsection, 3 = sub-subsection, 4 = paragraph-level heading.")

_RUNIN = """\
Run-in heads (runin: true): set runin on a block that begins with a short title in a
different typeface (for example bold or italic) - with or without a number or an
enumerator such as "2.3" or "b)" - on the same line as the first sentence of its text,
and on a block that consists only of such a title cut from its paragraph. Such a block
has role paragraph or list_item, never heading. Give level when the nesting is visible
(2 = subsection, 3 = sub-subsection, 4 = paragraph-level). A heading that stands on its
own line is a heading, not runin."""

_CONT_RUNIN = _sub(
    _sub(_CONT,
         "- a paragraph that was cut into several blocks, including a bold run-in head that was\n"
         "  separated from its paragraph: give both role paragraph, and cont to the later piece;",
         "- a paragraph that was cut into several blocks, including a bold run-in head that was\n"
         "  separated from its paragraph: give both role paragraph, cont to the later piece, and\n"
         "  runin to the piece that holds the head;"),
    "- a bold run-in head split from its paragraph: paragraph + cont (see above);",
    "- a bold run-in head split from its paragraph: paragraph + cont, and runin on the piece\n"
    "  that holds the head (see above);")

_EXAMPLE_PER_BLOCK_RUNIN = """\
Output: a JSON object. Invented example:
{"blocks":[{"id":"b000","role":"heading","level":1},
 {"id":"b001","role":"paragraph"},
 {"id":"b004","role":"figure_caption"},
 {"id":"b002","role":"paragraph","cont":true},
 {"id":"b005","role":"paragraph","runin":true,"level":3},
 {"id":"b003","role":"figure_text"}],
 "floats":[{"kind":"figure","label":"Figure 2","caption_ids":["b004"],
 "content_ids":["b003"],"panels":["a","b"],"bbox_2d":[80,300,920,610]}]}
"blocks" holds every id once; the order of the flow blocks in it is the reading order.
level only for headings and runin blocks; cont and runin only when true."""

_EXAMPLE_SPLIT_RUNIN = """\
Output: a JSON object. Invented example:
{"order":["b000","b001","b002","b005"],
 "roles":[{"id":"b000","role":"heading","level":1},{"id":"b004","role":"figure_caption"},
 {"id":"b005","role":"paragraph","level":3},{"id":"b003","role":"figure_text"}],
 "cont":["b002"],
 "runin":["b005"],
 "floats":[{"kind":"figure","label":"Figure 2","caption_ids":["b004"],
 "content_ids":["b003"],"panels":["a","b"],"bbox_2d":[80,300,920,610]}]}
"order" = the flow blocks in reading order. "roles" = every block whose role is not
paragraph (a block absent from "roles" is a paragraph), and a runin block with its level.
"cont" = the ids with cont: true. "runin" = the ids with runin: true.
Every id must appear in "order" or in "roles" (or both)."""

SYSTEM_PER_BLOCK_RUNIN = "\n\n".join(
    [_INTRO, _GLOSSARY_RUNIN, _RULES, _CONT_RUNIN, _RUNIN, _EXAMPLE_PER_BLOCK_RUNIN])
SYSTEM_SPLIT_RUNIN = "\n\n".join(
    [_INTRO, _GLOSSARY_RUNIN, _RULES, _CONT_RUNIN, _RUNIN, _EXAMPLE_SPLIT_RUNIN])


def system_prompt(output: str, runin: bool = False) -> str:
    per_block = _check_output(output) == "per_block"
    if runin:
        return SYSTEM_PER_BLOCK_RUNIN if per_block else SYSTEM_SPLIT_RUNIN
    return SYSTEM_PER_BLOCK if per_block else SYSTEM_SPLIT


# ---------------------------------------------------------------- block lines

def short_id(block_id: str) -> str:
    """Page-local id: "p003-b012" -> "b012"."""
    return block_id.rsplit("-", 1)[-1]


def text_excerpt(text: str, head: int, tail: int) -> str:
    """First `head` + " … " + last `tail` chars (the whole text when it is short)."""
    t = " ".join(text.split())
    if len(t) <= head + tail + 3:
        return t
    return t[:head].rstrip() + " … " + (t[-tail:].lstrip() if tail > 0 else "")


def size_token(size: float, body_size: float, tol: float = _DEFAULT_SIZE_TOL) -> str:
    if abs(size - body_size) <= tol:
        return "M"
    return "S" if size < body_size else "L"


def format_block_line(block: Block, page_w: float, page_h: float, body_size: float,
                      hints: list[str], with_guess: bool, *, head_chars: int = 70,
                      tail_chars: int = 40, size_tol: float = _DEFAULT_SIZE_TOL,
                      n_cols: int | None = None) -> str:
    """`b012 | x0,y0,x1,y1 | col=1 | size=M bold | guess=paragraph(0.5) | math | "…"`.

    `col` is omitted for blocks without a column and, when `n_cols` (the number of
    columns of the block's zone) is given, for blocks of a single-column zone.
    """
    box = ",".join(str(v) for v in to_norm1000(block.bbox, page_w, page_h))
    parts = [short_id(block.id), box]
    if block.column is not None and (n_cols is None or n_cols >= 2):
        parts.append(f"col={block.column + 1}")
    size = "size=" + size_token(block.font.size, body_size, size_tol)
    if block.font.bold:
        size += " bold"
    parts.append(size)
    if with_guess:
        if block.role == "unknown" or block.role_conf is None:
            parts.append("guess=?")
        else:
            parts.append(f"guess={block.role}({block.role_conf:g})")
    if hints:
        parts.append(" ".join(hints))
    parts.append('"' + text_excerpt(block.text, head_chars, tail_chars) + '"')
    return " | ".join(parts)


# ---------------------------------------------------------------- messages / schema

def build_messages(page_png: bytes, page_no: int, n_pages: int, lines: list[str],
                   output: str, *, variant: str = "prior=role+order",
                   part: tuple[int, int] | None = None, runin: bool = False) -> list[dict]:
    """System text (static), then the page image and the block list. `page_no` is 0-based."""
    system = system_prompt(output, runin)
    if check_variant(variant) == "prior=none":
        listing = "Blocks (top to bottom, then left to right; no guesses):"
    else:
        listing = "Blocks (in a guessed reading order, with guessed roles):"
    head = f"Page {page_no + 1} of {n_pages}."
    if part is not None and part[1] > 1:
        head += (f" The page has too many blocks for one answer: this is part {part[0]} of "
                 f"{part[1]}. Answer for the listed blocks only.")
    text = head + "\n" + listing + "\n" + "\n".join(lines)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": [image_part(page_png), {"type": "text", "text": text}]},
    ]


def _float_schema(id_enum: dict) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["kind", "caption_ids", "content_ids"],
        "properties": {
            "kind": {"type": "string", "enum": FLOAT_KINDS},
            "label": {"type": "string"},
            "caption_ids": {"type": "array", "items": id_enum},
            "content_ids": {"type": "array", "items": id_enum},
            "panels": {"type": "array", "items": {"type": "string"}},
            "bbox_2d": {"type": "array", "items": {"type": "integer"},
                        "minItems": 4, "maxItems": 4},
        },
    }


def schema(block_ids: list[str], output: str, runin: bool = False) -> dict:
    """JSON schema of the answer; ids are an enum of `block_ids` (short ids). With
    `runin`, a block may carry `"runin": true` (per_block) / the answer may hold a
    `"runin"` id list (split)."""
    ids = list(dict.fromkeys(block_ids))
    id_enum = {"type": "string", "enum": ids}
    role = {"type": "string", "enum": ROLES}
    level = {"type": "integer", "enum": [1, 2, 3, 4]}
    floats = {"type": "array", "items": _float_schema(id_enum)}
    out = _schema(id_enum, role, level, floats, output)
    if runin:
        if output == "per_block":
            out["properties"]["blocks"]["items"]["properties"]["runin"] = {
                "type": "boolean", "enum": [True]}
        else:
            props = out["properties"]
            out["properties"] = {k: props[k] for k in ("order", "roles", "cont")}
            out["properties"]["runin"] = {"type": "array", "items": id_enum}
            out["properties"]["floats"] = props["floats"]
    return out


def _schema(id_enum: dict, role: dict, level: dict, floats: dict, output: str) -> dict:
    if _check_output(output) == "per_block":
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["blocks", "floats"],
            "properties": {
                "blocks": {"type": "array", "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "role"],
                    "properties": {"id": id_enum, "role": role, "level": level,
                                   "cont": {"type": "boolean", "enum": [True]}},
                }},
                "floats": floats,
            },
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["order", "roles", "cont", "floats"],
        "properties": {
            "order": {"type": "array", "items": id_enum},
            "roles": {"type": "array", "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "role"],
                "properties": {"id": id_enum, "role": role, "level": level},
            }},
            "cont": {"type": "array", "items": id_enum},
            "floats": floats,
        },
    }


def max_tokens(n_blocks: int, output: str, base: int = 800, per_block: int = 24) -> int:
    per = per_block if _check_output(output) == "per_block" else per_block // 2
    return base + per * n_blocks
