"""Prompt for the equations stage (DESIGN §23.3, P8).

One call per display equation: a crop of the equation's text-layer blocks is transcribed
to LaTeX. This is the one place where model-generated characters are stored on purpose;
the stage validates them loosely against the text-layer glyphs and labels them
(`Equation.latex_source = "vlm"`, `validated`). Any example here is invented, never taken
from a benchmark paper (§28.8).
"""

from __future__ import annotations

from paperparse.llm.client import image_part

__all__ = ["VERSION", "SYSTEM", "RETRY_NOTE", "build_messages", "schema", "max_tokens",
           "ROWS_VERSION", "ROWS_SYSTEM", "rows_max_tokens", "build_rows_messages",
           "rows_schema"]

VERSION = "equations/v2"

max_tokens = 800

SYSTEM = """\
You transcribe one display equation from a scientific document into LaTeX.
The image is a crop of the page around the equation; it may show bits of neighbouring
text at its edges, which you ignore.

Rules:
1. Transcribe exactly what is shown, symbol by symbol, sub- and superscripts included.
   Do not simplify, complete, correct or rename anything.
2. Leave out the equation number (such as "(4)" or "(B.2)" at the right margin).
3. Give only the formula: no surrounding $, $$, \\[ \\] and no equation environment.
   For several aligned lines use \\begin{aligned} ... \\end{aligned} with \\\\ between
   the lines.
4. Write words set in upright text (function or operator names) with \\mathrm{...} or
   \\text{...}.

Output: a JSON object. Invented example:
{"latex": "g(y) = \\\\sum_{j=1}^{m} \\\\beta_j \\\\, y^{j}"}"""

RETRY_NOTE = ("A previous transcription of this image did not match the symbols in it. "
              "Look again and transcribe every symbol exactly as shown.")


def build_messages(crop_png: bytes, *, retry: bool = False) -> list[dict]:
    """System text (static), then the crop and the instruction.

    `retry=True` (the stage's second attempt) adds a generic note so that a re-ask at
    temperature 0 is not a byte-identical repeat of the first request.
    """
    text = "Transcribe this display equation to LaTeX."
    if retry:
        text = RETRY_NOTE + "\n" + text
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [image_part(crop_png), {"type": "text", "text": text}]},
    ]


def schema() -> dict:
    return {
        "type": "object",
        "properties": {"latex": {"type": "string"}},
        "required": ["latex"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------- rows (PKG-66)
# `equations.number_rows`: a display whose text layer ends two or more lines with an
# equation-number token is read row by row; the stage confirms every returned number
# against those tokens (DESIGN §8.3).

ROWS_VERSION = "equations-rows/v1"

rows_max_tokens = 2 * max_tokens

ROWS_SYSTEM = """\
You read one displayed equation from a scientific document row by row.
The image is a crop of the page around the display; it may show bits of neighbouring
paragraphs at its edges, which you ignore.

Rules:
1. Give one entry per printed row of the displayed equation, from top to bottom.
2. "latex": the row as LaTeX, symbol by symbol as shown, without its equation number and
   without any environment or math delimiters ($, \\[ \\], aligned, align).
   Do not simplify, complete or correct anything.
3. "number": the equation number printed at the margin of that row (such as "(4)",
   "(2b)" or "(B.2)"), exactly as printed; null when the row has no number.
   A single number centred beside several rows belongs to the last of those rows.

Output: a JSON object. Invented example (three rows, two of them numbered):
{"rows": [{"latex": "u_t = \\\\kappa \\\\, u_{xx}", "number": null},
          {"latex": "\\\\qquad + \\\\gamma \\\\, u", "number": "(7a)"},
          {"latex": "u(0, x) = u_0(x)", "number": "(7b)"}]}"""


def build_rows_messages(crop_png: bytes, *, retry: bool = False) -> list[dict]:
    """System text (static), then the crop and the instruction (retry note as in
    `build_messages`)."""
    text = "Read the rows of this displayed equation."
    if retry:
        text = RETRY_NOTE + "\n" + text
    return [
        {"role": "system", "content": ROWS_SYSTEM},
        {"role": "user", "content": [image_part(crop_png), {"type": "text", "text": text}]},
    ]


def rows_schema() -> dict:
    return {
        "type": "object",
        "properties": {"rows": {"type": "array", "items": {
            "type": "object",
            "properties": {"latex": {"type": "string"},
                           "number": {"type": ["string", "null"]}},
            "required": ["latex", "number"],
            "additionalProperties": False}}},
        "required": ["rows"],
        "additionalProperties": False,
    }
