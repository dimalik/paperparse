"""Prompt for the metadata author call (DESIGN §11.1 as amended, §24; PKG-26).

One multimodal call per paper: a crop of the title/author area of the first page (when
enabled) plus the text of the author-area blocks with their ids -> one object per author
(name, marks, affiliations, email). Every string the model returns is only a proposal;
the stage grounds it in the listed block texts and stores the source slice (P8).

The prompt is generic; the example is invented (§28.8).
"""

from __future__ import annotations

from paperparse.llm.client import image_part

__all__ = ["VERSION", "SYSTEM", "build_messages", "schema", "max_tokens"]

VERSION = "metadata/v2"

SYSTEM = """\
You read the author area at the top of the first page of a scientific document.
The image shows the top of that page (title and author area). The listed lines are the
author-area text blocks of that page, each with its id; lines marked "footnote" are
footnotes of the first page, which may hold affiliations or e-mail addresses.

Return one object per author, in reading order (the order in which the names appear on
the page). Each object has:
- "name": the author's name, copied character for character from the listed lines,
  without any superscript marks or punctuation attached to it.
- "marks": the superscript symbols or digits attached to that name (for example "1",
  "2", "*", "†"), each as written; an empty list when there are none.
- "affiliations": the affiliation lines (institution, department, address) that apply to
  this author, each copied verbatim from the listed lines. Use the layout in the image
  (authors set in columns above their affiliations) and the marks (a mark before an
  affiliation line links it to the authors carrying that mark). An empty list when none
  applies.
- "email": the author's e-mail address exactly as written in the listed lines, or null
  when none can be attributed to this author. If addresses are written as a group such as
  {alice,bob}@example.org, give the address of this author (alice@example.org).

Rules:
1. Copy every string verbatim from the listed lines: never translate, abbreviate, fix
   spelling or change capitalization. Use the image only to decide which strings belong
   together.
2. List only people who are authors of the document; never invent an author.
3. Do not put marks, commas or "and" into the name.

Output: a JSON object. Invented example:
{"authors":[{"name":"Mara Quill","marks":["1"],"affiliations":["Institute of Examples, \
Sampletown"],"email":"mquill@example.edu"},{"name":"Tom Ferro","marks":["2"],\
"affiliations":["Example Labs"],"email":null}]}"""


def build_messages(crop_png: bytes | None, lines: list[tuple[str, str]]) -> list[dict]:
    """System text, then (optionally) the crop and the listed lines.

    `lines` holds ``(label, text)`` pairs; the label is a block id for an author-area
    block or ``"footnote <block id>"`` for a first-page footnote, and is rendered as
    ``[<label>] text``.
    """
    listing = "\n".join(f"[{label}] {' '.join(text.split())}" for label, text in lines)
    text = ("Author-area lines:\n" + listing
            + "\n\nList the authors with their marks, affiliations and e-mail addresses.")
    content: list[dict] = []
    if crop_png is not None:
        content.append(image_part(crop_png))
    content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]


def schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["authors"],
        "properties": {
            "authors": {"type": "array", "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "marks", "affiliations", "email"],
                "properties": {
                    "name": {"type": "string"},
                    "marks": {"type": "array", "items": {"type": "string"}},
                    "affiliations": {"type": "array", "items": {"type": "string"}},
                    "email": {"type": ["string", "null"]},
                },
            }},
        },
    }


max_tokens = 2000
