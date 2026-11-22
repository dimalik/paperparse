"""Run-in heads (PKG-58, DESIGN §21 as amended): the title extent is a text-layer fact.

The VLM only says *whether* a block begins with a run-in head (`runin` flag) and may give
its level; it never supplies the title text or its length. The title is the block's
**leading style run**: its spans in reading order from the first text span up to (not
including) the first text span whose signature differs. Signature = (font name without
its subset prefix, bold, italic); the size is not compared. Spans with `math_font`,
`superscript` or `subscript` and whitespace-only spans are not text spans: they never end
the run and belong to it when the run continues after them. The run may continue over a
line break.

- The run ends inside the block -> title span = the run.
- The run is the whole block -> title span = the whole block only when the block is one
  visual line (all its text-layer lines on one baseline: a head the segmenter cut from
  its line); otherwise there is no title span (the caller reports
  `runin_no_style_boundary`).

The span excludes leading / trailing whitespace and one trailing "." or ":". No
punctuation, length or word-count rule decides anything here.

PKG-67 (`page_layout.runin_extent: vlm`): the VLM may state the head as printed in its own
request; `ground_head` accepts it only as a prefix of the block's text-layer text and
returns where it ends, with the same edge treatment as the style run (amendment 8d: one
title convention for both extents). The style run above stays the fallback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from paperparse.context import ParseContext, block_char_sources
from paperparse.layout.columns import line_size
from paperparse.model import Block
from paperparse.pdf.atoms import Span
from paperparse.textnorm import squash

__all__ = ["TitleSpan", "font_family", "signature", "is_text_span", "one_visual_line",
           "title_span", "ground_head", "grounded_span", "split_runin_title",
           "ENUM_PAREN_RE"]

_SUBSET_RE = re.compile(r"^[A-Z]{6}\+")
# an enumerator closed by a parenthesis: "1)", "a)", "A)" (decision 4; a split of a
# derived string, not a heading detector)
ENUM_PAREN_RE = re.compile(r"^(\d+|[A-Za-z])\)\s+(.*)$", re.S)


@dataclass(frozen=True)
class TitleSpan:
    start: int
    end: int
    has_script: bool       # the span holds a math / superscript / subscript span
    whole_block: bool      # the run covered the whole (one-visual-line) block


def font_family(name: str) -> str:
    """Font name without its subset prefix ("ABCDEF+Times-Bold" -> "Times-Bold")."""
    return _SUBSET_RE.sub("", name)


def signature(sp: Span) -> tuple[str, bool, bool]:
    return (font_family(sp.font), bool(sp.bold), bool(sp.italic))


def _script(sp: Span) -> bool:
    return bool(sp.math_font or sp.superscript or sp.subscript)


def is_text_span(sp: Span) -> bool:
    return not _script(sp) and bool(sp.text.strip())


def one_visual_line(ctx: ParseContext, block: Block) -> bool:
    """All text-layer lines of `block` on one baseline (tolerance
    `layout.row_baseline_tol` x font size, the segmenter's row rule)."""
    lines = [ctx.line(lid) for lid in block.line_ids]
    if not lines:
        return False
    tol = ctx.config.layout.row_baseline_tol
    ref = lines[0]
    return all(abs(ln.baseline_y - ref.baseline_y)
               <= tol * max(line_size(ln), line_size(ref), 1.0) for ln in lines[1:])


def _title_end(text: str, s: int, e: int) -> int:
    """The end of a title span `[s, e)` after the edge treatment both extents share:
    trailing white space and **one** trailing "." or ":" (with the white space before
    it) are excluded."""
    while e > s and text[e - 1].isspace():
        e -= 1
    if e > s and text[e - 1] in ".:":
        e -= 1
        while e > s and text[e - 1].isspace():
            e -= 1
    return e


def title_span(ctx: ParseContext, block: Block) -> TitleSpan | None:
    """The leading style run of `block` as offsets into `block.text`, or None."""
    text = block.text
    try:
        srcs = block_char_sources(ctx, block)
    except (ValueError, KeyError):
        return None
    ref: tuple[str, bool, bool] | None = None
    end: int | None = None
    for i, src in enumerate(srcs):
        if src is None:
            continue
        sp = src[2]
        if not is_text_span(sp) or text[i].isspace():
            continue
        sig = signature(sp)
        if ref is None:
            ref = sig
        elif sig != ref:
            end = i
            break
    if ref is None:
        return None
    whole = end is None
    if whole:
        if not one_visual_line(ctx, block):
            return None
        end = len(text)
    s = 0
    while s < end and text[s].isspace():
        s += 1
    e = _title_end(text, s, end)
    if e <= s:
        return None
    has_script = any(src is not None and _script(src[2]) for src in srcs[s:e])
    return TitleSpan(s, e, has_script, whole)


# PKG-67 grounding: characters that may close a head (besides white space)
_HEAD_PUNCT = frozenset(".:;,-\u2013\u2014")


def _is_p(ch: str) -> bool:
    return ch.isspace() or ch in _HEAD_PUNCT


def _rstrip_p(s: str) -> str:
    e = len(s)
    while e and _is_p(s[e - 1]):
        e -= 1
    return s[:e]


def _ground_end(text: str, head: str) -> int | None:
    """End of the grounded head in `text` before the title edge treatment, or None."""
    h = _rstrip_p(squash(head))
    if not h:
        return None
    end: int | None = None
    for e in range(1, len(text) + 1):
        s = _rstrip_p(squash(text[:e]))
        if s == h:
            end = e
            break
        if len(s) > len(h) + 8:  # search bound: the stripped squash only grows
            break
    if end is None:
        return None
    e = end
    while e < len(text) and _is_p(text[e]):
        e += 1
    while e > 0 and text[e - 1].isspace():
        e -= 1
    return e


def ground_head(text: str, head: str) -> tuple[int, int] | None:
    """Offsets `[0, e)` of the VLM `head` in `text`, or None (PKG-67 item 3 as amended
    by 8d; pure).

    h = squash(head) without trailing white space / `. : ; , - – —`; the shortest prefix
    of `text` whose squash (same trailing strip) equals h; then e advances over those
    characters where they follow in `text` and steps back over trailing white space.
    The span then gets the edge treatment of a style span (`_title_end`: trailing white
    space and one trailing `.` or `:` excluded). The head string only locates the end;
    the span's characters are the text layer's."""
    e = _ground_end(text, head)
    if e is None:
        return None
    e = _title_end(text, 0, e)
    return (0, e) if e > 0 else None


def grounded_span(ctx: ParseContext, block: Block, head: str) -> TitleSpan | None:
    """`ground_head` as a TitleSpan (`has_script` as in `title_span`; `whole_block` when
    only white space follows the grounded extent before its edge treatment)."""
    g = ground_head(block.text, head)
    if g is None:
        return None
    s, e = g
    # whole block: decided on the extent before the edge treatment, as in `title_span`
    whole = not block.text[_ground_end(block.text, head):].strip()
    try:
        srcs = block_char_sources(ctx, block)
    except (ValueError, KeyError):
        srcs = []
    has_script = any(src is not None and _script(src[2]) for src in srcs[s:e])
    return TitleSpan(s, e, has_script, whole)


def split_runin_title(text: str, split_heading) -> tuple[str | None, str]:
    """(number, title) of a run-in title: an enumerator closed by a parenthesis is a
    number; otherwise `split_heading` (the own-line split, unchanged)."""
    t = " ".join(text.split())
    m = ENUM_PAREN_RE.match(t)
    if m is not None:
        return m.group(1) + ")", m.group(2).strip()
    return split_heading(t)
