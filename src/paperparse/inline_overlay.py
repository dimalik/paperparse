"""Inline-math overlay anchored on the text layer (pure functions; PKG-116 port).

Port of PKG-115 D1-D5 with PKG-118 D1' (punctuation pieces), D3' (word-bearing anchor
runs) and D4' (`brackets` class), plus the V2 angle-bracket rule of PKG-116 amendment
10a-1 behind `inline_skeleton.VARIANTS_10A`, plus the reject-only content rules S0-S5 of
amendment 10b (`strict=True`, the default; `strict=False` is the phase-P guard).

Limits of the guard that stay (amendment 10b-4):
- which glyph is a subscript, a superscript or a numerator is the model's reading and is
  not verified (`x2` in the text layer fits `x^2` and `x_2`);
- the order of letters and signs is not checked in a string with `_`, `^` or a 2-D command
  (`\\frac`, ...); only digits and per-cent signs (C3) are ordered there;
- signs outside the ops table (`/`, `!`, `≪`, the kind of a bracket) are not compared;
- font commands are not compared (`\\mathbf` against `\\mathcal`); letter case is.

Inputs are a paperparse Document (ours) and one page's model elements (dicts with "cat" and
"text", the model's own text before cleaning). The output is one record per inline math item
of the model, with its class (accepted or the first reject class that applies), and for the
accepted ones an overlay (block_id, start, end, latex). The text-layer string is never
changed: an overlay only says "this range of our block may be shown as this LaTeX".

`_MATH_SPANS` is the grammar of the proposal record's `text` (inline math as `$...$` or
`\\(...\\)`; display spans give no item), the same expression as the PKG-114 adapter's.

No file path, model name or document-specific content belongs here.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

from paperparse.inline_skeleton import (
    VARIANTS_10A,
    ANGLE_BAR,
    ANGLE_CLOSE,
    ANGLE_OPEN,
    Skel,
    angle_ok,
    braces_balanced,
    skeleton_latex,
    skeleton_text,
    strict_class,
)
from paperparse.model import FLOW_ROLES, Block, Document
from paperparse.textnorm import squash

# inline / display math spans of a proposal text (groups 3 and 4 are inline bodies)
_MATH_SPANS = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$"                 # $$ .. $$
    r"|^[ \t]*\\\[(.+?)\\\][ \t]*$"                 # \[ .. \] on its own line(s) only
    r"|\\\(((?:(?!\\\)).)+?)\\\)"                  # \( .. \) on one line
    r"|(?<![\\$])\$(?=[^\s$])((?:[^$\\\n]|\\.)+?)(?<=[^\s\\])\$(?![\d$])",  # $ .. $ (Pandoc)
    re.S | re.M)

ROLES = (FLOW_ROLES - {"equation"}) | {"figure_caption", "table_caption", "footnote"}
# model element categories that give no items (table, formula, furniture)
NO_ITEM_CATS = frozenset({"table", "formula", "formula_number", "page_header", "page_footer",
                          "page_number", "watermark"})
CLASSES = ("context", "cross_block", "empty", "brackets", "unverifiable", "shape", "skeleton",
           "ops", "charset", "command", "number", "negation", "order", "accepted", "overlap")
_WORD = re.compile(r"\S+")


@dataclass
class Tok:
    tok: str
    block: str | None = None  # ours: block id
    start: int = 0
    end: int = 0
    elem: int = -1  # model: element index


@dataclass
class Item:
    page: int
    elem: int
    pos: int  # number of model word tokens on the page before the item
    latex: str
    cls: str = ""
    block_id: str | None = None
    start: int = -1
    end: int = -1
    r: str = ""
    ctx_before: list[str] = field(default_factory=list)
    ctx_after: list[str] = field(default_factory=list)
    sign_unchecked: int = 0
    cmd_dropped: int = 0
    off: int = -1  # character offset of the span in the element text (diagnostics only)
    note: str = ""  # why `context` (diagnostics only)
    anchor_blocks: list[str] = field(default_factory=list)  # blocks of matched anchor tokens (diagnostics only)


def _is_p(c: str) -> bool:
    return unicodedata.category(c).startswith("P")


def pieces(word: str) -> list[tuple[int, int]]:
    """D1': cut one whitespace word into pieces. Leading characters of Unicode category P are
    pieces of their own, then trailing ones; what remains (if anything) is one piece. Offsets
    are relative to the word, in text order. Category S is never cut off."""
    a, b = 0, len(word)
    lead: list[tuple[int, int]] = []
    trail: list[tuple[int, int]] = []
    while a < b and _is_p(word[a]):
        lead.append((a, a + 1))
        a += 1
    while b > a and _is_p(word[b - 1]):
        trail.append((b - 1, b))
        b -= 1
    return lead + ([(a, b)] if a < b else []) + trail[::-1]


def words(text: str) -> list[tuple[str, int, int]]:
    """D1': whitespace words cut into punctuation pieces, each through squash, with their
    offsets in `text`; empty results dropped."""
    out = []
    for m in _WORD.finditer(text or ""):
        w = m.group()
        for a, b in pieces(w):
            s = squash(w[a:b])
            if s:
                out.append((s, m.start() + a, m.start() + b))
    return out


def word_bearing(tok: str) -> bool:
    """D3': a token with at least one alphanumeric character."""
    return any(c.isalnum() for c in tok)


def anchor_run(model: list[Tok], pos: int, lo: int, hi: int, k: int,
               before: bool) -> tuple[list[int], bool]:
    """D3': the shortest run of model tokens next to the item (inside [lo, hi)) that holds k
    word-bearing tokens. Returns the indices in text order and whether the run went to the
    element's edge with fewer than k word-bearing tokens."""
    idx: list[int] = []
    n = 0
    i = pos - 1 if before else pos
    while (i >= lo if before else i < hi) and n < k:
        idx.append(i)
        n += word_bearing(model[i].tok)
        i += -1 if before else 1
    if before:
        idx.reverse()
    return idx, n < k


def brackets_ok(r: str, variants: bool = VARIANTS_10A) -> bool:
    """D4' `brackets`: Ps adds 1, Pe subtracts 1; never below 0 and ending at 0. With the
    10a-1 variants (V2), angle brackets and bars are taken out of that count and must pass
    `angle_ok` instead."""
    if variants and not angle_ok(r):
        return False
    d = 0
    for c in r:
        if variants and (c in ANGLE_OPEN or c in ANGLE_CLOSE or c in ANGLE_BAR):
            continue
        cat = unicodedata.category(c)
        if cat == "Ps":
            d += 1
        elif cat == "Pe":
            d -= 1
            if d < 0:
                return False
    return d == 0


def ordered_blocks(doc: Document, page: int) -> list[Block]:
    """D1 / D2: our eligible blocks of one page, in `order`, then unordered by block id."""
    bs = [b for b in doc.blocks if b.page == page and b.role in ROLES]
    with_o = sorted((b for b in bs if b.order is not None), key=lambda b: (b.order, b.id))
    without = sorted((b for b in bs if b.order is None), key=lambda b: b.id)
    return with_o + without


def our_tokens(blocks: Iterable[Block]) -> list[Tok]:
    out = []
    for b in blocks:
        for s, a, e in words(b.text):
            out.append(Tok(s, block=b.id, start=a, end=e))
    return out


def model_tokens(elements: list[dict], math_spans: re.Pattern) -> tuple[list[Tok], list[Item], dict[int, tuple[int, int]]]:
    """D1: model word tokens (math removed) and inline math items, in the model's order.
    Returns tokens, items (pos = token index the item precedes) and per element the token
    index range [lo, hi). Display spans ($$..$$, own-line \\[..\\]) give neither."""
    toks: list[Tok] = []
    items: list[Item] = []
    rng: dict[int, tuple[int, int]] = {}
    for ei, e in enumerate(elements):
        if e.get("cat") in NO_ITEM_CATS:
            continue
        text = e.get("text") or ""
        lo = len(toks)
        last = 0
        for m in math_spans.finditer(text):
            for s, _, _ in words(text[last:m.start()]):
                toks.append(Tok(s, elem=ei))
            last = m.end()
            inline = m.group(3) if m.group(3) is not None else m.group(4)
            if inline is not None:
                items.append(Item(page=-1, elem=ei, pos=len(toks), latex=inline, off=m.start()))
        for s, _, _ in words(text[last:]):
            toks.append(Tok(s, elem=ei))
        rng[ei] = (lo, len(toks))
    return toks, items, rng


def align(model: list[Tok], ours: list[Tok]) -> dict[int, int]:
    """D2: model token index -> ours token index, `equal` opcodes only."""
    sm = difflib.SequenceMatcher(None, [t.tok for t in model], [t.tok for t in ours],
                                 autojunk=False)
    mp: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mp[i1 + k] = j1 + k
    return mp


def _block_bounds(ours: list[Tok]) -> tuple[dict[str, int], dict[str, int]]:
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for j, t in enumerate(ours):
        first.setdefault(t.block, j)
        last[t.block] = j
    return first, last


def guard(r: str, latex: str, variants: bool = VARIANTS_10A,
          strict: bool = True) -> tuple[str, Skel | None, Skel | None]:
    """D4' on a text-layer range R and a LaTeX string L: the first reject class that
    applies (empty, brackets, unverifiable, shape, skeleton, ops; with `strict` then
    S0-S5 of amendment 10b: shape, charset, command, number, negation, order) or
    "accepted", with the two skeletons when they were computed."""
    if not r:
        return "empty", None, None
    if not brackets_ok(r, variants):
        return "brackets", None, None
    sr = skeleton_text(r, variants)
    sl = skeleton_latex(latex, variants)
    if not sr.alnum:
        return "unverifiable", sr, sl
    if "$" in latex or "\n" in latex or not braces_balanced(latex):
        return "shape", sr, sl
    if sr.alnum != sl.alnum:
        return "skeleton", sr, sl
    if sr.ops != sl.ops:
        return "ops", sr, sl
    if strict:
        cls = strict_class(r, latex, sr, sl)
        if cls is not None:
            return cls, sr, sl
    return "accepted", sr, sl


def classify(item: Item, rng: tuple[int, int], mp: dict[int, int], ours: list[Tok],
             first: dict[str, int], last: dict[str, int], texts: dict[str, str],
             k: int, model: list[Tok], variants: bool = VARIANTS_10A,
             strict: bool = True) -> None:
    """D3' / D4' on one item (sets cls, block_id, start, end, r)."""
    lo, hi = rng
    before, edge_b = anchor_run(model, item.pos, lo, hi, k, True)
    after, edge_a = anchor_run(model, item.pos, lo, hi, k, False)
    seen = []
    for i in before + after:
        if i in mp and ours[mp[i]].block not in seen:
            seen.append(ours[mp[i]].block)
    item.anchor_blocks = seen

    notes: list[str] = []

    def side(idx: list[int], at_start: bool) -> tuple[bool, str | None]:
        name = "before" if at_start else "after"
        if not idx:
            return True, None
        if any(i not in mp for i in idx):
            notes.append(f"{name}:unmatched")
            return False, None
        blocks = {ours[mp[i]].block for i in idx}
        if len(blocks) != 1:
            notes.append(f"{name}:split")
            return False, None
        b = blocks.pop()
        if (edge_b if at_start else edge_a):  # fewer than K word-bearing tokens: block edge
            j = mp[idx[0]] if at_start else mp[idx[-1]]
            if j != (first[b] if at_start else last[b]):
                notes.append(f"{name}:edge")
                return False, None
        return True, b

    ok_b, bb = side(before, True)
    ok_a, ab = side(after, False)
    if not ok_b or not ok_a or (bb is None and ab is None):
        item.cls = "context"
        item.note = ",".join(notes) or "no_tokens"
        return
    if bb is not None and ab is not None and bb != ab:
        item.cls = "cross_block"
        return
    b = bb or ab
    text = texts[b]
    s = ours[mp[before[-1]]].end if before else 0
    e = ours[mp[after[0]]].start if after else len(text)
    if e < s:  # cannot happen with monotone opcodes; kept as a guard
        item.cls = "context"
        return
    seg = text[s:e]
    ls = len(seg) - len(seg.lstrip())
    rs = len(seg) - len(seg.rstrip())
    s, e = s + ls, e - rs
    item.block_id, item.start, item.end = b, s, max(s, e)
    item.r = text[item.start:item.end]
    item.cls, sr, sl = guard(item.r, item.latex, variants, strict)
    if sr is not None and sl is not None:
        item.sign_unchecked, item.cmd_dropped = sr.sign_unchecked, sl.cmd_dropped


def evaluate_page(doc: Document, page: int, elements: list[dict], math_spans: re.Pattern,
                  k: int = 2, variants: bool = VARIANTS_10A,
                  strict: bool = True) -> list[Item]:
    """All inline items of one page, classified (D1-D4). Overlap is applied per document by
    `resolve_overlaps`."""
    blocks = ordered_blocks(doc, page)
    texts = {b.id: b.text for b in blocks}
    ours = our_tokens(blocks)
    model, items, rngs = model_tokens(elements, math_spans)
    mp = align(model, ours)
    first, last = _block_bounds(ours)
    for it in items:
        it.page = page
        lo, hi = rngs[it.elem]
        it.ctx_before = [model[i].tok for i in anchor_run(model, it.pos, lo, hi, k, True)[0]]
        it.ctx_after = [model[i].tok for i in anchor_run(model, it.pos, lo, hi, k, False)[0]]
        classify(it, rngs[it.elem], mp, ours, first, last, texts, k, model, variants, strict)
    return items


def resolve_overlaps(items: list[Item]) -> None:
    """D4: two accepted overlays of one model that overlap in a block both become `overlap`."""
    acc: dict[str, list[Item]] = {}
    for it in items:
        if it.cls == "accepted":
            acc.setdefault(it.block_id, []).append(it)
    for lst in acc.values():
        lst.sort(key=lambda x: (x.start, x.end))
        bad = set()
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[j].start >= lst[i].end:
                    break
                bad.add(i)
                bad.add(j)
        for i in bad:
            lst[i].cls = "overlap"


def overlays(items: list[Item]) -> list[tuple[str, int, int, str]]:
    return [(it.block_id, it.start, it.end, it.latex) for it in items if it.cls == "accepted"]


# ------------------------------------------------------------------ D5 invariant

def apply_overlays(text: str, ovs: list[tuple[int, int, str]]) -> tuple[str, list[tuple[int, int, int, int]]]:
    """Text with each accepted range shown as `$latex$`. Returns the string and per overlay
    (out_start, out_end, start, end)."""
    out: list[str] = []
    spans = []
    pos = 0
    n = 0
    for s, e, latex in sorted(ovs):
        if s < pos:
            raise ValueError("overlapping overlays")
        out.append(text[pos:s])
        n += s - pos
        piece = f"${latex}$"
        spans.append((n, n + len(piece), s, e))
        out.append(piece)
        n += len(piece)
        pos = e
    out.append(text[pos:])
    return "".join(out), spans


def revert(applied: str, spans: list[tuple[int, int, int, int]], text: str) -> str:
    out = []
    pos = 0
    for a, b, s, e in spans:
        out.append(applied[pos:a])
        out.append(text[s:e])
        pos = b
    out.append(applied[pos:])
    return "".join(out)


def invariant_ok(text: str, ovs: list[tuple[int, int, str]]) -> bool:
    """D5: round trip gives the block text back, and outside the `$latex$` pieces the
    applied string is exactly the text outside the ranges (no model character elsewhere)."""
    applied, spans = apply_overlays(text, ovs)
    if revert(applied, spans, text) != text:
        return False
    outside_applied = []
    outside_text = []
    pa = pt = 0
    for a, b, s, e in spans:
        outside_applied.append(applied[pa:a])
        outside_text.append(text[pt:s])
        pa, pt = b, e
    outside_applied.append(applied[pa:])
    outside_text.append(text[pt:])
    return outside_applied == outside_text
