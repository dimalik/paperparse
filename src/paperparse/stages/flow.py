"""Stage `flow`: global reading order, continuations, float anchors, inline
annotations and the section tree (DESIGN §9 as amended by §20–§21; no LLM calls).

Order and continuation are decisions of the VLM page-layout pass (P4′): on VLM pages
(`Page.layout_source` in `vlm`/`hybrid`) the `ctx.cont` flags are the only source of
`continues_to`; the generic rule stitch runs only on rule (fallback) pages. Neighbours
are always found by `ctx.page_order` adjacency, never by geometry. Block text is never
changed here.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from paperparse import textnorm
from paperparse.context import ParseContext, span_runs
from paperparse.layout import runin as runin_mod
from paperparse.model import (
    FLOAT_ROLES,
    FLOW_ROLES,
    Block,
    Document,
    InlineAnn,
    Section,
)
from paperparse.pdf.atoms import Span

NAME = "flow"

__all__ = [
    "NAME",
    "assign_order",
    "link_continuations",
    "contiguous_continuations",
    "assign_float_anchors",
    "inline_annotations",
    "build_sections",
    "split_heading",
    "split_runin_title",
    "run",
]

# Generic rendering choice, not a layout threshold: a bold/italic run covering at least
# this share of a block's non-space characters is the block's typeface (e.g. a bold
# heading), not an inline emphasis, so no annotation is emitted for it.
WHOLE_BLOCK_EMPHASIS = 0.9

VLM_SOURCES = frozenset({"vlm", "hybrid"})
RULE_STITCH_FROM = frozenset({"paragraph", "list_item", "abstract"})
RULE_STITCH_TO = frozenset({"paragraph"})
RUNIN_ROLES = frozenset({"paragraph", "list_item"})  # roles that keep a run-in title span
DOTTED_NUM_RE = re.compile(r"^\d+(\.\d+)+\.?$")
RUNIN_LEVEL_MIN, RUNIN_LEVEL_MAX = 2, 4
SENTENCE_END_RE = re.compile(r"[.!?:;][\"')\]]?\s*$")

HEADING_SPLIT_RE = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z](\.\d+)*\.?|[IVX]+\.)\s+(.*)$", re.S)
LETTER_NUM_RE = re.compile(r"^[A-Z](\.\d+)*\.?$")
LONE_LETTER_RE = re.compile(r"^[A-Z]\.?$")
ROMAN_LETTER_RE = re.compile(r"^[IVX]\.?$")
ABSTRACT_RE = re.compile(r"(?i)^abstract$")
REFERENCES_RE = re.compile(r"(?i)^(references|bibliography)$")
ACK_RE = re.compile(r"(?i)^acknowledge?ments?$")
APPENDIX_RE = re.compile(r"(?i)^(appendix|appendices|supplementary)")
# PKG-93: labels printed in front of a heading's title that `split_heading` (after the
# lone-letter rule) leaves in the title: one capital letter closed by a period, or the
# word "Appendix" with a letter or an arabic / roman numeral (optionally closed by . or :)
PRINTED_LABEL_RES = (
    re.compile(r"^([A-Z]\.)\s+(\S.*)$", re.S),
    re.compile(r"^((?i:appendix)\s+(?:[A-Z]|[0-9]+|[IVXLC]+)[.:]?)\s+(\S.*)$", re.S),
)

_CAPTION_FOOTNOTE = frozenset({"figure_caption", "table_caption", "footnote"})
_ANN_PREDICATES: list[tuple[str, Callable[[Span], bool]]] = [
    ("bold", lambda s: s.bold),
    ("italic", lambda s: s.italic),
    ("mono", lambda s: s.mono),
    ("sup", lambda s: s.superscript),
    ("sub", lambda s: s.subscript),
    ("math", lambda s: s.math_font),
]


def _doc(ctx: ParseContext) -> Document:
    assert ctx.doc is not None
    return ctx.doc


def _is_flow_role(role: str) -> bool:
    return role in FLOW_ROLES or role == "unknown"


# ---------------------------------------------------------------- order

def assign_order(ctx: ParseContext) -> None:
    """`order` 0..n-1 over `ctx.page_order` (rule order filtered to flow on pages without one)."""
    doc = _doc(ctx)
    seq: list[str] = []
    for page in doc.pages:
        if page.index in ctx.page_order:
            seq.extend(ctx.page_order[page.index])
        else:
            seq.extend(bid for bid in ctx.rule_order.get(page.index, [])
                       if _is_flow_role(doc.block(bid).role))
    for b in doc.blocks:
        b.order = None
    for i, bid in enumerate(seq):
        doc.block(bid).order = i


# ---------------------------------------------------------------- continuations

def _layout_source(doc: Document, page: int) -> str:
    return doc.pages[page].layout_source if 0 <= page < len(doc.pages) else "rules"


def _rule_stitch(a: Block, b: Block) -> bool:
    if a.role != b.role or a.role not in RULE_STITCH_FROM or b.role not in RULE_STITCH_TO:
        return False
    if a.page == b.page and (a.column is None or a.column == b.column):
        return False  # A is not the last flow block of its column or page
    if SENTENCE_END_RE.search(a.text):
        return False
    head = b.text.lstrip()
    return bool(head) and (head[0].islower() or a.text.rstrip().endswith("-"))


def link_continuations(ctx: ParseContext) -> None:
    """`continues_to` from VLM `cont` flags (VLM pages) or the generic rule (rule pages)."""
    doc = _doc(ctx)
    flow = doc.flow_blocks()
    has_pred = {b.continues_to for b in doc.blocks if b.continues_to is not None}
    for k, b in enumerate(flow):
        if b.id in has_pred:
            continue
        if _layout_source(doc, b.page) in VLM_SOURCES:
            if not ctx.cont.get(b.id) or b.runin_span is not None:
                continue
            a: Block | None = None
            j = k - 1
            while j >= 0 and flow[j].page >= b.page - 1:
                if flow[j].role == b.role:
                    a = flow[j]
                    break
                j -= 1
            if a is None or a.continues_to is not None:
                continue
            if any(x.role == "heading" for x in flow[j + 1:k]):
                continue
        else:
            if k == 0:
                continue
            a = flow[k - 1]
            if a.continues_to is not None or not _rule_stitch(a, b):
                continue
        a.continues_to = b.id
        has_pred.add(b.id)


def contiguous_continuations(ctx: ParseContext) -> bool:
    """`cont_interposed: outside` (PKG-123, amendment a): a paragraph the model links across
    a column or page break is one unit; a block the model itself calls `other` cannot be
    read in the middle of it. When the paragraph ends on the page, the block goes behind
    its end; when the paragraph runs on to the next page, the block goes in front of it,
    because it cannot leave its page. The key reorders Markdown lines; it never adds,
    drops or alters one.

    For every link A -> B whose B lies on a VLM page, O = the `other` blocks ordered
    strictly between A and B on A's page. Tail walk: T = A; while T continues to a block
    on A's page ordered after T, T = that block.
    - T continues nowhere (the chain closes on the page): O moves to directly after T in
      the page's `ctx.page_order`, behind blocks already moved after the same T.
    - Otherwise: H = the head of A's same-page chain; if H continues a block of another
      page the link is left alone (`cont_interposed_kept`, reason `pred_other_page`), else
      O moves to directly before H.
    The relative order of moved blocks is kept. `other` blocks of S on another page stay
    (reason `other_page`); a rule (fallback) page is never rewritten (reason `rule_page`).
    Links are taken once, in the order of A, each on the order left by the previous moves
    (one pass per parse); no other role moves, nothing crosses a page, links are not
    recomputed. A post-pass on the final order reports every link that still holds an
    `other` block of A's page and got no `cont_interposed_kept` in the pass (reason
    `crossing`, e.g. crossing links of two roles). Returns whether `ctx.page_order`
    changed (the caller re-runs `assign_order`)."""
    doc = _doc(ctx)
    seq = [b.id for b in doc.flow_blocks()]
    pred: dict[str, list[Block]] = {}
    links: list[tuple[Block, Block]] = []
    for a in doc.blocks:
        if a.continues_to is None:
            continue
        b = doc.block(a.continues_to)
        pred.setdefault(b.id, []).append(a)
        if _layout_source(doc, b.page) in VLM_SOURCES:
            links.append((a, b))
    links.sort(key=lambda ab: (ab[0].order if ab[0].order is not None else -1, ab[0].id))
    touched: set[int] = set()
    kept: set[str] = set()
    after_tail: dict[str, list[str]] = {}

    def keep(a: Block, link: str, reason: str, ids: list[str], note: str = "") -> None:
        kept.add(a.id)
        ctx.diag("info", "cont_interposed_kept",
                 f"{link}: reason {reason}; {note}{ids} not moved",
                 stage=NAME, page=a.page, block_id=a.id)

    for a, b in links:
        pos = {bid: i for i, bid in enumerate(seq)}
        if a.id not in pos or b.id not in pos or pos[a.id] >= pos[b.id]:
            continue
        others = [doc.block(x) for x in seq[pos[a.id] + 1:pos[b.id]]]
        others = [x for x in others if x.role == "other"]
        if not others:
            continue
        link = f"link {a.id} -> {b.id}"
        move = [x.id for x in others if x.page == a.page]
        stay = [x.id for x in others if x.page != a.page]
        t, seen = a, {a.id}
        while t.continues_to is not None:
            n = doc.block(t.continues_to)
            if n.page != a.page or n.id in seen or pos.get(n.id, -1) <= pos[t.id]:
                break
            t = n
            seen.add(t.id)
        closed = t.continues_to is None
        h = a
        if not closed:
            seen = {a.id}
            while True:
                ps = [p for p in pred.get(h.id, []) if p.page == h.page and p.id not in seen]
                if not ps:
                    break
                h = ps[0]
                seen.add(h.id)
            if pred.get(h.id):
                keep(a, link, "pred_other_page", [x.id for x in others],
                     f"chain head {h.id} continues {pred[h.id][0].id}; ")
                continue
        if stay:
            keep(a, link, "other_page", stay)
        if not move:
            continue
        page_ids = set(ctx.page_order.get(a.page, ()))
        if (_layout_source(doc, a.page) not in VLM_SOURCES
                or not ({a.id, t.id, h.id} | set(move)) <= page_ids):
            keep(a, link, "rule_page", move)
            continue
        mv = set(move)
        rest = [x for x in seq if x not in mv]
        if closed:
            behind = [x for x in after_tail.get(t.id, []) if x in rest]
            k = rest.index(behind[-1] if behind else t.id) + 1
            after_tail.setdefault(t.id, []).extend(move)
            where = f"after {t.id}"
        else:
            k = rest.index(h.id)
            where = f"before {h.id}"
        seq = rest[:k] + move + rest[k:]
        touched.add(a.page)
        ctx.diag("info", "cont_interposed", f"{link}: {move} moved {where} on page {a.page}",
                 stage=NAME, page=a.page, block_id=a.id)
    pos = {bid: i for i, bid in enumerate(seq)}
    for a, b in links:  # post-pass on the final order (diagnostic only)
        if a.id in kept or a.id not in pos or b.id not in pos or pos[a.id] >= pos[b.id]:
            continue
        left = [x for x in seq[pos[a.id] + 1:pos[b.id]]
                if doc.block(x).role == "other" and doc.block(x).page == a.page]
        if left:
            keep(a, f"link {a.id} -> {b.id}", "crossing", left)
    if not touched:
        return False
    rank = {bid: i for i, bid in enumerate(seq)}
    for p in touched:
        ctx.page_order[p] = sorted(ctx.page_order[p], key=lambda bid: rank[bid])
    return True


# ---------------------------------------------------------------- float anchors

def assign_float_anchors(ctx: ParseContext) -> None:
    """Float blocks: the last flow block before them in rule order on their page."""
    doc = _doc(ctx)
    last_on_page: dict[int, Block] = {}
    for b in doc.flow_blocks():
        last_on_page[b.page] = b
    for b in doc.blocks:
        if b.role not in FLOAT_ROLES:
            continue
        ids = ctx.rule_order.get(b.page, [])
        anchor: Block | None = None
        if b.id in ids:
            for i in ids[:ids.index(b.id)]:
                c = doc.block(i)
                if c.order is not None and (anchor is None or c.order > anchor.order):  # type: ignore[operator]
                    anchor = c
        if anchor is None:
            anchor = last_on_page.get(b.page - 1)
        b.float_anchor = anchor.id if anchor is not None else None


# ---------------------------------------------------------------- inline annotations

def _merge_runs(text: str, runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(runs):
        if out and text[out[-1][1]:s] in ("", " "):
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _nonspace(s: str) -> int:
    return sum(1 for ch in s if not ch.isspace())


def inline_annotations(ctx: ParseContext) -> None:
    """bold/italic/mono/sup/sub/math runs -> `anns` for flow, caption and footnote blocks."""
    doc = _doc(ctx)
    for b in doc.blocks:
        if not (b.order is not None or _is_flow_role(b.role) or b.role in _CAPTION_FOOTNOTE):
            continue
        if not b.text or not b.line_ids:
            continue
        try:
            spans = [sp for lid in b.line_ids for sp in ctx.line(lid).spans]
        except KeyError:
            continue
        total = _nonspace(b.text)
        have = {(a.start, a.end, a.kind, a.target) for a in b.anns}
        new: list[InlineAnn] = []
        for kind, pred in _ANN_PREDICATES:
            if not any(pred(sp) for sp in spans):
                continue
            try:
                runs = span_runs(ctx, b, pred)
            except ValueError:  # text does not rebuild from its lines: I1 reports it
                break
            for s, e in _merge_runs(b.text, runs):
                if (kind in ("bold", "italic") and total
                        and _nonspace(b.text[s:e]) >= WHOLE_BLOCK_EMPHASIS * total):
                    continue
                if (s, e, kind, None) in have:
                    continue
                have.add((s, e, kind, None))
                new.append(InlineAnn(start=s, end=e, kind=kind))  # type: ignore[arg-type]
        if new:
            new.sort(key=lambda a: (a.start, a.end, a.kind))
            b.anns = [*b.anns, *new]


# ---------------------------------------------------------------- sections

def split_heading(text: str) -> tuple[str | None, str]:
    """(number, title) of a heading text; (None, text) when there is no number."""
    t = " ".join(text.split())
    m = HEADING_SPLIT_RE.match(t)
    if m is None:
        return None, t
    return m.group(1), m.group(4).strip()


def split_runin_title(text: str) -> tuple[str | None, str]:
    """(number, title) of a run-in title: `split_heading`, and an enumerator closed by
    a parenthesis ("1)", "a)", "A)") is a number too (PKG-58 decision 4)."""
    return runin_mod.split_runin_title(text, split_heading)


def split_printed_label(text: str) -> tuple[str, str] | None:
    """(label, title) when the heading text starts with a printed label of
    `PRINTED_LABEL_RES` followed by a non-empty title; None otherwise (PKG-93). The label
    is kept exactly as printed, so `f"{label} {title}"` reproduces the heading text."""
    t = " ".join(text.split())
    for rx in PRINTED_LABEL_RES:
        m = rx.match(t)
        if m is not None:
            return m.group(1), m.group(2).strip()
    return None


def _depth(number: str) -> int:
    return max(1, len([p for p in number.rstrip(".").split(".") if p]))


def _key(s: str) -> str:
    return textnorm.norm_match(s, "lenient").strip(" .:")


def _keys(text: str) -> set[str]:
    num, title = split_heading(text)
    out = {_key(text), _key(title)} if num is not None else {_key(text)}
    out.discard("")
    return out


def _bare(title: str) -> str:
    return " ".join(title.split()).rstrip(".:").strip()


def build_sections(ctx: ParseContext) -> None:
    """Section tree from `heading` flow blocks and run-in heads (`Block.runin_span`,
    PKG-58), cross-checked against the PDF outline."""
    doc = _doc(ctx)
    flow = doc.flow_blocks()
    for b in doc.blocks:
        if b.runin_span is not None and (b.role not in RUNIN_ROLES or b.order is None):
            ctx.diag("info", "runin_wrong_role",
                     f"run-in title span on a {b.role} block dropped", stage=NAME,
                     page=b.page, block_id=b.id)
            b.runin_span = None
    runin_level = ctx.scratch.get("page_layout.runin_level", {})
    toc = list(ctx.atoms.toc) if ctx.atoms is not None else []
    toc_keys = [_keys(e[1]) for e in toc]
    toc_used = [False] * len(toc)

    # headings continued by another heading (VLM `cont`) form one section
    cont_heading = {b.continues_to for b in flow
                    if b.role == "heading" and b.continues_to is not None
                    and doc.block(b.continues_to).role == "heading"}

    def heading_chain(h: Block) -> tuple[str, list[str]]:
        """(title text, block ids): `h` and its continuation headings, joined by a space."""
        parts, ids, cur, seen = [h.text], [h.id], h, {h.id}
        while cur.continues_to is not None and cur.continues_to in cont_heading:
            cur = doc.block(cur.continues_to)
            if cur.id in seen:
                break
            seen.add(cur.id)
            parts.append(cur.text)
            ids.append(cur.id)
        return " ".join(parts), ids

    def heading_text(h: Block) -> str:
        if h.runin_span is not None:
            return h.text[h.runin_span[0]:h.runin_span[1]]
        return heading_chain(h)[0]

    # 1. groups: [heading or None, blocks]; a run-in block opens a group and stays in it
    groups: list[tuple[Block | None, list[Block]]] = [(None, [])]
    for b in flow:
        if (b.role == "heading" and b.id not in cont_heading) or b.runin_span is not None:
            groups.append((b, [b]))
        else:
            groups[-1][1].append(b)

    sections: list[Section] = []
    section_of: dict[str, str] = {}

    def new_id() -> str:
        return f"sec-{len(sections) + 1:04d}"

    has_abstract_heading = any(
        h is not None and ABSTRACT_RE.match(_bare(split_heading(heading_text(h))[1]))
        for h, _ in groups)

    # 2. front (+ headingless abstract)
    front_blocks = groups[0][1]
    abstract_blocks: list[Block] = []
    if not has_abstract_heading:
        abstract_blocks = [b for b in front_blocks if b.role == "abstract"]
        front_blocks = [b for b in front_blocks if b.role != "abstract"]
    for kind, blocks in (("front", front_blocks), ("abstract", abstract_blocks)):
        if blocks:
            sec = Section(id=new_id(), level=1, number=None, title="", kind=kind,  # type: ignore[arg-type]
                          heading_block_id=None, heading_block_ids=[],
                          block_ids=[b.id for b in blocks],
                          children=[], parent=None, page_start=blocks[0].page,
                          toc_match=None)
            sections.append(sec)

    # 3. heading sections
    printed_label = ctx.config.sections.number_label == "printed"
    stack: list[Section] = []
    after_refs = False
    in_appendix = False
    prev_level: int | None = None
    for h, blocks in groups[1:]:
        assert h is not None
        is_runin = h.runin_span is not None
        if is_runin:
            text, chain_ids = heading_text(h), [h.id]
            number, title = split_runin_title(text)
        else:
            text, chain_ids = heading_chain(h)
            number, title = split_heading(text)
        # a lone letter "number" (e.g. "A Note ...") counts only in the back matter,
        # as in the rule layer; dotted letters ("A.1") always count
        if (number is not None and LONE_LETTER_RE.match(number)
                and not (after_refs or in_appendix) and not number.startswith(("I", "V", "X"))):
            number, title = None, " ".join(text.split())
        bare = _bare(title)

        level: int | None = None
        toc_match: bool | None = None
        if toc:
            hk = _keys(text)
            cand = [i for i, ks in enumerate(toc_keys) if not toc_used[i] and ks & hk]
            if cand:
                same = [i for i in cand if toc[i][2] == h.page]
                i = (same or cand)[0]
                toc_used[i] = True
                level = int(toc[i][0])
                toc_match = True
            else:
                toc_match = False
                ctx.diag("info", "heading_not_in_toc",
                         f"heading {text[:60]!r} has no PDF outline entry",
                         stage=NAME, page=h.page, block_id=h.id)
        level_src = "outline" if level is not None else None
        if is_runin:
            # outline; VLM level; dotted number of depth >= 2; enclosing own-line
            # heading section + 1; clamped to 2..4 (decision 5)
            if level is None and runin_level.get(h.id) is not None:
                level, level_src = runin_level[h.id], "vlm"
            if level is None and number is not None and DOTTED_NUM_RE.match(number):
                level, level_src = _depth(number), "number"
            if level is None:
                own = [x for x in stack if x.title_span is None]
                level, level_src = (own[-1].level if own else 1) + 1, "enclosing"
            level = min(max(level, RUNIN_LEVEL_MIN), RUNIN_LEVEL_MAX)
            ctx.diag("info", "runin_section",
                     f"run-in section {text[:60]!r}: level {level} from {level_src}",
                     stage=NAME, page=h.page, block_id=h.id)
        if level is None and h.level is not None:
            level = h.level
        if level is None and number is not None:
            level = _depth(number)
        if level is None or level < 1:
            level = 1

        if ABSTRACT_RE.match(bare):
            kind = "abstract"
        elif REFERENCES_RE.match(bare):
            kind = "references"
        elif ACK_RE.match(bare):
            kind = "acknowledgments"
        elif (APPENDIX_RE.match(bare)
              or (number is not None and LETTER_NUM_RE.match(number)
                  and not ROMAN_LETTER_RE.match(number))
              or after_refs or in_appendix):
            kind = "appendix"
        else:
            kind = "body"
        if kind == "references":
            after_refs = True
        if kind == "appendix":
            in_appendix = True

        if prev_level is not None and level > prev_level + 1:
            ctx.diag("info", "heading_level_jump",
                     f"heading {text[:60]!r} jumps from level {prev_level} to {level}",
                     stage=NAME, page=h.page, block_id=h.id)
        prev_level = level

        while stack and stack[-1].level >= level:
            stack.pop()
        parent = stack[-1] if stack else None
        # PKG-93: under "printed" only the stored number / title take the printed label;
        # everything structural above used today's value
        out_number, out_title = number, title
        if printed_label and number is None:
            lab = split_printed_label(text)
            if lab is not None:
                out_number, out_title = lab
        sec = Section(id=new_id(), level=level, number=out_number, title=out_title,
                      kind=kind,  # type: ignore[arg-type]
                      heading_block_id=h.id, heading_block_ids=chain_ids,
                      block_ids=[b.id for b in blocks],
                      children=[], parent=parent.id if parent is not None else None,
                      page_start=h.page, toc_match=toc_match,
                      title_span=h.runin_span if is_runin else None)
        if parent is not None:
            parent.children.append(sec.id)
        sections.append(sec)
        stack.append(sec)

    for i, e in enumerate(toc):
        if not toc_used[i]:
            ctx.diag("warn", "toc_heading_missing",
                     f"PDF outline entry {e[1]!r} (level {e[0]}) has no matching heading",
                     stage=NAME, page=e[2] if e[2] >= 0 else None)

    # 4. section ids on blocks
    for sec in sections:
        for bid in sec.block_ids:
            section_of[bid] = sec.id
    for b in doc.blocks:
        if b.order is not None:
            b.section_id = section_of.get(b.id)
        elif b.float_anchor is not None:
            b.section_id = section_of.get(b.float_anchor)
        else:
            b.section_id = None
    doc.sections = sections


# ---------------------------------------------------------------- stage

def run(ctx: ParseContext) -> None:
    assign_order(ctx)
    link_continuations(ctx)
    if ctx.config.cont_interposed == "outside" and contiguous_continuations(ctx):
        assign_order(ctx)
    assign_float_anchors(ctx)
    inline_annotations(ctx)
    build_sections(ctx)
    ctx.stage_methods[NAME] = "rules"
