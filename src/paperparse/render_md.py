"""Markdown renderer for `Document` (PKG-28, hardened by PKG-42; DESIGN §3, §9, §5.1,
§20 P8, §23, §32.2).

A pure function from a Document to a string: the document is never mutated and its
characters are never altered beyond escaping (and the §5.1 join of `continues_to`
chains, which fuses a hyphen split across a block boundary).

Safety rules (PKG-42): every string that comes from the document or the model passes
through exactly one context escaper (`esc_md`, `esc_html`, a fenced block, or a code
span); link destinations pass `safe_link_target`; ids used in anchors and fragment
links pass `valid_id`. Model output that could not be verified is visibly marked.

``python -m paperparse.render_md <document.json> [-o out.md] [--no-insights]``
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import unicodedata
from collections.abc import Container
from dataclasses import dataclass, field
from pathlib import Path

from paperparse.inline_skeleton import braces_balanced, shape_fails
from paperparse.model import (Block, Cell, Claim, Document, Equation, Figure, InlineAnn, Table,
                               _round_bbox, inline_math_attributed)
from paperparse.textnorm import build_lexicon, join_lines

__all__ = [
    "esc_md", "esc_html", "valid_id", "safe_link_target", "doc_lexicon",
    "paragraph_text", "apply_anns", "latex_renderable", "table_to_md", "render_markdown", "main",
]

_MD_SPECIALS = frozenset("\\`*_[]<>|#!~")
_LINE_BREAKS = frozenset("\r\n\x0b\x0c\x85  ")
_ID_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_SCHEME_RE = re.compile(r"(?:https?|mailto):", re.IGNORECASE)
_NOOP_KINDS = frozenset({"math"})

MAX_CHAIN = 50
MAX_TABLE_POSITIONS = 5000

UNGROUNDED_MARK = " [?]"
NOTE_UNGROUNDED = "*Cells marked [?] could not be verified against the PDF text layer.*"
NOTE_INCONSISTENT = "*This table's two transcriptions disagreed.*"
NOTE_UNVERIFIED = "*This table was not double-checked.*"
NOTE_INVALID = "*Table structure invalid; cells listed.*"
LATEX_COMMENT = "<!-- LaTeX transcribed by the model -->"
UNVERIFIED_LATEX = "*Unverified LaTeX transcription:*"
UNCLAIMED_TABLE_COMMENT = "<!-- table text without structure (page {page}) -->"
# PKG-116 amendment 10a-3: credit for inline LaTeX written by a model (values from the
# document's `pipeline.inline_math`, escaped; the URL only when `safe_link_target` accepts it)
INLINE_MATH_CREDIT = ("*Inline math (the \\$…\\$ spans): LaTeX written by {display_name} "
                      "({source} @ {revision}). These strings are subject to that model's "
                      "licence: {license_name}{license_url}. All other text is the PDF's text "
                      "layer.*")
# style annotations dropped where they partly overlap a rendered LaTeX range
_LATEX_YIELDS = frozenset({"sup", "sub", "bold", "italic", "mono", "math"})
_LATEX_KEEPS = frozenset({"cite", "link", "footnote_ref", "xref"})


# ---------------------------------------------------------------- escaping

def esc_md(text: str) -> str:
    """Escape text for any Markdown inline context.

    Backslash-escapes ``\\ ` * _ [ ] < > | # ! ~`` wherever they occur, writes ``&`` as
    ``&amp;``, and turns line breaks into spaces (a break could otherwise start a new
    block, e.g. a heading or a table row)."""
    out: list[str] = []
    for c in text:
        if c in _MD_SPECIALS:
            out.append("\\" + c)
        elif c == "&":
            out.append("&amp;")
        elif c in _LINE_BREAKS:
            out.append(" ")
        else:
            out.append(c)
    return "".join(out)


def esc_html(text: str) -> str:
    """``& < > " '`` as entities (HTML element content and attribute values)."""
    return html.escape(text, quote=True)


def valid_id(s: str | None) -> bool:
    """True when `s` may be used as an anchor id or a fragment link target."""
    return isinstance(s, str) and _ID_RE.fullmatch(s) is not None


def safe_link_target(target: str | None) -> str | None:
    """The ``<…>`` Markdown destination for a link target, or None when it is unsafe.

    Allowed: after stripping surrounding whitespace, scheme http, https or mailto
    (case-insensitive) and no control characters (e.g. an inner newline). ``<``, ``>``
    and whitespace are percent-encoded."""
    if not target:
        return None
    t = target.strip()
    if any(unicodedata.category(c) == "Cc" for c in t) or not _SCHEME_RE.match(t):
        return None
    out: list[str] = []
    for c in t:
        if c in "<>" or c.isspace():
            out.append("".join(f"%{b:02X}" for b in c.encode("utf-8")))
        else:
            out.append(c)
    return "<" + "".join(out) + ">"


def _fence(text: str, lang: str = "") -> str:
    """Fenced code block; the fence is one backtick longer than the longest run."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    f = "`" * max(3, longest + 1)
    return f"{f}{lang}\n{text}\n{f}"


def _code_span(s: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", s)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if s.startswith("`") or s.endswith("`") else ""
    body = "".join(" " if c in _LINE_BREAKS else c for c in s)
    return f"{fence}{pad}{body}{pad}{fence}"


def _latex_md(latex: str) -> str:
    """LaTeX for a ``$$…$$`` span: no line breaks, no ``$``, no raw ``<``/``>``."""
    out: list[str] = []
    for c in latex:
        if c in _LINE_BREAKS:
            out.append(" ")
        elif c == "<":
            out.append(r"\lt ")
        elif c == ">":
            out.append(r"\gt ")
        elif c == "$":
            out.append(r"\$")
        else:
            out.append(c)
    return "".join(out).strip()


# ---------------------------------------------------------------- paragraphs

def doc_lexicon(doc: Document) -> set[str]:
    """Document lexicon from all blocks' raw lines (`textnorm.build_lexicon`)."""
    return build_lexicon(line for b in doc.blocks for line in b.raw_lines)


def _chain(doc: Document, block_id: str, consumed: Container[str] = ()) -> list[Block]:
    """`block_id` followed by its `continues_to` successors while the next block
    exists, has the same role, is neither consumed nor already in the chain, and the
    chain stays within MAX_CHAIN blocks."""
    try:
        first = doc.block(block_id)
    except KeyError:
        return []
    out = [first]
    seen = {first.id}
    nxt = first.continues_to
    while nxt is not None and len(out) < MAX_CHAIN:
        if nxt in seen or nxt in consumed:
            break
        try:
            b = doc.block(nxt)
        except KeyError:
            break
        if b.role != first.role:
            break
        out.append(b)
        seen.add(b.id)
        nxt = b.continues_to
    return out


def paragraph_text(doc: Document, block_id: str, *, consumed: Container[str] = (),
                   lexicon: set[str] | None = None,
                   ) -> tuple[str, list[str], list[InlineAnn]]:
    """Joined text of the `continues_to` chain at `block_id`, its block ids, and its
    annotations translated into the joined text (dropped when no character survives).

    The chain never enters a block in `consumed`. Blocks are joined with the document
    lexicon (built from `doc` when `lexicon` is None), so a compound the document
    writes with a hyphen keeps it across the block boundary."""
    chain = _chain(doc, block_id, consumed)
    if lexicon is None:
        lexicon = doc_lexicon(doc)
    jr = join_lines([b.text for b in chain], lexicon)
    # (input index, offset) -> joined index
    pos: dict[tuple[int, int], int] = {}
    for i, src in enumerate(jr.char_map):
        if src is not None and src not in pos:
            pos[src] = i
    anns: list[InlineAnn] = []
    for k, b in enumerate(chain):
        for a in b.anns:
            s0, e0 = max(a.start, 0), min(a.end, len(b.text))
            hits = [pos[(k, j)] for j in range(s0, e0) if (k, j) in pos]
            if not hits:
                continue
            s1, e1 = min(hits), max(hits) + 1
            # LaTeX only for a range the join kept verbatim (PKG-116)
            latex = a.latex if (a.latex is not None and s0 == a.start and e0 == a.end
                                and jr.text[s1:e1] == b.text[s0:e0]) else None
            anns.append(InlineAnn(start=s1, end=e1, kind=a.kind, target=a.target,
                                  latex=latex))
    return jr.text, [b.id for b in chain], anns


# ---------------------------------------------------------------- inline annotations

@dataclass
class _Node:
    start: int
    end: int
    ann: InlineAnn | None
    children: list[_Node] = field(default_factory=list)


def apply_anns(text: str, anns: list[InlineAnn], footnote_ids: set[str],
               anchors: Container[str] | None = None, *, render_latex: bool = False) -> str:
    """Escape `text` with `esc_md` and wrap annotated ranges (see `_apply_anns`)."""
    return _apply_anns(text, anns, footnote_ids, anchors, render_latex=render_latex)[0]


def latex_renderable(latex: str | None) -> bool:
    """PKG-116 10b-5: a LaTeX string that can stand between `$` as it is: not empty, no `$`,
    no line break, no leading or trailing white space, not ending in an odd number of
    backslashes. The renderer checks this itself; it does not trust the JSON. PKG-125 C5:
    no backtick (U+0060), which can open a Markdown code span that swallows the closing `$`
    (an added failing condition: reject-only). PKG-125c C9: no `&`, `#` or `~` that no
    backslash took (the guard's raw scan; `\\&`, `\\#` stay renderable; an added failing
    condition: reject-only). PKG-125d: the renderer refuses everything the guard's S0 refuses
    (`inline_skeleton.shape_fails`, one predicate for both, so they cannot drift; it holds the
    empty, white-space, trailing-backslash, backtick and C9 conditions above) and an unbalanced
    brace (added failing conditions: reject-only; the range stays plain text)."""
    if latex is None or "$" in latex or "\n" in latex or "\r" in latex:
        return False
    if not braces_balanced(latex):
        return False
    return not shape_fails(latex)


def _apply_anns(text: str, anns: list[InlineAnn], footnote_ids: set[str],
                anchors: Container[str] | None = None, *,
                render_latex: bool = False) -> tuple[str, int]:
    """`apply_anns`, plus the number of LaTeX ranges written as ``$…$``.

    Escape `text` with `esc_md` and wrap annotated ranges.

    `cite`/`xref` become fragment links only for a valid id that is in `anchors`
    (any valid id when `anchors` is None); `link` only for a safe target; a
    `footnote_ref` becomes ``[^id]`` only for a valid id in `footnote_ids`.

    A `math` annotation with `latex` (PKG-116) is written ``$<latex>$`` in place of its
    range and is opaque: annotations inside it, and sup / sub / bold / italic / mono / math
    annotations that partly overlap it, are not rendered; one that contains it renders
    around it. It is itself not rendered (the text stays) when it overlaps an earlier LaTeX
    range or partly overlaps a cite / link / footnote_ref / xref annotation.

    LaTeX is written only with `render_latex` (the caller has checked the document's
    attribution) and only for a `latex_renderable` string; otherwise the annotation is a
    `math` annotation without `latex` (no-op, not opaque)."""
    n = len(text)
    valid: list[tuple[int, InlineAnn]] = []
    for i, a in enumerate(anns):
        if a.latex is not None and not (render_latex and latex_renderable(a.latex)):
            a = a.model_copy(update={"latex": None})
        s, e = max(a.start, 0), min(a.end, n)
        is_latex = a.kind == "math" and a.latex is not None and (s, e) == (a.start, a.end)
        if s >= e or (a.kind in _NOOP_KINDS and not is_latex) \
                or (a.kind == "xref" and a.target is None):
            continue
        valid.append((i, a.model_copy(update={"start": s, "end": e})))
    valid = _latex_opaque(valid)
    shadow = {(a.start, a.end) for _, a in valid if a.kind in ("footnote_ref", "cite")}
    valid = [(i, a) for i, a in valid if not (a.kind == "sup" and (a.start, a.end) in shadow)]
    # on equal ranges a LaTeX annotation sorts last, so the other one contains it
    valid.sort(key=lambda t: (t[1].start, -t[1].end, _is_latex(t[1]), t[0]))

    root = _Node(0, n, None)
    stack: list[_Node] = [root]
    for _, a in valid:
        while len(stack) > 1 and stack[-1].end <= a.start:
            stack.pop()
        top = stack[-1]
        if a.end > top.end:  # partial overlap with an earlier-starting annotation
            continue
        node = _Node(a.start, a.end, a)
        top.children.append(node)
        stack.append(node)

    def fragment_ok(target: str | None) -> bool:
        return valid_id(target) and (anchors is None or target in anchors)

    n_latex = 0

    def inner(node: _Node) -> str:
        parts: list[str] = []
        cur = node.start
        for ch in node.children:
            parts.append(esc_md(text[cur:ch.start]))
            parts.append(render(ch))
            cur = ch.end
        parts.append(esc_md(text[cur:node.end]))
        return "".join(parts)

    def render(node: _Node) -> str:
        nonlocal n_latex
        a = node.ann
        assert a is not None
        k = a.kind
        if _is_latex(a):
            n_latex += 1
            return f"${a.latex}$"
        if k == "footnote_ref":
            if valid_id(a.target) and a.target in footnote_ids:
                return f"[^{a.target}]"
            return f"<sup>{inner(node)}</sup>"
        if k == "mono":
            return _code_span(text[node.start:node.end])
        body = inner(node)
        if k == "bold":
            return f"**{body}**"
        if k == "italic":
            return f"*{body}*"
        if k == "sup":
            return f"<sup>{body}</sup>"
        if k == "sub":
            return f"<sub>{body}</sub>"
        if k == "link":
            dest = safe_link_target(a.target)
            return f"[{body}]({dest})" if dest else body
        if k in ("cite", "xref"):
            return f"[{body}](#{a.target})" if fragment_ok(a.target) else body
        return body

    md = inner(root)
    return md, n_latex


def _is_latex(a: InlineAnn) -> bool:
    return a.kind == "math" and a.latex is not None


def _latex_opaque(valid: list[tuple[int, InlineAnn]]) -> list[tuple[int, InlineAnn]]:
    """PKG-116 rules of `apply_anns` for LaTeX ranges (see its docstring)."""
    lat = sorted((t for t in valid if _is_latex(t[1])), key=lambda t: (t[1].start, t[1].end, t[0]))
    if not lat:
        return valid
    keep: list[tuple[int, InlineAnn]] = []
    for i, a in lat:
        if keep and a.start < keep[-1][1].end:
            continue  # overlaps an earlier LaTeX range
        if any(b.kind in _LATEX_KEEPS and max(a.start, b.start) < min(a.end, b.end)
               and not (b.start <= a.start and a.end <= b.end)
               and not (a.start <= b.start and b.end <= a.end)
               for _, b in valid):
            continue  # partly overlaps a link-like annotation: shown as text
        keep.append((i, a))
    ranges = [(a.start, a.end) for _, a in keep]
    out: list[tuple[int, InlineAnn]] = []
    for i, a in valid:
        if _is_latex(a):
            if (i, a) in keep:
                out.append((i, a))
            continue
        drop = False
        for s, e in ranges:
            if (a.start, a.end) == (s, e) or (a.start <= s and e <= a.end):
                continue  # contains the LaTeX range: rendered around it
            if s <= a.start and a.end <= e:
                drop = True  # inside: not rendered
            elif max(s, a.start) < min(e, a.end) and a.kind in _LATEX_YIELDS:
                drop = True  # partly overlapping style annotation
        if not drop:
            out.append((i, a))
    return out


# ---------------------------------------------------------------- floats

def _caption_line(label: str | None, caption: str) -> str:
    if label is None:
        return esc_md(caption)
    return f"**{esc_md(label)}:** {esc_md(caption)}".rstrip()


def _cell_ok(c: Cell, n_rows: int, n_cols: int) -> bool:
    return (c.r >= 0 and c.c >= 0 and c.rs >= 1 and c.cs >= 1
            and c.r + c.rs <= n_rows and c.c + c.cs <= n_cols)


def _structure_ok(table: Table, n_rows: int, n_cols: int) -> bool:
    """No cell out of bounds or overlapping an earlier cell, and a bounded grid."""
    if n_rows * n_cols > MAX_TABLE_POSITIONS:
        return False
    occupied: set[tuple[int, int]] = set()
    for c in table.cells:
        if not _cell_ok(c, n_rows, n_cols):
            return False
        foot = {(r, k) for r in range(c.r, c.r + c.rs) for k in range(c.c, c.c + c.cs)}
        if foot & occupied:
            return False
        occupied |= foot
    return True


def _ungrounded(c: Cell) -> bool:
    return not c.grounded and bool(c.text.strip())


def _cell_md(c: Cell) -> str:
    return esc_md(c.text) + (UNGROUNDED_MARK if _ungrounded(c) else "")


def _cell_html(c: Cell) -> str:
    return esc_html(c.text) + (UNGROUNDED_MARK if _ungrounded(c) else "")


def table_to_md(table: Table) -> str:
    """Caption line, then a pipe table (simple grid), an HTML table (spans), or — for
    an invalid structure — an escaped cell list; then the verification notes."""
    head = _caption_line(table.label, table.caption_text)
    n_rows, n_cols = max(table.n_rows, 0), max(table.n_cols, 0)
    if not _structure_ok(table, n_rows, n_cols):
        items = [f"- ({c.r}, {c.c}) {_cell_md(c)}".rstrip() for c in table.cells]
        body = "\n".join(items + ([""] if items else []) + [NOTE_INVALID])
    elif n_cols == 0:
        body = ""
    elif all(c.rs == 1 and c.cs == 1 for c in table.cells) and table.header_rows <= 1:
        grid = [[""] * n_cols for _ in range(n_rows)]
        for c in table.cells:
            grid[c.r][c.c] = _cell_md(c)
        rows = grid if table.header_rows == 1 else [[""] * n_cols] + grid
        if not rows:
            rows = [[""] * n_cols]
        lines = ["| " + " | ".join(rows[0]) + " |",
                 "|" + "|".join(["---"] * n_cols) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        body = "\n".join(lines)
    else:
        top: dict[tuple[int, int], Cell] = {}
        covered: set[tuple[int, int]] = set()
        for c in table.cells:
            top[(c.r, c.c)] = c
            covered |= {(r, k) for r in range(c.r, c.r + c.rs) for k in range(c.c, c.c + c.cs)}
        lines = ["<table>"]
        for r in range(n_rows):
            tds: list[str] = []
            for k in range(n_cols):
                c = top.get((r, k))
                if c is None:
                    if (r, k) not in covered:
                        tds.append("<td></td>")
                    continue
                tag = "th" if c.is_header else "td"
                attrs = ""
                if c.rs > 1:
                    attrs += f' rowspan="{c.rs}"'
                if c.cs > 1:
                    attrs += f' colspan="{c.cs}"'
                tds.append(f"<{tag}{attrs}>{_cell_html(c)}</{tag}>")
            lines.append("<tr>" + "".join(tds) + "</tr>")
        lines.append("</table>")
        body = "\n".join(lines)
    notes: list[str] = []
    if any(_ungrounded(c) for c in table.cells):
        notes.append(NOTE_UNGROUNDED)
    if "inconsistent" in table.flags:
        notes.append(NOTE_INCONSISTENT)
    if "unverified" in table.flags:
        notes.append(NOTE_UNVERIFIED)
    return "\n\n".join(p for p in [head, body, *notes] if p)


def _num(v: float) -> str:
    s = f"{round(v, 2):.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _figure_md(fig: Figure) -> str:
    x0, y0, x1, y1 = fig.bbox
    fid = fig.id if valid_id(fig.id) else "?"
    comment = (f"<!-- figure {fid} page {fig.page} bbox "
               f"{_num(x0)},{_num(y0)},{_num(x1)},{_num(y1)} -->")
    head = _caption_line(fig.label, fig.caption_text)
    return f"{head}\n{comment}" if head else comment


def _float_anchor(doc: Document, ids: list[str]) -> str | None:
    if not ids:
        return None
    try:
        return doc.block(ids[0]).float_anchor
    except KeyError:
        return None


def _equation_md(b: Block, eq: Equation | None) -> str:
    glyphs = (eq.glyphs if eq is not None and eq.glyphs else b.text)
    latex = eq.latex.strip() if eq is not None and eq.latex else ""
    if eq is not None and latex and eq.validated:
        s = f"$${_latex_md(latex)}$$"
        if eq.number:
            s += f" ({esc_md(eq.number)})"
        return f"{s}\n{LATEX_COMMENT}"
    block = _fence(glyphs)
    if latex:
        return f"{block}\n\n{UNVERIFIED_LATEX} $${_latex_md(latex)}$$"
    return block


def _unclaimed_table_groups(doc: Document) -> list[tuple[str | None, str]]:
    """Table text that no `Table` record claims (PKG-119), as (anchor block id, markdown).

    A `table_body` block with text-layer lines whose id is in no `Table.body_block_ids`
    is printed verbatim under a comment, so its words do not vanish; the grid is not
    guessed. A block a figure claims is figure text and is printed with no fallback
    (PKG-124); a block with an `order` is in the flow and is not printed again. Blocks are
    sorted by (page, top, left, id); neighbours on one page with the same `float_anchor`
    form one group and one fence.

    top and left are taken as serialized (`model._round_bbox`, 2 decimals): cells of one
    row differ in top by less than 0.005 pt in memory and tie after the JSON round trip,
    so sorting on the raw floats would order a fresh and a reloaded Document differently."""
    claimed = {bid for t in doc.tables for bid in t.body_block_ids}
    claimed |= {bid for f in doc.figures for bid in f.text_block_ids}

    def key(b: Block) -> tuple[int, float, float, str]:
        x0, y0, _, _ = _round_bbox(b.bbox)
        return (b.page, y0, x0, b.id)

    blocks = sorted((b for b in doc.blocks
                     if b.role == "table_body" and b.raw_lines and b.order is None
                     and b.id not in claimed),
                    key=key)
    groups: list[list[Block]] = []
    for b in blocks:
        last = groups[-1][-1] if groups else None
        if last is not None and last.page == b.page and last.float_anchor == b.float_anchor:
            groups[-1].append(b)
        else:
            groups.append([b])
    out: list[tuple[str | None, str]] = []
    for g in groups:
        lines = "\n".join(line for b in g for line in b.raw_lines)
        comment = UNCLAIMED_TABLE_COMMENT.format(page=g[0].page)
        out.append((g[0].float_anchor, f"{comment}\n{_fence(lines)}"))
    return out


# ---------------------------------------------------------------- document

def _claim_lines(c: Claim) -> list[str]:
    tag = "(supported)" if c.supported else "(UNSUPPORTED)"
    out = [f"- {esc_md(c.statement)} {tag}"]
    for ev in c.evidence:
        line = f"  > {esc_md(ev.quote)}"
        if not ev.grounded:
            line += " (not found in source)"
        out.append(line)
    return out


def _insights_md(doc: Document) -> str | None:
    ins = doc.insights
    if ins is None:
        return None
    cats: list[tuple[str, list[Claim]]] = [
        ("TL;DR", [ins.tldr] if ins.tldr else []),
        ("Problem", [ins.problem] if ins.problem else []),
        ("Contributions", list(ins.contributions)),
        ("Methods", list(ins.methods)),
        ("Results", list(ins.results)),
        ("Limitations", list(ins.limitations)),
    ]
    parts = ["## Key ideas and results (model-generated)"]
    for name, claims in cats:
        if not claims:
            continue
        lines = [f"**{name}**", ""]
        for c in claims:
            lines += _claim_lines(c)
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _render(doc: Document, insights: bool,
            link_targets: Container[str] | None) -> tuple[str, set[str]]:
    """One rendering pass. Returns the Markdown and the anchor ids it emitted."""
    parts: list[str] = []
    anchors: set[str] = set()

    def anchor(aid: str | None) -> None:
        if valid_id(aid):
            assert aid is not None
            anchors.add(aid)
            parts.append(f'<a id="{aid}"></a>')

    fn_ids = {f.id for f in doc.footnotes if valid_id(f.id)}
    lexicon = doc_lexicon(doc)
    n_latex = 0
    # PKG-116 10b-5: model LaTeX is printed only when the document names model and licence
    render_latex = inline_math_attributed(doc.pipeline.inline_math)

    title_emitted = doc.metadata.title is not None
    if title_emitted:
        parts.append(f"# {esc_md(doc.metadata.title or '')}".rstrip())
    authors_emitted = bool(doc.metadata.authors)
    if authors_emitted:
        parts.append(", ".join(
            f"{esc_md(a.name)} \\<{esc_md(a.email)}\\>" if a.email else esc_md(a.name)
            for a in doc.metadata.authors))

    # floats keyed by anchor block id: (id, markdown, anchor block)
    floats: list[tuple[str, str, str | None]] = []
    for fig in doc.figures:
        anchor_b = _float_anchor(doc, fig.caption_block_ids or fig.text_block_ids)
        floats.append((fig.id, _figure_md(fig), anchor_b))
    for tbl in doc.tables:
        anchor_b = _float_anchor(doc, tbl.caption_block_ids or tbl.body_block_ids)
        floats.append((tbl.id, table_to_md(tbl), anchor_b))
    order = sorted(range(len(floats)), key=lambda i: floats[i][0])
    emitted_floats: set[int] = set()
    # table text without a Table record: after the anchor's floats, else at the end
    loose = _unclaimed_table_groups(doc)
    emitted_loose: set[int] = set()

    def emit_float(i: int) -> None:
        emitted_floats.add(i)
        anchor(floats[i][0])
        parts.append(floats[i][1])

    eqs_by_block: dict[str, list[Equation]] = {}
    for eq in doc.equations:
        eqs_by_block.setdefault(eq.block_id, []).append(eq)
    section_of = {s.heading_block_id: s.id for s in doc.sections
                  if s.heading_block_id is not None}
    # a heading wrapped onto several blocks is printed once, from its whole chain
    block_ids = {x.id for x in doc.blocks}
    heading_chain = {s.heading_block_id: [i for i in s.heading_block_ids if i in block_ids]
                     for s in doc.sections
                     if s.heading_block_id is not None and len(s.heading_block_ids) > 1
                     and s.heading_block_ids[0] == s.heading_block_id}

    covered_refs = {bid for r in doc.references for bid in r.block_ids}
    consumed: set[str] = set(covered_refs)
    ref_fallback: list[str] = []

    for b in doc.flow_blocks():
        if b.id in consumed:
            continue
        if (b.role == "title" and title_emitted) or (b.role == "author_info" and authors_emitted):
            continue
        if b.role == "reference_entry":
            text, ids, _ = paragraph_text(doc, b.id, consumed=consumed, lexicon=lexicon)
            consumed.update(ids)
            ref_fallback.append(esc_md(text))
            continue
        covered = [b.id]
        if b.role == "heading":
            anchor(section_of.get(b.id))
            level = min(max(b.level or 1, 1) + 1, 6)
            chain = [i for i in heading_chain.get(b.id, [b.id])
                     if i == b.id or i not in consumed]
            text = " ".join(doc.block(i).text for i in chain)
            parts.append(("#" * level + " " + esc_md(text)).rstrip())
            covered = chain
        elif b.role == "equation":
            eqs = eqs_by_block.get(b.id, [])
            if not eqs:
                parts.append(_equation_md(b, None))
            for eq in eqs:  # a display read as several numbered rows: one block per record
                anchor(eq.id)
                parts.append(_equation_md(b, eq))
            if eqs:  # the Equation covers its whole `continues_to` group: render it once
                covered = [x.id for x in _chain(doc, b.id, consumed)]
        elif b.role in ("algorithm", "code"):
            parts.append(_fence("\n".join(b.raw_lines)))
        else:
            # a run-in section (PKG-58) has no heading line: its title stays in the text
            if b.runin_span is not None:
                anchor(section_of.get(b.id))
            text, covered, anns = paragraph_text(doc, b.id, consumed=consumed,
                                                 lexicon=lexicon)
            md, k_latex = _apply_anns(text, anns, fn_ids, link_targets,
                                      render_latex=render_latex)
            n_latex += k_latex
            parts.append(f"- {md}" if b.role == "list_item" else md)
        consumed.update(covered)
        cov = set(covered)
        for i in order:
            if i not in emitted_floats and floats[i][2] is not None and floats[i][2] in cov:
                emit_float(i)
        for k, (anchor_b, md_k) in enumerate(loose):
            if k not in emitted_loose and anchor_b is not None and anchor_b in cov:
                emitted_loose.add(k)
                parts.append(md_k)

    for i in order:
        if i not in emitted_floats:
            emit_float(i)
    parts.extend(md_k for k, (_, md_k) in enumerate(loose) if k not in emitted_loose)

    if doc.references or ref_fallback:
        parts.append("## References")
        for r in doc.references:
            pre = ""
            if valid_id(r.id):
                anchors.add(r.id)
                pre = f'<a id="{r.id}"></a>'
            parts.append(pre + esc_md(r.raw))
        parts.extend(ref_fallback)

    for f in doc.footnotes:
        if f.id in fn_ids:
            anchor(f.id)
            parts.append(f"[^{f.id}]: {esc_md(f.text)}")
        else:
            parts.append(f"\\[^{esc_md(f.id)}\\]: {esc_md(f.text)}")

    if insights:
        ins = _insights_md(doc)
        if ins is not None:
            parts.append(ins)

    n_err = sum(1 for d in doc.diagnostics if d.severity == "error")
    n_warn = sum(1 for d in doc.diagnostics if d.severity == "warn")
    parts.append(f"<!-- diagnostics: errors={n_err} warnings={n_warn} -->")
    credit = _inline_math_credit(doc) if n_latex else None
    if credit is not None:
        parts.append(credit)
    return "\n\n".join(parts) + "\n", anchors


def _inline_math_credit(doc: Document) -> str | None:
    """The attribution line of model-written inline LaTeX (PKG-116 10a-3), or None when
    the document names no model."""
    info = doc.pipeline.inline_math
    if info is None or not inline_math_attributed(info):
        return None
    url = info.license_url if safe_link_target(info.license_url) else None
    return INLINE_MATH_CREDIT.format(
        display_name=esc_md(info.display_name or info.model),
        source=esc_md(info.source or info.model),
        revision=esc_md((info.revision or "unknown revision")[:12]),
        license_name=esc_md(info.license_name),
        license_url=f", {esc_md(url)}" if url else "")


def render_markdown(doc: Document, *, insights: bool = True) -> str:
    """Render the document as Markdown (see PKG-28/PKG-42 for the layout).

    Two passes: the first collects the anchors that are emitted, the second links
    `cite`/`xref` annotations only to those, so every fragment link resolves."""
    _, anchors = _render(doc, insights, None)
    md, _ = _render(doc, insights, anchors)
    return md


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paperparse.render_md",
                                 description="Render a Document JSON as Markdown.")
    ap.add_argument("document", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--no-insights", action="store_true")
    args = ap.parse_args(argv)
    doc = Document.from_json(args.document)
    md = render_markdown(doc, insights=not args.no_insights)
    if args.output is None:
        sys.stdout.write(md)
    else:
        args.output.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
