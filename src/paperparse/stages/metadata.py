"""Stage `metadata` (DESIGN §11.1 as amended by PKG-26, §24; §23.4 I9 is the contract).

Title, abstract block ids and keywords come from block roles. Authors come from one
multimodal LLM call: a crop of the title/author area of page 0 plus the author-area block
texts. The VLM decides which strings belong together (names, marks, affiliations,
e-mails, including author grids laid out in columns); every string it returns is then
grounded in the text layer and only the source slice is stored. E-mails always come from
the text layer (`extract_emails`). No positional pairing rules exist here.

PKG-101, two keys:
- `metadata.name_marks: script` (default, accepted by q101-marks; "text" = before) —
  which characters of an author block are superscripts is a fact of the text layer
  (`Span.superscript`). A returned name is grounded first in the
  block text with every superscript character blanked (a hit that covers none of them is
  the name span), else in the block text with superscript characters (and the white space
  or commas then left) cut from the edges of the hit; the cut characters are offered to
  the mark grounding as if the model had returned them. The name stays the model's.
- `metadata.truncation_retry: double` (default, accepted by q101-trunc under item 19 (c);
  "off" = before) — an author answer cut at its ``max_tokens`` (`LLMTruncated`) is asked
  once more, the same request with ``attempt=1`` and twice the answer budget (as the
  tables stage, PKG-69). Any second failure: no authors, as before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from paperparse import textnorm
from paperparse.context import ParseContext, block_char_sources
from paperparse.geometry import union
from paperparse.grounding import ground
from paperparse.grounding_short import ground_short
from paperparse.llm import CacheMiss, LLMError, LLMTruncated, LLMUnavailable
from paperparse.llm.prompts import metadata as prompt
from paperparse.model import FLOW_ROLES, Author, BBox, Block, Metadata
from paperparse.pdf.render import render_crop

__all__ = ["NAME", "EmailHit", "extract_emails", "author_crop", "run"]

NAME = "metadata"

MARK_WINDOW = 4  # chars after a name span in which a returned mark must occur
EMAIL_MIN_SCORE = 0.85
# ASCII forms the model may type for a source mark character (the source char is stored)
MARK_FOLD = {"*": "∗"}
# PKG-101 R: answer budget factor and attempt number of the one re-ask of a cut answer
TRUNCATION_FACTOR = 2
TRUNCATION_ATTEMPT = 1
# PKG-101 M: characters dropped from a name edge after a superscript cut
NAME_EDGE = frozenset(" \t,")
_MARK_SPLIT_RE = re.compile(r"[\s,]+")

_LOCAL = r"[\w.%+\-]+"
_DOMAIN = r"[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,}"
_PLAIN_RE = re.compile(rf"(?<![\w.%+\-]){_LOCAL}@{_DOMAIN}")
_GROUP_RE = re.compile(rf"(\{{([^{{}}@]+)\}}|\[([^\[\]@]+)\])\s*@({_DOMAIN})")
_MEMBER_RE = re.compile(rf"^{_LOCAL}$")
_SEP_RE = re.compile(r"[,|;]")
_KEYWORDS_RE = re.compile(r"(?i)^(keywords|index terms)\s*[:—-]")
_KW_SPLIT_RE = re.compile(r"[,;·]")


@dataclass(frozen=True)
class EmailHit:
    email: str
    start: int
    end: int
    expanded: bool


def extract_emails(text: str) -> list[EmailHit]:
    """E-mail addresses in `text`, in text order.

    Plain addresses by regex; explicit groups ``{a,b}@x.org`` / ``[a|b]@x.org`` are
    expanded to one address per member (``expanded=True``, span = the member's local
    part). An unbracketed list ``a,b@x.org`` is not expanded (only ``b@x.org`` is found).
    """
    hits: list[EmailHit] = []
    taken: list[tuple[int, int]] = []
    for m in _GROUP_RE.finditer(text):
        inner_start = m.start(1) + 1
        inner = m.group(2) if m.group(2) is not None else m.group(3)
        domain = m.group(4)
        members: list[EmailHit] = []
        pos = 0
        for part in _SEP_RE.split(inner):
            off = inner.index(part, pos)
            pos = off + len(part)
            local = part.strip()
            if not local:
                continue
            if not _MEMBER_RE.match(local):
                members = []
                break
            s = inner_start + off + (len(part) - len(part.lstrip()))
            members.append(EmailHit(f"{local}@{domain}", s, s + len(local), True))
        if members:
            hits.extend(members)
            taken.append((m.start(), m.end()))
    for m in _PLAIN_RE.finditer(text):
        if any(s < m.end() and m.start() < e for s, e in taken):
            continue
        hits.append(EmailHit(m.group(0), m.start(), m.end(), False))
    hits.sort(key=lambda h: h.start)
    return hits


def _page0(ctx: ParseContext, role: str) -> list[Block]:
    assert ctx.doc is not None
    return [b for b in ctx.doc.blocks if b.page == 0 and b.role == role]


def author_crop(ctx: ParseContext) -> BBox | None:
    """Page-0 box covering the title and author_info blocks, full page width."""
    doc = ctx.doc
    assert doc is not None
    blocks = _page0(ctx, "title") + _page0(ctx, "author_info")
    if not blocks or not doc.pages:
        return None
    u = union(*(b.bbox for b in blocks))
    return (0.0, u[1], doc.pages[0].width, u[3])


def _keywords(ctx: ParseContext) -> list[str]:
    assert ctx.doc is not None
    for b in ctx.doc.blocks:
        if b.page != 0 or b.role not in FLOW_ROLES:
            continue
        m = _KEYWORDS_RE.match(b.text)
        if m:
            return [k.strip() for k in _KW_SPLIT_RE.split(b.text[m.end():]) if k.strip()]
    return []


def _abstract_ids(ctx: ParseContext) -> list[str]:
    assert ctx.doc is not None
    bs = [b for b in ctx.doc.blocks if b.role == "abstract"]
    bs.sort(key=lambda b: (b.order is None, b.order if b.order is not None else 0))
    return [b.id for b in bs]


# ---------------------------------------------------------------- grounding of answers

def _ground_mark(mark: str, window: str) -> str | None:
    """The source form of `mark` if it occurs in `window` (ASCII forms folded)."""
    mark = mark.strip()
    if not mark:
        return None
    if mark in window:
        return mark
    folded = "".join(MARK_FOLD.get(c, c) for c in mark)
    if folded != mark and folded in window:
        return folded
    return None


def _email_hit(email: str, hits: list[tuple[Block, EmailHit]], sources: list[Block],
               assigned: set[tuple[str, int]]) -> tuple[Block, EmailHit] | None:
    def pick(cands: list[tuple[Block, EmailHit]]) -> tuple[Block, EmailHit] | None:
        free = [c for c in cands if (c[0].id, c[1].start) not in assigned]
        return (free or cands or [None])[0]

    cf = email.strip().casefold()
    same = [(b, h) for b, h in hits if h.email.casefold() == cf]
    if same:
        return pick(same)
    for b in sources:
        g = ground(email.strip(), b.text, min_score=EMAIL_MIN_SCORE)
        if g is None:
            continue
        match = [(bb, h) for bb, h in hits if bb.id == b.id and h.email == g.text]
        if match:
            return pick(match)
    return None


def _superscripts(ctx: ParseContext, block: Block) -> list[bool] | None:
    """Per char of `block.text`: does it come from a superscript span? None when the block
    has no superscript character or cannot be mapped to its atoms."""
    if ctx.atoms is None:
        return None
    try:
        srcs = block_char_sources(ctx, block)
    except (ValueError, KeyError):
        return None
    flags = [src is not None and bool(src[2].superscript) for src in srcs]
    return flags if any(flags) else None


@dataclass(frozen=True)
class _NameHit:
    block: Block
    start: int
    end: int
    cut_marks: tuple[str, ...] = ()  # superscript characters cut from the edges (rule b)

    @property
    def text(self) -> str:
        return self.block.text[self.start:self.end]


def _cut_edges(text: str, sup: list[bool], start: int, end: int
               ) -> tuple[int, int, tuple[str, ...]] | None:
    """Rule (b): `[start, end)` without leading / trailing superscript characters and the
    white space or commas then left at its edge; None when nothing is left."""
    if not (sup[start] or sup[end - 1]):
        return start, end, ()
    s, e = start, end
    while s < e and sup[s]:
        s += 1
    lead = text[start:s]
    while s < e and text[s] in NAME_EDGE:
        s += 1
    while e > s and sup[e - 1]:
        e -= 1
    tail = text[e:end] if e < end and sup[end - 1] else ""
    while e > s and text[e - 1] in NAME_EDGE:
        e -= 1
    if s >= e:
        return None
    cut = tuple(t for t in _MARK_SPLIT_RE.split(lead + " " + tail) if t)
    return s, e, cut


def _ground_name(ctx: ParseContext, raw_name: str, author_blocks: list[Block]
                 ) -> _NameHit | None:
    """The source span of a returned author name (`metadata.name_marks`)."""
    if ctx.config.metadata.name_marks != "script":
        for b in author_blocks:
            g = ground_short(raw_name, b.text)
            if g is not None:
                return _NameHit(b, g.start, g.end)
        return None
    sups = [_superscripts(ctx, b) for b in author_blocks]
    # (a) the mark-free view: superscript characters blanked (offsets unchanged)
    for b, sup in zip(author_blocks, sups):
        view = b.text if sup is None else "".join(
            " " if f else c for c, f in zip(b.text, sup))
        g = ground_short(raw_name, view)
        if g is not None and (sup is None or not any(sup[g.start:g.end])):
            return _NameHit(b, g.start, g.end)
    # (b) the block text, superscript characters cut from the edges of the hit
    for b, sup in zip(author_blocks, sups):
        g = ground_short(raw_name, b.text)
        if g is None:
            continue
        if sup is None:
            return _NameHit(b, g.start, g.end)
        cut = _cut_edges(b.text, sup, g.start, g.end)
        if cut is not None:
            return _NameHit(b, cut[0], cut[1], cut[2])
    return None


def _authors_from_answer(ctx: ParseContext, answer: dict, author_blocks: list[Block],
                         sources: list[Block], hits: list[tuple[Block, EmailHit]]
                         ) -> list[Author]:
    authors: list[Author] = []
    name_spans: set[tuple[str, int, int]] = set()
    assigned: set[tuple[str, int]] = set()
    for item in answer.get("authors", []):
        raw_name = str(item.get("name") or "")
        hit_name = _ground_name(ctx, raw_name, author_blocks)
        if hit_name is None:
            ctx.diag("warn", "author_ungrounded",
                     f"author name {raw_name[:60]!r} not found in the author blocks; dropped",
                     stage=NAME, page=0)
            continue
        nb, g = hit_name.block, hit_name
        span = (nb.id, g.start, g.end)
        if span in name_spans:
            ctx.diag("info", "author_duplicate",
                     f"author {g.text[:60]!r} returned twice; duplicate dropped",
                     stage=NAME, page=0, block_id=nb.id)
            continue
        name_spans.add(span)
        spans: dict[str, tuple[str, int, int]] = {"name": span}

        window = nb.text[g.end:g.end + MARK_WINDOW]
        marks: list[str] = []
        for mk in [*(item.get("marks") or []), *g.cut_marks]:
            src = _ground_mark(str(mk), window)
            if src is not None and src not in marks:
                marks.append(src)

        affs: list[str] = []
        for aff in item.get("affiliations") or []:
            for b in sources:
                ga = ground_short(str(aff), b.text)
                if ga is not None:
                    if ga.text not in affs:
                        affs.append(ga.text)
                    break

        email: str | None = None
        raw_email = item.get("email")
        if isinstance(raw_email, str) and raw_email.strip():
            found = _email_hit(raw_email, hits, sources, assigned)
            if found is None:
                ctx.diag("info", "email_ungrounded",
                         f"e-mail {raw_email[:60]!r} of {g.text[:40]!r} is not an address "
                         f"of the text layer; dropped", stage=NAME, page=0)
            else:
                eb, h = found
                email = h.email
                spans["email"] = (eb.id, h.start, h.end)
                assigned.add((eb.id, h.start))
                if h.expanded:
                    ctx.diag("info", "email_expanded",
                             f"{h.email} expanded from an address group",
                             stage=NAME, page=0, block_id=eb.id)
        authors.append(Author(name=g.text, marks=marks, affiliations=affs, email=email,
                              spans=spans))
    unassigned = [h.email for b, h in hits if (b.id, h.start) not in assigned]
    if unassigned:
        ctx.diag("info", "email_unassigned",
                 f"{len(unassigned)} e-mail(s) not assigned to an author: "
                 + ", ".join(unassigned), stage=NAME, page=0)
    return authors


# ---------------------------------------------------------------- stage

def _retry_truncated(ctx: ParseContext, llm, messages: list[dict], kw: dict):
    """PKG-101 R: the one re-ask of an author answer cut at its ``max_tokens`` — the same
    messages and schema, ``attempt=1``, twice the answer budget. Any failure propagates
    (no authors, as without the re-ask)."""
    budget = TRUNCATION_FACTOR * kw["max_tokens"]
    ok = False
    try:
        res = llm.chat(messages, **{**kw, "max_tokens": budget,
                                    "attempt": TRUNCATION_ATTEMPT})
        ok = isinstance(res.parsed, dict)
        return res
    finally:
        ctx.diag("info", "metadata_truncation_retry",
                 f"author answer cut at max_tokens={kw['max_tokens']}, retried with "
                 f"max_tokens={budget}: {'ok' if ok else 'failed'}", stage=NAME, page=0)


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    cfg = ctx.config

    title_blocks = [b for b in doc.blocks if b.role == "title"]
    title = (textnorm.join_lines([b.text for b in title_blocks], ctx.lexicon).text
             if title_blocks else None)
    md = Metadata(title=title, title_block_ids=[b.id for b in title_blocks],
                  abstract_block_ids=_abstract_ids(ctx), keywords=_keywords(ctx))
    doc.metadata = md

    author_blocks = _page0(ctx, "author_info")
    sources = author_blocks + _page0(ctx, "footnote")
    hits = [(b, h) for b in sources for h in extract_emails(b.text)]

    def unparsed(why: str) -> None:
        emails = [h.email for _, h in hits]
        ctx.diag("warn", "authors_unparsed",
                 f"authors not parsed ({why}); e-mails in the text layer: "
                 + (", ".join(emails) if emails else "none"), stage=NAME, page=0)

    llm = ctx.llm
    if llm is None or not author_blocks:
        unparsed("no LLM" if llm is None else "no author_info blocks on page 0")
        ctx.stage_methods[NAME] = "rules"
        return

    crop_png: bytes | None = None
    box = author_crop(ctx) if cfg.metadata.use_image else None
    if box is not None:
        crop_png, _, _, _ = render_crop(ctx.pdf_path, 0, box, cfg.layout_dpi)
    lines = ([(b.id, b.text) for b in author_blocks]
             + [(f"footnote {b.id}", b.text) for b in sources[len(author_blocks):]])
    ctx.prompt_versions[NAME] = prompt.VERSION
    messages = prompt.build_messages(crop_png, lines)
    kw = dict(stage=NAME, prompt_version=prompt.VERSION, think=False,
              max_tokens=prompt.max_tokens, temperature=0.0, json_schema=prompt.schema())
    try:
        try:
            res = llm.chat(messages, **kw)
        except LLMTruncated:
            if cfg.metadata.truncation_retry != "double":
                raise
            res = _retry_truncated(ctx, llm, messages, kw)
        answer = res.parsed
        if not isinstance(answer, dict):
            raise LLMError("metadata answer is not a JSON object")
    except (LLMUnavailable, LLMError, CacheMiss) as e:
        unparsed(f"LLM error: {type(e).__name__}: {str(e)[:120]}")
        ctx.stage_methods[NAME] = "fallback"
        return
    md.authors = _authors_from_answer(ctx, answer, author_blocks, sources, hits)
    ctx.stage_methods[NAME] = "llm"
