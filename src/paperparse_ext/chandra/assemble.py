"""Assemble Chandra page chunks into one reading-order document.

Fixes applied (from the Opus-gold eval):
(a) paragraph re-join across a column / page break; across an interposed float / caption
    only with floats="after" (the floats then move after the joined paragraph; default
    "inline" keeps them where printed and the paragraph split);
(b) inline-label "headings" (``Course Attributes:``, ``Key results at a glance.``, run-in heads
    that share their line with body text) become bold run-in text; real headings keep their
    level (numbering wins over Chandra's h-tag);
(c) running headers / footers / page numbers leave the body (kept in JSON);
(d) footnotes are collected; the references section becomes a list of entries;
(e) sub-figure labels ``(a) ...`` that the text layer has inside a figure bbox but Chandra did
    not emit become figure sub-captions.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from . import htmlmd
from .ocr import Chunk, PageResult
from .textcheck import Check, TextLayer, check_block, join_words, norm, page_alphabet

__all__ = ["Block", "Assembled", "assemble", "prepare", "needs_escalation", "ROLE_OF", "classify_heading", "is_runin_label",
           "heading_number", "split_references"]

ROLE_OF = {"Title": "title", "Section-Header": "heading", "Text": "paragraph",
           "List-Group": "list_item", "Caption": "figure_caption", "Footnote": "footnote",
           "Equation-Block": "equation", "Table": "table_body", "Figure": "figure",
           "Image": "figure", "Diagram": "figure", "Chemical-Block": "figure",
           "Page-Header": "page_header", "Page-Footer": "page_footer", "Bibliography": "reference_entry",
           "Code-Block": "code", "Form": "other", "Complex-Block": "other", "Table-Of-Contents": "other"}
FURNITURE = {"page_header", "page_footer", "page_number"}
_RUNIN_ABSTRACT = re.compile(r"^\s*(\*\*|\*|_)?\s*abstract\s*[.:\u2014\u2013-]?\s*(\*\*|\*|_)?\s*[\u2014\u2013:.-]", re.I)
FLOATS = {"figure", "table_body", "figure_caption", "table_caption"}
TEXT_ROLES = {"paragraph", "list_item", "figure_caption", "table_caption", "footnote", "heading",
              "title", "reference_entry", "abstract", "author_info", "other"}
ESCALATABLE = {"paragraph", "list_item", "figure_caption", "table_caption", "footnote",
               "reference_entry", "abstract", "author_info", "other", "heading", "title"}

_REF_HEAD = re.compile(r"^\s*(?:[\dIVX]+\.?\s*)?(references?|bibliography|literature cited|works cited|"
                       r"references and notes|cited literature|literatur|bibliografía|références)\s*$", re.I)
_KNOWN_HEAD = re.compile(r"^\s*(abstract|introduction|related work|background|method(s|ology)?|"
                         r"experiments?|results|discussion|conclusions?|acknowledge?ments?|appendix|"
                         r"references|limitations|future work|summary)\b", re.I)
_NOT_ABSTRACT = re.compile(r"^[\s*_]*(keywords|index terms|ccs concepts)", re.I)
TITLE_SIZE = 1.15          # title fallback: heading words >= 1.15x the page-0 paragraph words
ABSTRACT_MIN = 400         # abstract fallback: unlabelled paragraph of >= 400 characters
_NUM = re.compile(r"^\s*((?:\d+|[A-Z])(?:\.\d+)*|[IVXLC]+)(\.?)\s+(?=\S)")
_TERMINAL = re.compile(r"[.!?:]['\"’”)\]]*\s*$")
_PAGE_NO = re.compile(r"^\s*(?:page\s*)?(?:\d{1,4}|[ivxlc]{1,6})(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.I)
_SUBFIG = re.compile(r"\(([a-h])\)\s*([^()]{0,120}?)(?=\s*\([a-h]\)|$)")


@dataclass
class Block:
    id: str
    page: int
    bbox: list[float]
    label: str
    role: str
    html: str
    md: str = ""
    text: str = ""
    level: int | None = None
    number: str | None = None
    latex: str | None = None
    flags: list[str] = field(default_factory=list)
    check: Check | None = None
    spans: list[dict] = field(default_factory=list)
    caption_id: str | None = None
    float_id: str | None = None
    subcaptions: list[str] = field(default_factory=list)
    items: list[str] = field(default_factory=list)
    alt: str = ""
    image: str | None = None
    note: str | None = None
    escalation: dict | None = None
    chunk_idx: int = 0

    @property
    def in_flow(self) -> bool:
        return self.role not in FURNITURE and self.role != "footnote"


@dataclass
class Assembled:
    pages: list[dict]
    flow: list[Block]                 # body in reading order (no furniture / footnotes)
    furniture: list[Block]
    footnotes: list[Block]
    references: list[dict]            # {id, text, page, bbox, block_id}
    repairs: list[dict]
    demoted: list[dict]
    joins: list[dict]
    absorbed: list[Block] = field(default_factory=list)   # merged into another block (see .note)

    def all_blocks(self) -> list[Block]:
        return sorted(self.flow + self.furniture + self.footnotes + self.absorbed,
                      key=lambda b: (b.page, b.chunk_idx))


# ---------------------------------------------------------------- heading policy
def heading_number(text: str) -> tuple[str | None, str]:
    m = _NUM.match(text)
    if not m:
        return None, text.strip()
    num = m.group(1)
    rest = text[m.end():].strip()
    if re.fullmatch(r"[A-Z]", num) and not m.group(2) and not rest[:1].isupper():
        return None, text.strip()
    return num, rest


def is_runin_label(text: str) -> bool:
    """A heading-labelled line that is really an inline label: ends with ':' or '.' ."""
    t = text.strip().rstrip("*").strip()
    if not t or len(t) > 120:
        return False
    num, rest = heading_number(t)
    if num is not None:
        return False
    if t.endswith(":"):
        return True
    if t.endswith(".") and not re.search(r"\b(et al|etc|vs|e\.g|i\.e|Fig|Eq|No)\.$", t):
        return True
    return False


def runin_geometric(bbox, tl: TextLayer | None, text: str = "") -> bool:
    """Body words continue on the heading's own line (to its right, small gap)."""
    if tl is None or not tl.usable:
        return False
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    if h <= 0 or h > 40:   # only single / double-line heads
        return False
    inside = [w for w in tl.words_in(bbox)]
    if not inside:
        return False
    last = inside[-1]                    # the heading's final word (extraction order)
    head = norm(text)
    same_line = [w for w in tl.words if (w.block, w.line) == (last.block, last.line)
                 and w not in inside and w.x0 >= last.x1 - 1]
    extra = [w for w in same_line if norm(w.text) not in head]
    return len(extra) >= 2


def classify_heading(text: str, h_level: int | None, roman_doc: bool) -> tuple[int, str | None]:
    num, _rest = heading_number(text)
    if num:
        if re.fullmatch(r"[IVXLC]+", num):
            return 2, num
        if roman_doc and re.fullmatch(r"[A-Z]", num):
            return 3, num
        return min(6, 2 + num.count(".")), num
    if _KNOWN_HEAD.match(text):
        return 2, None
    return min(6, max(2, h_level or 2)), None


# ---------------------------------------------------------------- references
_REF_START = re.compile(r"^\s*(\[\s*[\w+.-]{1,12}\s*\]|\d{1,4}[.)]\s|\(\d{1,4}\)\s)")


def split_references(items: list[str]) -> list[str]:
    """Join continuation pieces (column / page breaks) to the previous entry."""
    numbered = sum(1 for x in items if _REF_START.match(x)) >= max(2, len(items) // 2)
    out: list[str] = []
    for it in items:
        it = it.strip()
        if not it:
            continue
        cont = False
        if out:
            if numbered:
                cont = not _REF_START.match(it)
            else:
                cont = it[:1].islower() or bool(re.match(r"^(In |pp\.|vol\.|pages |\d+[(:–-])", it))
        if cont:
            sep = "" if out[-1].endswith("-") and it[:1].islower() else " "
            out[-1] = (out[-1][:-1] if sep == "" else out[-1]) + sep + it
        else:
            out.append(it)
    return out


# ---------------------------------------------------------------- helpers
def _ends_open(text: str) -> bool:
    t = re.sub(r"\$[^$]*\$\s*$", "x", text.strip())
    return bool(t) and not _TERMINAL.search(t)


_OPEN_END = re.compile(r"(?:\b(?:the|a|an|of|to|in|on|at|by|for|from|with|and|or|but|as|is|are|was|"
                       r"were|be|that|which|this|these|their|its|our|we|than|into|between|such)|[,\-–])\s*$")


def _starts_cont(text: str) -> bool:
    t = text.lstrip(" *_([“\"'")
    return bool(t) and (t[0].islower() or t[0].isdigit() or t[0] in "$,;)")


def _column_break(p: Block, q: Block) -> bool:
    if q.page != p.page:
        return True
    return q.bbox[0] >= p.bbox[2] - 5 or q.bbox[1] < p.bbox[1] - 5


def _dehyphen_join(a: str, b: str, corpus: str) -> str:
    m = re.search(r"([A-Za-zÀ-ÿ]+)-$", a)
    n = re.match(r"([a-zà-ÿ]+)", b)
    if m and n:
        whole = m.group(1) + n.group(1)
        hyph = m.group(1) + "-" + n.group(1)
        if hyph.lower() in corpus and whole.lower() not in corpus:
            return a + b
        return a[:-1] + b
    return a + " " + b


# ---------------------------------------------------------------- main
def _mk_block(pr: PageResult, ch: Chunk) -> Block:
    role = ROLE_OF.get(ch.label, "paragraph")
    b = Block(id=f"p{pr.page:03d}-b{ch.idx:03d}", page=pr.page, bbox=ch.bbox, label=ch.label,
              role=role, html=ch.html, chunk_idx=ch.idx)
    _render(b)
    return b


def _render(b: Block) -> None:
    if b.role in ("figure",):
        b.alt = htmlmd.img_alt(b.html) or htmlmd.to_text(b.html)[:2000]
        b.text, b.md = "", ""
        return
    if b.role == "table_body":
        b.md = htmlmd.table_markdown(b.html) or htmlmd.to_markdown(b.html)
        b.text = " ".join(c for row in htmlmd.table_grid(b.html) for c in row if c)
        return
    if b.role == "equation":
        ms = [m for m, _d in htmlmd.maths(b.html)]
        b.latex = " \\\\ ".join(ms) if ms else htmlmd.to_text(b.html)
        b.md = "\n\n".join(f"$$\n{m}\n$$" for m in ms) if ms else htmlmd.to_markdown(b.html)
        b.text = f"$${b.latex}$$"
        return
    b.md = htmlmd.to_markdown(b.html)
    b.text = htmlmd.to_text(b.html)
    if b.role in ("heading", "title"):
        b.md = re.sub(r"(?m)^#{1,6}\s+", "", b.md).replace("\n\n", " ").strip()
        b.text = re.sub(r"\s+", " ", b.text).strip()


def prepare(pages: list[PageResult], layers: list[TextLayer | None] | None = None):
    """Blocks from chunks + text-layer check and diacritic repair. Returns (blocks, repairs)."""
    layers = layers or [None] * len(pages)
    tl_of = {pr.page: layers[i] for i, pr in enumerate(pages)}
    blocks: list[Block] = [_mk_block(pr, ch) for pr in pages for ch in pr.chunks]
    words: dict[str, list] = {}
    page_norm: dict[int, str] = {}
    alphabet: dict[int, Counter] = {}
    for pr in pages:
        tl = tl_of.get(pr.page)
        pb = [b for b in blocks if b.page == pr.page]
        if tl is not None and tl.usable:
            for b, ws in zip(pb, tl.assign([b.bbox for b in pb])):
                words[b.id] = ws
            page_norm[pr.page] = norm(join_words(tl.words))
            alphabet[pr.page] = page_alphabet(tl.words)
    repairs: list[dict] = []
    for b in blocks:
        if b.role not in TEXT_ROLES:
            continue
        chk, new_html = check_block(b.text, b.html, words.get(b.id), page_norm.get(b.page),
                                     alphabet.get(b.page))
        if new_html != b.html:
            b.html = new_html
            _render(b)
            for r in chk.repairs:
                repairs.append({"block_id": b.id, "page": b.page, **r})
        b.check = chk
        b.flags += [f for f in chk.flags if f != "no_textlayer"]
    return blocks, repairs


def needs_escalation(b: Block) -> bool:
    """Prose, headings and titles only: no tables, code / algorithm listings or display maths
    inside the block."""
    if b.role not in ESCALATABLE or b.check is None:
        return False
    if not {"low_match", "diacritics_mismatch"} & set(b.check.flags):
        return False
    if re.search(r"<(table|pre)\b|display=.block", b.html):
        return False
    return bool(b.text.strip()) or b.check.textlayer.strip() != ""


def assemble(pages: list[PageResult], layers: list[TextLayer | None] | None = None,
             prepared: tuple[list[Block], list[dict]] | None = None,
             floats: str = "inline") -> Assembled:
    """floats="inline" (default): figures/tables stay where printed and a paragraph split by
    one stays split (Opus-gold convention). floats="after": re-join the paragraph and move the
    interposed floats after it."""
    layers = layers or [None] * len(pages)
    tl_of = {pr.page: layers[i] for i, pr in enumerate(pages)}
    blocks, repairs = prepared if prepared is not None else prepare(pages, layers)
    psize = {pr.page: (pr.width, pr.height) for pr in pages}

    # ---- (c) furniture: Chandra's Page-Header/Footer, margin page numbers, repeated margin lines
    npages = len(pages)
    rep: Counter = Counter()
    for b in blocks:
        if b.role == "paragraph" and _in_margin(b, psize[b.page]):
            rep[_furn_key(b.text)] += 1
    for b in blocks:
        if b.role in ("page_header", "page_footer"):
            if _PAGE_NO.match(b.text or ""):
                b.role = "page_number"
            continue
        if b.role != "paragraph" or not _in_margin(b, psize[b.page]):
            continue
        top = b.bbox[1] < psize[b.page][1] / 2
        if _PAGE_NO.match(b.text or "") or (npages >= 3 and rep[_furn_key(b.text)] >= max(3, 0.3 * npages)
                                            and len(b.text) < 160):
            b.role = "page_number" if _PAGE_NO.match(b.text or "") else ("page_header" if top else "page_footer")
            b.flags.append("furniture_by_rule")

    furniture = [b for b in blocks if b.role in FURNITURE]
    footnotes = [b for b in blocks if b.role == "footnote"]
    flow = [b for b in blocks if b.in_flow]

    # ---- title / front matter
    for b in flow:
        if b.page > 1:
            break
        if b.role == "heading" and b.page == 0 and (htmlmd.heading_level(b.html) == 1):
            b.role, b.level = "title", 1
            break
    if not any(b.role == "title" for b in flow):
        t = _title_fallback(flow, tl_of.get(0), psize.get(0))
        if t is not None:
            t.role, t.level = "title", 1

    # ---- (b) headings: run-in labels -> bold run-in text; levels
    roman_doc = sum(1 for b in flow if b.role == "heading" and re.match(r"^[IVX]+\.\s", b.text)) >= 2
    demoted: list[dict] = []
    absorbed: list[Block] = []
    out: list[Block] = []
    i = 0
    while i < len(flow):
        b = flow[i]
        if b.role == "heading":
            geo = runin_geometric(b.bbox, tl_of.get(b.page), b.text)
            if geo or is_runin_label(b.text):
                nxt = flow[i + 1] if i + 1 < len(flow) else None
                label = re.sub(r"\*\*", "", b.md).strip()
                if geo and nxt is not None and nxt.role in ("paragraph", "list_item"):
                    nxt.md = f"**{label}** " + nxt.md.lstrip()
                    nxt.text = f"{b.text} " + nxt.text.lstrip()
                    nxt.spans = [{"block": b.id, "page": b.page, "bbox": b.bbox, "role": "runin_head"}] + nxt.spans
                    demoted.append({"block_id": b.id, "text": b.text, "how": "merged_runin", "into": nxt.id})
                    b.note = f"merged_into:{nxt.id}"
                    absorbed.append(b)
                    i += 1
                    continue
                b.role = "paragraph"
                b.md = f"**{label}**"
                b.flags.append("demoted_heading")
                demoted.append({"block_id": b.id, "text": b.text,
                                "how": "runin_geometry" if geo else "label_punctuation"})
            else:
                b.level, b.number = classify_heading(b.text, htmlmd.heading_level(b.html), roman_doc)
        out.append(b)
        i += 1
    flow = out

    # ---- abstract / author_info roles (cheap mirror of Document roles)
    seen_head = False
    for j, b in enumerate(flow):
        if b.role == "heading":
            seen_head = True
            if re.match(r"^\s*abstract\s*$", b.text, re.I) and j + 1 < len(flow) and flow[j + 1].role == "paragraph":
                flow[j + 1].role = "abstract"
        elif b.role == "paragraph" and b.page <= 1 and _RUNIN_ABSTRACT.match(b.text):
            b.role = "abstract"   # run-in "Abstract—…" / "**Abstract.** …" (IEEE / ACM style)
        elif b.role == "paragraph" and b.page == 0 and not seen_head and any(x.role == "title" for x in flow[:j]):
            if len(b.text) < 400:
                b.role = "author_info"
        if b.page > 0 and seen_head:
            break
    if not any(b.role == "abstract" for b in flow):
        _abstract_fallback(flow)

    # ---- (a) paragraph re-join across column / page breaks and interposed floats
    corpus = " ".join(b.text.lower() for b in flow if b.role == "paragraph")
    joins: list[dict] = []
    i = 0
    while i < len(flow):
        p = flow[i]
        while p.role == "paragraph":
            k = i + 1
            while k < len(flow) and flow[k].role in FLOATS:
                k += 1
            if k >= len(flow):
                break
            q = flow[k]
            interposed = flow[i + 1:k]
            if interposed and floats != "after":
                break
            if not (q.role == "paragraph" and len(p.text) >= 40 and _ends_open(p.text)
                    and (_starts_cont(q.text) or _OPEN_END.search(p.text))
                    and (interposed or _column_break(p, q))):
                break
            _join(p, q, corpus)
            q.note = f"merged_into:{p.id}"
            absorbed.append(q)
            joins.append({"into": p.id, "from": q.id, "moved_floats": [x.id for x in interposed],
                          "page_break": q.page != p.page})
            del flow[k]   # the interposed floats now follow the joined paragraph
        i += 1

    # ---- captions <-> floats
    _pair_captions(flow)

    # ---- (d) references section -> entries
    references = _references(flow)

    # ---- (e) sub-figure labels from the text layer
    for b in flow:
        if b.role == "figure":
            _subfigs(b, flow, tl_of.get(b.page))

    for k, b in enumerate(footnotes):
        b.note = re.sub(r"\s+", " ", b.md).strip()
    pg = [{"index": pr.page, "width": pr.width, "height": pr.height, "chunks": len(pr.chunks),
           "error": pr.error, "cached": pr.cached, "seconds": pr.seconds, "tokens": pr.token_count,
           "finish": pr.finish} for pr in pages]
    return Assembled(pg, flow, furniture, footnotes, references, repairs, demoted, joins, absorbed)


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    n = len(xs)
    return (xs[n // 2] + xs[(n - 1) // 2]) / 2


def _title_fallback(flow: list[Block], tl: TextLayer | None, size) -> Block | None:
    """No <h1> title: the first page-0 heading that is unnumbered, not a known section name or a
    run-in label, starts in the upper half of the page and (with a usable text layer) is printed
    >= TITLE_SIZE x larger than the page-0 paragraphs (median text-layer word height)."""
    if size is None:
        return None
    usable = tl is not None and tl.usable
    body_h: list[float] = []
    if usable:
        body_h = [w.y1 - w.y0 for b in flow if b.page == 0 and b.role == "paragraph"
                  for w in tl.words_in(b.bbox)]
    for b in flow:
        if b.page > 0:
            break
        if b.role != "heading" or b.bbox[1] >= size[1] / 2:
            continue
        if heading_number(b.text)[0] is not None or _KNOWN_HEAD.match(b.text) or is_runin_label(b.text):
            continue
        if usable and body_h:
            head_h = [w.y1 - w.y0 for w in tl.words_in(b.bbox)]
            if not head_h or _median(head_h) < TITLE_SIZE * _median(body_h):
                continue
        return b
    return None


def _abstract_fallback(flow: list[Block]) -> None:
    """No "Abstract" label (APS / ACM styles): the first page-0 paragraph of >= ABSTRACT_MIN
    characters after the title and before the first heading, unless it is a keyword line."""
    ti = next((j for j, b in enumerate(flow) if b.role == "title" and b.page == 0), None)
    if ti is None:
        return
    for b in flow[ti + 1:]:
        if b.page > 0 or b.role == "heading":
            return
        if b.role == "paragraph" and len(b.text) >= ABSTRACT_MIN and not _NOT_ABSTRACT.match(b.text):
            b.role = "abstract"
            return


def _join(p: Block, q: Block, corpus: str) -> None:
    if not any(sp.get("block") == p.id for sp in p.spans):
        p.spans.append({"block": p.id, "page": p.page, "bbox": p.bbox, "start": 0, "end": len(p.text)})
    start = len(p.text) + 1
    p.md = _dehyphen_join(p.md.rstrip(), q.md.lstrip(), corpus)
    p.text = _dehyphen_join(p.text.rstrip(), q.text.lstrip(), corpus)
    p.spans.append({"block": q.id, "page": q.page, "bbox": q.bbox, "start": min(start, len(p.text)),
                    "end": len(p.text), "flags": list(q.flags),
                    "check": None if q.check is None else {"score": q.check.score, "flags": q.check.flags}})
    p.flags = list(dict.fromkeys(p.flags + [f for f in q.flags if f != "joined"] + ["joined"]))
    if q.escalation:
        p.escalation = {"parts": [x for x in (p.escalation, q.escalation) if x]}


def _in_margin(b: Block, size) -> bool:
    _w, h = size
    return b.bbox[3] <= 0.08 * h or b.bbox[1] >= 0.92 * h


def _furn_key(t: str) -> str:
    return re.sub(r"\d+", "#", norm(t))[:80]


def _pair_captions(flow: list[Block]) -> None:
    for j, c in enumerate(flow):
        if c.role != "figure_caption":
            continue
        t = c.text.lstrip("* ")
        kind = None
        if re.match(r"^(table|tab\.)\s*[\dIVX]", t, re.I):
            kind = "table_body"
        elif re.match(r"^(figure|fig\.)\s*[\dIVX]", t, re.I):
            kind = "figure"
        best = None
        for d in (1, -1, 2, -2, 3, -3):
            k = j + d
            if 0 <= k < len(flow) and flow[k].page == c.page and flow[k].role in ("figure", "table_body"):
                if kind is None or flow[k].role == kind:
                    if flow[k].caption_id is None:
                        best = flow[k]
                        break
        if kind == "table_body" or (kind is None and best is not None and best.role == "table_body"):
            c.role = "table_caption"
        if best is not None:
            best.caption_id, c.float_id = c.id, best.id


def _references(flow: list[Block]) -> list[dict]:
    refs: list[dict] = []
    in_refs = False
    pieces: list[tuple[str, Block]] = []
    for b in flow:
        if b.role in ("heading", "title"):
            if _REF_HEAD.match(b.text):
                in_refs = True
                b.flags.append("references_heading")
                continue
            if in_refs:
                in_refs = False
            continue
        if b.role == "reference_entry" or (in_refs and b.role in ("paragraph", "list_item", "other")):
            b.role = "reference_entry"
            for it in htmlmd.list_items(b.html) or [b.md]:
                pieces.append((it, b))
    entries: list[str] = []
    owners: list[Block] = []
    for it, b in pieces:
        before = len(entries)
        entries = split_references(entries + [it]) if entries else split_references([it])
        if len(entries) > before:
            owners.append(b)
    # re-split the whole list once (numbering style is decided globally)
    joined = split_references([it for it, _ in pieces])
    owner_of = {}
    for it, b in pieces:
        owner_of.setdefault(it.strip(), b)
    for n, e in enumerate(joined):
        ob = None
        for it, b in pieces:
            if e.startswith(it.strip()[:40]):
                ob = b
                break
        ob = ob or (pieces[0][1] if pieces else None)
        refs.append({"id": f"r{n + 1:03d}", "text": e, "block_id": ob.id if ob else None,
                     "page": ob.page if ob else None})
    by_block: dict[str, list[str]] = {}
    for r in refs:
        by_block.setdefault(r["block_id"], []).append(r["text"])
    for b in flow:
        if b.role == "reference_entry":
            b.items = by_block.get(b.id, [])
    return refs


def _subfigs(fig: Block, flow: list[Block], tl: TextLayer | None) -> None:
    if tl is None or not tl.usable:
        return
    labels: list[str] = []
    for _bb, line in tl.lines_in(fig.bbox):
        for m in _SUBFIG.finditer(line):
            if len(m.group(2).strip()) < 2:      # a bare "(a)" carries no caption text
                continue
            labels.append(f"({m.group(1)}) {m.group(2).strip()}")
    if not labels:
        return
    page_text = norm(" ".join(b.text for b in flow if b.page == fig.page and b.role != "figure"))
    keep = []
    for s in dict.fromkeys(labels):
        ns = norm(s)
        if len(ns) > 4 and ns in page_text:
            continue
        keep.append(s)
    if keep:
        fig.subcaptions = keep
        fig.flags.append("subcaptions_from_textlayer")
