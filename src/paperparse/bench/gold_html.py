"""Layout-independent gold (``gold.json``) from LaTeXML HTML (DESIGN §16.2, §16.3).

The input is the LaTeXML rendering of an arXiv paper (arxiv.org/html or ar5iv).
Downloaded HTML is untrusted data: it is only parsed (BeautifulSoup + lxml),
never executed or followed.

All selection is by LaTeXML class-token membership, because arxiv.org/html and
ar5iv emit different tag names for the same constructs.  The parser is
tolerant: a node with an unexpected structure is skipped and counted in
``ParseStats.skipped``; it never raises for the whole document.

CLI::

    python -m paperparse.bench.gold_html --paper ID [ID ...] | --all
"""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag
from bs4.element import Comment, Declaration, Doctype, ProcessingInstruction

from paperparse.bench.schema import (
    GoldAuthor,
    GoldCell,
    GoldCitation,
    GoldDoc,
    GoldElement,
    GoldEquation,
    GoldFigure,
    GoldFootnote,
    GoldReference,
    GoldTable,
)
from paperparse.bench.tablegrid import MAX_POSITIONS

__all__ = ["MATH", "CITE", "REF", "ParseStats", "node_text", "fragments", "parse_html",
           "parse_html_with_stats", "main"]

MATH = "￼"  # one per ltx_Math node
CITE = "￻"  # wraps the rendered text of an ltx_cite
REF = "￺"  # wraps the rendered text of an ltx_ref cross-reference
_MARKERS = MATH + CITE + REF

# Sectioning classes -> level outside appendices.
_SECTION_LEVEL = {"ltx_section": 1, "ltx_subsection": 2, "ltx_subsubsection": 3,
                  "ltx_paragraph": 4}
_SECTION_CLASSES = frozenset(_SECTION_LEVEL) | {"ltx_appendix"}
# Containers whose text is never emitted as elements.
_FLOAT_CLASSES = frozenset({"ltx_figure", "ltx_table", "ltx_float"})
_NO_ELEMENT_CLASSES = _FLOAT_CLASSES | {
    "ltx_note", "ltx_bibliography", "ltx_TOC", "ltx_tabular", "ltx_authors",
    "ltx_title_document", "ltx_Math", "ltx_equation", "ltx_equationgroup",
    "ltx_page_footer", "ltx_page_header", "ltx_dates", "ltx_classification",
    "ltx_caption", "ltx_ERROR",
}
# Ancestors that define "the paragraph" for context_before.
_CONTEXT_CLASSES = ("ltx_p", "ltx_td", "ltx_th", "ltx_caption", "ltx_title",
                    "ltx_personname", "ltx_contact", "ltx_bibblock")
_BLOCK_TAGS = frozenset({"p", "div", "li", "ul", "ol", "dl", "dt", "dd", "table", "tbody",
                         "thead", "tfoot", "tr", "td", "th", "section", "figure",
                         "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "br",
                         "blockquote", "article", "header", "footer", "nav"})
_IGNORED_STRINGS = (Comment, Declaration, Doctype, ProcessingInstruction)

_WS = re.compile(r"\s+")
# A publication year; digits inside identifiers ("arXiv:1905.01969", "10.1109/2016.12")
# are not years.
_YEAR = re.compile(r"(?<![\d.:/])(?:19|20)\d{2}[a-z]?(?!\d|[.:/]\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_EMAIL_BRACES = re.compile(r"\{([^{}]*)\}\s*@\s*([\w-]+(?:\.[\w-]+)+)")
_EMAIL_LOCAL = re.compile(r"^[\w.+-]+$")
_SENTENCE_END = re.compile(r"(?<=[.!?]) (?=[A-ZÀ-ÖØ-Þ])")
_SPLIT_FRAGMENTS = re.compile(
    rf"{CITE}[^{CITE}]*{CITE}|{REF}[^{REF}]*{REF}|{MATH}|[{_MARKERS}]"
)
_NAME_SPLIT = re.compile(r",|&|\s+and\s+|^and\s+", re.IGNORECASE)
# A br-separated line inside ltx_personname that is an affiliation / note, not names.
_AFFIL_WORDS = re.compile(
    r"\b(?:research|university|universit[àäé]t?|institute?|institut|laborator(?:y|ies)|lab|"
    r"labs|team|inc|corp(?:oration)?|company|ltd|gmbh|department|dept|school|college|"
    r"cent(?:er|re)|faculty|academy|group|google|microsoft|facebook|meta|deepmind|openai|"
    r"brain|equal|contribution|advising|work done)\b", re.IGNORECASE)
_NAME_JUNK = re.compile(r"[0-9*†‡§¶∗⋆✝♠♣♡♢♦♥#♮♭⋄◇△▽∘•]")
_PUNCT = set(string.punctuation) | set("–—‘’“”…·•")
_BR = "\x00BR\x00"


@dataclass
class ParseStats:
    skipped: int = 0
    skipped_where: list[str] = field(default_factory=list)
    tables_skipped_oversize: int = 0  # tables whose spans cover > MAX_POSITIONS positions

    def skip(self, where: str) -> None:
        self.skipped += 1
        if len(self.skipped_where) < 50:
            self.skipped_where.append(where)


# ---------------------------------------------------------------- helpers

def _classes(node: Tag) -> list[str]:
    cls = node.get("class")
    if cls is None:
        return []
    if isinstance(cls, str):
        return cls.split()
    return list(cls)


def _has(node: object, cls: str) -> bool:
    return isinstance(node, Tag) and cls in _classes(node)


def _has_any(node: object, classes: Iterable[str]) -> bool:
    if not isinstance(node, Tag):
        return False
    own = _classes(node)
    return any(c in own for c in classes)


def _find_all(node: Tag, cls: str) -> list[Tag]:
    return [t for t in node.find_all(True) if cls in _classes(t)]


def _find(node: Tag, cls: str) -> Tag | None:
    for t in node.find_all(True):
        if cls in _classes(t):
            return t
    return None


def _ancestor(node: Tag, classes: Iterable[str], stop: Tag | None = None) -> Tag | None:
    classes = tuple(classes)
    for p in node.parents:
        if p is stop:
            return None
        if _has_any(p, classes):
            return p
    return None


def _collapse(text: str) -> str:
    return _WS.sub(" ", text).strip()


# ---------------------------------------------------------------- text extraction

class _Stop(Exception):
    pass


def _render(node: Tag | NavigableString, out: list[str], *, stop: Tag | None,
            inner: bool, skip: frozenset[str], any_math: bool = False) -> None:
    """Append the text of `node` to `out` with the module's markers. `any_math`: every
    MathML ``<math>`` element counts as math, also one without the ``ltx_Math`` class
    (LaTeXML marks math it could not parse ``ltx_math_unparsed``; its text would be the
    MathML rendering followed by the TeX annotation, e.g. "4×4\\times")."""
    if isinstance(node, NavigableString):
        if not isinstance(node, _IGNORED_STRINGS):
            out.append(str(node))
        return
    if not isinstance(node, Tag):
        return
    if node is stop:
        raise _Stop
    if node.name in ("script", "style", "template", "noscript"):
        return
    cls = _classes(node)
    if "ltx_note" in cls or "ltx_ERROR" in cls:
        return
    if skip and any(c in skip for c in cls):
        return
    if "ltx_Math" in cls or (any_math and node.name == "math"):
        out.append(MATH)
        return
    if not inner:
        if "ltx_tag" in cls:
            return
        mark = CITE if "ltx_cite" in cls else REF if "ltx_ref" in cls else None
        if mark is not None:
            out.append(mark)
            for child in node.children:
                _render(child, out, stop=stop, inner=True, skip=skip, any_math=any_math)
            out.append(mark)
            return
    block = node.name in _BLOCK_TAGS
    if block:
        out.append(" ")
    for child in node.children:
        _render(child, out, stop=stop, inner=inner, skip=skip, any_math=any_math)
    if block:
        out.append(" ")


def _text(node: Tag, *, skip: Iterable[str] = (), any_math: bool = False) -> str:
    out: list[str] = []
    _render(node, out, stop=None, inner=False, skip=frozenset(skip), any_math=any_math)
    return _collapse("".join(out))


def node_text(node: Tag) -> str:
    """Text of a LaTeXML node with math/cite/ref markers (see module docs)."""
    return _text(node)


def _running_text(node: Tag, skip: Iterable[str] = ()) -> str:
    """Text of running text (paragraphs, list items): every MathML ``<math>`` element is
    the MATH marker, also LaTeXML's ``ltx_math_unparsed`` math, whose text would be its
    MathML rendering followed by the TeX source, which the PDF does not print (PKG-85)."""
    return _text(node, skip=skip, any_math=True)


def _context_before(container: Tag, target: Tag, n_words: int = 8) -> str:
    """Up to ``n_words`` words preceding ``target`` inside ``container``, cut at the
    nearest math/cite/ref marker to the left."""
    out: list[str] = []
    try:
        # running text: unparsed math is math (as in `_running_text`)
        _render(container, out, stop=target, inner=False, skip=frozenset(), any_math=True)
    except _Stop:
        pass
    text = "".join(out)
    cut = max(text.rfind(m) for m in _MARKERS)
    if cut >= 0:
        text = text[cut + 1:]
    words = text.split()
    return " ".join(words[-n_words:])


def _context_container(node: Tag) -> Tag:
    return _ancestor(node, _CONTEXT_CLASSES) or node.parent or node


def _is_punct_token(tok: str) -> bool:
    return all(ch in _PUNCT or not ch.isalnum() for ch in tok)


def fragments(text: str) -> list[str]:
    """Marker-free runs of >= 5 words (split at math, cite/ref groups and sentence ends)."""
    out: list[str] = []
    for chunk in _SPLIT_FRAGMENTS.split(text):
        for piece in _SENTENCE_END.split(chunk):
            toks = piece.split()
            while toks and _is_punct_token(toks[0]):
                toks.pop(0)
            while toks and _is_punct_token(toks[-1]):
                toks.pop()
            if len(toks) >= 5:
                out.append(" ".join(toks))
    return out


# ---------------------------------------------------------------- parser

class _Ids:
    def __init__(self) -> None:
        self.seen: set[str] = set()
        self.n = 0

    def make(self, node: Tag | None, prefix: str) -> str:
        self.n += 1
        base = node.get("id") if node is not None else None
        if not isinstance(base, str) or not base:
            base = f"{prefix}{self.n}"
        return self.unique(base)

    def unique(self, base: str) -> str:
        """`base`, or `base-2`, `base-3`, ... when taken; the result is reserved. Every
        emitted id (split-table ids included) goes through here."""
        out = base
        k = 2
        while out in self.seen:
            out = f"{base}-{k}"
            k += 1
        self.seen.add(out)
        return out


@dataclass
class _ElementSrc:
    element_id: str
    nodes: list[Tag]


class _Parser:
    def __init__(self, soup: BeautifulSoup, stats: ParseStats) -> None:
        self.soup = soup
        self.stats = stats
        self.root: Tag = (next((t for t in soup.find_all(True)
                                if "ltx_document" in _classes(t)), None)
                          or soup.body or soup)
        self.ids = _Ids()
        self.elements: list[GoldElement] = []
        self.sources: list[_ElementSrc] = []
        self.bib_ids: set[str] = set()

    # ------------------------------------------------ guarded iteration
    def _guard(self, items: Iterable[Tag], fn: Callable[[Tag], None], where: str) -> None:
        for it in items:
            try:
                fn(it)
            except Exception:  # noqa: BLE001 - tolerant by design
                self.stats.skip(f"{where}:{it.get('id', '?') if isinstance(it, Tag) else '?'}")

    # ------------------------------------------------ elements
    def _section_title(self, sec: Tag) -> Tag | None:
        for t in sec.find_all(True):
            if _has_any(t, _SECTION_CLASSES) and t is not sec:
                return None
            if "ltx_title" in _classes(t):
                return t
        return None

    def _emit(self, kind: str, node: Tag, srcs: list[Tag], text: str, path: list[str],
              level: int | None, number: str | None, in_app: bool) -> None:
        if not text:
            return
        eid = self.ids.make(node, "el")
        self.elements.append(GoldElement(
            id=eid, kind=kind, section_path=list(path), level=level,  # type: ignore[arg-type]
            number=number, text=text, fragments=fragments(text), in_appendix=in_app))
        self.sources.append(_ElementSrc(eid, srcs))

    def _item_paragraphs(self, item: Tag) -> list[Tag]:
        out: list[Tag] = []
        for p in item.find_all(True):
            if "ltx_p" not in _classes(p):
                continue
            if _ancestor(p, ("ltx_item",)) is not item:
                continue
            if _ancestor(p, _NO_ELEMENT_CLASSES | {"ltx_p"}, stop=item) is not None:
                continue
            out.append(p)
        return out

    def _walk(self, node: Tag, path: list[str], in_app: bool, depth: int,
              in_abstract: bool, in_item: bool) -> None:
        for child in list(node.children):
            if not isinstance(child, Tag):
                continue
            try:
                self._visit(child, path, in_app, depth, in_abstract, in_item)
            except Exception:  # noqa: BLE001
                self.stats.skip(f"element:{child.get('id', child.name)}")

    def _visit(self, node: Tag, path: list[str], in_app: bool, depth: int,
               in_abstract: bool, in_item: bool) -> None:
        cls = _classes(node)
        sec_cls = next((c for c in cls if c in _SECTION_CLASSES), None)
        if sec_cls is not None:
            app = in_app or sec_cls == "ltx_appendix"
            level = depth + 1 if app else _SECTION_LEVEL.get(sec_cls, depth + 1)
            title_node = self._section_title(node)
            new_path = path
            if title_node is not None:
                title = node_text(title_node)
                tag = next((t for t in title_node.find_all(True)
                            if "ltx_tag" in _classes(t)), None)
                number = _collapse(tag.get_text()).rstrip(".:") or None if tag else None
                if title:
                    new_path = [*path, title]
                    self._emit("heading", node, [], title, new_path, level, number, app)
            else:
                self.stats.skip(f"untitled-section:{node.get('id', '?')}")
            for child in list(node.children):
                if child is title_node or not isinstance(child, Tag):
                    continue
                try:
                    self._visit(child, new_path, app, depth + 1, in_abstract, in_item)
                except Exception:  # noqa: BLE001
                    self.stats.skip(f"element:{child.get('id', child.name)}")
            return
        if any(c in _NO_ELEMENT_CLASSES for c in cls):
            return
        if "ltx_abstract" in cls:
            self._walk(node, path, in_app, depth, True, in_item)
            return
        if "ltx_item" in cls:
            paras = self._item_paragraphs(node)
            if paras:
                text = _collapse(" ".join(_running_text(p) for p in paras))
            else:
                text = _running_text(node, skip=("ltx_itemize", "ltx_enumerate",
                                                  "ltx_description"))
            self._emit("list_item", node, paras, text, path, None, None, in_app)
            self._walk(node, path, in_app, depth, in_abstract, True)
            return
        if "ltx_p" in cls:
            if not in_item:
                kind = "abstract" if in_abstract else "paragraph"
                self._emit(kind, node, [node], _running_text(node), path, None, None,
                           in_app)
            return
        if "ltx_title" in cls and in_abstract:
            return
        self._walk(node, path, in_app, depth, in_abstract, in_item)

    # ------------------------------------------------ title / authors
    def title(self) -> str:
        t = next((x for x in self.root.find_all(True)
                  if "ltx_title_document" in _classes(x)), None)
        if t is None:
            t = next((x for x in self.soup.find_all(True)
                      if "ltx_title_document" in _classes(x)), None)
        return node_text(t) if t is not None else ""

    @staticmethod
    def _names(person: Tag) -> list[str]:
        out: list[str] = []
        _collect_name_text(person, out)
        raw = "".join(out)
        names: list[str] = []
        for line in raw.split(_BR):
            if _AFFIL_WORDS.search(line):  # an affiliation / note line, not names
                continue
            for piece in _NAME_SPLIT.split(line):
                name = _NAME_JUNK.sub("", piece)
                name = _collapse(name)
                name = re.sub(r"^[^\w]+", "", name)
                name = re.sub(r"[^\w.]+$", "", name)
                if name and name[0].isupper():
                    names.append(name)
        return names

    @staticmethod
    def _emails(block: Tag) -> list[str]:
        text = _email_text(block)
        found: list[tuple[int, int, str]] = []  # (position, order within braces, email)
        spans: list[tuple[int, int]] = []
        for m in _EMAIL_BRACES.finditer(text):
            locals_ = [x.strip().strip(_LOCAL_JUNK) for x in m.group(1).split(",")]
            if locals_ and all(_EMAIL_LOCAL.match(x) for x in locals_):
                found.extend((m.start(), k, f"{x}@{m.group(2)}")
                             for k, x in enumerate(locals_))
                spans.append(m.span())
        for m in _EMAIL.finditer(text):
            if any(a <= m.start() < b for a, b in spans):
                continue
            found.append((m.start(), 0, m.group(0).rstrip(".")))
        uniq: list[str] = []
        for _, _, e in sorted(found):
            if e not in uniq:
                uniq.append(e)
        return uniq

    def authors(self) -> list[GoldAuthor]:
        blocks = [b for b in self.root.find_all(True) if "ltx_authors" in _classes(b)]
        if not blocks:
            return []
        block = blocks[0]
        groups: list[tuple[list[str], list[str]]] = []  # (names, emails) per creator
        creators = [c for c in block.find_all(True) if "ltx_creator" in _classes(c)]
        seen_persons: set[int] = set()
        for c in creators:
            names: list[str] = []
            for p in c.find_all(True):
                if "ltx_personname" in _classes(p):
                    seen_persons.add(id(p))
                    names.extend(self._names(p))
            groups.append((names, self._emails(c)))
        loose = [p for p in block.find_all(True)
                 if "ltx_personname" in _classes(p) and id(p) not in seen_persons]
        for p in loose:
            groups.append((self._names(p), []))
        all_names = [n for names, _ in groups for n in names]
        if not all_names:
            return []
        per_creator_ok = all(len(em) == len(names) for names, em in groups if em)
        assigned: list[list[str]] = []
        if per_creator_ok:
            for names, em in groups:
                assigned.extend([[e] for e in em] if em else [[] for _ in names])
        else:
            assigned = _assign_emails(all_names, self._emails(block))
        return [GoldAuthor(name=n, emails=e) for n, e in zip(all_names, assigned)]

    # ------------------------------------------------ floats
    def _captions(self, flt: Tag, float_classes: Iterable[str]) -> list[tuple[str, str]]:
        """(label, caption) of every caption owned by ``flt`` (not by a nested float)."""
        float_classes = tuple(float_classes)
        out: list[tuple[str, str]] = []
        for cap in flt.find_all(True):
            if "ltx_caption" not in _classes(cap):
                continue
            if _ancestor(cap, float_classes) is not flt:
                continue
            tag = next((t for t in cap.find_all(True) if "ltx_tag" in _classes(t)), None)
            label = _collapse(tag.get_text()).rstrip(":.").strip() if tag else ""
            out.append((label, node_text(cap)))
        return out

    def _caption(self, flt: Tag, float_classes: Iterable[str]) -> tuple[str, str] | None:
        caps = self._captions(flt, float_classes)
        return caps[0] if caps else None

    def figures(self) -> list[GoldFigure]:
        out: list[GoldFigure] = []

        def one(f: Tag) -> None:
            if _ancestor(f, ("ltx_figure",)) is not None:
                return
            in_app = _ancestor(f, ("ltx_appendix",)) is not None
            cap = self._caption(f, ("ltx_figure",))
            if cap is None:
                # A caption-less container of captioned panels (LaTeXML "ltx_flex_figure"
                # for side-by-side \begin{minipage}...\caption): each tagged panel caption
                # is its own figure.
                panels = [g for g in f.find_all(True) if "ltx_figure" in _classes(g)
                          and _ancestor(g, ("ltx_figure",)) is f]
                caps = [(g, self._caption(g, ("ltx_figure",))) for g in panels]
                caps = [(g, c) for g, c in caps if c is not None and c[0]]
                if caps:
                    for g, (label, caption) in caps:
                        out.append(GoldFigure(id=self.ids.make(g, "fig"), label=label,
                                              caption=caption, in_appendix=in_app))
                    return
            label, caption = cap or ("", "")
            out.append(GoldFigure(id=self.ids.make(f, "fig"), label=label, caption=caption,
                                  in_appendix=in_app))

        self._guard(_find_all(self.root, "ltx_figure"), one, "figure")
        return out

    def tables(self) -> list[GoldTable]:
        out: list[GoldTable] = []

        def one(flt: Tag) -> None:
            tabulars = [t for t in flt.find_all(True)
                        if "ltx_tabular" in _classes(t)
                        and _ancestor(t, ("ltx_table",)) is flt
                        and _ancestor(t, ("ltx_tabular",), stop=flt) is None]
            if not tabulars:
                return
            cap = self._caption(flt, ("ltx_table",))
            label, caption = cap or ("", "")
            parent = flt
            while not label:  # sub-table without its own tag: inherit from an outer float
                parent = _ancestor(parent, ("ltx_table",))
                if parent is None:
                    break
                label = (self._caption(parent, ("ltx_table",)) or ("", ""))[0]
                if not caption:
                    caption = (self._caption(parent, ("ltx_table",)) or ("", ""))[1]
            # Side-by-side tables (two \\caption in one float): LaTeXML merges them into
            # one float with one caption per tabular -> pair them in document order.
            caps = self._captions(flt, ("ltx_table",))
            paired = len(tabulars) > 1 and len(caps) == len(tabulars)
            base = self.ids.make(flt, "tab")
            in_app = _ancestor(flt, ("ltx_appendix",)) is not None
            for i, tab in enumerate(tabulars):
                try:
                    tid = base if len(tabulars) == 1 else self.ids.unique(f"{base}{_suffix(i)}")
                    lab, capt = caps[i] if paired else (label, caption)
                    out.append(_table(tab, tid, lab, capt, in_app))
                except _Oversize:
                    self.stats.tables_skipped_oversize += 1
                    self.stats.skip(f"tabular-oversize:{tab.get('id', '?')}")
                except Exception:  # noqa: BLE001
                    self.stats.skip(f"tabular:{tab.get('id', '?')}")

        self._guard(_find_all(self.root, "ltx_table"), one, "table")
        return out

    # ------------------------------------------------ footnotes
    def footnotes(self) -> list[GoldFootnote]:
        out: list[GoldFootnote] = []
        top = self.root

        def one(note: Tag) -> None:
            content = _find(note, "ltx_note_content")
            if content is None:
                raise ValueError("no ltx_note_content")
            mark_node = _find(note, "ltx_note_mark")
            mark = _collapse(mark_node.get_text()) if mark_node is not None else ""
            text = _text(content, skip=("ltx_note_mark", "ltx_note_type"))
            if _ancestor(note, ("ltx_authors", "ltx_title_document")) is not None:
                where = "author"
            elif _ancestor(note, ("ltx_table",)) is not None:
                where = "table"
            else:
                where = "body"
            ctx = _context_before(_context_container(note), note)
            out.append(GoldFootnote(id=self.ids.make(note, "fn"), mark=mark, text=text,
                                    context_before=ctx, in_=where))  # type: ignore[arg-type]

        notes = [n for n in top.find_all(True)
                 if "ltx_note" in _classes(n) and "ltx_role_footnote" in _classes(n)]
        self._guard(notes, one, "footnote")
        return out

    # ------------------------------------------------ equations
    def equations(self) -> list[GoldEquation]:
        out: list[GoldEquation] = []

        def add(rows: list[Tag], id_node: Tag | None) -> None:
            number: str | None = None
            latex: list[str] = []
            for r in rows:
                for t in r.find_all(True):
                    tc = _classes(t)
                    if "ltx_Math" in tc:
                        alt = t.get("alttext")
                        if isinstance(alt, str) and alt.strip():
                            latex.append(alt.strip())
                    elif number is None and "ltx_tag_equation" in tc:
                        number = _collapse(t.get_text()).strip("() ") or None
            out.append(GoldEquation(id=self.ids.make(id_node, "eq"), number=number,
                                    latex=" ".join(latex)))

        def one(node: Tag) -> None:
            cls = _classes(node)
            if "ltx_equationgroup" in cls:
                if _ancestor(node, ("ltx_equationgroup",)) is not None:
                    return
                groups: list[list[Tag]] = []
                for r in node.find_all(True):
                    rc = _classes(r)
                    if not ("ltx_equation" in rc or "ltx_eqn_row" in rc):
                        continue
                    if _ancestor(r, ("ltx_equation", "ltx_eqn_row"), stop=node) is not None:
                        continue
                    if "ltx_equation" in rc or not groups:
                        groups.append([r])
                    else:
                        groups[-1].append(r)
                for rows in groups:
                    first = rows[0]
                    id_node = first if first.get("id") else (
                        first.parent if isinstance(first.parent, Tag)
                        and first.parent is not node and first.parent.get("id") else None)
                    add(rows, id_node)
                return
            # standalone equation: outermost ltx_equation not inside a group
            if _ancestor(node, ("ltx_equation", "ltx_equationgroup")) is not None:
                return
            add([node], node)

        nodes = [n for n in self.root.find_all(True)
                 if _has_any(n, ("ltx_equation", "ltx_equationgroup"))]
        self._guard(nodes, one, "equation")
        return out

    # ------------------------------------------------ references
    def references(self) -> list[GoldReference]:
        out: list[GoldReference] = []

        def one(item: Tag) -> None:
            rid = item.get("id")
            if not isinstance(rid, str) or not rid:
                raise ValueError("bibitem without id")
            tag = next((t for t in item.find_all(True)
                        if "ltx_tag_bibitem" in _classes(t)), None)
            label = _collapse(tag.get_text()) if tag is not None else ""
            blocks = [b for b in item.find_all(True) if "ltx_bibblock" in _classes(b)]
            raw = _collapse(" ".join(node_text(b) for b in blocks))
            years = _YEAR.findall(raw)
            year = years[-1] if years else None
            title = _bib_title(item)
            self.bib_ids.add(rid)
            out.append(GoldReference(
                id=rid, index=len(out), label=label, raw=raw, title=title, year=year,
                first_author_surname=None,
                fields_source="html" if (year or title) else "none"))

        self._guard(_find_all(self.root, "ltx_bibitem"), one, "bibitem")
        return out

    # ------------------------------------------------ citations
    def citations(self) -> list[GoldCitation]:
        out: list[GoldCitation] = []
        excluded = ("ltx_note", "ltx_caption", "ltx_tabular", "ltx_table", "ltx_figure",
                    "ltx_float")
        for src in self.sources:
            for p in src.nodes:
                for cite in p.find_all(True):
                    if "ltx_cite" not in _classes(cite):
                        continue
                    try:
                        if _ancestor(cite, excluded, stop=p) is not None:
                            continue
                        refs: list[str] = []
                        for a in cite.find_all("a"):
                            if "ltx_ref" not in _classes(a):
                                continue
                            href = a.get("href")
                            if not isinstance(href, str) or "#" not in href:
                                continue
                            frag = href.split("#", 1)[1]
                            if frag in self.bib_ids and frag not in refs:
                                refs.append(frag)
                        if not refs:
                            continue
                        out.append(GoldCitation(
                            id=f"cit{len(out) + 1}", context_before=_context_before(p, cite),
                            ref_ids=refs, element_id=src.element_id))
                    except Exception:  # noqa: BLE001
                        self.stats.skip(f"cite:{src.element_id}")
        return out

    # ------------------------------------------------ urls
    def urls(self) -> list[str]:
        out: list[str] = []
        for a in self.soup.find_all("a"):
            href = a.get("href")
            if not isinstance(href, str):
                continue
            href = href.strip()
            if not href.lower().startswith("http"):
                continue
            if _excluded_url(href):
                continue
            if any(p.name == "footer" or "ltx_page_footer" in _classes(p) for p in a.parents
                   if isinstance(p, Tag)):
                continue
            if href not in out:
                out.append(href)
        return out


_LOCAL_JUNK = " \u00a0~\u02dc"  # "~" / small tilde left over from LaTeX ties in brace lists


def _bib_title(item: Tag) -> str | None:
    """The title LaTeXML marked in a bibliography item it formatted itself (no ``.bbl``):
    the text of the item's ``ltx_bib_title`` element, outer quotes and punctuation removed
    (as ``gold_bbl`` cleans a ``.bbl`` title). None without that element, or when the
    title holds math or a citation (no printed string to search for) (PKG-85). A ``.bbl``
    title, when ``gold_bbl`` finds one, replaces it."""
    node = next((t for t in item.find_all(True) if "ltx_bib_title" in _classes(t)), None)
    if node is None:
        return None
    text = _text(node, any_math=True)
    if MATH in text or CITE in text:
        return None
    text = _collapse(text.replace(REF, "")).strip(" .,;:\u201c\u201d\"")
    return text or None


def _email_text(node: Tag) -> str:
    """Text of `node` for email search, without ``ltx_contact_name`` labels ("Email: ")."""
    out: list[str] = []
    for st in node.find_all(string=True):
        if isinstance(st, _IGNORED_STRINGS):
            continue
        if any(isinstance(p, Tag) and "ltx_contact_name" in _classes(p) for p in st.parents):
            continue
        out.append(str(st))
    return " ".join(out)


def _fold(s: str) -> str:
    """Lowercase ASCII letters only (accents stripped)."""
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s.lower() if "a" <= ch <= "z")


def _email_name_score(local: str, name: str) -> int:
    """How well an email local part matches an author name (0 = no match).

    Recognizes the usual schemes: ``first.last``, ``flast``, ``firstl``, ``last``,
    ``first``, prefix-of-first + prefix-of-last (``kahe`` = Kaiming He, ``yeshe`` =
    Yelong Shen), ``f<middle>last`` (``sqren``) and initials (``rbg``).
    """
    toks = [_fold(t) for t in re.split(r"[\s-]+", name)]
    toks = [t for t in toks if t]
    parts = [_fold(x) for x in re.split(r"[._+-]", local)]
    parts = [x for x in parts if x]
    if not toks or not parts:
        return 0
    first, last = toks[0], toks[-1]
    last_full = "".join(toks[1:]) if len(toks) > 1 else last  # "allen-zhu" -> "allenzhu"
    cands = {"".join(parts)}
    if len(parts) > 1:  # "v-xiangz": also try each part on its own
        cands.update(parts)
    best = 0
    for lp in cands:
        if len(toks) == 1:
            best = max(best, len(first) if lp == first else 0)
            continue
        for ln in {last, last_full}:
            if lp in (first + ln, first[0] + ln, ln + first, ln):
                best = max(best, 10 + len(ln))
            if lp == first:
                best = max(best, 8)
            for i in range(1, len(first) + 1):
                if not lp.startswith(first[:i]):
                    break
                rest = lp[i:]
                if rest and ln.startswith(rest) and (i >= 2 or len(rest) >= 2):
                    best = max(best, 5 + i + len(rest))
            if len(ln) >= 2 and lp.endswith(ln) and lp[0] == first[0] and len(lp) - len(ln) <= 3:
                best = max(best, 4 + len(ln))
        initials = "".join(t[0] for t in toks)
        if lp == initials or (2 <= len(lp) <= 4 and lp[0] == first[0] and lp[-1] == last[0]):
            best = max(best, 2)
    return best


def _assign_emails(names: list[str], emails: list[str]) -> list[list[str]]:
    """Assign each email to the author whose name its local part matches best.

    An email is assigned only when its best-scoring author is unique; the rest fall back
    to position (when every email is unmatched and the counts agree) or to the first
    author.
    """
    out: list[list[str]] = [[] for _ in names]
    unmatched: list[str] = []
    for em in emails:
        local = em.split("@", 1)[0]
        scores = [_email_name_score(local, n) for n in names]
        top = max(scores, default=0)
        if top > 0 and scores.count(top) == 1:
            out[scores.index(top)].append(em)
        else:
            unmatched.append(em)
    if not unmatched:
        return out
    if len(unmatched) == len(emails) and len(emails) == len(names):
        return [[e] for e in emails]
    out[0].extend(unmatched)
    return out


def _collect_name_text(node: Tag, out: list[str]) -> None:
    for child in node.children:
        if isinstance(child, NavigableString):
            if not isinstance(child, _IGNORED_STRINGS):
                out.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        cls = _classes(child)
        if child.name == "br":
            out.append(_BR)
            continue
        if child.name == "sup" or any(c in cls for c in ("ltx_note", "ltx_sup", "ltx_ERROR",
                                                          "ltx_note_mark", "ltx_tag")):
            continue
        if "ltx_Math" in cls:
            continue
        _collect_name_text(child, out)


def _excluded_url(href: str) -> bool:
    try:
        parts = urlsplit(href)
    except ValueError:
        return True
    host = (parts.hostname or "").lower()
    if host in ("arxiv.org", "ar5iv.org", "ar5iv.labs.arxiv.org") or \
            host.endswith(".arxiv.org") or host.endswith(".ar5iv.org"):
        return True
    low = href.lower()
    return "creativecommons.org" in host or "license" in low or "licence" in low


class _Oversize(ValueError):
    """A table whose cell spans would cover more than ``MAX_POSITIONS`` positions."""


def _table(tab: Tag, tid: str, label: str, caption: str, in_app: bool) -> GoldTable:
    rows = [r for r in tab.find_all(True)
            if "ltx_tr" in _classes(r) and _ancestor(r, ("ltx_tabular",)) is tab]
    # budget check from the cell spans alone, before any position is expanded
    total = 0
    for row in rows:
        for cell in row.find_all(True):
            cc = _classes(cell)
            if ("ltx_td" in cc or "ltx_th" in cc) and _ancestor(cell, ("ltx_tr",)) is row:
                total += _cell_span(cell, "rowspan") * _cell_span(cell, "colspan")
                if total > MAX_POSITIONS:
                    raise _Oversize(f"table {tid} covers more than {MAX_POSITIONS} positions")
    occupied: set[tuple[int, int]] = set()
    cells: list[GoldCell] = []
    row_cells: list[list[GoldCell]] = []
    for r_idx, row in enumerate(rows):
        in_head = False
        for p in row.parents:
            if p is tab or not isinstance(p, Tag):
                break
            if p.name == "thead" or "ltx_thead" in _classes(p):
                in_head = True
                break
        this_row: list[GoldCell] = []
        c = 0
        for cell in row.find_all(True):
            cc = _classes(cell)
            if not ("ltx_td" in cc or "ltx_th" in cc):
                continue
            if _ancestor(cell, ("ltx_tr",)) is not row:
                continue
            while (r_idx, c) in occupied:
                c += 1
            rs = _cell_span(cell, "rowspan")
            cs = _cell_span(cell, "colspan")
            for dr in range(rs):
                for dc in range(cs):
                    occupied.add((r_idx + dr, c + dc))
            # a table cell's math is any <math> element (also LaTeXML's unparsed math,
            # which lacks the ltx_Math class): it becomes the MATH placeholder, so the
            # cell is never a table_cell test string (PKG-45, H2)
            gc = GoldCell(r=r_idx, c=c, rs=rs, cs=cs, text=_text(cell, any_math=True),
                          has_math=(_find(cell, "ltx_Math") is not None
                                    or cell.find("math") is not None),
                          is_header="ltx_th" in cc or cell.name == "th" or in_head)
            cells.append(gc)
            this_row.append(gc)
            c += cs
        row_cells.append(this_row)
    n_rows = len(rows)
    if occupied:
        n_rows = max(len(rows), max(r for r, _ in occupied) + 1)
    n_cols = max((c for _, c in occupied), default=-1) + 1
    header_rows = 0
    for rc in row_cells:
        if rc and all(x.is_header for x in rc):
            header_rows += 1
        else:
            break
    nested = any("ltx_tabular" in _classes(t) for t in tab.find_all(True))
    return GoldTable(id=tid, label=label, caption=caption, n_rows=n_rows, n_cols=n_cols,
                     header_rows=header_rows, cells=cells, in_appendix=in_app, nested=nested)


def _suffix(i: int) -> str:
    return chr(ord("a") + i) if i < 26 else f"z{i}"


def _span(v: object) -> int:
    try:
        n = int(str(v).strip()) if v is not None else 1
    except ValueError:
        return 1
    return max(1, min(n, 1000))


# LaTeXML writes a span of a table written as span elements as a class
# (``ltx_rowspan ltx_rowspan_6``) instead of the attribute (PKG-103)
_SPAN_CLASS = {"rowspan": re.compile(r"^ltx_rowspan_([0-9]+)$"),
               "colspan": re.compile(r"^ltx_colspan_([0-9]+)$")}


def _cell_span(cell: Tag, kind: str) -> int:
    """Row (``kind`` = "rowspan") or column span of a table cell: the attribute when it is
    present and an integer, else the numbered class ``ltx_<kind>_<N>`` with N >= 1, else 1.
    A bare ``ltx_rowspan`` / ``ltx_colspan`` class gives 1. Clamped as ``_span``."""
    v = cell.get(kind)
    if v is not None:
        try:
            int(str(v).strip())
        except ValueError:
            pass
        else:
            return _span(v)
    for c in _classes(cell):
        m = _SPAN_CLASS[kind].match(c)
        if m and int(m.group(1)) >= 1:
            return _span(m.group(1))
    return 1


# ---------------------------------------------------------------- public API

def parse_html_with_stats(html: str, *, paper_id: str, arxiv_id: str,
                          source_url: str) -> tuple[GoldDoc, ParseStats]:
    stats = ParseStats()
    soup = BeautifulSoup(html, "lxml")
    p = _Parser(soup, stats)

    def safe(fn: Callable[[], object], default: object, where: str) -> object:
        try:
            return fn()
        except Exception:  # noqa: BLE001
            stats.skip(where)
            return default

    title = safe(p.title, "", "title")
    authors = safe(p.authors, [], "authors")
    safe(lambda: p._walk(p.root, [], False, 0, False, False), None, "elements")
    references = safe(p.references, [], "references")  # before citations (bib ids)
    doc = GoldDoc(
        paper_id=paper_id, arxiv_id=arxiv_id, html_source_url=source_url,
        title=title,  # type: ignore[arg-type]
        authors=authors,  # type: ignore[arg-type]
        elements=p.elements,
        tables=safe(p.tables, [], "tables"),  # type: ignore[arg-type]
        figures=safe(p.figures, [], "figures"),  # type: ignore[arg-type]
        footnotes=safe(p.footnotes, [], "footnotes"),  # type: ignore[arg-type]
        equations=safe(p.equations, [], "equations"),  # type: ignore[arg-type]
        references=references,  # type: ignore[arg-type]
        citations=safe(p.citations, [], "citations"),  # type: ignore[arg-type]
        urls=safe(p.urls, [], "urls"),  # type: ignore[arg-type]
        conversion_errors=sum(1 for t in soup.find_all(True) if "ltx_ERROR" in _classes(t)),
    )
    return doc, stats


def parse_html(html: str, *, paper_id: str, arxiv_id: str, source_url: str) -> GoldDoc:
    """Parse a LaTeXML HTML page into a :class:`GoldDoc`."""
    return parse_html_with_stats(html, paper_id=paper_id, arxiv_id=arxiv_id,
                                 source_url=source_url)[0]


# ---------------------------------------------------------------- CLI

def _summary(doc: GoldDoc, stats: ParseStats) -> str:
    n_frag = sum(len(e.fragments) for e in doc.elements)
    return (f"{doc.paper_id}: elements={len(doc.elements)} fragments={n_frag} "
            f"tables={len(doc.tables)} figures={len(doc.figures)} "
            f"footnotes={len(doc.footnotes)} equations={len(doc.equations)} "
            f"references={len(doc.references)} citations={len(doc.citations)} "
            f"conversion_errors={doc.conversion_errors} skipped={stats.skipped} "
            f"tables_skipped_oversize={stats.tables_skipped_oversize}")


def _iter_ids(args: argparse.Namespace) -> Iterator[str]:
    if args.all:
        from paperparse.bench.manifest import load_manifest

        for entry in load_manifest(args.manifest).papers:
            yield entry.paper_id
    else:
        yield from args.paper


def build_one(paper_id: str, papers_root: Path, gold_root: Path) -> str:
    pdir = papers_root / paper_id
    html_path = pdir / "html" / "index.html"
    meta_path = pdir / "meta.json"
    if not html_path.is_file() or not meta_path.is_file():
        return f"{paper_id}: skipped (not acquired)"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    html_art = (meta.get("artifacts") or {}).get("html") or {}
    if html_art.get("status", "ok") != "ok":
        return f"{paper_id}: skipped (html status {html_art.get('status')})"
    arxiv_id = str(meta.get("arxiv_id") or "")
    source_url = str(html_art.get("url") or "")
    html = html_path.read_text(encoding="utf-8", errors="replace")
    doc, stats = parse_html_with_stats(html, paper_id=paper_id, arxiv_id=arxiv_id,
                                       source_url=source_url)
    out = gold_root / paper_id / "gold.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc.model_dump_json(indent=1, by_alias=True) + "\n", encoding="utf-8")
    return _summary(doc, stats)


def main(argv: list[str] | None = None) -> int:
    from paperparse.bench.blind import (
        clear_generator_error, gold_root_for, is_blind, is_unattended, record_generator_error,
        split_map)
    from paperparse.bench.manifest import PAPERS_ROOT

    ap = argparse.ArgumentParser(prog="python -m paperparse.bench.gold_html",
                                 description="Build bench/gold/<id>/gold.json from LaTeXML HTML")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--paper", nargs="+", metavar="ID")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--manifest", default="bench/papers.yaml")
    ap.add_argument("--papers-root", type=Path, default=PAPERS_ROOT)
    ap.add_argument("--gold-root", type=Path, default=None,
                    help="default: bench/gold, bench/gold_gen for gen-split papers, "
                         "bench/gold_shadow for shadow-split papers")
    args = ap.parse_args(argv)
    rc = 0
    splits = split_map(args.manifest)
    for pid in _iter_ids(args):
        split = splits.get(pid, "dev")
        root = args.gold_root if args.gold_root is not None else gold_root_for(split)
        try:
            print(build_one(pid, args.papers_root, root))
            if is_unattended(split):
                clear_generator_error(root / pid, "gold_html")
        except Exception as e:  # noqa: BLE001
            if is_unattended(split):  # unattended build: the paper becomes unusable
                record_generator_error(root / pid, "gold_html", e)
            # blind splits: the exception class only, never content from the paper
            msg = type(e).__name__ if is_blind(split) else f"{type(e).__name__}: {e}"
            print(f"{pid}: FAILED ({msg})")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
