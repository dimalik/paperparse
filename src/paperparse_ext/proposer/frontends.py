"""Front ends: a model's native page output -> proposal elements (PKG-116 decision 1).

Ported from the PKG-114 reference adapter (`adapt.py`), chandra only: `fe_chandra` and the
HTML reader it calls, plus `math_delims` / `md_inline_text` (amendment 10a-2). The code is
copied unchanged except that elements carry no bounding box and no raw HTML (the proposal
record keeps `cat` and `text` only) and `_MATH_SPANS` is the core's single definition
(`paperparse.inline_overlay`). Model-format knowledge lives here, never in `paperparse`.
"""
from __future__ import annotations

import html as _html
import re
from html.parser import HTMLParser
from typing import Any

from paperparse.inline_overlay import _MATH_SPANS

__all__ = ["FRONT_ENDS", "fe_chandra", "html_parse", "html_text", "math_delims",
           "md_inline_text", "page_elements"]

_LONE_DOLLAR = re.compile(r"(?<!\\)\$")
_MD_LINK = re.compile(r"(?<!!)\[([^\[\]]*)\]\([^()\s]*\)")
_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?/?>")
_MD_ESCAPE = re.compile(r"\\([!\"#%&'()*+,\-./:;<=>?@\[\]^_`{|}~])")  # CommonMark, $ excluded


def math_delims(s: str) -> str:
    """Drop the delimiters of math spans (content verbatim); escape any other "$" so that
    clean_markdown_text keeps it (see the module docstring for the ruling)."""
    def inner(m: re.Match) -> str:
        body = next(g for g in m.groups() if g is not None)
        return "\x00" + body.replace("$", "\x01") + "\x00"
    t = _MATH_SPANS.sub(inner, s)
    parts = t.split("\x00")  # even: text, odd: math bodies (verbatim)
    for i in range(0, len(parts), 2):
        parts[i] = md_inline_text(parts[i])
    t = "\x00".join(parts)
    t = _LONE_DOLLAR.sub(r"\\$", t)
    return t.replace("\x00", "").replace("\x01", "\\$")


def md_inline_text(t: str) -> str:
    """Markdown inline markup outside math -> text (CommonMark semantics): a link shows its
    text, inline HTML tags are markup (content kept, <br> a line break), entities are
    decoded, a backslash before ASCII punctuation is an escape. Emphasis is left to
    baselines.clean_markdown_text."""
    t = _MD_LINK.sub(r"\1", t)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = _HTML_TAG.sub("", t)
    t = _html.unescape(t)
    # escaped characters are held as private-use placeholders until clean() has run the
    # emphasis cleanup, so "\\*a\\*" stays "*a*" (CommonMark: escaped, not emphasis)
    return _MD_ESCAPE.sub(lambda m: chr(_ESC_BASE + ord(m.group(1))), t)


_ESC_BASE = 0xE000
_ESC_BACK = {_ESC_BASE + c: chr(c) for c in range(33, 127)}


# ------------------------------------------------------------------ HTML (stdlib only)

class _Html(HTMLParser):
    """Text of an HTML fragment (inline <math> -> $..$, display math collected, <br> ->
    newline) and its tables as span-aware cell lists."""

    BLOCK = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "pre",
             "caption", "table", "thead", "tbody"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.tables: list[dict] = []
        self.displays: list[str] = []
        self.heading_level: int | None = None
        self._math: list[str] | None = None
        self._math_display = False
        self._tstack: list[dict] = []
        self._cell: dict | None = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "math":
            self._math = []
            self._math_display = (a.get("display") == "block")
            return
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6") and self.heading_level is None:
            self.heading_level = int(tag[1])
        if tag == "table":
            self._tstack.append({"rows": [], "thead": False})
            return
        if self._tstack:
            t = self._tstack[-1]
            if tag == "thead":
                t["thead"] = True
            elif tag == "tbody":
                t["thead"] = False
            elif tag == "tr":
                t["rows"].append({"cells": [], "thead": t["thead"]})
            elif tag in ("td", "th") and len(self._tstack) == 1:
                if not t["rows"]:
                    t["rows"].append({"cells": [], "thead": t["thead"]})

                def _span(v):
                    try:
                        return max(1, int(str(v).strip()))
                    except (TypeError, ValueError):
                        return 1
                self._cell = {"text": [], "th": tag == "th", "rs": _span(a.get("rowspan")),
                              "cs": _span(a.get("colspan"))}
                t["rows"][-1]["cells"].append(self._cell)
            return
        if tag == "br":
            self._emit("\n")
        elif tag in self.BLOCK:
            self._emit("\n")

    def handle_endtag(self, tag):
        if tag == "math" and self._math is not None:
            latex = "".join(self._math).strip()
            self._math = None
            if self._math_display:
                self.displays.append(latex)
                self._emit(f"\n$${latex}$$\n")
            else:
                self._emit(f"${latex}$")
            return
        if tag == "table" and self._tstack:
            t = self._tstack.pop()
            if not self._tstack:
                self.tables.append(t)
            return
        if tag in ("td", "th") and self._cell is not None and len(self._tstack) == 1:
            self._cell = None
            return
        if tag == "thead" and self._tstack:
            self._tstack[-1]["thead"] = False
            return
        if tag in self.BLOCK:
            self._emit("\n")

    def handle_data(self, data):
        if self._math is not None:
            self._math.append(data)
            return
        self._emit(data)

    def _emit(self, s: str) -> None:
        if self._math is not None:
            self._math.append(s)
        elif self._cell is not None:
            self._cell["text"].append(s)
        elif self._tstack:
            pass  # table structure text outside cells
        else:
            self.out.append(s)


def html_parse(fragment: str) -> _Html:
    p = _Html()
    p.feed(fragment or "")
    p.close()
    if p._tstack:  # unterminated <table>: keep the rows read so far, marked truncated
        t = p._tstack[0]
        t["truncated"] = True
        p._tstack.clear()
        p._cell = None
        p.tables.append(t)
    return p


def html_text(fragment: str) -> str:
    t = "".join(html_parse(fragment).out)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    return t.strip()


# ------------------------------------------------------------------ chandra

_CHANDRA = {"Caption": "caption", "Footnote": "footnote", "Equation-Block": "formula",
            "List-Group": "list_item", "Page-Header": "page_header", "Page-Footer": "page_footer",
            "Image": "picture", "Figure": "picture", "Diagram": "picture",
            "Chemical-Block": "picture", "Section-Header": "heading", "Table": "table",
            "Text": "text", "Complex-Block": "text", "Code-Block": "code", "Form": "text",
            "Table-Of-Contents": "text", "Bibliography": "reference"}


def fe_chandra(rec: dict) -> list[dict]:
    """chandra_html: the page record's `chunks` (label, content) -> elements in the model's
    order. Same element sequence, categories and text as the PKG-114 adapter."""
    els: list[dict[str, Any]] = []
    for ch in rec.get("chunks") or []:
        label = ch.get("label") or ""
        if label == "Blank-Page":
            continue
        cat = _CHANDRA.get(label, "text")
        content = ch.get("content") or ""
        if cat == "picture":
            els.append({"cat": "picture", "text": ""})  # alt text is a description
            continue
        if cat == "table":
            p = html_parse(content)
            for t in p.tables or [{"rows": []}]:
                els.append({"cat": "table", "table": t})
            rest = "".join(p.out).strip()
            if rest:  # text in the Table block outside <table> (e.g. a caption line)
                els.append({"cat": "text", "text": html_text(re.sub(r"<table\b.*?</table\s*>", "", content, flags=re.S | re.I))})
            continue
        if cat == "formula":
            p = html_parse(content)
            maths = p.displays or ([m for m in re.findall(r"<math[^>]*>(.*?)</math>", content, re.S)])
            for latex in maths or [html_text(content)]:
                els.append({"cat": "formula", "latex": _html.unescape(latex).strip()})
            continue
        p = html_parse(content)
        e: dict[str, Any] = {"cat": cat, "text": html_text(content)}
        if cat == "heading":
            e["level"] = p.heading_level or 1
        els.append(e)
    return els


# card `output.front_end` -> front end
FRONT_ENDS = {"chandra_html": fe_chandra}


def page_elements(rec: dict | None, front_end: str) -> list[dict]:
    """Elements of one native page record ([] for a missing or error record)."""
    if not rec or rec.get("error"):
        return []
    try:
        fe = FRONT_ENDS[front_end]
    except KeyError:
        raise ValueError(f"no proposal front end for {front_end!r}") from None
    return fe(rec)
