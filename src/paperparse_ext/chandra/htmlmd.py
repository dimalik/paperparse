"""Chandra block HTML -> Markdown / plain text / LaTeX.

Chandra emits, per layout block, a small HTML fragment (p, br, b, i, sup, sub, math, ul/ol/li,
table, img, pre, h1-h5 ...). This module turns one fragment into:

- ``to_markdown``: GitHub-flavoured Markdown, inline maths ``$...$``, display maths ``$$...$$``;
  tables without spans become pipe tables, tables with spans stay HTML.
- ``to_text``: plain text (maths kept as ``$latex$``), used for checks and the JSON ``text``.
- ``heading_level`` / ``maths`` / ``list_items`` / ``paragraphs`` helpers.
"""

from __future__ import annotations

import re
from functools import lru_cache

from bs4 import BeautifulSoup, NavigableString, Tag

__all__ = ["soup_of", "to_markdown", "to_text", "heading_level", "maths", "list_items",
           "paragraphs", "table_markdown", "table_grid", "img_alt", "clean_table_html"]

_WS = re.compile(r"[ \t\r\n\f\v]+")
_BULLET = re.compile(r"^\s*[•●○◦▪▫■□‣⁃∙·\-–—*]\s+")


@lru_cache(maxsize=4096)
def _parse(html: str) -> BeautifulSoup:
    return BeautifulSoup(html or "", "html.parser")


def soup_of(html: str) -> BeautifulSoup:
    # callers must not mutate the cached tree
    return _parse(html)


def _math_text(t: Tag) -> str:
    return t.get_text().strip()


def _is_block_math(t: Tag) -> bool:
    return t.name == "math" and (t.get("display") or "").lower() == "block"


# ------------------------------------------------------------------ inline rendering
def _inline_md(node, out: list[str]) -> None:
    if isinstance(node, NavigableString):
        if node.__class__.__name__ in ("Comment", "Doctype"):
            return
        out.append(_WS.sub(" ", str(node)))
        return
    if not isinstance(node, Tag):
        return
    n = node.name
    if n == "math":
        tex = _math_text(node)
        if _is_block_math(node):
            out.append(f"\n\n$$\n{tex}\n$$\n\n")
        elif tex:
            out.append(f"${tex}$")
        return
    if n == "br":
        out.append("  \n")
        return
    if n in ("b", "strong", "i", "em", "del"):
        inner = _inline_join(node)
        if not inner.strip():
            out.append(inner)
            return
        mark = {"b": "**", "strong": "**", "i": "*", "em": "*", "del": "~~"}[n]
        lead = inner[: len(inner) - len(inner.lstrip())]
        trail = inner[len(inner.rstrip()):]
        out.append(f"{lead}{mark}{inner.strip()}{mark}{trail}")
        return
    if n in ("sup", "sub"):
        inner = _inline_join(node).strip()
        if inner:
            out.append(f"<{n}>{inner}</{n}>")
        return
    if n == "a":
        inner = _inline_join(node)
        href = node.get("href") or ""
        out.append(f"[{inner.strip()}]({href})" if href and href != "#" and inner.strip() else inner)
        return
    if n == "code":
        out.append(f"`{node.get_text()}`")
        return
    if n == "input":
        t = (node.get("type") or "").lower()
        if t in ("checkbox", "radio"):
            out.append("[x] " if node.has_attr("checked") else "[ ] ")
        return
    if n == "img":
        return   # image descriptions are not page text (figures keep theirs in Block.alt)
    for ch in node.children:
        _inline_md(ch, out)


def _inline_join(node) -> str:
    out: list[str] = []
    for ch in node.children:
        _inline_md(ch, out)
    return "".join(out)


def _tidy(s: str) -> str:
    s = re.sub(r"[ \t]*\n\n+[ \t]*", "\n\n", s)
    lines = [ln.strip() if not ln.endswith("  ") else ln.lstrip() for ln in s.split("\n")]
    s = "\n".join(lines)
    s = re.sub(r"[ \t]{2,}(?!\n)", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# ------------------------------------------------------------------ block rendering
_BLOCK_TAGS = {"p", "div", "ul", "ol", "li", "table", "pre", "h1", "h2", "h3", "h4", "h5", "h6",
               "hr", "caption", "thead", "tbody", "tr"}


def _block_md(node, out: list[str], list_depth: int = 0) -> None:
    if isinstance(node, NavigableString) or (isinstance(node, Tag) and node.name not in _BLOCK_TAGS
                                             and not _is_block_math(node)):
        # inline content directly in the container: render as paragraph text
        tmp: list[str] = []
        _inline_md(node, tmp)
        out.append("".join(tmp))
        return
    n = node.name
    if _is_block_math(node):
        out.append(f"\n\n$$\n{_math_text(node)}\n$$\n\n")
        return
    if n in ("p", "caption"):
        out.append("\n\n" + _inline_join(node).strip() + "\n\n")
        return
    if n in ("h1", "h2", "h3", "h4", "h5", "h6"):
        out.append("\n\n" + "#" * int(n[1]) + " " + _inline_join(node).strip() + "\n\n")
        return
    if n == "hr":
        return  # footnote separators etc.
    if n in ("ul", "ol"):
        out.append("\n\n")
        start = int(node.get("start", 1) or 1) if n == "ol" else 1
        numbered = n == "ol" and "none" not in (node.get("style") or "")
        k = start
        for li in node.find_all("li", recursive=False):
            txt = _li_md(li, list_depth)
            marker = f"{k}." if numbered else "-"
            out.append("  " * list_depth + f"{marker} {txt}\n")
            k += 1
        out.append("\n")
        return
    if n == "li":
        out.append("- " + _li_md(node, list_depth) + "\n")
        return
    if n == "table":
        out.append("\n\n" + table_markdown(str(node)) + "\n\n")
        return
    if n == "pre":
        out.append("\n\n```\n" + node.get_text().strip("\n") + "\n```\n\n")
        return
    for ch in node.children:   # div / thead / tbody / tr fallthrough
        _block_md(ch, out, list_depth)


def _li_md(li: Tag, depth: int) -> str:
    parts: list[str] = []
    nested: list[str] = []
    for ch in li.children:
        if isinstance(ch, Tag) and ch.name in ("ul", "ol"):
            sub: list[str] = []
            _block_md(ch, sub, depth + 1)
            nested.append("".join(sub).strip("\n"))
        elif isinstance(ch, Tag) and ch.name == "p":
            parts.append(_inline_join(ch).strip())
        else:
            _inline_md(ch, parts)
    txt = _BULLET.sub("", " ".join(p for p in "".join(parts).split(" ") if p != "").strip())
    txt = _WS.sub(" ", txt) if "  \n" not in txt else txt
    if nested:
        txt += "\n" + "\n".join(nested)
    return txt


def to_markdown(html: str) -> str:
    soup = soup_of(html)
    out: list[str] = []
    for ch in soup.children:
        _block_md(ch, out)
    return _tidy("".join(out))


def to_text(html: str) -> str:
    """Plain text: markup dropped, maths as $latex$, paragraphs / list items on separate lines;
    tables as their cell text, code fences dropped."""
    if "<table" in (html or ""):
        soup = BeautifulSoup(html, "html.parser")
        for t in soup.find_all("table"):
            g = table_grid(str(t))
            t.replace_with(BeautifulSoup("<p>" + " ".join(c for r in g for c in r if c) + "</p>", "html.parser"))
        html = str(soup)
    md = to_markdown(html)
    md = re.sub(r"(?m)^```.*$\n?", "", md)
    md = re.sub(r"`([^`\n]*)`", r"\1", md)
    md = re.sub(r"\[([^\]]*)\]\((?:[^()\s]|\([^()]*\))*\)", r"\1", md)
    md = re.sub(r"\*\*|~~", "", md)
    md = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", md)
    md = re.sub(r"</?(sup|sub)>", "", md)
    md = re.sub(r"(?m)^#{1,6}\s+", "", md)
    md = re.sub(r"\$\$\n(.*?)\n\$\$", lambda m: "$$" + m.group(1) + "$$", md, flags=re.S)
    md = md.replace("  \n", "\n")
    return md.strip()


def heading_level(html: str) -> int | None:
    m = re.search(r"<h([1-6])\b", html or "")
    return int(m.group(1)) if m else None


def maths(html: str) -> list[tuple[str, bool]]:
    """[(latex, is_display)] in document order."""
    return [(_math_text(m), _is_block_math(m)) for m in soup_of(html).find_all("math")]


def list_items(html: str) -> list[str]:
    """Markdown of each top-level <li> (or each <p> when there is no list)."""
    soup = soup_of(html)
    out: list[str] = []
    for ch in soup.children:
        if isinstance(ch, Tag) and ch.name in ("ul", "ol"):
            out += [_li_md(li, 0) for li in ch.find_all("li", recursive=False)]
        elif isinstance(ch, Tag) and ch.name == "p":
            t = _inline_join(ch).strip()
            if t:
                out.append(t)
        elif isinstance(ch, Tag):
            out += [x for x in (to_markdown(str(ch)),) if x]
        elif str(ch).strip():
            out.append(_WS.sub(" ", str(ch)).strip())
    return [x for x in out if x]


def paragraphs(html: str) -> list[str]:
    return [p for p in to_markdown(html).split("\n\n") if p.strip()]


def img_alt(html: str) -> str:
    img = soup_of(html).find("img")
    return (img.get("alt") or "").strip() if img else ""


# ------------------------------------------------------------------ tables
def table_grid(html: str) -> list[list[str]]:
    """Rows of cell Markdown with row/col spans expanded (span copies are '')."""
    soup = soup_of(html)
    t = soup.find("table")
    if t is None:
        return []
    grid: dict[tuple[int, int], str] = {}
    for r, tr in enumerate(t.find_all("tr")):
        c = 0
        for cell in tr.find_all(["td", "th"], recursive=False):
            while (r, c) in grid:
                c += 1
            txt = _WS.sub(" ", _inline_join(cell).replace("  \n", " ")).strip()
            rs = _int(cell.get("rowspan"))
            cs = _int(cell.get("colspan"))
            for dr in range(rs):
                for dc in range(cs):
                    grid[(r + dr, c + dc)] = txt if (dr, dc) == (0, 0) else ""
            c += cs
    if not grid:
        return []
    nr = max(r for r, _ in grid) + 1
    nc = max(c for _, c in grid) + 1
    return [[grid.get((r, c), "") for c in range(nc)] for r in range(nr)]


def _int(v) -> int:
    try:
        return max(1, int(v or 1))
    except (TypeError, ValueError):
        return 1


def _has_spans(html: str) -> bool:
    return bool(re.search(r"(rowspan|colspan)\s*=\s*['\"]?\s*([2-9]|\d\d)", html or ""))


def clean_table_html(html: str) -> str:
    """The <table> element only, style attributes dropped, maths as $...$."""
    soup = BeautifulSoup(html or "", "html.parser")
    t = soup.find("table")
    if t is None:
        return ""
    for m in t.find_all("math"):
        m.replace_with(f"${m.get_text().strip()}$")
    for tag in t.find_all(True):
        for a in list(tag.attrs):
            if a not in ("rowspan", "colspan"):
                del tag[a]
    return re.sub(r"\n\s*\n", "\n", str(t))


def table_markdown(html: str) -> str:
    if _has_spans(html):
        return clean_table_html(html)
    g = table_grid(html)
    if not g:
        return ""
    esc = lambda s: s.replace("|", "\\|")
    head, body = g[0], g[1:]
    lines = ["| " + " | ".join(esc(c) for c in head) + " |",
             "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(esc(c) for c in row) + " |" for row in body]
    return "\n".join(lines)
