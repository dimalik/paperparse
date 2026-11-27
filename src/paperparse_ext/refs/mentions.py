"""In-text citation markers → bibliography entries.

The parse has no link between a marker and an entry; this module makes it from the text.

``find(paper, entries=None) -> {style, mentions, counts}``

- Text: the flow blocks of ``paper.json`` (``order`` set, not ``merged_into``) whose role carries
  running text (paragraph, list item, captions, footnote-like ``other``), their ``md``; inline and
  display maths (``$…$``, ``$$…$$``) are masked first.
- Style: numeric markers (``[12]``, ``[3, 7–9]``) are counted against author–year markers
  (``Smith et al. (2020)``, ``(Smith and Jones, 2019; Lee, 2018a)``); the majority wins (a tie goes
  to numeric when the entries carry number labels, else to author–year; none found → ``none``).
  Superscript-like ``^{12}`` and markers glued to a word (``x[1]``, ``BERT[12]``) are ignored. Only
  markers of the chosen style are mapped.
- Numeric: ranges are expanded (at most ``MAX_RANGE`` numbers); a marker holding 0 is dropped (an
  interval such as ``[0, 1]``; not counted for the style either). A number ``n`` maps to the entry
  whose leading label is ``n`` (a label two entries carry maps nowhere); else to the ``n``-th entry
  (``n`` ≤ the number of entries, that entry unlabelled) only when no entry carries a number label
  or every number label equals its position.
- Author–year: ``Surname (et al.|and Surname)?,? YEAR[a-z]?`` inside or outside parentheses maps
  to the entries whose ``authors_head`` (``lit.ids.surname``) and year match; a year letter must
  match the entry's when the entry has one. Exactly one entry is required.
- Output: ``mentions`` = the mapped markers, one per (marker, entry): ``{block_id, section_id,
  char_start, char_end, ref_id, ordinal, sentence_index}`` (offsets in the block's ``md``;
  ``sentence_index`` by ``corpus.chunker.split_sentences``); ``counts`` = ``{numeric: {found,
  mapped}, author_year: {found, mapped}}`` (``found`` counts every number / name–year item of the
  style, ``mapped`` those that reached an entry; the other style's ``mapped`` is 0).
"""

from __future__ import annotations

import re

from ..corpus.chunker import split_sentences
from ..lit.ids import surname
from . import entry as _entry

__all__ = ["find", "TEXT_ROLES", "MAX_RANGE", "detect_style", "numeric_markers", "author_year_markers",
           "sections_of"]

TEXT_ROLES = frozenset({"paragraph", "list_item", "table_caption", "figure_caption", "caption", "other", "abstract"})
MAX_RANGE = 50

_MATH = re.compile(r"\$\$.+?\$\$|\$[^$\n]+?\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)
_SUPER = re.compile(r"\^\{[^}]*\}|<sup>.*?</sup>", re.S)
_NUMERIC = re.compile(r"\[(\d{1,4}(?:\s*[,;–—-]\s*\d{1,4})*)\]")
_NUMERIC_UNGLUED = re.compile(r"(?<![\w\]])\[(\d{1,4}(?:\s*[,;–—-]\s*\d{1,4})*)\]")
# ``x[1]`` / ``BERT[12]``: a marker glued to a word or to another ``]`` is not counted. Measured on the
# open folds (PKG-175 review, 15 numeric papers): mapped share 0.9978 → 0.9978 (926 → 920 mapped,
# 928 → 922 found), within the 0.5-point rule, so adopted.
GLUED_RULE = True
_PARTICLE = r"(?:(?:van|von|de|der|den|di|da|del|della|du|dos|la|le|ter|ten)\s+){0,3}"
_NAME = _PARTICLE + r"[^\W\d_][\w'’\-]*"
_YEAR = r"(?:19\d\d|20[0-2]\d)[a-z]?"
_NARRATIVE = re.compile(
    rf"(?<![\w-])(?P<a>{_NAME})(?:\s+et\s+al\.?|\s+(?:and|&)\s+(?P<b>{_NAME}))?(?:'s|’s)?"
    rf"\s*\(\s*(?P<y>{_YEAR}(?:\s*,\s*{_YEAR})*)\s*[),;]")
_PAREN = re.compile(r"\(([^()]{4,400})\)")
_ITEM = re.compile(
    rf"^\s*(?:(?:e\.g\.|i\.e\.|cf\.|see(?:\s+also)?|also|and)\s*,?\s*)*(?P<a>{_NAME})"
    rf"(?:\s+et\s+al\.?|\s+(?:and|&)\s+(?P<b>{_NAME}))?\s*,?\s+(?P<y>{_YEAR}(?:\s*,\s*{_YEAR})*)"
    rf"(?:\s*,\s*(?:p|pp|ch|sec)\.?\s*[\d–-]+)?\s*$")
_YEAR_ONE = re.compile(_YEAR)


def _masked(text: str) -> str:
    out = text
    for rx in (_MATH, _SUPER):
        out = rx.sub(lambda m: " " * len(m.group(0)), out)
    return out


def _flow(paper: dict) -> list[dict]:
    blocks = paper.get("blocks") or []
    return sorted((b for b in blocks if b.get("order") is not None and not b.get("merged_into")),
                  key=lambda b: b["order"])


def sections_of(paper: dict) -> dict[str, str | None]:
    """``{block_id: section_id}`` by the rule of ``corpus.chunker`` (the innermost heading above)."""
    sec_of_block = {s.get("block_id"): s.get("id") for s in paper.get("sections") or []}
    stack: list[dict] = []
    out: dict[str, str | None] = {}
    for b in _flow(paper):
        if b.get("role") == "heading":
            lvl = b.get("level") or 2
            while stack and (stack[-1].get("level") or 2) >= lvl:
                stack.pop()
            stack.append(b)
        out[b["id"]] = sec_of_block.get(stack[-1]["id"]) if stack else None
    return out


def _sentence_starts(text: str) -> list[int]:
    starts, pos = [], len(text) - len(text.lstrip())
    for piece in split_sentences(text):
        i = text.find(piece, pos) if piece else pos
        i = pos if i < 0 else i
        starts.append(i)
        pos = i + len(piece)
    return starts or [0]


def _sentence_index(starts: list[int], offset: int) -> int:
    k = 0
    for i, s in enumerate(starts):
        if s <= offset:
            k = i
        else:
            break
    return k


def numeric_markers(text: str) -> list[tuple[int, int, list[int]]]:
    """``[(start, end, [numbers])]`` in masked ``text``."""
    out = []
    for m in (_NUMERIC_UNGLUED if GLUED_RULE else _NUMERIC).finditer(text):
        nums: list[int] = []
        for part in re.split(r"\s*[,;]\s*", m.group(1)):
            r = re.split(r"\s*[–—-]\s*", part)
            if len(r) == 2 and r[0] and r[1]:
                a, b = int(r[0]), int(r[1])
                if a < b and b - a < MAX_RANGE:
                    nums += list(range(a, b + 1))
                else:
                    nums += [a, b]
            elif r[0]:
                nums.append(int(r[0]))
        if 0 in nums:
            continue  # "[0, 1]" is an interval, never a citation (and does not count for the style)
        out.append((m.start(), m.end(), nums))
    return out


def _is_surname(tok: str) -> bool:
    last = tok.split()[-1]
    return bool(last) and last[0].isupper()


def _years(s: str) -> list[tuple[int, str | None]]:
    out = []
    for y in _YEAR_ONE.findall(s):
        out.append((int(y[:4]), y[4:] or None))
    return out


def author_year_markers(text: str) -> list[tuple[int, int, str, list[tuple[int, str | None]]]]:
    """``[(start, end, surname, [(year, letter)])]`` in masked ``text``; narrative and parenthetical."""
    out = []
    taken: list[tuple[int, int]] = []
    for m in _NARRATIVE.finditer(text):
        if not _is_surname(m.group("a")):
            continue
        out.append((m.start(), m.end(), m.group("a"), _years(m.group("y"))))
        taken.append(m.span())
    for m in _PAREN.finditer(text):
        if any(s <= m.start() < e for s, e in taken):
            continue
        base = m.start(1)
        pos = 0
        for part in m.group(1).split(";"):
            im = _ITEM.match(part)
            if im and _is_surname(im.group("a")):
                s = base + pos + im.start("a")
                e = base + pos + len(part.rstrip())
                out.append((s, e, im.group("a"), _years(im.group("y"))))
            pos += len(part) + 1
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def detect_style(n_numeric: int, n_author_year: int, entries_numbered: bool) -> str:
    if n_numeric == 0 and n_author_year == 0:
        return "none"
    if n_numeric > n_author_year:
        return "numeric"
    if n_author_year > n_numeric:
        return "author_year"
    return "numeric" if entries_numbered else "author_year"


def find(paper: dict, entries: list[dict] | None = None) -> dict:
    """See the module docstring. ``entries``: ``[{ref_id, ordinal, label, authors_head, year,
    year_suffix}]`` in reference order (parsed here from ``paper["references"]`` when None)."""
    if entries is None:
        entries = [{"ref_id": r.get("id"), "ordinal": i, **_entry.parse(r.get("text") or "")}
                   for i, r in enumerate(paper.get("references") or [])]
    sec = sections_of(paper)
    texts = []
    for b in _flow(paper):
        if b.get("role") not in TEXT_ROLES:
            continue
        md = b.get("md") or ""
        if md.strip():
            texts.append((b, md, _masked(md)))
    num = [(b, md, x) for b, md, mk in texts for x in numeric_markers(mk)]
    ay = [(b, md, x) for b, md, mk in texts for x in author_year_markers(mk)]
    labels: dict[int, dict | None] = {}
    numbered = []
    for e in entries:
        lab = e.get("label")
        if lab and lab.isdigit():
            numbered.append((int(lab), e))
            labels[int(lab)] = None if int(lab) in labels else e  # a duplicate label maps nowhere
    # by position only when no entry has a number label, or every number label is its position
    positional = all(lab == e.get("ordinal", -2) + 1 for lab, e in numbered)
    n_num = sum(len(x[2]) for _, _, x in num)
    n_ay = sum(max(1, len(x[3])) for _, _, x in ay)
    style = detect_style(n_num, n_ay, bool(labels))
    counts = {"numeric": {"found": n_num, "mapped": 0}, "author_year": {"found": n_ay, "mapped": 0}}
    mentions: list[dict] = []
    starts_cache: dict[str, list[int]] = {}

    def add(b, md, s, e, ent):
        if b["id"] not in starts_cache:
            starts_cache[b["id"]] = _sentence_starts(md)
        mentions.append({"block_id": b["id"], "section_id": sec.get(b["id"]), "char_start": s, "char_end": e,
                         "ref_id": ent.get("ref_id"), "ordinal": ent.get("ordinal"),
                         "sentence_index": _sentence_index(starts_cache[b["id"]], s)})

    if style == "numeric":
        for b, md, (s, e, nums) in num:
            for n in nums:
                if n in labels:
                    ent = labels[n]
                elif positional and 1 <= n <= len(entries) and not (entries[n - 1].get("label") or "").strip():
                    ent = entries[n - 1]
                else:
                    ent = None
                if ent is not None:
                    counts["numeric"]["mapped"] += 1
                    add(b, md, s, e, ent)
    elif style == "author_year":
        by_head: dict[str, list[dict]] = {}
        for e in entries:
            if e.get("authors_head") and e.get("year") is not None:
                by_head.setdefault(e["authors_head"], []).append(e)
        for b, md, (s, e, name, years) in ay:
            head = surname([name])
            for y, letter in years:
                cands = [x for x in by_head.get(head, []) if x["year"] == y
                         and (letter is None or x.get("year_suffix") in (None, letter))]
                if letter is not None and len(cands) > 1:
                    cands = [x for x in cands if x.get("year_suffix") == letter]
                if len(cands) == 1:
                    counts["author_year"]["mapped"] += 1
                    add(b, md, s, e, cands[0])
    return {"style": style, "mentions": mentions, "counts": counts}
