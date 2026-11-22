"""Precomputed, scoring-oriented view of a predicted `Document` (DESIGN §16.6).

`PredView` builds once per Document:

* the flow blocks in reading order and ``flow_squash``: for each flow block (blocks
  with an ``order``, ascending), ``norm_match_map(block.text, "squash")`` — the lenient
  form (§5.2) with every whitespace character and ``-`` deleted — and these per-block
  strings joined with no separator at all. Consequently a string split over two
  blocks is found exactly when the blocks are consecutive in the predicted order (a
  cross-block ``text_present`` test therefore also tests reading order), a word
  hyphenated across the boundary ("de-" | "tection") is found as well, and a match may
  also straddle the boundary of two unrelated consecutive blocks;
* a map squash offset -> (block, offset in that block's text);
* section ancestry per block, tables/figures by normalized label, footnotes,
  references, citation mentions per block, and the normalized URL set.

Also hosts the small comparison helpers shared by `score.py` and `metrics.py`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from paperparse.model import Block, CitationMention, Document, Figure, Section, Table
from paperparse.textnorm import norm_match, norm_match_map, squash

__all__ = [
    "Hit",
    "PredView",
    "lenient",
    "lenient_eq",
    "norm_label",
    "norm_url",
    "fuzzy_find_ends",
]


# ---------------------------------------------------------------- shared helpers

def lenient(s: str | None) -> str:
    """Lenient match form (§5.2), stripped; '' for None."""
    return norm_match(s or "", "lenient").strip()


def lenient_eq(a: str | None, b: str | None) -> bool:
    """Lenient equality (§5.2). None never equals anything."""
    if a is None or b is None:
        return False
    return lenient(a) == lenient(b)


_LABEL_ABBREV = [
    (re.compile(r"^figs?\.?(?=\s|\d|$)"), "figure"),
    (re.compile(r"^tab\.?(?=\s|\d|$)"), "table"),
    (re.compile(r"^eqn?\.?(?=\s|\d|$)"), "equation"),
]


def norm_label(label: str | None) -> str:
    """'Table 2:' / 'TABLE 2.' / 'Tab. 2' -> 'table 2'; 'Fig. 3' -> 'figure 3'."""
    s = lenient(label)
    s = s.rstrip(" .:;,")
    for rx, full in _LABEL_ABBREV:
        if rx.match(s):
            s = rx.sub(full, s, count=1)
            break
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^([a-z]+)\s*(?=\d)", r"\1 ", s)  # 'table2' -> 'table 2'
    return s


_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://")
_URL_TRAIL = "/.,;:!?)]}>'\""


def norm_url(url: str) -> str:
    """Strip scheme, leading 'www.', trailing '/' and punctuation; casefold."""
    s = url.strip().casefold()
    s = _SCHEME_RE.sub("", s)
    if s.startswith("www."):
        s = s[4:]
    return s.rstrip(_URL_TRAIL)


def fuzzy_find_ends(pattern: str, text: str, k: int) -> tuple[int, list[int]]:
    """Approximate substring search (Myers 1999 bit-vector, semi-global edit distance).

    Returns ``(best_distance, ends)`` where ``ends`` lists every end offset
    (exclusive) in `text` at which some substring ending there is within
    distance ``k`` of `pattern`. ``best_distance`` is the minimum over all ends
    (``len(pattern)`` when `text` is empty).
    """
    m = len(pattern)
    if m == 0:
        return 0, list(range(len(text) + 1))
    peq: dict[str, int] = {}
    for i, ch in enumerate(pattern):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    best = m
    ends: list[int] = []
    for j, ch in enumerate(text):
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = ((((eq & pv) + pv) & mask) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = (ph << 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
        if score < best:
            best = score
        if score <= k:
            ends.append(j + 1)
    return best, ends


# ---------------------------------------------------------------- the view

@dataclass(frozen=True)
class Hit:
    """One exact squash occurrence in the flow.

    ``block_id``/``block_offset``: where the match starts (offset into the
    block's ``text``). ``end_block_id``/``end_offset``: the block holding the
    match's last character and the exclusive end offset in its text (differs
    from the start block for matches spanning adjacent flow blocks).
    """

    block_id: str
    block_offset: int
    flow_offset: int
    end_block_id: str = ""
    end_offset: int = 0
    length: int = 0


class PredView:
    def __init__(self, doc: Document) -> None:
        self.doc = doc
        self.flow: list[Block] = doc.flow_blocks()
        self.blocks: dict[str, Block] = {b.id: b for b in doc.blocks}
        self.flow_index: dict[str, int] = {b.id: i for i, b in enumerate(self.flow)}

        parts: list[str] = []
        self._char_block: list[int] = []  # flow index of the block per squash char
        self._char_off: list[int] = []  # offset in block text per squash char
        self.block_flow_start: dict[str, int] = {}
        pos = 0
        for i, b in enumerate(self.flow):
            s, srcs = norm_match_map(b.text, "squash")
            self.block_flow_start[b.id] = pos
            parts.append(s)
            self._char_block.extend([i] * len(s))
            self._char_off.extend(srcs)
            pos += len(s)
        self.flow_squash: str = "".join(parts)

        # sections
        self.sections: dict[str, Section] = {s.id: s for s in doc.sections}
        self._block_section: dict[str, str] = {}
        for s in doc.sections:
            for bid in s.block_ids:
                self._block_section.setdefault(bid, s.id)
            if s.heading_block_id:
                self._block_section.setdefault(s.heading_block_id, s.id)

        # floats
        self.tables: dict[str, list[Table]] = {}
        for t in doc.tables:
            if t.label:
                self.tables.setdefault(norm_label(t.label), []).append(t)
        self.figures: dict[str, list[Figure]] = {}
        for f in doc.figures:
            if f.label:
                self.figures.setdefault(norm_label(f.label), []).append(f)
        self.footnotes = list(doc.footnotes)
        self.references = list(doc.references)
        self.ref_by_id = {r.id: r for r in doc.references}
        self.citations: dict[str, list[CitationMention]] = {}
        for c in doc.citations:
            self.citations.setdefault(c.block_id, []).append(c)
        for lst in self.citations.values():
            lst.sort(key=lambda c: c.start)
        self.urls: set[str] = {norm_url(x.url) for x in doc.links}
        self.urls |= {norm_url(x.url) for x in doc.resources}

    # ------------------------------------------------------------ text search

    def _locate(self, flow_offset: int) -> tuple[Block, int]:
        return self.flow[self._char_block[flow_offset]], self._char_off[flow_offset]

    def hit_at(self, flow_offset: int, length: int) -> Hit:
        """Build a Hit for the squash span [flow_offset, flow_offset+length)."""
        b, off = self._locate(flow_offset)
        eb, eoff = self._locate(flow_offset + max(length, 1) - 1)
        return Hit(b.id, off, flow_offset, eb.id, eoff + 1, length)

    def find(self, text: str) -> list[Hit]:
        """All exact squash occurrences of `text` (overlapping ones included)."""
        q = squash(text)
        if not q:
            return []
        out: list[Hit] = []
        i = self.flow_squash.find(q)
        while i >= 0:
            out.append(self.hit_at(i, len(q)))
            i = self.flow_squash.find(q, i + 1)
        return out

    def find_fuzzy(self, text: str, max_diffs: int) -> tuple[int, list[Hit]]:
        """Occurrences within `max_diffs` edits; exact hits first if any.

        Returns ``(best_distance, hits)``; fuzzy hits are approximated as
        starting ``len(squash(text))`` chars before their end.
        """
        exact = self.find(text)
        if exact or max_diffs <= 0:
            q = squash(text)
            return (0 if exact else len(q)), exact
        q = squash(text)
        if not q or not self.flow_squash:
            return len(q), []
        best, ends = fuzzy_find_ends(q, self.flow_squash, max_diffs)
        hits: list[Hit] = []
        last_start = -1
        for e in ends:
            start = max(0, e - len(q))
            if start == last_start:
                continue
            last_start = start
            hits.append(self.hit_at(start, e - start))
        return best, hits

    def block_at_flow(self, flow_offset: int) -> Block:
        return self._locate(flow_offset)[0]

    def flow_index_of(self, block_id: str) -> int | None:
        """Position of a flow block in reading order (None if not in flow)."""
        return self.flow_index.get(block_id)

    # ------------------------------------------------------------ sections

    def section_of(self, block_id: str) -> Section | None:
        b = self.blocks.get(block_id)
        sid = b.section_id if b is not None and b.section_id else self._block_section.get(block_id)
        return self.sections.get(sid) if sid else None

    def block_section_titles(self, block_id: str) -> list[str]:
        """Titles of the block's section and all its ancestors (innermost first)."""
        out: list[str] = []
        sec = self.section_of(block_id)
        seen: set[str] = set()
        while sec is not None and sec.id not in seen:
            seen.add(sec.id)
            out.append(sec.title)
            sec = self.sections.get(sec.parent) if sec.parent else None
        return out

    # ------------------------------------------------------------ geometry

    def has_usable_bboxes(self) -> bool:
        """False when every flow block has a zero-area bbox (or there is no flow)."""
        for b in self.flow:
            x0, y0, x1, y1 = b.bbox
            if x1 > x0 and y1 > y0:
                return True
        return False
