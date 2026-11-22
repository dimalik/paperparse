"""Stage `references` (DESIGN §10.1, §24; PKG-24).

Turns the lines of `reference_entry` blocks into `Reference` objects:

1. **Entry splitting** — a text-only LLM call per window of bibliography lines returns
   the ids of the lines on which an entry starts. Generic rule signals (internal link
   destinations, label patterns, block starts without a continuation flag) are passed
   as hints and are the fallback when there is no LLM or its answer is unusable.
   With `references.split_view: image` (PKG-52) the model instead sees each bibliography
   page's image with that page's lines and returns every entry as the ordered list of its
   line ids; deterministic invariants (every id once, letters, consecutive numeric labels)
   trigger one re-ask per page. The resulting line order is stored and returned by
   `reference_lines`, so every entry stays a run of consecutive lines.
2. **Raw text and regex fields** — `raw` is the canonical join of the entry's lines;
   year, DOI, arXiv id and URL come from regexes, with spans into `raw`.
3. **LLM fields** — authors/title/venue/year/volume/pages from a second text-only call;
   every returned string is snapped to `raw` with `ground_short` or dropped and flagged.

No paper-specific logic, no indent or gap statistics (P10).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from paperparse import textnorm
from paperparse.context import ParseContext
from paperparse.geometry import center, intersect
from paperparse.grounding_short import ground_short
from paperparse.llm import CacheMiss, LLMBadOutput, LLMError, LLMUnavailable, concurrency
from paperparse.llm.concurrency import ChatRequest
from paperparse.llm.prompts import references as prompt
from paperparse.geometry import to_norm1000
from paperparse.model import Block, RefFields, Reference
from paperparse.pdf.atoms import Line
from paperparse.pdf.render import render_page

NAME = "references"
SPLIT_STAGE = "references_split"
WINDOW_OVERLAP = 5  # lines shared by consecutive split windows (package spec)
LINES_KEY = f"{NAME}.lines"  # ctx.scratch: the bibliography line order the stage built

__all__ = [
    "NAME", "SPLIT_STAGE", "LABEL_RES", "LINES_KEY", "reference_lines", "rule_starts",
    "llm_starts", "entry_starts", "image_split", "split_image_request", "build_references",
    "regex_fields", "parse_fields_llm", "run",
]

LABEL_RES = (
    re.compile(r"^\[\d+\]"),
    re.compile(r"^\d+\.\s"),
    re.compile(r"^\[[A-Za-z+]+\d{2,4}[a-z]?\]"),
)
_YEAR_RE = re.compile(r"(?<![\d.])(?:19|20)\d{2}[a-z]?(?![A-Za-z\d])(?!\.\d)")
_DOI_RE = re.compile(r"10\.\d{4,9}/\S+")
_ARXIV_RES = (re.compile(r"arXiv:\s?(\d{4}\.\d{4,5})", re.IGNORECASE),
              re.compile(r"abs/(\d{4}\.\d{4,5})"))
_URL_RE = re.compile(r"https?://\S+")
_LLM_SCALARS = ("title", "venue", "year", "volume", "pages")


class _Failed(Exception):
    """A field batch produced no usable answer."""


# ---------------------------------------------------------------- lines

def _line_blocks(ctx: ParseContext) -> dict[str, Block]:
    """line id -> its `reference_entry` block."""
    doc = ctx.doc
    assert doc is not None
    return {lid: b for b in doc.blocks if b.role == "reference_entry" for lid in b.line_ids}


def _ref_blocks_in_order(ctx: ParseContext) -> list[Block]:
    doc = ctx.doc
    assert doc is not None
    refs = {b.id: b for b in doc.blocks if b.role == "reference_entry"}
    out: list[Block] = []
    seen: set[str] = set()
    for page in sorted({b.page for b in refs.values()}):
        ids = ctx.page_order.get(page)
        if ids is None:
            ids = ctx.rule_order.get(page, [])
        for i in [*ids, *ctx.rule_order.get(page, []),
                  *(b.id for b in doc.blocks if b.page == page)]:
            if i in refs and i not in seen:
                seen.add(i)
                out.append(refs[i])
    return out


def _flow_reference_lines(ctx: ParseContext) -> list[Line]:
    return [ctx.line(lid) for b in _ref_blocks_in_order(ctx) for lid in b.line_ids]


def reference_lines(ctx: ParseContext) -> list[Line]:
    """The bibliography line sequence the entries are runs of: the order built by the image
    split when it ran (`ctx.scratch[LINES_KEY]`), else the lines of `reference_entry`
    blocks, blocks in flow order, lines in block order."""
    stored = ctx.scratch.get(LINES_KEY)
    if stored is not None:
        return list(stored)
    return _flow_reference_lines(ctx)


# ---------------------------------------------------------------- rule starts (hints)

def _label(text: str) -> str | None:
    for rx in LABEL_RES:
        m = rx.match(text)
        if m:
            return m.group(0).rstrip()
    return None


def _column_x(ctx: ParseContext, block: Block) -> tuple[float, float]:
    """Horizontal extent of the column holding `block` (its zone column when known)."""
    doc = ctx.doc
    assert doc is not None
    cx, cy = center(block.bbox)
    for z in doc.pages[block.page].zones:
        if z.bbox[0] <= cx <= z.bbox[2] and z.bbox[1] <= cy <= z.bbox[3]:
            if block.column is not None and 0 <= block.column < len(z.columns):
                col = z.columns[block.column]
                return col[0], col[2]
            return z.bbox[0], z.bbox[2]
    return block.bbox[0], block.bbox[2]


def rule_starts(ctx: ParseContext, lines: list[Line]) -> set[int]:
    """Indices of lines that generic rules consider entry starts (hints and fallback).

    (a) an internal link destination lies within one line height of the line's top edge,
        inside its column (each destination marks only the nearest such line);
    (b) the line text starts with a label pattern;
    (c) the line is the first line of a block that does not continue its predecessor
        (`ctx.cont`).
    """
    assert ctx.atoms is not None
    by_line = _line_blocks(ctx)
    starts: set[int] = set()
    first_lines = {b.line_ids[0] for b in by_line.values() if b.line_ids}
    for i, ln in enumerate(lines):
        if _label(textnorm.clean_line(ln.text)) is not None:
            starts.add(i)
        b = by_line.get(ln.id)
        if b is not None and ln.id in first_lines and not ctx.cont.get(b.id, False):
            starts.add(i)

    # (a) link destinations
    per_page: dict[int, list[int]] = {}
    for i, ln in enumerate(lines):
        per_page.setdefault(ln.page, []).append(i)
    col_x: dict[str, tuple[float, float]] = {}
    for pa in ctx.atoms.pages:
        for lk in pa.links:
            if lk.kind != "goto" or lk.dest_page is None or lk.dest_point is None:
                continue
            dx, dy = lk.dest_point
            best: tuple[float, int] | None = None
            for i in per_page.get(lk.dest_page, []):
                ln = lines[i]
                h = ln.bbox[3] - ln.bbox[1]
                b = by_line.get(ln.id)
                if b is None:
                    continue
                if b.id not in col_x:
                    col_x[b.id] = _column_x(ctx, b)
                x0, x1 = col_x[b.id]
                if not (x0 - h <= dx <= x1):
                    continue
                d = abs(dy - ln.bbox[1])
                if d <= h and (best is None or d < best[0]):
                    best = (d, i)
            if best is not None:
                starts.add(best[1])
    return starts


# ---------------------------------------------------------------- LLM starts

def _lid(i: int) -> str:
    return f"L{i:03d}"


def _windows(n: int, size: int) -> list[tuple[int, int]]:
    size = max(size, WINDOW_OVERLAP + 1)
    out: list[tuple[int, int]] = []
    s = 0
    while s < n:
        e = min(n, s + size)
        out.append((s, e))
        if e >= n:
            break
        s = e - WINDOW_OVERLAP
    return out


def split_request(lines: list[Line], hints: set[int], s: int, e: int) -> ChatRequest:
    """The split request of window [s, e) (the one builder of the serial call and the
    prefetch wave)."""
    rows = [(_lid(i), lines[i].text, i in hints) for i in range(s, e)]
    return ChatRequest(prompt.build_split_messages(rows), stage=SPLIT_STAGE,
                       prompt_version=prompt.VERSION, think=False,
                       temperature=0.0, max_tokens=prompt.split_max_tokens(e - s),
                       json_schema=prompt.split_schema([r[0] for r in rows]))


def llm_starts(ctx: ParseContext, lines: list[Line], hints: set[int]) -> list[int] | None:
    """Sorted start indices from the split call; None when any window fails or none."""
    if ctx.llm is None or not lines:
        return None
    found: set[int] = set()
    windows = _windows(len(lines), ctx.config.references.split_lines_per_call)
    concurrency.prefetch(ctx.llm, (split_request(lines, hints, s, e) for s, e in windows))
    for s, e in windows:
        ids = [_lid(i) for i in range(s, e)]
        req = split_request(lines, hints, s, e)
        try:
            res = ctx.llm.chat(req.messages, **req.kwargs())
            if res.finish == "length":
                raise LLMBadOutput("references_split answer truncated (finish=length)")
            parsed = res.parsed
            if not isinstance(parsed, dict):
                raise LLMBadOutput("references_split answer is not a JSON object")
        except (LLMError, CacheMiss) as exc:
            ctx.diag("info", "reference_split_llm_failed",
                     f"split window {s}-{e}: {type(exc).__name__}: {str(exc)[:160]}",
                     stage=NAME)
            return None
        index = {lid: i for lid, i in zip(ids, range(s, e))}
        found.update(index[x] for x in parsed.get("starts") or [] if x in index)
    if not found:
        return None
    found.add(0)
    return sorted(found)


def entry_starts(ctx: ParseContext, lines: list[Line]) -> tuple[list[int], str]:
    """(sorted start indices, "llm" | "rules")."""
    if not lines:
        return [], "rules"
    rules = sorted(rule_starts(ctx, lines) | {0})
    if not (ctx.config.references.llm_split and ctx.llm is not None):
        return rules, "rules"
    llm = llm_starts(ctx, lines, set(rules))
    if llm is None:
        return rules, "rules"
    if llm != rules:
        ctx.diag("info", "reference_split_disagreement",
                 f"LLM split gives {len(llm)} entries, rules give {len(rules)} "
                 f"({len(set(llm) ^ set(rules))} start lines differ); using the LLM split",
                 stage=NAME)
    return llm, "llm"


# ---------------------------------------------------------------- image view (PKG-52)

_NUM_LABEL = re.compile(r"^\[?(\d+)")


@dataclass
class _PageAnswer:
    """One page's split: entries as lists of indices into the base line list."""
    entries: list[list[int]]
    other: list[int]
    first_continues: bool


def _page_png(ctx: ParseContext, page: int, dpi: int) -> bytes:
    return concurrency.render_memo(ctx, ("page", page, dpi),
                                   lambda: render_page(ctx.pdf_path, page, dpi))[0]


def split_image_request(ctx: ParseContext, lines: list[Line], hints: set[int], page: int,
                        idx: list[int], attempt: int,
                        retry: list[str] | None = None) -> ChatRequest:
    """The image-view split request of `page` (rows = base-sequence indices `idx`)."""
    assert ctx.doc is not None
    pg = ctx.doc.pages[page]
    dpi = ctx.config.references.split_retry_dpi if attempt else ctx.config.layout_dpi
    rows = []
    for i in idx:
        x, y, _, _ = to_norm1000(lines[i].bbox, pg.width, pg.height)
        rows.append(prompt.format_image_row(_lid(i), i in hints, x, y, lines[i].text))
    msgs = prompt.build_split_image_messages(_page_png(ctx, page, dpi), page,
                                             len(ctx.doc.pages), rows, retry)
    return ChatRequest(msgs, stage=SPLIT_STAGE, prompt_version=prompt.SPLIT_IMAGE_VERSION,
                       think=False, temperature=0.0,
                       max_tokens=prompt.split_image_max_tokens(len(idx)),
                       json_schema=prompt.split_image_schema([_lid(i) for i in idx]),
                       attempt=attempt)


def _parse_page_answer(parsed: Any, idx: list[int]) -> tuple[_PageAnswer | None, bool]:
    """(answer, I-p holds). None when the answer has no usable shape."""
    if not isinstance(parsed, dict):
        return None, False
    index = {_lid(i): i for i in idx}
    raw_entries = parsed.get("entries")
    raw_other = parsed.get("other")
    if not isinstance(raw_entries, list) or not isinstance(raw_other, list):
        return None, False
    entries: list[list[int]] = []
    seen: list[int] = []
    ok = True
    for e in raw_entries:
        if not isinstance(e, list) or not e:
            ok = False
            continue
        ent = [index[x] for x in e if isinstance(x, str) and x in index]
        if len(ent) != len(e):
            ok = False
        if ent:
            entries.append(ent)
        seen += ent
    other = [index[x] for x in raw_other if isinstance(x, str) and x in index]
    if len(other) != len(raw_other):
        ok = False
    seen += other
    if sorted(seen) != sorted(idx):  # every row id exactly once
        ok = False
    return _PageAnswer(entries, other, parsed.get("first_continues") is True), ok


def _fallback_page(idx: list[int], hints: set[int]) -> _PageAnswer:
    """Today's order of the page's lines, split at the rule starts."""
    entries: list[list[int]] = []
    cont = False
    for k, i in enumerate(idx):
        if i in hints or not entries:
            if k == 0 and i not in hints:
                cont = True
            entries.append([i])
        else:
            entries[-1].append(i)
    return _PageAnswer(entries, [], cont)


def _has_letters(lines: list[Line], ent: list[int]) -> bool:
    return any(ch.isalpha() for i in ent for ch in lines[i].text)


def _assemble(pages: list[int], answers: dict[int, _PageAnswer],
              fell_back: set[int]) -> list[tuple[int, list[int]]]:
    """[(page of the entry's first line, entry indices)] in reading order."""
    out: list[tuple[int, list[int]]] = []
    prev: int | None = None
    for p in pages:
        a = answers[p]
        for k, ent in enumerate(a.entries):
            joins = (k == 0 and a.first_continues and bool(out) and prev is not None
                     and (p in fell_back or prev not in fell_back))
            if joins:
                out[-1][1].extend(ent)
            else:
                out.append((p, list(ent)))
        prev = p
    return out


def _label_page(lines: list[Line], assembled: list[tuple[int, list[int]]]) -> int | None:
    """I-a: the page at which numbered labels first stop increasing by exactly 1 (or an
    unlabelled entry sits between two labelled ones); None when it holds or does not apply."""
    nums: list[int | None] = []
    for _p, ent in assembled:
        t = textnorm.clean_line(lines[ent[0]].text)
        n = None
        for rx in LABEL_RES[:2]:
            if rx.match(t):
                m = _NUM_LABEL.match(t)
                n = int(m.group(1)) if m else None
                break
        nums.append(n)
    if sum(1 for n in nums if n is not None) * 2 <= len(nums):
        return None
    last: int | None = None
    gap = False
    for (p, _ent), n in zip(assembled, nums):
        if n is None:
            if last is not None:
                gap = True
                gap_page = p
            continue
        if last is not None and (gap or n != last + 1):
            return gap_page if gap else p
        last, gap = n, False
    return None


def _violations(lines: list[Line], a: _PageAnswer, ia_page: int | None, page: int) -> list[str]:
    v = []
    if any(not _has_letters(lines, e) for e in a.entries):
        v.append("I-b")
    if ia_page == page:
        v.append("I-a")
    return v


def _n_viol(lines: list[Line], a: _PageAnswer, ia_page: int | None, page: int) -> int:
    return sum(1 for e in a.entries if not _has_letters(lines, e)) + int(ia_page == page)


def _ask(ctx: ParseContext, req: ChatRequest, idx: list[int], page: int,
         attempt: int) -> tuple[_PageAnswer | None, bool]:
    assert ctx.llm is not None
    try:
        res = ctx.llm.chat(req.messages, **req.kwargs())
        if res.finish == "length":
            raise LLMBadOutput("references_split answer truncated (finish=length)")
        if not isinstance(res.parsed, dict):
            raise LLMBadOutput("references_split answer is not a JSON object")
    except LLMUnavailable:
        raise
    except (LLMError, CacheMiss) as exc:
        ctx.diag("info", "reference_split_llm_failed",
                 f"split page {page} attempt {attempt}: {type(exc).__name__}: "
                 f"{str(exc)[:160]}", stage=NAME)
        return None, False
    return _parse_page_answer(res.parsed, idx)


def image_split(ctx: ParseContext, lines: list[Line]) -> tuple[list[Line], list[int], bool] | None:
    """Image-view split over the base sequence `lines`: (ordered lines, start indices into
    them, any page answered by the model); None when the LLM is unavailable."""
    if ctx.llm is None or not lines:
        return None
    hints = rule_starts(ctx, lines) | {0}
    by_page: dict[int, list[int]] = {}
    for i, ln in enumerate(lines):
        by_page.setdefault(ln.page, []).append(i)
    pages = sorted(by_page)

    try:
        concurrency.prefetch(ctx.llm, (split_image_request(ctx, lines, hints, p, by_page[p], 0)
                                       for p in pages))
        first: dict[int, tuple[_PageAnswer | None, bool]] = {
            p: _ask(ctx, split_image_request(ctx, lines, hints, p, by_page[p], 0),
                    by_page[p], p, 0) for p in pages}
    except LLMUnavailable as exc:
        ctx.diag("info", "reference_split_llm_failed",
                 f"LLM unavailable ({str(exc)[:120]})", stage=NAME)
        return None

    def current(choice: dict[int, tuple[_PageAnswer | None, bool]]
                ) -> tuple[dict[int, _PageAnswer], set[int]]:
        ans, fb = {}, set()
        for p in pages:
            a, ok = choice[p]
            if a is not None and ok:
                ans[p] = a
            else:
                ans[p] = _fallback_page(by_page[p], hints)
                fb.add(p)
        return ans, fb

    ans1, fb1 = current(first)
    ia1 = _label_page(lines, _assemble(pages, ans1, fb1))
    retry: dict[int, list[str]] = {}
    empty_retry = ctx.config.references.split_empty_retry
    for p in pages:
        a, ok = first[p]
        v = [] if ok else ["I-p"]
        if a is not None and ok:
            v += _violations(lines, a, ia1, p)
            # I-e (PKG-106): a complete answer without an entry for a page with rows
            if empty_retry and not a.entries and by_page[p]:
                v.append("I-e")
        if v:
            retry[p] = v
            ctx.diag("info", "reference_split_retry",
                     f"page {p}: re-asked ({', '.join(v)})", stage=NAME)

    second: dict[int, tuple[_PageAnswer | None, bool]] = {}
    if retry:
        try:
            reqs = {p: split_image_request(ctx, lines, hints, p, by_page[p], 1, v)
                    for p, v in retry.items()}
            concurrency.prefetch(ctx.llm, (reqs[p] for p in sorted(reqs)))
            for p in sorted(reqs):
                second[p] = _ask(ctx, reqs[p], by_page[p], p, 1)
        except LLMUnavailable as exc:
            ctx.diag("info", "reference_split_llm_failed",
                     f"LLM unavailable on re-ask ({str(exc)[:120]})", stage=NAME)
            second = {}

    trial = {p: (second[p] if p in second and second[p][1] else first[p]) for p in pages}
    ans2, fb2 = current(trial)
    ia2 = _label_page(lines, _assemble(pages, ans2, fb2))

    chosen: dict[int, tuple[_PageAnswer | None, bool]] = {}
    for p in pages:
        if "I-e" in retry.get(p, ()):
            # the second answer stands when it holds I-p; otherwise the first stays
            a2, ok2 = second.get(p, (None, False))
            if a2 is not None and ok2:
                chosen[p] = (a2, True)
                got = (f"{len(a2.entries)} entries" if a2.entries else "no entry")
                ctx.diag("info", "reference_split_empty",
                         f"page {p}: second answer: {got}", stage=NAME)
            else:
                chosen[p] = first[p]
                ctx.diag("info", "reference_split_empty",
                         f"page {p}: second answer not usable", stage=NAME)
            continue
        cands = []
        a1, ok1 = first[p]
        if a1 is not None and ok1:
            cands.append((_n_viol(lines, a1, ia1, p), 0, a1))
        a2, ok2 = second.get(p, (None, False))
        if a2 is not None and ok2:
            cands.append((_n_viol(lines, a2, ia2, p), 1, a2))
        if cands:
            best = min(cands, key=lambda c: (c[0], c[1]))
            chosen[p] = (best[2], True)
        else:
            chosen[p] = (None, False)
            ctx.diag("warn", "reference_split_page_fallback",
                     f"page {p}: no answer uses every line id once; rule order and starts",
                     stage=NAME)

    final, fb = current(chosen)
    assembled = _assemble(pages, final, fb)
    ia = _label_page(lines, assembled)
    for p in pages:
        if p in fb:
            continue
        v = _violations(lines, final[p], ia, p)
        if v:
            ctx.diag("warn", "reference_split_invariant",
                     f"page {p}: still violated after the re-ask: {', '.join(v)}", stage=NAME)
    n_other = sum(len(final[p].other) for p in pages)
    if n_other:
        ctx.diag("info", "reference_lines_not_bibliography",
                 f"{n_other} bibliography-block lines answered as not bibliography; left out",
                 stage=NAME)
    seq: list[Line] = []
    starts: list[int] = []
    for _p, ent in assembled:
        starts.append(len(seq))
        seq.extend(lines[i] for i in ent)
    return seq, starts, len(fb) < len(pages)


# ---------------------------------------------------------------- entries + regex fields

def _strip_trailing(s: int, e: int, raw: str, chars: str) -> tuple[int, int]:
    while e > s and raw[e - 1] in chars:
        e -= 1
    return s, e


def regex_fields(raw: str) -> tuple[dict[str, str], dict[str, list[tuple[int, int]]]]:
    """year / doi / arxiv_id / url from `raw`, with spans (raw[s:e] == value)."""
    values: dict[str, str] = {}
    spans: dict[str, list[tuple[int, int]]] = {}
    blocked: list[tuple[int, int]] = []

    m = _DOI_RE.search(raw)
    if m:
        s, e = _strip_trailing(m.start(), m.end(), raw, ".,;")
        blocked.append((m.start(), m.end()))
        if e > s:
            values["doi"], spans["doi"] = raw[s:e], [(s, e)]
    for rx in _ARXIV_RES:
        for am in rx.finditer(raw):
            blocked.append((am.start(), am.end()))
            if "arxiv_id" not in values:
                values["arxiv_id"] = am.group(1)
                spans["arxiv_id"] = [(am.start(1), am.end(1))]
    um = _URL_RE.search(raw)
    if um:
        s, e = _strip_trailing(um.start(), um.end(), raw, ".,;)")
        if e > s:
            values["url"], spans["url"] = raw[s:e], [(s, e)]
    years = [y for y in _YEAR_RE.finditer(raw)
             if not any(y.start() < be and bs < y.end() for bs, be in blocked)]
    if years:
        y = years[-1]
        values["year"], spans["year"] = y.group(0), [(y.start(), y.end())]
    return values, spans


def _link_uri(ctx: ParseContext, entry_lines: list[Line]) -> str | None:
    assert ctx.atoms is not None
    for ln in entry_lines:
        for lk in ctx.atoms.pages[ln.page].links:
            if lk.kind == "uri" and lk.uri and intersect(lk.bbox, ln.bbox) is not None:
                return lk.uri
    return None


def build_references(ctx: ParseContext, lines: list[Line], starts: list[int]) -> list[Reference]:
    """One Reference per run of lines from a start to the next start; `line_ids` records
    the run's text-layer lines in the order they were joined into `raw` (PKG-86)."""
    by_line = _line_blocks(ctx)
    bounds = sorted(set(s for s in starts if 0 <= s < len(lines)))
    if lines and (not bounds or bounds[0] != 0):
        bounds = [0, *bounds]
    refs: list[Reference] = []
    for k, s in enumerate(bounds):
        e = bounds[k + 1] if k + 1 < len(bounds) else len(lines)
        ent = lines[s:e]
        raw = textnorm.join_lines([ln.text for ln in ent], ctx.lexicon).text
        if not raw:
            continue
        block_ids: list[str] = []
        for ln in ent:
            b = by_line.get(ln.id)
            if b is not None and b.id not in block_ids:
                block_ids.append(b.id)
        values, spans = regex_fields(raw)
        if "url" not in values:
            uri = _link_uri(ctx, ent)
            if uri:
                values["url"] = uri
        refs.append(Reference(
            id=f"ref-{len(refs) + 1:03d}", index=len(refs), label=_label(raw),
            block_ids=block_ids, raw=raw, fields=RefFields(**values), field_spans=spans,
            parse_source="regex" if values else "none", line_ids=[ln.id for ln in ent]))
    return refs


# ---------------------------------------------------------------- LLM fields

@dataclass
class _Parsed:
    """Grounded LLM fields of one batch, per reference index within the batch."""
    fields: list[dict[str, Any]]  # field -> value (authors: list[str])
    spans: list[dict[str, list[tuple[int, int]]]]
    flags: list[list[str]]
    n_strings: int
    n_ungrounded: int


def _ground_batch(refs: list[Reference], answer: Any) -> _Parsed:
    if not isinstance(answer, list):
        raise LLMBadOutput("references answer is not a JSON array")
    by_id: dict[str, dict] = {}
    for d in answer:
        if isinstance(d, dict) and isinstance(d.get("id"), str):
            by_id.setdefault(d["id"], d)
    out = _Parsed([], [], [], 0, 0)
    for k, ref in enumerate(refs):
        d = by_id.get(f"r{k + 1}", {})
        vals: dict[str, Any] = {}
        spans: dict[str, list[tuple[int, int]]] = {}
        flags: list[str] = []

        def miss(fld: str) -> None:
            out.n_ungrounded += 1
            if f"ungrounded:{fld}" not in flags:
                flags.append(f"ungrounded:{fld}")

        authors: list[str] = []
        a_spans: list[tuple[int, int]] = []
        for v in d.get("authors") or []:
            if not isinstance(v, str) or not v.strip():
                continue
            out.n_strings += 1
            g = ground_short(v, ref.raw)
            if g is None:
                miss("authors")
            elif (g.start, g.end) not in a_spans:
                authors.append(g.text)
                a_spans.append((g.start, g.end))
        if authors:
            vals["authors"], spans["authors"] = authors, a_spans
        for fld in _LLM_SCALARS:
            v = d.get(fld)
            if not isinstance(v, str) or not v.strip():
                continue
            if fld == "year" and ref.fields.year:
                continue  # the regex year wins; the LLM year is not used
            out.n_strings += 1
            g = ground_short(v, ref.raw)
            if g is None:
                miss(fld)
                continue
            vals[fld], spans[fld] = g.text, [(g.start, g.end)]
        out.fields.append(vals)
        out.spans.append(spans)
        out.flags.append(flags)
    return out


def batch_request(refs: list[Reference], attempt: int) -> ChatRequest:
    """The fields request of one batch (the one builder of the serial call and the
    prefetch wave)."""
    entries = [(f"r{k + 1}", r.raw) for k, r in enumerate(refs)]
    return ChatRequest(prompt.build_fields_messages(entries), stage=NAME,
                       prompt_version=prompt.VERSION, think=False, temperature=0.0,
                       max_tokens=prompt.fields_max_tokens(len(refs),
                                                           sum(len(r.raw) for r in refs)),
                       json_schema=prompt.fields_schema([e[0] for e in entries]),
                       attempt=attempt)


def _call_batch(ctx: ParseContext, refs: list[Reference], attempt: int) -> _Parsed:
    assert ctx.llm is not None
    req = batch_request(refs, attempt)
    res = ctx.llm.chat(req.messages, **req.kwargs())
    if res.finish == "length":
        raise LLMBadOutput("references answer truncated (finish=length)")
    return _ground_batch(refs, res.parsed)


def _apply(refs: list[Reference], p: _Parsed) -> None:
    for ref, vals, spans, flags in zip(refs, p.fields, p.spans, p.flags):
        for fld, v in vals.items():
            setattr(ref.fields, fld, v)
            ref.field_spans[fld] = spans[fld]
        ref.flags.extend(f for f in flags if f not in ref.flags)
        ref.parse_source = "llm"


def parse_fields_llm(ctx: ParseContext, refs: list[Reference]) -> bool:
    """Fill LLM fields in batches; True when every batch succeeded."""
    if ctx.llm is None:
        return False
    cfg = ctx.config.references
    size = max(1, cfg.batch_size)
    ok = True
    concurrency.prefetch(ctx.llm, (batch_request(refs[b0:b0 + size], 0)
                                   for b0 in range(0, len(refs), size)))
    for b0 in range(0, len(refs), size):
        batch = refs[b0:b0 + size]
        try:
            first = _call_batch(ctx, batch, 0)
        except LLMUnavailable as exc:
            ctx.diag("warn", "references_llm_failed",
                     f"LLM unavailable ({str(exc)[:120]}); regex fields for references "
                     f"{b0 + 1}-{len(refs)}", stage=NAME)
            return False
        except (LLMError, CacheMiss) as exc:
            ctx.diag("warn", "references_llm_failed",
                     f"batch {b0 + 1}-{b0 + len(batch)}: {type(exc).__name__}: "
                     f"{str(exc)[:160]}; regex fields", stage=NAME)
            ok = False
            continue
        best = first
        if first.n_strings and first.n_ungrounded / first.n_strings > cfg.retry_ungrounded_frac:
            try:
                second = _call_batch(ctx, batch, 1)
            except (LLMError, CacheMiss):
                second = None
            if second is not None and second.n_ungrounded < first.n_ungrounded:
                best = second
        _apply(batch, best)
    return ok


# ---------------------------------------------------------------- run

def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    cfg = ctx.config.references
    llm = ctx.llm
    image = cfg.split_view == "image"
    if llm is not None:
        ctx.prompt_versions[NAME] = prompt.VERSION
        if cfg.llm_split:
            ctx.prompt_versions[SPLIT_STAGE] = (prompt.SPLIT_IMAGE_VERSION if image
                                                else prompt.VERSION)

    ctx.scratch.pop(LINES_KEY, None)
    lines = _flow_reference_lines(ctx)  # the base sequence, taken before any store
    got = image_split(ctx, lines) if (image and cfg.llm_split and llm is not None) else None
    if got is not None:
        seq, starts, answered = got
        ctx.scratch[LINES_KEY] = seq
        lines, strategy = seq, ("image" if answered else "rules")
    else:
        starts, strategy = entry_starts(ctx, lines) if not image else (
            sorted(rule_starts(ctx, lines) | {0}) if lines else [], "rules")
    refs = build_references(ctx, lines, starts)
    split_failed = (llm is not None and cfg.llm_split and bool(lines)
                    and strategy not in ("llm", "image"))
    fields_ok = parse_fields_llm(ctx, refs) if refs else True
    doc.references = refs

    if not refs and any(s.kind == "references" for s in doc.sections):
        ctx.diag("warn", "references_missing",
                 "a references heading exists but no reference entry was built", stage=NAME)
    ctx.diag("info", "reference_split_strategy",
             f"strategy {strategy}, {len(refs)} entries", stage=NAME)
    if llm is None:
        ctx.stage_methods[NAME] = "rules"
    elif split_failed or not fields_ok:
        ctx.stage_methods[NAME] = "fallback"
    else:
        ctx.stage_methods[NAME] = "llm"
