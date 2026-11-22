"""Stage `insights` (stage 13; DESIGN §11.2, §20 P8/P12).

One text-only, cached LLM call per paper. The model sees the reading flow rendered with
ids (`render_paper_text`) and returns claims with evidence quotes. Statements are
model-written and stored as `provenance="llm_generated"`; they never enter the flow text.
Every evidence quote is grounded against the cited block chain or table
(`check_claim`): a grounded quote is stored as the SOURCE substring, an ungrounded one
keeps the model's quote with `grounded=False`. Unsupported claims and result numbers that
do not occur in the grounded evidence are kept but flagged (diagnostics).
The input is cut to min(`insights.max_input_tokens`, the server's per-slot context minus
the answer budget, the prompt overhead and `SLOT_MARGIN_TOKENS`); a context overflow
re-renders it at `SHRINK` x the sent estimate (at most `MAX_SHRINKS` times).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from paperparse import textnorm
from paperparse.context import ParseContext
from paperparse.grounding import ground
from paperparse.llm import CacheMiss, LLMBadOutput, LLMContextOverflow, LLMError
from paperparse.llm.prompts import insights as prompts
from paperparse.model import Block, Claim, Document, Evidence, Insights, ResultClaim, Table

__all__ = ["NAME", "CHARS_PER_TOKEN", "GROUND_MIN_SCORE", "render_paper_text",
           "check_claim", "check_numbers", "run"]

NAME = "insights"

CHARS_PER_TOKEN = 3.2      # token estimate = characters / 3.2 (§11.2)
GROUND_MIN_SCORE = 0.9     # evidence quotes are grounded with this fuzzy floor
TABLE_SEP = " | "          # separator between caption and cells in a table source
TEMPERATURE = 0.2
SLOT_MARGIN_TOKENS = 512   # slot cap = n_ctx_slot - answer budget - prompt overhead - this
SHRINK = 0.8               # after a context overflow: re-render at 0.8 x the sent estimate
MAX_SHRINKS = 2            # at most this many re-renders after overflows

CAPTION_ROLES = frozenset({"figure_caption", "table_caption"})
OMITTED_FLOW_ROLES = frozenset({"reference_entry"})

# Section titles kept under truncation besides front/abstract (generic English stems).
_KEEP_TITLE_RE = re.compile(
    r"\b(introduc\w*|conclu\w*|result\w*|experiment\w*|evaluat\w*)\b", re.IGNORECASE)

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_YEAR_RE = re.compile(r"(?:19|20)\d\d")


# ---------------------------------------------------------------- helpers

def _est_tokens(n_chars: int) -> int:
    return math.ceil(n_chars / CHARS_PER_TOKEN)


def _block_or_none(doc: Document, bid: str | None) -> Block | None:
    if bid is None:
        return None
    try:
        return doc.block(bid)
    except KeyError:
        return None


def _chain(doc: Document, head: Block, *, flow_only: bool = False) -> list[Block]:
    """`head` followed by its `continues_to` chain (stops at cycles / unknown ids)."""
    out = [head]
    seen = {head.id}
    cur = head
    while cur.continues_to is not None:
        nxt = _block_or_none(doc, cur.continues_to)
        if nxt is None or nxt.id in seen or (flow_only and nxt.order is None):
            break
        out.append(nxt)
        seen.add(nxt.id)
        cur = nxt
    return out


def _join_chain(blocks: list[Block], lexicon: set[str] | None) -> textnorm.JoinResult:
    return textnorm.join_lines([b.text for b in blocks], lexicon)


def _one_line(s: str) -> str:
    return " ".join(s.split())


def _table_rows(t: Table) -> list[list[str]]:
    n_rows = max([t.n_rows] + [c.r + 1 for c in t.cells])
    n_cols = max([t.n_cols] + [c.c + 1 for c in t.cells])
    grid = [[""] * n_cols for _ in range(n_rows)]
    for c in t.cells:
        if 0 <= c.r < n_rows and 0 <= c.c < n_cols:
            grid[c.r][c.c] = _one_line(c.text)
    return grid


def _table_render(t: Table) -> str:
    label = t.label or "Table"
    lines = [f"[t:{t.id}] {label}"]
    for row in _table_rows(t):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- rendering

@dataclass
class _Entry:
    text: str
    kind: str                      # "para" | "heading" | "caption" | "table"
    section_id: str | None
    ids: list[str] = field(default_factory=list)   # block ids covered (paragraph chains)
    dropped: bool = False


def _section_keep(doc: Document) -> tuple[dict[str, str], dict[str, bool]]:
    """(section id -> kind, section id -> kept-under-truncation)."""
    by_id = {s.id: s for s in doc.sections}
    kind = {s.id: s.kind for s in doc.sections}
    keep: dict[str, bool] = {}
    for s in doc.sections:
        k = s.kind in ("front", "abstract")
        cur, seen = s, set()
        while not k and cur is not None and cur.id not in seen:
            seen.add(cur.id)
            if cur.kind == "body" and _KEEP_TITLE_RE.search(cur.title or ""):
                k = True
            cur = by_id.get(cur.parent) if cur.parent else None
        keep[s.id] = k
    return kind, keep


def render_paper_text(doc: Document, max_tokens: int, *,
                      lexicon: set[str] | None = None) -> tuple[str, dict]:
    """The paper's reading flow with ids, truncated to about `max_tokens` (§11.2).

    Paragraphs (`continues_to` chains as one entry under the first id) as
    `[b:<id>] text`; headings as `## title`; captions as `[b:<id>] (caption) text` after
    their float anchor; tables as `[t:<id>] <label>` plus pipe rows after their caption
    (else after their anchor). Reference entries, furniture and other floats are left
    out. Over budget: appendix sections are dropped from the end, then body sections from
    the end that are neither front/abstract/introduction/conclusion nor titled like
    results/experiments/evaluation, then (last resort) single paragraphs/tables from the
    end; headings and captions are always kept. Stats: `est_tokens`, `dropped_sections`
    (ids, in drop order), `dropped_entries` (entries dropped by the last resort).
    """
    flow = doc.flow_blocks()
    targeted = {b.continues_to for b in flow if b.continues_to is not None}
    flow_ids = {b.id for b in flow}

    entries: list[_Entry] = []
    entry_of: dict[str, int] = {}          # flow block id -> entry index
    emitted: set[str] = set()
    pending_tails: list[Block] = []

    def emit_flow(head: Block) -> None:
        chain = [b for b in _chain(doc, head, flow_only=True) if b.id not in emitted]
        if not chain or chain[0].id != head.id:
            return
        for b in chain:
            emitted.add(b.id)
        idx = len(entries)
        for b in chain:
            entry_of[b.id] = idx
        if head.role in OMITTED_FLOW_ROLES:
            entries.append(_Entry("", "omitted", head.section_id, [b.id for b in chain],
                                  dropped=True))
            return
        text = _join_chain(chain, lexicon).text
        if head.role == "heading":
            entries.append(_Entry(f"## {text}", "heading", head.section_id,
                                  [b.id for b in chain]))
        else:
            entries.append(_Entry(f"[b:{head.id}] {text}", "para", head.section_id,
                                  [b.id for b in chain]))

    for b in flow:
        if b.id in emitted:
            continue
        if b.id in targeted:
            pending_tails.append(b)   # emitted with its head; orphan tails handled below
            continue
        emit_flow(b)
    for b in pending_tails:           # tails whose head never emitted them (cycles)
        if b.id not in emitted:
            emit_flow(b)

    # floats placed after their anchors: (anchor entry index, page, block order key)
    order_of = {b.id: b.order for b in flow}
    sorted_flow = flow

    def anchor_index(anchor_id: str | None, page: int) -> int:
        if anchor_id is not None and anchor_id in entry_of:
            return entry_of[anchor_id]
        a = _block_or_none(doc, anchor_id)
        if a is not None and a.order is not None:
            best = -1
            for f in sorted_flow:
                if f.order is not None and f.order <= a.order and f.id in entry_of:  # type: ignore[operator]
                    best = entry_of[f.id]
            return best
        best = -1
        for f in sorted_flow:
            if f.page < page and f.id in entry_of:
                best = max(best, entry_of[f.id])
        return best

    tables_by_caption: dict[str, list[Table]] = {}
    for t in doc.tables:
        if t.caption_block_ids:
            tables_by_caption.setdefault(t.caption_block_ids[-1], []).append(t)

    floats: list[tuple[tuple, _Entry]] = []
    placed_tables: set[str] = set()
    seq = 0
    for b in doc.blocks:
        if b.role not in CAPTION_ROLES or b.id in flow_ids:
            continue
        ai = anchor_index(b.float_anchor, b.page)
        sec = entries[ai].section_id if ai >= 0 else None
        floats.append(((ai, seq), _Entry(f"[b:{b.id}] (caption) {_one_line(b.text)}",
                                         "caption", sec)))
        seq += 1
        for t in tables_by_caption.get(b.id, []):
            floats.append(((ai, seq), _Entry(_table_render(t), "table", sec)))
            placed_tables.add(t.id)
            seq += 1
    for t in doc.tables:
        if t.id in placed_tables:
            continue
        body = [x for x in (_block_or_none(doc, i) for i in t.body_block_ids) if x is not None]
        anchor = body[0].float_anchor if body else None
        ai = anchor_index(anchor, t.page)
        sec = entries[ai].section_id if ai >= 0 else None
        floats.append(((ai, seq), _Entry(_table_render(t), "table", sec)))
        seq += 1

    # merge: floats with anchor index i go right after entry i
    by_anchor: dict[int, list[_Entry]] = {}
    for (ai, _), e in sorted(floats, key=lambda x: x[0]):
        by_anchor.setdefault(ai, []).append(e)
    merged: list[_Entry] = list(by_anchor.get(-1, []))
    for i, e in enumerate(entries):
        merged.append(e)
        merged.extend(by_anchor.get(i, []))
    merged = [e for e in merged if e.kind != "omitted"]

    def total_chars() -> int:
        live = [e.text for e in merged if not e.dropped]
        return sum(len(t) for t in live) + 2 * max(0, len(live) - 1)

    stats: dict[str, Any] = {"dropped_sections": [], "dropped_entries": 0}
    droppable_kinds = ("para", "table")
    if _est_tokens(total_chars()) > max_tokens and merged:
        kind, keep = _section_keep(doc)
        sec_ids = [s.id for s in doc.sections]
        appendix = [s for s in sec_ids if kind.get(s) == "appendix"]
        other = [s for s in sec_ids if kind.get(s) != "appendix" and not keep.get(s, False)]
        chars = total_chars()
        for sid in list(reversed(appendix)) + list(reversed(other)):
            if _est_tokens(chars) <= max_tokens:
                break
            hit = [e for e in merged
                   if e.section_id == sid and e.kind in droppable_kinds and not e.dropped]
            if not hit:
                continue
            for e in hit:
                e.dropped = True
            stats["dropped_sections"].append(sid)
            chars = total_chars()
        if _est_tokens(chars) > max_tokens:   # last resort: single entries from the end
            front = {s for s in sec_ids if kind.get(s) in ("front", "abstract")}
            for protect_front in (True, False):
                for e in reversed(merged):
                    if _est_tokens(chars) <= max_tokens:
                        break
                    if e.dropped or e.kind not in droppable_kinds:
                        continue
                    if protect_front and e.section_id in front:
                        continue
                    e.dropped = True
                    stats["dropped_entries"] += 1
                    chars = total_chars()

    text = "\n\n".join(e.text for e in merged if not e.dropped)
    stats["est_tokens"] = _est_tokens(len(text))
    return text, stats


# ---------------------------------------------------------------- claims

def _table_source(t: Table) -> tuple[str, list[tuple[int, int]]]:
    """Caption + cell texts (row-major) joined by TABLE_SEP, and the separator spans."""
    parts = ([t.caption_text] if t.caption_text else [])
    parts += [c.text for c in sorted(t.cells, key=lambda c: (c.r, c.c))]
    out: list[str] = []
    seps: list[tuple[int, int]] = []
    pos = 0
    for i, p in enumerate(parts):
        if i:
            seps.append((pos, pos + len(TABLE_SEP)))
            out.append(TABLE_SEP)
            pos += len(TABLE_SEP)
        out.append(p)
        pos += len(p)
    return "".join(out), seps


def _strip_seps(source: str, start: int, end: int, seps: list[tuple[int, int]]) -> str:
    """source[start:end] with every cell separator inside the span replaced by a space.

    The stored quote then squash-matches the caption + cells text that verify (I9) uses.
    """
    pieces: list[str] = []
    pos = start
    for s, e in seps:
        if e <= start or s >= end:
            continue
        pieces.append(source[pos:max(pos, s)])
        pieces.append(" ")
        pos = min(max(pos, e), end)
    pieces.append(source[pos:end])
    return " ".join("".join(pieces).split())


def _parse_id(raw_id: str) -> tuple[str | None, str]:
    """("b"|"t"|None, id) from "b:<id>", "t:<id>", "[b:<id>]" or a bare id."""
    s = raw_id.strip().strip("[]").strip()
    if len(s) > 2 and s[1] == ":" and s[0] in "bBtT":
        return s[0].lower(), s[2:].strip()
    return None, s


def _block_evidence(doc: Document, b: Block, quote: str,
                    lexicon: set[str] | None) -> list[Evidence]:
    chain = _chain(doc, b)
    jr = _join_chain(chain, lexicon)
    g = ground(quote, jr.text, min_score=GROUND_MIN_SCORE)
    miss = [Evidence(block_id=b.id, table_id=None, quote=quote, start=None, end=None,
                     grounded=False)]
    if g is None:
        return miss
    # map the chain span back to (block, start, end) pieces
    pieces: dict[int, list[int]] = {}
    for m in jr.char_map[g.start:g.end]:
        if m is None:
            continue
        li, off = m
        pieces.setdefault(li, []).append(off)
    out: list[Evidence] = []
    for li in sorted(pieces):
        blk = chain[li]
        s, e = min(pieces[li]), max(pieces[li]) + 1
        piece = blk.text[s:e]
        if not piece.strip():
            continue
        out.append(Evidence(block_id=blk.id, table_id=None, quote=piece, start=s, end=e,
                            grounded=True))
    # every piece must be the exact chain text (canonical block text maps 1:1)
    if not out or "".join(textnorm.squash(e.quote) for e in out) != textnorm.squash(g.text):
        return miss
    return out


def _evidence(doc: Document, tables: dict[str, Table], raw: Any,
              lexicon: set[str] | None) -> list[Evidence]:
    if not isinstance(raw, dict):
        return []
    quote = str(raw.get("quote") or "")
    kind, rid = _parse_id(str(raw.get("id") or ""))
    unknown = [Evidence(block_id=None, table_id=None, quote=quote, start=None, end=None,
                        grounded=False)]
    if kind in ("t", None) and rid in tables:
        t = tables[rid]
        source, seps = _table_source(t)
        g = ground(quote, source, min_score=GROUND_MIN_SCORE) if source else None
        if g is None:
            return [Evidence(block_id=None, table_id=t.id, quote=quote, start=None,
                             end=None, grounded=False)]
        return [Evidence(block_id=None, table_id=t.id,
                         quote=_strip_seps(source, g.start, g.end, seps),
                         start=None, end=None, grounded=True)]
    if kind in ("b", None):
        b = _block_or_none(doc, rid)
        if b is not None:
            return _block_evidence(doc, b, quote, lexicon)
    return unknown


def check_claim(doc: Document, raw_claim: dict, *,
                lexicon: set[str] | None = None) -> Claim:
    """Ground every evidence quote of a raw model claim against its cited source.

    Evidence id `b:<id>` -> the block's text including its `continues_to` chain; `t:<id>`
    -> the table's caption + cell texts joined by " | ". A grounded quote is stored as the
    source substring (with block offsets; a quote spanning a continuation break becomes
    one evidence item per block); an ungrounded one keeps the model's quote with
    `grounded=False`; an unknown id gives `grounded=False` with no ids.
    """
    tables = {t.id: t for t in doc.tables}
    ev: list[Evidence] = []
    for item in raw_claim.get("evidence") or []:
        ev.extend(_evidence(doc, tables, item, lexicon))
    return Claim(statement=str(raw_claim.get("statement") or "").strip(), evidence=ev,
                 supported=any(e.grounded for e in ev), provenance="llm_generated")


def _numbers(s: str | None) -> list[str]:
    if not s:
        return []
    out = []
    for tok in _NUMBER_RE.findall(s):
        bare = tok.rstrip("%")
        if _YEAR_RE.fullmatch(bare):
            continue
        out.append(bare)
    return out


def check_numbers(claim: ResultClaim) -> bool:
    """Every number token of `statement` and `value` (4-digit years 19xx/20xx ignored)
    occurs as a token in the grounded evidence quotes (a trailing % is ignored)."""
    have: set[str] = set()
    for e in claim.evidence:
        if e.grounded:
            have.update(_numbers(e.quote))
    return all(n in have for n in _numbers(claim.statement) + _numbers(claim.value))


def _result_claim(doc: Document, raw: dict, lexicon: set[str] | None) -> ResultClaim:
    c = check_claim(doc, raw, lexicon=lexicon)

    def opt(k: str) -> str | None:
        v = raw.get(k)
        return v.strip() or None if isinstance(v, str) else None

    rc = ResultClaim(**c.model_dump(), metric=opt("metric"), value=opt("value"),
                     dataset=opt("dataset"), baseline=opt("baseline"),
                     numbers_supported=False)
    rc.numbers_supported = check_numbers(rc)
    return rc


# ---------------------------------------------------------------- own code, datasets

_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*://")


def _norm_url(u: str) -> str:
    s = u.strip().strip("<>()[]\"'").rstrip(".,;:").casefold()
    s = _SCHEME_RE.sub("", s)
    if s.startswith("www."):
        s = s[4:]
    s = s.rstrip("/")
    if s.endswith(".git"):
        s = s[:-4]
    return s.rstrip("/")


def _own_code(doc: Document, urls: Iterable[Any]) -> list[str]:
    wanted = {_norm_url(u) for u in urls if isinstance(u, str) and u.strip()}
    wanted.discard("")
    out: list[str] = []
    for r in doc.resources:
        if _norm_url(r.url) in wanted:
            r.own = True
            if r.url not in out:
                out.append(r.url)
        elif r.kind == "code_repo":
            r.own = False
    return out


def _datasets(doc: Document, names: Iterable[Any]) -> list[str]:
    flow = textnorm.norm_match(doc.flow_text(sep="\n"), "lenient")
    out: list[str] = []
    for n in names:
        if not isinstance(n, str):
            continue
        name = " ".join(n.split())
        key = textnorm.norm_match(name, "lenient")
        if key and key in flow and name not in out:
            out.append(name)
    return out


# ---------------------------------------------------------------- stage

def build_insights(ctx: ParseContext, parsed: dict) -> Insights:
    """Insights from a schema-valid answer, with diagnostics for unsupported claims."""
    doc = ctx.doc
    assert doc is not None
    lex = ctx.lexicon or None

    def one(raw: Any) -> Claim | None:
        if not isinstance(raw, dict):
            return None
        c = check_claim(doc, raw, lexicon=lex)
        return c if c.statement else None

    def many(raws: Any, limit: int | None) -> list[Claim]:
        out = [c for c in (one(r) for r in (raws or [])) if c is not None]
        return out[:limit] if limit is not None else out

    results = [_result_claim(doc, r, lex) for r in (parsed.get("results") or [])
               if isinstance(r, dict)]
    results = [r for r in results if r.statement][:prompts.MAX_RESULTS]
    ins = Insights(
        tldr=one(parsed.get("tldr")),
        problem=one(parsed.get("problem")),
        contributions=many(parsed.get("contributions"), prompts.MAX_CONTRIBUTIONS),
        methods=many(parsed.get("methods"), None),
        results=results,
        limitations=many(parsed.get("limitations"), prompts.MAX_LIMITATIONS),
        datasets=_datasets(doc, parsed.get("datasets") or []),
        own_code=_own_code(doc, parsed.get("own_code_urls") or []),
    )
    claims: list[Claim] = [c for c in (ins.tldr, ins.problem) if c is not None]
    claims += ins.contributions + ins.methods + ins.results + ins.limitations
    for c in claims:
        if not c.supported:
            ctx.diag("warn", "insight_unsupported", c.statement[:80], stage=NAME)
    for r in ins.results:
        if not r.numbers_supported:
            ctx.diag("warn", "insight_number_unsupported", r.statement[:80], stage=NAME)
    return ins


def _slot_ctx(llm: Any) -> int | None:
    """The server's per-slot context (`server_info()["n_ctx_slot"]`), or None."""
    configured = getattr(llm, "context_size", None)
    if isinstance(configured, int) and not isinstance(configured, bool) and configured > 0:
        return configured  # llm.context_size is set: do not ask the server
    fn = getattr(llm, "server_info", None)
    if fn is None:
        return None
    try:
        info = fn()
    except Exception:
        return None
    v = info.get("n_ctx_slot") if isinstance(info, dict) else None
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def _slot_cap(n_ctx_slot: int) -> int:
    """Input cap (estimate units) that leaves room for the answer and the prompt."""
    overhead = _est_tokens(sum(len(m["content"]) for m in prompts.build_messages("")
                               if isinstance(m.get("content"), str)))
    return n_ctx_slot - prompts.max_tokens - overhead - SLOT_MARGIN_TOKENS


def run(ctx: ParseContext) -> None:
    doc = ctx.doc
    assert doc is not None
    if ctx.llm is None:
        doc.insights = None
        ctx.diag("info", "insights_skipped", "no LLM: insights are not extracted",
                 stage=NAME)
        ctx.stage_methods[NAME] = "skipped"
        return

    cfg = ctx.config.insights
    lex = ctx.lexicon or None
    n_ctx_slot = _slot_ctx(ctx.llm)
    cap = cfg.max_input_tokens
    if n_ctx_slot is not None:
        cap = max(1, min(cap, _slot_cap(n_ctx_slot)))
    text, stats = render_paper_text(doc, cap, lexicon=lex)
    if not text.strip():
        doc.insights = None
        ctx.diag("info", "insights_skipped", "no flow text: insights are not extracted",
                 stage=NAME)
        ctx.stage_methods[NAME] = "skipped"
        return

    ctx.prompt_versions[NAME] = prompts.VERSION
    kw = dict(stage=NAME, prompt_version=prompts.VERSION, max_tokens=prompts.max_tokens,
              temperature=TEMPERATURE, json_schema=prompts.schema())
    parsed: Any = None
    err: Exception | None = None
    shrinks = 0
    while True:
        messages = prompts.build_messages(text)
        try:
            parsed = ctx.llm.chat(messages, think=cfg.think, attempt=0, **kw).parsed
        except LLMContextOverflow as e:
            # The estimate under-counted: cut the input below what was just sent.
            if shrinks >= MAX_SHRINKS:
                err = e
                break
            new_cap = max(1, math.floor(SHRINK * stats["est_tokens"]))
            new_text, new_stats = render_paper_text(doc, new_cap, lexicon=lex)
            if new_text == text:
                err = e
                break
            shrinks += 1
            cap, text, stats = new_cap, new_text, new_stats
            continue
        except LLMBadOutput:
            try:
                parsed = ctx.llm.chat(messages, think=False, attempt=1, **kw).parsed
            except (LLMError, CacheMiss) as e:
                err = e
        except (LLMError, CacheMiss) as e:
            err = e
        break
    dropped = bool(stats["dropped_sections"] or stats["dropped_entries"])
    if dropped:
        ctx.diag("info", "insights_input_truncated",
                 f"input cut to ~{stats['est_tokens']} tokens: dropped sections "
                 f"{', '.join(stats['dropped_sections']) or '-'}, "
                 f"{stats['dropped_entries']} more entries", stage=NAME)
        if cap < cfg.max_input_tokens:
            ctx.diag("info", "insights_slot_budget",
                     f"input cap {cap} (config {cfg.max_input_tokens}, slot n_ctx "
                     f"{n_ctx_slot if n_ctx_slot is not None else '-'}, "
                     f"{shrinks} shrinks after context overflow)", stage=NAME)
    if err is not None or not isinstance(parsed, dict):
        doc.insights = None
        ctx.diag("warn", "insights_failed",
                 f"insights call failed: {err!r}"[:300] if err is not None
                 else "insights answer is not an object", stage=NAME)
        ctx.stage_methods[NAME] = "fallback"
        return
    doc.insights = build_insights(ctx, parsed)
    ctx.stage_methods[NAME] = "llm"
