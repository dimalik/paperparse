"""Prompt ``facts/v1``: result tuples per results table (PKG-20261127-182; design §6c, part 2 §15.1–§15.2).

Which tables (``select_tables``): tables with ≥ ``MIN_NUMERIC`` (4) numeric cells (``tables.numeric_cells``)
and a non-empty caption; at most ``MAX_TABLES`` (12) per paper, largest first by numeric cells (then table
id). A table above ``WINDOW_ROWS`` × ``WINDOW_COLS`` (60 × 20) is cut to that window and marked.

Input per table (``render_table_input``, deterministic, ≤ ``max_chars`` = 6 000): the paper title, the
table's section path and mention context (the sentences that mention the caption's label; the chunker's
``table`` record of PKG-176, ``RichConfig`` with only ``mention_context`` on), the caption, then the grid
of ``tables.grid`` (the coordinates ``enrich.ground`` checks) one row per line, header rows first as
stored: ``r3 | c0: Ours | c2: 61.5`` (empty cells left out). Over budget: the mention context is cut
first (whole sentences), then trailing rows are dropped and marked.

The answer (``SCHEMA_JSON``, grammar-constrained, at most ``MAX_FACTS`` = 150 items, ``maxLength`` on every
string) lists every numeric cell that is an evaluation result with ``{row, col, value, metric, task,
dataset, language, split, system, is_own, row_header, col_header}``. ``to_facts`` turns it into
``paperparse-enrich/1`` facts without repairing them: ``locator`` = object id, row, col, headers (empty →
null), ``quote`` = the cell text of the stored grid (the row's non-empty cells when the cell is shorter than
3 characters, so that ``ground``'s quote check can see it; empty when the cell is outside the grid).

**Strict tuple grounding** (``strict_ground``; ``TUPLE_GROUND_FORMAT``), applied by ``enrich.store.compute``
to every record of a ``facts/…`` profile *after* ``ground`` (whose rules are unchanged). A tuple stays
``grounded`` only when all of these hold (the details go to ``checks.tuple``):

1. ``ground``'s checks: the quote is found in the table, the value is a number of the quote, the value
   equals the first number of cell (row, col), the stated headers are found;
2. **value verbatim**: the value as written (emphasis stripped, folded) occurs in the cell text at a number
   boundary — ``61.5`` in ``**61.5**±0.2`` yes; ``61.50`` for ``61.5`` no, ``1.5`` in ``61.5`` no;
3. **headers exact**: a stated row header equals (normalised) a cell left of the value in its row, or all of
   them joined (``ground`` accepts a substring); a stated column header equals the header path
   above the cell or one of its components (``ground``'s rule); a header the table has (a row label left of
   the cell, a header path above it) must be stated;
4. **names supported**: ``metric`` and, when given, ``dataset``, ``system`` and ``split`` occur as whole words
   (normalised, token-bounded) in what the model was shown — title, section path, caption, mention context,
   the table's cells, or the cell's own header path joined as printed (``Dev / F0.5``). ``task`` and ``language`` may be inferred: each is ``stated`` when it occurs as whole
   words in the paper's text (or the shown input), else ``inferred``; ``checks.label_source`` is ``stated``
   only when every given one is stated.

A wrong number shown as a result is the worst failure of the results layer: only tuples that pass are
indexed and searchable; the others stay in the record, marked.

``PROMPT_SHA256`` covers the texts, schema, request shape, the selection / window / input constants and
``FACTS_INPUT_FORMAT`` (bump by hand when the rendering or ``to_facts`` changes what is seen or stored).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re

from .ground import fold, strip_emphasis
from .prompt_meta import CUT_RETRY, RETRY_NOTE, RUN_KEY, SAMPLING, base_profile, retry_messages, string_errors
from .schema import SCHEMA, norm_term
from .tables import grid, header_path, number, numeric_cells

__all__ = ["PROMPT_VERSION", "FACTS_INPUT_FORMAT", "TUPLE_GROUND_FORMAT", "SYSTEM", "USER_TEMPLATE", "SCHEMA_JSON",
           "PROMPT_SHA256", "REQUEST_SHAPE", "MIN_NUMERIC", "MAX_TABLES", "WINDOW_ROWS", "WINDOW_COLS", "MAX_FACTS",
           "DEFAULT_MAX_CHARS", "DEFAULT_MAX_TOKENS", "SEED", "MAX_LEN", "is_facts_profile", "table_contexts",
           "select_tables", "render_table_input", "messages", "retry_messages", "profile", "base_profile", "to_facts",
           "make_record", "strict_ground", "string_errors", "CUT_RETRY", "SAMPLING", "RUN_KEY", "label_source"]

PROMPT_VERSION = "facts/v1"
FACTS_INPUT_FORMAT = 1
TUPLE_GROUND_FORMAT = 2  # 2: a row header may be any printed cell left of the value; names may be the header path
MIN_NUMERIC = 4
MAX_TABLES = 12
WINDOW_ROWS = 60
WINDOW_COLS = 20
MAX_FACTS = 150
DEFAULT_MAX_CHARS = 6_000
DEFAULT_MAX_TOKENS = 12_288  # 150 tuples × ≈ 70 tokens; answers stop when done
SEED = 20261127
MIN_QUOTE = 3  # ``ground.Source.found`` needs a quote of ≥ 3 characters
MAX_LEN = {"value": 40, "name": 120, "system": 160, "header": 200, "short": 60}

SYSTEM = (
    "You read one table of a research paper and list its evaluation results. The input gives the paper title, "
    "the table's section, the caption, sentences that mention the table and the table cells, one row per line: "
    "'r3 | c0: Ours | c2: 61.5' means row 3, column 0 holds 'Ours' and column 2 holds '61.5'. Answer with one "
    "JSON object that follows the given schema and nothing else, written compactly on a single line.")

USER_TEMPLATE = (
    "For every numeric cell that is an evaluation result (a score of a system on a task or dataset), give "
    "{{row, col, value, metric, task, dataset, language, split, system, is_own, row_header, col_header}}:\n"
    "- row, col: the cell's coordinates as shown; value: the number exactly as printed in the cell;\n"
    "- row_header: the row's label cell copied as printed (e.g. the system name); col_header: the column's "
    "header copied as printed (for stacked headers the lowest one, or all joined with ' / ');\n"
    "- metric, task, dataset, language, split, system: copy the names as printed in the table, caption or "
    "sentences; leave a field empty (\"\") when the table, caption and sentences do not state it; language is "
    "the natural language of the data when stated;\n"
    "- is_own: true when the row is the paper's own system or method, false when it is a baseline or prior "
    "work, null when unclear.\n"
    "Do not compute or convert numbers. Skip counts, sizes, hyperparameters, dataset statistics, costs and "
    "times. At most " + str(MAX_FACTS) + " results; an empty list is fine.\n\n{table}")

REQUEST_SHAPE = {"chat_template_kwargs": {"enable_thinking": False}, "response_format": "json_schema",
                 "strict": True, "cut_retry": CUT_RETRY, "retry": "first exchange + error list, same sampling"}


def _str(n: str, lo: int = 0) -> dict:
    out = {"type": "string", "maxLength": MAX_LEN[n]}
    if lo:
        out["minLength"] = lo
    return out


def _schema() -> dict:
    item = {"row": {"type": "integer", "minimum": 0, "maximum": 10_000},
            "col": {"type": "integer", "minimum": 0, "maximum": 10_000},
            "value": _str("value", 1), "metric": _str("name", 1), "task": _str("name"), "dataset": _str("name"),
            "language": _str("short"), "split": _str("short"), "system": _str("system"),
            "is_own": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
            "row_header": _str("header"), "col_header": _str("header")}
    return {"type": "object",
            "properties": {"facts": {"type": "array", "maxItems": MAX_FACTS,
                                     "items": {"type": "object", "properties": item, "required": list(item),
                                               "additionalProperties": False}}},
            "required": ["facts"], "additionalProperties": False}


SCHEMA_JSON = _schema()
_ITEM_KEYS = tuple(SCHEMA_JSON["properties"]["facts"]["items"]["properties"])


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


PROMPT_SHA256 = _sha({"version": PROMPT_VERSION, "format": FACTS_INPUT_FORMAT, "system": SYSTEM,
                      "user": USER_TEMPLATE, "retry": RETRY_NOTE, "schema": SCHEMA_JSON, "request": REQUEST_SHAPE,
                      "sampling": SAMPLING, "select": [MIN_NUMERIC, MAX_TABLES], "window": [WINDOW_ROWS, WINDOW_COLS]})


def is_facts_profile(prof) -> bool:
    """A record profile (dict) or profile id (str) of this prompt family (``facts/…`` → ``facts-…``)."""
    if isinstance(prof, dict):
        return str(prof.get("prompt") or "").startswith("facts/")
    return str(prof or "").startswith("facts-")


# --- tables and their context -------------------------------------------------------------------

def _blocks(doc: dict) -> dict:
    return {b["id"]: b for b in doc.get("blocks") or []}


def _caption(doc: dict, table: dict, by: dict | None = None) -> str:
    b = (by if by is not None else _blocks(doc)).get(table.get("caption_id") or "")
    return " ".join(((b or {}).get("md") or "").split())


def title_of(doc: dict) -> str:
    t = next((b for b in doc.get("blocks") or [] if b.get("role") == "title"), None)
    return " ".join(((t or {}).get("md") or "").split())


def table_contexts(doc: dict) -> dict:
    """``{table id: {"section_path": [...], "context": str}}`` from the chunker's table records (mention
    context only); ``{}`` when the document cannot be chunked."""
    from ..corpus.chunker import RichConfig, chunk_paper
    try:
        ch = chunk_paper(doc, rich=RichConfig(section=False, mention_context=True, cite_context=False,
                                              table_row=False, text_forms=False))
    except (ValueError, KeyError, TypeError, IndexError):
        return {}
    out = {}
    for c in ch.get("chunks") or []:
        if c.get("kind") == "table" and c.get("object_id"):
            out[c["object_id"]] = {"section_path": list(c.get("section_path") or []),
                                   "context": " ".join((c.get("context") or "").split())}
    return out


def select_tables(doc: dict, max_tables: int = MAX_TABLES) -> list[dict]:
    """``[{object_id, n_numeric, rows, cols}]``: the tables the pass asks about, largest first."""
    by = _blocks(doc)
    cands = []
    for t in doc.get("tables") or []:
        if not isinstance(t, dict) or not t.get("id") or not _caption(doc, t, by):
            continue
        try:
            g = grid(t)
            n = len(numeric_cells(t))
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        if n < MIN_NUMERIC:
            continue
        cands.append({"object_id": t["id"], "n_numeric": n, "rows": len(g), "cols": max((len(r) for r in g), default=0)})
    cands.sort(key=lambda x: (-x["n_numeric"], x["object_id"]))
    return cands[:max(0, int(max_tables))]


def _cut_sentences(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    out = ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        cand = f"{out} {s}" if out else s
        if len(cand) > budget:
            break
        out = cand
    return out


def render_table_input(doc: dict, table_id: str, *, max_chars: int = DEFAULT_MAX_CHARS,
                       contexts: dict | None = None) -> tuple[str, dict]:
    """``(text, info)`` for one table (see the module notes); ``info``: ``rows``, ``cols`` (stored grid),
    ``rows_shown``, ``cols_shown``, ``windowed``, ``rows_dropped`` (for the character budget),
    ``context_cut``. ``KeyError`` for an unknown table."""
    t = next((x for x in doc.get("tables") or [] if isinstance(x, dict) and x.get("id") == table_id), None)
    if t is None:
        raise KeyError(table_id)
    ctxs = contexts if contexts is not None else table_contexts(doc)
    cx = ctxs.get(table_id) or {}
    g = grid(t)
    n_rows, n_cols = len(g), max((len(r) for r in g), default=0)
    windowed = n_rows > WINDOW_ROWS or n_cols > WINDOW_COLS
    rows = [r[:WINDOW_COLS] for r in g[:WINDOW_ROWS]]
    lines = []
    for i, row in enumerate(rows):
        cells = [f"c{j}: {' '.join(c.split())}" for j, c in enumerate(row) if c.strip()]
        lines.append(" | ".join([f"r{i}"] + cells))
    head = [f"Paper: {title_of(doc) or '(no title)'}",
            f"Section: {' › '.join(cx.get('section_path') or []) or '(none)'}",
            f"Caption: {_caption(doc, t)}"]
    ctx = cx.get("context") or ""
    mark = (f"[cut: the table has {n_rows} rows × {n_cols} columns; only rows r0–r{len(rows) - 1} and columns "
            f"c0–c{min(n_cols, WINDOW_COLS) - 1} are shown]") if windowed else ""
    grid_head = "Table:"

    def text(c: str, body: list[str], tail: str) -> str:
        parts = head + [f"Mentions: {c or '(none)'}", grid_head] + body + ([tail] if tail else []) + ([mark] if mark else [])
        return "\n".join(parts)

    out = text(ctx, lines, "")
    cut_ctx = False
    if len(out) > max_chars:  # the mention context first
        over = len(out) - max_chars
        new = _cut_sentences(ctx, max(0, len(ctx) - over))
        cut_ctx = new != ctx
        ctx = new
        out = text(ctx, lines, "")
    dropped = 0
    body = list(lines)
    while len(out) > max_chars and len(body) > 1:
        body.pop()
        dropped += 1
        out = text(ctx, body, f"[rows r{len(body)}–r{len(lines) - 1} not shown]")
    if len(out) > max_chars:
        out = out[:max_chars]
    info = {"rows": n_rows, "cols": n_cols, "rows_shown": len(body), "cols_shown": min(n_cols, WINDOW_COLS),
            "windowed": windowed, "rows_dropped": dropped, "context_cut": cut_ctx}
    return out, info


def messages(table_text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_TEMPLATE.format(table=table_text)}]


def profile(model: str, *, max_chars: int = DEFAULT_MAX_CHARS, max_tokens: int = DEFAULT_MAX_TOKENS,
            seed: int = SEED, sampling: str = "greedy", max_tables: int = MAX_TABLES) -> dict:
    """The record's ``profile`` without run facts (its ``profile_id`` is ``facts-v1__<model>``)."""
    if sampling not in SAMPLING:
        raise ValueError(f"unknown sampling {sampling!r}; known: {sorted(SAMPLING)}")
    return {"prompt": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "model": str(model),
            "params": {"temperature": SAMPLING[sampling]["temperature"], "sampling": sampling, "seed": int(seed),
                       "max_chars": int(max_chars), "max_tokens": int(max_tokens), "max_tables": int(max_tables)}}


# --- answers → facts ----------------------------------------------------------------------------

def _quote(g: list[list[str]], r, c) -> str:
    if not (isinstance(r, int) and isinstance(c, int) and 0 <= r < len(g) and 0 <= c < len(g[r])):
        return ""
    cell = g[r][c]
    if len(fold(strip_emphasis(cell))) >= MIN_QUOTE:
        return cell
    return " ".join(x for x in g[r] if x.strip())


def to_facts(table: dict, model_out) -> list:
    """Schema facts from one table's answer (``table``: ``{object_id, grid}``), unrepaired: a malformed
    answer gives items that ``schema.validate`` rejects."""
    if not isinstance(model_out, dict) or not isinstance(model_out.get("facts"), list):
        return [{"_model_answer": model_out}]
    g = table["grid"]
    out = []
    for it in model_out["facts"]:
        if not isinstance(it, dict):
            out.append({"_model_item": it})
            continue
        r, c = it.get("row"), it.get("col")
        f = {"metric": it.get("metric"), "value": it.get("value"),
             "locator": {"object_id": table["object_id"], "row": r, "col": c,
                         "row_header": (it.get("row_header") or None), "col_header": (it.get("col_header") or None)},
             "quote": _quote(g, r, c)}
        for k in ("task", "dataset", "language", "split", "system"):
            v = it.get(k)
            if v not in (None, ""):
                f[k] = v
        if it.get("is_own") is not None:
            f["is_own"] = it.get("is_own")
        for k in it:
            if k not in _ITEM_KEYS:
                f[f"_model_{k}"] = it[k]  # kept: the schema rejects it
        out.append(f)
    return out


def make_record(paper_id: str, facts: list, prof: dict, usage: dict | None, run: dict | None = None) -> dict:
    """A ``paperparse-enrich/1`` record holding only facts (``keywords`` and ``meta`` empty)."""
    u = usage or {}
    p = copy.deepcopy(prof)
    if run is not None:
        p.setdefault("params", {})[RUN_KEY] = dict(run)
    return {"schema": SCHEMA, "paper_id": paper_id, "profile": p,
            "usage": {"tokens_in": u.get("tokens_in"), "tokens_out": u.get("tokens_out"), "cost_usd": 0},
            "keywords": [], "meta": {}, "facts": list(facts)}


# --- strict tuple grounding ---------------------------------------------------------------------

def _pad(s: str) -> str:
    return f" {s} "


def _has_words(hay_padded: str, name) -> bool:
    n = norm_term(name)
    return bool(n) and _pad(n) in hay_padded


_NUMCHAR = re.compile(r"[0-9.,]")


def _verbatim(value, cell: str) -> bool:
    """The value as written occurs in the cell at a number boundary (both folded, emphasis stripped)."""
    v = fold(strip_emphasis(str(value if value is not None else "")))
    s = fold(strip_emphasis(cell or ""))
    if not v:
        return False
    start = 0
    while True:
        i = s.find(v, start)
        if i < 0:
            return False
        before = s[i - 1] if i > 0 else ""
        after = s[i + len(v)] if i + len(v) < len(s) else ""
        if not (before and (_NUMCHAR.match(before) or before.isalnum())) and not (
                after and (after.isdigit() or (after in ".," and i + len(v) + 1 < len(s) and s[i + len(v) + 1].isdigit()))):
            return True
        start = i + 1


def label_source(f: dict) -> str | None:
    t = ((f.get("checks") or {}).get("tuple") or {})
    return t.get("label_source")


def strict_ground(rec: dict, doc: dict) -> dict:
    """``rec`` (already grounded by ``ground.ground``) with the strict tuple rule applied (module notes);
    returns ``rec`` (changed in place): ``checks.tuple`` per fact, ``grounded`` and ``stats.facts_grounded``."""
    from .render import flow_text
    tables = {t["id"]: t for t in doc.get("tables") or [] if isinstance(t, dict) and t.get("id")}
    by = _blocks(doc)
    ctxs = table_contexts(doc)
    title = title_of(doc)
    flow = _pad(norm_term(flow_text(doc)))
    shown: dict = {}
    grids: dict = {}
    for f in rec.get("facts") or []:
        loc = f.get("locator") or {}
        checks = f.setdefault("checks", {})
        oid = loc.get("object_id")
        if oid is None:  # a block fact: no tuple rule (the facts pass writes table facts only)
            checks["tuple"] = {"format": TUPLE_GROUND_FORMAT, "ok": False, "why": "not a table cell"}
            f["grounded"] = False
            continue
        t = tables.get(oid)
        if oid not in grids:
            grids[oid] = grid(t) if t is not None else []
            cx = ctxs.get(oid) or {}
            parts = [title, " ".join(cx.get("section_path") or []), _caption(doc, t, by) if t else "",
                     cx.get("context") or ""] + [c for row in grids[oid] for c in row]
            shown[oid] = _pad(norm_term(" ".join(parts)))
        g = grids[oid]
        r, c = loc.get("row"), loc.get("col")
        inside = isinstance(r, int) and isinstance(c, int) and 0 <= r < len(g) and 0 <= c < len(g[r])
        cell = g[r][c] if inside else ""
        verbatim = inside and _verbatim(f.get("value"), cell)
        left = [x for x in (g[r][:c] if inside else []) if x.strip()]
        row_labels = [n for n in (norm_term(x) for x in left if number(x) is None) if n]
        printed = [n for n in (norm_term(x) for x in left) if n]  # every cell left of the value, as printed
        rh = norm_term(loc.get("row_header"))
        if rh:
            row_ok = rh in printed or rh == " ".join(row_labels) or rh == " ".join(printed)
        else:
            row_ok = inside and not row_labels
        comps = header_path(g, r, c) if inside else []
        # the cell's own header path and row labels, joined as printed ("Dev / F0.5" names a metric too)
        own = _pad(" | ".join([norm_term(" ".join(comps)), *[norm_term(x) for x in comps], " ".join(row_labels)]))
        if loc.get("col_header"):
            col_ok = (checks.get("col_header_match") is not None)
        else:
            col_ok = inside and not comps
        sup = {}
        for k in ("metric", "dataset", "system", "split"):
            sup[k] = None if not f.get(k) else (
                "input" if _has_words(shown[oid], f[k]) or _has_words(own, f[k]) else None)
        for k in ("task", "language"):
            if not f.get(k):
                sup[k] = None
            elif _has_words(shown[oid], f[k]) or _has_words(own, f[k]):
                sup[k] = "input"
            elif _has_words(flow, f[k]):
                sup[k] = "paper"
            else:
                sup[k] = None
        names_ok = bool(sup["metric"]) and all(sup[k] for k in ("dataset", "system", "split") if f.get(k))
        given = [k for k in ("task", "language") if f.get(k)]
        src = "stated" if all(sup[k] for k in given) else "inferred"
        base = bool(f.get("grounded"))
        ok = base and verbatim and row_ok and col_ok and names_ok
        why = [w for w, bad in (("ground", not base), ("value not verbatim in the cell", not verbatim),
                                ("row header", not row_ok), ("column header", not col_ok),
                                ("name not in the input", not names_ok)) if bad]
        checks["tuple"] = {"format": TUPLE_GROUND_FORMAT, "ok": ok, "value_verbatim": verbatim,
                           "row_header_ok": row_ok, "col_header_ok": col_ok, "support": sup, "label_source": src,
                           "why": why}
        f["grounded"] = ok
    st = rec.setdefault("stats", {})
    st["facts"] = len(rec.get("facts") or [])
    st["facts_grounded"] = sum(1 for f in rec.get("facts") or [] if f.get("grounded"))
    return rec
