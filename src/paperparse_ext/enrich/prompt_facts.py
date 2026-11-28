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
4. **names belong to the cell** (B1): ``metric`` and, when given, ``dataset``, ``system`` and ``split`` occur
   as whole words (normalised by ``name_norm``: LaTeX text wrappers such as ``\\text{}``/``\\mathrm{}`` and
   ``<sub>``/``<sup>`` folded, on both sides) in the cell's own labels — its row labels (every non-empty cell
   left of it) and its header path (components and joined) — or in the table's context (title, section path,
   caption, mention sentences); never merely somewhere else in the table. **Conflict rule**: a name equal to
   another data row's label or another column's header component, and not the cell's own, is rejected
   (``checks.tuple.conflicts``). ``task`` and ``language`` may be inferred: each is ``stated`` when it occurs as
   whole words in the shown input or the paper's text, else ``inferred``; ``checks.label_source`` is
   ``stated`` only when every given one is stated. ``checks.tuple`` also stores ``row_labels`` and
   ``col_path`` (from the grid; M9).

Header rows come from the table's structure (``tables.header_rows``: ``<thead>`` / leading all-``<th>`` rows /
rows above a pipe separator; else row 0), computed once per grid (``tables.header_components``).

A wrong number shown as a result is the worst failure of the results layer: only tuples that pass are
indexed and searchable; the others stay in the record, marked.

``PROMPT_SHA256`` covers the texts, schema, request shape, the window / input constants, ``FACTS_INPUT_FORMAT``
(bump by hand when the rendering or ``to_facts`` changes what is seen or stored), ``CONTEXT_FORMAT`` (the
chunker's table record: section path, mention context) and ``layout.TABLE_GRID_FORMAT``. The number of tables
per paper is the profile parameter ``tables_per_paper``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re

from .ground import fold, strip_emphasis
from .prompt_meta import CUT_RETRY, RETRY_NOTE, RUN_KEY, SAMPLING, base_profile, retry_messages, string_errors
from .schema import SCHEMA, norm_term
from .tables import bare_number, grid, header_components, header_rows, number, numeric_cells

__all__ = ["PROMPT_VERSION", "FACTS_INPUT_FORMAT", "TUPLE_GROUND_FORMAT", "SYSTEM", "USER_TEMPLATE", "SCHEMA_JSON",
           "PROMPT_SHA256", "REQUEST_SHAPE", "MIN_NUMERIC", "MAX_TABLES", "WINDOW_ROWS", "WINDOW_COLS", "MAX_FACTS",
           "DEFAULT_MAX_CHARS", "DEFAULT_MAX_TOKENS", "SEED", "MAX_LEN", "is_facts_profile", "table_contexts",
           "select_tables", "render_table_input", "messages", "retry_messages", "profile", "base_profile", "to_facts",
           "make_record", "strict_ground", "string_errors", "CUT_RETRY", "SAMPLING", "RUN_KEY", "label_source"]

PROMPT_VERSION = "facts/v1"
FACTS_INPUT_FORMAT = 1
TUPLE_GROUND_FORMAT = 3  # 3: names belong to the cell (own row labels / header path / context), conflict rule, LaTeX folding
CONTEXT_FORMAT = 1  # bump when the chunker's table record (section path, mention context) used here changes
MIN_NUMERIC = 4
MAX_TABLES = 12  # tables per paper (profile ``tables_per_paper``)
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


def _table_grid_format() -> int:
    from ..index.layout import TABLE_GRID_FORMAT
    return TABLE_GRID_FORMAT


PROMPT_SHA256 = _sha({"version": PROMPT_VERSION, "format": FACTS_INPUT_FORMAT, "system": SYSTEM,
                      "user": USER_TEMPLATE, "retry": RETRY_NOTE, "schema": SCHEMA_JSON, "request": REQUEST_SHAPE,
                      "sampling": SAMPLING, "select": [MIN_NUMERIC], "window": [WINDOW_ROWS, WINDOW_COLS],
                      "context_format": CONTEXT_FORMAT, "table_grid_format": _table_grid_format()})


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
            seed: int = SEED, sampling: str = "greedy", tables_per_paper: int = MAX_TABLES) -> dict:
    """The record's ``profile`` without run facts (its ``profile_id`` is ``facts-v1__<model>``)."""
    if sampling not in SAMPLING:
        raise ValueError(f"unknown sampling {sampling!r}; known: {sorted(SAMPLING)}")
    return {"prompt": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "model": str(model),
            "params": {"temperature": SAMPLING[sampling]["temperature"], "sampling": sampling, "seed": int(seed),
                       "max_chars": int(max_chars), "max_tokens": int(max_tokens),
                       "tables_per_paper": int(tables_per_paper)}}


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


_LATEX_WRAP = re.compile(r"\\(?:text|textrm|textsf|texttt|textbf|textit|textup|textnormal|mathrm|mathbf|mathit|"
                         r"mathsf|mathtt|mathcal|mathbb|operatorname|boldsymbol|bm|emph|mbox)\s*\{([^{}]*)\}")
_SUBSUP = re.compile(r"</?(?:sub|sup)\s*>", re.I)


def name_norm(s) -> str:
    """``norm_term`` after folding LaTeX text wrappers (``\\text{Amp}`` → ``Amp``) and ``<sub>``/``<sup>``
    tags; used on both sides of the name-support check only."""
    t = str(s or "")
    prev = None
    while prev != t:
        prev = t
        t = _LATEX_WRAP.sub(r"\1", t)
    return norm_term(_SUBSUP.sub("", t))


def _has_words(hay_padded: str, name) -> bool:
    n = name_norm(name)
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


class _TableIndex:
    """Per table: grid, structural header rows, and the label sets the conflict rule needs."""

    def __init__(self, table: dict | None):
        self.g = grid(table) if table is not None else []
        self.n_head = header_rows(table) if table is not None else 1
        self.comps = header_components(self.g, self.n_head)  # once per grid
        self._rowlabels: dict = {}
        self._other: dict = {}

    def path(self, r: int, c: int) -> list[str]:
        return [x for i, x in self.comps.get(c, ()) if i < r]

    def row_labels(self, r: int, c: int) -> list[str]:
        """Every non-empty cell left of the value that is not a bare number, as printed (M9)."""
        return [x for x in self.g[r][:c] if x.strip() and not bare_number(x)]

    def _labels_of_row(self, r: int) -> set:
        if r not in self._rowlabels:
            row = self.g[r]
            first = next((j for j, x in enumerate(row) if number(x) is not None), len(row))
            self._rowlabels[r] = {name_norm(x) for x in row[:first] if x.strip()} - {""}
        return self._rowlabels[r]

    def other_labels(self, r: int, c: int) -> set:
        """Labels of other data rows and header components of other columns (conflict rule, B1)."""
        if (r, c) in self._other:
            return self._other[(r, c)]
        out: set = set()
        for i in range(self.n_head, len(self.g)):
            if i != r:
                out |= self._labels_of_row(i)
        for j, items in self.comps.items():
            if j != c:
                out |= {name_norm(x) for i, x in items if i < self.n_head}
        self._other[(r, c)] = out - {""}
        return self._other[(r, c)]


def strict_ground(rec: dict, doc: dict) -> dict:
    """``rec`` (already grounded by ``ground.ground``) with the strict tuple rule applied (module notes);
    returns ``rec`` (changed in place): ``checks.tuple`` per fact, ``grounded`` and ``stats.facts_grounded``."""
    from .render import flow_text
    tables = {t["id"]: t for t in doc.get("tables") or [] if isinstance(t, dict) and t.get("id")}
    by = _blocks(doc)
    ctxs = table_contexts(doc)
    title = title_of(doc)
    flow = _pad(name_norm(flow_text(doc)))
    ctx_hay: dict = {}
    shown: dict = {}
    idx: dict = {}
    for f in rec.get("facts") or []:
        loc = f.get("locator") or {}
        checks = f.setdefault("checks", {})
        oid = loc.get("object_id")
        if oid is None:  # a block fact: no tuple rule (the facts pass writes table facts only)
            checks["tuple"] = {"format": TUPLE_GROUND_FORMAT, "ok": False, "why": ["not a table cell"],
                               "label_source": None}
            f["grounded"] = False
            continue
        t = tables.get(oid)
        if oid not in idx:
            idx[oid] = _TableIndex(t)
            cx = ctxs.get(oid) or {}
            ctx_parts = [title, " ".join(cx.get("section_path") or []), _caption(doc, t, by) if t else "",
                         cx.get("context") or ""]
            ctx_hay[oid] = _pad(" | ".join(name_norm(x) for x in ctx_parts))
            shown[oid] = _pad(name_norm(" ".join(ctx_parts + [c for row in idx[oid].g for c in row])))
        ti = idx[oid]
        g = ti.g
        r, c = loc.get("row"), loc.get("col")
        inside = isinstance(r, int) and isinstance(c, int) and 0 <= r < len(g) and 0 <= c < len(g[r])
        cell = g[r][c] if inside else ""
        verbatim = inside and _verbatim(f.get("value"), cell)
        left = ti.row_labels(r, c) if inside else []  # stored / returned: bare numbers dropped
        every = [x for x in g[r][:c] if x.strip()] if inside else []  # a stated row header may be any of them
        row_labels = [n for n in (norm_term(x) for x in every if number(x) is None) if n]
        printed = [n for n in (norm_term(x) for x in every) if n]
        rh = norm_term(loc.get("row_header"))
        if rh:
            row_ok = rh in printed or rh == " ".join(row_labels) or rh == " ".join(printed)
        else:
            row_ok = inside and not row_labels
        comps = ti.path(r, c) if inside else []
        if loc.get("col_header"):
            col_ok = (checks.get("col_header_match") is not None)
        else:
            col_ok = inside and not comps
        own_names = [name_norm(" ".join(comps)), *[name_norm(x) for x in comps], *[name_norm(x) for x in left],
                     name_norm(" ".join(left))]
        own = _pad(" | ".join(own_names))
        own_set = {x for x in own_names if x}
        others = ti.other_labels(r, c) if inside else set()
        sup: dict = {}
        conflicts = []
        for k in ("metric", "dataset", "system", "split"):
            if not f.get(k):
                sup[k] = None
                continue
            n = name_norm(f[k])
            if n in others and n not in own_set:  # another row's label / another column's header (B1)
                sup[k] = None
                conflicts.append(k)
            elif _has_words(own, f[k]):
                sup[k] = "cell"
            elif _has_words(ctx_hay[oid], f[k]):
                sup[k] = "context"
            else:
                sup[k] = None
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
                                ("name of another row or column", bool(conflicts)),
                                ("name not in the cell's labels or context", not names_ok and not conflicts)) if bad]
        checks["tuple"] = {"format": TUPLE_GROUND_FORMAT, "ok": ok, "value_verbatim": verbatim,
                           "row_header_ok": row_ok, "col_header_ok": col_ok, "support": sup, "conflicts": conflicts,
                           "label_source": src, "why": why, "row_labels": left, "col_path": comps}
        f["grounded"] = ok
    st = rec.setdefault("stats", {})
    st["facts"] = len(rec.get("facts") or [])
    st["facts_grounded"] = sum(1 for f in rec.get("facts") or [] if f.get("grounded"))
    return rec
