"""QS-R and G-d, results queries ([D85] §9.2, §9.3 rule 3; C28).

Tables come from papers whose arXiv category suggests experiments (``cs.*``, ``stat.ML``, ``eess.*``)
or whose enrich record (when present) names datasets or metrics and is not a survey. Cells are read
with the document's structure first (C-176): ``corpus.chunker.table_row_info`` must give data rows
(an ambiguous table gives nothing); the header rows are the ``<thead>`` rows, else the leading
``<th>`` rows, else the rows above the pipe separator, else (inferred) the rows before the first
numeric row; a column's label joins its header cells top down, a row's label is its first cell. A
table qualifies with ≥ ``MIN_NUMERIC`` (6) numeric data cells; a cell can be sampled when it is
numeric with ≥ ``MIN_SIG`` (3) significant digits and has a row and a column label holding a letter
(``cell_ok``). One seeded cell per table.

The local model writes "results for <task> on <dataset or language>, <metric>" from the caption
(without its "Table n" label), the row and column labels and the mention context of the table record
— never the value. Rejected (one retry with the reason, then dropped and counted): the query
contains the value (any printed form), names a table number, contains the paper title, or has not 4
to 40 words. ``gold.chunk_ids`` = the table record, ``gold.value`` = the cell text,
``source.locator`` = ``{object_id, row, col}``; ``type: T3``, ``target: result``, ``origin: llm``.

Order: tables stratified by primary category (seeded), ≤ ``PER_PAPER`` per paper; QS-R = the first
``size`` accepted; G-d = the first 50 of QS-R (``gold_core``).
"""

from __future__ import annotations

import random
import re
from collections import Counter

from .sets_common import PER_PAPER, category_of, hkey, make_record, overlap, stratified, title_leak, words
from .sets_llm import fill, input_digest, select_in_order

__all__ = ["build", "candidates", "table_cells", "norm_value", "value_variants", "is_numeric", "sig_chars",
           "value_leaks", "experimental", "cell_ok", "SET", "PROMPT", "PROMPTS", "MIN_NUMERIC", "MIN_SIG", "POOL_MAX"]

SET = "qs-r"
MIN_NUMERIC = 6
MIN_SIG = 3
POOL_MAX = 3000
CONTEXT_CHARS = 600
_WRAP = re.compile(r"\\(?:mathbf|textbf|underline|textit)\{([^{}]*)\}")
_NUM = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$|^[-+]?\.\d+$")
_TABLE_N = re.compile(r"\b(?:table|tab\.)\s*[\dIVX]", re.I)
_LABEL = re.compile(r"^\W*(?:\*\*)?(?:Table|Tab\.)\s*[\dIVXLC]+[.:]?(?:\*\*)?\s*", re.I)

PROMPT = """A table from a research paper.

Caption: {caption}
Row: {row_header}
Column: {col_header}
Where the paper mentions the table: {context}

A researcher wants to find this reported result again. Write their request in the form
"results for <task> on <dataset or language>, <metric>", in natural words.
Rules:
- No numbers or result values (names that contain digits, such as ResNet-50 or BLEU-4, are allowed).
- Do not mention a table or its number; do not name any author.
- Expand cryptic abbreviations of the row or column when the caption or the mention explains them.
- 4 to 40 words.
{feedback}
Answer with JSON only: {"query": "..."}
"""
PROMPTS = {"results.txt": PROMPT}


# --- values (ported from wip/pkg-151 generate.py) -------------------------------------------------

def norm_value(s: str) -> str:
    """A cell value for matching: no ``*``/``_`` emphasis, ``$``, ``\\mathbf{}``-like wrappers, ``%`` or
    surrounding spaces; unicode minus → ``-``. Digits, the point and thousands commas stay."""
    t = str(s or "")
    prev = None
    while prev != t:
        prev = t
        t = _WRAP.sub(r"\1", t)
    t = t.replace("\\bf", "").replace("\u2212", "-")
    for ch in ("*", "_", "$", "%", "<b>", "</b>"):
        t = t.replace(ch, "")
    return t.strip()


def value_variants(v: str) -> list[str]:
    n = norm_value(v)
    out = [n]
    if "," in n:
        out.append(n.replace(",", ""))
    return out


def is_numeric(v: str) -> bool:
    return bool(_NUM.match(norm_value(v)))


def sig_chars(v: str) -> int:
    """Significant digits: digits without leading zeros (``0.912`` → 3, ``0.9`` → 1, ``1,024`` → 4)."""
    return len(re.sub(r"\D", "", norm_value(v)).lstrip("0"))


def value_leaks(query: str, values) -> bool:
    q = norm_value(query)
    for v in values:
        for x in {v, v.lstrip("+-")}:
            if x and re.search(r"(?<![\d.,])" + re.escape(x) + r"(?!\d)", q):
                return True
    return False


# --- table cells ------------------------------------------------------------------------------------

def table_cells(table: dict, caption: str) -> list[dict]:
    """Numeric data cells ``{row, col, text, row_header, col_header}`` of a parser table (see the
    module notes); empty for an ambiguous table or one without data rows."""
    from ..corpus import chunker as ch
    info = ch.table_row_info(table, caption, ch.MAX_ROWS_PER_TABLE)
    if not info["rows"]:
        return []
    html = table.get("html") or ""
    md = table.get("md") or ""
    src = html if "<table" in html.lower() else (md if "<table" in md.lower() else None)
    if src is not None:
        g = ch._html_grid(src)
        grid, origin = g["rows"], g["origin"]
        heads = [i for i, h in enumerate(g["thead"]) if h]
        lead_th = next((i for i, h in enumerate(g["th"]) if not h), len(g["th"]))
        n_head = len(heads) if heads else (lead_th or None)
    else:
        grid, sep = ch._pipe_grid(md)
        origin, n_head = {}, sep
    if n_head is None:
        n_head = max(1, next((i for i, row in enumerate(grid) if any(ch._is_numeric(x) for x in row)), 1))
    width = max(len(r) for r in grid)

    def org(r, c):
        return origin.get((r, c), (r, c))

    def at(r, c):
        o = org(r, c)
        row = grid[o[0]] if o[0] < len(grid) else []
        return row[o[1]] if o[1] < len(row) else ""

    def full_width(r):
        return len({org(r, c) for c in range(width)}) == 1 and bool(at(r, 0)) and width > 1

    labels = []
    for c in range(width):
        parts: list[str] = []
        for r in range(n_head):
            if full_width(r):
                continue
            x = at(r, c)
            if x and (not parts or parts[-1] != x):
                parts.append(x)
        labels.append(" / ".join(parts))
    out = []
    for r, _ in info["rows"]:
        head = at(r, 0)
        for c in range(1, width):
            if org(r, c) != (r, c):
                continue
            v = at(r, c)
            if v and is_numeric(v):
                out.append({"row": r, "col": c, "text": v, "row_header": head, "col_header": labels[c]})
    return out


def cell_ok(x: dict) -> bool:
    """A samplable cell: ≥ ``MIN_SIG`` significant digits and a row and a column label that are words,
    not numbers (a row labelled ``3`` or ``0`` names nothing a query could ask for)."""
    rh, ch = x["row_header"].strip(), x["col_header"].strip()
    return (sig_chars(x["text"]) >= MIN_SIG and bool(rh) and bool(ch) and not is_numeric(rh)
            and not is_numeric(ch) and any(c.isalpha() for c in rh) and any(c.isalpha() for c in ch))


def experimental(paper: dict, enrich: dict | None) -> bool:
    cats = [paper.get("primary_category") or ""] + list(paper.get("categories") or [])
    if any(c.startswith("cs.") or c == "stat.ML" or c.startswith("eess.") for c in cats if c):
        return True
    meta = (enrich or {}).get("meta") or {}
    return bool(enrich) and meta.get("paper_type") != "survey" and bool(meta.get("datasets") or meta.get("metrics"))


def _caption_of(table_rec: dict) -> str:
    body = table_rec.get("body") or ""
    head = body.split("\n\n", 1)[0].strip()
    return "" if head.startswith("|") or head.lower().startswith("<table") else head


def candidates(corpus, seed, *, pool_max: int = POOL_MAX) -> tuple[list[dict], dict]:
    papers = corpus.papers
    el = [p for p in corpus.eligible() if experimental(papers[p], corpus.enrich_record(p))]
    pool = stratified(el, seed, f"{SET}|pool", group=lambda p: category_of(papers[p]))[:pool_max]
    loaded = corpus.load(pool)
    c = Counter(papers_experimental=len(el), papers_pool=len(pool))
    out = []
    for pid in sorted(pool):
        recs = [x for x in (loaded.get(pid) or {}).get("chunks") or [] if x["kind"] == "table" and x.get("object_id")]
        if not recs:
            continue
        try:
            doc = corpus.paper_json(pid)
        except (OSError, ValueError):
            c["paper_json_unreadable"] += 1
            continue
        tabs = {t.get("id"): t for t in doc.get("tables") or [] if isinstance(t, dict)}
        for rec in recs:
            t = tabs.get(rec["object_id"])
            c["tables"] += 1
            if t is None:
                c["table_not_in_paper_json"] += 1
                continue
            cap = _caption_of(rec)
            try:
                cells = table_cells(t, cap)
            except (ValueError, KeyError, IndexError, TypeError):
                c["table_unreadable"] += 1
                continue
            if len(cells) < MIN_NUMERIC:
                c["tables_few_numeric"] += 1
                continue
            ok = [x for x in cells if cell_ok(x)]
            if not ok:
                c["tables_no_cell"] += 1
                continue
            cell = random.Random(hkey(seed, SET, rec["chunk_id"])).choice(ok)
            c["tables_ok"] += 1
            out.append({"key": rec["chunk_id"], "paper_id": pid, "chunk_id": rec["chunk_id"],
                        "object_id": rec["object_id"], "section_id": rec.get("section_id"), "caption": cap,
                        "context": (rec.get("context") or "")[:CONTEXT_CHARS], "cell": cell,
                        "category": category_of(papers[pid]), "title": papers[pid]["title"]})
    return out, dict(sorted(c.items()))


def _feedback(prev, reason) -> str:
    if not reason:
        return ""
    return f"\nYour previous answer was rejected.\nPrevious answer: {prev}\nReason: {reason}\nWrite a new one.\n"


def check(query: str, cand: dict) -> str | None:
    n = len(words(query))
    if not 4 <= n <= 40:
        return f"the request has {n} words; it must have 4 to 40"
    if value_leaks(query, value_variants(cand["cell"]["text"])):
        return "the request contains the result value; it must not contain the number"
    if _TABLE_N.search(query):
        return "the request mentions a table number; it must not"
    if title_leak(query, cand["title"]):
        return "the request contains the paper title; describe the result instead"
    return None


def prompt_args(cand) -> dict:
    return {"caption": _LABEL.sub("", cand["caption"]).strip() or "(none)",
            "row_header": cand["cell"]["row_header"], "col_header": cand["cell"]["col_header"],
            "context": _TABLE_N.sub("the table", cand["context"]) or "(none)"}


def decide(asker, cand):
    prev = reason = None
    args = prompt_args(cand)
    for _ in range(2):
        q, why = asker.query(fill(PROMPT, feedback=_feedback(prev, reason), **args))
        if q is None:
            return {"outcome": "dropped", "why": why}
        reason = check(q, cand)
        if reason is None:
            return {"outcome": "accepted", "query": q}
        prev = q
    return {"outcome": "dropped", "why": "value" if "value" in reason else ("table" if "table" in reason else "rules")}


def build(corpus, seed, size: int = 150, *, log, profile: str, pool=None, model: str = "",
          batch: int = 16) -> tuple[list[dict], dict]:
    cands, counts = candidates(corpus, seed)
    order = stratified(cands, seed, SET, group=lambda c: c["category"], key=lambda c: c["key"])
    acc: list = []
    per: Counter = Counter()

    def accept(c, d):
        acc.append((c, d))
        per[c["paper_id"]] += 1

    select_in_order(order, key=lambda c: f"{SET}|{c['key']}|{input_digest(prompt_args(c), c['cell']['text'])}",
                    profile=profile, log=log, pool=pool, decide=decide,
                    admissible=lambda c: per[c["paper_id"]] < PER_PAPER, accept=accept,
                    done=lambda: len(acc) >= size, batch=batch)
    out = []
    for i, (c, d) in enumerate(acc, 1):
        cell = c["cell"]
        src_text = " ".join([c["caption"], cell["row_header"], cell["col_header"], c["context"]])
        out.append(make_record(
            qid=f"qsr-{i:04d}", set_=SET, type_="T3", target="result", query=d["query"], origin="llm",
            source={"family": "results", "paper_id": c["paper_id"], "chunk_id": c["chunk_id"],
                    "locator": {"object_id": c["object_id"], "row": cell["row"], "col": cell["col"]},
                    "caption": c["caption"], "model": d.get("model") or model, "prompt": "results.txt",
                    "category": c["category"]},
            paper_ids=[c["paper_id"]], chunk_ids=[c["chunk_id"]],
            sections=[[c["paper_id"], c["section_id"]]] if c.get("section_id") else [],
            value=norm_value(cell["text"]), values=value_variants(cell["text"]),
            cell={"row_header": cell["row_header"], "col_header": cell["col_header"], "row": cell["row"],
                  "col": cell["col"]},
            overlap_=overlap(d["query"], src_text)))
    dropped = Counter(d.get("why") for k, d in log.lines.items() if k.startswith(SET + "|") and
                      d.get("profile") == profile and d.get("outcome") == "dropped")
    return out, {"candidates": counts, "eligible_tables": len(cands), "accepted": len(out),
                 "dropped": dict(sorted((str(k), v) for k, v in dropped.items()))}
