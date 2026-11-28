"""QS-R and G-d, results queries ([D85] §9.2, §9.3 rule 3; C28).

Tables come from papers whose arXiv category suggests experiments (``cs.*``, ``stat.ML``, ``eess.*``)
or whose enrich record (when present) names datasets or metrics and is not a survey. Cells are read
with the document's structure first (C-176): ``corpus.chunker.table_row_info`` must give data rows
(an ambiguous table gives nothing); header rows are the ``<thead>`` rows, else the leading ``<th>``
rows, else the rows above the pipe separator, else (inferred) the rows before the first numeric row.
A table qualifies with ≥ ``MIN_NUMERIC`` (6) numeric data cells and when it is not a hyperparameter /
configuration / statistics table (``config_table``: caption cues, a ``Value``-like column, most row
labels naming training settings; counted ``tables_config``). A cell can be sampled when it is numeric
with ≥ ``MIN_SIG`` (3) significant digits and has row and column labels holding a letter, each naming
exactly one row / column (``cell_ok``; a grouped first column — repeated labels next to a label column —
gives row labels ``group › row``; other repeats are dropped, counted ``cells_ambiguous_label``). One seeded
cell per table.

The local model writes "results for <task> on <dataset or language>, <metric>" naming the row's method
or model and the column's condition, from the caption (without its "Table n" label), the labels and the
mention context — numbers equal to the value are redacted from what it sees (``redact_value``).
Rejected (one retry with the reason, then dropped and counted): fewer than 4 or more than 40 words,
the value in any equivalent form (``value_leaks``: ``58`` for ``58.0``, ``91.2%`` for ``0.912``), a
table number, the paper title. Then the round trip: given the caption, the numbered row and column
labels and the query, the model must pick the gold row and column, else ``roundtrip`` (dropped,
counted). ``gold.chunk_ids`` = the table record, ``gold.block_ids`` its blocks, ``gold.value`` = the
cell text, ``source.locator`` = ``{object_id, row, col}``; ``type: T3``, ``target: result``,
``origin: llm``; qid = hash of (table record, row, column).

Order: tables stratified by primary category (seeded), ≤ ``PER_PAPER`` per paper; QS-R = the first
``size`` accepted (logged decisions re-validated under the current filters); G-d = the first 50.

PKG-182: each record's ``source`` also holds the structured form of its query — ``task``, ``dataset``,
``language``, ``metric`` (and ``system``), the arguments ``find-results`` is called with in bench step 11 —
parsed deterministically from the query text by ``query_slots`` (the prompt's form "results for <task> on
<dataset or language>, <metric>"; a "… of the <name> system" phrase is taken out of the task as ``system``; a
language name in the dataset slot becomes ``language``); ``slots: "parsed"``, or ``"unparsed"`` with all
null when the query does not follow the form. No model call and no prompt change: logged decisions stay
current (orchestrator ruling, PKG-182).

Parser coverage (``query_slots``): the query must start with "results for|of <task> on <dataset or
language>" (an optional leading "the"); the metric is the text after the first comma (a leading "as",
"measured by/in", "in terms of", "using", "by", "with" is dropped). A phrase "of/by/for/with/using the
<name> system/model/method/approach/variant" is cut out of the task and gives ``system`` (from the query's
own words; the gold cell's labels are never read); the
dataset slot loses leading articles and a trailing "(dev/test/validation) set/split/data/benchmark". A single
language name (85 ISO 639-1 names of ``corpus.results.LANGUAGES``) becomes ``language``; a language pair
("English-German") stays the dataset. Not covered (``unparsed``, or a slot left null): any other word
order ("BLEU of X on Y"), a metric before the dataset, two "on" phrases (the first splits), languages
outside the list, a system named without such a phrase ("results for GECToR grammatical error correction":
the name stays in the task). ``results_bench.slot_coverage`` reports
the filled share per slot.
"""

from __future__ import annotations

import random
import re
from collections import Counter

from .sets_common import PER_PAPER, category_of, ease, hkey, make_qid, make_record, stratified, title_leak, words
from .sets_llm import fill, input_digest, select_in_order

__all__ = ["build", "candidates", "table_cells", "norm_value", "value_variants", "is_numeric", "sig_chars",
           "value_leaks", "experimental", "cell_ok", "config_table", "redact_value", "roundtrip_lists", "SET",
           "PROMPT", "PROMPTS", "MIN_NUMERIC", "MIN_SIG", "POOL_MAX", "query_slots"]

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
- Name the row's method or model ({row_header}) and the column's dataset, condition or metric ({col_header}),
  so that the request points at this one cell of the table.
- No numbers or result values (names that contain digits, such as ResNet-50 or BLEU-4, are allowed).
- Do not mention a table or its number; do not name any author.
- Expand cryptic abbreviations of the row or column when the caption or the mention explains them.
- 4 to 40 words.
{feedback}
Answer with JSON only: {"query": "..."}
"""
ROUNDTRIP = """A table from a research paper.

Caption: {caption}
Rows:
{rows}
Columns:
{cols}

A researcher asks: {query}

Which row and which column does the researcher ask for? Answer with the numbers of the row and the column.
Answer with JSON only: {"row": <number>, "col": <number>}
"""
PROMPTS = {"results.txt": PROMPT, "results_roundtrip.txt": ROUNDTRIP}
MAX_LABELS = 80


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


_QNUM = re.compile(r"(?<![A-Za-z0-9.,\-])(?<![A-Za-z]-)[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?|"
                   r"(?<![A-Za-z0-9.,])\.\d+%?")


def _num(text: str) -> tuple[float, int] | None:
    """``(value, decimals)`` of a printed number (thousands commas removed, ``%`` dropped), or None."""
    t = norm_value(text).replace("%", "").strip()
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", t):
        t = t.replace(",", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return v, (len(t.split(".", 1)[1]) if "." in t else 0)


def _equivalent(q: tuple[float, int], v: float) -> bool:
    qv, d = q
    if len(re.sub(r"\D", "", f"{abs(qv):.{d}f}").lstrip("0")) < 2:  # one significant digit says nothing
        return False
    for x in (v, v * 100.0, v / 100.0):
        if d == 0 and abs(x - round(x)) > 1e-9:
            continue
        if abs(round(x, d) - qv) < 1e-9:
            return True
    return False


def value_leaks(query: str, values) -> bool:
    """The query prints a value equal to one of ``values``: literally, or numerically (``58`` for
    ``58.0``, ``91.2%`` for ``0.912``, ``80.8`` for ``0.8078``). Numbers glued to letters (``ResNet-50``,
    ``BLEU-4``) are names, not values."""
    q = norm_value(query)
    for v in values:
        for x in {v, v.lstrip("+-")}:
            if x and re.search(r"(?<![\d.,])" + re.escape(x) + r"(?!\d)", q):
                return True
    nums = [n for n in (_num(v) for v in values) if n is not None]
    if not nums:
        return False
    for m in _QNUM.finditer(q):
        qn = _num(m.group(0))
        if qn is not None and any(_equivalent(qn, v) for v, _ in nums):
            return True
    return False


def redact_value(text: str, value: str) -> str:
    """``text`` with every number equivalent to ``value`` replaced by ``[…]`` (the prompt never shows it)."""
    v = _num(value)
    if v is None:
        return text
    return _QNUM.sub(lambda m: "[…]" if (_num(m.group(0)) and (_equivalent(_num(m.group(0)), v[0])
                                                                  or norm_value(m.group(0)) == norm_value(value)))
                     else m.group(0), text or "")


_CONFIG_CAPTION = re.compile(r"hyper-?\s?parameter|configuration|implementation details|training (?:details|setup|"
                             r"settings)|experimental (?:setup|settings)|settings? (?:used|for)|statistics|notation|"
                             r"summary of (?:the )?data|dataset (?:details|sizes?)|number of (?:parameters|samples|"
                             r"examples)|search space", re.I)
_CONFIG_HEADER = {"value", "values", "setting", "settings", "hyperparameter", "hyperparameters", "parameter",
                  "parameters", "configuration"}
_CONFIG_ROW = re.compile(r"learning rate|batch size|epochs?|optimi[sz]er|warm-?up|weight decay|dropout|momentum|"
                         r"steps?|seed|hidden (?:size|dim)|layers?|heads?|max(?:imum)? length", re.I)


def config_table(caption: str, cells: list[dict]) -> bool:
    """A hyperparameter / configuration / statistics table: caption cues, a ``Value``-like column header,
    or most row labels naming training settings."""
    if _CONFIG_CAPTION.search(caption or ""):
        return True
    cols = {norm_value(c["col_header"]).lower().strip(" :") for c in cells}
    if cols & _CONFIG_HEADER:
        return True
    rows = list(dict.fromkeys(c["row_header"] for c in cells))
    return len(rows) >= 2 and sum(bool(_CONFIG_ROW.search(r)) for r in rows) * 2 > len(rows)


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
    rows = [r for r, _ in info["rows"]]
    heads = {r: at(r, 0) for r in rows}
    first = 1
    if len(set(heads.values())) < len(heads) and width > 2 and all(
            at(r, 1).strip() and not is_numeric(at(r, 1)) for r in rows):
        # a grouped first column (a rowspan group, repeated labels): the row label is the first two cells
        heads = {r: f"{at(r, 0)} › {at(r, 1)}" if at(r, 0) != at(r, 1) else at(r, 0) for r in rows}
        first = 2
    row_n = Counter(heads.values())
    col_n = Counter(labels[first:])
    out = []
    for r in rows:
        for c in range(first, width):
            if org(r, c) != (r, c):
                continue
            v = at(r, c)
            if v and is_numeric(v):
                out.append({"row": r, "col": c, "text": v, "row_header": heads[r], "col_header": labels[c],
                            "unique_label": row_n[heads[r]] == 1 and col_n[labels[c]] == 1})
    return out


def cell_ok(x: dict) -> bool:
    """A samplable cell: its row label and its column label each name exactly one row / column of the
    table (``unique_label``), ≥ ``MIN_SIG`` significant digits, and labels that are words, not numbers
    (a row labelled ``3`` or ``0`` names nothing a query could ask for)."""
    rh, ch = x["row_header"].strip(), x["col_header"].strip()
    return (x.get("unique_label", True) and sig_chars(x["text"]) >= MIN_SIG and bool(rh) and bool(ch) and not is_numeric(rh)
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
            if config_table(cap, cells):
                c["tables_config"] += 1
                continue
            c["cells_ambiguous_label"] += sum(1 for x in cells if not x["unique_label"])
            ok = [x for x in cells if cell_ok(x)]
            if not ok:
                c["tables_no_cell"] += 1
                continue
            cell = random.Random(hkey(seed, SET, rec["chunk_id"])).choice(ok)
            c["tables_ok"] += 1
            out.append({"key": f"{rec['chunk_id']}|{cell['row']}|{cell['col']}", "paper_id": pid,
                        "chunk_id": rec["chunk_id"], "object_id": rec["object_id"], "section_id": rec.get("section_id"),
                        "block_ids": list(rec.get("block_ids") or []), "body": rec.get("body") or "", "caption": cap,
                        "context": (rec.get("context") or "")[:CONTEXT_CHARS], "cell": cell,
                        "row_labels": list(dict.fromkeys(x["row_header"] for x in cells if x["row_header"].strip())),
                        # (labels are unique per row / column for the sampled cell, so the round trip can name it)
                        "col_labels": list(dict.fromkeys(x["col_header"] for x in cells if x["col_header"].strip())),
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
    v = cand["cell"]["text"]
    return {"caption": redact_value(_LABEL.sub("", cand["caption"]).strip(), v) or "(none)",
            "row_header": cand["cell"]["row_header"], "col_header": cand["cell"]["col_header"],
            "context": redact_value(_TABLE_N.sub("the table", cand["context"]), v) or "(none)"}


def roundtrip_lists(cand) -> tuple[list[str], list[str]]:
    """The row and column labels shown in the round-trip check (the gold ones always included)."""
    rows, cols = cand["row_labels"][:MAX_LABELS], cand["col_labels"][:MAX_LABELS]
    if cand["cell"]["row_header"] not in rows:
        rows = rows[:MAX_LABELS - 1] + [cand["cell"]["row_header"]]
    if cand["cell"]["col_header"] not in cols:
        cols = cols[:MAX_LABELS - 1] + [cand["cell"]["col_header"]]
    return rows, cols


def decide(asker, cand):
    prev = reason = None
    args = prompt_args(cand)
    q = None
    for _ in range(2):
        got, why = asker.query(fill(PROMPT, feedback=_feedback(prev, reason), **args))
        if got is None:
            return {"outcome": "dropped", "why": why}
        reason = check(got, cand)
        if reason is None:
            q = got
            break
        prev = got
    if q is None:
        return {"outcome": "dropped", "why": "value" if "value" in reason else ("table" if "table" in reason else "rules")}
    rows, cols = roundtrip_lists(cand)
    schema = {"type": "object", "properties": {"row": {"type": "integer", "minimum": 1, "maximum": len(rows)},
                                               "col": {"type": "integer", "minimum": 1, "maximum": len(cols)}},
              "required": ["row", "col"], "additionalProperties": False}
    obj, why = asker.ask(fill(ROUNDTRIP, caption=args["caption"], query=q,
                              rows="\n".join(f"{i}. {r}" for i, r in enumerate(rows, 1)),
                              cols="\n".join(f"{i}. {c}" for i, c in enumerate(cols, 1))), schema, 32)
    if obj is None:
        return {"outcome": "dropped", "why": why, "query": q}
    try:
        r, c = rows[int(obj["row"]) - 1], cols[int(obj["col"]) - 1]
    except (ValueError, TypeError, IndexError, KeyError):
        return {"outcome": "dropped", "why": "roundtrip", "query": q}
    if r != cand["cell"]["row_header"] or c != cand["cell"]["col_header"]:
        return {"outcome": "dropped", "why": "roundtrip", "query": q, "picked": [r, c]}
    return {"outcome": "accepted", "query": q}


_SLOTS = re.compile(r"^\W*(?:the\s+)?results?\s+(?:for|of)\s+(?P<task>.+?)\s+on\s+(?P<dl>[^,]+?)"
                    r"(?:\s*,\s*(?:(?:as|measured|reported|in terms of|using|by|with)\s+(?:by\s+|in\s+)?)?"
                    r"(?P<metric>.+?))?\s*[.?]?\s*$", re.I)
_LANG_NAMES = None


def _language_of(text: str) -> str | None:
    """A language name the slot names (whole words), e.g. ``Italian`` in "the Italian test set"."""
    global _LANG_NAMES
    if _LANG_NAMES is None:
        from ..corpus.results import LANGUAGES
        _LANG_NAMES = sorted(LANGUAGES.values(), key=len, reverse=True)
    low = f" {' '.join(re.sub(r'[^a-z]+', ' ', (text or '').lower()).split())} "
    return next((n for n in _LANG_NAMES if f" {n} " in low), None)


_SYSTEM_PHRASE = re.compile(r"(?i)\b(?:of|by|for|with|using|from)\s+(?:the\s+|a\s+|an\s+)?(?P<sys>.+?)\s+"
                            r"(?:system|model|method|approach|variant)s?\b")


def query_slots(query: str) -> dict:
    """``{task, dataset, language, metric, system, slots}`` of a results query (see the module notes); from the
    query text only (the gold cell's labels are never read)."""
    out = {"task": None, "dataset": None, "language": None, "metric": None, "system": None, "slots": "unparsed"}
    m = _SLOTS.match(" ".join((query or "").split()))
    if not m:
        return out
    task, dl, metric = m.group("task"), m.group("dl"), m.group("metric")
    sm = _SYSTEM_PHRASE.search(task)
    if sm:  # "… of the ours plus augmentation system": the system named by the query's own words
        out["system"] = sm.group("sys").strip()
        task = re.sub(r"\s+", " ", task[:sm.start()] + " " + task[sm.end():]).strip(" ,;:-")
        task = re.sub(r"^(?:the|a|an)\s+|\s+(?:the|a|an|of|for|with|by|using)$", "", task, flags=re.I).strip()
    lang = _language_of(dl)
    if lang and re.search(rf"(?i)\b{lang}\s*[-–→/]|[-–→/]\s*{lang}\b", dl):
        lang = None  # a language pair (WMT14 English-German): the slot names a dataset
    rest = " ".join(re.sub(rf"(?i)\b{lang}\b", " ", dl).split()) if lang else dl
    for _ in range(2):
        rest = re.sub(r"(?i)^(?:the|a|an)\s+|\s*\b(?:(?:dev|development|test|validation|eval|evaluation)\s+)?"
                      r"(?:data|dataset|data set|set|split|benchmark|language|portion)$", "", rest).strip()
    out.update(task=task or None, dataset=rest or None, language=lang.capitalize() if lang else None,
               metric=(metric or "").strip() or None, slots="parsed")
    return out


def build(corpus, seed, size: int = 150, *, log, profile: str, pool=None, model: str = "",
          batch: int = 16) -> tuple[list[dict], dict]:
    cands, counts = candidates(corpus, seed)
    order = stratified(cands, seed, SET, group=lambda c: c["category"], key=lambda c: c["key"])
    acc: list = []
    per: Counter = Counter()

    def key(c):
        return f"{SET}|{c['key']}|{input_digest(prompt_args(c), c['cell']['text'], roundtrip_lists(c), c['title'])}"

    revalid: dict = {}

    def accept(c, d):
        why = check(d["query"], c)  # re-validated under the current filters (FILTER_FORMAT)
        if why is not None:
            revalid[c["key"]] = "value" if "value" in why else "rules"
            return
        acc.append((c, d))
        per[c["paper_id"]] += 1

    select_in_order(order, key=key,
                    profile=profile, log=log, pool=pool, decide=decide,
                    admissible=lambda c: per[c["paper_id"]] < PER_PAPER, accept=accept,
                    done=lambda: len(acc) >= size, batch=batch)
    out = []
    for c, d in acc:
        cell = c["cell"]
        out.append(make_record(
            qid=make_qid("qsr", c["chunk_id"], cell["row"], cell["col"]), set_=SET, type_="T3", target="result",
            query=d["query"], origin="llm",
            source={"family": "results", "paper_id": c["paper_id"], "chunk_id": c["chunk_id"],
                    "locator": {"object_id": c["object_id"], "row": cell["row"], "col": cell["col"]},
                    "caption": c["caption"], "model": d.get("model") or model, "prompt": "results.txt",
                    "category": c["category"], **query_slots(d["query"])},
            paper_ids=[c["paper_id"]], chunk_ids=[c["chunk_id"]], block_ids=c["block_ids"],
            sections=[[c["paper_id"], c["section_id"]]] if c.get("section_id") else [],
            value=norm_value(cell["text"]), values=value_variants(cell["text"]),
            cell={"row_header": cell["row_header"], "col_header": cell["col_header"], "row": cell["row"],
                  "col": cell["col"]},
            ease_=ease(d["query"], c["body"], c["title"])))
    dropped = Counter(d.get("why") for k, d in log.lines.items() if k.startswith(SET + "|") and
                      d.get("profile") == profile and d.get("outcome") == "dropped")
    return out, {"candidates": counts, "eligible_tables": len(cands), "accepted": len(out),
                 "dropped": dict(sorted((str(k), v) for k, v in dropped.items())),
                 "revalidated_drops": dict(sorted(Counter(revalid.values()).items()))}
