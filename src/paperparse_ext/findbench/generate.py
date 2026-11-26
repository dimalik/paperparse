"""findbench v0 query generation (design §5.3, §5.5; PKG-151 notes 2-9).

Sampling is deterministic given the seed and the corpus: per type, each paper's eligible
candidates are shuffled with a seeded RNG, then taken round-robin over the (shuffled) papers,
at most 3 accepted per paper and type. Every candidate goes through, in order: generation ->
deterministic filter -> overlap filter (one regeneration with the reason appended on failure of
either) -> Qwen answerability -> (T2 only) title+abstract check. Accepted records are appended to
``queries.jsonl`` as they are made; a stopped run continues where it stopped.

The query record format (``QUERY_KEYS`` etc.) is the contract with the runner (PKG-152).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

__all__ = ["SEED", "TARGETS", "T8_SEEDS", "PER_PAPER", "TYPE_TARGET", "PROMPTS", "norm_value", "value_variants",
           "is_numeric", "sig_chars", "parse_grid", "eligible_cells", "content_words", "overlap", "value_leaks",
           "check_query", "aspect_of", "load_corpus", "candidates", "sampling_order", "validate_record",
           "Generator", "load_prompts", "words", "ngrams", "validate_file"]

SEED = 20261125
TARGETS = {"T2": 40, "T1": 30, "T3": 30, "T4": 20, "T5": 20, "T6": 20, "T7": 10, "T8": 30}
T8_SEEDS = {"T3": 10, "T2": 6, "T4": 5, "T5": 5, "T6": 4}
PER_PAPER = 3
OVERLAP_MAX = 0.6
TYPE_TARGET = {"T1": "passage", "T2": "passage", "T3": "result", "T4": "figure", "T5": "section",
               "T6": "paper", "T7": "equation"}
TYPE_PROMPT = {"T1": "t1.txt", "T2": "t2.txt", "T3": "t3.txt", "T4": "t4.txt", "T5": "t5.txt", "T6": "t6.txt",
               "T7": "t7.txt", "T8": "t8_session.txt"}
SEP = " › "
ABSTRACT_CHARS = 1500
TEXT_CHARS = 3000

_SKIP_HEAD = re.compile(r"references|bibliography|acknowledg", re.I)
_METHOD = re.compile(r"method|approach|model|architecture|training", re.I)
_DATASET = re.compile(r"data|dataset|corpus|corpora|benchmark", re.I)
_WRAP = re.compile(r"\\(?:mathbf|textbf)\{([^{}]*)\}")
_NUM = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$|^[-+]?\.\d+$")
_SEP_CELL = re.compile(r"^:?-{2,}:?$")
_TABLE_N = re.compile(r"\btable\s*\d", re.I)

QUERY_SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
                "additionalProperties": False}
SESSION_SCHEMA = {"type": "object", "properties": {"session": {"type": "string"}}, "required": ["session"],
                  "additionalProperties": False}
BOOL_SCHEMA = {"type": "object", "properties": {"answers": {"type": "boolean"}}, "required": ["answers"],
               "additionalProperties": False}

_RULES_COMMON = """- Use your own words: do not copy any phrase of more than three words from the text above.
- Do not write "in this paper", "the authors", "this study", and do not name any author.
- The request must make sense on its own to someone searching a library of many papers: name the
  specific method, task, quantity or concept instead of "they", "this model" or "the proposed method"."""

PROMPTS: dict[str, str] = {
    "t2.txt": f"""You help build a search benchmark over a library of academic papers.

Paper title: {{title}}
Section: {{section}}

Passage:
{{text}}

Write one question that a researcher would ask and that this passage answers.
Rules:
{_RULES_COMMON}
- The question needs this passage to be answered; it should not be answerable from the paper's title and abstract alone.
- 6 to 40 words.
{{feedback}}
Answer with JSON only: {{"query": "..."}}
""",
    "t1.txt": """A researcher's search question:
{query}

Compress it into 2 to 5 keywords, the way a researcher types into a search box.
Rules:
- 2 to 5 words in total; no question words; no punctuation except hyphens.
- Keep the most specific terms (method, task, quantity).
{feedback}
Answer with JSON only: {"query": "..."}
""",
    "t3.txt": f"""You help build a search benchmark over a library of academic papers.

Paper title: {{title}}
Abstract: {{abstract}}
Table caption: {{caption}}
Row of the table: {{row_header}}
Column of the table: {{col_header}}

A researcher wants to find the reported result for this row and this column. Write their request
in the form "results for <task, model or method> on <dataset, condition or metric>", in natural words.
Rules:
- No numbers or result values (names that contain digits, such as ResNet-50, are allowed).
- Do not mention a table or its number ("Table 2"); do not name any author.
- Expand cryptic abbreviations of the row or column where the caption or abstract explains them.
- 6 to 40 words.
{{feedback}}
Answer with JSON only: {{"query": "..."}}
""",
    "t4.txt": f"""You help build a search benchmark over a library of academic papers.

Paper title: {{title}}
Figure caption: {{caption}}
Figure description: {{description}}

A researcher remembers this figure and wants to find it again. Write their request for the figure
in other words, e.g. "the plot that shows ...", "the diagram of ...".
Rules:
{_RULES_COMMON}
- No figure number.
- 6 to 40 words.
{{feedback}}
Answer with JSON only: {{"query": "..."}}
""",
    "t5.txt": f"""You help build a search benchmark over a library of academic papers.

Paper title: {{title}}
Section heading: {{heading}}
First passages of the section:
{{text}}

Write the request a researcher would use to find this section, of the form "where do they describe ..."
or "where do they discuss ...".
Rules:
{_RULES_COMMON}
- Do not repeat the section heading or its number.
- 6 to 40 words.
{{feedback}}
Answer with JSON only: {{"query": "..."}}
""",
    "t6.txt": """You help build a search benchmark over a library of academic papers.

Abstract:
{abstract}

Title (do not reuse it): {title}

Write the topic request a researcher would use to find papers like this one, of the form "papers about ...".
Rules:
- Do not reuse the title or its distinctive phrases; describe the topic in other words.
- Do not copy phrases of more than three words from the abstract; no author names.
- 6 to 40 words.
{feedback}
Answer with JSON only: {"query": "..."}
""",
    "t7.txt": """You help build a search benchmark over a library of academic papers.

Paper title: {title}
Section: {section}
Equation with its surrounding sentences:
{text}

Write the request a researcher would use to find this equation, naming what the equation defines or
computes, e.g. "the equation that defines ...", "the formula for ...".
Rules:
- No LaTeX, no dollar signs, no backslashes, no symbols; describe the quantities in words.
- No equation number; no author names.
- 6 to 40 words.
{feedback}
Answer with JSON only: {"query": "..."}
""",
    "t8_session.txt": """Write a simulated working session between a researcher (User) and an AI assistant (Assistant).

The researcher's hidden need: {seed_query}

Background, for your understanding only (never quote it, never copy phrases from it):
{source}

Two other topics the researcher also works with (distractor threads; both must come up in the session):
Topic A: {abstract_a}
Topic B: {abstract_b}

Requirements:
- 600 to 1000 words in total.
- Alternating turns, each starting on a new line with "User:" or "Assistant:"; the first turn is a User turn.
- The researcher is working on a writing or analysis task (for example a related-work section, a grant
  proposal, a review, an analysis plan); topics A and B are both discussed along the way.
- The hidden need emerges gradually over at least two User turns; it is never stated in one sentence.
- Never quote the background text.
- The last turn is a short User request to find that in their papers (for example "Can you find that in my papers?").
{feedback}
Answer with JSON only: {"session": "..."}
""",
    "t8_distill.txt": """Below is a working session between a researcher and an assistant. At the end the researcher asks
to find something in their papers.

{session}

In one sentence of at most 40 words, state what the researcher needs to find in their papers.
{feedback}
Answer with JSON only: {"query": "..."}
""",
    "answerable.txt": """You check a search benchmark over academic papers.

Request: {query}

Record (from the paper "{title}"; {where}):
{text}

Does this record answer the request, i.e. is it what a researcher making this request is looking for?
Answer with JSON only: {"answers": true} or {"answers": false}.
""",
    "t2_title_abstract.txt": """Question: {query}

Paper title: {title}
Abstract: {abstract}

Can this question be answered fully and specifically from the title and abstract alone, without reading
the body of the paper?
Answer with JSON only: {"answers": true} or {"answers": false}.
""",
}


# ---------------------------------------------------------------------------- deterministic helpers
def norm_value(s: str) -> str:
    """Copy of a cell value for matching: no ``*``/``_`` emphasis, ``$``, ``\\mathbf{}``/``\\textbf{}``
    wrappers, ``%`` or surrounding spaces; unicode minus -> ``-``. Digits, the decimal point and
    thousands commas stay as printed."""
    t = str(s or "")
    prev = None
    while prev != t:
        prev = t
        t = _WRAP.sub(r"\1", t)
    t = t.replace("\\bf", "").replace("\u2212", "-")
    for ch in ("*", "_", "$", "%"):
        t = t.replace(ch, "")
    return t.strip()


def value_variants(v: str) -> list[str]:
    n = norm_value(v)
    out = [n]
    if "," in n and n.replace(",", "") != n:
        out.append(n.replace(",", ""))
    return out


def is_numeric(v: str) -> bool:
    return bool(_NUM.match(norm_value(v)))


def sig_chars(v: str) -> int:
    """Significant digits: digits without leading zeros (``0.912`` -> 3, ``0.9`` -> 1, ``1,024`` -> 4)."""
    return len(re.sub(r"\D", "", norm_value(v)).lstrip("0"))


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def parse_grid(md: str) -> dict | None:
    """``{"header": [...], "rows": [[...], ...]}`` of the first Markdown pipe table in ``md``, or None."""
    lines = [ln for ln in (md or "").splitlines() if ln.strip().startswith("|")]
    rows = [_split_row(ln) for ln in lines]
    sep = next((i for i, r in enumerate(rows) if r and all(_SEP_CELL.match(c.replace(" ", "")) for c in r)), None)
    if sep is None or sep == 0:
        return None
    heads = rows[:sep]
    ncols = max(len(h) for h in heads)
    header = []
    for j in range(ncols):
        parts = [h[j] for h in heads if j < len(h) and h[j]]
        header.append(" ".join(dict.fromkeys(parts)))
    return {"header": header, "rows": rows[sep + 1:]}


def _plain(s: str) -> str:
    return norm_value(s).strip()


def eligible_cells(grid: dict | None) -> list[tuple[int, int]]:
    """(row, col) of data cells that are numeric with >= 3 significant characters, with a non-empty
    first-column text in their row and a non-empty column header. Empty unless the grid has >= 3
    data rows and >= 2 columns."""
    if not grid:
        return []
    header, rows = grid["header"], grid["rows"]
    if len(rows) < 3 or len(header) < 2:
        return []
    out = []
    for i, r in enumerate(rows):
        if not r or not _plain(r[0]):
            continue
        for j in range(1, min(len(r), len(header))):
            if _plain(header[j]) and is_numeric(r[j]) and sig_chars(r[j]) >= 3:
                out.append((i, j))
    return out


def words(s: str) -> list[str]:
    return s.split()


def content_words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", (s or "").lower()))


def overlap(query: str, source: str) -> float:
    a, b = content_words(query), content_words(source)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def value_leaks(query: str, values: Iterable[str]) -> bool:
    q = norm_value(query)
    for v in values:
        for x in {v, v.lstrip("+-")}:
            if x and re.search(r"(?<![\d.,])" + re.escape(x) + r"(?!\d)", q):
                return True
    return False


def check_query(qtype: str, query: str, values: Sequence[str] = ()) -> str | None:
    """Deterministic filter; the reason, or None when the query passes."""
    n = len(words(query))
    lo, hi = (2, 5) if qtype == "T1" else (6, 40)
    if not lo <= n <= hi:
        return f"the query has {n} words; it must have {lo} to {hi} words"
    if qtype == "T3":
        if value_leaks(query, values):
            return "the query contains the result value; it must not contain any number from the table"
        if _TABLE_N.search(query):
            return "the query mentions a table number; it must not"
    if qtype == "T7" and ("$" in query or "\\" in query):
        return "the query contains LaTeX ($ or backslash); describe the equation in words"
    return None


def aspect_of(path: Sequence[str]) -> str | None:
    if any(_METHOD.search(h or "") for h in path):
        return "method"
    if any(_DATASET.search(h or "") for h in path):
        return "dataset"
    return None


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    w = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fill(template: str, **kw) -> str:
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v if v is not None else ""))
    return out


def load_prompts(out_dir: Path) -> dict[str, tuple[str, str]]:
    """``{name: (text, sha256)}`` from ``<out>/prompts/``; missing files are written from ``PROMPTS``."""
    d = Path(out_dir) / "prompts"
    d.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, text in PROMPTS.items():
        p = d / name
        if not p.is_file():
            p.write_text(text, encoding="utf-8")
        t = p.read_text(encoding="utf-8")
        res[name] = (t, _sha(t))
    return res


# ---------------------------------------------------------------------------- corpus and candidates
def load_corpus(store, paper_ids: Sequence[str] | None = None) -> dict:
    """``{"papers": {pid: paper row}, "chunks": {pid: [chunk, ...]}}`` ordered by kind, ordinal."""
    papers = {}
    for r in store.conn.execute("SELECT paper_id, title, abstract FROM paper ORDER BY paper_id"):
        if paper_ids is None or r["paper_id"] in paper_ids:
            papers[r["paper_id"]] = dict(r)
    chunks: dict[str, list[dict]] = {pid: [] for pid in papers}
    for pid in papers:
        rows = store.conn.execute("SELECT chunk_id FROM chunk WHERE paper_id = ? ORDER BY kind, ordinal", (pid,))
        ids = [r[0] for r in rows]
        got = store.get_chunks(ids)
        chunks[pid] = [got[i] for i in ids]
    return {"papers": papers, "chunks": chunks}


def _table_parts(body: str) -> tuple[str, str]:
    """(caption, grid markdown) of a table record body."""
    lines = body.splitlines()
    k = next((i for i, ln in enumerate(lines) if ln.strip().startswith("|")), len(lines))
    return "\n".join(lines[:k]).strip(), "\n".join(lines[k:])


def _eq_context(body: str) -> tuple[str, str, str]:
    i, j = body.find("$$"), body.rfind("$$")
    if i < 0 or j <= i:
        return "", body, ""
    return body[:i].strip(), body[i:j + 2], body[j + 2:].strip()


def _passage_ok(c: dict) -> bool:
    path = c.get("section_path") or []
    return ((c.get("n_tokens_est") or 0) >= 60 and path != ["Footnotes"]
            and not any(_SKIP_HEAD.search(h or "") for h in path))


def candidates(corpus: dict, qtype: str) -> dict[str, list[dict]]:
    """Eligible candidates per paper (deterministic order, before shuffling). A candidate has
    ``key`` (unique per type), ``paper_id``, ``chunks`` (source records, first = ``source``) and
    type-specific fields."""
    out: dict[str, list[dict]] = {}
    for pid in sorted(corpus["papers"]):
        paper = corpus["papers"][pid]
        cl = corpus["chunks"][pid]
        cands: list[dict] = []
        if qtype == "T2":
            cands = [{"key": c["chunk_id"], "paper_id": pid, "chunks": [c]}
                     for c in cl if c["kind"] == "passage" and _passage_ok(c)]
        elif qtype == "T3":
            for c in cl:
                if c["kind"] != "table":
                    continue
                cap, md = _table_parts(c["body"] or "")
                grid = parse_grid(md)
                cells = eligible_cells(grid)
                if cells:
                    cands.append({"key": c["chunk_id"], "paper_id": pid, "chunks": [c], "grid": grid,
                                  "cells": cells, "caption": cap})
        elif qtype == "T4":
            for c in cl:
                if c["kind"] != "figure":
                    continue
                has_cap = len(c.get("block_ids") or []) >= 2
                lines = (c["body"] or "").splitlines()
                cap = lines[0].strip() if has_cap and lines else ""
                if len(cap.split()) >= 8:
                    cands.append({"key": c["chunk_id"], "paper_id": pid, "chunks": [c], "caption": cap,
                                  "description": "\n".join(lines[1:]).strip()})
        elif qtype == "T7":
            for c in cl:
                if c["kind"] != "equation":
                    continue
                before, _, after = _eq_context(c["body"] or "")
                if before or after:
                    cands.append({"key": c["chunk_id"], "paper_id": pid, "chunks": [c]})
        elif qtype == "T5":
            secs: dict[str, list[dict]] = {}
            for c in cl:
                if c["kind"] == "passage" and c.get("section_id"):
                    secs.setdefault(c["section_id"], []).append(c)
            for sid in sorted(secs):
                ps = sorted(secs[sid], key=lambda c: c["ordinal"])
                path = ps[0].get("section_path") or []
                if len(ps) >= 2 and not any(_SKIP_HEAD.search(h or "") for h in path):
                    cands.append({"key": f"{pid}:{sid}", "paper_id": pid, "chunks": ps[:2], "section_id": sid})
        elif qtype == "T6":
            if (paper.get("abstract") or "").strip():
                pc = next((c for c in cl if c["kind"] == "paper"), None)
                if pc:
                    cands.append({"key": pid, "paper_id": pid, "chunks": [pc]})
        else:
            raise ValueError(qtype)
        if cands:
            out[pid] = cands
    return out


def sampling_order(cands: dict[str, list[dict]], seed: int, qtype: str) -> list[dict]:
    """Seeded round-robin: shuffle papers and each paper's candidates, then interleave by round."""
    rng = random.Random(f"{seed}:{qtype}")
    pids = sorted(cands)
    rng.shuffle(pids)
    lists = []
    for pid in pids:
        lst = list(cands[pid])
        rng.shuffle(lst)
        lists.append(lst)
    order = []
    for r in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if r < len(lst):
                order.append(lst[r])
    return order


# ---------------------------------------------------------------------------- record validation
_TYPES = {f"T{i}" for i in range(1, 9)}
_TARGETS = {"passage", "result", "figure", "section", "paper", "equation"}


def validate_record(q: dict) -> list[str]:
    """Problems of one query record against the PKG-151 format (empty = valid)."""
    p: list[str] = []
    for k in ("qid", "type", "target", "aspect", "query", "variants", "paired_qid", "seed_qid", "gold", "source",
              "overlap", "status"):
        if k not in q:
            p.append(f"missing {k}")
    if p:
        return p
    t = q["type"]
    if t not in _TYPES:
        p.append(f"type {t!r}")
    if q["target"] not in _TARGETS:
        p.append(f"target {q['target']!r}")
    if q["aspect"] not in ("method", "dataset", None):
        p.append(f"aspect {q['aspect']!r}")
    if not isinstance(q["query"], str) or not q["query"].strip():
        p.append("empty query")
    if not re.fullmatch(r"t[1-8]-\d{4}", q["qid"] or "") or q["qid"][:2].upper() != t:
        p.append(f"qid {q['qid']!r}")
    if q["status"] not in ("auto", "accepted", "fixed", "dropped"):
        p.append(f"status {q['status']!r}")
    g = q["gold"] or {}
    if not g.get("paper_ids") or not all(re.fullmatch(r"[0-9a-f]{16}", x) for x in g["paper_ids"]):
        p.append("gold.paper_ids")
    if not isinstance(g.get("sections"), list) or any(len(s) != 2 for s in g["sections"]):
        p.append("gold.sections")
    if not g.get("chunk_ids") or not all(re.fullmatch(r"[0-9a-f]{24}", x) for x in g["chunk_ids"]):
        p.append("gold.chunk_ids")
    t3 = t == "T3" or (t == "T8" and "values" in g)
    if t3:
        if not g.get("values") or not isinstance(g.get("cell"), dict):
            p.append("gold.values / gold.cell")
        elif not {"row_header", "col_header"} <= set(g["cell"]):
            p.append("gold.cell keys")
        elif any(sig_chars(v) < 3 for v in g["values"]):
            p.append("gold.values < 3 significant characters")
        elif t == "T3" and value_leaks(q["query"], g["values"]):
            p.append("T3 query contains its value")
    elif "values" in g or "cell" in g:
        p.append("gold.values on a non-T3 query")
    s = q["source"] or {}
    for k in ("chunk_id", "kind", "text_sha256", "page", "generator", "prompt", "prompt_sha256"):
        if k not in s:
            p.append(f"source.{k}")
    if s.get("kind") in ("table", "figure", "equation") and not g.get("object_id"):
        p.append("gold.object_id missing")
    if s.get("kind") not in ("table", "figure", "equation") and g.get("object_id"):
        p.append("gold.object_id on a non-object source")
    if t == "T1" and not q["paired_qid"]:
        p.append("T1 without paired_qid")
    if t != "T1" and q["paired_qid"]:
        p.append("paired_qid on a non-T1 query")
    if t == "T8":
        if not q["seed_qid"] or not q.get("session_path"):
            p.append("T8 seed_qid / session_path")
        if set(q["variants"] or {}) != {"raw_tail", "distilled_qwen", "oracle"}:
            p.append("T8 variants")
    elif q["seed_qid"] or q["variants"]:
        p.append("seed_qid / variants on a non-T8 query")
    if q["overlap"] is not None and not 0.0 <= q["overlap"] <= 1.0:
        p.append("overlap out of range")
    return p


# ---------------------------------------------------------------------------- generator
class Generator:
    """One generation run. ``qwen`` has ``chat_json(prompt, schema, max_tokens, temperature=)`` and
    ``calls``. Writes ``queries.jsonl``, ``sessions/``, ``generation-stats.json`` under ``out``."""

    def __init__(self, store, corpus: dict, qwen, out: Path, *, seed: int = SEED, generator_id: str = "unknown",
                 targets: dict | None = None, t8_seeds: dict | None = None, log: Callable[[str], None] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.store = store
        self.corpus = corpus
        self.qwen = qwen
        self.out = Path(out)
        self.seed = seed
        self.gen_id = generator_id
        self.targets = dict(targets or TARGETS)
        self.t8_seeds = dict(t8_seeds or T8_SEEDS)
        self.log = log or (lambda s: None)
        self.clock = clock
        self.prompts = load_prompts(self.out)
        self.qpath = self.out / "queries.jsonl"
        self.spath = self.out / "generation-stats.json"
        self.records: list[dict] = []
        if self.qpath.is_file():
            self.records = [json.loads(x) for x in self.qpath.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.stats = json.loads(self.spath.read_text(encoding="utf-8")) if self.spath.is_file() else {}
        self.stats.setdefault("schema", "findbench-generation-stats/1")
        self.stats["seed"] = seed
        self.stats["generator"] = generator_id
        self.stats.setdefault("types", {})
        self.stats.setdefault("rejected", {})

    # -- bookkeeping
    def _tstats(self, t: str) -> dict:
        s = self.stats["types"].setdefault(t, {})
        s["target"] = self.targets[t]
        for k, v in (("produced", 0), ("eligible", 0), ("candidates_tried", 0), ("regenerated", 0),
                     ("qwen_calls", 0), ("wall_s", 0.0), ("dropped", {}), ("shortfall", 0)):
            s.setdefault(k, v)
        return s

    def _save_stats(self) -> None:
        self.stats["qwen_calls_total"] = sum(s.get("qwen_calls", 0) for s in self.stats["types"].values())
        self.stats["wall_s_total"] = round(sum(s.get("wall_s", 0.0) for s in self.stats["types"].values()), 1)
        tmp = self.spath.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.spath)

    def _drop(self, t: str, key: str, why: str) -> None:
        d = self._tstats(t)["dropped"]
        d[why] = d.get(why, 0) + 1
        self.stats["rejected"].setdefault(t, {})[key] = why
        self._save_stats()

    def _of(self, t: str) -> list[dict]:
        return [r for r in self.records if r["type"] == t]

    def _append(self, rec: dict) -> None:
        self.records.append(rec)
        with self.qpath.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        s = self._tstats(rec["type"])
        s["produced"] = len(self._of(rec["type"]))
        self._save_stats()

    def _next_qid(self, t: str) -> str:
        return f"{t.lower()}-{len(self._of(t)) + 1:04d}"

    # -- qwen
    def _ask(self, t: str, name: str, schema: dict, max_tokens: int, temperature: float | None = None,
             **kw) -> dict:
        prompt = fill(self.prompts[name][0], **kw)
        before = self.qwen.calls
        try:
            for attempt in range(2):
                try:
                    return self.qwen.chat_json(prompt, schema, max_tokens, temperature=temperature)
                except OSError:
                    if attempt:
                        raise
                    time.sleep(5)
        finally:
            self._tstats(t)["qwen_calls"] += self.qwen.calls - before
        raise AssertionError("unreachable")

    def _bool(self, t: str, name: str, **kw) -> bool:
        return bool(self._ask(t, name, BOOL_SCHEMA, 16, temperature=0.0, **kw)["answers"])

    @staticmethod
    def _feedback(prev: str | None, reason: str | None) -> str:
        if not reason:
            return ""
        shown = f"Previous answer: {prev}\n" if prev else ""
        return f"\nYour previous answer was rejected.\n{shown}Reason: {reason}\nWrite a new one.\n"

    # -- record building
    def _paper(self, pid: str) -> dict:
        return self.corpus["papers"][pid]

    def _gold(self, chunks: Sequence[dict], *, values=None, cell=None) -> dict:
        src = chunks[0]
        g: dict = {"paper_ids": [src["paper_id"]],
                   "sections": [[src["paper_id"], src["section_id"]]] if src.get("section_id") else [],
                   "chunk_ids": [c["chunk_id"] for c in chunks]}
        if src["kind"] in ("table", "figure", "equation"):
            g["object_id"] = src["object_id"]
        if values is not None:
            g["values"] = values
            g["cell"] = cell
        return g

    def _source(self, c: dict, prompt: str) -> dict:
        return {"chunk_id": c["chunk_id"], "kind": c["kind"], "text_sha256": c["text_sha256"],
                "page": c.get("page_start"), "generator": self.gen_id, "prompt": prompt,
                "prompt_sha256": self.prompts[prompt][1]}

    def _source_text(self, cand: dict) -> str:
        return "\n\n".join(c["body"] or "" for c in cand["chunks"])

    def _record(self, t: str, cand: dict, query: str, ov: float, **extra) -> dict:
        src = cand["chunks"][0]
        rec = {"qid": self._next_qid(t), "type": t, "target": TYPE_TARGET.get(t), "aspect":
               aspect_of(src.get("section_path") or []), "query": query, "variants": {}, "paired_qid": None,
               "seed_qid": None, "gold": self._gold(cand["chunks"], values=extra.pop("values", None),
                                                    cell=extra.pop("cell", None)),
               "source": self._source(src, TYPE_PROMPT[t]), "overlap": round(ov, 4), "status": "auto"}
        rec.update(extra)
        return rec

    # -- prompt arguments per type
    def _gen_args(self, t: str, cand: dict) -> dict:
        p = self._paper(cand["paper_id"])
        c = cand["chunks"][0]
        section = SEP.join(c.get("section_path") or []) or "(front matter)"
        if t == "T2":
            return {"title": p["title"], "section": section, "text": (c["body"] or "")[:TEXT_CHARS]}
        if t == "T3":
            i, j = cand["cell"]
            g = cand["grid"]
            return {"title": p["title"], "abstract": (p["abstract"] or "")[:ABSTRACT_CHARS],
                    "caption": cand["caption"] or "(none)", "row_header": g["rows"][i][0].strip(),
                    "col_header": g["header"][j].strip()}
        if t == "T4":
            return {"title": p["title"], "caption": cand["caption"], "description": cand["description"] or "(none)"}
        if t == "T5":
            heading = (c.get("section_path") or [""])[-1]
            return {"title": p["title"], "heading": heading,
                    "text": "\n\n".join((x["body"] or "") for x in cand["chunks"])[:TEXT_CHARS]}
        if t == "T6":
            return {"title": p["title"], "abstract": (p["abstract"] or "")[:ABSTRACT_CHARS * 2]}
        if t == "T7":
            return {"title": p["title"], "section": section, "text": (c["body"] or "")[:TEXT_CHARS]}
        raise ValueError(t)

    def _make_query(self, t: str, cand: dict, prompt: str, args: dict, values: Sequence[str],
                    source_text: str) -> tuple[str | None, float, str | None]:
        """Generate, apply the deterministic and overlap filters with one regeneration.
        Returns (query, overlap, None) or (None, overlap, filter name)."""
        prev = reason = None
        why = None
        ov = 0.0
        for attempt in range(2):
            out = self._ask(t, prompt, QUERY_SCHEMA, 200, feedback=self._feedback(prev, reason), **args)
            q = " ".join(str(out["query"]).split())
            if attempt:
                self._tstats(t)["regenerated"] += 1
            reason = check_query(t, q, values)
            ov = overlap(q, source_text)
            if reason:
                why = "deterministic"
            elif ov > OVERLAP_MAX:
                why = "overlap"
                reason = (f"the request reuses too many words of the text (word overlap {ov:.2f}); "
                          "use different words")
            else:
                return q, ov, None
            prev = q
        return None, ov, why

    def _where(self, c: dict) -> str:
        sec = SEP.join(c.get("section_path") or [])
        return f"{c['kind']} record" + (f", section {sec}" if sec else "")

    def _answerable(self, t: str, cand: dict, query: str) -> bool:
        c = cand["chunks"][0]
        p = self._paper(cand["paper_id"])
        text = self._source_text(cand) if t != "T6" else f"{p['title']}\n\n{p['abstract']}"
        return self._bool(t, "answerable.txt", query=query, title=p["title"], where=self._where(c),
                          text=text[:TEXT_CHARS])

    def _counts_by_paper(self, t: str) -> dict[str, int]:
        n: dict[str, int] = {}
        for r in self._of(t):
            pid = r["gold"]["paper_ids"][0]
            n[pid] = n.get(pid, 0) + 1
        return n

    def _done_keys(self, t: str) -> set[str]:
        keys = set(self.stats["rejected"].get(t, {}))
        for r in self._of(t):
            keys.add(r.get("_key") or self._key_of(r))
        return keys

    def _key_of(self, r: dict) -> str:
        t = r["type"]
        if t == "T5":
            return f"{r['gold']['paper_ids'][0]}:{r['gold']['sections'][0][1]}"
        if t == "T6":
            return r["gold"]["paper_ids"][0]
        if t == "T1":
            return r["paired_qid"]
        if t == "T8":
            return r["seed_qid"]
        return r["source"]["chunk_id"]

    # -- simple types
    def run_simple(self, t: str) -> None:
        st = self._tstats(t)
        t0 = self.clock()
        cands = candidates(self.corpus, t)
        order = sampling_order(cands, self.seed, t)
        st["eligible"] = len(order)
        st["eligible_papers"] = len(cands)
        done = self._done_keys(t)
        per = self._counts_by_paper(t)
        target = self.targets[t]
        try:
            for cand in order:
                if len(self._of(t)) >= target:
                    break
                if cand["key"] in done or per.get(cand["paper_id"], 0) >= PER_PAPER:
                    continue
                st["candidates_tried"] += 1
                values: list[str] = []
                cell = None
                if t == "T3":
                    cand = dict(cand)
                    cand["cell"] = random.Random(f"{self.seed}:T3:{cand['key']}").choice(cand["cells"])
                    i, j = cand["cell"]
                    raw = cand["grid"]["rows"][i][j]
                    values = value_variants(raw)
                    cell = {"row_header": cand["grid"]["rows"][i][0].strip(),
                            "col_header": cand["grid"]["header"][j].strip()}
                src_text = self._source_text(cand) if t != "T6" else (self._paper(cand["paper_id"])["abstract"] or "")
                try:
                    q, ov, why = self._make_query(t, cand, TYPE_PROMPT[t], self._gen_args(t, cand), values, src_text)
                    if q is None:
                        self._drop(t, cand["key"], why)
                        continue
                    if not self._answerable(t, cand, q):
                        self._drop(t, cand["key"], "answerable")
                        continue
                    if t == "T2":
                        p = self._paper(cand["paper_id"])
                        if self._bool(t, "t2_title_abstract.txt", query=q, title=p["title"],
                                      abstract=(p["abstract"] or "")[:ABSTRACT_CHARS * 2]):
                            self._drop(t, cand["key"], "title_abstract")
                            continue
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    self.log(f"{t} {cand['key']}: {type(e).__name__}: {e}")
                    self._drop(t, cand["key"], "error")
                    continue
                rec = self._record(t, cand, q, ov, **({"values": values, "cell": cell} if t == "T3" else {}))
                self._append(rec)
                per[cand["paper_id"]] = per.get(cand["paper_id"], 0) + 1
                self.log(f"{rec['qid']} {q}")
        finally:
            st["wall_s"] = round(st["wall_s"] + self.clock() - t0, 1)
            st["produced"] = len(self._of(t))
            st["shortfall"] = max(0, target - st["produced"])
            self._save_stats()

    # -- T1
    def run_t1(self) -> None:
        t = "T1"
        st = self._tstats(t)
        t0 = self.clock()
        t2 = sorted(self._of("T2"), key=lambda r: r["qid"])
        random.Random(f"{self.seed}:T1").shuffle(t2)
        st["eligible"] = len(t2)
        done = self._done_keys(t)
        target = self.targets[t]
        try:
            for src in t2:
                if len(self._of(t)) >= target:
                    break
                if src["qid"] in done:
                    continue
                st["candidates_tried"] += 1
                c = self.store.get_chunk(src["source"]["chunk_id"])
                cand = {"key": src["qid"], "paper_id": src["gold"]["paper_ids"][0], "chunks": [c]}
                try:
                    q, ov, why = self._make_query(t, cand, "t1.txt", {"query": src["query"]}, (), c["body"] or "")
                    if q is None:
                        self._drop(t, src["qid"], why)
                        continue
                    if not self._answerable(t, cand, q):
                        self._drop(t, src["qid"], "answerable")
                        continue
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    self.log(f"T1 {src['qid']}: {type(e).__name__}: {e}")
                    self._drop(t, src["qid"], "error")
                    continue
                rec = {"qid": self._next_qid(t), "type": t, "target": src["target"], "aspect": src["aspect"],
                       "query": q, "variants": {}, "paired_qid": src["qid"], "seed_qid": None,
                       "gold": json.loads(json.dumps(src["gold"])), "source": self._source(c, "t1.txt"),
                       "overlap": round(ov, 4), "status": "auto"}
                self._append(rec)
                self.log(f"{rec['qid']} {q}")
        finally:
            st["wall_s"] = round(st["wall_s"] + self.clock() - t0, 1)
            st["produced"] = len(self._of(t))
            st["shortfall"] = max(0, target - st["produced"])
            self._save_stats()

    def run(self, types: Sequence[str] | None = None) -> dict:
        order = ["T2", "T1", "T3", "T4", "T5", "T6", "T7", "T8"]
        for t in order:
            if types and t not in types:
                continue
            self.log(f"== {t}")
            if t == "T1":
                self.run_t1()
            elif t == "T8":
                from .sessions import run_t8
                run_t8(self)
            else:
                self.run_simple(t)
        return self.stats


def validate_file(queries: Sequence[dict], store, out_dir: Path | None = None) -> list[str]:
    """Problems of a produced query file: record format, gold/source chunks resolve with the same
    ``text_sha256``, T1 pairing, T8 seed / session (600-1 000 words) / variants."""
    probs: list[str] = []
    by = {q["qid"]: q for q in queries}
    if len(by) != len(queries):
        probs.append("duplicate qids")
    ids = {c for q in queries
           for c in [*(q.get("gold") or {}).get("chunk_ids", []), (q.get("source") or {}).get("chunk_id")] if c}
    got = store.get_chunks(sorted(ids))
    for q in queries:
        qid = q.get("qid")
        probs += [f"{qid}: {p}" for p in validate_record(q)]
        for cid in (q.get("gold") or {}).get("chunk_ids", []):
            if cid not in got:
                probs.append(f"{qid}: gold chunk {cid} not in the corpus")
        s = q.get("source") or {}
        c = got.get(s.get("chunk_id"))
        if c is None:
            probs.append(f"{qid}: source chunk not in the corpus")
        elif c["text_sha256"] != s.get("text_sha256"):
            probs.append(f"{qid}: source text_sha256 differs from the index")
        if q.get("type") == "T1":
            p = by.get(q.get("paired_qid"))
            if not p or p["type"] != "T2" or p["gold"] != q["gold"]:
                probs.append(f"{qid}: paired T2 missing or gold differs")
        if q.get("type") == "T8":
            sd = by.get(q.get("seed_qid"))
            if not sd or sd["gold"] != q["gold"] or (q.get("variants") or {}).get("oracle") != sd["query"]:
                probs.append(f"{qid}: seed missing or gold / oracle differs")
            if out_dir is not None:
                sp = Path(out_dir) / (q.get("session_path") or "")
                if not sp.is_file():
                    probs.append(f"{qid}: session file missing")
                else:
                    n = len(sp.read_text(encoding="utf-8").split())
                    if not 600 <= n <= 1000:
                        probs.append(f"{qid}: session has {n} words")
    return probs
