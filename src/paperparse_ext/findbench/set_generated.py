"""QS-G, generated queries T1–T7 ([D85] §9.2, §9.3; [FD] §5.3, §5.5). Ported from the generator of
branch ``wip/pkg-151-findbench-gold`` (``findbench/generate.py``: prompts, deterministic filter, overlap
filter with one regeneration, answerability, the title + abstract check); the corpus is the index
(chunk shards, ``paper.json`` for table cells), the model is any local endpoint (``sets_llm``), T8
sessions are not built here.

Pool and order: the eligible papers stratified by primary arXiv category (seeded), at most
``POOL_MAX``; per type, the candidates of the pool (a type's candidates as in the 151 generator; T3
cells as in ``set_results.table_cells``) in an order stratified by category with weights = the
category quotas. Quotas per type: ``round(n × share)`` of the eligible papers' category share, at
least ``MIN_PER_CATEGORY`` (5) for a category holding ≥ 1 % of the papers. Pass 1 fills each category
up to its quota, pass 2 fills the rest in the same order. At most ``PER_PAPER`` queries per paper in
the set (T1 queries, paired with their T2, are not counted).

Every candidate is decided once by the model and the decision is logged (``DecisionLog``; resumable;
a second run asks nothing): generation → deterministic filters (``validate``: words, T3 value in any
equivalent form / table number, T7 LaTeX, the gold paper's title — also for T1 — and for T6 the share
of the title's content words, ``TITLE_SHARE_MAX``; copying from the source, ``sets_common.copy_reason``)
→ one regeneration with the reason → answerable from the source record (model) → for T2 and T5: not
answerable from title + abstract (model). T3 skips hyperparameter / configuration tables. Decision keys
hash every input of generation and validation (prompt arguments, value, source text, title, abstract);
accepted decisions are re-validated at assembly under the current filters (``FILTER_FORMAT``; a drop
is counted, nothing is asked). qids are hashes of the candidate key. ``origin: llm``; the model name
and prompt sha256 are stored in ``source``; ``ease`` against the source text.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter

from .sets_common import (PER_PAPER, TITLE_SHARE_MAX, category_of, content_words, copy_reason, ease, hkey,
                          make_qid, make_record, stratified, title_leak, title_share, words)
from .sets_llm import fill, input_digest, select_in_order

__all__ = ["build", "candidates", "type_counts", "category_quotas", "check_query", "aspect_of", "PROMPTS",
           "TYPE_COUNTS", "TYPE_TARGET", "SET", "POOL_MAX", "MIN_PER_CATEGORY"]

SET = "qs-g"
POOL_MAX = 3000
MIN_PER_CATEGORY = 5
MIN_SHARE = 0.01
# 151's v0 proportions (T2 40, T1 30, T3 30, T4 20, T5 20, T6 20, T7 10) scaled to 700 ([D85] §9.2).
TYPE_COUNTS = {"T2": 165, "T1": 124, "T3": 124, "T4": 82, "T5": 82, "T6": 82, "T7": 41}
TYPE_TARGET = {"T1": "passage", "T2": "passage", "T3": "result", "T4": "figure", "T5": "section", "T6": "paper",
               "T7": "equation"}
TYPE_PROMPT = {"T1": "t1.txt", "T2": "t2.txt", "T3": "t3.txt", "T4": "t4.txt", "T5": "t5.txt", "T6": "t6.txt",
               "T7": "t7.txt"}
SEP = " › "
ABSTRACT_CHARS = 1500
TEXT_CHARS = 3000

_SKIP_HEAD = re.compile(r"references|bibliography|acknowledg", re.I)
_METHOD = re.compile(r"method|approach|model|architecture|training", re.I)
_DATASET = re.compile(r"data|dataset|corpus|corpora|benchmark", re.I)
_TABLE_N = re.compile(r"\btable\s*\d", re.I)

_RULES_COMMON = """- Use your own words: do not copy any phrase of more than three words from the text above.
- Do not write "in this paper", "the authors", "this study", and do not name any author.
- The request must make sense on its own to someone searching a library of many papers: name the
  specific method, task, quantity or concept instead of "they", "this model" or "the proposed method"."""

PROMPTS: dict[str, str] = {
    "t2.txt": f"""Paper title: {{title}}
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
    "t3.txt": """Paper title: {title}
Abstract: {abstract}
Table caption: {caption}
Row of the table: {row_header}
Column of the table: {col_header}

A researcher wants to find the reported result for this row and this column. Write their request
in the form "results for <task, model or method> on <dataset, condition or metric>", in natural words.
Rules:
- No numbers or result values (names that contain digits, such as ResNet-50, are allowed).
- Do not mention a table or its number ("Table 2"); do not name any author.
- Expand cryptic abbreviations of the row or column where the caption or abstract explains them.
- 6 to 40 words.
{feedback}
Answer with JSON only: {"query": "..."}
""",
    "t4.txt": f"""Paper title: {{title}}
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
    "t5.txt": f"""Paper title: {{title}}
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
    "t6.txt": """Abstract:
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
    "t7.txt": """Paper title: {title}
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
    "answerable.txt": """You check a search benchmark over academic papers.

Request: {query}

Record (from the paper "{title}"; {where}):
{text}

Does this record answer the request, i.e. is it what a researcher making this request is looking for?
Answer with JSON only: {"answers": true} or {"answers": false}.
""",
    "title_abstract.txt": """Question: {query}

Paper title: {title}
Abstract: {abstract}

Can this question be answered fully and specifically from the title and abstract alone, without reading
the body of the paper?
Answer with JSON only: {"answers": true} or {"answers": false}.
""",
}
PROMPT_SHA = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in PROMPTS.items()}


def type_counts(total: int = 700, base: dict | None = None) -> dict:
    """Largest-remainder split of ``total`` over the 151 proportions (default: ``TYPE_COUNTS``)."""
    base = base or {"T2": 40, "T1": 30, "T3": 30, "T4": 20, "T5": 20, "T6": 20, "T7": 10}
    s = sum(base.values())
    raw = {t: total * v / s for t, v in base.items()}
    out = {t: int(v) for t, v in raw.items()}
    for t in sorted(raw, key=lambda t: (-(raw[t] - out[t]), t))[: total - sum(out.values())]:
        out[t] += 1
    return out


def category_quotas(n: int, shares: dict) -> dict:
    return {c: max(MIN_PER_CATEGORY if s >= MIN_SHARE else 0, round(n * s)) for c, s in shares.items()}


def aspect_of(path) -> str | None:
    if any(_METHOD.search(h or "") for h in path):
        return "method"
    if any(_DATASET.search(h or "") for h in path):
        return "dataset"
    return None


def check_query(qtype: str, query: str, values=(), title: str = "") -> str | None:
    """Deterministic filter; the reason, or None when the query passes."""
    from .set_results import value_leaks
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
    if title and title_leak(query, title):
        return "the query contains the paper's title; describe the content instead"
    if qtype == "T6" and title and len(content_words(title)) >= 2 and title_share(query, title) >= TITLE_SHARE_MAX:
        return "the query reuses the title's words; describe the topic in other words"
    return None


def validate(qtype: str, query: str, cand: dict, title: str, source: str) -> tuple[str | None, str | None]:
    """``(why, reason)`` of the deterministic filters (``FILTER_FORMAT``): words, value, LaTeX, title,
    copying from the source; ``(None, None)`` when the query passes."""
    reason = check_query(qtype, query, cand.get("values") or (), title)
    if reason:
        return "deterministic", reason
    reason = copy_reason(query, source, qtype)
    if reason:
        return "copy", reason
    return None, None


def _passage_ok(c: dict) -> bool:
    path = c.get("section_path") or []
    return ((c.get("n_tokens_est") or 0) >= 60 and path != ["Footnotes"]
            and not any(_SKIP_HEAD.search(h or "") for h in path))


def _eq_context(body: str) -> tuple[str, str]:
    i, j = body.find("$$"), body.rfind("$$")
    if i < 0 or j <= i:
        return "", ""
    return body[:i].strip(), body[j + 2:].strip()


def candidates(corpus, loaded: dict, qtype: str, seed) -> dict[str, list[dict]]:
    """Eligible candidates per paper: ``{key, paper_id, chunks (first = source), …}``."""
    from .set_results import _caption_of, cell_ok, config_table, table_cells, value_variants
    out: dict = {}
    for pid in sorted(loaded):
        paper = corpus.papers[pid]
        cl = loaded[pid]["chunks"]
        cands: list[dict] = []
        if qtype == "T2":
            cands = [{"key": c["chunk_id"], "paper_id": pid, "chunks": [c]}
                     for c in cl if c["kind"] == "passage" and _passage_ok(c)]
        elif qtype == "T3":
            tabs = [c for c in cl if c["kind"] == "table" and c.get("object_id")]
            if tabs:
                try:
                    doc = corpus.paper_json(pid)
                except (OSError, ValueError):
                    doc = {}
                by = {t.get("id"): t for t in doc.get("tables") or [] if isinstance(t, dict)}
                for c in tabs:
                    t = by.get(c["object_id"])
                    if t is None:
                        continue
                    try:
                        allc = table_cells(t, _caption_of(c))
                    except (ValueError, KeyError, IndexError, TypeError):
                        continue
                    if config_table(_caption_of(c), allc):
                        continue
                    cells = [x for x in allc if cell_ok(x)]
                    if cells:
                        cell = random.Random(hkey(seed, "T3", c["chunk_id"])).choice(cells)
                        cands.append({"key": c["chunk_id"], "paper_id": pid, "chunks": [c], "cell": cell,
                                      "caption": _caption_of(c), "values": value_variants(cell["text"])})
        elif qtype == "T4":
            for c in cl:
                if c["kind"] != "figure" or len(c.get("block_ids") or []) < 2:
                    continue
                lines = (c.get("body") or "").splitlines()
                cap = lines[0].strip() if lines else ""
                if len(cap.split()) >= 8:
                    cands.append({"key": c["chunk_id"], "paper_id": pid, "chunks": [c], "caption": cap,
                                  "description": "\n".join(lines[1:]).strip()})
        elif qtype == "T7":
            for c in cl:
                if c["kind"] == "equation" and any(_eq_context(c.get("body") or "")):
                    cands.append({"key": c["chunk_id"], "paper_id": pid, "chunks": [c]})
        elif qtype == "T5":
            secs: dict = {}
            for c in cl:
                if c["kind"] == "passage" and c.get("section_id"):
                    secs.setdefault(c["section_id"], []).append(c)
            for sid in sorted(secs):
                ps = sorted(secs[sid], key=lambda c: c["ordinal"])
                path = ps[0].get("section_path") or []
                if len(ps) >= 2 and not any(_SKIP_HEAD.search(h or "") for h in path):
                    cands.append({"key": f"{pid}:{sid}", "paper_id": pid, "chunks": ps[:2], "section_id": sid})
        elif qtype == "T6":
            pc = next((c for c in cl if c["kind"] == "paper"), None)
            if pc and (paper.get("abstract") or "").strip():
                cands.append({"key": pid, "paper_id": pid, "chunks": [pc]})
        else:
            raise ValueError(qtype)
        if cands:
            out[pid] = cands
    return out


def _feedback(prev, reason) -> str:
    if not reason:
        return ""
    shown = f"Previous answer: {prev}\n" if prev else ""
    return f"\nYour previous answer was rejected.\n{shown}Reason: {reason}\nWrite a new one.\n"


class _Decider:
    """The decision chain of one type (callable for ``LazyPool.run``)."""

    def __init__(self, corpus, qtype: str):
        self.corpus = corpus
        self.t = qtype

    def paper(self, pid):
        return self.corpus.papers[pid]

    def args(self, cand) -> dict:
        t, p, c = self.t, self.paper(cand["paper_id"]), cand["chunks"][0]
        section = SEP.join(c.get("section_path") or []) or "(front matter)"
        if t == "T1":
            return {"query": cand["t2_query"]}
        if t == "T2":
            return {"title": p["title"], "section": section, "text": (c.get("body") or "")[:TEXT_CHARS]}
        if t == "T3":
            return {"title": p["title"], "abstract": (p["abstract"] or "")[:ABSTRACT_CHARS],
                    "caption": cand["caption"] or "(none)", "row_header": cand["cell"]["row_header"],
                    "col_header": cand["cell"]["col_header"]}
        if t == "T4":
            return {"title": p["title"], "caption": cand["caption"], "description": cand["description"] or "(none)"}
        if t == "T5":
            return {"title": p["title"], "heading": (c.get("section_path") or [""])[-1],
                    "text": "\n\n".join((x.get("body") or "") for x in cand["chunks"])[:TEXT_CHARS]}
        if t == "T6":
            return {"title": p["title"], "abstract": (p["abstract"] or "")[:ABSTRACT_CHARS * 2]}
        return {"title": p["title"], "section": section, "text": (c.get("body") or "")[:TEXT_CHARS]}

    def source_text(self, cand) -> str:
        if self.t == "T6":
            return self.paper(cand["paper_id"])["abstract"] or ""
        return "\n\n".join(c.get("body") or "" for c in cand["chunks"])

    def __call__(self, asker, cand) -> dict:
        t = self.t
        p = self.paper(cand["paper_id"])
        prompt = PROMPTS[TYPE_PROMPT[t]]
        args = self.args(cand)
        src = self.source_text(cand)
        prev = reason = why = None
        q = None
        for attempt in range(2):
            got, err = asker.query(fill(prompt, feedback=_feedback(prev, reason), **args))
            if got is None:
                return {"outcome": "dropped", "why": err}
            why, reason = validate(t, got, cand, p["title"], src)
            if why is None:
                q = got
                break
            prev = got
        if q is None:
            return {"outcome": "dropped", "why": why}
        c = cand["chunks"][0]
        where = f"{c['kind']} record" + (f", section {SEP.join(c.get('section_path') or [])}"
                                         if c.get("section_path") else "")
        text = src if t != "T6" else f"{p['title']}\n\n{p['abstract']}"
        ok, err = asker.yes(fill(PROMPTS["answerable.txt"], query=q, title=p["title"], where=where,
                                 text=text[:TEXT_CHARS]))
        if ok is None:
            return {"outcome": "dropped", "why": err}
        if not ok:
            return {"outcome": "dropped", "why": "answerable"}
        if t in ("T2", "T5"):
            ta, err = asker.yes(fill(PROMPTS["title_abstract.txt"], query=q, title=p["title"],
                                     abstract=(p["abstract"] or "")[:ABSTRACT_CHARS * 2]))
            if ta is None:
                return {"outcome": "dropped", "why": err}
            if ta:
                return {"outcome": "dropped", "why": "title_abstract"}
        return {"outcome": "accepted", "query": q}


def _record(t: str, cand: dict, dec: dict, corpus, model: str, src_text: str) -> dict:
    c = cand["chunks"][0]
    pid = cand["paper_id"]
    secs = [[pid, cand["section_id"]]] if t == "T5" else ([[pid, c["section_id"]]] if c.get("section_id") else [])
    extra = {}
    if t == "T3":
        cell = cand["cell"]
        from .set_results import norm_value
        extra = {"value": norm_value(cell["text"]), "values": cand["values"],
                 "cell": {"row_header": cell["row_header"], "col_header": cell["col_header"], "row": cell["row"],
                          "col": cell["col"]}}
    prompt = TYPE_PROMPT[t]
    p = corpus.papers[pid]
    rec = make_record(
        qid=make_qid(f"qsg-{t.lower()}", cand["key"]), set_=SET, type_=t, target=TYPE_TARGET[t], query=dec["query"],
        origin="llm", aspect=aspect_of(c.get("section_path") or []),
        source={"family": "generated", "paper_id": pid, "chunk_id": c["chunk_id"], "kind": c["kind"],
                "text_sha256": c.get("text_sha256"), "page": c.get("page_start"), "model": dec.get("model") or model,
                "prompt": prompt, "prompt_sha256": PROMPT_SHA[prompt], "category": category_of(p),
                **({"paired_qid": cand["paired_qid"]} if t == "T1" else {})},
        paper_ids=[pid], chunk_ids=[] if t == "T6" else [x["chunk_id"] for x in cand["chunks"]],
        block_ids=[b for x in cand["chunks"] for b in (x.get("block_ids") or [])],
        sections=secs, ease_=ease(dec["query"], src_text, p["title"]), **extra)
    if t == "T1":
        rec["paired_qid"] = cand["paired_qid"]
    return rec


def build(corpus, seed, *, counts: dict | None = None, log, profile: str, pool=None, model: str = "",
          batch: int = 16, pool_max: int = POOL_MAX) -> tuple[list[dict], dict]:
    counts = dict(counts or TYPE_COUNTS)
    papers = corpus.papers
    shares = corpus.category_shares()
    paper_pool = stratified(corpus.eligible(), seed, f"{SET}|pool", group=lambda p: category_of(papers[p]))[:pool_max]
    loaded = corpus.load(paper_pool)
    per = Counter()
    out: list[dict] = []
    stats: dict = {"pool_papers": len(paper_pool), "category_shares": {k: round(v, 4) for k, v in shares.items()},
                   "types": {}}
    accepted_t2: list = []
    for t in ("T2", "T1", "T3", "T4", "T5", "T6", "T7"):
        n_t = int(counts.get(t, 0))
        st = {"target": n_t}
        stats["types"][t] = st
        if n_t <= 0:
            st.update(produced=0, shortfall=0)
            continue
        acc: list = []
        decide = _Decider(corpus, t)
        def key(c, _t=t, _d=decide):
            p = papers[c["paper_id"]]
            return f"{SET}|{_t}|{c['key']}|" + input_digest(_d.args(c), c.get("values"), _d.source_text(c), p["title"],
                                                            p["abstract"])

        revalid: dict = {}

        def valid(c, d, _t=t, _d=decide):
            why, _ = validate(_t, d["query"], c, papers[c["paper_id"]]["title"], _d.source_text(c))
            if why is not None:
                revalid[c["key"]] = why
            return why is None

        if t == "T1":
            order = sorted(({"key": c["key"], "paper_id": c["paper_id"], "chunks": c["chunks"], "t2_query": d["query"],
                             "paired_qid": qid} for c, d, qid in accepted_t2),
                           key=lambda x: hkey(seed, SET, "T1", x["key"]))
            st["eligible"] = len(order)
            select_in_order(order, key=key, profile=profile, log=log, pool=pool, decide=decide,
                            admissible=lambda c: True, accept=lambda c, d: valid(c, d) and acc.append((c, d)),
                            done=lambda: len(acc) >= n_t, batch=batch)
        else:
            cands = candidates(corpus, loaded, t, seed)
            flat = [c for pid in sorted(cands) for c in cands[pid]]
            quotas = category_quotas(n_t, shares)
            weights = {c: max(q, 1e-3) for c, q in quotas.items()}
            order = stratified(flat, seed, f"{SET}|{t}", group=lambda c: category_of(papers[c["paper_id"]]),
                               key=lambda c: c["key"], weights=weights)
            st["eligible"] = len(order)
            st["eligible_papers"] = len(cands)
            st["quotas"] = {k: v for k, v in sorted(quotas.items()) if v}
            by_cat: Counter = Counter()
            taken: set = set()

            def accept(c, d):
                if not valid(c, d):
                    return
                acc.append((c, d))
                taken.add(c["key"])
                per[c["paper_id"]] += 1
                by_cat[category_of(papers[c["paper_id"]])] += 1

            def adm1(c):
                return per[c["paper_id"]] < PER_PAPER and by_cat[category_of(papers[c["paper_id"]])] < \
                    quotas.get(category_of(papers[c["paper_id"]]), 0)

            def adm2(c):
                return c["key"] not in taken and per[c["paper_id"]] < PER_PAPER

            for adm in (adm1, adm2):
                select_in_order(order, key=key, profile=profile, log=log, pool=pool, decide=decide, admissible=adm,
                                accept=accept, done=lambda: len(acc) >= n_t, batch=batch)
            # pass 2 appends after pass 1: re-sort the accepted ones into the order for stable qids
            pos = {c["key"]: i for i, c in enumerate(order)}
            acc.sort(key=lambda x: pos[x[0]["key"]])
            st["by_category"] = dict(sorted(by_cat.items()))
        for c, d in acc:
            rec = _record(t, c, d, corpus, model, decide.source_text(c) if t != "T6" else
                          f"{papers[c['paper_id']]['title']}\n{papers[c['paper_id']]['abstract']}")
            out.append(rec)
            if t == "T2":
                accepted_t2.append((c, d, rec["qid"]))
        dropped = Counter(d.get("why") for k, d in log.lines.items()
                          if k.startswith(f"{SET}|{t}|") and d.get("profile") == profile and d.get("outcome") == "dropped")
        st.update(produced=len(acc), shortfall=max(0, n_t - len(acc)),
                  dropped=dict(sorted((str(k), v) for k, v in dropped.items())),
                  revalidated_drops=dict(sorted(Counter(revalid.values()).items())))
    return out, stats
