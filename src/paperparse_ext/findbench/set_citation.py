"""QS-C and G-a, citation-derived paper-finding queries ([D85] §9.2, §9.3 rule 4; [AR §7]).

Candidates come from the ``refs/`` shard lines: every sentence (``block_id``, ``sentence_index`` by
``corpus.chunker.split_sentences``) of an eligible citing paper that has a mention of an in-corpus
entry. A sentence is kept when

- it cites exactly one in-corpus paper (other than the citing paper itself), and that paper is
  eligible;
- it is not part of a list: fewer than ``MAX_MARKERS`` (4) citation items in the sentence (mapped
  mentions of any entry, or numbers inside ``[…]`` markers, whichever is larger);
- the cited paper is not a hub: cited by at most ``MAX_IN_DEGREE`` (200) corpus papers;
- after removing every citation marker (the mapped mention spans, any remaining ``[n]`` marker or
  parenthesis holding a year) and the cited first author's surname (``entry.authors_head``) with a
  following ``et al.`` (also the surname of the first arXiv author of the cited paper when it
  differs), at least ``MIN_WORDS`` (12) words are left;
- the cleaned sentence does not contain the cited paper's title.

``raw`` = the cleaned sentence (``origin: citation``). Variant ``rewritten`` = a question the local
model writes from the cleaned sentence alone ("what would a researcher ask to find the cited paper");
it must not contain the cited title (one retry with the reason, then the variant is left out and
counted); ``variant_origin.rewritten = llm``. ``gold.paper_ids`` = the cited paper;
``exclude.paper_ids`` = ``exclude.citing_paper_ids`` = the citing paper.

Order: candidates stratified by the citing paper's primary arXiv category (seeded), at most
``PER_PAPER`` per citing paper and per cited paper; QS-C = the first ``size``; G-a = the first 40 of
QS-C (``gold_core``).
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from ..lit.ids import surname
from .sets_common import PER_PAPER, cap_per, category_of, make_record, stratified, title_leak, words
from .sets_llm import fill, input_digest

__all__ = ["build", "candidates", "clean_sentence", "sentence_spans", "SET", "PROMPT", "PROMPTS",
           "MAX_MARKERS", "MAX_IN_DEGREE", "MIN_WORDS"]

SET = "qs-c"
MAX_MARKERS = 4
MAX_IN_DEGREE = 200
MIN_WORDS = 12

PROMPT = """A sentence from a research paper; the citation it made was removed:

"{sentence}"

The sentence cited one paper. Write the question a researcher would type to find that cited paper in a library
of many papers.
Rules:
- One question, 6 to 40 words, in your own words.
- Do not name any author; do not guess a paper title.
- The question must make sense on its own (name the method, task or finding instead of "this" or "they").
{feedback}
Answer with JSON only: {"query": "..."}
"""
PROMPTS = {"citation_rewrite.txt": PROMPT}

_SENT_RE = re.compile(r"(?<=[.!?])\s+")  # = corpus.chunker._SENT_RE (split_sentences)
_NUM_MARKER = re.compile(r"\[(\d{1,4}(?:\s*[,;–—-]\s*\d{1,4})*)\]")
_YEAR_PAREN = re.compile(r"\((?:[^()]*?)\b(?:19|20)\d\d[a-z]?\b(?:[^()]*?)\)")
_EMPTY = re.compile(r"\(\s*[,;]?\s*\)|\[\s*[,;]?\s*\]")
_SPACE_PUNCT = re.compile(r"\s+([,.;:!?)])")


def sentence_spans(md: str) -> list[tuple[int, int]]:
    """``(start, end)`` offsets in ``md`` of the sentences ``split_sentences(md)`` gives, in order."""
    stripped = md.strip()
    lead = len(md) - len(md.lstrip())
    spans, start = [], 0
    for m in _SENT_RE.finditer(stripped):
        spans.append((lead + start, lead + m.start()))
        start = m.end()
    spans.append((lead + start, lead + len(stripped)))
    return spans


def _marker_items(text: str) -> int:
    n = 0
    for m in _NUM_MARKER.finditer(text):
        for part in re.split(r"\s*[,;]\s*", m.group(1)):
            a = re.split(r"\s*[–—-]\s*", part)
            if len(a) == 2 and a[0].isdigit() and a[1].isdigit() and int(a[1]) >= int(a[0]):
                n += min(50, int(a[1]) - int(a[0]) + 1)
            else:
                n += 1
    return n


def clean_sentence(sentence: str, spans: list[tuple[int, int]], surname: str | None) -> str:
    """The sentence without the given marker spans (offsets relative to the sentence), Markdown
    emphasis, any other numeric marker or year parenthesis, and the cited surname (+ ``et al.`` /
    possessive)."""
    from ..corpus.chunker import index_text
    s = sentence
    for a, b in sorted(spans, reverse=True):
        a, b = max(0, a), min(len(s), b)
        if a < b:
            s = s[:a] + " " + s[b:]
    s = index_text(s)  # Markdown emphasis (a run-in ``**Heading**``) removed, maths kept
    s = _NUM_MARKER.sub(" ", s)
    s = _YEAR_PAREN.sub(" ", s)
    if surname:
        s = re.sub(r"(?i)\b" + re.escape(surname) + r"\b(?:\s+et\s+al\.?)?(?:'s|’s)?", " ", s)
    s = re.sub(r"\bet\s+al\.?(?:'s|’s)?", " ", s)
    for _ in range(2):
        s = _EMPTY.sub(" ", s)
    s = _SPACE_PUNCT.sub(r"\1", " ".join(s.split()))
    s = re.sub(r"^[,;:]\s*", "", s)
    return s.strip()


def candidates(corpus) -> tuple[list[dict], dict]:
    """``(candidates, counts)``; a candidate is ``{key, citing, cited, block_id, sentence_index,
    raw, n_markers, in_degree, ordinal, category}`` (see the module notes)."""
    lines = list(corpus.refs_lines())
    papers = corpus.papers
    indeg: dict = defaultdict(set)
    for ln in lines:
        p = ln.get("paper_id")
        for e in ln.get("entries") or []:
            q = e.get("paper_id")
            if e.get("status") == "in_corpus" and q and q != p:
                indeg[q].add(p)
    counts = defaultdict(int)
    out = []
    for ln in sorted(lines, key=lambda x: x.get("paper_id") or ""):
        p = ln.get("paper_id")
        if p not in papers or not papers[p]["eligible"]:
            continue
        ents = {e.get("ordinal"): e for e in ln.get("entries") or []}
        groups: dict = defaultdict(list)
        for m in ln.get("mentions") or []:
            si = m.get("sentence_index")
            if m.get("block_id") is None or isinstance(si, bool) or not isinstance(si, int):
                continue
            groups[(m["block_id"], si)].append(m)
        cand_groups = []
        for (bid, si), ms in groups.items():
            cited = {ents[m["ordinal"]].get("paper_id") for m in ms
                     if (ents.get(m.get("ordinal")) or {}).get("status") == "in_corpus"}
            cited.discard(p)
            cited.discard(None)
            if cited:
                cand_groups.append((bid, si, ms, cited))
        if not cand_groups:
            continue
        try:
            doc = corpus.paper_json(p)
        except (OSError, ValueError):
            counts["paper_json_unreadable"] += 1
            continue
        blocks = {b.get("id"): b for b in doc.get("blocks") or [] if isinstance(b, dict)}
        for bid, si, ms, cited in sorted(cand_groups, key=lambda x: (x[0], x[1])):
            counts["sentences"] += 1
            if len(cited) != 1:
                counts["rejected_multi_cited"] += 1
                continue
            q = next(iter(cited))
            if q not in papers or not papers[q]["eligible"]:
                counts["rejected_cited_not_eligible"] += 1
                continue
            if len(indeg[q]) > MAX_IN_DEGREE:
                counts["rejected_hub"] += 1
                continue
            md = (blocks.get(bid) or {}).get("md") or ""
            spans = sentence_spans(md)
            if not 0 <= si < len(spans):
                counts["rejected_no_sentence"] += 1
                continue
            a, b = spans[si]
            sent = md[a:b]
            n_markers = max(len({m.get("ordinal") for m in ms}), _marker_items(sent))
            if n_markers >= MAX_MARKERS:
                counts["rejected_list"] += 1
                continue
            rel = [(m["char_start"] - a, m["char_end"] - a) for m in ms
                   if isinstance(m.get("char_start"), int) and isinstance(m.get("char_end"), int)]
            ent = next((ents[m["ordinal"]] for m in ms if (ents.get(m.get("ordinal")) or {}).get("paper_id") == q), {})
            raw = clean_sentence(sent, rel, ent.get("authors_head"))
            meta_sn = surname(papers[q].get("authors") or [])
            if meta_sn and meta_sn != (ent.get("authors_head") or "").lower():
                raw = clean_sentence(raw, [], meta_sn)
            if len(words(raw)) < MIN_WORDS:
                counts["rejected_short"] += 1
                continue
            if title_leak(raw, papers[q]["title"]):
                counts["rejected_title_in_sentence"] += 1
                continue
            counts["kept"] += 1
            out.append({"key": f"{p}|{bid}|{si}", "citing": p, "cited": q, "block_id": bid, "sentence_index": si,
                        "raw": raw, "n_markers": n_markers, "in_degree": len(indeg[q]),
                        "ordinal": ent.get("ordinal"), "category": category_of(papers[p]),
                        "sentence_sha256": hashlib.sha256(sent.encode("utf-8")).hexdigest()})
    return out, dict(sorted(counts.items()))


def _feedback(prev, reason) -> str:
    if not reason:
        return ""
    return f"\nYour previous answer was rejected.\nPrevious answer: {prev}\nReason: {reason}\nWrite a new one.\n"


def decide_rewrite(title_of):
    def decide(asker, cand):
        prev = reason = None
        for _ in range(2):
            q, why = asker.query(fill(PROMPT, sentence=cand["raw"], feedback=_feedback(prev, reason)))
            if q is None:
                return {"outcome": "dropped", "why": why}
            if not 6 <= len(words(q)) <= 40:
                prev, reason = q, f"the question has {len(words(q))} words; it must have 6 to 40"
                continue
            if title_leak(q, title_of(cand["cited"])):
                prev, reason = q, "the question contains the title of the cited paper; describe it instead"
                continue
            return {"outcome": "accepted", "rewritten": q}
        return {"outcome": "dropped", "why": "title" if "title" in (reason or "") else "length"}
    return decide


def build(corpus, seed, size: int = 400, *, log=None, profile: str = "", pool=None, model: str = "",
          batch: int = 16) -> tuple[list[dict], dict]:
    """``(records, stats)``: QS-C in order (G-a = its first 40). Rewrites are taken from ``log``
    (a ``DecisionLog``) or asked through ``pool``."""
    cands, counts = candidates(corpus)
    order = stratified(cands, seed, SET, group=lambda c: c["category"], key=lambda c: c["key"])
    chosen = cap_per(order, lambda c: [c["citing"], "cited:" + c["cited"]], PER_PAPER)[:size]
    stats = {"candidates": counts, "selected": len(chosen), "rewritten": 0, "rewrite_dropped": defaultdict(int)}
    if log is not None:
        def dkey(c):
            return f"{SET}|{c['key']}|{input_digest(c['raw'])}"

        need = [c for c in chosen if log.get(dkey(c), profile) is None]
        if need:
            if pool is None:
                from .sets_llm import NoModel
                raise NoModel(f"{len(need)} citation rewrites are missing and no model endpoint was given")
            pool.run(need, decide_rewrite(lambda pid: corpus.papers[pid]["title"]),
                     lambda c, d: log.put({**d, "key": dkey(c), "profile": profile, "model": model}))
    out = []
    for i, c in enumerate(chosen, 1):
        dec = log.get(f"{SET}|{c['key']}|{input_digest(c['raw'])}", profile) if log is not None else None
        variants, vo = {}, {}
        if dec and dec.get("outcome") == "accepted":
            variants["rewritten"] = dec["rewritten"]
            vo["rewritten"] = "llm"
            stats["rewritten"] += 1
        elif dec:
            stats["rewrite_dropped"][dec.get("why") or "?"] += 1
        src = {"family": "citation", "paper_id": c["citing"], "paper_ids": [c["citing"]], "citing_paper_id": c["citing"],
               "cited_paper_id": c["cited"], "block_id": c["block_id"], "sentence_index": c["sentence_index"],
               "ordinal": c["ordinal"], "sentence_sha256": c["sentence_sha256"], "n_markers": c["n_markers"],
               "cited_in_degree": c["in_degree"], "category": c["category"]}
        if variants:
            src["model"] = (dec or {}).get("model") or model
        out.append(make_record(qid=f"qsc-{i:04d}", set_=SET, type_="T6", target="paper", query=c["raw"],
                               origin="citation", source=src, paper_ids=[c["cited"]], variants=variants,
                               variant_origin=vo,
                               exclude={"paper_ids": [c["citing"]], "citing_paper_ids": [c["citing"]]}))
    stats["rewrite_dropped"] = dict(stats["rewrite_dropped"])
    return out, stats
