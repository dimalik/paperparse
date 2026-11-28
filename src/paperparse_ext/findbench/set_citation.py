"""QS-C and G-a, citation-derived paper-finding queries ([D85] §9.2, §9.3 rule 4; [AR §7]).

Candidates come from the ``refs/`` shard lines: every sentence (``block_id``, ``sentence_index`` by
``corpus.chunker.split_sentences``) of an eligible citing paper that has a mention of an in-corpus
entry. A sentence is kept when

- it cites exactly one in-corpus paper (other than the citing paper itself), and that paper is
  eligible;
- it is not part of a list: fewer than ``MAX_MARKERS`` (4) citation items in the sentence (mapped
  mentions of any entry, or numbers inside ``[…]`` markers, whichever is larger);
- the cited paper is not a hub: cited by at most ``MAX_IN_DEGREE`` (200) corpus papers;
- after cleaning (below) at least ``MIN_WORDS`` (12) words are left and the cleaned sentence holds
  neither the cited title nor any removed surname.

Cleaning (``clean_sentence``): the mapped mention spans (merged when they overlap or repeat), Markdown
emphasis, any other ``[n]`` marker or parenthesis holding a year, every author surname of every entry
cited in the sentence (``author_surnames``: the author part of the raw reference before its title,
plus the arXiv authors of the cited paper) with a following ``et al.`` / possessive, and what is left
of an author list (empty or connector-only brackets, dangling ``and`` / ``&`` / commas).

``raw`` = the cleaned sentence (``origin: citation``). The local model then (one decision per
candidate, logged): writes variant ``rewritten`` from the cleaned sentence alone (6–40 words; no title
of the cited paper, no removed surname; one retry with the reason), judges from the cited paper's
title and abstract whether that paper satisfies the rewritten question (``no`` → the variant is left
out and counted), and gives the same judgement for the raw sentence (``source.raw_answerable``,
reported, never a drop). ``gold.paper_ids`` = the cited paper; ``exclude.paper_ids`` =
``exclude.citing_paper_ids`` = the citing paper. qid = hash of (citing, block, sentence, cited).

Order: candidates stratified by the citing paper's primary arXiv category (seeded), at most
``PER_PAPER`` per citing paper and per cited paper; QS-C = the first ``size``; G-a = the first 40 of
QS-C (``gold_core``). Logged decisions are re-validated at assembly with the current filters.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from .sets_common import (PER_PAPER, cap_per, category_of, ease, make_qid, make_record, stratified, title_leak,
                          words)
from .sets_llm import fill, input_digest

__all__ = ["build", "candidates", "clean_sentence", "sentence_spans", "author_surnames", "merge_spans", "SET",
           "PROMPT", "PROMPTS", "MAX_MARKERS", "MAX_IN_DEGREE", "MIN_WORDS", "check_rewrite"]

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
ANSWER_PROMPT = """A researcher searches a library of papers with this request:

{query}

Candidate paper:
Title: {title}
Abstract: {abstract}

Is this paper a good answer to the request, i.e. what the researcher is looking for?
Answer with JSON only: {"answers": true} or {"answers": false}.
"""
PROMPTS = {"citation_rewrite.txt": PROMPT, "citation_answerable.txt": ANSWER_PROMPT}
ABSTRACT_CHARS = 2000

_SENT_RE = re.compile(r"(?<=[.!?])\s+")  # = corpus.chunker._SENT_RE (split_sentences)
_NUM_MARKER = re.compile(r"\[(\d{1,4}(?:\s*[,;–—-]\s*\d{1,4})*)\]")
_YEAR_PAREN = re.compile(r"\((?:[^()]*?)\b(?:19|20)\d\d[a-z]?\b(?:[^()]*?)\)")
_SPACE_PUNCT = re.compile(r"\s+([,.;:!?)])")
_NAME = re.compile(r"\b[A-ZÀ-Þ][A-Za-zÀ-ÿ'’\-]+")
_NOT_NAMES = {"And", "Et", "Al", "In", "The", "Proc", "Proceedings", "Vol", "Eds", "Ed", "Jr", "Sr", "Van", "Von",
              "De", "Der", "Den", "Di", "Da", "Del", "Du", "Le", "La"}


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


def merge_spans(spans) -> list[tuple[int, int]]:
    """Sorted, with overlapping, touching or repeated spans merged."""
    out: list = []
    for a, b in sorted((int(a), int(b)) for a, b in spans if b > a):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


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


def author_surnames(ref_text: str, title_span=None, meta_authors=(), authors_head: str | None = None) -> list[str]:
    """Surnames of a reference's author part (the raw text before its title) plus ``authors_head`` and
    those of ``meta_authors`` (``"First Last"`` names). Without a title span the raw text is not read
    (no reliable author part): only ``authors_head`` and ``meta_authors``."""
    names = [authors_head] if authors_head else []
    t = ref_text or ""
    if title_span and isinstance(title_span, (list, tuple)) and title_span[0] > 0:
        seg = re.sub(r"^\s*\[[^\]]*\]\s*", "", t[:title_span[0]])
        names += [w for w in _NAME.findall(seg) if w not in _NOT_NAMES and not re.fullmatch(r"[A-Z]\.?", w)
                  and not (w.isupper() and len(w) > 1 and w.upper() in {"AND", "ET", "AL", "IN", "THE"})]
    for a in meta_authors or ():
        parts = str(a).replace(",", " ").split()
        if parts:
            names.append(parts[-1])
    out: dict = {}
    for n in names:
        n = (n or "").strip("'’-")
        if len(n) >= 2:
            out.setdefault(n.lower(), n[:1].upper() + n[1:] if n.islower() else n)
    return list(out.values())


_S = "\x01"  # a removal sentinel (index_text uses \x00 for its own stash)
_CONN = r"(?:\s|,|;|&|\band\b)"
_RUN = re.compile(_S + r"(?:" + _CONN + r"*" + _S + r")*")
_SUP = re.compile(r"<sup>.*?</sup>|\^\{[^}]*\}", re.I | re.S)
_EMPTY_S = re.compile(r"[\(\[]\s*(?:(?:and|&|et|al\.?|[,;:.]|e\.g\.,?|see|cf\.)\s*)*" + _S +
                      r"\s*(?:(?:and|&|et|al\.?|[,;:.])\s*)*[\)\]]", re.I)


def clean_sentence(sentence: str, spans, surname=None) -> str:
    """The sentence without the marker spans (offsets relative to the sentence; merged first),
    ``<sup>…</sup>`` superscripts, Markdown emphasis, other numeric markers / year parentheses and the
    surnames (one or a list) with ``et al.`` / possessive. Every removal leaves a sentinel; connectors
    (``,`` ``;`` ``and`` ``&``) are collapsed only between sentinels, a bracket holding nothing but a
    sentinel and connectors goes, and a comma right after a removal that follows a word goes — ordinary
    ", and" prose elsewhere stays as written."""
    from ..corpus.chunker import index_text
    names = [surname] if isinstance(surname, str) else list(surname or [])
    s = sentence
    for a, b in reversed(merge_spans(spans)):
        a, b = max(0, a), min(len(s), b)
        if a < b:
            s = s[:a] + f" {_S} " + s[b:]
    s = _SUP.sub(f" {_S} ", s)
    s = index_text(s)  # Markdown emphasis (a run-in ``**Heading**``) removed, maths kept
    s = _NUM_MARKER.sub(f" {_S} ", s)
    s = _YEAR_PAREN.sub(f" {_S} ", s)
    for n in sorted({x for x in names if x}, key=len, reverse=True):
        tail = r"(?:\s+et\s+al\.?)?(?:'s|’s)?"
        if len(n) >= 3:
            s = re.sub(r"(?i)\b" + re.escape(n) + r"\b" + tail, f" {_S} ", s)
        else:  # a short surname ("He", "Li") only as a citation: before et al. / and / & / 's
            s = re.sub(r"\b" + re.escape(n) + r"\b(?=\s+(?:et\s+al|and\b|&)|['’]s)" + tail, f" {_S} ", s)
    s = re.sub(r"\bet\s+al\.?(?:'s|’s)?", f" {_S} ", s)
    for _ in range(3):
        s = _RUN.sub(_S, s)
        s = _EMPTY_S.sub(f" {_S} ", s)
    s = re.sub(r"(?<=[A-Za-z0-9])\s*" + _S + r"\s*[,;]", f" {_S}", s)  # "shown by <removed>, bidirectional"
    s = re.sub(r"^\s*" + _S + r"\s*(?:(?:,|;|and|&)\s*)*", "", s)  # nothing left before the first words
    s = s.replace(_S, " ")
    s = _SPACE_PUNCT.sub(r"\1", " ".join(s.split()))
    return s.strip()


def _name_in(text: str, names) -> str | None:
    for n in names:
        if len(n) >= 3 and re.search(r"(?i)\b" + re.escape(n) + r"\b", text):
            return n
    return None


def candidates(corpus) -> tuple[list[dict], dict]:
    """``(candidates, counts)``; a candidate is ``{key, citing, cited, block_id, sentence_index, raw,
    surnames, n_markers, in_degree, ordinal, category, block_ids}`` (see the module notes)."""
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
        refs = [r for r in doc.get("references") or [] if isinstance(r, dict)]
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
            names: list = []
            for o in sorted({m.get("ordinal") for m in ms if isinstance(m.get("ordinal"), int)}):
                e = ents.get(o) or {}
                raw_ref = (refs[o].get("text") or "") if 0 <= o < len(refs) else ""
                names += author_surnames(raw_ref, e.get("title_span"),
                                         papers[q]["authors"] if e.get("paper_id") == q else (),
                                         str(e["authors_head"]) if e.get("authors_head") else None)
            names = list(dict.fromkeys(n for n in names if n))
            ent = next((ents[m["ordinal"]] for m in ms if (ents.get(m.get("ordinal")) or {}).get("paper_id") == q), {})
            raw = clean_sentence(sent, rel, names)
            if len(words(raw)) < MIN_WORDS:
                counts["rejected_short"] += 1
                continue
            if title_leak(raw, papers[q]["title"]):
                counts["rejected_title_in_sentence"] += 1
                continue
            if _name_in(raw, names):
                counts["rejected_author_left"] += 1
                continue
            counts["kept"] += 1
            out.append({"key": f"{p}|{bid}|{si}", "citing": p, "cited": q, "block_id": bid, "sentence_index": si,
                        "raw": raw, "surnames": names, "n_markers": n_markers, "in_degree": len(indeg[q]),
                        "ordinal": ent.get("ordinal"), "category": category_of(papers[p]),
                        "sentence_sha256": hashlib.sha256(sent.encode("utf-8")).hexdigest()})
    return out, dict(sorted(counts.items()))


def _feedback(prev, reason) -> str:
    if not reason:
        return ""
    return f"\nYour previous answer was rejected.\nPrevious answer: {prev}\nReason: {reason}\nWrite a new one.\n"


def check_rewrite(q: str, title: str, names) -> str | None:
    n = len(words(q))
    if not 6 <= n <= 40:
        return f"the question has {n} words; it must have 6 to 40"
    if title_leak(q, title):
        return "the question contains the title of the cited paper; describe it instead"
    who = _name_in(q, names)
    if who:
        return f"the question names an author ({who}); never name authors"
    return None


def decide_rewrite(paper_of):
    def decide(asker, cand):
        p = paper_of(cand["cited"])
        ans_args = {"title": p["title"], "abstract": (p["abstract"] or "")[:ABSTRACT_CHARS]}
        raw_ok, why_raw = asker.yes(fill(ANSWER_PROMPT, query=cand["raw"], **ans_args))
        out = {"raw_answerable": raw_ok}
        prev = reason = None
        q = None
        for _ in range(2):
            got, why = asker.query(fill(PROMPT, sentence=cand["raw"], feedback=_feedback(prev, reason)))
            if got is None:
                return {**out, "outcome": "dropped", "why": why}
            reason = check_rewrite(got, p["title"], cand["surnames"])
            if reason is None:
                q = got
                break
            prev = got
        if q is None:
            return {**out, "outcome": "dropped",
                    "why": "title" if "title" in reason else ("author" if "author" in reason else "length")}
        ok, why = asker.yes(fill(ANSWER_PROMPT, query=q, **ans_args))
        if ok is None:
            return {**out, "outcome": "dropped", "why": why}
        if not ok:
            return {**out, "outcome": "dropped", "why": "not_answerable", "rewritten": q}
        return {**out, "outcome": "accepted", "rewritten": q}
    return decide


def build(corpus, seed, size: int = 400, *, log=None, profile: str = "", pool=None, model: str = "",
          batch: int = 16) -> tuple[list[dict], dict]:
    """``(records, stats)``: QS-C in order (G-a = its first 40). Decisions are taken from ``log``
    (a ``DecisionLog``) or asked through ``pool``."""
    cands, counts = candidates(corpus)
    order = stratified(cands, seed, SET, group=lambda c: c["category"], key=lambda c: c["key"])
    chosen = cap_per(order, lambda c: [c["citing"], "cited:" + c["cited"]], PER_PAPER)[:size]
    stats = {"candidates": counts, "selected": len(chosen), "rewritten": 0, "rewrite_dropped": defaultdict(int),
             "raw_answerable": defaultdict(int), "revalidated_drops": defaultdict(int)}

    def dkey(c):
        p = corpus.papers[c["cited"]]
        return f"{SET}|{c['key']}|{input_digest(c['raw'], c['surnames'], p['title'], p['abstract'])}"

    if log is not None:
        need = [c for c in chosen if log.get(dkey(c), profile) is None]
        if need:
            if pool is None:
                from .sets_llm import NoModel
                raise NoModel(f"{len(need)} citation decisions are missing and no model endpoint was given")
            pool.run(need, decide_rewrite(lambda pid: corpus.papers[pid]),
                     lambda c, d: log.put({**d, "key": dkey(c), "profile": profile}))
    out = []
    for c in chosen:
        p = corpus.papers[c["cited"]]
        dec = log.get(dkey(c), profile) if log is not None else None
        variants, vo = {}, {}
        if dec and dec.get("outcome") == "accepted":
            why = check_rewrite(dec["rewritten"], p["title"], c["surnames"])  # re-validated (FILTER_FORMAT)
            if why is None:
                variants["rewritten"] = dec["rewritten"]
                vo["rewritten"] = "llm"
                stats["rewritten"] += 1
            else:
                stats["revalidated_drops"]["rewritten"] += 1
        elif dec:
            stats["rewrite_dropped"][dec.get("why") or "?"] += 1
        if dec:
            stats["raw_answerable"][str(dec.get("raw_answerable")).lower()] += 1
        gold_text = f"{p['title']}\n{p['abstract']}"
        e = ease(c["raw"], gold_text, p["title"])
        if variants:
            e["variants"] = {"rewritten": ease(variants["rewritten"], gold_text, p["title"])}
        src = {"family": "citation", "paper_id": c["citing"], "paper_ids": [c["citing"]], "citing_paper_id": c["citing"],
               "cited_paper_id": c["cited"], "block_id": c["block_id"], "sentence_index": c["sentence_index"],
               "ordinal": c["ordinal"], "sentence_sha256": c["sentence_sha256"], "n_markers": c["n_markers"],
               "cited_in_degree": c["in_degree"], "category": c["category"],
               "raw_answerable": (dec or {}).get("raw_answerable")}
        if dec:
            src["model"] = dec.get("model") or model
        out.append(make_record(qid=make_qid("qsc", c["citing"], c["block_id"], c["sentence_index"], c["cited"]),
                               set_=SET, type_="T6", target="paper", query=c["raw"], origin="citation", source=src,
                               paper_ids=[c["cited"]], variants=variants, variant_origin=vo, ease_=e,
                               exclude={"paper_ids": [c["citing"]], "citing_paper_ids": [c["citing"]]}))
    for k in ("rewrite_dropped", "raw_answerable", "revalidated_drops"):
        stats[k] = dict(sorted(stats[k].items()))
    return out, stats
