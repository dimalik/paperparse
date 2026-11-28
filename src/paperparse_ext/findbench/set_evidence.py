"""QS-Q and G-c, evidence questions from QASPER / QASA ([D85] §9.2).

Papers are matched by arXiv id (``lit.ids.norm_arxiv``, versions ignored) to eligible index papers.
Each evidence paragraph is mapped to the index record with the highest token F1
(``index.textmatch.abstract_f1``: folded word tokens as multisets) over the paper's units: every
paragraph of a ``passage`` record (its body split at blank lines) and the whole body; evidence that
names a float (QASPER's ``FLOAT SELECTED:`` prefix, or text starting with ``Table n`` / ``Figure n``)
is compared with the captions of the paper's ``table`` / ``figure`` records instead. A mapping is kept
when F1 ≥ ``MIN_F1`` (0.8). A question keeps its mapped records as ``gold.chunk_ids`` (the paper as
``gold.paper_ids``); a question without evidence (unanswerable) or without any mapped evidence is
dropped and counted. ``type: T2``, ``target: passage`` (``table`` / ``figure`` when only floats map),
``origin: human``; qids are stable hashes of the published question id; at most ``PER_PAPER`` (3)
questions per paper (seeded); ``gold.block_ids`` = the mapped records' blocks; ``ease`` against the
mapped records. A question that leans on "the paper" ("what dataset do they use?",
``context_dependent``) carries ``scopes: ["in_paper"]`` (the runner's in-paper variant only; G-c
uses it there), the others ``["in_paper", "corpus_wide"]``.

Negative probe (advisory, C-175): the evidence of the next matched paper (sorted) mapped against this
paper's units; the share that reaches ``MIN_F1`` is ``false_map_rate``.
"""

from __future__ import annotations

import re
from collections import Counter

from .sets_common import PER_PAPER, arxiv_key, ease, hkey, make_record, title_leak

__all__ = ["build", "units", "map_evidence", "MIN_F1", "caption_of", "context_dependent"]

MIN_F1 = 0.8
_FLOAT = re.compile(r"^\s*FLOAT SELECTED:\s*", re.I)
_FLOAT_LABEL = re.compile(r"^\s*(?:\*\*)?(Table|Tab\.|Figure|Fig\.)\s*\d", re.I)


_DEICTIC = re.compile(r"\b(?:they|their|them|the authors?|this (?:paper|work|study|article|model|method|approach|"
                      r"dataset|system|task)|the (?:proposed|presented|introduced) \w+|our|we|in this)\b", re.I)


def context_dependent(question: str) -> bool:
    """A question that leans on "the paper" (QASPER questions were written from title and abstract:
    "what dataset do they use?"): only meaningful inside its paper (``scopes: ["in_paper"]``)."""
    return bool(_DEICTIC.search(question or ""))


def caption_of(rec: dict) -> str:
    body = rec.get("body") or ""
    if rec.get("kind") == "figure":
        return body.split("\n", 1)[0].strip() if len(rec.get("block_ids") or []) >= 2 else ""
    head = body.split("\n\n", 1)[0].strip()
    return "" if head.startswith("|") or head.lower().startswith("<table") else head


def units(chunks: list[dict]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(text units, float captions)`` as ``(chunk_id, text)``."""
    text, floats = [], []
    for c in chunks:
        if c["kind"] == "passage":
            body = c.get("body") or ""
            for para in [p for p in body.split("\n\n") if p.strip()]:
                text.append((c["chunk_id"], para))
            if "\n\n" in body.strip():
                text.append((c["chunk_id"], body))
        elif c["kind"] in ("table", "figure"):
            cap = caption_of(c)
            if cap:
                floats.append((c["chunk_id"], cap))
    return text, floats


def map_evidence(ev: str, text_units, float_units) -> tuple[str | None, float]:
    from ..index.textmatch import abstract_f1
    is_float = bool(_FLOAT.match(ev)) or bool(_FLOAT_LABEL.match(ev))
    e = _FLOAT.sub("", ev)
    pool = float_units if is_float else text_units
    best, best_f1 = None, 0.0
    for cid, t in pool:
        f = abstract_f1(e, t)
        if f > best_f1:
            best, best_f1 = cid, f
    return (best, best_f1) if best_f1 >= MIN_F1 else (None, best_f1)


def build(corpus, sources: dict[str, list[dict] | None]) -> tuple[list[dict], dict]:
    """``sources = {"qasper": rows | None, "qasa": rows | None}`` → ``(QS-Q records, stats)``."""
    stats: dict = {}
    matched: dict = {}
    for name in sorted(sources):
        rows = sources[name]
        if rows is None:
            stats[name] = {"present": False}
            continue
        c = Counter()
        for r in rows:
            aid = arxiv_key(r.get("arxiv_id"))
            pid = corpus.by_arxiv.get(aid) if aid else None
            if pid is None:
                c["paper_not_in_corpus"] += 1
                continue
            if not corpus.papers[pid]["eligible"]:
                c["paper_not_eligible"] += 1
                continue
            matched.setdefault(pid, []).append((name, r))
        stats[name] = {"present": True, "questions": len(rows), "papers": len({arxiv_key(r.get('arxiv_id'))
                                                                                  for r in rows}), **c}
    loaded = corpus.load(sorted(matched))
    unit_of = {pid: units((loaded.get(pid) or {}).get("chunks") or []) for pid in matched}
    kind_of = {c["chunk_id"]: c for pid in matched for c in (loaded.get(pid) or {}).get("chunks") or []}
    out = []
    for pid in sorted(matched):
        kept_here = 0
        for name, r in sorted(matched[pid], key=lambda x: hkey(x[0], x[1]["question_id"])):
            st = stats[name]
            if not r["evidence"]:
                st["dropped_no_evidence"] = st.get("dropped_no_evidence", 0) + 1
                continue
            got, f1s = [], []
            for ev in r["evidence"]:
                cid, f = map_evidence(ev, *unit_of[pid])
                f1s.append(round(f, 4))
                if cid and cid not in got:
                    got.append(cid)
            if not got:
                st["dropped_unmapped"] = st.get("dropped_unmapped", 0) + 1
                continue
            if title_leak(r["question"], corpus.papers[pid]["title"]):
                st["dropped_title_in_query"] = st.get("dropped_title_in_query", 0) + 1
                continue
            if kept_here >= PER_PAPER:
                st["dropped_paper_cap"] = st.get("dropped_paper_cap", 0) + 1
                continue
            kept_here += 1
            kinds = {kind_of[c]["kind"] for c in got}
            target = "passage" if "passage" in kinds else sorted(kinds)[0]
            secs = [[pid, kind_of[c]["section_id"]] for c in got if kind_of[c].get("section_id")]
            out.append(make_record(
                qid=f"qsq-{hkey(name, r['question_id'])[:12]}", set_="qs-q", type_="T2", target=target,
                query=r["question"], origin="human",
                source={"family": name, "paper_id": pid, "arxiv_id": corpus.papers[pid]["arxiv_id"],
                        "question_id": r["question_id"], "n_evidence": len(r["evidence"]), "n_mapped": len(got),
                        "evidence_f1": f1s, "context_dependent": context_dependent(r["question"])},
                paper_ids=[pid], chunk_ids=got, sections=list(dict.fromkeys(map(tuple, secs))),
                block_ids=[b for c in got for b in (kind_of[c].get("block_ids") or [])],
                ease_=ease(r["question"], "\n\n".join(kind_of[c].get("body") or "" for c in got),
                           corpus.papers[pid]["title"]),
                scopes=["in_paper"] if context_dependent(r["question"]) else ["in_paper", "corpus_wide"]))
            st["kept"] = st.get("kept", 0) + 1
    # negative probe: another paper's evidence must not map here
    pids = sorted(matched)
    tried = false = 0
    for i, pid in enumerate(pids if len(pids) > 1 else []):
        other = pids[(i + 1) % len(pids)]
        for _, r in matched[other][:5]:
            for ev in r["evidence"][:3]:
                tried += 1
                false += map_evidence(ev, *unit_of[pid])[0] is not None
    stats["negative_probe"] = {"tried": tried, "false_maps": false,
                               "false_map_rate": round(false / tried, 4) if tried else None}
    out.sort(key=lambda q: q["qid"])
    return out, stats
