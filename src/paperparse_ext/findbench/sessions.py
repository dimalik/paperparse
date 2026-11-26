"""T8 long-context queries (design §5.4): a simulated session per seed and its three query variants.

For each seed query (10 T3, 6 T2, 5 T4, 5 T5, 4 T6, seeded order), local Qwen writes a 600-1 000
word User/Assistant session with two distractor topics taken from the abstracts of two other
corpus papers. A session that is off length, not in turns, or that contains any 8-word sequence
of the seed's source text is regenerated once with the reason, then the seed is skipped.
Variants: ``raw_tail`` (last 2 000 characters), ``distilled_qwen`` (one need sentence from a
second call that sees only the session; also the record's ``query``) and ``oracle`` (the seed's
query). Gold is copied from the seed.
"""

from __future__ import annotations

import json
import random
import re

from .generate import (ABSTRACT_CHARS, PER_PAPER, QUERY_SCHEMA, SESSION_SCHEMA, T8_SEEDS, TEXT_CHARS,
                       check_query, ngrams, overlap)

__all__ = ["session_problem", "run_t8", "RAW_TAIL_CHARS", "SESSION_WORDS"]

RAW_TAIL_CHARS = 2000
SESSION_WORDS = (600, 1000)
_TURN = re.compile(r"(?m)^\s*\**(User|Assistant)\**\s*:")


def session_problem(session: str, source: str) -> tuple[str | None, str | None]:
    """(filter name, reason) of the first failed check, or (None, None)."""
    n = len(session.split())
    lo, hi = SESSION_WORDS
    if not lo <= n <= hi:
        return "session_length", f"the session has {n} words; it must have {lo} to {hi} words"
    turns = _TURN.findall(session)
    if len(turns) < 4 or turns[0] != "User" or turns[-1] != "User" or "Assistant" not in turns:
        return "session_format", ("the session must alternate 'User:' and 'Assistant:' turns, each on a new "
                                  "line, start with User and end with a short User request")
    if ngrams(session) & ngrams(source):
        return "session_quote", "the session copies a sequence of 8 or more words from the background text"
    return None, None


def _seed_source(gen, seed_q: dict, abstracts: dict) -> str:
    if seed_q["type"] == "T6":
        return abstracts.get(seed_q["gold"]["paper_ids"][0], "")
    chunks = [gen.store.get_chunk(c) for c in seed_q["gold"]["chunk_ids"]]
    return "\n\n".join(c["body"] or "" for c in chunks if c)


def _one(gen, seed_q: dict, abstracts: dict) -> dict | str:
    """The T8 record for ``seed_q``, or the name of the filter that rejected it."""
    t = "T8"
    pid = seed_q["gold"]["paper_ids"][0]
    src = gen.store.get_chunk(seed_q["source"]["chunk_id"])
    source_text = _seed_source(gen, seed_q, abstracts)
    others = sorted(p for p in abstracts if p != pid)
    a, b = random.Random(f"{gen.seed}:T8:{seed_q['qid']}").sample(others, 2)
    reason = None
    session = why = None
    for attempt in range(2):
        out = gen._ask(t, "t8_session.txt", SESSION_SCHEMA, 3000, seed_query=seed_q["query"],
                       source=source_text[:TEXT_CHARS], abstract_a=abstracts[a][:ABSTRACT_CHARS],
                       abstract_b=abstracts[b][:ABSTRACT_CHARS], feedback=gen._feedback(None, reason))
        if attempt:
            gen._tstats(t)["regenerated"] += 1
        s = str(out["session"]).strip()
        why, reason = session_problem(s, source_text)
        if why is None:
            session = s
            break
    if session is None:
        return why or "session"
    prev = reason = None
    query = None
    for attempt in range(2):
        out = gen._ask(t, "t8_distill.txt", QUERY_SCHEMA, 200, session=session, feedback=gen._feedback(prev, reason))
        q = " ".join(str(out["query"]).split())
        reason = check_query(t, q)
        if reason is None:
            query = q
            break
        prev = q
    if query is None:
        return "deterministic"
    qid = gen._next_qid(t)
    rel = f"sessions/{qid}.md"
    (gen.out / rel).write_text(session + "\n", encoding="utf-8")
    source = gen._source(src, "t8_session.txt")
    source.update({"distill_prompt": "t8_distill.txt", "distill_prompt_sha256": gen.prompts["t8_distill.txt"][1],
                   "distractor_paper_ids": [a, b]})
    return {"qid": qid, "type": t, "target": seed_q["target"], "aspect": seed_q["aspect"], "query": query,
            "variants": {"raw_tail": session[-RAW_TAIL_CHARS:], "distilled_qwen": query, "oracle": seed_q["query"]},
            "paired_qid": None, "seed_qid": seed_q["qid"], "gold": json.loads(json.dumps(seed_q["gold"])),
            "source": source, "overlap": round(overlap(query, source_text), 4), "status": "auto",
            "session_path": rel}


def run_t8(gen) -> None:
    t = "T8"
    st = gen._tstats(t)
    t0 = gen.clock()
    (gen.out / "sessions").mkdir(parents=True, exist_ok=True)
    done = gen._done_keys(t)
    per = gen._counts_by_paper(t)
    abstracts = {pid: p["abstract"] for pid, p in gen.corpus["papers"].items() if (p.get("abstract") or "").strip()}
    seed_types = [k for k in T8_SEEDS if k in gen.t8_seeds] + sorted(k for k in gen.t8_seeds if k not in T8_SEEDS)
    queues = {}
    for k in seed_types:
        pool = sorted((r for r in gen._of(k) if r["status"] != "dropped"), key=lambda r: r["qid"])
        random.Random(f"{gen.seed}:T8:{k}").shuffle(pool)
        queues[k] = pool
    st["eligible"] = sum(len(v) for v in queues.values())
    counts = {k: sum(1 for r in gen._of(t) if r["seed_qid"].split("-")[0].upper() == k) for k in seed_types}
    try:
        for k in seed_types:
            for seed_q in queues[k]:
                if counts[k] >= gen.t8_seeds[k] or len(gen._of(t)) >= gen.targets[t]:
                    break
                pid = seed_q["gold"]["paper_ids"][0]
                if seed_q["qid"] in done or per.get(pid, 0) >= PER_PAPER:
                    continue
                st["candidates_tried"] += 1
                try:
                    rec = _one(gen, seed_q, abstracts)
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    gen.log(f"T8 {seed_q['qid']}: {type(e).__name__}: {e}")
                    gen._drop(t, seed_q["qid"], "error")
                    continue
                if isinstance(rec, str):
                    gen._drop(t, seed_q["qid"], rec)
                    continue
                gen._append(rec)
                per[pid] = per.get(pid, 0) + 1
                counts[k] += 1
                gen.log(f"{rec['qid']} <- {seed_q['qid']}: {rec['query']}")
    finally:
        st["wall_s"] = round(st["wall_s"] + gen.clock() - t0, 1)
        st["produced"] = len(gen._of(t))
        st["shortfall"] = max(0, gen.targets[t] - st["produced"])
        st["seeds"] = counts
        st["seed_shortfall"] = {k: max(0, gen.t8_seeds[k] - counts[k]) for k in seed_types}
        gen._save_stats()
