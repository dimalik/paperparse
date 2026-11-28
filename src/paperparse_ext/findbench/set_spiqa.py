"""QS-S, figure / table questions from SPIQA test-A ([D85] §9.2).

SPIQA papers are matched by arXiv id to eligible index papers; the figure or table a question refers
to is mapped by caption to the paper's ``figure`` / ``table`` record (``evidence.caption_of``) with
``index.textmatch.title_sim`` (SequenceMatcher ratio of the folded texts) ≥ ``MIN_RATIO`` (0.85). Precision
first: the best record must be unique (a second record within 0.01 → ``ambiguous``) and of the kind
SPIQA names (else ``kind_mismatch``); every drop is counted. ``type: T4``, ``target: figure | table``,
``origin: human``; qids are stable hashes of the SPIQA question key; at most ``PER_PAPER`` (3) per
paper (seeded); ``gold.block_ids`` and ``ease`` from the mapped record.

Negative probe (advisory): the captions of the next matched paper against this paper's records.
"""

from __future__ import annotations

from collections import Counter

from .set_evidence import caption_of
from .sets_common import PER_PAPER, arxiv_key, ease, hkey, make_record, title_leak

__all__ = ["build", "match_caption", "MIN_RATIO"]

MIN_RATIO = 0.85


def match_caption(caption: str, recs: list[dict]) -> tuple[dict | None, str]:
    from ..index.textmatch import title_sim
    scored = sorted(((title_sim(caption, caption_of(r)), r["chunk_id"], r) for r in recs if caption_of(r)),
                    key=lambda x: (-x[0], x[1]))
    if not scored or scored[0][0] < MIN_RATIO:
        return None, "no_caption_match"
    if len(scored) > 1 and scored[1][0] >= scored[0][0] - 0.01:
        return None, "ambiguous"
    return scored[0][2], "ok"


def build(corpus, rows: list[dict] | None) -> tuple[list[dict], dict]:
    if rows is None:
        return [], {"present": False}
    c = Counter()
    by_pid: dict = {}
    for r in rows:
        aid = arxiv_key(r.get("arxiv_id"))
        pid = corpus.by_arxiv.get(aid) if aid else None
        if pid is None:
            c["paper_not_in_corpus"] += 1
        elif not corpus.papers[pid]["eligible"]:
            c["paper_not_eligible"] += 1
        else:
            by_pid.setdefault(pid, []).append(r)
    loaded = corpus.load(sorted(by_pid))
    recs = {pid: [x for x in (loaded.get(pid) or {}).get("chunks") or [] if x["kind"] in ("figure", "table")]
            for pid in by_pid}
    out = []
    for pid in sorted(by_pid):
        kept_here = 0
        for r in sorted(by_pid[pid], key=lambda x: hkey("spiqa", x["question_id"])):
            rec, why = match_caption(r["caption"], recs[pid])
            if rec is None:
                c[f"dropped_{why}"] += 1
                continue
            if rec["kind"] != r["content_type"]:
                c["dropped_kind_mismatch"] += 1
                continue
            if title_leak(r["question"], corpus.papers[pid]["title"]):
                c["dropped_title_in_query"] += 1
                continue
            if kept_here >= PER_PAPER:
                c["dropped_paper_cap"] += 1
                continue
            kept_here += 1
            out.append(make_record(
                qid=f"qss-{hkey('spiqa', r['question_id'])[:12]}", set_="qs-s", type_="T4", target=rec["kind"],
                query=r["question"], origin="human",
                source={"family": "spiqa", "paper_id": pid, "arxiv_id": corpus.papers[pid]["arxiv_id"],
                        "question_id": r["question_id"], "reference": r["reference"]},
                paper_ids=[pid], chunk_ids=[rec["chunk_id"]], block_ids=rec.get("block_ids") or [],
                ease_=ease(r["question"], rec.get("body") or "", corpus.papers[pid]["title"]),
                sections=[[pid, rec["section_id"]]] if rec.get("section_id") else []))
            c["kept"] += 1
    pids = sorted(by_pid)
    tried = false = 0
    for i, pid in enumerate(pids if len(pids) > 1 else []):
        for r in by_pid[pids[(i + 1) % len(pids)]][:5]:
            tried += 1
            false += match_caption(r["caption"], recs[pid])[0] is not None
    stats = {"present": True, "questions": len(rows), "papers_matched": len(by_pid), **dict(sorted(c.items())),
             "negative_probe": {"tried": tried, "false_maps": false,
                                "false_map_rate": round(false / tried, 4) if tried else None}}
    out.sort(key=lambda q: q["qid"])
    return out, stats
