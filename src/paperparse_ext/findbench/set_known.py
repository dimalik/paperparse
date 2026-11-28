"""QS-K, known-item queries ([D85] §9.2): the arXiv title of an eligible paper; gold = that paper.

``build(corpus, seed, size)``: eligible papers in seeded order, the first ``size``; one query per
paper; ``origin: human`` (the authors' title), ``type: T6`` / ``target: paper`` (paper level in
``metrics``). This is the only set whose queries may contain their gold title.
"""

from __future__ import annotations

from .sets_common import make_record, seeded

__all__ = ["build", "SET"]

SET = "qs-k"


def build(corpus, seed, size: int = 1000) -> list[dict]:
    out = []
    pids = [p for p in seeded(corpus.eligible(), seed, SET) if corpus.papers[p]["title"].strip()][:size]
    for i, pid in enumerate(pids, 1):
        p = corpus.papers[pid]
        out.append(make_record(qid=f"qsk-{i:04d}", set_=SET, type_="T6", target="paper",
                               query=" ".join(p["title"].split()), origin="human",
                               source={"family": "known", "paper_id": pid, "arxiv_id": p["arxiv_id"],
                                       "field": "arxiv_title"},
                               paper_ids=[pid]))
    return out
