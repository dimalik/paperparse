"""Probes only ([D85] §9.2): how many M3SciQA and CiteME papers are in the corpus. No query files.

A paper counts as present when one of its arXiv ids is a kept index paper (``by_arxiv``), or else
when a title it names has the ``lit.ids.title_key`` of exactly one index paper.
"""

from __future__ import annotations

from collections import Counter

from .sets_common import SourceFormatError
from .sets_sources import probe_items

__all__ = ["count", "PROBES"]

PROBES = ("m3sciqa", "citeme")


def count(corpus, cache) -> dict:
    from ..lit.ids import title_key
    keys = Counter(title_key(p["title"]) for p in corpus.papers.values() if p["title"])
    out = {}
    for name in PROBES:
        try:
            items = probe_items(cache, name)
        except SourceFormatError as e:
            out[name] = {"present": True, "error": str(e)}
            continue
        if items is None:
            out[name] = {"present": False}
            continue
        by_id = {a for a in items["arxiv_ids"] if a in corpus.by_arxiv}
        by_title = {t for t in items["titles"] if keys.get(title_key(t)) == 1}
        out[name] = {"present": True, "arxiv_ids": len(items["arxiv_ids"]), "titles": len(items["titles"]),
                     "in_corpus_by_arxiv": len(by_id), "in_corpus_by_title": len(by_title),
                     "eligible_by_arxiv": sum(1 for a in by_id if corpus.papers[corpus.by_arxiv[a]]["eligible"])}
    return out
