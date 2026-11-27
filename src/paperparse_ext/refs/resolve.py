"""Resolve a parsed bibliography entry to a corpus paper (deterministic and conservative).

``CorpusIndex`` is built from the ``meta/arxiv-meta.jsonl`` records: ``arxiv_id → paper_id``,
``doi → paper_id`` (a DOI two papers claim is left out), ``title_key → [(paper_id, year)]`` (found
records only) and the first author's surname per paper.

``resolve(parsed, index) -> {status, paper_id, how}``, rules in order:

1. an arXiv id: in the corpus → ``in_corpus`` / ``arxiv``; not in the corpus → never matched by
   DOI or title (an id that disagrees is evidence against any other match);
2. a DOI in the corpus → ``in_corpus`` / ``doi``;
3. the title key (≥ 25 characters) with **exactly one** corpus candidate whose year is equal or
   ± 1; when the entry or the candidate has no year, the entry's first-author surname must equal
   the candidate's first-author surname; when both surnames are known they must be equal (a known
   disagreement refuses the match, years or not). A candidate whose DOI differs from the entry's
   DOI is refused → ``in_corpus`` / ``title``;
4. otherwise ``stub`` when the entry has an id or a title, else ``unparsed``.

An entry with an id conflict (``entry.parse``: two arXiv ids or two DOIs, typically two entries
the parser ran together) is ``unparsed`` with ``how: "id_conflict"``: never resolved, never a stub.
No rule ever links an entry that carries an arXiv id to a candidate with another arXiv id.

A wrong edge is worse than a missing one: every ambiguity resolves to "not in the corpus".
"""

from __future__ import annotations

import json
from pathlib import Path

from ..lit.ids import norm_arxiv, norm_doi, surname, title_key

__all__ = ["MIN_TITLE_KEY", "YEAR_WINDOW", "CorpusIndex", "resolve", "STATUSES"]

MIN_TITLE_KEY = 25
YEAR_WINDOW = 1
STATUSES = ("in_corpus", "stub", "unparsed")


def _year(v) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


class CorpusIndex:
    def __init__(self, records):
        self.arxiv: dict[str, str] = {}
        self.doi: dict[str, str] = {}
        self.titles: dict[str, list[tuple[str, int | None]]] = {}
        self.first_author: dict[str, str | None] = {}
        self.doi_of: dict[str, str] = {}
        self.arxiv_of: dict[str, str] = {}
        self.title_of: dict[str, str] = {}
        dois: dict[str, set[str]] = {}
        for r in records:
            pid = r.get("paper_id")
            if not pid:
                continue
            a, _ = norm_arxiv(r.get("arxiv_id"))
            if a:
                self.arxiv.setdefault(a, pid)
                self.arxiv_of[pid] = a
            if not r.get("found"):
                continue
            d = norm_doi(r.get("doi")) if r.get("doi") else None
            if d:
                dois.setdefault(d, set()).add(pid)
                self.doi_of[pid] = d
            t = (r.get("title") or "").strip()
            tk = title_key(t)
            if tk:
                self.titles.setdefault(tk, []).append((pid, _year(r.get("year"))))
                self.title_of[pid] = " ".join(t.split())
            self.first_author[pid] = surname(r.get("authors") or [])
        self.doi = {d: next(iter(p)) for d, p in dois.items() if len(p) == 1}
        for v in self.titles.values():
            v.sort(key=lambda x: x[0])

    @classmethod
    def from_file(cls, path: str | Path) -> "CorpusIndex":
        with open(path, encoding="utf-8") as f:
            return cls(json.loads(x) for x in f if x.strip())

    def __len__(self) -> int:
        return len(self.arxiv)


def title_match(parsed: dict, index: CorpusIndex) -> str | None:
    """The one corpus paper the entry's title (with year / author) names, else None."""
    tk = title_key(parsed.get("title"))
    if len(tk) < MIN_TITLE_KEY:
        return None
    cands = index.titles.get(tk) or []
    if len(cands) != 1:
        return None
    pid, cyear = cands[0]
    year = _year(parsed.get("year"))
    head, chead = parsed.get("authors_head"), index.first_author.get(pid)
    if head and chead and head != chead:
        return None  # a known first-author disagreement
    if year is None or cyear is None:
        if not head or head != chead:
            return None
    elif abs(year - cyear) > YEAR_WINDOW:
        return None
    mine = set(parsed.get("arxiv_all") or ([parsed["arxiv"]] if parsed.get("arxiv") else []))
    if mine and index.arxiv_of.get(pid) not in mine:
        return None
    doi = parsed.get("doi")
    if doi and index.doi_of.get(pid) and index.doi_of[pid] != doi:
        return None
    return pid


def resolve(parsed: dict, index: CorpusIndex) -> dict:
    """See the module docstring."""
    if parsed.get("id_conflict"):
        return {"status": "unparsed", "paper_id": None, "how": "id_conflict"}
    arxiv, doi = parsed.get("arxiv"), parsed.get("doi")
    if arxiv:
        pid = index.arxiv.get(arxiv)
        if pid:
            return {"status": "in_corpus", "paper_id": pid, "how": "arxiv"}
        return {"status": "stub", "paper_id": None, "how": None}
    if doi and doi in index.doi:
        pid = index.doi[doi]
        mine = set(parsed.get("arxiv_all") or [])
        if not mine or index.arxiv_of.get(pid) in mine:
            return {"status": "in_corpus", "paper_id": pid, "how": "doi"}
        return {"status": "stub", "paper_id": None, "how": None}
    pid = title_match(parsed, index)
    if pid:
        return {"status": "in_corpus", "paper_id": pid, "how": "title"}
    if doi or parsed.get("title"):
        return {"status": "stub", "paper_id": None, "how": None}
    return {"status": "unparsed", "paper_id": None, "how": None}
