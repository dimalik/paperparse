"""A pulled release copy without ``corpus.sqlite`` (PKG-20261127-184): the paper-level tier (T1) and maybe vector
sets (T3), no record index (T2).

``PartialStore`` is an empty in-memory record store whose ``path`` points at the copy's (absent) ``corpus.sqlite``,
so the card lists (``cards/<profile>/cards.sqlite``), the facet list (``enrich.sqlite``) and the dense card / record
lists (``vectors/``, ``ann/``) are found beside it as usual. Paper units are described from the arXiv metadata of
the copy (``meta/arxiv-meta.jsonl``: title and abstract) instead of the paper's ``paper`` record; the papers of the
copy are the kept rows of ``inventory.jsonl``. Record lists come back empty; ``search`` adds a ``degraded`` note.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .bundle import DB_NAME
from .db import SqliteStore

__all__ = ["PartialStore", "PARTIAL_NOTE"]

PARTIAL_NOTE = ("partial corpus: this release copy has no record index (tier T2, corpus.sqlite); record lists are "
                "empty, papers come from card and facet lists with arXiv titles and abstracts")


def _jsonl(path: Path):
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue  # a torn last line
                if isinstance(d, dict):
                    yield d
    except OSError:
        return


class PartialStore(SqliteStore):
    def __init__(self, corpus: str | Path):
        super().__init__(":memory:")
        self.corpus = Path(corpus)
        self.path = self.corpus / DB_NAME  # card, facet and vector files are looked up beside it
        self._kept_ids: set | None = None
        self._arxiv_meta: dict | None = None

    def _kept(self) -> set:
        if self._kept_ids is None:
            self._kept_ids = {r["paper_id"] for r in _jsonl(self.corpus / "inventory.jsonl")
                            if r.get("keep") and r.get("paper_id")}
        return self._kept_ids

    def _meta_of(self) -> dict:
        if self._arxiv_meta is None:
            self._arxiv_meta = {r["paper_id"]: r for r in _jsonl(self.corpus / "meta" / "arxiv-meta.jsonl")
                          if r.get("paper_id")}
        return self._arxiv_meta

    def papers_present(self, paper_ids: Sequence[str]) -> set:
        kept = self._kept()
        return {p for p in paper_ids if p in kept}

    def paper_records(self, paper_ids: Sequence[str]) -> dict:
        meta = self._meta_of()
        out = {}
        for pid in dict.fromkeys(paper_ids):
            if pid not in self._kept():
                continue
            m = meta.get(pid) or {}
            title = m.get("title") or ""
            out[pid] = {"chunk_id": f"{pid}:paper", "paper_id": pid, "title": title, "kind": "paper",
                        "section_path": [], "page_start": None, "page_end": None, "bbox": None, "object_id": None,
                        "ordinal": 0, "header": title, "body": m.get("abstract") or "", "meta": None,
                        "text_sha256": None, "fidelity": "arxiv metadata (no record index in this copy)"}
        return out

    def list_papers(self, *, match: str | None, limit: int) -> list[dict]:
        meta = self._meta_of()
        rows = []
        for pid in sorted(self._kept()):
            t = (meta.get(pid) or {}).get("title") or ""
            if match and match.lower() not in t.lower():
                continue
            rows.append({"paper_id": pid, "title": t, "n_pages": None, "added_at": None})
        return rows[:max(1, int(limit))]
