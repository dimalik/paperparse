"""Guarded identity resolution of an external record (PKG-20261128-187): which candidate a provider
record is — a paper of the main index, or a work of the session corpus's catalog (``SIDE``).

Precision over recall (C-171 / C-175): two distinct arXiv ids never end in one work, an identifier that
disagrees with a candidate blocks every weaker rule, a known first-author disagreement refuses a title
match. ``lit.resolve.upsert`` merges every strong-identifier hit and has no arXiv guard of its own, so
every check below runs *before* it (the logic of ``index.stage_refs._Stubs`` / ``index.stage_identity``).

``Guard(side, merge_path, main=None).resolve(record) -> Resolution(key, where, paper_id, work_id,
matched_by, refused)``:

1. Normalise with ``lit.ids.norm_ids``. A record whose DOI derives an arXiv id other than its own arXiv
   id loses the DOI (``doi_dropped``).
2. **Main index** (skipped when ``main`` is None; opened read-only, never written): hits = live works
   found by the record's strong identifiers (not ``sha256``). Safe when the arXiv ids of the hits plus
   the record's own are at most one and the hits are one work; unsafe with a DOI → the DOI is dropped
   (for the main and the SIDE path; the arXiv pair goes to ``merge-candidates.jsonl``) and checked again;
   still unsafe → no main match (``refused``). One safe hit that is a corpus work → ``indexed``, key =
   its ``paper_id``. No hit and no arXiv id: the title rule — equal title key of ≥ 25 characters, year
   at most 1 apart, equal first-author surname (all three known), no disagreeing identifier — over the
   corpus works; exactly one → ``indexed`` (``matched_by: "title"``), more → ``title_refused``. A record
   with an arXiv id never matches the main index by title.
3. **SIDE catalog** (one write transaction from the check to the upsert): the arXiv check on the SIDE hits (hits without conflicting arXiv ids may be merged by
   ``upsert``; that is what ``merged_into`` and the session's key reuse are for). Unsafe with a DOI →
   the DOI is dropped, the pair appended (``reason: "doi"``), checked again; still unsafe → ``refused``
   (no work; the record is not a candidate). ``title_match=True`` only when the record has no strong hit
   and exactly one SIDE work satisfies the title rule without a disagreeing identifier (a disagreeing
   arXiv pair is appended with ``reason: "title"``). Key = ``x:<work_id>``.

``merge-candidates.jsonl``: ``{a, b, reason: "doi" | "title", doi? , title_key?}`` with ``a < b`` (arXiv
ids), one line per pair and reason. ``Stats`` counts ``indexed, side_new, side_matched, matched_by_title,
doi_dropped, refused, title_refused`` (the recall cost is echoed by every command); a record counts at
most one refusal. Lines are appended with ``append_line`` (``flock``; a torn last line is closed first).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from .ids import STRONG_SCHEMES, derived_ids, norm_arxiv, norm_ids, surname, title_key
from .resolve import MIN_TITLE_KEY, WorkIdExhausted, author_names, upsert, year_of

__all__ = ["Resolution", "Stats", "Guard", "resolve_external", "SCHEMES_MAIN", "append_line"]

SCHEMES_MAIN = tuple(s for s in STRONG_SCHEMES if s != "sha256")
_ARXIV_DOI = "10.48550/arxiv."


@dataclass(frozen=True)
class Resolution:
    key: str | None
    where: str | None          # "indexed" | "side" | None (refused)
    paper_id: str | None       # the main paper (indexed)
    work_id: str | None        # the main work (indexed) or the live SIDE work
    matched_by: str | None     # "id" | "title" | None (a new SIDE work)
    refused: bool = False
    ids: dict = field(default_factory=dict)  # the identifiers used (after drops)


@dataclass
class Stats:
    indexed: int = 0
    side_new: int = 0
    side_matched: int = 0
    matched_by_title: int = 0
    doi_dropped: int = 0
    refused: int = 0
    title_refused: int = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def append_line(path: Path | str, line: bytes) -> None:
    """Append one JSON line under an exclusive ``flock`` on the file; when the file does not end with a
    newline (a torn line from a crash), a newline is written first so the new line stays readable."""
    import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        size = os.fstat(fd).st_size
        if size and os.pread(fd, 1, size - 1) != b"\n":
            line = b"\n" + line
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)  # releases the lock


def _live(cat, wid):
    w = cat.get_work(wid) if wid else None
    return w


def _hits(cat, ids: dict) -> dict:
    out: dict = {}
    for s in SCHEMES_MAIN:
        if ids.get(s):
            w = _live(cat, cat.find_ident(s, ids[s]))
            if w:
                out.setdefault(w["work_id"], w)
    return out


def _arxivs(cat, wid: str) -> set:
    return set(cat.idents(wid).get("arxiv") or [])


def _arx_set(cat, ids: dict, hits: dict) -> set:
    arx = set()
    for wid in hits:
        arx |= _arxivs(cat, wid)
    if ids.get("arxiv"):
        arx.add(ids["arxiv"])
    return arx


def _pub_dois(values) -> set:
    return {d for d in values or [] if d and not d.startswith(_ARXIV_DOI)}


def disagree(cat, wid: str, ids: dict) -> bool:
    """Does the work hold an identifier of a scheme the record has, none of whose values is the record's?
    (arXiv DOIs are left out of the DOI comparison: a preprint DOI never contradicts a publisher DOI.)"""
    have = cat.idents(wid)
    for s in ("arxiv", "s2", "openalex", "acl", "pmid"):
        if ids.get(s) and have.get(s) and ids[s] not in have[s]:
            return True
    mine = _pub_dois([ids.get("doi")])
    theirs = _pub_dois(have.get("doi"))
    return bool(mine and theirs and not (mine & theirs))


class Guard:
    def __init__(self, side, merge_path: Path | str, main=None):
        from ..refs.graph import corpus_papers

        self.side, self.main = side, main
        self.merge_path = Path(merge_path)
        self.main_papers = corpus_papers(main) if main is not None else {}
        self.stats = Stats()
        self._pairs = self._read_pairs()

    def _read_pairs(self) -> set:
        out = set()
        try:
            text = self.merge_path.read_text(encoding="utf-8")
        except OSError:
            return out
        for line in text.splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue  # a torn last line
            if isinstance(r, dict):
                out.add((r.get("a"), r.get("b"), r.get("reason")))
        return out

    def _note(self, arx: set, reason: str, **extra) -> None:
        for a, b in combinations(sorted(arx), 2):
            if (a, b, reason) in self._pairs:
                continue
            self._pairs.add((a, b, reason))
            line = (json.dumps({"a": a, "b": b, "reason": reason, **extra}, ensure_ascii=False, sort_keys=True)
                    + "\n").encode("utf-8")
            append_line(self.merge_path, line)

    @staticmethod
    def _title_ok(w: dict, tkey: str, year, sname) -> bool:
        return (len(tkey) >= MIN_TITLE_KEY and year is not None and bool(sname) and w.get("year") is not None
                and abs(w["year"] - year) <= 1 and w.get("first_author_norm") == sname)

    def _ids(self, record: dict) -> dict:
        raw = record.get("ids") if isinstance(record.get("ids"), dict) else {}
        own = norm_arxiv(raw.get("arxiv"))[0]
        ids, _ = norm_ids(raw)
        if ids.get("doi"):
            d_arx = derived_ids({"doi": ids["doi"]}).get("arxiv")
            if d_arx and own and d_arx != own:
                ids, _ = norm_ids({k: v for k, v in raw.items() if k != "doi"})
                self.stats.doi_dropped += 1
        return ids

    def resolve(self, record: dict) -> Resolution:
        self._refused = False
        ids = self._ids(record)
        tkey = title_key(record.get("title"))
        year = year_of(record.get("year"))
        sname = surname(author_names(record.get("authors")))
        # 2. the main index
        if self.main is not None:
            ok, hits = self._main_safe(ids)
            if not ok and ids.get("doi"):
                self._note(_arx_set(self.main, ids, hits), "doi", doi=ids["doi"])
                ids = {k: v for k, v in ids.items() if k != "doi"}
                self.stats.doi_dropped += 1
                ok, hits = self._main_safe(ids)
            if not ok:
                self._refuse()
            elif len(hits) == 1:
                wid = next(iter(hits))
                if wid in self.main_papers:
                    self.stats.indexed += 1
                    pid = self.main_papers[wid][0]
                    return Resolution(pid, "indexed", pid, wid, "id", ids=ids)
            elif not hits and not ids.get("arxiv") and len(tkey) >= MIN_TITLE_KEY:
                cands = [w for w in self.main.title_candidates(tkey)
                         if w["work_id"] in self.main_papers and self._title_ok(w, tkey, year, sname)
                         and not disagree(self.main, w["work_id"], ids)]
                if len(cands) == 1:
                    wid = cands[0]["work_id"]
                    self.stats.indexed += 1
                    self.stats.matched_by_title += 1
                    pid = self.main_papers[wid][0]
                    return Resolution(pid, "indexed", pid, wid, "title", ids=ids)
                if len(cands) > 1:
                    self.stats.title_refused += 1
        # 3. the SIDE catalog: the check, the title rule and the upsert in one write transaction, so a
        # concurrent command cannot add a conflicting identifier between the check and the upsert
        with self.side.transaction():
            return self._resolve_side(record, ids, tkey, year, sname)

    def _refuse(self) -> None:
        if not self._refused:  # one refusal per record, main and SIDE together
            self._refused = True
            self.stats.refused += 1

    def _resolve_side(self, record: dict, ids: dict, tkey: str, year, sname) -> Resolution:
        ok, hits = self._side_safe(ids)
        if not ok and ids.get("doi"):
            self._note(_arx_set(self.side, ids, hits), "doi", doi=ids["doi"])
            ids = {k: v for k, v in ids.items() if k != "doi"}
            self.stats.doi_dropped += 1
            ok, hits = self._side_safe(ids)
        if not ok:
            self._refuse()
            return Resolution(None, None, None, None, None, refused=True, ids=ids)
        title_match = False
        if not hits and len(tkey) >= MIN_TITLE_KEY:
            cands = [w for w in self.side.title_candidates(tkey) if self._title_ok(w, tkey, year, sname)]
            if len(cands) == 1:
                w = cands[0]
                w_arx = _arxivs(self.side, w["work_id"])
                if ids.get("arxiv") and w_arx and ids["arxiv"] not in w_arx:
                    self._note(w_arx | {ids["arxiv"]}, "title", title_key=tkey)
                elif not disagree(self.side, w["work_id"], ids):
                    title_match = True
            elif len(cands) > 1:
                self.stats.title_refused += 1
        if not ids:
            if not tkey:
                self._refuse()  # nothing to name a work by
                return Resolution(None, None, None, None, None, refused=True, ids=ids)
            if not title_match:  # an id-less record reuses an id-less work of its title and year
                for w in self.side.title_candidates(tkey):
                    fa = w.get("first_author_norm")
                    if w.get("year") == year and not self.side.idents(w["work_id"]) and not (fa and sname
                                                                                          and fa != sname):
                        self.stats.side_matched += 1
                        return Resolution(f"x:{w['work_id']}", "side", None, w["work_id"], "title", ids=ids)
        try:
            up = upsert(self.side, {**record, "ids": ids}, title_match=title_match)
        except WorkIdExhausted:
            self._refuse()
            return Resolution(None, None, None, None, None, refused=True, ids=ids)
        if up.status == "new":
            self.stats.side_new += 1
            how = None
        else:
            self.stats.side_matched += 1
            how = "id" if hits else "title"
            if how == "title":
                self.stats.matched_by_title += 1
        wid = self.side.get_work(up.work_id)["work_id"]
        return Resolution(f"x:{wid}", "side", None, wid, how, ids=ids)

    def _main_safe(self, ids: dict) -> tuple[bool, dict]:
        hits = _hits(self.main, ids)
        return len(_arx_set(self.main, ids, hits)) <= 1 and len(hits) <= 1, hits

    def _side_safe(self, ids: dict) -> tuple[bool, dict]:
        hits = _hits(self.side, ids)
        return len(_arx_set(self.side, ids, hits)) <= 1, hits


def resolve_external(record: dict, side, main=None, *, merge_path: Path | str | None = None,
                     guard: Guard | None = None) -> Resolution:
    """One record through a (new or given) ``Guard``; ``merge_path`` defaults to
    ``<side catalog dir>/merge-candidates.jsonl``."""
    if guard is None:
        mp = merge_path or (Path(side.path).parent / "merge-candidates.jsonl" if getattr(side, "path", None)
                            else Path(os.devnull))
        guard = Guard(side, mp, main)
    return guard.resolve(record)
