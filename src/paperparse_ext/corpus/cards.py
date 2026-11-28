"""Paper cards (design §6, C13; PKG-20261127-178): one short text per paper and card profile.

Profiles (``PROFILES``):

- ``card0`` = title + ``\\n`` + abstract. The parsed title and abstract (``corpus.sqlite: paper``); when
  one is empty, the arXiv one from ``meta/arxiv-meta.jsonl``. ``fidelity`` ``parse`` or
  ``parse+arxiv`` (at least one part from arXiv). Empty parts are left out (no stray newline).
- ``card1`` = ``card0`` + ``\\nKeywords: k1; k2; …`` + ``\\nTasks: …`` ``\\nDatasets: …`` ``\\nMethods: …``
  ``\\nMetrics: …`` ``\\nModels: …`` ``\\nLanguages: …`` + ``\\nSummary: <tldr>``, from the paper's enrich
  record of the current profile (``paperparse-enrich/1``, made from the current ``paper.json``): meta
  items only when grounded, the summary only when grounded, names as the model wrote them,
  de-duplicated by ``norm_term`` (first wins), a list left out when empty. Keywords: every keyword
  (``card1``) or only those found in the paper's text (``card1-intext``: ``in_text``; the sweep knob
  ``params.card_keywords = "in_text"``). ``fidelity`` ``enrich:<profile_id>``: model-written text,
  shown only under a hit's ``card`` field, never as paper text and never written into a bundle. A
  paper without a current record has its ``card0`` text (and fidelity) in ``card1`` too: every profile
  covers every paper.

``CARDS_FORMAT`` (``index/layout.py``) versions these templates: bump it when a card's bytes change.
No SQL here (``corpus/db.py``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator

__all__ = ["PROFILES", "BASE", "ENRICHED", "LIST_LABELS", "card0", "card0_parts", "card0_fidelity", "card1",
           "card_row", "load_arxiv_meta", "current_records", "build_cards", "dense_cards", "card_vector_dir",
           "VECTOR_SHARD", "DenseCardsUnavailable", "write_card_vectors"]

BASE = "card0"
ENRICHED = ("card1", "card1-intext")
PROFILES = (BASE, *ENRICHED)
KEYWORDS_MODE = {"card1": "all", "card1-intext": "in_text"}
LIST_LABELS = (("tasks", "Tasks"), ("datasets", "Datasets"), ("methods", "Methods"), ("metrics", "Metrics"),
               ("model_families", "Models"), ("languages", "Languages"))
VECTOR_SHARD = "cards"  # cards/<profile>/<vector set>/cards.{f16,ids}.npy + meta.json


def _clean(s) -> str:
    return " ".join(str(s or "").split())


def _abstract(s) -> str:
    """Paragraphs kept (blank-line separated), whitespace inside each collapsed."""
    paras = [_clean(p) for p in str(s or "").split("\n\n")]
    return "\n".join(p for p in paras if p)


def card0_parts(paper: dict, meta_row: dict | None) -> tuple[str, str, dict]:
    """``(title, abstract, {"title": "parse"|"arxiv"|None, "abstract": …})``."""
    m = meta_row or {}
    src: dict = {}
    title = _clean(paper.get("title"))
    src["title"] = "parse" if title else None
    if not title and _clean(m.get("title")):
        title, src["title"] = _clean(m.get("title")), "arxiv"
    abstract = _abstract(paper.get("abstract"))
    src["abstract"] = "parse" if abstract else None
    if not abstract and _abstract(m.get("abstract")):
        abstract, src["abstract"] = _abstract(m.get("abstract")), "arxiv"
    return title, abstract, src


def card0(paper: dict, meta_row: dict | None = None) -> str:
    title, abstract, _ = card0_parts(paper, meta_row)
    return "\n".join(x for x in (title, abstract) if x)


def card0_fidelity(paper: dict, meta_row: dict | None = None) -> str:
    _, _, src = card0_parts(paper, meta_row)
    return "parse+arxiv" if "arxiv" in src.values() else "parse"


def _dedup(names) -> list[str]:
    from ..enrich.schema import norm_term
    out, seen = [], set()
    for n in names:
        name = _clean(n)
        key = norm_term(name)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(name)
    return out


def card1(paper: dict, meta_row: dict | None, record: dict, *, keywords: str = "all") -> str:
    """``keywords``: ``all`` or ``in_text`` (only keywords found in the paper's text)."""
    if keywords not in ("all", "in_text"):
        raise ValueError(f"keywords must be 'all' or 'in_text', not {keywords!r}")
    lines = [card0(paper, meta_row)]
    kws = [k.get("term") for k in record.get("keywords") or []
           if isinstance(k, dict) and (keywords == "all" or k.get("in_text") is True)]
    kws = _dedup(kws)
    if kws:
        lines.append("Keywords: " + "; ".join(kws))
    meta = record.get("meta") or {}
    for key, label in LIST_LABELS:
        names = _dedup(it.get("name") for it in meta.get(key) or [] if isinstance(it, dict) and it.get("grounded") is True)
        if names:
            lines.append(f"{label}: " + "; ".join(names))
    tldr = (record.get("summary") or {}).get("tldr")
    if isinstance(tldr, dict) and tldr.get("grounded") is True and _clean(tldr.get("text")):
        lines.append("Summary: " + _clean(tldr.get("text")))
    return "\n".join(x for x in lines if x)


def card_row(paper_id: str, profile: str, text: str, fidelity: str) -> dict:
    return {"paper_id": paper_id, "profile": profile, "text": text, "fidelity": fidelity,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def load_arxiv_meta(path: Path) -> dict:
    """``{paper_id: record}`` of the found records of ``meta/arxiv-meta.jsonl`` ({} when absent)."""
    out: dict = {}
    p = Path(path)
    if not p.is_file():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue  # a torn last line
            if isinstance(r, dict) and r.get("paper_id") and r.get("found", True):
                out[r["paper_id"]] = r
    return out


def current_records(corpus: Path, profile_id: str, paper_ids) -> tuple[dict, dict]:
    """``({paper_id: record}, {"stale": n, "missing": n, "unreadable": n})``: the enrich records of
    ``profile_id`` made from the paper's current ``paper.json`` (``bundle_sha256``)."""
    from .bundle import file_sha256, papers_dir
    from ..enrich.store import record_path
    corpus = Path(corpus)
    out, why = {}, {"stale": 0, "missing": 0, "unreadable": 0}
    for pid in paper_ids:
        rp = record_path(corpus, pid, profile_id)
        pj = papers_dir(corpus) / pid / "paper.json"
        if not rp.is_file():
            why["missing"] += 1
            continue
        try:
            rec = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            why["unreadable"] += 1
            continue
        if not isinstance(rec, dict) or rec.get("profile_id") != profile_id or not pj.is_file() \
                or rec.get("bundle_sha256") != file_sha256(pj):
            why["stale"] += 1
            continue
        out[pid] = rec
    return out, why


def build_cards(corpus: Path, profile: str | None = None, *, papers: list[dict], meta: dict | None = None,
                records: dict | None = None, info: dict | None = None) -> Iterator[dict]:
    """Card rows for every paper (``card0``) and, with an enrich profile, ``card1`` / ``card1-intext`` for
    every paper too: a paper without a current record gets its ``card0`` text and fidelity there
    (addendum C-rule: a partial form falls back to the base form, so the card1 set is complete and
    comparable with card0; ``fidelity`` tells which papers have model-written lines). Paper-id order. ``papers``: ``{paper_id, title, abstract}``
    (``store.papers_for_cards()``); ``meta``: ``load_arxiv_meta`` of the corpus (read when None);
    ``profile``: the enrich profile id (None: ``enrich/profile.json: current``; no profile → card0 only);
    ``records``: ``{paper_id: record}`` (read with ``current_records`` when None). ``info`` receives
    the counts (``arxiv_title``, ``arxiv_abstract``, ``records``, ``record_issues``, ``profile_id``)."""
    corpus = Path(corpus)
    info = {} if info is None else info
    if meta is None:
        meta = load_arxiv_meta(corpus / "meta" / "arxiv-meta.jsonl")
    if profile is None:
        from ..enrich.store import current_profile
        profile = current_profile(corpus)
    pids = [p["paper_id"] for p in papers]
    if profile and records is None:
        records, info["record_issues"] = current_records(corpus, profile, pids)
    records = records or {}
    info.update(profile_id=profile, records=len(records), arxiv_title=0, arxiv_abstract=0)
    for p in sorted(papers, key=lambda x: x["paper_id"]):
        pid = p["paper_id"]
        m = meta.get(pid)
        _, _, src = card0_parts(p, m)
        info["arxiv_title"] += src["title"] == "arxiv"
        info["arxiv_abstract"] += src["abstract"] == "arxiv"
        base, fid = card0(p, m), card0_fidelity(p, m)
        yield card_row(pid, BASE, base, fid)
        if not profile:
            continue
        rec = records.get(pid)
        for prof in ENRICHED:  # no current record: the card0 text and fidelity (the set stays complete)
            if rec is None:
                yield card_row(pid, prof, base, fid)
            else:
                yield card_row(pid, prof, card1(p, m, rec, keywords=KEYWORDS_MODE[prof]), f"enrich:{profile}")


# --- dense search over a card vector set ---------------------------------------------------------

class DenseCardsUnavailable(Exception):
    """No current card vectors for this model and profile (the list degrades with this message)."""


def card_vector_dir(corpus: Path, profile: str, model_id: str) -> Path:
    from .db import CARDS_DIR, check_card_profile
    from .vindex import vector_set_name
    return Path(corpus) / CARDS_DIR / check_card_profile(profile) / vector_set_name(model_id)


def dense_cards(vdir: Path, qvec, limit: int, *, digest: str | None, keep=None) -> list[tuple[str, float]]:
    """Exact cosine over the card vectors of ``vdir`` (``FlatShards``: float32 scan, float64 final order,
    ties by row = paper id order): ``[(paper_id, cosine)]`` best first, at most ``limit``. ``digest``:
    the card set's current digest; vectors made from other card texts raise ``DenseCardsUnavailable``
    (never searched as if current). ``keep(paper_id) -> bool`` restricts the rows before the cut."""
    import numpy as np

    from .vecstore import VecStore
    from .vindex import FlatShards, ShardSet
    vs = VecStore(vdir)
    m = vs.meta()
    if not m or vs.shard(VECTOR_SHARD) is None:
        raise DenseCardsUnavailable(f"no card vectors in {vdir.parent.name}/{vdir.name}")
    if digest is None or m.get("cards_digest") != digest:
        raise DenseCardsUnavailable(f"card vectors {vdir.parent.name}/{vdir.name} were made from other card texts "
                                    f"(rerun the cards stage)")
    ids, _ = vs.open_shard(VECTOR_SHARD)
    pids = [i.decode("ascii") for i in ids.tolist()]
    if not pids:
        return []
    q = np.asarray(qvec() if callable(qvec) else qvec, dtype=np.float32).reshape(-1)
    sh = ShardSet(vs)
    if sh.dim and q.shape[0] != sh.dim:
        raise DenseCardsUnavailable(f"vector dimension mismatch: card vectors [{sh.dim}], query {q.shape[0]}")
    mask = None
    if keep is not None:
        mask = np.fromiter((bool(keep(p)) for p in pids), dtype=bool, count=len(pids))
        if not mask.any():
            return []
    hits = FlatShards(sh).search(q, max(1, int(limit)), row_mask=mask)
    return [(pids[r], float(s)) for r, s in hits]


def write_card_vectors(vdir: Path, ids: list[str], vecs, *, model_id: str, digest: str, **info) -> dict:
    """The card vectors of one profile and model: ``<vdir>/cards.{f16,ids}.npy`` (rows in ``ids`` order =
    paper-id order) and ``meta.json`` with ``model_id``, ``cards_digest`` (the card set they were made
    from; ``dense_cards`` refuses others) and ``info``. Returns the shard entry."""
    from .vecstore import VecStore
    vs = VecStore(vdir, create=True)
    e = vs.write_shard(VECTOR_SHARD, ids, vecs)
    vs.set_meta(model_id=model_id, cards_digest=digest, **info)
    return e
