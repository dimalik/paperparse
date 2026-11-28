"""Shared helpers of the query sets (``benchsets`` stage, PKG-20261127-180; design [D85] §9.2, §9.3).

- **Records.** ``make_record`` builds one query line in the runner's format (``run.load_queries``,
  ``metrics``): ``qid, type, target, query, variants, gold{paper_ids, chunk_ids, section_ids,
  sections, value?, values?}, source{…}, status`` plus the keys added here: ``set``, ``bucket``,
  ``origin`` (``human`` | ``llm`` | ``citation``), ``variant_origin``, ``exclude{paper_ids,
  citing_paper_ids}``, ``overlap``. ``source.paper_ids`` names the paper(s) a query was drawn from
  (the split unit, below).
- **Sampling.** Every order is a sort on ``sha256(seed | salt | key)`` (``seeded``), so it does not
  depend on input order; ``stratified`` interleaves groups (arXiv categories) in proportion to their
  size; ``cap_per`` keeps at most ``PER_PAPER`` items per paper.
- **Files.** ``write_set`` writes canonical JSON lines (``layout.dumps_line``) atomically and returns
  ``{n, sha256, qids_sha256}``; no wall-clock value is ever written into a set file.
- **Split.** ``split_queries`` assigns every query of every set to ``tuning`` or ``held_out`` by
  source paper (sweeps design §15.1 rule 2): papers joined by a query form one unit; a unit holding a
  source paper of a held-out-only set (the core gold, the user set) is held out; the other units are
  placed greedily, in seeded order, on the side that keeps every (set, type) count closest to 50 / 50.
  A held-out-only query without a source paper (a user query) is simply held out.
  ``check_split`` re-derives the leak counts independently. PKG-186 writes ``bench/sets/split.json``
  with this function; this package only reports it.
- **Corpus.** ``Corpus`` reads what the index stages wrote: kept inventory rows, ``meta/arxiv-meta.jsonl``,
  ``meta/quality.jsonl`` (``title_sim``), the chunk shards and ``papers/<id>/paper.json``. A paper is
  eligible as a source or gold when arXiv returned it, ``title_sim >= 0.9`` and it has a chunk line;
  inventory already keeps one version per work.
- **Blind paths.** ``guard_path`` refuses any path holding ``BLIND_MARKERS`` (the blind gold sets,
  fold C, the fold file); every file this package opens goes through ``open_text`` / ``open_gz``.
- **Decision log.** ``DecisionLog``: one JSON line per decided item (append + flush + fsync); a torn
  last line is skipped; a line made under another profile is not current and is asked again.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

from ..index.layout import dumps_line, write_bytes_atomic

__all__ = ["SETS_FORMAT", "SETS", "CORE_BUCKETS", "PER_PAPER", "TITLE_SIM_MIN", "BLIND_MARKERS", "BlindPath",
           "guard_path", "open_text", "open_gz", "read_jsonl", "make_record", "content_words", "overlap",
           "title_leak", "hkey", "seeded", "stratified", "cap_per", "write_set", "read_set", "set_digest",
           "split_queries", "check_split", "source_papers", "Corpus", "DecisionLog", "words", "category_of",
           "SourceFormatError", "file_sha256", "dir_digest", "arxiv_key"]

# Bump when the bytes of a set record change for the same corpus and decisions (field names, gold
# rules, query cleaning). Hashed into the stage inputs, so a change rebuilds the sets without asking a
# model again (the decision logs are kept).
SETS_FORMAT = 1
PER_PAPER = 3
TITLE_SIM_MIN = 0.9
OVERLAP_MAX = 0.6

# Wider sets ([D85] §9.2): size = target (None = all available), minimum = the size below which the
# set does not count. ``held_out_only``: never in a tuning split.
SETS: dict[str, dict] = {
    "qs-k": {"label": "QS-K", "size": 1000, "minimum": 1000, "decides": "sanity (G-LEX)"},
    "qs-c": {"label": "QS-C", "size": 400, "minimum": 200, "decides": "paper-level gates; G-CC"},
    "qs-l": {"label": "QS-L", "size": None, "minimum": 100, "decides": "paper-level gates; G-KW2"},
    "qs-l-any": {"label": "QS-L (>= 1 gold mapped)", "size": None, "minimum": 0, "decides": "information only"},
    "qs-l-prime": {"label": "QS-L′", "size": 597, "minimum": 597, "decides": "model-only reference (own corpus)"},
    "qs-g": {"label": "QS-G", "size": 700, "minimum": 500, "decides": "record-level gates, keep rules"},
    "qs-q": {"label": "QS-Q", "size": None, "minimum": 150, "decides": "passage / section gates; header ablation"},
    "qs-s": {"label": "QS-S", "size": None, "minimum": 100, "decides": "figure / table keep rules"},
    "qs-r": {"label": "QS-R", "size": 150, "minimum": 50, "decides": "C28, G-RES2"},
    "qs-u": {"label": "QS-U", "size": 50, "minimum": 30, "decides": "a row in every table; veto", "held_out_only": True},
}
CORE_BUCKETS = {"G-a": 40, "G-b": 30, "G-c": 30, "G-d": 50}

# Path fragments that mark the blind sets; nothing here ever opens such a path.
BLIND_MARKERS = ("gold_gen", "gold_shadow", "fold_c", "fold-c", "/folds/c/", "/folds/pairs.json", "folds/test",
                 "folds/gen")


class BlindPath(PermissionError):
    pass


class SourceFormatError(ValueError):
    """A published dataset file does not have the fields its loader expects (named in the message)."""


def guard_path(path) -> Path:
    p = Path(path)
    s = str(p).lower().replace("\\", "/")
    for m in BLIND_MARKERS:
        if m in s:
            raise BlindPath(f"refusing to open {p}: the path names a blind set ({m!r})")
    return p


def open_text(path):
    return open(guard_path(path), encoding="utf-8")


def open_gz(path):
    return io.TextIOWrapper(gzip.open(guard_path(path), "rb"), encoding="utf-8")


def read_jsonl(path, *, gz: bool = False, skip_torn: bool = True) -> list[dict]:
    """JSON lines; a last line that does not parse (a torn append) is skipped when ``skip_torn``."""
    out = []
    with (open_gz(path) if gz else open_text(path)) as f:
        lines = f.read().split("\n")
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except ValueError:
            if skip_torn and all(not x.strip() for x in lines[i + 1:]):
                break
            raise
    return out


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(guard_path(path), "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def dir_digest(root) -> dict:
    """``{relative path: sha256}`` of every file under ``root`` (sorted; empty when absent)."""
    root = Path(root)
    if not root.is_dir():
        return {}
    return {str(p.relative_to(root)): file_sha256(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.startswith(".")}


# --- records ------------------------------------------------------------------------------------

def make_record(*, qid: str, set_: str, type_: str, target: str, query: str, origin: str, source: dict,
                paper_ids: Sequence[str], chunk_ids: Sequence[str] = (), sections: Sequence[Sequence[str]] = (),
                value: str | None = None, values: Sequence[str] | None = None, cell: dict | None = None,
                variants: dict | None = None, variant_origin: dict | None = None, exclude: dict | None = None,
                overlap_: float | None = None, aspect: str | None = None, bucket: str | None = None,
                status: str = "auto") -> dict:
    gold: dict = {"paper_ids": list(dict.fromkeys(paper_ids)), "chunk_ids": list(dict.fromkeys(chunk_ids)),
                  "sections": [list(s) for s in sections], "section_ids": list(dict.fromkeys(s[1] for s in sections))}
    if value is not None:
        gold["value"] = value
        gold["values"] = list(values or [value])
        if cell is not None:
            gold["cell"] = cell
    src = dict(source)
    src.setdefault("paper_ids", list(dict.fromkeys(paper_ids)))
    rec = {"qid": qid, "set": set_, "type": type_, "target": target, "aspect": aspect, "query": query,
           "variants": dict(variants or {}), "variant_origin": dict(variant_origin or {}), "gold": gold,
           "source": src, "origin": origin,
           "exclude": {"paper_ids": list((exclude or {}).get("paper_ids") or []),
                       "citing_paper_ids": list((exclude or {}).get("citing_paper_ids") or [])},
           "overlap": None if overlap_ is None else round(float(overlap_), 4), "status": status}
    if bucket is not None:
        rec["bucket"] = bucket
    return rec


def words(s: str) -> list[str]:
    return (s or "").split()


def content_words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", (s or "").lower()))


def overlap(query: str, source: str) -> float:
    """Content-word Jaccard (words of ≥ 4 letters) between a query and its source text (§9.3 rule 2)."""
    a, b = content_words(query), content_words(source)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def title_leak(query: str, title: str) -> bool:
    """The gold title occurs in the query (case-folded, punctuation-insensitive substring)."""
    from ..lit.ids import title_key
    t, q = title_key(title), title_key(query)
    return bool(t) and f" {t} " in f" {q} "


# --- sampling -----------------------------------------------------------------------------------

def hkey(seed, *parts) -> str:
    return hashlib.sha256("|".join([str(seed), *map(str, parts)]).encode("utf-8")).hexdigest()


def seeded(items: Iterable, seed, salt: str, key: Callable = str) -> list:
    """Items in the order of ``sha256(seed | salt | key(item))`` (independent of the input order)."""
    return sorted(items, key=lambda x: hkey(seed, salt, key(x)))


def stratified(items: Iterable, seed, salt: str, group: Callable, key: Callable = str,
               weights: dict | None = None) -> list:
    """Seeded order inside each group; groups interleaved in proportion to ``weights`` (default: their
    sizes): the ``i``-th item of a group of weight ``w`` sorts at ``(i + 0.5) / w``."""
    groups: dict = defaultdict(list)
    for it in items:
        groups[group(it)].append(it)
    out = []
    for g, lst in groups.items():
        w = (weights or {}).get(g, len(lst)) if weights is not None else len(lst)
        if w <= 0:
            w = 1e-9
        for i, it in enumerate(seeded(lst, seed, f"{salt}|{g}", key)):
            out.append(((i + 0.5) / w, hkey(seed, salt, "group", g), i, it))
    out.sort(key=lambda x: x[:3])
    return [x[3] for x in out]


def cap_per(items: Iterable, keys: Callable[[object], Iterable[str]], cap: int = PER_PAPER) -> list:
    """Items in order, skipping one when any of its keys already has ``cap`` items."""
    n: Counter = Counter()
    out = []
    for it in items:
        ks = list(keys(it))
        if any(n[k] >= cap for k in ks):
            continue
        for k in ks:
            n[k] += 1
        out.append(it)
    return out


def arxiv_key(v) -> str | None:
    """An arXiv id without version (``lit.ids.norm_arxiv``), or None."""
    from ..lit.ids import norm_arxiv
    if not v:
        return None
    return norm_arxiv(str(v))[0]


def category_of(paper: dict) -> str:
    return paper.get("primary_category") or "unknown"


# --- files --------------------------------------------------------------------------------------

def set_digest(records: Sequence[dict]) -> dict:
    data = "".join(dumps_line(r) + "\n" for r in records).encode("utf-8")
    qids = hashlib.sha256("\n".join(sorted(r["qid"] for r in records)).encode("utf-8")).hexdigest()
    return {"n": len(records), "sha256": hashlib.sha256(data).hexdigest(), "qids_sha256": qids}


def write_set(path, records: Sequence[dict]) -> dict:
    """Canonical JSON lines, atomically. Returns ``{n, sha256, qids_sha256}``."""
    qids = [r["qid"] for r in records]
    if len(set(qids)) != len(qids):
        raise ValueError(f"{path}: duplicate qids")
    data = "".join(dumps_line(r) + "\n" for r in records).encode("utf-8")
    write_bytes_atomic(guard_path(path), data)
    return set_digest(records)


def read_set(path) -> list[dict]:
    return read_jsonl(path, skip_torn=False)


# --- split by source paper ----------------------------------------------------------------------

def source_papers(q: dict) -> list[str]:
    s = q.get("source") or {}
    ps = s.get("paper_ids") or ([s["paper_id"]] if s.get("paper_id") else [])
    return sorted(set(ps)) or sorted(set((q.get("gold") or {}).get("paper_ids") or []))


class _UF:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.p[rb] = ra


def split_queries(sets: dict[str, Sequence[dict]], seed, *, held_out_only: Iterable[str] = ("core", "qs-u")) -> dict:
    """``{"queries": {set: {qid: side}}, "papers": {paper_id: side}}``, side ∈ {tuning, held_out}.

    Deterministic and independent of the order of sets and records (see the module notes)."""
    held = set(held_out_only)
    uf = _UF()
    loose = {name: [q for q in sets[name] if name in held and not source_papers(q)] for name in sets}
    sets = {name: [q for q in sets[name] if not (name in held and not source_papers(q))] for name in sets}
    for name in sorted(sets):
        for q in sets[name]:
            ps = source_papers(q)
            if not ps:
                raise ValueError(f"{name} {q.get('qid')}: no source paper")
            for p in ps:
                uf.find(p)
            for p in ps[1:]:
                uf.union(ps[0], p)
    comp_counts: dict = defaultdict(Counter)
    forced: set = set()
    for name in sorted(sets):
        for q in sets[name]:
            root = uf.find(source_papers(q)[0])
            comp_counts[root][(name, q.get("type"))] += 1
            if name in held:
                forced.add(root)
    side_of: dict = {}
    tune: Counter = Counter()
    hold: Counter = Counter()
    for root in sorted(forced):
        side_of[root] = "held_out"
        hold.update({k: v for k, v in comp_counts[root].items() if k[0] not in held})
    for root in sorted((r for r in comp_counts if r not in forced), key=lambda r: hkey(seed, "split", r)):
        c = {k: v for k, v in comp_counts[root].items() if k[0] not in held}
        to_t = sum(abs(tune[k] + v - hold[k]) - abs(tune[k] - hold[k]) for k, v in c.items())
        to_h = sum(abs(tune[k] - hold[k] - v) - abs(tune[k] - hold[k]) for k, v in c.items())
        if to_t < to_h or (to_t == to_h and int(hkey(seed, "side", root)[0], 16) % 2 == 0):
            side_of[root] = "tuning"
            tune.update(c)
        else:
            side_of[root] = "held_out"
            hold.update(c)
    papers = {p: side_of[uf.find(p)] for p in sorted(uf.p)}
    queries = {name: {q["qid"]: side_of[uf.find(source_papers(q)[0])] for q in sets[name]} for name in sorted(sets)}
    for name, qs in loose.items():  # held-out-only queries without a source paper (the user's own)
        queries[name].update({q["qid"]: "held_out" for q in qs})
    return {"queries": queries, "papers": papers}


def check_split(sets: dict[str, Sequence[dict]], split: dict, *, held_out_only: Iterable[str] = ("core", "qs-u")) -> dict:
    """Independent leak counts: ``papers_on_both_sides`` (a source paper with queries on both sides,
    over all sets), ``held_out_only_in_tuning`` and ``unassigned``; per set ``{tuning, held_out}``."""
    held = set(held_out_only)
    sides: dict = defaultdict(set)
    unassigned = bad_held = 0
    per_set: dict = {}
    for name in sorted(sets):
        c = Counter()
        for q in sets[name]:
            side = (split.get("queries", {}).get(name) or {}).get(q["qid"])
            if side not in ("tuning", "held_out"):
                unassigned += 1
                continue
            c[side] += 1
            if name in held and side != "held_out":
                bad_held += 1
            for p in source_papers(q):
                sides[p].add(side)
        per_set[name] = {"tuning": c["tuning"], "held_out": c["held_out"]}
    both = sorted(p for p, s in sides.items() if len(s) > 1)
    return {"papers_on_both_sides": len(both), "held_out_only_in_tuning": bad_held, "unassigned": unassigned,
            "per_set": per_set, "examples": both[:10]}


# --- corpus -------------------------------------------------------------------------------------

_SHARD = re.compile(r"^shard-\d+$")
SLIM_KEYS = ("chunk_id", "paper_id", "kind", "ordinal", "section_id", "section_path", "page_start", "object_id",
             "block_ids", "body", "text_sha256", "n_tokens_est", "context", "meta")


class Corpus:
    """Read-only view of an index directory for the set builders (see the module notes)."""

    def __init__(self, root, *, title_sim_min: float = TITLE_SIM_MIN):
        from ..index.layout import Layout
        from ..index.stage_inventory import kept_rows
        self.root = Path(root)
        self.layout = Layout(self.root)
        self.title_sim_min = title_sim_min
        rows = kept_rows(self.root)
        meta = {}
        mp = self.root / "meta" / "arxiv-meta.jsonl"
        if mp.is_file():
            meta = {r["paper_id"]: r for r in read_jsonl(mp, skip_torn=False)}
        qual = {}
        qp = self.root / "meta" / "quality.jsonl"
        if qp.is_file():
            qual = {r["paper_id"]: r for r in read_jsonl(qp, skip_torn=False)}
        errs: set = set()
        ep = self.root / "chunks" / "errors.jsonl"
        if ep.is_file():
            errs = {r.get("paper_id") for r in read_jsonl(ep, skip_torn=False)}
        self.papers: dict[str, dict] = {}
        for r in rows:
            pid = r["paper_id"]
            m = meta.get(pid) or {}
            q = qual.get(pid) or {}
            ts = q.get("title_sim")
            found = bool(m.get("found", bool(m)))
            self.papers[pid] = {
                "paper_id": pid, "arxiv_id": r.get("arxiv_id"), "title": m.get("title") or "",
                "abstract": m.get("abstract") or "", "authors": list(m.get("authors") or []),
                "primary_category": m.get("primary_category") or None, "categories": list(m.get("categories") or []),
                "title_sim": ts, "chunked": pid not in errs,
                "eligible": bool(found and isinstance(ts, (int, float)) and ts >= title_sim_min and pid not in errs)}
        self.by_arxiv = {p["arxiv_id"]: pid for pid, p in self.papers.items() if p["arxiv_id"]}

    def eligible(self) -> list[str]:
        return sorted(pid for pid, p in self.papers.items() if p["eligible"])

    def category_shares(self) -> dict[str, float]:
        el = self.eligible()
        c = Counter(category_of(self.papers[p]) for p in el)
        return {k: v / len(el) for k, v in sorted(c.items())} if el else {}

    def chunk_shards(self) -> list[Path]:
        try:
            man = json.loads((self.layout.state / "chunk.json").read_text(encoding="utf-8"))
            names = [k for k, v in sorted((man.get("shards") or {}).items()) if _SHARD.match(k) and v.get("status") == "done"]
        except (OSError, ValueError):
            names = sorted(p.name[:-len(".jsonl.gz")] for p in self.layout.chunks.glob("shard-*.jsonl.gz"))
        return [self.layout.chunks / f"{n}.jsonl.gz" for n in names]

    def load(self, pids: Iterable[str], *, slim: bool = True) -> dict[str, dict]:
        """``{paper_id: {"paper": …, "chunks": [record, …]}}`` for the wanted papers (one pass over the
        chunk shards). ``slim``: only ``SLIM_KEYS`` of each record, ``body`` cut to 6 000 characters."""
        want = set(pids)
        out: dict = {}
        if not want:
            return out
        for path in self.chunk_shards():
            with open_gz(path) as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    d = json.loads(ln)
                    pid = d["paper"]["paper_id"]
                    if pid not in want:
                        continue
                    if slim:
                        d = {"paper": d["paper"], "chunks": [
                            {k: (c.get(k)[:6000] if k == "body" and isinstance(c.get(k), str) else c.get(k))
                             for k in SLIM_KEYS} for c in d["chunks"]]}
                    out[pid] = d
            if len(out) == len(want):
                break
        return out

    def paper_json(self, pid: str) -> dict:
        with open_text(self.layout.papers / pid / "paper.json") as f:
            return json.load(f)

    def refs_lines(self):
        d = self.root / "refs"
        for p in sorted(d.glob("shard-*.jsonl.gz")) if d.is_dir() else []:
            if not _SHARD.match(p.name[:-len(".jsonl.gz")]):
                continue
            with open_gz(p) as f:
                for ln in f:
                    if ln.strip():
                        yield json.loads(ln)

    def enrich_record(self, pid: str) -> dict | None:
        d = self.root / "enrich"
        try:
            cur = json.loads((d / "profile.json").read_text(encoding="utf-8")).get("current")
            with open_text(d / pid / f"{cur}.json") as f:
                return json.load(f)
        except (OSError, ValueError, TypeError):
            return None


# --- decision log -------------------------------------------------------------------------------

class DecisionLog:
    """``key -> decision`` lines (``{key, profile, outcome, …}``) appended with flush + fsync; the
    latest line of a key wins; a torn last line is skipped; ``get`` returns only decisions made under
    the given profile."""

    def __init__(self, path):
        self.path = guard_path(path)
        self.lines: dict[str, dict] = {}
        if self.path.is_file():
            data = self.path.read_bytes()
            if data and not data.endswith(b"\n"):  # a torn append: cut it so the next line starts clean
                with open(self.path, "r+b") as f:
                    f.truncate(data.rfind(b"\n") + 1)
            for r in read_jsonl(self.path):
                if isinstance(r, dict) and "key" in r:
                    self.lines[r["key"]] = r

    def get(self, key: str, profile: str) -> dict | None:
        r = self.lines.get(key)
        return r if r is not None and r.get("profile") == profile else None

    def put(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = dumps_line(rec) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.lines[rec["key"]] = rec

    def __len__(self) -> int:
        return len(self.lines)
