"""Shared helpers of the query sets (``benchsets`` stage, PKG-20261127-180; design [D85] §9.2, §9.3).

- **Records.** ``make_record`` builds one query line in the runner's format (``run.load_queries``,
  ``metrics``): ``qid, type, target, query, variants, gold{paper_ids, chunk_ids, block_ids,
  section_ids, sections, value?, values?}, source{…}, status`` plus ``set``, ``bucket``, ``origin``
  (``human`` | ``llm`` | ``citation``), ``variant_origin``, ``exclude{paper_ids, citing_paper_ids}``,
  ``overlap`` (= ``ease.containment``) and ``ease`` (lexical-ease measures against the gold text:
  ``containment`` |q∩s|/|q| over content words, ``longest_ngram`` (words), ``title_share`` of the
  gold title's content words found in the query). ``gold.block_ids`` (the union of the gold records'
  parser block ids) locates the gold independently of the chunker. qids are ``<prefix>-<12 hex>`` of a
  source key (``make_qid``), never positions. ``query_sha256`` binds a human verdict to the query and
  its gold.
- **Copy filter.** ``copy_reason``: a generated query is rejected when it shares a run of
  ``NGRAM_MAX`` (6) words with its source, or when ≥ ``CONTAINMENT_MAX`` (0.9) of its ≥ 5 content words
  occur in the source. Measured on the open folds (PKG-180 review): a verbatim sentence of a passage
  scores containment 1.0 and an n-gram ≥ 7; the accepted live queries score ≤ 0.79 and ≤ 4 (T1 and
  T3 / results queries are exempt: they must reuse the labels). ``FILTER_FORMAT`` versions every
  deterministic filter; logged decisions are re-validated at assembly (dropped and counted, never asked
  again).
- **Sampling.** Every order is a sort on ``sha256(seed | salt | key)`` (``seeded``); ``stratified``
  interleaves groups in proportion; ``cap_per`` keeps at most ``PER_PAPER`` per paper.
- **Files.** ``write_set`` writes canonical JSON lines atomically (no wall clock).
- **Split.** The unit is the connected component over each query's papers (source ∪ gold ∪ excluded
  citing papers) and ``links`` (merge-candidate pairs, equal title keys). ``split_queries(…, prior=)``
  keeps every paper side of a prior split and places only new units: a held-out-only unit is held out,
  the others greedily (seeded order) toward 50 / 50 per (set, type). A new query whose papers touch
  both sides (or a held-out-only query touching tuning) is ``excluded`` and counted, never re-sided.
  ``check_split`` derives the components again (breadth-first, its own code) and counts leaks.
- **Corpus.** ``Corpus`` reads the index: kept inventory rows, ``meta/arxiv-meta.jsonl``,
  ``meta/quality.jsonl``, the chunk shards (which papers have a chunk line is read from the shards),
  ``papers/<id>/paper.json``. Eligible = arXiv found, ``title_sim ≥ 0.9``, a chunk line.
- **Blind paths.** ``guard_path`` checks the path components of the absolute and the resolved path
  (symlinks followed) against ``BLIND_COMPONENTS``; every file this package reads or writes goes through
  ``guard_path`` (``open_text``, ``open_gz``, ``read_text``, ``read_bytes``).
- **Decision log.** One JSON line per decided item (append + flush + fsync); a torn last line is cut;
  a line under another profile or other run facts (``require``) is not current and is asked again.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Callable, Iterable, Sequence

from ..index.layout import dumps_line, write_bytes_atomic

__all__ = ["SETS_FORMAT", "FILTER_FORMAT", "SETS", "CORE_BUCKETS", "PER_PAPER", "TITLE_SIM_MIN", "BLIND_COMPONENTS",
           "BlindPath", "guard_path", "open_text", "open_gz", "read_text", "read_bytes", "read_jsonl", "make_record",
           "make_qid", "query_sha256", "content_words", "containment", "longest_ngram", "title_share", "ease",
           "overlap", "copy_reason", "title_leak", "hkey", "seeded", "stratified", "cap_per", "write_set", "read_set",
           "set_digest", "split_queries", "check_split", "query_papers", "source_papers", "Corpus", "DecisionLog",
           "words", "category_of", "SourceFormatError", "file_sha256", "dir_digest", "arxiv_key", "NGRAM_MAX",
           "CONTAINMENT_MAX", "TITLE_SHARE_MAX"]

# Bump when the bytes of a set record change for the same corpus and decisions (field names, gold
# rules, query cleaning, the shared modules sets_common / sets_sources / review). Part of the stage's
# code hash, so a change rebuilds the sets without asking a model again (the decision log is kept).
SETS_FORMAT = 2
# Bump when a deterministic filter changes (copy, title, value, words); logged decisions are
# re-validated at assembly under the current filters.
FILTER_FORMAT = 1
PER_PAPER = 3
TITLE_SIM_MIN = 0.9
NGRAM_MAX = 6
CONTAINMENT_MAX = 0.9
TITLE_SHARE_MAX = 0.5  # T6: a topic query holding half of the title's content words names the paper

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

# Path components (lower case) that mark the blind sets. ``folds`` followed by one of ``FOLD_BLIND`` is
# blind too (fold C, test, gen and the fold file).
BLIND_COMPONENTS = frozenset({"gold_gen", "gold_shadow", "fold_c", "fold-c", "foldc", "fold c"})
FOLD_BLIND = frozenset({"c", "test", "gen", "pairs.json"})


class BlindPath(PermissionError):
    pass


class SourceFormatError(ValueError):
    """A published dataset file does not have the fields its loader expects (named in the message)."""


def _blind(parts) -> str | None:
    low = [str(x).lower() for x in parts]
    for i, c in enumerate(low):
        if c in BLIND_COMPONENTS:
            return c
        if c == "folds" and i + 1 < len(low) and low[i + 1] in FOLD_BLIND:
            return f"folds/{low[i + 1]}"
    return None


def guard_path(path) -> Path:
    """``path`` unless its absolute or its resolved form (symlinks followed) names a blind set."""
    p = Path(path)
    for form in (Path(os.path.abspath(p)), p.resolve(strict=False)):
        m = _blind(form.parts)
        if m:
            raise BlindPath(f"refusing to open {p}: the path names a blind set ({m!r})")
    return p


def open_text(path, mode: str = "r"):
    return open(guard_path(path), mode, encoding="utf-8")


def open_gz(path):
    return io.TextIOWrapper(gzip.open(guard_path(path), "rb"), encoding="utf-8")


def read_text(path) -> str:
    with open_text(path) as f:
        return f.read()


def read_bytes(path) -> bytes:
    with open(guard_path(path), "rb") as f:
        return f.read()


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


def dir_digest(root, *, suffixes: tuple = (), memo=None, write_memo: bool = False) -> dict:
    """``{relative path: sha256}`` of the files under ``root`` (only ``suffixes`` when given). ``memo``
    (a JSON file ``{path: [size, mtime_ns, sha256]}``) avoids hashing unchanged files again; it is
    written only with ``write_memo`` (the stage run; ``status`` only reads it)."""
    root = Path(root)
    if not root.is_dir():
        return {}
    old = {}
    if memo is not None and Path(memo).is_file():
        try:
            old = json.loads(read_text(memo))
        except (OSError, ValueError):
            old = {}
    out, new = {}, {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or (suffixes and p.suffix not in suffixes):
            continue
        rel = str(p.relative_to(root))
        st = guard_path(p).stat()
        o = old.get(rel)
        sha = o[2] if isinstance(o, list) and o[:2] == [st.st_size, st.st_mtime_ns] else file_sha256(p)
        out[rel] = sha
        new[rel] = [st.st_size, st.st_mtime_ns, sha]
    if memo is not None and write_memo and new != old:
        write_bytes_atomic(guard_path(memo), (json.dumps(new, sort_keys=True) + "\n").encode("utf-8"))
    return out


# --- records ------------------------------------------------------------------------------------

def make_qid(prefix: str, *key) -> str:
    """``<prefix>-<12 hex>`` of the source key: stable when other candidates come or go."""
    return f"{prefix}-{hashlib.sha256('|'.join(map(str, key)).encode('utf-8')).hexdigest()[:12]}"


def query_sha256(q: dict) -> str:
    """sha256 over the query text and its gold (what a human verdict was given for)."""
    return hashlib.sha256(dumps_line({"query": q.get("query"), "gold": q.get("gold")}).encode("utf-8")).hexdigest()


def make_record(*, qid: str, set_: str, type_: str, target: str, query: str, origin: str, source: dict,
                paper_ids: Sequence[str], chunk_ids: Sequence[str] = (), sections: Sequence[Sequence[str]] = (),
                block_ids: Sequence[str] = (), value: str | None = None, values: Sequence[str] | None = None,
                cell: dict | None = None, variants: dict | None = None, variant_origin: dict | None = None,
                exclude: dict | None = None, ease_: dict | None = None, aspect: str | None = None,
                bucket: str | None = None, status: str = "auto", **extra) -> dict:
    gold: dict = {"paper_ids": list(dict.fromkeys(paper_ids)), "chunk_ids": list(dict.fromkeys(chunk_ids)),
                  "block_ids": list(dict.fromkeys(block_ids)),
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
           "overlap": None if not ease_ else ease_.get("containment"), "ease": dict(ease_ or {}), "status": status}
    rec.update(extra)
    if bucket is not None:
        rec["bucket"] = bucket
    return rec


def words(s: str) -> list[str]:
    return (s or "").split()


def content_words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", (s or "").lower()))


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def containment(query: str, source: str) -> float:
    """Share of the query's content words (≥ 4 letters) that occur in the source."""
    a = content_words(query)
    return round(len(a & content_words(source)) / len(a), 4) if a else 0.0


def longest_ngram(query: str, source: str) -> int:
    """Length (words) of the longest word run the query shares with the source."""
    a, b = _tokens(query), _tokens(source)
    if not a or not b:
        return 0
    pos: dict = defaultdict(list)
    for j, w in enumerate(b):
        pos[w].append(j)
    best, prev = 0, {}
    for w in a:
        cur = {}
        for j in pos.get(w, ()):
            cur[j] = prev.get(j - 1, 0) + 1
            if cur[j] > best:
                best = cur[j]
        prev = cur
    return best


def title_share(query: str, title: str) -> float:
    """Share of the title's content words that occur in the query."""
    t = content_words(title)
    return round(len(t & content_words(query)) / len(t), 4) if t else 0.0


def ease(query: str, gold_text: str, title: str = "") -> dict:
    return {"containment": containment(query, gold_text), "longest_ngram": longest_ngram(query, gold_text),
            "title_share": title_share(query, title) if title else None}


def overlap(query: str, source: str) -> float:  # the stored ``overlap`` (= containment)
    return containment(query, source)


def copy_reason(query: str, source: str, qtype: str = "") -> str | None:
    """Why a generated query copies its source (``None`` when it does not); see the module notes."""
    n = longest_ngram(query, source)
    if n >= NGRAM_MAX:
        return f"the request copies a run of {n} words from the text; use your own words"
    if qtype not in ("T1", "T3"):
        c = containment(query, source)
        if c >= CONTAINMENT_MAX and len(content_words(query)) >= 5:
            return f"the request reuses the text's words ({c:.2f} of its content words); use other words"
    return None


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
        dup = sorted(q for q, n in Counter(qids).items() if n > 1)[:5]
        raise ValueError(f"{path}: duplicate qids {dup}")
    data = "".join(dumps_line(r) + "\n" for r in records).encode("utf-8")
    write_bytes_atomic(guard_path(path), data)
    return set_digest(records)


def read_set(path) -> list[dict]:
    return read_jsonl(path, skip_torn=False)


# --- split by component ----------------------------------------------------------------------------

def query_papers(q: dict) -> list[str]:
    """The papers a query ties together: its source papers, its gold papers and the excluded citing
    papers."""
    s = q.get("source") or {}
    ps = set(s.get("paper_ids") or []) | ({s["paper_id"]} if s.get("paper_id") else set())
    ps |= set((q.get("gold") or {}).get("paper_ids") or [])
    ps |= set((q.get("exclude") or {}).get("citing_paper_ids") or [])
    return sorted(ps)


source_papers = query_papers  # the name PKG-180's first version used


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
        return ra


def _ordered(sets: dict) -> list[tuple[str, dict]]:
    return [(name, q) for name in sorted(sets) for q in sorted(sets[name], key=lambda q: q["qid"])]


def split_queries(sets: dict[str, Sequence[dict]], seed, *, links: Iterable[Sequence[str]] = (),
                  held_out_only: Iterable[str] = ("core", "qs-u"), prior: dict | None = None) -> dict:
    """``{"queries": {set: {qid: tuning | held_out | excluded}}, "papers": {paper: side}, "excluded":
    [{set, qid, reason}], "components": n, "largest_component_share": x}`` (see the module notes).
    Deterministic and independent of the input order; ``prior`` (a previous result) is honoured."""
    held = set(held_out_only)
    uf = _UF()
    sides: dict = defaultdict(set)  # root -> fixed sides (prior)
    for a, b in links:
        uf.union(a, b)
    prior_papers = (prior or {}).get("papers") or {}
    for p, sd in prior_papers.items():
        if sd in ("tuning", "held_out"):
            sides[uf.find(p)].add(sd)
    # roots may have merged after sides were noted: normalise
    merged: dict = defaultdict(set)
    for r, sd in sides.items():
        merged[uf.find(r)] |= sd
    sides = merged
    out_q: dict = {name: {} for name in sets}
    excluded = []
    members: list = []
    for name, q in _ordered(sets):
        ps = query_papers(q)
        if not ps:
            if name in held:
                out_q[name][q["qid"]] = "held_out"
            else:
                out_q[name][q["qid"]] = "excluded"
                excluded.append({"set": name, "qid": q["qid"], "reason": "no paper"})
            continue
        roots = {uf.find(p) for p in ps}
        sd = set().union(*(sides.get(r, set()) for r in roots))
        if len(sd) > 1 or (name in held and "tuning" in sd):
            out_q[name][q["qid"]] = "excluded"
            excluded.append({"set": name, "qid": q["qid"],
                             "reason": "bridges both sides" if len(sd) > 1 else "held-out-only query on a tuning unit"})
            continue
        r = ps[0]
        for p in ps[1:]:
            uf.union(r, p)
        root = uf.find(r)
        sides[root] = sd | set().union(*(sides.pop(x, set()) for x in roots if x != root))
        members.append((name, q, ps))
    comp_counts: dict = defaultdict(Counter)
    forced: set = set()
    for name, q, ps in members:
        root = uf.find(ps[0])
        comp_counts[root][(name, q.get("type"))] += 1
        if name in held:
            forced.add(root)
    side_of: dict = {}
    tune: Counter = Counter()
    hold: Counter = Counter()

    def place(root, side):
        side_of[root] = side
        c = {k: v for k, v in comp_counts[root].items() if k[0] not in held}
        (tune if side == "tuning" else hold).update(c)

    for root in sorted(comp_counts):
        sd = sides.get(root) or set()
        if sd:
            place(root, next(iter(sd)))
        elif root in forced:
            place(root, "held_out")
    for root in sorted((r for r in comp_counts if r not in side_of), key=lambda r: hkey(seed, "split", r)):
        c = {k: v for k, v in comp_counts[root].items() if k[0] not in held}
        to_t = sum(abs(tune[k] + v - hold[k]) - abs(tune[k] - hold[k]) for k, v in c.items())
        to_h = sum(abs(tune[k] - hold[k] - v) - abs(tune[k] - hold[k]) for k, v in c.items())
        place(root, "tuning" if to_t < to_h or (to_t == to_h and int(hkey(seed, "side", root)[0], 16) % 2 == 0)
              else "held_out")
    for name, q, ps in members:
        out_q[name][q["qid"]] = side_of[uf.find(ps[0])]
    papers = {}
    for p in sorted(set(uf.p) | set(prior_papers)):
        r = uf.find(p)
        if r in side_of:
            papers[p] = side_of[r]
        elif p in prior_papers:
            papers[p] = prior_papers[p]
    sizes = Counter(uf.find(ps[0]) for _, _, ps in members)
    n = sum(sizes.values())
    return {"queries": {k: dict(sorted(v.items())) for k, v in sorted(out_q.items())}, "papers": papers,
            "excluded": excluded, "components": len(sizes),
            "largest_component_share": round(max(sizes.values()) / n, 4) if n else 0.0}


def check_split(sets: dict[str, Sequence[dict]], split: dict, *, links: Iterable[Sequence[str]] = (),
                held_out_only: Iterable[str] = ("core", "qs-u")) -> dict:
    """Independent check: components are derived again (adjacency + breadth-first search over the
    assigned queries' papers and ``links``). ``components_on_both_sides``, ``papers_on_both_sides``,
    ``held_out_only_in_tuning``, ``unassigned`` (no side and not excluded), ``excluded``; per set
    ``{tuning, held_out, excluded}``; ``largest_component_share`` (queries)."""
    held = set(held_out_only)
    adj: dict = defaultdict(set)
    for a, b in links:
        adj[a].add(b)
        adj[b].add(a)
    assigned = []
    unassigned = bad_held = n_excl = 0
    per_set: dict = {}
    qmap = split.get("queries") or {}
    for name in sorted(sets):
        c = Counter()
        for q in sets[name]:
            side = (qmap.get(name) or {}).get(q["qid"])
            if side == "excluded":
                n_excl += 1
                c["excluded"] += 1
                continue
            if side not in ("tuning", "held_out"):
                unassigned += 1
                continue
            c[side] += 1
            if name in held and side != "held_out":
                bad_held += 1
            ps = query_papers(q)
            for x in ps:
                adj[x]  # noqa: B018 - make the node
                for y in ps:
                    if x != y:
                        adj[x].add(y)
            if ps:
                assigned.append((ps[0], side))
        per_set[name] = {"tuning": c["tuning"], "held_out": c["held_out"], "excluded": c["excluded"]}
    comp: dict = {}
    for start in sorted(adj):
        if start in comp:
            continue
        comp[start] = start
        dq = deque([start])
        while dq:
            x = dq.popleft()
            for y in adj[x]:
                if y not in comp:
                    comp[y] = start
                    dq.append(y)
    csides: dict = defaultdict(set)
    csize: Counter = Counter()
    for p, side in assigned:
        csides[comp[p]].add(side)
        csize[comp[p]] += 1
    bad = {c for c, s in csides.items() if len(s) > 1}
    both_papers = sorted(p for p, c in comp.items() if c in bad)
    n = sum(csize.values())
    return {"components_on_both_sides": len(bad), "papers_on_both_sides": len(both_papers),
            "held_out_only_in_tuning": bad_held, "unassigned": unassigned, "excluded": n_excl,
            "per_set": per_set, "examples": both_papers[:10], "components": len(csize),
            "largest_component_share": round(max(csize.values()) / n, 4) if n else 0.0}


# --- corpus -------------------------------------------------------------------------------------

_SHARD = re.compile(r"^shard-\d+$")
SLIM_KEYS = ("chunk_id", "paper_id", "kind", "ordinal", "section_id", "section_path", "page_start", "object_id",
             "block_ids", "body", "text_sha256", "n_tokens_est", "context", "meta")


def _line_paper_id(ln: str) -> str | None:
    """The paper id of a chunk-shard line without parsing it (the canonical keys put ``paper`` after
    ``chunks``; nothing after ``paper`` holds a ``paper_id``)."""
    i = ln.rfind('"paper_id":"')
    return ln[i + 12:i + 28] if i >= 0 else None


class Corpus:
    """Read-only view of an index directory for the set builders (see the module notes)."""

    def __init__(self, root, *, title_sim_min: float = TITLE_SIM_MIN):
        from ..index.layout import Layout
        from ..index.stage_inventory import kept_rows
        self.root = Path(root)
        self.layout = Layout(self.root)
        self.title_sim_min = title_sim_min
        guard_path(self.root / "inventory.jsonl")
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
        self.chunk_errors = errs
        self.chunked = self._chunked_ids()
        self.papers: dict[str, dict] = {}
        for r in rows:
            pid = r["paper_id"]
            m = meta.get(pid) or {}
            q = qual.get(pid) or {}
            ts = q.get("title_sim")
            found = bool(m.get("found", bool(m)))
            matched = bool(found and isinstance(ts, (int, float)) and ts >= title_sim_min)
            self.papers[pid] = {
                "paper_id": pid, "arxiv_id": r.get("arxiv_id"), "title": m.get("title") or "",
                "abstract": m.get("abstract") or "", "authors": list(m.get("authors") or []),
                "primary_category": m.get("primary_category") or None, "categories": list(m.get("categories") or []),
                "title_sim": ts, "chunked": pid in self.chunked, "title_matched": matched,
                "eligible": matched and pid in self.chunked}
        self.by_arxiv = {p["arxiv_id"]: pid for pid, p in self.papers.items() if p["arxiv_id"]}

    def _chunked_ids(self) -> set:
        out = set()
        for path in self.chunk_shards():
            with open_gz(path) as f:
                for ln in f:
                    if ln.strip():
                        pid = _line_paper_id(ln)
                        if pid:
                            out.add(pid)
        return out

    def missing_chunk_lines(self) -> list[str]:
        """Kept, title-matched papers with neither a chunk line nor a chunk error (coverage)."""
        return sorted(p for p, x in self.papers.items() if x["title_matched"] and not x["chunked"]
                      and p not in self.chunk_errors)

    def eligible(self) -> list[str]:
        return sorted(pid for pid, p in self.papers.items() if p["eligible"])

    def category_shares(self) -> dict[str, float]:
        el = self.eligible()
        c = Counter(category_of(self.papers[p]) for p in el)
        return {k: v / len(el) for k, v in sorted(c.items())} if el else {}

    def links(self) -> list[tuple[str, str]]:
        """Paper pairs that are one unit for the split: merge-candidate pairs (identity and refs files;
        arXiv ids mapped to kept papers) and papers with equal ``title_key``."""
        from ..lit.ids import title_key
        out = set()
        for name in ("merge-candidates.jsonl", "merge-candidates-refs.jsonl"):
            p = self.root / "meta" / name
            if p.is_file():
                for r in read_jsonl(p, skip_torn=False):
                    a, b = self.by_arxiv.get(arxiv_key(r.get("a"))), self.by_arxiv.get(arxiv_key(r.get("b")))
                    if a and b and a != b:
                        out.add(tuple(sorted((a, b))))
        by_key: dict = defaultdict(list)
        for pid, p in self.papers.items():
            k = title_key(p["title"])
            if k:
                by_key[k].append(pid)
        for pids in by_key.values():
            pids = sorted(pids)
            for x in pids[1:]:
                out.add((pids[0], x))
        return sorted(out)

    def chunk_shards(self) -> list[Path]:
        try:
            man = json.loads(read_text(self.layout.state / "chunk.json"))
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
                    if not ln.strip() or _line_paper_id(ln) not in want:
                        continue
                    d = json.loads(ln)
                    pid = d["paper"]["paper_id"]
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
            cur = json.loads(read_text(d / "profile.json")).get("current")
            with open_text(d / pid / f"{cur}.json") as f:
                return json.load(f)
        except (OSError, ValueError, TypeError):
            return None


# --- decision log -------------------------------------------------------------------------------

class DecisionLog:
    """``key -> decision`` lines (``{key, profile, require, outcome, …}``) appended with flush + fsync;
    the latest line of a key wins; a torn last line is cut; ``get`` returns a decision only when it was
    made under the given profile and run facts (``require``)."""

    def __init__(self, path, require: dict | None = None):
        self.path = guard_path(path)
        self.require = dict(require or {})
        self.lines: dict[str, dict] = {}
        if self.path.is_file():
            data = read_bytes(self.path)
            if data and not data.endswith(b"\n"):  # a torn append: cut it so the next line starts clean
                with open(self.path, "r+b") as f:
                    f.truncate(data.rfind(b"\n") + 1)
            for r in read_jsonl(self.path):
                if isinstance(r, dict) and "key" in r:
                    self.lines[r["key"]] = r

    def get(self, key: str, profile: str) -> dict | None:
        r = self.lines.get(key)
        if r is None or r.get("profile") != profile:
            return None
        if self.require and (r.get("require") or {}) != self.require:
            return None
        return r

    def put(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {**rec, "require": self.require} if self.require else rec
        line = dumps_line(rec) + "\n"
        with open(guard_path(self.path), "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        self.lines[rec["key"]] = rec

    def __len__(self) -> int:
        return len(self.lines)
