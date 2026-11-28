"""The tuning / held-out split of every query set (design part 2 §15.1 rule 2; PKG-20261127-186).

``build(root)`` writes ``bench/sets/split.json`` (schema ``paperparse-split/1``): the split unit is the
connected component over each query's papers (source ∪ gold ∪ excluded citing papers) and the corpus links
(merge-candidate pairs, equal title keys) — ``sets_common.split_queries`` (addendum C-rules PKG-180), seed
``SPLIT_SEED``, 50 / 50 per (set, type). G150 (``core`` and its buckets), QS-U and every held-out-only set
(``add-set``) are held out only. The split is **incremental**: an existing ``split.json`` is the prior (every
paper keeps its side; a new query bridging both sides is ``excluded`` and counted, never re-sided).

The file holds ``queries`` (``{set: {qid: tuning | held_out | excluded}}``), ``papers``, ``units``
(``{qid: unit}``: the bootstrap resamples these), ``counts`` (per set and per set/type), ``strata`` (the
tuning share of every (set, type) group of at least ``STRATUM_MIN`` assignable queries and whether it lies in
``SHARE_BAND``), ``check`` (``sets_common.check_split``: components derived again by its own code; leaks
counted) and ``sha256`` (of the canonical content without itself and the ``prior`` flag).

``assign(split, query)`` → ``tuning`` | ``held_out`` | ``excluded`` | None (not in the split).
Every file goes through the blind-path guard.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

__all__ = ["SPLIT_SEED", "SPLIT_FILE", "SHARE_BAND", "STRATUM_MIN", "build", "load", "assign", "split_of",
           "held_out_sets", "group_sets"]

SPLIT_SEED = 20261127
SPLIT_FILE = "bench/sets/split.json"
SCHEMA = "paperparse-split/1"
SHARE_BAND = (0.40, 0.60)
STRATUM_MIN = 10   # smaller (set, type) groups are reported, never judged against the band


def held_out_sets(info: dict) -> set[str]:
    """Sets that never tune: ``core`` and the G150 buckets, QS-U, every set marked held-out-only."""
    out = {"core", "qs-u"}
    for name, e in (info.get("sets") or {}).items():
        if e.get("held_out_only"):
            out.add(name)
    return out


def group_sets(queries: Sequence[dict]) -> dict[str, list[dict]]:
    """``{set: [query]}`` with each query once: a G150 query under ``core`` (it is held out whatever set it
    was drawn from), else under its first set."""
    out: dict[str, list[dict]] = {}
    for q in queries:
        sets = q.get("_sets") or [q.get("set") or "unknown"]
        name = "core" if "core" in sets else sets[0]
        out.setdefault(name, []).append(q)
    return out


def _canon(obj) -> str:
    from paperparse_ext.index.layout import dumps_line
    return dumps_line(obj)


def _strata(sets: dict[str, list[dict]], sides: dict[str, dict], held: set[str]) -> dict:
    out = {}
    for name in sorted(sets):
        if name in held:
            continue
        c: dict = {}
        for q in sets[name]:
            side = (sides.get(name) or {}).get(q["qid"])
            if side not in ("tuning", "held_out"):
                continue
            c.setdefault(str(q.get("type")), Counter())[side] += 1
        for t, cnt in sorted(c.items()):
            n = cnt["tuning"] + cnt["held_out"]
            share = cnt["tuning"] / n if n else None
            out[f"{name}/{t}"] = {"n": n, "tuning": cnt["tuning"], "held_out": cnt["held_out"],
                                  "tuning_share": None if share is None else round(share, 4),
                                  "judged": n >= STRATUM_MIN,
                                  "in_band": None if n < STRATUM_MIN else SHARE_BAND[0] <= share <= SHARE_BAND[1]}
    return out


def split_of(queries: Sequence[dict], info: dict, *, seed: int = SPLIT_SEED, links: Iterable = (),
             prior: dict | None = None) -> dict:
    """The split document for ``queries`` (``ladder.load_bench`` records with ``_sets``)."""
    from .metrics import unit_components
    from .sets_common import check_split, split_queries
    links = [tuple(x) for x in links]
    held = held_out_sets(info)
    sets = group_sets(queries)
    sp = split_queries(sets, seed, links=links, held_out_only=held, prior=prior)
    chk = check_split(sets, sp, links=links, held_out_only=held)
    units = unit_components([q for qs in sets.values() for q in qs], links)
    counts = {}
    for name, m in sorted(sp["queries"].items()):
        c = Counter(m.values())
        counts[name] = {"tuning": c["tuning"], "held_out": c["held_out"], "excluded": c["excluded"]}
    doc = {"schema": SCHEMA, "seed": seed, "prior": bool(prior), "held_out_only": sorted(held),
           "queries": sp["queries"], "papers": sp["papers"], "units": dict(sorted(units.items())),
           "excluded": sp["excluded"], "components": sp["components"],
           "largest_component_share": sp["largest_component_share"], "counts": counts,
           "strata": _strata(sets, sp["queries"], held),
           "check": {k: chk.get(k) for k in ("components_on_both_sides", "papers_on_both_sides",
                                             "held_out_only_in_tuning", "unassigned", "excluded")}}
    doc["sha256"] = hashlib.sha256(_canon({k: v for k, v in doc.items() if k != "prior"}).encode("utf-8")).hexdigest()
    return doc


def build(root: Path, *, seed: int = SPLIT_SEED, links: Iterable | None = None, write: bool = True,
          queries: Sequence[dict] | None = None, info: dict | None = None) -> dict:
    """Write (or with ``write=False`` only compute) ``bench/sets/split.json`` for the index ``root``;
    an existing file is the prior. ``links`` None: read from the corpus (unavailable: none)."""
    from paperparse_ext.index.layout import write_json_atomic

    from .ladder import load_bench
    from .sets_common import guard_path
    root = Path(root)
    if queries is None or info is None:
        q2, i2 = load_bench(root)
        queries = q2 if queries is None else queries
        info = i2 if info is None else info
    if links is None:
        from .gates import _links
        links, _ = _links(root)
    prior = load(root)
    if prior is not None and int(prior.get("seed") or seed) != seed:
        raise ValueError(f"{SPLIT_FILE} was made with seed {prior.get('seed')}, not {seed}; the split is never re-drawn")
    doc = split_of(queries, info, seed=seed, links=links, prior=prior)
    if write and (prior or {}).get("sha256") != doc["sha256"]:  # unchanged: not rewritten
        p = root / SPLIT_FILE
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(guard_path(p), doc)
    return doc


def load(root: Path) -> dict | None:
    from .sets_common import read_text
    p = Path(root) / SPLIT_FILE
    if not p.is_file():
        return None
    return json.loads(read_text(p))


def assign(split: dict, query: dict) -> str | None:
    """The side of ``query`` in ``split`` (any set it is listed under)."""
    qid = query["qid"] if isinstance(query, dict) else str(query)
    for m in (split.get("queries") or {}).values():
        if qid in m:
            return m[qid]
    return None
