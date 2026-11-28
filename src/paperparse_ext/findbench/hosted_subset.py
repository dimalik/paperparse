"""The hosted comparison arms' paper subset H (PKG-20261128-191): ``paperparse-findbench hosted-subset --index DIR
[--min N] [--out FILE]`` → ``bench/hosted-subset.json``.

H is gold-anchored and nested: **every gold paper** of the queries the comparison reads — the sets of G4 (record sets
and paper sets) and of the S-E sweep (its primary, confirm and must-not-lose sets, read from the sweep file when it
loads), on both sides of the split, plus G150 (``core``) — that is a paper of the pilot (kept inventory rows), then
the other pilot papers as distractors in ``stage_inventory.sample_key`` order (the order the pilot itself was drawn
in, so a smaller H is a prefix of a larger one) up to ``min(pilot, max(subset_min, ceil(1.6 × gold)))`` papers
(``subset_min``: ``--min``, else ``index.json: hosted.subset_min``, else 2 000). A gold paper is a paper of
``gold.paper_ids``, of ``gold.sections`` or the owner of a ``gold.chunk_ids`` record.

The file is deterministic (no time stamp): ``{schema, rule, subset_min, seed, build_id, sets, counts {gold,
gold_outside_pilot, distractors, total, pilot, target}, gold_sha256, paper_ids (sorted), sha256}`` with ``sha256`` =
sha256 of the sorted ids, one per line. ``load_subset`` re-checks that digest. Local arms are re-scored on H and the
hosted arms are scored on H only (``findbench.run`` variant field ``paper_subset``: exact search, restriction before
the cut); the embed stage embeds only H for a hosted arm (``run embed --papers FILE``).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

__all__ = ["SCHEMA", "SUBSET_FILE", "DEFAULT_SUBSET_MIN", "build_subset", "write_subset", "load_subset",
           "subset_path", "read_sets", "gold_papers", "ids_sha256", "hosted_config", "MODES", "read_gold",
           "stale_reasons", "STALE"]

STALE = "not comparable: subset stale"

SCHEMA = "paperparse-hosted-subset/1"
SUBSET_FILE = "bench/hosted-subset.json"
DEFAULT_SUBSET_MIN = 2000
GOLD_FACTOR = 1.6
MODES = ("batch", "interactive")  # batch: embed-batch prepare / ingest (the harness skill); interactive: OpenRouter
HOSTED_DEFAULTS = {"subset_min": DEFAULT_SUBSET_MIN, "mode": "batch"}
RULE = ("every gold paper of the sets read by G4 and S-E (both splits) and G150 that is a pilot paper, then pilot "
        "papers in sample_key order up to min(pilot, max(subset_min, ceil(1.6 x gold)))")


def hosted_config(cfg: dict | None) -> dict:
    """``index.json: hosted`` with its defaults (``{subset_min: 2000, mode: "batch"}``; ``mode`` is the path the
    hosted arms take and prices the estimate); ValueError when malformed."""
    h = (cfg or {}).get("hosted")
    if h is None:
        return dict(HOSTED_DEFAULTS)
    if not isinstance(h, dict):
        raise ValueError("hosted must be an object {subset_min, mode}")
    bad = sorted(set(h) - set(HOSTED_DEFAULTS))
    if bad:
        raise ValueError(f"hosted: unknown key(s) {bad}; known: {sorted(HOSTED_DEFAULTS)}")
    out = {**HOSTED_DEFAULTS, **h}
    sm = out["subset_min"]
    if isinstance(sm, bool) or not isinstance(sm, int) or sm <= 0:
        raise ValueError("hosted.subset_min must be a positive integer")
    if out["mode"] not in MODES:
        raise ValueError(f"hosted.mode must be one of {list(MODES)}")
    return out


def ids_sha256(ids) -> str:
    return hashlib.sha256("".join(f"{p}\n" for p in sorted(ids)).encode("utf-8")).hexdigest()


def subset_path(root: Path) -> Path:
    return Path(root) / SUBSET_FILE


def read_sets(repo_sweeps: Path | None = None) -> list[str]:
    """The query sets the comparison reads: G4's record and paper sets, the S-E sweep's sets (when the sweep file
    loads) and G150 (``core``)."""
    from .gates import PAPER_SETS, RECORD_SETS
    sets = set(RECORD_SETS) | set(PAPER_SETS) | {"core"}
    try:
        from paperparse_ext.index.layout import repo_root

        from . import sweep as S
        cfg = S.load(Path(repo_sweeps) if repo_sweeps else repo_root() / S.DEFAULT_FILE)
        for s in cfg.get("sweeps") or []:
            if s.get("comparison"):
                st = s.get("sets") or {}
                sets.update(st.get("primary") or [])
                sets.update(st.get("confirm") or [])
                for m in st.get("must_not_lose") or []:
                    sets.update(m.get("sets") or [])
    except Exception:  # noqa: BLE001 - no sweep file: G4's sets and G150 only
        pass
    return sorted(sets)


def gold_papers(q: dict, chunk_owner=None) -> set:
    """The gold papers of one query (``chunk_owner(chunk_ids) -> {chunk_id: paper_id}`` for record gold)."""
    g = q.get("gold") or {}
    out = {p for p in g.get("paper_ids") or [] if isinstance(p, str) and p}
    out |= {s[0] for s in g.get("sections") or [] if isinstance(s, (list, tuple)) and s and isinstance(s[0], str)}
    cids = [c for c in g.get("chunk_ids") or [] if isinstance(c, str)]
    if cids and chunk_owner is not None:
        out |= {p for p in chunk_owner(cids).values() if p}
    return out


def read_gold(queries, store, sets) -> set:
    """Every gold paper of the non-dropped queries of ``sets``. ValueError when record gold (``chunk_ids``) needs the
    corpus store and none is given (the subset would miss those papers)."""
    want = set(sets)

    def owner(cids):
        got = store.get_chunks(cids)
        return {c: (r or {}).get("paper_id") for c, r in got.items()}

    gold: set = set()
    for q in queries:
        if q.get("status") == "dropped" or not (set(q.get("_sets") or [q.get("set")]) & want):
            continue
        if store is None and (q.get("gold") or {}).get("chunk_ids"):
            raise ValueError(f"query {q.get('qid')} has record gold (chunk_ids) but there is no corpus.sqlite to map "
                             f"them to papers: run the lex stage first")
        gold |= gold_papers(q, owner if store is not None else None)
    return gold


def stale_reasons(root: Path, subset: dict, *, store=None, queries=None, skipped: dict | None = None) -> list[str]:
    """Why H no longer anchors the comparison: a gold paper of the read sets (recomputed now) that is a pilot paper
    but not in H, or queries the subset arms skipped (``skipped``: ``{variant: subset_skipped}``)."""
    from paperparse_ext.index.stage_inventory import kept_rows

    from .ladder import load_bench
    out = []
    if queries is None:
        queries, _ = load_bench(root)
    try:
        gold = read_gold(queries, store, subset.get("sets") or read_sets())
    except ValueError as e:
        return [str(e)]
    try:
        pilot = {r["paper_id"] for r in kept_rows(root)}
    except (OSError, ValueError):
        pilot = set(gold)
    miss = sorted((gold & pilot) - set(subset.get("paper_ids") or []))
    if miss:
        out.append(f"{len(miss)} gold paper(s) of the read sets are not in H (e.g. {miss[:3]}): make the subset again")
    sk = {k: v for k, v in (skipped or {}).items() if v}
    if sk:
        out.append("queries skipped on H (gold outside the subset): " + ", ".join(f"{k} {v}" for k, v in sorted(sk.items())))
    return out


def build_subset(root: Path, *, subset_min: int | None = None, store=None, queries=None, sweeps_file=None) -> dict:
    """The subset record (see the module notes); ``store``: the corpus (record gold → papers)."""
    from paperparse_ext.index.stage_inventory import kept_rows, sample_key

    from .ladder import load_bench
    root = Path(root)
    cfg = json.loads((root / "index.json").read_text(encoding="utf-8"))
    hc = hosted_config(cfg)
    smin = int(subset_min or hc["subset_min"])
    if smin <= 0:
        raise ValueError("--min must be positive")
    seed = int(cfg.get("seed") or 0)
    if queries is None:
        queries, _ = load_bench(root)
    sets = read_sets(sweeps_file)
    gold = read_gold(queries, store, sets)
    pilot = [r["paper_id"] for r in kept_rows(root)]
    pset = set(pilot)
    inside = sorted(gold & pset)
    target = min(len(pilot), max(smin, math.ceil(GOLD_FACTOR * len(inside))))
    order = sorted((p for p in pilot if p not in gold), key=lambda p: (sample_key(seed, p), p))
    distract = order[:max(0, target - len(inside))]
    ids = sorted(set(inside) | set(distract))
    return {"schema": SCHEMA, "rule": RULE, "subset_min": smin, "seed": seed, "build_id": cfg.get("build_id"),
            "sets": sets,
            "counts": {"gold": len(inside), "gold_outside_pilot": len(gold - pset), "distractors": len(distract),
                       "total": len(ids), "pilot": len(pilot), "target": target},
            "gold_sha256": ids_sha256(inside), "paper_ids": ids, "sha256": ids_sha256(ids)}


def write_subset(root: Path, rec: dict, out: Path | None = None) -> Path:
    from paperparse_ext.index.layout import write_text_atomic
    p = Path(out) if out else subset_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(p, json.dumps(rec, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return p


def load_subset(path: Path) -> dict:
    """The subset file, its digest re-checked (ValueError naming the problem)."""
    p = Path(path)
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"hosted subset {p}: unreadable ({type(e).__name__}: {e})")
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        raise ValueError(f"hosted subset {p}: schema is not {SCHEMA}")
    ids = rec.get("paper_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) and x for x in ids):
        raise ValueError(f"hosted subset {p}: paper_ids must be a non-empty list of ids")
    if ids_sha256(ids) != rec.get("sha256"):
        raise ValueError(f"hosted subset {p}: sha256 does not match its paper ids (edited by hand?); make it again")
    return rec
