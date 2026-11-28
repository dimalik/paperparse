"""Scoring of the find-papers protocol (PKG-20261127-183, gate G-AG; design [D85] §8.4).

``paperparse-findbench agent-score (--sessions DIR | --run FILE) --queries FILE --judgments FILE
[--baseline-run FILE] [--min-grade 2]``:

- **Arm B (protocol):** ``--sessions DIR`` holds one find session per query, ``DIR/<qid>/find.json``
  (a corpus's ``sessions/`` directory) or ``DIR/<qid>.json``; the session id is the query id. Its
  ranked list (``session_ranking``) is the papers the agent judged ``relevant`` (best mean grade first,
  ``session.relevant``), then those judged ``partial`` in the same order; ``out`` and unjudged papers are
  never part of it.
- **Arm A (one search):** ``--run FILE`` / ``--baseline-run FILE``: findbench run lines ``{qid, hits:
  [{paper_id, rank?}]}`` (e.g. one ``search --target paper`` per query); hits in ``rank`` order.
- **Truth** per query = ``gold.paper_ids`` of the query line ∪ the papers judged relevant in
  ``--judgments`` (JSON lines ``{qid, paper_id, grade: 0|1|2}`` with ``grade ≥ --min-grade``, or
  ``{qid, paper_id, relevant: true|false}``; for a repeated pair the last line wins). Queries with an
  empty truth are not scored (counted under ``no_truth``).
- **Metrics** (lists deduped by first occurrence): ``recall@50 = |top 50 ∩ truth| / min(50, |truth|)``;
  ``precision@20 = |top 20 ∩ truth| / 20`` (a list shorter than 20 counts its missing ranks as misses;
  ``precision@20_returned`` divides by ``min(20, len(list))`` instead, information only). A query with
  no session (or no run line) scores 0 and is listed under ``missing``. Sessions also report rounds and
  candidates judged.
- **Gate** (with ``--baseline-run``): recall@50(B) − recall@50(A) ≥ 0.10 and precision@20(B) −
  precision@20(A) ≥ −0.05 over the same scored queries; exit 1 when it fails.

Every file is opened through ``sets_common.guard_path`` (blind sets are refused).
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["RECALL_K", "PRECISION_K", "GATE_RECALL", "GATE_PRECISION", "session_ranking", "load_sessions",
           "load_run", "load_truth", "score_lists", "agent_score"]

RECALL_K = 50
PRECISION_K = 20
GATE_RECALL = 0.10
GATE_PRECISION = -0.05


def session_ranking(s: dict) -> list[str]:
    from ..corpus import session as S

    part = sorted((p for p, c in s["candidates"].items() if c["verdict"] == "partial"), key=lambda p: S._rank_key(s, p))
    return S.relevant(s) + part


def load_sessions(d: Path) -> dict[str, dict]:
    from ..corpus.session import SCHEMA
    from .sets_common import read_text

    d = Path(d)
    if not d.is_dir():
        raise FileNotFoundError(f"no sessions directory {d}")
    found = {p.parent.name: p for p in sorted(d.glob("*/find.json"))}
    for p in sorted(d.glob("*.json")):
        found.setdefault(p.stem, p)
    out = {}
    for sid, p in found.items():
        s = json.loads(read_text(p))
        if not isinstance(s, dict) or s.get("schema") != SCHEMA:
            raise ValueError(f"{p} is not a {SCHEMA} file")
        out[sid] = s
    return out


def load_run(path: Path) -> dict[str, list[str]]:
    from .sets_common import read_jsonl

    out: dict[str, list[str]] = {}
    for r in read_jsonl(path, skip_torn=False):
        hits = r.get("hits") or []
        order = sorted(range(len(hits)), key=lambda i: (hits[i].get("rank") if hits[i].get("rank") is not None
                                                        else i + 1, i))
        out[str(r["qid"])] = [hits[i]["paper_id"] for i in order if hits[i].get("paper_id")]
    return out


def load_truth(queries: list[dict], judgments: list[dict], min_grade: int = 2) -> dict[str, set]:
    truth = {str(q["qid"]): set((q.get("gold") or {}).get("paper_ids") or []) for q in queries}
    last: dict = {}
    for j in judgments:
        qid, pid = str(j.get("qid")), j.get("paper_id")
        if qid not in truth or not pid:
            continue
        if "relevant" in j:
            ok = bool(j["relevant"])
        else:
            ok = int(j.get("grade") or 0) >= min_grade
        last[(qid, pid)] = ok
    for (qid, pid), ok in last.items():
        if ok:
            truth[qid].add(pid)
    return truth


def _dedupe(xs):
    return list(dict.fromkeys(xs))


def score_lists(ranked: list[str], truth: set) -> dict:
    r = _dedupe(ranked)
    top_r, top_p = r[:RECALL_K], r[:PRECISION_K]
    hit_p = sum(1 for x in top_p if x in truth)
    return {"recall@50": sum(1 for x in top_r if x in truth) / min(RECALL_K, len(truth)),
            "precision@20": hit_p / PRECISION_K,
            "precision@20_returned": hit_p / len(top_p) if top_p else None, "returned": len(r)}


def _arm(lists: dict[str, list[str]], truth: dict[str, set], qids: list[str], sessions: dict | None = None) -> dict:
    per, missing = [], []
    for q in qids:
        if q not in lists:
            missing.append(q)
        row = {"qid": q, "truth": len(truth[q]), **score_lists(lists.get(q, []), truth[q])}
        if sessions is not None and q in sessions:
            s = sessions[q]
            row["rounds"] = len(s["rounds"])
            row["judged"] = sum(1 for c in s["candidates"].values() if c["verdict"] is not None)
        per.append(row)

    def mean(key):
        vals = [r[key] for r in per if r.get(key) is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    out = {"n": len(per), "recall@50": mean("recall@50"), "precision@20": mean("precision@20"),
           "precision@20_returned": mean("precision@20_returned"), "missing": missing, "per_query": per}
    if sessions is not None:
        out["rounds_mean"] = mean("rounds")
        out["judged_mean"] = mean("judged")
    return out


def agent_score(*, queries_path: Path, judgments_path: Path, sessions_dir: Path | None = None,
                run_path: Path | None = None, baseline_path: Path | None = None, min_grade: int = 2) -> dict:
    from .sets_common import read_jsonl

    if (sessions_dir is None) == (run_path is None):
        raise ValueError("give exactly one of --sessions and --run")
    queries = read_jsonl(queries_path, skip_torn=False)
    judgments = read_jsonl(judgments_path) if judgments_path is not None else []
    truth = load_truth(queries, judgments, min_grade)
    qids = [str(q["qid"]) for q in queries if truth[str(q["qid"])]]
    no_truth = [str(q["qid"]) for q in queries if not truth[str(q["qid"])]]
    sessions = None
    if sessions_dir is not None:
        sessions = load_sessions(sessions_dir)
        lists = {sid: session_ranking(s) for sid, s in sessions.items()}
        arm = "sessions"
    else:
        lists = load_run(run_path)
        arm = "run"
    res = {"arm": arm, "queries": len(queries), "scored": len(qids), "no_truth": no_truth, "min_grade": min_grade,
           "k": {"recall": RECALL_K, "precision": PRECISION_K},
           "result": _arm(lists, truth, qids, sessions),
           "unused": sorted(set(lists) - {str(q["qid"]) for q in queries})}
    if baseline_path is not None:
        base = _arm(load_run(baseline_path), truth, qids)
        res["baseline"] = base
        dr = None if res["result"]["recall@50"] is None else round(res["result"]["recall@50"] - base["recall@50"], 6)
        dp = None if res["result"]["precision@20"] is None else round(
            res["result"]["precision@20"] - base["precision@20"], 6)
        res["gate"] = {"name": "G-AG", "recall_delta": dr, "precision_delta": dp,
                       "rule": f"recall@50 delta >= {GATE_RECALL} and precision@20 delta >= {GATE_PRECISION}",
                       "pass": dr is not None and dp is not None and dr >= GATE_RECALL - 1e-12
                       and dp >= GATE_PRECISION - 1e-12}
    return res
