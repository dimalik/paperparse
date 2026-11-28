"""Scoring of the find-papers protocol (PKG-20261127-183, gate G-AG; design [D85] §8.4).

``paperparse-findbench agent-score (--sessions DIR | --run FILE) --queries FILE --judgments FILE
[--judged FILE] [--baseline-run FILE] [--min-grade 2]``:

- **Arm B (protocol):** ``--sessions DIR`` holds one find session per query, ``DIR/<qid>/find.json``
  (a corpus's ``sessions/`` directory) or ``DIR/<qid>.json``; the session id is the query id. Its
  ranked list (``session_ranking``) is the papers the agent judged ``relevant`` (best mean grade first,
  ``session.relevant``), then those judged ``partial`` in the same order; ``out`` and unjudged papers are
  never part of it.
- **Arm A (one search):** ``--run FILE`` / ``--baseline-run FILE``: findbench run lines ``{qid, hits:
  [{paper_id, rank?}]}`` (e.g. one ``search --target paper`` per query); hits in ``rank`` order.
- **Truth** per query = ``gold.paper_ids`` of the query line ∪ the papers judged relevant in
  ``--judgments`` (JSON lines ``{qid, paper_id, grade: 0|1|2}`` with ``grade ≥ --min-grade``, or
  ``{qid, paper_id, relevant: true|false}`` — a JSON integer / boolean, anything else is refused; for a
  repeated pair the last line wins). Queries with an empty truth are not scored (``no_truth``); a qid
  twice in ``--queries`` is refused.
- **Judged pool.** Judged pairs = gold ∪ ``--judgments`` pairs ∪ ``--judged`` (JSON lines ``{qid,
  paper_id}``: every pair the pool sent to the judges). Each arm reports ``unjudged@20`` / ``unjudged@50``
  (mean number of papers in its top 20 / 50 that were never judged).
- **Metrics** (lists deduped by first occurrence): ``recall@50 = |top 50 ∩ truth| / min(50, |truth|)``;
  ``precision@20 = |top 20 ∩ truth| / 20`` (a list shorter than 20 counts its missing ranks as misses;
  ``precision@20_returned`` divides by ``min(20, len(list))`` instead, information only). A query with
  no session (or no run line) scores 0 and is listed under ``missing``. Sessions also report rounds and
  candidates judged.
- **Gate** (with ``--baseline-run``): recall@50(B) − recall@50(A) ≥ 0.10 and precision@20(B) −
  precision@20(A) ≥ −0.05 over the same scored queries; exit 1 when it fails. The gate is **invalid**
  (``pass`` false, ``invalid`` names why, ``error.code`` ``gate_invalid``, exit 4) when either arm misses a
  scored query (``missing: A n, B m``), or when the pool (``--judged``, required with
  ``--baseline-run``) is incomplete: a paper of arm
  A's top 50 or of arm B's whole list was never judged (``unjudged: A n, B m``).

Every file is opened through ``sets_common.guard_path`` (blind sets are refused).
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["RECALL_K", "PRECISION_K", "GATE_RECALL", "GATE_PRECISION", "session_ranking", "load_sessions",
           "load_run", "load_truth", "load_judged", "score_lists", "agent_score"]

RECALL_K = 50
PRECISION_K = 20
GATE_RECALL = 0.10
GATE_PRECISION = -0.05


def session_ranking(s: dict) -> list[str]:
    from ..corpus import session as S

    part = sorted((p for p, c in s["candidates"].items() if c["verdict"] == "partial"), key=lambda p: S._rank_key(s, p))
    return S.relevant(s) + part


def load_sessions(d: Path) -> dict[str, dict]:
    from ..corpus.session import BadSession, validate
    from .sets_common import guard_path, read_text

    d = guard_path(d)
    if not d.is_dir():
        raise FileNotFoundError(f"no sessions directory {d}")
    found = {p.parent.name: p for p in sorted(d.glob("*/find.json"))}
    for p in sorted(d.glob("*.json")):
        found.setdefault(p.stem, p)
    out = {}
    for sid, p in found.items():
        try:
            s = json.loads(read_text(p))
        except ValueError as e:
            raise ValueError(f"{p}: not UTF-8 JSON ({e})") from None
        try:
            out[sid] = validate(s)
        except BadSession as e:
            raise ValueError(f"{p}: {e}") from None
    return out


def load_run(path: Path) -> dict[str, list[str]]:
    from .sets_common import read_jsonl

    out: dict[str, list[str]] = {}
    for n, r in enumerate(read_jsonl(path, skip_torn=False), 1):
        if not isinstance(r, dict) or "qid" not in r or not isinstance(r.get("hits", []), list):
            raise ValueError(f"{path}:{n}: a run line is {{qid, hits: [...]}}")
        hits = [h for h in r.get("hits") or [] if isinstance(h, dict)]
        order = sorted(range(len(hits)), key=lambda i: (hits[i].get("rank") if isinstance(hits[i].get("rank"), int)
                                                        else i + 1, i))
        qid = str(r["qid"])
        if qid in out:
            raise ValueError(f"{path}:{n}: qid {qid} twice")
        out[qid] = [hits[i]["paper_id"] for i in order if isinstance(hits[i].get("paper_id"), str)
                    and hits[i]["paper_id"]]
    return out


def _queries(queries: list[dict]) -> list[str]:
    seen = []
    for n, q in enumerate(queries, 1):
        if not isinstance(q, dict) or "qid" not in q:
            raise ValueError(f"query line {n}: an object with qid")
        qid = str(q["qid"])
        if qid in seen:
            raise ValueError(f"query line {n}: qid {qid} twice")
        seen.append(qid)
    return seen


def load_truth(queries: list[dict], judgments: list[dict], min_grade: int = 2) -> dict[str, set]:
    _queries(queries)
    truth = {}
    for q in queries:
        g = (q.get("gold") or {}).get("paper_ids") or []
        if not isinstance(g, list) or not all(isinstance(x, str) for x in g):
            raise ValueError(f"query {q['qid']}: gold.paper_ids is not a list of ids")
        truth[str(q["qid"])] = set(g)
    last: dict = {}
    for n, j in enumerate(judgments, 1):
        if not isinstance(j, dict):
            raise ValueError(f"judgment line {n}: not an object")
        qid, pid = str(j.get("qid")), j.get("paper_id")
        if not isinstance(pid, str) or not pid:
            raise ValueError(f"judgment line {n}: paper_id is not a non-empty string")
        if "relevant" in j:
            if not isinstance(j["relevant"], bool):
                raise ValueError(f"judgment line {n}: relevant must be true or false, not {j['relevant']!r}")
            ok = j["relevant"]
        else:
            g = j.get("grade")
            if isinstance(g, bool) or not isinstance(g, int) or g not in (0, 1, 2):
                raise ValueError(f"judgment line {n}: grade must be 0, 1 or 2, not {g!r}")
            ok = g >= min_grade
        if qid in truth:
            last[(qid, pid)] = ok
    for (qid, pid), ok in last.items():
        if ok:
            truth[qid].add(pid)
    return truth


def load_judged(queries: list[dict], judgments: list[dict], judged: list[dict] | None) -> dict[str, set]:
    """The judged pairs per query: gold ∪ judgment pairs ∪ the ``--judged`` pool."""
    out = {str(q["qid"]): set((q.get("gold") or {}).get("paper_ids") or []) for q in queries}
    for n, j in enumerate([*judgments, *(judged or [])], 1):
        if not isinstance(j, dict) or not isinstance(j.get("paper_id"), str):
            raise ValueError(f"judged line {n}: {{qid, paper_id}}")
        if str(j.get("qid")) in out:
            out[str(j.get("qid"))].add(j["paper_id"])
    return out


def _dedupe(xs):
    return list(dict.fromkeys(xs))


def score_lists(ranked: list[str], truth: set, judged: set | None = None) -> dict:
    r = _dedupe(ranked)
    top_r, top_p = r[:RECALL_K], r[:PRECISION_K]
    hit_p = sum(1 for x in top_p if x in truth)
    out = {"recall@50": sum(1 for x in top_r if x in truth) / min(RECALL_K, len(truth)),
           "precision@20": hit_p / PRECISION_K,
           "precision@20_returned": hit_p / len(top_p) if top_p else None, "returned": len(r)}
    if judged is not None:
        out["unjudged@20"] = sum(1 for x in top_p if x not in judged)
        out["unjudged@50"] = sum(1 for x in top_r if x not in judged)
        out["unjudged_all"] = sum(1 for x in r if x not in judged)
    return out


def _arm(lists: dict[str, list[str]], truth: dict[str, set], qids: list[str], judged: dict[str, set],
         sessions: dict | None = None) -> dict:
    per, missing = [], []
    for q in qids:
        if q not in lists:
            missing.append(q)
        row = {"qid": q, "truth": len(truth[q]), **score_lists(lists.get(q, []), truth[q], judged[q])}
        if sessions is not None and q in sessions:
            s = sessions[q]
            row["rounds"] = len(s["rounds"])
            row["judged"] = sum(1 for c in s["candidates"].values() if c["verdict"] is not None)
        per.append(row)

    def mean(key):
        vals = [r[key] for r in per if r.get(key) is not None]
        return round(sum(vals) / len(vals), 6) if vals else None

    out = {"n": len(per), "recall@50": mean("recall@50"), "precision@20": mean("precision@20"),
           "precision@20_returned": mean("precision@20_returned"), "unjudged@20": mean("unjudged@20"),
           "unjudged@50": mean("unjudged@50"), "missing": missing, "per_query": per}
    if sessions is not None:
        out["rounds_mean"] = mean("rounds")
        out["judged_mean"] = mean("judged")
    return out


def agent_score(*, queries_path: Path, judgments_path: Path, sessions_dir: Path | None = None,
                run_path: Path | None = None, baseline_path: Path | None = None, min_grade: int = 2,
                judged_path: Path | None = None) -> dict:
    from .sets_common import read_jsonl

    if (sessions_dir is None) == (run_path is None):
        raise ValueError("give exactly one of --sessions and --run")
    if baseline_path is not None and judged_path is None:
        raise ValueError("--baseline-run needs --judged (the pooled pairs): the gate refuses an unchecked pool")
    queries = read_jsonl(queries_path, skip_torn=False)
    judgments = read_jsonl(judgments_path, skip_torn=False) if judgments_path is not None else []
    pool = read_jsonl(judged_path, skip_torn=False) if judged_path is not None else None
    truth = load_truth(queries, judgments, min_grade)
    judged = load_judged(queries, judgments, pool)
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
           "k": {"recall": RECALL_K, "precision": PRECISION_K}, "judged_pool": judged_path is not None,
           "result": _arm(lists, truth, qids, judged, sessions),
           "unused": sorted(set(lists) - {str(q["qid"]) for q in queries})}
    if baseline_path is not None:
        base_lists = load_run(baseline_path)
        base = _arm(base_lists, truth, qids, judged)
        res["baseline"] = base
        b, a = res["result"], base
        dr = None if b["recall@50"] is None else round(b["recall@50"] - a["recall@50"], 6)
        dp = None if b["precision@20"] is None else round(b["precision@20"] - a["precision@20"], 6)
        gate = {"name": "G-AG", "recall_delta": dr, "precision_delta": dp,
                "rule": f"recall@50 delta >= {GATE_RECALL} and precision@20 delta >= {GATE_PRECISION}",
                "pass": dr is not None and dp is not None and dr >= GATE_RECALL - 1e-12
                and dp >= GATE_PRECISION - 1e-12, "invalid": None}
        why = []
        if a["missing"] or b["missing"] or not qids:
            why.append(f"missing: A {len(a['missing'])}, B {len(b['missing'])}" + ("" if qids else "; no scored query"))
        if judged_path is not None:
            ua = sum(x["unjudged@50"] for x in a["per_query"])
            ub = sum(x["unjudged_all"] for x in b["per_query"])
            if ua or ub:
                why.append(f"unjudged: A {ua}, B {ub}")
        if why:
            gate["pass"], gate["invalid"] = False, "; ".join(why)
        res["gate"] = gate
    return res
