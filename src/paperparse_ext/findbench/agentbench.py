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

External candidates (PKG-20261128-187):

- An ``x:`` candidate of a session is scored under its ``ref`` (R14: its first identifier in the order
  arxiv, doi, s2, openalex, acl, as ``scheme:value``; the key itself without one). ``--judgments``,
  ``--judged`` and an optional ``gold.ext_ids`` list of a query line accept ``scheme:value`` tokens
  (normalised with ``lit.ids.norm_ident``; an unknown scheme or an unreadable value is refused naming the
  line). An ``x:`` candidate matches a gold or judged token by **any** of its identifiers.
- Every session arm reports ``by_source``: for the truth papers in its top 50, how the candidate was found
  — ``local`` (sources within ``search``, ``expand``), ``external`` (within ``s2``, ``openalex``), ``both``
  — and ``external_only_recall@50`` = external / min(50, |truth|), mean over the scored queries.
- ``--baseline-sessions DIR`` (exclusive with ``--baseline-run``; needs ``--sessions`` and ``--judged``):
  arm B = the sessions of the protocol without external commands, arm C = ``--sessions``. Gate **G-AG-X**:
  recall@50(C) − recall@50(B) ≥ ``GATE_X_RECALL`` and precision@20(C) − precision@20(B) ≥
  ``GATE_X_PRECISION`` over the same scored queries; ``not decided`` below ``GATE_X_MIN_QUERIES`` scored
  queries (each query counts as its own unit here — ``unit: "query"`` in the gate row; no split file is
  read); invalid on a missing session in either arm, an incomplete pool (an unjudged pair is never grade
  0), or an arm-B session holding an ``x:`` candidate or an ``s2`` / ``openalex`` source.
- Alias classes: all identifiers of one ``x:`` candidate, over every session of both arms, are one paper;
  truth, the judged pool and the session lists are mapped to the class representative before dedupe, so
  a paper written once as ``arxiv:…`` and once as ``doi:…`` counts once (a perfect system scores 1.0). Advisory by default (exit 0, listed
  under ``warnings``), blocking with ``--gate``.

Every file is opened through ``sets_common.guard_path`` (blind sets are refused).
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["RECALL_K", "PRECISION_K", "GATE_RECALL", "GATE_PRECISION", "session_ranking", "load_sessions",
           "load_run", "load_truth", "load_judged", "score_lists", "agent_score", "norm_token", "GATE_X_RECALL",
           "GATE_X_PRECISION", "GATE_X_MIN_QUERIES", "by_source"]

RECALL_K = 50
PRECISION_K = 20
GATE_RECALL = 0.10
GATE_PRECISION = -0.05
GATE_X_RECALL = 0.05
GATE_X_PRECISION = -0.05
GATE_X_MIN_QUERIES = 20
LOCAL_SOURCES = frozenset({"search", "expand"})
EXTERNAL_SOURCES = frozenset({"s2", "openalex"})


def norm_token(pid: str, where: str) -> str:
    """A paper id as given, or a ``scheme:value`` token normalised (``ValueError`` naming ``where``)."""
    from ..lit.ids import SCHEMES, norm_ident

    if ":" not in pid:
        return pid
    scheme, _, value = pid.partition(":")
    if scheme not in SCHEMES:
        raise ValueError(f"{where}: unknown identifier scheme {scheme!r} in {pid!r} (schemes: {', '.join(SCHEMES)};"
                         f" an x: key is session-local: write its identifier)")
    v = norm_ident(scheme, value)
    if not v:
        raise ValueError(f"{where}: not a valid {scheme} identifier: {pid!r}")
    return f"{scheme}:{v}"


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
        truth[str(q["qid"])] = _gold(q)
    last: dict = {}
    for n, j in enumerate(judgments, 1):
        if not isinstance(j, dict):
            raise ValueError(f"judgment line {n}: not an object")
        qid, pid = str(j.get("qid")), j.get("paper_id")
        if not isinstance(pid, str) or not pid:
            raise ValueError(f"judgment line {n}: paper_id is not a non-empty string")
        pid = norm_token(pid, f"judgment line {n}")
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


def _gold(q: dict) -> set:
    g = (q.get("gold") or {}).get("paper_ids") or []
    if not isinstance(g, list) or not all(isinstance(x, str) for x in g):
        raise ValueError(f"query {q['qid']}: gold.paper_ids is not a list of ids")
    x = (q.get("gold") or {}).get("ext_ids") or []
    if not isinstance(x, list) or not all(isinstance(v, str) and ":" in v for v in x):
        raise ValueError(f"query {q['qid']}: gold.ext_ids is not a list of scheme:value tokens")
    return set(g) | {norm_token(v, f"query {q['qid']} gold.ext_ids") for v in x}


def load_judged(queries: list[dict], judgments: list[dict], judged: list[dict] | None) -> dict[str, set]:
    """The judged pairs per query: gold ∪ judgment pairs ∪ the ``--judged`` pool."""
    out = {str(q["qid"]): _gold(q) for q in queries}
    for n, j in enumerate([*judgments, *(judged or [])], 1):
        if not isinstance(j, dict) or not isinstance(j.get("paper_id"), str):
            raise ValueError(f"judged line {n}: {{qid, paper_id}}")
        if str(j.get("qid")) in out:
            out[str(j.get("qid"))].add(norm_token(j["paper_id"], f"judged line {n}"))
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


def alias_map(*arms: dict | None) -> dict[str, str]:
    """Alias classes of identifier tokens: every token of one ``x:`` candidate (in any session of any arm)
    is one paper, so they share one representative (the first token in ``REF_ORDER``, then by value).
    ``{token: representative}``."""
    from ..corpus.session import REF_ORDER, ext_tokens, is_ext

    parent: dict[str, str] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for sessions in arms:
        for s in (sessions or {}).values():
            for k, c in s["candidates"].items():
                if is_ext(k):
                    toks = ext_tokens(c)
                    for tok in toks[1:]:
                        a, b = find(toks[0]), find(tok)
                        if a != b:
                            parent[b] = a
    order = {s: i for i, s in enumerate(REF_ORDER)}

    def rank(tok):
        scheme = tok.split(":", 1)[0]
        return order.get(scheme, len(order)), tok

    classes: dict[str, list] = {}
    for tok in list(parent):
        classes.setdefault(find(tok), []).append(tok)
    return {tok: min(members, key=rank) for members in classes.values() for tok in members}


def _canon(s: dict, ranked: list[str], amap: dict) -> tuple[list[str], dict]:
    """A session's ranked keys as scored names (before dedupe): a main paper id as is; an ``x:`` candidate
    as the representative of its identifiers' alias class, else its key. ``(names, {name: sources})``."""
    from ..corpus.session import ext_tokens, is_ext

    out, src = [], {}
    for k in ranked:
        c = s["candidates"][k]
        name = k
        if is_ext(k):
            toks = ext_tokens(c)
            name = amap.get(toks[0], toks[0]) if toks else k
        out.append(name)
        src.setdefault(name, list(c["sources"]))
    return out, src


def by_source(names: list[str], sources: dict, truth: set) -> dict:
    """``{local, external, both}`` over the truth papers in the top ``RECALL_K`` of a session list."""
    out = {"local": 0, "external": 0, "both": 0}
    for x in _dedupe(names)[:RECALL_K]:
        if x not in truth:
            continue
        s = set(sources.get(x) or [])
        if s <= LOCAL_SOURCES:
            out["local"] += 1
        elif s <= EXTERNAL_SOURCES:
            out["external"] += 1
        else:
            out["both"] += 1
    return out


def _arm(lists: dict[str, list[str]], truth: dict[str, set], qids: list[str], judged: dict[str, set],
         sessions: dict | None = None, amap: dict | None = None) -> dict:
    per, missing = [], []
    for q in qids:
        if q not in lists:
            missing.append(q)
        ranked, srcs = lists.get(q, []), None
        if sessions is not None and q in sessions:
            ranked, srcs = _canon(sessions[q], ranked, amap or {})
        row = {"qid": q, "truth": len(truth[q]), **score_lists(ranked, truth[q], judged[q])}
        if sessions is not None:
            bs = by_source(ranked, srcs or {}, truth[q])
            row["by_source"] = bs
            row["external_only_recall@50"] = bs["external"] / min(RECALL_K, len(truth[q]))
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
        out["by_source"] = {k: sum(r["by_source"][k] for r in per) for k in ("local", "external", "both")}
        out["external_only_recall@50"] = mean("external_only_recall@50")
    return out


def agent_score(*, queries_path: Path, judgments_path: Path, sessions_dir: Path | None = None,
                run_path: Path | None = None, baseline_path: Path | None = None, min_grade: int = 2,
                judged_path: Path | None = None, baseline_sessions_dir: Path | None = None,
                gate_blocking: bool = False) -> dict:
    from .sets_common import read_jsonl

    if (sessions_dir is None) == (run_path is None):
        raise ValueError("give exactly one of --sessions and --run")
    if baseline_path is not None and baseline_sessions_dir is not None:
        raise ValueError("give at most one of --baseline-run and --baseline-sessions")
    if baseline_path is not None and judged_path is None:
        raise ValueError("--baseline-run needs --judged (the pooled pairs): the gate refuses an unchecked pool")
    if baseline_sessions_dir is not None and (sessions_dir is None or judged_path is None):
        raise ValueError("--baseline-sessions needs --sessions (arm C) and --judged (the pooled pairs)")
    if gate_blocking and baseline_sessions_dir is None:
        raise ValueError("--gate applies to G-AG-X (--baseline-sessions)")
    queries = read_jsonl(queries_path, skip_torn=False)
    judgments = read_jsonl(judgments_path, skip_torn=False) if judgments_path is not None else []
    pool = read_jsonl(judged_path, skip_torn=False) if judged_path is not None else None
    sessions = load_sessions(sessions_dir) if sessions_dir is not None else None
    bsess = load_sessions(baseline_sessions_dir) if baseline_sessions_dir is not None else None
    amap = alias_map(sessions, bsess)  # applied to truth, judged pool and lists alike, before any dedupe
    truth = {q: {amap.get(x, x) for x in v} for q, v in load_truth(queries, judgments, min_grade).items()}
    judged = {q: {amap.get(x, x) for x in v} for q, v in load_judged(queries, judgments, pool).items()}
    qids = [str(q["qid"]) for q in queries if truth[str(q["qid"])]]
    no_truth = [str(q["qid"]) for q in queries if not truth[str(q["qid"])]]
    if sessions_dir is not None:
        lists = {sid: session_ranking(s) for sid, s in sessions.items()}
        arm = "sessions"
    else:
        lists = load_run(run_path)
        arm = "run"
    res = {"arm": arm, "queries": len(queries), "scored": len(qids), "no_truth": no_truth, "min_grade": min_grade,
           "k": {"recall": RECALL_K, "precision": PRECISION_K}, "judged_pool": judged_path is not None,
           "result": _arm(lists, truth, qids, judged, sessions, amap),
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
    if baseline_sessions_dir is not None:
        base = _arm({sid: session_ranking(x) for sid, x in bsess.items()}, truth, qids, judged, bsess, amap)
        res["baseline"] = base
        external_b = sorted(sid for sid in qids if sid in bsess and _uses_external(bsess[sid]))
        res["gate"] = _gate_x(res["result"], base, qids, gate_blocking, external_b)
        if res["gate"]["warning"]:
            res["warnings"] = [res["gate"]["warning"]]
    return res


def _uses_external(s: dict) -> bool:
    """A session with an ``x:`` candidate or an ``s2`` / ``openalex`` source: not a valid arm B."""
    from ..corpus.session import is_ext

    return any(is_ext(k) or set(c["sources"]) & EXTERNAL_SOURCES for k, c in s["candidates"].items())


def _gate_x(c: dict, b: dict, qids: list[str], blocking: bool, external_b: list | None = None) -> dict:
    """G-AG-X: arm C (external commands) against arm B (the PKG-183 protocol), both session arms."""
    dr = None if c["recall@50"] is None or b["recall@50"] is None else round(c["recall@50"] - b["recall@50"], 6)
    dp = None if c["precision@20"] is None or b["precision@20"] is None \
        else round(c["precision@20"] - b["precision@20"], 6)
    gate = {"name": "G-AG-X", "recall_delta": dr, "precision_delta": dp, "n": len(qids), "unit": "query",
            "n_units": len(qids), "min_queries": GATE_X_MIN_QUERIES,
            "rule": f"recall@50 delta >= {GATE_X_RECALL} and precision@20 delta >= {GATE_X_PRECISION} "
                    f"(arm C - arm B), at least {GATE_X_MIN_QUERIES} scored queries",
            "advisory": not blocking, "decided": True, "invalid": None,
            "pass": dr is not None and dp is not None and dr >= GATE_X_RECALL - 1e-12
            and dp >= GATE_X_PRECISION - 1e-12}
    why = []
    if c["missing"] or b["missing"] or not qids:
        why.append(f"missing: B {len(b['missing'])}, C {len(c['missing'])}" + ("" if qids else "; no scored query"))
    ub = sum(x["unjudged_all"] for x in b["per_query"])
    uc = sum(x["unjudged_all"] for x in c["per_query"])
    if ub or uc:
        why.append(f"unjudged: B {ub}, C {uc}")
    if external_b:
        why.append(f"arm B used external candidates in {len(external_b)} sessions ({', '.join(external_b[:5])})")
    if why:
        gate["pass"], gate["invalid"], gate["decided"] = False, "; ".join(why), False
    elif len(qids) < GATE_X_MIN_QUERIES:
        gate["pass"], gate["decided"] = False, False
    if gate["invalid"]:
        gate["warning"] = f"G-AG-X invalid: {gate['invalid']}"
    elif not gate["decided"]:
        gate["warning"] = f"G-AG-X not decided: {len(qids)} scored queries (< {GATE_X_MIN_QUERIES})"
    elif not gate["pass"]:
        gate["warning"] = f"G-AG-X failed: recall delta {dr}, precision delta {dp}"
    else:
        gate["warning"] = None
    return gate
