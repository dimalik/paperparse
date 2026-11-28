"""``paperparse-corpus session …`` and ``judge`` (PKG-20261127-183): the commands of the find-papers
protocol over ``corpus.session``. One JSON object on stdout each.

- ``session start --json FILE|- [--session SID]``: ``{need, criteria: [{id?, text, must?}]}`` (1-6
  criteria, at least one ``must``); prints the session id.
- ``session search "Q" [--q ALT]… [-k 20] [--mode M] [--allow-hosted-embed] [--remote]``: one round. Each
  phrasing runs ``search --target paper`` (depth max(``PER_QUERY``, k), judged papers excluded before the
  cut; hybrid / dense with ``--query-embedder local``: a local query embedder or bm25 with the degraded
  note "no local query embedder; bm25 only" — a hosted query embedding only with
  ``--allow-hosted-embed``); the lists are
  fused by RRF (``search.rrf``); the best ``k`` papers not judged yet are recorded and returned, each
  with its card cut to ``CARD_CHARS`` characters and its best supporting record.
- ``judge --json FILE|-``: ``[{paper_id, judgments: {criterion_id: 0|1|2}}]``; the verdict is computed.
- ``session expand [-k 30] [--per-seed 50] [--remote]``: one round of citation chasing from the papers
  judged ``relevant`` (at most ``session.MAX_SEEDS``, best mean grade first) through ``graph expand``
  (hub damping, fan-out cap ``--per-seed``); only corpus papers not yet in the session; each with the
  seeds that link it (``linked_by``) and one citation context when the index has one.
- ``session status`` (counts, ``suggest_stop``, the next step) and ``session report`` (relevant papers
  with per-criterion grades and how each was found; closes the session with its stop reason).

The session is named by ``--session SID`` or ``$PAPERPARSE_FIND_SESSION``. ``--remote``: the search or
graph call goes through ``$PAPERPARSE_REMOTE_WRAPPER`` (default ``scripts/paperparse-corpus-remote``,
PKG-184: runs ``paperparse-corpus`` on the server and returns its JSON) with the same argv as the local
call (a list, no shell); the session file stays local. Exit codes: 0 ok, 2 usage / malformed input
(``error.field`` names it), 3 unknown session, 4 the remote wrapper is missing or failed; a failing
search / graph call passes its own exit code and error on (``error.code`` ``backend_error``).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

from . import session as S
from .search import MODES, rrf

__all__ = ["add_parsers", "run", "remote_wrapper", "PER_QUERY", "CARD_CHARS", "MAX_PHRASINGS"]

PER_QUERY = 25          # papers per phrasing (at least; k when k is larger)
CARD_CHARS = 600        # card text and the supporting record's text, as shown to the agent
MAX_PHRASINGS = 5
MAX_K = 100             # search()'s cap on k for target=paper (PKG-183 ruling)
MAX_EXPAND_K = 100
REMOTE_TIMEOUT_S = 600
EXIT_REMOTE = 4
ENV_SESSION = "PAPERPARSE_FIND_SESSION"
ENV_WRAPPER = "PAPERPARSE_REMOTE_WRAPPER"


def add_parsers(sub, cmd) -> None:
    from .cli import _Parser

    sp = cmd("session", "find-papers protocol: criteria, rounds, per-criterion judgments, citation chasing")
    ssub = sp.add_subparsers(dest="session_cmd", required=True, parser_class=_Parser)

    def s(name, help_):
        p = ssub.add_parser(name, help=help_)
        p.add_argument("--corpus", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        p.add_argument("--session", metavar="SID", help=f"session id (default ${ENV_SESSION})")
        return p

    p = s("start", "start a session from {need, criteria}")
    p.add_argument("--json", required=True, metavar="FILE", help="'-' for stdin")
    p = s("search", "one search round: fused phrasings, unjudged papers only")
    p.add_argument("query")
    p.add_argument("--q", action="append", default=[], metavar="ALT", help="another phrasing (repeatable)")
    p.add_argument("-k", type=int, default=20, help=f"papers returned (1-{MAX_K})")
    p.add_argument("--mode", choices=MODES, default="hybrid",
                   help="hybrid / dense use a local query embedder only; without one the round is bm25 (degraded)")
    p.add_argument("--allow-hosted-embed", action="store_true",
                   help="accept the hosted query embedder when no local one runs (a paid call)")
    p.add_argument("--remote", action="store_true", help="search through the remote wrapper (full index)")
    p = s("expand", "one citation round from the papers judged relevant")
    p.add_argument("-k", type=int, default=30, help=f"papers returned (1-{MAX_EXPAND_K})")
    p.add_argument("--per-seed", type=int, default=50, help="neighbours per seed (fan-out cap)")
    p.add_argument("--remote", action="store_true", help="graph call through the remote wrapper (full index)")
    s("status", "counts, suggest_stop and the next step")
    s("report", "relevant papers with grades and how each was found; closes the session")
    p = cmd("judge", "record the agent's per-criterion grades for session candidates")
    p.add_argument("--session", metavar="SID", help=f"session id (default ${ENV_SESSION})")
    p.add_argument("--json", required=True, metavar="FILE", help="'-' for stdin")


# --- helpers --------------------------------------------------------------------------------------

def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def _fail(code: str, message: str, exit_code: int, **extra) -> int:
    print(f"error: {message}", file=sys.stderr)
    _print({"error": {"code": code, "message": message, **extra}})
    return exit_code


class _BackendError(Exception):
    def __init__(self, code: str, message: str, exit_code: int, **extra):
        super().__init__(message)
        self.code, self.exit_code, self.extra = code, exit_code, extra


def _sid(a) -> str:
    sid = getattr(a, "session", None) or os.environ.get(ENV_SESSION)
    if not sid:
        raise S.BadInput("session", f"give --session SID (or set ${ENV_SESSION}); `session start` prints it")
    return S.check_sid(sid)


def _read_json(src: str):
    try:
        text = sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8")
    except OSError as e:
        raise S.BadInput("json", f"cannot read {src}: {e}") from None
    try:
        return json.loads(text)
    except ValueError as e:
        raise S.BadInput("input", f"not JSON ({e})") from None


def remote_wrapper() -> Path:
    env = os.environ.get(ENV_WRAPPER)
    return Path(env) if env else Path(__file__).resolve().parents[3] / "scripts" / "paperparse-corpus-remote"


def _backend(argv: list[str], corpus: Path, remote: bool) -> dict:
    """The JSON of one ``paperparse-corpus`` call: in-process on the local corpus, or through the remote
    wrapper with the same argv (a list; never a shell string)."""
    if remote:
        w = remote_wrapper()
        if not w.is_file() or not os.access(w, os.X_OK):
            raise _BackendError("remote_unavailable", f"no executable remote wrapper at {w} (set ${ENV_WRAPPER} "
                                                      f"or install scripts/paperparse-corpus-remote)", EXIT_REMOTE)
        try:
            p = subprocess.run([str(w), *argv], capture_output=True, text=True, timeout=REMOTE_TIMEOUT_S,
                               stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise _BackendError("remote_unavailable", f"remote wrapper failed: {type(e).__name__}: {e}",
                                EXIT_REMOTE) from None
        rc, out = p.returncode, p.stdout
        if p.stderr:
            sys.stderr.write(p.stderr[-2000:])
    else:
        from .cli import main
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--corpus", str(corpus), *argv])
        out = buf.getvalue()
    try:
        obj = json.loads(out)
    except ValueError:
        raise _BackendError("remote_unavailable" if remote else "backend_error",
                            f"{'remote wrapper' if remote else 'backend'} returned no JSON object (exit {rc})",
                            EXIT_REMOTE if remote else 1) from None
    if rc != 0 or not isinstance(obj, dict) or "error" in obj:
        err = obj.get("error") if isinstance(obj, dict) else None
        if remote and rc not in (1, 2, 3):
            raise _BackendError("remote_unavailable", f"remote wrapper exit {rc}", EXIT_REMOTE, backend_error=err)
        raise _BackendError("backend_error", f"{argv[0]} failed: {(err or {}).get('message', f'exit {rc}')}",
                            rc if rc in (1, 2, 3) else 1, backend_error=err)
    return obj


# --- commands -------------------------------------------------------------------------------------

def _start(a, corpus: Path) -> int:
    obj = _read_json(a.json)
    if not isinstance(obj, dict):
        raise S.BadInput("input", "a JSON object {need, criteria}")
    unknown = set(obj) - {"need", "criteria"}
    if unknown:
        raise S.BadInput(sorted(unknown)[0], "unknown field (fields: need, criteria)")
    res = S.start(corpus, obj.get("need"), obj.get("criteria"), a.session)
    _print({"session": res["session"], "path": res["path"], "need": res["need"], "criteria": res["criteria"],
            "next": f"session search \"…\" --q \"…\" --session {res['session']}"})
    return 0


def _search(a, corpus: Path) -> int:
    sid = _sid(a)
    s = S.load(corpus, sid)
    queries = list(dict.fromkeys(q.strip() for q in [a.query, *a.q] if q and q.strip()))
    if not queries:
        raise S.BadInput("query", "an empty query")
    if len(queries) > MAX_PHRASINGS:
        raise S.BadInput("q", f"at most {MAX_PHRASINGS} phrasings per round")
    if not 1 <= a.k <= MAX_K:
        raise S.BadInput("k", f"an integer in 1..{MAX_K}")
    done = S.judged(s)
    excl = [x for pid in done for x in ("--exclude-paper", pid)]
    lists, info, modes, degraded, qe_echo = [], {}, [], [], []
    for q in queries:
        qe = [] if a.mode == "bm25" else ["--query-embedder", "allow-hosted" if a.allow_hosted_embed else "local"]
        out = _backend(["search", q, "--target", "paper", "-k", str(max(PER_QUERY, a.k)), "--max-chars",
                        str(CARD_CHARS), "--mode", a.mode, *qe, *excl], corpus, a.remote)
        modes.append(out.get("mode"))
        if out.get("query_embedder"):
            qe_echo.append(out["query_embedder"])
        for d in out.get("degraded") or []:
            if d not in degraded:
                degraded.append(d)
        ranked = []
        for h in out.get("hits") or []:
            pid = h.get("paper_id")
            if not pid or pid in ranked:
                continue
            ranked.append(pid)
            info.setdefault(pid, h)  # the record of the earliest phrasing that found it
        lists.append(ranked)
    pos = [{p: i + 1 for i, p in enumerate(r)} for r in lists]
    done_set = set(done)
    fused = [(p, sc) for p, sc in rrf(lists) if p not in done_set][:a.k]
    items = [{"paper_id": p, "rrf": round(sc, 8), "title": info[p].get("title")} for p, sc in fused]
    rec = S.add_candidates(corpus, sid, items, source="search", queries=queries)
    new = set(rec["new"])
    score = dict(fused)
    cands = []
    for p in rec["returned"]:
        h = info[p]
        card = h.get("card")
        cands.append({"paper_id": p, "title": h.get("title"), "new": p in new, "rrf": round(score[p], 8),
                      "query_ranks": [x.get(p) for x in pos],
                      "card": None if not card else {"text": (card.get("text") or "")[:CARD_CHARS],
                                                     "truncated": bool(card.get("truncated")) or
                                                     len(card.get("text") or "") > CARD_CHARS,
                                                     "fidelity": card.get("fidelity")},
                      "record": {"chunk_id": h.get("chunk_id"), "kind": h.get("kind"),
                                 "section_path": h.get("section_path"), "page": h.get("page"),
                                 "text": (h.get("text") or "")[:CARD_CHARS],
                                 "truncated": bool(h.get("truncated")) or len(h.get("text") or "") > CARD_CHARS}})
    after = S.load(corpus, sid)
    res = {"session": sid, "round": rec["round"], "queries": queries, "mode": modes, "k": a.k,
           "candidates": cands, "new": len(new), "seen": len(done), "pending": len(S.pending(after)),
           "backend": "remote" if a.remote else "local",
           "note": "card text is model-written (a lead); record text is the paper's. Judge every candidate "
                   "against every criterion, then `judge`."}
    if qe_echo:
        res["query_embedder"] = qe_echo[0]
    if degraded:
        res["degraded"] = degraded
    _print(res)
    return 0


def _expand(a, corpus: Path) -> int:
    sid = _sid(a)
    s = S.load(corpus, sid)
    if not 1 <= a.k <= MAX_EXPAND_K:
        raise S.BadInput("k", f"an integer in 1..{MAX_EXPAND_K}")
    if not 1 <= a.per_seed <= 10_000:
        raise S.BadInput("per_seed", "an integer in 1..10000")
    seeds = S.relevant(s, S.MAX_SEEDS)
    if not seeds:
        _print({"session": sid, "round": None, "seeds": [], "candidates": [],
                "message": "no paper is judged relevant yet: citation chasing starts only from relevant papers "
                           "(judge the pending candidates, or search again)"})
        return 0
    known = sorted(s["candidates"])
    argv = ["graph", "expand", *seeds, "-k", str(a.k), "--per-seed", str(a.per_seed), "--in-corpus",
            "--skip-unknown", "--contexts", *[x for p in known for x in ("--exclude-paper", p)]]
    try:
        out = _backend(argv, corpus, a.remote)
    except _BackendError as e:
        if e.code == "backend_error" and e.exit_code == 3:  # no catalog, or no seed in it
            _print({"session": sid, "round": None, "seeds": seeds, "candidates": [],
                    "message": f"no citation graph for these papers ({e}); search again instead"})
            return 0
        raise
    seed_pid = {x["work_id"]: x.get("paper_id") for x in out.get("seeds") or []}
    items, rows = [], []
    for r in out.get("results") or []:
        pid = r.get("paper_id")
        if not pid or pid in s["candidates"]:
            continue
        linked = []
        for v in r.get("via") or []:
            if v.get("hop") == 2:
                linked.append({"parent": seed_pid.get(v.get("parent")) or v.get("parent"),
                               "direction": v.get("direction"), "hop": 2})
            else:
                linked.append({"seed": seed_pid.get(v.get("seed")) or v.get("seed"), "direction": v.get("direction")})
        items.append({"paper_id": pid, "title": r.get("title"), "linked_by": linked})
        rows.append((pid, r, linked))
    rec = S.add_candidates(corpus, sid, items, source="expand", queries=[])
    keep = set(rec["returned"])
    cands = [{"paper_id": pid, "title": r.get("title"), "year": r.get("year"), "score": r.get("score"),
              "n_seeds": r.get("n_seeds"), "linked_by": linked, "context": r.get("context")}
             for pid, r, linked in rows if pid in keep]
    res = {"session": sid, "round": rec["round"], "seeds": seeds, "candidates": cands, "new": len(rec["new"]),
           "pending": len(S.pending(S.load(corpus, sid))), "backend": "remote" if a.remote else "local",
           "params": out.get("params"),
           "note": "graph score = seeds linking it / log(2 + in-degree) (hubs damped); a paper reached by "
                   "citation still needs its own judgment (`get-paper ID` gives its abstract)"}
    if out.get("unknown_seeds"):
        res["seeds_not_in_graph"] = out["unknown_seeds"]
    if out.get("dropped_before_cut"):
        res["dropped_before_cut"] = out["dropped_before_cut"]
    _print(res)
    return 0


def _judge(a, corpus: Path) -> int:
    sid = _sid(a)
    S.load(corpus, sid)
    rows = _read_json(a.json)
    got = S.judge(corpus, sid, rows)
    st = S.summary(S.load(corpus, sid), sid)
    _print({"session": sid, "judged": got, **{k: st[k] for k in ("pending", "relevant", "partial", "out",
                                                                 "suggest_stop", "stop_reasons", "next")}})
    return 0


def run(a, corpus: Path) -> int:
    try:
        if a.cmd == "judge":
            return _judge(a, corpus)
        c = a.session_cmd
        if c == "start":
            return _start(a, corpus)
        if c == "search":
            return _search(a, corpus)
        if c == "expand":
            return _expand(a, corpus)
        sid = _sid(a)
        s = S.load(corpus, sid)
        if c == "status":
            _print(S.summary(s, sid))
            return 0
        S.mark_stopped(corpus, sid)
        _print(S.report(S.load(corpus, sid), sid))
        return 0
    except S.SessionError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
    except _BackendError as e:
        return _fail(e.code, str(e), e.exit_code, **e.extra)
