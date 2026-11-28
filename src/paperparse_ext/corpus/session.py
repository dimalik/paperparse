"""Find sessions of the agent protocol (PKG-20261127-183; design [D85] §8.4, C30): the bookkeeping of a
"find papers" run whose judging is done by the calling agent (Claude Code, Codex, Hermes). No model is
called here and nothing here ranks: the commands only record what the agent searched, what it was shown
and how it judged each candidate, so the agent's context stays small and the run can be measured.

File ``<corpus>/sessions/<sid>/find.json`` (schema ``paperparse-find-session/1``)::

    {schema, need, criteria: [{id, text, must}],
     rounds: [{n, kind, queries, new_candidates, seeds}], seeds_tried, newer_tried, fetched,
     candidates: {paper_id: {first_round, sources, rrf, judgments, verdict, title?, linked_by?, ext?}},
     stopped}

- ``rounds[].queries``: the phrasings of a search round; ``[]`` for an expansion round.
  ``new_candidates``: the paper ids first recorded in that round; ``seeds``: the relevant papers an
  expansion round started from (``[]`` for a search round). A search or an expansion that brings no
  new candidate records no round (its unjudged rows are still returned). ``seeds_tried``: every seed an
  expansion was attempted from, round or not, so a dry batch rotates to other seeds next time.
- ``rounds[].kind`` (PKG-187): ``search`` | ``expand`` | ``lookup`` (Semantic Scholar / OpenAlex search)
  | ``newer`` (forward citations from the providers). ``newer_tried``: every seed ``session newer``
  started from; ``fetched``: the candidates ``session fetch`` downloaded or parsed into the session
  corpus (the per-session limit counts them).
- Files written before ``seeds`` / ``seeds_tried`` / ``kind`` / ``newer_tried`` / ``fetched`` existed are
  migrated on read (lists default to ``[]``; ``kind`` is ``search`` when the round has queries, else
  ``expand``).
- Candidate keys: a paper of the main index is its ``paper_id``; any other (external) work is
  ``x:<work_id>`` of the session corpus's catalog and carries ``ext: {work_id, year, ids}`` (exactly on
  ``x:`` keys; the key never changes, also after the work was merged or parsed).
- ``candidates[].sources``: ``search``, ``expand``, ``s2``, ``openalex``; ``rrf``: the fused score of the round
  that showed the paper (the best one; ``None`` for a paper reached only by citation);
  ``judgments``: ``{criterion_id: 0 | 1 | 2}``; ``verdict``: ``relevant`` | ``partial`` | ``out`` |
  ``None`` (not judged yet). ``title`` (as the command showed it) and ``linked_by`` (the seeds that link
  a paper found by expansion) are present when known.
- ``stopped``: ``None`` while the run goes on; ``{reasons, round, judged}`` once ``session report``
  closed it (a later round re-opens it).

Verdict rule (computed, never asked): ``relevant`` when every ``must`` criterion is graded ≥ 1 and the
mean over all criteria is ≥ 1.0; ``partial`` when some criterion is ≥ 1; else ``out``.

Stop rule (``stop_state``; the agent decides): ``suggest_stop`` when nothing is pending and the last
round that had new candidates produced none judged ``relevant`` (``last_round_no_relevant``, any kind),
or ``MAX_ROUNDS`` ``search`` / ``expand`` rounds were done (``lookup`` / ``newer`` rounds do not count),
or ``MAX_JUDGED`` candidates were judged.

Every read validates the file (``validate``: key set, types, criteria, round / candidate references,
verdicts); a broken file is a ``BadSession`` (exit 2) naming the field.

Writes are atomic (temporary file, ``fsync``, ``os.replace``) and every read-modify-write holds an
exclusive ``fcntl.flock`` on ``sessions/<sid>/.lock``, so two commands on one session never lose an
update; a reader never sees a torn file (the directory is fsynced after the rename).
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

__all__ = ["SCHEMA", "MAX_ROUNDS", "MAX_JUDGED", "MAX_CRITERIA", "MAX_SEEDS", "SessionError", "SessionNotFound",
           "BadInput", "session_path", "start", "load", "add_candidates", "judge", "verdict", "mean_grade",
           "relevant", "pending", "judged", "stop_state", "summary", "report", "mark_stopped", "check_sid",
           "parse_judgments", "validate", "BadSession", "pending_view", "choose_seeds", "note_seeds",
           "SOURCES", "KINDS", "is_ext", "ext_ref", "ext_tokens", "note_newer", "add_fetched", "remove_fetched",
           "LOCAL_KINDS"]

SCHEMA = "paperparse-find-session/1"
MAX_ROUNDS = 5
MAX_JUDGED = 150
MAX_CRITERIA = 6
MAX_SEEDS = 20
MAX_TEXT = 2000  # a need or a criterion's text
SOURCES = ("search", "expand", "s2", "openalex")
KINDS = ("search", "expand", "lookup", "newer")
LOCAL_KINDS = ("search", "expand")  # the rounds MAX_ROUNDS counts
REF_ORDER = ("arxiv", "doi", "s2", "openalex", "acl")
VERDICTS = ("relevant", "partial", "out")
_SID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_CID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
KEYS = frozenset({"schema", "need", "criteria", "rounds", "candidates", "stopped", "seeds_tried", "newer_tried",
                  "fetched"})
ROUND_KEYS = frozenset({"n", "kind", "queries", "new_candidates", "seeds"})
CAND_KEYS = frozenset({"first_round", "sources", "rrf", "judgments", "verdict"})
CAND_OPTIONAL = frozenset({"title", "linked_by", "ext"})
EXT_KEYS = frozenset({"work_id", "year", "ids"})


def is_ext(key) -> bool:
    """An external candidate key (``x:<work_id>``)."""
    return isinstance(key, str) and key.startswith("x:")


def ext_ref(key: str, cand: dict) -> str:
    """R14: an ``x:`` candidate's first identifier in the order arxiv, doi, s2, openalex, acl, written
    ``scheme:value`` (normalised by ``lit.ids``); without any identifier the key itself."""
    from ..lit.ids import norm_ident

    ids = (cand.get("ext") or {}).get("ids") or {}
    for s in REF_ORDER:
        v = norm_ident(s, ids.get(s)) if ids.get(s) else None
        if v:
            return f"{s}:{v}"
    return key


def ext_tokens(cand: dict) -> list[str]:
    """Every identifier of an ``x:`` candidate as ``scheme:value`` (normalised), ``REF_ORDER`` first."""
    from ..lit.ids import SCHEMES, norm_ident

    ids = (cand.get("ext") or {}).get("ids") or {}
    out = []
    for s in (*REF_ORDER, *[x for x in SCHEMES if x not in REF_ORDER]):
        v = norm_ident(s, ids.get(s)) if ids.get(s) else None
        if v:
            out.append(f"{s}:{v}")
    return out


class SessionError(Exception):
    code = "usage"
    exit_code = 2

    def __init__(self, message: str, **extra):
        super().__init__(message)
        self.extra = extra


class SessionNotFound(SessionError):
    code = "not_found"
    exit_code = 3


class BadSession(SessionError):
    """A session file that is not a valid ``SCHEMA`` file; ``extra["field"]`` names the field (exit 2)."""

    code = "bad_session"
    exit_code = 2

    def __init__(self, field: str, message: str, **extra):
        super().__init__(f"session file {field}: {message}", field=field, **extra)


class BadInput(SessionError):
    """Malformed input; ``extra["field"]`` names the offending field (exit 2)."""

    code = "bad_input"
    exit_code = 2

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}", field=field)


def check_sid(sid) -> str:
    if not isinstance(sid, str) or not _SID_RE.fullmatch(sid):
        raise BadInput("session", f"a session id is 1-80 characters of letters, digits, '_', '.', '-' "
                                  f"(not starting with '.' or '-'): {sid!r}")
    return sid


def session_path(corpus: Path, sid: str) -> Path:
    return Path(corpus) / "sessions" / check_sid(sid) / "find.json"


# --- file I/O -------------------------------------------------------------------------------------

def _write_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    data = (json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path: Path, sid: str) -> dict:
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SessionNotFound(f"no find session {sid!r} (expected {path}); start one with `session start`",
                              session=sid) from None
    except ValueError as e:  # UnicodeDecodeError included
        raise BadSession("file", f"{path} is not UTF-8 JSON ({e})", session=sid) from None
    validate(s, session=sid)
    return s


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _str_list(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) and x for x in v)


def validate(s, **extra) -> dict:
    """Raise ``BadSession`` naming the first broken field: the key set, types, the criteria, rounds
    numbered 1..n whose new candidates exist, candidates whose first round exists and lists them, grades
    in {0, 1, 2} for known criteria, and verdicts equal to the verdict rule's."""
    def bad(field, msg):
        raise BadSession(field, msg, **extra)

    if not isinstance(s, dict):
        bad("file", "not a JSON object")
    if s.get("schema") != SCHEMA:
        bad("schema", f"expected {SCHEMA!r}")
    # migration on read: files from before seeds / seeds_tried (PKG-183) and kind / newer_tried / fetched
    s.setdefault("seeds_tried", [])
    s.setdefault("newer_tried", [])
    s.setdefault("fetched", [])
    if isinstance(s.get("rounds"), list):
        for r in s["rounds"]:
            if isinstance(r, dict):
                r.setdefault("seeds", [])
                if "kind" not in r:
                    r["kind"] = "search" if r.get("queries") else "expand"
    for k in sorted(KEYS - set(s)):
        bad(k, "missing")
    for k in sorted(set(s) - KEYS):
        bad(k, "unknown key")
    if not isinstance(s["need"], str) or not s["need"].strip():
        bad("need", "a non-empty string")
    try:
        crit = _check_criteria(s["criteria"])
    except BadInput as e:
        bad(e.extra["field"], str(e).split(": ", 1)[-1])
    if crit != s["criteria"] or any(set(c) != {"id", "text", "must"} for c in s["criteria"]):
        bad("criteria", "every criterion is {id, text, must} as written by `session start`")
    ids = {c["id"] for c in crit}
    if not isinstance(s["rounds"], list):
        bad("rounds", "a list")
    cands = s["candidates"]
    if not isinstance(cands, dict):
        bad("candidates", "an object {paper_id: candidate}")
    first_in: dict = {}
    for i, r in enumerate(s["rounds"]):
        f = f"rounds[{i}]"
        if not isinstance(r, dict) or set(r) != ROUND_KEYS:
            bad(f, f"an object with exactly {sorted(ROUND_KEYS)}")
        if r["n"] != i + 1 or not _is_int(r["n"]):
            bad(f"{f}.n", f"must be {i + 1}")
        if r["kind"] not in KINDS:
            bad(f"{f}.kind", f"one of {KINDS}")
        for k in ("queries", "new_candidates", "seeds"):
            if not (isinstance(r[k], list) and (not r[k] or _str_list(r[k]))):
                bad(f"{f}.{k}", "a list of non-empty strings")
        for p in r["new_candidates"]:
            if p not in cands:
                bad(f"{f}.new_candidates", f"{p!r} is not a candidate")
            if p in first_in:
                bad(f"{f}.new_candidates", f"{p!r} is new in two rounds")
            first_in[p] = r["n"]
    for p, c in cands.items():
        f = f"candidates.{p}"
        if not isinstance(p, str) or not p or not isinstance(c, dict):
            bad(f, "an object under a non-empty paper id")
        if CAND_KEYS - set(c) or set(c) - CAND_KEYS - CAND_OPTIONAL:
            bad(f, f"keys {sorted(CAND_KEYS)} plus optional {sorted(CAND_OPTIONAL)}")
        if first_in.get(p) != c["first_round"]:
            bad(f"{f}.first_round", "does not match the round that lists it as new")
        if not (_str_list(c["sources"]) and c["sources"] and set(c["sources"]) <= set(SOURCES)
                and len(set(c["sources"])) == len(c["sources"])):
            bad(f"{f}.sources", f"a non-empty list of distinct {SOURCES}")
        if c["rrf"] is not None and (isinstance(c["rrf"], bool) or not isinstance(c["rrf"], (int, float))):
            bad(f"{f}.rrf", "a number or null")
        j = c["judgments"]
        if not isinstance(j, dict) or any(k not in ids or not _is_int(v) or v not in (0, 1, 2) for k, v in j.items()):
            bad(f"{f}.judgments", "{criterion_id: 0|1|2} for known criteria")
        if c["verdict"] not in (*VERDICTS, None) or c["verdict"] != verdict(crit, j):
            bad(f"{f}.verdict", "not the verdict rule's value for its judgments")
        if "title" in c and not isinstance(c["title"], str):
            bad(f"{f}.title", "a string")
        if "linked_by" in c and not (isinstance(c["linked_by"], list) and all(isinstance(x, dict) for x in c["linked_by"])):
            bad(f"{f}.linked_by", "a list of objects")
        _check_ext(p, c, f, bad)
    for k in ("seeds_tried", "newer_tried", "fetched"):
        if not (isinstance(s[k], list) and (not s[k] or _str_list(s[k]))):
            bad(k, "a list of paper ids")
    for p in s["fetched"]:
        if p not in cands:
            bad("fetched", f"{p!r} is not a candidate")
    if s["stopped"] is not None and not isinstance(s["stopped"], dict):
        bad("stopped", "null or an object")
    return s


def _check_ext(p: str, c: dict, f: str, bad) -> None:
    from ..lit.ids import WORK_ID_RE

    if not is_ext(p):
        if "ext" in c:
            bad(f"{f}.ext", "only an external (x:) candidate carries ext")
        return
    e = c.get("ext")
    if not isinstance(e, dict) or set(e) != EXT_KEYS:
        bad(f"{f}.ext", f"an x: candidate carries ext {{{', '.join(sorted(EXT_KEYS))}}}")
    if not (isinstance(e["work_id"], str) and WORK_ID_RE.fullmatch(e["work_id"]) and p == "x:" + e["work_id"]):
        bad(f"{f}.ext.work_id", "a work id equal to the key without 'x:'")
    if e["year"] is not None and not _is_int(e["year"]):
        bad(f"{f}.ext.year", "an integer or null")
    if not (isinstance(e["ids"], dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in e["ids"].items())):
        bad(f"{f}.ext.ids", "an object of strings")


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.parent / ".lock", "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def load(corpus: Path, sid: str) -> dict:
    return _read(session_path(corpus, sid), sid)


def _update(corpus: Path, sid: str, fn):
    """``fn(session) -> result`` under the session's lock; the session is written back atomically."""
    path = session_path(corpus, sid)
    if not path.is_file():
        _read(path, sid)  # raises SessionNotFound (without creating the directory)
    with _locked(path):
        s = _read(path, sid)
        res = fn(s)
        _write_atomic(path, s)
    return res


# --- start ----------------------------------------------------------------------------------------

def _check_criteria(criteria) -> list[dict]:
    if not isinstance(criteria, list) or not 1 <= len(criteria) <= MAX_CRITERIA:
        raise BadInput("criteria", f"a list of 1 to {MAX_CRITERIA} criteria")
    out, ids = [], set()
    for i, c in enumerate(criteria):
        f = f"criteria[{i}]"
        if isinstance(c, str):
            c = {"text": c}
        if not isinstance(c, dict):
            raise BadInput(f, "an object {id?, text, must?}")
        unknown = set(c) - {"id", "text", "must"}
        if unknown:
            raise BadInput(f"{f}.{sorted(unknown)[0]}", "unknown field (fields: id, text, must)")
        text = c.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            raise BadInput(f"{f}.text", f"a non-empty string of at most {MAX_TEXT} characters")
        cid = c.get("id", f"c{i + 1}")
        if not isinstance(cid, str) or not _CID_RE.fullmatch(cid):
            raise BadInput(f"{f}.id", "1-32 letters, digits, '_', '.', '-'")
        if cid in ids:
            raise BadInput(f"{f}.id", f"duplicate criterion id {cid!r}")
        must = c.get("must", False)
        if not isinstance(must, bool):
            raise BadInput(f"{f}.must", "true or false")
        ids.add(cid)
        out.append({"id": cid, "text": text.strip(), "must": must})
    if not any(c["must"] for c in out):
        raise BadInput("criteria", "at least one criterion must have \"must\": true")
    return out


def start(corpus: Path, need: str, criteria, sid: str | None = None) -> dict:
    """Create a session; ``SessionError`` (exit 2) when ``sid`` exists or the input is malformed."""
    if not isinstance(need, str) or not need.strip() or len(need) > MAX_TEXT:
        raise BadInput("need", f"a non-empty string of at most {MAX_TEXT} characters")
    crit = _check_criteria(criteria)
    sid = check_sid(sid) if sid is not None else "f-" + uuid.uuid4().hex[:12]
    path = session_path(corpus, sid)
    s = {"schema": SCHEMA, "need": need.strip(), "criteria": crit, "rounds": [], "candidates": {}, "stopped": None,
         "seeds_tried": [], "newer_tried": [], "fetched": []}
    with _locked(path):
        if path.exists():
            raise SessionError(f"find session {sid!r} exists ({path}); choose another --session", session=sid)
        _write_atomic(path, s)
    return {"session": sid, "path": str(path), **s}


# --- candidates -----------------------------------------------------------------------------------

def add_candidates(corpus: Path, sid: str, items: list[dict], *, source: str | None = None, queries: list[str],
                   seeds: list[str] | None = None, kind: str | None = None) -> dict:
    """Record one round. ``items``: ``[{paper_id, rrf?, title?, linked_by?, sources?, ext?}]`` in the
    round's order (``sources``: the item's own sources, else ``[source]``; ``ext``: required for an ``x:``
    key). Papers judged in the meantime are dropped from the round's output (``returned``); papers already
    in the session gain the sources and keep their first round. ``kind``: the round's kind (default
    ``search`` for source ``search``, else ``expand``). ``seeds``: the round's seeds (an expansion's are
    added to ``seeds_tried``). A call that brings no new candidate records no round (``round`` None;
    ``returned`` still lists the unjudged papers it showed). Returns ``{round, new, returned}``."""
    if source is not None and source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    kind = kind or ("search" if source == "search" else "expand")
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    for it in items:
        srcs = it.get("sources") or ([source] if source else [])
        if not srcs or any(x not in SOURCES for x in srcs):
            raise ValueError(f"sources of {it.get('paper_id')!r} must be within {SOURCES}")
        if is_ext(it["paper_id"]) != ("ext" in it):
            raise ValueError(f"{it['paper_id']!r}: ext is given exactly for x: keys")

    def fn(s):
        n = len(s["rounds"]) + 1
        cands = s["candidates"]
        new, returned = [], []
        for it in items:
            pid = it["paper_id"]
            srcs = list(dict.fromkeys(it.get("sources") or [source]))
            c = cands.get(pid)
            if c is None:
                c = cands[pid] = {"first_round": n, "sources": srcs, "rrf": it.get("rrf"), "judgments": {},
                                  "verdict": None}
                if it.get("title"):
                    c["title"] = it["title"]
                if "ext" in it:
                    c["ext"] = it["ext"]
                new.append(pid)
            else:
                if c["verdict"] is not None:
                    continue  # judged meanwhile: never shown again
                for x in srcs:
                    if x not in c["sources"]:
                        c["sources"].append(x)
                if "ext" in it:  # identifiers learnt later (the key and work id never change)
                    for k, v in it["ext"]["ids"].items():
                        c["ext"]["ids"].setdefault(k, v)
                    if c["ext"]["year"] is None:
                        c["ext"]["year"] = it["ext"]["year"]
                if it.get("rrf") is not None and (c.get("rrf") is None or it["rrf"] > c["rrf"]):
                    c["rrf"] = it["rrf"]
                if it.get("title") and not c.get("title"):
                    c["title"] = it["title"]
            if it.get("linked_by"):
                have = c.setdefault("linked_by", [])
                for x in it["linked_by"]:
                    if x not in have:
                        have.append(x)
            returned.append(pid)
        tried = "newer_tried" if kind == "newer" else "seeds_tried"
        if kind in ("expand", "newer"):
            for p in seeds or []:
                if p not in s[tried]:
                    s[tried].append(p)
        if not new:
            return {"round": None, "new": [], "returned": returned}
        s["rounds"].append({"n": n, "kind": kind, "queries": list(queries), "new_candidates": new,
                            "seeds": list(seeds or [])})
        s["stopped"] = None
        return {"round": n, "new": new, "returned": returned}

    return _update(corpus, sid, fn)


# --- judging --------------------------------------------------------------------------------------

def mean_grade(criteria: list[dict], judgments: dict) -> float | None:
    if not judgments or any(c["id"] not in judgments for c in criteria):
        return None
    return sum(judgments[c["id"]] for c in criteria) / len(criteria)


def verdict(criteria: list[dict], judgments: dict) -> str | None:
    """The verdict rule; ``None`` until every criterion is graded."""
    m = mean_grade(criteria, judgments)
    if m is None:
        return None
    if all(judgments[c["id"]] >= 1 for c in criteria if c["must"]) and m >= 1.0:
        return "relevant"
    if any(judgments[c["id"]] >= 1 for c in criteria):
        return "partial"
    return "out"


def parse_judgments(rows, criteria: list[dict], candidates: dict) -> list[tuple[str, dict]]:
    """Validate ``[{paper_id, judgments: {criterion_id: 0|1|2}}]``; ``BadInput`` names the field."""
    if isinstance(rows, dict) and set(rows) == {"judgments"} and isinstance(rows["judgments"], list):
        rows = rows["judgments"]
    if not isinstance(rows, list) or not rows:
        raise BadInput("input", "a non-empty JSON list of {paper_id, judgments}")
    ids = [c["id"] for c in criteria]
    out, seen = [], set()
    for i, r in enumerate(rows):
        f = f"[{i}]"
        if not isinstance(r, dict):
            raise BadInput(f, "an object {paper_id, judgments}")
        unknown = set(r) - {"paper_id", "judgments", "note"}
        if unknown:
            raise BadInput(f"{f}.{sorted(unknown)[0]}", "unknown field (fields: paper_id, judgments, note)")
        pid = r.get("paper_id")
        if not isinstance(pid, str) or not pid:
            raise BadInput(f"{f}.paper_id", "a paper id string")
        if pid not in candidates:
            raise BadInput(f"{f}.paper_id", f"{pid!r} is not a candidate of this session (judge papers the "
                                            f"session showed)")
        if pid in seen:
            raise BadInput(f"{f}.paper_id", f"{pid!r} appears twice")
        seen.add(pid)
        j = r.get("judgments")
        if not isinstance(j, dict):
            raise BadInput(f"{f}.judgments", f"an object with a grade for each criterion {ids}")
        for cid, g in j.items():
            if cid not in ids:
                raise BadInput(f"{f}.judgments.{cid}", f"unknown criterion; criteria: {ids}")
            if not isinstance(g, int) or isinstance(g, bool) or g not in (0, 1, 2):
                raise BadInput(f"{f}.judgments.{cid}", "grade must be 0, 1 or 2")
        missing = [cid for cid in ids if cid not in j]
        if missing:
            raise BadInput(f"{f}.judgments.{missing[0]}", "missing grade (grade every criterion: 0, 1 or 2)")
        out.append((pid, {cid: j[cid] for cid in ids}))
    return out


def judge(corpus: Path, sid: str, rows) -> dict:
    """Record the agent's grades (a re-judgment replaces the earlier one). Returns per-paper verdicts."""
    def fn(s):
        parsed = parse_judgments(rows, s["criteria"], s["candidates"])
        res = []
        for pid, j in parsed:
            c = s["candidates"][pid]
            c["judgments"] = j
            c["verdict"] = verdict(s["criteria"], j)
            res.append({"paper_id": pid, "verdict": c["verdict"], "mean": round(mean_grade(s["criteria"], j), 4)})
        return res

    return _update(corpus, sid, fn)


# --- views ----------------------------------------------------------------------------------------

def _rank_key(s: dict, pid: str):
    c = s["candidates"][pid]
    m = mean_grade(s["criteria"], c["judgments"]) or 0.0
    must = sum(c["judgments"].get(x["id"], 0) for x in s["criteria"] if x["must"])
    return (-m, -must, c["first_round"], -(c.get("rrf") or 0.0), pid)


def relevant(s: dict, limit: int | None = None) -> list[str]:
    """Papers judged ``relevant``, best first (mean grade, then must grades, first round, fused score, id)."""
    ids = sorted((p for p, c in s["candidates"].items() if c["verdict"] == "relevant"), key=lambda p: _rank_key(s, p))
    return ids if limit is None else ids[:limit]


def judged(s: dict) -> list[str]:
    return sorted(p for p, c in s["candidates"].items() if c["verdict"] is not None)


def pending(s: dict) -> list[str]:
    """Candidates not judged yet, in the order they were first recorded (round, then fused score)."""
    return sorted((p for p, c in s["candidates"].items() if c["verdict"] is None),
                  key=lambda p: (s["candidates"][p]["first_round"], -(s["candidates"][p].get("rrf") or 0.0), p))


def choose_seeds(s: dict, limit: int = MAX_SEEDS) -> list[str]:
    """Relevant papers to expand from, best first; papers never used as seeds come before used ones."""
    used = set(s["seeds_tried"]) | {p for r in s["rounds"] if r["kind"] == "expand" for p in r["seeds"]}
    rel = relevant(s)
    return ([p for p in rel if p not in used] + [p for p in rel if p in used])[:limit]


def note_seeds(corpus: Path, sid: str, seeds: list[str]) -> None:
    """Add ``seeds`` to ``seeds_tried`` (an expansion attempt that wrote no round)."""
    def fn(s):
        for p in seeds:
            if p not in s["seeds_tried"]:
                s["seeds_tried"].append(p)
    _update(corpus, sid, fn)


def note_newer(corpus: Path, sid: str, seeds: list[str]) -> None:
    """Add ``seeds`` to ``newer_tried`` (a ``session newer`` call, round or not)."""
    def fn(s):
        for p in seeds:
            if p not in s["newer_tried"]:
                s["newer_tried"].append(p)
    _update(corpus, sid, fn)


def remove_fetched(corpus: Path, sid: str, key: str) -> None:
    """Release a ``fetched`` slot reserved by ``session fetch`` when nothing was fetched."""
    def fn(s):
        if key in s["fetched"]:
            s["fetched"].remove(key)
    _update(corpus, sid, fn)


def add_fetched(corpus: Path, sid: str, key: str) -> None:
    """Count ``key`` against the session's fetch limit (downloaded or parsed into the session corpus)."""
    def fn(s):
        if key not in s["candidates"]:
            raise BadInput("key", f"{key!r} is not a candidate of this session")
        if key not in s["fetched"]:
            s["fetched"].append(key)
    _update(corpus, sid, fn)


def pending_view(s: dict) -> list[dict]:
    """Every pending candidate with what the agent needs to judge it again after a lost output."""
    out = []
    for p in pending(s):
        c = s["candidates"][p]
        row = {"paper_id": p, "title": c.get("title"), "round": c["first_round"], "sources": c["sources"]}
        if c.get("linked_by"):
            row["linked_by"] = c["linked_by"]
        out.append(row)
    return out


def stop_state(s: dict) -> dict:
    reasons = []
    cands = s["candidates"]
    with_new = [r for r in s["rounds"] if r["new_candidates"]]
    last = with_new[-1] if with_new else None
    nothing_pending = all(c["verdict"] is not None for c in cands.values())
    last_complete = last is not None and all(cands[p]["verdict"] is not None for p in last["new_candidates"])
    if nothing_pending and last is not None and \
            not any(cands[p]["verdict"] == "relevant" for p in last["new_candidates"]):
        reasons.append("last_round_no_relevant")
    if sum(1 for r in s["rounds"] if r["kind"] in LOCAL_KINDS) >= MAX_ROUNDS:
        reasons.append("max_rounds")
    if len(judged(s)) >= MAX_JUDGED:
        reasons.append("max_judged")
    return {"suggest_stop": bool(reasons), "stop_reasons": reasons,
            "last_round_complete": last_complete if last is not None else None}


def summary(s: dict, sid: str) -> dict:
    v = {x: 0 for x in VERDICTS}
    for c in s["candidates"].values():
        if c["verdict"] is not None:
            v[c["verdict"]] += 1
    st = stop_state(s)
    pend = pending(s)
    if pend:
        nxt = f"judge the {len(pend)} pending candidates (judge --json -)"
    elif st["suggest_stop"]:
        nxt = "stop: write the answer from `session report`"
    elif not s["rounds"]:
        nxt = "session search with 2-3 phrasings"
    else:
        nxt = ("session expand (citations of the relevant papers), then a new session search with phrasings "
               "taken from the relevant papers")
        kinds = {r["kind"] for r in s["rounds"]}
        if "search" in kinds and "lookup" not in kinds:
            nxt += "; session lookup (the same phrasings on Semantic Scholar / OpenAlex)"
        if v["relevant"] and not set(relevant(s)) <= set(s["newer_tried"]):
            nxt += "; session newer (newer papers citing the relevant ones)"
    ext = {"lookup_rounds": sum(1 for r in s["rounds"] if r["kind"] == "lookup"),
           "newer_rounds": sum(1 for r in s["rounds"] if r["kind"] == "newer"), "fetched": len(s["fetched"])}
    return {"session": sid, "need": s["need"], "criteria": s["criteria"], "rounds": len(s["rounds"]),
            "candidates": len(s["candidates"]), "judged": sum(v.values()), "pending": len(pend), **v, **st,
            "limits": {"max_rounds": MAX_ROUNDS, "max_judged": MAX_JUDGED}, "external": ext,
            "stopped": s["stopped"], "next": nxt}


def mark_stopped(corpus: Path, sid: str) -> dict:
    def fn(s):
        st = stop_state(s)
        s["stopped"] = {"reasons": st["stop_reasons"] or ["agent"], "round": len(s["rounds"]),
                        "judged": len(judged(s))}
        return s

    return _update(corpus, sid, fn)


def report(s: dict, sid: str) -> dict:
    rounds = {r["n"]: r for r in s["rounds"]}

    def found(c):
        r = rounds.get(c["first_round"]) or {}
        how = {"round": c["first_round"], "sources": c["sources"]}
        if r.get("queries"):
            how["queries"] = r["queries"]
        if c.get("linked_by"):
            how["linked_by"] = c["linked_by"]
        return how

    def row(pid):
        c = s["candidates"][pid]
        m = mean_grade(s["criteria"], c["judgments"])
        out = {"paper_id": pid, "title": c.get("title"), "verdict": c["verdict"], "grades": c["judgments"],
               "mean": None if m is None else round(m, 4), "found_by": found(c)}
        if is_ext(pid):
            out["ids"] = c["ext"]["ids"]
            out["ref"] = ext_ref(pid, c)
        return out

    part = sorted((p for p, c in s["candidates"].items() if c["verdict"] == "partial"), key=lambda p: _rank_key(s, p))
    st = stop_state(s)
    return {"session": sid, "need": s["need"], "criteria": s["criteria"],
            "relevant": [row(p) for p in relevant(s)], "partial": [row(p) for p in part],
            "rounds": [{"n": r["n"], "kind": r["kind"], "queries": r["queries"],
                        "seeds": r["seeds"],
                        "new_candidates": len(r["new_candidates"]),
                        "relevant": sum(1 for p in r["new_candidates"]
                                        if s["candidates"][p]["verdict"] == "relevant")} for r in s["rounds"]],
            "judged": len(judged(s)), "pending": len(pending(s)), **st, "stopped": s["stopped"],
            "note": "titles are as the search showed them; grades are the agent's own judgments"}
