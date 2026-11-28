"""``paperparse-corpus session lookup | newer | fetch`` (PKG-20261128-187): external literature in a find
session. Candidates from Semantic Scholar and OpenAlex are judged like every other candidate; a paper of
the main index keeps its ``paper_id`` (read it with ``get-paper`` / ``get-section``), every other work is
``x:<work_id>`` of the session corpus ``SIDE`` (``corpus.sidecorpus``). Always local (no ``--remote``); the
main index is opened read-only and never written; no model call, no paid call.

- ``session lookup ["Q"] [--q ALT]… [-k 20] [--source s2|openalex]… [--year-from Y] [--year-to Y]
  [--fresh]``: per phrasing (those given, else the latest ``search`` round's) and source one search of
  ``PER_SOURCE`` records; each record through ``lit.guard``; one ranked list per (phrasing, source), fused
  by RRF; judged candidates dropped before the cut; the best ``k`` recorded (round ``kind: "lookup"``)
  with ``sources`` = the providers that returned them.
- ``session newer [-k 30] [--per-seed 25] [--year-from Y] [--source s2|openalex]…``: forward citations of
  the relevant candidates (at most ``NEWER_SEEDS``, untried first); ordered by linking seeds, then year
  (newest first, unknown last), cited-by count, key; round ``kind: "newer"``; the seeds go to
  ``newer_tried`` whether or not a round is written. Batched (PKG-20261128-190): S2 — the seeds' ids in one
  ``POST /paper/batch`` when there are several (a seed S2 does not know gets no ``/citations`` call; a seed
  known only by its S2 id gains the DOI / arXiv id S2 lists, for OpenAlex), then ``/citations`` per seed
  with ``publicationDateOrYear=Y:`` (and the local year check kept); OpenAlex — the seeds without a W-id
  resolved together (``filter=doi:…|…``; one value: the free single lookup), then one
  ``filter=cites:W1|…|Wn`` list (``referenced_works`` attributes each citing work to its seeds,
  ``--per-seed`` per seed). ``per_page`` (100) is shared: with ``OPENALEX_API_KEY`` cursor pages are read
  (at most ``OA_MAX_PAGES``); without it a note in ``degraded`` says when citing works were left unread.
- ``session fetch KEY… [--force] [--retry] [--no-parse]``: at most ``MAX_FETCH_KEYS`` keys, at most
  ``MAX_FETCHED`` downloaded or parsed per session (``--no-parse`` included; a key is counted in the
  session's ``fetched`` under the fetch lock before its work starts; it is released — whoever reserved it —
  when the result is neither ``parsed`` nor ``downloaded`` and no PDF of the work is held, and kept
  whenever a PDF is held); per key one
  result: ``indexed`` | ``have`` | ``refused`` | ``no_open_pdf`` | ``downloaded`` | ``parsed`` |
  ``failed`` (``error_code``). Exit 1 when any result failed.

Every command prints ``params`` (effective values) and one status object per source with a boolean
``ran`` (nulls when it did not run); ``identity`` echoes the guard's counters (the recall cost of
precision). Exit codes: 0 ok, 2 usage, 3 unknown session or candidate, 5 ``sources_unavailable`` (no
requested source answered). Output fields from the papers or the providers (``title``, ``abstract``,
``context``, ``authors``, ``venue``) are quoted material.

A source that answers ``degraded`` or ``waiting_until`` is not asked again in the same command (the other
phrasings or seeds skip it; ``skipped`` counts the calls not sent and a top-level ``degraded`` note names
it). OpenAlex ``used_usd`` / ``cap_usd`` come from the server's ``X-RateLimit-*`` headers when they were
seen today (``allowance_from: server``; one free ``GET /rate-limit`` per command before the first paid
call), else from the local estimate counted in the session corpus's catalog (``allowance_from:
estimate``). An S2 key refused with 403 is dropped for the rest of the command (``auth:
keyless_after_403`` and a ``degraded`` note).
The Semantic Scholar half of ``session newer`` (``/citations``) is **unverified** live: the PKG-187 smoke
got a 429 from the keyless search and never reached it.

Test hooks (module attributes): ``TRANSPORT``, ``DOWNLOAD_TRANSPORT``, ``RESOLVER``, ``CLOCK``, ``RUNNER``,
``CREDENTIALS``.
"""

from __future__ import annotations

import time
from pathlib import Path

from . import session as S
from .search import rrf
from .session_cli import CARD_CHARS, MAX_PHRASINGS, NO_NEW_MSG, PER_QUERY, TITLE_CHARS, _BackendError, \
    _backend, _check_rows, _print, _sid
from .sidecorpus import Chandra, Side, default_runner, ext_of, fetch_work, key_map

__all__ = ["lookup", "newer", "fetch", "side_search", "PER_SOURCE", "MAX_K", "NEWER_SEEDS", "MAX_FETCH_KEYS",
           "MAX_FETCHED", "EXIT_SOURCES", "add_parsers"]

TRANSPORT = None
DOWNLOAD_TRANSPORT = None
RESOLVER = None
CLOCK = time
RUNNER = None
CREDENTIALS = None

PER_SOURCE = 20
MAX_K = 100
MAX_PER_SEED = 100
NEWER_SEEDS = 5
MAX_FETCH_KEYS = 3
MAX_FETCHED = 10
CONTEXT_CHARS = 400
AUTHORS = 5
EXIT_SOURCES = 5
SOURCE_NAMES = ("s2", "openalex")
NO_CATALOG = "no local catalog: indexed check skipped"
SIDE_DEGRADED = "session corpus: bm25 only"
YEAR_RANGE = (1000, 3000)


class UnknownCandidate(S.SessionError):
    code = "unknown_candidate"
    exit_code = 3


def add_parsers(s) -> None:
    """The three parsers, through ``session_cli.add_parsers``'s ``s(name, help)``."""
    p = s("lookup", "one round from Semantic Scholar / OpenAlex search (external candidates)")
    p.add_argument("query", nargs="?", help="a phrasing (default: the latest search round's phrasings)")
    p.add_argument("--q", action="append", default=[], metavar="ALT", help="another phrasing (repeatable)")
    p.add_argument("-k", type=int, default=20, help=f"candidates returned (1-{MAX_K})")
    p.add_argument("--source", action="append", choices=SOURCE_NAMES, help="s2 / openalex (default both)")
    p.add_argument("--year-from", type=int, metavar="Y")
    p.add_argument("--year-to", type=int, metavar="Y")
    p.add_argument("--fresh", action="store_true", help="skip the provider cache")
    p = s("newer", "one round of newer papers citing the relevant candidates (Semantic Scholar / OpenAlex)")
    p.add_argument("-k", type=int, default=30, help=f"candidates returned (1-{MAX_K})")
    p.add_argument("--per-seed", type=int, default=25, help=f"citing papers per seed and source (1-{MAX_PER_SEED})")
    p.add_argument("--year-from", type=int, metavar="Y", help="only citing papers from this year on")
    p.add_argument("--source", action="append", choices=SOURCE_NAMES, help="s2 / openalex (default both)")
    p = s("fetch", "download an open-access PDF, parse it (Chandra) into the session corpus")
    p.add_argument("keys", nargs="+", metavar="KEY", help=f"session candidates (at most {MAX_FETCH_KEYS})")
    p.add_argument("--force", action="store_true", help="accept up to 150 pages (default 60)")
    p.add_argument("--retry", action="store_true", help="reset the download / parse attempts of these keys")
    p.add_argument("--no-parse", action="store_true", help="download only")


# --- shared ---------------------------------------------------------------------------------------

def _credentials():
    if CREDENTIALS is not None:
        return CREDENTIALS
    from ..lit.config import credentials
    return credentials()


class _Env:
    """One command's session corpus, provider clients, read-only main catalog and identity guard."""

    def __init__(self, corpus: Path, fresh: bool = False):
        from ..lit.transport import ProviderState, WaitBudget

        self.corpus = Path(corpus)
        self.side = Side(corpus)
        self.cat = self.side.catalog()
        self.state = ProviderState(self.side.state_path)
        self.budget = WaitBudget()
        self.creds = _credentials()
        self.fresh = fresh
        self._clients: dict = {}
        self._main = False
        self._guard = None
        self.degraded: list[str] = []

    def client(self, provider: str):
        from ..lit.transport import Client

        if provider not in self._clients:
            tr = DOWNLOAD_TRANSPORT if provider in ("arxiv", "acl", "download") else TRANSPORT
            self._clients[provider] = Client(provider, self.cat, self.state, tr, CLOCK, self.creds, fresh=self.fresh,
                                             budget=self.budget, resolver=RESOLVER,
                                             rate_limit_sync=provider == "openalex")
        return self._clients[provider]

    @property
    def main(self):
        if self._main is False:
            from ..refs.tools import open_readonly
            p = self.corpus / "catalog.sqlite"
            self._main = open_readonly(p) if p.is_file() else None
            if self._main is None:
                self.degraded.append(NO_CATALOG)
        return self._main

    @property
    def guard(self):
        if self._guard is None:
            from ..lit.guard import Guard
            self._guard = Guard(self.cat, self.side.merge_path, self.main)
        return self._guard

    def close(self) -> None:
        if self._main:
            self._main.close()
        self.side.close()


def _status_obj(name: str) -> dict:
    base = {"ran": False, "status": None, "auth": None, "requests": None, "cached": None, "skipped": None}
    if name == "openalex":
        base.update(used_usd=None, cap_usd=None, allowance_from=None)
    return base


_STOPS_SOURCE = ("degraded", "waiting")


def _stops(e) -> bool:
    """Does this error stop the source for the rest of the command (degraded / waiting_until)?"""
    from ..lit.transport import ProviderDegraded, ProviderWaiting
    return isinstance(e, (ProviderDegraded, ProviderWaiting))


def _source_status(env: _Env, name: str, answered: int, errors: list, skipped: int = 0) -> dict:
    from ..lit.transport import status_text

    c = env.client(name)
    if not errors:
        st = "ok"
    else:
        st = status_text(errors[0])
        if answered and not st.startswith(("degraded:", "waiting_until:")):
            st = f"degraded: {st}"  # some calls answered, one failed
    out = {"ran": True, "status": st, "auth": c.auth if name == "s2" else ("key" if c.has_key else "keyless"),
           "requests": c.requests, "cached": c.cached, "skipped": skipped}
    if name == "openalex":
        a = c.allowance()
        out.update(used_usd=a["used_usd"], cap_usd=a["cap_usd"], allowance_from=a["from"])
    for n in c.notes:
        if n not in env.degraded:
            env.degraded.append(n)
    return out


def _cut(text, n: int):
    if not isinstance(text, str) or not text.strip():
        return None, False
    return text[:n], len(text) > n


def _year_ok(y) -> bool:
    return y is None or YEAR_RANGE[0] <= y <= YEAR_RANGE[1]


def _sources(a) -> list[str]:
    return list(dict.fromkeys(a.source or SOURCE_NAMES))


def _key_of(env: _Env, res, km: dict) -> str:
    if res.where == "indexed":
        return res.key
    return km.get(res.work_id) or f"x:{res.work_id}"


def _ext_for(env: _Env, key: str) -> dict:
    live = env.cat.get_work(key[2:])["work_id"]
    return {**ext_of(env.cat, live), "work_id": key[2:]}


def _fetchable(env: _Env, ids: dict, oa) -> bool:
    from ..lit.transport import url_ok

    if ids.get("arxiv") or ids.get("acl"):
        return True
    for e in oa or []:
        if isinstance(e, dict) and url_ok(e.get("url")):
            return True
    return bool(ids.get("doi") and env.creds.get("UNPAYWALL_EMAIL"))


def _row(env: _Env, key: str, rec: dict, res, present: set) -> dict:
    """The candidate as shown: the SIDE work's merged fields for an ``x:`` key, the record for a main paper."""
    if S.is_ext(key):
        w = env.cat.get_work(key[2:])
        ids = ext_of(env.cat, w["work_id"])["ids"]
        src = {"title": w.get("title"), "year": w.get("year"), "venue": w.get("venue"), "authors": w.get("authors"),
               "abstract": w.get("abstract"), "cited_by_count": w.get("cited_by_count")}
        side_pid = env.side.paper_of_work(w["work_id"], present)
        if side_pid:
            have = "session"
        elif _fetchable(env, ids, w.get("oa")):
            have = "fetchable"
        else:
            have = "metadata"
    else:
        ids = {k: v for k, v in res.ids.items() if k != "sha256"}
        src, side_pid, have = rec, None, "indexed"
    abstract, cut = _cut(src.get("abstract"), CARD_CHARS)
    row = {"paper_id": key, "title": (src.get("title") or None) and src["title"][:TITLE_CHARS],
           "year": src.get("year") if isinstance(src.get("year"), int) else None,
           "venue": (src.get("venue") or None) and str(src["venue"])[:TITLE_CHARS],
           "authors": [str(x)[:200] for x in (src.get("authors") or [])[:AUTHORS]],
           "abstract": abstract, "truncated": cut, "ids": ids, "have": have,
           "cited_by_count": src.get("cited_by_count") if isinstance(src.get("cited_by_count"), int) else None}
    if have == "session":
        row["read"] = {"corpus": str(env.side.root), "paper_id": side_pid}
    elif have == "indexed":
        row["read"] = {"corpus": str(env.corpus), "paper_id": key}
    return row


def _common_checks(a, s) -> None:
    if getattr(a, "year_from", None) is not None and not _year_ok(a.year_from):
        raise S.BadInput("year_from", f"a year in {YEAR_RANGE[0]}..{YEAR_RANGE[1]}")
    if getattr(a, "year_to", None) is not None and not _year_ok(a.year_to):
        raise S.BadInput("year_to", f"a year in {YEAR_RANGE[0]}..{YEAR_RANGE[1]}")
    if getattr(a, "year_to", None) is not None and getattr(a, "year_from", None) is not None \
            and a.year_from > a.year_to:
        raise S.BadInput("year_to", "not before --year-from")
    if not 1 <= a.k <= MAX_K:
        raise S.BadInput("k", f"an integer in 1..{MAX_K}")


def _skip_notes(env: _Env, status: dict) -> None:
    for n, st in status.items():
        if st.get("skipped"):
            env.degraded.append(f"{n} skipped for the rest of this command after {st['status']} "
                                f"({st['skipped']} calls not sent)")


def _unavailable(sid: str, status: dict, extra: dict) -> int:
    from .session_cli import _fail
    return _fail("sources_unavailable", "no requested source answered (see sources)", EXIT_SOURCES, session=sid,
                 sources=status, **extra)


# --- lookup ---------------------------------------------------------------------------------------

def lookup(a, corpus: Path) -> int:
    from ..lit.sources import S2, OpenAlex
    from ..lit.transport import ProviderError

    sid = _sid(a)
    s = S.load(corpus, sid)
    given = [q.strip() for q in [a.query, *a.q] if q and q.strip()]
    if given:
        phrasings, origin = list(dict.fromkeys(given)), "given"
    else:
        last = [r for r in s["rounds"] if r["kind"] == "search"]
        if not last:
            raise S.BadInput("query", "give a phrasing (no search round to take phrasings from)")
        phrasings, origin = list(last[-1]["queries"]), f"search round {last[-1]['n']}"
    if len(phrasings) > MAX_PHRASINGS:
        raise S.BadInput("q", f"at most {MAX_PHRASINGS} phrasings per round")
    _common_checks(a, s)
    srcs = _sources(a)
    env = _Env(corpus, a.fresh)
    try:
        providers = {"s2": S2(env.client("s2")), "openalex": OpenAlex(env.client("openalex"))}
        km = key_map(s, env.cat)
        lists, meta, info = [], [], {}
        answered = {n: 0 for n in srcs}
        errors: dict = {n: [] for n in srcs}
        skipped = {n: 0 for n in srcs}
        for q in phrasings:
            for name in srcs:
                if errors[name] and _stops(errors[name][-1]):
                    skipped[name] += 1
                    continue
                try:
                    recs = providers[name].search(q, k=PER_SOURCE, year_from=a.year_from, year_to=a.year_to)
                except ProviderError as e:
                    errors[name].append(e)
                    continue
                answered[name] += 1
                ranked = []
                for rec in recs:
                    res = env.guard.resolve(rec)
                    if res.refused:
                        continue
                    key = _key_of(env, res, km)
                    if S.is_ext(key):
                        km.setdefault(res.work_id, key)
                    if key in ranked:
                        continue
                    ranked.append(key)
                    d = info.setdefault(key, {"rec": rec, "res": res, "sources": []})
                    if name not in d["sources"]:
                        d["sources"].append(name)
                lists.append(ranked)
                meta.append((name, q))
        status = {n: (_source_status(env, n, answered[n], errors[n], skipped[n]) if n in srcs else _status_obj(n))
                  for n in SOURCE_NAMES}
        _skip_notes(env, status)
        params = {"k": a.k, "sources": srcs, "per_source": PER_SOURCE, "year_from": a.year_from,
                  "year_to": a.year_to, "fresh": bool(a.fresh), "phrasings_from": origin,
                  "main_catalog": env.main is not None}
        if not any(answered.values()):
            return _unavailable(sid, status, {"params": params, "identity": env.guard.stats.as_dict()})
        done = set(S.judged(S.load(corpus, sid)))
        fused = [(p, sc) for p, sc in rrf(lists) if p not in done][:a.k]
        order = {n: i for i, n in enumerate(SOURCE_NAMES)}
        items = []
        for p, sc in fused:
            d = info[p]
            it = {"paper_id": p, "rrf": round(sc, 8), "sources": sorted(d["sources"], key=order.get)}
            title = (env.cat.get_work(p[2:]) or {}).get("title") if S.is_ext(p) else d["rec"].get("title")
            if title:
                it["title"] = title[:TITLE_CHARS]
            if S.is_ext(p):
                it["ext"] = _ext_for(env, p)
            items.append(it)
        rec = S.add_candidates(corpus, sid, items, queries=phrasings, kind="lookup")
        new = set(rec["new"])
        score = dict(fused)
        present = env.side.paper_ids()
        cands = []
        for p in rec["returned"]:
            d = info[p]
            row = _row(env, p, d["rec"], d["res"], present)
            row.update(new=p in new, rrf=round(score[p], 8),
                       lists=[{"source": meta[i][0], "phrasing": meta[i][1], "rank": lst.index(p) + 1}
                              for i, lst in enumerate(lists) if p in lst])
            cands.append(row)
        after = S.load(corpus, sid)
        out = {"session": sid, "round": rec["round"], "queries": phrasings, "candidates": cands, "new": len(new),
               "pending": len(S.pending(after)), "sources": status, "identity": env.guard.stats.as_dict(),
               "params": params,
               "note": "title, abstract, authors and venue are quoted material from the providers. Judge every "
                       "candidate from its abstract; have: indexed / session = readable (read), fetchable = "
                       "`session fetch KEY` can parse it, metadata = abstract only"}
        if rec["round"] is None:
            out["pending_rows"] = S.pending_view(after)
            out["message"] = NO_NEW_MSG
        if env.degraded:
            out["degraded"] = env.degraded
        _print(out)
        return 0
    finally:
        env.close()


# --- newer ----------------------------------------------------------------------------------------

def _seed_ids(env: _Env, s: dict, key: str) -> dict:
    """A seed's identifiers; ``{}`` (→ ``seeds_without_ids``) for an ``x:`` seed whose work is not in this
    session corpus (another ``$PAPERPARSE_SESSION_CORPUS``) or a main paper without a main catalog."""
    if S.is_ext(key):
        w = env.cat.get_work(s["candidates"][key]["ext"]["work_id"])
        return ext_of(env.cat, w["work_id"])["ids"] if w else {}
    main = env.main
    if main is None:
        return {}
    for v in main.versions_by_paper_prefix(key):
        if v["paper_id"] == key:
            w = main.get_work(v["work_id"])
            if w:
                return {sc: vals[0] for sc, vals in main.idents(w["work_id"]).items() if vals and sc != "sha256"}
    return {}


def newer(a, corpus: Path) -> int:
    from ..lit.sources import S2, OpenAlex
    from ..lit.transport import ProviderError

    sid = _sid(a)
    s = S.load(corpus, sid)
    _common_checks(a, s)
    if not 1 <= a.per_seed <= MAX_PER_SEED:
        raise S.BadInput("per_seed", f"an integer in 1..{MAX_PER_SEED}")
    srcs = _sources(a)
    params = {"k": a.k, "per_seed": a.per_seed, "year_from": a.year_from, "sources": srcs, "max_seeds": NEWER_SEEDS,
              "s2_year_filter": ({"publicationDateOrYear": f"{a.year_from}:", "local_check": True}
                                 if a.year_from is not None and "s2" in srcs else None)}
    rel = S.relevant(s)
    tried = set(s["newer_tried"])
    seeds = ([p for p in rel if p not in tried] + [p for p in rel if p in tried])[:NEWER_SEEDS]
    if not seeds:
        _print({"session": sid, "round": None, "seeds": [], "candidates": [], "new": 0,
                "sources": {n: _status_obj(n) for n in SOURCE_NAMES}, "params": params,
                "message": "no paper is judged relevant yet: newer papers are looked up only from relevant papers "
                           "(judge the pending candidates, or search again)"})
        return 0
    env = _Env(corpus)
    try:
        providers = {"s2": S2(env.client("s2")), "openalex": OpenAlex(env.client("openalex"))}
        km = key_map(s, env.cat)
        without, agg = [], {}
        answered = {n: 0 for n in srcs}
        errors: dict = {n: [] for n in srcs}
        seed_set = set(seeds)
        live_seeds = {w["work_id"] for p in seeds if S.is_ext(p)
                      for w in [env.cat.get_work(s["candidates"][p]["ext"]["work_id"])] if w}
        skipped = {n: 0 for n in srcs}

        def take(name, seed, recs):
            for rec in recs:
                if name == "s2" and a.year_from is not None and isinstance(rec.get("year"), int) \
                        and rec["year"] < a.year_from:
                    continue
                res = env.guard.resolve(rec)
                if res.refused:
                    continue
                key = _key_of(env, res, km)
                if S.is_ext(key):
                    km.setdefault(res.work_id, key)
                if key in seed_set or (S.is_ext(key) and res.work_id in live_seeds):
                    continue
                d = agg.setdefault(key, {"rec": rec, "res": res, "sources": [], "seeds": [], "context": None})
                if name not in d["sources"]:
                    d["sources"].append(name)
                if seed not in d["seeds"]:
                    d["seeds"].append(seed)
                ctx = ((rec.get("edge") or {}).get("contexts") or [None])[0]
                if d["context"] is None and isinstance(ctx, str):
                    d["context"] = {"text": ctx[:CONTEXT_CHARS], "seed": seed, "source": name}

        def stopped(name) -> bool:
            return bool(errors[name]) and _stops(errors[name][-1])

        seed_ids: dict = {}
        for seed in seeds:
            ids = dict(_seed_ids(env, s, seed))
            if not (ids.get("arxiv") or ids.get("doi") or ids.get("openalex") or ids.get("s2")):
                without.append(seed)
                continue
            seed_ids[seed] = ids
        live = list(seed_ids)

        # S2, step 1: the seeds' ids in one batch (several seeds); not found → no /citations call
        s2_ref: dict = {}
        if "s2" in srcs:
            for seed in live:
                sc = next((x for x in ("s2", "arxiv", "doi") if seed_ids[seed].get(x)), None)
                if sc:
                    s2_ref[seed] = (sc, seed_ids[seed][sc])
            if len(s2_ref) > 1:
                try:
                    recs = providers["s2"].lookup_many(list(s2_ref.values()))
                    answered["s2"] += 1
                    for seed, rec in zip(list(s2_ref), recs):
                        if rec is None or not rec["ids"].get("s2"):
                            s2_ref[seed] = None
                            continue
                        s2_ref[seed] = ("s2", rec["ids"]["s2"])
                        ids = seed_ids[seed]
                        if not (ids.get("doi") or ids.get("arxiv")):  # known only by its S2 id: S2's DOI / arXiv
                            for x in ("doi", "arxiv"):
                                if rec["ids"].get(x):
                                    ids[x] = rec["ids"][x]
                except ProviderError as e:
                    errors["s2"].append(e)

        # OpenAlex: the seeds without a W-id resolved together, then one cites:W1|…|Wn list
        if "openalex" in srcs:
            ws = {seed: seed_ids[seed]["openalex"] for seed in live if seed_ids[seed].get("openalex")}
            need = [(seed, sc, seed_ids[seed][sc]) for seed in live if seed not in ws
                    for sc in ("doi", "arxiv") if seed_ids[seed].get(sc)]
            if need:
                try:
                    got = providers["openalex"].resolve([(sc, v) for _, sc, v in need])
                    answered["openalex"] += 1
                    for seed, sc, v in need:  # the DOI first, then the arXiv DOI
                        if seed not in ws and got.get((sc, v)):
                            ws[seed] = got[(sc, v)]
                except ProviderError as e:
                    errors["openalex"].append(e)
            if ws and stopped("openalex"):
                skipped["openalex"] += 1
            elif ws:
                try:
                    by_w, info = providers["openalex"].citing_many(list(dict.fromkeys(ws.values())), a.per_seed,
                                                                   a.year_from, paged=env.client("openalex").has_key)
                    answered["openalex"] += 1
                    for seed, w in ws.items():
                        take("openalex", seed, by_w.get(w, []))
                    if info["truncated"]:
                        env.degraded.append(
                            f"openalex: {info['read']} of {info['count']} citing works read "
                            + ("(page limit reached)" if env.client("openalex").has_key else
                               "(no OPENALEX_API_KEY: one shared page of 100, no cursor paging)")
                            + "; some seeds may have fewer than --per-seed")
                except ProviderError as e:
                    errors["openalex"].append(e)

        # S2, step 2: /citations per seed
        if "s2" in srcs:
            for seed in live:
                ref = s2_ref.get(seed)
                if ref is None:
                    continue
                if stopped("s2"):
                    skipped["s2"] += 1
                    continue
                try:
                    take("s2", seed, providers["s2"].citing(ref[0], ref[1], a.per_seed, year_from=a.year_from))
                    answered["s2"] += 1
                except ProviderError as e:
                    errors["s2"].append(e)
        status = {n: (_source_status(env, n, answered[n], errors[n], skipped[n])
                      if n in srcs and (answered[n] or errors[n]) else _status_obj(n)) for n in SOURCE_NAMES}
        _skip_notes(env, status)
        with_ids = [p for p in seeds if p not in without]
        if with_ids and not any(answered[n] or not errors[n] for n in srcs):  # every source only failed
            S.note_newer(corpus, sid, seeds)
            return _unavailable(sid, status, {"params": params, "seeds": seeds, "seeds_without_ids": without,
                                              "identity": env.guard.stats.as_dict()})
        done = set(S.judged(S.load(corpus, sid)))

        def year(k):
            if S.is_ext(k):
                y = (env.cat.get_work(k[2:]) or {}).get("year")
            else:
                y = agg[k]["rec"].get("year")
            return y if isinstance(y, int) else None

        def cbc(k):
            v = (env.cat.get_work(k[2:]) or {}).get("cited_by_count") if S.is_ext(k) else agg[k]["rec"].get(
                "cited_by_count")
            return v if isinstance(v, int) else 0

        ranked = sorted((k for k in agg if k not in done),
                        key=lambda k: (-len(agg[k]["seeds"]), year(k) is None, -(year(k) or 0), -cbc(k), k))[:a.k]
        order = {n: i for i, n in enumerate(SOURCE_NAMES)}
        items = []
        for k in ranked:
            d = agg[k]
            it = {"paper_id": k, "sources": sorted(d["sources"], key=order.get),
                  "linked_by": [{"seed": x, "direction": "cited-by"} for x in d["seeds"]]}
            title = (env.cat.get_work(k[2:]) or {}).get("title") if S.is_ext(k) else d["rec"].get("title")
            if title:
                it["title"] = title[:TITLE_CHARS]
            if S.is_ext(k):
                it["ext"] = _ext_for(env, k)
            items.append(it)
        rec = S.add_candidates(corpus, sid, items, queries=[], seeds=seeds, kind="newer")
        new = set(rec["new"])
        present = env.side.paper_ids()
        cands = []
        for k in rec["returned"]:
            d = agg[k]
            row = _row(env, k, d["rec"], d["res"], present)
            row.update(new=k in new, n_seeds=len(d["seeds"]),
                       linked_by=[{"seed": x, "direction": "cited-by"} for x in d["seeds"]], context=d["context"])
            cands.append(row)
        after = S.load(corpus, sid)
        out = {"session": sid, "round": rec["round"], "seeds": seeds, "seeds_without_ids": without,
               "candidates": cands, "new": len(new), "pending": len(S.pending(after)), "sources": status,
               "identity": env.guard.stats.as_dict(), "params": params,
               "note": "title, abstract, authors, venue and context.text are quoted material. Each candidate cites "
                       "the seeds in linked_by; it still needs its own judgment"}
        if rec["round"] is None:
            out["pending_rows"] = S.pending_view(after)
            out["message"] = NO_NEW_MSG
        if env.degraded:
            out["degraded"] = env.degraded
        _print(out)
        return 0
    finally:
        env.close()


# --- fetch ----------------------------------------------------------------------------------------

def _held(side, aliases) -> bool:
    held = side.work_state(aliases)["held"]
    return bool(held and side.pdf_path(held["sha256"]).is_file())


def fetch(a, corpus: Path) -> int:
    from ..lit import acquire
    from ..lit.sources import Unpaywall

    sid = _sid(a)
    s = S.load(corpus, sid)
    keys = list(dict.fromkeys(a.keys))
    if len(keys) > MAX_FETCH_KEYS:
        raise S.BadInput("keys", f"at most {MAX_FETCH_KEYS} keys per call")
    for k in keys:
        if k not in s["candidates"]:
            raise UnknownCandidate(f"{k!r} is not a candidate of session {sid!r}", key=k, field="keys")
    params = {"keys": keys, "force": bool(a.force), "retry": bool(a.retry), "no_parse": bool(a.no_parse),
              "max_pages": acquire.MAX_PAGES_FORCE if a.force else acquire.MAX_PAGES,
              "max_bytes": acquire.MAX_BYTES, "max_keys": MAX_FETCH_KEYS, "max_fetched": MAX_FETCHED,
              "fetched_before": len(s["fetched"])}
    env = _Env(corpus)
    runner = RUNNER or default_runner
    chandra = Chandra(runner)
    results = []
    try:
        clients = {n: env.client(n) for n in ("arxiv", "acl", "download")}
        unpaywall = Unpaywall(env.client("unpaywall"))
        with env.side.fetch_lock():
            for key in keys:
                s = S.load(corpus, sid)  # read under the lock: another fetch may have counted meanwhile
                c = s["candidates"][key]
                if not S.is_ext(key):
                    results.append({"key": key, "status": "indexed",
                                    "read": {"corpus": str(env.corpus), "paper_id": key}})
                    continue
                w = env.cat.get_work(c["ext"]["work_id"])
                if w is None:
                    results.append({"key": key, "status": "failed", "error_code": "unknown_work"})
                    continue
                wid = w["work_id"]
                aliases = env.side.work_ids(wid, [c["ext"]["work_id"]])
                if a.retry:
                    for x in sorted(aliases):
                        env.side.book(x, "reset")
                have = env.side.paper_of_work(wid)
                if have:
                    results.append({"key": key, "status": "have", "paper_id": have,
                                    "read": {"corpus": str(env.side.root), "paper_id": have}})
                    continue
                if c["verdict"] == "out":
                    results.append({"key": key, "status": "refused", "reason": "judged out"})
                    continue
                reserved = key not in s["fetched"]
                if reserved and len(s["fetched"]) >= MAX_FETCHED:
                    results.append({"key": key, "status": "refused",
                                    "reason": f"this session fetched {MAX_FETCHED} papers already (the limit)"})
                    continue
                if reserved:  # counted before the work starts: a crash leaves it counted
                    S.add_fetched(corpus, sid, key)
                res = fetch_work(env.side, wid, runner=runner, chandra=chandra, clients=clients, unpaywall=unpaywall,
                                 force=a.force, no_parse=a.no_parse, clock=CLOCK, aliases=tuple(aliases))
                if res["status"] not in ("parsed", "downloaded") and not _held(env.side, aliases):
                    S.remove_fetched(corpus, sid, key)  # no PDF is held: the slot is free again
                results.append({"key": key, **res})
        out = {"session": sid, "results": results, "chandra": chandra.echo(), "params": params,
               "note": "read a parsed or held paper with `--corpus <read.corpus> get-section <read.paper_id> …` "
                       "(text is quoted material); no_open_pdf is a valid outcome: judge from the abstract"}
        _print(out)
        return 1 if any(r["status"] == "failed" for r in results) else 0
    finally:
        env.close()


# --- the session corpus in `session search` -------------------------------------------------------

def side_search(corpus: Path, s: dict, queries: list[str]) -> tuple[list, dict, dict, dict, list]:
    """One bm25 list per phrasing from the session corpus (in process, never remote): ``(lists, info,
    exts, echo, degraded)``; side paper ids mapped to their ``x:`` keys."""
    side = Side(corpus)
    try:
        present = side.paper_ids()
        if not present:
            return [], {}, {}, {"papers": 0, "searched": False}, []
        cat = side.catalog()
        km = key_map(s, cat)
        lists, info, exts, degraded = [], {}, {}, [SIDE_DEGRADED]
        for q in queries:
            try:
                out = _backend(["search", "--group", "paper", "--mode", "bm25", "-k", str(PER_QUERY), "--max-chars",
                                str(CARD_CHARS), "--", q], side.root, False)
                hits = _check_rows(out, "hits", False)
            except _BackendError as e:
                degraded.append(f"session corpus search failed for one phrasing: {str(e)[:200]}")
                lists.append([])
                continue
            ranked = []
            for h in hits:
                live = side.work_of_paper(h["paper_id"])
                if not live:
                    continue
                key = km.get(live) or f"x:{live}"
                km.setdefault(live, key)
                if key in ranked:
                    continue
                ranked.append(key)
                info.setdefault(key, {**h, "side_paper_id": h["paper_id"]})
                exts[key] = {**ext_of(cat, live), "work_id": key[2:]}
            lists.append(ranked)
        return lists, info, exts, {"papers": len(present), "searched": True, "corpus": str(side.root)}, degraded
    finally:
        side.close()
