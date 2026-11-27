"""S5 ``refs``: bibliography entries parsed and resolved, in-text mentions mapped, citation edges.

Shards are ``shard_papers`` consecutive kept inventory rows (the chunk shards' layout). Per shard a
worker writes ``refs/shard-NNNN.jsonl.gz`` (one line per paper, canonical JSON, gzip with
``mtime=0``): ``{paper_id, arxiv_id, style, counts, entries: [{ref_id, ordinal, label, arxiv, doi,
arxiv_all, id_conflict, doi_truncated, year, year_suffix, title, title_span, title_rule, authors_head,
style, status, paper_id, how, n_mentions}], mentions: [{block_id, section_id, char_start, char_end,
ref_id, ordinal, sentence_index}]}`` (``refs.entry``, ``refs.resolve`` against ``meta/arxiv-meta.jsonl``,
``refs.mentions``) and ``refs/shard-NNNN.errors.jsonl`` (a paper whose ``paper.json`` cannot be read
or parsed; ``refs/errors.jsonl`` is the concatenation). A finished shard is never rewritten.
``paper.json`` is only read.

Then one writer (this process) turns the lines into catalog edges ``(src_work, dst_work,
source="parsed", meta={"n_mentions": k})``: ``in_corpus`` targets are the cited paper's work,
``stub`` targets a work made through ``lit.resolve.upsert`` (``source: "parsed-ref"``, the entry's
own ids, title, year; ``title_match=False``) under the guard of ``_Stubs``: a stub never lands on a
corpus work, never joins two distinct arXiv ids (refused pairs → ``meta/merge-candidates-refs.jsonl``,
``{a, b, reason: "doi", title_a, title_b, doi}``), never receives an arXiv id derived from a DOI
that is not the entry's own; title-only stubs are reused globally (a key ≥ 25 characters: the first
author must not disagree; shorter: it must agree, and without one no stub is made) and capped at
``TITLE_ONLY_CAP`` per title key and year. Entries with
an id conflict get no work. Self-citations are dropped. Per source work the ``parsed`` edges are
replaced only when they differ (a second run writes nothing).

This stage is the only writer of ``parsed`` edges and makes them exact: after the pass the expected
rows (merges followed, counts summed) are compared with the table globally; rows of sources without a
shard line (papers dropped from the build, papers in ``refs/errors.jsonl``) are deleted
(``stale_sources_removed``), and any source that differs is rewritten. When the edge table changed,
``graph.npz`` (the graph tools' cache) is removed.

Join key for later stages (PKG-176 ``cite_context``): a shard line is ``(paper_id, entries[ordinal])``;
its catalog edge is ``(work of paper_id, target)`` where the work of a paper is the live work of its
``version`` row with that ``paper_id``, and the target is, for ``in_corpus``, the work of the entry's
``paper_id`` the same way; for ``stub``, the work ``catalog.find_ident`` gives for the entry's
``arxiv`` (else ``doi``) — for a title-only stub, the citing work's ``parsed`` neighbour with the
entry's ``title_key`` and year. Mentions join entries by ``ordinal`` (``ref_id`` may repeat or be
missing in parser output).

Checks (G-REF), advisory: entries with an arXiv id, a DOI or a title ≥ 0.90; automatic precision of
title resolution — ``PRECISION_SAMPLE`` seeded entries that carry an arXiv id resolving in the corpus
and a parsed title, resolved again with the ids removed — ≥ 0.97 (recall reported); its negative probe
``false_link_rate`` — seeded entries whose arXiv id is outside the corpus, resolved without ids; any
corpus link is false — ≤ 0.01. With 0 qualifying entries a measurement passes as ``not measured (0
entries)``. Blocking (thresholds hard-coded): ``coverage_missing`` = 0 (the kept paper ids equal those
with a shard line or an error, each with a work; error papers are reported by the advisory
``error_share`` and keep no edges), ``edges_mismatch`` = 0 (the ``parsed`` rows equal what the shards
imply, globally) and ``stub_on_corpus_work`` = 0.
``reports/refs-sample.tsv``: 100 seeded entries with raw text, parsed title and resolution.
"""

from __future__ import annotations

import heapq
import json
import os
from pathlib import Path

from ..refs import entry as _entry
from ..refs import mentions as _mentions
from ..refs import resolve as _resolve
from .layout import Layout, dumps_line, write_text_atomic
from .stage_inventory import id_line, kept_rows, sample_key
from .stage_meta import META_FILE
from .stages import Check, Context, Stage, StageResult, file_sha256, parallel, percentiles

__all__ = ["STAGE", "REFS_DIR", "MERGE_FILE", "EDGES_SHARD", "SAMPLE_TSV", "refs_shard", "paper_line",
           "edges_digest", "PRECISION_SAMPLE", "SAMPLE_ROWS", "EDGE_SOURCE", "STUB_SOURCE"]

NAME = "refs"
ORDER = 50
NEEDS = ["bundle", "meta", "identity"]

REFS_DIR = "refs"
MERGE_FILE = "meta/merge-candidates-refs.jsonl"
EDGES_SHARD = "catalog-edges"
SAMPLE_TSV = "reports/refs-sample.tsv"
EDGE_SOURCE = "parsed"
STUB_SOURCE = "parsed-ref"
PRECISION_SAMPLE = 300
SAMPLE_ROWS = 100
TOP_CITED = 20
TXN_PAPERS = 500
ID_OR_TITLE_MIN = 0.90
PRECISION_MIN = 0.97
FALSE_LINK_MAX = 0.01
TITLE_ONLY_CAP = 5  # live title-only works per (title key, year); new_work_id has 5 ids per seed
MAX_ERROR_SHARE = 0.005
STYLES = ("numeric", "author_year", "none")
_CODE = [Path(_entry.__file__), Path(_resolve.__file__), Path(_mentions.__file__)]


# --- workers ------------------------------------------------------------------------------------

_INDEX: tuple | None = None


def _index(meta_path: str) -> _resolve.CorpusIndex:
    """The corpus index, loaded once per process (keyed by the file's size and mtime)."""
    global _INDEX
    st = os.stat(meta_path)
    key = (meta_path, st.st_size, st.st_mtime_ns)
    if _INDEX is None or _INDEX[0] != key:
        _INDEX = (key, _resolve.CorpusIndex.from_file(meta_path))
    return _INDEX[1]


def paper_line(doc: dict, paper_id: str, ident: str, index: _resolve.CorpusIndex) -> dict:
    """The shard line of one paper."""
    entries = []
    for i, r in enumerate(doc.get("references") or []):
        p = _entry.parse(r.get("text") or "")
        entries.append({"ref_id": r.get("id"), "ordinal": i, **p, **_resolve.resolve(p, index)})
    found = _mentions.find(doc, entries)
    n_by_ord: dict[int, int] = {}
    for m in found["mentions"]:
        n_by_ord[m["ordinal"]] = n_by_ord.get(m["ordinal"], 0) + 1
    for e in entries:
        e["n_mentions"] = n_by_ord.get(e["ordinal"], 0)
    return {"paper_id": paper_id, "arxiv_id": ident, "style": found["style"], "counts": found["counts"],
            "entries": entries, "mentions": found["mentions"]}


def refs_shard(args) -> dict:
    """One shard. ``args = (name, index_root, [(paper_id, id_line), …])``. Returns ``{name, sha256,
    n, errors}``. Runs in a worker process."""
    from .stage_chunk import _finish_gz, _GzShard

    name, root, items = args
    L = Layout(root)
    out = _GzShard(L.root / REFS_DIR / f"{name}.jsonl.gz")
    try:
        index = _index(str(L.root / META_FILE))
        errors, n = [], 0
        for pid, ident in items:
            try:
                with open(L.papers / pid / "paper.json", encoding="utf-8") as f:
                    doc = json.load(f)
                line = dumps_line(paper_line(doc, pid, ident, index))
            except Exception as e:  # noqa: BLE001 - recorded per paper, the shard goes on
                errors.append({"paper_id": pid, "id": ident, "shard": name, "error_type": type(e).__name__,
                               "message": str(e)[:500]})
                continue
            out.write(line)
            n += 1
        write_text_atomic(L.root / REFS_DIR / f"{name}.errors.jsonl", "".join(dumps_line(e) + "\n" for e in errors))
        _finish_gz(out)
    except BaseException:
        out.abort()
        raise
    return {"name": name, "sha256": file_sha256(out.path), "n": n, "errors": len(errors)}


# --- catalog ------------------------------------------------------------------------------------

def _open_catalog(root):
    from ..lit.catalog import open_catalog  # lazy: status / gate / verify of other stages never need it
    from ..lit.config import catalog_path

    return open_catalog(catalog_path(root))


def _live(cat, wid):
    w = cat.get_work(wid) if wid else None
    return w["work_id"] if w else None


def _paper_work(cat) -> dict[str, str]:
    """``{paper_id: live work id}`` for every version row with a paper id (one per paper)."""
    out: dict[str, set] = {}
    for v in cat.versions_by_paper_prefix(""):
        out.setdefault(v["paper_id"], set()).add(v["work_id"])
    res = {}
    for pid, ws in out.items():
        live = sorted({_live(cat, w) for w in ws} - {None})
        if live:
            res[pid] = live[0]
    return res


def _parsed_edges(cat, src: str) -> dict[str, int]:
    return {n["work_id"]: int((n.get("meta") or {}).get("n_mentions") or 0)
            for n in cat.neighbours(src, "refs") if n["source"] == EDGE_SOURCE}


def _dst_key(cat, wid: str, paper_of_work: dict[str, str]) -> str:
    if wid in paper_of_work:
        return f"paper:{paper_of_work[wid]}"
    ids = cat.idents(wid)
    if ids:
        return "ids:" + "|".join(f"{s}:{v}" for s in sorted(ids) for v in sorted(ids[s]))
    w = cat.get_work(wid) or {}
    return f"title:{w.get('title_norm') or ''}:{'' if w.get('year') is None else w['year']}"


def edges_digest(cat, pids: list[str]) -> str:
    """sha256 over ``src paper_id, target key, n_mentions`` of the ``parsed`` edges of the given
    papers (the target is ``paper:<id>`` for a corpus work, else its sorted identifiers, else its
    title key and year; work ids and timestamps are not hashed)."""
    import hashlib

    pw = _paper_work(cat)
    paper_of_work = {w: p for p, w in sorted(pw.items(), reverse=True)}
    h = hashlib.sha256()
    for pid in sorted(pids):
        src = pw.get(pid)
        if not src:
            continue
        lines = sorted(f"{pid}\t{_dst_key(cat, d, paper_of_work)}\t{n}\n" for d, n in _parsed_edges(cat, src).items())
        for x in lines:
            h.update(x.encode("utf-8"))
    return h.hexdigest()


class _Stubs:
    """Stub works for unresolved entries: the merge guard, and reuse of title-only stubs.

    Before any upsert the works the record's identifiers would hit are looked up over every strong
    scheme ``upsert`` itself uses (``lit.ids.norm_ids``, derived ids included). The record is refused
    when a hit is a corpus work (``resolve`` did not accept it — a stub never lands on a corpus
    paper) or when the arXiv ids of the hits plus the entry's own exceed one (two distinct arXiv ids
    would end in one work). A refused record drops its DOI (the pair goes to the merge candidates when
    the entry has an arXiv id) and is checked again; refused again → no work. An arXiv DOI whose id is
    not the entry's own arXiv id is never passed (``upsert`` would derive that id).

    Title-only stubs (no identifier): ``first_author_norm`` of a new stub is set to the entry's
    ``authors_head`` (``catalog.update_work``; ``authors`` stays empty). Reuse is global over live
    works with the same title key and year, no identifier and no version: a key of ≥ 25 characters
    reuses one whose first author does not disagree; a shorter key needs the first authors to agree
    (both known) — without an ``authors_head`` a short title gets no stub (``skipped_no_author``).
    At ``TITLE_ONLY_CAP`` such works for one (key, year) no further one is made (``capped``):
    ``lit.resolve.new_work_id`` has only five ids per title seed, and more same-title stubs would
    only fragment the graph."""

    def __init__(self, cat, corpus_works: set[str], titles: dict[str, str]):
        self.cat, self.corpus_works, self.titles = cat, corpus_works, titles
        self.pairs: dict[tuple, dict] = {}
        self.cache: dict[tuple, str | None] = {}
        self.new = self.matched = self.reused = self.dropped_ids = self.refused = 0
        self.skipped_no_author = self.capped = self.reused_short = 0

    def _arxiv_of(self, wid) -> list[str]:
        return list(self.cat.idents(wid).get("arxiv") or [])

    def _note(self, me: str, me_title, other_wid: str, doi: str) -> None:
        w = self.cat.get_work(other_wid) or {}
        for other in self._arxiv_of(other_wid):
            if other != me:
                a, b = sorted((me, other))
                t_me = self.titles.get(me) or me_title
                t_other = self.titles.get(other) or w.get("title")
                ta, tb = (t_me, t_other) if a == me else (t_other, t_me)
                self.pairs[(a, b, "doi")] = {"a": a, "b": b, "reason": "doi", "title_a": ta, "title_b": tb, "doi": doi}

    def _hits(self, ids: dict) -> tuple[set[str], dict]:
        from ..lit.ids import STRONG_SCHEMES, norm_ids

        full, _ = norm_ids(ids)
        hits = set()
        for s in STRONG_SCHEMES:
            if s in full:
                w = _live(self.cat, self.cat.find_ident(s, full[s]))
                if w:
                    hits.add(w)
        return hits, full

    def _safe(self, ids: dict, me: str | None) -> tuple[bool, set[str]]:
        hits, full = self._hits(ids)
        if hits & self.corpus_works:
            return False, hits
        arx = {a for h in hits for a in self._arxiv_of(h)} | ({me} if me else set())
        if full.get("arxiv"):
            arx.add(full["arxiv"])
        return len(arx) <= 1, hits

    def _title_only(self, tkey: str, year) -> list[dict]:
        """Live works with this title key and year that have no identifier and no version."""
        return [w for w in sorted(self.cat.title_candidates(tkey), key=lambda w: (w.get("first_seen") or "", w["work_id"]))
                if w.get("year") == year and not self.cat.idents(w["work_id"]) and not self.cat.versions(w["work_id"])]

    def _reuse(self, tkey: str, ent: dict, cands: list[dict]) -> str | None:
        from ..lit.resolve import MIN_TITLE_KEY

        head = ent.get("authors_head")
        for w in cands:
            fa = w.get("first_author_norm")
            if len(tkey) >= MIN_TITLE_KEY:
                if not (head and fa and head != fa):  # a long key: the first author must not disagree
                    return w["work_id"]
            elif head and fa and head == fa:  # a short key: the first author must agree
                return w["work_id"]
        return None

    def work(self, ent: dict, src: str | None = None, claimed: set[str] | None = None) -> str | None:
        """The stub work of an unresolved entry, or None. ``src`` / ``claimed`` are accepted for older
        callers and unused (reuse is global)."""
        from ..lit.ids import derived_ids, title_key
        from ..lit.resolve import MIN_TITLE_KEY, WorkIdExhausted, upsert

        if ent.get("id_conflict"):
            return None
        me, doi, head = ent.get("arxiv"), ent.get("doi"), ent.get("authors_head")
        title = (ent.get("title") or "").strip() or None
        tkey = title_key(title)
        ids: dict = {}
        if me:
            ids["arxiv"] = me
        if doi:
            d_arx = derived_ids({"doi": doi}).get("arxiv")
            if d_arx and d_arx != me:
                self.dropped_ids += 1  # an arXiv DOI naming another id than the entry's own
            else:
                ids["doi"] = doi
        if ids:
            key = (tuple(sorted(ids.items())), tkey, ent.get("year"))
            if key in self.cache and (w := _live(self.cat, self.cache[key])):
                return w
            ok, hits = self._safe(ids, me)
            if not ok and "doi" in ids:
                if me:
                    for h in hits:
                        self._note(me, title, h, ids["doi"])
                ids.pop("doi")
                self.dropped_ids += 1
                ok, hits = self._safe(ids, me) if ids else (True, set())
            if not ok:
                self.refused += 1
                self.cache[key] = None
                return None
        if not ids:
            if not title:
                return None
            if len(tkey) < MIN_TITLE_KEY and not head:
                self.skipped_no_author += 1  # a short title alone cannot tell two works apart
                return None
            cands = self._title_only(tkey, ent.get("year"))
            wid = self._reuse(tkey, ent, cands)
            if wid:
                self.reused += 1
                self.reused_short += len(tkey) < MIN_TITLE_KEY
                return wid
            if len(cands) >= TITLE_ONLY_CAP:
                self.capped += 1  # enough same-title works already; new_work_id has 5 ids per seed
                return None
        rec = {"source": STUB_SOURCE, "ids": ids, "title": title, "year": ent.get("year")}
        try:
            res = upsert(self.cat, rec, title_match=False)
        except WorkIdExhausted:
            self.capped += 1
            return None
        if res.status == "new":
            self.new += 1
            if head:
                self.cat.update_work(res.work_id, {"first_author_norm": head})
        else:
            self.matched += 1
        if ids:
            self.cache[(tuple(sorted(ids.items())), tkey, ent.get("year"))] = res.work_id
        return res.work_id


def _rewrite(cat, src: str, want: dict[str, int]) -> None:
    """Replace the ``parsed`` edges of ``src`` by ``want`` (``catalog.add_edges`` has no delete; the
    delete is SQL on the catalog connection, inside the caller's transaction)."""
    cat.conn.execute("DELETE FROM edge WHERE src_work = ? AND source = ?", (src, EDGE_SOURCE))
    cat.add_edges({"src_work": src, "dst_work": d, "source": EDGE_SOURCE, "meta": {"n_mentions": k}}
                  for d, k in sorted(want.items()))


def _without_ids(e: dict) -> dict:
    return {**e, "arxiv": None, "doi": None, "arxiv_all": [], "id_conflict": False}


# --- the stage ----------------------------------------------------------------------------------

def _read_lines(path: Path):
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for x in f:
            if x.strip():
                yield json.loads(x)


def _shards(rows: list[dict], size: int) -> list[tuple[str, list[tuple[str, str]]]]:
    items = [(r["paper_id"], id_line(r)) for r in rows]
    return [(f"shard-{i // size:04d}", items[i:i + size]) for i in range(0, len(items), size)]


class _Smallest:
    """The ``k`` items with the smallest keys (a bounded heap)."""

    def __init__(self, k: int):
        self.k, self.h = k, []

    def add(self, key: str, item) -> None:
        neg = tuple(-ord(c) for c in key)
        if len(self.h) < self.k:
            heapq.heappush(self.h, (neg, key, item))
        elif neg > self.h[0][0]:
            heapq.heapreplace(self.h, (neg, key, item))

    def items(self) -> list:
        return [it for _, _, it in sorted(self.h, key=lambda x: x[1])]


def _cell(v) -> str:
    return "" if v is None else " ".join(str(v).split())


def _share(a, b):
    return round(a / b, 6) if b else None


class _Pass:
    """What the writer pass accumulates besides the counters."""

    def __init__(self, n: dict, seed):
        self.n, self.seed = n, seed
        self.how = {"arxiv": 0, "doi": 0, "title": 0}
        self.rules = {"quotes": 0, "year": 0, "authors": 0, "italic": 0}
        self.by_style = {s: {"papers": 0, "found": 0, "mapped": 0} for s in STYLES}
        self.cited: dict[str, set] = {}
        self.per_paper: list[int] = []
        self.prec_pick, self.neg_pick = _Smallest(PRECISION_SAMPLE), _Smallest(PRECISION_SAMPLE)
        self.sample_pick = _Smallest(SAMPLE_ROWS)


class RefsStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    config_keys = ("shard_papers", "seed")
    formats = ("SHARD_FORMAT", "INVENTORY_FORMAT", "IDS_FORMAT", "CATALOG_FORMAT", "REFS_FORMAT")

    def code_files(self):
        return super().code_files() + _CODE

    def outputs(self, ctx):
        return [ctx.root / REFS_DIR, ctx.root / MERGE_FILE, ctx.root / SAMPLE_TSV]

    def shard_sha256(self, ctx, name):
        if name == EDGES_SHARD:
            if not (ctx.root / "catalog.sqlite").is_file():
                return None
            cat = _open_catalog(ctx.root)
            try:
                return edges_digest(cat, [r["paper_id"] for r in kept_rows(ctx)])
            finally:
                cat.close()
        if name.startswith("shard-"):
            p = ctx.root / REFS_DIR / f"{name}.jsonl.gz"
            return file_sha256(p) if p.is_file() else None
        return super().shard_sha256(ctx, name)

    def run(self, ctx: Context) -> StageResult:
        L: Layout = ctx.layout
        (L.root / REFS_DIR).mkdir(parents=True, exist_ok=True)
        rows = kept_rows(ctx)
        seed = ctx.cfg.get("seed")
        size = int(ctx.cfg.get("shard_papers") or 1000)
        shards = _shards(rows, size)
        ctx.set_shards_total(len(shards) + 2)
        todo = [(n, items) for n, items in shards
                if not (ctx.shard(n) and (L.root / REFS_DIR / f"{n}.jsonl.gz").is_file())]
        ctx.log(f"{len(rows)} papers in {len(shards)} shards; {len(todo)} to do")
        for _, res in parallel(refs_shard, [(n, str(L.root), items) for n, items in todo], ctx.workers):
            ctx.record_shard(res["name"], res["sha256"], res["n"])
            ctx.log(f"{res['name']}: {res['n']} papers, {res['errors']} errors")
        errors = []
        for n, _ in shards:
            ep = L.root / REFS_DIR / f"{n}.errors.jsonl"
            if ep.is_file():
                errors += [json.loads(x) for x in ep.read_text(encoding="utf-8").splitlines() if x.strip()]
        write_text_atomic(L.root / REFS_DIR / "errors.jsonl", "".join(dumps_line(e) + "\n" for e in errors))
        index = _resolve.CorpusIndex.from_file(L.root / META_FILE)
        nums, examples, sample = self._write(ctx, shards, rows, errors, index, seed)
        self._sample_tsv(L, sample, index)
        g = ctx.gate
        prec, neg = nums["precision_check"], nums["false_link_check"]

        def verdict(value, thr, ge, n):
            if n == 0:
                return "not measured (0 entries)"
            ok = value is not None and (value >= thr if ge else value <= thr)
            return f"{'ok' if ok else 'WARN'} (value {value})"

        summary = "; ".join([
            f"refs: {nums['papers']} papers, {nums['entries']} entries (in corpus {nums['in_corpus']}, stub "
            f"{nums['stub']}, unparsed {nums['unparsed']} incl. {nums['id_conflicts']} id conflicts); edges "
            f"{nums['edges']}; stale sources removed "
            f"{nums['stale_sources_removed']}",
            f"entries with id or title ≥ {g('id_or_title_share', ID_OR_TITLE_MIN):g}: "
            f"{verdict(nums['id_or_title_share'], g('id_or_title_share', ID_OR_TITLE_MIN), True, nums['entries'])}",
            f"title-resolution precision ≥ {g('title_precision', PRECISION_MIN):g}: "
            f"{verdict(prec['precision'], g('title_precision', PRECISION_MIN), True, prec['n'])}"
            f" (recall {prec['recall']} on {prec['n']} seeded entries)",
            f"false links without ids ≤ {g('false_link_rate', FALSE_LINK_MAX):g}: "
            f"{verdict(neg['rate'], g('false_link_rate', FALSE_LINK_MAX), False, neg['n'])} (on {neg['n']} entries)",
            f"in-corpus edges per paper: mean {nums['in_corpus_edges_per_paper']['mean']}, p50 "
            f"{nums['in_corpus_edges_per_paper']['p50']}, p90 {nums['in_corpus_edges_per_paper']['p90']} (not a gate)",
            f"examples: the {TOP_CITED} most-cited corpus papers"])
        return StageResult(numbers=nums, examples=examples, summary=summary, errors_file="refs/errors.jsonl",
                           params={"shard_papers": size, "seed": seed, "workers": ctx.workers,
                                   "precision_sample": PRECISION_SAMPLE, "sample_rows": SAMPLE_ROWS,
                                   "min_title_key": _resolve.MIN_TITLE_KEY, "year_window": _resolve.YEAR_WINDOW,
                                   "edge_source": EDGE_SOURCE, "stub_source": STUB_SOURCE,
                                   "merge_file": MERGE_FILE, "glued_markers_ignored": _mentions.GLUED_RULE})

    def _write(self, ctx, shards, rows, errors, index, seed):
        from ..refs.graph import CACHE_NAME, _edge_key

        L = ctx.layout
        kept = {r["paper_id"] for r in rows}
        titles = {r["arxiv_id"]: index.title_of.get(r["paper_id"]) for r in rows}
        n = {k: 0 for k in ("papers", "entries", "with_arxiv", "with_doi", "with_id", "with_title",
                            "with_id_or_title", "id_conflicts", "doi_truncated", "in_corpus", "stub", "unparsed",
                            "self_citations", "edges", "edges_in_corpus", "edges_stub", "stub_without_work",
                            "stub_on_corpus_work", "papers_rewritten", "papers_without_work")}
        st = _Pass(n, seed)
        covered: set[str] = {e["paper_id"] for e in errors}
        cat = _open_catalog(L.root)
        try:
            key_before = _edge_key(cat)
            c = cat.conn
            c.execute("CREATE TEMP TABLE IF NOT EXISTS refs_exp(src TEXT NOT NULL, dst TEXT NOT NULL, n INTEGER)")
            c.execute("CREATE TEMP TABLE IF NOT EXISTS refs_src(work_id TEXT PRIMARY KEY)")
            c.execute("DELETE FROM refs_exp")
            c.execute("DELETE FROM refs_src")
            pw = _paper_work(cat)
            stubs = _Stubs(cat, set(pw.values()), titles)
            for name, _ in shards:
                lines = list(_read_lines(L.root / REFS_DIR / f"{name}.jsonl.gz"))
                for i in range(0, len(lines), TXN_PAPERS):
                    with cat.transaction():
                        for line in lines[i:i + TXN_PAPERS]:
                            covered.add(line["paper_id"])
                            self._paper(cat, line, pw, stubs, st)
                ctx.log(f"edges: {name} done")
            # an error paper has no shard line; it still needs a work (from identity)
            n["papers_without_work"] += sum(1 for e in errors if e["paper_id"] not in pw)
            with cat.transaction():
                rec = self._reconcile(cat)
                corpus = stubs.corpus_works
                dsts = [r[0] for r in cat.conn.execute("SELECT dst FROM refs_want")]
            n.update(rec)
            n["edges"] = len(dsts)
            n["edges_in_corpus"] = sum(d in corpus for d in dsts)
            n["edges_stub"] = n["edges"] - n["edges_in_corpus"]
            n.update(merge_candidates=len(stubs.pairs), stubs_new=stubs.new, stubs_matched=stubs.matched,
                     stubs_reused=stubs.reused, stubs_reused_short=stubs.reused_short, stub_ids_dropped=stubs.dropped_ids, stubs_refused=stubs.refused,
                     stubs_skipped_no_author=stubs.skipped_no_author, stubs_capped=stubs.capped)
            cands = [stubs.pairs[k] for k in sorted(stubs.pairs)]
            write_text_atomic(L.root / MERGE_FILE, "".join(dumps_line(c_) + "\n" for c_ in cands))
            ctx.record_shard(MERGE_FILE, file_sha256(L.root / MERGE_FILE), len(cands))
            ctx.record_shard(EDGES_SHARD, edges_digest(cat, sorted(kept)), n["edges"])
            n["graph_cache_dropped"] = _edge_key(cat) != key_before
            if n["graph_cache_dropped"]:
                (L.root / CACHE_NAME).unlink(missing_ok=True)
        finally:
            cat.close()
        prec = self._precision(st.prec_pick.items(), index)
        neg = self._false_links(st.neg_pick.items(), index)
        for s in STYLES:
            b = st.by_style[s]
            b["mapped_share"] = _share(b["mapped"], b["found"])
        nums = {
            "kept_rows": len(rows), **n, "errors": len(errors),
            "error_share": _share(len(errors), len(rows)) or 0.0,
            "id_share": _share(n["with_id"], n["entries"]), "title_share": _share(n["with_title"], n["entries"]),
            "id_or_title_share": _share(n["with_id_or_title"], n["entries"]),
            "in_corpus_by": st.how, "title_rule": st.rules, "mentions_by_style": st.by_style,
            "in_corpus_edges_per_paper": percentiles(st.per_paper, qs=(50, 90)),
            "precision_check": prec, "false_link_check": neg,
            # every kept paper has a shard line or an error, and a work
            "coverage_missing": len(kept ^ covered) + n["papers_without_work"],
        }
        top = sorted(st.cited.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:TOP_CITED]
        examples = [{"arxiv_id": index.arxiv_of.get(pid), "paper_id": pid, "title": index.title_of.get(pid),
                     "count": len(src)} for pid, src in top]
        nums["top_cited"] = examples
        return nums, examples, st.sample_pick.items()

    def _paper(self, cat, line, pw, stubs, st) -> None:
        n = st.n
        pid = line["paper_id"]
        n["papers"] += 1
        style = line["style"]
        st.by_style[style]["papers"] += 1
        if style in line["counts"]:
            st.by_style[style]["found"] += line["counts"][style]["found"]
            st.by_style[style]["mapped"] += line["counts"][style]["mapped"]
        src = pw.get(pid)
        want: dict[str, int] = {}
        in_corpus_dst: set[str] = set()
        for e in line["entries"]:
            n["entries"] += 1
            has_id = bool(e["arxiv"] or e["doi"])
            n["with_arxiv"] += bool(e["arxiv"])
            n["with_doi"] += bool(e["doi"])
            n["with_id"] += has_id
            n["with_title"] += bool(e["title"])
            n["with_id_or_title"] += has_id or bool(e["title"])
            n["id_conflicts"] += bool(e.get("id_conflict"))
            n["doi_truncated"] += bool(e.get("doi_truncated"))
            n[e["status"]] += 1
            if e["title_rule"]:
                st.rules[e["title_rule"]] += 1
            key = sample_key(st.seed, f"{pid}:{e['ordinal']}")
            st.sample_pick.add(key, {**e, "citing": line["arxiv_id"], "citing_paper_id": pid, "target": e["paper_id"]})
            if e["status"] == "in_corpus":
                st.how[e["how"]] += 1
                if e["how"] == "arxiv" and e["title"]:
                    st.prec_pick.add(key, e)
            elif e["status"] == "stub" and e["arxiv"] and e["title"]:
                st.neg_pick.add(key, e)  # a non-corpus arXiv id: must not link without its ids
            if src is None:
                continue
            if e["status"] == "in_corpus":
                dst = pw.get(e["paper_id"])
            elif e["status"] == "stub":
                dst = stubs.work(e)
                if dst is None:
                    n["stub_without_work"] += 1
                elif dst in stubs.corpus_works:
                    n["stub_on_corpus_work"] += 1  # never written; the blocking check reports it
                    continue
            else:
                dst = None
            if dst is None:
                continue
            if dst == src:
                n["self_citations"] += 1
                continue
            want[dst] = want.get(dst, 0) + int(e["n_mentions"])
            if e["status"] == "in_corpus":
                in_corpus_dst.add(dst)
                st.cited.setdefault(e["paper_id"], set()).add(pid)
        if src is None:
            n["papers_without_work"] += 1
            return
        cat.conn.execute("INSERT OR IGNORE INTO refs_src(work_id) VALUES (?)", (src,))
        cat.conn.executemany("INSERT INTO refs_exp(src, dst, n) VALUES (?,?,?)",
                             [(src, d, k) for d, k in sorted(want.items())])
        st.per_paper.append(len(in_corpus_dst))
        if _parsed_edges(cat, src) != want:
            n["papers_rewritten"] += 1
            _rewrite(cat, src, want)

    def _reconcile(self, cat) -> dict:
        """Make the ``parsed`` rows exactly what the shards imply: follow merges in the expected rows,
        remove the rows of sources without a shard line (dropped or failed papers), repair any source
        whose rows differ, and count what still differs (``edges_mismatch``, global)."""
        c = cat.conn
        for col in ("dst", "src"):
            for _ in range(20):  # merges are chains of at most a few links
                cur = c.execute(f"UPDATE refs_exp SET {col} = (SELECT merged_into FROM work WHERE work_id = refs_exp.{col}) "
                                f"WHERE {col} IN (SELECT work_id FROM work WHERE merged_into IS NOT NULL)")
                if cur.rowcount == 0:
                    break
        for _ in range(20):
            cur = c.execute("UPDATE OR REPLACE refs_src SET work_id = (SELECT merged_into FROM work WHERE work_id = "
                            "refs_src.work_id) WHERE work_id IN (SELECT work_id FROM work WHERE merged_into IS NOT NULL)")
            if cur.rowcount == 0:
                break
        c.execute("DROP TABLE IF EXISTS refs_want")
        c.execute("CREATE TEMP TABLE refs_want AS SELECT src, dst, SUM(n) AS n FROM refs_exp WHERE src != dst "
                  "GROUP BY src, dst")
        stale_src, stale_rows = c.execute(
            "SELECT count(DISTINCT src_work), count(*) FROM edge WHERE source = ? AND src_work NOT IN "
            "(SELECT work_id FROM refs_src)", (EDGE_SOURCE,)).fetchone()
        c.execute("DELETE FROM edge WHERE source = ? AND src_work NOT IN (SELECT work_id FROM refs_src)", (EDGE_SOURCE,))
        def diff() -> list[str]:
            a = c.execute("SELECT src_work, dst_work, CAST(json_extract(meta, '$.n_mentions') AS INTEGER) FROM edge "
                          "WHERE source = ? EXCEPT SELECT src, dst, n FROM refs_want", (EDGE_SOURCE,)).fetchall()
            b = c.execute("SELECT src, dst, n FROM refs_want EXCEPT SELECT src_work, dst_work, "
                          "CAST(json_extract(meta, '$.n_mentions') AS INTEGER) FROM edge WHERE source = ?",
                          (EDGE_SOURCE,)).fetchall()
            return sorted({r[0] for r in a} | {r[0] for r in b}), len(a) + len(b)

        bad, reconciled = diff()
        for src in bad:
            want = {d: k for d, k in c.execute("SELECT dst, n FROM refs_want WHERE src = ?", (src,))}
            _rewrite(cat, src, want)
        _, mismatch = diff()
        total = c.execute("SELECT count(*), count(DISTINCT src) FROM refs_want").fetchone()
        return {"stale_sources_removed": stale_src, "stale_edges_removed": stale_rows,
                "edges_reconciled": reconciled, "edges_mismatch": mismatch, "edges_final": total[0]}

    def _precision(self, picked: list[dict], index) -> dict:
        resolved = correct = 0
        for e in picked:
            r = _resolve.resolve(_without_ids(e), index)
            if r["status"] == "in_corpus":
                resolved += 1
                correct += r["paper_id"] == e["paper_id"]
        return {"n": len(picked), "resolved": resolved, "correct": correct,
                "precision": _share(correct, resolved), "recall": _share(correct, len(picked))}

    def _false_links(self, picked: list[dict], index) -> dict:
        """The negative probe: entries whose arXiv id is outside the corpus (so they cite another paper),
        resolved again without ids; any corpus link is false."""
        links = sum(_resolve.resolve(_without_ids(e), index)["status"] == "in_corpus" for e in picked)
        return {"n": len(picked), "false_links": links, "rate": _share(links, len(picked))}

    def _sample_tsv(self, L: Layout, sample: list[dict], index) -> None:
        texts: dict[str, list] = {}
        for s in sample:
            pid = s["citing_paper_id"]
            if pid not in texts:
                try:
                    with open(L.papers / pid / "paper.json", encoding="utf-8") as f:
                        texts[pid] = json.load(f).get("references") or []
                except (OSError, ValueError):
                    texts[pid] = []
        head = ["citing_arxiv_id", "paper_id", "ref_id", "status", "how", "target_arxiv_id", "parsed_title",
                "arxiv", "doi", "year", "authors_head", "raw_text"]
        out = ["\t".join(head)]
        for s in sample:
            refs = texts.get(s["citing_paper_id"]) or []
            raw = refs[s["ordinal"]].get("text") if s["ordinal"] < len(refs) else ""
            out.append("\t".join(_cell(v) for v in (
                s["citing"], s["citing_paper_id"], s["ref_id"], s["status"], s["how"],
                index.arxiv_of.get(s["target"]) if s.get("target") else None,
                s["title"], s["arxiv"], s["doi"], s["year"], s["authors_head"], raw)))
        write_text_atomic(L.root / SAMPLE_TSV, "\n".join(out) + "\n")

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        g = ctx.gate
        prec, neg = n["precision_check"], n["false_link_check"]
        return [Check("id_or_title_share", n["id_or_title_share"], g("id_or_title_share", ID_OR_TITLE_MIN), ">=",
                      advisory=True),
                _measured("title_precision", prec["precision"], prec["n"], g("title_precision", PRECISION_MIN), ">="),
                _measured("false_link_rate", neg["rate"], neg["n"], g("false_link_rate", FALSE_LINK_MAX), "<="),
                Check("error_share", n["error_share"], g("error_share", MAX_ERROR_SHARE), "<=", advisory=True),
                # correctness: hard-coded thresholds, id sets compared
                Check("coverage_missing", n["coverage_missing"], 0, "=="),
                Check("edges_mismatch", n["edges_mismatch"], 0, "=="),
                Check("stub_on_corpus_work", n["stub_on_corpus_work"], 0, "==")]


def _measured(name: str, value, n: int, threshold, op: str) -> Check:
    """An advisory measurement; with no entries to measure it passes as ``not measured (0 entries)``."""
    return Check(name, "not measured (0 entries)" if n == 0 else value, threshold, op, advisory=True)


STAGE = RefsStage()
