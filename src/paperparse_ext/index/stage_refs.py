"""S5 ``refs``: bibliography entries parsed and resolved, in-text mentions mapped, citation edges.

Shards are ``shard_papers`` consecutive kept inventory rows (the chunk shards' layout). Per shard a
worker writes ``refs/shard-NNNN.jsonl.gz`` (one line per paper, canonical JSON, gzip with
``mtime=0``): ``{paper_id, arxiv_id, style, counts, entries: [{ref_id, ordinal, label, arxiv, doi,
year, year_suffix, title, title_span, title_rule, authors_head, style, status, paper_id, how,
n_mentions}], mentions: [{block_id, section_id, char_start, char_end, ref_id, ordinal,
sentence_index}]}`` (``refs.entry``, ``refs.resolve`` against ``meta/arxiv-meta.jsonl``,
``refs.mentions``) and ``refs/shard-NNNN.errors.jsonl`` (a paper whose ``paper.json`` cannot be read
or parsed; ``refs/errors.jsonl`` is the concatenation). A finished shard is never rewritten.
``paper.json`` is only read.

Then one writer (this process) turns the lines into catalog edges ``(src_work, dst_work,
source="parsed", meta={"n_mentions": k})``: ``in_corpus`` targets are the cited paper's work,
``stub`` targets a work made through ``lit.resolve.upsert`` (``source: "parsed-ref"``, the entry's
ids, title, year; ``title_match=False``). Merge guard (as ``identity``): two distinct arXiv ids never
end in one work — a DOI held by a work with another arXiv id (or an arXiv DOI naming another id than
the entry's) is not attached and the pair goes to ``meta/merge-candidates-refs.jsonl``
(``{a, b, reason: "doi", title_a, title_b, doi}``); a DOI held by a corpus work that ``resolve``
did not accept is not attached either. A title-only stub reuses a live work with the same title key
and year that has no identifier and no version, so a second run creates no stub. Self-citations
are dropped. Per source work the ``parsed`` edges are replaced only when they differ (a second run
writes nothing). ``unparsed`` entries get no work.

Checks (G-REF): entries with an arXiv id, a DOI or a title ≥ 0.90 (advisory); automatic precision
of title resolution — ``PRECISION_SAMPLE`` seeded entries that carry an arXiv id resolving in the
corpus and a parsed title, resolved again with the ids removed — ≥ 0.97 (advisory; recall
reported). Blocking: ``coverage_missing`` = 0 (the set of kept paper ids equals the set of ids with
a shard line or an error, and each has a work) and ``edges_mismatch`` = 0 (the catalog's ``parsed``
edges of every kept paper equal what the shards imply). ``reports/refs-sample.tsv``: 100 seeded
entries with raw text, parsed title and resolution.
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
    """Stub works for unresolved entries, with the merge guard and title-only reuse."""

    def __init__(self, cat, corpus_works: set[str], titles: dict[str, str]):
        self.cat, self.corpus_works, self.titles = cat, corpus_works, titles
        self.pairs: dict[tuple, dict] = {}
        self.cache: dict[tuple, str | None] = {}
        self.new = self.matched = self.reused = self.dropped_ids = 0

    def _arxiv_of(self, wid) -> list[str]:
        return list(self.cat.idents(wid).get("arxiv") or [])

    def _note(self, me: str, other_wid: str, doi: str) -> None:
        for other in self._arxiv_of(other_wid):
            if other != me:
                a, b = sorted((me, other))
                w = self.cat.get_work(other_wid) or {}
                ta = self.titles.get(a) if a != other else w.get("title")
                tb = self.titles.get(b) if b != other else w.get("title")
                self.pairs[(a, b, "doi")] = {"a": a, "b": b, "reason": "doi", "title_a": ta, "title_b": tb, "doi": doi}

    def work(self, ent: dict) -> str | None:
        from ..lit.ids import derived_ids, norm_ids, title_key
        from ..lit.resolve import upsert

        tkey = title_key(ent.get("title"))
        key = (ent.get("arxiv"), ent.get("doi"), tkey, ent.get("year"))
        if key in self.cache:
            wid = _live(self.cat, self.cache[key])
            if wid:
                return wid
        ids, _ = norm_ids({"arxiv": ent.get("arxiv"), "doi": ent.get("doi")})
        me = ent.get("arxiv")
        doi = ids.get("doi")
        if doi:
            d_arx = derived_ids({"doi": doi}).get("arxiv")
            held = _live(self.cat, self.cat.find_ident("doi", doi))
            drop = bool(me and d_arx and d_arx != me)
            if held and not drop:
                arx = self._arxiv_of(held)
                if me and arx and me not in arx:
                    self._note(me, held, doi)
                    drop = True
                elif not me and held in self.corpus_works:
                    drop = True  # resolve did not accept this DOI for the corpus paper
            if drop:
                self.dropped_ids += 1
                ids = {"arxiv": me} if me else {}
        if not me and "arxiv" in ids and "doi" not in ids:
            ids.pop("arxiv")  # an arXiv id derived from a dropped DOI
        title = (ent.get("title") or "").strip() or None
        if not ids:
            if not title:
                self.cache[key] = None
                return None
            for w in self.cat.title_candidates(tkey):
                if (w.get("year") == ent.get("year") and not self.cat.idents(w["work_id"])
                        and not self.cat.versions(w["work_id"])):
                    self.reused += 1
                    self.cache[key] = w["work_id"]
                    return w["work_id"]
        rec = {"source": STUB_SOURCE, "ids": ids, "title": title, "year": ent.get("year")}
        res = upsert(self.cat, rec, title_match=False)
        if res.status == "new":
            self.new += 1
        else:
            self.matched += 1
        self.cache[key] = res.work_id
        return res.work_id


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
        nums, examples, sample, prec = self._write(ctx, shards, rows, errors, index, seed)
        self._sample_tsv(L, sample, index)
        summary = "; ".join([
            f"refs: {nums['papers']} papers, {nums['entries']} entries (in corpus {nums['in_corpus']}, stub "
            f"{nums['stub']}, unparsed {nums['unparsed']}); edges {nums['edges']}",
            f"entries with id or title ≥ {ctx.gate('id_or_title_share', ID_OR_TITLE_MIN):g}: "
            f"{'ok' if (nums['id_or_title_share'] or 0) >= ctx.gate('id_or_title_share', ID_OR_TITLE_MIN) else 'WARN'}"
            f" (value {nums['id_or_title_share']})",
            f"title-resolution precision ≥ {ctx.gate('title_precision', PRECISION_MIN):g}: "
            f"{'ok' if (prec['precision'] or 0) >= ctx.gate('title_precision', PRECISION_MIN) else 'WARN'}"
            f" (value {prec['precision']}; recall {prec['recall']} on {prec['n']} seeded entries)",
            f"in-corpus edges per paper: mean {nums['in_corpus_edges_per_paper']['mean']}, p50 "
            f"{nums['in_corpus_edges_per_paper']['p50']}, p90 {nums['in_corpus_edges_per_paper']['p90']} (not a gate)",
            f"examples: the {TOP_CITED} most-cited corpus papers"])
        return StageResult(numbers=nums, examples=examples, summary=summary, errors_file="refs/errors.jsonl",
                           params={"shard_papers": size, "seed": seed, "workers": ctx.workers,
                                   "precision_sample": PRECISION_SAMPLE, "sample_rows": SAMPLE_ROWS,
                                   "min_title_key": _resolve.MIN_TITLE_KEY, "year_window": _resolve.YEAR_WINDOW,
                                   "edge_source": EDGE_SOURCE, "stub_source": STUB_SOURCE,
                                   "merge_file": MERGE_FILE})

    def _write(self, ctx, shards, rows, errors, index, seed):
        L = ctx.layout
        kept = {r["paper_id"] for r in rows}
        titles = {r["arxiv_id"]: index.title_of.get(r["paper_id"]) for r in rows}
        n = {k: 0 for k in ("papers", "entries", "with_arxiv", "with_doi", "with_id", "with_title",
                            "with_id_or_title", "in_corpus", "stub", "unparsed", "self_citations", "edges",
                            "edges_in_corpus", "edges_stub", "stub_without_work", "papers_rewritten",
                            "papers_without_work")}
        how = {"arxiv": 0, "doi": 0, "title": 0}
        rules = {"quotes": 0, "year": 0, "authors": 0, "italic": 0}
        by_style = {s: {"papers": 0, "found": 0, "mapped": 0} for s in STYLES}
        covered: set[str] = {e["paper_id"] for e in errors}
        cited: dict[str, set] = {}
        per_paper: list[int] = []
        prec_pick, sample_pick = _Smallest(PRECISION_SAMPLE), _Smallest(SAMPLE_ROWS)
        mismatch = 0
        cat = _open_catalog(L.root)
        try:
            pw = _paper_work(cat)
            stubs = _Stubs(cat, set(pw.values()), titles)
            for name, _ in shards:
                p = L.root / REFS_DIR / f"{name}.jsonl.gz"
                lines = list(_read_lines(p))
                for i in range(0, len(lines), TXN_PAPERS):
                    with cat.transaction():
                        for line in lines[i:i + TXN_PAPERS]:
                            mismatch += self._paper(cat, line, pw, stubs, n, how, rules, by_style, covered, cited,
                                                    per_paper, prec_pick, sample_pick, seed)
                ctx.log(f"edges: {name} done")
            n["merge_candidates"] = len(stubs.pairs)
            n.update(stubs_new=stubs.new, stubs_matched=stubs.matched, stubs_reused=stubs.reused,
                     stub_ids_dropped=stubs.dropped_ids)
            cands = [stubs.pairs[k] for k in sorted(stubs.pairs)]
            write_text_atomic(L.root / MERGE_FILE, "".join(dumps_line(c) + "\n" for c in cands))
            ctx.record_shard(MERGE_FILE, file_sha256(L.root / MERGE_FILE), len(cands))
            digest = edges_digest(cat, sorted(kept))
            ctx.record_shard(EDGES_SHARD, digest, n["edges"])
        finally:
            cat.close()
        prec = self._precision(prec_pick.items(), index)
        for s in STYLES:
            b = by_style[s]
            b["mapped_share"] = _share(b["mapped"], b["found"])
        nums = {
            "kept_rows": len(rows), **n, "errors": len(errors),
            "error_share": _share(len(errors), len(rows)) or 0.0,
            "id_share": _share(n["with_id"], n["entries"]), "title_share": _share(n["with_title"], n["entries"]),
            "id_or_title_share": _share(n["with_id_or_title"], n["entries"]),
            "in_corpus_by": how, "title_rule": rules, "mentions_by_style": by_style,
            "in_corpus_edges_per_paper": percentiles(per_paper, qs=(50, 90)),
            "precision_check": prec,
            "coverage_missing": len(kept ^ covered) + n["papers_without_work"],
            "edges_mismatch": mismatch,
        }
        top = sorted(cited.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:TOP_CITED]
        examples = [{"arxiv_id": index.arxiv_of.get(pid), "paper_id": pid, "title": index.title_of.get(pid),
                     "count": len(src)} for pid, src in top]
        nums["top_cited"] = examples
        return nums, examples, sample_pick.items(), prec

    def _paper(self, cat, line, pw, stubs, n, how, rules, by_style, covered, cited, per_paper, prec_pick,
               sample_pick, seed) -> int:
        pid = line["paper_id"]
        covered.add(pid)
        n["papers"] += 1
        st = line["style"]
        by_style[st]["papers"] += 1
        if st in line["counts"]:
            by_style[st]["found"] += line["counts"][st]["found"]
            by_style[st]["mapped"] += line["counts"][st]["mapped"]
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
            n[e["status"]] += 1
            if e["title_rule"]:
                rules[e["title_rule"]] += 1
            key = sample_key(seed, f"{pid}:{e['ordinal']}")
            sample_pick.add(key, {**e, "citing": line["arxiv_id"], "citing_paper_id": pid, "target": e["paper_id"]})
            if e["status"] == "in_corpus":
                how[e["how"]] += 1
                if e["how"] == "arxiv" and e["title"]:
                    prec_pick.add(key, e)
            if src is None:
                continue
            if e["status"] == "in_corpus":
                dst = pw.get(e["paper_id"])
            elif e["status"] == "stub":
                dst = stubs.work(e)
                if dst is None:
                    n["stub_without_work"] += 1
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
                cited.setdefault(e["paper_id"], set()).add(pid)
        if src is None:
            n["papers_without_work"] += 1
            return 0
        per_paper.append(len(in_corpus_dst))
        n["edges"] += len(want)
        n["edges_in_corpus"] += len(in_corpus_dst)
        n["edges_stub"] += len(want) - len(in_corpus_dst)
        if _parsed_edges(cat, src) != want:
            n["papers_rewritten"] += 1
            cat.conn.execute("DELETE FROM edge WHERE src_work = ? AND source = ?", (src, EDGE_SOURCE))
            cat.add_edges({"src_work": src, "dst_work": d, "source": EDGE_SOURCE, "meta": {"n_mentions": k}}
                          for d, k in sorted(want.items()))
        return int(_parsed_edges(cat, src) != want)

    def _precision(self, picked: list[dict], index) -> dict:
        resolved = correct = 0
        for e in picked:
            r = _resolve.resolve({**e, "arxiv": None, "doi": None}, index)
            if r["status"] == "in_corpus":
                resolved += 1
                correct += r["paper_id"] == e["paper_id"]
        return {"n": len(picked), "resolved": resolved, "correct": correct,
                "precision": _share(correct, resolved), "recall": _share(correct, len(picked))}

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
        return [Check("id_or_title_share", n["id_or_title_share"], g("id_or_title_share", ID_OR_TITLE_MIN), ">=",
                      advisory=True),
                Check("title_precision", n["precision_check"]["precision"], g("title_precision", PRECISION_MIN), ">=",
                      advisory=True),
                Check("error_share", n["error_share"], g("error_share", MAX_ERROR_SHARE), "<=", advisory=True),
                # correctness: hard-coded thresholds, id sets compared
                Check("coverage_missing", n["coverage_missing"], 0, "=="),
                Check("edges_mismatch", n["edges_mismatch"], 0, "==")]


STAGE = RefsStage()
