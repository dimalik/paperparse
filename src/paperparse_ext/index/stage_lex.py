"""S7 ``lex``: one-pass bulk load of the chunk shards into ``corpus.sqlite`` (FTS5 BM25), arXiv
attributes for filters, and the checks of gate G-LEX (PKG-20261127-172).

Reads ``chunks/shard-*.jsonl.gz`` in name order in one process and writes
``$PP_INDEX/corpus.sqlite.tmp`` (removed first if a dead run left it): ``SqliteStore.bulk_load``
per shard (one transaction each; a progress line per shard in ``logs/lex.log``), ``paper_attr`` /
``paper_cat`` from ``meta/arxiv-meta.jsonl`` when that file exists (else filters stay unavailable
and the report warns), ``finish_bulk`` (FTS optimize, vocabulary, ANALYZE). The checks run against
the temporary file; it is renamed to ``corpus.sqlite`` only when the counts equal the census of
``chunk``; otherwise no ``corpus.sqlite`` is left and the gate fails. Not resumable inside: a
restart begins again (the result is the same). No vector is written.

Checks: counts equal the census (paper, chunk, reference, chunk_fts) and every kept inventory row
is loaded or a chunk error (coverage); the vector table is empty; known-item search (1 000 seeded
papers, the arXiv title as query, ``search(mode="bm25", group="paper", k=10)``: hit@1 ≥ 0.95,
hit@10 ≥ 0.99; without metadata the parsed title, marked weak; a paper whose folded title equals
the target's counts as the target, since no title query can tell them apart); planner loss
(300 seeded queries = the first sentence of a seeded passage cut to 12 words: recall@50 of the
planned list against the unplanned one ≥ 0.90 and the source passage found at most 1 point less
often); latency of the 1 300 queries, single thread, after one warm-up pass: p50 ≤ 300 ms,
p95 ≤ 1 500 ms (planner ``auto``); the unplanned p50 / p95 over at most 100 queries, each with a
30 s timeout, are reported for comparison. Counts, coverage and the empty vector table block the
gate; the known-item, planner and latency checks are measurements and carry ``advisory = True``
(addendum Part C): a failure is a warning (gate pass, exit 0) and never blocks later stages.

Rich records (PKG-176): ``table_row`` records come with their papers (``row_fts``); the citation
contexts of ``chunks/cite-shard-*.jsonl.gz`` are inserted after every paper (``cite_fts``), each only
when its cited paper is loaded (the others are counted as ``cite_context_dropped`` and equal the
chunk census's own count of contexts whose cited paper is a chunk error). The count check covers
``cite_fts`` and ``row_fts``; ``chunk_fts`` holds every record except those two kinds.

``run lex --variant NAME`` builds ``corpus.<NAME>.sqlite`` with the tokenizer given in
``index.json: lex_variants = {NAME: {"tokenizer": …}}`` (own manifest ``state/lex.<NAME>.json``).

The default store ``corpus.sqlite`` is built with the adopted tokenizer (``index.json: sweeps_adopted.values.tokenizer``
through ``index.adopted``, PKG-20261128-188; default ``unicode61 remove_diacritics 2``). A non-default tokenizer enters
the input hash under ``tokenizer`` (absent in the default case, so existing manifests stay current); the report's
params echo the effective tokenizer and ``tokenizer_source``.

The code hash is this module plus ``CORPUS_FORMAT`` (``layout``), which covers ``corpus/db.py``,
the token rule of ``corpus/ftsplan.py`` and ``chunker.index_text``.
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import re
import time
from pathlib import Path

from .layout import Layout
from .stage_inventory import kept_rows, sample_key
from .stages import EXIT_USAGE, Check, Context, Stage, StageError, StageResult, file_sha256, percentiles

__all__ = ["STAGE", "DB_NAME", "META_FILE", "load_shards", "quality"]

NAME = "lex"
ORDER = 70
NEEDS = ["chunk"]

DB_NAME = "corpus.sqlite"
META_FILE = "meta/arxiv-meta.jsonl"
KNOWN_ITEM_N = 1000
PLANNER_N = 300
QUERY_WORDS = 12
LOSS_K = 50
UNPLANNED_N = 100
TIMEOUT_S = 30.0
ATTR_BATCH = 5000
EXAMPLES = 50
MIN_HIT1, MIN_HIT10 = 0.95, 0.99
MIN_PLANNER_RECALL, MAX_SOURCE_LOSS = 0.90, 0.01
MAX_P50_MS, MAX_P95_MS = 300, 1500
MAX_TIMEOUT_SHARE = 0.02  # unplanned queries over the 30 s timeout: warn above this share
_VARIANT_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_COUNTED = ("paper", "chunk", "reference", "chunk_fts", "cite_fts", "row_fts")
_CITE_SHARD = re.compile(r"cite-shard-\d+\.jsonl\.gz")


def _fold(title: str) -> str:
    from ..corpus.ftsplan import query_tokens
    return " ".join(query_tokens(title or ""))


def _passage_query(body: str) -> str:
    from ..corpus.chunker import split_sentences
    first = split_sentences(" ".join((body or "").split()))[0] if (body or "").strip() else ""
    return " ".join(first.split()[:QUERY_WORDS])


def _read_shard(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_shards(store, shards: list[Path], seed, log) -> dict:
    """Bulk-load every shard; returns ``{papers: {pid: {key, title, passage}}, rows, seconds}`` where
    ``passage`` = ``(chunk_id, query)`` of the paper's seeded passage (or None)."""
    papers: dict = {}
    rows = 0
    t0 = time.monotonic()

    def walk(path):
        for res in _read_shard(path):
            pid = res["paper"]["paper_id"]
            pas = [c for c in res["chunks"] if c["kind"] == "passage"]
            chosen = None
            if pas:
                c = pas[int(sample_key(seed, pid + "|passage"), 16) % len(pas)]
                chosen = (c["chunk_id"], _passage_query(c.get("body") or ""))
            papers[pid] = {"key": sample_key(seed, pid), "title": res["paper"].get("title") or "", "passage": chosen}
            yield res

    for path in shards:
        t1 = time.monotonic()
        n = store.bulk_load(walk(path))
        rows += n["chunk"]
        dt = time.monotonic() - t1
        log(f"{path.name}: {n['paper']} papers, {n['chunk']} records in {dt:.1f} s "
            f"({n['chunk'] / dt if dt > 0 else 0:.0f} records/s); total {rows} records")
    return {"papers": papers, "rows": rows, "seconds": round(time.monotonic() - t0, 3)}


def load_cites(store, shards: list[Path], loaded, log) -> dict:
    """Insert the citation contexts of the cite shards whose cited paper is ``loaded``; one
    transaction per shard. Returns ``{rows, dropped, seconds}``."""
    rows = dropped = 0
    t0 = time.monotonic()
    for path in shards:
        keep = []
        for line in _read_shard(path):
            for c in line.get("chunks") or []:
                if c["paper_id"] in loaded:
                    keep.append(c)
                else:
                    dropped += 1
        rows += store.bulk_load_cites(keep)
        log(f"{path.name}: {len(keep)} citation contexts; total {rows}")
    return {"rows": rows, "dropped": dropped, "seconds": round(time.monotonic() - t0, 3)}


def _load_attrs(store, path: Path, loaded: dict, log) -> tuple[int, dict]:
    """``paper_attr`` rows from the metadata file (found records of loaded papers only). Returns
    ``(rows set, {paper_id: arXiv title})``."""
    n, titles, batch = 0, {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r.get("paper_id")
            if not r.get("found", True) or pid not in loaded:
                continue
            titles[pid] = " ".join((r.get("title") or "").split())
            batch.append(r)
            if len(batch) >= ATTR_BATCH:
                n += store.set_attrs(batch)
                batch = []
    if batch:
        n += store.set_attrs(batch)
    log(f"paper_attr: {n} rows from {path.name}")
    return n, titles


def _timeout_share(n: dict) -> float | None:
    """Unplanned queries that hit the timeout, over the planner-loss and latency passes."""
    pl, lat = n.get("planner_loss"), n.get("latency_ms")
    if not pl or not lat:
        return None
    total = pl["n"] + lat["unplanned_n"]
    return round((pl["timeouts"] + lat["unplanned_timeouts"]) / total, 4) if total else 0.0


def _timed(fn):
    t = time.perf_counter()
    fn()
    return (time.perf_counter() - t) * 1000.0


def quality(store, papers: dict, arxiv_titles: dict, *, gates=None) -> tuple[dict, list]:
    """Known-item, planner-loss and latency numbers for a loaded store. Returns ``(numbers, examples)``."""
    from ..corpus.db import QueryTimeout
    from ..corpus.search import DEFAULT_KINDS, lexical, search

    weak = not arxiv_titles
    titles = {pid: (arxiv_titles.get(pid) or p["title"]) for pid, p in papers.items()}
    pool = [pid for pid in (arxiv_titles if not weak else papers) if pid in papers and _fold(titles[pid])]
    pool.sort(key=lambda pid: papers[pid]["key"])
    known = pool[:KNOWN_ITEM_N]
    twins: dict = {}
    for pid, t in titles.items():
        twins.setdefault(_fold(t), set()).add(pid)
    examples: list = []
    hit1 = hit10 = twin_hits = 0
    for pid in known:
        same = twins[_fold(titles[pid])]
        got = [h["paper_id"] for h in search(store, titles[pid], mode="bm25", group="paper", k=10)["hits"]]
        h1 = bool(got) and got[0] in same
        h10 = any(g in same for g in got)
        hit1 += h1
        hit10 += h10
        twin_hits += bool(h1 and got[0] != pid)
        if not h10 and len(examples) < EXAMPLES:
            examples.append({"check": "known_item", "paper_id": pid, "query": titles[pid][:200],
                             "top": got[0] if got else None})
    nk = len(known)
    numbers = {"known_item": {"n": nk, "weak": weak, "query_source": "parsed title" if weak else "arXiv title",
                              "hit_at_1": round(hit1 / nk, 4) if nk else None,
                              "hit_at_10": round(hit10 / nk, 4) if nk else None, "title_twin_hits": twin_hits}}

    cand = [pid for pid, p in papers.items() if p["passage"] and _fold(p["passage"][1])]
    cand.sort(key=lambda pid: papers[pid]["key"])
    pq = [(papers[pid]["passage"][0], papers[pid]["passage"][1]) for pid in cand[:PLANNER_N]]
    # Lists are compared as sets of record texts (text_sha256): equal texts are interchangeable hits,
    # and a corpus with repeated texts (duplicates, synthetic copies) would otherwise count tie order.
    src_sha = {c: r["text_sha256"] for c, r in store.get_chunks([c for c, _ in pq]).items()}
    recalls, src_off, src_on, timeouts, planner_ran = [], 0, 0, 0, 0
    for cid, q in pq:
        try:
            with store.deadline(TIMEOUT_S):
                off = {r["text_sha256"] for r in lexical(store, q, kinds=DEFAULT_KINDS, paper_id=None, limit=LOSS_K,
                                                         planner="off")[0]}
        except QueryTimeout:
            timeouts += 1
            continue
        rows, info = lexical(store, q, kinds=DEFAULT_KINDS, paper_id=None, limit=LOSS_K, planner="auto")
        planner_ran += bool(info.get("planner_ran"))
        on = {r["text_sha256"] for r in rows}
        if off:
            recalls.append(len(on & off) / len(off))
        src_off += src_sha.get(cid) in off
        src_on += src_sha.get(cid) in on
        if off and len(on & off) / len(off) < 0.5 and len(examples) < 2 * EXAMPLES:
            examples.append({"check": "planner_loss", "query": q, "recall_at_50": round(len(on & off) / len(off), 3),
                             "dropped": [d["term"] for d in info.get("planner", {}).get("dropped", [])]})
    npq = len(pq) - timeouts
    numbers["planner_loss"] = {
        "n": len(pq), "timeouts": timeouts, "timeout_share": round(timeouts / len(pq), 4) if pq else 0.0,
        "planner_ran": planner_ran, "compared_by": "text_sha256 (deduplicated texts)",
        "recall_at_50_mean": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "source_share_unplanned": round(src_off / npq, 4) if npq else None,
        "source_share_planned": round(src_on / npq, 4) if npq else None,
        "source_loss": round((src_off - src_on) / npq, 4) if npq else None}

    queries = [titles[pid] for pid in known] + [q for _, q in pq]

    def one(q, planner="auto"):
        return lambda: search(store, q, mode="bm25", k=10, planner=planner)

    for q in queries:  # warm-up pass
        one(q)()
    lat = [_timed(one(q)) for q in queries]
    raw, raw_timeouts = [], 0
    for q in queries[:UNPLANNED_N]:
        try:
            with store.deadline(TIMEOUT_S):
                raw.append(_timed(one(q, "off")))
        except QueryTimeout:
            raw.append(TIMEOUT_S * 1000.0)
            raw_timeouts += 1

    def pct(v):
        d = percentiles([round(x, 3) for x in v], qs=(50, 95))
        return {k: round(x, 3) for k, x in d.items()}

    numbers["latency_ms"] = {"n": len(lat), "planned": pct(lat), "unplanned": pct(raw),
                             "unplanned_n": len(raw), "unplanned_timeouts": raw_timeouts,
                             "unplanned_timeout_share": round(raw_timeouts / len(raw), 4) if raw else 0.0}
    return numbers, examples


class LexStage(Stage):
    name = NAME
    order = ORDER
    needs = NEEDS
    formats = ("CORPUS_FORMAT",)
    variant: str | None = None
    tokenizer: str | None = None  # None: the default tokenizer

    def validate_options(self, options: dict, cfg: dict) -> None:
        if self.variant is None:
            self._adopted_tokenizer(cfg)

    @staticmethod
    def _adopted_tokenizer(cfg: dict) -> tuple[str, str]:
        """``(tokenizer, source)`` of the default store (``index.adopted``); a bad value is exit 2."""
        from .adopted import build_settings
        try:
            s = build_settings(cfg)
        except ValueError as e:
            raise StageError("usage", f"index.json {e}", EXIT_USAGE)
        return s["tokenizer"], s["source"]["tokenizer"]

    def effective_tokenizer(self, cfg: dict) -> tuple[str | None, str]:
        """``(tokenizer or None for the default, source)``: a variant's own, else the adopted one."""
        from ..corpus.ftsplan import DEFAULT_TOKENIZER
        if self.variant is not None:
            return self.tokenizer, "lex_variants"
        tok, src = self._adopted_tokenizer(cfg)
        return (None if tok == DEFAULT_TOKENIZER else tok), src

    def with_variant(self, variant: str, cfg: dict) -> "LexStage":
        from ..corpus.ftsplan import TOKENIZERS
        vs = cfg.get("lex_variants") or {}
        if not _VARIANT_RE.match(variant or ""):
            raise StageError("usage", f"bad variant name {variant!r} (lower case letters, digits, '-', '_')", EXIT_USAGE)
        if variant not in vs or not isinstance(vs[variant], dict):
            raise StageError("usage", f"variant {variant!r} is not in index.json lex_variants "
                                      f"(known: {sorted(vs)})", EXIT_USAGE)
        tok = vs[variant].get("tokenizer")
        if tok not in TOKENIZERS:
            raise StageError("usage", f"lex_variants.{variant}.tokenizer must be one of {list(TOKENIZERS)}",
                             EXIT_USAGE)
        st = copy.copy(self)
        st.name, st.variant_of, st.variant, st.tokenizer = f"{NAME}.{variant}", NAME, variant, tok
        return st

    @property
    def db_name(self) -> str:
        return DB_NAME if self.variant is None else f"corpus.{self.variant}.sqlite"

    def outputs(self, ctx):
        final = ctx.root / self.db_name
        return [final, final.with_name(final.name + ".tmp")]

    def inputs(self, ctx):
        ins = super().inputs(ctx)
        meta = ctx.root / META_FILE
        ins["meta_sha256"] = file_sha256(meta) if meta.is_file() else None
        if self.variant is not None:
            ins["variant"] = {"name": self.variant, "tokenizer": self.tokenizer}
        else:  # the adopted tokenizer: a key only when it is not the default (R2)
            try:
                tok, _ = self.effective_tokenizer(ctx.cfg)
            except StageError as e:
                tok = f"invalid: {e}"
            if tok is not None:
                ins["tokenizer"] = tok
        return ins

    def shard_sha256(self, ctx, name):
        p = ctx.root / name
        return file_sha256(p) if p.is_file() else None

    def run(self, ctx: Context) -> StageResult:
        from ..corpus.db import SqliteStore
        from ..corpus.ftsplan import DEFAULT_TOKENIZER

        L: Layout = ctx.layout
        final = L.root / self.db_name
        tmp = final.with_name(final.name + ".tmp")
        for p in (tmp, tmp.with_name(tmp.name + "-journal")):
            if p.exists():
                ctx.log(f"removing leftover {p.name}")
                p.unlink()
        ctx.set_shards_total(1)
        shards = sorted(p for p in L.chunks.glob("shard-*.jsonl.gz") if re.fullmatch(r"shard-\d+\.jsonl\.gz", p.name))
        tok, tok_src = self.effective_tokenizer(ctx.cfg)
        ctx.log(f"{len(shards)} chunk shards -> {tmp.name} (tokenizer {tok or DEFAULT_TOKENIZER}"
                + (f", {tok_src}" if tok_src != "default" else "") + ")")
        store = SqliteStore(tmp, tokenizer=tok)
        try:
            ld = load_shards(store, shards, ctx.cfg.get("seed"), ctx.log)
            papers = ld["papers"]
            cite_shards = sorted(p for p in L.chunks.glob("cite-shard-*.jsonl.gz") if _CITE_SHARD.fullmatch(p.name))
            lc = load_cites(store, cite_shards, papers, ctx.log) if cite_shards else {"rows": 0, "dropped": 0,
                                                                                    "seconds": 0.0}
            meta = L.root / META_FILE
            warnings = []
            if meta.is_file():
                n_attr, arxiv_titles = _load_attrs(store, meta, papers, ctx.log)
            else:
                n_attr, arxiv_titles = 0, {}
                warnings.append(f"no {META_FILE}: paper_attr is empty, filters unavailable, known-item check is weak")
                ctx.log("warning: " + warnings[-1])
            fin = store.finish_bulk()
            ctx.log(f"finish: optimize {fin['optimize_seconds']} s, analyze {fin['analyze_seconds']} s")
            counts = store.counts()
            census = self._census(L)
            by = census.get("records_by_kind") or {}
            total = census.get("records_total")
            expect = {"paper": census.get("papers"), "chunk": total, "reference": census.get("references"),
                      "chunk_fts": None if total is None else total - by.get("table_row", 0) - by.get("cite_context", 0),
                      "cite_fts": by.get("cite_context", 0), "row_fts": by.get("table_row", 0)}
            mismatched = [t for t in _COUNTED if expect[t] is None or counts[t] != expect[t]]
            err_ids = self._error_ids(L)
            kept_ids = {r["paper_id"] for r in kept_rows(ctx)}
            loaded = set(papers)
            missing_ids = sorted(kept_ids - loaded - err_ids)
            extra_ids = sorted(loaded - kept_ids)
            vocab = store.vocab_summary(20)
            nums = {"counts": {t: counts[t] for t in _COUNTED}, "census": expect,
                    "counts_mismatched": mismatched, "kept_rows": len(kept_ids), "chunk_errors": len(err_ids),
                    "coverage_missing": len(missing_ids) + len(extra_ids), "coverage_missing_ids": missing_ids[:50],
                    "coverage_extra_ids": extra_ids[:50], "vector_rows": counts["vector"],
                    "paper_attr_rows": n_attr, "paper_cat_rows": counts["paper_cat"],
                    "meta_present": meta.is_file(), "shards": len(shards), "cite_shards": len(cite_shards),
                    "cite_context_dropped": lc["dropped"], "cite_load_seconds": lc["seconds"],
                    "load_seconds": ld["seconds"], "rows_per_second": round(ld["rows"] / ld["seconds"], 1)
                    if ld["seconds"] else None, "optimize_seconds": fin["optimize_seconds"],
                    "analyze_seconds": fin["analyze_seconds"], "vocabulary_size": vocab["size"],
                    "top_terms": vocab["top"], "warnings": warnings}
            examples: list = []
            if not mismatched:
                ctx.log("checks: known-item, planner loss, latency")
                q, examples = quality(store, papers, arxiv_titles)
                nums.update(q)
        finally:
            store.close()
        if mismatched:
            tmp.unlink(missing_ok=True)
            if final.exists():
                ctx.log(f"removing {final.name}: it no longer matches the chunk census")
                final.unlink()
            if (ctx.manifest.get("shards") or {}).pop(final.name, None) is not None:
                ctx.save()  # the manifest no longer names a file that is gone
            ctx.log(f"counts differ from the census for {mismatched}: no {final.name} written")
            nums["file_bytes"] = None
        else:
            os.replace(tmp, final)
            nums["file_bytes"] = final.stat().st_size
            ctx.record_shard(final.name, file_sha256(final), counts["chunk"])
            ctx.log(f"wrote {final.name} ({nums['file_bytes'] / 1e9:.2f} GB)")
        return StageResult(numbers=nums, examples=examples, summary=self._summary(nums, ctx),
                           params=self._params(ctx))

    @staticmethod
    def _census(L: Layout) -> dict:
        try:
            return json.loads(L.report_json("chunk").read_text(encoding="utf-8")).get("numbers") or {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _error_ids(L: Layout) -> set:
        p = L.chunks / "errors.jsonl"
        if not p.is_file():
            return set()
        return {json.loads(x)["paper_id"] for x in p.read_text(encoding="utf-8").splitlines() if x.strip()}

    def _params(self, ctx) -> dict:
        from ..corpus.ftsplan import DEFAULT_TOKENIZER
        from ..corpus.search import PARAM_DEFAULTS
        tok, tok_src = self.effective_tokenizer(ctx.cfg)
        return {"db": self.db_name, "variant": self.variant, "tokenizer": tok or DEFAULT_TOKENIZER,
                "tokenizer_source": tok_src,
                "seed": ctx.cfg.get("seed"), "known_item_n": KNOWN_ITEM_N, "planner_queries": PLANNER_N,
                "query_words": QUERY_WORDS, "loss_k": LOSS_K, "unplanned_n": UNPLANNED_N, "timeout_s": TIMEOUT_S,
                "search_params": PARAM_DEFAULTS}

    def _summary(self, n: dict, ctx) -> str:
        g = ctx.gate

        def ok(b, bad="WARN"):
            return "ok" if b else bad

        lines = [f"counts equal: {ok(not n['counts_mismatched'], 'FAIL')}"]
        ki, pl, lat = n.get("known_item"), n.get("planner_loss"), n.get("latency_ms")
        if ki:
            lines.append(f"known-item hit@1 ≥ {g('known_item_hit_at_1', MIN_HIT1)}: "
                         f"{ok((ki['hit_at_1'] or 0) >= g('known_item_hit_at_1', MIN_HIT1))}"
                         + (" (weak: parsed titles, no arXiv metadata)" if ki["weak"] else ""))
        if pl:
            good = (pl["recall_at_50_mean"] or 0) >= g("planner_recall_at_50", MIN_PLANNER_RECALL) and \
                (pl["source_loss"] if pl["source_loss"] is not None else 1) <= g("planner_source_loss", MAX_SOURCE_LOSS)
            lines.append(f"planner loss: {ok(good)} (recall@50 {pl['recall_at_50_mean']} over deduplicated texts, "
                         f"text_sha256; planner ran on {pl['planner_ran']} of {pl['n']} queries)")
        if lat:
            p50, p95 = g("latency_p50_ms", MAX_P50_MS), g("latency_p95_ms", MAX_P95_MS)
            lines.append(f"latency p50 ≤ {p50} ms, p95 ≤ {p95} ms: "
                         f"{ok(lat['planned']['p50'] <= p50 and lat['planned']['p95'] <= p95)} "
                         f"(planned p50 {lat['planned']['p50']} / p95 {lat['planned']['p95']} ms; unplanned "
                         f"p50 {lat['unplanned']['p50']} / p95 {lat['unplanned']['p95']} ms)")
        lines += [f"warning: {w}" for w in n["warnings"]]
        return "\n".join(f"- {x}" for x in lines)

    def checks(self, ctx: Context) -> list[Check]:
        n = ctx.result.numbers
        g = ctx.gate
        ki = n.get("known_item") or {}
        pl = n.get("planner_loss") or {}
        lat = (n.get("latency_ms") or {}).get("planned") or {}
        blocking = [Check("counts_mismatched_tables", len(n["counts_mismatched"]), 0, "=="),
                    # kept inventory ids == loaded ids + chunk-error ids; not configurable (C-rule)
                    Check("coverage_missing", n["coverage_missing"], 0, "=="),
                    Check("vector_rows", n["vector_rows"], 0, "==")]
        measured = [Check("known_item_hit_at_1", ki.get("hit_at_1"), g("known_item_hit_at_1", MIN_HIT1), ">="),
                    Check("known_item_hit_at_10", ki.get("hit_at_10"), g("known_item_hit_at_10", MIN_HIT10), ">="),
                    Check("planner_recall_at_50", pl.get("recall_at_50_mean"),
                          g("planner_recall_at_50", MIN_PLANNER_RECALL), ">="),
                    Check("planner_source_loss", pl.get("source_loss"), g("planner_source_loss", MAX_SOURCE_LOSS),
                          "<="),
                    Check("latency_p50_ms", lat.get("p50"), g("latency_p50_ms", MAX_P50_MS), "<="),
                    Check("latency_p95_ms", lat.get("p95"), g("latency_p95_ms", MAX_P95_MS), "<="),
                    Check("unplanned_timeout_share", _timeout_share(n), MAX_TIMEOUT_SHARE, "<=")]
        for c in measured:  # measurement proxies (addendum Part C): advisory
            c.advisory = True
        return blocking + measured


STAGE = LexStage()
