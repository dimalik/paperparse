"""PKG-20261127-172 scale check (not in the suite): a synthetic index of ``PP_LEX_SCALE`` records
made by repeating the fold papers' chunked output with altered ids, loaded with ``bulk_load``;
reports load rows per second, file size, and p50 / p95 latency with and without the planner.

Opt-in (CPU only, no network)::

    PP_LEX_SCALE=2000000 PP_LEX_SCALE_DIR=/some/scratch PYTHONPATH=src \\
        .venv/bin/python -m pytest tests_ext/test_lex_scale.py -q -s -m slow

``PP_LEX_SCALE_SRC`` (default: the findbench corpus bundles) holds ``*/paper.json`` parser outputs.
The numbers are printed and written to ``$PP_LEX_SCALE_DIR/lex-scale.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

import pytest

SRC = Path(os.environ.get("PP_LEX_SCALE_SRC", "/home/dimi/dev/paperparse-recovery/findbench/corpus/papers"))
N_RECORDS = int(os.environ.get("PP_LEX_SCALE", "0") or 0)
COPIES_PER_BATCH = 20
N_QUERIES = 1300
N_UNPLANNED = 100
N_RESCORE = 200
TIMEOUT_S = 30.0

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not N_RECORDS, reason="scale check: set PP_LEX_SCALE (records) to run")]


def _h(s: str, n: int) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:n]


def copy_of(ch: dict, k: int) -> dict:
    """The chunked paper ``ch`` as copy ``k``: new paper id and record ids, same text."""
    pid = _h(f"{ch['paper']['paper_id']}|{k}", 16)
    paper = {**ch["paper"], "paper_id": pid, "source_sha256": pid + ch["paper"]["source_sha256"][16:]}
    chunks = [{**c, "paper_id": pid, "chunk_id": _h(f"{c['chunk_id']}|{k}", 24)} for c in ch["chunks"]]
    return {"paper": paper, "sections": ch["sections"], "references": ch["references"], "chunks": chunks}


def pct(v):
    s = sorted(v)
    return {q: round(s[max(1, -(-q * len(s) // 100)) - 1], 2) for q in (50, 95)} if s else {}


def test_scale(tmp_path):
    from paperparse_ext.corpus.chunker import chunk_paper, split_sentences
    from paperparse_ext.corpus.db import QueryTimeout, open_db
    from paperparse_ext.corpus.search import search

    base = [chunk_paper(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(SRC.glob("*/paper.json"))]
    per_copy = sum(len(c["chunks"]) for c in base)
    copies = -(-N_RECORDS // per_copy)
    out_dir = Path(os.environ.get("PP_LEX_SCALE_DIR") or tmp_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / "lex-scale.sqlite"
    for p in (db, db.with_name(db.name + "-journal")):
        p.unlink(missing_ok=True)
    s = open_db(db)
    t0 = time.monotonic()
    for k0 in range(0, copies, COPIES_PER_BATCH):
        s.bulk_load(copy_of(ch, k) for k in range(k0, min(copies, k0 + COPIES_PER_BATCH)) for ch in base)
        done = min(copies, k0 + COPIES_PER_BATCH) * per_copy
        print(f"loaded {done} records, {done / (time.monotonic() - t0):.0f} records/s", flush=True)
    load_s = time.monotonic() - t0
    fin = s.finish_bulk()
    n = s.n_chunks()
    size = db.stat().st_size

    rng = random.Random(20261127)
    passages = [c["body"] for ch in base for c in ch["chunks"] if c["kind"] == "passage" and (c["body"] or "").strip()]
    titles = [ch["paper"]["title"] for ch in base if ch["paper"]["title"]]
    queries = list(titles)
    while len(queries) < N_QUERIES:
        body = rng.choice(passages)
        first = split_sentences(" ".join(body.split()))[0]
        q = " ".join(first.split()[:12])
        if any(w.isalnum() for w in q.split()):
            queries.append(q)
    queries = queries[:N_QUERIES]

    def run(q, planner):
        t = time.perf_counter()
        r = search(s, q, mode="bm25", k=10, planner=planner)
        return (time.perf_counter() - t) * 1000.0, r

    t_vocab = time.perf_counter()
    s.term_stats(["the", "of", "model", "learning"])
    vocab_ms = (time.perf_counter() - t_vocab) * 1000.0
    for q in queries:  # warm-up
        run(q, "auto")
    planned, postings, kept = [], [], []
    for q in queries:
        ms, r = run(q, "auto")
        planned.append(ms)
        postings.append(r.get("planner", {}).get("postings", 0))
        kept.append(len(r.get("planner", {}).get("kept", [])))
    raw, timeouts = [], 0
    for q in queries[:N_UNPLANNED]:
        try:
            with s.deadline(TIMEOUT_S):
                raw.append(run(q, "off")[0])
        except QueryTimeout:
            raw.append(TIMEOUT_S * 1000)
            timeouts += 1
    # Planner agreement on 100 queries: the distinct texts (text_sha256) in the unplanned top 50 that the
    # planned top 50 keeps. Each synthetic text is repeated ~880 times, so a top 50 holds only a few
    # distinct texts (often one): this is "best distinct records retained", not recall@50; a deeper fetch
    # to 50 distinct texts would need ~44k rows (over the 32k cap).
    from paperparse_ext.corpus.search import DEFAULT_KINDS, lexical
    rec = []
    for q in queries[N_QUERIES - 100:]:
        try:
            with s.deadline(TIMEOUT_S):
                off = {r["text_sha256"] for r in lexical(s, q, kinds=DEFAULT_KINDS, paper_id=None, limit=50,
                                                         planner="off")[0]}
        except QueryTimeout:
            continue
        on = {r["text_sha256"] for r in lexical(s, q, kinds=DEFAULT_KINDS, paper_id=None, limit=50)[0]}
        if off:
            rec.append(len(on & off) / len(off))
    # what exact BM25 re-scoring (k1 / b other than FTS5's) adds, depth 1000, planner on
    added, rescore_ms, cand = [], [], []
    for q in queries[:N_RESCORE]:
        base_ms, _ = run(q, "auto")
        t = time.perf_counter()
        r = search(s, q, mode="bm25", k=10, params={"bm25_b": 0.5})
        ms = (time.perf_counter() - t) * 1000.0
        added.append(ms - base_ms)
        rescore_ms.append(r["timings"]["rescore_ms"])
        cand.append(r["timings"]["rescore_candidates"])
    res = {"records": n, "papers": copies * len(base), "file_bytes": size, "load_seconds": round(load_s, 1),
           "rows_per_second": round(n / load_s, 1), **fin, "term_stats_4_terms_ms": round(vocab_ms, 2),
           "planned_ms": {**pct(planned), "n": len(planned)}, "unplanned_ms": {**pct(raw), "n": len(raw),
                                                                                  "timeouts": timeouts},
           "planner_postings": pct(postings), "planner_kept_terms": pct(kept),
           "planner_best_distinct_records_retained_at_50": round(sum(rec) / len(rec), 4) if rec else None,
           "recall_n": len(rec), "rescore_added_ms": {**pct(added), "n": len(added)},
           "rescore_timing_ms": pct(rescore_ms), "rescore_candidates": pct(cand)}
    s.close()
    (out_dir / "lex-scale.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    assert res["planned_ms"]["n"] == N_QUERIES
