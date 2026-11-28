"""PKG-20261127-181: the citation hold-out is enforced by the runner — a citation-derived query does not
return its source context through ``cited-bm25`` and the citing paper is absent; without ``exclude`` (the
control) both come back."""

from __future__ import annotations

import json

import sets_helpers as sh
from bench_helpers import bench_index
from paperparse_ext.corpus.db import open_db
from paperparse_ext.findbench.run import check_variant_v3, run_variants


def _lines(path):
    return {json.loads(x)["qid"]: json.loads(x) for x in path.read_text().splitlines()}


def test_hold_out_removes_the_source_context_and_the_citing_paper(tmp_path_factory, tmp_path):
    idx = bench_index(tmp_path_factory)
    store = open_db(idx / "corpus.sqlite")
    try:
        citing, cited = sh.pid(3), sh.pid(4)
        src = [c for c in store.conn.execute("SELECT chunk_id, paper_id, meta FROM chunk WHERE kind = 'cite_context'")
               if json.loads(c[2] or "{}").get("citing_paper_id") == citing and c[1] == cited]
        assert src, "the fixture has a citation context of paper 3 under paper 4"
        src_ids = {c[0] for c in src}
        text = sh.single_clean(3)
        base = {"set": "qs-c", "_sets": ["qs-c"], "type": "T6", "target": "paper", "origin": "citation", "query": text,
                "gold": {"paper_ids": [cited], "chunk_ids": [], "sections": []},
                "source": {"paper_ids": [citing], "citing_paper_id": citing}}
        held = dict(base, qid="held", exclude={"paper_ids": [citing], "citing_paper_ids": [citing]})
        control = dict(base, qid="control", exclude={"paper_ids": [], "citing_paper_ids": []})
        v = check_variant_v3({"name": "cited", "mode": "bm25", "lists": ["chunk-bm25", "cited-bm25"], "pool": 50})
        run_variants(store, [held, control], [v], tmp_path / "runs")
        lines = _lines(tmp_path / "runs" / "cited.jsonl")

        def contexts(line):
            return {c for h in line["hits"] for c in (h.get("support") or []) + [h["chunk_id"]]}

        assert contexts(lines["control"]) & src_ids, "control: the source context comes back through cited-bm25"
        assert citing in lines["control"]["pool"], "control: the citing paper is a candidate"
        assert not contexts(lines["held"]) & src_ids
        assert citing not in lines["held"]["pool"] and citing not in {h["paper_id"] for h in lines["held"]["hits"]}
        assert cited in lines["held"]["pool"]  # the cited paper is still found (other papers cite it too)
    finally:
        store.close()
