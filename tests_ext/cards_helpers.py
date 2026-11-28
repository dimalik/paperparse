"""A hand-built corpus for the PKG-178 tests (cards, facets, lists, targets): four papers with bundles,
rich records (table rows, a citation context), enrich records with facets and an alias file, card
files of every profile and card vectors from a stub embedder. No network.

- ``A``: task GEC (alias ``gec``), language Italian (alias ``italian`` → ``it``); cites ``C`` in a
  sentence with QUOKKAWORD.
- ``B``: method "error correction", keyword ZEBRAFINCH (model-written, not in the paper's text: only its
  ``card1`` has it).
- ``C``: no enrich record (``card0`` only); QUOKKAWORD reaches it only through ``A``'s citing sentence.
- ``D``: no enrich record; WOMBATWORD only in the last row of its table's HTML (the Markdown, which the
  table record indexes, lacks it): only a ``table_row`` record has it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from corpus_helpers import write_parse_dir
from enrich_helpers import example_record, make_enrich_doc

from paperparse_ext.corpus.bundle import add_paper
from paperparse_ext.corpus.cards import build_cards, card_vector_dir, write_card_vectors
from paperparse_ext.corpus.chunker import RichConfig, chunk_paper
from paperparse_ext.corpus.db import card_db_path, card_rows_digest, open_db, write_card_db
from paperparse_ext.enrich import store as enrich_store

SHAS = {"A": "a1" * 32, "B": "b2" * 32, "C": "c3" * 32, "D": "d4" * 32}
PID = {k: v[:16] for k, v in SHAS.items()}
TITLES = {"A": "Alpha Widgets for Italian", "B": "Beta Widget Analysis", "C": "Gamma Widget Sampling",
          "D": "Delta Widget Tables"}
ALIASES = {"task": {"gec": "grammatical error correction"}, "language": {"italian": "it"}}
MODEL = "stub/hash-64"


class StubEmbedder:
    """Unit vectors from hashed lower-case words (no network)."""

    model_id = MODEL
    dim = 64

    def vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for w in (text or "").lower().replace(";", " ").replace(":", " ").split():
            h = int(hashlib.md5(w.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = float(np.linalg.norm(v)) or 1.0
        return v / n

    def embed_query(self, text: str):
        return self.vec(text)

    def put_all(self, store) -> int:
        rows = []
        for r in store.chunks_for_embedding(self.model_id, kinds=None):
            rows.append({"chunk_id": r["chunk_id"], "paper_id": r["paper_id"], "model_id": self.model_id,
                         "dim": self.dim, "dtype": "float16", "text_sha256": r["text_sha256"],
                         "vec": self.vec(r["text_embed"]).astype(np.float16).tobytes()})
        return store.put_vectors(rows)


CITING = {"A": "QUOKKAWORD sampling [1] is fast.", "B": "QUOKKAWORD tuning [1] helps a lot.",
          "D": "QUOKKAWORD QUOKKAWORD sampling sampling [1] again."}


def _doc(key: str, citers=("A",)) -> dict:
    d = make_enrich_doc(SHAS[key])
    for b in d["blocks"]:
        if b["role"] == "title":
            b["text"] = b["md"] = TITLES[key]
        if key in citers and b["id"] == "p000-b005":
            b["text"] = b["md"] = CITING[key]
        if key == "D" and b["id"] == "p001-b008":
            rows = "\n".join(f"| row{i} | {i} |" for i in range(39))
            b["text"] = b["md"] = f"| name | value |\n|---|---|\n{rows}"
    for t in d["tables"]:
        if key == "D" and t["id"] == "p001-b008":  # the HTML has one more row than the Markdown
            t["md"] = next(b["md"] for b in d["blocks"] if b["id"] == "p001-b008")
            t["html"] = ("<table><thead><tr><th>name</th><th>value</th></tr></thead><tbody>"
                         + "".join(f"<tr><td>row{i}</td><td>{i}</td></tr>" for i in range(39))
                         + "<tr><td>WOMBATWORD</td><td>39</td></tr></tbody></table>")
    return d


def _record(key: str) -> dict:
    r = example_record(PID[key], model="hosted:openrouter:test/model-a")
    m = r["meta"]
    if key == "A":
        r["keywords"] = [{"term": "widget analysis"}]
        m["datasets"], m["metrics"] = [], []
    else:  # B
        r["keywords"] = [{"term": "ZEBRAFINCH"}, {"term": "widgets"}]
        m["tasks"], m["datasets"], m["metrics"], m["languages"] = [], [], [], []
        m["methods"] = [{"name": "error correction",
                         "evidence": [{"id": "b:p001-b014", "quote": "error correction"}]},
                        {"name": "Error-Correction", "evidence": [{"id": "b:p001-b014", "quote": "error correction"}]},
                        {"name": "made up method", "evidence": [{"id": "b:p001-b014", "quote": "not in the text"}]}]
    r["facts"] = []
    return r


def build_corpus(tmp_path: Path, *, cards: bool = True, vectors: bool = True, enrich: bool = True,
                 citers=("A",)) -> Path:
    """``citers``: the papers whose sentence cites ``C`` (``A``; also ``B`` and ``D`` for the hold-out tests)."""
    corpus = tmp_path / "corpus"
    docs = {k: _doc(k, citers) for k in SHAS}
    for k, d in docs.items():
        add_paper(corpus, write_parse_dir(tmp_path / f"parse-{k}", doc=copy.deepcopy(d)))
    db = corpus / "corpus.sqlite"
    db.unlink()  # rebuilt with the rich records (add_paper indexes the base kinds only)
    s = open_db(db)
    rich = RichConfig()
    def refs(k):
        return {"paper_id": PID[k], "entries": [{"ordinal": 0, "ref_id": "r001", "status": "in_corpus",
                                                 "paper_id": PID["C"]}],
                "mentions": [{"block_id": "p000-b005", "ordinal": 0, "sentence_index": 0}]}
    chunked = {k: chunk_paper(d, rich=rich, refs=refs(k) if k in citers else None,
                              cited_titles={PID["C"]: TITLES["C"]}) for k, d in docs.items()}
    s.bulk_load(chunked[k] for k in sorted(chunked, key=lambda x: PID[x]))
    for k in citers:
        s.bulk_load_cites(chunked[k]["cite_contexts"])
    s.finish_bulk()
    emb = StubEmbedder()
    emb.put_all(s)
    if enrich:
        (corpus / "enrich").mkdir(parents=True, exist_ok=True)
        (corpus / "enrich" / "aliases.json").write_text(json.dumps(ALIASES), encoding="utf-8")
        for k in ("A", "B"):
            enrich_store.put(corpus, _record(k))
    if cards:
        write_cards(corpus, s, vectors=vectors)
    s.close()
    return corpus


def current(corpus: Path, store) -> tuple[str | None, dict]:
    """``(enrich profile id, {paper_id: record})`` through ``enrich.run.current_records``."""
    from paperparse_ext.enrich.run import current_records
    prof_id = enrich_store.current_profile(corpus)
    if not prof_id:
        return None, {}
    prof = _record("A")["profile"]
    pids = [p["paper_id"] for p in store.papers_for_cards()]
    return prof_id, {p: r for p, (r, _) in current_records(corpus, prof, pids).items()}


def write_cards(corpus: Path, store, *, vectors: bool = True) -> dict:
    from paperparse_ext.corpus.cards import keyword_flags
    prof_id, recs = current(corpus, store)
    rows = list(build_cards(corpus, prof_id, papers=store.papers_for_cards(), records=recs if prof_id else None))
    kw = keyword_flags(recs, enrich_store.load_aliases(corpus))
    by: dict = {}
    for r in rows:
        by.setdefault(r["profile"], []).append(r)
    emb = StubEmbedder()
    for prof, rs in by.items():
        p = card_db_path(corpus, prof)
        if p.parent.exists():
            shutil.rmtree(p.parent)
        p.parent.mkdir(parents=True)
        write_card_db(p, prof, rs, keywords=kw if prof == "card1" else None)
        if vectors:
            ids = [r["paper_id"] for r in sorted(rs, key=lambda r: r["paper_id"])]
            texts = {r["paper_id"]: r["text"] for r in rs}
            write_card_vectors(card_vector_dir(corpus, prof, MODEL), ids,
                               np.stack([emb.vec(texts[i]) for i in ids]).astype(np.float16), model_id=MODEL,
                               digest=card_rows_digest(rs))
    return by
