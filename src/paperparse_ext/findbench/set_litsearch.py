"""QS-L, QS-L (any), G-b and QS-L′ from LitSearch ([D85] §9.2).

Mapping (precision first): a LitSearch corpus paper maps to an index paper when their
``lit.ids.title_key`` are equal, the key has at least ``MIN_KEY_WORDS`` words, the key is unique on
both sides (two index papers — kept, eligible or not — or two LitSearch papers with one key: unmapped,
counted ``ambiguous``), the index paper is eligible, and the two abstracts do not disagree (both
present and token F1 < ``ABSTRACT_F1_MIN`` → refused, counted ``abstract_disagree``; the advisory
negative probe of C-175). Every refusal is counted (the recall cost).

- QS-L (``qs-l``): queries whose **every** gold paper maps; QS-L (any) (``qs-l-any``): at least one
  maps (gold = the mapped ones; ``source.n_gold_total`` keeps the published count). A query that
  contains a gold title is dropped and counted. qids hash the published (query, gold ids).
- G-b: 30 seeded QS-L queries (``gold_core``).
- QS-L′ (``qs-l-prime``): every LitSearch query with gold in LitSearch's own corpus, unchanged (a
  title in a query is only counted), and that corpus exported as chunk-shard lines (``{paper, chunks: [one "paper" record], sections, references, stats}``,
  ``paper_id`` = ``sha256("litsearch|<corpusid>")[:16]``) for the embed stage; queries unchanged.

Counts by LitSearch's own categories (``query_set``, ``specificity``, ``quality``) are reported.
"""

from __future__ import annotations

import gzip
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .sets_common import ease, make_qid, make_record, title_leak

__all__ = ["build", "map_corpus", "export_corpus", "ls_paper_id", "MIN_KEY_WORDS", "ABSTRACT_F1_MIN"]

MIN_KEY_WORDS = 3
ABSTRACT_F1_MIN = 0.3
EXPORT_SHARD = 5000


def ls_paper_id(corpusid: int) -> str:
    return hashlib.sha256(f"litsearch|{corpusid}".encode()).hexdigest()[:16]


def map_corpus(corpus, ls_corpus: dict) -> tuple[dict, dict]:
    """``({corpusid: paper_id}, counts)``."""
    from ..index.textmatch import abstract_f1
    from ..lit.ids import title_key
    ours: dict = defaultdict(list)
    for pid, p in corpus.papers.items():
        k = title_key(p["title"])
        if k:
            ours[k].append(pid)
    theirs: dict = defaultdict(list)
    for cid, r in ls_corpus.items():
        theirs[title_key(r["title"])].append(cid)
    counts = Counter()
    out = {}
    for k, cids in sorted(theirs.items()):
        if not k:
            counts["empty_title"] += len(cids)
            continue
        if k not in ours:
            counts["not_in_corpus"] += len(cids)
            continue
        if len(k.split()) < MIN_KEY_WORDS:
            counts["short_title"] += len(cids)
            continue
        if len(cids) > 1 or len(ours[k]) > 1:
            counts["ambiguous"] += len(cids)
            continue
        pid, cid = ours[k][0], cids[0]
        if not corpus.papers[pid]["eligible"]:
            counts["not_eligible"] += 1
            continue
        a, b = ls_corpus[cid].get("abstract") or "", corpus.papers[pid]["abstract"] or ""
        if a.strip() and b.strip() and abstract_f1(a, b) < ABSTRACT_F1_MIN:
            counts["abstract_disagree"] += 1
            continue
        out[cid] = pid
        counts["mapped"] += 1
    return out, dict(sorted(counts.items()))


def _cats(qs) -> dict:
    out = {}
    for f in ("query_set", "specificity", "quality"):
        out[f] = dict(sorted(Counter(str(q.get(f)) for q in qs).items()))
    return out


def build(corpus, data: dict | None) -> tuple[dict[str, list[dict]], dict, list[dict]]:
    """``({"qs-l", "qs-l-any", "qs-l-prime": records}, stats, export_lines)``; empty when ``data`` is None."""
    if data is None:
        return {"qs-l": [], "qs-l-any": [], "qs-l-prime": []}, {"present": False}, []
    m, mcounts = map_corpus(corpus, data["corpus"])
    full, anyq, prime = [], [], []
    drop = Counter()
    full_src, any_src = [], []
    seen: Counter = Counter()
    for q in data["queries"]:
        row, gold = q["row"], list(dict.fromkeys(q["corpusids"]))
        key = (q["query"], tuple(sorted(gold)))
        seen[key] += 1
        tag = "" if seen[key] == 1 else f"#{seen[key]}"  # an exact repeat of the published pair
        base = {"family": "litsearch", "litsearch_row": row, "corpusids": gold, "query_set": q.get("query_set"),
                "specificity": q.get("specificity"), "quality": q.get("quality"), "n_gold_total": len(gold)}
        in_own = [c for c in gold if c in data["corpus"]]
        if in_own:  # QS-L′ is LitSearch as published: nothing dropped, a title in a query only counted
            if any(title_leak(q["query"], data["corpus"][c]["title"]) for c in in_own):
                drop["prime_title_in_query_kept"] += 1
            pids = [ls_paper_id(c) for c in in_own]
            gtext = "\n".join(f"{data['corpus'][c]['title']}\n{data['corpus'][c]['abstract']}" for c in in_own)
            prime.append(make_record(qid=make_qid("qslp", *key) + tag, set_="qs-l-prime", type_="T6", target="paper",
                                     query=q["query"], origin="human", source={**base, "corpus": "litsearch"},
                                     paper_ids=pids, chunk_ids=[_chunk_id(p) for p in pids],
                                     ease_=ease(q["query"], gtext, data["corpus"][in_own[0]]["title"])))
        mapped = [m[c] for c in gold if c in m]
        if not mapped:
            continue
        if any(title_leak(q["query"], corpus.papers[p]["title"]) for p in mapped):
            drop["title_in_query"] += 1
            continue
        src = {**base, "paper_ids": sorted(set(mapped))}
        gtext = "\n".join(f"{corpus.papers[p]['title']}\n{corpus.papers[p]['abstract']}" for p in mapped)
        e = ease(q["query"], gtext, corpus.papers[mapped[0]]["title"])
        anyq.append(make_record(qid=make_qid("qsla", *key) + tag, set_="qs-l-any", type_="T6", target="paper",
                                query=q["query"], origin="human", source=src, paper_ids=mapped, ease_=e))
        any_src.append(q)
        if len(mapped) == len(gold):
            full.append(make_record(qid=make_qid("qsl", *key) + tag, set_="qs-l", type_="T6", target="paper",
                                    query=q["query"], origin="human", source=src, paper_ids=mapped, ease_=e))
            full_src.append(q)
    stats = {"present": True, "queries": len(data["queries"]), "corpus_papers": len(data["corpus"]),
             "mapping": mcounts, "dropped": dict(drop), "qs-l": len(full), "qs-l-any": len(anyq),
             "qs-l-prime": len(prime), "by_category": {"all": _cats(data["queries"]), "qs-l": _cats(full_src),
                                                        "qs-l-any": _cats(any_src)}}
    return {"qs-l": full, "qs-l-any": anyq, "qs-l-prime": prime}, stats, export_lines(data["corpus"])


def _chunk_id(pid: str) -> str:
    return hashlib.sha256(f"{pid}|paper|paper|0".encode()).hexdigest()[:24]


def export_lines(ls_corpus: dict) -> list[dict]:
    from ..corpus.chunker import est_tokens, index_text
    out = []
    for cid in sorted(ls_corpus):
        r = ls_corpus[cid]
        pid = ls_paper_id(cid)
        title, abstract = " ".join((r.get("title") or "").split()), (r.get("abstract") or "").strip()
        te = index_text(title + "\n" + abstract)
        out.append({"paper": {"paper_id": pid, "title": title, "abstract": abstract, "source": "litsearch",
                              "corpusid": cid},
                    "chunks": [{"chunk_id": _chunk_id(pid), "paper_id": pid, "kind": "paper", "ordinal": 0,
                                "section_id": None, "section_path": [], "page_start": None, "page_end": None,
                                "bbox": None, "object_id": None, "block_ids": [], "header": title, "body": abstract,
                                "text_embed": te, "text_sha256": hashlib.sha256(te.encode("utf-8")).hexdigest(),
                                "n_tokens_est": est_tokens(te), "meta": {"corpusid": cid}}],
                    "sections": [], "references": [], "stats": {"paper": 1}})
    return out


def export_corpus(lines: list[dict], out_dir: Path) -> dict:
    """``out_dir/shard-NNNN.jsonl.gz`` (gzip ``mtime=0``, canonical lines). Returns ``{name: sha256}``.
    The directory is made exact: shards of an earlier, larger export (or every shard when ``lines`` is
    empty) are removed."""
    from ..index.layout import dumps_line, write_bytes_atomic
    from .sets_common import guard_path
    out = {}
    d = guard_path(Path(out_dir))
    for i in range(0, len(lines), EXPORT_SHARD):
        name = f"shard-{i // EXPORT_SHARD:04d}.jsonl.gz"
        data = "".join(dumps_line(x) + "\n" for x in lines[i:i + EXPORT_SHARD]).encode("utf-8")
        gz = gzip.compress(data, compresslevel=6, mtime=0)
        write_bytes_atomic(Path(out_dir) / name, gz)
        out[name] = hashlib.sha256(gz).hexdigest()
    if d.is_dir():
        for p in d.glob("shard-*.jsonl.gz"):
            if p.name not in out:
                p.unlink()
    return out
