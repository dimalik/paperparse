"""findbench runner: search variants over the frozen queries -> one run file per variant.

Sequential and deterministic: every variant sees the non-dropped queries in the same seeded
order, so a variant that stops early has scored an unbiased subset. Resumable per (variant, qid).
A result whose mode differs from the requested one (degraded) is never written.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Callable, Sequence

__all__ = ["load_queries", "load_variants", "kinds_for", "query_text", "query_order", "run",
           "missing_gold", "BY_TARGET", "RETRIES", "RETRY_PAUSE_S", "VARIANTS_SCHEMA"]

VARIANTS_SCHEMA = "findbench-variants/2"
RETRIES = 3
RETRY_PAUSE_S = 20.0
BY_TARGET = {
    "passage": None,
    "result": ["table", "passage"],
    "figure": ["figure"],
    "equation": ["equation"],
    "table": ["table"],  # PKG-180: QS-S questions about a table
    "section": ["passage", "table", "equation", "figure"],
    "paper": ["paper", "passage", "table", "figure"],
}

_sleep: Callable[[float], None] = time.sleep   # patched in tests


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_queries(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def load_variants(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data["variants"] if isinstance(data, dict) else data
    if isinstance(data, dict) and data.get("schema") not in (None, VARIANTS_SCHEMA):
        raise ValueError(f"variants schema {data.get('schema')!r}, expected {VARIANTS_SCHEMA}")
    names = [v["name"] for v in rows]
    if len(set(names)) != len(names):
        raise ValueError("duplicate variant names")
    for v in rows:
        if v["mode"] not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"{v['name']}: unknown mode {v['mode']!r}")
        if v.get("kinds", "all") not in ("all", "by_target"):
            raise ValueError(f"{v['name']}: kinds must be 'all' or 'by_target'")
        rr = v.get("rerank")
        if rr is not None and rr.get("input", "plain") not in ("plain", "labelled", "alex"):
            raise ValueError(f"{v['name']}: unknown rerank input {rr.get('input')!r}")
    return rows


def kinds_for(variant: dict, q: dict) -> list[str] | None:
    if variant.get("kinds", "all") == "all":
        return None
    target = q.get("target") or "passage"
    if target not in BY_TARGET:
        raise ValueError(f"{q.get('qid')}: unknown target {target!r}")
    k = BY_TARGET[target]
    return None if k is None else list(k)


def query_text(variant: dict, q: dict) -> str | None:
    field = variant.get("query_field", "query")
    if field == "query":
        return q.get("query")
    if field.startswith("variants."):
        return (q.get("variants") or {}).get(field.split(".", 1)[1]) or None
    raise ValueError(f"{variant['name']}: unknown query_field {field!r}")


def query_order(queries: Sequence[dict], seed: int) -> list[dict]:
    """Non-dropped queries, sorted by qid, then shuffled with ``seed``."""
    keep = sorted((q for q in queries if q.get("status") != "dropped"), key=lambda q: q["qid"])
    random.Random(seed).shuffle(keep)
    return keep


def missing_gold(store, queries: Sequence[dict]) -> list[str]:
    miss: list[str] = []
    seen: set[str] = set()
    for q in queries:
        if q.get("status") == "dropped":
            continue
        for cid in (q.get("gold") or {}).get("chunk_ids") or []:
            if cid not in seen:
                seen.add(cid)
                if store.get_chunk(cid) is None:
                    miss.append(cid)
    return miss


def _done_qids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.add(json.loads(line)["qid"])
            except (ValueError, KeyError):
                continue
    return out


def _embed_cfg(store):
    import os
    from paperparse_ext.corpus.embed import embed_config
    have = list(store.vector_models())
    if not os.environ.get("PAPERPARSE_EMBED_MODEL") and len(have) == 1:  # the model the corpus was embedded with
        model, _, dim = have[0].partition("@")
        return embed_config(model, int(dim) if dim else None)
    return embed_config()


def run(*, db: Path, queries: Path, variants: Path, out: Path, only: Sequence[str] | None = None,
        k: int = 25, max_chars: int = 1200, max_usd: float = 0.50, order_seed: int = 20261125,
        transport=None, ledger: Path | None = None, log=None) -> int:
    """Run the variants; returns the exit code (0 ok, 2 usage / missing gold)."""
    from paperparse_ext.corpus.db import EmbedCache, open_db
    from paperparse_ext.corpus.embed import Embedder, OpenRouterClient, default_cache_path, load_key
    from paperparse_ext.corpus.rerank import OpenRouterReranker
    from paperparse_ext.corpus.search import search
    from paperparse_ext.corpus.spend import Budget

    from .rerank_input import InputFormReranker

    def say(msg: str) -> None:
        if log:
            log(msg)

    out = Path(out)
    vrows = load_variants(variants)
    if only:
        unknown = [n for n in only if n not in {v["name"] for v in vrows}]
        if unknown:
            say(f"unknown variant(s): {unknown}")
            return 2
        vrows = [v for v in vrows if v["name"] in set(only)]
    qs = load_queries(queries)
    store = open_db(db)
    try:
        miss = missing_gold(store, qs)
        if miss:
            say(f"{len(miss)} gold chunk id(s) not in the db (re-parsed corpus?): {miss[:10]}")
            return 2
        order = query_order(qs, order_seed)
        out.mkdir(parents=True, exist_ok=True)
        meta_path = out / "run-meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        meta.update({"schema": "findbench-run/1", "variants_file": str(variants),
                     "variants_sha256": sha256_file(variants), "queries_file": str(queries),
                     "queries_sha256": sha256_file(queries), "db": str(db), "counts": store.counts(),
                     "k": k, "max_chars": max_chars, "order_seed": order_seed,
                     "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        meta.setdefault("variants", {})

        budget = Budget(ledger, command_cap=max_usd)
        key = load_key()
        client = OpenRouterClient(key, transport=transport) if key else None
        embedder = None
        if key and any(v["mode"] != "bm25" for v in vrows):
            embedder = Embedder(_embed_cfg(store), client, budget, EmbedCache(default_cache_path()))
        rerankers: dict[tuple, InputFormReranker] = {}
        sections: dict[str, str | None] = {}

        def section_of(cid: str) -> str | None:
            if cid not in sections:
                c = store.get_chunk(cid)
                sections[cid] = c.get("section_id") if c else None
            return sections[cid]

        for v in vrows:
            name = v["name"]
            rr = v.get("rerank")
            vm = {"status": "ok", "n_done": 0, "reason": None, "cost_usd": 0.0,
                  "rerank_model": rr["model"] if rr else None, "input": rr.get("input", "plain") if rr else None,
                  "max_hits": 0}
            meta["variants"][name] = vm
            needs_key = v["mode"] != "bm25" or rr is not None
            if needs_key and not key:
                vm.update(status="unavailable", reason="no key")
                say(f"{name}: unavailable (no key)")
                continue
            reranker = None
            if rr:
                rk = (rr["model"], rr.get("input", "plain"))
                if rk not in rerankers:
                    rerankers[rk] = InputFormReranker(OpenRouterReranker(client, budget, rr["model"]), rk[1])
                reranker = rerankers[rk]
            expected = v["mode"] + ("+rerank" if reranker else "")
            emb = embedder if v["mode"] != "bm25" else None
            path = out / f"{name}.jsonl"
            done = _done_qids(path)
            vm["n_done"] = len(done)
            spent0 = budget.spent
            types = v.get("types")
            for q in order:
                if types and q.get("type") not in types:
                    continue
                text = query_text(v, q)
                if not text or q["qid"] in done:
                    continue
                tries = 0
                while True:
                    t0 = time.perf_counter()
                    try:
                        res = search(store, text, k=k, max_chars=max_chars, kinds=kinds_for(v, q),
                                     pool=int(v.get("pool", 50)), mode=v["mode"], embedder=emb,
                                     embedder_error=None if emb else "no embedder", reranker=reranker)
                    except ValueError as e:  # e.g. a query without searchable words
                        res = {"mode": expected, "hits": [], "error": str(e)}
                    latency = (time.perf_counter() - t0) * 1000.0
                    if res["mode"] == expected:
                        break
                    if reranker is not None and tries < RETRIES:
                        tries += 1
                        _sleep(RETRY_PAUSE_S)
                        continue
                    break
                if res["mode"] != expected:
                    vm.update(status="partial",
                              reason=f"returned {res['mode']!r} at {q['qid']}: " + "; ".join(res.get("degraded") or []))
                    say(f"{name}: partial after {vm['n_done']} ({vm['reason']})")
                    break
                hits = [{"rank": i, "chunk_id": h["chunk_id"], "paper_id": h["paper_id"],
                         "section_id": section_of(h["chunk_id"]), "kind": h["kind"], "object_id": h.get("object_id"),
                         "score": h.get("score"), "text": h.get("text")}
                        for i, h in enumerate(res["hits"], 1)]
                line = {"qid": q["qid"], "variant": name, "mode": res["mode"], "latency_ms": round(latency, 3),
                        "hits": hits}
                if res.get("error"):
                    line["error"] = res["error"]
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                vm["n_done"] += 1
                vm["max_hits"] = max(vm["max_hits"], len(hits))
            vm["cost_usd"] = round(budget.spent - spent0, 8)
            say(f"{name}: {vm['status']} n={vm['n_done']}")
        meta["deep"] = 25
        meta["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta["cost_usd"] = round(budget.spent, 8)
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        return 0
    finally:
        store.close()
