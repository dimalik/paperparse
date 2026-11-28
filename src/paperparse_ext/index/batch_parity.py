"""``paperparse-index batch-parity --index DIR --model ID [--n 200] [--max-usd 0.01]`` (PKG-20261128-191).

Before a hosted arm is embedded through its provider's batch API, the same ``N`` texts go through the batch API and
through the provider's direct interactive endpoint (``corpus.batch_embed.parity``): every cosine must reach
``PARITY_MIN_COSINE`` (0.999). The texts are a seeded sample of the records the arm would embed (the ``chunk-dense``
kinds of ``dense_kinds``, form ``hdr``) of the hosted subset (``bench/hosted-subset.json``; the whole pilot without
one). Spend books to the bulk ledger under ``--max-usd`` (200 short texts cost well under a cent); the batch's state
is ``state/batch-parity.<slug>.jsonl`` (a rerun resumes its job). Writes ``reports/batch-parity.<slug>.json``.

Exit 0: parity holds; 1: it does not, or the batch failed; 2: usage (not a hosted arm with a direct provider, no
provider key in the environment, the cap); 3: no index; 4: locked; 5: the batch still runs (rerun to resume).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

__all__ = ["batch_parity", "SEED", "parity_texts"]

SEED = 20261128
TRANSPORT = None   # tests: a fake ``(method, url, headers, data) -> (status, headers, bytes)``
POLL_S = None      # tests: the poll interval
_sleep = time.sleep


def parity_texts(root: Path, spec, n: int) -> list[str]:
    """A seeded sample of ``n`` non-empty texts the arm would embed (subset papers when the subset file exists)."""
    from ..corpus.search import DEFAULT_KINDS
    from ..findbench.hosted_subset import load_subset, subset_path
    from .layout import Layout
    from .stage_embed import DEFAULT_DENSE_KINDS, chunk_shard_names, iter_records
    from .stages import load_config, load_manifest
    L = Layout(root)
    cfg = load_config(L)
    kinds = [k for k in (cfg.get("dense_kinds") or DEFAULT_DENSE_KINDS) if k in DEFAULT_KINDS]
    sp_ = subset_path(root)
    papers = set(load_subset(sp_)["paper_ids"]) if sp_.is_file() else None
    man = load_manifest(L, "chunk") or {}
    done = [k for k, v in (man.get("shards") or {}).items() if v.get("status") == "done"]
    seen: dict = {}
    for name in chunk_shard_names(done, kinds):
        for _, sha, t in iter_records(L.chunks / f"{name}.jsonl.gz", kinds, cfg.get("equation_dense") or "all", "hdr",
                                      None, None, papers):
            if t.strip():
                seen.setdefault(sha, t)
    pool = [seen[k] for k in sorted(seen)]
    return random.Random(SEED).sample(pool, min(n, len(pool)))


def batch_parity(root: Path, model_id: str, *, n: int = 200, max_usd: float = 0.01, log=None) -> tuple[int, dict]:
    from ..corpus import models
    from ..corpus.batch_embed import (PROVIDER_ENV, BatchError, BatchPending, WaveState, batch_client,
                                      direct_embedder, parity, provider_available)
    from ..corpus.spend import Budget, CapExceeded
    from ..corpus.vectors import slug
    from .layout import Layout, write_json_atomic
    from .stages import Lock
    say = log or (lambda m: None)
    root = Path(root)
    if not (root / "index.json").is_file():
        return 3, {"error": {"code": "not_found", "message": f"no index at {root}"}}
    try:
        sp = models.spec(model_id)
    except ValueError as e:
        return 2, {"error": {"code": "usage", "message": str(e)}}
    if sp.local or not sp.known or not sp.direct_provider:
        return 2, {"error": {"code": "usage", "message": f"{model_id} is not a hosted arm with a direct provider"}}
    if not provider_available(sp):
        env = PROVIDER_ENV[sp.direct_provider][0]
        return 2, {"error": {"code": "no_key", "message": f"no {env} in the environment: the provider's batch API is "
                                                          f"not available here (the arm runs interactive)"}}
    if not (0 < max_usd <= 1.0):
        return 2, {"error": {"code": "usage", "message": "--max-usd must be in (0, 1]"}}
    with Lock(Layout(root), "batch-parity"):
        texts = parity_texts(root, sp, n)
        if not texts:
            return 2, {"error": {"code": "usage", "message": "no texts to compare (run chunk first)"}}
        budget = Budget(scope="bulk", command_cap=max_usd)
        emb = direct_embedder(model_id, budget, transport=TRANSPORT)
        state = WaveState(root / "state" / f"batch-parity.{slug(model_id)}.jsonl")
        kw = {"poll_s": POLL_S} if POLL_S is not None else {}
        try:
            out = parity(sp, texts, batch=batch_client(sp, TRANSPORT), interactive=emb, state=state, budget=budget,
                         log=say, sleep=_sleep, **kw)
        except CapExceeded as e:
            return 2, {"error": {"code": "cap", "message": str(e)}}
        except BatchPending as e:
            return 5, {"error": {"code": "batch_pending", "message": str(e)}}
        except BatchError as e:
            return 1, {"error": {"code": "batch", "message": str(e)}}
        out["spent_usd"] = round(budget.spent, 8)
        out["max_usd"] = max_usd
        rep = root / "reports" / f"batch-parity.{slug(model_id)}.json"
        rep.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(rep, out)
    say(f"batch parity {model_id}: min cosine {out['min_cosine']} (median {out['median_cosine']}) over {out['n']} "
        f"texts, ${out['spent_usd']:.5f}: {'ok' if out['ok'] else 'FAIL'}")
    return (0 if out["ok"] else 1), out
