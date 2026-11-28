"""``paperparse-index embed-batch prepare|ingest`` (PKG-20261128-191): a hosted comparison arm through its provider's
batch API (half price), the provider calls made by the server's harness skill — nothing here talks to a provider.

**prepare** ``--index DIR --model ARM --papers SUBSET --max-usd X [--out BDIR] [--wave-tokens N]`` writes into
``BDIR`` (default ``<index>/batch/<arm>``) provider-ready request files: ``requests-NNNN.jsonl`` (the arm's records: the
``chunk-dense`` kinds of ``dense_kinds`` of the subset's papers, document template applied and cut as the embed stage
cuts) and ``queries-NNNN.jsonl`` (the bench's query texts with the arm's query template; Gemini ``RETRIEVAL_QUERY``), in
OpenAI ``/v1/batches`` form (``custom_id`` = text_sha256, ``dimensions``) or Gemini batch form (``key`` = text_sha256,
``output_dimensionality``, ``task_type``), each file under ``--wave-tokens`` estimated tokens (default 3 M OpenAI, 5 M
Gemini: below the enqueued-token budgets), 50 000 lines and 190 MB; texts already in the embedding cache / query-vector
cache are left out. ``manifest.json`` names the model, width, task types, counts, estimated tokens and dollars at the
registry's batch price, the sha256 of every file; ``README.md`` tells the harness skill what to submit and where to put
the results (``BDIR/results/``). The worst case (estimate × 1.5) is booked as a **pending** bulk ledger line under
``--max-usd`` (at most the arm's approved cap; the $56 ceiling counts it). A second prepare with the same inputs is a
no-op; with other inputs it is refused (exit 2) while the directory holds a batch. The reservation line carries the
inputs digest: a pending reservation of the same inputs (a crash between booking and writing the files) is reused, never
booked twice. ``--limit N``: a test batch of the first N record texts (no queries) in its own ``--out`` directory;
its ingest stores the vectors and settles, but runs no embed stage.

**ingest** ``--index DIR --model ARM [--results BDIR]`` reads every ``*.jsonl`` under ``BDIR/results/`` (OpenAI output
and error files, Gemini result files; mapped by ``custom_id`` / ``key``) and validates every vector: an id that was not
requested stops the ingest before anything is stored (exit 1); a vector of the wrong width (a native-width answer is
cut), non-finite or zero is refused; valid vectors are re-normalised and stored in the embedding cache (records) and
the query-vector cache (queries). Ids still missing (error lines, partial results, refused vectors) are written to
``BDIR/retry/round-NN/requests-retry-NNNN.jsonl`` for the skill, exit 1; an input the provider refused goes again with
half its characters (counted as cut). After ``MAX_ATTEMPTS`` (3) submissions without a usable vector the ingest stops
with ``input_rejected``, naming the chunk ids of each such input. Billed tokens count every answer that carried a
vector (also one refused here); an OpenAI answer from another model than the arm's is refused. When every id is there: the pending reservation is
settled with the actual cost (``results/usage.json`` ``{"cost_usd": X}`` when the skill writes one and it is a finite
amount ≥ 0, else the usage tokens of the result lines — the estimate where a line has none — × the batch price; which
one is recorded; a cost above the prepared ``--max-usd`` is a warning) — only while it is still pending in the ledger
(``Budget.settle`` is a no-op for a settled id, so a lost ``ingest.json`` never settles twice), the embed stage runs with
``mode="external"`` (vectors from the cache; its checks: coverage by id set, norms, provenance mode
``batch-external``) and, only with ``parity=True`` (``--parity``; laptop use, never on the server, which has no
OpenRouter key) and when the OpenRouter path exists for the arm (no task types, a key), a 100-text interactive
parity sample is compared (advisory, ≤ $0.03). Writes ``BDIR/ingest.json`` and ``reports/embed-batch.<arm>.json``.
Re-running ingest is idempotent (no second settlement, the stage is current).

Exit codes: 0 done; 1 wrong ids, missing ids (retry written) or a failed stage; 2 usage / cap / estimate; 3 no
index or no prepared batch.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

__all__ = ["prepare", "ingest", "SCHEMA", "DEFAULT_WAVE_TOKENS", "batch_dir", "PARITY_N", "PARITY_MIN_COSINE"]

SCHEMA = "paperparse-embed-batch/1"
DEFAULT_WAVE_TOKENS = {"openai": 3_000_000, "gemini": 5_000_000}
WORST_FACTOR = 1.5
PARITY_N = 100            # 100 texts: under the parity cap also for 3-large's standard price
PARITY_MIN_COSINE = 0.999
PARITY_MAX_USD = 0.03
MAX_ATTEMPTS = 3          # submissions of one input before it is reported as rejected
SEED = 20261128


def batch_dir(root: Path, model_id: str) -> Path:
    from ..corpus.vectors import slug
    return Path(root) / "batch" / slug(model_id)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _err(code: str, msg: str, **extra) -> dict:
    return {"error": {"code": code, "message": msg, **extra}}


def _arm(root: Path, model_id: str, papers: str | None):
    """``(spec, stage instance, cfg, layout)`` or an error dict."""
    from ..corpus import models
    from .layout import Layout
    from .stage_embed import HOSTED_CAPS, STAGE
    from .stages import StageError, load_config
    L = Layout(root)
    if not (Path(root) / "index.json").is_file():
        return None, _err("not_found", f"no index at {root}")
    try:
        sp = models.spec(model_id)
    except ValueError as e:
        return None, _err("usage", str(e))
    if sp.local or not sp.known or sp.name not in HOSTED_CAPS or not sp.direct_provider:
        return None, _err("usage", f"{model_id} is not a hosted comparison arm with a batch provider; allowed: "
                                   f"{sorted(HOSTED_CAPS)}")
    cfg = load_config(L)
    opts = {"model": model_id, "mode": "external", **({"papers": papers} if papers else {})}
    try:
        STAGE.validate_options(opts, cfg)
        st = STAGE.instance(opts, cfg)
    except StageError as e:
        return None, _err(e.code, str(e))
    return (sp, st, cfg, L), None


def _texts(st, cfg, L) -> dict:
    """``{text_sha256: text as sent}`` of every record the arm embeds."""
    from .stage_embed import iter_records
    from .stages import Context
    ctx = Context(L, cfg, st, {})
    kinds, eq = st._selection(cfg)
    owners, papers = st._owners(ctx), st._papers(L)
    sp = st.spec
    out: dict = {}
    for n in st._shard_names(ctx):
        for _, sha, t in iter_records(st.chunk_dir(L) / f"{n}.jsonl.gz", kinds, eq, st.text_form, owners,
                                      st._ctx(L, n), papers):
            if t.strip() and sha not in out:
                out[sha] = sp.doc_text(t)[:sp.max_chars]
    return out


def _queries(root: Path, sp, model_id: str) -> dict:
    """``{query-vector cache key: text sent}`` of the bench's queries (none without bench sets)."""
    from ..findbench.ladder import QVECS_DIR, load_bench, query_texts
    from ..findbench.run import QvecCache
    if not (Path(root) / "bench" / "sets").is_dir():
        return {}
    queries, _ = load_bench(root)
    cache = QvecCache(Path(root) / QVECS_DIR)
    return {cache.key(sp.query_text(t), model_id): sp.query_text(t) for t in query_texts(queries)}


def prepare(root: Path, model_id: str, *, papers: str | None = None, out: Path | None = None,
            wave_tokens: int | None = None, max_usd: float, ledger: Path | None = None, limit: int | None = None,
            log=None) -> tuple[int, dict]:
    from ..corpus import batch_embed as F
    from ..corpus.db import EmbedCache
    from ..corpus.embed import default_cache_path
    from ..corpus.spend import Budget, CapExceeded, pending_reservations
    from ..findbench.ladder import QVECS_DIR
    from ..findbench.run import QvecCache
    from .layout import write_json_atomic, write_text_atomic
    from .stage_embed import HOSTED_CAPS
    from .stages import Lock
    say = log or (lambda m: None)
    root = Path(root)
    got, err = _arm(root, model_id, papers)
    if err:
        return (3 if err["error"]["code"] == "not_found" else 2), err
    sp, st, cfg, L = got
    cap = HOSTED_CAPS[sp.name]
    if not (0 < float(max_usd) <= cap):
        return 2, _err("usage", f"--max-usd {max_usd:g} is outside (0, {cap:g}], the approved cap for {sp.name}")
    price = sp.batch_price_per_token
    bdir = Path(out) if out else batch_dir(root, model_id)
    with Lock(L, "embed-batch"):
        texts = _texts(st, cfg, L)
        qtexts = _queries(root, sp, model_id)
        if limit:  # a test batch: the first N record texts (by hash), no queries; ingest stores them, no stage run
            texts = dict(sorted(texts.items())[:int(limit)])
            qtexts = {}
        sub = st._subset(L) if st.papers_file else None
        digest = hashlib.sha256(json.dumps({"model": model_id, "kinds": st._selection(cfg)[0],
                                            "papers": sub["sha256"] if sub else None, "records": sorted(texts),
                                            "queries": sorted(qtexts), "limit": limit}).encode()).hexdigest()
        mpath = bdir / "manifest.json"
        if mpath.is_file():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            if old.get("inputs_digest") == digest and old.get("model_id") == model_id:
                say(f"{bdir}: already prepared for these inputs (nothing new)")
                return 0, {**old, "note": "already prepared"}
            return 2, _err("prepared", f"{bdir} holds a prepared batch for other inputs: ingest it first, or give "
                                       f"another --out")
        cache = EmbedCache(default_cache_path())
        try:
            cached = cache.has_many(sp.cache_id, list(texts))
        finally:
            cache.close()
        qidx, _ = QvecCache(root / QVECS_DIR).load(model_id)
        recs = [(s, t) for s, t in sorted(texts.items()) if s not in cached]
        qs = [(k, t) for k, t in sorted(qtexts.items()) if k not in qidx]
        wt = int(wave_tokens or DEFAULT_WAVE_TOKENS.get(sp.direct_provider, 3_000_000))
        files: list[tuple[str, str, list]] = []
        for kind, items, query in (("records", recs, False), ("queries", qs, True)):
            lines = [(F.request_line(sp, s, t, query=query), F.est_tokens(t)) for s, t in items]
            for i, w in enumerate(F.waves(lines, wt), 1):
                files.append((f"{'requests' if kind == 'records' else 'queries'}-{i:04d}.jsonl", kind, w))
        tok = sum(F.est_tokens(t) for _, t in recs + qs)
        est = tok * price
        worst = tok * price * WORST_FACTOR + 1e-5 if tok else 0.0
        say(f"{model_id}: {len(recs)} record texts ({len(cached)} cached), {len(qs)} query texts; ≈{tok} tokens, "
            f"${est:.4f} at the batch price ${price * 1e6:.4f}/M (checked {sp.price_checked}); worst ${worst:.4f}")
        if est > max_usd:
            return 2, _err("estimate", f"estimate ${est:.4f} exceeds --max-usd {max_usd:g}; nothing prepared",
                           estimate_usd=round(est, 6))
        rid = None
        if tok:
            budget = Budget(ledger, scope="bulk", command_cap=max_usd)
            # a crash between booking and writing the files: the pending line of the same inputs is reused
            same = pending_reservations(budget.ledger, inputs_digest=digest, model=model_id)
            if same:
                rid = sorted(same)[0]
                say(f"reusing the pending reservation {rid[:12]} of these inputs")
            else:
                try:
                    rid = budget.commit(worst, kind="embed-batch", model=model_id, provider=sp.direct_provider,
                                        n=len(recs) + len(qs), tokens_est=tok, inputs_digest=digest,
                                        purpose="hosted arm (harness batch)")
                except CapExceeded as e:
                    return 2, _err("cap", str(e))
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "results").mkdir(exist_ok=True)
        entries = []
        for name, kind, w in files:
            data = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in w).encode("utf-8")
            (bdir / name).write_bytes(data)
            entries.append({"name": name, "kind": kind, "n": len(w),
                            "tokens_est": sum(F.est_tokens(F.line_text(x)) for x in w), "sha256": _sha_bytes(data)})
        endpoint = ("/v1/embeddings (completion_window 24h)" if sp.direct_provider == "openai"
                    else f"models/{sp.direct_model}:asyncBatchEmbedContent")
        man = {"schema": SCHEMA, "model_id": model_id, "provider": sp.direct_provider, "format": F.FORMATS[sp.direct_provider],
               "direct_model": sp.direct_model, "endpoint": endpoint, "dims": sp.out_dim,
               "doc_task_type": sp.doc_task_type, "query_task_type": sp.query_task_type,
               "kinds": st._selection(cfg)[0], "build_id": cfg.get("build_id"),
               "papers": {"file": st.papers_file, "sha256": sub["sha256"], "n": len(sub["paper_ids"])} if sub else None,
               "inputs_digest": digest, "files": entries,
               "counts": {"record_texts": len(texts), "records_cached": len(cached), "records_requested": len(recs),
                          "query_texts": len(qtexts), "queries_cached": len(qtexts) - len(qs),
                          "queries_requested": len(qs), "lines": len(recs) + len(qs)},
               "tokens_est": tok, "price_per_token": price, "price_checked": sp.price_checked,
               "estimate_usd": round(est, 6), "worst_usd": round(worst, 8), "max_usd": max_usd,
               "reservation_id": rid, "results_dir": "results", "limit": limit, "wave_tokens": wt}
        (bdir / "README.md").write_text(_readme(man), encoding="utf-8")
        write_json_atomic(mpath, man)
    return 0, man


def _readme(m: dict) -> str:
    files = "\n".join(f"- `{e['name']}`: {e['n']} lines ({e['kind']}), ≈{e['tokens_est']} tokens, sha256 "
                      f"`{e['sha256'][:16]}…`" for e in m["files"]) or "- (none: every text is cached; run ingest)"
    how = ("Submit each file as one OpenAI batch: upload it (`purpose=batch`), create the batch with "
           "`endpoint=/v1/embeddings` and `completion_window=24h`. Each line already holds the model and `dimensions`."
           if m["provider"] == "openai" else
           f"Submit each file as one Gemini batch embedding job: upload it through the Files API and create the job with "
           f"`{m['endpoint']}`. Each line holds `output_dimensionality` and `task_type`.")
    return f"""# Batch embedding request — {m['model_id']}

For the harness skill that makes the provider calls (provider: **{m['provider']}**, model `{m['direct_model']}`,
width {m['dims']}{', task types ' + str(m['doc_task_type']) + ' / ' + str(m['query_task_type']) if m['doc_task_type'] else ''}).

{how}

Files (`manifest.json` has the full list and checksums):

{files}

Estimated {m['tokens_est']} tokens, ${m['estimate_usd']:.4f} at the batch price (cap ${m['max_usd']:g}).

**Enqueued-token limit:** each file stays under {m.get('wave_tokens')} estimated tokens. The provider limits the
tokens enqueued at once per model (OpenAI by usage tier; Gemini 500 k / 5 M / 10 M by tier): submit the files one after
another, and when the account's limit is near, wait for a batch to finish before submitting the next.

**Results:** write every output file the provider returns, unchanged, into `results/` (one `.jsonl` per input file;
for OpenAI also the error file, e.g. `results/requests-0001.output.jsonl` and `results/requests-0001.errors.jsonl`).
Keep the ids (`custom_id` / `key`) as they are. Optionally write `results/usage.json` with `{{"cost_usd": <the
billed total>}}`. Never write a key into this directory. Then run `paperparse-index embed-batch ingest --index <index>
--model {m['model_id']}`. If ingest writes `retry/requests-retry-*.jsonl`, submit those the same way and add their
results to `results/`.
"""


def _expected(bdir: Path, man: dict) -> tuple[dict, str | None]:
    from ..corpus import batch_embed as F
    exp: dict = {}
    for e in man.get("files") or []:
        p = bdir / e["name"]
        data = p.read_bytes() if p.is_file() else b""
        if _sha_bytes(data) != e["sha256"]:
            return {}, f"{e['name']} is missing or changed since prepare (sha256)"
        for x in F.read_jsonl(data):
            exp[F.line_id(x)] = (e["kind"], x)
    return exp, None


def _chunk_ids(root: Path, model_id: str, papers: str | None, shas: set) -> dict:
    """``{text_sha256: [chunk ids]}`` of the records carrying these texts (to name rejected inputs)."""
    from .stage_embed import iter_records
    from .stages import Context
    got, err = _arm(root, model_id, papers)
    if err:
        return {}
    sp, st, cfg, L = got
    ctx = Context(L, cfg, st, {})
    kinds, eq = st._selection(cfg)
    out: dict = {}
    for n in st._shard_names(ctx):
        for cid, sha, _ in iter_records(st.chunk_dir(L) / f"{n}.jsonl.gz", kinds, eq, st.text_form, st._owners(ctx),
                                        st._ctx(L, n), st._papers(L)):
            if sha in shas:
                out.setdefault(sha, []).append(cid)
    return out


def _current_lines(bdir: Path, exp: dict) -> tuple[dict, int]:
    """``{id: the request line last submitted}`` (the original, or the latest retry round's) and the last round."""
    from ..corpus import batch_embed as F
    cur = {i: x for i, (_, x) in exp.items()}
    last = 1
    for d in sorted((bdir / "retry").glob("round-*")) if (bdir / "retry").is_dir() else []:
        try:
            last = max(last, int(d.name.split("-", 1)[1]))
        except ValueError:
            continue
        for f in sorted(d.glob("*.jsonl")):
            for x in F.read_jsonl(f.read_bytes()):
                if isinstance(x, dict) and F.line_id(x) in cur:
                    cur[F.line_id(x)] = x
    return cur, last


def _usage_cost(rdir: Path) -> tuple[float | None, str | None]:
    """``(cost, None)`` from ``results/usage.json`` when it holds a finite cost ≥ 0, else ``(None, why)``."""
    import math
    p = rdir / "usage.json"
    if not p.is_file():
        return None, None
    try:
        c = float(json.loads(p.read_text(encoding="utf-8")).get("cost_usd"))
    except (OSError, ValueError, TypeError, AttributeError) as e:
        return None, f"usage.json unusable ({type(e).__name__})"
    if not math.isfinite(c) or c < 0:
        return None, f"usage.json cost_usd {c!r} is not a finite amount ≥ 0"
    return c, None


def ingest(root: Path, model_id: str, *, results: Path | None = None, ledger: Path | None = None, log=None,
           parity: bool = False) -> tuple[int, dict]:
    import numpy as np

    from ..corpus import batch_embed as F
    from ..corpus.db import EmbedCache
    from ..corpus.embed import DTYPE, default_cache_path
    from ..corpus.spend import Budget
    from ..corpus.vectors import slug
    from ..findbench.ladder import QVECS_DIR
    from ..findbench.run import QvecCache
    from .layout import Layout, write_json_atomic
    from .stage_embed import HOSTED_CAPS
    from .stages import Lock, StageError, run_stage
    say = log or (lambda m: None)
    root = Path(root)
    got, err = _arm(root, model_id, None)
    if err:
        return (3 if err["error"]["code"] == "not_found" else 2), err
    sp = got[0]
    d = Path(results) if results else batch_dir(root, model_id)
    bdir = d if (d / "manifest.json").is_file() else (d.parent if (d.parent / "manifest.json").is_file() else None)
    if bdir is None:
        return 3, _err("not_prepared", f"no manifest.json in {d} (run embed-batch prepare first)")
    man = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    if man.get("schema") != SCHEMA or man.get("model_id") != model_id:
        return 2, _err("usage", f"{bdir} was prepared for {man.get('model_id')}, not {model_id}")
    rdir = bdir / "results"
    papers = (man.get("papers") or {}).get("file")
    warnings: list[str] = []
    with Lock(Layout(root), "embed-batch"):
        exp, bad = _expected(bdir, man)
        if bad:
            return 2, _err("changed", bad)
        cur, last_round = _current_lines(bdir, exp)
        prev = _old(bdir)
        # --- read and validate every result line ---
        valid: dict = {}
        errors: dict = {}
        provider_err: set = set()
        wrong, malformed, tokens, lines_billed = [], 0, 0, 0
        files = sorted(p for p in rdir.rglob("*.jsonl")) if rdir.is_dir() else []
        for p in files:
            for x in F.read_jsonl(p.read_bytes()):
                if x is None:
                    malformed += 1
                    continue
                i, vec, tok, e, mdl = F.parse_line(x)
                if i is None:
                    malformed += 1
                    continue
                if i not in exp:
                    wrong.append(i)
                    continue
                if e is not None:  # the provider refused the input (not billed)
                    errors[i] = e
                    provider_err.add(i)
                    continue
                if vec is not None:  # an answer with a vector is billed, also when it is refused here
                    lines_billed += 1
                    tokens += tok if tok else F.est_tokens(F.line_text(cur[i]))
                if mdl and sp.direct_provider == "openai" and not mdl.startswith(sp.direct_model):
                    errors[i] = f"answered by model {mdl!r}, not {sp.direct_model!r}"
                    provider_err.discard(i)
                    continue
                v = F.validate_vector(vec, sp)
                if isinstance(v, str):
                    errors[i] = f"invalid vector: {v}"
                    provider_err.discard(i)
                    continue
                valid.setdefault(i, v)
        state = {"files_read": {p.relative_to(bdir).as_posix(): _sha_bytes(p.read_bytes()) for p in files},
                 "valid": len(valid), "expected": len(exp), "wrong_ids": len(wrong), "malformed_lines": malformed}
        if wrong:
            state["wrong_sample"] = sorted(set(wrong))[:5]
            write_json_atomic(bdir / "ingest.json", {**prev, **state, "status": "wrong ids"})
            return 1, _err("wrong_ids", f"{len(wrong)} result line(s) carry ids that were not requested (e.g. "
                                        f"{sorted(set(wrong))[:3]}): nothing stored; check the files under {rdir}",
                           **state)
        # --- store ---
        recs = {i: v for i, v in valid.items() if exp[i][0] == "records"}
        qvs = {i: v for i, v in valid.items() if exp[i][0] == "queries"}
        cache = EmbedCache(default_cache_path())
        try:
            cache.put_many(sp.cache_id, [(i, int(v.shape[0]), DTYPE, np.asarray(v, dtype=np.float16).tobytes())
                                         for i, v in recs.items()])
        finally:
            cache.close()
        if qvs:
            QvecCache(root / QVECS_DIR).add(model_id, qvs)
        cut_ids = sorted(i for i in valid if F.line_text(cur[i]) != F.line_text(exp[i][1]))
        attempts = {i: int(n) for i, n in (prev.get("attempts") or {}).items()}
        missing = sorted(set(exp) - set(valid))
        state.update(tokens=tokens, lines_billed=lines_billed)  # billed also when a vector is refused here
        state.update(stored_records=len(recs), stored_queries=len(qvs), missing=len(missing), cut_inputs=len(cut_ids),
                     cut_ids=cut_ids, errors_sample=[f"{i[:12]}: {errors.get(i, 'no result')}" for i in missing[:5]])
        if missing:
            rejected = [i for i in missing if attempts.get(i, 1) >= MAX_ATTEMPTS]
            if rejected:  # three submissions without a usable vector: stop, naming the records
                owners = _chunk_ids(root, model_id, papers, set(rejected))
                items = [{"text_sha256": i, "kind": exp[i][0], "chunk_ids": owners.get(i, []),
                          "attempts": attempts.get(i, 1), "last_error": errors.get(i, "no result")} for i in rejected]
                write_json_atomic(bdir / "ingest.json", {**prev, **state, "attempts": attempts,
                                                         "status": "input rejected", "rejected": items})
                return 1, _err("input_rejected", f"{len(rejected)} input(s) got no usable vector in {MAX_ATTEMPTS} "
                                                 f"submissions (chunk ids {[c for x in items for c in x['chunk_ids']][:10]}"
                                                 f"); a rerun will not help: send this JSON", rejected=items, **state)
            rnd = last_round + 1
            rt = bdir / "retry" / f"round-{rnd:02d}"
            rt.mkdir(parents=True, exist_ok=True)
            lines = []
            for i in missing:
                x = cur[i]
                if i in provider_err:  # refused by the provider: half the character cut (counted as cut)
                    t = F.line_text(x)
                    x = F.with_text(x, t[:max(1, len(t) // 2)])
                lines.append((x, F.est_tokens(F.line_text(x))))
                attempts[i] = attempts.get(i, 1) + 1
            names = []
            for k, w in enumerate(F.waves(lines, DEFAULT_WAVE_TOKENS.get(sp.direct_provider, 3_000_000)), 1):
                name = f"requests-retry-{k:04d}.jsonl"
                (rt / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in w), encoding="utf-8")
                names.append(f"retry/{rt.name}/{name}")
            write_json_atomic(bdir / "ingest.json", {**prev, **state, "attempts": attempts, "status": "partial",
                                                     "retry": names})
            say(f"{model_id}: {len(valid)} of {len(exp)} vectors; {len(missing)} missing → {rt}")
            return 1, _err("partial", f"{len(missing)} of {len(exp)} ids have no valid vector; give {rt} to the harness "
                                      f"skill, put its results into {rdir}, then run ingest again (refused inputs go "
                                      f"again with half the characters)", retry=names, **state)
        # --- settle (once: only a reservation still pending in the ledger) ---
        cost, why = _usage_cost(rdir)
        source = "usage.json"
        if cost is None:
            cost = tokens * float(man["price_per_token"])
            source = "result usage tokens × batch price" + (f" ({why})" if why else "")
            if why:
                warnings.append(why + ": the cost is the usage tokens × the batch price")
        if cost > float(man.get("max_usd") or 0):
            warnings.append(f"the settled cost ${cost:.4f} exceeds the prepared --max-usd {man.get('max_usd')}")
        state.update(tokens=tokens, lines_billed=lines_billed, cost_usd=round(cost, 8), cost_source=source,
                     attempts=attempts)
        rid = man.get("reservation_id")
        if rid:
            done = Budget(ledger, scope="bulk", command_cap=HOSTED_CAPS[sp.name]).settle(
                rid, cost, kind="embed-batch", model=model_id, provider=sp.direct_provider, n=len(valid),
                tokens=tokens, purpose="hosted arm (harness batch)")
            state["settled"] = rid
            if done:
                say(f"{model_id}: reservation settled at ${cost:.4f}")
        write_json_atomic(bdir / "ingest.json", {**prev, **state, "status": "stored"})
    for w in warnings:
        say(f"WARN {w}")
    # --- the embed stage from the cache (its own lock); a --limit test batch stops here ---
    if man.get("limit"):
        code, rep = 0, {"gate": None, "note": "test batch (--limit): vectors stored, the embed stage is not run"}
    else:
        opts = {"model": model_id, "mode": "external", **({"papers": papers} if papers else {})}
        try:
            code, rep = run_stage(Layout(root), "embed", options=opts)
        except StageError as e:
            code, rep = e.exit_code, {"error": {"code": e.code, "message": str(e)}}
    if not parity:  # opt-in: no OpenRouter call unless asked for (the server has no OpenRouter key)
        parity = {"advisory": True, "status": "not run: off (--parity)"}
    elif (prev.get("parity") or {}).get("status") == "ran" and prev.get("files_read") == state["files_read"]:
        parity = prev["parity"]
    else:
        parity = _parity(sp, model_id, cur, valid, exp, ledger, say)
    out = {"model_id": model_id, "batch_dir": str(bdir), **state, "warnings": warnings,
           "stage": {"exit": code, "gate": rep.get("gate"), "error": rep.get("error"), "note": rep.get("note")},
           "parity": parity}
    write_json_atomic(bdir / "ingest.json", {**_old(bdir), "parity": parity, "stage_exit": code})
    rp = root / "reports" / f"embed-batch.{slug(model_id)}.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(rp, out)
    return code, out


def _old(bdir: Path) -> dict:
    p = bdir / "ingest.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except (OSError, ValueError):
        return {}


def _parity(sp, model_id: str, cur: dict, valid: dict, exp: dict, ledger, say) -> dict:
    """Advisory: ``PARITY_N`` seeded record texts through OpenRouter against their batch vectors (≤ $0.03)."""
    import numpy as np

    from ..corpus import batch_embed as F
    from ..corpus import models
    from ..corpus.embed import EmbedConfig, Embedder, OpenRouterClient, load_key
    from ..corpus.spend import Budget
    from . import stage_embed
    if not sp.openrouter_ok:
        return {"advisory": True, "status": "not run: OpenRouter cannot send the arm's task types"}
    key = load_key()
    if not key:
        return {"advisory": True, "status": "not run: no OpenRouter key"}
    ids = sorted(i for i in valid if exp[i][0] == "records")
    pick = random.Random(SEED).sample(ids, min(PARITY_N, len(ids)))
    if not pick:
        return {"advisory": True, "status": "not run: no record texts"}
    try:
        base, dims = models.split_id(model_id)
        emb = Embedder(EmbedConfig(base, dims), OpenRouterClient(key, stage_embed.TRANSPORT),
                       Budget(ledger, scope="bulk", command_cap=PARITY_MAX_USD))
        m = emb.embed_raw([F.line_text(cur[i]) for i in pick], purpose="batch parity")
        cos = np.sum(m * np.stack([valid[i] for i in pick]), axis=1)
    except Exception as e:  # noqa: BLE001 - advisory: any failure is recorded, never fatal
        return {"advisory": True, "status": f"not run: {type(e).__name__}: {str(e)[:200]}"}
    out = {"advisory": True, "status": "ran", "n": len(pick), "min_cosine": round(float(cos.min()), 6),
           "median_cosine": round(float(np.median(cos)), 6), "threshold": PARITY_MIN_COSINE,
           "cost_usd": round(float(emb.stats.get("cost_usd", 0.0)), 8)}
    out["ok"] = out["min_cosine"] >= PARITY_MIN_COSINE
    say(f"{model_id}: parity (advisory) min cosine {out['min_cosine']} over {out['n']} texts: "
        f"{'ok' if out['ok'] else 'BELOW ' + str(PARITY_MIN_COSINE)}")
    return out
