# Concurrent LLM calls (PKG-43)

`llm.max_concurrency` (default **1**) lets several LLM requests be in flight at once:
inside one paper (independent calls of a stage) and across papers
(`paperparse-bench run --paper-concurrency N`). Both share one limit per server. At the
default every new code path is a no-op: no request is prefetched, no pool thread starts,
and documents are byte-identical to the serial pipeline. `max_concurrency` is a transport
setting: it is **not** part of `Config.config_hash()` (like `base_url` is not part of the
cache key); runs record it in `run_meta.llm_max_concurrency`.

```
paperparse parse paper.pdf -o out.json --llm-concurrency 2
paperparse-bench run --system paperparse --split dev --llm-concurrency 2 --paper-concurrency 2
```

## Mechanism: prefetch + serial replay

The client is blocking stdlib HTTP, so concurrency is threads (no asyncio):

* `llm/concurrency.py`: `ChatRequest` (one `chat()` call as a value), `Limiter`
  (bounded semaphore + a `ThreadPoolExecutor` of the same size, started on first use +
  a single-flight table), `shared_limiter(base_url, n)` (one limiter per server per
  process; a different `n` for a known server raises `ValueError`), and `Prefetching`,
  the bookkeeping shared by `LLMClient` and `FakeLLM`.
* Stage code keeps its serial control flow (loops, retries, fallbacks, diagnostics,
  second-pass budget, `unavailable` latches) **unchanged**. Before a serial loop a stage
  submits the requests it expects to make (`llm.prefetch([...])`). Pool threads do HTTP
  and cache I/O only. The serial loop's ordinary `chat()` call *joins* the prefetched
  outcome by cache key instead of issuing the request.
* Results are consumed at the serial call index, never by arrival, so the document cannot
  depend on completion order. A wrong or missing prediction costs time, never
  correctness: `chat()` issues the call inline as before. Prefetches that are never
  consumed (e.g. after a latch) are cancelled or left to finish after each stage
  (`discard_prefetched()` in the pipeline loop).
* Each request is built by **one** builder function used by both the prefetch plan and
  the serial path (`page_layout.part_request`, `second_pass.order_request` /
  `roles_request`, `tables.first_view_request` / `second_view_request`,
  `equations.latex_request`, `references.split_request` / `batch_request`,
  `citations._resolve_batch`). Plans have no side effects (no diagnostics, no mutation
  of `ctx`/`doc`, budgets or latches). Rendering (PyMuPDF) stays on the calling thread;
  with prefetching on, a per-stage render memo in `ctx.scratch` avoids rendering twice.
* No nested waiting: a pool task never prefetches, peeks, chats or waits on another
  future (except a running single-flight leader). The semaphore is held only around the
  HTTP request. This rules out deadlock.

### Waves per stage

Retries (attempt 1) are never prefetched; they stay serial and on demand.

| Stage | Calls | Needs | Independent of | Serial coupling kept | Prefetch waves |
|---|---|---|---|---|---|
| page_layout | `L1[p]`: 1–2 part calls per native page | rule order + rule roles | other pages; the two parts of a page | attempt 1 only after attempt 0 failed / too many ids missing; `LLMUnavailable` on page p ⇒ rule layout for p and all later pages | wave 1: attempt-0 parts of every page |
| second_pass (inside page_layout) | `O[p]` order check; `R[p][g]` ≤ `max_regions_per_page` crops | `L1[p]` validated + signals | other pages' calls | per-paper budget in page order (failed calls count), one `second_pass_budget` diagnostic, `unavailable` latch, `apply(p)` in page order | wave 2 (pages in order): peek `L1[p]`, validate + signals as the serial loop does, prefetch `O[p]` and `R[p][*]` under a **local** copy of the budget |
| tables | `T1[p]` first view; `T2[p][t]` second view (`tables_verify`) | page_layout roles + regions; `T2` needs `T1[p]` | other pages | `unavailable` stops later pages; table ids and claimed bodies in page order | wave 1: `T1` of every table page; wave 2 (with `consistency_check`): peek + `validate_table` + `_match` → every `T2` |
| equations | `E[k]` one crop per VLM-role group | page_layout roles | other equations | `_Stop` (unavailable) ends later equations | one wave: attempt 0 of every VLM-role group |
| references | `S[w]` split windows; `F[b]` field batches | `S`: reference lines; `F`: the split | windows among themselves; batches among themselves | a failed window ⇒ rule split; `LLMUnavailable` in batch b ⇒ regex fields for b and later | wave: all windows; after the split, wave: attempt 0 of every batch |
| citations | `C[i]`, ≤ `max_resolve_calls` batches | references + flow + floats | each other | `LLMUnavailable` breaks the loop | wave: the first `max_resolve_calls` batches |
| metadata | `M`, one call | page-0 roles | references, citations, insights | — | — |
| insights | `I`, one call (+ one no-think retry) | sections + tables + flow | references, citations, metadata | — | — |

Role-check crops are planned from the first-pass order; when the order check reorders a
page, a crop whose block listing depends on that order (sort ties only) misses and is
issued inline. Cross-stage overlap (tables ∥ equations, insights ∥ references …) is out
of scope.

## Determinism

* **FakeLLM** (pure responder): byte-identical documents at any level, including
  `pipeline.llm_stats` and diagnostics order (`tests/test_pipeline_concurrency.py`,
  1 vs 8 on two synthetic PDFs and `papers/attention.pdf`; second-pass budget exhausted
  mid-document; `LLMUnavailable` / `LLMError` / `RuntimeError` on one page).
* **Real server:** with `--parallel N` the server batches requests; batching can perturb
  logits slightly, so a fresh answer may differ from a serial one. Reruns are
  reproducible through the content-hash cache (a cache hit is identical at any level).
  **Compare runs only at equal concurrency** (or replay both from cache); `compare`
  prints a "timing columns are not comparable" line when two runs differ in either
  concurrency value (missing keys count as 1).

## Repeatable transport (PKG-102)

`llm.cache_prompt` (default true; `--llm-cache-prompt on|off` on both CLIs) is the
llama.cpp `cache_prompt` field of the request body. It is a transport setting: not in
`config_hash()`, not in the cache key, not sent to the `openrouter` provider, recorded
in the run metadata (`llm_cache_prompt`), printed on the report's `Concurrency` line,
and `compare` notes when the two runs differ. PKG-92 measured the four conditions on a
sample of 24 requests (wall time relative to the production condition):

| in flight | `cache_prompt` | a second send repeats the first | wall time |
|-----------|----------------|---------------------------------|-----------|
| 2 | on  | no  | 1.0 |
| 2 | off | no  | 1.0 |
| 1 | on  | yes, only in the same request order (an answer can depend on the previous request's cached prefix) | 1.4 |
| 1 | off | yes (independent of the previous request) | 2.7 |

The repeatable condition is `--llm-concurrency 1 --llm-cache-prompt off`; the source of
the variation is 2-slot batching, so `cache_prompt off` alone does not help.

## Stats semantics

* Stats are recorded where a result is **consumed**, in the consuming thread, so
  per-stage `llm_stats` are identical (content and key order) to a serial run.
* `secs` are LLM-seconds (server latency measured inside the semaphore, excluding local
  queueing); summed over concurrent calls they can exceed wall time.
* `unconsumed`: prefetched calls never consumed are accounted in the client's
  `unconsumed` (same shape as `stats`) and never enter the document; the bench run sums
  them into `run_meta.llm_stats_unconsumed`.
* **Single-flight:** a request whose key is already being sent by any client of the same
  server waits for that request instead of issuing a second one; the waiter counts the
  answer as cached (`calls`+1, `cached`+1, `secs` 0). If the leader failed, the waiter
  re-raises the same exception and records nothing.
* **Context overflow:** `LLMContextOverflow` (a `LLMBadOutput`) for an HTTP 4xx naming
  the context size (llama.cpp `exceed_context_size_error`, vLLM "maximum context
  length"), or a schema answer cut at `finish=length` before `max_tokens`. A failed
  attempt plus a per-stage `context_overflows` counter (present only when it occurred).
  Like every `LLMBadOutput` after the server was reached it is stored as a *failure
  record* (PKG-72): `rw` re-issues the request, `ro` re-raises the recorded exception
  and counts nothing. Insights cuts its input to the slot (`n_ctx_slot` − answer budget −
  prompt overhead − 512) and, after an overflow, re-renders at 0.8× the sent estimate
  (≤ 2 times; DESIGN §11.2). Bench: `run_meta.context_overflows`, a `Context overflows: k` line in
  `summary.md` and a CLI warning.
* Bench `run_meta` also records `paper_concurrency`, `wall_secs_elapsed` (whole run,
  monotonic) and `server` (`GET /props`: `total_slots`, `n_ctx_slot`; `None` when
  unknown). Per-pair `wall_secs` and blind `wall_secs_total` keep their meaning.
  The CLI warns when `llm.max_concurrency` exceeds `server.total_slots`.
* Bench pairs run with `--paper-concurrency N` are merged in pair order. A shared client
  gives each pair its own `session()` (own stats), PyMuPDF calls hold one process-wide
  re-entrant lock (`paperparse.pdf.PDF_LOCK`; PyMuPDF is not thread-safe and extraction
  pins a process-global setting).

## Server (llama.cpp)

`--parallel N` splits `--ctx-size` across N slots: 65536 → 32768 per slot at N = 2,
16384 at N = 4, with no extra KV memory (the KV cache is sized by `--ctx-size`). A request
needs `prompt_tokens + max_tokens` to fit its slot.

Context-budget report of the whole cache (`cache/llm`, 3359 entries from every run so far,
all splits, 2026-11-17), `python -m paperparse.llm.ctx_report cache/llm --ctx-size 65536`:

| stage | entries | max prompt | p99 prompt | max strict | max observed | N=2 strict / observed | N=4 strict / observed |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_vlm_markdown | 26 | 1976 | 1976 | 10168 | 3502 | 0 / 0 | 0 / 0 |
| citations | 23 | 2484 | 2484 | 2836 | 2818 | 0 / 0 | 0 / 0 |
| equations | 769 | 2225 | 1693 | 3025 | 2314 | 0 / 0 | 0 / 0 |
| insights | 109 | 27008 | 24305 | 33008 | 29545 | 1 (0.9 %) / 0 | 89 (81.7 %) / 40 (36.7 %) |
| metadata | 47 | 2193 | 2193 | 4193 | 2635 | 0 / 0 | 0 / 0 |
| page_layout | 1377 | 14427 | 9733 | 28459 | 21814 | 0 / 0 | 3 (0.2 %) / 3 (0.2 %) |
| references | 182 | 1478 | 1331 | 4449 | 3137 | 0 / 0 | 0 / 0 |
| references_split | 79 | 3858 | 3858 | 4778 | 4121 | 0 / 0 | 0 / 0 |
| second_pass | 181 | 5790 | 5616 | 7266 | 6699 | 0 / 0 | 0 / 0 |
| tables | 211 | 4687 | 4649 | 12687 | 12530 | 0 / 0 | 0 / 0 |
| tables_verify | 355 | 4654 | 2940 | 10654 | 7715 | 0 / 0 | 0 / 0 |
| **all** | 3359 | 27008 | 15263 | 33008 | 29545 | 1 / 0 | 92 (2.7 %) / 43 (1.3 %) |

No entry overflows at N = 1. Rule output: **`--parallel 1`** at `--ctx-size 65536`
(at N = 2 one insights entry needs 33008 > 32768: 27008 prompt + 6000 answer budget; at
N = 4 insights and page_layout overflow).

**Recommendation:** `--parallel 2 --ctx-size 67584` (33792 tokens per slot ≥ the largest
strict need, 33008; +3 % KV memory over 65536), then `--llm-concurrency 2`. `--parallel 4`
needs ≥ 4 × 33008 ≈ 132k context (twice today's KV memory) and does not fit next to the
model on the 24 GB card. After a restart, check `GET /props`: `total_slots` and
`default_generation_settings.n_ctx` (the per-slot size; with `--kv-unified` a slot may
use the whole context). The insights prompt is bounded by `insights.max_input_tokens`
(45000, estimated tokens) and, since PKG-72, by the slot (`n_ctx_slot` from `/props`, see
DESIGN §11.2); an `ro` replay without a running server reproduces the insights requests when
`llm.context_size` is set to the per-slot context of the run that filled the cache (recorded in
the run metadata, `server.n_ctx_slot`); with the server up, `/props` is used. An overflow the estimate missed shows as `context_overflows` and is
followed by a smaller rendering (no silent truncation: `insights_input_truncated` /
`insights_slot_budget` diagnostics).

Expected local gain: ~1.5–2.5× at N = 2–4, not N×, because MTP speculative decoding
already uses most spare compute of a single slot. On a rented H100 / L40S with vLLM,
32–64 requests in flight are typical.

## vLLM notes (not supported yet; listed, not fixed)

* `_body` sends no `model` field (vLLM requires it).
* `cache_prompt` and `reasoning_format` are llama.cpp-only body fields.
* `top_k` is a non-OpenAI extension (vLLM accepts it as an extra parameter).
* `timings` is llama.cpp-only (already optional).
* Reasoning text is read from `reasoning_content` (newer vLLM uses `reasoning`).
* `/props` is llama.cpp-only: `server_info` degrades to `None`s.
* `/health` and `/v1/models` exist on both.

## OpenRouter backend (side-test)

`llm.provider: openrouter` (default `llamacpp`) sends the same requests to
`https://openrouter.ai/api/v1/chat/completions` with `llm.model` (required). Keys
`provider`, `model`, `api_key_env`, `context_size`, `budget_usd` are backend settings and,
like `max_concurrency`, excluded from `config_hash()`; with `llamacpp` the wire bytes are
unchanged (`tests/test_llm_openrouter.py` pins them on `papers/attention.pdf`).

* Body: `model`, `messages`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`,
  `response_format` (json_schema) as for llama.cpp, plus `reasoning: {"enabled": think}`,
  `provider: {"require_parameters": true}`, `usage: {"include": true}`; no `cache_prompt`,
  `reasoning_format`, `chat_template_kwargs`. Reasoning text from `message.reasoning`.
* Key: read at request time from the env variable named by `llm.api_key_env`
  (`OPENROUTER_API_KEY`); never stored, logged or cached. Supply it per process from the
  user's env file (outside the project, mode 600):
  `. ~/.config/paperparse/openrouter.env && .venv/bin/paperparse-bench run ...
  --config bench/configs/or-flash.yaml --llm-concurrency 8`.
* Cache key model tag `openrouter:<model>`: entries never mix with local ones.
* Errors: 429 / 408 / 5xx (also as an `error` body with HTTP 200) are retried with
  exponential backoff (5, 10, 20, 40, 60 s); exhausted retries surface as
  `LLMUnavailable`. 402 (no credits), 401/403 and a missing key raise `LLMRunAborted`
  (a `BaseException`: no stage or pair handler swallows it; the bench CLI exits 3).
* Budget: a process-wide meter sums `usage.cost`; a request is refused (`LLMRunAborted`)
  when spent + the largest single-request cost so far would exceed `llm.budget_usd`.
  `paperparse-bench run` checks `GET /api/v1/credits` first (stops if none remain) and
  records `run_meta.openrouter` (cost, requests, tokens, retries, credits before/after).
* `server` in run_meta: `total_slots` None, `n_ctx_slot` = `llm.context_size`.
