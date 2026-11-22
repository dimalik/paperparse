# Table truncation census (2026-11-18)

Analysis only: no source changes, no LLM calls, no benchmark runs. Open folds only
(`q60-eq-anchor` / `q60-eq-anchor-b` = local Qwen 27B best pair, `or-flash-a` / `or-flash-b`
= OpenRouter qwen3.8-flash side test). Scripts and raw output in
`~/dev/paperparse-recovery/truncation-work/` (`census.py`, `analyze.py`,
`invalid_and_missing.py`, `eq_merge.py`; `out/calls.csv|jsonl`, `out/tests.jsonl`,
`out/pairs.json`, `out/analyze.txt`, `out/eq_merge.txt`).

## Method and its limits

- **Truncated answers are never cached.** `LLMClient._fresh` raises `LLMBadOutput` on
  `finish_reason=length` before `cache.put`, so the cache holds only successful answers (all
  945 `tables`/`tables_verify` entries of the two model tags have `finish=stop`). Truncations
  are reconstructed from (a) the `tables_failed` diagnostic text ("output truncated
  (finish_reason=length)") and (b) per-pair `llm_stats`: failed-attempt tokens = stage
  `completion_tokens` − completion tokens of the successful fresh answers matched in the cache.
  That residual is exactly 8000 × n (`tables`) or 6000 × n (`tables_verify`) for every
  truncation (e.g. or-flash-b zhao2026: tables 37616 − 21616 = 16000 = 2 × 8000; verify
  25401 − 7401 = 18000 = 3 × 6000), so truncation is at `max_tokens`, not a context overflow
  (`context_overflows` = 0 in all four runs). The one exception is or-flash-a peters2018
  (2 failed verify attempts, 195 tokens: invalid output, not truncation).
- **First-view calls** are attributed exactly: every page of every pair rendered at
  200 dpi (`render_page`, as `first_view_request` does), sha256 matched to the image hash in
  the cache entry, plus caption-id list match. 229 of 229 first-view calls of the 4 runs
  resolved (225 answers + 4 truncated pages).
- **Second-view calls** (`tables_verify`, crop images not reproducible without regions) are
  attributed by model + label + caption start; arxiv/venue twins share an entry when the
  caption is identical. 7 predicted tables without a caption have no attributable call.
- Failure classes T-a..T-e recomputed with the `classify.py` (PKG-57) table logic; the
  counts reproduce `docs/GENERALISATION-PROBE.md` exactly for the local pair
  (A: T-a 39, T-b 30, T-c 6, T-d 71; B: T-a 78, T-b 2, T-c 3, T-d 25).

## 1. Every truncation (both stages, 4 runs)

`max_tokens`: first view (`tables`, all tables of a page) 8000; second view
(`tables_verify`, one table) 6000. Retry (attempt 1) is the identical request at
temperature 0, and it truncated again every time.

| run | pair, page | stage | gold tables on page | gold cells | other backend, same page | effect |
|---|---|---|---:|---:|---|---|
| q60-eq-anchor-b (local) | zarate2026/arxiv p21 | tables ×2 | 6 (TABLE XVIII–XXIII) | 237 | Flash: 7916 tok, ok | 6 tables dropped, **78 tests** |
| or-flash-a | he2016-resnet/arxiv p10 | tables ×2 | 4 (Tables 9–12) | 249 | local: **7977** tok, ok | 4 tables dropped, **50 tests** |
| or-flash-a | dosovitskiy2021-vit/arxiv p14 | tables ×2 | 2 (Tables 5, 6) | 313 | local: 7191 tok, ok | 2 tables dropped, **26 tests** |
| or-flash-b | zhao2026/arxiv p10 | tables ×2 | 1 (TABLE II, 32×10) | 320 | local: 7599 tok, ok | 1 table dropped, **8 tests** |
| q60-eq-anchor-b | zhao2026/arxiv p10 TABLE II | verify | — | 320 | — | `unverified`, first view kept, 0 tests |
| q60-eq-anchor-b | belov2026/arxiv p10 Table II | verify | — | 245 | — | `unverified`, 0 tests |
| or-flash-b | zhao2026 p2 Table I; p15 Table IV + 1 unlabelled | verify ×3 | — | 208 / 114 | — | `unverified`, 0 tests |
| or-flash-b | belov2026/arxiv p10 Table II | verify | — | 245 | — | `unverified`, 0 tests |

Fold-A local (`q60-eq-anchor`) has **no** truncation at all (0 failed attempts; its 8
`unverified` tables are invalid second-view grids, not truncations).

The pages that sit at the edge of the budget (first view, completion tokens):

| pair, page | gold tables | gold cells | local | Flash |
|---|---:|---:|---:|---:|
| zhao2026/arxiv p10 | 1 | 320 | 7599 | TRUNC@8000 |
| dosovitskiy2021-vit/arxiv p14 | 2 | 313 | 7191 | TRUNC@8000 |
| he2016-resnet/arxiv p10 | 4 | 249 | 7977 | TRUNC@8000 |
| belov2026/arxiv p10 | 1 | 245 | 5652 | 7349 |
| zarate2026/arxiv p21 | 6 | 237 | TRUNC@8000 | 7916 |
| zhao2026/arxiv p2 | 1 | 208 | 4717 | 7100 |
| chen2020-simclr p6 (both pdfs) | 4 | 197 | 5893 | 5897 |
| zarate2026/arxiv p20 | 2 | 182 | 4426 | 6270 |
| zhao2026/arxiv p15 | 1 | 114 (answer: 228 cells) | 4308 | 6001 |

Every truncated page is one where the other backend needed 7.2k–8.0k tokens: the losses
are budget exhaustion on the largest table pages (≥ 237 gold cells), not random failures.
Local he2016 p10 finished 23 tokens below the limit. Cost per answered cell: local p50 24,
p90 31, max 40 tokens; Flash p50 33, p90 38, max 56 (Flash is ~1.4× wordier per cell). The
local zarate p21 truncation is a bit odd (> 33.8 tok/cell vs the local median 24). A
repetition loop cannot be excluded because the truncated text is not kept, but 237 cells ×
the local max rate of 40 tok/cell is still 9.5k, above 8000.

## 2. Failing table tests explained by truncation

"Explained" = class T-a (no predicted table with the label) and the gold table's page is a
first-view page that failed with `finish_reason=length`. No T-b/T-c/T-d failure sits on a
truncated page. Second-view truncations explain 0 failing tests (the first view is kept).

| run | table tests | fail | T-a | T-b | T-c | T-d | **truncation** | pass → if truncation fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| local A (q60-eq-anchor) | 1540 | 146 | 39 | 30 | 6 | 71 | **0** | 90.5 % → 90.5 % |
| local B (q60-eq-anchor-b) | 539 | 108 | 78 | 2 | 3 | 25 | **78** (72 cell + 6 shape) | 80.0 % → 94.4 % |
| Flash A (or-flash-a) | 1540 | 200 | 89 | 54 | 4 | 53 | **76** (70 + 6) | 87.0 % → 91.9 % |
| Flash B (or-flash-b) | 539 | 30 | 8 | 1 | 2 | 19 | **8** (7 + 1) | 94.4 % → 95.9 % |

Per paper:
- local B: zarate2026 78 (all of fold B's T-a: TABLE XVIII–XXIII, one page).
- Flash A: he2016-resnet/arxiv 50, dosovitskiy2021-vit/arxiv 26.
- Flash B: zhao2026 8.
- Total: local 78 tests / 6 tables / 1 page; Flash 84 tests / 7 tables / 3 pages.

T-a **not** explained by truncation: 52 tests, all from first-view tables dropped as
`table_invalid` (overlapping cells):
- local A, chen2020-simclr: arxiv Table 7 (13) and Table B.2 (13), venue Table 7 (13) = 39.
- Flash A, he2016-resnet/venue Table 6: 13.

Re-validating the cached answers gives `validate_table` = None in all 4 cases: declared grids
17×4, 5×7, 17×4 and 14×4, every cell in range, 3 / 1 / 3 / 1 overlapping positions (span
collisions). So the finding "every large table loss was a truncation" holds for fold B on
both backends and for Flash fold A. Local fold A's 39 T-a are invalid-grid drops.

## 3. Budget needed and what the context allows

Completion tokens of answers that did not truncate (unique cache answers attributed to the
runs). Truncated answers count as > max_tokens.

| backend, stage | answers | truncated | p50 | p90 | p95 | p99 | max | max_tokens for 95 % / 99 % / 100 % |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| local `tables` (8000) | 108 | 1 (0.9 %) | 1466 | 3005 | 4615 | 7570 | 7977 | 5652 / 7977 / > 8000 (zarate p21: est. 8.0–9.5k) |
| Flash `tables` (8000) | 106 | 3 (2.8 %) | 1814 | 4038 | 5495 | 7337 | 7916 | 7100 / > 8000 / > 8000 (est. 10–12k at p90 tok/cell, ≤ 18k at the max rate) |
| local `tables_verify` (6000) | 114 | 2 (1.7 %) | 795 | 2229 | 2862 | 4091 | 4297 | 2988 / > 6000 (320-cell table: est. 7.7–9.5k) / same |
| Flash `tables_verify` (6000) | 116 | 4 (3.3 %) | 1021 | 2415 | 3255 | 4198 | 4410 | 4119 / > 6000 (208–245 cells: est. 7–10.5k) / same |

How the estimates were made: gold cells × tokens per cell of the same backend (p90 / max),
cross-checked against the other backend's measured answer for the same page.
- Local: covering 100 % of observed table pages needs about **10k** for `tables`.
- Flash: covering 100 % needs about **12k**, and up to 16–18k if the wordiest observed
  rate (56 tok/cell) hits the 320-cell page.
- `tables_verify` would need the same budget as `tables` for single 300-cell tables.

Context: per-slot 33792 tokens (`--parallel 2 --ctx-size 67584`, docs/CONCURRENCY.md).
`ctx_report` (local tag) max prompt is 4687 for `tables` and 4654 for `tables_verify`, so
the strict ceiling is `max_tokens` ≤ 33792 − 4687 = **29105**.
- `max_tokens` 16000 (strict need 20.7k) fits with 13k to spare. So does 12000 for
  `tables_verify`. Neither stage would become the binding stage: `insights` already needs
  40.8k strict and 38.4k observed.
- Wall-time cost is paid only by pages that use the tokens. Local decode is about 86 tok/s
  (16000 tokens in 186 s on zarate p21), so a 12k answer takes about 140 s.

Waste today:
- Every truncation is retried with the identical request and truncates again: local
  2 × 8000 + 2 × 6000 = 28k tokens (about 5 min); Flash 3 × 2 × 8000 + 4 × 6000 = 72k tokens.
- A `length` finish on a json_schema answer that hit `max_tokens` is deterministic at
  temperature 0, so retrying it with the same budget cannot succeed.

## 4. PKG-48 (float-caption invariant) against this evidence

- **Fold B target (78 T-a) is entirely truncation.** One first-view page (zarate2026 p21,
  six hyperparameter grids, 237 cells) truncated at 8000 twice. In step-0 terms these are
  case (i): their `TABLE XVIII`… caption blocks are `table_caption` and unmatched. The
  package describes them as "six plain appendix grids… missing", and the root cause is the
  answer budget.
- **Fold A target (39 T-a) is not truncation**: chen2020-simclr Table 7 (both pdfs) and
  Table B.2 were transcribed and then rejected by `validate_table` for overlapping spans.
  This is the class PKG-48's re-query genuinely addresses (or a span-repair in validation).
- **PKG-48 would recover the zarate tables only indirectly, and at higher cost.**
  - Its re-query is the single-table call (6000 budget). That works for zarate's six small
    grids, but cannot recover a single big table: the local single-table call on zhao2026
    TABLE II (320 cells) itself truncated at 6000.
  - It still pays the 2 × 8000 wasted first-view attempts first.
- **The invariant also fires on noise.** Unmatched `table_caption` blocks (= `table_missing`
  diagnostics) versus real absences:

  | run | unmatched caption blocks | real absences |
  |---|---:|---:|
  | local fold A | 7 | 3 |
  | local fold B | 50 (zarate 31, srinivasan 17, zhao 2) | 6 |
  | Flash fold A | 11 | 7 |
  | Flash fold B | 37 | 1 |

  - The extras are mostly IEEE two-block captions: the `TABLE N` block is matched and the
    title block (e.g. "CARTPOLE ENVIRONMENTS") is left over.
  - As specified, PKG-48 would issue about 44 spurious re-queries on fold B (vs "≤ 0.05
    call per page"; zarate alone has > 1 per page). Each one risks a duplicate table
    (T-e / `table_extra_pred`).
- **Suggested re-scope:**
  1. Truncation is its own, simpler fix. Raise `tables.MAX_TOKENS` (e.g. 16000) and
     `ONE_MAX_TOKENS` (e.g. 12000), and/or on a first-view `length` do not repeat the
     identical request: fall back to per-caption single-table calls with their own budget.
     Upper bound: local fold B table tests 80.0 → 94.4 %, Flash fold A 87.0 → 91.9 %.
  2. PKG-48's re-query is kept for the invalid-grid drops (fold A 39 local / 13 Flash).
     Its trigger should exclude caption blocks that continue an already-matched caption.

## 5. Equations on Flash: merged displays

Displays whose glyphs hold ≥ 2 distinct printed `(n)` tokens. Two of them are regex false
positives on both backends with no failing test: belov eq-021 "(1)" and khan eq-008. They
are excluded below.

| run | equation tests | fail | merged displays | of which joined across blocks (`cont`) | failing tests inside them |
|---|---:|---:|---:|---:|---:|
| local A | 89 | 2 | 2 | 2 | 2 |
| Flash A | 89 | 7 | 5 (all kingma2014-vae) | 5 | 7 |
| local B | 137 | 11 | 6 | 6 | 11 |
| Flash B | 137 | 18 | 5 | 5 | 18 |

Flash B by paper: zhao2026 2 displays merging (8)–(12) and (13)–(18), 9 failing tests;
khan2026 17a–e and 27a–f, 8 tests; zarate2026 (1)+(2), 1 test.

Confirmed: on all four runs **every** failing equation test sits inside a display that
`equation_groups` joined across ≥ 2 blocks via the page-layout `cont` flag. Flash flags `cont`
more eagerly: +5 failing tests on fold A (kingma2014), +7 on fold B (zhao2026: 2 merged
displays swallow 9 numbered equations).
