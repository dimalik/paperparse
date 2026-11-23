# paperparse v1 — first benchmark run and milestone 0 (PKG-20261116-29)

Measured 2026-11-17 on the code state after PKG-20261117-55 (pre-prune segmenter
restored, six segmenter switches on). Reference numbers for the baselines are in
`docs/BASELINES.md`; the failure clusters and the tuning order are in
`handoffs/packages/QUALITY-ROADMAP-20261117.md`; the tuning rules are in `docs/TUNING.md`.

Test and generalization are blind: this document shows only the runner's aggregates for
them (no paper ids, test ids or text).

## 1. Environment

| item | value |
|---|---|
| model tag | `qwen3.8-27b-q4kxl` (llama.cpp server on `localhost:9931`, 1 slot; GGUF `Qwen3.8-27B-UD-Q4_K_XL`) |
| config | defaults, `config_hash` **194170e6b1a4** (`--cache-mode ro` changes `llm.cache_mode` and therefore the hash of the replay run only) |
| prompt versions | page_layout `page_layout/v2+prior=role+order+per_block`; second_pass `second_pass/v1`; tables and tables_verify `tables/v2`; equations `equations/v2`; references and references_split `references/v2`; citations `citations/v1`; metadata `metadata/v2`; insights `insights/v1` |
| dev | 12 papers, 20 (paper, pdf) pairs, 253 pages, 11 009 tests |
| unit suite | 1708 passed, 1 skipped, 13 deselected, 2 xfailed |

Runs (all `bench/reports/<id>/`):

| run id | split | config | note |
|---|---|---|---|
| `v1-dev` | dev | default | the v1 dev result; LLM calls 897/897 served from cache (same requests as `seg-restore`) |
| `v1-dev-replay` | dev | default, `--cache-mode ro` | 0 LLM calls; identical pass counts to `v1-dev` (0 flips, 0 sub-check flips) |
| `v1-dev-order-rules` | dev | `bench/configs/order-rules.yaml` (`order_policy: rules`) | ablation |
| `v1-dev-output-split` | dev | `bench/configs/output-split.yaml` (`page_layout.output: split`) | ablation |
| `v1-dev-no-second-pass` | dev | `bench/configs/no-second-pass.yaml` (`second_pass.enabled: false`) | ablation |
| `v1-dev-prior-none` | dev | `bench/configs/prior-none.yaml` (`page_layout.variant: prior=none`) | ablation |
| `v1-dev-insights-nothink` | dev | `bench/configs/insights-nothink.yaml` (`insights.think: false`) | **no-op**: `false` is already the default (PKG-27), config hash equals the default |
| `v1-test` | test | default | milestone 0, aggregates only |
| `v1-gen` | gen | default | milestone 0, aggregates only |

## 2. Dev: pass rate by test type

`paperparse` = `v1-dev`. Baselines = the `rebase-*` runs of `docs/BASELINES.md` (all 20
pairs). `vlm_markdown` is complete on **only 2 of the 20 dev pairs** (both PDFs of one
paper; the other 18 pairs crashed with `CacheMiss` in its cache-only run), so its column
is over those 2 pairs only and is not comparable with the others; completing it is
PKG-20261117-54. The last column gives paperparse on the same 2 pairs.

| test type | n | paperparse | pymupdf_raw | pymupdf4llm | paperparse_rules | vlm_markdown (2 pairs) | paperparse (same 2 pairs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| citation | 869 | 72.6 | 0.0 | 0.0 | 0.0 | 0.0 | 89.6 |
| equation | 89 | 66.3 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| figure | 114 | 92.1 | 0.0 | 0.0 | 0.0 | 57.1 | 100.0 |
| footnote | 114 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| heading | 476 | 82.8 | 0.0 | 79.8 | 0.0 | 81.5 | 81.5 |
| in_section | 800 | 91.6 | 0.0 | 86.2 | 0.0 | 91.2 | 92.5 |
| metadata_authors | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| metadata_email | 24 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| metadata_title | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| order | 2782 | 98.6 | 95.7 | 94.4 | 95.5 | 97.6 | 100.0 |
| ref_count | 19 | 63.2 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| reference | 728 | 100.0 | 0.0 | 0.0 | 0.0 | — | — |
| region_not_flow | 210 | 100.0 | 0.0 | — | 100.0 | — | 100.0 |
| table_cell | 1415 | 87.5 | 0.0 | 39.4 | 0.0 | 55.1 | 71.8 |
| table_shape | 125 | 89.6 | 0.0 | 39.2 | 0.0 | 50.0 | 50.0 |
| text_absent | 13 | 100.0 | 0.0 | 92.3 | 100.0 | 100.0 | 100.0 |
| text_present | 3054 | 99.0 | 97.1 | 96.5 | 97.0 | 98.7 | 100.0 |
| url | 137 | 97.1 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| **all** | 11009 | **93.7** (10 312) | 51.1 | 67.2 | 53.1 | 82.1 (923 tests) | 94.9 (946 tests) |

### By tag

| tag | n | paperparse | pymupdf_raw | pymupdf4llm | paperparse_rules |
|---|---:|---:|---:|---:|---:|
| cross_block | 310 | 95.2 | 33.2 | 26.1 | 47.7 |
| cross_column | 259 | 98.8 | 79.2 | 75.3 | 83.4 |
| cross_page | 436 | 96.6 | 71.1 | 70.6 | 77.3 |
| across_float | 323 | 98.1 | 78.9 | 75.9 | 80.2 |
| two_column | 8326 | 93.5 | 50.6 | 66.8 | 52.0 |
| has_multispan | 670 | 79.7 | 0.0 | 28.1 | 0.0 |
| body_only | 2199 | 91.0 | 51.2 | 65.2 | 52.9 |
| style:acl | 4426 | 94.5 | 49.3 | 65.9 | 50.0 |
| style:acm | 552 | 96.6 | 52.2 | 69.3 | 53.3 |
| style:iclr | 1129 | 95.7 | 51.0 | 71.7 | 56.4 |
| style:icml | 2751 | 91.5 | 52.7 | 64.7 | 55.1 |
| style:ieee | 1205 | 91.5 | 45.1 | 64.1 | 47.0 |
| style:neurips | 946 | 94.9 | 62.3 | 78.8 | 64.8 |

(`vlm_markdown` has no test of most tags in its 2 pairs; omitted.)

### Document-level metrics (dev means over 20 pairs)

| metric | value | metric | value |
|---|---:|---|---:|
| text_sim | 0.842 | ref_count_err | 0.750 |
| order_concordance | 1.000 | ref_field_acc | 0.954 |
| heading_f1 | 0.807 | cite_link_precision | 0.713 |
| heading_level_acc | 0.994 | cite_link_recall | 0.658 |
| table_cell_f1 | 0.694 | figure_recall | 0.993 |
| table_adj_f1 | 0.635 | equation_latex_sim | 0.562 |
| table_extra_pred | 0.350 | footnote_recall | 0.631 |

## 3. Integrity on dev (`v1-dev`, sums over 20 pairs / 253 pages / 9 911 blocks)

| measure | value |
|---|---|
| verify errors by code | `derived_text_mismatch` × 2 (all other codes 0); 0 since PKG-59 (2026-11-17, `q59-heading-chain`) |
| share of unverified blocks | 0.000 |
| pages on layout fallback (rule layout) | 1 of 253 (VLM answer missed 13 of 33 block ids on both attempts, > `max_missing_frac` 0.2) |
| `table_cells_grounded_rate` | 0.990 (mean over pairs with tables); 59 of 4 959 cells ungrounded |
| equations unvalidated | 30 of 191 equations (15 `equation_unvalidated` warnings) |
| references with ungrounded fields | 10 of 851 references |
| citations unresolved | 21 of 1 517 mentions |
| insight grounding rate | 0.956 |
| stage crashes / runner crashes / render errors | 0 / 0 / 0 |
| other warnings | `insight_number_unsupported` 67, `table_inconsistent` 22, `insight_unsupported` 15, `table_missing` 7, `table_invalid` 3, `toc_heading_missing` 3 |

**The two verify errors, explained.** Both are the same defect in one paper (arxiv and
venue PDF): an appendix heading that wraps onto two lines. The section title is built from
both heading lines, but `Section.heading_block_id` names only the first line's block, so
verify's I9 check (`squash(title) == squash(heading block text)`) fails. It is a
flow/verify contract mismatch on multi-block headings (the text is correct; no crash, no
test lost to it directly). Fix belongs to flow (record all heading block ids) or verify
(compare against the heading block chain); not in scope here, listed for the architect.
**Update 2026-11-17 (PKG-59):** fixed — `Section.heading_block_ids` records the whole
heading chain and I9 compares the title with the chain joined by a space; run
`q59-heading-chain` (cache replay, 0 flips vs `q44-markers-regold`) has **0** verify
errors on dev.

## 4. Milestone 0 (test and generalization)

Run once on the default config (`config_hash` 194170e6b1a4), cold (only ≈ 2–6 calls per
PDF were cache hits), `--cache-mode rw`, after `v1-dev` was crash-free. Gap file:
`bench/reports/v1-dev/gap.md`.

| split | PDFs | pages | tests | passed | pass rate | pair status | crashes (stage, exception) | verify errors |
|---|---:|---:|---:|---:|---:|---|---|---:|
| dev (`v1-dev`) | 20 | 253 | 11 009 | 10 312 | **93.7 %** | 20 ok | none | 2 |
| test (`v1-test`) | 9 | 126 | 4 992 | 4 378 | **87.7 %** | 9 ok | none | 0 |
| gen (`v1-gen`) | 12 | 195 | 6 157 | 5 629 | **91.4 %** | 12 ok | none | 0 |

### Gap table (dev − test, dev − gen; pass rates in %, gaps in points)

| scope | n dev | n test | n gen | dev | test | gen | dev−test | dev−gen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **overall** | 11009 | 4992 | 6157 | 93.7 | 87.7 | 91.4 | **+6.0** | **+2.2** |
| citation | 869 | 370 | 469 | 72.6 | 70.0 | 78.9 | +2.6 | −6.3 |
| equation | 89 | 50 | 98 | 66.3 | 32.0 | 41.8 | +34.3 | +24.5 |
| figure | 114 | 66 | 62 | 92.1 | 97.0 | 100.0 | −4.9 | −7.9 |
| footnote | 114 | 24 | 43 | 100.0 | 62.5 | 100.0 | +37.5 | +0.0 |
| heading | 476 | 234 | 301 | 82.8 | 65.4 | 65.1 | +17.4 | +17.7 |
| in_section | 800 | 360 | 480 | 91.6 | 69.4 | 74.8 | +22.2 | +16.8 |
| metadata_authors | 20 | 9 | 9 | 100.0 | 77.8 | 100.0 | +22.2 | +0.0 |
| metadata_email | 24 | 14 | 9 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |
| metadata_title | 20 | 9 | 11 | 100.0 | 88.9 | 81.8 | +11.1 | +18.2 |
| order | 2782 | 1281 | 1702 | 98.6 | 97.5 | 97.5 | +1.1 | +1.0 |
| ref_count | 19 | 9 | 12 | 63.2 | 77.8 | 83.3 | −14.6 | −20.2 |
| reference | 728 | 409 | 379 | 100.0 | 97.3 | 99.7 | +2.7 | +0.3 |
| region_not_flow | 210 | 115 | 167 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |
| table_cell | 1415 | 594 | 380 | 87.5 | 69.5 | 83.4 | +18.0 | +4.1 |
| table_shape | 125 | 53 | 35 | 89.6 | 67.9 | 80.0 | +21.7 | +9.6 |
| text_absent | 13 | 6 | 11 | 100.0 | 100.0 | 100.0 | +0.0 | +0.0 |
| text_present | 3054 | 1364 | 1847 | 99.0 | 98.5 | 98.4 | +0.6 | +0.6 |
| url | 137 | 25 | 142 | 97.1 | 100.0 | 100.0 | −2.9 | −2.9 |

Types with ≥ 50 tests on the blind split and a gap > 6 pp: **test** — equation, heading,
in_section, table_cell, table_shape; **gen** — equation, heading, in_section,
table_shape. Small-n types (footnote 24, metadata 9–14, ref_count 9–12) swing by one or
two pairs.

Blind tags (aggregates): test — cross_block 78.3 (dev 95.2), cross_column 84.5 (dev 98.8),
has_multispan 70.8 (dev 79.7), body_only 89.3, two_column 87.7; style:ieee 76.9,
style:icml 84.8, style:neurips 89.3, style:acl 90.6, style:iclr 91.1, style:lncs 94.9.
gen (style tags only, §27.1, plus generic layout tags) — style:neurips 82.0,
style:ieee 88.0, style:acm 89.9, style:acl 90.6, style:revtex 92.9, style:icml 96.0,
style:journal 97.6; cross_block 93.3, body_only 93.7, two_column 90.8.

Blind document-metric means (test / gen): text_sim 0.844 / 0.858, heading_f1 0.688 /
0.735, table_cell_f1 0.563 / 0.607, equation_latex_sim 0.113 / 0.429, footnote_recall
0.608 / 0.641, cite_link_recall 0.605 / 0.717, figure_recall 0.951 / 1.000,
table_cells_grounded_rate 0.987 / 0.990, insight grounding 0.951 / 0.944.

**Overfit flag:** not applicable — this is the first milestone, so there is no previous
milestone for `milestone-check` (§28.5 compares two milestones). Milestone 0 is the
reference for the flag at milestone 1. Reading of the gap (not a flag): dev − test
+6.0 pp is above the roadmap's 3-pp generalization bar, dev − gen +2.2 pp is within it; the
largest gaps are in the types where the roadmap clusters sit (headings/in_section = C3,
tables = C4/C5, equations = C7).

**Crash triage, blind:** 0 crashed pairs, 0 input/scoring errors, `error_counts` empty on
both splits; nothing to reproduce or burn.

**Note 2026-11-17 (PKG-20261117-63, measurement change, not a new milestone):** the scorer
now strips a printed appendix label or `n)` enumerator before comparing section titles, and
the caption locator finds a label alone on its line and a roman label for an arabic gold
label (`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-63). Milestone 0 restated by cache
replay (0 misses, 0 LLM attempts) on the PKG-63 tests: dev `v1-dev-r63` 94.16 % (10 994
tests, 0 flips vs `v1-dev-regold`), test `v1-test-r63` 88.68 % (4 989, unchanged), gen
`v1-gen-r63` 91.19 % (6 218 tests; 65 table tests added: `table_cell` 89.7 → 77.5 %,
`table_shape` 80.0 → 70.0, `heading` 65.1 → 67.1, `in_section` 77.3 → 77.9). Restated gap:
dev − test +5.5 (unchanged), dev − gen **+3.0** (was +2.2 on the PKG-45 tests; the added gen
table tests, gen `table_cell` gap +0.9 → +13.1). Gap file `bench/reports/v1-dev-r63/gap.md`.
The tables above keep the original milestone-0 numbers.

**Blind cost (truly cold, measured):** test 648 s per PDF (46 s/page, 4.0 calls/page),
gen 499 s per PDF (31 s/page, 3.9 calls/page), both run between 16:00 and 19:15 in the
fast server window. Per call: page_layout 12–16 s, tables 28–35 s, tables_verify 14–15 s,
references 12.6 s, insights 44–47 s, equations 2.0–2.2 s.

## 5. Cost on dev

**Source.** `v1-dev` itself was a cache replay (897 of 897 calls cached, wall 166 s), so its
own `llm_stats` show 0 s. The cold cost below is the **cold-equivalent**: the pipeline was
replayed read-only over dev and, for every call, the seconds and tokens stored in the cache
entry when that call was made cold were summed
(`~/dev/paperparse-recovery/pkg29-work/cold_cost.py`). Cross-check: the mostly cold run
`prune-before` (same LLM requests, 131 of 897 calls cached) measured 11 610 s wall over
20 pairs (580 s per pair, 46 s per page).

Caveat: the server's generation speed varied between 37 and 88 tokens/s over the day
(from the cache-entry timings: ~85 tok/s at night and after 14:00, ~37–55 tok/s between
06:00 and 14:00), so seconds measured in different windows differ by up to ~2× for the
same tokens. Token counts are the stable comparison.

### Per stage (cold-equivalent, default config, 20 pairs, 253 pages)

| stage | calls | calls/page | seconds | s/page | s/call | prompt tok | completion tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| page_layout | 259 | 1.02 | 4 910 | 19.4 | 19.0 | 1 389 k | 246 k |
| second_pass | 46 | 0.18 | 214 | 0.8 | 4.7 | 121 k | 3 k |
| tables | 83 | 0.33 | 2 581 | 10.2 | 31.1 | 376 k | 139 k |
| tables_verify | 132 | 0.52 | 2 029 | 8.0 | 15.4 | 241 k | 125 k |
| equations | 191 | 0.75 | 606 | 2.4 | 3.2 | 252 k | 16 k |
| references_split | 38 | 0.15 | 433 | 1.7 | 11.4 | 79 k | 5 k |
| references | 94 | 0.37 | 1 739 | 6.9 | 18.5 | 76 k | 101 k |
| citations | 14 | 0.06 | 33 | 0.1 | 2.3 | 13 k | 1 k |
| metadata | 20 | 0.08 | 121 | 0.5 | 6.0 | 35 k | 6 k |
| insights | 20 | 0.08 | 1 053 | 4.2 | 52.7 | 248 k | 52 k |
| figures, footnotes, flow, verify | 0 | — | — | — | — | — | — |
| **total** | **897** | **3.55** | **13 718** | **54.2** | 15.3 | 2 831 k | 693 k |

Non-LLM time per pair (replay wall): 0.9–3.8 s.

### Per paper (per PDF) against the 3-minute guide

| | value |
|---|---|
| mean pages per PDF | 12.7 (6–22) |
| cold-equivalent per PDF, mean | **686 s (11.4 min)** — 3.8× the 3-minute guide |
| cold-equivalent per PDF, range | 230 s (6 pages) – 1 567 s (20 pages) |
| measured, `prune-before` (mostly cold) | 580 s (9.7 min) per PDF, 46 s per page — 3.2× the guide |
| measured cold on the blind splits (§4) | test 648 s (10.8 min, 46 s/page), gen 499 s (8.3 min, 31 s/page) — 2.8–3.6× the guide |
| DESIGN §25 estimate | 5–7 min for 15 pages; ≈ 3–4 min for 8–10 pages |
| per PDF at 54 s/page | 8–10 pages: 7–9 min; 15 pages: 13.5 min |

Over the estimate: `tables` + `tables_verify` (18.2 s/page vs ≈ 3–5 s/page estimated; 31 s
per table call, the verify pass was not in §25), `references` (18.5 s per batch call, vs
8–10 s), `page_layout` (19 s per page vs 8–10 s) and insights (53 s per paper, at the top
of the 25–60 s estimate).

### Ablations: effect on dev pass rates and cost (numbers only; adoption is a §28 decision)

Pass rates from `paperparse-bench compare v1-dev <run>`; types listed with |Δ| ≥ 0.5 pp.
Cost = cold-equivalent of the ablation config over the 20 pairs (same method as above).

| run | overall | Δ overall | flips p→f / f→p | type deltas (pp) | tag deltas (pp, |Δ| ≥ 1) | calls | Δ prompt / completion tok | cold-equiv s (Δ) |
|---|---:|---:|---:|---|---|---:|---|---:|
| `v1-dev` | 93.7 | — | — | — | — | 897 | — | 13 718 |
| `v1-dev-order-rules` | 92.8 | −0.9 | 100 / 3 | reference −7.3, equation −6.7, citation −4.3 | style:ieee −7.5, single_column −2.0, appendix −1.2, body_only −1.2, cross_block −1.0 | 906 | +12 k / +1 k | 13 976 (+258) |
| `v1-dev-output-split` | 93.1 | −0.6 | 83 / 16 | equation −15.7, ref_count −5.3, citation −4.3, reference −3.8, in_section +1.4, heading +0.6 | style:ieee −5.4, single_column −1.5, appendix −1.2, style:iclr −1.1 | 836 | −70 k / −14 k | 18 442 (+4 724)* |
| `v1-dev-no-second-pass` | 93.7 | +0.0 | 2 / 4 | in_section +0.2 | cross_column +0.8 | 851 | −121 k / −2 k | 13 609 (−109)† |
| `v1-dev-prior-none` | 93.4 | −0.3 | 38 / 7 | metadata_title −10.0 (n = 20), equation −2.2, in_section −1.1, order −0.5 | cross_column −6.6, cross_block −2.9, across_float −1.9 | 889 | −68 k / +21 k | 12 676 (−1 042)* |
| `v1-dev-insights-nothink` | 93.7 | +0.0 | 0 / 0 | none | none | 897 | 0 | 13 718 (no-op) |

\* The new page_layout calls of `output-split` were made in the slow server window
(~40 tok/s) and those of `prior-none` in the fast one (~80 tok/s); their seconds are not
comparable with `v1-dev`. By tokens, `output-split` saves 5 % of page_layout completion
tokens (246 k → 234 k, ≈ 47 tokens per page, i.e. well under 1 s/page at 85 tok/s, not the
≈ 3 s/page of §25) and makes 62 fewer equation calls (fewer blocks reach the equation
stage; cause not analysed); `prior-none` saves 7 % of
page_layout prompt tokens (1 389 k → 1 294 k), adds 8 % completion tokens and 21 more
second-pass calls.
† Includes the insights call, whose input changed; second_pass itself saves 46 calls and
214 s (0.8 s/page).

Integrity side effects: `order-rules` raises references with ungrounded fields 10 → 38;
`output-split` raises them 10 → 24 and lowers equations unvalidated 30 → 18;
`prior-none` has 0 verify errors (the two-line heading is segmented differently) and
6 equations unvalidated. No ablation has a stage crash.

## 6. Target bars on dev (DESIGN §16.6, as amended by §27.2)

| bar | dev value | n | result |
|---|---:|---:|---|
| text_present ≥ 99 % | 99.0 % | 3054 | PASS |
| order ≥ 98 % | 98.6 % | 2782 | PASS |
| order[cross_column] ≥ 95 % | 99.1 % | 212 | PASS |
| text_absent / region_not_flow ≥ 98 % | 100.0 % | 223 | PASS |
| headings ≥ 95 % | 82.8 % | 476 | MISS |
| table_cell ≥ 90 % | 87.5 % | 1415 | MISS |
| footnotes ≥ 90 % | 100.0 % | 114 | PASS |
| ref_count exact on ≥ 90 % of pairs | 63.2 % | 19 | MISS |
| citation ≥ 90 % | 72.6 % | 869 | MISS |
| figure ≥ 95 % (§27.2) | 92.1 % | 114 | MISS |
| zero verification errors | 2 errors (1 code, 2 pairs) | 20 | MISS |

6 PASS, 5 MISS (plus the verify bar). The roadmap's stricter floors (overall ≥ 97 etc.)
are its stopping rule, not v1 bars.

## 7. Top 10 dev failure clusters

Source: the architect's analysis in `QUALITY-ROADMAP-20261117.md`, made on `prune-before`.
Refreshed against `v1-dev`: `compare prune-before v1-dev` shows 0 flipped tests and 0
sub-check flips, so every count carries over unchanged (697 failing tests). Example ids are
dev test ids from `v1-dev`. Fix type in the §28.6 order: (i) prompt, (ii) extra VLM pass,
(iii) hint, (iv) rule with generic rationale, (G) gold or scorer bug.

| rank | cluster | root cause | failing tests | pp dev | example test id | responsible stage | fix type (package) |
|---:|---|---|---:|---:|---|---|---|
| 1 | C1 | citation groups: one mention per cited item, gold wants one mention per group | 153 | 1.39 | `3d211a726325` | citations | (iv) deterministic grouping of a printed group, a spec fact (PKG-44) |
| 2 | C4 | table structure: stacked header rows merged, group-label rows, spans | ~129 | ~1.17 | `17f3ceb1fd92` | tables | (i) row-wise prompt (PKG-49); (ii) coverage retry + vote (PKG-50) |
| 3 | C3 | run-in headings inside paragraph blocks are not sections | ~121 | ~1.10 | `e0db923e09ff` | page_layout / flow | (i) VLM `runin` flag (PKG-47) |
| 4 | C2 | numeric markers disabled document-wide by one stray bracketed number | 54 | 0.49 | `7dcddb63e2dd` | citations | (iv) per-marker validity + (ii) LLM resolve (PKG-44) |
| 5 | C5 | float missing although its caption block exists | 51 | 0.46 | `05e78bc105b9` | page_layout / tables | (ii) crop re-query on the caption-without-float invariant (PKG-48) |
| 6 | C6 | protected caption regex overrides the VLM: body text starting "Table N." becomes a caption | ~50 | ~0.45 | `118e419e1226` | rule_roles / page_layout | (ii) disagreement adjudicated by the VLM crop pass (PKG-46) |
| 7 | G1 | suspected gold bug: gold strings carry citation numbers / duplicated math the PDF does not print | ~30 | ~0.27 | — (see PKG-45) | bench gold | (G) gold audit (PKG-45) |
| 8 | C7 | equation number not found | 30 | 0.27 | `a2c9bb310492` | equations | (i) equation call returns the printed number, full-width crop (PKG-51) |
| 9 | C8 | reference split off by one + citation cascade | ~27 | ~0.25 | `a2ac21d8a1d2` | references | (ii) multimodal split + label-sequence retry (PKG-52) |
| 10 | G2 | suspected gold bug: appendix headings tested on `body_only` pairs; ref_count on a pair with unlocated references | ~14 | ~0.13 | `1b18ee38054f` | bench testgen | (G) PKG-45 |

Residual ≈ 38 tests (4 `url`, ≈ 11 citation context, ≈ 25 order/text), unclustered.

## 8. Suspected gold or scorer bugs on dev

- **G2, appendix headings on `body_only` pairs** — e.g. `1b18ee38054f`, `1fe4e1c628af`,
  `c8f7f09712a2`, `237645071e16` (one venue PDF without the appendix; tags `appendix` +
  `body_only`): the heading cannot exist in the PDF. 17 `heading` failures carry both tags.
- **G1, gold text not printed in the scored PDF** (citation numbers / duplicated math in
  gold strings): ≈ 30 tests per the roadmap; the ids are being audited in PKG-45.
- **`ref_count` on a pair with unlocated references** (part of G2), ids in PKG-45.
- No scorer bug was found in this package. The `derived_text_mismatch` errors (§3) are a
  pipeline contract issue, not a benchmark bug.

## 9. Milestone 1 (PKG-20261117-53, measured 2026-11-18)

Blind splits: aggregates only (runner output; no document, test id or paper id was opened).
Default config `016536ce7c73`; fold A `q60-eq-anchor`, fold B `q60-eq-anchor-b`, blind runs
`m1-test` (9 pairs, 126 pages, 4 989 tests) and `m1-gen` (12 pairs, 195 pages, 6 218 tests);
previous milestone = milestone 0 restated `v1-dev-r63` / `v1-test-r63` / `v1-gen-r63`. Blind runs: llm
concurrency 2 (server 2 slots, n_ctx 33 792 per slot), cache `rw`, 0 context overflows, 0 crashes,
all pairs `ok`. (The first attempt at concurrency 1 was interrupted by machine restarts; runs were repeated.)

### 9.1 Overall
| run | previous | now | delta |
|---|---:|---:|---:|
| dev (fold A) | 94.16 (10 352 / 10 994) | **96.91** (10 654 / 10 994) | +2.75 |
| fold B (dev2) | - (`base-b-r63` 91.19) | **93.33** (4 173 / 4 471) | - |
| test | 88.68 (4 424 / 4 989) | **92.66** (4 623 / 4 989) | +3.98 |
| gen | 91.19 (5 670 / 6 218) | **95.10** (5 913 / 6 218) | +3.91 |

Gap: dev-test **+4.2** (was +5.5), dev-gen **+1.8** (was +3.0). `milestone-check`: **overfit: no**
(test and gen gained +4.0 / +3.9 against dev +2.7).

### 9.2 Per type (pass rate %, fold A / fold B / test prev -> now / gen prev -> now; gap = dev - blind in pp)
| type | A | B | test | gen | n test / gen | gap test prev -> now (chg) | gap gen prev -> now (chg) |
|---|---:|---:|---|---|---|---|---|
| citation | 94.4 | 88.1 | 70.0 -> 85.9 | 78.9 -> 93.8 | 370 / 469 | +2.6 -> +8.4 (**+5.8**) | -6.3 -> +0.5 (**+6.8**) |
| equation | 97.8 | 92.0 | 32.0 -> 72.0 | 41.8 -> 82.7 | 50 / 98 | +34.3 -> +25.8 (-8.5) | +24.5 -> +15.1 (-9.4) |
| figure | 92.1 | 97.6 | 97.0 -> 97.0 | 100 -> 100 | 66 / 62 | -4.9 -> -4.9 | -7.9 -> -7.9 |
| footnote | 100 | 100 | 62.5 -> 62.5 | 100 -> 100 | 24 / 43 | n < 50 | n < 50 |
| heading | 96.4 | 93.6 | 65.9 -> 94.8 | 67.1 -> 92.0 | 232 / 301 | +18.1 -> +1.5 (-16.5) | +16.9 -> +4.3 (-12.6) |
| in_section | 95.2 | 88.1 | 81.1 -> 95.0 | 77.9 -> 90.0 | 360 / 480 | +10.6 -> +0.3 (-10.4) | +13.8 -> +5.2 (-8.6) |
| order | 98.6 | 97.3 | 97.5 -> 97.7 | 97.5 -> 97.5 | 1 280 / 1 698 | +1.2 -> +1.0 | +1.1 -> +1.1 |
| reference | 100 | - | 97.3 -> 97.3 | 99.7 -> 99.7 | 409 / 379 | +2.7 -> +2.7 | +0.3 -> +0.3 |
| region_not_flow | 100 | 100 | 100 -> 100 | 100 -> 100 | 115 / 167 | 0 | 0 |
| table_cell | 90.6 | 80.3 | 70.4 -> 70.4 | 77.5 -> 77.5 | 594 / 440 | +20.2 -> +20.2 (0.0) | +13.1 -> +13.1 (0.0) |
| table_shape | 89.6 | 76.1 | 67.9 -> 67.9 | 70.0 -> 70.0 | 53 / 40 | +21.7 -> +21.7 | n < 50 on gen |
| text_present | 99.0 | 97.8 | 98.5 -> 98.5 | 98.4 -> 98.4 | 1 364 / 1 847 | +0.6 -> +0.5 | +0.6 -> +0.6 |
| url | 97.1 | 78.4 | 100 -> 100 | 100 -> 100 | 25 / 142 | n < 50 | -2.9 -> -2.9 |
| metadata_authors / email / title, ref_count, text_absent | | | unchanged, n < 50 each | unchanged | | | |

### 9.3 `gap-widened`
**citation** is marked on both blind splits (gap grew by 5.8 pp on test and 6.8 pp on gen; the blind
rate itself rose +15.9 / +14.9 pp, dev rose +21.8 pp). Batch changes targeting it: `q44-groups`
(`citations.group_mentions`) and `q44-markers` (`citations.numeric_gate: marker`). No other type with
>= 50 blind tests grew its gap by > 2.0 pp; no batch-targeted type fell on blind (citation +15.9 / +14.9,
heading +28.9 / +24.9, in_section +13.9 / +12.1, equation +40.0 / +40.8). Revert decisions belong to the
architect (their fold-B transfer had not been measured at milestone 1; it was measured by PKG-68, next sentence). PKG-68 (key-off ablations on both open folds, rule of checkpoint 3 decision A): both keys
**kept** — fold-B citation key on − off `group_mentions` +10.90 pp, `numeric_gate` ±0.00 pp (inactive on
fold B; fold A +15.54 / +6.21), no type with >= 50 tests lower with either key on (`docs/TUNING.md` ledger).

### 9.4 Sub-checks (rate %: previous -> now on test and gen; fold A, fold B of the best runs)
| sub-check | test | gen | A | B |
|---|---|---|---:|---:|
| heading found (= type rate) | 65.9 -> 94.8 | 67.1 -> 92.0 | 96.4 | 93.6 |
| heading level | 100 (153 / 153) -> 73.2 (161 / 220) | 99.0 (200 / 202) -> 72.2 (200 / 277) | 92.5 | 83.4 |
| heading number | 84.0 -> 82.3 | 85.5 -> 85.5 | 90.7 | 25.0 |
| heading parent | 100 (72 / 72) -> 97.8 | 81.4 -> 89.5 | 95.2 | 90.8 |
| in_section text_found | 99.2 -> 99.2 | 98.1 -> 98.1 | 99.1 | 99.2 |
| table_cell cell | 72.7 -> 72.7 | 82.5 -> 82.5 | 95.3 | 85.4 |
| table_shape n_cols | 73.6 -> 73.6 | 75.0 -> 75.0 | 95.2 | 80.4 |
| table_shape n_rows | 67.9 -> 67.9 | 80.0 -> 80.0 | 89.6 | 78.3 |
| citation refs | 71.5 -> 88.1 | 80.1 -> 95.2 | 95.6 | 92.1 |
| reference index | 84.9 -> 84.9 | 99.5 -> 99.5 | 89.4 | - |

Note: the `level` and `parent` sub-checks are computed over the headings found, whose number grew
(153 -> 220, 202 -> 277); the lower level rate reflects headings newly found with the run-in level
"enclosing + 1", not regressions of found ones. Fold B `heading number` is 25.0 %.

**Heading sub-checks (as of PKG-75, 2026-11-18).** A passing `heading` test reports four
sub-checks on the predicted section with the title (among same-title sections the one with
most of `level`, `number`, `parent` true): `level` — predicted level equals the gold LaTeX rank
(`\section` 1 … `\paragraph` 4; appendix sections by nesting); `depth` — predicted level equals
the gold nesting depth, the number of headings on the gold section path including itself (what
the page shows; a `\paragraph` directly under a `\section` has level 4, depth 2); `number` —
`Section.number` equals LaTeXML's tag (leniently, trailing dot ignored) or, since PKG-89, the
label printed on the heading line (`number_printed`, e.g. `A.` for tag `II-A`), also after
removing a leading word "Appendix" from either side; a heading printed without a label counts
as matched when no number is predicted (tests without `number_printed` keep the tag-only
comparison); `parent` — the predicted
parent's title equals the gold parent title. `depth` is not part of the test id and is `None` on
test files generated before PKG-75; no sub-check affects the pass state. On the PKG-75 replays of
the best pair: fold A `level` 92.5 %, `depth` 96.2 %; fold B `level` 85.7 %, `depth` 87.4 %
(`docs/GENERALISATION-PROBE.md`, "After PKG-75"). Blind `depth` rates are first reported at
milestone 2. After PKG-89 (`r89-a` / `r89-b`; `m1-*-r89`): `number` fold A 90.7 →
99.0 %, fold B 37.8 → 59.3 %, blind test 82.3 → 90.5 %, gen 85.5 → 89.1 %; no pass state and no
other sub-check changed. The table sub-checks are unchanged (PKG-89 part G, canonical
group-title rows, was not applied: PKG-88 verdict "no"). After PKG-97 (`r97-a` / `r97-b`; `m1-*-r97`,
`m2-*-r97`; `number_printed` also read from a label cut into a separate Line of the same row,
and numbered headings located where their label is printed): `number` fold A 99.0 → 99.0 %
(382 / 386), fold B (18 papers) 65.7 → 62.9 % (262 → 251 / 399: 16 true → false where the
page prints a label the parse does not give, 5 false → true), blind test 90.5 → 99.3 % (133 →
146 / 147), gen 89.1 → 94.8 % (172 → 183 / 193); no pass state and no other sub-check changed. After PKG-93
(`q93-label-printed` / `-b`; `sections.number_label: printed` accepted — the label printed in
front of a heading's title is stored as `Section.number`): `number` fold A 99.0 → 99.2 %
(382 → 383 / 386), fold B (18 papers) 62.9 → 98.2 % (251 → 392 / 399; 13 old papers 55.3 →
98.0 %, 136 → 241 / 246); 0 true → false; no pass state and no other sub-check changed; blind
splits not run (next milestone).

### 9.5 Blind failing tests by group (same grouping as roadmap v2 section 1)
| group | test prev -> now | share of test failures now | gen prev -> now | share of gen failures now |
|---|---|---:|---|---:|
| heading + in_section | 147 -> 30 | 8.2 % | 205 -> 72 | 23.6 % |
| table_cell + table_shape | 193 -> 193 | 52.7 % | 111 -> 111 | 36.4 % |
| citation | 111 -> 52 | 14.2 % | 99 -> 29 | 9.5 % |
| equation | 34 -> 14 | 3.8 % | 57 -> 17 | 5.6 % |
| order + text_present | 53 -> 50 | 13.7 % | 71 -> 71 | 23.3 % |
| rest | 27 -> 27 | 7.4 % | 5 -> 5 | 1.6 % |
| total | 565 -> 366 | | 548 -> 305 | |

### 9.6 Three explicit lines
- (a) Blind `equation`: test **72.0 %** (36 / 50), gen **82.7 %** (81 / 98); **both below** the 95.0 % dispatch gate of PKG-20261118-66 -> the gate is met, PKG-66 is to be dispatched (architect / orchestrator decide).
- (b) `metric_means.equation_latex_sim`: test 0.113 -> **0.601**, gen 0.429 -> **0.687**.
- (c) `heading` found-rate: test 65.9 -> **94.8 %** (220 / 232), gen 67.1 -> **92.0 %** (277 / 301).

### 9.7 Remaining failures on the open folds (top three types by failing tests)
- Fold A (340 failing): table_cell 133, citation 49, in_section 38 (order 38 tied).
- Fold B (298 failing): table_cell 97, in_section 43, order 33.

### 9.8 Blind cost (this run mixes cached and uncached calls; not a cold measurement)
| run | pairs / pages | wall s total | wall s / PDF | LLM calls / page | cached calls | attempts (uncached) | LLM s / page |
|---|---|---:|---:|---:|---:|---:|---:|
| m1-test | 9 / 126 | 2 047 | 227 | 3.29 | 323 of 415 | 98 | 22.3 |
| m1-gen | 12 / 195 | 2 819 | 235 | 3.67 | 444 of 716 | 278 | 24.7 |

Wall seconds are at concurrency 2 and include cache hits from interrupted earlier attempts; milestone 0
(replayed) ran 3.99 / 3.88 calls per page. s/page (wall): test 16.2, gen 14.5.

### 9.9 Stopping rule of roadmap v2 section 5
| clause | value | status |
|---|---|---|
| 1 plateau: last two quality packages each < 0.3 pp on both folds | PKG-58: A +0.77 / B +0.67; PKG-60: A +0.26 / B +1.45 | not met |
| 2 dev-test <= 3.0 | +4.2 | not met |
| 2 dev-gen <= 3.0 | +1.8 | met |
| 2 no type >= 50 blind tests with gap > 6 pp | citation 8.4 (test), equation 25.8 / 15.1, table_cell 20.2 / 13.1, table_shape 21.7 | not met |
| 2 fold B within 3 pp of fold A | 96.91 - 93.33 = 3.58 | not met |
| 2 not overfit | overfit: no | met |
| 2 not gap-widened | citation marked | not met |
| 3 overall >= 97 | 96.91 | not met |
| 3 heading >= 93 | 96.4 | met |
| 3 in_section >= 95 | 95.25 | met |
| 3 table_cell >= 92 | 90.6 | not met |
| 3 table_shape >= 92 | 89.6 | not met |
| 3 citation >= 90 | 94.4 | met |
| 3 equation >= 85 | 97.8 | met |
| 3 figure >= 96 | 92.1 | not met |
| 3 footnote >= 98 | 100 | met |
| 3 reference >= 99 | 100 | met |
| 3 order >= 98.5 | 98.63 | met |
| 3 text_present >= 99 | 99.02 | met |
| 3 metadata 100 | A 100 (authors, email, title) | met |
| 3 zero verification errors | 0 | met |
| 3 table_cells_grounded_rate >= 0.99 | 0.990 (overall column of the run summary) | met |

The rule does not trigger a stop (clauses 1 and 2 fail); `gap-widened` (citation) requires the
architect's review before further dispatch (checkpoint 2, decision B).

### 9.10 Restated on the PKG-85 tests (2026-11-18; measurement change, not a new milestone)

PKG-85 changed the gold generator (locator block chains, unparsed math in running text, reference
titles without a `.bbl`; `docs/BENCH-GOLD-AUDIT-20261117.md`) and regenerated every split; test
and gen unattended (aggregates only: 0 papers failed, 0 kept on old gold; located items lost 0 /
moved 0 on both blind splits). Milestone 1 was replayed from the cache with its own behaviour
(`bench/configs/m1-defaults.yaml`, `--cache-mode ro`, 0 misses, 0 LLM attempts):
`m1-dev-r85` / `m1-test-r85` / `m1-gen-r85` — the previous milestone for milestone 2.

| run | tests before → after | pass rate before → after | flips on common tests |
|---|---|---|---|
| dev (`q60-eq-anchor` → `m1-dev-r85`) | 10 994 → 11 026 | 96.91 → **96.86** | 0 / 0 (10 143 common) |
| test (`m1-test` → `m1-test-r85`) | 4 989 → 4 999 | 92.66 → **92.62** | 0 / 0 (4 732 common) |
| gen (`m1-gen` → `m1-gen-r85`) | 6 218 → 6 247 | 95.10 → **95.10** | 0 / 0 (5 539 common) |

Blind by type (only types whose count or result changed): test `citation` 370 → 376 (85.9 →
86.2), `reference` 409 → 413 (97.3 → 97.3), `in_section` 360 (95.0 → 94.7, 71 re-sampled),
`order` 1 280 (97.7 → 97.3, 118 re-sampled), `text_present` 1 364 (98.5 → 98.7, 68 re-sampled);
gen `citation` 469 → 482 (93.8 → 93.8), `reference` 379 → 388 (99.7 → 99.7), `in_section` 480
(90.0 → 89.8, 185 re-sampled), `order` 1 698 (97.5 → 97.7, 333 re-sampled), `text_present`
1 847 → 1 854 (98.4 → 98.3). **`table_cell` / `cell`:** no table test changed on either blind
split — `table_cell` test 594 tests 70.4 %, gen 440 tests 77.5 %, sub-check `cell` test 72.7 %
(432 / 594), gen 82.5 % (363 / 440), neighbour sub-checks unchanged; the table reading of 9.2 /
9.4 / 9.5 stands. Restated gap: dev−test **+4.2**, dev−gen **+1.8** (unchanged at one decimal;
`bench/reports/m1-dev-r85/gap.md`). Fold B is now 13 papers (`r85-b` 93.83 %; 11 papers of
before 95.95 → 93.95 by newly measured bibliographies — `docs/GENERALISATION-PROBE.md`, "After
PKG-85"); fold A pair `r85-a` 96.87 %.

## 10. Milestone 2 (PKG-20261118-80, measured 2026-11-18)

Blind splits: aggregates only (runner output; no document, test id or paper id was opened).
Default config `ae20d8b651b2` (recorded by both blind runs); fold A `r89-a`, fold B `r89-b`
(**13 papers**, 7 145 tests), blind runs `m2-test` (9 pairs, 126 pages, 4 999 tests) and `m2-gen`
(12 pairs, 195 pages, 6 247 tests); previous milestone = milestone 1 restated on the PKG-89 tests
`m1-dev-r89` / `m1-test-r89` / `m1-gen-r89`. Blind runs live against the server: llm concurrency 2
(server 2 slots, n_ctx 33 792 per slot), cache `rw` (every stage whose request changed was sent
to the server; unchanged requests were cache hits), 0 context overflows, 0 crashes, all pairs `ok`.
Batch (5 accepted changes): `q69-trunc-retry` (`tables.truncation_retry: double`), `q66-eq-rows`
(`equations.number_rows`), `q86-refs-image` (`references.split_view: image`), `q82-cite-ranges`
(`citations.numeric_ranges`), `q82-cite-locator` (`citations.numeric_locator`).

### 10.1 Overall
| run | previous (M1 restated) | now | delta |
|---|---:|---:|---:|
| dev (fold A) | 96.86 (10 680 / 11 026) | **96.98** (10 693 / 11 026) | +0.12 |
| fold B (dev2, 13 papers) | - | **95.41** (6 817 / 7 145) | - |
| test | 92.62 (4 630 / 4 999) | **95.44** (4 771 / 4 999) | +2.82 |
| gen | 95.10 (5 941 / 6 247) | **96.53** (6 030 / 6 247) | +1.43 |

Gap: dev-test **+1.5** (was +4.2), dev-gen **+0.5** (was +1.8). `milestone-check m1-dev-r89
m1-test-r89 m1-gen-r89 r89-a m2-test m2-gen`: **overfit: no** (test +2.8 / gen +1.4 against dev +0.1).

### 10.2 Per type (pass rate %, fold A / fold B (13 papers) / test prev -> now / gen prev -> now; gap = dev - blind in pp)
| type | A | B (13 p.) | test | gen | n test / gen | gap test prev -> now (chg) | gap gen prev -> now (chg) |
|---|---:|---:|---|---|---|---|---|
| citation | 94.7 | 92.3 | 86.2 -> 91.5 | 93.8 -> 95.9 | 376 / 482 | +7.8 -> +3.2 (-4.6) | +0.2 -> -1.2 (-1.4) |
| equation | 98.9 | 96.8 | 72.0 -> 82.0 | 82.7 -> 98.0 | 50 / 98 | +25.8 -> +16.9 (-8.9) | +15.1 -> +0.9 (-14.2) |
| figure | 92.1 | 98.3 | 97.0 -> 97.0 | 100 -> 100 | 66 / 62 | -4.9 -> -4.9 (0.0) | -7.9 -> -7.9 (0.0) |
| footnote | 100 | 100 | 62.5 -> 62.5 | 100 -> 100 | 24 / 43 | n < 50 | n < 50 |
| heading | 96.4 | 89.9 | 94.8 -> 94.8 | 92.0 -> 92.0 | 232 / 301 | +1.5 -> +1.5 (0.0) | +4.3 -> +4.3 (0.0) |
| in_section | 94.9 | 80.8 | 94.7 -> 94.7 | 89.8 -> 89.8 | 360 / 480 | +0.2 -> +0.2 (0.0) | +5.1 -> +5.1 (0.0) |
| order | 98.7 | 98.1 | 97.3 -> 97.3 | 97.7 -> 97.7 | 1 280 / 1 698 | +1.3 -> +1.3 (0.0) | +1.0 -> +1.0 (0.0) |
| reference | 100 | 92.8 | 97.3 -> 100 | 99.7 -> 100 | 413 / 388 | +2.7 -> 0.0 (-2.7) | +0.3 -> 0.0 (-0.3) |
| region_not_flow | 100 | 100 | 100 -> 100 | 100 -> 100 | 115 / 167 | 0 | 0 |
| table_cell | 90.6 | 95.9 | 70.4 -> 86.9 | 77.5 -> 90.5 | 594 / 440 | +20.2 -> +3.7 (-16.5) | +13.1 -> +0.1 (-13.0) |
| table_shape | 89.6 | 92.2 | 67.9 -> 81.1 | 70.0 -> 80.0 | 53 / 40 | +21.7 -> +8.5 (-13.2) | n < 50 on gen (+19.6 -> +9.6) |
| text_present | 99.0 | 98.6 | 98.7 -> 98.7 | 98.3 -> 98.3 | 1 364 / 1 854 | +0.3 -> +0.3 (0.0) | +0.7 -> +0.7 (0.0) |
| url | 97.1 | 85.9 | 100 -> 100 | 100 -> 100 | 25 / 142 | n < 50 | -2.9 -> -2.9 (0.0) |
| ref_count | 94.7 | 84.6 | 77.8 -> 77.8 | 83.3 -> 100 | 9 / 12 | n < 50 | n < 50 |
| metadata_authors / email / title, text_absent | | | unchanged, n < 50 each | unchanged | | | |

### 10.3 `gap-widened` and item-12 conditions
**None.** No type with >= 50 tests on a blind split grew its gap by > 2.0 pp (largest change 0.0 pp;
every batch-targeted type's gap shrank). No type targeted by the batch fell on a blind split:

| change (ledger flag) | target type | test prev -> now | gen prev -> now | verdict |
|---|---|---|---|---|
| `q69-trunc-retry` (T inactive) | table_cell | 70.4 -> 86.9 | 77.5 -> 90.5 | did not fall |
| `q69-trunc-retry` (T inactive) | table_shape | 67.9 -> 81.1 | 70.0 -> 80.0 | did not fall |
| `q66-eq-rows` (T ceiling) | equation | 72.0 -> 82.0 | 82.7 -> 98.0 | did not fall |
| `q86-refs-image` (T ceiling) | reference | 97.3 -> 100 | 99.7 -> 100 | did not fall |
| `q86-refs-image` (T ceiling) | ref_count (n 9 / 12) | 77.8 -> 77.8 | 83.3 -> 100 | did not fall |
| `q86-refs-image`, `q82-cite-ranges`, `q82-cite-locator` (T inactive) | citation | 86.2 -> 91.5 | 93.8 -> 95.9 | did not fall |

`q82-cite-locator` (one paper of fold-B evidence): citation did not fall on either blind split. The
citation `mention` sub-check is unchanged on both splits (test 367 / 376, gen 475 / 482); the blind
citation gain is entirely in `refs` (+20 / +10 tests). From aggregates, the locator form shows no
measurable blind effect in either direction. Sub-check note: `reference.index` on gen fell 99.5 -> 95.9
(385 / 387 -> 372 / 388; pass state of `reference` rose to 100); on test it rose 84.8 -> 88.1.

### 10.4 Sub-checks (rate %: previous -> now on test and gen; fold A, fold B (13 papers) of the best pair)
| sub-check | test | gen | A | B (13 p.) |
|---|---|---|---:|---:|
| heading found (= `level.n` / n) | 94.8 -> 94.8 | 92.0 -> 92.0 | 96.4 | 89.9 |
| heading level | 73.2 -> 73.2 (161 / 220) | 72.2 -> 72.2 (200 / 277) | 92.5 | 85.7 |
| heading depth | 100 (220 / 220) -> 100 | 99.3 (275 / 277) -> 99.3 | 96.2 | 87.4 |
| heading number | 90.5 -> 90.5 | 89.1 -> 89.1 | 99.0 | 59.3 |
| heading parent | 97.8 -> 97.8 | 89.5 -> 89.5 | 95.2 | 93.5 |
| in_section text_found | 98.9 -> 98.9 | 97.9 -> 97.9 | 98.9 | 99.2 |
| table_cell cell | 72.7 -> 89.9 | 82.5 -> 95.7 | 95.3 | 100 |
| table_shape n_cols | 73.6 -> 90.6 | 75.0 -> 87.5 | 95.2 | 95.3 |
| table_shape n_rows | 67.9 -> 83.0 | 80.0 -> 90.0 | 89.6 | 93.8 |
| citation refs | 88.3 -> 93.7 | 95.2 -> 97.3 | 96.2 | 93.5 |
| reference index | 84.8 -> 88.1 | 99.5 -> 95.9 | 96.6 | 26.5 |

`depth` was first carried by the blind tests with PKG-75; the restated `m1-*-r89` runs measure it,
so "previous" is the restated M1 value (PKG-80 item 12 expected "not measured").

**`reference.index` after PKG-99** (measurement change; `docs/BENCH-GOLD-AUDIT-20261117.md`,
section PKG-99). In a PDF whose bibliography is numbered, the `reference` test carries
`index_printed` (the printed number − 1, or `null` when the entry kept no number) and `index`
compares with it; elsewhere the HTML order as before. Replays `r99-a` / `r99-b`, `m1-*-r99`,
`m2-*-r99`: same pass states as their predecessors. `index` rate (true / evaluated), before →
after: fold A 96.6 → **100.0 %** (714 / 739 → 736 / 736); fold B (18 papers) 39.3 → **60.1 %**
(163 / 415 → 246 / 409); blind test (`m2-test-r99`) 88.1 → 87.4 % (364 / 413 → 354 / 405;
2 true → false, 8 true → not evaluated); blind gen (`m2-gen-r99`) 95.9 → 95.9 % (372 / 388 →
370 / 386; 2 true → not evaluated). M1 restated: test 84.8 → 84.5 % (341 / 402 → 333 / 394),
gen 99.5 → 99.5 % (385 / 387 → 383 / 385), fold A 89.3 → 92.7 % (660 / 739 → 682 / 736).

**Table rates after PKG-103** (measurement change; `docs/BENCH-GOLD-AUDIT-20261117.md`, section
PKG-103). The gold builder reads a cell's row / column span from the LaTeXML class
`ltx_rowspan_<N>` / `ltx_colspan_<N>` when the attribute is absent; three open tables (ye2026
T3 / T5 / T6) and one gen table were rebuilt, every other gold object and test is unchanged.
Replays `r103-*`, `m1-*-r103`, `m2-*-r103`: 0 pass flips on tests with an unchanged id.
`table_cell` rate before → after: fold A 90.6 → 90.6 % (1 282 / 1 415); fold B (18 papers)
93.5 → **95.3 %** (1 044 → 1 064 / 1 117); test 86.9 → 86.9 % (m2; m1 70.4 → 70.4); gen 90.5
→ **91.1 %** (m2, 398 → 401 / 440; m1 77.5 → 78.2 %, 341 → 344). `table_shape` unchanged on every
split (A 89.6, B 92.0, test 81.1 / m1 67.9, gen 80.0 / m1 70.0). Overall: B 95.36 → 95.56, gen
96.53 → 96.57 (m1 95.10 → 95.15); A and test unchanged.

**Table lines (item 11)**, test / gen, previous -> now:
- `table_cell` rate: test 70.4 -> **86.9** (418 -> 516 / 594); gen 77.5 -> **90.5** (341 -> 398 / 440).
- sub-check `cell`: test 72.7 -> **89.9** (432 -> 534 / 594); gen 82.5 -> **95.7** (363 -> 421 / 440).
- share of failing `table_cell` tests with `cell` false: test 162 / 176 = 92.0 % -> 60 / 78 = **76.9 %**;
  gen 77 / 99 = 77.8 % -> 19 / 42 = **45.2 %**.
- `table_shape` `n_rows`: test 67.9 -> **83.0** (36 -> 44 / 53), gen 80.0 -> **90.0** (32 -> 36 / 40);
  `n_cols`: test 73.6 -> **90.6** (39 -> 48 / 53), gen 75.0 -> **87.5** (30 -> 35 / 40).

### 10.5 Blind failing tests by group
| group | test prev -> now | share of test failures now | gen prev -> now | share of gen failures now |
|---|---|---:|---|---:|
| heading + in_section | 31 -> 31 | 13.6 % | 73 -> 73 | 33.6 % |
| table_cell + table_shape | 193 -> 88 | 38.6 % | 111 -> 50 | 23.0 % |
| citation | 52 -> 32 | 14.0 % | 30 -> 20 | 9.2 % |
| equation | 14 -> 9 | 3.9 % | 17 -> 2 | 0.9 % |
| order + text_present | 52 -> 52 | 22.8 % | 70 -> 70 | 32.3 % |
| rest | 27 -> 16 | 7.0 % | 5 -> 2 | 0.9 % |
| total | 369 -> 228 | | 306 -> 217 | |

### 10.6 Explicit lines
- (a, item 13) Blind `equation`: test 72.0 -> **82.0 %** (41 / 50), gen 82.7 -> **98.0 %** (96 / 98).
- (b) `metric_means.equation_latex_sim`: test 0.601 -> **0.633**, gen 0.687 -> **0.746**.
- (c) `heading` found-rate: test 94.8 -> **94.8 %** (220 / 232), gen 92.0 -> **92.0 %** (277 / 301).
- Item 14 (blind diagnostic counts): **not authorised** (protocol item 15 not confirmed by the user).

### 10.7 Remaining failures on the open folds (top three types by failing tests)
- Fold A `r89-a` (333 failing): table_cell 133, citation 47, in_section 41.
- Fold B `r89-b`, 13 papers (328 failing): in_section 100, citation 36, order 34.

### 10.8 Blind cost (rw on a warm cache; only changed requests were sent — not a cold measurement)
| run | pairs / pages | wall s total | wall s / PDF | wall s / page | LLM calls / page | cached calls | attempts (failed) | LLM s / page |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| m2-test | 9 / 126 | 1 250 | 139 | 9.9 | 3.47 | 384 of 437 | 56 (3) | 11.2 |
| m2-gen | 12 / 195 | 942 | 79 | 4.8 | 3.74 | 662 of 729 | 72 (5) | 6.5 |

Server-sent requests by stage (test / gen): references_split 27 / 33 (all new: image view), references
7 / 17, tables 6 / 2, tables_verify 10 / 5, equations 2 / 11, insights 3 / 2, citations 1 / 1,
page_layout 0 / 1. Failed attempts: tables 3 / 1 (truncated, retried by `truncation_retry`),
equations 0 / 3, page_layout 0 / 1; no pair failed.

### 10.9 Stopping rule of roadmap v2 section 5
| clause | value | status |
|---|---|---|
| 1 plateau: last two quality packages each < 0.3 pp on both folds | PKG-86: A +0.11 / B +0.99; PKG-82: A 0.00 / B +0.59 (R +0.45, L +0.14) | not met |
| 2 dev-test <= 3.0 | +1.5 | met |
| 2 dev-gen <= 3.0 | +0.5 | met |
| 2 no type >= 50 blind tests with gap > 6 pp | equation 16.9 (test, n 50), table_shape 8.5 (test, n 53) | not met |
| 2 fold B within 3 pp of fold A | 96.98 - 95.41 = 1.57 | met |
| 2 not overfit | overfit: no | met |
| 2 not gap-widened | none marked | met |
| 3 overall >= 97 | 96.98 | not met |
| 3 heading >= 93 | 96.4 | met |
| 3 in_section >= 95 | 94.88 | not met |
| 3 table_cell >= 92 | 90.6 | not met |
| 3 table_shape >= 92 | 89.6 | not met |
| 3 citation >= 90 | 94.7 | met |
| 3 equation >= 85 | 98.9 | met |
| 3 figure >= 96 | 92.1 | not met |
| 3 footnote >= 98 | 100 | met |
| 3 reference >= 99 | 100 | met |
| 3 order >= 98.5 | 98.67 | met |
| 3 text_present >= 99 | 99.02 | met |
| 3 metadata 100 | A 100 (authors, email, title) | met |
| 3 zero verification errors | 0 | met |
| 3 table_cells_grounded_rate >= 0.99 | 0.990 (overall column of the run summary; unrounded pair mean 0.9898) | met at the reported precision (borderline) |

The rule does not trigger a stop (clauses 1 and 2 fail).

## 11. After PKG-105 (2026-11-19; `tables.invalid_requery: true`, open folds only)

Accepted under protocol item 19 (c) (TUNING ledger `q105-requery` / `-b`). Table rates on the
open folds, best pair before (`r103-a` / `r103-b`) → after (`q105-requery` / `-b`); blind splits
not run (next read at milestone 3):

| | fold A before | fold A after | fold B before | fold B after |
|---|---|---|---|---|
| table_cell | 90.60 (1 282 / 1 415) | **92.37** (1 307 / 1 415) | 95.26 (1 064 / 1 117) | 95.26 |
| table_shape | 89.60 (112 / 125) | 89.60 | 92.00 (92 / 100) | 92.00 |
| table_cell_f1 (pair mean) | 0.694 | 0.704 | 0.802 | 0.802 |
| table_cells_grounded_rate (pair mean) | 0.9898 | 0.9900 | 0.9939 | 0.9939 |
| table_extra_pred (pair mean) | 0.350 | 0.350 | 0.111 | 0.111 |
| overall | 96.98 | **97.21** | 95.56 | 95.56 |

Fold A: 3 invalid first-view tables re-asked and recovered (one paper, both PDFs); fold B: no
invalid first-view object (T inactive).

## 12. Milestone 3 (PKG-20261119-109, measured 2026-11-20)

Blind splits: aggregates only (runner output and `results.json` aggregates; no document, test id or
paper id was opened). Default config `9165c59f15a5` (recorded by both blind runs); best pair
`q101r-default-replay` (fold A, 97.21 %, 10 718 / 11 026) / `q101r-default-replay-b` (fold B,
**18 papers**, 10 032 tests, 96.37 %, 9 668); blind runs `m3-test` (9 pairs, 126 pages, 4 999 tests) and
`m3-gen` (12 pairs, 195 pages, 6 247 tests). Previous milestone: `r103-a` / `m2-test-r103` /
`m2-gen-r103`. Runs started by the user (`pkg109-work/scripts/live.sh`, 02:12-02:54), llm concurrency 2,
cache `rw`, 0 context overflows, 0 errors, all pairs `ok`. Replays `p109-m3-replay-test` / `-gen`
(`ro`, offline transport): 0 attempts, aggregates identical to the live runs.

Batch (6 accepted changes; flags from the TUNING ledger): `q93-label-printed` (declared sub-check
target `heading.number`), `q105-requery` (`tables.invalid_requery`; item 19 (c); targets `table_cell`,
`table_shape`), `q67b-runin-head` (`page_layout.runin_extent: vlm`; T ceiling; `heading`, `in_section`),
`q101-marks` (`metadata.name_marks: script`; T ceiling; `metadata_authors`, `metadata_email`),
`q106-split-empty` (`references.split_empty_retry`; item 19 (c); fold A T inactive; `reference`,
`citation`, `ref_count`), `q101-trunc` (`metadata.truncation_retry: double`; item 19 (c); fold A T
inactive; `metadata_authors`, `metadata_email`).

### 12.1 Overall
| run | previous (M2 restated) | now | delta |
|---|---:|---:|---:|
| dev (fold A) | 96.98 (10 693 / 11 026) | **97.21** (10 718 / 11 026) | +0.23 |
| fold B (dev2, 18 papers) | 95.56 (9 587 / 10 032) | **96.37** (9 668 / 10 032) | +0.81 |
| test | 95.44 (4 771 / 4 999) | **96.08** (4 803 / 4 999) | +0.64 |
| gen | 96.57 (6 033 / 6 247) | **96.57** (6 033 / 6 247) | 0.00 |

Gap: dev-test +1.5 -> **+1.1**, dev-gen +0.4 -> **+0.6**. `milestone-check r103-a m2-test-r103
m2-gen-r103 q101r-default-replay m3-test m3-gen`: **overfit: no** (dev +0.2, test +0.6, gen 0.0, no blind
type down by more than 2 pp).

### 12.2 Per type (pass rate %: fold A prev -> now / fold B (18 p.) now / test prev -> now / gen prev -> now; gap = dev - blind in pp)
| type | A | B (18 p.) | test | gen | n test / gen | gap test prev -> now (chg) | gap gen prev -> now (chg) |
|---|---|---:|---|---|---|---|---|
| citation | 94.7 -> 94.7 | 91.5 | 91.5 -> 91.5 | 95.9 -> 95.9 | 376 / 482 | +3.2 -> +3.2 (0.0) | -1.2 -> -1.2 (0.0) |
| equation | 98.9 -> 98.9 | 97.4 | 82.0 -> 82.0 | 98.0 -> 98.0 | 50 / 98 | +16.9 -> +16.9 (0.0) | +0.9 -> +0.9 (0.0) |
| figure | 92.1 -> 92.1 | 99.0 | 97.0 -> 97.0 | 100 -> 100 | 66 / 62 | -4.9 -> -4.9 (0.0) | -7.9 -> -7.9 (0.0) |
| footnote | 100 -> 100 | 90.0 | 62.5 -> 62.5 | 100 -> 100 | 24 / 43 | n < 50 | n < 50 |
| heading | 96.4 -> 96.4 | 95.7 | 94.8 -> 94.8 | 92.0 -> 92.0 | 232 / 301 | +1.5 -> +1.5 (0.0) | +4.3 -> +4.3 (0.0) |
| in_section | 94.9 -> 94.9 | 90.7 | 94.7 -> 94.7 | 89.8 -> 89.8 | 360 / 480 | +0.2 -> +0.2 (0.0) | +5.1 -> +5.1 (0.0) |
| order | 98.7 -> 98.7 | 98.1 | 97.3 -> 97.3 | 97.7 -> 97.7 | 1 280 / 1 698 | +1.3 -> +1.3 (0.0) | +1.0 -> +1.0 (0.0) |
| reference | 100 -> 100 | 94.0 | 100 -> 100 | 100 -> 100 | 413 / 388 | 0.0 -> 0.0 | 0.0 -> 0.0 |
| region_not_flow | 100 -> 100 | 100 | 100 -> 100 | 100 -> 100 | 115 / 167 | 0 | 0 |
| table_cell | 90.6 -> **92.4** | 95.3 | 86.9 -> **92.3** | 91.1 -> 91.1 | 594 / 440 | +3.7 -> +0.1 (-3.6) | -0.5 -> +1.2 (+1.8) |
| table_shape | 89.6 -> 89.6 | 92.0 | 81.1 -> 81.1 | 80.0 -> 80.0 | 53 / 40 | +8.5 -> +8.5 (0.0) | n < 50 on gen (+9.6) |
| text_present | 99.0 -> 99.0 | 98.3 | 98.7 -> 98.7 | 98.3 -> 98.3 | 1 364 / 1 854 | +0.3 -> +0.3 (0.0) | +0.7 -> +0.7 (0.0) |
| url | 97.1 -> 97.1 | 88.1 | 100 -> 100 | 100 -> 100 | 25 / 142 | n < 50 | -2.9 -> -2.9 (0.0) |
| ref_count | 94.7 -> 94.7 | 88.2 | 77.8 -> 77.8 | 100 -> 100 | 9 / 12 | n < 50 | n < 50 |
| metadata_authors / email / title, text_absent | 100 | 86.7 / 100 / 100 / 92.6 | unchanged, n < 50 each | unchanged | | | |

Every blind change of a pass state is in `table_cell` on test (+32 tests, 516 -> 548); the other 18
blind type rows and the whole of gen are identical to M2 (gen 6 033 -> 6 033).

### 12.3 `gap-widened` and item-12 conditions
**None.** No type with >= 50 tests on a blind split grew its gap by more than 2.0 pp (largest change
+1.8 pp: gen `table_cell`, -0.5 -> +1.2, because fold A rose by 1.8 and gen stayed). No type targeted by the
batch fell on a blind split.

| change (ledger flag) | target type | test prev -> now | gen prev -> now | verdict |
|---|---|---|---|---|
| `q105-requery` (item 19 (c)) | table_cell | 86.9 -> 92.3 (516 -> 548 / 594) | 91.1 -> 91.1 (401 / 440) | did not fall |
| `q105-requery` (item 19 (c)) | table_shape | 81.1 -> 81.1 (43 / 53) | 80.0 -> 80.0 (32 / 40) | did not fall |
| `q67b-runin-head` (T ceiling) | heading | 94.8 -> 94.8 (220 / 232) | 92.0 -> 92.0 (277 / 301) | did not fall |
| `q67b-runin-head` (T ceiling) | in_section | 94.7 -> 94.7 (341 / 360) | 89.8 -> 89.8 (431 / 480) | did not fall |
| `q93-label-printed` (sub-check target) | heading `number` | 99.3 -> 99.3 (146 / 147) | 94.8 -> **97.9** (183 -> 189 / 193) | did not fall |
| `q101-marks` (T ceiling) | metadata_authors (n 9 / 9) | 77.8 -> 77.8 | 100 -> 100 | did not fall |
| `q101-marks` (T ceiling) | metadata_email (n 14 / 9) | 100 -> 100 | 100 -> 100 | did not fall |
| `q106-split-empty` (item 19 (c), fold A T inactive) | reference | 100 -> 100 | 100 -> 100 | did not fall |
| `q106-split-empty` | citation | 91.5 -> 91.5 | 95.9 -> 95.9 | did not fall |
| `q106-split-empty` | ref_count (n 9 / 12) | 77.8 -> 77.8 | 100 -> 100 | did not fall |
| `q101-trunc` (item 19 (c), fold A T inactive) | metadata_authors / metadata_email | 77.8 / 100 -> same | 100 / 100 -> same | did not fall |

Reading: the blind evidence for the three fold-A-inactive guards (`q106`, `q101-trunc`, and
`q101-marks` on metadata) is "no harm, no blind pass change"; `q67b-runin-head` changed 96 new
`runin_head` answers on the blind splits and moved no heading or in_section pass state.

### 12.4 Sub-checks (rate %: previous -> now on test and gen; fold A and fold B (18 papers), best pair now)
| sub-check | test | gen | A | B (18 p.) |
|---|---|---|---:|---:|
| heading found (= `level.n` / type n) | 94.8 -> 94.8 | 92.0 -> 92.0 | 96.4 | 95.7 |
| heading level | 73.2 -> 73.2 (161 / 220) | 72.2 -> 72.2 (200 / 277) | 92.5 | 87.9 |
| heading depth | 100 -> 100 (220 / 220) | 99.3 -> 99.3 (275 / 277) | 96.2 | 89.8 |
| heading number | 99.3 -> 99.3 (146 / 147) | 94.8 -> **97.9** (189 / 193) | 99.2 | 98.6 |
| heading parent | 97.8 -> 97.8 | 89.5 -> 89.5 | 95.2 | 91.4 |
| in_section text_found | 98.9 -> 98.9 | 97.9 -> 97.9 | 98.9 | 99.4 |
| table_cell cell | 89.9 -> **96.8** (534 -> 575 / 594) | 95.7 -> 95.9 (421 -> 422 / 440) | 97.6 | 99.7 |
| table_shape n_cols | 90.6 -> **96.2** (48 -> 51 / 53) | 87.5 -> 87.5 (35 / 40) | 95.2 | 97.0 |
| table_shape n_rows | 83.0 -> 83.0 (44 / 53) | 90.0 -> 90.0 (36 / 40) | 89.6 | 93.0 |
| citation refs | 93.7 -> 93.7 (344 / 367) | 97.3 -> 97.3 (462 / 475) | 96.2 | 93.3 |
| reference index | 87.4 -> 87.4 (354 / 405) | 95.9 -> 95.9 (370 / 386) | 100 | 65.6 |

**`reference.index` (true / false / not evaluated; reference tests: fold A 739, fold B 452, test 413, gen 388),
previous -> now:** fold A 736 / 0 / 3 -> 736 / 0 / 3; fold B 246 / 163 / 43 -> 274 / 144 / 34; test
354 / 51 / 8 -> 354 / 51 / 8; gen 370 / 16 / 2 -> 370 / 16 / 2.

**Table lines (item 11)**, test / gen, previous -> now:
- `table_cell` rate: test 86.9 -> **92.3** (516 -> 548 / 594); gen 91.1 -> 91.1 (401 / 440).
- sub-check `cell`: test 89.9 -> **96.8** (534 -> 575 / 594); gen 95.7 -> 95.9 (421 -> 422 / 440).
- share of failing `table_cell` tests with `cell` false: test 60 / 78 = 76.9 % -> 19 / 46 = **41.3 %**;
  gen 19 / 39 = 48.7 % -> 18 / 39 = 46.2 %.
- `table_shape` `n_rows`: test 83.0 -> 83.0 (44 / 53), gen 90.0 -> 90.0 (36 / 40); `n_cols`: test
  90.6 -> **96.2** (48 -> 51 / 53), gen 87.5 -> 87.5 (35 / 40).

### 12.5 Blind failing tests by group
| group | test prev -> now | share of test failures now | gen prev -> now | share of gen failures now |
|---|---|---:|---|---:|
| heading + in_section | 31 -> 31 | 15.8 % | 73 -> 73 | 34.1 % |
| table_cell + table_shape | 88 -> 56 | 28.6 % | 47 -> 47 | 22.0 % |
| citation | 32 -> 32 | 16.3 % | 20 -> 20 | 9.3 % |
| equation | 9 -> 9 | 4.6 % | 2 -> 2 | 0.9 % |
| order + text_present | 52 -> 52 | 26.5 % | 70 -> 70 | 32.7 % |
| rest | 16 -> 16 | 8.2 % | 2 -> 2 | 0.9 % |
| total | 228 -> 196 | | 214 -> 214 | |

### 12.6 Explicit lines
- (a) Blind `equation`: test 82.0 -> **82.0 %** (41 / 50), gen 98.0 -> **98.0 %** (96 / 98).
- (b) `metric_means.equation_latex_sim`: test 0.633 -> **0.633**, gen 0.746 -> **0.746**.
- (c) `heading` found-rate: test 94.8 -> **94.8 %** (220 / 232), gen 92.0 -> **92.0 %** (277 / 301).
- `table_cell_f1` (blind mean): test 0.658 -> 0.686, gen 0.677 -> 0.677. `table_cells_grounded_rate`:
  test 0.987 -> 0.985, gen 0.990 -> 0.989 (blind pair means; the floor of clause 3 is read on fold A).

### 12.7 Blind diagnostic counts (protocol item 15, effective; stages `tables` and `equations` only; integers, previous -> now)
Produced by `pkg109-work/scripts/diag_counts.py` (blind runs keep no `document.json`: the script
replays the split `ro` on the offline transport and sums the diagnostics in memory; the previous
counts by the same route with the `m2-*-r103` behaviour, aggregates verified identical to
`m2-*-r103`). No message, page, paper or per-pair figure was read or printed.

| code | test | gen |
|---|---|---|
| tables: `table_requery` | 0 -> **4** | 0 -> **1** |
| tables: `table_missing` | 13 -> **9** | 2 -> **1** |
| tables: `table_invalid` | 4 -> 4 | 1 -> 1 |
| tables: `table_inconsistent` | 12 -> 14 | 5 -> 5 |
| tables: `table_unverified` | 3 -> 4 | 4 -> 5 |
| tables: `tables_truncation_retry` | 3 -> 3 | 1 -> 1 |
| tables: `table_grid_width_retry` | 0 -> 1 | 0 -> 0 |
| equations: `equation_unvalidated` | 11 -> 11 | 51 -> 51 |
| equations: `equation_rows_cross_page` | 5 -> 5 | 1 -> 1 |
| equations: `equation_latex_failed` | 0 -> 0 | 5 -> **4** |

Reading (integers only, no change is made on them): the invalid-grid re-ask fired 4 times on test and
once on gen (`table_requery`), and `table_missing` fell by 4 on test and 1 on gen; the test fall coincides
with `table_cell` +32 tests; on gen the one recovered table moved no test. The 4 + 1 re-ask requests are
the `tables_verify` cache misses of the PRE dry run (the re-ask is sent in that stage). The remaining
blind table losses are `table_missing` 9 / 1 and `table_invalid` 4 / 1. The blind `equation` gap of
M2 (16.9 pp at n = 50) is not explained by a diagnostic code: `equation_unvalidated` 11 on test is
unchanged.

### 12.8 Remaining failures on the open folds (top three types by failing tests)
- Fold A `q101r-default-replay` (308 failing): table_cell 108, citation 47, in_section 41.
- Fold B `q101r-default-replay-b`, 18 papers (364 failing): in_section 67, table_cell 53, citation 52.

### 12.9 Blind cost (rw on a warm cache; only requests whose key changed were sent)
| run | pairs / pages | wall s total | wall s / PDF | wall s / page | LLM calls / page | cached calls | attempts (failed) | LLM s / page |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| m3-test | 9 / 126 | 1 506 | 167 | 12.0 | 3.89 | 434 of 490 | 59 (3) | 11.6 |
| m3-gen | 12 / 195 | 1 059 | 88 | 5.4 | 4.03 | 728 of 785 | 61 (4) | 5.4 |

Live attempts by stage, test / gen (failed in brackets): `runin_head` 44 / 52 (all new, PKG-67), `tables`
3 (3) / 1 (1) (re-issued failure records, failed again), `tables_verify` 9 / 2 (the 4 / 1 re-asks of
the invalid-grid guard plus 5 / 1 verifications of their tables), `insights` 3 / 1 (documents that
changed), `equations` 0 / 4 (2), `page_layout` 0 / 1 (1). The PRE estimate was 51 / 58 requests
(about 25 min); 59 / 61 attempts took 43 min (2 565 s). Differences to the expectation: `tables_verify`
+5 / +1, `insights` +3 / +1, gen `equations` +1 (a re-issued failure record, listed, not an out-of-scope
request); no re-issued record of the stages above produced a pass-state change on gen.

### 12.10 Stopping rule of roadmap v2 section 5
| clause | value | status |
|---|---|---|
| 1 plateau: last two quality packages each < 0.3 pp on both folds | PKG-101 (M + R): A 0.00, B +0.08; PKG-106: A 0.00, B +0.23 | first half met; "no cluster >= 0.3 pp with an untried vision-first fix" needs the open-fold analysis (architect): not decided here |
| 2 dev-test <= 3.0 | +1.1 | met |
| 2 dev-gen <= 3.0 | +0.6 | met |
| 2 no type >= 50 blind tests with gap > 6 pp | equation 16.9 (test, n 50), table_shape 8.5 (test, n 53) | not met |
| 2 fold B within 3 pp of fold A | 97.21 - 96.37 = 0.84 | met |
| 2 not overfit | overfit: no | met |
| 2 not gap-widened | none marked | met |

Floors on fold A (`q101r-default-replay`):

| type | now | floor | missing tests | status |
|---|---:|---:|---:|---|
| overall | 97.21 | 97 | 0 | met |
| heading | 96.38 | 93 | 0 | met |
| in_section | 94.88 (759 / 800) | 95 | **1** | not met |
| table_cell | 92.37 | 92 | 0 | met |
| table_shape | 89.60 (112 / 125) | 92 | **3** | not met |
| citation | 94.66 | 90 | 0 | met |
| equation | 98.88 | 85 | 0 | met |
| figure | 92.11 (105 / 114) | 96 | **5** | not met |
| footnote | 100 | 98 | 0 | met |
| reference | 100 | 99 | 0 | met |
| order | 98.67 | 98.5 | 0 | met |
| text_present | 99.02 | 99 | 0 | met |
| metadata (authors / email / title) | 100 / 100 / 100 | 100 | 0 | met |
| zero verification errors | 0 | 0 | 0 | met |
| table_cells_grounded_rate | 0.990 | 0.99 | - | met at the reported precision (borderline, as at M2) |

Clause 3 is not met on three types (in_section 1 test, table_shape 3, figure 5 tests). The rule does not
trigger a stop (clause 2 type-gap line not met; clause 1 second half open).

## 13. Equation sub-checks `display` / `display_numbered` (PKG-20261120-111, 2026-11-20)

Measurement change (bench only); no pass state moves. An `equation` test passes iff some
predicted equation carries the gold number (unchanged), so a failing test said nothing about
*how* it fails. Two boolean sub-checks, set on an `equation` test whose gold has `latex`
(otherwise absent), split the failures into three classes on every split, from the ordinary
sub-check totals:

- `display`: some predicted equation — numbered or not — has `latex_sim(pred, gold) ≥ 0.70`
  (`score.DISPLAY_SIM`, fixed before any count; `latex_sim` unchanged).
- `display_numbered` (only when `display` is true): the predicted equation of highest
  similarity (first in document order on a tie) has a number.

Classes of a failing test: **F1** `display` false (the display is not in the parse);
**F2** `display` true, `display_numbered` false (display read, no number attached);
**F3** both true (display read, another number attached). A failing test whose gold has no
`latex` has no class.

Restatement (`ro` replays, default config on the offline transport, run hash `e81689262cce`;
0 misses, 0 attempts, 0 pass flips, aggregates identical apart from the two new keys; open
documents byte-identical): `r111-a` / `r111-b` (from `q101r-default-replay` / `-b`),
`m3-test-r111` / `m3-gen-r111` (from `m3-test` / `m3-gen`). Pass counts 10 718 / 9 668 / 4 803 /
6 033. F1–F3 on the blind splits are integers counted in memory by the scoring hook of the
replay (`pkg111-work/scripts/run_acc111.py`); no blind test id, paper, page or similarity is
recorded.

| split | `equation` n | passed | failed | gold with `latex` | `display` true / n | `display_numbered` true / n | F1 | F2 | F3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold A (`r111-a`) | 89 | 88 | 1 | 82 | 68 / 82 | 68 / 68 | 0 | 0 | 1 |
| fold B (`r111-b`, 18 p.) | 232 | 226 | 6 | 212 | 180 / 212 | 176 / 180 | 4 | 0 | 1 |
| test (`m3-test-r111`) | 50 | 41 | 9 | 44 | 31 / 44 | 31 / 31 | 4 | 0 | 5 |
| gen (`m3-gen-r111`) | 98 | 96 | 2 | 82 | 67 / 82 | 64 / 67 | 2 | 0 | 0 |

Fold B has one failing test without gold `latex` (no class).

Where 0.70 lies (open folds only; best similarity over all predicted equations, `equation`
tests with gold `latex`; information, not an input): fold A 14 of 82 below 0.70
(`[0.65, 0.70)` 3, `[0.70, 0.75)` 4); fold B 32 of 212 below (`[0.65, 0.70)` 3, `[0.70, 0.75)` 5).
Failing open tests: A 0.82; B 0.29, 0.43, 0.47, 0.58, 0.91.

**Open folds, per failing test** (`pkg111-work/scripts/join.py`; E-c = class of
`pkg57-work/scripts/classify.py`, a group read in two or more numbered parts): 7 failing, 6 in E-c.

| fold | paper | number | class | E-c | equation codes on its page |
|---|---|---|---|---|---|
| A | chen2016-xgboost | 7 | F3 | yes | `equation_rows_cross_page`, `equation_unvalidated` |
| B | chaouch2026-functional-arch | 2.1 | — (no gold latex) | yes | `equation_rows_cross_page`, `equation_unvalidated` |
| B | chaouch2026-functional-arch | 2.2 | F1 | no (E-a) | — |
| B | khan2026-isac-privacy | 17a, 17b, 17c | F1 ×3 | yes | `equation_unvalidated` |
| B | zhao2026-intrusion-fewshot | 2 | F3 | yes | `equation_rows_cross_page`, `equation_unvalidated` |

Per code on the open folds (displays carrying it / `equation` tests on them / failing):
`equation_rows_cross_page` 3 / 6 / 3; `equation_unvalidated` 33 / 15 / 6; `equation_latex_failed`
3 / 2 / 0.

**Verdict lines:**
- `blind test equation failures: F1 4, F2 0, F3 5`
- `blind gen equation failures: F1 2, F2 0, F3 0`
- `open folds: F1 4 from 2 papers, F2 0 from 0, F3 2 from 2`
- `open proxy: no` — the class with the most failures on blind test is F3 (5, ≥ 5), but the
  open folds hold 2 failing F3 tests from 2 papers (< 4). Under checkpoint 9 decision 3 the
  blind `equation` gap is recorded as "no open proxy".

## 14. External cross-check (olmOCR-Bench, four subsets) (PKG-20261119-108, 2026-11-20)

olmOCR-Bench (`allenai/olmOCR-bench`, revision `54a96a6f…`) is a third-party benchmark of
single PDF pages with machine-checkable tests. The four subsets run here are:
`arxiv_math` (equations from arXiv pages), `table_tests` (table cell relations),
`multi_column` (reading order on multi-column pages) and `headers_footers` (running
headers, footers and page numbers that must be absent). The figure describes the
parser on someone else's tests; it is not a target and no change may cite it.

Parser: milestone-3 default, `insights` stage not run (unscored, not exported); exported
output shown identical on fold A. All 1 207 PDFs of the four subsets (not sampled),
scorer `olmocr[bench]==0.4.27` with `--skip_baseline`. Pass rate %, tests in brackets:

| set | arxiv_math | table_tests | multi_column | headers_footers | mean of the 4 scored subsets |
|---|---:|---:|---:|---:|---:|
| **all PDFs (a PDF without a text layer counts as failed) — the result** | 19.4 (2 927) | 75.5 (1 020) | 58.6 (884) | 93.1 (753) | **61.6** (95 % CI 60.4–62.8) |
| text-layer PDFs only (40 PDFs without a text layer and their 164 tests removed) | 19.4 (2 927) | 82.2 (937) | 61.6 (841) | 92.7 (715) | 64.0 (95 % CI 62.8–65.1) |

- PDFs, out of 1 207:
  - parsed: 1 167
  - no text layer: 40 (table_tests 15, headers_footers 14, multi_column 11)
  - failed by exception class: 0
  - parsed, empty export (`table_body` blocks only, no Table record): 7 (table_tests 3, headers_footers 4)
- Tests removed in the second row: table_tests 83, multi_column 43, headers_footers 38.
- `--skip_baseline` also drops the baseline-type tests inside the subset files (table_tests 2, headers_footers 7).
- Record: `~/dev/paperparse-recovery/pkg108-work/out/FINAL.md`.

Context, not a target: the scorer's README at the pinned version lists olmOCR v0.4.0
at ArXiv 83.0, Tables 84.9, Headers & footers 96.1, Multi column 83.7; other systems
are listed there. Those figures come from the benchmark authors' own runs and are not
matched to this run's settings (`--skip_baseline`; `insights` stage not run; one
export per page).

## 15. Fold C baseline (PKG-20261119-107, measured 2026-11-20) — blind

Fold C = split `shadow`: 12 arXiv papers chosen from source properties only (4 two-column
conference papers of the classes `dev` is made of, 4 in journal / astronomy / ACM two-column
classes, 4 single-column journal papers; `bench/shadow-selection.md`), unattended gold. **Blind and
never opened**: read only through `c_delta.py` (per type n and passed, overall, crashed pairs,
verify errors). Run `r107-c`: default `9165c59f15a5`, cold, `--cache-mode rw --llm-concurrency 2`,
12 / 12 pairs ok, 0 crashed pairs, 0 verify errors; `ro` replay `p107-replay-c` identical per type.
Not a milestone split; no gap or overfit rule applies (Protocol item 21). Named shortfall:
`G1 distinct styles: 2 of 3`.

Types with n ≥ 50 (pass rate %, n); milestone-3 blind aggregates (`m3-test-r111` / `m3-gen-r111`) for context:

| type | fold C n | fold C | test (M3) | gen (M3) |
|---|---:|---:|---:|---:|
| citation | 393 | 76.1 | 91.5 | 95.9 |
| equation | 108 | 91.7 | 82.0 | 98.0 |
| figure | 64 | 81.2 | 97.0 | 100.0 |
| heading | 309 | 84.1 | 94.8 | 92.0 |
| in_section | 480 | 85.4 | 94.7 | 89.8 |
| order | 1731 | 99.1 | 97.3 | 97.7 |
| reference | 307 | 98.0 | 100.0 | 100.0 |
| region_not_flow | 228 | 100.0 | 100.0 | 100.0 |
| table_cell | 641 | 94.1 | 92.3 | 91.1 |
| table_shape | 62 | 90.3 | 81.1 | 80.0 |
| text_present | 1937 | 99.1 | 98.7 | 98.3 |
| url | 146 | 100.0 | 100.0 | 100.0 |
| **overall** | 6489 | **94.9** | 96.1 | 96.6 |

Types with n < 50 on fold C (footnote, metadata_*, ref_count, text_absent) are outside every
item-21 rule (`untested`). The fold C baseline for item 21 is `r107-c` until a candidate is accepted.

Note (2026-11-21): `r107-c` was scored before PKG-112 (§16). Its `heading` / `in_section` figures
above are on the old title comparison; a PKG-112 re-score of fold C needs an `ro` replay
(`r107-c-p112`, aggregates only) because a blind run keeps no documents. Until it exists, a
fold C comparison against `r107-c` mixes two scorers on these two types.

## 16. Title comparison ignores one closing `.` / `:` (PKG-20261120-112, merged 2026-11-20)

Measurement change (bench only; the pipeline output is unchanged). **Rule:** wherever a section
title is compared with a gold title (`score._title_eq`: the `heading` test, its `parent`
sub-check, the `in_section` lookup, and the unscored `heading_f1` / `heading_level_acc`
metrics), both titles first go through `_strip_closing_punct`: trailing white space is removed,
then **one** trailing `.` or `:` if present, then trailing white space again. The comparison
after that is unchanged: lenient equality, also after dropping one leading printed section
label (`_NUM_PREFIX`) on either side. Only one mark is removed (`"Trust.."`, `"Trust.:"` keep
one); `;`, `,`, `!`, `?`, inner and leading marks are not touched. Table, figure, reference and
citation strings do not use this function.

Why: the gold title is the argument of the sectioning command. Whether the printed closing
punctuation (`"Encoder:"`, run-in `"Trust."`) is inside that argument or added by the document
class cannot be seen on the page, so the parse is not held to it. 26 gold titles on 6 open
papers end in `.` / `:` (17 run-in, 9 own-line).

**Effect on the best pair** (offline re-score of the stored documents, no pipeline, no LLM;
the pre-PKG-112 scorer reproduces `results.json` on every test):

| fold | before (`r111-*`) | after (`r111-*-p112`) | heading | in_section | p→f |
|---|---:|---:|---|---|---:|
| A (`dev`) | 97.21 % (10 718 / 11 026) | **97.55 % (10 756 / 11 026)** | 452 → 464 (+12) | 759 → 785 (+26) | 0 |
| B (`dev2`, 18 p.) | 96.37 % (9 668 / 10 032) | **96.58 % (9 689 / 10 032)** | 489 → 502 (+13) | 653 → 661 (+8) | 0 |

No other type moved. Per paper (f→p heading / in_section): A dosovitskiy2021-vit 2 / 1,
strubell2019-energy 6 / 20, vaswani2017-attention 4 / 5; B chaouch2026-functional-arch 4 / 4,
tian2026-gpu-nvmeof 9 / 4. Sub-checks: fold B `parent` false → true on 3 tests; `level` is false
on 15 of the 25 new heading passes, so the `level` rate falls (A 92.48 → 91.38 %, B 87.93 →
86.45 %). Fold A floors: `in_section` 94.88 → 98.12 % (floor 95: now met), `heading` 96.38 →
98.93 %, overall 97.21 → 97.55 %.

Re-scored report dirs (complete: `results.json`, `summary.md`, documents copied unchanged,
`failures.md` regenerated): `bench/reports/r111-a-p112`, `bench/reports/r111-b-p112`
(`pkg112-work/scripts/rescore_baselines.py`). The originals `r111-a` / `r111-b` are kept as
scored. Blind splits, measured in the PKG-112 copy by `ro` replay (aggregates only, not stored
here): test overall 4 803 → 4 817 (heading 220 → 226, in_section 341 → 349), gen 6 033 → 6 081
(heading 277 → 300, in_section 431 → 456). Milestone 3's blind runs (`m3-*-r111`) and fold C
(`r107-c`) are not yet re-scored.

Known edge (reviewer nit, 2026-11-21; architect to decide): the strip replaces the old comparison
instead of adding to it, so a few pairs equal before are unequal now (`"Trust."` vs `"Trust．"`
full-width, `"Trust..."` vs `"Trust…"`, `"1. ."` vs `"."`), and `"."` now equals `""`. Measured
pass → fail on all four splits: 0.

## 17. Inline-math track (PKG-20261122-116, amendments 10a / 10b, accepted under item 22 on 2026-11-22) — unscored

**What it is.** With `inline_math.source: proposal`, the pipeline takes LaTeX for inline math
ranges of paragraphs, captions and footnotes from cached page transcripts of an OCR model.
The model is Chandra OCR 2, `datalab-to/chandra-ocr-2` @ `af93b47dba1b`, chosen by the PKG-118 rule.
A string is taken only when it passes the text-layer guard:
- it is anchored by K = 2 word-bearing text-layer tokens on each side;
- it has the same letters, digits and table signs as its range (PKG-118 D1′–D4′ with the 10a-1
  corrections V1–V3);
- the 10b strict rules S0–S5 hold: shape, charset, a closed command allowlist, numbers with
  their `.` / `,` / `%`, negation strokes, and order where the string is linear.

`Block.text` never changes; the string is stored in `InlineAnn.latex`, with attribution in
`pipeline.inline_math`. The default is `off` until PKG-127 and **on** since then (default
`5f9090104a7c`: `source: proposal`, `proposal_model: chandra-2`, proposals in `cache/proposals`;
a PDF without proposals parses as before).

**The track** is a script (`pkg118-work` / `pkg116-work/scripts/inline_track.py`), not the
scorer. It changes no gold, test or scored type.
- Gold: the `alttext` of the LaTeXML inline `math` elements of each paper, outside the
  bibliography, stratum `flow`.
- "nt": formulas with ≥ 2 LaTeX tokens, on both sides.
- Matching: one-to-one per PDF, lenient `latex_sim` ≥ 0.70, strict = equal tokens.
- Bars (fixed before the count, PKG-115 D7 / PKG-118 D7′): the pipeline's precision must be ≥
  the model's raw precision, and its recall ≥ 0.70 × the model's raw recall, on each fold and
  pooled, and ≥ 20 of 38 pairs must carry an overlay.

| fold | gold nt | model raw: precision / recall | pipeline: predicted nt, matched | pipeline: precision / recall | bars |
|---|---:|---|---|---|---|
| A (`q116-inline-math`) | 1 918 | 66.2 / 52.2 | 1 156, 782 | **67.6 / 40.8** | ≥ 66.2 / ≥ 36.5 |
| B (`q116-inline-math-b`) | 3 991 | 71.2 / 51.3 | 2 271, 1 649 | **72.6 / 41.3** | ≥ 71.2 / ≥ 35.9 |
| pooled | 5 909 | 69.5 / 51.6 | 3 427, 2 431 | **70.9 / 41.1** | ≥ 69.5 / ≥ 36.1 |

- Strings stored: A 1 547, B 2 828; 38 / 38 pairs carry one.
- Reject classes, items A 2 014 / B 3 623:

| class | A | B |
|---|---:|---|
| context | 333 | 625 |
| cross_block | 44 | 19 |
| empty | 9 | 11 |
| brackets | 4 | 6 |
| unverifiable | 6 | 4 |
| skeleton | 50 | 99 |
| ops | 21 | 22 |
| strict rules | 0 | 1 (`number`) |
| ann_conflict | 0 | 8 |

- Scored types: 0 flips (10 756 / 9 689), because every existing field is unchanged (item 22 (a)–(b)).

**Restated on the default `29bbcc6ec4bf`** (PKG-127 phase 1, after the PKG-126 column-check flip;
guard as frozen by `strict3.lock`; `ro` replays `q127-inline-math` / `-b` / `-c`; verdict:
**held**). Same bars, same raw rows (census118 reproduced):

| fold | pipeline: predicted nt, matched | pipeline: precision / recall | bars |
|---|---|---|---|
| A (`q127-inline-math`) | 1 156, 782 | **67.6 / 40.8** | ≥ 66.2 / ≥ 36.5 |
| B (`q127-inline-math-b`) | 2 275, 1 651 | **72.6 / 41.4** | ≥ 71.2 / ≥ 35.9 |
| pooled | 3 431, 2 433 | **70.9 / 41.2** | ≥ 69.5 / ≥ 36.1 |
| C (`q127-inline-math-c`, blind, recorded only) | 1 771, 1 109 | 62.6 / 38.3 | — |

- Strings stored: A 1 547, B 2 837, C 2 178 (before: 1 547 / 2 828 / 2 175). Against
  `q125b-inline-math` / `-b`, 0 fold A pairs and 3 fold B pairs differ in their accepted set
  (9 strings added, none lost); the column check changes blocks, not the text layer.
- Scored types: 0 flips, 0 sub-check flips (10 756 / 9 799 against `r126-a` / `-b`); every
  `Block.text` identical; 0 verify errors. Fold C: every type +0 against `r126-c` (6 244 / 6 489),
  0 crashed pairs, 0 verify errors.

**Fold C** (`q116-inline-math-c`, blind, aggregates only, recorded and never a bar):
- every scored type +0 against `r107-c-p112` (6 227 / 6 489), 0 crashed pairs, 0 verify errors;
- 12 / 12 pairs and 184 / 184 pages with a proposal; 3 220 items, 2 175 strings stored (12 / 12 pairs);
- rejects: context 776, cross_block 18, empty 13, brackets 11, unverifiable 4, skeleton 169,
  ops 38, charset 4, command 1, number 9, ann_conflict 2;
- track, nt-both: gold 2 892, predicted 1 768, matched 1 109 lenient (precision 62.7 %, recall
  38.3 %) and 651 strict.

**What it does not measure.**
- Gold is the author's source with macros, so recall has a ceiling below 100 %.
- Strings on algorithm, caption, footnote, heading and reference blocks are stored and checked
  but not printed in the Markdown. On the folds, 102 of 4 375 stored strings appear in no `$…$`
  span of the Markdown.
- Display equations and table cells are out of scope.

**Limits of the guard** (amendment 10b-4; accepted, not checked):
- Which glyph is a subscript, superscript or numerator is the model's reading. `x2` in the text
  layer fits `x^2` and `x_2`; `−103` fits `10^{-3}`; `12` fits `1^2`. These are accepted by
  design: this reading is what the LaTeX is taken for.
- Order of letters and signs is not checked in a string with `_`, `^` or a 2-D command
  (`\frac`, …); only digits and, since PKG-125 C3, per-cent signs are ordered there.
- Signs outside the ops table (`/`, `!`, `≪`, the kind of a bracket) are not compared (`¬` is
  counted since PKG-125 C4, but not positioned: `¬p q` against `p \neg q` is accepted, as for
  the strokes of S4).
- Font commands are not compared (`\mathbf` against `\mathcal`); letter case is.
- A command directly followed by `\,` / `\;` / `\!` and a letter is always rejected (tokenizer
  joins them); recall cost counted in PKG-125b, fix deferred.
- A prime before a subscript and then `^` or another prime (`x'_i^2`, `x'_i'`), and a prime as
  the operand of `^` / `_` (`x^'`, `x_'`), are accepted although TeX reads them as a double
  superscript (C14 records nothing for a prime before any `^`); 0 of the stored strings has the
  shape, and it can break one `$…$` span at worst, never show a wrong letter or digit
  (PKG-125d delta review; architect: limit, no rule, `strict5.lock` stands).

Residual cases of the delta review, **closed by PKG-125** (reject-only rules C1–C5, each
reporting an existing class; 0 of the 4 375 fold strings contains any of them, and the folds
A / B replays `q125-inline-math` / `-b` are document-identical to `q116-inline-math` / `-b`):
- `\phantom` / `\vphantom` hide a counted letter. C1 (`command`): `\phantom`, `\hphantom` and
  `\vphantom` are removed from the command allowlist.
- Backslash-space before `%`. C2 (`shape`): reading the raw string left to right, a backslash
  takes the next character with it; the string is refused when a backslash takes a white-space
  character or a `%` occurs that no backslash took.
- `%` not tied to a number, and the non-ASCII per-cent signs `‰` `％` `٪`. C3 (`number`): the
  per-cent signs join the ordered digit sequence (text layer: every `%` after NFKD; LaTeX: every
  `\%`); a LaTeX item that folds to `%` and is not `\%` is refused; `‰`, `‱` or `٪` anywhere
  is refused. `%` is thereby tied to a number only by its order against the digits
  (`1 % 2` against `1\%2` is accepted).
- `\neg` / `\lnot` / `¬` are not a negation. C4 (`negation`): the number of `¬` in the text
  layer must equal the number of `\neg`, `\lnot` and `¬` tokens in the LaTeX.
- A backtick in a string. C5 (`shape`): a string with a backtick is refused by the guard, and the
  renderer does not print it as LaTeX.

Three further cases of the PKG-125 delta review, **closed by PKG-125b** (reject-only rules
C6–C8, each reporting an existing class; tokenizer and tables unchanged; lists frozen again by
`strict3.lock`; on folds A / B no item changes its class, and no item matches C8):
- C6 (`negation`): a LaTeX string containing the full-width not sign `￢` (U+FFE2) is refused,
  because it folds to `¬` on the text side only.
- C7 (`shape`, then `command`): a backslash that takes a backslash in the raw scan of C2 is
  refused, and so is a lone `\` token, which the drop rule leaves from `x\\,`.
- C8 (`command`): a command name directly followed by one or more of `\,` `\;` `\!` and then
  a letter is refused, because the tokenizer would join them (`\ne\,g` is read as `\neg`).

Ill-formed LaTeX of the full-diff review (finding 3), **closed by PKG-125c** (reject-only rules
C9–C11, all `shape`; tokenizer and tables unchanged; lists frozen again by `strict4.lock`; the
folds A / B replays `q125c-a` / `-b` are document-identical to `r127-a` / `-b`, and none of the
4 384 stored strings matches a rule):
- C9: an `&`, `#` or `~` that no backslash took in the raw scan of C2 is refused, and the
  renderer does not print such a string as LaTeX (`\&`, `\#` stay).
- C10: a `^` or `_` token whose next token is missing or is `^`, `_` or `}` is refused
  (`x^^2`, `x__2`, `x^2^`).
- C11: a second `^` or `_` on one base (a `{…}` group is one atom; any atom that is neither a
  script operator nor its operand starts a new base) is refused (`x^2^3`, `x^a_b^c`), while a
  leading script with an empty base (`^{2}`) stays accepted.

Three shapes that C11 left open (PKG-125c delta review, cases 1–3), **closed by PKG-125d**
(reject-only rules C12–C14, all `shape`; tokenizer and tables unchanged; lists frozen again by
`strict5.lock`; the folds A / B replays `q125d-a` / `-b` are document-identical to `r127-a` /
`-b`, and none of the 4 384 stored strings matches a rule):
- C12: C11 is also applied to the tokens inside every balanced `{…}` group, at every depth,
  operands and command arguments included (`{x^2^3}`, `e^{x^2^3}`, `\frac{x^2^3}{y}`).
- C13: when the operand of `^` / `_` is a command, the operand is that command plus every
  balanced group that follows it directly (`x^\mathrm{T}^2`, `x^\frac{2}{3}^4`, `x^\alpha ^2`).
- C14: a prime `'` does not start a new base and takes no operand; it is refused when `^` was
  already seen on its base (`x^2'`, `x'^2'`; `x'^2`, `x''`, `x_i'` stay accepted).
- Accepted over-rejection (no arity table): `x^\alpha {y}^2` is legal TeX but is refused by
  C13, because the command operand takes the group that follows it.
- Renderer and guard share one predicate, `inline_skeleton.shape_fails` (the whole S0
  condition): `latex_renderable` refuses every string S0 refuses, plus an unbalanced brace, so a
  forced `3\ %` or `x^2^3` is not printed between `$` (the range stays plain text).

PKG-125b case 3 recall side (`2\pi\,r`): R-count 0 / 0, closed.

Cost accepted by 10b: `ℏω` against `\hbar\omega`, `1,000` against `1000`, and `E21` against
`E_1^2` are not taken (1 string on fold B).

**External re-check (phase X, olmOCR-Bench, the four subsets of §14; aggregates only, never a bar).**

Method:
- The stage was applied (`python -m paperparse_ext.proposer.apply`) to the 1 167 stored PKG-108
  documents, with the chandra-2 transcripts of the 1 207 PDFs as proposals. There was no parse
  and no LLM.
- 617 documents carry LaTeX; 15 269 strings are stored.
- Exported with the PKG-108 exporter. It was changed in three points and nothing else:
  - it drops the credit line;
  - it imports the main renderer;
  - it switches off the PKG-119 fence, so that amendment 9b (no HTML comment) holds.
- Without proposals, this exporter reproduces PKG-108's 1 207 files byte for byte.
- Two scorer calls, in the order of §14, under `strace` (AF_UNIX connects only).

| subset | call 1 (all PDFs), PKG-108 → with inline LaTeX | call 2 (text-layer PDFs), PKG-108 → with inline LaTeX |
|---|---|---|
| arxiv_math | 19.4 % (568) → **63.9 % (1 870 / 2 927)** | 19.4 % → **63.9 %** |
| table_tests | 75.5 % (770) → 75.5 % (770 / 1 020) | 82.2 % → 82.2 % |
| multi_column | 58.6 % (518) → **57.6 % (509 / 884)** | 61.6 % → 60.5 % (509 / 841) |
| headers_footers | 93.1 % (701) → 93.1 % (701 / 753) | 92.7 % → 92.7 % |
| mean of the 4 scored subsets | 61.6 % → **72.5 %** (95 % CI 71.3–73.7) | 64.0 % → **74.8 %** (73.6–76.0) |

The phase X figures (72.5 / 74.8) were measured before C1–C14. Re-applied with C1–C5 (PKG-125,
integers only, no scorer call), the stage stores the same 15 269 strings (the 1 207 output files
are byte-identical).

**What phase X measured** (checkpoint 10b ruling 4): with the exporter's two differences (no
credit line, PKG-119 fence off), the figures 72.5 / 74.8 measure the inline LaTeX only, not the
shipping Markdown.

**The `multi_column` −9: accepted, unexplained, not read per test** (checkpoint 10b ruling 4):
an aggregate-only set and never a bar; no package follows from that number. A plausible
mechanism, stated without a count, is that its text tests compare plain text, and a `$…$` span
replaces the text-layer glyphs of its range.

## 18. Column check + contiguous continuation (PKG-87 + PKG-123, accepted as one change; defaults since PKG-126, 2026-11-22)

**What changed.** Two keys, accepted together and flipped together by PKG-126 (default
`897c2b9e5eae` → `29bbcc6ec4bf`; DESIGN §6.1a and §9a):
- `layout.column_check: vlm` (PKG-87): a size-agnostic gutter search proposes column regions
  inside pieces the rule zoning leaves single-column, and the model answers `columns` / `across`
  per region from the page image; only regions answered `columns` are re-zoned.
- `cont_interposed: outside` (PKG-123, amendment a): a block of role `other` ordered between the
  two halves of a VLM continuation link is moved, page-locally, out of the paragraph.

Runs: `q123-contig-87` / `-b` (both keys; fold B live, fold A `ro` replay) against
`r111-a-p112` / `r111-b-p112`; fold C `q123-contig-87-c` against `r107-c-p112`. Restated as
defaults by `r126-a` / `-b` / `-c` (documents identical to `q123-contig-87` / `-b`; fold C every
type +0). Details: TUNING §7 ledger rows `q123-contig*` and `r126-*`.

| fold B (`dev2`, 18 papers) type | n | `r111-b-p112` | `q123-contig-87-b` | Δ |
|---|---:|---:|---:|---|
| reference | 452 | 425 | 451 | +26 (+5.75 pp) |
| citation | 611 | 559 | 581 | +22 (+3.60 pp) |
| text_present | 2 993 | 2 942 | 2 978 | +36 (+1.20 pp) |
| order | 2 556 | 2 507 | 2 528 | +21 (+0.82 pp) |
| in_section | 720 | 661 | 664 | +3 (+0.42 pp) |
| heading | 511 | 502 | 503 | +1 (+0.20 pp) |
| ref_count | 17 | 15 | 16 | +1 (+5.88 pp) |
| **overall** | 10 032 | 9 689 | **9 799** | **+110 (+1.10 pp)** |

- Fold A (`dev`): 10 756 / 11 026 → 10 756, 0 flips.
- Fold B f→p per paper: srinivasan 49, haberle 23, zarate 22, ye 10, dospolova 4, zhang 2;
  p→f 0. Regions answered `columns` on 7 papers (A 1, B 6), 0 p→f.
- `cont_interposed` alone (`q123-contig-b`): B 9 689 → 9 693 (f→p 4, one paper), A +0; with the
  column check it adds B +6 over `q87-column-check-b` (9 793 → 9 799), 0 p→f. Moves: A 0, B 4
  (3 `after`, 1 `before`), C 1; `cont_interposed_kept` 0.
- **Fold C** (`shadow`, blind, aggregates only; `c_delta r107-c-p112 → q123-contig-87-c`):
  reference +6 (+1.95 pp), text_present +5, order +4, citation +1, ref_count +1; overall
  6 227 → 6 244 / 6 489 (+0.26 pp); crashed 0 → 0, verify errors 0 → 0; `fold C: ok`.
- Verdict (PKG-123 phase A): D1 companion (the key alone), D2 accepted (the pair on folds A and
  B), D3 fold C ok. Counts as one accepted change for item 7.

## 19. Measurement change PKG-139: single-cell table rows, reference marks, dotted caption labels (PKG-20261123-139, 2026-11-23)

Measurement change, scorer only (`bench/score.py`, helpers in `bench/tablegrid.py`); test
generation, the gold and every stored test file are unchanged, and `tablegrid.neighbour` /
`build_grid` keep their behaviour (test generation uses them). Each rule only adds ways to pass.
Each sits behind a module-level switch in `score.py` (`SINGLE_CELL_ROWS`, `STRIP_REF_MARK`,
`DOTTED_CAPTION_LABELS`; all on; set only by tests and attribution scripts).

**M1 — single-cell rows** (user ruling M1 (a), checkpoint 13). On a predicted table whose grid has
at least 2 columns, row `r` is a *single-cell row* when exactly one non-empty cell starts in it,
that cell has `c == 0` and `rs == 1`, and no other non-empty cell covers a position of row `r`.
A lone value in a later column is not one: its column stays scored.
- `up` / `down` of a cell that is not in a single-cell row walk row by row from the cell's edge as
  `neighbour` does. A single-cell row never stops the walk; its text is noted whether or not it
  covers the cell's columns. The first other row with a non-empty cell over the cell's columns
  stops it (lowest column index). The sub-check holds when the expected text lenient-equals the
  stopping cell's text or any noted text.
- `up` / `down` of the cell of a single-cell row hold by `neighbour` with the cell as stored or
  taken at full width (`c = 0`, `cs = n_cols`).
- `top_heading`: the cell of every single-cell row with `r < header_rows` or `is_header` counts
  for every column.
- `left`, `right`, `left_heading`, `cell` and `table_shape` are unchanged.

**M3 — reference marks.** An expected `cell` or relation text of a `table_cell` test matches a
predicted text that lenient-equals it as stored or with its U+FFFA marks (the cross-reference /
URL mark of the gold strings) removed; the stripped form is not used when it is empty or white
space only (PKG-139 phase D: so a predicted text holding the mark still matches, and a
marks-only expectation never matches an empty cell). Test generation drops the mark everywhere
else; table cells were missed (generator fix at the next regeneration).

**M4 — dotted caption labels.** `_caption_starts` tries today's label pattern first and, if that
does not give a match, the same pattern with a dotted label id `[0-9a-z]+(?:\.[0-9]+)+`
(`Figure B.2.`, `Table A.1:`). Nothing that matched before changes (`Figure 3. 2D …` as before).

**Evidence.** PKG-134b: the column extent of a table row that holds one left-hand cell is not a
printed fact — rows that look the same are full width, 5 of 13 columns or one column in the gold,
depending on how the source was written (`geometry separates widen from keep: partly (italic:
83.3 % / 42.9 %)`), so no parse can be held to it.

**Restatement** (`ro` replays, offline transport, 0 misses, 0 attempts; open-fold documents
identical to the run restated apart from `config_hash` and, for the live `q128-*` runs,
`pipeline.llm_stats`; `document.md` byte-identical 20 / 20 (A) and 18 / 18 (B) per pair; every type not listed is
unchanged; f→p and p→f per test):

| split | run restated → restating | type | n | passed before → after |
|---|---|---|---:|---|
| A (`dev`) | `r127-a` → **`r139-a`** | figure | 114 | 105 → 112 |
| | | table_cell | 1 415 | 1 307 → 1 317 |
| | | **overall** | 11 026 | **10 756 → 10 773** (97.55 → 97.71 %) |
| B (`dev2`) | `r127-b` → **`r139-b`** | table_cell | 1 117 | 1 064 → 1 094 |
| | | **overall** | 10 032 | **9 799 → 9 829** (97.68 → 97.98 %) |
| C (`shadow`, blind) | `r127-c` → **`r139-c`** | table_cell | 641 | 603 → 606 |
| | | **overall** | 6 489 | **6 244 → 6 247** |
| A | `q128-caption-adjudicate` → `q128r-a` | figure | 114 | 105 → 112 |
| | | table_cell | 1 415 | 1 302 → 1 317 |
| | | overall | 11 026 | 10 810 → 10 832 |
| B | `q128-caption-adjudicate-b` → `q128r-b` | table_cell | 1 117 | 1 064 → 1 094 |
| | | overall | 10 032 | 9 807 → 9 837 |
| C | `q128-caption-adjudicate-c` → `q128r-c` | table_cell | 641 | +3 |
| | | overall | 6 489 | +3 |
| test (blind) | `m3-test-r111` → **`m3-test-r139`** | every type | 4 999 | 4 817 → 4 817 (4 803 in `m3-test-r111`, before PKG-112) |
| gen (blind) | `m3-gen-r111` → **`m3-gen-r139`** | table_cell | 440 | 401 → 402 |
| | | **overall** | 6 247 | **6 081 → 6 082** (6 033 in `m3-gen-r111`, before PKG-112) |

- p→f: 0 per test on folds A and B (all four runs); 0 on the blind runs (per type, integers);
  fold C: no type lower (`c_delta`, every type +0 apart from table_cell +3; crashed 0 → 0, verify
  errors 0 → 0; `fold C: ok`).
- Blind "before" is the PKG-139 scorer with its three switches off; on the milestone runs it
  equals the PKG-112 re-score `m3-*-p112` on every type.
- f→p per paper and rule (each switch alone gives the pass; no test needed two rules):
  - A: chen2020-simclr 17 (M1 10, M4 7); `q128r-a` adds reimers2019-sbert 5 (M1).
  - B: srinivasan 14, garg 4, zhao 3, vartziotis 3 (M1 24); zarate 6 (M3).
- Against PKG-134's lists: T4a-g 24 of 24 pass (`r139-b`, `q128r-b`), T4a-c 7 of 7 (`r139-a`,
  `q128r-a`), the 5 PKG-128 collateral tests 5 of 5 on `q128r-a`.

**Known limits, not in this change** (checkpoint 13):
- a fold A table whose gold comes from a different version of the paper than the PDF (5 tests);
- a table whose gold holds two sub-tables under one label (20 + 3 tests): the prediction lacks the
  second grid, a pipeline item, held;
- limit A (architect ruling, kept): a title the gold has at one column over an empty first column,
  predicted at full width, still fails the title's own `up` / `down`, because the cell of a
  single-cell row is accepted at its stored and at full width only; no such case is counted on any
  split;
- T1 header rows merged / split (PKG-138): no tolerance; held.

## 20. Milestone 4 (PKG-20261123-141, measured 2026-11-23)

Blind splits: aggregates only (`results.json` aggregates, `metric_means`, run counters; no document,
test id or paper id was opened). Default config `652021c1fca2` (no `--config`; recorded by both blind
runs). Best triple: fold A `r137g-a` (98.24 %, 10 832 / 11 026), fold B `r137g-b` (**18 papers**,
10 032 tests, 98.22 %, 9 853); blind runs `m4-test` (9 pairs, 126 pages, 4 999 tests) and `m4-gen`
(12 pairs, 195 pages, 6 247 tests). Previous milestone: `m3-dev-r139` / `m3-test-r139` /
`m3-gen-r139`; both sides of every comparison are on the PKG-139 scorer. Runs started by the
orchestrator (`pkg141-work/scripts/live.sh 2`, 18:50:56-19:08:46), production transport (the Qwen
llama server of the default config), cache `rw`, llm concurrency 2; all pairs `ok`, 0 crashed pairs,
0 errors, 0 verify errors, 0 context overflows.

Batch (4 accepted changes; TUNING §7): inline-math overlays `q116-inline-math` (item 22; unscored track,
no target type); column check + contiguous continuations `r126-a` (PKG-87 + PKG-123, companion, G / N / T
met; targets `order`, `text_present`, `in_section`); caption adjudication `r139f-a` (PKG-128, item 19 (a);
targets `order`, `text_present`, `in_section`); bracketed link numbers `r137g-a` (PKG-137 G, item 19 (a),
T fails on fold A; target `citation`). Measurement changes since milestone 3, not in the batch: PKG-111
(equation sub-checks), PKG-112 (title closing punctuation, re-score), PKG-139 (M1 single-cell table rows,
M3 reference marks in expected table texts, M4 dotted caption labels).

### 20.1 Overall
| run | previous (M3 restated) | now | delta |
|---|---:|---:|---:|
| dev (fold A) | 97.71 (10 773 / 11 026) | **98.24** (10 832 / 11 026) | +0.54 |
| fold B (dev2, 18 papers) | — (no milestone-3 fold B run on the PKG-139 scorer) | **98.22** (9 853 / 10 032) | |
| test | 96.36 (4 817 / 4 999) | **96.80** (4 839 / 4 999) | +0.44 |
| gen | 97.36 (6 082 / 6 247) | **97.71** (6 104 / 6 247) | +0.35 |

Gap: dev-test +1.35 -> **+1.44**, dev-gen +0.35 -> **+0.53**. `milestone-check m3-dev-r139 m3-test-r139
m3-gen-r139 r137g-a m4-test m4-gen`: **overfit: no** (dev +0.5, test +0.4, gen +0.4; no blind type with
>= 50 tests down at all).

### 20.2 Per type (pass rate %: fold A prev -> now / fold B (18 p.) now / test prev -> now / gen prev -> now; gap = dev - blind in pp)
| type | A | B (18 p.) | test | gen | n test / gen | gap test prev -> now (chg) | gap gen prev -> now (chg) |
|---|---|---:|---|---|---|---|---|
| citation | 94.66 -> **95.34** | 97.71 | 91.49 -> **94.95** | 95.85 -> 95.85 | 376 / 482 | +3.17 -> +0.39 (-2.78) | -1.19 -> -0.51 (+0.68) |
| equation | 98.88 -> 98.88 | 97.41 | 82.00 -> **84.00** | 97.96 -> 97.96 | 50 / 98 | +16.88 -> +14.88 (-2.00) | +0.92 -> +0.92 (0.00) |
| figure | 98.25 -> 98.25 | 99.03 | 96.97 -> 96.97 | 100 -> 100 | 66 / 62 | +1.28 -> +1.28 (0.00) | -1.75 -> -1.75 (0.00) |
| footnote | 100 -> 100 | 90.00 | 62.50 -> 62.50 | 100 -> 100 | 24 / 43 | n < 50 | n < 50 |
| heading | 98.93 -> 98.93 | 98.43 | 97.41 -> 97.41 | 99.67 -> 99.67 | 232 / 301 | +1.52 -> +1.52 (0.00) | -0.73 -> -0.73 (0.00) |
| in_section | 98.12 -> **99.00** | 92.22 | 96.94 -> **97.22** | 95.00 -> 95.00 | 360 / 480 | +1.18 -> +1.78 (+0.60) | +3.12 -> +4.00 (+0.88) |
| order | 98.67 -> **99.46** | 99.14 | 97.34 -> **97.66** | 97.70 -> **98.35** | 1 280 / 1 698 | +1.32 -> +1.80 (+0.48) | +0.96 -> +1.11 (+0.14) |
| reference | 100 -> 100 | 99.78 | 100 -> 100 | 100 -> 100 | 413 / 388 | 0.00 -> 0.00 | 0.00 -> 0.00 |
| region_not_flow | 100 -> 100 | 100 | 100 -> 100 | 100 -> 100 | 115 / 167 | 0.00 | 0.00 |
| table_cell | 93.07 -> 93.07 | 97.94 | 92.26 -> 92.26 | 91.36 -> 91.36 | 594 / 440 | +0.82 -> +0.82 (0.00) | +1.71 -> +1.71 (0.00) |
| table_shape | 89.60 -> 89.60 | 92.00 | 81.13 -> 81.13 | 80.00 -> 80.00 | 53 / 40 | +8.47 -> +8.47 (0.00) | n < 50 on gen (+9.60) |
| text_present | 99.02 -> **99.80** | 99.57 | 98.68 -> **98.90** | 98.33 -> **98.92** | 1 364 / 1 854 | +0.34 -> +0.90 (+0.56) | +0.69 -> +0.88 (+0.19) |
| url | 97.08 -> 97.08 | 88.14 | 100 -> 100 | 100 -> 100 | 25 / 142 | n < 50 | -2.92 -> -2.92 (0.00) |
| ref_count | 94.74 -> 94.74 | 94.12 | 77.78 -> 77.78 | 100 -> 100 | 9 / 12 | n < 50 | n < 50 |
| metadata_authors / email / title, text_absent | 100 | 86.67 / 100 / 100 / 92.59 | unchanged, n < 50 each | unchanged | | | |

Blind pass changes (per-type integers): test citation 344 -> 357, order 1 246 -> 1 250, text_present
1 346 -> 1 349, in_section 349 -> 350, equation 41 -> 42; gen order 1 659 -> 1 670, text_present
1 823 -> 1 834. Every other blind type row is identical to milestone 3. No blind type fell.

### 20.3 `gap-widened` (item 8) and item-12 lines
**`gap-widened`: none.** No type with >= 50 tests on a blind split grew its gap by more than 2.0 pp
(largest growth +0.88 pp, gen `in_section`, because fold A rose by 0.88 and gen stayed); no batch
target type fell on a blind split. **`overfit`: no.**

Batch target types, blind rate previous -> now:

| target type | changes of the batch targeting it | test prev -> now | gen prev -> now |
|---|---|---|---|
| order | column check pair; caption adjudication | 97.34 -> 97.66 (1 246 -> 1 250 / 1 280) | 97.70 -> 98.35 (1 659 -> 1 670 / 1 698) |
| text_present | column check pair; caption adjudication | 98.68 -> 98.90 (1 346 -> 1 349 / 1 364) | 98.33 -> 98.92 (1 823 -> 1 834 / 1 854) |
| in_section | column check pair; caption adjudication | 96.94 -> 97.22 (349 -> 350 / 360) | 95.00 -> 95.00 (456 / 480) |
| citation | bracketed link numbers | 91.49 -> 94.95 (344 -> 357 / 376) | 95.85 -> 95.85 (462 / 482) |

Item-12 lines (changes accepted without transfer: both item 19 (a); the column check pair carries
G / N / T met and needs none):

| change (ledger flag) | target type | test prev -> now | gen prev -> now | verdict |
|---|---|---|---|---|
| caption adjudication `r139f-a` (item 19 (a)) | order | 97.34 -> 97.66 | 97.70 -> 98.35 | did not fall |
| caption adjudication `r139f-a` (item 19 (a)) | text_present | 98.68 -> 98.90 | 98.33 -> 98.92 | did not fall |
| caption adjudication `r139f-a` (item 19 (a)) | in_section | 96.94 -> 97.22 | 95.00 -> 95.00 | did not fall |
| bracketed link numbers `r137g-a` (item 19 (a), T fails) | citation | 91.49 -> 94.95 | 95.85 -> 95.85 | did not fall |

The blind figures are per batch: the shared target types (`order`, `text_present`, `in_section`)
cannot be split between the column check pair and caption adjudication from aggregates.

### 20.4 Sub-checks (rate %: previous -> now on test and gen; fold A and fold B (18 papers), best triple now)
| sub-check | test | gen | A | B (18 p.) |
|---|---|---|---:|---:|
| heading found (= `level.n` / type n) | 97.4 -> 97.4 (226 / 232) | 99.7 -> 99.7 (300 / 301) | 98.9 | 98.4 |
| heading level | 71.2 -> 71.2 (161 / 226) | 67.3 -> 67.3 (202 / 300) | 91.4 | 86.5 |
| heading depth | 100 -> 100 (226 / 226) | 99.3 -> 99.3 (298 / 300) | 96.3 | 90.1 |
| heading number | 99.3 -> 99.3 (146 / 147) | 97.9 -> 97.9 (189 / 193) | 99.2 | 98.6 |
| heading parent | 97.9 -> 97.9 (142 / 145) | 90.8 -> 90.8 (177 / 195) | 95.3 | 92.6 |
| in_section text_found | 98.9 -> **99.2** (356 -> 357 / 360) | 97.9 -> **98.8** (470 -> 474 / 480) | 99.8 | 99.9 |
| table_cell cell | 96.8 -> 96.8 (575 / 594) | 95.9 -> 95.9 (422 / 440) | 97.6 | 99.7 |
| table_shape n_cols | 96.2 -> 96.2 (51 / 53) | 87.5 -> 87.5 (35 / 40) | 95.2 | 97.0 |
| table_shape n_rows | 83.0 -> 83.0 (44 / 53) | 90.0 -> 90.0 (36 / 40) | 89.6 | 93.0 |
| citation refs | 93.7 -> **97.0** (344 / 367 -> 357 / 368) | 97.3 -> 97.3 (462 / 475) | 96.2 | 98.4 |
| reference index | 87.4 -> 87.4 (354 / 405) | 95.9 -> 95.9 (370 / 386) | 100 | 73.2 |

**`reference.index` (true / false / not evaluated; reference tests: fold A 739, fold B 452, test 413, gen 388),
previous -> now:** fold A 736 / 0 / 3 -> 736 / 0 / 3 (`m3-dev-r139` -> `r137g-a`); fold B 274 / 144 / 34 ->
325 / 119 / 8 (`r111-b-p112`, the milestone-3 behaviour on fold B, -> `r137g-b`; PKG-139 does not touch
`reference`); test 354 / 51 / 8 -> 354 / 51 / 8; gen 370 / 16 / 2 -> 370 / 16 / 2.

**Table lines**, test / gen, previous -> now: `table_cell` test 92.3 -> 92.3 (548 / 594), gen 91.4 -> 91.4
(402 / 440); sub-check `cell` test 96.8 -> 96.8, gen 95.9 -> 95.9; failing `table_cell` tests with `cell`
false test 19 / 46 = 41.3 % -> same, gen 18 / 38 = 47.4 % -> same; `table_shape` `n_rows` test 83.0, gen
90.0, `n_cols` test 96.2, gen 87.5, all unchanged.

### 20.5 Blind failing tests by group
| group | test prev -> now | share of test failures now | gen prev -> now | share of gen failures now |
|---|---|---:|---|---:|
| heading + in_section | 17 -> 16 | 10.0 % | 25 -> 25 | 17.5 % |
| table_cell + table_shape | 56 -> 56 | 35.0 % | 46 -> 46 | 32.2 % |
| citation | 32 -> 19 | 11.9 % | 20 -> 20 | 14.0 % |
| equation | 9 -> 8 | 5.0 % | 2 -> 2 | 1.4 % |
| order + text_present | 52 -> 45 | 28.1 % | 70 -> 48 | 33.6 % |
| rest | 16 -> 16 | 10.0 % | 2 -> 2 | 1.4 % |
| total | 182 -> 160 | | 165 -> 143 | |

### 20.6 Explicit lines
- (a) Blind `equation`: test 82.0 -> **84.0 %** (41 -> 42 / 50), gen 98.0 -> **98.0 %** (96 / 98).
- (b) `metric_means.equation_latex_sim`: test 0.633 -> **0.641**, gen 0.746 -> **0.746**.
- (c) `heading` found-rate: test 97.4 -> **97.4 %** (226 / 232), gen 99.7 -> **99.7 %** (300 / 301).

### 20.7 Blind diagnostic counts (protocol item 15; stages `tables` and `equations` only; integers, previous -> now)
Produced by `pkg141-work/scripts/diag141.py` (copy of `pkg109-work/scripts/diag_counts.py`): blind runs keep
no `document.json`, so the script replays each split `ro` on the offline transport and sums the
diagnostics in memory. Now: default config + offline (`p141-now-replay-*`, run hash `836a8046abc9`);
previous: `bench/configs/m3-defaults.yaml` + offline (`p141-prev-replay-*`, `d861caea3d34`). All four
replays: 0 attempts, 0 errors, all pairs ok, aggregates identical to `m4-test` / `m4-gen` /
`m3-test-r139` / `m3-gen-r139`. No message, page, paper or per-pair figure was read or printed.

| code | test | gen |
|---|---|---|
| tables: `table_missing` | 9 -> **2** | 1 -> 1 |
| tables: `table_inconsistent` | 14 -> 14 | 5 -> 5 |
| tables: `table_invalid` | 4 -> 4 | 1 -> 1 |
| tables: `table_requery` | 4 -> 4 | 1 -> 1 |
| tables: `table_unverified` | 4 -> 4 | 5 -> 5 |
| tables: `tables_truncation_retry` | 3 -> 3 | 1 -> 1 |
| tables: `table_grid_width_retry` | 1 -> 1 | 0 -> 0 |
| equations: `equation_unvalidated` | 11 -> 11 | 51 -> 51 |
| equations: `equation_rows_cross_page` | 5 -> **4** | 1 -> 1 |
| equations: `equation_latex_failed` | 0 -> 0 | 4 -> 4 |

Reading (integers only, no change is made on them): `table_missing` fell by 7 on test while every
`table_cell` / `table_shape` pass count on test is unchanged (548 / 594, 43 / 53).

### 20.8 Inline math on the blind splits
No proposals exist for `test` / `gen` papers, so the inline-math stage adds no overlay there. Documents
carrying `inline_math_no_proposal`: test **9** (of 9 documents), gen **12** (of 12). The inline-math track is unscored and is not measured by
this milestone.

### 20.9 Remaining failures on the open folds (top three types by failing tests)
- Fold A `r137g-a` (194 failing): table_cell 98, citation 41, order 15.
- Fold B `r137g-b`, 18 papers (179 failing): in_section 56, table_cell 23, order 22.

### 20.10 Blind cost (rw on a warm cache; only requests whose key changed were sent)
| run | pairs / pages | wall s total | wall s / PDF | wall s / page | LLM calls / page | cached calls | attempts (failed) | prompt / completion tokens | LLM s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| m4-test | 9 / 126 | 683 | 76 | 5.4 | 3.96 | 475 of 499 | 27 (3) | 117 207 / 47 939 | 707 |
| m4-gen | 12 / 195 | 386 | 32 | 2.0 | 4.06 | 769 of 791 | 26 (4) | 116 727 / 24 419 | 475 |

Live attempts by stage, test / gen (failed in brackets): `page_layout` 5 / 5 (0 / 1), `second_pass` 3 / 6,
`column_check` 5 / 6 (new stage; every column-check call was live), `tables` 5 (3) / 1 (1), `tables_verify`
4 / 0, `references_split` 2 / 4, `insights` 3 / 2, `equations` 0 / 2 (2); `runin_head`, `references`,
`metadata`, `citations` 0 / 0. Most requests were cache hits (95 % / 97 % of calls; every `column_check` call was live); the
package had expected a cold run "from the
segmenter on" and several hours, the runs took 11 and 6 minutes.
No `expected-live.json` existed for this package (no dry run), so the live attempts are listed, not
compared with an expectation.

### 20.11 Stopping rule of roadmap v2 section 5
| clause | value | status |
|---|---|---|
| 1 plateau: last two quality packages each < 0.3 pp on both folds | PKG-128 (re-verdict, PKG-139 phase V): A +0.54, B +0.08; PKG-137 G: A 0.00, B +0.16 | not met (PKG-128 A +0.54) |
| 2 dev-test <= 3.0 | +1.44 | met |
| 2 dev-gen <= 3.0 | +0.53 | met |
| 2 no type >= 50 blind tests with gap > 6 pp | equation 14.88 (test, n 50), table_shape 8.47 (test, n 53) | not met |
| 2 fold B within 3 pp of fold A | 98.24 - 98.22 = 0.02 | met |
| 2 not overfit | overfit: no | met |
| 2 not gap-widened | none marked | met |

Floors on fold A (`r137g-a`):

| type | now | floor | missing tests | status |
|---|---:|---:|---:|---|
| overall | 98.24 | 97 | 0 | met |
| heading | 98.93 | 93 | 0 | met |
| in_section | 99.00 | 95 | 0 | met |
| table_cell | 93.07 | 92 | 0 | met |
| table_shape | 89.60 (112 / 125) | 92 | **3** | not met |
| citation | 95.34 | 90 | 0 | met |
| equation | 98.88 | 85 | 0 | met |
| figure | 98.25 | 96 | 0 | met |
| footnote | 100 | 98 | 0 | met |
| reference | 100 | 99 | 0 | met |
| order | 99.46 | 98.5 | 0 | met |
| text_present | 99.80 | 99 | 0 | met |
| metadata (authors / email / title) | 100 / 100 / 100 | 100 | 0 | met |
| zero verification errors | 0 | 0 | 0 | met |
| table_cells_grounded_rate | 0.990 | 0.99 | - | met at the reported precision (borderline, as at M2 / M3) |

Clause 3 is not met on one type (table_shape, 3 tests). The rule does not trigger a stop (clause 1 not
met; clause 2 type-gap line not met).
