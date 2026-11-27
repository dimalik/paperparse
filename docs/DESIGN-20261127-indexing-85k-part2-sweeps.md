# paperparse — Design, part 2: every tunable is a measured sweep (85k index)

Date: 2026-11-27. Author: architect. Status: proposed; nothing built or run. Continues
`DESIGN-20261127-indexing-85k.md` (cited **[D85]**) as its §15; written as a second file because
the architect has no edit tool. Where a fixed value in [D85] (RRF k = 60, header weight 2×,
400-token passages, pool 50, `HNSW32`, …) meets a sweep below, **the value in [D85] is the
default arm of that sweep, not a decision.** Package: `PKG-20261127-186-sweep-runner`; knob
hooks for the other packages are in `PKG-20261127-ADDENDUM-decisions.md`.

User direction (2026-11-27): "deep benchmarks for every decision … everything should be data
driven." All gains quoted anywhere are estimates; these sweeps are the measurement.

*[est.]* marks estimates. GPU-hours are for the 5 000-paper pilot on H100s.

---

## 15.1 Protocol (the same for every sweep)

1. **Written before the run.** Each sweep is one entry in `configs/sweeps-85k.json`: parameter
   grid, default arm, query sets, primary metric, secondary metric, minimum gain, tie-break
   order. The file is committed and tagged before visit 1; its sha256 is printed in every sweep
   report. A sweep that is not in the file is not a result.
2. **Tuning split and held-out split.** Every wider query set is split once, seed 20261127,
   50 / 50, stratified by set and query type, **by source paper** (all queries drawn from one
   paper fall on the same side). The core gold G150 is **held-out only**: nothing is ever tuned
   on it. QS-U, when it arrives, is held-out only.
3. **Selection on the tuning split.** The best arm by the primary metric is compared with the
   default arm by paired bootstrap (2 000 resamples, fixed seed, 95 % interval). It replaces the
   default only if the gain ≥ the sweep's minimum **and** the interval excludes 0.
4. **Tie-break inside the interval:** among arms whose interval against the best arm includes 0,
   the first in the sweep's declared simpler-or-cheaper order wins (smaller, faster, fewer
   parts, default first).
5. **Confirmation on held-out.** The selected arm is then scored once on the held-out split
   (and on G150). It is adopted when the held-out gain has the same sign and is at least half
   the tuning gain; otherwise the default stays and the report says "not confirmed".
   **Final numbers in every report are held-out numbers only**; tuning numbers appear in a
   separate, labelled table.
6. **Order and coupling.** Sweeps run in the order of §15.2 (coordinate-wise): each uses the
   arms already selected by earlier sweeps. Three pairs are swept jointly because they
   interact: embedder × dimension × precision; BM25-vs-dense weight × fusion form; rerank
   model × rerank pool. After the last sweep the first-stage sweeps (S-E, S-F) are re-checked
   once with the final settings; a changed winner is reported, and re-run only if it flips.
7. **Multiplicity.** With ≈ 20 sweeps, about one false adoption is expected at 95 % if every
   default were truly best; the held-out confirmation is the guard, and the report counts
   adopted, confirmed and rejected arms.
8. **Leakage rules** of [D85 §9.3] apply inside every run (citation hold-out, same-model
   keyword rule). Judged pools are extended for every new arm (top 5) before scoring, so an arm
   is never penalised for returning unjudged records.
9. **Transfer.** Sweeps are run on the pilot (5 000 papers). Parameters whose best value
   depends on corpus size (ANN parameters, pool sizes, BM25 postings budget) are **re-swept on
   the full build** with a reduced grid around the pilot winner; the others are carried over,
   and the full run reports held-out numbers for the final configuration only.

Primary metrics: record-level sweeps → nDCG@10 pooled over QS-G, QS-Q, QS-S (tuning halves);
paper-level sweeps → Recall@20 pooled over QS-C raw, QS-L; results sweeps → cell-hit@5 on QS-R;
first-stage sweeps → recall@100 against exact search. Secondary: p95 latency of the affected
stage, bytes on disk or RAM, GPU-seconds or dollars.

## 15.2 Sweep table

"Where": **L** = laptop CPU on the sample release (no model needed: stored vectors and cached
query vectors); **Lg** = laptop with a small local model; **S** = server pilot only (needs new
embeddings, an LLM or a large reranker). Minimum gain in points of the primary metric.

| ID | Sweep | Grid (default **bold**) | Primary / secondary | Min. gain; tie-break order | Where | GPU-h [est.] |
|---|---|---|---|---|---|---|
| S-E | Embedder × dimension × precision (joint) | arms: Qwen3-Embedding 0.6B, 4B, 8B (local); 3-small, 3-large, gemini-001 (comparison only). Dims: 256, 512, **1024**, 2048, native. Precision: **float16**, int8, binary + float16 rescoring of 1 000 | nDCG@10 and Recall@20 (both must not lose) / bytes per vector, query-embed latency | 5 for a larger model, 1 for a larger dimension or precision; order: smaller model, fewer dims, binary < int8 < f16 | S to embed (native dims stored once); **L** for all dims and precisions (derived) | ≈ 2 (three local arms at native dims) |
| S-Q | Query instruction / prefix form, per local arm | none; **paper instruction** ("…retrieve passages from scientific papers that answer it"); generic retrieval instruction; alexandria's `NEMO_QUERY_TEMPLATE`; target-specific instructions (paper / passage / table) | as S-E / none | 2; order: none, one instruction for all, per-target | S or Lg (queries only) | < 0.2 |
| S-C | Chunk size × overlap (base chunker) | size 200, **400**, 800 tokens × overlap **0**, 15 % | nDCG@10 on QS-Q / QS-G and section hit@5; top-20 failure rate / records and bytes | 3; order: 400 / 0 first, then fewer records | S (re-chunk + re-embed the pilot with the selected arm, 5 variants) | ≈ 3 |
| S-H | Header form | `nohdr`, **`hdr`**, `hdr_llm` | nDCG@10; top-20 failure rate on QS-Q / LLM cost | 3 (or −20 % failures); order: `hdr`, `nohdr`, `hdr_llm` | S | ≈ 1 + 14 (LLM sentences) |
| S-T | Record types on / off (leave-one-out from the full set, and add-one to the base) | `section`, `context`, `cite_context`, `table_row` (lexical), `table_row` (dense), `equation` dense all / numbered / none, `card0`, `card1`, `facet` | the target slice of each type ([D85 §4.2] keep rules) and pooled nDCG@10 must not lose > 1 / records, bytes | per keep rule (3–5); order: fewer record types | **L** (lists and kinds are switches; vectors exist from the pilot) | 0 extra |
| S-B1 | BM25 column weights | title 1, 2, **(with path) 2**, 4, 8; section path 1, **2**, 4; body **1**; `context` column 0, 0.5, 1 (FTS5 `bm25()` weights; title and path as separate columns) | nDCG@10 (bm25 variant) and hybrid nDCG@10 / none | 2; order: default, then smaller weights | **L** | 0 |
| S-B2 | BM25 k1, b | k1 0.6, 0.9, **1.2**, 1.6, 2.0 × b 0.3, 0.5, **0.75**, 0.9 — FTS5's built-in `bm25()` fixes k1 = 1.2, b = 0.75, so other values are measured as a re-score of the top 1 000 lexical candidates in our code | as S-B1 / added latency per query | 2 **and** added p95 ≤ 50 ms; order: built-in first | **L** | 0 |
| S-B3 | Tokenizer | **`unicode61 remove_diacritics 2`**; `porter unicode61` (stemming); `unicode61` with `tokenchars '-_'`; trigram is not swept (index size) | as S-B1; known-item hit@1 must not drop / index bytes | 2; order: default, then no stemming | **L** (rebuilds the sample's FTS, minutes) | 0 |
| S-B4 | Planner postings budget | 100 k, 200 k, **400 k**, 800 k, off; max-df share 0.1, **0.2**, 0.4 | recall@50 against unpruned / p95 latency | loss ≤ 1 with the lowest p95; order: smaller budget | L on the sample for correctness; **re-swept on the full build** (S) for latency | 0 |
| S-F1 | Fusion form × BM25-vs-dense weight (joint) | forms: **RRF**, weighted RRF, convex combination of min–max-normalised scores, of z-scored scores. RRF k: 10, 30, **60**, 100. Dense weight (weighted forms): 0.3, 0.4, **0.5**, 0.6, 0.7, 0.8 | nDCG@10 (record) and Recall@20 (paper) / none | 2; order: RRF k = 60, RRF other k, weighted RRF, convex | **L** | 0 |
| S-F2 | Per-list weights | for each of `card-*`, `cited-*`, `row-bm25`, `facet`, `section` records: weight 0, 0.5, **1**, 2 (coordinate-wise, two passes) | the list's target slice and pooled metric / none | 2; order: 1, then 0 (list removed), then others | **L** | 0 |
| S-P | Candidate depth per list | 25, **50**, 100, 200, 400 per list | Recall@100 of the fused pool; nDCG@10 / p95 latency | 2 on Recall@100; order: smaller | **L** | 0 |
| S-A | Paper aggregation | **max** (best record), sum of top 3, mean of top 3, sum of all with log damping | Recall@20 and nDCG@10 on paper-level sets / none | 2; order: max first | **L** | 0 |
| S-K | Facet and keyword weighting | facet score: **summed IDF**, count, IDF × kind weight (task / dataset 2, others 1); keyword terms in `card1`: all, grounded-in-text only; card1 vs card0 | Recall@20 on human-origin paper sets; facet-query slice / none | 3; order: card0, then simpler score | **L** | 0 |
| S-N | First-stage index parameters | HNSW: M 16, **32**, 48; efConstruction 100, **200**, 400; efSearch 64, 128, 256, 512. IVF: nlist 4 096, **16 384**, 65 536; nprobe 16 … 256; PQ m 64, **128**, 256. Binary: rescore depth 200, **1 000**, 4 000. Shared: exact-rescore depth 200, **500**, 1 000 | recall@100 and recall@10 against exact (≥ 0.95 / 0.97 required) / p95 latency, RAM, build time | among arms meeting the recall floor: lowest p95; order: binary, IVF-PQ, HNSW; then smaller | pilot (S, CPU) for the method; **full build** (S, CPU) for the final parameters, reduced grid | 0 (CPU: pilot ≈ 1 h, full ≈ 3–6 h) |
| S-R | Reranker model × pool (joint), then input form | models: none (**R-0**), Qwen3-Reranker-4B, Nemotron-3.5-Rerank-8B, Qwen3-Reranker-8B. Pool: 20, 50, **100**, 200. Input form on the winning model: **plain**, labelled, alex ([FD §4.1]); document cut 1 000, **2 000**, 4 000 characters | nDCG@10 pooled and per target / rerank p95 latency, GPU-seconds per query | 3 over R-0; order: none, smaller model, smaller pool, plain | S | ≈ 12 (15 runs) |
| S-X | Citation expansion (retrieval-only proxy: no LLM filter) | seeds = top 5, **10**, 20 of search; hops **1**, 2; per-seed fan-out 10, 25, **50**, 100; hub damping exponent 0, 0.5, **1** on log(2 + in-degree), and a hard hub cut at the 99th / **99.9th** percentile | recall@100 of gold ∪ pooled-relevant papers at a fixed budget of 100 candidates on QS-C / QS-L; precision@20 must not drop > 5 / candidates added | 5; order: no expansion, 1 hop, smaller fan-out | **L** | 0 |
| S-J | Judge agreement (not a tunable; a check on the instrument) | local LLM judge vs the user's 30 pairs when they exist; vs a Claude Code session's grades on 100 pairs meanwhile | Cohen's kappa ≥ 0.6 | — | L | 0 |

Totals [est.]: GPU work of the sweeps on the pilot ≈ **35–45 GPU-hours** including the header
LLM arm (≈ 20 without it) plus ≈ 6–10 GPU-hours of extra judging for the added arms; on
8 GPUs that is 5–7 h on top of the pilot build, so **visit 1 ≈ 10–15 h on 8 GPUs**. Everything
marked **L** runs on the laptop from the sample release in minutes to a few hours of CPU and
can be repeated at will without the server. Full-build re-sweeps (S-N, S-B4, S-P): CPU only.

## 15.3 What the sweeps deliberately do not do

- No sweep of the LLM prompts for keywords or tuples (one profile each; a second profile is a
  new plan item with its own gold).
- No joint grid over everything: coordinate-wise order with three joint pairs keeps the run
  count near 250 variants instead of millions; the re-check in rule 6 is the guard against
  missed interactions.
- No tuning on G150, on QS-U, or on the user's audit.
- Chunk-size variants are measured on the pilot only; a changed chunk size on the full corpus
  is a re-chunk and re-embed (hours of GPU), done only if S-C adopts a non-default arm.
- The agent-level questions (how many rounds, how many criteria) are not sweeps here; S-X only
  measures the expansion tool's raw recall. The protocol's value is G-AG in [D85 §8.4].

## 15.4 Outputs

`reports/sweeps.md` (one section per sweep: grid, tuning table with intervals, selected arm,
held-out confirmation, adopted yes / no, secondary metric) and `reports/sweeps.json`;
`configs/index-85k-full.json` is generated from the adopted arms by
`paperparse-findbench sweep emit-config`, so the full run's settings are exactly what the
held-out numbers support. The first table of `reports/bench.md` lists every tunable with:
default, adopted value, held-out gain with interval, and "confirmed / not confirmed / default
kept".

## 15.5 Not verified

- That FTS5 offers no way to change k1 and b from Python (the built-in function's constants);
  PKG-186 checks the SQLite documentation for the server's version and, if a supported way
  exists, sweeps it natively instead of by re-scoring.
- That the pilot's 0.5 M records are enough for S-N to rank the index families the same way as
  8 M (hence the re-sweep on the full build).
- All GPU-hour figures.
