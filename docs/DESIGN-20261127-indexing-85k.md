# paperparse — Design: search index for the 85k arXiv corpus (keywords, BM25, vectors, citations, results, fusion, rerank)

Date: 2026-11-27 (revised the same day after the user answered U1–U8; see §13). Author:
architect. Status: **proposed, decisions recorded. Nothing built, routed or spent.**
Packages `PKG-20261127-170 … 185` are written, pass the Definition of Ready, and are HELD.
`PKG-20261127-ADDENDUM-decisions.md` carries the small changes to the packages that were not
rewritten (170–172, 176, 177, 180, 182, 183).

The user edits this plan by ID: every component (`C..`), option (`E-L1`, `A3`, …), gate
(`G-…`), query set (`QS-…`) and package has a short ID; §0 is the one-page list.

**Marking.** *[est.]* = estimate, not measured (ours, or a gain quoted from the research: the
plan measures every one of them). *[unverified]* = a fact about an outside tool, service or
dataset that a named step checks before it is relied on. Measured inputs of our own: the
38-paper quick eval ([FD §9.1]), Chandra throughput, the user's report of the bulk parse
(≈ 85 000 papers, 32 × H100, ≈ 19 h).

Read for this design: `RESEARCH-20261127-academic-rag.md` (**[AR §n]**, all of it),
`DESIGN-20261124-indexing.md` (**[IX]**), `DESIGN-20261125-finding.md` (**[FD]**),
`DESIGN-20261126-literature-agent.md` (**[D1]**) and `-part2.md` (**[D2]**),
`RESEARCH-20261124-indexing.md` (**[RX]**), `RUNBOOK-h100-bulk-parse.md`; code:
`src/paperparse_ext/corpus/*`, `findbench/*`, `lit/*`, `chandra/{cli,output,assemble}.py`; WIP
`enrich/` (worktree `agent-a139c9652f338d345`); alexandria
`tools/paper_retrieval/{tool,dense,rerank,backend}.py`.

---

## 0. One page

### 0.1 The situation

- 85k papers are parsed on a server that **cannot run Claude Code and only pulls from GitHub**.
  All code is built and tested on the laptop, tagged, pulled there, run by exact commands.
- The server has enough GPUs, hours, CPU, RAM and disk, reaches PyPI, Hugging Face and
  export.arxiv.org, and keeps its directories between visits (user, U3). `preflight` still
  checks all of it.
- **The full index stays on the server** (U4). What comes back to the laptop: reports and
  benchmark results, and a **sample release** (the 5 000 pilot papers with every record type
  and the vectors; ≈ 10–15 GB) for development and the regression pack.
- **Keys never go to the server.** Hosted embedders are comparison arms only, run from the
  laptop on the pilot records (U2, approved within the caps).
- **Query-time models are local, served by vLLM**; hosted is a fallback only (U5).
- **vLLM = the latest stable release at implementation time**, in its own environment, version
  recorded in `serve/vllm.lock` and in every report. The Chandra environment (0.17.0) is not
  touched; parsing is done.
- Today's code breaks at this size in three places: dense search stacks all vectors per query;
  FTS5 OR-queries score millions of rows; the spend caps block bulk hosted embedding.
- Size: **5–10 million base records** (planning 8 M), **1.5–2.4 billion tokens** [est.]; the
  census measures both before any GPU is used.
- **Two server visits** (U8): a pilot on 5 000 papers that measures every open choice, then
  the full run from a committed config. **The gold set comes first** ([AR §10] row 1).

### 0.2 Components (all kept — U1)

| ID | Component | Package |
|---|---|---|
| C01 | `paperparse-index`: staged, resumable build tool; run directory; reports; gates | 170 |
| C02 | Inventory of the parse output + hard-linked bundles | 170 |
| C03 | Parallel chunking to shards + census | 170 |
| C04 | arXiv metadata by id (arXiv API; snapshot file as alternative) | 171 |
| C05 | Identity in the lit catalog + parse-quality proxy (title / abstract match) | 171 |
| C06 | Bulk load into `corpus.sqlite` (FTS5 BM25) | 172 |
| C07 | BM25 query planner with a postings budget | 172 |
| C08 | Filters: year, arXiv category (deterministic metadata only) | 172 |
| C09 | Embedder registry, OpenAI-compatible endpoint client, bulk embed to vector shards, `serve-model.sh` on the pinned vLLM | 173 |
| C09b | Embedder bake-off: local Qwen3-Embedding 8B / 4B / 0.6B on the H100; hosted OpenAI 3-small, 3-large and Gemini from the laptop as comparison arms; dimension and int8 variants | 173 (arms), 181 (comparison) |
| C10 | Dense search at scale: exact shards; HNSW int8; binary scan + rescoring; IVF-PQ + rescoring; tuned to ≥ 0.95 recall against exact | 174 |
| C11 | Incremental adds: delta shard, `compact` | 174 |
| C23 | References as an index: entries parsed and resolved to works | 175 |
| C24 | Citation graph tools: `related`, `path`, `co-cited`, `coupled`, `ppr`, `expand` with hub damping | 175 |
| C25 | Citation-context records under the cited paper: own BM25 field, own dense list, leakage hold-out | 176 |
| C26 | Mention context for tables and figures | 176 |
| C27 | Section records (heading path + lead text) | 176 |
| C28 | Table-row records (`caption | row | column = value`) | 176 |
| C31 | Header ablation on the pilot: no header / `title › section path` / + one LLM-written context sentence | 176, 177 |
| C12 | LLM pass per paper: keywords, facets, one-line summary (enrich `meta/v1`) | 177 |
| C13 | Paper cards: `card0` (title + abstract), `card1` (+ keywords, facets, summary) | 178 |
| C14 | Facets: list in fusion, facet commands | 178 |
| C15 | Fusion: RRF over named lists; grouping per target | 178 |
| C16 | Rerank discipline: Qwen3-Reranker-4B, Nemotron-3.5-Rerank-8B (and Qwen3-8B) over the top 100, always with a no-rerank control; local at query time | 179 |
| C32 | Gold set first: core set of ≈ 150 queries in four buckets + the wider sets | 180 |
| C18 | Benchmark ladder, bake-off report, gates, stage latency | 181 |
| C19 | Regression pack (full baseline on the server, sample baseline on the laptop) | 181 |
| C29 | Results layer: grounded result tuples per table + `find-results` | 182 |
| C30 | Paper-Finder-style agent protocol: per-criterion judging + citation chasing with hub damping | 183 |
| C20 | Release: manifest, checksums, **sample release**, pull / verify of the sample on the laptop, parity and latency gates on both machines | 184 |
| C21 | Skill / CLI wiring for Claude Code, Codex, Hermes | 184 |
| C33 | **O8a: search over the full index from the laptop through SSH** (a thin wrapper; §8.3) | 184 |
| C22 | Rehearsal of the whole runbook on the laptop + the master runbook | 185 |

Not built in this plan: O3 visual embeddings of figure crops (later tier, only if figure
queries show caption misses; [AR §3]); O5 Tantivy (only on a failed BM25 latency gate);
O6 Postgres / pgvector (interface kept); O8b a search service on the server (§8.3);
O9 compact FTS; O10 re-assembly from the page cache; O12 search daemon; O13 doc2query
questions; O14 SPLADE ([AR §5]); late chunking, propositions, RAPTOR, ColBERT ([AR §10]);
sqlite-vec (brute force: seconds per query at 8 M, [AR §8]); copying the full index to the
laptop (possible later with the same `pull`, tier by tier).

### 0.3 Decisions

| ID | Decision | State |
|---|---|---|
| D-P | Procedure: gold set → pilot (5 000 papers, all arms) → review → full run from a committed config | **decided** (U8) |
| D-T | The full index stays on the server; reports, benchmark results and a sample release come back; full-corpus search from the laptop goes through SSH (O8a) | **decided** (U4) |
| D-Q | Query-time embedding and rerank are local through vLLM; hosted only as fallback | **decided** (U5) |
| D-H | Hosted embedders (OpenAI 3-small, 3-large, gemini-embedding-001) are comparison arms on the pilot, ≤ $56 in total; the corpus itself is embedded with local models only | **decided** (U2) |
| D-V | vLLM: latest stable at implementation time, own environment, version in `serve/vllm.lock`; Chandra's 0.17.0 untouched | **decided** |
| D-E | Which local embedder | **measured** by the bake-off (§4.1); expected front-runner Qwen3-Embedding 4B or 8B |
| D-W | Units: today's structure-based chunker + additive rich records, each kept only if it earns its place | measured |
| D-A | First-stage index: float16 shards are the source of truth; HNSW int8, binary + rescoring and IVF-PQ + rescoring are built and the one that reaches ≥ 0.95 recall with the lowest latency is used | measured |
| D-R | Reranker: Qwen3-Reranker-4B, Nemotron-3.5-Rerank-8B, Qwen3-Reranker-8B over the top 100 against no rerank | measured |
| D-K | Keywords: one LLM pass per paper on the H100 → card + facets; judged on facet precision and facet-query gain | measured |
| D-C | Citations: deterministic resolution; contexts as anchor text; graph as tools; chasing and judging in the agent | decided |
| D-S | Results: table rows now; grounded tuples + `find-results` as a separately gated layer | measured |
| D-L / D-M | BM25 engine FTS5 + planner / arXiv metadata by API id list | decided |
| D-U | The user's own queries and audits are additions, not prerequisites: nothing waits for them; numbers carry the label "unreviewed" until they arrive | **decided** (U7) |

### 0.4 Packages (routed one after another in this order; files overlap)

| Package | Content | Depends on | Outside branch |
|---|---|---|---|
| 170 | build tool, inventory, bundles, chunk, census | — | — |
| 171 | arXiv metadata, identity, parse-quality proxy | 170 | — |
| 172 | lexical store at scale, planner, filters | 170 | — |
| 173 | embedder registry, endpoint client, bulk embed, vector shards, model serving on the pinned vLLM, hosted comparison arms | 172 | — |
| 174 | dense search at scale, first-stage indexes, incremental | 173 | — |
| 175 | references, citation graph, graph tools | 171, 172 | — |
| 176 | rich records, header forms | 170, 172, 175 | — |
| 177 | LLM passes: keywords / facets / summary; context-sentence arm | 170, 173 | `wip/pkg-163-enrich` merged |
| 178 | cards, facets, fusion lists, targets | 174, 176, 177 | — |
| 179 | rerank endpoint, arms, pool, control; local query-time rerank | 178 | — |
| 180 | gold set and query sets | 172, 175, 176, 177 | generator code from `wip/pkg-151-findbench-gold` |
| 181 | benchmark ladder, bake-off report, gates, regression | 178–180 | — |
| 182 | results layer: tuples, `find-results` | 176, 177, 180, 181 | `wip/pkg-163-enrich` merged |
| 183 | agent protocol | 175, 178, 180 | — |
| 184 | release, sample release, gates on both machines, remote search wrapper, skill | 181 | — |
| 185 | rehearsal + master runbook | all | — |

### 0.5 Budget (approved, U2)

| Item | Where | Cost [est.] | Cap on the command |
|---|---|---|---|
| Everything on the server | H100 | $0 | — |
| E-H1 OpenAI 3-small, pilot records + LitSearch corpus (≈ 110–160 M tokens) | laptop | $2–3 | `--max-usd 4` |
| E-H3 OpenAI 3-large, same | laptop | $14–20 | `--max-usd 22` |
| E-H2 gemini-embedding-001, same | laptop | $16–24 | `--max-usd 26` |
| Hosted-fallback parity checks; bake-off query embeddings | laptop | ≤ $1 | `--max-usd 1`, everyday caps |
| Opus adjudication, only if the local judge fails the agreement check | laptop | ≤ $4 | as in [FD §5.7] |
| **Total ceiling** | | **$56** | sum of the caps above, adjudication excluded |

Prices are those quoted in [AR §6.1] and [unverified]; each command reads the live price and
refuses to start above its cap. A hosted embed of the full corpus is **not** in the plan.
Everyday caps ($2 a month, $0.50 a command) stay; bulk arms book to a separate ledger line.

**PKG-20261128-191 (cheaper arms; the caps above and the $56 ceiling are unchanged).** Three changes cut the
hosted arms' cost to about a tenth: (1) **batch processing** at the providers' half price (OpenAI 3-small $0.01,
3-large $0.065, gemini-embedding-001 $0.075 per M tokens; standard $0.02 / $0.13 / $0.15; checked 2026-11-28, from
the providers' pricing pages as quoted by the research report — [re-check before a paid run]); the provider calls are
made by the server's harness skill: `paperparse-index embed-batch prepare` writes provider-ready request files
(OpenAI `/v1/batches`, Gemini batch; ids = text_sha256; Gemini task types `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`,
which OpenRouter cannot send, so Gemini has no interactive path) and `embed-batch ingest` validates and stores the
results, then runs the embed stage from the cache (provenance `batch-external`); (2) only the kinds `chunk-dense` searches (base kinds + `section`; no `table_row` / `cite_context`): about half
the tokens; (3) a gold-anchored **hosted subset** of ≈ 2 000 pilot papers (`bench/hosted-subset.json`: every gold
paper of the sets G4 / S-E read, both splits and G150, then distractors in `sample_key` order up to
min(5000, max(2000, ⌈1.6 × gold⌉))), local arms re-scored on it with a calibration check (the bake-off labels a
subset whose local ranking or gaps differ "not comparable at subset size"). Local selection (G4) stays on the full
pilot.

| Arm (subset, chunk-dense kinds) | Tokens [est.] | Batch [est.] | OpenRouter fallback [est.] | `--max-usd` (runbook) | Approved cap |
|---|---|---|---|---|---|
| E-H1 OpenAI 3-small @1024 | ≈ 25–35 M | $0.25–0.35 | $0.50–0.70 | 2 | 4 |
| E-H3 OpenAI 3-large @1024 | ≈ 25–35 M | $1.6–2.3 | $3.3–4.6 | 10 | 22 |
| E-H2 gemini-embedding-001 @1536 | ≈ 25–35 M | $1.9–2.6 | — (no OpenRouter path: task types) | 11 | 26 |
| bake-off query vectors (in the batch files; else OpenRouter) | | ≤ $1 | | 1 | 1 |
| advisory parity sample at ingest, 200 texts via OpenRouter | | < $0.01 each | | 0.01 | — |

A prepared batch is a **committed reservation** in the ledger (worst case: estimated tokens × batch price × 1.5),
settled at ingest with the actual cost (the skill's `usage.json`, else the usage tokens in the results); until then the pending amount counts toward the
command cap, the monthly cap and the $56 ceiling, also for another command. The `--max-usd` values leave room for
the estimate's pessimism (characters / 3 tokens) and for resubmitted lines.

---

## 1. Scale estimates

All [est.] until stage `chunk` prints the census; every later stage reads the census.

| Quantity | Low | Planning | High | Note |
|---|---|---|---|---|
| Papers | — | 85 000 | — | duplicate versions reduce it |
| Pages | 1.2 M | 1.45 M | 1.8 M | |
| Base records (passage, table, figure, equation, paper) | 5 M | **8 M** | 15 M | equations are the uncertain kind |
| Section records | 0.6 M | 1 M | 1.5 M | |
| Citation-context records (in-corpus targets) | 0.5 M | 1.5 M | 4 M | |
| Table-row records | 10 M | 20 M | 50 M | lexical by default; dense only by rule (§4.2) |
| Tables with numeric cells (tuple pass) | 0.3 M | 0.6 M | 1.2 M | |
| Reference entries | 2.5 M | 3.5 M | 5 M | |
| Tokens of embedded text (base records) | 1.1 B | 1.5 B | 2.5 B | |
| Full `corpus.sqlite` | 30 GB | 45 GB | 85 GB | + 10–20 GB with table rows |
| Full vectors float16 × 1024 per embedder (× 2 at 2048; ÷ 2 as int8) | 10 GB | 16.4 GB | 31 GB | |
| Full first-stage index per embedder | 1 GB (binary, PQ) | — | 9–10 GB (HNSW int8) | |
| **Sample release (5 000 papers), without figures** | 8 GB | **10–15 GB** | 20 GB | SQLite 3–6 GB, vectors ≈ 2 GB per arm at 2048, text 2 GB, the rest < 1 GB |

Server time (G = GPUs used; the user states there are enough):

| Stage | Time |
|---|---|
| inventory, bundle links | 5–15 min |
| arXiv metadata (API) | ≈ 45 min at 1 request / 3 s |
| references parse + resolve; chunk | 10–30 min each (CPU) |
| lexical load + FTS optimize | 0.5–1.5 h |
| embed, 8 B / 4 B / 0.6 B model | ≈ 17 / 9 / 2 GPU-h at vLLM 0.17-class speed; the newer vLLM is expected to be faster (measured on the pilot) |
| first-stage indexes + recall check | 0.5–1.5 h CPU |
| keyword / meta pass, Qwen3.8-27B | ≈ 50 GPU-h (25–120) |
| result tuples, ≈ 0.6 M tables | ≈ 60 GPU-h (30–150) |
| benchmark (generate, judge, rerank arms) | ≈ 8–14 GPU-h |
| release + sample build under the full config | 1–2 h |
| **Pilot, all local arms and ablations** | 8 G: 5–8 h |
| **Full** | 8 G: 20–30 h; 32 G: 6–9 h |

Query latency [est.; G-REL measures on both machines]: process start 0.3–0.8 s; BM25 with
planner 50–300 ms (full), < 50 ms (sample); query embedding through a local vLLM server
20–60 ms; first stage + rescoring 5–120 ms; other lists + RRF ≈ 80 ms; local rerank of 100 on
a GPU 0.3–1 s. **Hybrid without rerank ≈ 0.5–1.3 s; with rerank ≈ 1–2.5 s**; over SSH add the
connection (0.2–0.5 s with a persistent control connection).

---

## 2. Architecture

### 2.1 Machines

```
LAPTOP (build + test code, API keys, sample)     SERVER (H100s, no Claude Code, git pull only)
  develop packages 170–185                          git pull tag index-85k-rN
  rehearsal on 38 papers          ── git tag ──►    paperparse-index … (stages, one command each)
  review reports + bench results  ◄── scp ───       reports-<build>.tar.gz, bench results (MBs)
  sample release: develop,        ◄── rsync ──      sample release (≈ 10–15 GB)
    regress, hosted comparison arms
  Claude Code / Codex / Hermes ── ssh (O8a) ──►     paperparse-corpus search over the FULL index
       └─ local search over the sample               (query models served by vLLM on the server)
```

Nothing is pushed from the server. No key on the server.

### 2.2 The build directory = a corpus directory

`$PP_INDEX` is an ordinary corpus directory ([D1 §2.1]) plus build state; existing readers work
on it unchanged. The 85k index is its own corpus directory (U6).

```
$PP_INDEX/
  index.json                 config: roots, sample, seed, embedders, dense kinds, text forms, shard sizes, git commit, vLLM version
  state/<stage>.json         stage manifest (inputs hash, code hash, shards, status)
  reports/<stage>.{json,md}  small; what is copied back
  logs/, run/
  inventory.jsonl, ids.txt
  papers/<paper_id>/         bundle: paper.json, paper.md, figures (hard links), manifest.json
  meta/arxiv-meta.jsonl, meta/quality.jsonl
  catalog.sqlite             works, ids, versions, citation edges
  refs/shard-NNNN.jsonl.gz   parsed + resolved reference entries, citation mentions
  chunks/shard-NNNN.jsonl.gz records of all kinds, 1 000 papers per shard
  corpus.sqlite              paper, paper_attr, section, chunk, reference, FTS tables
  vectors/<slug>/            meta.json, shard-NNNN.f16.npy, shard-NNNN.ids.npy, delta-*.npy
  ann/<slug>/<type>/         first-stage index files, meta.json (parameters, measured recall)
  enrich/<paper_id>/<profile>.json, enrich/profile.json, enrich.sqlite (facets, facts)
  cards/<profile>/
  bench/                     gold/, sets/, runs/, judgments, regress/
  release.json               every file with sha256 and tier; chosen defaults
```

### 2.3 Stage contract (safe for a non-Claude operator)

Every stage is `scripts/paperparse-index run <stage> --index $PP_INDEX`.

- **Deterministic:** sorted inputs, fixed seeds, no wall-clock value in any hashed file.
- **Resumable, idempotent:** shards written under a temporary name and renamed; the manifest
  records each shard's sha256; a second run does only what is missing; `--redo` is explicit.
- **Self-checking:** `reports/<stage>.json` with `gate: pass | fail` and one line per check.
  Exit 0 pass, 1 check failed, 2 usage / preflight / changed inputs, 3 not found, 4 locked,
  5 a service is not answering.
- **Explicit failure handling:** per-item failures recorded and tolerated up to a stated share;
  the report's `next` line says "rerun" or "stop and send the report".
- **Small reports:** `report --tar` → `reports-<build>.tar.gz` (< 2 MB).
- **One lock; no laptop paths;** model servers only through
  `scripts/serve-model.sh <profile> start|stop|status`, which refuses to start when the
  installed vLLM version differs from `serve/vllm.lock`.
- **Code-hash guard:** a stage whose code or inputs changed refuses to mix old and new shards.

### 2.4 Stages and gates (thresholds are judgement)

| # | Stage | Does | Gate |
|---|---|---|---|
| S0 | `preflight` | tools, versions (incl. vLLM = lock), disk, GPUs, network, SQLite ≥ 3.38 + FTS5 | required checks ok |
| S1 | `inventory` | find `*.chandra`, validate, arXiv id → paper_id, highest version wins | **G-ING1** valid ≥ 99 %; count within 1 % of expected |
| S2 | `bundle` | hard-linked bundles | one per valid row |
| S3 | `meta` | arXiv metadata | **G-ING3** found ≥ 99.5 % |
| S4 | `identity` | works, versions; title / abstract match | **G-ING4** title similarity ≥ 0.9 for ≥ 97 %; abstract F1 ≥ 0.8 for ≥ 90 % |
| S5 | `refs` | entries parsed, resolved; edges; citation mentions | **G-REF** id or title span for ≥ 90 % of entries; title-resolution precision ≥ 0.97 |
| S6 | `chunk` | records of all kinds, text forms, census | **G-ING2** errors ≤ 0.5 %; zero-passage papers ≤ 1 %; empty title ≤ 2 %; empty abstract ≤ 5 % |
| S7 | `lex` | `corpus.sqlite`, FTS tables, vocabulary, `paper_attr` | **G-LEX** counts equal census; known-item hit@1 ≥ 0.95; planner loss ≤ 1 point; p50 ≤ 300 ms, p95 ≤ 1.5 s |
| S8 | `embed` (per arm and text form) | vectors | **G-EMB** complete; norms 1 ± 0.001; no NaN; reference-vector smoke ≥ 0.99 |
| S9 | `ann` (per arm) | first-stage indexes, tuning, exact comparison | **G-ANN** recall@100 ≥ 0.95 and recall@10 ≥ 0.97 vs exact on ≥ 1 000 queries; p95 ≤ 120 ms |
| S10 | `enrich` | keyword / meta records (pilot: also context sentences) | **G-KW1** valid ≥ 99 %; failed ≤ 1 %; grounded meta items ≥ 90 % |
| S11 | `cards` | card0 / card1, facets | counts equal papers |
| S12 | `results` | result tuples per table, grounded | **G-RES1** valid ≥ 99 %; grounded share ≥ 90 % |
| S13 | `benchsets` | gold set and query sets | sizes and overlaps; minimums of §9.2 |
| S14 | `bench` | ladder, judging, gates, latency, regression pack | quality gates choose defaults; they do not stop the release |
| S15 | `release` | manifest, tiers, self-verify; on the full build also **G-PAR** and **G-REL** | `verify` passes |

`gate pilot` prints `GO` when S0–S9 pass and S10–S14 ran to the end.

---

## 3. Lexical search at 8 million records (PKG-172)

**Keep FTS5**, behind `Store`, with:

1. **Bulk load (C06):** one process writes a fresh database from the chunk shards (journal off,
   one transaction per shard), FTS `optimize`, `fts5vocab`, rename. No vectors in SQLite here.
2. **Postings budget (C07):** FTS5 scores every row matching any OR-term; a common word matches
   millions [est.: seconds]. The planner reads term frequencies from `fts5vocab`, keeps the
   rarest terms while summed postings stay ≤ 400 000 (always ≥ 2 terms; a term in > 20 % of
   records is dropped when another exists), and reports what it dropped. Deterministic.
3. **Filters (C08):** `paper_attr` from the arXiv metadata. Deterministic filters only;
   LLM-written facets boost, never filter.
4. **Separate FTS tables** for citation contexts and table rows (PKG-176): separate fusion
   lists that can be dropped without a rebuild ([AR §4.3]).

---

## 4. Dense search

### 4.1 Embedder bake-off (C09b)

**Design.** Same pilot records (5 000 papers ≈ 0.5 M records ≈ 90–140 M tokens [est.]), same
gold and query sets, **exact** search, one variable = the embedder. Local arms run on the H100
in visit 1. Hosted arms run on the laptop from the sample release (keys stay here); the
comparison table is finished on the laptop. Every arm is also run on LitSearch's own 64k corpus
(MTEB `LitSearchRetrieval`, [AR §6.1]) as a reference that does not depend on our corpus.

| ID | Arm | Evidence ([AR §6.1]; on other data) | Role |
|---|---|---|---|
| E-L1 | Qwen3-Embedding-8B | MTEB-eng-v2 retrieval 69.4 | candidate for the corpus |
| E-L2 | Qwen3-Embedding-4B | 68.5 | candidate for the corpus |
| E-L3 | Qwen3-Embedding-0.6B | 61.8 | candidate; also the laptop's development embedder |
| E-H1 | OpenAI `text-embedding-3-small` (the 2026-11-24 choice; alexandria's index) | "far behind on public leaderboards" | comparison only, $2–3 |
| E-H3 | OpenAI `text-embedding-3-large` | old-MTEB 64.6 | comparison only, $14–20 |
| E-H2 | `gemini-embedding-001` (2 048-token input limit) | 64.4 | comparison only, $16–24 |

**Variants derived without re-embedding** (local arms are stored on the pilot at 2 048 dims,
float16): 2 048 vs 1 024 (Matryoshka truncation), float16 vs int8. The storage form for the
full run is the smallest whose pooled nDCG@10 is within 1 point of 2 048 / float16.

**Selection rule** (fixed now): the corpus is embedded with a **local** arm. Among the local
arms, a larger one replaces a smaller one only with a gain ≥ 5 points (pooled nDCG@10 on the
record-level sets, Recall@20 on the paper-level sets) whose bootstrap interval excludes 0
([FD] G4); otherwise the smaller wins. The hosted arms are reported beside them: if a hosted arm
beats the best local arm by ≥ 5 points, the report says so in its first line and the user
decides what follows; nothing is embedded with a hosted model by this plan.

**Development on the laptop** uses local embedders: the sample release carries the vectors of
all local arms, and E-L3 (0.6 B) can embed new text on the laptop without the GPU swap.

**Swappability (C09):** `corpus/models.py` holds per model id: dimension, truncation, query
template, document template, token limit, pooling note. Qwen3 queries use `Instruct: …\nQuery:
{q}` (alexandria's `NEMO_QUERY_TEMPLATE` is the precedent), documents none.

### 4.2 What is indexed (D-W)

Base = today's chunker, unchanged: `passage` (≈ 400 tokens, never crosses a heading;
`title › section path` + body), `table` (header + caption + first 30 rows embedded; full grid
in BM25), `figure` (header + caption + sub-captions + the parser's description, which carries
the visible text), `equation` (sentence before + LaTeX + sentence after; `equation_dense = all |
numbered | none`), `paper` (title + abstract), reference entries (own FTS, no vectors).

Rich records and forms (PKG-176 / 177); additive; each one benchmark variable with a keep rule:

| ID | Record / form | Content | Dense | BM25 | Keep rule (pilot) |
|---|---|---|---|---|---|
| C31 | header forms | `nohdr`, `hdr` (today), `hdr_llm` (hdr + one LLM-written sentence; [AR §1.1]) | one vector set per form, pilot only | — | `hdr` stays unless `hdr_llm` adds ≥ 3 points nDCG@10 or cuts the top-20 failure rate on QS-Q by ≥ 20 % relative |
| C27 | `section` | heading path + first ≈ 200 tokens + sub-headings | yes | yes | + ≥ 3 points on section-target queries, no slice loses > 1 |
| C26 | `context` on `table` / `figure` | sentences that mention the object, ≤ 600 characters | second vector on the pilot | separate FTS column | [FD] G7: + ≥ 5 hit@5 on table + figure queries |
| C25 | `cite_context` | citing sentence ± 1 under the **cited** paper ([AR §4.3]) | own list | own FTS table | **G-CC**: + ≥ 3 Recall@20 on human-origin paper-level sets under the hold-out |
| C28 | `table_row` | `caption | row header | column = value …` ([AR §2.2]) | pilot only | own FTS table | + ≥ 5 hit@5 or number-hit@5 on results queries; dense rows enter the full run only if they pass **and** the census says ≤ 25 M rows |
| C13 | `card0`, `card1` | §6 | exact | own FTS | §6 |

### 4.3 Bulk embedding (C09)

- The `embed` stage is an HTTP client of an OpenAI-compatible `/v1/embeddings` endpoint: vLLM
  per GPU on the server and on the laptop; a hosted API only for the comparison arms.
- Local endpoints carry no key and book $0; the ledger and caps apply to hosted URLs only.
- Input: chunk shards. Output per shard: normalised vectors + ids, atomic; identical texts
  embedded once; inputs over the model's limit are cut and counted.
- Smoke before a run: fixed texts against reference vectors stored in the repository; cosine
  ≥ 0.99 or the stage refuses to start.
- **vLLM version:** the latest stable release when PKG-173 is implemented, installed in its own
  environment on the laptop first; `serve/vllm.lock` records the exact version and the serve
  arguments that worked per model; the server installs that version; reports print it.
  Support of each model by that version is [unverified] until 173 / 177 / 179 have run their
  laptop checks; llama.cpp with the official GGUF is the named fallback per role.

### 4.4 Search at this size (C10)

`Store.dense_search(model_id, qvec, kinds, paper_id, filters, limit)` over a `VectorIndex`:

| ID | Implementation | RAM at 8 M × 1024 | How |
|---|---|---|---|
| — | `ExactRows` | — | today's code; ≤ 200 000 records |
| — | `FlatShards` | mmap | chunked matrix product over the f16 shards: the exact reference, the bake-off, within-paper search, the delta; **sufficient for the sample release** |
| **A3** | `HnswInt8` (FAISS `HNSW32,SQ8`) | ≈ 9–10 GB | `efSearch` tuned to the recall gate; [AR §8]'s recommendation |
| **A7** | `BinaryRescore` | ≈ 1 GB | sign bits, exhaustive Hamming scan, exact rescoring of the top 1 000; no training |
| **A1** | `IvfPqRescore` (FAISS `IVF16384,PQ128`) | ≈ 1.1 GB | `nprobe` from a sweep, exact rescoring of 500 |

Choice rule in the `ann` stage: build all three, measure each against exact; the default is the
index that passes G-ANN with the **lowest p95** (the index lives on the server, where RAM is
not the constraint); ties go to the smaller. Because the f16 shards are the source of truth, a
different first stage later is CPU time, not a re-embed.

**Exact-versus-ANN check:** ≥ 1 000 real query vectors + 1 000 held-out record vectors;
recall@10 and @100; and in the ladder `dense-exact` vs `dense-ann` must differ by < 1 nDCG@10
point (G-ANN2).

### 4.5 Incremental adds (C11)

Any corpus with vector shards: a paper added later → chunk → FTS insert → embed through the
local query-side embedder → rows appended to `delta-*.npy`; search = first stage ∪ exact over
the delta; re-parsed papers masked by a tombstone bitmap; `compact` above 200 000 rows. On the
laptop this applies to the sample and to small corpora; the full index grows on the server by
running the same stages on new papers → release `rN+1`.

---

## 5. Fusion, targets, rerank

### 5.1 Lists (C15)

RRF (k = 60) over named lists; a benchmark variant is a set of lists.

| List | Unit | Source |
|---|---|---|
| `chunk-bm25` / `chunk-dense` | record | passages, tables, figures, equations, sections |
| `card-bm25` / `card-dense` | paper | cards |
| `cited-bm25` / `cited-dense` | paper | citation contexts, grouped to the cited paper |
| `row-bm25` (`row-dense` on the pilot) | table | table rows |
| `facet` | paper | query n-grams matched against normalised facet values and aliases |

The citation **graph** is never a list ([IX §2]; [AR §4.2]); it is a set of tools (§6b) used by
the agent protocol (§8.4).

### 5.2 Targets (extends [FD §3.1])

| Target | Lists | Unit | Rerank document |
|---|---|---|---|
| paper | all | paper (best record wins) | card + best supporting record |
| section | `chunk-*` incl. `section` records | (paper, section_id) | header + best passage |
| passage | `chunk-*` | record | header + body |
| result / table | `chunk-*` on tables, `row-*`; `find-results` when tuples exist | table + matching rows | header + caption + matched rows |
| figure / equation | `chunk-*` on the kind | record | header + body + context |
| reference | reference FTS → resolved work | entry / work | — |

Benchmark variants, off by default: sum of a paper's three best contributions; a paper prior.

### 5.3 Rerank discipline (C16)

- Interface unchanged; a second implementation talks to a local `/v1/rerank` or `/score`
  endpoint served by vLLM. **This is the query-time default on both machines** (U5).
- Arms: **R-Q4** Qwen3-Reranker-4B ([AR §6.2]), **R-N8** Nemotron-3.5-Rerank-8B (our
  .983 / .967 on 38 papers, hosted), **R-Q8** Qwen3-Reranker-8B. Candidates: the fused top 100
  (also 50 and 200). **R-0, no rerank, is in every table.**
- **G-RR:** + ≥ 3 nDCG@10 over the best non-rerank variant, interval excludes 0; the cheapest
  arm that passes wins; none → no rerank.
- Fallback order at query time: local vLLM endpoint → hosted twin (Nemotron free / Qwen3-8B on
  OpenRouter; Cohere v3.5) → no rerank, each step named in `degraded`. A 20-query check on the
  laptop compares the hosted fallback's order with the local model's.
- On the laptop the reranker shares the 24 GB GPU with Qwen / Chandra: the 0.6 B reranker (and
  0.6 B embedder) are the co-resident development pair; the winning 4–8 B models run there only
  when the GPU is free (measured in the rehearsal), otherwise queries that need them go to the
  server (O8a).
- The final selection among results is the agent's ([AR §9]).

### 5.4 Degradation · 5.5 Store · 5.6 Spend

- `mode` says what ran, `degraded` why. No first-stage index → exact shards if ≤ 2 M rows, else
  lexical; no card profile → card0; no query embedder → lexical lists.
- `Store` gains `dense_search`, `card_search`, `term_stats`, `facet_papers`, `context_search`,
  `row_search`. SQLite stays the only implementation; Postgres / pgvector is a rebuild.
- `MONTH_CAP = 2.00` and `COMMAND_CAP = 0.50` stay the everyday defaults. Local endpoints book
  $0. A hosted bulk embed needs `--max-usd N` and books to a `bulk` ledger line.

---

## 6. Keywords, facets, paper cards (C12–C14)

- **What:** the meta pass of [D2 §15]: `summary {tldr, problem}`, `keywords` (8–15),
  `meta {tasks, datasets, methods, metrics, model_families, languages, contributions,
  limitations, paper_type, code_urls}`. Record format `paperparse-enrich/1`, unchanged.
- **What to expect** ([AR §5], estimates): keywords mostly help the BM25 leg; the larger value
  is **exact facets**. The pass is judged on facet precision and facet-query gain.
- **Input:** bounded rendering with block ids (≤ 24 000 characters ≈ 7 k tokens).
- **Grounding:** every meta item and summary part carries `{block id, verbatim quote}`, checked
  as an exact substring by `enrich.ground`. Ungrounded items are kept, flagged, not indexed.
- **Model:** K1 Qwen3.8-27B through the pinned vLLM, schema-constrained (≈ 50 GPU-h [est.]);
  K1b the same GGUF under llama.cpp when vLLM does not load it; K2 an 8 B-class model as a
  second profile if K1 is too slow.
- **Gates:** **G-KW1** (stage). **G-KW3** facet precision ≥ 0.90 on 200 papers judged by a
  Claude Code session on the laptop from the sample ($0 API); the user's 40-row audit is added
  when it arrives. **G-KW2:** `card1` + `facet` stay in ranking only if they add ≥ 3 points on
  human-origin paper-level sets or ≥ 5 on facet queries, no slice losing more than 2.

## 6b. References and citation-path following (C23–C25)

The parse gives `references[]` (raw entry text) and **no link from an in-text citation to an
entry** (the research brief assumes links; the code says otherwise).

1. **Entry parsing.** arXiv id and DOI by pattern, year, a title span.
2. **Resolution.** By id; else by normalised title against the 85k arXiv titles with year ± 1.
   In-corpus hits → `edge(src, dst, source="parsed")`. Unresolved entries stay as stub works.
3. **Citation mentions.** Numeric markers map to entry ordinals; author–year by surname + year.
   Sentence ± 1 → a `cite_context` record under the cited paper.
4. **Tools** ([AR §4.3]): `graph related | path | co-cited | coupled | ppr | expand`,
   `cited-as`, `search --kind reference`. `expand` scores by seeds linked ÷ log(2 + in-degree)
   with fan-out caps. PPR and co-citation are tools and an ablation ([AR §11]).

Checks (G-REF): entries with an id / a title span; resolved in-corpus; automatic precision of
title resolution on 300 entries that also carry an arXiv id; mentions mapped per style.

## 6c. Results layer (C28, C29)

1. **Table rows as records (PKG-176):** matched lexically; values verbatim.
2. **Grounded tuples (PKG-182):** one LLM call per table with numeric cells → `{task, dataset,
   language, metric, split, system, value, is_own, locator}` (the facts pass of
   `paperparse-enrich/1`); a tuple is kept only if the value equals the located cell and the
   stated headers are found.
3. **`find-results --task T [--dataset D] [--language L] [--metric M]`:** grounded tuples with
   aliases; falls back to rows and says which path answered.

Gates: **G-RES1** (stage). **G-RES2** on QS-R: tuple precision ≥ 0.90 (lower bound ≥ 0.85) and
cell-hit@5 ≥ rows + 10 points; else rows alone serve results queries.

---

## 7. arXiv metadata and identity (PKG-171)

arXiv API `id_list`, 100 ids per request, 1 request per 3 s, cached, resumable, ≈ 45 min,
keyless, run on the server. The public snapshot file is accepted by the same importer
(`--snapshot`). One work per arXiv id; a `version` row per parsed PDF; the highest parsed
version is indexed. Parse-quality proxy over all 85k: parsed vs arXiv title similarity and
abstract token-F1; the 50 worst listed.

---

## 8. What comes back, and how the laptop uses the index (PKG-184)

### 8.1 What moves

| What | Size | When | For |
|---|---|---|---|
| R0 `reports-<build>.tar.gz` | < 2 MB | after every visit | review |
| B `bench/` results: sets, gold, runs, judgments, audit sheets, regress pack | 0.2–0.5 GB | after every visit | bake-off on the laptop, audits, analysis |
| **S1 sample release, pilot build** (5 000 papers, all record types, vectors of all local arms, all text forms, first-stage indexes, cards, enrich, tuples, refs, catalog; no figures) | ≈ 10–15 GB | after visit 1 | hosted comparison arms; development; first regression baseline |
| **S2 sample release under the full config** (the same 5 000 papers built again with the chosen settings: `init --config full --sample 5000`) | ≈ 6–10 GB | after visit 2 | development and the regression pack matching the full release |
| figures of the sample (optional) | ≈ 5 GB | on request | figure reading |
| the full release | 100–200 GB | **stays on the server** | — |

No new code is needed for the sample: it is a normal build with `sample` set. Its statistics
(term frequencies, in-corpus citation rates) are those of 5 000 papers; that is stated in its
`release.json` and is why absolute gates are read on the full build.

`release.json` still assigns every file of the full release to a tier (T1 paper-level data,
T2 `corpus.sqlite`, T3 vectors + first stage, T4 text, T5 figures), and `pull` can fetch any
tier later; no step of this plan does.

### 8.2 Gates on both machines

| Gate | On the server, full release | On the laptop, sample release |
|---|---|---|
| **G-PAR** serving parity | 200 release texts re-embedded through the query-serving profile: cosine with the stored vectors ≥ 0.999; reranker smoke 6 / 6 | the laptop's local query embedder (vLLM; llama.cpp GGUF if that is what runs there) against the sample's stored vectors: median cosine ≥ 0.99, top-10 overlap ≥ 0.9 on 50 queries; the hosted fallback twin the same way (< $0.01) |
| **G-REL** latency | the regression queries through the CLI with local query models: hybrid without rerank p50 ≤ 1.5 s, p95 ≤ 3 s; with rerank reported | the same on the sample: p50 ≤ 1 s, p95 ≤ 2 s |
| regression baseline | `regress --update` once on the full release; kept in the release | `regress` on S2 after every pull or code change |

### 8.3 Searching the full 85k from the laptop (O8)

| ID | Option | Cost | Verdict |
|---|---|---|---|
| **O8a** | `scripts/paperparse-corpus-remote …`: runs `paperparse-corpus` on the server through `ssh` and returns its JSON; settings in three environment variables (`PAPERPARSE_REMOTE`, `…_REPO`, `…_CORPUS`); Tailscale or plain SSH are both just the transport | ≈ 40 lines of shell, built in PKG-184 | **recommended and built**: trivial, no service to run, same JSON contract, so the skill works unchanged |
| O8b | a search service (HTTP or MCP) on the server | a daemon on a shared machine, auth, upkeep | not built; the later shared-service path with O6 |
| O8c | no full-corpus search from the laptop | — | what remains if SSH from the laptop is not possible |
| O8d | copy the full index to the laptop | 100+ GB, laptop RAM / GPU for query models | not chosen (U4); possible later with `pull` |

How O8a behaves: lexical, card, facet, citation and results tools need no GPU on the server and
always work. Dense lists and rerank need the query models up there
(`serve-model.sh query start`, one GPU for embedder + reranker); when they are not up the result
is lexical with a `degraded` note, exactly as today. Reads (`get-section`, `get-object`) go
through the same wrapper. Sessions of the agent protocol are kept on the laptop; only search and
graph calls go remote. What the user must provide: SSH from the laptop to the server.

### 8.4 Agent protocol (C30)

The large gains on paper finding come from the agent ([AR §0.3], [AR §10] row 6; estimates):
decompose the need into criteria, judge candidates per criterion, chase citations from papers
judged relevant, filter again. The model stays in control ([AR §9]).

- `FindRequest` gains `criteria`; the calling session judges each candidate card per criterion
  and records it (`judge`); `session expand` chases citations only from relevant papers with
  hub damping and fan-out caps; stop when a round adds nothing. No model call in our code.
- **G-AG:** protocol vs one-shot search on set-style queries, recall@50 against pooled
  judgments + ≥ 10 points, precision@20 not down by more than 5; run by a Claude Code subagent
  against the full index through O8a (or the sample if SSH is not available).

### 8.5 Skill and CLI (C21)

`paperparse-corpus search` gains `--target`, `--filter`, `--lists`; `graph …`, `cited-as`,
`find-results`, `session …`, `judge` are new subcommands. The skill
`skills/papers-corpus/SKILL.md` gets the commands, the remote wrapper as the way to reach the
85k corpus, and three rules: card text and tuples are model-written leads, quote records;
follow `references/find-papers.md` for "find papers" needs; stop when a round adds nothing.
Codex and Hermes use the same CLI ([D1 §6]).

---

## 9. Benchmarks

### 9.1 Along the way (each stage's report, $0)

inventory / identity: G-ING, title and abstract match, 50 worst, a 50-paper sheet · refs: G-REF ·
chunk: census · lex: G-LEX · embed: G-EMB, throughput, cut inputs · ann: G-ANN tuning table ·
enrich: G-KW1, counts, 40-row sheet · results: G-RES1 · bench: ladder, gates, latency.

### 9.2 Gold set first (C32), then the wider sets

**Core gold G150** — built on the pilot before any arm is compared; pooled judging of the top 20
of every variant by the local LLM. **The human part is an addition, not a gate on progress**
(U7): the audit sheets (30 queries with their pools = 20 %, plus 30 judged pairs) are written
at once; until they come back every table is labelled "unreviewed" and the choices are made on
the LLM-judged numbers; when they arrive, `audit-apply` re-scores and flags any choice that
flips.

| Bucket | n | Origin | Gold |
|---|---|---|---|
| G-a paper finding, citation-derived | 40 | citing sentences from our corpus, marker and names removed ([AR §7]) | the cited in-corpus paper |
| G-b paper finding, LitSearch | 30 | LitSearch queries whose gold papers are in the pilot corpus (gap filled from G-a) | as published |
| G-c evidence | 30 | QASPER / QASA questions on papers in the corpus (gap filled by generated T2) | evidence paragraph mapped to our record |
| G-d results | 50 | "results for task on dataset / language, metric" from sampled numeric cells; labels drafted by a Claude Code session, values checked against the stored cell | the table + the cell value |

**Wider sets:**

| ID | Set | Size (minimum to count) | Decides |
|---|---|---|---|
| QS-K | known-item | 1 000 | sanity (G-LEX) |
| QS-C | citation-derived, raw and LLM-rewritten | 400 (200) | paper-level gates; G-CC |
| QS-L | LitSearch overlap | all with gold in corpus (100) | paper-level gates; G-KW2 |
| QS-L′ | LitSearch on its own 64k corpus | 597 | model-only reference for embedder and reranker arms |
| QS-G | generated T1–T7, stratified by arXiv category | 700 (500) | record-level gates, keep rules |
| QS-Q | QASPER / QASA overlap | all available (150) | passage / section gates; header ablation |
| QS-S | SPIQA test-A overlap | all available (100) | figure / table keep rules |
| QS-R | results queries | 150 (50) | C28, G-RES2 |
| QS-U | **user-written, whenever they arrive** | 30–50 | added to every table as its own row and as a veto on later changes; no gate waits for it |

Probed and reported only: M3SciQA, CiteME. Not run here: PaperFindingBench, ScholarQA-CS2
(agent-level; [D1 §8]); BRIGHT, SciDocs, SciFact, TREC-COVID ([AR §7]).
Overlaps are unknown until `benchsets` runs; a set below its minimum is reported and does not
count. G-a, G-d, QS-C, QS-G, QS-R need no outside data, so every gate has a set.

### 9.3 Leakage controls (enforced in the runner)

1. A generator sees one record and its header, nothing else.
2. Query–source content-word overlap above 0.6 → one rewrite; results read by overlap band.
3. Questions answerable from title + abstract are dropped for record-level types; a results
   query containing its value is rejected.
4. **Citation hold-out:** the source context and every context from the same citing paper are
   removed from the `cited-*` lists; the citing paper's records are excluded from candidates.
5. **Keywords:** card and facet gains are decided on human-origin sets (G-a, G-b, QS-C raw,
   QS-L, and QS-U when present); LLM-written queries decide record-level gates only.
6. One version per work; source records only from papers that pass the title-match check.
7. Judge: local LLM, grades 0 / 1 / 2; a gold record graded 0 is flagged. When the user's
   agreement sheet arrives: kappa ≥ 0.6, else Opus adjudicates the pairs that decide a gate
   (≤ $4). Recall is reported against citation gold and against pooled judgments [AR §7].
8. Published sets may be in a model's training data; stated per arm.

### 9.4 Ladder (C18): one variable per step

| Step | Variants | Decides |
|---|---|---|
| 1 | `bm25-raw` → `bm25` | planner loss |
| 2 | `dense-exact-<arm>` for every arm (hosted arms on the laptop); dimension and int8 variants; the same on QS-L′ | **bake-off (G4)**, storage form |
| 3 | `nohdr` / `hdr` / `hdr_llm` on the winning local arm | header ablation (C31) |
| 4 | `dense-ann` × {A3, A7, A1} | G-ANN2, first-stage choice |
| 5 | `hybrid` = `chunk-bm25` + `chunk-dense` | G1, G2 |
| 6 | `+section`, `+context`, `+row-bm25`, `+row-dense` | keep rules of §4.2 |
| 7 | `+card0`; `+cited` | paper-level lists; G-CC |
| 8 | `+card1`, `+facet` | G-KW2 |
| 9 | `agg-sum3`, `prior` | defaults of §5.2 |
| 10 | rerank arms R-Q4, R-N8, R-Q8 × {50, 100, 200} against R-0 | G-RR |
| 11 | `find-results` vs row retrieval on QS-R | G-RES2 |

Metrics: `findbench/metrics.py` plus Recall@pool, Recall@100 and the top-20 failure rate;
paired bootstrap; per-stage latency for every query. G0–G3 keep their [FD §5.6] meaning.

### 9.5 Regression (C19)

`bench/regress/`: frozen query files, query vectors per embedder (no model needed), variants
file, `baseline.json`. `paperparse-findbench regress --index DIR` re-runs the non-rerank
variants in minutes on a CPU and fails when pooled nDCG@10 drops > 1.5 points, any slice > 4,
first-stage recall@100 < 0.95, or p95 latency rises > 50 %. Two baselines: the full release
(run on the server by the operator after `release` and after any later change there) and the
sample S2 (run on the laptop after every code change to chunker, planner, search or schema).

---

## 10. Procedure

1. **Laptop:** packages 170 → 185; the pinned vLLM installed in its own environment; the
   rehearsal runs the master runbook verbatim on the 38 fold papers with small models; tag
   `index-85k-r1`.
2. **Server, visit 1 (pilot):** install the pinned vLLM (separate environment); `init --config
   configs/index-85k-pilot.json`; all stages, all local arms and ablations (5–8 h on 8 GPUs
   [est.]); `release`; `gate pilot`; send back R0, B and the sample release S1.
3. **Laptop:** hosted comparison arms on S1 (each with its `--max-usd`); the bake-off table;
   G-KW3 by a Claude Code session. **Review:** local embedder and storage form, header form,
   rich records, table rows, first-stage index, reranker, keyword profile, tuples yes / no are
   fixed in `configs/index-85k-full.json`, committed, tag `index-85k-r2`. The user's queries and
   audits are folded in whenever they exist; nothing waits for them.
4. **Server, visit 2 (full):** `init --config configs/index-85k-full.json`; the same stage
   commands; the operator types no model name. Then G-PAR and G-REL on the full release, the
   full regression baseline, and the sample build S2 under the same config. Send back R0, B, S2.
5. **Laptop:** `pull` + verify S2; G-PAR and G-REL on the sample; `regress`; skill; the remote
   wrapper (O8a) pointed at the full index; G-AG.

Serving order on the GPUs (one role at a time): embedder arms → LLM (keywords, context
sentences, tuples, query generation, judging) → reranker arms → the `query` profile (embedder +
reranker of the chosen defaults) for the gates and for O8a.

---

## 11. WIP branches

| Branch | Needed? | In what form |
|---|---|---|
| `wip/pkg-163-enrich` | **yes**, by 177, 178, 182 | finished and merged as designed. Without it the release ships without `card1`, facets and tuples; everything else stands. |
| `wip/pkg-151-findbench-gold` | **partly**, by 180 | generator, filters and review sheet ported onto main; the LLM endpoint becomes a parameter; the corpus gate is the release, not the fold file. |
| `wip/pkg-156-lit-sources` | not for the build | later: provider edges; `lit search --from local` and `lit cites` picking up the new lists and parsed edges. |
| `wip/pkg-161-bulk` | no | the parse is done. |

## 12. Risks

| # | Risk | Mitigation |
|---|---|---|
| 1 | **The latest vLLM** is not the version anything here was run on. Per model, support is unverified: Qwen3-Embedding (pooling runner, last-token pooling, Matryoshka truncation), Qwen3-Reranker (score API needs model-specific template settings), Nemotron-3.5-Rerank-8B (may not load at all), Qwen3.8-27B (model support and schema-constrained output). A newer release can also change flags between implementation and the server run | version pinned in `serve/vllm.lock` with the working arguments; `serve-model.sh` refuses another version; each role is first run on the laptop with a small model; reference-vector / fixed-pair smoke before every stage; llama.cpp GGUF fallback per role; Nemotron falls back to the hosted comparison arm |
| 2 | Two vLLM environments on the server (0.17.0 for Chandra, the pinned one here) get mixed up | separate `PP_VLLM` directory; the version check in `preflight` and in `serve-model.sh`; Chandra is not started by any command of this plan |
| 3 | FTS5 too slow at 8 M even with the planner | measured at 2 M synthetic records on the laptop and on the pilot; O5 |
| 4 | Record counts far above planning (equations, rows, contexts) | census before GPU work; `equation_dense`; dense rows capped by rule |
| 5 | The laptop cannot run the chosen 4–8 B query models beside Qwen / Chandra | 0.6 B pair for development on the sample; full-corpus queries run on the server (O8a); hosted fallback |
| 6 | O8a depends on SSH from the laptop and on a free GPU on a shared server for dense + rerank | lexical, card, facet, graph and results tools work without a GPU; `degraded` says what ran |
| 7 | Published-set overlap too small | reported on the pilot; own-corpus buckets carry every gate |
| 8 | Leakage (citation contexts, same-model keywords) inflates gains | §9.3 rules 4 and 5, in the runner |
| 9 | Choices made on LLM-judged numbers flip when the user's audit arrives | `audit-apply` re-scores and lists flipped choices; the full config is a file, a changed choice is a re-run of the affected stages |
| 10 | Operator error or a half-finished stage | idempotent stages, lock, `verify`, rehearsal, expected output per command |
| 11 | Reference titles or citation mentions extracted badly | rates per style; automatic precision check; contexts must pass G-CC |
| 12 | Pilot results do not transfer to 85k (17× more candidates) | only the order of arms is taken from the pilot; absolute gates and the baseline are read on the full run |
| 13 | The sample's statistics differ from the full index, so a regression on the sample can miss a full-scale effect | the full baseline is re-run on the server after any change deployed there |
| 14 | Tuple labelling errors | grounded values only; G-RES2; rows remain the fallback |
| 15 | `wip/pkg-163-enrich` not finished in time | release without S10–S12; added in the next release |

## 13. User decisions (2026-11-27)

| # | Question | Decision |
|---|---|---|
| U1 | Keep / drop | **All components kept.** |
| U2 | Embedders | **Laptop development uses local embedders. The hosted arms (OpenAI 3-small, 3-large, Gemini) stay as comparison arms; approved within the caps, ceiling $56.** |
| U3 | Server | **Enough GPUs, hours, CPU, RAM and disk; reaches PyPI, Hugging Face, export.arxiv.org; keeps directories between visits.** Preflight checks stay. |
| U4 | What comes to the laptop | **The full index stays on the server.** Reports, benchmark results and a sample release come back (§8.1). Full-corpus search from the laptop: O8a (§8.3). |
| U5 | Query-time models | **Local through vLLM preferred; hosted as fallback only.** |
| U6 | Own corpus directory | **Yes.** |
| U7 | Queries and audits by the user | **Yes, later; the plan does not wait for them.** |
| U8 | Visits | **Two (pilot, then full).** |
| — | vLLM | **Latest stable at implementation time, recorded in the lockfile and the reports; Chandra parsing unaffected.** |

Still open, for information only (no package waits): whether SSH from the laptop to the server
is available for O8a (otherwise O8c applies), and whether a GPU may stay allocated there for
query-time models.

## 14. Not verified

- Every [est.] in §1 and §0.5; the composition of the 85k papers.
- The pinned vLLM's behaviour for pooling, scoring and Qwen3.8 models, and its speed against
  0.17.0; model ids and revisions.
- Hosted prices and availability (OpenAI large, Gemini, reranker twins).
- arXiv API batch size and pace; FTS5 load speed and latency at this size; the server's SQLite.
- First-stage recall on these vectors; HNSW build time at 8 M.
- Overlap and licences of LitSearch, QASPER, QASA, SPIQA, M3SciQA, CiteME with this corpus.
- How well reference titles and citation mentions can be extracted from Chandra's output.
- Whether an LLM-written context sentence beats the heading header ([AR §11]); whether
  co-citation / PPR add anything over agent-guided expansion ([AR §11]).
- Which query models fit on the laptop GPU beside Qwen; SSH reachability of the server.
- Numbers quoted from [AR] that it marks unconfirmed. All gate thresholds are judgement.
