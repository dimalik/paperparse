# paperparse — Design: indexing and retrieval (what is embedded, how it is ranked, how it is checked)

Date: 2026-11-24. Author: architect. Status: proposed; phase 1 is packaged
(`PKG-20261124-147`, `PKG-20261124-148`), held for the user's approval. Nothing here has been
built or measured; every expected gain is taken from the research and has to pass §6.

Evidence: `docs/RESEARCH-20261124-indexing.md` (cited **[IX §n]**),
`docs/RESEARCH-20261124-publish-serve.md` (**[PS §n]**), the Chandra output format
(`src/paperparse_ext/chandra/output.py`, schema `paperparse-chandra/1`), a read of
`/home/dimi/dev/alexandria` (`docs/paper-retrieval.md`, `tools/paper_retrieval/rerank.py`,
`cli.py`). Companion: `docs/DESIGN-20261124-publish-serve.md` (bundles, CLI, MCP).

---

## 0. Answer in short

- **What alexandria embeds today** [IX §1]: mostly one vector per paper (title, abstract, LLM
  summary, up to 5 claims), cut at 6 000 characters; its own processed papers add page-packed
  chunks of which only the first half is embedded. Dense only, no BM25; the reranker reorders
  the k results it is handed; no retrieval metric exists.
- **What to embed instead:** paragraph-aligned **passages of about 400 tokens that never cross
  a section**, each prefixed with a deterministic header `title › section path`. Plus one record
  per paper (title + abstract), per table, per display equation (with the sentences around it)
  and per figure (caption + description). Reference strings are kept out of the content index.
- **How to rank:** BM25 (SQLite FTS5) top 50 + dense top 50 → RRF (k = 60) → hosted
  cross-encoder rerank of 50 → k. The citation graph is a separate tool, never a score.
- **Models:** hosted stays (the research does not change that picture: cost is cents, the
  reasons are GPU contention and convenience). No model swap without a measured gain of
  ≥ 5 nDCG@10 points.
- **Store:** paperparse's corpus store becomes the one passage index; alexandria keeps its
  agent and its legacy metadata and reads the store through an adapter (§5).
- **First steps this week:** find out what alexandria really runs (`PKG-20261124-147`), then
  chunk + BM25 search over Chandra output (`PKG-20261124-148`).

---

## 1. What gets embedded

Input: one `paperparse-chandra/1` JSON. Only blocks in the reading flow (`order` not null) are
used; furniture, absorbed blocks (`merged_into`) and the title block are skipped.

### 1.1 Section path

Computed from flow order and heading levels: a block belongs to the last heading before it;
the path is the chain of enclosing headings, each written `"<number> <title>"` when the heading
has a number. The paper title is not part of the path. Blocks before the first heading have an
empty path.

### 1.2 Record kinds

| Kind | Body (stored, returned, quoted) | Embedded text = header + "\n" + … | Header | Dense | BM25 |
|---|---|---|---|---|---|
| `paper` | the abstract (blocks of role `abstract`, or the blocks under a heading "Abstract") | body | `title` | yes | yes |
| `passage` | consecutive `paragraph` / `list_item` / `code` / `other` blocks of one section, Markdown as written by the parser (inline math is already `$…$`); display equations inside the run are written `$$latex$$` | body | `title › section path` | yes | yes |
| `table` | caption + the full Markdown grid | caption + the first 30 data rows | `title › section path › Table` | yes | yes |
| `equation` | previous sentence + `$$latex$$` + next sentence (+ number when the parser has one) | body | `title › section path › Equation` | yes | yes |
| `figure` | caption + sub-captions + the parser's description (`alt`) | body | `title › section path › Figure` | yes | yes |
| `reference` | one bibliography entry, raw text | — | — | **no** | own FTS table, searched only on request |

Rules:
- **Passage size:** pack whole blocks up to 400 estimated tokens; a passage never crosses a
  heading; no overlap (boundaries are paragraphs). One block above 1 200 tokens is split at
  sentence ends. These are the existing `ChunkConfig` defaults and are not tuned further:
  chunk size explains 1–2 % of answer variance once a reranker reads the candidates [IX §2.1].
- The abstract is the `paper` record only; it is not repeated as a passage.
- Footnotes become `passage` records with the path `["Footnotes"]`.
- Captions belong to their table or figure record, not to passages.
- Every record carries `paper_id`, `section_id`, `section_path`, page, bbox, source block ids
  and a `text_sha256` of the embedded text (the re-embed signal).
- `chunk_id` is a hash of (paper, kind, first block or object id, ordinal): re-indexing the same
  parse gives the same ids.
- No LLM-written context sentence per chunk. The deterministic header is the free part of
  contextual retrieval [IX §2.1]; an LLM sentence is considered only if gate G1 fails.

Deferred kinds (they need data the parser does not produce yet): `citation_context` (needs
in-text citation links), `summary` / `insight` (needs a Qwen or Claude extraction pass;
RUN-STATE "DIRECTION CHANGE", step 3). Figure-crop image vectors stay deferred (11-20 R6).

### 1.3 Embedding

- One vector per record, **1024 dimensions** (Matryoshka truncation), L2-normalised, stored as
  float16: about 2 KB per record, ≈ 0.3 MB per paper.
- Documents are embedded without an instruction. Queries use one passage instruction
  ("Given a question, retrieve passages from scientific papers that answer it"). A second
  instruction for paper discovery is tried in §6 only if paper-level recall is the weak spot.
- Vectors live in `corpus.sqlite` (one row per record and model slug) and are also written
  into the bundle (`vectors/<slug>.f16.npy` + a JSON with model, dimension, chunk ids and
  text hashes), so mirrors never re-embed documents.
- Search is exact: one matrix product in NumPy. At 45 000 records per year this is
  milliseconds; no ANN index.
- **Model: not fixed here.** Rule: use the embedder that built alexandria's index if it is one
  of the two hosted families (Qwen3-Embedding → OpenRouter, $0.01/M; Nemotron-3.5-Embed-1B →
  DeepInfra, $0.015/M) [IX §3]. If `PKG-20261124-147` cannot determine it, start with
  Qwen3-Embedding-8B on OpenRouter because that key file already exists (question Q6).
  A model is a slug; a second slug can sit beside the first, so a swap is a re-embed
  (cents), not a migration.
- User decision 2026-11-24: start with OpenAI embeddings (text-embedding-3 family; exact model chosen in I2); re-evaluate later.

---

## 2. Ranking

```
query ─┬─► FTS5 bm25 (header weighted 2×), top 50 ──┐
       └─► query embedding ─► cosine, top 50 ───────┴─► RRF k=60 ─► top 50
                                                         ─► cross-encoder rerank (header + body, ≤ 2 000 chars each)
                                                         ─► top k records  (optionally grouped by paper: best record wins)
```

- **BM25** catches exact names, acronyms, numbers and LaTeX command names; FTS5 gives true
  BM25 in the same file [IX §2.2]. The query is tokenised to words and OR-joined, so
  punctuation can never be an FTS syntax error.
- **Rerank the pool, not the result.** 50 → k, on single records, never on a concatenated
  paper blob [IX §2.3].
- **Degradation is explicit.** No embedding key, no network, or the monthly cap reached →
  BM25 only. Reranker unavailable → RRF order. The output field `mode` says which ran.
- **Citation graph = tool** (`related`, publish/serve design §3). Graph scores are not fused
  into the ranking: one 2026 LitSearch experiment halved nDCG@10 by doing so [IX §2.6].
  Phase I3 builds in-corpus edges deterministically: DOI and arXiv ids found in a reference
  entry, else the normalised title of a corpus paper contained in the entry text.
  Alexandria's existing `ReferenceEntry` graph (104 309 entries) stays where it is and keeps
  serving its legacy papers.
- **Small-to-big:** a hit can be widened with `get-chunk` (neighbours) or `get-section`.

Not adopted, per the research [IX §2, §4]: late chunking, proposition indexing, RAPTOR trees,
ColBERT / multi-vector, page-image retrieval, LLM-guided chunking.

---

## 3. Cost

| Item | Volume | Cost |
|---|---|---|
| Embedding one paper | ≈ 13 k tokens | $0.00013–0.0002 |
| Embedding a year of papers (300) | ≈ 4 M tokens | **$0.04–0.06** |
| Embedding the 2 545 legacy alexandria papers at passage level | ≈ 33 M tokens | **$0.33–0.50** (voyage-4: ≈ $2) [IX §3] |
| Parsing those 2 545 papers first | ≈ 38 000 pages | laptop ≈ 72 h of GPU in batches, $0; Modal ≈ $130–250 or Datalab ≈ $115, both *estimates* [IX §4] |
| One query: embedding | ≈ 30 tokens | ≈ $0 |
| One query: rerank of 50 records | ≈ 25 k tokens | $0.0013 (Nemotron-3.5-Rerank-8B, $0.05/M) – $0.005 (Qwen3-Reranker-8B, $0.20/M) |
| A month of queries (150) | ≈ 4 M rerank tokens | **$0.2–0.8** |
| Evaluation: questions and judging by the local Qwen | — | $0 |
| Evaluation: Opus on disagreements only | ≤ 100 short calls | **≤ $3**, inside the recorded escalation budget |
| Evaluation: LitSearch through `mteb` (optional, model comparison only) | ≈ 20 M tokens | $0.2–0.4 |
| LLM context sentence per chunk | — | not done |
| **Steady state** | | **< $1 per month**; hard cap $2 per month in code |

---

## 4. Reconciliation with the 2026-11-20 design (§1 and §8 of it)

| 11-20 item | Status |
|---|---|
| R3 (RRF k = 60, 50 per list, rerank 50), R7 (schema units + deterministic header), R8 (embedding as a separate hosted pass), R9 (own eval before choosing models), R6 (no page-image index) | **Kept.** |
| R1 Postgres + pgvector; §1.3 tables; §1.5 hybrid SQL and HNSW settings; N2 live check | **Superseded** by one SQLite file and exact NumPy search. The code stays in the tree, unused. |
| R2 `tsvector` lexical side | **Superseded** by FTS5 BM25. |
| R4 embedder fixed to Nemotron-3.5-Embed-1B | **Superseded** by the rule in §1.3 (decided by what alexandria runs, then by the eval). 1024-d is kept. |
| R5 reranker A/B | **Kept**, runs on the §6 query set; first the template check (phase I2, task 1). |
| R10 inline-math dual form (`body` exact text layer, `text_embed` with LaTeX) | **Moot.** Chandra's Markdown already carries inline LaTeX, and body text is no longer the PDF text layer. One form. |
| §1.2 units `insight`, `citation_context`, parsed `reference` fields, `content_source` | **Deferred** (§1.2); the Chandra JSON has raw reference text and no citation mentions. |
| `src/paperparse_ext/store/chunker.py` | **Superseded.** It reads the old `paperparse.model.Document`. The new chunker reads `paperparse-chandra/1` and lives in `paperparse_ext/corpus/`. |
| N9 (embedding worker, eval set, reranker A/B) | **Replaced** by phases I2 and I3 below. |
| D1 hosted embeddings and rerank | **Kept, not re-asked.** |

---

## 5. Does paperparse feed alexandria's store, or replace it?

**Recommendation: replace alexandria's dense sidecar as the passage index; do not feed it.**

- *Replace* means: the paperparse corpus store is the one index of paper content. Alexandria
  keeps what it is good at (the retrieval agent, budgets, artifacts, external OpenAlex /
  Semantic Scholar search, its legacy metadata and citation graph) and gets a thin retriever
  adapter that queries the store. Nothing is written into alexandria's database.
- *Why not feed:* alexandria's managed corpus has strict generation contracts (validated page
  renders, byte-reproducible crops, claim coverage); an importer for foreign parses is more
  work than the adapter. And after importing, its index would still need the same five fixes
  (truncation, header, BM25, over-fetch, reference separation) that the new store has by
  construction [IX §4, fixes 1, 3, 4, 5, 6]. That is two indexes to fix and to evaluate.
- *Transition:* alexandria's paper-level sidecar keeps serving the 2 545 legacy papers until
  they are parsed (phase I5, optional). Two cheap alexandria-side fixes are still worth doing
  for those papers: the reranker template (if phase I2 task 1 confirms the mismatch) and
  over-fetch-then-rerank [IX §4, fixes 2, 3].
- *Gate:* the sidecar is retired for a paper set only after gate G5 (§6).
- Identity: papers are matched by PDF sha256, then DOI / arXiv id.

This needs the user once: question Q5.

---

## 6. Evaluation plan

Retriever only, no agent, deterministic. Tools: `ranx` or `pytrec_eval`; qrels and run files
are kept in the repo. Statistics: paired bootstrap, 95 % interval; with about 100 queries a
difference under 3 nDCG@10 points is treated as noise [IX §5.2].

**Corpus:** at least 50 parsed papers; start with the 38 fold PDFs already on disk
(`~/dev/paperparse-recovery/pkg114-work/folds/pdfs/`), then the user's own papers (Q7).

**Queries (100–130):**

| Part | Size | Built from | Label | Cost |
|---|---|---|---|---|
| B. Generated passage questions | 60, stratified: 40 passages, 10 tables, 10 equations | local Qwen writes one question per sampled record; a second local pass drops questions answerable without the record | that record; same-section records count as partial | $0 |
| A. Citation contexts | up to 40 | sentences that cite another corpus paper (numeric `[n]` markers only, resolved through the phase I3 edges), marker and author names stripped | the cited paper | $0 |
| C. Real queries | 20–30 | queries from alexandria run artifacts plus a few written by the user; top 10 of every variant pooled and judged by local Qwen; disagreements to Opus | graded | ≤ $3 |

**Variants, one variable each:** (1) BM25 → (2) dense → (3) hybrid RRF → (4) hybrid + rerank.
Optional, only if a gate fails: header off, 200 / 800-token passages, a second embedder.

**Gates:**

| Gate | Measured on | Go | No-go action |
|---|---|---|---|
| G0 sanity | part B, BM25 | Recall@50 ≥ 0.80 | fix the chunker or the query tokeniser before anything else |
| G1 candidate recall | hybrid, before rerank | Recall@50 ≥ 0.90 on part B and ≥ 0.80 (paper level) on part A | read the misses; then try header variants or an LLM context sentence; a model swap comes last |
| G2 dense earns its place | hybrid vs BM25 | + ≥ 3 nDCG@10 points or + ≥ 5 Recall@50 points, interval excludes 0 | BM25-only becomes the default; embeddings are dropped |
| G3 rerank earns its place | (4) vs (3) | + ≥ 3 nDCG@10 points, interval excludes 0, and median latency ≤ 2 s | ship without a reranker |
| G4 model swap | second embedder or reranker vs first | + ≥ 5 nDCG@10 points | keep the first model |
| G5 replace alexandria's sidecar | papers present in both; parts A + C; alexandria measured through `examples/paper_dense_retrieval_mwe.py` | paper-level Recall@10 not below alexandria's (interval), and the returned record contains the answer for ≥ 80 % of part B | keep both; feed is reconsidered |
| Cost | ledger | < $1 per month at normal use | lower the rerank pool to 30 |

---

## 7. Build plan

Each phase is useful on its own. Only I1 is packaged.

| Phase | Tasks | Result |
|---|---|---|
| **I1 — this week** | **Task 1 (`PKG-20261124-147`): find which embedding and rerank models alexandria runs** (`alexandria paper-index inspect` or the manifest; read-only) and write them into §9. Task 2 (`PKG-20261124-148`): Chandra-JSON chunker, SQLite schema, FTS5 BM25 search, `index` and `search` commands. | Lexical search over parsed papers; the facts I2 needs. $0. |
| I2 | **Task 1: is the reranker prompt-template mismatch real?** Take the served rerank model id from §9; score 30 (query, relevant record, random record) triples through that endpoint with alexandria's wrapper (`rerank.py:17-27`) and with the model's own reference format; the mismatch is real if the served model is not an mxbai-rerank-v2 model and the reference format is not worse. Fix alexandria's template only then. Task 2: one paid probe call each to confirm the hosted embedding and rerank endpoints and prices. Task 3: embedding pass with `text_sha256` skip, vectors in SQLite and in bundles, spend ledger with the $2 cap. Task 4: dense + RRF + rerank in `search`, with the `mode` field. | Hybrid search. Needs credit on the provider account (Q6). |
| I3 | Eval set parts B and C, the four variants, gates G0–G3; deterministic in-corpus citation edges and the `related` tool; then part A. | Numbers; go / no-go on dense and rerank. |
| I4 | Alexandria retriever adapter over the corpus store; over-fetch fix in alexandria; gate G5. | One index behind alexandria's agent. Needs Q5 and Q8. |
| I5 (optional) | Parse and index the legacy papers in overnight laptop batches; retire the sidecar per G5. | Body text for the 2 545 papers. |

GPU: I1 needs none. I3's question generation uses the local Qwen, which is the GPU's default
state; parsing more papers for the eval corpus needs the Chandra swap first
(`scripts/chandra-up.sh`). The two never run together.

---

## 8. Open questions (defaults apply unless the user says otherwise)

| # | Question | Default |
|---|---|---|
| Q5 | Replace alexandria's dense sidecar with the paperparse corpus store as the one passage index (alexandria's agent reads it through an adapter), instead of importing parses into alexandria's store? | **Yes, replace**; the sidecar stays for legacy papers until gate G5. |
| Q6 | Embedding / rerank provider. OpenRouter with the existing key (Qwen3-Embedding-8B; the account is at $0 and returned HTTP 402 on 2026-11-23, so it needs about $5 of credit), or a new DeepInfra key (Nemotron 3.5 line, the 11-20 choice)? | **OpenRouter + Qwen3**, unless `PKG-20261124-147` finds that alexandria's index was built with a Nemotron embedder. |
| Q7 | Where do alexandria's database, dense index and the PDFs live (machine and path)? No index was found on this laptop by the research. | The developer searches the laptop (read-only). If nothing is found, the package prints the one command for the user to run where alexandria lives. Eval corpus starts with the 38 fold PDFs. |
| Q8 | `/home/dimi/dev/alexandria` has no `.git` directory. Where should alexandria changes (template fix, over-fetch, adapter) be made? | **No edits to alexandria** until the user names the canonical checkout; phases I1–I3 only read it. |

## 9. Resolved facts (filled in by `PKG-20261124-147`; do not guess)

| Fact | Value | Source |
|---|---|---|
| Alexandria corpus database path (hash only) and paper count | not found on this machine | not found on this machine |
| Dense index: schema version, `embeddingModel`, `embeddingDimension`, record count | not found on this machine | not found on this machine |
| Dense index: `buildConfig` (`max_text_chars`, claim limit), `queryTemplateSha256` | not found on this machine | not found on this machine |
| Embedding endpoint: host class (localhost / LAN / hosted) and served model ids | not found on this machine | not found on this machine |
| Rerank endpoint: host class and served model ids | not found on this machine | not found on this machine |
| Is the served reranker an mxbai-rerank-v2 model? | not found on this machine | not found on this machine |

To resolve (run on the machine where alexandria is deployed; neither command needs a key):

```bash
ALEXANDRIA_PAPER_DATABASE_URL=/path/to/prisma/dev.db \
ALEXANDRIA_PAPER_DENSE_INDEX=/path/to/.paper_index/local_dense \
  uv run alexandria paper-index inspect
curl -s --max-time 5 <origin of ALEXANDRIA_RERANK_URL>/v1/models
```

## 10. Not verified

- That OpenRouter serves Qwen3-Embedding-8B and a reranker at the quoted prices (secondary
  source [IX §3]); phase I2 task 2 checks it with one call each.
- That alexandria's reranker wrapper is the mxbai-rerank-v2 reference template (community copy
  only [IX §7]).
- All expected gains. The Anthropic numbers (−35 % / −49 % / −67 % failed retrievals) are for
  LLM-written context on other corpora [IX §2.1].
- How many in-corpus citation pairs a 50-paper corpus yields for eval part A; it may be few.
