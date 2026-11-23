# paperparse — Design: retrieval store, team deployment, model swap and escalation

Date: 2026-11-20. Author: architect. Status: design accepted for the packages listed in §7;
everything in §8 waits for a user decision or for a free GPU window.

Amended 2026-11-20 after the review of run rde-20261120 (verdict: approve-with-changes):
§1.5 (dense-search SQL), §4.7 (failed submissions), §6 (`types.py` → `models.py`), §7.1
(fix-up packages), §8 (gates), §9 (user decisions recorded).

Evidence base (no web access was used for this document):
- `docs/RESEARCH-20261120-retrieval-deploy.md` — cited as **[RD §n]**
- `docs/RESEARCH-20261120-models-escalation.md` — cited as **[ME §n]**
- `docs/DESIGN.md` (§0–§34), `docs/DESIGN-ADDENDUM-vlm-first.md`, `docs/BASELINES.md`,
  `src/paperparse/model.py`, `src/paperparse/config.py`, `src/paperparse/llm/client.py`

Numbers copied from the research briefs keep the briefs' reliability markers; most benchmark
numbers there are vendor self-reports. Nothing below was measured for this document.

---

## 0. Constraints that shape everything here

**C1 — The parsing core is frozen for this work.** A separate parsing-quality stream is running
live benchmark runs. Its `live.sh` scripts refuse to start (exit 3) when
`find src/paperparse -name '*.py' | sha256sum` differs from a stored hash, and three test files
pin the default `Config.config_hash()`. Consequence, binding for every package of this design:

- No file under `src/paperparse/` is created, edited or deleted. Not even a new module.
- No change to `Config`, `Document` (`model.py`), prompts, `pyproject.toml`, `tests/`, `bench/`.
- New code lives in a **sibling package `src/paperparse_ext/`** (importable without reinstall:
  the editable `.pth` points at `src/`). New tests live in **`tests_ext/`**, which the default
  `pytest` run (`testpaths = ["tests"]`) does not collect, so the other stream's suite counts
  do not move.
- No `pip install` into the shared `.venv`; the packages use only what is installed
  (pydantic, pymupdf, pillow, numpy, pyyaml, stdlib).
- No request to the LLM server at `localhost:9931` (repeatable runs need a single client).

Hooks into the core (§2.4, §4.7) are listed as deferred, narrow changes to be coordinated with
the parsing stream after its freeze lifts.

**C2 — Project convention.** The VLM decides roles, order, equations and tables; rules are for
deterministic facts and fallback (addendum §20 P4′, P10). Applied here: *difficulty* flags are
built only from facts the pipeline already records (validation results, grounding shares,
diagnostics); *importance* uses deterministic facts (cross-reference counts, equation numbers)
and VLM-produced insight evidence. No keyword rule such as "caption contains 'results'".

**C3 — Characters come from the text layer (P1–P3).** An escalated answer is model-generated
text. It never replaces document text silently; it is stored beside the document with its
provenance and is validated against the text layer before it may be used (§4.6).

**C4 — GPU.** The Qwen VLM uses 22.6 of 24.5 GB [RD §0, measured]. No 8B embedder or reranker
can be co-resident. Embedding is a separate pass.

**C5 — Secrets and money.** The OpenRouter key lives in `~/.config/paperparse/openrouter.env`;
code reads keys only from environment variables at request time, never prints, logs, caches or
stores them. `op` is never invoked. No package in §7 makes a paid or networked call.

---

## 1. Retrieval store (request item 1)

### 1.1 Decisions

| # | Decision | Rationale |
|---|---|---|
| R1 | **Postgres + pgvector** is the one database. | The Document JSON maps onto relational tables; the citation graph is SQL joins; filters are `WHERE`; backup is `pg_dump`; one service for 3–10 users [RD §0.4, §3]. LanceDB is the fallback if multi-vector experiments are wanted; Qdrant only if retrieval outgrows Postgres. |
| R2 | **Lexical side: built-in `tsvector`** now. ParadeDB `pg_search` (true BM25, AGPL) is an upgrade to be judged on our retrieval eval. | Zero extra extension to operate. `tsvector` is not true BM25 [RD §3]; the lexical side is a complement for exact terms, symbols and acronyms [RD §2], so start simple and measure. |
| R3 | **Fusion: RRF** over the lexical and dense lists (k = 60, top 50 each), then rerank top 50–100. | Standard; contextual embeddings + BM25 cut failed retrievals 49 %, 67 % with rerank [RD §0.5]. |
| R4 | **Embedder: Nemotron-3.5-Embed-1B**, Matryoshka-truncated to **1024-d**, stored as `halfvec(1024)`. | Stays on the Nemotron line the user already trusts; text vectors share the space of Nemotron-3-Embed-1B, so existing indexes stay valid [RD §0.1]. pgvector's HNSW index takes at most 2,000 dimensions for `vector` and 4,000 for `halfvec` (prior knowledge, to be confirmed at install), and 1024-d halves storage: about 0.3 GB per 1,000 papers [RD §3]. The dimension is a DDL parameter and each embedding model gets its own table, so this is reversible. |
| R5 | **Reranker: not chosen yet.** A/B Nemotron-3.5-Rerank-8B against Qwen3-Reranker-8B on our own queries. | Nemotron leads on ViDoRe v3 (67.56 vs 66.03) but a community comparison puts it below Qwen3-Reranker-8B on text-only BEIR (63.18 vs 65.11) [RD §0.1]. Paper chunks are text. |
| R6 | **No page-image late interaction as the main index.** Single-vector image+text embeddings of **figure and table crops** only. | paperparse already yields exact text, table grids and LaTeX. The best late-interaction model is CC-BY-NC and about 19 MB per page [RD §0.2]. |
| R7 | **Chunk by schema object**, each with a deterministic header `title › section path › object label`. | Anthropic's contextual retrieval, with the context taken from our structure instead of an LLM call [RD §0.5, §2]. Chunk-size tuning explains only 0.9–2 % of answer variance [RD §2]; do not over-invest there. |
| R8 | **Embedding is a separate pass** after parsing: VLM unloaded, or the hosted Nemotron API. Queries must use the same embedder as the index. | C4. About 15 M tokens per 1,000 papers, under $1 hosted [RD §0.3]. Local-vs-hosted is a user decision (paper text leaves the machine). |
| R9 | **Build a 50–100 query eval from our own corpus** before picking the reranker or changing chunking. | No public leaderboard answers "best for our papers"; no independent Nemotron 3.5 numbers on LitSearch/SciDocs exist [RD §1.3, §5]. |
| R10 | **Inline math: dual form** (PKG-129; CP10b clause 8, non-commercial use, best quality). A chunk's `body` stays the exact text layer (what search returns and what is quoted); its `text_embed` (embedded, and the source of `tsv`) carries each guard-verified inline math range as `$latex$`, as display equations already carry `$$latex$$`. Passage and paper (abstract) chunks only. Key `ChunkConfig.inline_math: text \| latex`, default `latex`; `text` reproduces the pre-PKG-129 chunks byte for byte. No schema change. | **A prior, unmeasured** (no retrieval eval exists yet; N9 decides). (1) The text layer of inline math loses meaning: flattened scripts (`x2`), accent and operator glyph debris (`bx` for `\hat x`, `P` for `\sum`); the LaTeX is checked against that text by the guard and restores the structure. (2) Embedding models read LaTeX as the usual written form of math in papers, so a passage has one notation for inline and display math. (3) Only math ranges change; every prose word and every digit sequence is the same in both forms (guard rule), so the lexical side loses only glyph debris and gains command names (`theta`, `sum`). (4) `body` stays byte-exact, so quoting, highlighting and "no text-layer word vanishes" are untouched. (5) Every size decision is made on the exact text, so chunk ids, bodies and block ids are equal under both values and the A / B is a one-line change; `text_sha256` and `n_tokens_est` follow `text_embed` and change where a string was substituted (the re-embed signal), and `text_embed` has no size cap of its own (N9's worker truncates or re-checks). Provenance: a chunk with a substitution has `meta.inline_latex = {n, model}`. |

### 1.2 Retrieval units (the chunker)

One unit per schema object [RD §2]. `text_embed = header + "\n" + body`; the lexical index
uses the same text. Exception (R10, PKG-129): under `inline_math: latex` (default) the
`text_embed` of passage and paper chunks writes guard-verified inline math as `$latex$`, while
`body` stays the exact text; a passage unit too long for one chunk keeps the exact text.
Under both values chunk ids, `body` and block ids are equal; in a chunk with a substitution
`text_embed`, `text_sha256`, `n_tokens_est` (estimated on `text_embed`) and `meta` differ, and the
changed `text_sha256` is the re-embed signal. Sizing uses the exact text only, so `text_embed`
under `latex` has no upper bound of its own (on the open folds a chunk grew by at most ~105
estimated tokens): the embedding worker (N9) must truncate or re-check against its model's
limit.

| Kind | Body | Notes |
|---|---|---|
| `paper` | abstract | paper-level search; optional SPECTER2 vector later for "related papers" |
| `insight` | one insights claim | flagged `generated = true` (LLM-written, not paper text) |
| `passage` | consecutive body blocks of one section, about 400 tokens, never crossing a section | `continues_to` chains stay together; display equations inline as `$$latex$$` |
| `table` | caption + Markdown grid (long tables truncated in the chunk; the full grid stays in the stored Document) | `needs_image_vector = true` |
| `equation` | previous sentence + LaTeX (+ number) + next sentence | dense models are weak on math-dominant text; pairing LaTeX with prose is the cheap fix, the lexical index catches exact symbols [RD §2] |
| `figure` | caption + figure text | `needs_image_vector = true` |
| `citation_context` | the citing sentence + the cited reference's title | answers "who cites X for Y" |
| `reference` | parsed fields | plus one citation-graph edge per reference |

Every unit carries `paper_id`, `section_id`, pages, a bbox and its object id, so a hit can be
highlighted on the PDF page. Every unit also carries **`content_source`**: `local`, or
`escalated:<provider>/<model>` when an accepted escalation overlay supplied the LaTeX or grid
(§4.6). This is where escalation provenance becomes visible to users.

### 1.3 Tables

```
paper(paper_id PK, source_sha256 UNIQUE, title, authors jsonb, abstract, n_pages,
      model_tag, config_hash, pipeline_version, document jsonb, ingested_at)
chunk(chunk_id PK, paper_id FK, kind, ordinal, section_id, section_path text[],
      page_start, page_end, bbox real[], object_id, block_ids text[],
      header, body, text_embed, text_sha256, content_source, generated,
      needs_image_vector, meta jsonb, tsv tsvector GENERATED)
reference_edge(paper_id FK, ref_id, ref_index, title, doi, arxiv_id, n_mentions,
               cited_paper_id FK NULL)            -- citation graph
embedding_model(slug PK, model_tag, dim, created_at)
chunk_embedding_<slug>(chunk_id FK, modality 'text'|'image', embedding halfvec(<dim>),
                       text_sha256, embedded_at, PK(chunk_id, modality))   -- HNSW, cosine
```

- `paper_id` = first 16 hex of the PDF sha256; `chunk_id` is a hash of
  (paper, kind, object key, ordinal). Re-ingesting a re-parsed paper keeps the ids of unchanged
  chunks.
- An embedding row stores the `text_sha256` it was computed from. "Pending" = no row, or a
  different hash. A changed chunk (re-parse, or a newly accepted overlay) is re-embedded; nothing
  else is.
- The full Document JSON is kept in `paper.document`. The chunks are a derived view and can be
  rebuilt at any time.
- One embedding table per model slug. A model change (Nemotron 3.5 → next) is a new table plus a
  backfill; queries switch slug when the backfill is complete.

### 1.4 What "newer and better than Nemotron RAG" amounts to

Per [RD §1]: the newer option on the same line is Nemotron 3.5 (released 2026-10-20/21), which
is the recommendation. Alternatives recorded for the eval, not adopted: Qwen3-Embedding /
Qwen3-Reranker (official GGUF, would run under llama.cpp), Tencent EVIE (best open page-image
retriever, single vector), SPECTER2 for paper-level similarity. The gain expected from the
design is structural (schema units, headers, hybrid, rerank, citation contexts), not from a
different embedder.

### 1.5 Amendment (review of R6): the hybrid query's dense half

The hybrid-search statement specified in package R6 ranked the dense side with a window
function over the whole eligible set (`row_number() OVER (ORDER BY distance, chunk_id)`, then
`ORDER BY rank LIMIT k`). pgvector's HNSW index can only serve a query whose ordering is the
bare distance, ascending, with a `LIMIT`; the R6 form computes and sorts every distance. It
also ranked embeddings whose text had changed since they were computed. The statement below
replaces it and is the authoritative text (`<T>` = `chunk_embedding_<slug>`, `<filters>` = the
optional kind and paper filters). Implemented by package F3 (§7.1).

```sql
WITH lex AS (
  SELECT c.chunk_id,
         row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q) DESC, c.chunk_id) AS rank
  FROM chunk c, websearch_to_tsquery('english', %(query_text)s) q
  WHERE c.tsv @@ q<filters>
  ORDER BY rank LIMIT %(k_lex)s),
dense_nn AS MATERIALIZED (
  SELECT e.chunk_id, e.embedding <=> %(query_vec)s::halfvec AS dist
  FROM <T> e JOIN chunk c ON c.chunk_id = e.chunk_id
  WHERE e.modality = 'text' AND e.text_sha256 = c.text_sha256<filters>
  ORDER BY e.embedding <=> %(query_vec)s::halfvec
  LIMIT %(k_dense)s),
dense AS (
  SELECT chunk_id, row_number() OVER (ORDER BY dist, chunk_id) AS rank
  FROM dense_nn),
fused AS (
  SELECT chunk_id,
         coalesce(1.0 / (%(rrf_k)s + lex.rank), 0) + coalesce(1.0 / (%(rrf_k)s + dense.rank), 0) AS score
  FROM lex FULL OUTER JOIN dense USING (chunk_id))
SELECT c.chunk_id, c.paper_id, c.kind, c.header, c.body, c.page_start, c.bbox,
       c.object_id, c.content_source, f.score
FROM fused f JOIN chunk c USING (chunk_id)
ORDER BY f.score DESC, c.chunk_id LIMIT %(limit)s
```

- `dense_nn` selects the candidates in the index-usable shape; `dense` assigns ranks and the
  deterministic tie-break over at most `k_dense` rows. Rows at exactly equal distance at the
  cut are chosen by the index, not by `chunk_id`.
- `e.text_sha256 = c.text_sha256` keeps stale embeddings out of search until the embedding
  pass has replaced them.
- The filters sit in `lex` and `dense_nn`. `kinds=[]` is an error, not an empty result.
- **Session settings, same transaction, before the query.** An HNSW scan returns at most
  `hnsw.ef_search` candidates (default 40, maximum 1000), so
  `SET LOCAL hnsw.ef_search = max(k_dense, 40)` is required; without it `k_dense = 50` silently
  yields 40. The `WHERE` conditions of `dense_nn` are applied after the index scan, so a
  selective filter can starve the dense list: with a kind or paper filter also
  `SET LOCAL hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8.0; `relaxed_order` is
  sufficient because `dense` re-sorts by distance). The helper
  `hnsw_settings_sql(k_dense, iterative=...)` returns these statements; `k_dense` is limited
  to 1..1000.
- None of this has run on a live server yet; see the "At N2" gate in §8.

---

## 2. Qwen swap: a model profile plus a re-validation harness (request item 3a)

### 2.1 Position

Qwen4-27B is announced but has no weights, card, licence or date; "within days" rests on one
blog's extrapolation [ME §0.1, §A.1]. llama.cpp support is the real gate: days if the 27B keeps
the Qwen3.8 architecture, weeks if it takes the Qwen4 MoE + n-gram-embedding design [ME §A.2].
So there is no plan around a date. A swap must cost one script run plus one benchmark run.

### 2.2 What is model-specific today

| Assumption | Where it lives now | Risk on a new model [ME §A.3] |
|---|---|---|
| Model tag (also the LLM cache key) | `Config.llm.model_tag` | none: a new tag isolates the cache, both models coexist |
| Thinking switch | hardcoded `chat_template_kwargs.enable_thinking` in `LLMClient._body` | name may change; `<think>` text may leak into JSON answers |
| Sampling (temperature 0, top_p 0.95, top_k 20, seed 0) | hardcoded in `_body` | usually portable |
| bbox convention `bbox_2d` on a 0–1000 grid | prompt text and stage code | Qwen models are inconsistent (0–1, 0–1000, raw pixels) |
| Image tokens per page at 144 dpi | implicit in context and time budgets | a new vision encoder changes patch size |
| `finish_reason = length` signals truncation | `LLMTruncated`, table retry logic | must still hold |
| GGUF + mmproj pair, chat template in the GGUF | server start-up | community GGUFs ship stale templates |

### 2.3 Design

- **`ModelProfile`** (YAML in `profiles/<tag>.yaml`): tag, family, GGUF and mmproj names,
  licence, thinking switch, bbox scale, sampling, minimum context, recorded baselines
  (seconds per page, image tokens per page), and a `config_overrides` fragment from which a
  bench `--config` YAML is generated.
- **`swap_check`**: runs the [ME §A.3] checklist against a live server and writes a report:
  server properties and template, thinking off without leak, thinking on separated,
  JSON-schema obedience, **bbox scale auto-detection** on a generated page with known boxes
  (IoU under each of the three scales), image tokens per page, speed, truncation signal.
  It ends with the exact benchmark commands to run; it does not run the benchmark.
- **Outcome rule.** If every check passes with the profile equal to the current assumptions,
  the swap is config-only: a YAML with the new `llm.model_tag`, then the normal acceptance
  protocol of the parsing stream (dev + dev2, DESIGN §28/§33) on `vlm_markdown` and `paperparse`,
  compared per test type (`equation`, `table_cell`, `table_shape`, `order`, `figure`). If a
  check fails, the report names which hardcoded assumption broke, and that one becomes a narrow
  core hook (§2.4).
- Confirm the licence before redistributing outputs or weights (Qwen3.8-27B is Apache-2.0;
  Qwen4 unknown) [ME §A.1].

### 2.4 Deferred core hook (not packaged; needs the parsing stream)

`LLMConfig.profile: str | None` → `LLMClient._body` takes the thinking kwarg and sampling from
the profile; the page-layout stage converts boxes by the profile's scale. Excluded from
`config_hash` only if it changes no request byte for the current model. Written only when a
`swap_check` report shows it is needed.

---

## 3. Deployment for a small team at least cost (request item 2)

| Phase | Setup | Monthly cost | When |
|---|---|---|---|
| **A (now)** | Everything on the user's machine: Postgres, a small search API, llama.cpp. Access through **Tailscale**; the API sits behind `tailscale serve` and trusts the `Tailscale-User-Login` header. | **$0** up to 6 users [RD §4.1] | default |
| **B (when the laptop stops being an acceptable server)** | **VPS** for Postgres + API; parsing stays on the local GPU and pushes results up; query embeddings from the hosted Nemotron API; **Cloudflare Tunnel + Access** (free up to 50 users), origin validates the Access JWT. | about €9–36 VPS + under $5 embeddings [RD §4.1] | on user decision |
| C (optional) | B plus serverless GPU (Modal/RunPod) for parsing bursts. | roughly $0.08–0.25 per 15-page paper, unmeasured [RD §4.1] | only if local parsing becomes the bottleneck |

Rules for both phases [RD §4.2]: never expose the Postgres or llama.cpp ports (bind to localhost
or the tailnet); never use Tailscale Funnel for this service; per-user API tokens for scripts;
nightly `pg_dump` off the box; keep pgvector patched.

GPU scheduling in phase A (C4): parsing, embedding and reranking cannot share the GPU. Parsing
runs as a queue; the embedding pass runs when the VLM is unloaded (or hosted); the reranker is
either hosted or a small local model. The search API itself needs no GPU when query embeddings
are hosted. This is why "hosted embeddings yes/no" is the main deployment decision (§9).

Why not more: Milvus, Vespa or a Kubernetes stack are over-built for 3–10 users [RD §3].
Hetzner restricted new cloud customers in 2026-06 [RD §4.1]; keep a second VPS vendor in mind.

Not packaged now: the search API, the embedding worker, and any provisioning. They depend on
the decisions in §9.

---

## 4. Escalating hard pages and regions (request item 3b)

### 4.1 Goal and stance

Some regions are both hard for the local model and important: a page of equations, a dense
results table. For those, keep the evidence (page image, crop, text layer, local answer, the
reason) so that a better model can be asked later: lazily, on demand at query time, or in a
batch. Stance, from the evidence:

- **A frontier call is not an obvious quality win.** No published document-parsing benchmark
  covers Fable 5.2, Opus 5.5, GPT-6.x Astra or Gemini 4. On the previous generation, frontier
  generalists scored below 1B-class specialists on formulas and tables (for example Gemini 3 Pro
  CDM 95.99 / TEDS 89.15 against 97.53 / 94.76 for PaddleOCR-VL-1.6) [ME §0.2, §B.2].
- So the ladder has a **local specialist tier first**, every tier is chosen **by our own bench**
  (§4.8), and until that bench exists **nothing is sent automatically**. A flagged region is
  served as its image plus the local answer, marked low-confidence. That already delivers the
  user's "keep the page as an image".

### 4.2 Flagging: is this region hard, and does it matter?

A post-pass over the finished Document JSON and the PDF. No LLM call, no change to the pipeline.
Two independent axes.

**Difficulty** — evidence that the local answer is unreliable. All of it is recorded by the
pipeline already:

| Signal | Source in the Document | Item |
|---|---|---|
| LaTeX missing, or glyph validation failed / below threshold | `Equation.latex`, `.validated`, `.validation_score` (agreement with the text layer) | equation |
| LaTeX failure diagnostics | `equation_latex_failed`, `equation_unvalidated` | equation |
| Two transcription views disagree | `Table.flags` contains `inconsistent` | table |
| Cells not found in the text layer | share of `Cell.grounded == False` | table |
| The table needed the invalid-grid re-query | `Table.flags` contains `requeried` | table |
| The local model produced no usable table at all | `tables_failed`, `table_invalid`, `table_missing` | page |
| Layout answer rejected, rule fallback used | `page_layout_fallback` | page |
| Text layer suspect or absent | `Page.text_layer != "native"` | page |
| Density: "a page of equations", a very large table | count of equations on the page, count of cells | page |

Thresholds are config knobs with generic defaults (the equation threshold mirrors
`equations.min_validation`, the ungrounded share mirrors `1 − tables.agree_frac`). They are
calibrated on the dev split only, by checking flags against failing `equation` / `table_cell`
/ `table_shape` tests (§8, N3); never on the blind splits (P13).

**Self-reported uncertainty** is deliberately *not* a signal today. The prompts do not ask for
it, the prompts belong to the parsing stream, and VLM self-reports are weak evidence compared
with the validation checks above. The reason-code scheme leaves room for it: if a prompt later
returns an `unsure` field and the stage records it as a diagnostic, it becomes one more
difficulty reason without a format change.

**Importance** — deterministic facts plus VLM judgement, no keyword rules (C2):

| Signal | Source |
|---|---|
| How often the text points at the object | count of `XRef.target_id == object` |
| The equation is numbered (authors number what they refer to) | `Equation.number` |
| The VLM used it as evidence for a claim or a result | `Insights` evidence naming the table or the equation's block |
| The object sits in an appendix (lowers priority) | `Section.kind == "appendix"` |

Priority is a transparent three-level rule (`high` / `normal` / `low`), not a learned score:
`high` when the object backs an insight or result, or is cross-referenced at least twice; `low`
for an appendix object nobody references; `normal` otherwise. A flagged item always lists its
reason codes, so every decision can be audited.

A later, optional VLM question ("which tables and equations carry the paper's main result?")
would be a better importance signal. It is a prompt change and therefore belongs to the parsing
stream; the reason-code scheme accepts it unchanged.

### 4.3 What is stored (so escalation can be lazy)

Per paper, content-addressed by the PDF hash, written only for pages that have a flagged item:

```
<store>/<sha256[:16]>/
  manifest.json            source hash, model_tag, config_hash, items[], pages[]
  pages/p003.png           page image, 200 dpi, long edge capped at 2,576 px
  pages/p003.txt           the page's text layer, block by block with ids and roles
  crops/eq-012.png         300 dpi crop of the region (when it has a real box)
  local/eq-012.json        the local model's answer (the Equation / Table object)
```

- 2,576 px is the long-edge limit of Anthropic's high-resolution image tier [ME §B.3]; a letter
  page at 200 dpi is 2,200 px.
- Each item records: id, kind, page, bbox, difficulty reasons, importance reasons, priority,
  and the paths above. The manifest is deterministic (re-running yields the same bytes).
- The PDF remains the source of truth. The images are a cache that makes query-time display
  and escalation instant; a stale manifest (different source hash, model tag or config hash) is
  detectable and is rebuilt.
- Tables keep a crop only when they have a real box (P11: a table box is approximate metadata);
  otherwise the page image is the artefact.

### 4.4 Tier ladder

| Tier | Model | Input | Cost | Status |
|---|---|---|---|---|
| T0 | local Qwen VLM (the pipeline) | page / crop | electricity | exists |
| T1 | **local specialist: PaddleOCR-VL-1.6 (0.9B)** as a second small llama-server | equation and table **crops** | electricity | to be tried first [ME §0.3, §B.5]; llama.cpp support and GGUF exist; whether it fits beside Qwen in the remaining 1.8 GB is unverified, else it runs in the VLM-unloaded window like the embedder |
| T2 | **frontier, through one provider-agnostic interface** | crop or page + text layer + local answer | per page, batch: Opus 5.5 about $0.04, Fable 5.2 about $0.08, GPT-6.2 Astra about $0.08, Gemini 4 Argon about $0.02 now and $0.035 from 1 Dec, Gemini 3.8 Flash about $0.007 [ME §B.4, estimates] | interface now; real adapters after a spend decision |

- **"Astra" is a provider entry, not an open question.** The interface registers providers by
  name (`anthropic`, `openai`, `google`, `openrouter`, `mock`) and the pricing file maps aliases
  to models: `astra → openai/gpt-6.2-astra`, `opus → anthropic/claude-opus-5-5`,
  `fable → anthropic/claude-fable-5-2`. If the user meant a different "astra" [ME §B.1], it is
  one more line in that file.
- **Batch by default.** Batch halves the price; prompt caching barely matters because the image
  changes on every call [ME §0.5]. Synchronous calls are for query-time requests only.
- T1 answers pass the same validation as T2 answers (§4.6). A region goes to T2 only if T1
  failed validation or the routing table (§4.8) says T1 does not help that task.

### 4.5 When escalation runs

| Mode | Trigger | Provider mode |
|---|---|---|
| Ingest batch | after parsing: items with `priority = high`, within budget | batch |
| On demand | a user opens a hit whose object has an open flag and no accepted overlay; the UI shows the stored image and offers "improve this" | synchronous |
| Manual batch | "escalate this paper / this collection" | batch |

Requests are idempotent: the request id is a hash of (PDF hash, item, task, prompt version,
image hashes, `based_on`: PDF hash, local model tag, config hash, hash of the local answer).
A re-parse therefore yields new request ids; a region is never paid for twice for the same
provider, model and `based_on`. Each submission carries an idempotency key, a hash of its
(request id, attempt number) pairs: a second submit with the same key must not create or
bill a second job.

### 4.6 Merging back: provenance, never a silent overwrite

- The parser's `document.json` is **never modified** by escalation.
- A result becomes an **overlay record** in an append-only sidecar: target object, task, value,
  provider, model, request id, time, and `based_on` (PDF hash, local model tag, config hash,
  hash of the local answer it replaces). Status: `proposed` → `accepted` or `rejected`; a
  status change appends a record, nothing is edited.
- **Validation gate before `accepted`** (C3), reusing the local pipeline's own checks: an
  escalated LaTeX must reach a glyph-validation score at least as high as the local one; an
  escalated table is grounded cell by cell against the page's text layer with the digit rule,
  and must reach a grounded share at least as high as the local one. Characters still come from
  the text layer; the frontier model contributes structure and LaTeX.
- **Resolution at read time.** The store's chunker takes the document plus the accepted,
  non-stale overlays and emits chunks with `content_source = escalated:<provider>/<model>`.
  The local answer stays available next to it. Re-parsing the paper (new model tag or config
  hash) makes old overlays stale: they are ignored and reported, not applied to a document they
  were not made for.
- Why a sidecar and not a field: `Equation.latex_source` is `Literal["vlm"]` and `Document`
  forbids extra fields. Recording provenance inside the Document needs a schema bump, which is
  a contract change for the parsing stream (§8, N6).

### 4.7 Cost caps and budget

- A **dry-run estimator** prices any set of flagged items per provider and model, batch and
  synchronous, from a dated pricing file (prices with validity dates: Gemini 4 Argon doubles on
  2026-12-01 [ME §B.3]; an expired price is an error, not a silent stale number). Image tokens
  follow each vendor's published formula; OpenAI's is marked unverified [ME §C].
- **Caps, checked before anything is submitted:** per request, per paper, per day, and total.
  Reserve on submit, settle after the result. Append-only ledger.
  Exceeding a cap raises before any call; it never truncates a batch silently.
  The per-request cap bounds the sum over all attempts of a request (settled amounts plus
  open reservations), so a retry that would exceed it is refused before anything is
  reserved. The daily cap counts amounts settled today plus every open reservation and hold,
  whatever its date; the per-paper and total caps count everything settled or open.
  A new ledger starts a new budget period: caps count only what that ledger records.
- **Reservations by attempt.** Every reserve line carries the request's attempt number,
  assigned under the ledger lock (an exclusive `flock`): 1 + the highest attempt of the
  request found in the ledger, the result store and the intents together, so numbers never
  restart (a new or archived ledger included). Every ledger, result and handle append is
  flushed and fsynced. A result is stored at most once per (request id, attempt) and
  settles only the reservation of its own attempt; a stored result without an attempt never
  settles anything. A fetched result that differs from the stored result of the same
  attempt is never taken for a duplicate: the attempt's reservation is held
  (`result_conflict`), nothing is settled, the handle stays open.
- **One locked step per run.** Under the ledger lock, for every supplied request: settle a
  stored result whose own attempt's reservation is still open; then a request with a stored
  ok result is skipped, a terminal one is skipped with a counted reason (a `refused` result; or
  `error` results of two attempts; an explicit per-request retry overrides), and one with an
  open reservation, an open handle or an ambiguous intent raises `UnresolvedReservations`
  (nothing is reserved or submitted); the rest are reserved. The intent write, the
  `Provider.submit` call and the handle write belong to the same locked step.
- **Before and after submit.** An intent record (request ids, attempts, provider, model,
  mode, submit date, idempotency key, a copy of each request) is written before
  `Provider.submit`; the handle, keyed by (provider, handle id), is written before the first
  poll. An intent without a handle, not closed as not accepted, is an ambiguous submission.
- **Fetched results.** Write order: result (fsynced) → settle → overlay. A result is settled
  at the larger of its billed cost and the cost computed from its reported tokens at the
  price valid on the submit date recorded on the intent. The tolerance (1 % or one cent,
  whichever is larger) only decides the flag `settle_mismatch`; a price valid on the settle
  date that differs from the submit date's sets `price_changed_since_submit`. A result whose
  attempt has a settle line is a duplicate and settles nothing. A billed result whose attempt
  has neither a settle line nor an open reservation is still stored and settled at its
  billed cost, flagged `settled_without_reservation`, and counts against the caps. The
  handle is closed only after these writes.
- **Resume.** `resume_escalation` takes an explicit scope: all open handles and intents, or
  a list of papers, each with its complete current request set (built from its current
  manifest). It works from the persisted handles and intents, never submits, and runs in
  this order: (1) settle every stored result whose own attempt's reservation is open;
  (2) re-derive the missing overlays of settled ok results that are current; (3) poll and
  fetch every open handle in scope. A handle whose poll or fetch raises keeps its hold line
  and is skipped; every handle in scope is processed, and one error at the end lists the
  failed handles (ids and exception type names). A scope that matches nothing says so.
- **Staleness is decided against the paper.** A result is stale when its paper's current
  request set no longer contains its request id; it is still settled, but marked stale and
  proposes no overlay. A request whose paper is not in the call's scope is neither marked
  stale nor given an overlay; a later call that covers its paper decides. A paper with no
  current request and an open handle is resumable.
- **What releases a reservation** (only when it is certain that nothing is billable):
  - `submit` raised `SubmitNotAccepted` → release (own attempt); the intent is closed.
  - The provider reports the job `failed` and `Provider.reconcile` answers `not_billable`
    → release (own attempts); the handle is closed.
  - `reconcile_handle` gets `not_billable` → release (own attempts); the handle is closed.
  - An operator's `Budget.release`, after the provider confirms nothing was billed. If a
    result arrives later anyway, it is settled with `settled_without_reservation`.
- **What holds** (the reservation stays open and counts against every cap; the hold line
  carries an event and a type name or reason code, never a provider message):
  `submit_ambiguous` (submit raised anything else, or an intent without handle is found),
  `handle_write_failed`, `handle_conflict` (a handle id the provider already returned for
  another submission: nothing stored, both submissions held), `poll_error`, `poll_exhausted`,
  `provider_failed` (`failed` with `billable` or `unknown`, or a reconcile that raised),
  `fetch_error`, `fetch_protocol_error` (duplicate, unknown or mismatched results: nothing
  stored), `fetch_missing_result`. A failure while writing a hold never masks the original
  exception.
- **Output bound and prices.** `Provider.submit` receives each request's maximum output
  tokens, the figure its reservation is priced at; a billed output above it is settled at the
  billed cost with flag `output_over_limit`. A batch submission to a provider without batch
  support, or spending on a price marked `verified: false` without explicit confirmation,
  raises before anything is reserved.
  Money and token fields are finite and non-negative by validation; image bytes are checked
  against the manifest hash when a request is built.
- Scale check [ME §B.4]: 10 % of the 253 dev pages is 25 pages, about $1 at Opus 5.5 batch
  prices; a 20-page paper with 3 hard pages is about $0.12.
- **Data policy** is part of routing: Fable 5.2 requires 30-day retention, no ZDR [ME §B.3].
  Each paper carries an "may leave the machine" permission; providers are filtered by it.

### 4.8 How the bench decides routing, per provider

1. Flag the dev-split documents (§4.2). The benchmark already has gold for `equation`,
   `table_cell` and `table_shape`.
2. For each candidate (T1 specialist, each T2 provider/model) and each task (equation LaTeX,
   table grid, whole page), answer the flagged dev items, validate (§4.6), apply the accepted
   overlays to a scoring copy of the document, and score with the existing scorer.
3. Report per candidate and task: tests fixed, tests broken, validation pass rate, cost per
   fixed test.
4. **Routing table** `profiles/escalation-routing.yaml`: per task, the ordered tiers. A tier is
   listed only if its gain on dev is repeated on dev2 (the same generalisation rule as DESIGN
   §33); among those, cheapest per fixed test first. No candidate qualifies → that task is not
   escalated and the image stays the answer.
5. Re-run when a provider releases a model, when prices change, or after a Qwen swap (a better
   local model shrinks the flagged set).

Bench cost is small: a few dollars per provider at the dev-set scale above.

---

## 5. How the parts connect

```
PDF ──► paperparse (frozen core) ──► document.json
                                        │
          ┌─────────────────────────────┼──────────────────────────────┐
          ▼                             ▼                              ▼
   hardpages post-pass           store chunker ◄── accepted      swap_check + profile
   manifest + images             chunks + edges     overlays     (model change only)
          │                             │              ▲
          ▼                             ▼              │
   escalation: estimate ─► budget ─► provider ─► overlay sidecar (validated)
   (mock now; T1/T2 later)              │
                                        ▼
                         Postgres: paper, chunk, reference_edge, chunk_embedding_<slug>
                                        │
                         embedding pass (separate) ─► hybrid search (tsvector + HNSW, RRF)
                                        │
                         search API behind Tailscale ─► team
```

Everything left of the database works from files and has no service dependency.

---

## 6. Code layout

```
src/paperparse_ext/
  profiles.py  swapcheck.py                 model profile, swap checklist
  hardpages/   config, signals, flag, artifacts, cli
  escalation/  models, pricing, estimate, budget, results, overlay, runner,
               providers/{base,mock}, cli
  store/       records, chunker, ddl, pg, search, cli
profiles/      <model tag>.yaml, escalation-pricing.yaml, (later) escalation-routing.yaml
scripts/swap_check.py
tests_ext/     conftest.py, ext_factories.py, test_*.py
```

Amendment after review: `escalation/types.py` is renamed to **`escalation/models.py`** (package
F2). A module named `types` shadows the standard library's `types` whenever its directory is on
`sys.path` (running a script from inside the directory breaks `import enum`). Rule from now on:
no module under `src/paperparse_ext/` is named after a standard-library module; a test checks
it against `sys.stdlib_module_names`.

## 7. Packages ready now

| ID | Tier | Scope | Depends on |
|---|---|---|---|
| PKG-20261120-R1-ext-scaffold-fixtures | test-writer | `paperparse_ext` skeleton, `tests_ext`, a synthetic Document + PDF factory | none |
| PKG-20261120-R2-model-profile-swap-check | developer | `ModelProfile`, Qwen3.8 profile, `swap_check` with a fake transport in tests | R1 |
| PKG-20261120-R3-hardpages-flag-artifacts | developer | flagging post-pass, manifest, page images and crops | R1 |
| PKG-20261120-R4-escalation-interface | developer | provider interface, mock provider, pricing, dry-run estimator, budget ledger, overlay sidecar | R1, R3 |
| PKG-20261120-R5-store-chunker | developer | schema-object chunker from Document JSON | R1 |
| PKG-20261120-R6-store-pg-schema | developer | Postgres/pgvector DDL, loader, hybrid-search SQL, CLI | R5 |

Order: R1 → (R2, R3, R5 in parallel) → (R4 after R3, R6 after R5).

### 7.1 Fix-up packages after the review (R1–R6 landed, verdict approve-with-changes)

| ID | Tier | Scope | Review items |
|---|---|---|---|
| PKG-20261120-F1-hardpages-flag-test-import | test-writer | the no-keyword source check inspects the `flag` module, not the function | R3 |
| PKG-20261120-F2-escalation-hardening | developer | `types.py` → `models.py`; finite non-negative money and tokens; image hash check; fetched-result validation; submit-failure behaviour with `hold` ledger lines (§4.7) | R4-1 … R4-5 |
| PKG-20261120-F3-store-search-pg-hardening | developer | the §1.5 statement and `hnsw_settings_sql`; `kinds=[]` is an error; sanitised connection errors; commit/rollback on every loader path; EXPLAIN in the opt-in live test | R6-1 … R6-5 |

The three packages touch disjoint files and can run in parallel.

## 8. Next steps that are not packages yet

| # | Step | Blocked on |
|---|---|---|
| N1 | Run `swap_check` on the current Qwen3.8 server to establish the reference report | a free GPU window (no live benchmark run in flight) |
| N2 | Live Postgres check of the DDL and loader | D4 (a local Postgres with pgvector, and `psycopg` in the venv); F3 landed |
| N3 | Calibrate the flag thresholds against dev-split benchmark results | R3 landed; the parsing stream's current reports |
| N4 | Overlay validation (glyph validation, cell grounding) using the core's functions | R4 landed; the core freeze lifted |
| N5 | Real provider adapters (`anthropic`, `openai` for Astra, `google`, `openrouter`) and the escalation prompts | D2, D3; the "Before N5" gate below |
| N6 | Schema bump so the Document can carry escalation provenance | parsing stream |
| N7 | T1 specialist trial (PaddleOCR-VL-1.6 on our crops) | D5, a GPU window |
| N8 | Escalation bench and the routing table (§4.8) | N4, N5 or N7 |
| N9 | Embedding worker (Nemotron-3.5-Embed-1B) and the retrieval eval set, then the reranker A/B. The retrieval eval runs `inline_math: text` against `latex` (equal chunk ids) and decides the default (R10). | D1, R6 |
| N10 | Search API and the Tailscale set-up | D1, D6 |
| N11 | Wire the hardpages post-pass and the profile into the core CLI / config | core freeze lifted |

### 8.1 Gates from the review verdict (2026-11-20)

Each gate is a condition of the step it names: the step is not done, and nothing after it may
rely on it, until every item is closed.

**Before N5 (real providers, real money).** No adapter that can spend is merged before:
- a lock around the whole read–check–append of `Budget.reserve` (two processes can pass the
  caps together today);
  **Closed (PKG-146):** `flock` on `<ledger>.lock` around reserve, settle, release and hold;
  `test_reserve_lock_two_processes`, `test_settle_release_hold_take_the_lock`.
- the `SubmitHandle` is persisted before polling starts;
  **Closed (PKG-146):** `HandleStore` (fsynced) before the first poll; `resume_escalation`;
  `test_handle_persisted_before_poll_and_resume`.
- reservations are kept on poll exhaustion and on ambiguous submit errors (the second is done
  by F2; poll exhaustion still releases), with resume and reconciliation against the provider
  before any release;
  **Closed (PKG-146):** `poll_exhausted` / `provider_failed` holds, `Provider.reconcile`,
  `reconcile_handle`; `test_poll_exhausted_held_and_resumable`,
  `test_poll_exhausted_reconcile_not_certain_keeps_hold`,
  `test_poll_exhausted_reconcile_not_billable_releases`,
  `test_provider_failed_not_billable_releases`, `test_provider_failed_otherwise_held`,
  `test_provider_failed_reconcile_raises_is_held`.
- the re-parse dead end is fixed: either `based_on` becomes part of the request id, or an
  existing result is re-proposed after a target-identity check, so that a re-parsed paper is
  neither stuck on an obsolete result nor paid for twice;
  **Closed (PKG-146):** `based_on` is part of the request id;
  `test_reparse_gets_new_id_old_result_stale`, `test_local_answer_change_changes_id`.
- `Provider.submit` receives a maximum-output-token limit, so that the reserved amount is an
  enforceable bound and not an estimate;
  **Closed (PKG-146):** `max_output_tokens` per request = the estimate's output tokens; an
  overrun settles at the billed cost with flag `output_over_limit`;
  `test_output_limit_passed_reserved_and_overrun_flagged`.
- `supports_batch` is enforced before a batch submission;
  **Closed (PKG-146):** `UnsupportedMode` before any reservation;
  `test_batch_unsupported_raises_before_reserve`.
- spending on a price marked `verified: false` is refused or needs an explicit confirmation;
  **Closed (PKG-146):** `UnverifiedPrice` unless `allow_unverified_price=True`;
  `test_unverified_price_refused_without_confirmation`,
  `test_unverified_price_with_confirmation_runs`.
- the open-reservation check in `run_escalation` runs over all supplied requests before cached
  successes are filtered out (or a stored ok result auto-settles its open reservation), with a
  regression test for "stored ok result + open reservation" (Codex round-2 P2 #2);
  **Closed (PKG-146, amendment a):** both; a stored result settles only its own attempt's
  reservation; `test_stored_ok_result_with_open_reservation`,
  `test_cached_ok_with_foreign_open_reservation_blocks`.
- a failure inside `budget.hold` on the ambiguous-submit path is chained to, not masking, the
  original submit exception; `Money` uses strict mode (no `True` / numeric strings).
  **Closed (PKG-146):** `test_hold_failure_chained_to_submit_error`, `test_money_strict`.

Added by the money-path review of PKG-146 (amendment a); closed on the mock provider, tests in
`tests_ext/test_escalation_spendgate_a.py` (restart and two-process cases run in separate
Python processes):
- a stored result settles only the reservation of its own attempt; an untagged stored
  result settles nothing (its open reservation → `UnresolvedReservations`); stored once per
  attempt. **Closed:**
  `test_scenario_a_old_result_never_settles_new_reservation`,
  `test_scenario_a_no_crash_variant`, `test_scenario_a_across_restarts`.
- a billed result is never dropped (`settled_without_reservation`; the handle closes after
  the writes). **Closed:** `test_scenario_c_billed_result_never_dropped`.
- ledger appends fsynced. **Closed:** `test_ledger_appends_are_fsynced`.
- a raising `fetch` is held (`fetch_error`). **Closed:** `test_fetch_raising_is_held`.
- one locked check-then-reserve step per request. **Closed:**
  `test_scenario_d_two_processes_one_submit`,
  `test_two_processes_resume_one_handle_settle_once`.
- intent record before submit; an intent without handle is held and not resubmitted (batch
  and sync). **Closed:** `test_intent_without_handle_held_across_restart`,
  `test_intent_written_before_submit`.
- idempotency key in `Provider.submit`, honoured by the mock. **Closed:**
  `test_mock_honours_idempotency_key`.
- write order result → settle → overlay; a missing overlay is re-derived on resume.
  **Closed:** `test_scenario_e_overlay_rederived_after_crash`,
  `test_scenario_e_across_restart`, `test_write_order_result_settle_overlay`.
- resume from persisted handles and intents across a re-parse (stale, no overlay).
  **Closed:** `test_scenario_f_pending_handle_across_reparse`.
- billed cost checked against tokens × price (`settle_mismatch`, larger amount). **Closed:**
  `test_settle_mismatch_settles_larger`.
- `refused` terminal; `error` two attempts, then terminal; explicit retry overrides.
  **Closed:** `test_refused_is_terminal`, `test_error_twice_then_terminal`.
- handles keyed by (provider, handle id); a repeated id for another submission is a protocol
  error, both held. **Closed:** `test_duplicate_handle_id_is_protocol_error`,
  `test_handles_keyed_by_provider_and_id`.

Added by the re-review of PKG-146 (amendment b); closed on the mock provider, tests in
`tests_ext/test_escalation_spendgate_b.py`:
- attempt numbers never restart (ledger, result store and intents); a differing stored
  result of the same attempt raises and holds. **Closed:**
  `test_attempts_never_restart_with_new_ledger`,
  `test_differing_stored_result_raises_and_holds`,
  `test_result_conflict_holds_open_reservation`.
- staleness is decided against the paper's current request set, never outside the call's
  scope. **Closed:** `test_partial_request_set_never_marks_current_stale`,
  `test_handle_spanning_two_papers_scoped_resume`.
- resume has an explicit scope (all, or a list of papers). **Closed:**
  `test_resume_scope_all_and_papers`, `test_paper_without_current_requests_is_resumable`.
- resume order: stored settle → overlays → fetch. **Closed:**
  `test_resume_settles_stored_before_fetch`.
- resume processes every handle; one error at the end. **Closed:**
  `test_resume_continues_after_failing_handle`.
- `handles.add` inside the ledger lock, in the locked submit step. **Closed:**
  `test_handles_add_inside_ledger_lock`.
- one fsync per ledger append (the test patches the ledger module only). **Closed:**
  `test_ledger_appends_are_fsynced`.
- policy: settle at the larger of billed and computed cost (**Closed:**
  `test_settle_at_larger_even_within_tolerance`); price of the submit date (**Closed:**
  `test_price_from_submit_date`); per-request cap over all attempts (**Closed:**
  `test_per_request_cap_summed_over_attempts`); daily cap counts every open reservation
  (**Closed:** `test_daily_cap_counts_open_reservations_of_any_date`).

Open, conditions of the first real adapter (they depend on the provider's API):
- the adapter maps the idempotency key to the provider's own mechanism, or documents that
  none exists and how an ambiguous submission is then reconciled by hand;
- `reconcile_handle` against the real provider: how a job's billable state is read, for
  batch and for synchronous calls;
- the provider's handle-id uniqueness and lifetime (how long a pending batch can be
  fetched);
- the adapter's poll and rate-limit behaviour inside the existing reservation rules;
- one end-to-end dry run of the adapter against the provider's lowest-cost model with a cap
  of a few cents, on the user's explicit go;
- a function that resolves an ambiguous intent against the provider (was the job accepted,
  was it billed), for batch and synchronous calls;
- the usage and bill of a job the provider reports as failed but billed;
- the namespace of idempotency keys and handle ids per provider, model and account (two
  adapters, or two accounts, must not collide).

Open, from the delta review of amendment b; the mandatory first step of the adapter
package, fixed on the mock with failing-first tests before any adapter code:
- X: a stored billed result without a settle line is settled from the store while its
  handle is open, also after a manual release;
- Y: the stale mark is not final (a current standing overrides it, or the flag is not
  stored);
- Z: fully stored and settled handles close without a new fetch; all results of a batch are
  processed before any raise;
- the submit-inside-the-lock decision for synchronous adapters (a hard submit timeout, or the
  lock released during submit), decided with the first synchronous adapter's design;
- a resolution path for a refetch conflict (`result_conflict`).

**At N2 (first live Postgres).** The live check covers, beyond the DDL and the loader:
- `EXPLAIN` of the §1.5 statement shows the `chunk_embedding_<slug>_hnsw_idx` index (the
  opt-in test asserts it with `enable_seqscan` and `enable_sort` off; if `EXPLAIN` with bound
  parameters is rejected by the driver, that is a finding for this step);
- `hnsw.ef_search` and filter starvation: `k_dense` above 40 returns `k_dense` rows; a selective
  kind or paper filter still fills the dense list with `hnsw.iterative_scan` on; the installed
  pgvector version supports it (≥ 0.8.0);
- NUL characters in chunk text and in `jsonb` values (Postgres rejects `\u0000`): decide to
  strip or to reject at load;
- the schema the `vector` extension is installed in versus the session `search_path` (the
  `halfvec` type and the `<=>` operator must resolve when a non-default schema is used).

**At N4 (overlay validation).**
- `resolve_overlays` compares `local_output_sha256` with the current target, and checks that
  the target exists and has the expected kind;
- the shape of an override value is validated (task-specific models, bounded table
  dimensions) before the chunker uses it.

## 9. Decisions for the user

- **D1 — Hosted or local embeddings and reranking?** Hosted Nemotron (DeepInfra) costs cents and
  frees the GPU, but paper text leaves the machine. Local means a scheduled pass with the VLM
  unloaded, and query-time embedding needs a resident small model or a hosted call.
- **D2 — May papers be sent to frontier providers at all, and which ones?** Fable 5.2 requires
  30-day retention. Recommended default: off per paper until switched on.
- **D3 — Escalation budget.** Proposed caps: $0.50 per request, $2 per paper, $5 per day,
  $25 total, and about $5–10 once for the escalation bench.
- **D4 — Install Postgres + pgvector locally** (container or system package) and `psycopg` in
  the venv, once the parsing stream's live runs allow touching the venv.
- **D5 — Download and try PaddleOCR-VL-1.6** as the local specialist tier.
- **D6 — Who is on the team (count)?** Tailscale is free up to 6 users; beyond that Cloudflare
  Access (free up to 50) is the cheaper route.

### 9.1 Decisions received (2026-11-20, relayed by the run coordinator)

| # | Decision | Consequence |
|---|---|---|
| D1 | **Hosted** embeddings and reranking. | Paper text leaves the machine for embedding; R8 takes the hosted Nemotron path; the search API needs no GPU. Unblocks N9 and N10. |
| D2 | **Opus 5.5 is the default frontier provider**, unless the bench (§4.8) shows a clear edge for Fable 5.2. "Astra" is confirmed as OpenAI GPT-6.2 Astra. | The alias map in §4.4 stands. N5 starts with the `anthropic` adapter; the routing table still decides per task. The "Before N5" gate (§8.1) is unchanged. |
| D3 | Proposed caps **accepted**: $0.50 per request, $2 per paper, $5 per day, $25 total, plus about $5–10 once for the escalation bench. | These are already the `BudgetConfig` defaults. |
| D4 | Postgres + pgvector + `psycopg` are **being installed locally**. | Unblocks N2 once the install is finished and F3 has landed. Workers of F1–F3 still install nothing and do not set `PAPERPARSE_TEST_DSN`. |
| D5 | Local specialist = **the research's top pick** (PaddleOCR-VL-1.6, §4.4 T1). | Unblocks N7, subject to a GPU window. |
| D6 | **Tailscale** now, for up to 6 users. | Deployment phase A (§3) as written. |

None of these decisions changes the scope of the fix-up packages in §7.1.
