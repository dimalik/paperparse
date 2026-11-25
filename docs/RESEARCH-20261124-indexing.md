# Research brief: indexing and retrieval quality (alexandria today, the state of the art, easy fixes)

Date: 2026-11-24. Method: a read of the alexandria code and docs (local clone
`/home/dimi/dev/alexandria`; nothing fetched from GitHub), web search and primary pages, and the
earlier paperparse briefs. No code was changed, no model or paid API was called.

Builds on `RESEARCH-20261120-retrieval-deploy.md` (**[RD §n]**) and
`DESIGN-retrieval-deploy-escalation-20261120.md` (**[DS §n]**); facts copied from those keep
their original markers.

Markers: **[V]** read on the primary page or in the code during this research · **[S]** search
summary or secondary source, not checked at the primary · **[K]** prior knowledge, not re-fetched ·
**[M]** measured or computed locally. Almost every model benchmark number is self-reported by the
model's vendor.

All alexandria paths below are relative to `/home/dimi/dev/alexandria/src/alexandria/`.

---

## 0. Summary (read this first)

1. **What alexandria actually does.** It indexes mostly **paper-level records**, not passages.
   For an ordinary corpus paper, it embeds one string: `Title / Year / Abstract / Summary /
   Key findings / up to 5 claims`, cut at 6 000 characters. Papers processed by its own pipeline
   add **page-packed text chunks of up to 12 000 characters**, which are then **cut to 6 000
   characters at index time**. So up to half of each chunk is never embedded. There is
   **no lexical (BM25) channel**, only dense search. The reranker only **reorders the top-k it
   was handed** and never sees a larger pool. The query is wrapped in a Qwen/ChatML template,
   apparently copied from mixedbread's mxbai-rerank-v2. **No retrieval-quality evaluation
   exists.** Which models are deployed is set by environment variables; the docs use
   `qwen3-embed` and a reranker alias `nemotron`. "NeMo-style" names the agentic retrieval
   pattern and the API shapes, not a specific embedder (§1).
2. **The biggest gains are structural and cheap, not a model swap.** Ranked fixes are in §4.
   - Stop the 6 000-character truncation by chunking at about 400–600 tokens on paragraph or
     section boundaries.
   - Prepend a deterministic header, `title › section › kind`, to every embedded record.
   - Over-fetch 50 and rerank to k, rerank passages rather than concatenated paper blobs, and
     check that the reranker's prompt template matches the served model.
   - Add a BM25 channel (SQLite FTS5) fused with the dense list by RRF.
   - Keep reference strings out of the content index.
   Each fix is a small code change; together they are what Anthropic's contextual-retrieval
   numbers measure. Retrieval failures fell by 35 % with context, 49 % with context + BM25 and
   67 % with rerank as well [V].
3. **Granularity: what to embed.** Embed **passages of about 400–600 tokens, aligned to
   paragraphs or sections and never crossing a section**, each with a context header. Keep one
   paper-level record (title + abstract + generated summary) for discovery, and give tables,
   equations-with-context and figure captions their own records. Evidence points this way:
   - Chunk-size tuning matters little once there is rerank or LLM reading [S].
   - Simple structure-based splits beat LLM-guided ones for corpus retrieval [V abstract].
   - Section-level chunks lost to page-level ones in NVIDIA's test [V].
   - Paragraph groups roughly doubled ranking quality over fixed character splits [S].
   Late chunking, propositions and RAPTOR are not worth it here (§2).
4. **Models.** Keep Nemotron or Qwen3; the field has not moved enough to justify a swap
   without measurement.
   - **Qwen3-Embedding-8B** (Apache-2.0, $0.01/M on OpenRouter [S]) with **Qwen3-Reranker-4B/8B**
     has the only public 2026 LitSearch numbers found: R@20 85.3, nDCG@10 64.1, self-reported
     [S].
   - **Nemotron-3.5-Embed-1B** (OpenMDW) with **Rerank-8B** is the multimodal option, for figure
     and table crops [RD §1].
   - Hosted alternatives: **voyage-4** ($0.06/M, 200 M free tokens) and **voyage-context-4**
     (contextualised chunk embeddings) [V].
   - **Jina v5** is CC-BY-NC [S]. That is acceptable for personal use, but it is no better.
5. **Evaluation can be nearly free (§5).** Build 100–150 queries from three sources:
   - **citation contexts**: the sentence that cites paper B is the query and B is the answer;
     the labels come free from the reference table;
   - **local-Qwen-generated questions** for random passages, tables and equations;
   - **real queries** mined from alexandria's run artifacts, judged by pooling with the local
     Qwen (and Opus on a $1–3 budget for disagreements).
   Report Recall@50 before rerank and nDCG@10 / MRR@10 after it, with bootstrap intervals.
   With 100 queries, differences under about 3–5 nDCG points are noise [K].

---

## 1. What alexandria does today

### 1.1 Two corpora, one dense sidecar

| Store | What it is | Where |
|---|---|---|
| **Legacy corpus** (Prisma SQLite: `Paper`, `PaperClaim`, `ReferenceEntry`, …) | the main corpus; the docs quote 2 545 papers and 104 309 reference entries [V `docs/paper-retrieval.md`] | read by `tools/paper_retrieval/corpus.py` |
| **Managed corpus** (`PaperCorpusStore`, LIGHT and FULL processing generations) | papers processed by alexandria's own pipeline: text substrate, claims, references, sections, visuals | `tools/paper_processing/{source,processor,full,store,reader}.py` |
| **Dense sidecar** | `vectors.npy` (float32, L2-normalised) + `metadata.jsonl` + `manifest.json` (+ optional `index.hnsw`), rebuilt atomically; the manifest records the embedding model, dimension, query-template hash and corpus fingerprint, and rejects a stale pairing | `tools/paper_retrieval/dense.py:460-565` [V] |

### 1.2 What is embedded

| Record | Text that is embedded | Size / limits | Code |
|---|---|---|---|
| **Legacy paper** (one per paper) | `"Title: …\n\nYear: …\n\nAbstract: …\n\nSummary: …\n\nKey findings:\n- …\n\nClaims:\n- …"`. Claims come from `PaperClaim`, up to `claim_limit=5`, ordered by confidence then `orderIndex`; only the latest completed extraction run | cut at `max_text_chars=6000` | `corpus.py:472-485` (`_compose_index_text`), `corpus.py:390-430` (`_claim_texts`), `corpus.py:250-283` [V] |
| **Managed `text_chunk`** | the PDF text layer, page by page, each page prefixed `[[PHYSICAL_PAGE n]]\n`, packed greedily into chunks of **≤ 12 000 characters**; a page over the limit is split at a fixed character offset; **no overlap**; no title or section | `TextSubstrateConfig.chunk_chars = 12_000` | `paper_processing/source.py:50-57, 269-321` [V] |
| **Managed `claim`** | one LLM-consolidated atomic claim | — | `processor.py:999-1015` [V] |
| **Managed `reference`** | the raw citation string of each bibliography entry | — | `processor.py:1016-1029` [V] |
| **Managed `section`** (FULL only) | the full text of one model-segmented section (evidence spans joined); heading and level in metadata, **not in the embedded text** | — | `full.py:610-640` [V] |
| **Managed visual** (FULL only; `figure`/`table`/…) | label + caption + the model's visual interpretation | — | `full.py:1040-1070` [V] |
| **All managed records at index time** | `item.text[:max_text_chars]`, so **every record is cut to 6 000 characters**; title, year and ids go to metadata only, nothing is prepended | `max_text_chars=6000` (CLI default too, `cli.py:67`) | `corpus.py:206-249` [V] |

Consequences [V, code reading; M for the arithmetic]:
- A `text_chunk` holds ~3–4 pages (~12 k chars ≈ 3 k tokens) but only its **first 6 000
  characters are embedded**, so roughly half of a managed paper's body text is invisible to dense
  search.
- A 6 000-char (~1.5 k-token) single vector over 1–2 pages mixes many topics. Passage-level
  queries ("which paper reports X on dataset Y") match weakly.
- The `[[PHYSICAL_PAGE n]]` marker is embedded as text.
- Reference strings sit in the same index as content, so a paper can rank for a query because it
  **cites** a matching title.
- Legacy papers have no body text in the index at all: the abstract, an LLM summary and up to 5
  claims stand in for the paper.

### 1.3 Models and endpoints

- Embedding: any OpenAI-compatible `/embeddings` endpoint, configured by
  `ALEXANDRIA_EMBEDDING_URL` / `_MODEL`, with an optional `dimensions` (`ALEXANDRIA_EMBEDDING_DIMENSIONS`)
  [V `llm/_embeddings.py:56-108`]. The docs and examples use the model name **`qwen3-embed`**
  [V `docs/paper-retrieval.md:54`, `examples/paper_dense_retrieval_mwe.py`]. No model id is
  hard-coded, and no index or model server is present on this machine [M: no sidecar manifest or
  local embed weights found]. `alexandria paper-index inspect` prints which model built the
  user's index.
- Query instruction (documents get none), the Qwen3-Embedding / NV-Embed convention [K]:
  `"Instruct: Given a research topic, retrieve academic papers that are conceptually related,
  including method, benchmark, dataset, failure mode, theory, or application overlap.\nQuery: {query}"`
  [V `dense.py:30-34`]. The same paper-discovery instruction is used for chunk-level records.
- Search: exact `vectors @ q` in NumPy, or hnswlib (cosine, M = 16, efConstruction = 200,
  ef = min(max(50, n), 200)) [V `dense.py:414-457, 633-656`].
- Reranker: `NemotronPaperReranker` POSTs the NeMo `/rank` shape
  `{model, query, documents[]}` → `results[].index/relevance_score` [V `rerank.py`]. The endpoint
  and model come from `ALEXANDRIA_RERANK_URL` / `_MODEL`; the docs use the alias `nemotron`
  [V docs].
  - **The query is wrapped in a Qwen ChatML prompt** ("You are Qwen, created by Alibaba Cloud …
    You are a search relevance expert … binary relevance judgment (0 for not relevant, 1 for
    relevant). Relevance:") [V `rerank.py:13-22`]. That wording matches the reference template of
    **mixedbread mxbai-rerank-v2**, which is built on Qwen-2.5 [S]. It is neither the Qwen3-Reranker
    template (a yes/no "Judge whether the Document meets the requirements …" prompt [K]) nor
    anything a NIM Nemotron reranker expects.
  - If the served model is not mxbai-rerank-v2, every query reaches it with about 80 tokens of
    foreign boilerplate. This is unverified and the cheapest thing to check.
  - The document side is `Title / Year / text / DOI / arXiv`, cut at 6 000 characters.

### 1.4 Query flow

1. A retrieval **Agent** (`PaperRetrievalTool`, `tool.py`) writes query variants and calls
   `paper_retrieve`, `paper_similar` and `paper_evidence` within a budget derived from the
   requested result count. For example, 8 results give a 48-candidate pool, at most 10
   retrieval calls and 4 evidence calls [V `models.py:340-375`].
2. `DefaultPaperBackend.retrieve` (`backend.py:146-226`). `local` is dense only. `hybrid` here
   means **local + external** (OpenAlex / Semantic Scholar) merged by interleaving, not
   lexical + dense [V].
3. `LocalDensePaperRetriever._retrieve` (`dense.py:167-271`):
   - fetches `max(4·top_k, 20)` records and doubles that until there are enough distinct papers;
   - groups the records by paper and ranks each paper by its **best record** (max-pooling);
   - builds the paper's text from its top 5 records (≤ 6 000 characters).
4. The reranker scores **exactly those top_k papers** and re-sorts them (`tool.py:118`, then
   `_merge`). The pool is never larger than k, so reranking can reorder but cannot rescue
   anything [V].
5. Across the Agent's calls, the rankings are fused with **RRF, k = 60** (`tool.py:362-385`)
   [V]. The Agent picks the final set.
6. Evidence, claims, sections, visuals and references tools filter with a **substring "all
   terms present"** match (`backend.py:2302-2307`), not a ranked lexical search [V].
7. Citation traversal (`paper_similar`, local) uses SQL joins of `ReferenceEntry` to `Paper` on
   `resolvedEntityId`, `lower(doi)` and `lower(arxivId)`, ordered by edge count
   (`backend.py:1866-1918`). The `paper-index optimize` command adds the indexes those joins
   need: 1 155 s became 0.003 s [V `cli.py:129+`, `docs/paper-retrieval.md`]. External
   similarity uses OpenAlex / Semantic Scholar [V].

### 1.5 Evaluation that exists

No IR metric (recall, nDCG, MRR) appears in `tests/` or `src/` [M, grep]. The live tests check
pipeline contracts and semantic assertions on a known-answer fixture, not ranking quality [V
`docs/paper-processing.md`, `README.md`]. The claim "works quite well" has no measurement behind
it yet.

---

## 2. State of the art for scientific-paper retrieval

### 2.1 Granularity and chunking: evidence

| Technique | Evidence | What it means here |
|---|---|---|
| **Fixed-size token chunks** (256–1 024, 10–20 % overlap) | NVIDIA 2025: token chunks 0.603–0.645 answer accuracy over 5 datasets; **15 % overlap** best on FinanceBench at 1 024 tokens; factoid queries prefer 256–512, analytical 1 024+ [V, NVIDIA blog]. 50-paper academic benchmark: recursive 512 tokens 69 % vs semantic 54 % [S, via blog] | A sane fallback; 400–600 tokens for papers |
| **Page-level** | NVIDIA: best average (0.648, lowest variance); section-level (same parser) lost on most datasets [V] | Their corpora were financial and business reports. Pages of papers are arbitrary cuts (two columns, floats), so take this as "bigger, coherent units are fine", not "use pages" |
| **Section / paragraph structure** | "Beyond Chunk-Then-Embed" (Feb 2026): simple **structure-based segmentation beats LLM-guided** for corpus retrieval; chunk size correlates only weakly with corpus-level effectiveness [V abstract, arXiv 2602.16974]. Splunk's 1 080-config study: paragraph-group chunking ≈ 2× ranking quality vs fixed characters [S]. Chunking explains only 0.9–2 % of answer variance [RD §2, S] | Our parser gives paragraphs and section paths for free: pack paragraphs inside a section to ~400–600 tokens |
| **Contextual retrieval** (LLM-written 50–100-token context per chunk) | Anthropic: top-20 failure 5.7 % → 3.7 % (−35 %) with contextual embeddings; → 2.9 % (−49 %) + contextual BM25; → 1.9 % (−67 %) + rerank (top 150 → 20); ≈ $1.02 per M document tokens with caching; corpora included arXiv and science papers; Gemini and Voyage embeddings did best [V] | The **deterministic header** (`title › section path › kind`) gives most of the context for papers at zero cost [DS R7]. Optional later: a local-Qwen 1-sentence context per chunk (free on our GPU) |
| **Late chunking** (embed the long text, pool per chunk) | Improves corpus retrieval but **hurts in-document** retrieval [V abstract, 2602.16974]; cheaper but less relevant than contextual retrieval [S, arXiv 2504.19754]; needs token-level outputs that hosted APIs don't expose [RD §2] | Skip |
| **Small-to-big / parent-child** | HRR (arXiv 2503.02401): rerank 512-token units, return the parent [S] | Match on passages, return the section or neighbours to the reader. Cheap and useful |
| **Proposition indexing** (Dense X Retrieval, 2023) | Helps mainly unsupervised retrievers; needs one LLM call per passage [K] | Skip; claims already play this role in alexandria |
| **RAPTOR** (recursive summary tree, ICLR 2024) | Gains on long-document QA where questions span sections [K] | The abstract plus one summary per section is the cheap analogue. Only for "what is this paper about" queries |
| **PaperQA2** (FutureHouse) | Dense top-k, then LLM **rerank + contextual summarisation** (score 1–10, ≤ 300 words) of each chunk; chunk size and embedding model choice were "unimportant" once RCS was used; 5 000–9 000-char chunks [S] | Shows where an agentic system gets its quality: LLM reading of more candidates. alexandria's Agent plus a reranker is the same idea at lower cost |

### 2.2 Hybrid lexical + dense

- LitSearch: dense beats BM25 by **24.8 points R@5**; LLM rerank adds 4.4 [RD §1.3, S]. On the
  LitSearch queries, BM25 over title + abstract gives nDCG@10 ≈ 39–40 [S].
- Anthropic: adding BM25 to contextual embeddings takes the failure reduction from 35 % to 49 %
  [V]. The lexical channel catches exact strings dense models blur: model names, dataset names,
  acronyms, symbols and numbers.
- Fuse with **RRF (k = 60)** [DS R3]. Score-based fusion needs per-query normalisation and is not
  worth it at this size [K].
- In SQLite: **FTS5 with `bm25()`** [K], same file, zero services. In Postgres: `tsvector`
  (not true BM25) or ParadeDB `pg_search` [RD §3].

### 2.3 Rerankers

- Rerank a **large pool** (50–150) down to k. Anthropic used 150 → 20 [V]. A rerank pass on the
  forum MIRACL/HotpotQA runs added 2–3 nDCG@10 points [RD §2, S].
- Rerank **passages, then aggregate to papers** (max, or the sum of the top 2–3 per paper).
  Reranking a 6 000-character concatenation of a paper's records (what alexandria does) dilutes
  the evidence [K].
- Candidates, all cross-encoders, numbers self-reported:
  - Qwen3-Reranker-8B: BEIR 65.11 (community comparison) [RD §1.1, S].
  - Nemotron-3.5-Rerank-8B: BEIR 63.18 (community); ViDoRe v3 67.5 [RD §1.1].
  - mxbai-rerank-large-v2: 2 B, Apache-2.0, BEIR 57.49 [V HF card].
  - voyage rerank-2.5 / -lite: $0.05 / $0.02 per M tokens [V].
  - jina-reranker-v3.5: Aug 2026, not checked [S].
- Expect the reranker to matter more than the embedder once the candidate pool is ≥ 50 [K].

### 2.4 Tables, equations, figures

- **Tables:** treat each table as its own unit: caption + Markdown grid, with long tables cut in
  the chunk but kept whole in the store. Structure-aware table chunking took hybrid MRR from
  0.36 to 0.59 [RD §2, S].
- **Equations:** pair the LaTeX with the sentence before and after and the equation number.
  Dense models are weak on maths-dominated text; BM25 on LaTeX tokens catches exact symbols
  [RD §2, S (MaRF, SSEmb)].
- **Figures:** a record of caption + figure text. Optionally add an image + caption vector of the
  crop from a multimodal embedder (Nemotron-3.5-Embed, Qwen3-VL-Embedding), at about 4 KB per
  vector [RD §0.2]. Chandra also writes a detailed `alt` description of each figure, which is
  ready-made text for this record [M, `output.py`].
- Page-image late interaction (ColPali family) is **not** needed when exact text exists. The best
  model is non-commercial, and it costs about 19 MB per page [RD §0.2].

### 2.5 Multi-vector / ColBERT

- Text ColBERT options (2026):
  - **LateOn** (LightOn, Apr 2026, Apache-2.0): BEIR 57.22, the first ColBERT above 57 [S].
  - ColBERT-Zero: 55.43 [S].
  - GTE-ModernColBERT: 54.7 [S].
  - The **PyLate** library builds on Sentence Transformers [S].
  - For scale: Qwen3-Embedding-8B single-vector reports MTEB-Eng-v2 retrieval 69.44 (a different
    task mix; not comparable) [S].
- Storage is ~128-d per token, roughly 100× a single vector [K]. LanceDB, Qdrant and
  VectorChord support MaxSim [RD §3].
- **Verdict:** for ≤ 50 k chunks, single-vector + BM25 + cross-encoder rerank gets most of
  ColBERT's benefit at a fraction of the plumbing. Revisit only if the eval shows recall@50
  misses that BM25 cannot fix.

### 2.6 What the parser's structure enables

The Chandra output (`paperparse-chandra/1`) has, per paper [M, read `output.py` and three e2e
outputs]: blocks with `role`, `page`, `bbox`, `order`; `sections` as heading pointers with
level and number (19–34 per paper); `tables` (Markdown + HTML, 3–9 per paper); `equations`
(LaTeX, 0–17); `figures` with crop PNG, caption id and `alt` description; `footnotes`;
`references` as **raw entry text**.

| Enabled now | Needs work |
|---|---|
| Section-path headers (`title › 3 Method › 3.2 Loss`): compute from the flow order + heading levels | **Citation links:** the new schema has **no in-text citation mentions** and no parsed reference fields (DOI, title). The old `Document` had them [DS §1.2]. Needed for citation-context records and graph edges |
| Paragraph-aligned passages that never cross a section; skip furniture/page numbers (already separated) | Reference → paper resolution (DOI/arXiv/title match against the corpus or OpenAlex/Crossref) |
| Table / equation / figure records with page + bbox for highlighting | Optional LLM summary per section (local Qwen) for RAPTOR-lite |
| Small-to-big: return the section or neighbouring blocks around a matched passage | |

**Citation-graph expansion: use it as a tool, not as a ranking signal.** One 2026 LitSearch
experiment found PageRank fused by RRF **dropped dev nDCG@10 from 65.7 to 32.7**, and one-hop
expansion and score smoothing did not help [S, self-reported GitHub PR]. PaperQA2 uses citation
traversal for **recall** inside an agent [S]. alexandria's design (an explicit `paper_similar`
tool the agent may call) is the right shape. Keep it, and don't blend graph scores into the
dense ranking.

### 2.7 Benchmarks relevant to scientific papers

| Benchmark | Task | Useful numbers found |
|---|---|---|
| **LitSearch** (EMNLP 2024; 597 queries; in MTEB as `LitSearchRetrieval`) | find the cited paper from a literature question | Dense +24.8 R@5 over BM25; LLM rerank +4.4 [S]. 2026, self-reported, title+abstract index: BM25 nDCG@10 39.4; Qwen3-Embedding-0.6B 75.0 R@20 / 53.1 nDCG@10; **Qwen3-Embedding-8B 81.6 / 62.8**; + Qwen3-Reranker-4B **85.3 / 64.1** (397-q split; previous best PairSem 81.8 / 61.1); the paper-protocol query instruction beat raw queries by ~5 points on 0.6B [S, GitHub PR] |
| **SciFact / SCIDOCS** (BEIR, MTEB) | claim verification; citation prediction | Qwen3-Embedding-8B nDCG@10 SciFact 0.787, SCIDOCS 0.327 [S, catalogue]; no Nemotron 3.5 or voyage-4 per-dataset scores found |
| **MTEB Eng v2 / MMTEB** | general | Qwen3-Embedding-8B Eng-v2 mean 75.22, retrieval 69.44 [S, Qwen paper table]; MMTEB: Qwen3-Emb-8B 70.6, llama-embed-nemotron-8b 69.5, Gemini Embedding 68.4 (same table) [S]; jina-v5-text-small Eng 71.7, BEIR 56.67 [S]. No live leaderboard snapshot for Nov 2026 was retrieved |
| Qasper | QA over NLP papers, with evidence annotations | Used by a May 2026 chunking study (arXiv 2606.00881), which found chunking "fragile"; no usable numbers on the abstract page [V abstract] |
| SciRepEval, ARQMath, M3SciQA | paper similarity; formulas; figures and tables | see [RD §1.3] |

---

## 3. Model alternatives (late 2026)

| Model | Type | Licence | Size / dim / ctx | Quality signals (self-reported unless noted) | Hosted price | Local |
|---|---|---|---|---|---|---|
| **Nemotron-3.5-Embed-1B** (BF16 / NVFP4) | text+image single-vector | OpenMDW-1.1 | 1.55 B; 2048 → 1024/512; 32 k | ViDoRe v3 ~58; text tower = Nemotron-3-Embed-1B (RTEB 72.4, MMTEB-Retr 71.1) [RD §1.1] | DeepInfra **$0.015/M** [RD, S] | vLLM / Transformers; no GGUF [RD] |
| Nemotron-3.5-Embed-8B | text+image | OpenMDW-1.1 | 8.4 B; 4096; 32 k | ViDoRe v3.1 61.2 [RD] | DeepInfra $0.035/M [S] | 8 B; GPU swap needed |
| **Nemotron-3.5-Rerank-8B** | cross-encoder text+image | OpenMDW-1.1 | 8.4 B; 32 k | ViDoRe v3 67.5; BEIR 63.18 (community) [RD] | DeepInfra **$0.05/M** [S] | 8 B |
| llama-nemotron-embed-1b-v2 / rerank-1b-v2, 500m-v2 | text | NVIDIA open model licence [K] | small | fast on one RTX 5090 [RD §1.1, S] | NIM / OpenRouter (rerank-vl-1b-v2 listed) [S] | yes |
| **Qwen3-Embedding-0.6B / 4B / 8B** | text | Apache-2.0 | up to 4096 (MRL); 32–40 k | 8B: MTEB-Eng-v2 75.22 / retr 69.44; LitSearch 81.6 R@20 [S] | OpenRouter **$0.01/M** (8B; Nebius / DeepInfra / SiliconFlow) [S] | **official GGUF**, llama.cpp `--embedding` [RD] |
| **Qwen3-Reranker-0.6B / 4B / 8B** | cross-encoder | Apache-2.0 | 32 k | BEIR 8B 65.11 (community); + 4B on LitSearch → 85.3 R@20 [S] | OpenRouter 8B $0.20/M [S] | community GGUF, llama.cpp `--reranking` [RD] |
| Qwen3-VL-Embedding / -Reranker 2B, 8B | multimodal | Apache-2.0 [S] | — | ViDoRe v3 emb 59.0, rerank 66.7 [RD] | — | community GGUF |
| **voyage-4-large / voyage-4 / voyage-4-lite** | text (hosted) | proprietary | — | no public SciFact/LitSearch numbers found; Anthropic found Voyage among the best for contextual retrieval (older gen.) [V] | **$0.12 / $0.06 / $0.02 per M**, 200 M free tokens; batch −33 % [V] | no |
| **voyage-context-4** | contextualised chunk embeddings (chunk vectors see the whole document) | proprietary | — | (not checked) | $0.12/M [V] | no. A hosted "late chunking" without the plumbing |
| voyage rerank-2.5 / -lite | reranker | proprietary | 32 k | (not checked) | $0.05 / $0.02 per M [V] | no |
| Cohere Embed v4 / Rerank 3.5–4 | hosted | proprietary | — | (not checked) | Embed v4 ~$0.12/M [S]; rerank priced per search [K] | no |
| jina-embeddings-v5-text small / nano (Feb 2026) | text | **CC-BY-NC-4.0** | 0.6–0.7 B / nano | MTEB-Eng 71.7 / 71.0; BEIR 56.67; LongEmbed 66.4 [S] | Jina API ~$0.05/M [S] | yes. Personal use only (acceptable per user, 2026-11-23) |
| jina-embeddings-v4 | text+image, single + multi-vector | CC-BY-NC [K] | 3.8 B (Qwen2.5-VL) [K] | — | — | yes |
| BGE-M3 | dense + sparse + multi-vector in one model | MIT [K] | 568 M; 1024; 8 k [K] | older (2024) [K] | — | yes; CPU-feasible |
| Gemini Embedding 2 (GA 2026) / gemini-embedding-001 | hosted, multimodal | proprietary | — | MMTEB mean 69.9 (Google, via ZenMux) [S] | OpenRouter $0.20/M [S]; 001 ≈ $0.15/M [K] | no |
| OpenAI text-embedding-3-small / -large | hosted | proprietary | 1536 / 3072 | 2024-era [K] | **$0.02 / $0.13 per M**, batch ½ [S] | no |
| Microsoft harrier-oss-v1 (270 M / 0.6 B / 27 B) | text | MIT [S] | — | 27B #1 open MMTEB-v2 (74.3); 0.6B 69.0 [RD] | — | 0.6 B yes |
| EmbeddingGemma (308 M), EmbeddingGemma 2 (Oct 2026) | text (2: multimodal) | Gemma terms [K] | small | #1 < 500 M on MTEB-Eng (v1, 2025) [S] | — | CPU-feasible |
| LateOn / ColBERT-Zero / GTE-ModernColBERT | late interaction | Apache-2.0 | ~150 M | BEIR 57.2 / 55.4 / 54.7 [S] | — | yes (PyLate) |
| SPECTER2 | paper-level (title+abstract), citation-trained | Apache-2.0 | 110 M | SciRepEval 71.1 [RD] | — | yes. For "related papers" only |

**Cost at this scale [M]:** re-embedding the whole 2 545-paper corpus at passage level ≈ 2 545 ×
13 k tokens ≈ 33 M tokens → **$0.33 (Qwen3-8B on OpenRouter) – $0.50 (Nemotron 1B on DeepInfra)
– $2 (voyage-4)**, or $0 locally when the GPU is free. Hosted embeddings are not a cost
decision; they are a privacy and GPU-contention decision.

**On the "Nemotron" label:** the docs' configuration (`qwen3-embed`, rerank alias `nemotron`)
suggests the embedder may already be Qwen3-Embedding, with a Nemotron or NeMo-compatible
reranker. Check with `alexandria paper-index inspect` and the rerank server's model list before
changing anything.

---

## 4. Easy quality fixes for alexandria, ranked by expected gain against effort

Gains are expectations from the evidence above, not measurements. Validate them with §5, in this
order: each fix is a small, separable change.

| # | Fix | Expected gain | Effort | Where |
|---|---|---|---|---|
| 1 | **Stop losing text.** Chunk managed text to ~1 600–2 400 characters (≈ 400–600 tokens), paragraph-aligned, 10–15 % overlap (or paragraph boundaries without overlap); don't cut at 6 000. At minimum, split at index time instead of `text[:6000]` | **High** for passage-level questions about managed papers: about half the body text becomes searchable | Low | `source.py` (`chunk_chars`), `corpus.py:208` |
| 2 | **Check and fix the reranker prompt.** Confirm which model serves `ALEXANDRIA_RERANK_MODEL`. Use that model's own template: none for NIM `/ranking`; Qwen3-Reranker's yes/no instruct for Qwen3; keep the mxbai one only for mxbai | Unknown, possibly large (a mismatched template degrades a cross-encoder) | Trivial | `rerank.py:13-22` |
| 3 | **Over-fetch, then rerank.** Retrieve 50 records (or 3–5 × k), rerank, then cut to k. Rerank **record or passage text**, not the 6 000-char concatenation; aggregate to papers afterwards | Medium–high: the reranker can rescue documents ranked 11–50 (Anthropic used 150 → 20 [V]) | Low | `tool.py:110-120`, `dense.py:190-215` |
| 4 | **Contextual header on every record.** Prepend `"{title} ({year}) › {section heading} › {kind}"` to the embedded text; drop `[[PHYSICAL_PAGE n]]` from it (keep the page in metadata) | Medium: the deterministic part of contextual retrieval (Anthropic −35 % with LLM context [V]); helps chunks that never name the paper's topic | Low (re-embed ≈ $0.3–0.5 or free locally) | `corpus.py:206-249`, `full.py:610-640` |
| 5 | **Add BM25 (SQLite FTS5) over the same records and fuse with dense by RRF.** Alongside it, replace the substring "all terms" filters in the evidence tools with the ranked FTS query | Medium: exact names, acronyms and numbers; Anthropic +14 points of failure reduction on top of contextual embeddings [V] | Low–medium | new FTS table next to the sidecar; `backend.py:954-1010, 2302-2307` |
| 6 | **Separate reference strings from content.** Index `reference` records in their own kind, excluded from default `paper_retrieve`; use them for the citation graph and "who cites X" | Low–medium: removes a systematic false-positive source | Trivial | `processor.py:1016-1029`, filter in `dense.py` |
| 7 | **Two query instructions.** Keep the paper-discovery instruction for paper records; use a passage instruction ("retrieve passages that answer the question") for chunk, table and equation records, or embed two indexes | Low–medium (Qwen3 instructions moved LitSearch by ~5 points on 0.6B [S]) | Low | `dense.py:30-34` |
| 8 | **Section, table and equation records for legacy papers**, by running the paperparse Chandra parser on their PDFs and ingesting its JSON (structure units, [DS §1.2]) | High for the 2 545 legacy papers, which today have no body text in the index | Medium (GPU time: ~2 545 × 1.7 min ≈ 72 h laptop, or Modal ≈ $130–250 [M, estimate]; Datalab balanced ≈ 2 545 × 15 × $0.003 ≈ $115 [M]) | new ingest adapter |
| 9 | **Paper aggregation.** Max-pool (today) vs the sum of the top 2–3 records vs reranker-on-best-passage | Low; measure | Trivial | `dense.py:206-212` |
| 10 | **Model swap** (Qwen3-Embedding-8B ↔ Nemotron-3.5-Embed-1B ↔ voyage-4; reranker Qwen3-Reranker-8B ↔ Nemotron-3.5-Rerank-8B) | Probably smaller than 1–5; decide on our eval | Low per trial (re-embed cents) | env + rebuild |
| 11 | Matryoshka 1024-d / int8 | Storage only | Trivial | — |

Not recommended now: late chunking, proposition indexing, RAPTOR trees, ColBERT and page-image
retrievers (§2), and fusing citation-graph scores into the ranking (§2.6).

---

## 5. A small evaluation plan (cheap, on the user's own papers)

### 5.1 Query set: 100–150 queries in three parts

| Part | How it is built | Labels | Cost |
|---|---|---|---|
| **A. Citation contexts (paper level), ~50** | From `ReferenceEntry` rows that resolve to a corpus paper (DOI/arXiv/entity match, the joins in `backend.py:1866-1918`), take the citing sentence (alexandria's managed corpus has citation mentions; otherwise the sentence containing the `[n]` marker). Strip the citation marker and author names; optionally have local Qwen rewrite it as a question, LitSearch-style | relevant = the cited paper (graded: other papers cited in the same sentence = partially relevant) | $0 (SQL + local Qwen) |
| **B. Generated passage questions (chunk level), ~50** | Sample random passages, tables and equations (stratified by kind). Local Qwen 27B writes one question answerable only from that unit, and a second local pass checks that the answer is in the unit and not generic (drop failures) | relevant = that unit; same-section neighbours = partial | $0 (local GPU, while Chandra is down) |
| **C. Real queries, 20–50** | Mine the queries the retrieval Agent issued from alexandria run artifacts (every run writes inspectable artifacts [V README]), plus a few the user writes | pool the top 10 from every system variant; judge with local Qwen; send only disagreements or uncertain cases to Opus (≤ $1–3, within the escalation budget) or to the user | ≤ $3 |

Also run **LitSearch** (597 queries) through the `mteb` package to compare embedders on public
data. Embedding the LitSearch corpus (~64 k title + abstract) is ≈ 20 M tokens → **≈ $0.2–0.4
hosted** [M, estimate; corpus size K].

### 5.2 Metrics

- **Candidate recall:** Recall@50 (paper and chunk level) **before** rerank, which bounds what
  the reranker can do.
- **Ranking:** nDCG@10 and MRR@10 **after** rerank; Recall@10 for the Agent's working set.
- **Evidence hit:** whether the returned snippet contains the answer span (part B, by string or
  LLM check).
- **Latency and cost** per query.
- Tools: `ranx` or `pytrec_eval` [K]; keep TREC-style qrels and run files in the repo.
- **Statistics:** paired bootstrap or randomisation test between variants. With about 100
  queries, treat Δ nDCG@10 < 3–5 points as noise [K].
- Evaluate the **retriever without the Agent** first (deterministic, `examples/paper_dense_retrieval_mwe.py`
  is the hook [V docs]), then a few end-to-end Agent runs.

### 5.3 Run order (each step is one variable)

baseline → fix 1 (chunking) → fix 4 (header) → fix 5 (BM25 + RRF) → fix 3 (over-fetch + rerank
passages) → fix 2 (template) → fix 6/7 → model swaps. Re-embedding costs cents hosted, or GPU
time locally; nothing in the plan needs Opus beyond the optional ≤ $3 for judging.

---

## 6. Implications for paperparse's own store (stale items in the 11-20 design)

- The chunk design (schema units + headers + hybrid + RRF + rerank) [DS §1] matches the evidence
  above and stays valid. The 400-token passage target is in the right range.
- **Stale:** the chunker (`src/paperparse_ext/store/chunker.py`) reads the old `paperparse.model.Document`.
  The Chandra JSON needs a new reader (§2.6). Citation-context and reference units can't be built
  until citations are re-linked.
- **Two stores now exist** (alexandria's SQLite + NumPy sidecar, paperparse's Postgres +
  pgvector). The architect should choose: either paperparse produces bundles that alexandria
  ingests, or alexandria's retriever moves onto the paperparse store. Both work at this scale;
  one index, one eval.
- The [DS R5] reranker A/B (Nemotron-3.5-Rerank-8B vs Qwen3-Reranker-8B) can run on the §5 set.

## 7. Not verified / open

- Which embedding and rerank models the user's alexandria deployment actually runs (environment
  variables; no index or model on this machine).
- That alexandria's reranker template is mxbai-rerank-v2's: the wording matches a community copy
  of the reference template [S]; the official file was not read.
- 2026 LitSearch numbers come from one self-reported GitHub PR, with different splits.
- No independent SciFact/SCIDOCS/LitSearch numbers for Nemotron 3.5, voyage-4 or Gemini Embedding 2.
- No live MTEB leaderboard snapshot for November 2026 was read; MTEB rankings above are from
  papers and secondary pages.
- Cohere and Jina current prices were not checked at the vendor (cohere.com was not fetchable).
- Splunk's "2× ranking quality" and the 50-paper Vecta/FloTorch benchmark are second-hand.

## Sources

- alexandria code [V]: `tools/paper_retrieval/{dense,corpus,backend,rerank,tool,models}.py`,
  `tools/paper_processing/{source,processor,full,reader}.py`, `llm/_embeddings.py`, `cli.py`;
  docs `docs/paper-retrieval.md`, `docs/paper-processing.md`, `docs/tools.md`, `README.md`.
- [Anthropic, Contextual Retrieval](https://www.anthropic.com/engineering/contextual-retrieval) [V].
- [NVIDIA, Finding the best chunking strategy (2025)](https://developer.nvidia.com/blog/finding-the-best-chunking-strategy-for-accurate-ai-responses/) [V].
- [Beyond Chunk-Then-Embed, arXiv 2602.16974](https://arxiv.org/abs/2602.16974) [V abstract];
  [Reconstructing Context, arXiv 2504.19754](https://arxiv.org/abs/2504.19754) [S];
  [Chunking Methods on RAG, arXiv 2606.00881](https://arxiv.org/abs/2606.00881) [V abstract];
  [Splunk chunking benchmarks](https://www.splunk.com/en_us/blog/artificial-intelligence/chunking-techniques.html) [S];
  [HRR, arXiv 2503.02401](https://arxiv.org/pdf/2503.02401) [S];
  [GraLC-RAG, arXiv 2603.22633](https://arxiv.org/pdf/2603.22633) [S].
- [PaperQA2, arXiv 2409.13740](https://arxiv.org/html/2409.13740v2) [S];
  [FutureHouse engineering blog](https://www.futurehouse.org/research/engineering-blog-journey-to-superhuman-performance-on-scientific-tasks) [S].
- [LitSearch (EMNLP 2024)](https://aclanthology.org/2024.emnlp-main.840.pdf) [S];
  [research-copilot LitSearch PR](https://github.com/pokhriyal-anmol/research-copilot/pull/1) [V page, self-reported numbers].
- Models: [Qwen3 Embedding paper](https://arxiv.org/abs/2506.05176) [S];
  [Qwen3-VL-Embedding/Reranker](https://arxiv.org/pdf/2601.04720) [S];
  [Voyage pricing](https://docs.voyageai.com/docs/pricing) [V];
  [jina-embeddings-v5-text](https://arxiv.org/html/2602.15547v1) [S];
  [mxbai-rerank-large-v2](https://huggingface.co/mixedbread-ai/mxbai-rerank-large-v2) [V];
  [mxbai v2 template (community seq variant)](https://huggingface.co/michaelfeil/mxbai-rerank-base-v2-seq) [S];
  [OpenRouter Qwen3-Embedding-8B](https://openrouter.ai/qwen/qwen3-embedding-8b) [S];
  [OpenRouter Qwen3-Reranker-8B vs rerank-2.5](https://openrouter.ai/compare/qwen/qwen3-reranker-8b/voyageai/rerank-2.5) [S];
  [Superlinked Qwen3-Embedding-8B per-dataset](https://superlinked.com/models/qwen-qwen3-embedding-8b) [S];
  [LateOn / ColBERT-Zero](https://huggingface.co/blog/lightonai/colbert-zero) [S];
  [PyLate](https://arxiv.org/abs/2508.03555v1) [S];
  [OpenAI embedding prices (aggregator)](https://www.costbench.com/software/embedding-apis/openai-embeddings/) [S];
  Nemotron 3.5 line and other model facts via [RD §1].
