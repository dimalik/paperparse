# Research: retrieval and RAG over a structured academic corpus (85k arXiv papers)

Date: 2026-11-27. Web research only; no code, installs or keys. Complements
`RESEARCH-20261124-indexing.md` (granularity, rerankers, benchmarks for alexandria),
`RESEARCH-20261126-literature-agent.md` (S2/OpenAlex APIs, agent prior art) and
`DESIGN-20261127-indexing-85k.md` (the ~8M-record index design). Where this brief repeats
those, it adds numbers and sources rather than restating decisions.

Convention: every claim carries a source URL and the source's date. **[unconfirmed]** marks
claims taken from search snippets, secondary/aggregator pages, vendor self-reports that I could
not cross-check, or my own background knowledge not re-verified in this session.

---

## 0. Summary

1. **Hybrid + contextualised chunks + rerank is the boring, proven core.** Anthropic's measured
   ladder: contextual embeddings cut top-20 retrieval failures 35% (5.7%→3.7%), adding contextual
   BM25 49% (→2.9%), adding a reranker 67% (→1.9%) (anthropic.com/news/contextual-retrieval,
   2024-09-19). Our parsed heading paths + title + abstract give most of that context for free, with
   no LLM pass at all.
2. **Chunking choice matters less than people think; structure-based chunking is a safe default.**
   The 2026 reproducibility studies say simple structure-based chunking beats LLM-guided chunking
   for corpus-wide retrieval (arXiv 2602.16974, 2026-02). In PaperQA2, chunk size (750–3000 tokens)
   and the parser had no significant effect on LitQA2 (arXiv 2409.13740, 2024-09).
3. **Agentic search with LLM relevance judging and citation chasing is where the large gains are on
   paper finding.** On PaperFindingBench, Asta Paper Finder scored more than double a ReAct
   baseline (allenai.org/blog/astabench, 2025-08). Recursive bibliography expansion raised recall
   from under 20% to over 80% on a 250-paper benchmark (arXiv 2605.29234, ACL 2026, 2026-05).
   PaperQA2's citation traversal significantly raised DOI recall (arXiv 2409.13740).
4. **Citation contexts work as anchor text.** Indexing citing sentences as a field of the cited paper
   is old and proven. Ritchie measured up to +7.4% (Cambridge TR-744, 2009). Referral augmentation
   reports +37 and +21 points absolute Recall@10 on ACL paper retrieval (arXiv 2305.15098, 2023).
   We have the reference lists and in-text citations, so this is cheap for us.
5. **Results and tables need their own record type and a result-tuple layer.** LLM extraction of
   (task, dataset, metric, score) has largely replaced AxCell-style pipelines, but published accuracy
   is still modest. There is no good off-the-shelf benchmark for retrieving scientific table cells,
   so we must build a small gold set ourselves.
6. **For figures, caption + in-text mention + OCR text first.** ColPali-style page retrieval wins
   large margins only over *OCR-only* baselines (ArxivQA nDCG@5 79.1 vs 31.6 OCR-BM25, a
   third-party table in arXiv 2609.13268, 2026). We already have clean captions, so visual
   embeddings are a later, optional tier.
7. **Embedders.** Qwen3-Embedding-8B/4B are top open models on MTEB-eng-v2 retrieval (69.4 / 68.5;
   arXiv 2506.05176, 2025-06). They run free on our H100s and beat gemini-embedding-001 (64.4) and
   NV-Embed-v2 (62.8) there. text-embedding-3-small is far behind on public leaderboards. On
   scientific *paper-finding*, general LLM embedders beat SPECTER2/SciNCL for natural-language
   queries (LitSearch: GritLM 74.8 R@5, 24.8 points above BM25; arXiv 2407.18940).
8. **ANN at 8M vectors is a solved problem as long as we pick the right tool.** Brute-force
   sqlite-vec scales linearly (about 39 ms per 100k vectors, so seconds at 8M) and is the wrong
   tool. Use HNSW (FAISS, usearch or hnswlib) with int8 vectors, or binary vectors with int8/fp32
   rescoring. Binary + rescore keeps about 96% of retrieval quality at 32× less memory (HF blog,
   2024-03-22).

The ranked top-10 list is in §10.

---

## 1. Indexing structured scientific documents

### 1.1 Chunking evidence

| Finding | Source (date) |
|---|---|
| Contextual Retrieval: prepend a 50–100-token LLM-written context to each chunk before both embedding and BM25. Measured top-20 failure rate 5.7% → 3.7% (embeddings), → 2.9% (+contextual BM25), → 1.9% (+rerank). Prompt caching makes the cost roughly $1 per million document tokens **[cost figure unconfirmed this session]** | https://www.anthropic.com/news/contextual-retrieval (2024-09-19) |
| Late chunking: embed the whole document with a long-context model, then mean-pool per chunk. Works without retraining and beats naive chunking on BEIR in the authors' tests | arXiv 2409.04701 (v1 2024-09, v3 2025-07); https://jina.ai/news/late-chunking-in-long-context-embedding-models/ |
| Structure-based chunking beats LLM-guided chunking for in-corpus retrieval. LumberChunker is best only for in-document retrieval | arXiv 2602.16974 (2026-02) **[snippet]** |
| 36 strategies × 6 domains × 5 embedders: content-aware chunking beats fixed-length splitting (nDCG@5) | arXiv 2603.06976 (2026-03) **[snippet]** |
| arXiv 7-domain study, 90 chunker×model configs: plain sentence splitting was consistently best among the heuristics tested | https://elib.dlr.de/221921/1/COINS_CAMERA_READY_IEEE_APPROVED.pdf (2025) **[snippet]** |
| PaperQA2: chunks of about 2,250 tokens with 750-char overlap. Neither the chunk size (750–3000 tested) nor Grobid vs PyMuPDF parsing significantly changed LitQA2 precision, accuracy or recall | arXiv 2409.13740 (2024-09) |
| Propositions (atomic facts) as the retrieval unit: +10.1 Recall@20 for unsupervised dense retrievers, +2.7 for supervised ones, versus passages | arXiv 2312.06648 (EMNLP 2024) |
| MixGR: fuse query/document granularities (proposition ↔ passage) for *scientific* retrieval | EMNLP 2024, https://aclanthology.org/2024.emnlp-main.579.pdf **[snippet]** |
| RAPTOR (recursive cluster-summary tree) on QASPER: F1 55.7 vs DPR 53.0 vs BM25 50.2 (GPT-4 reader) | arXiv 2401.18059 (ICLR 2024) |
| HiChunk/HiCBench: hierarchical chunk-boundary benchmark | arXiv 2509.11552 (2025-09) |

**Takeaways for us**
- Our paragraph records with `title › section path` prepended are already a deterministic
  "contextual chunk header". The open question is whether an LLM-written 1-sentence situating
  context adds anything on top for *scientific* text, where heading paths are informative. Test it
  on a 5k-paper slice before paying for 8M records. Use Anthropic's ablation ladder as the template.
- Late chunking is free if the embedder is a long-context mean-pooled model we host. Qwen3-Embedding
  uses last-token pooling, so late chunking does not apply directly **[unconfirmed: late chunking
  with last-token-pooled models]**.
- RAPTOR-style trees mostly help long-document QA (QASPER), not corpus-wide paper finding. Instead,
  use a cheaper per-paper summary record (a "paper card") and per-section summaries; see §1.2.

### 1.2 Multi-granularity indexes

Production systems in this space index at least two granularities:
- **Ai2 Scholar QA / Asta**: a `/snippet/search` endpoint over S2ORC passages of about 500 words
  (285.6M passages from 11.7M full-text papers, held in Vespa) and a separate paper-level
  search. Passages are scored with BM25 + dense, then a cross-encoder keeps the top 50
  (arXiv 2504.10861, 2025-04; https://allenai.org/blog/ai2-scholarqa).
- **Asta Paper Finder** queries *three dense indices with different snippet lengths* for each LLM
  reformulation, plus S2 keyword search. It judges candidates as markdown cards: title, abstract,
  matched snippets with their section titles (https://allenai.org/blog/paper-finder, 2025-03-26).
- **PaperRegister** (arXiv 2508.11116, 2025-08) turns abstract indexes into a hierarchical "register"
  tree for flexible-grained paper search **[snippet]**.

**Recommended record types** (matching our parsed JSON):
`paper_card` (title + abstract + LLM card: task/dataset/method/language/key results) ·
`section` (heading path + first N tokens or a summary) · `paragraph` (with header) ·
`table` (caption + header row + serialised rows, plus `table_row` records) · `figure`
(caption + in-text mention sentences + OCR text) · `cite_context` (citing sentence → cited paper).
Query routing (paper vs evidence) can be done by the agent and does not need a learned router.

---

## 2. Tables and results

### 2.1 What exists

| Work | What it gives us | Source (date) |
|---|---|---|
| AxCell (Papers with Code) | LaTeX-source pipeline: table classification, cell typing, linking to a leaderboard. Micro F1 25.8 vs IBM-TDMS 7.5 on TDMS extraction | arXiv 2004.14356 (2020); F1 numbers cited in arXiv 2408.10141 (2024) |
| SciREX | Document-level N-ary extraction of (task, dataset, metric, method), 438 papers **[size from memory, unconfirmed]** | ACL 2020 |
| "Exploring the latest LLMs for leaderboard extraction" | Evaluates LLMs on (T, D, M, S) quadruples | arXiv 2406.04383 (2024) |
| Instruction-finetuned TDMS extractor | A mid-size instruction-tuned LLM beats prior work | arXiv 2408.10141 (2024) |
| SciLead | 27 leaderboards from 43 NLP papers, manually curated, plus an LLM framework | arXiv 2409.12656 (2024) |
| LEAGUE (ex-LAG) | Leaderboards on demand from arXiv; at 20 items, 67.6% recall / 70.3% precision on "topic-related quality" | arXiv 2502.18209 (v2 2025-10) |
| LlmEvalDB | GPT-4o pipeline that extracts (dataset, model, prompting, shots, metric, score) from arXiv LLM papers | arXiv 2502.18791 (ACL 2025) |
| ImageNet metric extraction | Table-only metrics and ambiguous dataset references are the main error sources | NeurIPS 2025 workshop, https://neurips.cc/virtual/2025/122358 **[snippet]** |
| Position paper on Automatic Leaderboard Generation | Frames the field; notes that AxCell went into production at PwC | arXiv 2505.17465 (2025-05) |
| ModelTables | Corpus of AI-model tables; table search with dense retrieval reaches P@1 66.5% vs 54.1% for metadata-hybrid | arXiv 2512.16106 (2025-12) **[snippet]** |
| ArxivDIGESTables | 2,228 literature-review tables over 7,542 papers. Captions and in-text references raise table reconstruction quality | arXiv 2410.22360 (EMNLP 2024) |
| TableRAG | Schema retrieval + per-cell retrieval (distinct/frequent values only) so prompt length is independent of table size | arXiv 2410.04739 (NeurIPS 2024) |
| TARGET | Table-retrieval benchmark: dense beats BM25 by a wide margin on tables | arXiv 2505.11545 (2025-05) |
| Serialisation sensitivity | csv/tsv/html/markdown/ddl versions of the same table give materially different embeddings and retrieval | arXiv 2604.24040 (2026-04) **[snippet]** |
| TQA-Bench | Markdown is generally best for LLM table QA. HTML costs about 3× the tokens of CSV | arXiv 2411.19504 (2024-11) |

Context: **Papers with Code was retired around 2025-07-24**. It now redirects to HF Trending
Papers, and its archive survives as dumps (https://www.codesota.com/papers-with-code/shutdown,
2026; HF forum thread). **[secondary sources]** No live public SOTA table now covers the long
tail (for example "GEC on Italian"), so a local result layer is a real differentiator.

### 2.2 Practical design for "results for GEC on Italian"

1. **Two table views.** (a) A `table` record holding caption + header + first rows for embedding and
   BM25. (b) `table_row` records serialised as `caption | col1=val1 | col2=val2 ...` with the
   row-header column repeated, so a row can be matched alone. Use Markdown or key=value text for
   embedding. Keep HTML only as the canonical store, since it is noisy and token-heavy.
2. **Result tuples, extracted once by LLM.** One pass per table, with caption + header + the
   paragraphs that reference the table as context. Emit
   `{task, dataset, language, metric, split, method, value, is_proposed_method, cell_ref}`. Store
   them in a SQL table with normalised facet columns, and point every tuple back to its table cell
   for provenance. This is the TDMS problem; recent LLMs handle it, but the literature reports
   errors from table-only metrics and dataset aliasing. Normalise dataset/task names with an alias
   table (seed from the PwC archive dump).
3. **Query path.** Facet filter (task≈GEC, language=it) → tuples → render the source table cell(s)
   and caption. Fall back to `table_row` hybrid retrieval when the facets fail.
4. **Benchmark.** Build about 100 gold queries of the form (task, dataset/language, metric). Find
   candidate gold cells by grepping the PwC archive for papers that are in our 85k corpus, then hand
   check them. Metrics: tuple P/R, and cell-hit@k for retrieval.

---

## 3. Figures

- **ViDoRe**: v1 is saturated (best models above 90 on some tasks). On v2 the best models score
  about 59–65 nDCG@5; v3 uses nDCG@10, and Nemotron ColEmbed V2 led at 63.42 on 2026-02-03
  (arXiv 2505.17166, 2025-05; arXiv 2602.03992, 2026-02;
  https://huggingface.co/blog/QuentinJG/introducing-vidore-v3).
- **ArxivQA (in ViDoRe v1)**: ColPali 79.1 nDCG@5 vs OCR+BM25 31.6, OCR+BGE-M3 31.4 (third-party
  table in arXiv 2609.13268, 2026) **[verify against the ColPali paper, arXiv 2407.01449]**. The
  baseline is Tesseract OCR with no captions. It is not "clean caption + mention text", which is
  what we have. A 2025 study notes that ViDoRe's OCR baseline is weak (arXiv 2505.05666).
- **SciMMIR**: 530K figure/table image–caption pairs. General VLMs do poorly, OCR text helps, and
  BLIP-2 does best among the off-the-shelf models (arXiv 2401.13478, ACL Findings 2024).
- **SPIQA**: 270k QA pairs over figures and tables of 25,859 CS papers. Adding the full paper text
  or CoT figure selection helps (arXiv 2407.09413, NeurIPS 2024 D&B).
- **M3SciQA**: 1,452 questions over 70 NLP paper clusters (paper + its cited papers). Models
  are well below experts at locating figures and at cross-document reasoning
  (arXiv 2411.04075, EMNLP Findings 2024; CC-BY-4.0).
- Multimodal embedders are now available as APIs: **Gemini Embedding 2** (text+image+video+audio,
  8k text tokens, up to 3072 dims, MTEB Multilingual 69.9; about $0.20 per 1M tokens
  **[price from aggregators]**; https://deepmind.google/models/gemini/embedding/, preview
  2026-03-10, GA 2026-04-22 per Vertex docs). Qwen3-VL-Embedding runs locally (arXiv 2601.04720,
  2026-01).

**Verdict.** For papers, figure retrieval is driven by text: caption, the sentences that cite
"Fig. N", and the axis/legend OCR text. Embed that as the `figure` record. Add visual embeddings
of figure crops (Qwen3-VL-Embedding locally, or Gemini Embedding 2) only if a gold set shows
caption-only misses, for example "plot showing loss spikes". This is a cheap experiment: about
1M figures × 1 vector. Do not do page-level ColPali; we already have structure, and multi-vector
storage at about 1k vectors per page is costly.

---

## 4. References and citation graphs

### 4.1 Evidence

| Finding | Source (date) |
|---|---|
| PaperQA2 citation-traversal tool: removing it lowered accuracy (p=0.069, marginal) and significantly lowered DOI recall at every pipeline stage. RCS (LLM rerank + contextual summary) was the biggest win, and RCS depth 1→10 helped significantly | arXiv 2409.13740 (2024-09) |
| Asta Paper Finder: adds papers cited by many retrieved snippets to the candidate pool, then runs forward/backward citation tracking from the top papers in later rounds. A batched multi-armed bandit chooses between sources. The LLM judges each sub-criterion separately, then aggregates. On LitSearch over S2-scale search: perfectly relevant paper found for 89% of queries, highly relevant for 98% | https://allenai.org/blog/paper-finder (2025-03-26) |
| AstaBench: Paper Finder more than 2× the ReAct baseline on PaperFindingBench and +15% on LitQA2-FullText-Search | https://allenai.org/blog/astabench (2025-08); arXiv 2510.21652 (ICLR 2026) |
| Recursive bibliography expansion from the full text of a query paper: recall <20% → >80% on RollingEval-Jun25 (250 papers). An LLM judge rates only 51% of *human* citations as at least moderately relevant, vs 86–88% for the best AI rerankers, so human citation lists are not ground truth | arXiv 2605.29234 (ACL 2026, 2026-05) **[secondary summaries; verify numbers]** |
| CiteME: frontier LMs alone 4.2–18.5%; CiteAgent (GPT-4o + search + reading) 35.3%; humans 69.7% | arXiv 2407.12861 (NeurIPS 2024) |
| Citation-context ("anchor text") indexing: up to +7.4% | Ritchie, Cambridge TR-744 (2009), https://www.cl.cam.ac.uk/techreports/UCAM-CL-TR-744.html |
| Referral augmentation (index citing contexts as extra representations of the cited doc): +37 / +21 points abs Recall@10 on ACL paper retrieval over generative expansion baselines, no training | arXiv 2305.15098 (2023) |
| Citation-neighbourhood training (SciNCL) beats SPECTER by about 1.7–1.8 avg on SciDocs | arXiv 2202.06671 (EMNLP 2022) |
| HippoRAG 2: PPR over a passage+triple graph, seeded from embedding hits, beats standard RAG on multi-hop QA | arXiv 2502.14802 (2025-02/06) |
| OpenScholar: 45M papers / about 237M passage embeddings, retrieve → rerank → self-feedback; beats GPT-4o and PaperQA2 on correctness in ScholarQABench (6.1% / 5.5% in the Nature version) | arXiv 2411.14199; Nature 2026-02 press release https://www.natureasia.com/en/info/press-releases/detail/9228 |
| 2026 finding: *query* expansion gave no gain in candidate coverage for single-paper retrieval, but helped multi-paper retrieval | snippet in a 2026 paper, see the search on WASP 2026 https://aclanthology.org/2026.wasp-1.8.pdf **[unconfirmed attribution]** |

### 4.2 When graph expansion helps vs hurts (synthesis)
- **Helps**: recall-oriented *set* queries ("all papers on X"), known-item search when the query
  paraphrases how others describe a paper (citation contexts), and survey/lineage questions. In
  every system that reports gains (PaperQA2, Paper Finder, the ACL-2026 recursive expansion work),
  an **LLM relevance filter** sits after expansion.
- **Hurts**: precision-oriented single-answer queries ("the result for X on Y") and hub papers
  (Adam, BERT, ResNet), which flood the candidates. Expansion without filtering adds topic drift.
  Mitigations: weight edges by citing-context similarity to the query; down-weight by in-degree
  (IDF-like); expand only from papers judged relevant; cap fan-out per hop. All of these are design
  inferences **[not benchmarked in the sources]**.
- **Co-citation / bibliographic coupling / PPR**: no 2025 paper surfaced that isolates these
  against LLM-guided expansion on a literature benchmark **[gap]**. PPR is cheap on an 85k-node
  graph (sparse matrix power iteration in milliseconds), so treat it as an ablation arm.

### 4.3 What to build
1. Resolve reference-list entries to corpus papers (arXiv id/DOI/title fuzzy match). Edges then
   cover both in-corpus and out-of-corpus nodes; out-of-corpus nodes can carry S2 ids.
2. For each in-text citation marker, store the citing sentence (±1 sentence) and section path as a
   `cite_context` record attached to the **cited** paper. Make it a separate BM25 field and a
   separate dense list, because mixing it into the paper body dilutes it.
3. Agent tools: `references(paper)`, `cited_by(paper)` (in-corpus), `contexts(cited, citing?)`,
   `co_cited_with(paper, k)`, `coupled_with(paper, k)`, `ppr(seed_papers, k)`.

---

## 5. Keywords, document expansion, learned sparse, facets

| Finding | Source (date) |
|---|---|
| Doc2Query--: generate queries per document, then filter out the irrelevant ones, which reduces noise and helps BM25 | arXiv 2301.03266 (ECIR 2023) |
| Generated expansion on top of SPLADE-v3: best nDCG@10 gains of +4.8% NFCorpus, +8.9% TREC-COVID, +9.5% SciDocs (the best method varies by collection) | arXiv 2609.37911 (2026) **[snippet]** |
| LLM document expansion that strongly improves BM25 gives only marginal gains, or slight losses, under SPLADE. Lexical retrieval benefits most on term-sensitive sets such as SciFact | arXiv 2604.27421 (2026) **[snippet]** |
| Doc2Query++: topic-model keywords → LLM queries, with dual-index fusion for dense retrieval | arXiv 2510.09557 (2025-10) |
| Elicit runs SPLADE beside semantic search for transparency and reproducibility ("close to semantic search quality") | https://elicit.com/blog/semantic-search (2025-01-30 per index **[date pairing ambiguous]**) |
| Consensus: hybrid BM25 + vector over titles and abstracts of about 200M papers; ELSER (Elastic's learned sparse model) behind Consensus 2.0; "+30% accuracy" claim with no method given | https://consensus.app/home/blog/how-consensus-works/ ; https://www.elastic.co/customers/consensus **[vendor]** |
| Semantic Scholar: Elasticsearch top-1000 → LightGBM LambdaRank reranker with about 22 features (field matches, KenLM, citations, recency) | https://blog.allenai.org/building-a-better-search-engine-for-semantic-scholar-ea23a0b661e7 (2020); https://github.com/allenai/s2search ; feature count and A/B (+8% clicks, +9% MRR) via a third-party summary **[unconfirmed]** |
| CSFCube: faceted (background / method / result) query-by-example | arXiv 2103.14906 (2021) **[from memory]** |

**Takeaways.**
- With a strong dense model + reranker already in place, LLM keywords / doc2query mainly help
  the **BM25 leg** and **exact facet filtering**. Do not expect large nDCG gains on top of a
  hybrid stack; expect fewer zero-hit failures for abbreviation and synonym queries
  ("GEC" vs "grammatical error correction").
- The higher-value use of the same LLM pass is **structured facets** (task, dataset, language,
  method family, modality, metric, contribution type), because the agent can filter on them and
  they answer "Italian" exactly, where embeddings blur it. Produce these in the paper_card pass, and
  measure facet precision on 200 hand-checked papers.
- SPLADE (for example `naver/splade-v3`) on H100s over 8M records takes hours. It is the
  principled replacement for "BM25 + LLM keywords", and it gives the agent inspectable expansion
  terms. Treat it as an ablation arm, not a must-have.

---

## 6. Embedding models and rerankers

### 6.1 Embedders (numbers are from the sources named; benchmark versions differ, so compare within a row group only)

| Model | Key numbers | Cost / deploy | Source (date) |
|---|---|---|---|
| Qwen3-Embedding-8B / 4B / 0.6B | MTEB-eng-v2 **retrieval** 69.44 / 68.46 / 61.83; MMTEB 70.58 (8B, #1 on 2025-06-05) | Apache-2.0, local on H100; MRL dims; 32k ctx | arXiv 2506.05176 (2025-06); https://qwenlm.github.io/blog/qwen3-embedding |
| gemini-embedding-001 | MTEB-eng-v2 retrieval 64.35 (exp-03-07 version, in the Qwen3 table); 64.4 on the 2026-11 retrieval board | $0.15/1M tok; 2048-token input limit; 3072/1536/768 dims | https://developers.googleblog.com/en/gemini-embedding-available-gemini-api/ (2025-07); arXiv 2503.07891 |
| Gemini Embedding 2 | MMTEB 69.9, MTEB Code 84.0; multimodal | about $0.20/1M **[aggregators]**; 8k ctx | https://deepmind.google/models/gemini/embedding/ (2026-03) |
| NV-Embed-v2 | MTEB-eng-v2 retrieval 62.84 | non-commercial licence | arXiv 2506.05176 table |
| llama-embed-nemotron-8b | MMTEB #1 on 2025-10-21 (mean 69.46) | research/non-commercial | arXiv 2511.07025 (2025-11) |
| text-embedding-3-large / small | MTEB (old v1) 64.6 for large; 256-d large beats 1536-d ada-002 (Matryoshka) | $0.13 / $0.02 per 1M | https://openai.com/blog/new-embedding-models-and-api-updates (2024-01-25) |
| MTEB-eng-v2 retrieval board (2026-11) | leaders around 70–71 (Yuan Embedding 2.0, Ingot 8B); Qwen3-8B 69.4; gemini-001 64.4 | — | https://modelmenu.dev/benchmarks/mteb (2026-11-14) **[aggregator]** |
| Harrier-OSS v1 27B (Microsoft) | MTEB avg 74.27, retrieval 78.27 | — | https://data.prompt20.com/leaderboard/embedding (2026-11-18) **[aggregator; unverified]** |
| SPECTER2 (adapters) | strong on citation-proximity tasks in SciRepEval; general embedders (jina-v2) match or beat it on ad-hoc search (TREC-COVID 90.7 vs 89.5 nDCG) | 110M, local | https://github.com/allenai/SPECTER2 ; arXiv 2211.13308 ; arXiv 2507.13105 (2025-07) |
| LitSearch (scientific paper finding) | GritLM-7B 74.8 R@5, BM25 24.8 points lower; GPT-4 rerank +4.4 | — | arXiv 2407.18940 (EMNLP 2024) |
| DORIS-MAE | general embedders (E5-L-v2, ada-002) beat scientific IR models on complex multi-aspect queries | — | arXiv 2310.04678 (NeurIPS 2023) **[secondary page]** |
| BRIGHT (reasoning-intensive) | top MTEB model only about 18 nDCG@10 at release; best systems about 46 (2025-08); every top system uses LLM reranking or rewriting | — | arXiv 2407.12883; arXiv 2509.02558 (2025-09); arXiv 2508.07995 |
| Late interaction | Reason-ModernColBERT (150M) beats ≤7B dense models on BRIGHT; same backbone and data: late interaction 19.61 vs dense 12.31 | PyLate, local | https://www.lighton.ai/lighton-blogs/lighton-releases-reason-colbert (2025); arXiv 2508.03555 |
| BGE-M3, Jina-ColBERT-v2, ColBERTv2/PLAID, Voyage-3/4, Cohere embed-v4 | not re-benchmarked here; BGE-M3 gives dense + sparse + multi-vector in one model (arXiv 2402.03216) | — | **[background, unconfirmed this session]** |

**Implications.** text-embedding-3-small is the weakest model in our current set. The obvious
upgrade is **Qwen3-Embedding-4B or -8B, locally, at 1024–2048 MRL dims**. At about 8M records ×
about 300 tokens ≈ 2.4B tokens, that is roughly hours on a few H100s with vLLM
**[throughput estimate, not measured]**. The API equivalent would be about $360 on gemini-001 or
about $48 on 3-small. MTEB is not our domain, though: LitSearchRetrieval is in MTEB
(https://huggingface.co/datasets/mteb/LitSearchRetrieval), so run it plus our own gold set before
switching.

### 6.2 Rerankers

| Model | Numbers | Source (date) |
|---|---|---|
| Qwen3-Reranker-0.6B / 4B / 8B, reranking the top-100 of Qwen3-Embed-0.6B | MTEB-R 65.80 / 69.76 / 69.02 (first stage 61.82); MMTEB-R 66.4 / 72.7 / 72.9; BGE-reranker-v2-m3 57.03 (*below* the first stage) | arXiv 2506.05176 (2025-06) |
| Voyage rerank-2.5 / rerank-3 | vendor: +7.9% over Cohere 3.5; rerank-3 +2.1% over Cohere Rerank v4 Pro, +3.3% over Qwen3-Reranker-8B (93 datasets) | vendor posts via https://mongodb.com/company/blog/technical/case-against-llms-as-rerankers **[vendor]** |
| Rerank latency | rerank-2.5 median about 331 ms @K=50, 668 ms @K=200 | arXiv 2511.09545 (2025-11) |
| PaperQA2 RCS | the LLM reranker+summariser needs a strong model; GPT-3.5 or Llama-3-70B as RCS *lowered* accuracy | arXiv 2409.13740 |

**Implications.** The 4B Qwen3 reranker equals the 8B on English and is about 2× cheaper. A
generic cross-encoder can *hurt* a strong first stage (see BGE-reranker-v2-m3 above), so always
compare against "no rerank". For the agent's final selection, an LLM judge with per-criterion
scoring (Paper Finder style) beats any cross-encoder on complex criteria, but it costs about
$0.01–0.1 per query.

---

## 7. Benchmarks we could run

| Benchmark | Size | Unit measured | Corpus / arXiv overlap | Licence | Local cost | How to adapt to our 85k |
|---|---|---|---|---|---|---|
| **LitSearch** | 597 queries; 64,183-paper corpus | paper (R@5/R@20) | ACL/ICLR-centred ML/NLP papers, mostly on arXiv | MTEB mirror says MIT **[repo licence unconfirmed]** | trivial | **Best first target.** Ingest any of the 64k that we lack, or restrict to queries whose gold papers are in our corpus. Report on both "their corpus" and "our 85k + their gold" |
| **PaperFindingBench** (AstaBench) | 267 test / 66 val | paper set; LLM-judged relevance, recall-estimated score **[scoring detail unconfirmed]** | CS; Asta index, cutoff 2025-06-01 | Apache (agent-eval) **[unconfirmed]** | needs an LLM judge plus Asta corpus tools (S2 key) | Use queries only; judge our results with the same rubric-style LLM judge; papers absent from our corpus cap recall |
| **LitQA2-FullText-Search** | 75 test / 10 val | paper containing the answer | biology, cutoff 2024-10-17; low arXiv overlap | — | cheap | Low priority (biology) |
| **ScholarQA-CS2** | 100 test / 100 val | long-form report; rubric + citation P/R; Gemini-2.5-Flash judge | CS; Asta index, cutoff 2025-05-01 | — | about $ per run in judge calls | End-to-end agent eval; restrict citations to our corpus |
| **ArxivDIGESTables(-Clean)** | 100 test / 70 val (clean); 2,228 full | literature-review table generation | arXiv | HF dataset | cheap | Tests the results-table layer |
| **ScholarQABench** (OpenScholar) | 2,967 queries / 208 long-form answers **[counts vary by source]** | multi-domain QA | 45M OA papers | open | moderate | Use the CS subset |
| **CiteME** | 130 excerpts **[from memory]** | single cited paper | ML papers, mostly arXiv | open | trivial | Good for the `cite_context` and citation-agent tools; check gold in-corpus |
| **SciDocs / SciFact / TREC-COVID** (BEIR) | SciDocs 1k q / 25.6k docs; SciFact 300 test claims / 5.2k abstracts; TREC-COVID 50 q / 171k | abstract | S2 / biomed; little arXiv overlap | CC-BY-SA / CC-BY-NC **[from memory]** | trivial | Use only as embedder sanity checks |
| **DORIS-MAE** | 50–100 complex queries **[sources disagree]** | abstract | CS abstracts (arXiv-heavy) | open (Zenodo) | cheap | Good analogue for "distilled long chat" queries |
| **CSFCube** | 50 faceted queries **[from memory]** | abstract, by facet | CS (S2) | open | cheap | Tests facets |
| **RELISH** | about 3k seed docs **[from memory]** | doc-similarity | biomed | open | cheap | Skip |
| **SciRepEval** | 24–25 tasks | doc representation | S2 | open | moderate | Only for picking a doc-level model |
| **QASPER** | 5,049 q / 1,585 NLP papers; 13% need tables/figures | paragraph evidence + answer | arXiv NLP | CC-BY | cheap | **Section/paragraph-level gold.** Parse its papers with our parser; measure evidence recall@k in-paper and cross-paper |
| **QASA** | about 1.8k q / 112 papers **[from memory]** | paragraph | arXiv AI/ML | open | cheap | Same as QASPER |
| **SPIQA** | 270k QA, 25,859 CS papers | figure/table | arXiv conference papers | Google, open | cheap (test-A small) | Figure/table record retrieval: is the gold figure in the top k? |
| **SciMMIR** | 530k pairs | figure ↔ caption | arXiv | open | moderate | Only if we add visual embeddings |
| **M3SciQA** | 1,452 q (1,000 test) / 70 clusters | figure locate + cross-doc via citations | NLP arXiv | CC-BY-4.0 | cheap | **Tests figure + citation-hop together** |
| **BRIGHT** | 1,384 q | reasoning retrieval | StackExchange, LeetCode, etc.; not papers | CC-BY | cheap | Out of domain; skip except for reranker selection |
| **"What Should I Cite?"** | — | citation prediction RAG | arXiv | — | — | arXiv 2601.14949 (2026-01) **[snippet only]** |
| Leaderboard extraction: SciLead (43 papers), PwC archive dumps, LlmEvalDB | small | TDMS tuples | arXiv | various | cheap | Gold for the results layer |

**Own-corpus protocol (recommended).** (1) About 150 queries in three buckets: paper finding
(LitSearch-style, sampled from *citation contexts* in our own corpus, where the citing sentence
becomes the query and the cited paper is gold; this is the LitSearch construction), evidence
finding (QASPER-style), and results (TDMS). (2) Pool the top-20 from every system variant.
(3) Judge with Opus, then audit 20% by hand (in line with the "Opus-gold" direction). Citation-derived
gold is free and scales, but human citation lists under-cover relevant papers (arXiv 2605.29234),
so report recall against pooled LLM judgments too.

---

## 8. ANN at 1–10M vectors

Memory per 8M vectors: fp32 1024-d ≈ 33 GB; int8 ≈ 8 GB; binary ≈ 1 GB; plus about 0.5–1 GB
of HNSW graph at M=16 (arithmetic).

| Option | Notes | Source (date) |
|---|---|---|
| sqlite-vec | Brute force, linear: 3.55 ms @10k, 38.7 ms @100k → several seconds at 8M. Fine for filtered subsets only | https://marcobambini.substack.com/p/the-state-of-vector-search-in-sqlite ; HN comment https://hn.svelte.dev/item/47000535 **[third-party]** |
| Binary + int8/fp32 rescoring | binary alone keeps about 92.5%, with rescore 96.45%; 32× memory; about 25× faster. int8 keeps about 97–99% at 4× smaller and about 3.7× faster | https://huggingface.co/blog/embedding-quantization (2024-03-22) |
| Matryoshka truncation | OpenAI 3-large at 256-d beats ada-002 at 1536-d; quantization and MRL stack | OpenAI 2024-01-25; https://blog.vespa.ai/combining-matryoshka-with-binary-quantization-using-embedder/ |
| usearch | HNSW with native i8/f16/binary; vendor-measured build 2.3–4.4× faster than FAISS at 100M×1536 | https://github.com/unum-cloud/usearch **[vendor]** |
| pgvector vs Qdrant (50M × 768) | p95 36.7 ms (Qdrant) vs 60.4 ms (pgvector+pgvectorscale); QPS 471 vs 41 in the vendor test | https://www.tigerdata.com/blog/pgvector-vs-qdrant (2025-04) **[vendor; contradicting claims exist]** |
| FAISS (CPU HNSW or GPU IVF/CAGRA), hnswlib, LanceDB (IVF-PQ on disk) | all routine at 10M | background **[unconfirmed numbers]** |

**Recommendation.** One process-local index: FAISS `IndexHNSWFlat` on int8 or fp16, or usearch
i8, at about 8–16 GB RAM, with ef_search tuned to recall ≥0.95 against exact search on 1k
queries. Alternatively, a binary index for the first stage and int8 rescoring of the top 200.
Keep sqlite-vec only for "within these N papers" filtered search. Measure recall@100 versus exact
before trusting it.

---

## 9. Practitioner lessons (what actually moved metrics)

- **Semantic Scholar**: the biggest win was a learned reranker over cheap retrieval, using features
  that capture field matches (title/abstract/venue/author), citation count and recency. Public
  model at github.com/allenai/s2search (blog 2020). Lesson: popularity and recency priors matter for
  paper search.
- **Ai2 Asta / Paper Finder** (2025-03 / 2025-08): query decomposition into sub-criteria; several
  snippet indexes; citation chasing from relevant hits; LLM judges each sub-criterion; a bandit
  over sources; metadata re-weighting for "recent" or "classic". It more than doubled ReAct on
  PaperFindingBench. An open-source snapshot is on GitHub per the blog's 2025-08-21 update.
- **AstaBench finding**: GPT-5 *hurt* several specialised workflows while helping ReAct, so
  hand-crafted pipelines can lose value as base models change (arXiv 2510.21652 p.9). Aaron Tay
  makes the same argument on fixed-workflow tools (https://aarontay.substack.com/p/from-fixed-search-workflows-to-agentic,
  2026). Our NeMo-style loop should keep the LLM in control of tool choice.
- **Elicit**: semantic search over about 138M papers; SPLADE added for transparency;
  recall-oriented evaluation on BioASQ (https://elicit.com/blog/evaluating-elicit-paper-search).
  A 2025-12 post argues that RAG should start from a search engine, not only a vector DB
  **[post not read]**.
- **Consensus**: hybrid BM25 + vectors over titles and abstracts; ELSER (learned sparse); claims
  +7.4% average precision over Google Scholar (consensus.app blog) **[vendor]**.
- **Undermind**: adaptive multi-round search with LLM reading of candidates and citation
  exploration. Vendor benchmark: 73% mean recall at 10 min vs 29–39% for agentic web search
  configurations (https://undermind.ai/, 2026) **[vendor, unverified]**. Its 2024 whitepaper covers
  about 300 queries vs Google Scholar (https://www.undermind.ai/whitepaper.pdf, 2024-01).
- **Exa**: trains its own embedding models (Exa 2.0 trained >1 month on 144×H200,
  https://exa.ai/blog/exa-api-2-0, 2025-10) and uses link structure as a "neural PageRank" prior
  **[secondary]**. Lesson: link/citation priors plus a domain-tuned embedder.
- **OpenScholar**: a self-hosted datastore of about 237M passages; the retriever, reranker and LM
  were all trained for science; self-feedback with citation verification. Experts preferred its
  answers 51–70% of the time over expert-written ones (arXiv 2411.14199).
- **Citation accuracy ceiling**: about 80% citation precision at best for academic deep research
  tools (https://aarontay.substack.com/p/what-academic-deep-research-is-really) **[secondary]**.

---

## 10. Ranked top-10 ideas for our system

Gains are expected deltas on our own gold set; they are informed guesses from the cited evidence,
not measurements.

| # | Idea | Expected gain | Cost | How to benchmark |
|---|---|---|---|---|
| 1 | **Build the gold set first**: about 150 queries in three buckets. Paper finding is auto-generated from in-corpus citation contexts (LitSearch-style), plus LitSearch queries whose gold is in-corpus; evidence buckets come from QASPER/QASA papers parsed by us; results are about 50 TDMS queries. Opus pooled judging with a 20% human audit | Enables everything else | 1–2 days + about $20–50 of judge calls | — |
| 2 | **Swap the embedder to local Qwen3-Embedding-4B/8B** (1024–2048 MRL dims, int8) for paragraphs/cards; keep 3-small as an ablation | +5–15% R@20 on the paper/evidence buckets (MTEB retrieval gap 3-small→Qwen3 is large; LitSearch shows LLM embedders far ahead) | Hours of H100 time; no API cost | LitSearchRetrieval (MTEB) + our gold; nDCG@10, R@20/100 |
| 3 | **`cite_context` records**: citing sentences attached to the cited paper as a separate BM25 field and dense list, fused by RRF | +5–15% on known-item and paraphrase queries (Ritchie +7.4%; referral augmentation +21–37 R@10) | Low; we already parse citations; needs reference→corpus resolution | Citation-derived queries **must hold out** the source contexts to avoid leakage; CiteME; LitSearch |
| 4 | **Paper cards + facets** from one LLM pass per paper (summary, task, dataset, language, method, metric, contribution); index the card as its own record and the facets as filter columns | Large on facet queries ("…on Italian"); small on generic ones | About 85k × 3k tokens ≈ 255M input tokens: a few hours locally, or about $25–100 on a cheap API | Facet P/R on 200 hand-checked papers; facet-query subset of the gold |
| 5 | **Results layer**: `table_row` records + LLM-extracted (task, dataset, lang, metric, value, cell_ref) tuples with alias normalisation; agent tool `find_results(task, dataset, metric, lang)` | Turns "results for X on Y" from mostly failing into mostly working | About 1–2M tables, LLM pass ≈ low $100s or local; alias table work | 50 TDMS gold queries; tuple P/R vs a hand check; seed from the PwC archive overlap |
| 6 | **Agent: Paper-Finder-style criterion-decomposed LLM judging + citation chasing from judged-relevant papers** (refs + in-corpus cited_by + "cited by many hits"), with in-degree damping and fan-out caps | +10–30% recall on set queries (Paper Finder 2× ReAct; recursive expansion <20%→>80%) | LLM calls per query (about $0.05–0.5) | PaperFindingBench queries + our set bucket; recall@50 vs pooled judgments; measure precision loss too |
| 7 | **Rerank discipline**: Qwen3-Reranker-4B over the top-100 fused, with "no rerank" kept as a control; LLM-judge only for the final top-20 in the agent | +3–8 nDCG@10; avoids the case where a reranker underperforms the first stage | Local; about 1 s per query at K=100 | Gold set; per-bucket deltas |
| 8 | **Contextual headers ablation**: deterministic `title › section path` (have now) vs + LLM 1-sentence context (Anthropic) on a 5k-paper slice | 0–5%; likely small given good headings | Cheap on a slice | Anthropic-style top-20 failure rate on the evidence bucket |
| 9 | **ANN hygiene**: HNSW int8 (FAISS/usearch) or binary + int8 rescore; tune ef to ≥0.95 recall vs exact | Prevents silent recall loss; 4–32× memory savings | Low | recall@100 vs exact on 1k queries; p95 latency |
| 10 | **Figure records = caption + mention sentences + OCR**; later, an optional visual embedding of figure crops (Qwen3-VL-Embedding locally, or Gemini Embedding 2) | Moderate for figure queries; visual tier only if caption misses are common | Text: none. Visual: about 1M crops, one GPU-day **[estimate]** | SPIQA test-A + M3SciQA locate step + 30 own figure queries |

Not in the top 10, but worth an ablation later: SPLADE-v3 as a third list (Elicit/Consensus use
learned sparse; gains over BM25+dense are uncertain); PPR / co-citation as an agent tool
(cheap, but unproven against LLM-guided expansion); RAPTOR trees (for QA, not finding);
ColBERT / Reason-ModernColBERT for reasoning-heavy long-chat queries (strong on BRIGHT at 150M,
but multi-vector storage is costly at 8M records).

---

## 11. Not verified / open
- Exact PaperFindingBench scoring formula and licence; AstaBench appendix E not read.
- Exact numbers in arXiv 2605.29234 (secondary summaries only).
- Gemini Embedding 2 official price; Voyage-4 / Cohere embed-v4 / jina-v4 scientific numbers
  (not found).
- Whether an LLM-written chunk context beats a heading-path header on scientific text (no source).
- Elicit's 2025-12 "RAG should start from a search engine" post (not read).
- No public benchmark isolates co-citation / bibliographic coupling / PPR against LLM-guided
  citation expansion on modern literature-search sets.
- Sizes and licences marked "from memory" (SciREX, CiteME, CSFCube, RELISH, QASA, BEIR licences).
