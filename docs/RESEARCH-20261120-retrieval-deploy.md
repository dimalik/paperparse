# Research brief — retrieval stack and cheap team deployment for paperparse output

Date: 2026-11-20. Method: web search and model cards / vendor pages, plus a read of `docs/DESIGN.md`,
`docs/document.schema.json` and `docs/RESEARCH-20261118.md`. One local fact: `nvidia-smi` reports
an **RTX 5090 Laptop GPU, 24 463 MiB, 22 619 MiB in use** while the Qwen 27B VLM server runs [M].
No code was changed and no project data was sent anywhere.

Markers (same as RESEARCH-20261118): **[V]** read on the primary page (model card / vendor docs)
during this research · **[S]** from a search summary or secondary source, not checked at the
primary · **[K]** prior knowledge, not re-fetched · **[M]** measured or computed locally.
Almost every benchmark number in this field is **self-reported by the model's vendor**.

---

## 0. Recommendations (read this first)

1. **Stay on the Nemotron line, move to Nemotron 3.5.** NVIDIA released Nemotron 3.5 Embed (8B, 1B
   BF16, 1B NVFP4), Rerank 8B and Parse 0.6B on 2026-10-20/21 under **OpenMDW-1.1** (commercial use
   allowed) [V]. Embed 3.5 is *single-vector*, text+image, 2048-d (1B) with Matryoshka truncation
   to 1024/512, 32k context [V]. Its text tower was frozen, so **text vectors are in the same space
   as Nemotron-3-Embed-1B** — existing text indexes built with Nemotron 3 Embed stay valid [V].
   - Default embedder: **Nemotron-3.5-Embed-1B** (NVFP4 variant on Blackwell; 99.85 % of BF16 on
     ViDoRe v3 per NVIDIA [V]).
   - Reranker: **Nemotron-3.5-Rerank-8B** for quality (ViDoRe v3 rerank 67.56 vs Qwen3-VL-Reranker-8B
     66.03 [V]); but a community comparison puts it *below* Qwen3-Reranker-8B on text-only BEIR
     (63.18 vs 65.11) [S] — so for paper *text* chunks, A/B it against Qwen3-Reranker on our own
     queries before committing. `llama-nemotron-rerank-1b-v2` / `-500m-v2` are the cheap fallback [S].
2. **Do not make page-image late interaction the primary index.** paperparse already produces exact
   text, tables as grids, equations as LaTeX and figure bboxes — that is exactly what page-image
   retrievers exist to avoid needing. The top late-interaction model (nemotron-colembed-vl-8b-v2,
   ViDoRe v3 63.54) is **CC-BY-NC-4.0, research only** [V], and at 4096-d × up to 2 304 tokens per
   page it is ≈ **19 MB/page in fp16** [M, computed from card] — ~190 GB for 10 k pages. Use the
   single-vector multimodal embedder on **figure and table crops** (image + caption text) instead;
   that gets the visual signal at 4 KB per vector.
3. **GPU contention is the real constraint, not model quality.** The VLM leaves ~1.8 GB free on the
   24 GB laptop GPU [M]. No 8B embed/rerank model can be co-resident. Pattern:
   (a) **ingest-time**: embed in a batch *after* parsing, with the VLM unloaded (or on a hosted API);
   (b) **query-time**: queries must use the *same* embedder as the index — use the **hosted
   Nemotron 3.5 Embed** (DeepInfra lists Embed 1B $0.015, Embed 8B $0.035, Rerank 8B $0.05 per
   1 M tokens [S, vendor blog]) or keep Embed-1B-NVFP4 resident only if it fits in the slack
   (unverified — no VRAM figure published). A 1 000-paper corpus is ~15 M text tokens → **< $1 to
   embed via API** [M, estimate].
4. **One database: Postgres + pgvector, with BM25 via ParadeDB `pg_search` (AGPL) or plain
   `tsvector`.** The structured JSON maps naturally to relational tables (papers, sections, blocks,
   tables, equations, references, citation mentions → a citation graph via SQL joins), metadata
   filters are ordinary `WHERE`, and backups are `pg_dump`. Fuse lexical + dense with RRF. If
   multi-vector ever becomes necessary, VectorChord (pgvector-compatible) adds MaxSim rerank [S].
   Second choice: **LanceDB** (embedded, zero-ops, multivector MaxSim + BM25 FTS) [V docs]; third:
   **Qdrant** (1.20, 2026-10-22, added native BM25 on full-text index; multivector since 1.10) [S].
   Milvus/Vespa are over-built for 3–10 users.
5. **Chunk by the schema, not by token count.** One retrieval unit per schema object, each with a
   deterministic "contextual header" (paper title · section path · object label). This is Anthropic's
   Contextual Retrieval idea (−49 % failed retrievals with contextual embeddings + BM25, −67 % with
   rerank [V]) but with the context taken from our own structure instead of an LLM call. Details §2.
6. **Deployment: start on the user's machine behind Tailscale (≈ $0/month for ≤ 6 users)**, auth
   via Tailscale Serve identity headers. When the laptop stops being an acceptable server, move
   **DB + API to a small VPS (~€9–36/mo)** behind Cloudflare Tunnel + Access (free ≤ 50 users),
   keep parsing on the local GPU or Modal on demand, and use the hosted Nemotron API for query
   embeddings. Costs §4.

---

## 1. Models

### 1.1 Nemotron retriever lineup (late 2026)

| Model | Date | Params | Modality / type | Dim / ctx | License | Self-reported numbers | Source |
|---|---|---|---|---|---|---|---|
| Nemotron-3.5-Embed-8B-BF16 | 2026-10-20 | 8.38B (Ministral-3-8B base) | text+image, single-vector, dense | 4096 (Matryoshka 1024/512 [S]); 32k [S] | OpenMDW-1.1 | ViDoRe v3.1 nDCG@10 61.17 (#1 dense as of 10/20); MIRACL-Vision 72.6 | [V] [HF blog](https://huggingface.co/blog/nvidia/nemotron-retriever-world-class-agentic-retrieval), [S] [developersdigest](https://www.developersdigest.tech/models/embeddings/nemotron-3-5-embed-8b) |
| Nemotron-3.5-Embed-1B-BF16 / -NVFP4 | 2026-10-20 | 1.55B (card text; widget says 2B) | text+image, single-vector, mean-pooled | 2048 → 1024/512; 32k incl. image tokens; image longest edge 1120–1540 px | OpenMDW-1.1 | ViDoRe v3 img/text/both 58.02/57.80/58.82; NVFP4 retains 99.85 % | [V] [HF card](https://huggingface.co/nvidia/Nemotron-3.5-Embed-1B-BF16) |
| Nemotron-3.5-Rerank-8B-BF16 | 2026-10-20 | 8.38B | text+image cross-encoder | 32k | OpenMDW-1.1 | ViDoRe v3 rerank (img+text) 67.56 vs Qwen3-VL-Reranker-8B 66.03; BEIR 63.18 vs Qwen3-Reranker-8B 65.11 (community) | [V] [HF card](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16); BEIR [S] (HF comment summarised in blog fetch) |
| Nemotron-3.5-Parse | 2026-10-21 | 0.63B | image → Markdown/HTML tables + boxes + reading order | — | OpenMDW-1.1 [S] | ParseBench 72.7–75.2, 10–16 pages/s on H100 | [V] HF blog. Relevant to the *parser* as a cheap cross-check, out of scope here |
| Nemotron-3-Embed-1B / 8B | 2026-07-16 | 1.14B / 8B | text | 2048 / 4096; 32k | (not checked) | 1B: RTEB 72.38, MMTEB-Retrieval 71.05 | [S] [NVIDIA API docs](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-embed-1b) |
| nemotron-colembed-vl-8b-v2 (+4B, 3B) | 2026-01-26 | 8B (Qwen3-VL-8B) | page image, **late interaction** | 4096 per token; ≤ 9 tiles × 256 tokens | **CC-BY-NC-4.0** | ViDoRe v1 92.65 / v2 65.16 (nDCG@5) / v3 63.54 (nDCG@10) | [V] [HF card](https://huggingface.co/nvidia/nemotron-colembed-vl-8b-v2), [paper](https://arxiv.org/abs/2602.03992) |
| llama-nemotron-embed-1b-v2, -300m-v2, -embed-vl-1b-v2; llama-nemotron-rerank-1b-v2, -500m-v2 | 2025 | small | text / VL | — | (not checked) | Run on one RTX 5090 (desktop, 32 GB): embed ~270–384 req/s; rerank-1b ~10 q/s @100 passages, 500m ~19 q/s | [S] [NVIDIA forum, 2026-10-31](https://forums.developer.nvidia.com/t/nemotron-retrieval-on-one-rtx-5090-4-9m-passage-miracl-zh-7-0m-ja-and-where-embedding-and-reranking-nims-top-out/387528) |

Runtimes on the 3.5 cards: Transformers 5.20, Sentence-Transformers, vLLM 0.32; listed hardware is
A100/H100/GB200 — **no llama.cpp/GGUF and no consumer-GPU VRAM figure** [V]. The forum post notes
the RTX 5090 is not on NIM's verified-GPU list [S]. *Unverified:* actual VRAM of Embed-1B-NVFP4 on
the laptop GPU; whether vLLM 0.32 runs it on sm_120 laptop parts.

### 1.2 Alternatives worth knowing

| Model | Type | License | Numbers (self-reported) | Note | Source |
|---|---|---|---|---|---|
| Tencent EVIE-4.5B / EVIE-8B (2026-09-04) | page-image dense, 2048-d, Prefix-MRL down to 64-d | Apache-2.0 [S] | ViDoRe v3 ~65.7–66.8 (best *single model* on the board per a 2026-10-23 post) | Best open-licensed page-image retriever found; single-vector so storage is cheap | [S] [HF](https://huggingface.co/tencent/EVIE-4.5B), [HF blog 2026-10-23](https://huggingface.co/blog/Ryenhails/pure-vision-vidore-v3) |
| Qwen3-VL-Embedding 2B/8B, Qwen3-VL-Reranker 2B/8B (2026-01) | multimodal embed / cross-encoder | Apache-2.0 [S] | Embed-8B ViDoRe v3 59.0; Reranker-8B 66.7 | GGUF builds exist (community) → could run in llama.cpp | [S] [arXiv 2601.04720](https://arxiv.org/abs/2601.04720) |
| Qwen3-Embedding 0.6B/4B/8B + Qwen3-Reranker | text | Apache-2.0 [S] | still top-5 MTEB Eng/Multi v2 (Oct 2026) | **Official GGUF** for llama.cpp `--embedding --pooling last`; reranker via `--reranking` `/v1/rerank` (community GGUF) | [S] [HF GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF), [tigerdata](https://www.tigerdata.com/blog/finding-the-best-open-source-embedding-model-for-rag) |
| Microsoft harrier-oss-v1 270M / 0.6B / 27B | text | MIT [S] | 27B #1 open on MTEB Multilingual v2 (74.3); 0.6B 69.0 | 27B is VLM-sized — not viable alongside our VLM | [S] [HF](https://huggingface.co/microsoft/harrier-oss-v1-27b), [The Decoder](https://the-decoder.com/microsofts-bing-team-open-sources-harrier-embedding-model/) |
| SPECTER2 (Ai2, 2023) | paper-level (title+abstract), citation-trained | Apache-2.0 [K] | SciRepEval avg 71.1 | Still the reference for "related papers"/citation recommendation; no 2026 successor found | [S] [HF](https://huggingface.co/allenai/specter2_base), [SciRepEval](https://arxiv.org/abs/2211.13308) |

### 1.3 Benchmarks and where models land

| Benchmark | What it measures | Relevance to paperparse | Top open numbers found |
|---|---|---|---|
| ViDoRe v3 / v3.1 (nDCG@10, 8 public sets) | page-image (and text) retrieval over enterprise/visual docs | Medium — includes text and combined settings; few pure papers | Single model: EVIE-4.5B 66.76 [S]; colembed-8b-v2 63.54 [V]; Nemotron-3.5-Embed-8B 61.17 (dense) [V]. Pipelines with agents ~70 [S]. Different sources quote different splits — not strictly comparable |
| LitSearch (597 expert-checked ML/NLP lit-search queries; in MTEB as `LitSearchRetrieval`) | finding the paper that answers a literature question | **High** — closest to "search our papers" | 2024 paper: GritLM R@5 74.8, +24.8 over BM25; LLM rerank +4.4 [S] [arXiv 2407.18940](https://arxiv.org/abs/2407.18940). **No 2026 scores for Nemotron 3.5 found — run it ourselves** |
| SciDocs / SciFact (BEIR, MTEB) | citation prediction, claim verification | Medium | Not found per-model in 2026 sources — unverified |
| SciRepEval (24 tasks) | paper-level representations | Medium (paper similarity) | SPECTER2 71.1 [S] |
| ARQMath-3 | formula + text retrieval | Equations | Off-the-shelf dense retrievers degrade on math-dominated content; tuned/fused models (MaRF, ACL Findings 2026; SSEmb) win [S] [MaRF](https://aclanthology.org/2026.findings-acl.1277/), [SSEmb](https://arxiv.org/abs/2508.04162) |
| M3SciQA, TopoGraphRAG-Bench, UniDoc-Bench | multimodal multi-hop QA over figures/tables | Figure/table retrieval | Figure→table questions ~52 % for best graph-RAG systems [S] [arXiv 2610.09360](https://arxiv.org/html/2610.09360v1) |

Practical conclusion: **public leaderboards do not answer "best for our papers"**. Build a 50–100
query eval from our own corpus (LitSearch-style questions + "find the table/equation that …")
and use it the way BENCHMARK-v1 is used for parsing (P5).

---

## 2. Chunking that matches the schema

The `Document` already contains `sections`, `blocks` (with roles), `tables` (cell grids),
`equations` (LaTeX), `figures` (bbox + caption), `footnotes`, `references`, `citations`
(mentions linked to references), `insights`. Proposed retrieval units:

| Unit | Text that is embedded / BM25-indexed | Extra vectors | Why |
|---|---|---|---|
| **Paper** | title + abstract (+ insights, flagged as LLM-generated) | optional SPECTER2 vector | paper-level search, dedup, "related papers" |
| **Passage** | header `"{title} › {section path}"` + 1–3 consecutive body blocks within one section, ~200–500 tokens, never crossing a section | — | Section-aware; header = deterministic contextual retrieval (Anthropic: contextual embeddings alone −35 %, + BM25 −49 % failed retrievals [V] [anthropic.com](https://www.anthropic.com/engineering/contextual-retrieval)) |
| **Table** | header + caption + Markdown/row-major grid (truncate very large tables to header rows + first N rows; keep full grid in the DB) | image+text vector of the table crop (Nemotron 3.5 Embed accepts both) | Table-as-unit; structure-aware table chunking reported MRR 0.36 → 0.59 in hybrid [S] [arXiv 2605.00318](https://arxiv.org/abs/2605.00318) |
| **Equation** | header + LaTeX + the sentence before/after + equation label | — | Dense models are weak on math-dominant text [S]; pairing LaTeX with its prose is the cheap version of MaRF-style fusion. BM25 on LaTeX tokens catches exact symbols |
| **Figure** | header + caption + figure-text blocks | image vector of the bbox crop | Visual signal without page-image late interaction |
| **Citation context** | the sentence(s) around each `CitationMention` + the linked reference's title | — | Enables "who cites X for Y"; LitSearch-style queries are often answered by citing sentences. PaperQA2 additionally traverses citations for recall [S] [arXiv 2409.13740](https://arxiv.org/abs/2409.13740) |
| **Reference** | parsed fields (title, authors, venue, DOI) | — | Structured lookup + citation graph edges |

Every unit stores `paper_id`, `section_id`, page, bbox and object id so a hit can be shown
highlighted on the PDF page.

Other techniques, with evidence:
- **Hybrid BM25 + dense, fused with RRF**: standard; Anthropic's numbers above; LitSearch shows
  BM25 far behind dense alone, so BM25 is a complement for exact terms/symbols/acronyms [S].
- **Late chunking** (Jina, [arXiv 2409.04701](https://arxiv.org/abs/2409.04701)): embed the whole
  section then mean-pool per chunk. Nemotron 3.5 Embed mean-pools [V] and takes 32k context, so it
  is mechanically possible, but it needs token-level outputs (not exposed by the hosted API) and
  is "structure-blind" on its own (GraLC-RAG combines it with structure, [arXiv 2603.22633](https://arxiv.org/pdf/2603.22633)) [S].
  Low priority: our section headers give most of the same context.
- **Chunk-size tinkering has small effect**: a 2026 study attributes only 0.9–2.0 % of answer variance
  to chunking strategy [S, abstract only] ([SciTePress](https://www.scitepress.org/Papers/2026/151504/151504.pdf));
  a 50-paper benchmark found recursive 512-token splitting beat semantic chunking (69 % vs 54 %)
  [S, via blog]. Do not over-invest; schema units + headers + rerank is the high-value part.
- **Rerank top 50–100** consistently helps (forum run: +2–3 nDCG@10 points on MIRACL/HotpotQA [S]).

---

## 3. Storage / index options

| Option | Dense + filters | BM25 / hybrid | Multi-vector (MaxSim) | Ops burden | License | Fit |
|---|---|---|---|---|---|---|
| **Postgres + pgvector** (+ ParadeDB `pg_search` or `tsvector`) | HNSW/IVF; SQL filters, joins (citation graph) | `pg_search` = Tantivy BM25 (AGPL-3.0) [S]; `tsvector` is built-in but not true BM25 [K]; RRF in SQL | Not native; **VectorChord** (pgvector-compatible) does MaxSim rerank [S] [docs](https://docs.vectorchord.ai/vectorchord/use-case/colbert-rerank.html) | One service you likely already know; `pg_dump` backups | PostgreSQL / pgvector permissive [K]; pg_search AGPL | **Recommended** — documents, metadata, graph and vectors in one place. pgvector 0.8.2 (Feb 2026) fixed CVE-2026-3172 [S, unverified] — stay patched |
| **LanceDB** (embedded) | IVF_PQ; SQL-ish filters | BM25 FTS index; hybrid with rerankers | Yes, MaxSim, cosine only; brute force without index can stall [V] [docs](https://docs.lancedb.com/search/multivector-search) | Zero server; files on disk/S3 | Apache-2.0 [K] | Best if we want multi-vector experiments without a server |
| **Qdrant** | HNSW, payload filters | 1.20 (2026-10-22): BM25 on full-text index, hybrid queries [S] [blog](https://qdrant.tech/blog/qdrant-1.20.x/) | Yes since 1.10 (MaxSim) [S] | One container | Apache-2.0 [K] | Good second store if retrieval outgrows Postgres; still need Postgres for the JSON |
| **sqlite-vec + FTS5** | brute force / small ANN | FTS5 + RRF pattern [S] [Willison](https://simonwillison.net/2024/Oct/4/hybrid-full-text-search-and-vector-search-with-sqlite/) | No | None | MIT | Fine for a single user / prototype; 0.1.x pre-1.0, release cadence irregular [S] |
| **Milvus 2.6** | yes | BM25 since 2.5 [S] | Not confirmed for 2.6 [S] | Several components (etcd, object store, WAL) [K] | Apache-2.0 | Over-built for this team |
| **Vespa** | yes | yes | yes (tensor ranking) [K] | Highest; JVM cluster config [K] | Apache-2.0 | Only if retrieval becomes the product |

Storage arithmetic [M]: 1 000 papers × ~150 units × 2048-d fp16 = **~0.6 GB**; at 1024-d 0.3 GB.
Page-image late interaction: ColPali-style 1024×128-d ≈ 256 KB/page; colembed-8b-v2 ≈ 19 MB/page.
Compression exists (token pooling/merging, MUVERA ~70 % memory cut, DocPruner 50–60 %) [S]
([Weaviate MUVERA](https://weaviate.io/blog/muvera), [arXiv 2602.12510](https://arxiv.org/abs/2602.12510)) but adds complexity we don't need.

---

## 4. Deployment for 3–10 people

### 4.1 Options and monthly cost (excluding the existing GPU machine)

| Setup | Components | Monthly cost | Pros / cons |
|---|---|---|---|
| **A. Single box + Tailscale** | Postgres, API, llama.cpp VLM, embedder on the user's machine; Tailscale | **$0** for ≤ 6 users (Personal plan); Standard **$8/user** beyond [S] ([Tailscale pricing-v4, 2026-04-08](https://tailscale.com/blog/pricing-v4), [FAQ](https://tailscale.com/docs/reference/faq/pricing)); + electricity | Cheapest, private. Laptop must stay on and awake; GPU is shared between parsing and serving; the free plan's user count is the ceiling |
| **A'. Single box + Cloudflare Tunnel + Access** | same, exposed via `cloudflared`, Access with Google/GitHub SSO | **$0** ≤ 50 users; $7/user pay-as-you-go [S] ([Cloudflare plans](https://www.cloudflare.com/plans/sase-zero-trust.md)) | No client install for users; traffic transits Cloudflare. Free tier log retention short [S, unverified] |
| **B. VPS for DB+API, GPU local** | Hetzner-class VPS (Postgres + API + BM25), parsing still on the user's GPU pushing results up; query embeddings via hosted API | VPS **~€8.5–36/mo** after Hetzner's 2026 increases (CX33 ~€8.49, CPX32 ~€35.5–36) [S] ([Northflank](https://northflank.com/blog/hetzner-cloud-server-price-increases), [Hetzner notice](https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/)); embedding API **<$1–5/mo** at this scale [M est.] | Search stays up when the laptop is off. Hetzner restricted new cloud servers for new customers since 2026-06-26 [S] — have an alternative VPS ready |
| **C. VPS + serverless GPU** | B, plus Modal/RunPod running the 27B VLM for parsing on demand | Modal: L40S ~$1.95/h, A100-80 ~$2.50/h, H100 ~$3.95/h, per-second; Starter $0 incl. $30 credit/mo, 3 seats [S] ([Modal pricing](https://modal.com/pricing)). RunPod serverless from $0.58/h (16 GB) to $11.99/h; L40S flex ~$1.75/h [S] ([RunPod docs](https://docs.runpod.io/serverless/pricing), [Runware 2026-10-06](https://runware.ai/runpod-alternative)) | Parsing estimate: if a page needs 10–30 GPU-seconds on an L40S, ≈ $0.005–0.016/page → **$0.08–0.25 per 15-page paper**, + cold start loading ~17 GB weights each burst [M, estimate — L40S speed for our pipeline unmeasured]. 100 papers/mo ≈ $10–30, often inside Modal's $30 credit |
| **D. Fully hosted retrieval** | Hosted embed + rerank (DeepInfra Nemotron 3.5; Voyage-4 $0.02–0.12/M; OpenAI 3-small $0.02/M) | Embedding cents/month; rerank priced per token too | Simplest query path; sends paper text to a third party — check whether any papers are confidential |

### 4.2 Security / auth minimum

- **Never expose Postgres or llama.cpp ports**; bind them to localhost / the tailnet.
- **Tailscale route**: put the API behind `tailscale serve`; the backend trusts the
  `Tailscale-User-Login` header, which Serve injects and strips if a client sends it [S]
  ([Tailscale identity](https://tailscale.com/docs/concepts/tailscale-identity), [Serve docs](https://tailscale.com/docs/features/tailscale-serve)).
  Not set for tagged devices or Funnel traffic — never use Funnel for this. Use tailnet ACLs to
  restrict which users reach the service. For apps that need OIDC, `tsidp` makes the tailnet an
  OIDC provider [S] ([tsidp](https://github.com/tailscale/tsidp)).
- **Cloudflare route**: Tunnel + an Access application with an allow-list of emails/IdP group, and
  have the backend validate the `Cf-Access-Jwt-Assertion` JWT so the origin can't be reached
  bypassing Access [K].
- **Public VPS without either**: oauth2-proxy (or Pomerium/Authelia) in front with Google/GitHub
  OIDC + email allow-list, TLS via Caddy [K]; firewall everything else.
- Per-user API tokens for scripts/CLI; nightly `pg_dump` to off-box storage; keep pgvector and
  pg_search patched.

---

## 5. Not verified / open questions

- VRAM of Nemotron-3.5-Embed-1B(-NVFP4) and Rerank-8B on a 24 GB laptop Blackwell GPU; whether
  vLLM/Transformers NVFP4 kernels work on sm_120 laptop parts. No official consumer-GPU numbers.
- No independent (non-NVIDIA) evaluation of Nemotron 3.5 on text-only scientific retrieval
  (LitSearch, SciDocs, SciFact). The BEIR rerank comparison comes from a community comment.
- ViDoRe v3 leaderboard numbers differ between sources (v3 vs v3.1, nDCG@5 vs @10, public vs
  private splits); treat rankings as approximate.
- EVIE and Qwen3-VL-Reranker licenses read from secondary listings, not the model cards.
- DeepInfra pricing for Nemotron 3.5 *image* inputs not found; text prices from DeepInfra's
  launch blog.
- Hetzner CX33/CPX32 exact current prices conflict between sources; new-customer availability
  restricted.
- Modal "token usage billed from first request since 2026-09-01" claim (one blog) unverified; it
  concerns Modal's hosted endpoints, not raw GPU functions.
- Parsing cost per page on cloud GPUs is extrapolated from the local ~10 s/page figure in
  DESIGN.md §1; not measured.
