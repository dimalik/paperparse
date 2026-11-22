# Research brief: upcoming Qwen release, and escalating hard pages to a frontier model

Date: 2026-11-20. Method: web search plus official docs and pricing pages. OpenRouter prices
come from the public `GET https://openrouter.ai/api/v1/models` endpoint (no key used). No
project code or data was sent anywhere. Context: `BASELINES.md` (vlm_markdown: equation 0/6,
table_cell 55.1 %, table_shape 50.0 % on the 2 cached pairs) and `RESEARCH-20261118.md`
(the table loss is mostly an output-token-budget problem; equations come from crops, §23.3).

Markers: **[V]** read on an official or primary page · **[S]** secondary or aggregator source,
not confirmed officially · **[R]** rumour · **[K]** prior knowledge, not re-fetched today ·
**[E]** my estimate. Benchmark numbers are self-reported unless marked otherwise.

---

## 0. Recommendations

1. **Qwen: don't plan around a swap date.** Alibaba has *named* Qwen4-27B as the open-weight
   tier, but there are no weights, model card, licence or date. Only the API-only Qwen4-Max
   (16 Nov) has shipped. Nobody has announced a separate "Qwen4-VL". Vision in Qwen4 so far
   exists only as native multimodality in Max. "Within days" is unconfirmed: one blog
   extrapolates from the Qwen3.8 cadence, where the 27B followed the flagship by about 10 days.
   Get the re-validation harness (§A.3) ready now, so a swap means running one script. Treat
   llama.cpp support as the real gate. If the 27B keeps the Qwen3.8 architecture, GGUFs
   arrive within about a day. If it takes the new Qwen4 MoE + n-gram-embedding architecture,
   expect weeks (Qwen3-VL took about 5 weeks).
2. **Escalation: build it provider-agnostic and decide by our own bench.** No published
   document-parsing benchmark covers the current frontier generation (Fable 5.2, Opus 5.5,
   GPT-6.x Astra, Gemini 4). On the *previous* generation, frontier generalists did **not**
   beat small specialist models on formulas or tables (§B.2). Example: Gemini 3 Pro reached
   CDM 95.99 / TEDS 89.15, against 97.5 / 94.8 for PaddleOCR-VL-1.6 (0.9B). A frontier call is
   therefore not an obvious quality win. Measure it on our `equation` / `table_cell` /
   `table_shape` tests before committing.
3. **Try a local specialist as the first escalation tier:** PaddleOCR-VL-1.6 (0.9B). It is
   supported in llama.cpp (PR #18825), and official GGUF + mmproj files exist. Use it on the
   equation and table crops we already make. MinerU2.5-Pro is stronger but runs on vLLM, not
   llama.cpp, and its weight licence is unclear. OXR-1.0 tops the boards but has a restrictive
   licence.
4. **Frontier tier for the remaining failures:**
   - **First choice: Claude Opus 5.5** (`claude-opus-5-5`) through the **Batch API** (50 % off),
     at about $0.04 per page in batch [E]. Anthropic publishes an exact image-token formula, its
     high-resolution tier goes up to 2,576 px on the long edge, and the user already works in
     this ecosystem.
   - **Cheap A/B arm: Gemini 4 Argon or Gemini 3.8 Flash.** Argon is about $0.04/page now, and
     its price doubles on 1 Dec 2026. Google's docs say document OCR "saturates at `medium`"
     (560 image tokens).
   - **Fable 5.2 and GPT-6.2 Astra** cost about 2× Opus 5.5 per page. Use them only if the bench
     shows a gain.
   - **Through OpenRouter:** the same list prices, with `:batch` variants available.
5. **Prompt caching barely matters here.** The page image changes on every call, so only the
   system prompt (about 1–2k tokens) is cacheable. Batch is the cost lever that counts.

---

## A. Upcoming Qwen release

### A.1 What is known (as of 2026-11-20)

| Item | Status | Source |
|---|---|---|
| Qwen4-Max (`qwen4-max`) | **Released 16 Nov 2026** (preview `qwen4-max-preview` from 11 Nov, retired after 25 Nov). API only, **no open weights**. Input: text, image and video. 1M context; output up to 131k (262k when thinking). `enable_thinking` defaults to true; `reasoning_effort` takes low/high/xhigh. | [V] https://help.aliyun.com/en/model-studio/qwen4-max ; [S] https://www.yottalabs.ai/post/qwen-4-release-date-what-is-known-how-to-prepare-2026 (16 Nov) |
| Qwen4-Max size | About 2.4T total, about 71B active per token, plus a 328B n-gram embedding. Comes from the launch post via secondary sources. | [S] yottalabs (above); https://cellcog.ai/blog/qwen-4-release-date/ (reviewed 16 Nov) |
| Qwen4-Max price | $1.50 in / $4.50 out per 1M (QwenCloud). OpenRouter lists $1.425 / $4.275. | [S] cellcog; [V] OpenRouter models API |
| Qwen4 line-up | Max, Plus, Flash and **27B (open-weight tier)**, named at Apsara (22 Sep) and on a slide in Amsterdam (29 Oct). | [S] cellcog; https://www.yottalabs.ai/post/qwen-4-27b-release-date-specs-hardware-what-is-known-2026 (16 Nov) |
| Qwen4-27B | **Announced, not released.** No weights, card, licence, size details, vision status or context length. Any "Qwen4-27B" repos on HF are third-party and hold no weights. Alibaba says only that "smaller Qwen4 models will be open-sourced". | [S] yottalabs 27B post; https://llmlearner.com/models/qwen4-27b |
| "Within days" | **[R]** Nothing official. The only basis is precedent: Qwen3.8-27B weights reached HF on 13–14 Aug, about 10 days after Qwen3.8-Max (3 Aug). By that cadence the 27B would land about 26–30 Nov. The "Qwen4 next week" remark (Amsterdam, 29 Oct) came from an attendee; the "Qoduck" stealth model is unattributed. | [S] yottalabs 27B post |
| Qwen4-VL | **No such model announced.** The Qwen release feed for Sep–Nov has no VL entry. | [V] https://releasebot.io/updates/qwen ; [S] cellcog |
| Architecture preview | Qwen3.8-Flash-Next (open, 26 Aug). 125B total / 6B active MoE, 51B n-gram embedding, a 4B MTP head, text + image input, 262k native context (extendable to 1M), Qwen Community License. | [S] cellcog |
| Licence | Unknown for Qwen4. For reference, Qwen3.8-27B is **Apache-2.0**, and Flash-Next uses the Qwen Community License. | [V] https://huggingface.co/unsloth/Qwen3.8-27B-GGUF ; [S] yottalabs |
| "Astra-level Qwen4" | **[R] Unsourced.** Cellcog lists "near Astra or Opus 5.5 quality from early samples" under rumours. Artificial Analysis gives Qwen4-Max 43 on its Intelligence Index, against Kimi K3.1 Pro at 46. | [S] cellcog |

### A.2 GGUF and llama.cpp lag

- Qwen3.8-27B (same family as our current model): GGUFs for llama.cpp and Ollama appeared
  **within about a day** of the weights [S yottalabs 27B post]. Unsloth's Dynamic v3.1 re-quants
  followed on 11 Nov [V unsloth card].
- New vision architecture, as a precedent: Qwen3-VL. The llama.cpp `mtmd` support commit
  "model: add support for qwen3vl series (#16780)" is dated **2025-10-30** [S mirror of
  `tools/mtmd`], about **5 weeks** after the Sept-2025 Qwen3-VL release [K for the release date].
  Qwen2.5-VL took longer [K].
- On Qwen4: the only engineering signal found is an open **vLLM** PR for Qwen4 kernels [S
  yottalabs]. **No llama.cpp work for Qwen4 was found.** If the 27B uses the Max / Flash-Next
  MoE + n-gram-embedding design, expect weeks of lag. If it is a dense Qwen3.8-style model,
  expect days. **[unverified either way]**

### A.3 What to re-validate when swapping

| Area | Current state | What to check on the new model |
|---|---|---|
| Chat template | Qwen3.8 template in GGUF | The template inside the GGUF metadata (`--jinja`), and image placeholder handling in `mtmd`. Check that llama.cpp's built-in template matches HF `chat_template.jinja`; community GGUFs sometimes ship stale templates. |
| Thinking toggle | Baseline runs **without thinking**. Qwen3.8 has thinking "on by default and can be disabled per request", plus `reasoning_effort` and `preserve_thinking` [V unsloth card]. | Find the switch name in the new template (`enable_thinking` via `chat_template_kwargs` [K]; Qwen4-Max uses `enable_thinking` + `reasoning_effort` [V aliyun]). Check that no `<think>` text leaks into JSON output when it is off. Re-measure s/page (11.7 s baseline). |
| bbox convention | Prompts expect `bbox_2d` normalised 0–1000 (§addendum P11, rough float boxes only) | Qwen models are inconsistent here. On Qwen3.8-Max, Voxel51 saw a native **0–1000 grid even when prompted for [0,1]**, and sometimes raw pixels [S https://voxel51.com/blog/qwen38-max-visual-grounding-fiftyone, 7 Aug 2026]. Re-run a box sanity test: known caption blocks with exact text-layer boxes, then measure IoU, and auto-detect 0–1 / 0–1000 / pixel scales. |
| mmproj | Separate `mmproj-*.gguf` alongside the LM GGUF | A new mmproj is needed per model; check F16 vs BF16 and that `--mmproj` loads it. Check image min/max pixel settings (token budget per page at 144 dpi) and whether the new vision encoder changes the patch size, which changes tokens per page and so the context and time budget. |
| Output budget | Table schema token-heavy (see 18 Nov brief) | Re-check the max output length and whether MTP / speculative decoding is supported in llama.cpp for the new arch. |
| Quality gates | dev bench | Full dev run (`vlm_markdown` + `paperparse` systems), then compare per test type, especially `equation`, `table_cell`, `table_shape`, `order`, `figure`. |
| Licence | Apache-2.0 (3.8-27B) | Confirm before redistributing outputs or weights. |

---

## B. Escalating hard pages to a frontier model

### B.1 What "astra" refers to

The most likely meaning is **OpenAI GPT-6 Astra**, OpenAI's flagship tier. GPT-6 Astra rolled
out on 3 Sep 2026 [S https://techcrunch.com/2026/09/03/openai-launches-astra-its-powerful-and-controversial-new-model/],
followed by **GPT-6.2 Astra** (`gpt-6.2-astra`) on **17 Nov 2026**
[S https://www.digitaltrends.com/computing/openai-gpt-6-2-astra-sol-launch/ ; official post
https://openai.com/index/introducing-gpt-6-2-astra-sol (403 to fetcher, not read)]. The tiers
are Astra (top), Sol, Terra and Luna. A second reading is the unsourced rumour that Qwen4
reaches "Astra or Opus 5.5 quality" (§A.1). **[unclear which one the user meant]**

### B.2 Published accuracy evidence: equations and tables

**OmniDocBench leaderboard (repo, table headed v1.6_full; read 2026-11-20)** [V
https://github.com/opendatalab/OmniDocBench]. The rows are mostly self-reported; the
general-model rows were presumably run by OpenDataLab.

| Model | Type | Overall | Formula **CDM**↑ | Table **TEDS**↑ | TEDS-S↑ | Text edit↓ |
|---|---|---:|---:|---:|---:|---:|
| OXR-1.0 (1.3B) | specialist | **97.03** | 96.93 | **96.61** | 98.44 | 0.024 |
| OvisOCR2 (0.8B) | specialist | 96.47 | 97.49 | 94.58 | 96.98 | 0.027 |
| MiniCPM-OCR 1.0 | specialist | 96.44 | **98.08** | 94.40 | 96.60 | 0.032 |
| PaddleOCR-VL-1.6 (0.9B) | specialist | 96.34 | 97.53 | 94.76 | 97.10 | 0.033 |
| MinerU2.5-Pro (1.2B) | specialist | 95.75 | 97.45 | 93.42 | 95.92 | 0.036 |
| **Gemini 3 Pro** | frontier (prev gen) | 92.91 | 95.99 | 89.15 | 92.96 | 0.064 |
| **Gemini 3 Flash** | frontier (prev gen) | 92.62 | 95.16 | 89.29 | 93.51 | 0.066 |
| dots.ocr (1.7B) | specialist | 90.77 | 89.95 | 87.18 | 90.58 | 0.048 |
| Qwen3-VL-235B | open generalist | 89.78 | 92.55 | 83.07 | 86.75 | 0.063 |
| **GPT-5.2** | frontier (prev gen) | 86.59 | 88.21 | 82.95 | 87.93 | 0.114 |
| olmOCR | specialist | 85.74 | 88.10 | 83.00 | 87.17 | 0.139 |

No Claude row and no current-generation frontier row is on the board.

**olmOCR-Bench, unit-test style like ours** [S third-party board, undated, evaluator not stated:
https://benchmarking.nanonets.com/benchmarks/olmocr]:

| Model | ArXiv Math | Tables | Overall |
|---|---:|---:|---:|
| Qwen3-VL-235B | 88.4 | 86.7 | 76.8 |
| Claude Sonnet 4.6 | 87.5 | 86.0 | 73.9 |
| Gemini 3 Pro | 87.1 | 73.6 | 77.7 |
| Claude Opus 4.6 | 86.6 | 84.5 | 74.1 |
| Qwen3.5-9B | 86.0 | 86.3 | 77.2 |
| GPT-5.4 | 83.1 | **91.1** | 81.0 |
| Gemini 3.1 Pro | 74.4 | 45.1 | 69.8 |

- On the same benchmark, OXR-1.0 reports arxiv_math **92.76** and table_tests **93.05** [S
  https://dev.to/ward_ed_6b5e6aa8ded94a987/olmocr-bench-on-hugging-face-three-rows-use-a-different-average-and-one-moves-from-13th-to-7th-or-5gih].
- A second board (Interfaze) has different numbers for the same models [S
  https://interfaze.ai/leaderboards/olmocr], so treat ±5 points as noise across boards.

**Reading:**

- On LaTeX from images, the previous-generation frontier models score about the same as
  open Qwen VL models (olmOCR ArXiv Math 86–88).
- On tables, the frontier models vary a lot (GPT-5.4 91 vs Gemini 3.1 Pro 45).
- 1–2B specialists lead both CDM and TEDS by 2–7 points.
- **No published numbers exist for Fable 5.2, Opus 5.5, GPT-6.x or Gemini 4 on any
  document-parsing benchmark.** Searches on 2026-11-20 found none. Any claim that they are
  better at this task is unverified.

### B.3 Price and image-token facts

Prices are USD per 1M tokens: standard / **batch**. Cache read is noted where relevant.

| Model (id) | In / Out | Batch In / Out | Image tokens for a 1224×1584 page (letter @144 dpi) | Notes | Source |
|---|---|---|---|---|---|
| Claude **Fable 5.2** `claude-fable-5-2` | 8 / 40 | 4 / 20 | ⌈w/28⌉·⌈h/28⌉ = **2,508**. High-res tier: long edge ≤ 2,576 px, ≤ 4,784 tokens (≈ 200 dpi page ≈ 4.8k). | Thinking always on. Requires 30-day data retention (no ZDR). Cache read $0.20. | [V] https://platform.claude.com/docs/en/about-claude/pricing ; [V] https://platform.claude.com/docs/en/build-with-claude/vision |
| Claude **Opus 5.5** `claude-opus-5-5` | 4 / 20 | 2 / 10 | same formula | Thinking cannot be disabled; effort defaults to `medium`. Cache read $0.20 (0.05×). | same |
| Claude **Sonnet 5.5** `claude-sonnet-5-5` | 2 / 10 | 1 / 5 | same formula | Cache read $0.10 | same |
| Claude Haiku 5.5 `claude-haiku-5-5` | 0.10 / 0.50 (≤100k prompt) | 0.05 / 0.25 | same formula | Not a candidate for hard pages; listed for scale. | same |
| OpenAI **GPT-6.2 Astra** `gpt-6.2-astra` | 8 / 40 (cached 0.40) | 4 / 20 | About 1,950 if billed at 32×32 patches (`high` caps at 2,500 patches) **[unverified for this model; no per-model multiplier confirmed]** | 6.2 launched 17 Nov. Long context (>272k) costs more. | [V] https://developers.openai.com/api/docs/pricing ; [S] https://developers.openai.com/api/docs/guides/image-cost-calculator |
| OpenAI GPT-6 Astra `gpt-6-astra` | 10 / 50 | 5 / 25 | as above | superseded by 6.2 | same |
| OpenAI GPT-6.2 Sol `gpt-6.2-sol` | 2 / 10 | 1 / 5 | as above | | same |
| Google **Gemini 4 Argon** `gemini-4-argon` | 2 / 10 → **4 / 20 from 1 Dec 2026** | 1 / 5 → 2 / 10 | **Fixed per image:** 280 low / **560 medium** / 1,120 high (default) / 2,240 ultra_high. Docs: OCR "typically saturates at `medium`". | Carbon has the same price but thinks more. Neon: 3 / 15. Hydrogen: 1.5 / 7.5. | [V] https://aistudio.google.com/docs/pricing ; [V] https://aistudio.google.com/docs/media-resolution.md.txt |
| Google Gemini 3.8 Flash `gemini-3.8-flash` | 0.75 / 3.75 → 1.50 / 7.50 from 1 Jan 2027 | 0.375 / 1.875 | same as Argon | | same |
| Qwen4-Max `qwen4-max` | 1.50 / 4.50 | (Aliyun batch 50 %) | unknown | API only | [S] cellcog; [V] aliyun |
| OpenRouter | Same list prices for Anthropic, OpenAI and Gemini 4. Exception: `gemini-3.8-flash` lists $0.825, about 10 % above Google. `:batch` variants exist for most models. | | | Check provider routing and data policy per model. | [V] `openrouter.ai/api/v1/models`, fetched 2026-11-20 |

Anthropic's Batch and caching discounts stack. On Opus 5.5 and Sonnet 5.5, a cache read costs
0.05× the input price [V pricing page]. Gemini 4 launch dates (Argon released 13 Oct, Carbon
10 Nov, Hydrogen 12 Nov) come from aggregators only [S https://smartscope.blog/en/blog/gemini-4-hydrogen-vs-argon-vs-carbon-differences-2026/].

### B.4 Estimated cost per escalated page [E]

Assumptions:
- Input = page image + about 2,000 tokens of text layer and prompt.
- Output = about 3,000 tokens, covering LaTeX or table rows plus thinking. This is a guess;
  Fable 5.2 and Gemini 4 Carbon will likely think more, and Claude thinking is billed even
  when not shown.

| Model | Input tokens | $ / page standard | $ / page **batch** |
|---|---:|---:|---:|
| Fable 5.2 | 4.5k (6.8k hi-res) | 0.156 (0.175) | 0.078 |
| GPT-6.2 Astra | ~4.0k | 0.152 | 0.076 |
| **Opus 5.5** | 4.5k (6.8k hi-res) | 0.078 (0.087) | **0.039** |
| Sonnet 5.5 | 4.5k | 0.039 | 0.020 |
| GPT-6.2 Sol | ~4.0k | 0.038 | 0.019 |
| Gemini 4 Argon (medium) | 2.6k | 0.035 → 0.070 after 1 Dec | 0.018 → 0.035 |
| Gemini 3.8 Flash (medium) | 2.6k | 0.013 | 0.007 |
| Qwen4-Max | ~4k? | 0.020 | — |

At scale: if 10 % of the 253 dev pages escalate, that is 25 pages, about $1 at Opus 5.5 batch
prices. A 20-page paper with 3 hard pages costs about $0.12 with Opus 5.5 batch.

### B.5 Specialised open models that could close the gap locally

| Model | Size | llama.cpp? | Licence | Formula CDM / Table TEDS (OmniDocBench board) | Notes |
|---|---|---|---|---|---|
| **PaddleOCR-VL-1.6** | 0.9B | **Yes**. Arch merged in PR #18825; official 1.5 GGUF + mmproj; community 1.6 GGUFs. Needs PaddleOCR ≥ 3.6 for the server backend. | Apache-2.0 [K] | 97.53 / 94.76 | [S] https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5-GGUF ; https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md |
| MinerU2.5-Pro (2604 / 2605) | 1.2B | **No GGUF found**. vLLM serving documented. | Weights unclear (AGPL-3.0 per a 3rd-party repack) **[unverified]** | 97.45 / 93.42 | Its ADR equation splitting matches our E-c class. [S] https://huggingface.co/opendatalab/MinerU2.5-Pro-2604-1.2B |
| OXR-1.0 (SoMark, 20 Oct 2026) | 1.3B | not found | **Custom licence**: commercial use only under USD 2M funding/revenue, plus attribution | 96.93 / 96.61 | [S] https://huggingface.co/somarkai/oxr-1.0 ; https://magica.com/news/somark-oxr-document-parser-benchmarks-commercial-limits |
| OvisOCR2 | 0.8B | not checked | not checked | 97.49 / 94.58 | arXiv 2607.13639 |
| MiniCPM-OCR 1.0 (12 Nov 2026) | ? | not checked | not checked | **98.08** / 94.40 | new on the board |
| dots.ocr | 1.7B | not checked | — | 89.95 / 87.18 | weaker than the above |
| olmOCR 2 | 7B | — | Apache-2.0 [K] | 88.10 / 83.00 | weaker on both |
| Nougat successors | — | — | — | — | Effectively superseded by the 1B-class models above; no active successor found. |

**Fit with paperparse:**
- These models take a **crop**, not a page. Our equation crops (§23.3) and per-table crops
  (§23.2 step 3, re-ask) are exactly their input.
- PaddleOCR-VL can run as a second small llama-server next to Qwen. Use it only for LaTeX and
  table structure, and keep the text layer as the only source of characters (grounding
  unchanged).
- TEDS and CDM are page-image metrics. Our `table_cell` failures are mostly truncation (18 Nov
  brief), so measure on our own tests first.

---

## C. Things I could not verify

- Any date, licence, architecture or vision support for Qwen4-27B. No Qwen4-VL is known.
- Whether llama.cpp has started any Qwen4 support.
- How OpenAI bills image tokens for GPT-6.x (patch size, multiplier, `original` limits).
- Any document-parsing benchmark result for Fable 5.2, Opus 5.5, GPT-6.x Astra/Sol or Gemini 4.
- The weight licence for MinerU2.5-Pro, and PaddleOCR-VL's licence (taken from memory).
- Which model the user means by "astra" (§B.1).
