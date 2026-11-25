# Research brief: publishing and serving parsed papers (personal + on-prem)

Date: 2026-11-24. Method: web search and vendor/primary docs, plus a read of the Chandra parser
(`src/paperparse_ext/chandra/`, commit 21b92d4), `scripts/chandra-up.sh`, the run notes in
`~/dev/handoffs/RUN-STATE.md` ("Chandra pipeline v1"), the e2e outputs in
`~/dev/paperparse-recovery/chandra-pipeline-e2e/`, and the earlier briefs. No code was changed,
no API was called, nothing was sent anywhere.

Builds on `RESEARCH-20261120-retrieval-deploy.md` (cited **[RD §n]**) and
`DESIGN-retrieval-deploy-escalation-20261120.md` (cited **[DS §n]**). Where those are now stale,
§6 says so.

Markers: **[V]** read on the primary page during this research · **[S]** search summary or
secondary source, not checked at the primary · **[K]** prior knowledge, not re-fetched ·
**[M]** measured or computed locally. Prices change often; every price is "as read on 2026-11-24".

---

## 0. Recommendations (read this first)

1. **Claude Code is the easy consumer; claude.ai and the API are the hard ones.** A skill in Claude
   Code runs on your machine with full network access [V], so it can call a local CLI, a local
   Postgres, or a tailnet URL. A claude.ai skill gets network only if egress is allowed, and on
   Team/Enterprise only to allow-listed domains [V]. An API skill has **no network at all** [V].
   claude.ai custom connectors (remote MCP) connect **from Anthropic's cloud**, so the server must
   be on the public internet on port 443 [V]. A Tailscale-only server therefore works for Claude
   Code but not for claude.ai, the phone app or the API.
2. **The interface should be a small read-only tool set, served two ways from one code base:**
   a CLI (`search`, `get-paper`, `get-section`, `get-figure`, all JSON on stdout) for Claude Code
   skills and scripts, and the same functions as an MCP server (stdio locally, Streamable HTTP
   remotely). A skill becomes a thin `SKILL.md` that says when to call which tool. Don't bundle
   the corpus into the skill (§1.5).
3. **Personal (a), cheapest sensible:** parse on the laptop (≈ $0), keep the store local
   (the existing `paperparse-pg` container or a SQLite/LanceDB file), and use it from Claude Code
   through the CLI. **$0/month.** Add remote access only if you want claude.ai or the phone:
   publish a read-only snapshot to **Cloudflare R2 + a Worker that speaks MCP**, with a static
   bearer token in the connector's request headers. **$0 on Workers Free, $5/month on Workers Paid**
   if the vector index outgrows the free 5 M stored dimensions (§3.3).
4. **On-prem (b):** one `docker compose` with three services, **store + API/MCP + an optional
   parser profile**. Servers without a suitable GPU run only store + API and get parsed bundles
   pushed from the laptop (or parse on Modal / the Datalab API). Chandra 2 needs about 11 GB of
   weights in bf16 [M] and a ≥ 16 GB GPU for vLLM with a useful batch; community GGUF quants
   (Q4_K_M ≈ 3 GB + 0.7 GB projector) run under llama.cpp on 8 GB GPUs, and in principle on CPU,
   but untested and slow (§4.3).
5. **Parsing off the laptop costs cents per paper.** Datalab's hosted API: **$3 per 1 000 pages
   (balanced), $7.50 (accurate)** with a $10–20 one-off free credit [V]. That is about
   **$0.05–0.11 per 15-page paper**. A self-hosted Chandra burst on Modal (L40S $1.95/h, $30/month
   free credit [V]) costs about **$0.05–0.15 per paper** including cold start (§2.2, estimate).
   At a few hundred papers a year either is under $40/year, and Modal's free credit usually
   covers it.
6. **Auth, realistically:** Tailscale for everything private (free ≤ 6 users [S]). For the one
   public endpoint (the remote MCP), use a long random bearer token stored in the connector's
   header field, HTTPS only, read-only tools, rate limit, and no PDF or write endpoints. OAuth is
   supported by every Claude surface but is not worth building for one user (§5).

---

## 1. How a Claude skill or agent would consume the corpus

### 1.1 What each Claude surface can do (as of 2026-11-24)

| Surface | Custom skills | Network from skill code | Remote MCP (connector) | Local MCP (stdio) |
|---|---|---|---|---|
| **Claude Code** | Files in `~/.claude/skills/` or `.claude/skills/`, or shipped in a plugin; no upload [V] | **Full**, same as any program on the machine [V] | Yes: `claude mcp add --transport http <name> <url> --header "Authorization: Bearer …"`, OAuth via `/mcp`; scopes local / project / user [V] | Yes [V] |
| **claude.ai** (web, desktop, mobile) | Upload a zip; Pro, Max, Ultra, Team, Enterprise with code execution on [V] | Free/Pro/Max/Ultra: one "Allow network egress" toggle, on by default [V]. Team/Enterprise: off, package managers only (Team default), package managers + listed domains, or all domains; the owner sets it [V] | Custom connectors on every plan (Free: one). Auth: none, OAuth (DCR or own client ID/secret), or **static request headers** (API key / bearer) [V]. Connects from Anthropic's cloud; server must be publicly reachable on 443 [V]. Streamable HTTP and legacy SSE [S] | Desktop app only, via `claude_desktop_config.json`; not on web/mobile [V] |
| **Claude API** (Messages) | Upload via `/v1/skills`, workspace-wide; runs in the code-execution container [V]. Size limit 10 MB per skill [S, third-party mirror of the docs] | **None**, and no runtime package installs [V] | `mcp_servers` + `mcp_toolset`, beta header `mcp-client-2026-09-15` [V]. Server must be public over HTTP (Streamable HTTP or SSE); stdio not possible; tools only, no MCP resources/prompts; `authorization_token` passed per request, OAuth flow is the caller's job [V] | Only through your own MCP client (SDK helpers) [V] |
| **Managed Agents** | `skills` array, or skills from a mounted GitHub repo [V] | (not checked) | MCP servers declared on the agent, credentials from a vault [V] | — |

Other facts that matter:
- **Custom skills do not sync between surfaces.** claude.ai, API and Claude Code each need their
  own copy [V].
- claude.ai file limit 30 MB per upload/download [V].
- Skills are not ZDR-eligible; skill data is retained under the standard policy [V]. Irrelevant
  for personal papers, relevant if a server holds anything confidential.
- claude.ai custom connectors have open user reports of OAuth failures (Entra ID, DCR, token
  exchange) [S, GitHub issues anthropics/claude-ai-mcp #215, #410, #506]. The static-header
  option avoids that path entirely.

### 1.2 The five delivery shapes compared

| Shape | Claude Code | claude.ai | API | Search quality | Freshness | Cost | Verdict |
|---|---|---|---|---|---|---|---|
| **A. Remote MCP server** (tools: search, get_paper, get_section, get_figure, cite) | yes | yes (needs a public URL) | yes (`mcp_servers`) | full (hybrid + rerank server-side) | live | $0–6/mo (§3) | **Best universal option.** One endpoint for all surfaces |
| **B. Plain HTTPS/JSON API + skill that uses curl** | yes | only if network egress is on and (Team/Ent) the domain is allow-listed | no (no network) | full | live | same as A | Fine for Claude Code; in claude.ai it is a strictly weaker A. Keep it as the transport *under* the MCP and CLI |
| **C. Static files (object storage + manifest) read by a skill** | yes | egress-dependent | no | only what the skill can do client-side (grep/BM25 over a downloaded index); no dense search without an embedding call | rebuild + upload | ≈ $0 (R2 free 10 GB) | Good as the **publication format** (the corpus snapshot), weak as the query interface |
| **D. Git repo of Markdown/JSON** | yes (clone, grep) | no (unless egress to GitHub; skills can't hold credentials safely) | no | grep only | push | $0 (private repo) | Good for **versioning and backup** of parsed output, and for on-prem sync (`git pull`). Not a search interface. Figures as PNG make it grow ≈ 0.1–0.35 MB/paper [M] |
| **E. Corpus bundled into the skill** | yes | yes | yes (the only no-network option for API skills) | grep/BM25 in the sandbox | re-upload per change, per surface | $0 | Only for a small, frozen subset. Markdown alone is ≈ 50–75 KB/paper [M], so ~100–150 papers fit in the API's ~10 MB limit [S]; JSON (250–380 KB/paper [M]) does not fit at all |

Measured output sizes from the e2e run [M]: BERT (16 pages) md 69 KB, json 370 KB, figures
264 KB; BatchNorm (11 pages) md 50 KB, json 256 KB; QuarkDB (14 pages) md 75 KB, json 381 KB,
12 figures 340 KB. About 7.6–10 k words per paper, so ≈ 10–14 k tokens [M, estimate].
A few hundred papers a year is about **100–150 MB/year in total, ≈ 20 MB of it Markdown** [M].

### 1.3 MCP tool surface that suits Claude (sketch for the architect, not a design)

Read-only, small results, every hit carrying a citation handle:
- `search(query, k, kinds?, paper?, year_from?, year_to?)` → hits with `paper_id`, title,
  section path, page, bbox, snippet ≤ ~800 chars, score.
- `get_paper(paper_id)` → metadata + section outline (no body).
- `get_section(paper_id, section_id | path)` → Markdown of one section.
- `get_object(paper_id, id)` → table (Markdown grid), equation (LaTeX + context), figure
  (caption + image URL or base64 crop), reference entry.
- `related(paper_id, direction)` → citation neighbours (once references are resolved; §6).

Why small: Claude Code warns on large MCP outputs (there is a `MAX_MCP_OUTPUT_TOKENS` setting;
its default was not on the part of the page read [S]); progressive "outline then section" reads
are cheaper than returning whole papers.

### 1.4 Skill vs MCP: which to write

- **Write the tools once as a Python package** (the CLI and the MCP server are two front ends).
- **Claude Code**: a skill whose `SKILL.md` says "for questions about my papers run
  `paperparse-corpus search …`" works today with zero infrastructure. Adding the same server
  as a local stdio MCP is equally cheap; MCP gives typed tools, the skill gives instructions.
  Both can coexist (the skill can tell Claude which MCP tool to prefer).
- **claude.ai / phone**: needs the remote MCP (A). A claude.ai skill can add guidance on top
  (e.g. "always cite page and section") but should not hold data.
- **API agents**: remote MCP via `mcp_servers` (A).

### 1.5 Why not bundle the corpus in a skill

No search beyond grep in the sandbox; each surface needs its own upload [V]; a ~10 MB API limit
[S]; stale on every new paper; and the whole corpus is handed to whoever has the skill. Use it
only for a frozen "core reading list" that must work in an API container with no network.

---

## 2. Where parsing runs

### 2.1 On the user's machine (current)

- Chandra 2 on vLLM, RTX 5090 Laptop 24 GB, Qwen stopped: **≈ 12.3 pages/min** at 32 concurrent
  pages (util 0.85), **9.6 pages/min end to end** over 4 PDFs / 42 pages [M, RUN-STATE].
  A 15-page paper takes about 1.5–2 minutes. Output ≈ **2 060 tokens per page** on average
  (42 cached pages) [M].
- GPU swap: `scripts/chandra-up.sh` stops the Qwen llama-server (22.6 GB) before starting vLLM
  (it refuses with < 20 GB free); `chandra-down.sh` restores Qwen [M, read the script].
- Weights: `model.safetensors` 11 GB bf16, architecture `Qwen3_5ForConditionalGeneration`
  (hidden 2560, mixed linear/full attention) [M]. HF repo `datalab-to/chandra-ocr-2` lists the same
  ≈ 10.6 GB file [S].
- Licence: code Apache-2.0; weights **modified OpenRAIL-M**: free for research, personal use and
  organisations under $2 M funding/revenue, and not for use competing with Datalab's API [S, README
  summary; also the FAQ on datalab.to/pricing V]. Personal and research servers are within it.
- **Cost: ≈ $0** (electricity). The constraint is the GPU swap, not money.

### 2.2 Cheap on-demand GPUs (prices read 2026-11-24)

| Provider | Relevant GPU price | Free / minimum | Fit for Chandra (11 GB bf16 + KV) | Source |
|---|---|---|---|---|
| **Modal** | per second: L4 $0.000222 (≈ $0.80/h), A10 $0.000306 (≈ $1.10/h), **L40S $0.000542 (≈ $1.95/h)**, A100-80 $0.000694 (≈ $2.50/h), H100 $0.001097 (≈ $3.95/h); containers stay warm 60 s by default (billed, configurable) | Starter $0/month + **$30/month compute credit** | Best fit: pay per second, scale to zero, weights in a Modal Volume | [V] modal.com/pricing (hourly figures computed from the per-second rates [M]) |
| **RunPod serverless** | 16 GB $0.58/h, 24 GB L4/A5000 $0.75/h, 24 GB 4090 $1.34/h, 32 GB 5090 $1.89/h, 48 GB L40S $1.89/h, A100-80 $2.99/h | per-second billing [K]; network volume $0.07/GB-mo | Good; FlashBoot cold starts [K] | [V] runpod.io/pricing |
| RunPod pods | 4090 $0.89/h secure ($0.34 community), 5090 $1.39 ($0.69), L40S $1.09 ($0.79) | — | Batch jobs: start a pod, parse a backlog, stop | [V] |
| **HF Inference Endpoints** | L4 $0.80/h, L40S $1.80/h (AWS), billed per minute; scale-to-zero after idle (15 min vs 1 h default: sources disagree) | — | Works, but idle timeout makes small bursts cost more | [S] |
| Vast.ai / Lambda | (not re-checked; marketplace prices fluctuate) | — | Vast is cheapest for hour-long batches; Lambda has no scale-to-zero | [K] |

**Per-paper estimate on Modal L40S [M, estimate, unmeasured]:** assume L40S throughput similar to
the laptop 5090 (≈ 10 pages/min with batching). A 15-page paper ≈ 1.5 min of GPU plus a cold start
(vLLM load of 11 GB + CUDA graph capture ≈ 1–2 min) + 60 s idle → **≈ 3–4.5 min × $1.95/h ≈
$0.10–0.15** for one paper alone; **≈ $0.05/paper** when 10 papers are batched behind one cold
start. 300 papers/year in monthly batches ≈ **$15–25/year**, inside the $30/month credit.
To make cold starts cheap, keep the weights in a Modal Volume and the vLLM image prebuilt;
disable CUDA-graph capture (`--enforce-eager`) only if start time dominates (slower decode).

### 2.3 Hosted Chandra (Datalab API)

- Convert API, per 1 000 pages: **Lite $0.375, Fast $1, Balanced $3, Accurate $7.50**; these
  already include a 25 % discount for allowing training use of your data (undiscounted is higher)
  [V datalab.to/pricing]. Free tier: one-off $10–20 credit (work-email + card gets $20) [V].
  Plans: Launch $25/month (includes $25 usage), Team $400/month [V].
- The pricing page does not say which model each mode uses [V]. An aggregator says Datalab
  shipped **"Chandra 2.6"** to all API modes (2.5× faster than 2.4) [S]; no open-weights 2.6 was
  found, the newest open checkpoint is Chandra OCR 2 (March 2026) [S]. The model card's own table
  puts "Datalab API" at 86.7 olmOCR-Bench vs 85.8 for open Chandra 2 [M, read in the local README].
- **Cost for this use:** 300 papers × 15 pages = 4 500 pages/year → **$13.50 (balanced) –
  $34 (accurate) per year**; the free credit covers the first ~3–6 k pages [M].
- Caveats: the hosted output is Datalab's own JSON/Markdown, not the raw `ocr_layout` HTML our
  `ocr.py` consumes; the cache key, text-layer check and assembly would need an adapter
  (unverified how close the block JSON is). With the 25 % discount on, your PDFs can be used for
  training — turn it off for anything not public. Good fallback for servers with no GPU.

### 2.4 Which to use

| Situation | Parse where | Why |
|---|---|---|
| Laptop available | laptop | ≈ $0; ~2 min/paper |
| Laptop busy with Qwen, backlog of > 20 papers | Modal (or a RunPod pod) running the same vLLM command | Same model and settings as local → cache-compatible results |
| No GPU anywhere, a handful of papers | Datalab API (balanced) | Cents, zero setup; needs an output adapter |
| Server with a ≥ 16 GB NVIDIA GPU | local vLLM, same `chandra-up` flags (lower `--max-num-seqs`) | Identical outputs |

---

## 3. Storage and serving

### 3.1 What has to be stored

Per paper ≈ 0.3–0.45 MB (md + json + figure PNGs) [M] plus the PDF (often 0.5–5 MB [K]).
Index: chunk-level at ~100–200 chunks/paper × 1024-d halfvec ≈ 0.2–0.4 MB/paper [M, from RD §3].
300 papers ≈ **0.25 GB/year with PDFs, < 0.1 GB without** [M]. Everything here fits every free tier
except Vectorize Free's stored-dimension cap.

### 3.2 Options

| Option | What runs | Monthly cost at this scale | Private? | Reachable by claude.ai | Notes |
|---|---|---|---|---|---|
| **Local only + Tailscale** | Postgres (`paperparse-pg`) + CLI/MCP on the laptop | **$0** | yes | **no** | Personal plan free ≤ 6 users, non-commercial [S]. Laptop must be on for remote Claude Code use |
| Local + **Cloudflare Tunnel** | same, exposed via `cloudflared` | **$0** (Access free ≤ 50 users [RD §4.1, S]) | via Access / token | yes | Laptop must be on; Access login pages don't work for MCP clients, so use a bearer token or an Access *service token* header (static headers are supported by claude.ai connectors [V]) |
| **Cloudflare R2 + Worker (+ D1 + Vectorize)** | snapshot pushed from laptop; Worker serves MCP | **$0** on Workers Free (100 k req/day, 10 ms CPU/call) or **$5** Paid [V] | data on Cloudflare | yes | R2 $0.015/GB-mo, 10 GB + 1 M class A + 10 M class B ops free, **no egress fees** [V]. D1 free 5 GB, 5 M rows read/day [V]; FTS5 works in D1 [K]. Vectorize: Free 5 M stored dims + 30 M queried dims/mo; Paid 10 M stored + 50 M queried included, then $0.05/100 M stored, $0.01/M queried; queried dims = (queries + stored vectors) × dims per month [V]. Query embedding via an external API (DeepInfra/OpenRouter) or Workers AI |
| **Tiny VPS** (Hetzner) | Postgres + API/MCP + Caddy TLS | CAX11 ≈ **€5.99 + €0.50 IPv4** [S, Hetzner price-adjustment page]; CX23 ≈ €5.49–5.99 but the cost-optimised line was not orderable in Sep–Oct 2026 [S] | yes (own box) | yes | Always on, also the template for on-prem. Hetzner restricted new cloud customers from 2026-06 [RD §4.1, S] |
| **Fly.io** | one machine + volume | shared-cpu-1x 256 MB **$2.19/mo** [S, quoting fly.io/pricing]; volume ≈ $0.15/GB-mo [S] | yes | yes | 256 MB is too small for Postgres + pgvector comfortably; 1 GB machine ≈ $5–6 [K] |
| **Supabase Free** | managed Postgres (+ pgvector [K]) | $0: 500 MB DB/project, 2 projects, **pauses after ~1 week without activity** [S, Supabase docs] | data on Supabase | via an API you host elsewhere, or Edge Functions [K] | Pausing makes it unreliable for "a handful of queries a day" with quiet weeks. Pro $25/mo [K] |
| S3 + Lambda | — | cents + egress fees [K] | — | yes | No advantage over R2 here |

### 3.3 Vectorize arithmetic for this corpus [M]

At 1024-d: 300 papers × 150 chunks = 45 k vectors = 46 M stored dims → **over the free 5 M cap**;
on Paid: (46 M − 10 M) × $0.05/100 M ≈ $0.02/mo stored, queried (45 k + 150 queries) × 1024 ≈ 46 M
→ inside the 50 M included. **Total ≈ $5/month (the Workers Paid minimum).**
To stay on Free: 256-d Matryoshka vectors (Nemotron 3.5 Embed and Qwen3-Embedding both truncate
[RD §1.1, K]) at ~60 chunks/paper → 300 × 60 × 256 = 4.6 M stored dims, just under 5 M, but the
first year's growth breaks it. Alternatively skip Vectorize: brute-force cosine over ≤ 50 k
1024-d vectors in a Worker is ~50 M multiply-adds, which exceeds the free 10 ms CPU limit but is
fine on Paid (30 s default) [K, estimate]. Simplest honest answer: **budget $5/month** for the
Cloudflare route, or **€6.5/month** for a VPS.

### 3.4 Monthly cost at "a few hundred papers/year, a handful of queries/day"

| Component | Personal, local | Personal, public MCP on Cloudflare | Personal, VPS | Notes |
|---|---|---|---|---|
| Parsing | $0 (laptop) | $0 (laptop) | $0 (laptop) | + optional Modal ≈ $0–2/mo inside free credit, or Datalab ≈ $1–3/mo |
| Storage | $0 | $0 (R2 free) | incl. | |
| Serving | $0 | $0–5 | ≈ €6.5 | |
| Index embeddings (ingest) | $0 local, or < $0.05 hosted | < $0.05 | < $0.05 | 300 papers × 13 k tokens ≈ 4 M tokens/yr; Qwen3-Embedding-8B on OpenRouter ≈ $0.01/M [S], Nemotron 3.5 Embed 1B on DeepInfra $0.015/M [RD §0.3, S] |
| Query embeddings + rerank | $0 local / cents hosted | cents | cents | 150 queries/mo × (query + 50 docs × 500 tokens) ≈ 4 M rerank tokens/mo → $0.20–0.80/mo at $0.05–0.20/M [M, estimate] |
| Auth | $0 (Tailscale) | $0 (token) | $0 (token/Tailscale) | |
| **Total** | **≈ $0** | **≈ $0–6** | **≈ $7–8** | |

---

## 4. On-prem packaging for other servers

### 4.1 Packaging options

| Option | Good for | Notes |
|---|---|---|
| **Docker compose** (`store`, `api` (CLI + MCP + HTTP), optional `parser` profile with vLLM) | Servers you don't fully control; GPU via the NVIDIA Container Toolkit | Pin the vLLM image that runs Chandra 2 (the local env uses vLLM with Qwen3.5 support [M]); weights as a bind-mounted read-only volume; `HF_HUB_OFFLINE=1` as in `chandra-up.sh` [M] |
| **`uv tool install`** of the paperparse package (CLI + MCP server) | Servers with Python, no Docker; client-only installs | `uv tool install` puts the CLI in an isolated venv [K]. vLLM itself is a heavy CUDA-specific install; keep it in its own venv/container |
| Single binary (PyInstaller/Nuitka) | — | Not worth it with PyTorch/vLLM; the server side doesn't need torch at all if embeddings are hosted |
| `git pull` of the parsed corpus + local index build | Read-only mirrors | Pairs with the git-repo publication format (§1.2 D) |

**Split the package by weight:** `paperparse-corpus` (store, search, CLI, MCP; needs only
psycopg/sqlite + httpx; no GPU) vs `paperparse-parse` (Chandra client, PyMuPDF, assembly) vs the
model server (vLLM container). Most servers need only the first.

### 4.2 Offline weights

The local setup already runs fully offline: weights copied to disk, `HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1`, telemetry off [M]. For other servers: `huggingface-cli download
datalab-to/chandra-ocr-2 --local-dir …` once, `rsync` the 11 GB directory, verify a sha256
manifest, mount read-only [K]. The OpenRAIL-M licence travels with the weights; personal and
research servers are within its terms [S].

### 4.3 GPU-less and different-GPU servers

| Hardware | What to run | Expected speed | Status |
|---|---|---|---|
| NVIDIA ≥ 24 GB (4090, A5000, L40S, A100) | vLLM bf16, same flags as laptop | ≈ laptop (≈ 10 pages/min) | [M on laptop; others K] |
| NVIDIA 16 GB | vLLM bf16 with lower `--max-num-seqs` and `--max-model-len` (weights 11 GB leave ~3–4 GB KV) | a few pages/min | [K, estimate] |
| NVIDIA/AMD 8–12 GB, Apple Silicon | **community GGUF** under llama.cpp: prithivMLmods/chandra-ocr-2-GGUF (F16 9.7 GB … Q4_K_M … Q2_K 2.1 GB, mmproj 676 MB); SandLogic IQ4_NL; MLX 6-bit for Macs | unknown | [S]. Unofficial; quality vs bf16 unmeasured; `chandra-ocr` only supports vLLM/HF, so `ocr.py` would need a llama.cpp `/v1/chat/completions` target (it already speaks an OpenAI-style HTTP API to vLLM [M]) |
| CPU only | Q4 GGUF on llama.cpp | **≈ 4–8 min/page** → 1–2 h per paper [M, rough estimate: ~2 k output tokens/page at ~5–10 tok/s decode for a ~5 B model at Q4, plus image prefill] | Not useful except for a trickle. Use the Datalab API or push parsed bundles from the laptop |
| Smaller alternatives | PaddleOCR-VL 1.6 (0.9 B, official GGUF already on disk [M, memory note]), Nemotron-3.5-Parse 0.6 B (OpenMDW) [RD §1.1] | much faster | Different output and quality; not a drop-in for Chandra |

**Recommendation:** don't try to make every server parse. Parse in one place (laptop, Modal, or
Datalab), publish the bundle (md + json + figures + manifest with the PDF sha256 and pipeline
version), and let servers only ingest bundles and serve search.

### 4.4 GPU sharing on a server

- vLLM pre-allocates `--gpu-memory-utilization` of the card [K]; on a shared GPU set it so other
  tenants fit (the laptop uses 0.85 of 24.5 GB [M]).
- Run the parser as an on-demand job (compose profile or systemd unit started by the ingest
  queue, stopped when idle), the same swap pattern as `chandra-up.sh`/`chandra-down.sh`.
- Keep query-time GPU-free: hosted (or CPU) query embeddings and rerank, so search never
  competes with parsing.
- NVIDIA MIG/time-slicing exists on data-centre cards [K]; overkill here.

---

## 5. Auth and security for a personal system

- **Private paths (laptop, on-prem servers):** Tailscale, bind Postgres/vLLM/API to 127.0.0.1 or
  the tailnet, `tailscale serve` for HTTPS, trust `Tailscale-User-Login` [RD §4.2]. Never use
  Funnel for the search API.
- **The one public endpoint (remote MCP for claude.ai/API):**
  - long random bearer token (≥ 32 bytes), checked in constant time; put it in the claude.ai
    connector's "Request headers" [V] and in `claude mcp add --header` [V] / API
    `authorization_token` [V];
  - read-only tools only; no "fetch arbitrary URL", no write/ingest over the public path; ingest
    happens by pushing to R2 or over Tailscale;
  - HTTPS only (Workers/Caddy give TLS); rate limit (Workers rate-limiting binding or Caddy);
  - return small results; don't serve whole PDFs publicly (copyright and size); figure crops are
    fine for personal use;
  - rotate the token if a laptop or config leaks; Cloudflare WAF IP rules can restrict to
    Anthropic's published egress ranges (claude.ai connectors come from there [V]) but that
    blocks Claude Code from home, so use it only on a dedicated claude.ai endpoint.
- **Content from the corpus is data, not instructions.** Paper text can contain prompt-injection
  strings; the MCP tool descriptions should say results are quoted source text [K]. Anthropic's
  skill docs warn specifically about skills that fetch external content [V].
- **OAuth**: supported on all surfaces [V] and the right choice for a multi-user team, but for one
  person a static token is adequate and avoids the known connector OAuth issues [S].

---

## 6. What changed since the 2026-11-20 briefs (stale items)

- **Parser output changed.** Retrieval design §1 [DS] and the existing chunker
  (`src/paperparse_ext/store/chunker.py`) consume the old `paperparse.model.Document`; the Chandra
  parser writes **`paperparse-chandra/1`** JSON (blocks with role/bbox/order, `sections` as heading
  pointers, `tables` (md+html), `figures`, `equations` (LaTeX), `footnotes`, `references` as
  **raw entry text**, no parsed DOI/title fields and **no citation mentions**) [M, read
  `output.py`]. The chunker needs a new reader, and the citation graph needs reference parsing
  and in-text citation linking again (or an external resolver).
- **Deployment was framed for 3–10 people** [DS §3]; the new requirement is one person plus
  on-prem mirrors with tiny usage. Tailscale-only no longer covers claude.ai; the remote MCP is
  the new piece.
- **Parsing on cloud GPU was costed for the 27 B Qwen VLM** ($0.08–0.25/paper) [RD §4.1]. With
  Chandra (11 GB, ~10 pages/min) it is ≈ $0.05–0.15/paper, and Datalab's API is a new
  no-GPU option.
- Modal prices quoted in RD §4.1 (L40S $1.95/h etc.) are unchanged; Starter still has $30/month
  credit [V].

## 7. Not verified / open

- L40S (or any cloud GPU) throughput for Chandra 2 under vLLM; the per-paper Modal cost is an
  extrapolation from the laptop.
- Whether Datalab's API output can be mapped onto our `ocr.py`/assembly inputs (block HTML +
  bboxes) without loss; whether its modes use a newer Chandra than the open weights.
- Quality and speed of community Chandra GGUF quants; whether llama.cpp's Qwen3.5 linear-attention
  support covers this checkpoint correctly.
- Claude API skill size limit (10 MB) is from a third-party mirror of the docs.
- `MAX_MCP_OUTPUT_TOKENS` default in Claude Code.
- Whether claude.ai's Pro/Max "network egress" toggle allows arbitrary domains (the article
  describes custom domain lists only for Team/Enterprise owners).
- Hetzner cost-optimised availability and exact current prices.

## Sources

- Anthropic: [Agent Skills overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) [V];
  [MCP connector](https://platform.claude.com/docs/en/agents-and-tools/mcp-connector) [V];
  [Claude Code MCP](https://code.claude.com/docs/en/mcp) [V];
  [Custom connectors (remote MCP)](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp) [V];
  [Create and edit files (network settings)](https://support.claude.com/en/articles/12111783-create-and-edit-files-with-claude) [V];
  connector OAuth issues [#215](https://github.com/anthropics/claude-ai-mcp/issues/215), [#410](https://github.com/anthropics/claude-ai-mcp/issues/410), [#506](https://github.com/anthropics/claude-ai-mcp/issues/506) [S];
  skill size limit via [mintlify mirror](https://www.mintlify.com/anthropics/skills/using-skills/api) [S].
- Datalab: [pricing](https://www.datalab.to/pricing) [V]; [chandra-ocr-2 on HF](https://huggingface.co/datalab-to/chandra-ocr-2/tree/main) [S];
  [Chandra 2.6 / mode prices (aggregator)](https://www.xpay.sh/saas-pricing/datalab/) [S];
  GGUF: [prithivMLmods](https://huggingface.co/prithivMLmods/chandra-ocr-2-GGUF), [SandLogic](https://huggingface.co/SandLogicTechnologies/chandra-ocr-2-GGUF), [MLX 6-bit](https://huggingface.co/1qh/chandra-ocr-2-6bit-mlx) [S].
- GPUs: [Modal pricing](https://modal.com/pricing) [V]; [RunPod pricing](https://www.runpod.io/pricing) [V];
  [HF Endpoints pricing](https://huggingface.co/docs/inference-endpoints/pricing) [S].
- Hosting: [R2 pricing](https://developers.cloudflare.com/r2/pricing/) [V]; [Workers/D1/Vectorize pricing](https://developers.cloudflare.com/workers/platform/pricing/) [V];
  [Vectorize pricing formula](https://developers.cloudflare.com/vectorize/platform/pricing/) [V];
  [Hetzner price adjustment](https://docs.hetzner.com/general/infrastructure-and-availability/price-adjustment/) [S], [bitdoze Hetzner 2026](https://www.bitdoze.com/hetzner-cloud-cost-optimized-plans/) [S];
  [Fly.io pricing](https://fly.io/pricing) [S]; [Supabase pausing](https://supabase.com/docs/guides/platform/free-plan-pausing) [S];
  [Tailscale pricing v4](https://tailscale.com/blog/pricing-v4) [S]; [OpenRouter Qwen3-Embedding-8B](https://openrouter.ai/qwen/qwen3-embedding-8b) [S].
- Local: `scripts/chandra-up.sh`, `src/paperparse_ext/chandra/{ocr,output,pipeline}.py`,
  `~/dev/handoffs/RUN-STATE.md` §"Chandra pipeline v1", `~/dev/paperparse-recovery/chandra-pipeline-e2e/`,
  `~/dev/paperparse-recovery/pkg114-work/weights/chandra-2/vlm/{config.json,README.md}` [M].
