# paperparse — Design: publish and serve parsed papers (personal + on-prem)

Date: 2026-11-24. Author: architect. Status: proposed; phase 1 is packaged
(`PKG-20261124-149`), held for the user's approval. Nothing here has been built or measured.

Evidence: `docs/RESEARCH-20261124-publish-serve.md` (cited **[PS §n]**),
`docs/RESEARCH-20261124-indexing.md` (**[IX §n]**), the Chandra parser
(`src/paperparse_ext/chandra/`, commit 21b92d4), RUN-STATE "Chandra pipeline v1".
Companion: `docs/DESIGN-20261124-indexing.md` (what is embedded and how search ranks).
Prices are as read by the research on 2026-11-24; anything marked *estimate* is unmeasured.

---

## 0. Answer in short

- **Cheapest way to push papers:** don't upload them to a service at all. Parse on the laptop,
  write one **bundle directory per paper**, and copy bundles with `rsync` over SSH / Tailscale.
  **$0.**
- **Cheapest way to use them from Claude:** a Claude Code skill that calls a local CLI
  (`paperparse-corpus search …`, JSON on stdout). **$0**, no server, no account. The same
  functions become an MCP server later, without new logic.
- **Personal and on-prem are the same program.** One corpus directory (bundles + one SQLite
  index file). The laptop builds it; a server either mirrors it (rsync) or builds its own.
- **A public endpoint is needed only for claude.ai / phone / API**, because those connect from
  Anthropic's cloud [PS §1.1]. It is an optional later phase ($0 through a tunnel to a machine
  that is on, about $2–7/month for an always-on small host).
- **The corpus is never bundled into a skill** [PS §1.5].

---

## 1. Architecture

```
PDF ──► paperparse-chandra parse (laptop GPU; Chandra 2 on vLLM)
          │  <stem>.json (paperparse-chandra/1), <stem>.md, figures/
          ▼
      paperparse-corpus add ──► corpus dir
                                 ├─ papers/<paper_id>/   bundle = the unit that is pushed
                                 │    manifest.json  paper.json  paper.md  figures/  [source.pdf]
                                 │    [vectors/<slug>.f16.npy + .json]   (indexing design, phase I2)
                                 └─ corpus.sqlite        derived index, rebuildable from bundles
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
     CLI (JSON on stdout)      MCP stdio server (P2)     MCP Streamable HTTP (P4, optional)
     Claude Code skill         Claude Code / Desktop     claude.ai, phone, API
              ▲
   rsync push/pull of papers/ ──► other servers run `rebuild` (seconds) and serve the same tools
```

Decisions:

| # | Decision | Why |
|---|---|---|
| A1 | **The bundle is the publication format.** `paper_id` = first 16 hex of the PDF sha256 (as in the 11-20 design). `manifest.json` records schema `paperparse-bundle/1`, the PDF sha256, the parser's `pipeline` block (model id, prompt hash, version) and a sha256 + size per file. | Content-addressed, verifiable after a copy, re-parse is detectable. Size is about 0.3–0.45 MB per paper without the PDF [PS §3.1]. |
| A2 | **The index is one SQLite file, `corpus.sqlite`,** derived from the bundles. | One user, read-mostly, tiny. No service, no port, no DSN secret; works on a server without Docker or root; `rebuild` recreates it. Supersedes the Postgres choice (§6, question Q3). |
| A3 | **One Python package, `paperparse_ext/corpus/`, that imports neither `paperparse` nor `pymupdf`** (stdlib + numpy). | A server that only serves search needs no GPU stack and no parser [PS §4.1]. |
| A4 | **Two front ends over the same functions:** CLI now, MCP later. | The CLI is enough for Claude Code and scripts [PS §1.4]; MCP adds typed tools and is required for claude.ai. |
| A5 | **Parse in one place, serve anywhere.** Servers do not parse unless they have a ≥ 16 GB NVIDIA GPU and a reason to. | Chandra needs 11 GB of weights; CPU parsing is 1–2 h per paper (*estimate*) [PS §4.3]. |
| A6 | **Search never needs a GPU.** Query embedding and rerank are hosted calls; with no key or no network, search runs BM25-only and says so in its output (`mode`). | The laptop GPU runs Chandra or Qwen, not both; servers may have none. |
| A7 | **PDFs travel only on private channels** (`--copy-pdf`, off by default) and are never served by a public endpoint. | Copyright and size [PS §5]. |

---

## 2. Variants

### 2.1 Personal (laptop)

- Parse: `scripts/chandra-up.sh`, `scripts/paperparse-chandra parse …`, `scripts/chandra-down.sh`
  (about 2 min per 15-page paper, measured [PS §2.1]).
- Add: `paperparse-corpus add <parse-outdir>`.
- Use: Claude Code skill → CLI. Later the stdio MCP server (`claude mcp add`).
- Corpus dir default: `~/.local/share/paperparse/corpus` (override `PAPERPARSE_CORPUS`).
- Backup: the bundles are plain files; `rsync` them or keep them in a private git repo
  (about 100–150 MB per year with figures [PS §1.2]). The SQLite file needs no backup.

### 2.2 On-prem server, mirror mode (default)

- Install: `uv tool install` of the corpus package (phase P3), or a container with the same
  entry point. No GPU, no Postgres, no vLLM.
- Receive: `paperparse-corpus push <ssh-host>:<dir>` from the laptop = `rsync` of `papers/`
  followed by `verify` (manifest hashes) and `rebuild` on the server.
- Serve: the CLI for Claude Code running on that server or over SSH; optionally the MCP server
  bound to 127.0.0.1 or the tailnet. Never a public port.
- Search mode: hybrid if the server may call the hosted embedding API and has a key;
  otherwise BM25-only. Bundles carry the document vectors (indexing phase I2), so a mirror
  never re-embeds documents; only the query needs an embedding call.

### 2.3 On-prem server, self-contained mode (not built until asked for)

For papers that must not leave a server. Same code, different configuration:
- parse there with the same vLLM flags (needs a ≥ 16 GB NVIDIA GPU; lower `--max-num-seqs`
  on 16 GB [PS §4.3]) and weights copied by `rsync` with a sha256 manifest [PS §4.2];
- embeddings from any OpenAI-compatible `/embeddings` URL on that server (for example
  Qwen3-Embedding-0.6B GGUF under llama.cpp), or BM25-only.
Blocked on two things: question Q2, and the Chandra-2 licence gate that is still on `hold`
(RUN-STATE "Chandra pipeline v1", open items) before weights are copied anywhere.

### 2.4 Remote access for claude.ai / phone / API (optional, phase P4)

| Option | Monthly | Laptop must be on | Notes |
|---|---|---|---|
| none (Claude Code only) | $0 | — | **default** |
| Cloudflare Tunnel → the MCP HTTP server on a machine you already run | $0 | that machine | bearer token in the connector's request headers [PS §1.1, §3.2] |
| small always-on container (Fly.io 512 MB, *estimate* $3–4; or Hetzner CAX11 ≈ €6.5) running the same image with a pushed corpus | ≈ $3–7 | no | SQLite keeps the memory need small; the 256 MB Fly size ($2.19) is untested |
| Cloudflare R2 + Worker + D1 + Vectorize | $0–5 | no | **not chosen:** it needs a second implementation of search in a Worker. Revisit only if an always-on host is unwanted. |

Rules for the public endpoint [PS §5]: HTTPS only; one long random bearer token compared in
constant time; read-only tools; no ingest, no PDF, no "fetch URL" tool; a rate limit; small
results. OAuth is not built for one user.

---

## 3. Interface (CLI now, the same names as MCP tools later)

All commands print one JSON object on stdout. Exit codes: 0 ok, 2 usage error, 3 not found.
Pages are 1-based in output. Every hit carries a citation handle
(`paper_id`, `section_path`, `page`, `object_id` or `chunk_id`, `bbox`).

| CLI command | MCP tool | Input | Output (small by design) |
|---|---|---|---|
| `search QUERY` | `search` | `k` (default 8, max 25), `kinds?` (default `paper, passage, table, equation, figure`; `reference` only when asked), `paper?` | `{mode: "bm25" \| "hybrid" \| "hybrid+rerank", hits: [{paper_id, title, kind, section_path, page, bbox, chunk_id, object_id, text (≤ 1 200 chars, `truncated` flag), score}]}` |
| `list` | `list_papers` | `limit?`, `match?` (title substring) | `{papers: [{paper_id, title, n_pages, added_at}]}` |
| `get-paper ID` | `get_paper` | paper id or unique prefix ≥ 6 chars | metadata, abstract, section outline (`section_id`, level, number, title, page), ids of tables / figures / equations, reference count. No body. |
| `get-section ID SECTION_ID` | `get_section` | `max_chars?` (default 20 000) | Markdown of that section including its subsections; `truncated` flag |
| `get-object ID OBJECT_ID` | `get_object` | block id of a table, figure or equation, or a reference id | table: caption + Markdown grid; equation: LaTeX + the sentences around it; figure: caption + description + image path (CLI) or image content (MCP); reference: entry text |
| `get-chunk CHUNK_ID` | `get_chunk` | — | the full chunk and its neighbours' ids (small-to-big reading) |
| *(indexing phase I3)* | `related` | `paper_id`, `direction: cites \| cited_by`, `limit` | corpus papers linked by the citation graph; a tool, never a ranking signal |

Maintenance commands (CLI only, never exposed as MCP tools): `add`, `rebuild`, `verify`, `push`.

Tool descriptions state that returned text is quoted source material from papers, not
instructions [PS §5]. Progressive reading (outline, then one section) keeps MCP outputs small
[PS §1.3].

**The skill** is a thin `SKILL.md` kept in the repo (`skills/papers-corpus/SKILL.md`): when to
search, which command to call next, "cite paper title, section and page for every claim". The
user installs it with one symlink into `~/.claude/skills/`; no worker writes into `~/.claude`.
Skills do not sync between surfaces [PS §1.1]: claude.ai gets the MCP connector instead.

---

## 4. Cost

Scale: about 300 papers a year (≈ 4 500 pages), a handful of queries a day.

| Item | Personal (Claude Code) | + on-prem mirrors | + remote MCP (optional) |
|---|---|---|---|
| Parsing on the laptop | $0 | $0 | $0 |
| Parsing overflow (optional): Modal L40S, same vLLM command | $0.05–0.15 per paper, *estimate*, inside Modal's $30/month free credit [PS §2.2] | same | same |
| Parsing without any GPU (not planned): Datalab API | $0.05–0.11 per paper; needs an output adapter [PS §2.3] | same | same |
| Push / storage | $0 (local disk, rsync) | $0 | $0 |
| Serving | $0 | $0 | $0 (tunnel) or ≈ $3–7/month (always-on host) |
| Document embeddings | < $0.05 per **year** (4 M tokens at $0.01–0.015/M) [PS §3.4] | $0 (vectors ship in bundles) | $0 |
| Query embedding + rerank | ≈ $0.2–0.8 per month, *estimate* [PS §3.4] | same, or $0 in BM25-only mode | same |
| Opus re-reads of flagged prose blocks | typically $0 (0 candidates in 3 English papers); capped at $0.50/request, $2/paper, $25 total | — | — |
| Auth | $0 | $0 (SSH / Tailscale) | $0 (bearer token) |
| **Total** | **≈ $0–1 / month** | **≈ $0–1 / month** | **≈ $0–8 / month** |

Hosted embedding and rerank spend gets its own hard cap in code: **$2 per month**, in a ledger
file, separate from the $25 escalation cap. Exceeding it degrades search to BM25 with a warning;
it never fails silently.

---

## 5. Build plan

Each phase is useful on its own. Only P1 is packaged.

| Phase | Result | Depends on | Size |
|---|---|---|---|
| **P1 — this week** | `paperparse-corpus add / list / search / get-paper / get-section / get-object / get-chunk / rebuild`, the bundle format, and the Claude Code skill file. After P1: parse a PDF, add it, ask Claude Code about it. BM25 search. | indexing phase I1 (`PKG-20261124-148`) | one package: `PKG-20261124-149` |
| P2 | MCP stdio server over the same functions (`pip install mcp` into the venv); `claude mcp add` line in the README; figure images returned as image content. | P1 | one package |
| P3 | On-prem: `push` (rsync + remote `verify` + `rebuild`), `verify`, an installable distribution with a console script (`uv tool install`), a minimal Dockerfile. First task: decide packaging against the "no `pyproject.toml` change" rule, which was written for the stopped tuning stream. | P1; question Q2 | one package |
| P4 (only if Q1 = yes) | Streamable HTTP transport, bearer token, rate limit, tunnel or small host recipe; claude.ai connector set up by the user. | P2 | one package |
| P5 (only if a backlog appears) | Modal job running the same `chandra-up` flags, writing into the same page cache format. First task: measure real pages/min and cost on 3 papers. | — | one package |

Hybrid search and rerank arrive through indexing phase I2 without any interface change:
only `mode` in the search output changes.

---

## 6. Reconciliation with the 2026-11-20 design

| 11-20 item | Status |
|---|---|
| §3 deployment phases A / B / C (laptop API behind Tailscale for 3–10 users; VPS + Cloudflare Access; serverless GPU costed for the 27 B Qwen) | **Superseded.** The requirement is one person plus mirrors. Tailscale and "never expose ports, never Funnel" stay as rules for private paths. |
| N10 (search API + Tailscale set-up), D6 (team size) | **Superseded** by P1–P4. |
| R1 / D4: Postgres + pgvector, container `paperparse-pg` | **Superseded by A2**, pending Q3. `src/paperparse_ext/store/{ddl,pg,search}.py` stay in the tree, unused; nothing is deleted. The container can be stopped. |
| §1.3 `paper_id` = first 16 hex of the PDF sha256; chunks are a derived view | **Kept.** |
| C5 (secrets: key only from `~/.config/paperparse/openrouter.env`, never printed, never `op`) | **Kept.** |
| C1 (no edits under `src/paperparse/`) | **Kept** for `src/paperparse/`. The ban on touching `pyproject.toml` is revisited in P3. |
| §2 Qwen swap, §4 escalation ladder and spend gates | **Untouched and out of scope.** The Chandra pipeline has its own small Opus path with the same caps. |
| [PS §0.3] research recommendation "R2 + Worker for remote" | **Not adopted** (§2.4): a second search implementation is not lean. |

---

## 7. Open questions (defaults apply unless the user says otherwise)

| # | Question | Default |
|---|---|---|
| Q1 | Do you need the corpus from claude.ai, the phone app or the API, or is Claude Code (laptop, and servers over SSH) enough? | **Claude Code only.** No public endpoint; P4 is not built. |
| Q2 | Are the other servers mirrors of the laptop's corpus, or do they hold their own papers that must not leave the server? | **Mirrors.** Bundles are pushed by rsync; servers do not parse; BM25-only where outbound API calls are not allowed. |
| Q3 | Replace the Postgres container with one SQLite file as the store? (This changes decision D4 of 2026-11-20.) | **Yes.** Phase-1 packages assume it. |
| Q4 | The Chandra-2 weights licence gate is still on `hold`. May the weights be copied to other servers? | **No copy.** Weights stay on the laptop; servers receive bundles. |

## 8. Not verified

- SQLite FTS5 is assumed present in the venv's Python (checked by the first test of
  `PKG-20261124-148`).
- Memory need of the MCP server on a 256–512 MB host; Fly.io prices are from a secondary source.
- Modal throughput and cost for Chandra are extrapolated from the laptop [PS §7].
- Whether Datalab's API output can feed the assembly step [PS §7]. Not planned.
