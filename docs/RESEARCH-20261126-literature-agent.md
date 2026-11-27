# Research: literature-research agent — APIs, PDF sources, harness packaging, prior art

Date checked: 2026-11-26 (all facts below, unless a different date is given). Web research only; no installs or keys.
Legend: **[live]** = observed with a keyless request from this machine today; **[unconfirmed]** = from third-party or memory, not verified against a primary source.

---

## 1. Semantic Scholar (S2) APIs

Sources: OpenAPI specs `https://api.semanticscholar.org/graph/v1/swagger.json`, `.../recommendations/v1/swagger.json`, `.../datasets/v1/swagger.json` (fetched 2026-11-26); overview https://www.semanticscholar.org/product/api ; license https://www.semanticscholar.org/product/api/license

### Endpoints (Graph API v1, base `https://api.semanticscholar.org/graph/v1`)
| Endpoint | Notes (from spec) |
|---|---|
| `GET /paper/search` | Relevance search; ≤1,000 relevance-ranked results total; ≤10 MB/response; filters `year`, `publicationDateOrYear`, `openAccessPdf`, `fieldsOfStudy`, `venue`, `minCitationCount`. |
| `GET /paper/search/bulk` | Boolean query syntax, no relevance ranking; ≤1,000 papers/call with continuation `token`; ≤10M papers total; no nested data (citations/references). |
| `GET /paper/search/match` | Single best title match + `matchScore`; 404 "Title match not found" otherwise. Useful for resolving a reference string → paperId. |
| `GET /snippet/search` | ~500-word passages from title/abstract/body (excludes captions, bibliography). Returns `text, snippetKind, section, annotations, score` + paper `corpusId, title, authors, openAccessInfo`. Params: `query` (plain text, no syntax), `limit` (default 10, max 1000), `paperIds` (~100 max), `authors`, `venue`, `year`, `publicationDateOrYear`, `fieldsOfStudy`, `minCitationCount`, `insertedBefore`. |
| `POST /paper/batch` | ≤500 IDs/call, ≤10 MB, ≤9,999 citations per response; `fields` is a query param. IDs accepted: S2 sha, `CorpusId:`, `DOI:`, `ARXIV:`, `ACL:`, `PMID:`, `PMCID:`, `MAG:`, `URL:`. |
| `GET /paper/{id}`, `/paper/{id}/authors` | Details. |
| `GET /paper/{id}/citations`, `/paper/{id}/references` | Paginated (offset/limit). Citation-edge fields: **`contexts`**, **`intents`**, **`contextsWithIntent`** (`[{context, intents}]`), **`isInfluential`**. So yes, citation contexts are returned. |
| `GET /paper/autocomplete` | Query completion. |
| `/author/search`, `/author/{id}`, `/author/{id}/papers`, `POST /author/batch` (≤1,000 ids) | Authors. |
| `/patent/*` | Patent search/citations (new-ish; not needed). |

Paper fields of interest: `externalIds` (ArXiv, MAG, ACL, PubMed, PMC, DBLP, DOI, CorpusId), `openAccessPdf` (`{url, status (e.g. GREEN/HYBRID/GOLD/BRONZE), license, disclaimer}`), `textAvailability` (`fulltext|abstract|none`), `tldr`, `embedding` (SPECTER v1/v2 via `embedding.specter_v2`), `citationStyles`, `isOpenAccess`.

**Recommendations API** (`/recommendations/v1`): `GET /papers/forpaper/{id}?from=recent|all-cs` and `POST /papers/` with positive+negative paper lists; `limit` ≤500. Good "more like these" step for an iterating agent.

**Datasets API** (`/datasets/v1`): releases, dataset download links, incremental diffs between releases (S2AG papers/citations/abstracts, s2orc full text, embeddings). Needs a key for download links [unconfirmed: per my memory; spec does not state].

### Rate limits / keys
- Without key: "1000 requests per second shared among all unauthenticated users", may be throttled further (overview page). **[live]** In practice today both `/snippet/search` and `/paper/{id}` returned HTTP 429 "Too Many Requests… apply for a key" on the first keyless call → treat keyless S2 as unreliable.
- With key: "introductory rate limit … 1 RPS on all endpoints" (overview page). Higher on request after review [unconfirmed].
- Key: request via form at https://www.semanticscholar.org/product/api#api-key-form ; delivered by email; header `x-api-key`. Requesting a key requires giving S2 a name/email/use description — that is the user's decision, not something to automate.
- License (updated 2023-05-17): limited non-transferable license; no resale/redistribution of the API; attribution expected in published materials; must not circumvent rate limits; AI2 may terminate anytime. Some S2 data is CC BY-NC. Nothing prohibits personal, non-commercial research use. Snippets carry a `disclaimer` that text is subject to the original author's license.

### Asta MCP (Ai2's hosted S2 tools)
https://allenai.org/asta/resources/mcp — streamable-HTTP MCP at `https://asta-tools.allen.ai/mcp/v1`, tools `snippet_search`, `search_papers_by_relevance`, `search_paper_by_title`, `get_citations`, `get_paper`, `search_authors_by_name`, `get_author_papers`; `x-api-key` header, key via form; separate Asta corpus license. A ready-made MCP that would work in all three harnesses (no `get_references` listed — verify).

---

## 2. OpenAlex

Sources: https://help.openalex.org/how-to-use-the-api/rate-limits-and-authentication (updated 2026-11-23), https://help.openalex.org/access/pricing/ (updated 2026-11-03), https://help.openalex.org/access/example-costs/ , https://help.openalex.org/api/semantic-search/ (updated 2026-11-03), https://help.openalex.org/access/fulltext/ (updated 2026-11-17), https://help.openalex.org/guides/deprecations . (docs.openalex.org and developers.openalex.org now 301 → help.openalex.org.)

### Auth & pricing (major 2026 change)
- **Polite pool is gone; `mailto` is ignored.** Replaced by API keys (deprecations page; changelog dates key rollout to 2026-02-13 — announcement https://groups.google.com/g/openalex-users/c/rI1GIAySpVQ).
- Keyless still works for "casual use", limits per IP. **[live]** keyless `/works` search returned 200 with headers `x-ratelimit-limit-usd: 0.1`, `x-ratelimit-cost-usd: 0.001`, `x-ratelimit-credits-used: 10`.
- Daily budget: keyless **$0.10/day**; free key (free account, verified email) **$1/day** (10×), resets midnight UTC. Paid: Member $20, Member+ $100, Partner $200+/day.
- Per-call cost (per 1,000 calls): singleton GET free; list+filter $0.10; search $1; group_by $0.10/$1; rerank add-on +$1; semantic search $1; **content download $10** (=$0.01/file; HEAD free).
- Per-second limits: keyless 10 rps; free key 30 rps; complex boolean search (>5 ops) 1–2 rps; **semantic search 1 rps** at every tier. Until 2026-06-27 everyone had 100 rps.
- New free accounts (created ≥ 2026-11-03) are paced: first $1 at ≤$0.10 per 5 min.
- Paging: `per_page` ≤100; basic paging ≤10,000 results; **cursor paging requires a key**.
- Free `/query` endpoint prices a query before running; `/rate-limit` reports remaining budget (key required).

**What not sending an email costs us:** nothing extra any more for OpenAlex (mailto is ignored). Not having a *key* costs: $0.10/day budget (≈100 searches or ≈1,000 filter lists/day), 10 rps, no cursor paging, **no content downloads** (**[live]** `content.openalex.org/...pdf` without key → 401). A free key needs an account with a verified email — user's call. Unpaywall does still require an email (see §3).

### Works API features
- Search: `search=` (keyword), `search.exact=`, `search.semantic=` (only one per request). Semantic: Qwen3-Embedding-0.6B over title+abstract+venue (1024-d), small citation boost, ≤2,000 chars input, **≤50 results**, 17 supported filters only, 1 rps.
- Citation graph: work fields `referenced_works` (outgoing), `related_works`, `cited_by_count`, `counts_by_year`; filters `cites:Wxxx` (incoming = cited-by), `cited_by:Wxxx` (= references of), `related_to:Wxxx` [filter names from memory; consistent with long-standing docs — unconfirmed against today's page].
- OA: `best_oa_location {pdf_url, landing_page_url, license, version, is_oa}`, `open_access.oa_url`, `has_content.pdf`, `has_content.grobid_xml`. **[live]** confirmed `best_oa_location.pdf_url` returned keyless.
- `select=` to trim fields. Concepts deprecated → Topics.
- **Content API**: `https://content.openalex.org/works/{W-id}.pdf` or `.grobid-xml` (gzip TEI) with `?api_key=`; ~73M PDFs / ~71M TEI files; PDFs keep original copyright — OpenAlex grants no rights; filter by `best_oa_location.license`. Official bulk CLI: `pip install openalex-official`.

---

## 3. Getting PDFs legally

| Source | Access & rules (checked 2026-11-26) |
|---|---|
| **arXiv** | API ToU https://info.arxiv.org/help/api/tou.html : ≤1 request / 3 s across all your machines, one connection at a time, for export API/OAI-PMH/RSS. Personal/research use of e-prints OK; don't re-serve PDFs. Bulk: OAI-PMH for metadata, requester-pays S3 for PDFs (https://info.arxiv.org/help/bulk_data_s3.html). Use `export.arxiv.org` for API. Users report 429s in 2026 even within limits (https://groups.google.com/a/arxiv.org/g/api). The 2026-10-01 arXiv "rate-limit policy" news is about *submissions* (2/month); claims it also tightened downloads are third-party **[unconfirmed]**. No separate numeric PDF-download limit found; apply same 3 s spacing. |
| **ACL Anthology** | https://aclanthology.org/faq/copyright/ : 2016+ papers CC BY 4.0; pre-2016 CC BY-NC-SA 3.0 (teaching/research OK). PDF URL `https://aclanthology.org/{id}.pdf`. No published rate limit found; metadata via github.com/acl-org/acl-anthology. |
| **OpenReview** | API v2 `https://api2.openreview.net`, `openreview-py`; PDFs at `https://openreview.net/pdf?id={forum}`. Guest (no-login) read of public venues and rate limits: **[unconfirmed]** (no official numbers found). |
| **PMC** | NLM moved distribution to the PMC Cloud Service (AWS) in Aug 2026; legacy FTP article-dataset files removed week of 2026-08-24; the **OA Web Service API was announced as discontinued** (https://www.nlm.nih.gov/pubs/techbull/jf26/jf26_Changes_to_PMC_ArtDsDistribServs_2026.html, https://pmc.ncbi.nlm.nih.gov/about/new-in-pmc/). Use https://pmc.ncbi.nlm.nih.gov/tools/cloud/ (S3, no-sign-request) or E-utilities. Whether the OA API still answers: **[unconfirmed]**. |
| **Unpaywall** | **[live]** `api.unpaywall.org/v2/{doi}` without `email=` → HTTP 422 "Email address required". ~100k calls/day requested. Since we won't send the user's email, skip it: OpenAlex `best_oa_location` carries the same OA-location data (Unpaywall is an OurResearch sibling of OpenAlex; data-sharing claim from memory **[unconfirmed]**). |
| **S2 `openAccessPdf`** | `{url, status, license, disclaimer}`; URL often points to publisher/arXiv/ACL; sometimes empty url with status set. Needs working S2 access (key in practice). |
| **OpenAlex content** | $0.01/PDF, key required, cached copy of OA PDFs + Grobid TEI. Good fallback when origin blocks bots; TEI XML could short-circuit parsing for references. |

**Suggested fetcher order** (cheapest/most-permissive first, all keyless-capable except noted):
1. Local corpus hit (by DOI / arXiv id / S2 id / normalized title).
2. arXiv (if `externalIds.ArXiv` or OpenAlex arXiv location) — 3 s spacing, single connection.
3. ACL Anthology (if ACL id / 10.18653 DOI) — CC BY.
4. PMC via Cloud Service S3 (if PMCID).
5. OpenReview (if venue is on OpenReview).
6. OpenAlex `best_oa_location.pdf_url` / other `locations[].pdf_url` with `license` recorded; then S2 `openAccessPdf.url`.
7. OpenAlex content API (needs free key, $0.01/file) as fallback for dead/bot-blocked links.
8. Otherwise: record "no legal OA copy", keep metadata + abstract only; never use shadow libraries.
Always store license/source alongside the parsed doc (personal use only; don't re-publish PDFs).

---

## 4. Harness portability

### (a) Claude Code — https://code.claude.com/docs/en/skills , https://code.claude.com/docs/en/memory
- Skills follow the Agent Skills standard "and extend" it. Locations: `~/.claude/skills/<n>/SKILL.md`, `.claude/skills/<n>/SKILL.md` (+ nested, `--add-dir`, plugins `<plugin>/skills/`, enterprise). `.agents/skills` is **not** in the documented location list (open feature request https://github.com/anthropics/claude-code/issues/31005); workaround: symlink `.claude/skills → ../.agents/skills`.
- Claude-only frontmatter: `when_to_use`, `argument-hint`, `arguments`, `disable-model-invocation`, `user-invocable`, `allowed-tools`, `disallowed-tools`, `model`, `effort`, `context: fork` + `agent` (run skill in subagent), `background`, `hooks`, `paths`, `shell`. Portable keys: `name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools` (others hard-error on claude.ai/Skills API upload).
- Commands merged into skills. Subagents: `.claude/agents/*.md`; plugins bundle skills/agents/hooks/MCP; MCP via `.mcp.json`/`claude mcp add`; hooks (PreToolUse etc.) in settings.
- Reads `AGENTS.md` natively (v2.1.277+) when no CLAUDE.md exists; otherwise `@AGENTS.md` import.

### (b) OpenAI Codex CLI — https://learn.chatgpt.com/docs/build-skills , https://learn.chatgpt.com/docs/agent-configuration/subagents , https://learn.chatgpt.com/docs/custom-prompts
(developers.openai.com/codex/* now 308 → learn.chatgpt.com/docs/*)
- Skills: Agent Skills standard; scans `.agents/skills` from CWD up to repo root, `$HOME/.agents/skills`, `/etc/codex/skills`, bundled system skills. Required `name`, `description`; optional `scripts/ references/ assets/` and `agents/openai.yaml` (UI metadata, `allow_implicit_invocation`, tool deps). Invocation: `/skills`, `$skill-name`, or implicit by description.
- **Custom prompts (`~/.codex/prompts`) deprecated** → skills.
- Instructions: `AGENTS.md`. MCP: `config.toml` `[mcp_servers]` / `codex mcp add`.
- Subagents: **on by default** in current releases; custom agents as TOML in `~/.codex/agents/` or `.codex/agents/` (`name`, `description`, `developer_instructions`, optional `model`, effort, skill toggles; cannot override sandbox/MCP); concurrency `agents.max_concurrent_threads_per_session` (legacy `agents.max_threads`). Codex follows AGENTS.md/skill text that asks for delegation.
- Hooks: `hooks.json` or `[hooks]` in `config.toml`; project hooks only for trusted projects (feature-flag requirement **[unconfirmed]**).
- Plugins bundle skills + MCP config.

### (c) Nous Research Hermes Agent — https://hermes-agent.nousresearch.com/docs/user-guide/features/skills , .../features/mcp , .../features/delegation , .../features/hooks
- Skills: "compatible with the agentskills.io open standard". Primary dir `~/.hermes/skills/`; project `.hermes/skills/` and **`.agents/skills/`** (after `hermes skills trust`); extra dirs via `skills.external_dirs` in `~/.hermes/config.yaml` (could point at `~/.claude/skills`). Extra frontmatter `version`, `platforms`, `metadata.hermes.*` (tags, `requires_tools`, `fallback_for_tools`, `required_environment_variables`). Each skill = slash command; agent can create/patch its own skills (`skill_manage`, optional write-approval).
- MCP: `mcp_servers:` in `~/.hermes/config.yaml`, stdio (`command/args/env`) or HTTP/SSE (`url/headers`, OAuth); `tools.include/exclude` filtering; tools exposed as `mcp_<server>_<tool>`. Can also *serve* MCP (`hermes mcp serve`).
- Delegation: `delegate_task`, parallel batch up to 10 children by default (configurable, no ceiling), async by default (results arrive later), fresh context per child, optional git-worktree isolation, depth 1 by default (orchestrator role with `max_spawn_depth`≥2).
- Hooks: gateway hooks (`~/.hermes/hooks/`), plugin hooks (`pre_tool_call`, `post_tool_call`, …), shell hooks in config.yaml, outbound webhooks.
- Supports a "portable plugins" format (MCP + skills) per secondary source **[unconfirmed]**.

### (d) Cross-vendor standard — https://agentskills.io , https://agentskills.io/specification.md
Agent Skills: folder with `SKILL.md` (YAML frontmatter `name` + `description` required; optional `license`, `compatibility`, `metadata`, `allowed-tools`) + optional `scripts/`, `references/`, `assets/`; progressive disclosure (name/description at startup → body on activation → files on demand). Originated at Anthropic, open-governed at github.com/agentskills/agentskills. Conventional shared dir `.agents/skills/`. Also `AGENTS.md` as shared instructions file (read by Codex, Hermes [unconfirmed for Hermes], Claude Code when no CLAUDE.md).

### Conclusion: lowest common denominator
1. **A plain CLI** (e.g. `lit search|snippets|cite|refs|fetch|parse|status`, JSON on stdout, idempotent, budget/rate limits enforced inside the CLI) — every harness can run shell commands. This is where API keys, caching, rate limiting and politeness live, so no harness can violate them.
2. **SKILL.md files using only standard frontmatter** (`name`, `description`, optional `license`, `metadata`) in `.agents/skills/`, with `.claude/skills` symlinked to it (Claude Code) — Codex and Hermes read `.agents/skills` directly. Put Claude-only fields nowhere (or in a separate Claude-only wrapper skill).
3. **`AGENTS.md`** at repo root with the research protocol; `CLAUDE.md` containing `@AGENTS.md` if a CLAUDE.md is needed.
4. **Optional MCP server** wrapping the same CLI/library (stdio) — all three support MCP; useful for typed tools and for harnesses without shell, but not required. Alternatively reuse Ai2's hosted Asta MCP for S2.

What only some harnesses do:
- Claude Code: `context: fork` skills that run in a named subagent, `.claude/agents/*.md` subagents with per-agent tools/model, richest hooks (PreToolUse blocking etc.), plugins, background agents.
- Codex: TOML custom agents + parallel subagent threads (default on); hooks; `agents/openai.yaml` invocation policy; sandbox modes.
- Hermes: parallel async `delegate_task` batches with worktree isolation; agent **self-authors/patches skills**; skills hub with security scan; can run as an MCP server and as messaging gateway; conditional skill activation by available tools.
- Portable pattern for parallelism: write the skill so it *asks* for delegation in prose ("for each sub-question, spawn a subagent if available, else do sequentially") — Codex explicitly honours that; Claude Code and Hermes models will do it with their own tools.

---

## 5. Prior art (iteration + evaluation)

- **Ai2 Paper Finder / Asta** (https://allenai.org/blog/paper-finder, 2025-03-26; frozen code github.com/allenai/asta-paper-finder): query analyzer → planner routes (known-item / semantic / metadata / author); LLM writes several reformulations hitting 3 dense indices + S2 keyword search, adds papers frequently cited in returned snippets; round 2 re-queries from found papers + forward/backward citation chasing; **stops when enough relevant found or too many scanned**; batched multi-armed bandit chooses sources; LLM relevance judged per sub-criterion then combined; rerank with recency/citations. Fast vs exhaustive modes. Eval: LitSearch (89% queries with a perfectly relevant hit), PaSa bench. **Borrow wholesale: sub-criteria relevance scoring + snippet-cited-paper expansion + budgeted stopping.**
- **AstaBench** (arXiv 2510.21652, ICLR 2026; https://allenai.org/asta/bench): 2,400+ problems; includes PaperFindingBench (lit search), ScholarQA-CS2 (long-form CS lit-review QA scored on coverage/precision of text and citations), LitQA2 variants, etc.; reports cost per query alongside score.
- **Asta ScholarQA** [details from memory, unconfirmed]: snippet retrieval → rerank → quote extraction → clustered outline → section synthesis with citations.
- **OpenScholar** (arXiv 2411.14199; Nature, Feb 2026): 45M-paper datastore/240M embeddings; draft → self-feedback (≤3 feedback items) → new retrieval queries for gaps → refine; citation verification pass. Eval: **ScholarQABench** (~2.2–3k expert queries; CS/bio/physics/neuro).
- **PaperQA2** (FutureHouse, arXiv 2409.13740): agent with tools paper_search, gather_evidence (RCS: rerank + contextual summarization per chunk), citation_traversal (used on ~46% of questions), gen_answer; agent decides when evidence suffices (≈1.26 searches/question avg); can answer "insufficient". Eval: **LitQA2** (answers only in paper bodies), 85.2% precision vs 73.8% PhD experts. **Borrow: RCS-style per-chunk relevance summaries and explicit "not enough evidence" exit.**
- **STORM / Co-STORM** (Stanford, arXiv 2402.14207; github.com/stanford-oval/storm): discover perspectives from related articles, simulate multi-perspective Q&A to drive retrieval, build outline, then write per section; Co-STORM adds a mind map for long sessions. **Borrow: perspective-driven question generation to widen recall; outline-first synthesis.**
- **Elicit-style pipelines** [general knowledge, unconfirmed details]: search → screen with explicit inclusion criteria → per-paper structured extraction into a table (columns = questions) → synthesis; systematic-review flavour. **Borrow: per-paper extraction table as the agent's working memory.**
- **NVIDIA AI-Q** (https://docs.nvidia.com/aiq-blueprint/2.2.1/architecture/overview.html): two-tier — shallow answer, then graph decides whether to escalate to deep research (planner → concurrent researcher workers → writer); built on NeMo Agent Toolkit + LangChain deepagents; evaluated on FreshQA, Deep Research Bench.
- **NeMo Retriever agentic retrieval** (https://huggingface.co/blog/nvidia/nemo-retriever-agentic-retrieval ; arXiv 2610.05750): ReAct loop search→evaluate→refine over a dense retriever; #2 on BRIGHT (nDCG@10 ≈50.9) but ~764k input tokens and ~107 s per query vs 0.67 s dense **(cost figures from secondary write-up)**. **Lesson: agentic retrieval buys ~+9 nDCG at ~160× latency — use it only when a cheap pass fails (AI-Q-style escalation).**
- **Benchmarks to reuse**: LitSearch (Princeton, EMNLP 2024; 597 ML/NLP queries with gold papers; recall@k) — closest to our corpus, cheapest to run locally; PaperFindingBench (AstaBench); LitQA2 (answer finding in full text); ScholarQABench / ScholarQA-CS2 (long-form synthesis, rubric/LLM-judged); SciRIFF (Ai2; 137K instruction examples over 54 tasks, SciRIFF-Eval 9 held-out tasks — a training/eval set for extraction/QA, not a search benchmark); BRIGHT (reasoning-intensive retrieval).

---

## Gaps / not confirmed
- S2 keyed rate-limit beyond "introductory 1 RPS"; Datasets API key requirement.
- OpenReview guest-access rate limits.
- Whether PMC OA Web Service still responds after Aug 2026.
- Hermes reading `AGENTS.md`; Hermes "portable plugins" format.
- Codex hooks feature flag.
- Exact OpenAlex citation filter names re-verified only from memory (`cites:`, `cited_by:`, `related_to:`).
