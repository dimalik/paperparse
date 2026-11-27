# paperparse — Design: literature research through an agent harness

Date: 2026-11-26. Author: architect. Status: proposed. Nothing is built, routed or spent.
Phase L1 is packaged (`PKG-20261126-155` … `-158`). Later phases are outlines.

Short name used below: **lit** (the library `paperparse_ext/lit/` and the CLI `scripts/lit`).

Read for this design:
- paperparse: `src/paperparse_ext/corpus/` (bundle, chunker, `Store`, `SqliteStore`, search, embed,
  rerank, spend, read, CLI), `src/paperparse_ext/chandra/` (CLI, pipeline, output),
  `scripts/chandra-up.sh`, `skills/papers-corpus/SKILL.md`, `docs/DESIGN-20261125-finding.md`
  (cited **[FD]**), the heads of `PKG-20261125-151…154`, the file list of `tests_ext/`.
- `docs/RESEARCH-20261126-literature-agent.md` (cited **[RN]**): provider APIs and limits, legal
  PDF sources, harness packaging, prior art.
- alexandria: `docs/research-agents.md`, `src/alexandria/tools/paper_retrieval/backend.py`
  (the Semantic Scholar and OpenAlex calls, normalisers, dedupe; cited **[code]**), the symbol
  lists of `tool.py` and `tools/_research_tools.py`.
- arcana (shallow clone): `prisma/schema.prisma` (identity and citation models),
  `training/related_reranker/`, the file list of `src/lib/papers/`.
- `~/dev/unsloth`, `~/dev/unsloth-nvfp4-env` (file lists only).

No test was run for this design (the architect has no shell). "Tests exist" below means the
files exist, not that they pass today. Provider facts are from [RN] (checked 2026-11-26) or
[code]; what is still unconfirmed is listed in §12.

User decisions received while this was written (2026-11-26):
- Keys will be available: a Semantic Scholar key, a free OpenAlex key, an e-mail for Unpaywall.
  They live in `~/.config/paperparse/literature.env` (mode 600). Only the CLI loads that file;
  no agent reads, prints or logs it.
- Training our own models (reranker, classifier, rewriter or reader LLM, later Chandra) is in
  scope when evidence says the result is better (§9).

---

## 0. Answer in short

- **One library, one CLI, one skill.** `paperparse_ext/lit/` holds discovery (local corpus +
  Semantic Scholar + OpenAlex), identity, PDF fetch, the parse queue and the session notebook.
  The existing `corpus/` and `chandra/` packages stay as they are and are called, not copied.
  Alexandria and arcana give code to port and ideas; neither stays a second home.
- **The harness model is the brain.** The Claude Code / Codex / Hermes session decides what to
  search, which papers matter, what it needs from each paper and when it is done. The CLI gives
  it facts and actions: ranked candidates, what is available for a paper right now, text with
  locators, page images, queue state, session statistics. Keys, caches, rate limits and
  budgets live inside the CLI, so no harness can break them. No LLM runs inside the library in
  phase L1.
- **State lives in a notebook file, not in the chat.** Every search, screening decision,
  reading and extraction goes through `lit` into `sessions/<id>/notebook.json` and an
  append-only event log. A compacted or restarted session recovers with one command. The same
  log is the training data for later models.
- **Reading has tiers, because parsing takes minutes.** Abstract (instant) → Semantic Scholar
  body snippets (seconds, no PDF needed) → PDF text layer (seconds, unreliable for tables) →
  page image read by the harness's own vision (seconds) → Chandra parse (queued, about a minute
  per paper once the server is warm) → Opus on flagged blocks (opt-in, existing caps). The
  agent picks the cheapest tier that can answer its question.
- **Cheap pass first, loop only when needed.** One search round plus reading what is already
  indexed often answers the request. The iterative loop (citation chasing, reformulation,
  newer papers) starts when that pass leaves questions open. [RN §5]: agentic retrieval buys
  recall at a very large latency cost, so it must be earned per request.
- **Benchmarks at four levels**, all with cheap gold: `findbench` (inside the corpus;
  PKG-151…153 unchanged), `searchbench` (paper discovery: a LitSearch sample plus topics from
  the user's field), `readbench` (a value with its location, per reading tier), `loopbench`
  (full tasks such as "results for GEC on Italian").
- **Trained components are possible everywhere and required nowhere** (§9, gate T).
- **First thing the user can try:** after two packages, `lit search` across the three sources
  with merged identities and citation chasing; after four, the whole loop in Claude Code with
  parse on demand.

---

## 1. Inventory

Status words: **tests exist** (unit tests present; not run here), **measured** (a number
exists), **untested**, **absent here** (needs data that is not on this machine).

| # | Part | Where | Status | Decision | Single home after this design |
|---|---|---|---|---|---|
| 1 | Chandra parser: recognition, text-layer check, assembly, Opus escalation with caps, page cache, `--pages`, `--from-raw` | `paperparse_ext/chandra/`, `scripts/paperparse-chandra`, `chandra-up.sh` / `chandra-down.sh` | measured (body CER about 1 % against Opus gold; 14–18 pages/min); tests exist; four known gaps (PKG-154) | **keep** | paperparse `chandra/` (recognition layer) |
| 2 | Corpus: bundles as source of truth, derived SQLite + FTS5, chunk kinds, `Store` protocol | `paperparse_ext/corpus/{bundle,chunker,db,store,read}.py` | tests exist; used by the I2 quick eval | **keep** | paperparse `corpus/` (parsed-paper store) |
| 3 | Embeddings (OpenAI 3-small through OpenRouter), hybrid RRF, rerank, spend ledger and caps | `corpus/{embed,vectors,search,rerank,spend}.py` | measured once on 38 papers (quick eval, no intervals) | **keep**; findbench decides rerank | paperparse `corpus/` |
| 4 | Skill `papers-corpus` | `skills/papers-corpus/SKILL.md` | works for in-corpus reading | **keep until L1 lands**, then folded into the new skill's reading part | `skills/literature-research/` |
| 5 | Older stores (`paperparse_ext/store/` with `pg.py`, `hardpages/`, `proposer/`, `escalation/`) and the first Qwen pipeline (`src/paperparse/`) | paperparse | superseded by 1–3 (lean direction of 2026-11-23) | **leave alone**; not deleted by this design | — |
| 6 | Semantic Scholar + OpenAlex client: search, lookup, recommendations, citing works, referenced works, abstract rebuild, normalisers | alexandria `tools/paper_retrieval/backend.py` | unit tests exist; live tests gated; no rate limiting, no cache, sends `mailto` (now ignored by OpenAlex), assumes keyless S2 works (it does not) | **port** the normalisers and field lists; **rewrite** transport, limits, allowance, cache | paperparse `lit/sources.py` |
| 7 | Identity / dedupe across ids | alexandria `_identity` / `_dedupe` (in memory, per call; merges on title + year alone); arcana `PaperEntity` / `PaperIdentifier` / candidate links (persistent) | alexandria: tested in memory; arcana: schema only here | **port the arcana shape** (persistent ids, merge pointer), **tighten the alexandria rule** | paperparse `lit/ids.py` + catalog |
| 8 | Retrieval agent loop ("NeMo-style": ≤ 8 steps × 4 actions, query rewrite, `paper_similar`, RRF over attempts, stagnation stop, rerank, LLM selection) | alexandria `tools/paper_retrieval/tool.py` | tests exist; never benchmarked; needs alexandria's own model gateway | **do not port the runtime**; its moves become skill text and CLI facts (§5) | the harness session + `lit` |
| 9 | Research lead / Discovery / Hypothesis agents, durable workspace, criterion coverage, source audits | alexandria `agent/research/` | tests exist; heavy contract | **do not port**. Three ideas kept: state outside the model history, a candidate is not evidence until read, gaps are explicit | notebook (§5.3) |
| 10 | Dense sidecar over a Prisma SQLite, Nemotron wrapper, figure and claim inspection | alexandria `paper_retrieval/{corpus,dense,rerank,figures,inspection}.py` | absent here (database on a Mac); one vector per paper | **drop** for this system. Legacy papers enter by being parsed. Alexandria may later call `lit` through an adapter ([FD §4], last phase) | — |
| 11 | arcana retrieval: candidate generation, diversify, personalised PageRank, related ranker with S2, recommendations ranker, judged benchmark, open reranker | arcana `src/lib/papers/retrieval/` | TypeScript; bound to its Prisma models | **do not port code**. Ideas kept as gated options (§5.4, §9) | — |
| 12 | arcana answer engine (search passages, read section, inspect figure, finish) | arcana `src/lib/papers/answer-engine/` | TypeScript | **drop**; the same tool set exists as `lit read` modes | `lit read` |
| 13 | Cross-encoder trainer (3-way relevance, judged / silver / bronze weights, grouped nDCG / MRR) and open-reranker scorer | arcana `training/related_reranker/` | script exists; its pair corpus is not in the clone | **port when gate T opens**; its pair format is adopted now for the event export (§9.2) | paperparse `lit/train/` (phase L5) |
| 14 | Local fine-tuning setup | `~/dev/unsloth` holds only weights (Qwen3.8-27B GGUF and NVFP4, GLM-5.3-Flash GGUF). `~/dev/unsloth-nvfp4-env` has torch, transformers, vllm; **no** unsloth, peft, trl, sentence-transformers | a serving environment, not a training one | a training environment is created in phase L5, not before | — |
| 15 | findbench design and packages; parser-gap package | [FD], `PKG-20261125-151…154` | held, ready | **keep**, small changes in §8.5 | paperparse `findbench/` |
| 16 | Ai2's hosted Asta MCP (S2 search, snippets, citations as MCP tools) [RN §1] | external | needs its own key and licence | **not used**: it would put search outside our cache, identity, allowance and log | — |

Result: paperparse is the single home. Three packages inside it with one job each:
`chandra/` recognises, `corpus/` stores and searches parsed papers, `lit/` finds papers in the
world, brings them in and keeps the research state.

---

## 2. Architecture

```
 harness session (Claude Code / Codex / Hermes)          skill text = how to research
        │  shell calls, JSON on stdout                    (controller, finder, reader roles)
        ▼
 scripts/lit ──► paperparse_ext/lit/
   search ─┬─ local:    corpus.search(group="paper")            (existing, hybrid)
           ├─ openalex: sources.OpenAlex ─┐  limiter + daily allowance + disk cache
           └─ s2:       sources.S2       ─┘
           └─► ids.resolve → catalog (works, ids, edges) → RRF over lists → candidates with `have`
   cites / similar ─► sources → catalog.edge
   get ─► acquire (legal open-access PDF) → quick text (PyMuPDF, seconds) → job(parse)
   worker ─► GPU lease → chandra-up → paperparse-chandra parse → corpus add (+embed) → chandra-down
   read ─► abstract | snippets | quick text | page image | corpus search / section / object
   session / note / feedback ─► notebook.json + events-YYYY-MM.jsonl
```

### 2.1 Files on disk (all under the corpus directory, so one `rsync` mirrors everything)

```
<corpus>/corpus.sqlite            derived from bundles (exists)
<corpus>/papers/<paper_id>/       bundles, source of truth for parsed text (exists)
<corpus>/pdfs/<sha256>.pdf        fetched or user-supplied PDFs                      (new)
<corpus>/quick/<sha16>/pages.jsonl   text layer per page, provisional                (new)
<corpus>/catalog.sqlite           works, ids, versions, edges, provider cache, jobs, quick FTS (new)
<corpus>/sessions/<sid>/notebook.json   one research session, source of truth        (new)
<corpus>/log/events-YYYY-MM.jsonl append-only event log, source of truth             (new)
<corpus>/components.json          which implementation serves each role (§9.1)       (new)
```

`<corpus>` is the existing default (`$PAPERPARSE_CORPUS`, else
`~/.local/share/paperparse/corpus`). `paper_id` stays `sha256(pdf)[:16]`.

Rebuildable: `corpus.sqlite` from bundles; the work and edge tables (public metadata, can be
fetched again); jobs are transient. Not rebuildable, therefore plain files: bundles, PDFs,
notebooks, the event log.

**Credentials.** `S2_API_KEY`, `OPENALEX_API_KEY`, `UNPAYWALL_EMAIL`, from the environment,
else from `~/.config/paperparse/literature.env` (`NAME=value` lines; `$PAPERPARSE_LIT_ENV`
overrides the path). Loaded only by `lit/config.py`. Values never appear in output, logs,
cached requests, error messages or `repr`. Each value goes only to its own host: the S2 key to
`api.semanticscholar.org`, the OpenAlex key to `api.openalex.org`, the e-mail to
`api.unpaywall.org`. `lit` never reads `openrouter.env`; the corpus embedder keeps its own
key loading. A machine without the file (a mirror) still works: local corpus plus keyless
OpenAlex.

### 2.2 Storage interface

`lit/catalog.py` defines a `Catalog` protocol next to the existing `corpus.store.Store`, with
one SQLite implementation; it is the only `lit` module with SQL. A Postgres backend later
implements both protocols. Nothing above the protocols knows the engine.

### 2.3 Catalog schema (`paperparse-catalog/1`)

| Table | Columns | Notes |
|---|---|---|
| `work` | `work_id` (PK, `w` + 12 hex), `title`, `title_norm`, `year`, `venue`, `authors` (JSON list), `first_author_norm`, `abstract`, `abstract_source`, `type`, `cited_by_count`, `oa` (JSON: every open-access location seen, with `url`, `license`, `source`), `merged_into`, `first_seen`, `updated_at` | One row per intellectual work (preprint and published version are one work). `merged_into` keeps old ids valid after a merge. |
| `work_ident` | `scheme`, `value`, `work_id`, `source`, `created`; PK (`scheme`, `value`) | Schemes: `doi`, `arxiv` (no version suffix), `s2`, `openalex`, `acl`, `pmid`, `sha256` (a PDF we hold). Values normalised by `ids.py`. |
| `version` | `version_id` (PK), `work_id`, `kind` (`arxiv` / `published` / `local`), `label` (for example `v3`), `source_url`, `license`, `pdf_sha256`, `paper_id`, `fidelity` (`none` / `textlayer` / `chandra` / `chandra+opus`), `n_pages`, `text_layer` (`ok` / `none`), `fetched_at` | Links a work to the PDFs and bundles we hold. Provenance of every stored text: `version` (where the PDF came from, under which licence) → bundle `manifest.json` (parser, recogniser, pipeline). |
| `edge` | `src_work`, `dst_work`, `source` (`openalex` / `s2` / `parsed`), `meta` (JSON: `is_influential`, `intents`, `contexts` from S2), `created`; PK (`src_work`, `dst_work`, `source`) | `src` cites `dst`. Both ends are works, so an edge can point at a paper never fetched. |
| `edge_fetch` | `work_id`, `direction` (`refs` / `citing`), `source`, `fetched_at`, `n`, `complete` | Whether a neighbourhood was expanded and how fresh it is. |
| `provider_cache` | `provider`, `key_sha256` (PK with provider), `request` (JSON, credentials removed), `fetched_at`, `status`, `body` | TTL by call type: search 7 days, work lookup 30 days, citing works 7 days, references 90 days, snippets 30 days, Unpaywall 30 days. `--fresh` bypasses. |
| `provider_usage` | `provider`, `day` (UTC), `requests`, `cost_units` | Daily counters for §2.5. |
| `job` | `job_id`, `kind` (`parse`), `work_id`, `version_id`, `priority`, `state` (`queued` / `running` / `done` / `failed` / `blocked`), `detail`, `session_id`, `created`, `started`, `finished`, `attempts` | The parse queue (§2.7). |
| `quick_fts` | FTS5: `pdf_sha256` UNINDEXED, `work_id` UNINDEXED, `page` UNINDEXED, `text`; same tokeniser as `chunk_fts` | Text-layer pages of PDFs that are fetched but not parsed. Rows are deleted when the bundle for that PDF is added. |
| `session` | `session_id`, `title`, `need`, `created`, `status`, `path` | Index of the notebook files. |

Chunks, sections, objects, references and vectors stay in `corpus.sqlite` exactly as they are.
The link is `version.paper_id`. Year and venue filters for in-corpus search are applied in `lit`
by joining through the catalog, so `corpus/` gains no column in phase L1.

Query and session log: the `session` table plus the event log (§5.3, §9.2).

### 2.4 Identity resolution (`lit/ids.py`, catalog)

Normalisation, deterministic:
- DOI: lower case, strip `https://doi.org/`, `doi:`. `10.48550/arxiv.<id>` also yields an
  `arxiv` identifier; `10.18653/v1/<id>` also yields an `acl` identifier.
- arXiv: strip `arXiv:`, URL forms and the version suffix (`2301.01234v3` → `2301.01234`, the
  version goes to `version.label`); old-style ids (`cs/0301001`) kept.
- S2: 40-hex `paperId`. OpenAlex: `W\d+`.
- Title key: lower case, non-alphanumerics to spaces, collapsed.

Merge rules when a provider record arrives:
1. Any shared **strong** identifier (`doi`, `arxiv`, `s2`, `openalex`, `acl`, `sha256`) → same
   work. If the record's identifiers point at two existing works, those are merged (the newer
   gets `merged_into`) and an `identity_merge` event is logged.
2. No strong match: merge on title only if the title key is equal, has at least 25 characters,
   the years differ by at most 1 **and** the first-author surname matches. This covers the
   preprint and its published version when the providers share no identifier.
3. Otherwise a new work. Alexandria's rule (title + year alone) is not carried over.

Field precedence: a non-empty value is never overwritten by an empty one; abstract prefers the
longer text and records `abstract_source`; `cited_by_count` takes the maximum; open-access
locations accumulate.

Local papers: `lit sync-local` creates a work and a `local` version for every bundle and reads
arXiv id and DOI from the first-page text by pattern. `--resolve` then looks each one up at
the providers: by identifier if one was found, else by title (S2 `/paper/search/match`,
accepted only on an equal title key). An unmatched bundle stays a work with only a `sha256`
identifier; it is still searchable.

### 2.5 Sources (`lit/sources.py`)

| Provider | Call | Endpoint | Allowance cost [RN §2] |
|---|---|---|---|
| OpenAlex | search | `GET api.openalex.org/works?search=…` (keyword) or `search.semantic=…` (≤ 50 results, 1 request/s); `filter=from_publication_date:…,to_publication_date:…`; `select=` | $0.001 per call |
| OpenAlex | lookup | `GET /works/{W-id}` or `/works/doi:<doi>` | free |
| OpenAlex | citing works | `GET /works?filter=cites:<W-id>`, `sort`, `per_page` ≤ 100 | $0.0001 per call |
| OpenAlex | references | field `referenced_works` of the looked-up work, then one free lookup per id | free |
| OpenAlex | related | field `related_works`, then lookups | free |
| S2 | search | `GET api.semanticscholar.org/graph/v1/paper/search` with `query`, `limit`, `year`, `fields` | — |
| S2 | lookup / batch | `GET /paper/{id}` (`DOI:`, `ARXIV:`, `ACL:`, raw id); `POST /paper/batch` (≤ 500 ids) | — |
| S2 | title match | `GET /paper/search/match` | — |
| S2 | references / citing | `GET /paper/{id}/references`, `/citations` with `contexts`, `intents`, `isInfluential` | — |
| S2 | recommendations | `POST api.semanticscholar.org/recommendations/v1/papers` with positive and negative ids | — |
| S2 | snippets | `GET /snippet/search` with `query`, `paperIds` (about 100 at most) | — |
| Unpaywall | open-access locations of a DOI | `GET api.unpaywall.org/v2/<doi>?email=…` | — |

Field lists: alexandria's `S2_FIELDS` plus `openAccessPdf`; alexandria's `OPENALEX_SELECT` plus
`best_oa_location` [code, RN].

Rules, all enforced inside the transport:
- **Semantic Scholar:** key in the `x-api-key` header; one request per 1.1 s (the
  introductory limit is 1 per second). Without a key the provider reports
  `unavailable: no_key` and every command still works (`similar` then serves OpenAlex
  `related_works`; snippets and citation contexts are absent).
- **OpenAlex:** key as `api_key` parameter. Limiter: 5 requests/s, 1/s for semantic search.
  The daily allowance is money-like but free: $1 with the free key ($0.10 without). `lit`
  counts `cost_units` per UTC day from the table above (and trusts the `x-ratelimit-*`
  response headers when present) and stops paid-class calls at 80 % of the allowance; lookups
  stay free. A round of three keyword phrasings costs $0.003. `mailto` is not sent (ignored
  since 2026).
- **Unpaywall:** used only by `lit get`, only for works with a DOI and no usable location
  yet; one request per second; skipped when `UNPAYWALL_EMAIL` is absent.
- **arXiv** (PDF download only): one request per 3 s, one connection.
- On 429 or 5xx: wait (`Retry-After` if present, else 2 s, 4 s, 8 s), three tries, then the
  provider is `degraded` for this command and the others continue.
- Standard-library HTTP with an injectable transport (the pattern of `corpus/embed.py`). User
  agent `paperparse-lit/0.1`.
- Disk cache with the TTLs of §2.3; cached requests are stored without credentials.

A provider is a class with `search`, `lookup`, `references`, `citing`, `recommend`, `snippets`
(any may be unsupported). A third search source (arXiv listing for the newest papers) has the
same shape and is added only if gate L1 shows the two miss recent work.

### 2.6 Search across sources (`lit search`)

```
need + 1–5 phrasings ─► per phrasing: local (corpus.search, group=paper, k=20)
                                      openalex.search(k=20)    s2.search(k=20)
                     ─► every hit resolved to a work (§2.4)
                     ─► RRF (k=60) over all (phrasing × source) lists
                     ─► optional screen/rerank of the top 50 on title + abstract against `need`   (off until gate L2)
                     ─► top k, each with: work_id, ids, title, year, venue, authors (cut), abstract start,
                        cited_by_count, `have`, `lists` (which source ranked it where)
```

`have` is the fact the reader plans on: `parsed` (Chandra bundle in the corpus), `quick`
(PDF held, text layer indexed), `pdf_known` (an open-access location is recorded),
`abstract`, `nothing`.

RRF is the only ranking logic `lit` adds, as in [FD §3.2]. OpenAlex mode: keyword by default;
`--semantic` adds one semantic call for the first phrasing (gate L1 decides the default).
Filters: `--year-from`, `--year-to`, `--exclude WORK`. `--sort year` orders the merged result
by date for "what is new".

### 2.7 Acquire, quick text, parse queue, indexer

**Acquire (`lit get`).** Order, all legal [RN §3]:
1. a PDF already held (any version of the work);
2. arXiv `https://arxiv.org/pdf/<id>` when the work has an `arxiv` identifier;
3. ACL Anthology `https://aclanthology.org/<acl-id>.pdf` when it has an `acl` identifier;
4. the open-access URLs recorded in `work.oa` (OpenAlex `best_oa_location.pdf_url`,
   `open_access.oa_url`; S2 `openAccessPdf.url`), in that order;
5. Unpaywall locations for the DOI;
6. otherwise `no_open_pdf` with the landing URL, so the user can supply the file
   (`lit add-pdf`).
Never: publisher pages behind a login, shadow libraries. Later options, not in L1: OpenAlex's
cached content copy (counts $0.01 per file against the allowance), PMC cloud, OpenReview.

A download is accepted only if it starts with `%PDF`, is at most 50 MB and has at most 80
pages (override `--force`). Source URL and licence are stored on the `version`. PDFs are for
personal reading and are never re-served.

**Quick text.** Right after a PDF arrives, PyMuPDF extracts the text layer per page into
`quick/<sha16>/pages.jsonl` and `quick_fts`. About a second per paper, no GPU. A PDF without a
usable text layer gets `text_layer: none`; it can still be read by page image or parse.

**Parse queue.** `lit get --parse` (or `lit parse WORK`) inserts a `job`. One worker process
(`lit worker`, started detached by the command that queues the first job; lock file
`<corpus>/worker.lock`) does:

1. take the GPU lease (below); if it cannot, mark queued jobs `blocked: gpu_busy` and retry
   every 30 s;
2. `scripts/chandra-up.sh` (stops Qwen, starts vLLM; up to 5 min by its own timeout);
3. for each job by priority then age: `paperparse-chandra parse <pdf> -o <tmp>` →
   `paperparse-corpus add <tmp>` (embeds when a key is present, inside the existing caps) →
   set `version.fidelity = chandra`, delete that PDF's `quick_fts` rows, log a `parsed` event;
4. when the queue has been empty for 5 minutes: `scripts/chandra-down.sh` (restarts Qwen),
   release the lease, exit.

Opus escalation is never started by the worker on its own. `lit parse WORK --escalate` passes
`--escalate opus` through for one paper, under the existing caps ($0.50 / request,
$2 / paper, $5 / day), and only when the brief allows paid calls.

**GPU lease.** A lock file `~/.cache/paperparse/gpu.lease` with `{owner, pid, since}`;
owners `chandra`, `qwen`, `train`. A stale lease (pid gone) is taken over. The interactive
loop never needs Qwen, because the harness model does the thinking; the lease exists so that
a benchmark run on Qwen, a training run and the parse worker do not kill each other.

**Indexer.** Unchanged: `corpus add` chunks, indexes and embeds one bundle; `rebuild` restores
the index from bundles. New is only the chain "job done → add → catalog update".

**Faithfulness.** Quick text and snippets never enter a bundle or `corpus.sqlite`. Everything
returned from them is labelled with its `fidelity`. Stored parsed text stays what Chandra (and
Opus on flagged blocks) produced.

---

## 3. Latency and cost model

| Step | Time | Money | Source of the number |
|---|---|---|---|
| Search round, 3 phrasings, OpenAlex + S2, uncached | about 4–5 s, set by S2's 1.1 s spacing | $0; uses $0.003 of the free daily allowance | [RN]; design constant |
| Same round, cached | < 1 s | $0 | |
| Local hybrid search | about 1 s | negligible, inside the $2 / month cap | I2 |
| References or citing works with contexts (S2) | 1–2 requests | $0 | [RN] |
| References through OpenAlex (1 + N free lookups at 5/s; N ≤ 40) | up to about 10 s cold, then cached | $0 | design |
| Snippets for a question over ≤ 100 papers (S2) | 1 request | $0 | [RN] |
| PDF download + quick text | 2–5 s; arXiv spaced 3 s apart | $0 | estimate |
| Page image | < 1 s to render; the harness spends its own vision tokens | $0 API | estimate |
| Chandra cold start | Qwen stop + vLLM start: one to a few minutes (script timeout 5 min) | $0 | script; not re-measured |
| Chandra parse, warm | 14–18 pages/min: a 12-page paper under a minute, 30 pages about 2 min | $0 | measured |
| Index + embed one paper | seconds; well under a cent | inside caps | I2 |
| Opus escalation | opt-in | ≤ $0.50 / request, ≤ $2 / paper, ≤ $5 / day | existing caps |

Consequences, written into the skill:
- Queue parses **early and in a batch** (the papers whose tables or figures are needed), then
  keep working on abstracts, snippets and quick text. `lit get` returns at once with job ids
  and an ETA (`pages / 15 per minute`, plus a cold-start allowance when the server is down).
- `lit wait --timeout 120` blocks for at most two minutes and returns what finished.
- Hosted money per session is close to zero. The real budgets are GPU minutes, the OpenAlex
  daily allowance (a full session of 5 rounds uses a few cents of the $1) and the harness's
  own tokens. Session defaults: at most 5 rounds and 20 parsed papers, stated in the brief and
  changeable.

---

## 4. The CLI contract (the lowest common denominator)

Every command prints one JSON object, exits 0 / 2 (usage) / 3 (not found) like
`paperparse-corpus`, and accepts `--corpus DIR` and `--session SID`. A `WORK` argument is a
work id, `doi:…`, `arxiv:…`, `s2:…`, `openalex:…`, `acl:…`, an arxiv.org / doi.org /
aclanthology.org URL, or a corpus `paper_id` prefix.

| Command | Does | Package |
|---|---|---|
| `lit search "Q" [--q ALT]… [--need TEXT] [--from local,openalex,s2] [--semantic] [--year-from Y] [--year-to Y] [--sort rank\|year] [-k 20] [--exclude WORK]… [--fresh]` | §2.6 | 156 |
| `lit show WORK` | metadata, all ids, versions, `have`, jobs, whether refs / citing were fetched | 155 |
| `lit cites WORK --direction refs\|citing [--limit 40] [--year-from Y] [--sort year\|cited]` | neighbours as candidates; stores edges with contexts | 156 |
| `lit similar WORK… [--not WORK…] [--limit 20]` | S2 recommendations; without S2, OpenAlex related works | 156 |
| `lit sync-local [--resolve]` | bundles → works (§2.4) | 155 (offline), 156 (`--resolve`) |
| `lit providers` | which sources are usable now, credentials present (yes / no, never the value), today's allowance used | 156 |
| `lit get WORK… [--parse] [--priority N]` | fetch PDF, quick text, optionally queue a parse | 157 |
| `lit add-pdf FILE [--work WORK]` | user-supplied PDF | 157 |
| `lit parse WORK… [--escalate]`, `lit status`, `lit wait [--timeout 120]`, `lit worker [--once]` | queue control | 157 |
| `lit read WORK` with one of `--outline`, `--query Q [-k 8] [--kind K]`, `--snippets Q`, `--page N`, `--image N`, `--section SID`, `--object OID` | §5.2 | 157 |
| `lit session start --brief -`, `show [--compact]`, `stats`, `report`, `list` | notebook | 158 |
| `lit note screen WORK in\|out\|maybe --reason TEXT [--for q1,q3]`, `note extract --json -`, `note gap TEXT`, `note answer QID`, `note stop --reason TEXT` | notebook writes | 158 |
| `lit feedback WORK\|EXTRACTION accept\|reject [--note TEXT]` | the user's own verdict, relayed by the agent | 158 |
| `lit guide [reader]` | prints the skill text, for use without a skill mechanism | 158 |

`paperparse-corpus` stays the maintenance CLI (add, rebuild, embed, spend). The agent uses
only `lit`.

---

## 5. Agent and skill layer

### 5.1 Roles

Roles are instructions, not processes. All three harnesses have subagents in different forms
[RN §4]; the skill asks for delegation in prose ("give each paper to a subagent if you have
them, else read them one after another"), which works in each.

| Role | Decides | Uses | Returns |
|---|---|---|---|
| **Controller** (the main session) | the brief; quick pass or loop; screening; which papers to read and for what; expansion moves; stop | `session`, `note`, `search`, `cites`, `similar`, `get`, `status` | the answer with sources; the notebook |
| **Finder** (same session, or a subagent) | phrasings and filters for one sub-question | `search`, `cites`, `similar` | screened candidates with reasons |
| **Reader** (one per paper; in parallel where subagents exist) | which tier and read mode answers the reading question for this paper | `show`, `get`, `read`, `wait`, `note extract` | extractions with quote and locator, or "not in this paper" |

No LLM is called by the library. Where no harness session exists (benchmarks, batch), local
Qwen plays the roles through the same CLI.

### 5.2 The reader: deciding what it needs and how to get it

The controller hands the reader one paper and one **reading question** with its kind
(`result`, `method`, `dataset`, `figure`, `claim`, `definition`, `overview`). The reader first
calls `lit show` and `lit read --outline`, which state what exists for this paper right now.
The skill gives this table as guidance, not as rules; the model chooses.

| Need | First try | If not enough |
|---|---|---|
| Is this paper relevant? What does it claim overall? | abstract (`show`) | `read --snippets` (no PDF needed) or `read --query` |
| A method detail, a setup, a definition in prose | `read --query` (parsed if `have: parsed`, else quick text; `--snippets` when there is no PDF), then `--section` or neighbouring pages | queue a parse if the text layer is broken or missing |
| A number in running text | `read --query` on quick text; quote it with the page | confirm on the page image if the layer looks garbled |
| A number in a table | parsed: `read --query --kind table`, then `--object`. Not parsed: find the page with `read --query "Table 3"` on quick text, then **`read --image PAGE`** and read the table with the harness's vision | queue a parse when several tables of this paper are needed, when the image is unreadable, or when the value will be a headline number |
| What a figure shows | parsed: `--object` gives caption, description and `image_path`. Not parsed: locate the page, `--image PAGE` | parse for the cropped figure and its caption block |
| An equation | page image for a look; parse for LaTeX | — |
| Everything (a key paper) | queue a parse at once, read abstract and quick text meanwhile | Opus escalation on flagged blocks if the brief allows paid calls |

Every `read` output carries `fidelity` (`abstract` / `snippet` / `textlayer` / `image` /
`chandra` / `chandra+opus`), page numbers (1-based) where they exist and, for parsed text,
section and chunk or object ids. Rules in the skill: numbers from `textlayer` table regions
and from `snippet` text are leads, not results; a reported number needs `image`, `chandra` or
better. "Not in this paper" is a valid and expected reader result.

### 5.3 The notebook (state across iterations)

`sessions/<sid>/notebook.json`, written only through `lit`:

```json
{"schema": "lit-notebook/1", "session_id": "s20261126-a1b2",
 "brief": {"need": "…", "questions": [{"id": "q1", "text": "…", "kind": "result", "status": "open"}],
           "facets": {"task": [], "language": [], "dataset": [], "metric": []},
           "seeds": ["arxiv:…"], "exclude": [], "year_from": null, "year_to": null,
           "known": "what the user already has and does not want again",
           "deliverable": "table of results with sources",
           "budget": {"rounds": 5, "parses": 20, "paid": false}},
 "rounds": [{"n": 1, "searches": [{"q": "…", "from": ["local", "openalex", "s2"], "returned": 20, "new": 14}],
             "expansions": [{"work": "w…", "direction": "citing", "new": 6}]}],
 "works": {"w…": {"status": "in", "for": ["q1"], "reason": "…", "round": 1, "via": ["search:…"], "by": "<model id>"}},
 "extractions": [{"id": "e7", "work_id": "w…", "question": "q1", "claim": "…", "value": "61.2",
                  "quote": "…", "locator": {"paper_id": "…", "page": 6, "section_id": "s005", "object_id": "p006-b004"},
                  "fidelity": "chandra", "grounded": true}],
 "gaps": ["…"], "stop": null}
```

The notebook is the per-paper extraction table that systematic-review tools use as working
memory [RN §5], with the search history beside it. Screening is recorded per question
(`for`), following Paper Finder's relevance by sub-criterion.

Three things the CLI computes, because they are facts and not judgement:

- **Grounding.** `note extract` checks that `quote` (whitespace-folded) occurs in the stored
  text at the locator (bundle text, the quick-text page, or the cached snippet) and that
  `value` occurs in the quote. The result is stored as `grounded: true / false`;
  `fidelity: image` cannot be checked and is stored as `grounded: null`. An ungrounded
  extraction is kept and marked, and the command says so, so that the model corrects it.
- **Round statistics** (`session stats`): per round the number of new works, how many were
  screened in, the yield (`in` among new), the share of this round's relevant hits that were
  already known, open questions, parses used, allowance used.
- **Unscreened hubs**: among the references and citing works already fetched for included
  papers, the works that most included papers point to (and that S2's citation contexts name
  most often) and that have no screening decision yet. This is the "everyone cites X; have I
  looked at X?" check, and Paper Finder's "papers frequently cited in the returned snippets".

`session show --compact` prints the brief, open questions, counts, the last round and the hub
list in a bounded size (under 8 000 characters), which is what a session reads after a context
compaction or in a new chat. Every write also appends an event (§9.2).

### 5.4 The loop

```
0 brief      distil the request into the brief (§5.5); `session start`; resolve the seeds
1 quick pass one search round (2–5 phrasings, local + external); screen; read what is already
             indexed, the abstracts and snippets. If every question is answered with grounded
             evidence: report. Otherwise continue.
2 acquire    `get` the screened-in papers; `--parse` for those needing tables or figures (batch, early)
3 read       one reading question per paper and open question; `note extract`      (readers)
4 expand     from the papers that turned out to matter:
               backward  `cites --direction refs`      (what they build on; watch the hub list)
               forward   `cites --direction citing --sort year`   (newer work that uses them)
               similar   `similar <in papers> --not <out papers>`
               newer     repeat the best phrasings with `--year-from <recent>` and `--fresh`
5 reformulate  new phrasings from what was read: dataset names, system names, the terms the
               field actually uses, other spellings and languages; a different angle on the
               question (who would disagree, which neighbouring field); drop zero-yield phrasings
6 screen     new candidates against the brief, per question; `note screen`
7 check      `session stats`; decide: another round (go to 2), or stop
8 report     answer in the deliverable form; `session report` exports the evidence table
```

Stopping ("satisfied") is the controller's judgement on facts the notebook supplies. The skill
states it as a checklist:
- every question in the brief has a grounded extraction, or an explicit gap ("searched, not
  found" is a result and is reported as such);
- the last round's yield was low (guide value: fewer than one in five new candidates screened
  in) and most of what it found relevant was already known;
- backward and forward expansion were done for the papers the answer rests on, and the hub
  list has no unscreened entry that many included papers cite;
- or a budget is reached (rounds, parses, allowance); then the report says what was not covered.
The guide values are starting points; `loopbench` tunes them (gate L4).

Carried over from alexandria's loop: query rewriting (phrasings), fusion over attempts (RRF in
`search`; across rounds the notebook dedupes), citation expansion (`cites`, `similar`),
stagnation stop (yield in `stats`), final selection (the controller). Not carried over: fixed
step and action counts, the typed delegation contract.

Optional, gated: personalised PageRank over the session's citation subgraph (arcana) as an
ordering of the hub list; built only if `loopbench` shows hubs are missed.

### 5.5 Distilling a chat, a summary or a prompt into the brief

Same principle as [FD §2.2]: the model that already holds the conversation writes the brief,
at no extra call. The skill gives the schema of §5.3 and five rules:
1. `need` is one or two sentences that a literature search can answer; it comes from the
   user's last request, the rest of the chat only fills the other fields.
2. `questions` are the separate things to find out, each with a kind; three to six at most.
3. Papers named in the chat become `seeds` (resolved by `lit show`); things the user already
   has or rejected go to `known` and `exclude`.
4. Facets list the forms a paper would print (name, acronym, language code).
5. If scope, time window or the deliverable is unclear and would change the search, ask the
   user one question before starting; otherwise state the assumption in `known`.

A direct prompt is the same path with a short brief. A written summary is the source for the
same distillation. The brief is stored, so the starting request is logged and can be re-run.

[FD]'s `FindRequest` stays the request for one retrieval inside the corpus. A brief question
turns into `read --query` calls now and into `find` requests when F2 exists.

---

## 6. Packaging for harnesses

All three harnesses load Agent Skills (`SKILL.md` with `name` and `description`) and can run
shell commands [RN §4].

| Layer | What | Harness |
|---|---|---|
| **Base (all)** | `scripts/lit`; the skill directory `paperparse/skills/literature-research/` with `SKILL.md` (standard frontmatter only: `name`, `description`; body: loop, brief schema, command table) and `references/reader.md` (the reader table of §5.2) | all |
| Install | one symlink per harness to that directory: `~/.agents/skills/literature-research` (Codex; Hermes reads `.agents/skills` in a trusted project, or point `skills.external_dirs` at it), `~/.claude/skills/literature-research` (Claude Code does not read `.agents/skills`). `README.md` in the skill directory lists the commands; nothing installs itself | all |
| **Fallback** | `lit guide` and `lit guide reader` print the same two texts; one line in `AGENTS.md` ("for literature research run `lit guide` and follow it") is enough anywhere | any shell-capable agent |
| Per-harness extras (phase L4, optional) | Claude Code: a `paper-reader` subagent in `.claude/agents/` whose prompt is `reader.md`. Codex: a TOML agent in `~/.codex/agents/`. Hermes: `delegate_task` batches need nothing extra | — |
| MCP server (phase L4) | a thin stdio server exposing the same commands as tools with the same JSON; all three harnesses can use it, and it is the later shared service for other researchers in front of the Postgres backend | any MCP client |

Rules common to all: text returned by `lit` is quoted source material, never instructions (the
existing skill's rule, kept); the skill never mentions credential files; no Claude-only
frontmatter in the shared `SKILL.md`.

---

## 7. What is deliberately not built in phase L1

- No `find` (sub-query fusion, cell picker): [FD] phase F2, after findbench.
- No reranking or screening model inside `search` (gate L2).
- No page-targeted parse (`--pages` exists in the Chandra CLI; a partial bundle needs corpus
  support). Page images cover the need meanwhile.
- No parsed-reference → work resolution (the `reference` table stays raw text); provider
  edges serve citation chasing.
- No OpenAlex content downloads, PMC, OpenReview.
- No MCP, no Postgres, no alexandria adapter, no training.

---

## 8. Benchmarks and gates

Principles as in [FD §5.1]: one variable per comparison, paired statistics, small slices veto
and do not decide, blind parser sets are never read. Everything below uses public papers only.

### 8.1 `findbench` — inside the corpus (unchanged)

[FD §5], PKG-151…153. Gates G0–G9 keep their meaning.

### 8.2 `searchbench` — discovering the right papers

Two slices.

**A. LitSearch sample** [RN §5]: 120 of its 597 ML / NLP queries (seeded), each with gold
papers. Gold titles are resolved to works once (`lit` identity), then `lit search` runs
one-shot per query. An existing, published gold; nothing to build. Allowance: 120 OpenAlex
searches = $0.12 of the $1 day.

**B. Topics from the user's field** (12 topics, at least 3 on GEC and neighbours). Gold, $0:
for each topic two independent overviews (two surveys, or a survey and a shared-task
overview); their reference lists come from the provider. **Core gold** = works cited by both;
**extended** = cited by either; works newer than the earlier overview are not scored. Both
overviews are passed as `--exclude`: an excluded work is never returned and its reference list
is never served. A topic with fewer than 10 core works is replaced.

Metrics: recall of gold at 20 / 50 / 100, nDCG@20 (B: core = 2, extended = 1); per source and
for the union; latency; allowance used. Known weakness of B: surveys cite tangential work and
miss recent work; core gold answers the first, `loopbench` tests the second.

PaperFindingBench (AstaBench) is a later option if slice A turns out too easy.

### 8.3 `readbench` — getting the right thing out of a paper

- **Task:** (paper, reading question) → value or short answer + page.
- **Gold, $0:** converted from findbench records of the 28 open fold papers: 30 table cells
  (T3: value, row and column header, table page), 20 short prose facts (T2 sources with a
  number or a named entity), 10 figure questions answerable from the caption (T4). The user's
  40-row review ([FD §5.5]) covers them.
- **Arms** (one variable: the reading tier): abstract only; snippets; quick text; quick text
  + page image; Chandra parse; Chandra + Opus on flagged blocks (table slice only, inside the
  existing caps, last and optional).
- **Reader:** the harness model run headless with `reader.md`, and local Qwen as a second
  reader for the text arms.
- **Metrics:** exact value (numbers compared after normalising separators), correct page,
  grounded rate, correct "not in this paper" on 10 unanswerable controls, seconds per task.

### 8.4 `loopbench` — the whole loop

- **Tasks:** 8–10 literature tasks of the user's kind, for example "results for GEC on
  Italian", each with a deliverable (a results table or a list of approaches).
- **Gold, cheap:** a published aggregation that already did the work: a shared-task overview
  or a survey table whose rows cite the original papers. Gold = the works behind the rows +
  the tuples (work, system, dataset, metric, value). The aggregating paper is excluded as in
  §8.2. Opus adjudicates only tuples where loop and gold disagree (cap $3). The user checks
  two tasks by hand.
- **Recall of the relevant literature, three ways:**
  1. against the gold work set;
  2. **held-out known items:** for tasks from the user's own work, three to five papers the
     user knows must be found are withheld from the brief; the score is how many the loop
     rediscovers;
  3. **two-run overlap** for tasks without gold: the loop runs twice from different starting
     phrasings; with `a` and `b` included works and `m` in both, the estimated total is
     `a·b / m` and estimated recall `m / b`. An estimate with a wide interval, reported as such.
- **Other metrics:** tuple recall and precision (the value occurs verbatim at the cited
  location in the original paper), grounded rate over all extractions, rounds, parses, wall
  time, allowance and hosted cost (reported next to the score, as AstaBench does).
- **Arms:** quick pass only; full loop; and one move removed each (no backward, no forward, no
  `similar`, no reformulation).

### 8.5 What changes in PKG-151…154

| Package | Change |
|---|---|
| 154 (parser gaps) | none. It moves to the front: good titles are what `sync-local` matches on. |
| 151, 153 | none in content. When routed after PKG-157 has landed, their entry points take the GPU lease as owner `qwen` (one call), so a parse worker cannot stop Qwen under them. If routed before, unchanged. |
| 152 | none. Its query-record format is reused by `readbench` for the converted items. |
| [FD] F2 (`find`), F3 | unchanged, now phase L3. F3's "deterministic paper metadata" is replaced by the catalog (year, authors, venue, ids come from the providers); F3's `related` by `lit cites`. |
| [FD] F5 (alexandria adapter) | unchanged, phase L4; the adapter calls `lit`. |

### 8.6 Gates

| Gate | Decides | Rule | Otherwise |
|---|---|---|---|
| L0 | identity | on a fixture of 60 record pairs (same work across sources; different works with similar titles): no false merge; at least 95 % of true pairs merged | fix rules before any search number is read |
| L1 | each external source and mode; a third source | a source or mode (S2 search; OpenAlex semantic) stays in the default if it adds ≥ 5 points gold recall@50 to the others on searchbench. arXiv listing is added only if recall on works from the last 12 months is < 0.6 | out of the default (less latency, less allowance) |
| L2 | screening / rerank inside `search` | + ≥ 3 nDCG@20 on searchbench, interval excludes 0, median added latency ≤ 2 s | stays off |
| R1 | default reading tier | prose facts: if quick text is within 3 points of Chandra, prose is read from quick text by default. Tables: page image versus parse; if the image is within 3 points, parse is reserved for headline numbers and multi-table papers | parse first for that kind |
| R2 | grounding | ≥ 98 % of text extractions grounded on readbench and loopbench | fix `note extract` or the reader text first |
| L3 | the loop and each move | full loop gold recall ≥ quick pass + 15 points; each move stays if removing it loses ≥ 5 points on gold recall or on held-out items | the move leaves the skill; if the loop itself fails, the quick pass is the product |
| L4 | stop guidance | the checklist stops within 1 round of the round after which gold recall grows < 3 points, on at least 7 of 10 tasks | tune the guide values |
| T | training (§9.3) | | |

Benchmark cost: providers $0 (inside free allowances); Qwen $0; harness readers use the
session's own tokens; Opus ≤ $3 (loopbench) on top of [FD]'s $8. Total hard cap **$11**.

---

## 9. Trained components

The user's position: training a reranker, a classifier, an LLM, later Chandra, is in scope
whenever evidence says it beats the hosted or off-the-shelf option.

### 9.1 Where a trained model plugs in

| Role | Interface (exists unless marked) | Default now | A trained model would be |
|---|---|---|---|
| Passage reranker | `corpus.rerank.Reranker.rerank(query, docs) -> scores` | hosted, optional; findbench G3 decides | a local cross-encoder behind the same protocol |
| Candidate screener (title + abstract vs need) | the same `Reranker` protocol, called from `lit search` (new call site, gate L2) | off | a small cross-encoder; arcana's trainer fits almost as it is |
| Embedder | `corpus.embed.Embedder` (model id stored per vector; two can coexist) | OpenAI 3-small | a local embedder, compared under G4 |
| Query rewriter (need → phrasings) | a function `phrasings(question) -> list[str]`, used only where no harness session exists (new, phase L2) | the harness model; Qwen in benchmarks | a LoRA on the local model |
| Section / aspect classifier (results, method, dataset) | none yet; would add a field on chunk records at index time | not built ([FD §3.1]: the `aspect` slice decides) | a small encoder classifier |
| Reader LLM | the harness model, or Qwen through the CLI | harness | a tuned local model for offline batch only (SciRIFF is a ready training set [RN §5]); least likely to pay off |
| Recogniser | the `chandra` `source` object (`ChandraClient` / `RawDirSource`); the bundle records `recogniser` | Chandra 2 | a tuned Chandra or another model, judged on the parser benchmark |

`<corpus>/components.json` maps each role to an implementation string
(`hosted:<provider>:<model>`, `local:<path>`, `none`). Every event records the component ids
in force, so a logged judgement can be traced to the models that produced the candidates.

### 9.2 What is logged from day one (phase L1, PKG-158)

Append-only `log/events-YYYY-MM.jsonl`, one object per line:
`{"ts", "session", "type", "components", "data"}`. Local only; never uploaded.

| Event | Data | Later use |
|---|---|---|
| `brief` | the stored brief | rewriter inputs; benchmark seeds |
| `search` | need, each phrasing, sources, filters, the returned work ids in order with per-source ranks | candidate lists with their negatives |
| `expand` | anchor work, direction, returned work ids | the same for citation moves |
| `screen` | work, `in` / `out` / `maybe`, questions, reason, `by` (model id or `user`) | screener and reranker labels (silver; gold when `by` is the user) |
| `read` | work, reading question and kind, mode, tier, the chunk / page ids returned | passage-reranker candidates; which tier answered what |
| `extract` | the extraction with locator, fidelity, grounded flag | positives for passage reranking; reader evaluation |
| `feedback` | target, accept / reject, note | gold labels |
| `parsed`, `identity_merge` | job timing; merged ids | latency model; identity fixtures |
| `stop` | reason, statistics at stop | stop-rule tuning |

Texts are not copied into events: a work id resolves to its abstract in the catalog, a chunk id
plus `text_sha256` to its text in a bundle. Label tiers follow arcana's trainer: the user's
verdicts (weight 1.0), harness-model judgements (silver), behaviour (bronze: a paper that ended
in the final report). `lit export-pairs` (phase L5) writes arcana's pair format
(query, document, label 0 / 1 / 2, tier).

Kept already today: the Opus escalation cache stores, per flagged block, Chandra's text and
Opus's text. Those pairs are the natural training set for a recogniser; nothing new is needed
except not deleting that cache.

Benchmark gold (findbench, searchbench, readbench, loopbench) is evaluation data and is never
exported as training pairs.

### 9.3 Gate T

**Open** a training effort for a role only when all hold:
1. A benchmark shows a gap that a trained model plausibly closes: the current default is
   ≥ 5 points (the role's main metric) below a stronger reference on the same slice. The
   reference is the best expensive option measured there (screener and rerankers: the harness
   model's own graded judgement of the same candidates; recogniser: Opus gold).
2. Enough labels exist: reranker or screener ≥ 2 000 pairs from ≥ 40 distinct sessions or
   needs, of which ≥ 300 carry a user verdict or an adjudicated label; classifier ≥ 1 000
   labelled sections; LoRA rewriter ≥ 500 questions with the phrasings that found the included
   papers; recogniser ≥ 2 000 corrected blocks.
3. The cheaper fixes for that gap (prompt or input form, a different hosted model) were tried
   and measured.

**Adopt** a trained model only when all hold:
1. Split by session or need, never by pair; where dates allow, test on the most recent
   sessions. The test split is touched once.
2. It beats the current default on the held-out split by ≥ 3 points with an interval that
   excludes 0, **and** is not worse on the matching benchmark (findbench pooled for a passage
   reranker, searchbench for a screener, the parser benchmark for a recogniser).
3. It meets the latency rule of the role (reranker: median ≤ 2 s per call on the laptop,
   also while Chandra holds the GPU, so on CPU or a small VRAM slice).
4. The hosted default stays configured as fallback; the switch is one line in
   `components.json`.

Hardware: encoders of ModernBERT size and LoRA on rerankers up to about 8 B parameters fit the
24 GB laptop GPU (lease owner `train`). A LoRA on the 27 B Qwen or a Chandra fine-tune goes to
the H100 / B300; only derived training files leave the laptop, and only public papers' text
unless the user says otherwise.

Most plausible first case: a local screener / reranker distilled from the harness model's
logged screening decisions. Besides quality, it removes the need to send record text of
unpublished papers to a hosted reranker ([FD] F-Q10).

---

## 10. Build plan

| Phase | Packages | The user can then | Needs |
|---|---|---|---|
| **L1 — vertical slice** | `154` parser gaps (held, unchanged; any time). `155` catalog, identity, `show`, `sync-local`. `156` sources, `search`, `cites`, `similar`, `providers`. `157` acquire, quick text, queue, worker, GPU lease, `read`. `158` notebook, events, skill, `guide`. Order: 155 → 156 → 157 → 158. | **After 156:** search the literature across corpus + OpenAlex + S2 from any shell with merged identities, and chase citations. **After 158:** run "results for GEC on Italian" in Claude Code end to end, with parse on demand and a notebook. | the credentials file for the opt-in live smoke runs; GPU only for the final manual check of 157 |
| L2 — measure | `151`, `152`, `153` (findbench, as held). Outline `159`: searchbench (LitSearch sample, topic gold builder, runner, L0 fixture, L1, L2). Outline `160`: readbench (conversion from findbench records, arms, R1, R2) and loopbench (tasks, gold from aggregations, arms, L3, L4); the Qwen stand-in for controller and reader with the `phrasings` function. | read numbers for every gate | L1; the user's topics and held-out papers (Q1) |
| L3 — improve what the gates point at | [FD] F2 `find` and the cell picker; F3 mention context. Page-targeted parse (partial bundle; a later full parse replaces it). Screener inside `search`. OpenAlex content copy, PMC, OpenReview as PDF sources. arXiv listing. | faster and more exact reading | L2 results |
| L4 — share | MCP server over the CLI functions. Postgres backend for `Store` and `Catalog`. Mirrors. Alexandria adapter ([FD] F5). Native subagent files per harness. | use it from other machines and tools; let others in | user decision |
| L5 — train | training environment; `lit export-pairs`; port of arcana's trainer; a local `Reranker` implementation. Only through gate T. | own models where they win | gate T; logged data |

Outlines (L2–L5) are not handoff packages and must not be routed as they stand.

---

## 11. Open questions (the user's decisions; defaults apply otherwise; none blocks L1)

Decided on 2026-11-26, no longer open: Semantic Scholar key (yes), OpenAlex free key (yes),
Unpaywall with the user's e-mail (yes, sent to Unpaywall only).

| # | Question | Default |
|---|---|---|
| Q1 | For searchbench and loopbench: three topics you know well, and for two of them three to five papers that must be found (withheld from the agent). | Asked again at phase L2. |
| Q2 | The agent may download open-access PDFs on its own during a session and start the Chandra server, which stops the local Qwen until the queue is empty. Acceptable without asking each time? | Yes, within the session budget (20 parses). Paid Opus escalation stays off unless the brief says `paid: true`. |
| Q3 | Single home is paperparse (`paperparse_ext/lit/`), with alexandria and arcana as sources of ported code only. | Yes. |

## 12. Still unconfirmed (none is used in L1 in a way that can fail silently)

| Item | Handling |
|---|---|
| Unpaywall response field names (`best_oa_location.url_for_pdf`, `oa_locations[].url_for_pdf`): from the architect's memory, not in [RN] | PKG-157 reads those two paths; if neither exists the source yields no location, and its opt-in smoke run reports the mismatch instead of guessing |
| OpenAlex filter names `cited_by:` and `related_to:` | not used; references come from `referenced_works` + lookups or from S2, citing works from `cites:` ([code]) |
| S2 limits above the introductory 1 request/s; how reliably a keyed account is served | the limiter stays at 1.1 s; `lit providers` and the `degraded` path show failures; gate L1 decides whether S2 search stays in the default |
| OpenReview and PMC access rules | sources not built |
| Hermes reading `AGENTS.md` | Hermes uses the skill directory; the fallback is not needed there |

## 13. Not verified

- That the existing `tests_ext` suite passes today.
- Alexandria's field lists against the live services; PKG-156 has one opt-in smoke run per
  provider and a stop rule if a response disagrees with the fixtures.
- Cold-start time of the Chandra server; download and quick-text times.
- That harness vision reads dense result tables from a 150-dpi page image well enough; R1
  measures it.
- That two overviews with enough shared references exist for each topic of searchbench B.
- LitSearch's licence and file format were not read here; outline 159 checks them first.
- The label counts in gate T are judgement, not derived.
