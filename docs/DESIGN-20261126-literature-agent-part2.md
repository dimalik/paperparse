# paperparse — Design, part 2: bulk corpus, enrichment, what to expect

Date: 2026-11-26. Author: architect. Status: proposed. Nothing is built, routed, downloaded or
spent. Continues `DESIGN-20261126-literature-agent.md` (cited **[D1]**); section numbers go on
from its §13. Written as a second file because the architect has no edit tool; it can be
appended to [D1] as it stands.

Read for this part: [D1]; `RESEARCH-20261126-literature-agent.md` (**[RN]**);
`PKG-20261126-155…158`; `corpus/{bundle,db,spend,embed,vectors,cli}.py`, `chandra/{cli,output,
htmlmd}.py` (symbols and headers), `scripts/chandra-up.sh`, the old `src/paperparse/llm/prompts/
insights.py`, `.gitignore`, `DESIGN-20261124-publish-serve.md` (headings).

**Marking.** *[est.]* = the architect's estimate or memory, not measured and not in [RN].
Every [est.] number below is replaced by a measured one by a named step before it is relied on.
The only measured inputs are: Chandra 14–18 pages/min on the laptop (fp8), body CER about 1 %.

User decisions received (2026-11-26):
- [D1] Q2 = **yes**: `lit` may download open-access PDFs and start Chandra on its own.
- [D1] Q3 = **yes**: paperparse is the single home.
- New goals: (a) pre-download and parse a very large corpus first; (b) get more out of each
  paper: keywords, meta-knowledge, result facts, written by an LLM; (c) know what to expect.
- In progress now: PKG-154, PKG-155, PKG-152. Then 156 → 157 → 158.
- The repository is on GitHub (private). Data is not in git (§14.8).
- The Semantic Scholar key currently answers 429; the OpenAlex key is pending. Nothing packaged
  in this part needs either.

---

## 14. Bulk corpus ingest

### 14.1 Which corpus (the user's decision, question B1)

The exact numbers cost nothing: `paperparse-bulk plan` (PKG-161) counts papers per tier from the
Anthology metadata before any PDF is fetched. Until then:

| Tier | Content | Papers [est.] | Laptop, 24 h/day | Laptop, nights (12 h/day) |
|---|---|---|---|---|
| **T0** GEC and neighbours | Anthology papers whose title or abstract matches a GEC keyword rule; all BEA workshop volumes (2020+ ids); the CoNLL-2013 / 2014 and BEA-2019 shared-task volumes; the user's own seed list; later the citation closure of the seeds (one hop, references + citing; needs PKG-156) | 1 500–4 000 | 1–2 days | 2–4 days |
| **T1** main venues | ACL Anthology 2018–2026: ACL, EMNLP, NAACL, EACL, AACL, COLING, Findings, TACL, CL, CoNLL | 35 000–50 000 | 18–30 days | 5–8 weeks |
| **T2** rest of the Anthology | everything else from 2010 (workshops, LREC, SemEval, WMT, older main venues) | 50 000–65 000 | 4–6 weeks more | 2–3 months more |
| **T3** arXiv cs.CL | primary-category cs.CL from 2020 that is not already a parsed Anthology work | 60 000–100 000 | 6–10 weeks more | — (rent) |

**Recommended default: T0, then T1**, parsed in priority order (T0 first, then newest year
first). Reasons: the Anthology is the user's field, is CC BY 4.0 from 2016 on (CC BY-NC-SA 3.0
before) [RN §3], has clean metadata and one stable PDF URL per paper, and needs neither key.
GEC becomes searchable after about two days; the rest fills in behind it. T2 and T3 are decided
later with measured throughput and after the first use shows what is missed.

Throughput arithmetic (the only place the numbers come from):
`papers/day = pages/min × 1 440 / pages per paper`. With 14–18 pages/min (measured) and
12 pages per paper [est.; `plan` and the first fetched PDFs give the real mean]:
1 680–2 160 papers per 24 h.

| Corpus | Laptop 24 h/day | Laptop 12 h/day |
|---|---|---|
| 10 000 papers (120 000 pages) | 4.6–6 days | 9–12 days |
| 100 000 papers (1.2 M pages) | 46–60 days | 3–4 months |

**Renting instead** (all [est.], nothing measured on such a card):

| Card | Pages/min [est.] | Price/h [est.] | 100 000 papers | T0 + T1 (45 000) |
|---|---|---|---|---|
| H100 80 GB | 50–90 (3–5 × the laptop: more parallel sequences, no fp8 needed) | $2.50 (marketplace) to $3.95 (Modal, per [publish-serve research]) | 220–400 h = 9–17 days; **$550–1 600** | 100–180 h; $250–700 |
| B300 | 1.5–2.5 × the H100 | not checked; assume 1.5–2.5 × | about the same money, half the days | same |

The first rented hour measures pages/min, and the new serving profile must pass the existing
check on the 60 Opus-gold pages before a bulk run (the page-cache key already records the
serving profile, so outputs never mix). Decision B2.

### 14.2 Sources and download rules

| Source | Metadata | PDFs | Pace | Notes |
|---|---|---|---|---|
| ACL Anthology | the XML files of `github.com/acl-org/acl-anthology` (`data/xml/*.xml`), one tarball request | `https://aclanthology.org/<id>.pdf` | 1 request/s, one connection (no published limit [RN §3]; chosen to be polite) → 45 000 PDFs in about 13–15 h | the XML layout is from the architect's memory: PKG-161 has a one-file live probe and a stop rule |
| arXiv, single papers (seeds, citation closure) | from the catalog after PKG-156; before that an id list | `https://arxiv.org/pdf/<id>` | 1 request / 3 s, one connection, across all our processes (stamp file, §14.5) [RN §3] | right for hundreds to a few thousand papers |
| arXiv, whole category (T3 only) | OAI-PMH set `cs` on `export.arxiv.org` at the same pace [est.] | (a) requester-pays S3 `s3://arxiv/pdf/` [RN §3]: tar files by month with all categories mixed, so cs.CL means downloading everything and keeping a few per cent; 1–3 TB from 2020 at about $0.09/GB = $90–270 [est.], needs an AWS account. (b) the public Google Cloud copy behind the Kaggle arXiv dataset, per-paper objects, free [est., unconfirmed] | — | not packaged; outline 165 confirms (b) first, and S3 is used only with the user's yes (B1) |

Acceptance of a file is the rule of [D1 §2.7]: starts with `%PDF`, at most 50 MB, at most 80
pages (whole proceedings volumes and front matter are skipped). Never: publisher pages behind a
login, shadow libraries. Failure handling protects the host, not our throughput: after 5
failures in a row a host is paused for 15 minutes; after 3 pauses it is halted until a human
restarts the command.

### 14.3 Dedup

1. Source id (one item per Anthology id or arXiv id).
2. Strong identifiers across sources: same DOI or same arXiv id → the lower-priority item is
   `skipped: dup_of`.
3. File: the PDF's sha256 against `<corpus>/pdfs/` and against existing bundles
   (`papers/<sha256[:16]>`); a paper already parsed is marked `added` and never parsed again.
4. After PKG-155 (outline 165): every bulk item is upserted into the catalog through
   `resolve.upsert_record`, so the title + year + first-author rule of [D1 §2.4] applies. An
   arXiv preprint whose work already has a parsed published version is `skipped: have_version`
   (the Anthology version wins: camera-ready and CC BY). The catalog gets a `version` row per
   fetched or parsed item.

### 14.4 State

`<corpus>/bulk/bulk.sqlite` (schema `paperparse-bulk/1`, owned by `paperparse_ext/bulk/state.py`,
separate from `catalog.sqlite` so that it can be built now). One row per item:

```
known ──plan──► planned ──fetch──► fetched ──parse──► added
   │               │                  │
   └► skipped      └► skipped / failed └► parse_failed
```

Every transition is committed per item, so every command can be killed and run again.
PDFs go to `<corpus>/pdfs/<sha256>.pdf`, the place [D1 §2.1] already names.

### 14.5 Parse queue and the GPU

`paperparse-bulk parse` (PKG-162) is the long-running batch worker:

1. takes the GPU lease as `chandra`; if `qwen` or `train` holds it, it exits (or waits with
   `--wait`);
2. starts Chandra with `chandra-up.sh` if it is down (this stops Qwen) and remembers that it did;
3. per item, highest priority first: `paperparse-chandra parse` → `paperparse-corpus add
   --no-embed` → state `added`. Two papers are in flight by default (2 × 16 pages = the
   server's 32 sequences); the first run reports pages/min for 1, 2 and 3 in flight;
4. stops on `paperparse-bulk stop`, at `--until HH:MM`, after `--max-hours` / `--max-papers`,
   on low disk, or after 5 failed papers in a row; then runs `chandra-down.sh` (which restarts
   Qwen) only if it started the server, and releases the lease.

**One lease module for everything.** The lease of [D1 §2.7] is built once, in the neutral module
`paperparse_ext/gpulease.py` (PKG-162), with the file format [D1] and PKG-157 specify. PKG-157's
`lit/gpu.py` becomes a re-export (addendum `PKG-20261126-157-ADDENDUM-gpulease.md`). Two rules
are added there:
- **Shared use of a running Chandra.** The lease says which model server owns the GPU, not who
  may send pages. When `lit worker` finds the lease held by a live `chandra` owner and the server
  up, it parses without taking the lease and never stops the server.
- **Sessions go first.** While `lit worker` has jobs it holds a priority marker
  (`gpu.lease.priority`); the bulk worker starts no new paper while the marker is live. An
  interactive parse during a bulk run therefore waits for at most the papers in flight (one to
  two minutes) and then has the whole server.

Qwen needs the GPU (findbench 151 / 153, local enrichment): `paperparse-bulk stop`, or run the
bulk worker with `--until 08:00` from the user's own timer. Nothing installs a timer.

**arXiv pace across processes.** `bulk/net.py` keeps one stamp file per host
(`~/.cache/paperparse/pace/<host>.stamp`, under `flock`); the same protocol is in the PKG-157
addendum for `lit get`.

**When to start.** Metadata, plan and download start as soon as PKG-161 lands. Bulk parsing
starts when PKG-154 (parser gaps, in progress) and PKG-162 have landed. Later parser fixes do
not need the GPU again as long as the Chandra prompt is unchanged: the page cache
(`~/.cache/paperparse/chandra`) holds the raw recognition, and a second parse re-assembles from
it. The page cache is therefore kept. (That a fully cached parse runs with the server down is
not verified; PKG-162's manual check tests it.)

**Embeddings are off in the bulk run.** Two reasons. Money: about 15 000 tokens per paper
[est.] × $0.02 per million = $0.30 per 1 000 papers, $12–15 for T0 + T1, $30 per 100 000 — small,
but the existing caps are $2 a month and $0.50 a command, so it needs the user's yes (B3).
Scale: dense search today stacks every vector per query (`vectors.dense_top`), measured on 38
papers; 45 000 papers are about 3 million vectors. BM25 (SQLite FTS5) does not have that
problem. Outline 166 fixes dense search for this size before anything is embedded in bulk.

### 14.6 Storage [est.; the first 500 papers give real means]

| Per paper | Size |
|---|---|
| PDF | 1 MB |
| bundle (`paper.json`, `paper.md`, figure crops) | 1–2 MB |
| page cache (raw recognition) | 0.3–0.6 MB |
| index (`corpus.sqlite`: records + FTS) | 0.3 MB |
| vectors, when embedded (about 60 records × 1 536 × 2 bytes, in the bundle and in the index) | 0.4 MB |
| enrichment record (§15) | 0.02 MB |
| **Total** | **3–5 MB** |

T0 + T1 (45 000): 130–230 GB. 100 000 papers: 300–500 GB. The fetch and parse commands stop
when less than 20 GB is free. Free disk space was not checked (no shell).

### 14.7 A rented GPU and how results come back (outline 168)

Bundles are the source of truth, so the remote machine only has to produce bundles:
`git clone` of the private repository; weights and the vLLM environment copied with a sha256
manifest; the PDFs of the planned items pushed with `rsync` (one downloader only, so the arXiv
pace holds "across all machines"); `paperparse-bulk parse` there with its own serving profile;
then `rsync` back `papers/`, the page cache and `bulk/bulk.sqlite`, and index the new bundles on
the laptop. Only public PDFs leave the laptop. The same machine can serve the enrichment model
afterwards (§15.4).

### 14.8 GitHub and the second laptop

- **In git:** code, tests, docs, skills, benchmark definitions.
- **Never in git:** the corpus directory (bundles, PDFs, `catalog.sqlite`, `bulk/`, `enrich/`,
  sessions, event log), caches, weights, the credential files. The default corpus is outside
  the repository (`~/.local/share/paperparse/corpus`), and `.gitignore` already excludes
  `papers/`, `cache/`, `runs/`.
- **Second laptop = mirror** ([publish-serve §2.2], unchanged): `rsync` of the corpus directory,
  then `rebuild`. Without `pdfs/` and the page cache a mirror needs 1.5–2.5 MB per paper [est.];
  page images (`lit read --image`) need `pdfs/` too.
- **One writer.** The 24 GB laptop parses, enriches and owns `papers/`, `catalog.sqlite`,
  `bulk/`, `enrich/`. A mirror writes only its own `sessions/<id>/` and its own event log, which
  are synced back into `sessions/` and `log/from-<host>/`. A mirror cannot parse; `lit get
  --parse` there leaves the job queued and says so. The scripts `chandra-up.sh` / `-down.sh`
  contain paths of this laptop and stay local to it.
- This is outline 169; until it exists the two `rsync` commands are run by hand.

---

## 15. Enrichment: getting more out of each paper

### 15.1 What is produced

One **enrichment record** per paper and per profile (profile = prompt version + model):

| Part | Content | Check |
|---|---|---|
| Summary | one-sentence summary, the problem | each with evidence (block id + verbatim quote) |
| Keywords | 5–12 terms a searcher would type, including terms the paper does not print (the field's name for the task, the acronym) | `in_text` flag only; generated terms are the point |
| Meta-knowledge | tasks, datasets, languages (name + ISO code), methods, metrics, model families, contributions, limitations, paper type (system, resource, shared-task overview, survey, analysis, other), own code URLs | each item needs at least one evidence quote that is found in the stored text |
| Result facts | tuples `task, dataset, language, metric, value, unit, split, system, setting, is_own` with a locator (table object id + row + column + row and column header, or block id), page and a verbatim quote | §15.2 |

Model-written text never enters a bundle. Stored parsed text stays what Chandra (and Opus on
flagged blocks) produced [D1 §2.7]. Whatever is shown from a record is labelled
`fidelity: enrich:<profile>`.

### 15.2 Grounding and verification (deterministic, in `enrich/ground.py`, PKG-163)

Computed by our code when a record is stored; a model's own claim of being grounded is ignored.

- **Quote found:** the quote, after Unicode NFKC, dash folding and whitespace folding, is an
  exact substring of the cited block's Markdown, or of the cited table's caption + cells. Exact,
  not fuzzy (the old Qwen pipeline's `insights` stage used a 0.9 fuzzy floor; here a quote that
  is not there is not there).
- **Value in quote:** the fact's value occurs among the numbers of the quote.
- **Cell match** (table facts): the value equals the first number in cell (row, column) of the
  parsed table (`chandra.htmlmd.table_grid`).
- **Headers found** (table facts): the stated row header occurs in that row, the stated column
  header in that column above the cell.
- `grounded` = all checks that apply. `task` and `language` are often not printed next to a
  number; they are checked against the whole paper text and marked `stated` or `inferred`.

Ungrounded items stay in the record, flagged, and are **not indexed**. So the facts table holds
only values that are verbatim in a located cell or passage; what can still be wrong is the
labelling (which task, dataset, metric the value belongs to). That is what the benchmark
measures.

### 15.3 Storage, versions, re-runs

```
<corpus>/enrich/<paper_id>/<profile_id>.json    record, plain file, mirrored with the corpus
<corpus>/enrich/profile.json                    {"current": "<profile_id>"}
<corpus>/enrich/aliases.json                    optional, user-editable: gec = grammatical error correction
<corpus>/enrich.sqlite                          derived: enrichment, facet, fact, fact_fts
```

A record carries the prompt version and hash, model id, parameters, token counts, cost and the
sha256 of the `paper.json` it read. A re-parse makes it stale (listed by `status`).
Re-enrichment with a better or fine-tuned model writes a new profile next to the old one;
`use <profile>` + `rebuild` switches the index. Nothing is overwritten, so two profiles can be
compared and old records remain training data. The records live beside the bundles, not inside
them: `corpus add` rebuilds a bundle directory from parser output, and `corpus/` is not touched
by this part.

### 15.4 Which model (measured, not assumed)

Two passes per paper: **meta** (the reading flow with block ids → summary, keywords,
meta-knowledge; one call) and **facts** (one call per results table: grid with coordinates,
caption, the paragraphs that mention the table; plus one call for results stated in prose).
Per paper about 22 000 input and 6 000 output tokens [est.; the first 50 papers measure];
the meta pass alone about 14 000 and 1 200.

| Arm | Price per 1 M tokens, in / out | Per 1 000 papers | T0 + T1 (45 000) | Time |
|---|---|---|---|---|
| Local Qwen3.8-27B (llama-server, laptop) | $0 | $0 | $0 | 3–4 min per paper in one stream, about 400 papers/day [est.]; 45 000 papers = 3–4 months of a GPU that Chandra also needs |
| Hosted open-weights model (Qwen class, OpenRouter) | $0.10–0.30 / $0.40–1.20 [assumed] | $5–14 (meta only: $2–5) | $220–630 (meta only: $90–230) | hours, parallel |
| Hosted mid model (Haiku / Flash class) | $1 / $5 [assumed] | about $52 | about $2 300 | hours |
| Opus | $5 / $25 [assumed]; half in batch mode | about $260 (batch $130) | not proposed | — |
| The enrichment model on a rented H100 (after the parse run) | $2.50–3.95/h [est.] | $3–6 [est.] | $130–270 [est.] | 2–4 days |
| A harness session writing records by hand (`render` → JSON → `put`) | the session's own tokens | $0 API | impractical beyond tens of papers | — |

Prices are assumptions; the runner reads the live price list and refuses to start without a
budget. Local Qwen takes the lease as `qwen`, so it alternates with Chandra; it is realistic
for T0 and for single papers on demand, not for the whole corpus.

**`enrichbench`** decides (tooling in PKG-163, run in outline 164):
- **Gold:** 20 papers from T0 and the open findbench fold (public papers only; never a blind
  parser set). Per paper one or two designated result tables are transcribed completely: every
  numeric result cell becomes a gold tuple, so recall has a closed denominator (target ≥ 300
  cells), plus the paper's tasks, datasets, languages and metrics. A harness session drafts it
  from the page image and the parsed table (no API spend); the tool checks every gold value
  against the stored cell; the user reviews a seeded sample of 40 rows (about half an hour).
- **Metrics:** tuple precision and recall on the designated tables (cell matched by table, row,
  column; a tuple is right when task, dataset, language and metric agree after normalisation),
  share of emitted facts that ground, set F1 for tasks / datasets / languages / metrics,
  dollars and seconds per paper; bootstrap intervals over papers.
- **Arms:** the rows of the table above; Opus is the reference arm (≤ $6 for 20 papers).

| Gate | Decides | Rule | Otherwise |
|---|---|---|---|
| **E1** | the model for bulk enrichment | the cheapest arm with tuple precision ≥ 0.90 (lower interval bound ≥ 0.85), tuple recall ≥ 0.60, ≥ 90 % of emitted facts grounded, F1 ≥ 0.80 on tasks, datasets and languages | meta pass from the cheapest arm that meets the F1 rule; facts only for T0 from the best arm; or no facts table yet |
| **E2** | enrichment in search | the paper card (§15.5) stays in the index if it adds ≥ 3 points on findbench paper-level queries or searchbench local recall@20 and no slice loses more than 2 | cards stay out of ranking; facets and facts remain as explicit commands |
| **E3** | "facts first" in the loop | on loopbench the facts-first arm reaches the same tuple recall in at most half the wall time, or + 10 points tuple recall | the step leaves the skill text |

The thresholds are judgement, as in [D1 §8.6].

### 15.5 How it feeds indexing and the loop (outline 167)

1. **Facets.** `enrich.sqlite.facet` (paper, kind, normalised value). `lit search --facet
   task=gec --facet language=it` adds one more ranked list to the RRF of [D1 §2.6]: local papers
   ordered by matching grounded facets and facts. A boost, not a filter, because papers that
   are not yet parsed have no facets. `lit facets --kind dataset --match conll` lists what
   exists.
2. **Facts.** `lit facts --task gec --language it [--dataset D] [--metric M]` returns value,
   system, dataset, paper, page, locator and quote in under a second. In the loop of [D1 §5.4]
   the quick pass asks the facts table first. A fact is a lead with a locator, like a snippet:
   before a number is reported the reader confirms it with one `read --object` call. If E1
   shows tuple precision ≥ 0.95, grounded table facts may be reported directly.
   **The facts table is never complete** (recall is whatever E1 measured); "no fact found" is
   not "no result exists", and the skill says so.
3. **Paper card in FTS and embeddings.** One new record kind `card` per paper: title, abstract,
   `Keywords: …`, `Tasks: … Datasets: … Languages: … Methods: … Metrics: …`, the summary.
   About 300 tokens; embedding 100 000 cards costs about $0.60 and the vectors are 300 MB, so
   paper-level dense search works at bulk size even before record-level dense search does
   (outline 166 uses that). Card hits are labelled as model-written. Gate E2 decides whether
   cards rank.
4. **Notebook.** A fact that is used becomes an ordinary extraction (`note extract`) with its
   locator, so grounding and the evidence table of [D1 §5.3] stay as they are.

### 15.6 Training (extends [D1 §9])

- New role in [D1 §9.1]: **enricher**, interface "bundle → record", entry `enricher` in
  `components.json`, default set by E1.
- Training data from day one, at no extra cost: (model input, verified record) pairs per
  profile; ungrounded items as negatives; the user's corrections (`lit feedback <fact id>
  accept|reject`, outline 167) as gold. enrichbench gold is never exported.
- The plausible case: records of the best hosted arm on T0 / T1 distilled into a local model.
  Gate T opens for the enricher when E1 shows the local model ≥ 5 points below the reference
  and ≥ 1 000 papers have reference-arm records, ≥ 200 of them with reviewed or adjudicated
  facts. Adoption follows [D1 §9.3] with enrichbench as the matching benchmark. A LoRA on the
  27 B model trains on the H100; an 8 B model fits the laptop.

---

## 16. What to expect when all of this is done

**What you will be able to do**

1. Ask in a normal chat, "what are the results for GEC on Italian?". The agent searches your
   library and the outside world (OpenAlex, Semantic Scholar), follows citations in both
   directions, reads the papers that matter and gives you a table: system, dataset, metric,
   value, paper, page, and the quoted cell or sentence. It tells you what it looked for and did
   not find. If the chat is compacted or you come back tomorrow, it continues from its notebook.
2. Search your own library of about 45 000 parsed NLP papers (recommended scope) without the
   internet: text, tables, figures, equations, with the page they are on.
3. Ask the facts table directly: "all F0.5 scores on BEA-2019 test", "which datasets exist for
   Czech GEC". Answers in under a second, each with its source cell. Not complete; see limits.
4. Filter by task, dataset, language, metric, model family or paper type.
5. Name any open-access paper that is not in the library: readable within seconds (text layer
   and page images), fully parsed a minute or two later, then part of the library for good.
6. Use the same library on the second laptop (search and reading; no parsing there).
7. Later: train your own reranker, screener or enrichment model from what the system logged.

**Where it works.** Claude Code, Codex and Hermes through the same skill and the same `lit`
command; any other agent with a shell through `lit guide`. An MCP server comes later.

**How long things take**

| Action | Time |
|---|---|
| Search in the indexed library | about 1 s (keyword search; measured only on 38 papers so far, expected to hold [est.]) |
| Facts or facet query | under 1 s [est.] |
| One search round outside (3 phrasings) | 4–5 s, under 1 s when cached |
| A paper that is not yet held: download + first readable text | 2–5 s |
| The same paper fully parsed | about 1 min for 12 pages when Chandra is running; 1–5 min more when it has to start; during a bulk run you wait one to two minutes for the papers in flight |
| Enriching one new paper | 20–60 s hosted, 3–4 min on local Qwen [est.] |
| Quick answer from what is already indexed | 1–3 min [est.] |
| Full literature loop (3–5 rounds, 5–20 new parses) | 10–40 min [est.]; loopbench measures it |

**What it costs**

| | Amount |
|---|---|
| Every month, at 20–40 research sessions: OpenAlex and Semantic Scholar | $0 (free allowances) |
| Embeddings for new papers and queries | under $1 (cap $2) |
| Enrichment of newly added papers (about 200 a month, hosted) | $1–3 [est.] |
| Opus on flagged blocks | $0 unless you allow it; capped at $5 a day |
| The harness itself | your existing subscription |
| Once: embeddings for T0 + T1 | $12–15 [est.] |
| Once: enrichment of T0 + T1 | $0 (local, months) to $220–630 (hosted, hours) [est.]; meta-knowledge only: $90–230 |
| Once, optional: rented GPU for parsing T0 + T1 | $250–700 [est.] instead of 3–4 weeks of the laptop |
| Once: benchmarks | ≤ $11 ([D1]) + ≤ $8 (enrichbench) |

**The library after the bulk run (recommended scope).** 35 000–55 000 papers [est.], about half
a million pages, about 3 million searchable records, 130–230 GB on the laptop. GEC first, after
about two days; all of it after 3–4 weeks of continuous parsing or 6–8 weeks of nights.

**Known limits**

- Open access only. A paywalled paper is found and its abstract read; you supply the PDF.
- Parsing is good, not perfect (about 1 % character error in body text; tables are harder).
  A reported number is always tied to a page so that you can look.
- The facts table misses results (expect it to hold well over half of the table results, not
  all [est., E1 measures]) and can mislabel a value. Empty answer ≠ no result.
- Until the Semantic Scholar key works: discovery through OpenAlex only, no snippets, no
  citation contexts. arXiv-only papers are outside the recommended scope until T3 or until a
  session fetches them.
- While Chandra runs (the bulk weeks), local Qwen is off; the laptop's GPU is busy.
- Almost every number in this part is an estimate until the first 500 papers are through.
- The corpus is for your own reading; PDFs are not re-served.

**Milestones** (order and what each unlocks; compute time, not developer time)

| # | When this lands | You get |
|---|---|---|
| M1 | PKG-161 | exact paper counts per tier; PDFs downloading (T0 + T1 in under a day) |
| M2 | PKG-154 + PKG-162 | bulk parsing runs; real pages/min; T0 searchable with `paperparse-corpus search` after about 2 days |
| M3 | PKG-163 | records can be stored, verified and queried; enrichbench gold can be made |
| M4 | PKG-155 → 156 | `lit search` over library + OpenAlex (+ S2 when the key works), citation chasing |
| M5 | PKG-157 → 158 | the full loop in Claude Code / Codex / Hermes with parse on demand, next to the bulk run |
| M6 | outline 164 | enrichbench numbers, model chosen (E1), T0 enriched |
| M7 | outline 165 | bulk papers known to the catalog (year, venue, ids in `lit`); citation closure of your seeds; arXiv tier possible |
| M8 | outlines 166, 167 | meaning-based search at full size; `lit facts`, facets, "facts first" |
| M9 | compute | T1 fully parsed and enriched |
| later | outlines 168, 169; [D1] L2, L5 | rented-GPU kit, mirror command, the benchmarks, own models |

---

## 17. Packages

### 17.1 Ready now (no key, no spend; files disjoint from PKG-152 / 154 / 155 and from 156–158)

| Package | Tier | Owns | Depends on | Can start |
|---|---|---|---|---|
| `PKG-20261126-161-bulk-plan-fetch` | developer | `src/paperparse_ext/bulk/` (new), `scripts/paperparse-bulk`, `tests_ext/test_bulk_{state,acl,plan,fetch}.py`, `tests_ext/bulk_fixtures/` | none | now |
| `PKG-20261126-162-bulk-parse-runner` | developer | `src/paperparse_ext/gpulease.py` (new), `bulk/parse.py` (new), additions to `bulk/{cli,state}.py`, `tests_ext/test_gpulease.py`, `test_bulk_parse.py` | 161 (code). Operational: the real run waits for 154 | after 161 |
| `PKG-20261126-163-enrich-schema-ground-gold` | developer | `src/paperparse_ext/enrich/` (new), `scripts/paperparse-enrich`, `tests_ext/test_enrich_*.py`, `test_enrichbench.py` | none (reads bundles through `corpus/` and `chandra.htmlmd.table_grid`, both unchanged) | now |
| `PKG-20261126-157-ADDENDUM-gpulease` | — | three rules added to PKG-157 when it is routed | 162 | with 157 |

Nothing in 161–163 imports `paperparse_ext.lit` or edits a file of another package. Numbers 159
and 160 stay reserved for the [D1 §10] outlines (searchbench; readbench + loopbench).

### 17.2 Outlines (not handoff packages; must not be routed as they stand)

| # | Content | Needs |
|---|---|---|
| 164 | Enrichment runner: prompts (`enrich/v1`, starting from the old `insights/v1` prompt), the two passes, clients for llama-server and OpenRouter, own spend ledger and caps, `paperparse-enrich run` (resumable, lease owner `qwen` for the local arm); enrichbench gold made and reviewed; arms run; gate E1 | 163; a parsed T0; budget B3 for hosted arms (the local arm and the harness-drafted gold need none) |
| 165 | Bulk ↔ catalog bridge: import bulk items as works and versions, catalog dedup (§14.3 step 4), `parsed` events; citation-closure planner for seeds (OpenAlex references and citing works → bulk items); arXiv cs.CL source (OAI-PMH; confirm the Google Cloud copy; S3 only with a yes) | 155, 156, 161; a working OpenAlex or S2 key for the closure; B1 for T3 |
| 166 | Index at scale: dense search without stacking all vectors (a memory-mapped matrix or an ANN index; paper-level card vectors first), incremental indexing of new bundles, a bulk `embed` run with its own approved cap, a latency check at 10 000 and 45 000 papers | 162 running; B3 |
| 167 | Enrichment in `lit`: `lit facts`, `lit facets`, `--facet` in `lit search`, record kind `card` in `corpus/` (chunker, index, search labels), fact feedback, skill text for "facts first"; gates E2, E3 | 156, 158, 163, 164; `corpus/` free of other work |
| 168 | Rented-GPU kit: environment and weights manifest, serving profile check on the 60 gold pages, remote bulk parse, sync back, optional enrichment serving | 162; B2 |
| 169 | Mirror for the second laptop: `pull` / `push` wrappers over `rsync` with the one-writer rules of §14.8, `rebuild`, a "cannot parse here" answer | 155–158 landed |

### 17.3 Changes to earlier packages

| Package | Change |
|---|---|
| 157 | the addendum (lease re-export, shared use of a running Chandra, priority marker, arXiv stamp file). No other change. |
| 155, 156, 158, 152, 154 | none. |
| [D1 §8.5] note on 151 / 153 | "take the GPU lease as `qwen`" now means `paperparse_ext.gpulease`. |

---

## 18. Open questions (only the user's decisions; work that is ready does not wait for them)

| # | Question | Default if no answer |
|---|---|---|
| **B1** | Corpus scope. T0 + T1 (GEC tier + Anthology main venues 2018–2026, about 45 000 papers), or more (T2, T3), or less? A list of seed papers for T0, if you have one. For T3: may arXiv's requester-pays S3 be used ($90–270 [est.], AWS account) if the free copy is not confirmed? | T0 + T1; no S3; exact counts shown from `plan` before parsing starts |
| **B2** | Where to parse. The laptop continuously (3–4 weeks, GPU busy), the laptop at night only (6–8 weeks), or a rented H100 ($250–700 [est.] for T0 + T1, about a week)? | The laptop: continuously until T0 is done, then 22:00–08:00. No rental without a yes. |
| **B3** | Budget. (a) one-off embeddings for the bulk corpus, $12–15 [est.] for T0 + T1; (b) enrichbench reference arm, ≤ $8; (c) hosted bulk enrichment, $220–630 [est.] for T0 + T1, or meta-knowledge only $90–230, or T0 only $10–60. | $0: BM25 only, local Qwen and harness-drafted records, T0 only. Each item starts when approved. |

## 19. Not verified in this part

- Every [est.] above: Anthology and arXiv counts, pages per paper, sizes, token counts, model
  prices, rented-GPU throughput and price, local Qwen speed, loop and query times at scale.
- The Anthology XML layout and the GitHub tarball endpoint (PKG-161 probes one file and stops on
  a mismatch).
- The public Google Cloud copy of arXiv PDFs; the size of arXiv's S3 PDF set.
- That a fully cached parse runs with the Chandra server down; whether two or three papers in
  flight are faster than one (PKG-162's manual check).
- That BM25 search stays near one second at 3 million records.
- Free disk space on the laptop.
- The gate thresholds E1–E3 and the label counts for the enricher are judgement.
