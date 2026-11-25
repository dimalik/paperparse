# paperparse — Design: finding papers and things inside papers, and the benchmark for it

Date: 2026-11-25 (revised the same day after phase I2 landed). Author: architect. Status:
proposed. Phase F1 is packaged (`PKG-20261125-151`, `-152`, `-153`) together with one parser
package (`PKG-20261125-154`); all four are held, nothing is routed. Nothing of `find` is built.
The only measured numbers are the I2 quick eval in §9.1. Every expected gain is a hypothesis that
has to pass a gate in §5.

Read for this design:
- alexandria (`/home/dimi/dev/alexandria`): `docs/paper-retrieval.md`, `docs/research-agents.md`,
  `docs/tools.md`, `src/alexandria/tools/paper_retrieval/{tool,models,dense,rerank}.py`.
- paperparse: `src/paperparse_ext/corpus/` (chunker, `Store`, `SqliteStore`, `search`, `rerank`,
  `embed`, `spend`, bundles, CLI), `skills/papers-corpus/SKILL.md`,
  `docs/DESIGN-20261124-indexing.md` (cited **[IX]**), `docs/DESIGN-20261124-publish-serve.md`
  (**[PS]**), RUN-STATE entries for PKG-147/148/149.
- User decisions: Claude Code only; servers are mirrors; SQLite now; OpenAI embeddings; stored
  text stays faithful; lean; API spend sparse.

Relation to phase I2 (landed): I2 added OpenAI `text-embedding-3-small` embeddings through
OpenRouter, hybrid BM25 + dense with RRF (k = 60), an optional rerank through OpenRouter
`/api/v1/rerank`, paper-level grouping, and a spend ledger with hard caps ($0.50 per command,
$2 per month). This design sits **on top of** I2's `search()` and never re-implements ranking.
The interface as built:

```
search(store, query, *, k=8 (clamped to 1..25), kinds=None, paper_id=None, pool=50,
       max_chars=1200, mode="hybrid"|"dense"|"bm25", embedder=None, reranker=None, group=None|"paper")
-> {"mode": what actually ran, e.g. "hybrid+rerank", "hits": [...], "degraded": [...]?}
```

`embedder` and `reranker` are objects (`corpus.embed.Embedder`, `corpus.rerank.OpenRouterReranker`),
not flags. The reranker receives `header + "\n" + body` per record, where `header` is
`title › section path [› Table|Figure|Equation]`, cut at 2 000 characters.

---

## 0. Answer in short

- **The request becomes structured before search.** A short query or a long session is turned
  into a `FindRequest`: one need sentence, target kinds, facets, 2–5 sub-queries. The **calling
  Claude Code session writes it**, inside the skill, at no API cost. Local Qwen does the same job
  only where no Claude session exists (benchmark, batch). No paid model is added.
- **One new command, `find`,** runs the sub-queries through I2's search, fuses them, groups by
  the target kind (paper, section, object) and, for results queries, returns the **table cells or
  sentences that carry the numbers**, with paper / section / page / bbox.
- **Index-time LLM extraction is not built now.** Two deterministic steps come first: attach to
  each table and figure the sentences that mention it, and pick cells at query time. Result
  tuples by Qwen are built only if gate G9 says the cheap steps were not enough.
- **Alexandria keeps its agents and loses its index.** Its retrieval agent, research lead,
  workspace and external search stay. Its dense sidecar and Nemotron wrapper are replaced by an
  adapter over the corpus store, after gate G5. Legacy papers stay on the sidecar until parsed.
  What its original agent loop did, and what carries over, is in §4.1.
- **Benchmark `findbench`:** 200 queries of 8 types over the open fold papers, gold taken from
  the source record of each generated query, pooled judging by local Qwen, a 40-row human
  spot-check, Opus only for disputed labels. Phase 1 costs under $1.50; the whole benchmark is
  capped at $8.
- **Rerank:** proposed default `nvidia/nemotron-3.5-rerank-8b:free` with `cohere/rerank-v3.5` as
  fallback (§9.1 for the quick numbers). Gate G3 on findbench decides whether rerank stays at all.
- **First step:** fix four known parser gaps (154), build the corpus and the queries (151), the
  runner and metrics (152), then the first measured table for BM25 / dense / hybrid / rerank (153).

---

## 1. What alexandria does today, and what its agent needs

Facts from the code and docs:

| Part | Today | Problem |
|---|---|---|
| Index | One vector per paper (title, year, abstract, LLM summary, key findings, bounded claims), cut at a character limit [IX §0]. Rebuilt by the user with OpenAI embeddings; docs still name qwen3-embed. | No passages, tables or figures are searchable. Dense only, no BM25. |
| Rerank | `NemotronPaperReranker`, optional, reorders the k results it is handed. | No over-fetch; template unverified [IX §10]. |
| Query handling | The retrieval agent varies queries itself, fuses attempts with RRF, reads evidence, returns a typed selection. | This part works and is worth keeping. It was never measured. |
| Citation graph | `paper_similar` over `ReferenceEntry` (104 309 entries) with DOI / arXiv joins. | Fine as a tool. Needs its indexes (`paper-index optimize`). |
| Inspection | `inspect_paper_claims / sections / tables / references`, `list_paper_figures`, `open_paper_figure`. | Depends on alexandria's own processing; tables are captions and metadata only. |
| Evaluation | None. | The reason for this design. |

What the agent actually calls (the two protocols in `paper_retrieval/models.py`):

- `PaperBackend.retrieve(query, top_k, excluded_ids, scope, year_from, year_to) -> [PaperDocument]`
- `PaperBackend.similar(anchor_ids, direction, relation, top_k, excluded_ids) -> [PaperDocument]`
- `PaperBackend.evidence(paper_ids, max_text_chars) -> [PaperEvidence]`
- `PaperInspectionBackend.claims / sections / visuals / references / inspection_capability`

So alexandria needs four things from an index: ranked papers for a query, citation neighbours,
bounded evidence text per paper, and source-located sections / visuals / references. §4 maps
each to the corpus store.

---

## 2. Query understanding

### 2.1 The structured request

```json
{
  "need": "Grammatical error correction results (F0.5 or ERRANT) reported on Italian data.",
  "targets": ["result"],
  "facets": {"task": ["grammatical error correction", "GEC"], "language": ["Italian"],
             "dataset": ["MERLIN"], "metric": ["F0.5"], "system": [],
             "year_from": null, "year_to": null},
  "subqueries": [
    {"q": "grammatical error correction Italian results F0.5", "kinds": ["table", "passage"]},
    {"q": "GEC multilingual evaluation Italian MERLIN", "kinds": ["table", "passage"]},
    {"q": "error correction performance on Italian learner text", "kinds": ["passage"]}
  ],
  "papers": [],
  "k": 8
}
```

- `need`: one sentence, at most 40 words. It is the text the reranker scores against and the
  text logged for later evaluation.
- `targets`: any of `paper`, `section`, `result`, `table`, `figure`, `equation`, `method`,
  `dataset`. `method` and `dataset` are aspects, not record kinds (§3.1).
- `facets`: free strings, each a list of surface forms the papers might use (full name,
  acronym, language code). Facets do two jobs: they widen the lexical side, and they select
  cells and sentences for results queries (§3.3). They are never hard filters, except year once
  the paper record has a year (§3.6).
- `subqueries`: 2–5 phrasings. Each may narrow `kinds`.
- `papers`: optional paper ids to stay inside (a session that is already about three papers).

### 2.2 Who writes it

| Option | Cost per request | Quality | Decision |
|---|---|---|---|
| **Calling Claude Code session, inside the skill** | $0 API (already in the session) | Best: it holds the whole session, knows which papers were discussed, expands acronyms well | **Default for interactive use.** |
| Local Qwen (:9931) | $0, about 5–10 s, GPU must not be on Chandra | Good on short queries; unknown on long sessions | **Only where no Claude session exists:** the benchmark, batch runs, a mirror without Claude. |
| Cheap API model | cents | Between the two | **Not added.** No caller needs it: every interactive caller is a Claude session and alexandria's agent has its own model. |
| No planner (raw query) | $0, 0 s | Baseline | **Always available.** `find "text"` with no request file is one sub-query over all kinds. |

How the skill does it: the skill text gains a short section "Before searching, write the
request" with the schema above and three rules: (1) the need must be answerable by a paper,
(2) each facet lists the forms a paper would print, (3) if the session is long, state the need
from the last user request and use the rest only for facets and paper scope. The session then
calls `find --request -` with the JSON on stdin. A long session is distilled by the same model
that is already holding it, so there is no transcript upload and no extra call.

Alexandria's agent fills the same request from its `topic` and `additional_info` (§4).

A planner is not assumed to help. Gate G6 (§5.6) decides whether the skill tells Claude to
write a request always, only for long needs, or never.

### 2.3 Degradation

A request that fails validation is not an error: `find` falls back to the raw text as one
sub-query and says so in `mode`. Unknown target names are ignored with a warning.

---

## 3. Retrieval for each target kind

### 3.1 Targets, records and grouping

Record kinds exist already (PKG-148): `paper`, `passage`, `table`, `equation`, `figure`, and
`reference` in its own lexical table. The searched fields are `header` (title › section path,
weighted 2× in BM25) and `body`; the dense side embeds `text_embed` (header + body, tables cut
to 30 rows).

| Target | Kinds searched | Grouped by | A hit returns |
|---|---|---|---|
| `paper` | paper, passage, table, figure | paper (best record wins; I2's grouping) | title, abstract start, the 2 best supporting records with section and page |
| `section` | passage, table, equation, figure | (paper, section_id) | section path, section_id, first page, the best passage as a snippet; `get-section` reads it |
| `result` | table, passage | none | evidence rows (§3.3) + table id, page, bbox |
| `table` | table | none | caption, the grid cut to the budget, page, bbox |
| `figure` | figure | none | caption, description, `image_path`, page, bbox |
| `equation` | equation | none | LaTeX, the sentences around it, number, page, bbox |
| `method` | passage, equation, figure | (paper, section_id) | as `section` |
| `dataset` | passage, table | (paper, section_id) | as `section` |

`method` and `dataset` carry no section-name rule. The planner's sub-queries carry the aspect
words ("training setup", "corpus statistics"), and section titles are already in the weighted
header. Whether a soft prior on section titles is worth adding is read from the benchmark's
`aspect` slice, not assumed.

### 3.2 The `find` pipeline (phase F2)

```
request ─► for each sub-query: I2 search(q, kinds, k=25, pool=50, no reranker)   (hybrid or BM25, as I2 degrades)
        ─► RRF (k=60) over the sub-query lists                                   ─► top 50
        ─► one rerank of the 50 against `need`, through I2's Reranker            (skipped if G3 failed or no key)
        ─► group by target ─► evidence step for result targets ─► top k
```

- Fusion over sub-queries is the only ranking logic `find` adds. Retrieval, RRF of BM25 with
  dense, rerank, spend ledger and degradation stay in I2. `search()` returns at most 25 hits per
  call, so each sub-query contributes its top 25.
- Rerank is one call per request, not one per sub-query, so a request costs the same as a
  plain search.
- Output keeps the fields of `search` and adds `request` (as understood), `group`, `evidence`
  and `mode`. Text is always the stored text; nothing is paraphrased.
- Every `find` call appends one line to `<corpus>/query-log.jsonl` (time, request, returned ids).
  The log stays on the laptop. It is the cheapest source of real queries for §5.

### 3.3 Results, tables and numbers

Goal: "results for GEC on Italian" returns the cells or sentences with the numbers, each with
paper / section / page / bbox.

Step 1, retrieval. Table records are found by caption, by header and by cell text. BM25 indexes
the full grid, so a row named "Italian" at row 45 is found lexically even though the embedding
saw 30 rows. Acronyms and codes ("IT", "it") reach the lexical side through `facets`.

Step 2, evidence at query time, deterministic (phase F2):
- For a table hit, parse the Markdown grid. Score each row and column header against the facet
  surface forms (case-folded, whole token). Return the matching rows with the header row and the
  first column, at most 8 rows. When nothing matches, return the caption and the first 5 rows.
- For a passage hit, return the sentences that contain a number and at least one facet form;
  else the best sentence by overlap with the need.
- Location: page and bbox of the table (Chandra gives one bbox per table, none per cell), or of
  the passage's first block. The cell is addressed by row and column header text.
- This is a presentation step. It never changes rank and never rewrites text.

Step 3, context at index time, deterministic (phase F3): add to each table and figure record the
sentences of the same paper that mention it ("Table 3", "Tab. 3", "Figure 2", "Fig. 2"), up to
600 characters, in a separate `context` field that joins `text_embed` and the FTS row. `body`
is unchanged, so stored text stays faithful. This is the cheap form of a "table description":
authors state what a table shows in the sentence that cites it.

### 3.4 Index-time extraction by a model: decision

| Option | What it adds | Cost | Risk | Decision |
|---|---|---|---|---|
| Mention context (§3.3 step 3) | task and condition words on table / figure records | $0, no GPU | low; label matching can miss | **Build in F3, keep only if G7 passes** |
| Query-time cell picker (§3.3 step 2) | the numbers in the answer | $0 | abbreviated row labels miss | **Build in F2, keep only if G8 passes** |
| Table card by Qwen: `{task, datasets, languages, metrics, systems, what rows and columns are}`, no numbers | facets a table never prints (the task is often only in the section text) | $0 API; about 10 s of GPU per table, 1–2 min per paper | wrong facet words; no wrong numbers, because none are written | **Only if G9 opens** |
| Result tuples by Qwen or Claude: `(task, dataset, language, metric, system, value)` | cross-paper leaderboards, exact filters | Qwen: $0 and about 2–4 min per paper; Claude: about $0.05–0.20 per paper | a wrong number is worse than a missing one | **Only if G9 opens, and then only with string verification:** a tuple is kept when its value is found verbatim in the named cell |

Reason for the order: the user wants numbers with their source. A retrieved table with the
right rows already gives that, verbatim. Tuples add value only for questions across many
papers ("best F0.5 on Italian in my corpus"), and they bring back the hallucination problem
the project met early (models invent exact strings). So they must be earned by a measured
failure of the cheap path, and they must be verifiable when built.

### 3.5 Figures

- Searched text: caption, sub-captions, the parser's description (`alt`), and from F3 the
  mention sentences. The benchmark slice T4 decides whether this is enough.
- Pixels: `get-object` already returns `image_path`; the calling Claude reads the image when
  the question is about what the figure shows. No image embeddings [IX §1.2].
- A Qwen-written figure description is the fallback if T4 fails G7's floor; it would be a
  separate derived field, never the caption.

### 3.6 Paper level, and what is missing for it

- Paper results come from grouping record hits, so a paper can be found by a sentence deep in
  its body, which alexandria's one-vector index cannot do.
- The paper record has no year, authors, venue or arXiv id yet. The `year` facet and alexandria's
  `year_from / year_to` need them. Phase F3 adds a deterministic pass (arXiv id from the first
  page stamp or file name, DOI from the first page); what it cannot find stays empty and the
  year facet is then ignored with a warning. A model pass for metadata is not planned.

### 3.7 Citation graph

A tool, never a score [IX §2]. `related PAPER --direction cites|cited-by` over deterministic
in-corpus edges (DOI, arXiv id, else normalised title inside a reference entry), plus
`search --kind reference` for "who cites X". Planned in [IX] phase I3; it moves to F3 here.
Citation-context queries for the benchmark need in-text citation links, which the parser does
not give yet; that part stays deferred.

---

## 4. What happens to alexandria's retrieval

**Keep the agent layer, replace the index layer, through an adapter. Nothing is written into
alexandria's database.** This confirms [IX §5] and makes it concrete.

| Alexandria call | Served by | Notes |
|---|---|---|
| `PaperBackend.retrieve` | `find` with `targets: ["paper"]`, the agent's query as one sub-query | The agent keeps varying queries and fusing attempts; that is its own loop. `PaperDocument.text` = abstract + the best supporting record. |
| `PaperBackend.similar` | `related` (F3) for corpus papers; alexandria's own graph for legacy papers | |
| `PaperBackend.evidence` | the top records of each paper for the request topic | `claims` stays empty; `text` carries quoted records with section and page. |
| `PaperInspectionBackend.sections` | `get-section`, or `search --paper ID` when a query is given | |
| `PaperInspectionBackend.visuals` | figure and table records, `get-object` | Tables become real grids, which alexandria does not have today. |
| `PaperInspectionBackend.references` | the `reference` table | |
| `PaperInspectionBackend.claims` | `inspection_capability` reports "not available" for corpus papers | Discovery already handles a missing capability. Claims return only if G9 opens. |
| `NemotronPaperReranker` | not used on the adapter path | The store reranks its own pool, if G3 passes. |
| External OpenAlex / Semantic Scholar | unchanged | |

Form of the adapter: a class in alexandria that calls the `paperparse-corpus` CLI as a
subprocess and parses its JSON. The CLI is the same contract the skill and the mirrors use, so
there is one interface to keep stable, and alexandria gains no Python dependency on paperparse.

Migration path:

| Step | What | Gate |
|---|---|---|
| M0 | Measure alexandria as it runs today on the paper-level slice (T6 and paper-level scoring of the other types), for papers present in both stores, through `examples/paper_dense_retrieval_mwe.py`. Needs the machine where its database and index live. Lead (from the config at alexandria commit `b8e30aa`): database `/Users/dimi/projects/paper_finder_unscrubbed_backup_20260417/prisma/dev.db` on a Mac, embed and rerank servers at `10.85.56.231:8000`. Neither is confirmed reachable (F-Q6). | none; this is the missing baseline |
| M1 | Write the adapter (retrieve, evidence, sections, visuals, references). Switch by configuration; the sidecar stays the default. | F2 done |
| M2 | Compare both behind the same agent on the benchmark. | **G5**: paper-level Recall@10 not below the sidecar (interval), and the returned record contains the answer for at least 80 % of T2 |
| M3 | Adapter becomes the default for parsed papers. The sidecar serves the 2 545 legacy papers until they are parsed. | G5 passed |
| M4 | Optional: parse the legacy papers in overnight batches; retire the sidecar and the Nemotron wrapper. | user decision |

### 4.1 Alexandria's original "NeMo-style" loop, and what carries over

Source: alexandria commit `b8e30aa`, `src/alexandria/tools/paper_retrieval/{defaults.yaml,core.py,
templates/*.j2}`, as summarised by the orchestrator; the rerank template was also read in the
current `paper_retrieval/rerank.py`. The loop itself was not re-read for this revision.

| Part of the loop | Where it lives in this design | Ported? |
|---|---|---|
| Opus agent loop, at most 8 steps × 4 actions | The calling Claude Code session (or alexandria's own agent over the adapter). `find` is one call with no loop inside. | No new loop. |
| Query rewriting | `FindRequest.subqueries` (2–5 phrasings), written by the session (§2.2) | Yes, as data. |
| RRF over attempts | RRF (k = 60) over the sub-query lists inside `find` (§3.2). Across separate `find` calls the session fuses by reading. | Yes, inside one request. |
| Instruction-prefixed Qwen3-embed query | Not applicable: `text-embedding-3-small` takes no instruction. Revisit only with a second embedder under G4. | No. |
| Citation expansion | `related` (F3), a tool the session calls. Never a score (§3.7). | As a tool. |
| Stagnation stop | The session's judgement. The skill text gets one line: stop when a round returns no new record. | As a skill rule. |
| Nemotron rerank, chat-template binary-relevance prompt, document = `Title / Year / text / DOI / arXiv` | The document header already exists: `search()` sends `title › section path` + body to the reranker. Year, DOI and arXiv id are absent until F3 (§3.6). Whether the labelled header or the full chat template helps is measured, not assumed (below). | Header yes; template by experiment. |
| Final Opus selection | The calling session reads the top k and selects. No API call. | No. |

**Reranker-input experiment** (built in PKG-152, run in PKG-153, $0 on the free Nemotron endpoint).
Same pool, same model, three input forms:

| Form | Query sent | Document sent |
|---|---|---|
| `plain` (today) | the query | `title › section path` line, then body |
| `labelled` | the query | `Title: <title>`, `Section: <path>`, then body |
| `alex` | alexandria's `_QUERY_PREFIX` chat template around the query | `labelled` document + alexandria's `_DOCUMENT_SUFFIX` (binary-relevance instruction) |

The `alex` form was written for a raw NeMo `/rank` server. A hosted endpoint may apply its own
template, so `alex` can also hurt; that is why it is a variant and not a change. Rule: a form
replaces `plain` only if it adds at least 3 nDCG@10 points pooled with an interval that excludes 0.

---

## 5. Benchmark: `findbench`

### 5.1 Principles

- Retriever only, no agent in the loop, deterministic given frozen queries and a frozen corpus.
- Gold comes from where a query was made, then is widened by pooled judging, so a second
  correct record is not counted as a miss.
- One variable per comparison. Paired statistics. Small slices veto; they do not decide.
- Blind sets are never read. The corpus builder accepts only PDFs whose sha256 is listed in the
  open fold file (`paperparse-recovery/pkg114-work/folds/pairs.json`).

### 5.2 Corpus

| Version | Papers | Use |
|---|---|---|
| **v0** | The 38 open fold PDFs are 28 works; 10 exist as arXiv and venue versions. v0 indexes **one version per work (venue when present): 28 papers**, about 400 pages. Ten are closely related ML papers (BERT, ELMo, SBERT, attention, ViT, ResNet, ...); 18 are 2026 arXiv papers from mixed fields. | Passage, table, figure, section, equation and long-context slices. The paper-level slice is easy at 28 papers and is reported as such. |
| v0-dup | The 10 other versions added. | Later stress test for duplicate versions; not in phase 1. |
| **v1** | v0 + the user's own papers, at least 150 (question Q2). | Paper-level claims, the GEC-style results queries, gate G5. |

Two versions of the same work in one index would split relevance between near-identical
records and make every strict metric noisy. That is why v0 holds one version.

v0 is parsed from the recorded Chandra transcripts (`paperparse-chandra parse --from-raw`), after
the parser fixes of PKG-154, so it needs no GPU for parsing and is frozen once.

### 5.3 Query types (v0: 200 queries)

| Type | n | Built from | Query form | Gold | Primary level |
|---|---|---|---|---|---|
| T2 natural question | 40 | a sampled passage | one question a researcher would ask | that passage; same section = partial | chunk / section |
| T1 short keyword | 30 | 30 of the T2 questions, compressed to 2–5 keywords | "warmup schedule transformer" | same as its T2 pair | chunk / section |
| T3 results for X on Y | 30 | a sampled numeric table cell with its row and column header | "results for <task> on <condition>", no number, no table label | the table record + the cell value | chunk + number |
| T4 find the figure | 20 | a figure record (caption + description) | a request for the figure in other words | the figure | object |
| T5 find the section | 20 | a section (heading + first passages) | "where do they describe ..." | (paper, section_id) | section |
| T6 find papers about | 20 | a paper's abstract | a topic request | the paper | paper |
| T7 equation | 10 | an equation record | a request naming what the equation defines | the equation | object |
| T8 long-context need | 30 | a seed from T3 (10), T2 (6), T4 (5), T5 (5), T6 (4) | a simulated session (§5.4) | the seed's gold | the seed's level |

Each query also carries `target` (what a planner should infer) and `aspect` (`method`,
`dataset` or none, from the source section), so method and dataset needs are slices of T2 and T5
without their own generator.

Sampling is seeded and spread: at most 3 queries per paper and type. T1 is paired with T2 so the
effect of query length is measured on the same gold.

### 5.4 Long sessions, cheaply

For each seed, local Qwen writes a simulated working session of 600–1 000 words:
- a researcher works on a writing or analysis task over several turns;
- two distractor threads come from the abstracts of two other corpus papers;
- the need behind the seed emerges over at least two turns and is never stated in one sentence;
- the gold text is never quoted; the session ends with a short request ("find that in my papers").

Each T8 query stores three query variants, which separate retrieval from distillation:

| Variant | Text | Meaning |
|---|---|---|
| `raw_tail` | the last 2 000 characters of the session | floor: no understanding step |
| `distilled_qwen` | one need sentence written by Qwen from the session | the local planner |
| `oracle` | the seed's short query | ceiling: perfect distillation |

From F2 a fourth variant is added, `distilled_claude`: a Claude Code subagent reads each session
and writes a full `FindRequest`. It costs no API money and is frozen in the query file, so
later runs stay deterministic. Real session transcripts of the user are not used (Q8).

### 5.5 Gold: cheap and trustworthy

1. **Source as gold.** The record a query was written from, with paper, section, page, the
   record's `text_sha256`, and for T3 the cell value. $0.
2. **Automatic filters at generation** (local Qwen, $0): the source must answer the query; a T2
   question answerable from title and abstract alone is dropped; content-word overlap between
   query and source above 0.6 triggers one rewrite, and the overlap is stored so results can be
   read by overlap band. A T3 query that contains its value is rejected. T3 values need at
   least three significant characters so that "0.9" cannot match by chance.
3. **Pooled judging** (local Qwen, $0): the top 5 of every variant are pooled per query;
   unjudged records are graded 0 / 1 / 2 against the query. The gold record is judged too: a
   gold record graded 0 is flagged, not silently trusted.
4. **Human spot-check** (the user, about 20 minutes): a 40-row sheet, 5 per type, with query,
   gold text and location; verdict accept / fix / drop. Plus 30 judged pairs to measure
   agreement with the Qwen judge.
5. **Opus adjudication** (phase F4 only): flagged gold, and pairs where Qwen's grade decides a
   gate. At most 150 short calls, hard cap $4.
6. **Real queries** (v1): none were found in alexandria artifacts on this machine. Source: 15–20
   written by the user (Q1) and the `find` query log. They have no source record, so their
   labels come only from pooling and adjudication.

Validity rules for the benchmark itself:
- Human acceptance at least 85 % per type, else that type's prompt is fixed and regenerated.
- Agreement of the Qwen judge with the user: Cohen's kappa at least 0.6 on the 30 pairs, else
  judged metrics are not used for gates until Opus has adjudicated.
- A type on which BM25 has strict hit@1 above 0.90 is marked "too easy" and does not count
  toward a gate until regenerated with a stricter rewrite.

Known bias: queries written by a model from a passage reuse its vocabulary and favour BM25.
The overlap control, T1, T8 and the real queries of v1 are the counterweights. Results on v0
are a lower bound for dense retrieval, and are stated that way.

### 5.6 Metrics and gates

Metrics per target kind:

| Slice | Metrics |
|---|---|
| T1, T2 | strict hit@1/5/10 (the gold chunk), section hit@5/10, Recall@deep, MRR, nDCG@10 (gold 2, same section 1, judged grades where present) |
| T3 | strict hit@5 on the table; **number-hit@5 (shown)**: the gold value appears in the text returned for the top 5; **number-hit@5 (body)**: it appears in the full stored body of the top 5 |
| T4, T7 | object hit@1/5, MRR |
| T5 | section hit@1/5, MRR |
| T6 | paper hit@1/3/10 after grouping, MRR, nDCG@10 |
| T8 | the seed type's metric, for each query variant; reported as the loss against `oracle` |
| all | median and p90 latency, cost per query from I2's ledger |

`deep` is 25: `search()` returns at most 25 hits, so Recall@deep is hit@25 of the returned list.
The fused pool of 50 is not exposed and is not measured.

Statistics: paired bootstrap, 2 000 resamples, fixed seed, 95 % interval. Pooled over about 170
queries a difference under 3 nDCG@10 points is noise; on a slice of 20–40 queries, under about
8 points. Gates are decided on the pooled set; a slice can only veto.

| Gate | Component | Earns its place when | Otherwise |
|---|---|---|---|
| G0 | sanity | BM25 Recall@deep ≥ 0.80 on T2 | fix chunker or tokeniser first |
| G1 | candidate pool | hybrid Recall@deep ≥ 0.90 on T2 and ≥ 0.80 on T3 | read the misses before any model change |
| G2 | dense | hybrid vs BM25: + ≥ 3 nDCG@10 pooled or + ≥ 5 Recall@deep, interval excludes 0; or + ≥ 8 on T8 with no pooled loss | BM25 only; embeddings dropped |
| G3 | rerank | + ≥ 3 nDCG@10 pooled over `hybrid`, interval excludes 0, median latency ≤ 2 s, ≤ $0.005 per query. Read for Nemotron (`hybrid-rerank`) and for Cohere (`hybrid-rerank-cohere`). Default model: Nemotron if it passes, else Cohere if it passes. The other model is the fallback only if its difference to `hybrid` is not negative (interval not below 0). | ship without rerank |
| G6 | query understanding | request vs raw: + ≥ 3 nDCG@10 on T1 + T2, or + ≥ 5 on T8 against `raw_tail`. Read separately: `kinds: by_target` vs `all` shows what knowing the target is worth | the skill searches raw text; if only T8 gains, a request is written only for long needs |
| G7 | mention context for tables and figures | + ≥ 5 hit@5 points on T3 + T4, no slice loses more than 1 | not indexed |
| G8 | cell and sentence picker | number-hit@5 (shown) + ≥ 10 points at the same character budget | tables are returned cut, as today |
| G9 | model extraction (table cards, tuples) | **opens** only if, after G7 and G8, T3 table hit@5 < 0.80 or number-hit@5 (shown) < 0.70 on v1. **Kept** when it adds ≥ 5 hit@5 points on T3 and at least 98 % of kept tuple values are verbatim in their cell | never built |
| G4 | model swap | a second embedder or reranker: + ≥ 5 nDCG@10 pooled | keep the first |
| G5 | replace alexandria's sidecar | §4, step M2 | keep both |

G0–G5 keep their meaning from [IX §6]; this table supersedes the query set described there.

### 5.7 Cost

| Item | Volume | Cost |
|---|---|---|
| Parsing the fold PDFs | from recorded Chandra transcripts, no GPU | $0 |
| Query generation, filters, sessions, judging (local Qwen) | about 600 + 1 600 short calls, about 3 h of GPU | $0 |
| Embedding v0 (I2, OpenAI) | about 0.4 M tokens; most texts are already in the embed cache | < $0.05 |
| Rerank runs, Nemotron free endpoint (3 input forms × 200 queries) | 600 calls | $0 |
| Rerank run, Cohere v3.5 (200 queries × 50 records) | 200 calls | ≤ $0.80 worst case (I2 books $0.004 per call); expected $0.20–0.40 |
| Phase F1 total | | **≤ $1.50**; the run is started with a $1.40 command cap and I2's $2 monthly cap is never raised |
| Claude distillation of 30 sessions (subagent in Claude Code) | — | $0 API |
| Opus adjudication (F4) | ≤ 150 short calls | ≤ $4 |
| v1 embedding (150–300 papers) | 2–4 M tokens | < $0.10 |
| **Whole benchmark** | | **≤ $8, hard cap** |

The Opus price is an estimate carried over from [IX §3]; I2's ledger is the record.

---

## 6. Build plan

Each phase is useful alone. Only F1 (and the parser package) is packaged.

| Phase | Steps | Result | Needs |
|---|---|---|---|
| **F1** | `PKG-20261125-154`: four parser gaps (title, abstract role, short-word diacritics, headings). `PKG-20261125-151`: parse the 28 fold PDFs from transcripts, build the bench corpus, generate the 200 queries with gold, the review sheet. `PKG-20261125-152`: runner, metrics, pooling, Qwen judge, the reranker-input wrapper, report with gates. `PKG-20261125-153`: embed the bench corpus, run BM25 / dense / hybrid / rerank (Nemotron in three input forms, Cohere), judge, write the first table. | Numbers for G0–G3, the rerank default, and the T8 floor and ceiling. Order: 154 → 151; 152 in parallel with both; 153 last. | nothing external |
| F2 | `find` with the request schema, sub-query fusion, grouping by target, the evidence picker; skill text for writing a request; query log; `distilled_claude` for T8. If G3 passed: the default rerank model and the fallback chain in `corpus/rerank.py`. | G6, G8. The skill finds sections, results and figures in one call. | F1 |
| F3 | Mention context for tables and figures; deterministic paper metadata (arXiv id, DOI, year); in-corpus citation edges and `related`. | G7; year facet; citation tool. | F2 |
| F4 | The user's papers into v1; real queries; Opus adjudication; all gates re-read on v1. | Numbers that carry to real use; G9 decided. | Q1, Q2 |
| F5 | Alexandria adapter, M0–M3, gate G5. | One index behind alexandria's agent. | F2; access to alexandria's data (F-Q6) |
| F6, only if G9 opens | Table cards, then verified result tuples, by local Qwen; Claude only for tables Qwen fails. | Cross-paper results queries. | F4 |

GPU: no package in F1 starts Chandra. 151 and 153 use the local Qwen (:9931) only; 152 and 154
need no GPU for their tests.

---

## 7. Open questions (defaults apply unless the user says otherwise)

| # | Question | Default |
|---|---|---|
| F-Q1 | Real queries: no alexandria run artifacts with queries were found on this machine. Will you write 15–20 real ones (one per line), and may `find` keep a local query log? | Yes to both; they enter in F4. Phase F1 does not wait. |
| F-Q2 | Which of your own papers form corpus v1 (folder, about how many)? | Asked again at F4; at least 150 PDFs from one folder you name. |
| F-Q3 | Will you do the 40-row spot-check (about 20 minutes) and 30 judge-agreement pairs? | Yes. Until then every number is labelled "unreviewed". |
| F-Q4 | Index-time result tuples by Qwen or Claude now, or gated? | Gated behind G9; deterministic mention context and the cell picker first. |
| F-Q5 | Who writes the structured request? | The calling Claude Code session through the skill; Qwen only in the benchmark and batch; no paid model. |
| F-Q6 | Alexandria: keep its agents and replace its index through a CLI adapter? And is the legacy data still reachable: the Mac with `/Users/dimi/projects/paper_finder_unscrubbed_backup_20260417/prisma/dev.db`, and the embed / rerank servers at `10.85.56.231:8000`? | Yes to the adapter. Reachability is needed only for M0 and F5; nothing in F1–F4 waits for it. |
| F-Q7 | Bench corpus v0 holds one version per work (28 papers, venue version preferred) instead of all 38 PDFs. | Yes. |
| F-Q8 | Use your real Claude Code session transcripts for long-context queries? | No; synthetic sessions only. |
| F-Q9 | Budget: $8 cap for the whole benchmark, ≤ $1.50 in phase F1, no Opus before F4. | Confirmed. |
| F-Q10 | The proposed default reranker is a free OpenRouter endpoint. Its rate limits and data-retention terms were not checked. Is it acceptable to send record text of your own, possibly unpublished, papers to it? | For the bench (published papers): yes. For your own corpus: Nemotron only if you say so; otherwise Cohere, or no rerank. |

## 8. Not verified

- That local Qwen writes long sessions realistic enough to stress distillation. The `oracle`
  and `raw_tail` variants bound the answer either way.
- The Opus price.
- That alexandria's Discovery agent works well without claims on corpus papers; M2 shows it.
- The count of eligible tables, figures and equations in the 28 papers; a type may fall short
  of its target and is then reported short.
- The details of alexandria's original loop at `b8e30aa` (§4.1): taken from the orchestrator's
  summary. That the Mac and `10.85.56.231:8000` are reachable.
- Rate limits and data terms of the free Nemotron endpoint; whether it applies its own prompt
  template.
- The quick-eval numbers in §9.1 are single runs on 20–30 hand-written queries.

Resolved since the first version: I2's interface (see the top of this document).

## 9. Measured

### 9.1 I2 quick eval (not findbench; orientation only)

Source: `/home/dimi/dev/paperparse-recovery/i2-work/eval/` (`run_eval.py`, `queries.json`,
`queries_hard.json`, `results-*.json`). 38-paper corpus (both versions of 10 works), 30 easy and
20 hard hand-written queries, gold by regular expression on the hit text, one run, no intervals.

| Variant | MRR@10 easy (30) | MRR@10 hard (20) | Note |
|---|---|---|---|
| bm25 | .906 | .879 | |
| dense (text-embedding-3-small) | .961 | .929 | |
| hybrid (RRF k = 60) | 1.000 | .908 | below dense on the hard set |
| hybrid + `cohere/rerank-v3.5` | .961 | .967 | about 0.8 s per query |
| hybrid + `qwen/qwen3-reranker-8b` | .983 | .942 | about $0.005 per query |
| hybrid + `nvidia/nemotron-3.5-rerank-8b:free` | .983 | .967 | hit@5 1.0 on both sets, $0, about 1.5 s per query |

Reading: on 20–30 queries a difference of .02–.03 MRR is one or two queries; these numbers rank
nothing reliably. They support two cautious statements: dense helps over BM25, and Nemotron is
not worse than Cohere at no cost. Hence the proposal (Nemotron default, Cohere fallback), to be
confirmed or dropped by G3 on findbench. `qwen3-reranker-8b` is not carried into F1: it is the
most expensive and not better here.

### 9.2 findbench (filled by `PKG-20261125-153`; do not guess)

| Variant | T1 | T2 | T3 hit@5 / number-hit@5 | T4 | T5 | T6 | T7 | T8 raw / qwen / oracle | pooled nDCG@10 | median latency |
|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | | | | | | | | | | |
| dense | | | | | | | | | | |
| hybrid | | | | | | | | | | |
| hybrid-rerank (Nemotron, plain) | | | | | | | | | | |
| hybrid-rerank-labelled (Nemotron) | | | | | | | | | | |
| hybrid-rerank-alex (Nemotron) | | | | | | | | | | |
| hybrid-rerank-cohere (plain) | | | | | | | | | | |

| Gate / decision | Result | Evidence |
|---|---|---|
| G0 | | |
| G1 | | |
| G2 | | |
| G3 (Nemotron) | | |
| G3 (Cohere) | | |
| Rerank default and fallback | | |
| Reranker input form | | |
