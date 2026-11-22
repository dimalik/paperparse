# paperparse — Design addendum: VLM-first pipeline and tuning protocol (§20–§31)

Status: architect revision of 2026-11-16 after three user decisions and one review:
1. "I would opt for more vlm processing than hacking ad hoc rules for specific pdf."
2. "We need to optimize the vlm path (maybe with some nudge from other layers) but not put
   patches on patches on patches until we create a test set where we get 100% but have 0%
   generalization."
3. Tables and figures: "everything should only come from the vlm here … trying to figure
   out coordinates for figures/tables is insane."
4. Reviewer verdict on packages 01–17/28 (changes required): wrong furniture gold, a
   benchmark fitted to the baseline, grounding inside words, unverified derived strings,
   bbox leftovers, layout constants and confidences tuned on single documents.

`PKG-20261116-30-config-vlm-first` appends this file verbatim to
`/home/dimi/dev/paperparse/docs/DESIGN.md`. **Precedence:** where §20–§31 conflict with
§0–§19, the addendum wins. Replaced or amended: §0 P4 (→ §20); §5.3 (→ §20 P12); §6.5
region candidates (removed); §7 (→ §21, full replacement); §8.1–8.3 (→ §23); §10–§11
(→ §24); §12 I3 and a new I9 (→ §23.4); §13 budget (→ §25); §14 (→ §26); §16.4–16.8
(→ §27); §17 (→ §28, §29).
Unchanged and binding: P1–P3 (characters only ever come from the text layer; the VLM/LLM
references ids; model strings are grounded to source or flagged), the Document model (§3),
extraction (§4), canonical text (§5.1–5.2), caching (§13).

---

## §20 Revised principles

- **P4′ — VLM first, rules as priors and fallback.** The VLM is the primary authority for
  block roles, reading order, continuation/merging of blocks, equation detection, and
  everything about tables and figures. Rule layers (segmentation, rule roles) exist to
  (a) create stable block ids, (b) supply priors and hints inside prompts, and (c) be the
  fallback when there is no LLM or the output is invalid.
- **P7 — Protected deterministic roles.** Only these rule decisions override the VLM, and
  only at rule confidence ≥ `page_layout.protect_conf`: `watermark` (rotated stamps),
  `page_number`, recurring `page_header`/`page_footer`, `figure_caption`/`table_caption`
  from the caption regex, and `heading` matched to the PDF outline (TOC). Every other rule
  role carries a confidence ≤ 0.6.
- **P8 — Validity checks stay.** A VLM answer is used only if it references known ids and
  the reading order is a valid permutation of the page's flow blocks (after the documented
  repairs). VLM text never becomes document text except: math LaTeX, insight statements,
  and table cells that could not be grounded (kept, flagged `grounded=False`, counted).
- **P9 — Segmentation may over-segment freely.** Block ids are frozen after stage 2; the
  VLM repairs over-segmentation with continuation flags. Under-segmentation cannot be
  repaired and is the one thing segmentation must avoid.
- **P10 — No paper-specific logic.** No code path, prompt rule or threshold may exist
  because of one paper. Unavoidable heuristics are config knobs with generic defaults (§26).
  The tuning protocol (§28) and an automated check enforce this.
- **P11 — No figure/table coordinates.** Nothing in the pipeline or the benchmark depends
  on a figure or table bounding box. No drawing/image clustering, no box fusion, no
  geometric word-to-cell assignment, no box scoring. A rough VLM box may be stored as
  approximate metadata only.
- **P12 — Grounding respects token boundaries.** `ground` never matches inside a word or a
  number: an exact match must start and end at an alphanumeric boundary of the source
  ("2017" does not ground in "20171", "Li" does not ground in "Linear").
- **P13 — The benchmark is never fitted to a system.** No test is dropped, rewritten or
  re-tagged because a baseline or the pipeline fails it. A baseline score is never an
  acceptance oracle. Sanity gates may only detect generator bugs (§27.4).

## §21 VLM page-layout pass, version 2 (replaces §7)

One call per page that has a native text layer and ≥ 1 block (`stage="page_layout"`,
no-think, temperature 0).

**Messages** (static part first for prompt caching):
- system: role glossary; the rules — use only the given ids; list every id exactly once;
  flow blocks in human reading order (finish a column before the next; a full-width block
  splits the columns above and below it; a float box such as an algorithm goes after the
  paragraph it interrupts); captions, table text, text inside figures, footnotes, headers
  and footers are listed with their role but are not part of the reading order; never
  transcribe text; the guesses in the list may be wrong or missing. Any example in a prompt
  is invented, never taken from a benchmark paper.
- user: the page image (`layout_dpi`), then one line per block in rule order:
  `b012 | x0,y0,x1,y1 | col=1 | size=M bold | guess=paragraph(0.5) | "head … tail"`.
  Box normalized 0–1000 (block boxes come from the text layer and are exact). `guess=?`
  when the rule role is `unknown`. `col` omitted for spanning blocks. Optional hint tokens:
  `math` (high share of math glyphs), `sup-start` (starts with a superscript marker).
  Text = first `page_layout.text_head_chars` + " … " + last `page_layout.text_tail_chars`
  characters of the canonical text.

**Output** (grammar-constrained JSON; every id is an enum of the page's ids), default
variant `page_layout.output = "per_block"`:
```json
{"blocks":[{"id":"b000","role":"heading","level":1},
           {"id":"b001","role":"paragraph"},
           {"id":"b002","role":"paragraph","cont":true}],
 "floats":[{"kind":"figure","label":"Figure 1","caption_ids":["b007"],
            "content_ids":["b005","b006"],"panels":["a","b"],"bbox_2d":[x0,y0,x1,y1]}]}
```
`blocks[].id` and `role` are required; `level` (headings, 1–4) and `cont` (only ever
`true`) are optional. Array order = reading order for flow blocks. `floats[].kind` ∈
figure | table | algorithm; `kind`, `caption_ids`, `content_ids` are required (lists may be
empty); `label`, `panels`, `bbox_2d` are optional. `content_ids` = the blocks whose text is
inside the float (figure text, table text, algorithm lines). `bbox_2d` is a rough box,
stored as approximate metadata; nothing depends on it (P11).
Second variant `page_layout.output = "split"` (cheaper; for the tuning loop):
`{"order":[flow ids], "roles":[{"id","role","level"?} for every non-paragraph block],
"cont":[ids], "floats":[…]}`; a block absent from `roles` is a paragraph.

**`cont` semantics.** `cont: true` on block B means "B continues the same logical unit as
the nearest preceding block in the list that has the same role" (for the first such block
on a page: the last block of that role on the previous page). It covers: a paragraph
continuing across a column or page break; a paragraph the segmenter split (including a
bold run-in head separated from its paragraph — both get role `paragraph`, the body gets
`cont`); the pieces of one display equation, including a separate equation-number block;
the lines of one algorithm box; a reference entry or footnote continuing; a caption split
in two.

**Known segmenter failure shapes the VLM pass fixes:**
- a full-width table read as two columns → its blocks become `table_body` / float
  `content_ids`; the table itself is transcribed from the image (§23.2), so the wrong
  block/column structure is irrelevant;
- bold run-in heads split from their paragraph → `paragraph` + `cont`;
- author grids split into cell lanes → all `author_info`; the metadata stage reads the grid
  from the image (§24);
- algorithm boxes and multi-line display math over-segmented → same role + `cont`, plus an
  `algorithm` float for boxes;
- text inside figures → `figure_text` / float `content_ids`;
- stray one- or two-character math fragments → the role of the unit they belong to + `cont`.

**Validation and repair** (P8): unknown ids dropped; a duplicate id keeps its first
occurrence; a missing id gets its rule role and is inserted right after its rule-order
predecessor. If more than `page_layout.max_missing_frac` of the ids are missing, or the
JSON is truncated, retry once (`attempt=1`, doubled `max_tokens`), then fall back to rules
for the page (`page_layout_fallback`). Pages with more than
`page_layout.max_blocks_per_call` blocks are split at a zone boundary into two calls with
the same image.

**Role policy** (`role_policy`, default `"vlm"`): the VLM role wins unless the block's
rule role is protected (P7); the losing role goes to `role_alt`; `role_source` records the
winner. A block listed in a float's `content_ids` whose role is a flow role gets
`figure_text` (figure), `table_body` (table) or `algorithm` (algorithm). `"hybrid"`: the
VLM wins only where the rule confidence is below `page_layout.hybrid_conf`. `"rules"`:
rule roles win; `unknown` blocks take the VLM role.

**Order policy** (`order_policy`, default `"vlm"`): the VLM order of flow blocks is used
whenever it is a valid permutation after repair. `"hybrid"`: additionally requires
non-decreasing top-y within each column (else rules). `"rules"`: rule order.
A difference from the rule order emits `order_disagreement` (info) and feeds §22.

**Fallback without LLM**: rule roles (`unknown` → `paragraph`), rule order, no floats
other than what the caption blocks imply (§23).

## §22 Second focused pass (`layout/second_pass.py`, called by stage 4)

Purpose: spend a little more VLM time exactly where the first pass is uncertain, instead
of adding rules. Controlled by `second_pass.*` (§26); total calls per paper are capped.

- **Order check** — trigger: the page has a multi-column zone and the first-pass flow
  order differs from the rule order. Call: page image + the flow blocks only (id, box,
  first 50 characters) + the two candidate orders ("A" = first pass, "B" = rules) →
  `{"order":[ids]}`. The answer is used if it is a valid permutation of the page's flow
  ids; otherwise the first-pass order stands. Diagnostic `order_second_pass` (info) records
  which candidate it matched (A, B, or neither).
- **Role check** — trigger blocks: (a) first-pass role `other`; (b) ids repaired as
  missing; (c) non-protected blocks where a rule guess with confidence ≥
  `second_pass.disagree_conf` and the VLM disagree on flow vs. non-flow. Trigger blocks of
  a page are grouped by proximity into at most `second_pass.max_regions_per_page` crop
  regions (union of the trigger blocks' text-layer boxes, expanded by
  `second_pass.crop_margin_frac`). Call: the crop at `second_pass.dpi` + every block
  intersecting the crop (id, box relative to the crop, text head) → roles (+ `cont`) for
  the trigger ids only. The second answer is final (protected roles excepted).
- Calls stop when `second_pass.max_calls_per_paper` is reached (`second_pass_budget`, info).

## §23 Floats and verification (replaces §8.1–§8.3 and §12 I3)

### §23.1 Figures — entirely from the VLM, no geometry
A Figure is built from each `figure` float of stage 4: `page`; `caption_block_ids` =
the float's caption ids; `caption_text` = canonical text of those blocks (text layer, so
exact); `label`/`number` parsed from the caption text by the caption regex (the VLM's
`label` is used only when there is no caption block); `text_block_ids` = `content_ids`
(those blocks have role `figure_text` and are out of the flow); `panels` = one `Panel` per
VLM panel label with a zero box; `bbox` = the rough VLM box converted to points, or
`(0,0,0,0)` when absent; `bbox_source = "vlm"`. A `figure_caption` block that no float
claims still yields a Figure (caption, label, page; no content). No image/drawing
clustering, no box fusion, no snapping.

### §23.2 Tables — entirely from the VLM, exactness by post-hoc grounding
1. **Transcription call**, one per page that has ≥ 1 `table` float or `table_caption`
   block: the page image at `tables.page_dpi` plus the list of that page's table caption
   blocks (`id | text head`). The VLM returns every table on the page:
   `{"tables":[{"caption_id": <caption block id or "none">, "label": str, "n_rows": int,
   "n_cols": int, "header_rows": int, "cells":[{"r","c","rs","cs","text"}]}]}` — cells in
   row-major order, a spanning cell listed once at its top-left position, empty cells
   omitted, cell text written as plain printed characters (no LaTeX, no Markdown).
2. **Grounding** (`ground_cell`): each cell string is snapped to whole words of that
   page's text layer and replaced by the exact source string:
   (a) a contiguous run of words within one text-layer line whose squash form equals the
   cell's squash form; else (b) the cell's tokens split into ≤ `tables.max_cell_lines`
   consecutive chunks, each matching such a run (multi-line cells; chunks joined by a
   space); else (c) `ground_short(cell, line_text)` over the lines, the result widened to
   whole words. Search scope: first the lines of the table's `content_ids` /
   `table_body` blocks, then all lines of the page. Among several matches prefer words not
   yet used by another cell of the same table. The digit rule applies in every step: the
   digit sequences of the cell and of the grounded text must be equal.
   Grounded cell: `text` = source string, `word_ids` = the words, `bbox` = their union,
   `grounded=True`. Otherwise the VLM string is kept with `grounded=False` and the table
   gets the flag `ungrounded_cells:<n>`; these are counted in metrics.
3. **Optional re-ask**: when a table's grounded share is below
   `tables.reask_grounded_frac` and stage 4 gave a rough box, re-transcribe that one table
   from a crop (rough box expanded by `tables.crop_margin_frac`, `tables.crop_dpi`), naming
   its label; keep whichever version has the higher grounded share. Still VLM-only.
4. Blocks at least `tables.body_word_frac` of whose words are used by grounded cells of a
   table get role `table_body` (they leave the flow even if stage 4 missed them).
5. `Table.bbox` = union of the grounded cells' word boxes (exact, derived after the fact),
   else the rough VLM box, else `(0,0,0,0)`. `structure_source = "vlm"` always.
6. No LLM → no tables (`tables_skipped_no_llm`, warn). There is no rule grid, no
   word-to-cell geometry, no rule-line or drawing-cluster table detection.

### §23.3 Equations and algorithms
Equation detection = blocks with final role `equation` (VLM-decided); pieces joined by
`cont` form one equation. LaTeX comes from a crop of the equation's blocks (their
text-layer boxes); when the loose glyph validation fails, re-ask once. Algorithms = blocks
with role `algorithm` joined by `cont`, kept in the flow as one unit, rendered from
text-layer lines.

### §23.4 Verification of derived strings (I3 replaced, I9 new)
- **I3′ `table_cell_ungrounded` (error):** for a cell with `grounded=True`: `word_ids` is
  non-empty, every word is on the table's page, and `text` equals the line-aware join of
  those words. A word may belong to several cells (`table_word_reuse` no longer exists).
  Cells with `grounded=False` are legal and counted (`table_cells_ungrounded`).
- **I9 `derived_text_mismatch` (error):** every string derived from blocks must still be
  derivable from the text layer:
  - `Figure.caption_text`, `Table.caption_text` = the canonical texts of their caption
    blocks joined by a space (empty when there are none);
  - `Section.title` (prefixed by `number` when set) squash-equals its heading block's text;
  - `Footnote.text`: its squash form is a suffix of the squash form of the joined texts of
    its blocks, and the removed prefix is at most 8 characters (the marker);
  - `Reference.raw`: its squash form is contained in the squash form of the joined texts
    of its blocks;
  - `Reference.fields`: every non-empty field has a span in `field_spans` with
    `raw[s:e] == value` (one span per author); the only exception is `url`, which may
    instead equal the URI of a link annotation;
  - `Metadata.title` = `join_lines` of its title blocks' texts;
  - `Author.name`: `spans["name"]` exists and the block slice equals the name;
    `Author.email` when set: `spans["email"]` exists and either the slice equals the
    email, or the slice equals the email's local part and the email's domain occurs in
    that block's text (expanded group); each affiliation's squash form is contained in the
    squash form of some `author_info` or page-0 `footnote` block;
  - `Equation.glyphs` squash-equals the joined texts of the block chain starting at
    `block_id` and following `continues_to` while the role stays `equation`;
  - `CitationMention.text`, `XRef.text`: equal to the block slice (already I7).

## §24 Text-level stages (amends §10–§11)

- **References**: entry splitting by a text-only LLM call over the reference lines (line
  ids in, start-line ids out); link destinations and label-regex matches are passed as
  hints and are the fallback. Field parsing unchanged (grounded with `ground_short`).
- **Citations**: PDF links first, citation-syntax regex second (both generic); mentions
  still unresolved go to one text-only LLM call that picks a reference id (enum) or null.
- **Metadata**: the author call is multimodal — a crop of the top of page 0 down to the
  first heading/abstract block, plus the author block texts with ids — so author grids are
  read visually; every string is still grounded.

## §25 Expected LLM cost (cold cache; estimates until measured)

| Stage | Calls | Seconds per call | 15-page paper |
|---|---|---|---|
| page_layout (per_block) | 1 per page | 8–10 | 120–150 s |
| second pass | ≤ 10 per paper | 3–6 | ≤ 45 s |
| tables | 1 per page with tables (+ ≤ 1 re-ask per table) | 10–20 | 40–80 s |
| equations | 1 per display equation (+ ≤ 1 retry) | 2–4 | 20–40 s |
| references | 1–2 split + 1 per 10 entries | 5; 8–10 | 35–50 s |
| citations | 0–2 per paper | 4–6 | ≤ 12 s |
| metadata | 1 per paper | 4–6 | 5 s |
| insights | 1 per paper | 25–60 | 25–60 s |
| figures, footnotes, flow | 0 | — | 0 |

Total ≈ 5–7 min for a 15-page paper, ≈ 3–4 min for an 8–10-page paper, against a guide
value of about 3 minutes per paper. Levers, in order: `page_layout.output = "split"`
(≈ −3 s/page), `insights.think = false`, a lower `second_pass.max_calls_per_paper`. Which
levers to pull is decided from benchmark measurements under §28. Every stage records
calls/tokens/seconds in `PipelineInfo.llm_stats`.

## §26 Config (amends §14) — every heuristic number is a knob with a generic default

```
role_policy: "vlm"            # vlm | hybrid | rules
order_policy: "vlm"           # vlm | hybrid | rules
page_layout:  variant "prior=role+order", output "per_block", protect_conf 0.9,
              hybrid_conf 0.6, max_missing_frac 0.2, max_blocks_per_call 120,
              text_head_chars 70, text_tail_chars 40
second_pass:  enabled true, order_check true, role_check true, disagree_conf 0.6, dpi 200,
              crop_margin_frac 0.15, max_regions_per_page 2, max_calls_per_paper 10
tables:       page_dpi 200, max_cell_lines 4, reask true, reask_grounded_frac 0.9,
              crop_margin_frac 0.08, crop_dpi 250, body_word_frac 0.6
equations:    min_validation 0.6, retry true
references:   llm_split true, split_lines_per_call 120, batch_size 10, retry_ungrounded_frac 0.3
citations:    llm_resolve true, max_resolve_calls 2, max_candidates 40
metadata:     use_image true
layout:       (knobs of the segmentation and rule-role layers; filled by PKG-…-32)
```
(`table_dpi` of §14 is superseded by `tables.page_dpi`.)

## §27 Evaluation

### §27.1 Three tiers (amends §16.8) — enforced by the runner

| Tier | Split | Papers | What the runner writes | Used for |
|---|---|---|---|---|
| dev | `dev` | 12 | everything: documents, failures, per-test results | iteration |
| test | `test` | 6 | aggregates only: overall, by test type, by tag. No documents, no failure listings, no per-test results, no per-paper breakdown | milestone checks |
| generalization | `gen` | ≈ 10, styles and fields absent from dev | aggregates only: overall, by test type, by `style:` tag | overfitting detection |

The test split is blind from now on: nobody opens test-split documents, tests or
failures; generators run on it unattended. The generalization set is built with the same
gold pipeline, unattended (no spot-fixes, no overrides, no review artifacts), and lives in
`bench/gold_gen/`. A test or generalization paper whose details must be inspected (e.g. a
crash that cannot be reproduced elsewhere) is **burned**: moved to dev and replaced from
the reserve list; the burn is logged. Limitation: PDFs produced without LaTeX have no
source, hence no automatic gold; "non-LaTeX-looking" layouts are covered through
non-standard LaTeX classes only.

### §27.2 No bounding-box scoring (amends §16.4–§16.6)
- `figure` tests have params `label`, `caption_start` only and pass when a Figure with
  that label exists on that page and its caption starts with `caption_start`.
- `FigureBox`, `Overrides.figure_bboxes`, figure-box proposals, review PNGs, IoU
  sub-checks and the metrics `figure_iou_mean` / `figure_recall@0.5` are removed;
  `figure_recall` (label + page) replaces them. Target bar: `figure` tests ≥ 95%.
- The `across_float` tag is derived from located caption and footnote locations only.
- New integrity metric: `table_cells_grounded_rate`.

### §27.3 Furniture gold (`region_not_flow`)
- Params: `page` (0-based) and `bbox`; the scorer looks only at flow blocks of that page.
- A margin line is furniture only if (a) its text with digits replaced by `#` recurs on
  ≥ T pages (`T = max(2, min(3, n_pages))`) **at the same vertical position** (centre y
  within half a line height), and (b) it lies entirely outside the page's body extent
  (from the top of the first to the bottom of the last body-size line of ≥ 25 characters).
  arXiv-stamp lines qualify by pattern.

### §27.4 Cross-block tests and sanity gates (P13)
- `text_present` and `order` tests are also emitted for strings/pairs whose location spans
  two source blocks; they carry the tag `cross_block`.
- The only sanity gate: `pymupdf_raw` must pass ≥ 99% of `text_present` tests **not**
  tagged `cross_block`; a failure there indicates a generator bug to investigate. No other
  baseline number is a criterion, and no test is removed because a system fails it.

### §27.5 Other generator decisions
- **Body-only pairs:** a (paper, pdf) pair is usable when its body coverage (located
  non-appendix fragments / all non-appendix fragments) is ≥ 0.85; appendix coverage is
  recorded separately and a pair with appendix coverage < 0.5 is tagged `body_only`. Same
  rule for every pdf_id.
- **`top_heading` is not generated** (gold header-row detection is weak); `left_heading`
  and the four neighbour relations stay. The scorer keeps supporting the key.

## §28 Tuning protocol (binding for every tuning change, package and TUNING.md)

1. **No single-paper justification.** A change to code, prompt or threshold needs a
   generic rationale written in the ledger ("what class of documents, why it holds in
   general"). "Fixes paper X" is not a rationale.
2. **Accept on dev aggregates.** A change is accepted only if, on dev, the overall pass
   rate does not drop, the targeted test type or tag improves by ≥ 2 percentage points (or
   overall by ≥ 0.5 point), and no test type with ≥ 50 tests drops by more than 1 point.
   One change per run; always `compare` with the current best run.
3. **Milestones on test + generalization.** Test and generalization are run only at
   milestones: once for the v1 baseline, then at most once per 5 accepted changes. Between
   milestones nobody runs them.
4. **Gap reporting.** Every run report states the dev-minus-test and dev-minus-gen gaps of
   the latest milestone (overall and per test type), with the milestone's run ids.
5. **Overfitting flag.** At a milestone, the batch since the previous milestone is flagged
   `overfit` if dev improved by ≥ 2 points overall while test or generalization improved
   by less than a quarter of that, or if either regressed by more than 0.5 point overall
   (or 2 points in a type with ≥ 50 tests). A flagged batch may not be extended: its
   changes are reviewed and those whose generic rationale does not hold are reverted
   before any further tuning.
6. **Order of preference for fixes:** (i) prompt wording or output format of an existing
   VLM call; (ii) an additional or better-targeted VLM pass; (iii) a generic signal passed
   to the VLM as a hint; (iv) a new or changed rule — only with a written generic
   rationale and a config knob. Stacking a rule on a rule to handle an exception is not
   allowed; remove or generalize the first rule instead.
7. **No paper- or venue-specific branches** in `src/paperparse/` outside `bench/`: no
   paper ids, arXiv ids, titles, author names or style names in code. Enforced by
   `tests/test_no_paper_specific.py`.
8. **Prompts contain no benchmark content.** Enforced by the same test.
9. **Ledger.** `docs/TUNING.md` keeps a table: run id, change, rationale, dev delta,
   accepted/rejected, milestone results, flags.
10. **The benchmark is not tuned** (P13): gold, tests and scorer change only to fix
    generator or scorer bugs, with a regression test, never to raise a score.

## §29 Finetuning data hygiene (design notes only; amends §17.3)

Training data never includes test or generalization papers and should not be the dev
papers either: it comes from a larger auto-generated pool (arXiv source → LaTeXML gold →
alignment, coverage-filtered, unattended), disjoint by arXiv id from all three bench
tiers. Dev may be used for early stopping; test and generalization only for final reporting.

## §30 Status of the rule layers (packages 16 and 17)

They are the prior/fallback layer and are frozen: no further threshold tuning, no new
special cases. `PKG-20261116-32-layout-simplify` moves all layout constants into
`layout.*` config knobs, demotes non-deterministic rule confidences to ≤ 0.6, removes
document-shaped special cases from the role rules, and removes `RegionCandidate` /
`ctx.candidates`. `PKG-20261116-36-segment-prune` (after the VLM pass exists) removes the
segmentation features that the VLM pass makes unnecessary: wide-gap cell lanes,
label/hanging-indent handling, equation-number attachment, caption-tail absorption, slab
refinement.

## §31 Run-order summary of the revision

Review fixes and contracts: `35` → `30` → `32`; `40`; bench `34` → `37` → `38` → `39`.
VLM pipeline: `18` → `31`; then `19`–`27`; `36` after `18`, `23`, `31`, `39`.
Evaluation: `33` → `29`.
