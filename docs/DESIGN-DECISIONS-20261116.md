# paperparse — Architect decisions of 2026-11-16 (§32)

Status: binding. The user delegated decision authority to the architect ("have the
architect figure it out; harness the vlm as much as possible"). `PKG-20261116-30-config-
vlm-first` appends this file verbatim to `/home/dimi/dev/paperparse/docs/DESIGN.md` after
the VLM-first addendum (§20–§31). Where §32 conflicts with §0–§31, §32 wins.

## §32 Decisions

### §32.1 LLM time is a guide, not a cap
The "about 3 minutes per paper" figure is a guide value. Defaults favour accuracy and
robustness: per-block layout output, second pass on, table consistency check on, insights
with thinking. Cost is measured and reported per stage (package 29); cheaper settings
exist as config knobs and are adopted only through the tuning protocol (§28), never by
assumption. Expected cold cost with these defaults: about 6–9 minutes for a 15-page paper.

### §32.2 More VLM passes (amends §22, §23.2, §26)
- **Second pass budget:** `second_pass.max_calls_per_paper` default is 30 (was 10). The
  order check and the role check are the adjudication mechanism whenever rules and the VLM
  disagree; no rule may be added to settle such a disagreement.
- **Table consistency check (replaces the conditional re-ask of §23.2 step 3):** every
  table is transcribed twice from different views and the two results are compared.
  1. First transcription: the per-page call of §23.2 step 1.
  2. Second transcription, one call per table: a crop of the table when stage 4 gave a
     rough box (box expanded by `tables.crop_margin_frac` of the page size on each side,
     rendered at `tables.crop_dpi`), otherwise the whole page at `tables.verify_page_dpi`;
     the prompt names the table by its label and caption start and asks for that one table.
  3. Both versions are grounded (§23.2 step 2). They **agree** when `n_rows` and `n_cols`
     are equal and at least `tables.agree_frac` of the cell positions occupied in either
     version hold lenient-equal text in both.
  4. Agree → the first version is kept. Disagree → the version with the higher grounded
     share of cells is kept (tie: the first), the table gets the flag `inconsistent`, and
     a `table_inconsistent` diagnostic (warn) is emitted. A failed second call leaves the
     first version in place with the flag `unverified`.
  Config (replaces `tables.reask` and `tables.reask_grounded_frac`):
  `tables.consistency_check = true`, `tables.agree_frac = 0.95`,
  `tables.verify_page_dpi = 250`; `tables.crop_margin_frac = 0.08` and
  `tables.crop_dpi = 250` stay.
  The quality summary counts `tables_inconsistent`.
- Unchanged and confirmed as VLM-driven: page layout (roles, order, continuation, floats),
  equation LaTeX with retry, reference splitting and field parsing, unresolved-citation
  resolution, author-grid reading, insights.

### §32.3 Thresholds that reference rule confidence
With non-deterministic rule confidences capped at 0.6 (§20 P7), every place that compares
a rule confidence for "is this a confident rule guess" uses `second_pass.disagree_conf`
(default 0.6). In particular the `role_disagreement` diagnostic of the page-layout stage is
emitted when the losing rule role had `role_conf ≥ second_pass.disagree_conf` (the value
0.8 written in PKG-20261116-18 is superseded by this).

### §32.4 Test split stays as it is
The six test papers are kept although the test split was not blind while package 17 was
validated. Rationale: the rules validated then are now demoted to low-confidence priors or
removed (packages 32, 36); the test split is blind from now on (runner-enforced); and the
generalization set, which nobody has seen, is the primary overfitting detector. If the
milestone-0 gap dev − test is smaller than dev − gen by more than 3 points overall, the
test split is treated as contaminated: it is merged into dev and six reserve papers
(verified by the acquire tool, never inspected) form a new test split.

### §32.5 PDFs without LaTeX source
Out of scope for automatic gold. The generalization set covers unusual layouts through
non-standard LaTeX classes only. Hand-made gold for Word-produced or scanned PDFs is a
later, separate effort and does not block this run.

### §32.6 No LLM means no tables
Confirmed. Without an LLM the pipeline produces no `Table` objects and emits
`tables_skipped_no_llm`; table text then stays in the flow as ordinary blocks. The
no-LLM mode is a degraded fallback, not a supported product mode.

### §32.7 Nothing is blocked on the user
Every open question of this run is decided here or in §20–§31. A worker who finds a new
genuine ambiguity stops and reports to the architect, who decides.
