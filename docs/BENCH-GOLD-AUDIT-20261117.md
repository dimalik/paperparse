# Bench gold audit — 2026-11-17 (PKG-20261117-45)

Three classes of failing dev tests were suspected of being generator bugs: the gold states
something the scored PDF does not print. Every check below compares a gold / test string
with the **text layer of the scored PDF** (`pdf.extract` atoms, `bench.locate`); no
system output was used to decide anything. Dev only (fold A); test and gen were
regenerated unattended and are reported as aggregates (§27.1).

Rule (P13, §28 item 10): the benchmark changes only for generator bugs, never to raise a
score. Each fix below is one generic rule, the same for every paper and every `pdf_id`.

## Summary

| # | hypothesis | verdict | dev tests affected (before) | fix |
|---|---|---|---:|---|
| H1 | citation text not printed as in the gold (other version's numbers, LaTeXML's author-year rendering) in `table_cell` params | **confirmed** | 32 `table_cell` tests (44 params) | neighbour holding a citation emitted only if printed on the table's page |
| H1b | `ref_count` on a pair whose PDF prints another number of references | **confirmed (1 pair), fix not applied** | 1 `ref_count` test | the package's rule removes 14 / 19 dev `ref_count` tests (74 % > 15 % STOP bar); open |
| H2 | duplicated math (MathML text + TeX) in `table_cell` params | **confirmed** | 14 `table_cell` tests | `<math>` of any class in a table cell is math at extraction; TeX guard in `_cell_text` |
| H3 | heading titles located at a prose occurrence | **confirmed (partly)** | 7 `heading` tests, 8 heading `order` pairs | heading location must start a text line (after an optional printed section-number token); `in_section` tests only name sections with a heading test |

## H1 — citation numbers from another version (confirmed)

**Defect.** The gold is built from the arXiv LaTeX source; a table cell that contains a
citation keeps its visible text ("ByteNet [18]"). A venue (or other-version) PDF numbers
its bibliography differently, so the printed cell reads another number. The cell itself
was already safe (a `table_cell` test is emitted only when `locate_words` finds the full
cell text on the caption page), but the **neighbour values** (`left`, `right`, `up`,
`down`, `left_heading`) were copied from the gold without any check.

**Count (dev, before).** 32 `table_cell` tests carry 44 neighbour params whose gold cell
contains a citation (U+FFFB) and whose text is not found on the table's page by
`locate_words`, in 6 pairs: he2016-resnet venue 14, vaswani venue 8, devlin arxiv 3 /
venue 3, elmo arxiv 2, sbert arxiv 2. The arXiv cases are the same defect in another
form: LaTeXML renders an author-year `\citep` without its brackets, so the gold reads
"ELMo Peters et al. (2018a)" / "SVR Misra et al. (2016)" while the PDF prints
`ELMo (Peters et al., 2018a)` / `SVR (Misra et al., 2016)` (and `♦` for gold `♢`).

**Examples (text layer).**
1. `vaswani2017-attention/venue`, Table 2, page 7: tests `44837a977980` and
   `993fb14894fa` expect `left` / `left_heading` = "ByteNet [18]" and
   "ConvS2S Ensemble [9]". The page prints `ByteNet [15]` and `ConvS2S Ensemble [8]`; the
   arXiv PDF prints `ByteNet [18]` (page 7) — the numbers belong to the arXiv version.
2. `he2016-resnet/venue`, Table 6, page 6: tests `40ebdf9455ca` and `fe1d5d16a599` expect
   `left_heading` = "FitNet [35]"; the page prints `FitNet [34]`.

**Fix (`bench/testgen.py`, `_Gen._cells.value`).** A neighbour value whose gold cell
contains a citation marker is emitted only when `locate_words(value, page)` finds it on
the table's page of the scored PDF; otherwise the key is dropped and a review note
(`table_cell: … with citation not printed on page N`) is recorded. The neighbour lookup
does not walk on past the dropped cell (the scorer's `tablegrid.neighbour` would not
either). Regression tests on an invented table PDF printing `Gizmo [6]` vs gold
`Gizmo [7]`: `test_table_cell_citation_neighbour_dropped_when_not_printed`,
`test_table_cell_citation_neighbour_kept_when_printed`.

**After.** 0 dev neighbour params with an unprinted citation; dev `table_cell` count
unchanged (1 415: 46 ids changed because a key was dropped).

### H1b — `ref_count` (confirmed for one pair; package rule not applied)

`he2016-resnet`: the venue PDF prints reference labels `[1]`…`[49]` (49 entries), the
arXiv PDF `[1]`…`[50]`; gold has 50. The venue `ref_count` test (`n = 50`) is therefore
not satisfiable. The package's rule ("emit `ref_count` only when every gold reference is
located in that PDF") was measured on dev before applying it: only 5 of 19 dev pairs
locate every reference (reference location by title / first words is a weak proxy —
resnet arxiv prints all 50 but 3 are not located), so the rule would remove **14 / 19**
`ref_count` tests (74 %), far above the package's 15 % STOP bar. **Not applied; open for
the architect.** A narrower generic candidate (not implemented): for a numbered
bibliography, emit `ref_count` only when the largest printed reference label at a line
start in the PDF equals the gold count.

## H2 — duplicated math in cell text (confirmed)

**Defect.** LaTeXML emits math it could not parse as `<math class="ltx_math_unparsed">`
— a MathML element **without** the `ltx_Math` class. `gold_html` recognised math only by
that class, so such a node was rendered as text: the MathML characters followed by the
TeX annotation ("4×4\times"). `has_math` was `False`, the U+FFFC placeholder was missing,
and `_cell_text` let the string through as a cell or neighbour value.

**Count (dev, before).** 16 gold table cells (all `chen2020-simclr`), used by 14
`table_cell` tests (as neighbour values; none as `cell`, since `locate_words` never finds
the TeX). The same node type occurs in running text of 7 dev papers (see "Other
suspected issues").

**Examples (text layer).**
1. `chen2020-simclr/arxiv`, Table 6: tests `2db558e306cc` (`up` = "RevNet-50 (4×4\times)",
   `down` = "ResNet-50 (2×2\times)") and `da2f2d307c10` (`right` = "RevNet-50 (4×4\times)").
   The PDF prints `RevNet-50 (4×)` / `ResNet-50 (2×)`; HTML:
   `<math class="ltx_math_unparsed" alttext="(4\times)">…<annotation>4\times</annotation>`.
2. `chen2020-simclr/arxiv`, Table 2: tests `058d6f7293da` / `14c76a2dac08` carry a loss
   formula followed by its TeX (`…exp(𝒖T𝒗/τ)\bm{u}^{T}\bm{v}^{+}/\tau-\log\sum…`); the PDF
   prints only the typeset formula.

**Fix.** (a) `bench/gold_html.py`: inside a table cell every MathML `<math>` element is
math (`_render(any_math=True)` → U+FFFC; `has_math` also true for a `<math>` of any
class). (b) `bench/testgen.py` `_cell_text`: a string with a TeX control sequence
(`\` + letters, `TEX_CONTROL`) is LaTeX source, never printed text → `None`. Regression
tests: `test_unparsed_math_in_table_cell_is_math` (gold_html, invented HTML),
`test_table_cell_params_never_contain_tex` (testgen, invented PDF).

**After.** Gold rebuild: only `chen2020-simclr` changes on dev (exactly those 16 cells
→ U+FFFC, `has_math` true); 2 gen gold files change; test gold unchanged. No dev
`table_cell` param matches `\\[A-Za-z]+` (`tests/test_bench_gold_invariants.py`).

## H3 — headings located at a prose occurrence (confirmed, partly)

**Defect.** `align` located a heading by its strings ("N Title", "N. Title", "Title")
anywhere in the text layer, in order after the previous heading. When a section is not
printed (the appendix of a `body_only` venue pair), a short title still matched a prose
occurrence ("… experiments on CIFAR-10 (Krizhevsky …", a reference entry "… named entity
recognition."), and a `heading` test was emitted for a heading the PDF does not print.

**Count (dev, before).** Of the 17 failing `appendix` + `body_only` `heading` tests in
`prune-before`, **7** have no line-anchored occurrence at all (not printed as a heading
anywhere): elmo venue A.8; resnet venue Appendix C; simclr venue "Gaussian blur",
"Setup", "CIFAR-10", "Results with Standard ResNet", "Supervised Baselines". 8 heading
`order` pairs depended on such prose locations.

**Examples (text layer).**
1. `chen2020-simclr/venue`, test `fa0201869c78` (heading "B.9 CIFAR-10"): the only
   occurrences are mid-line — `ments on CIFAR-10 (Krizhevsky & Hinton, 2009) can be`
   (p2) and the column header `Food CIFAR10 CIFAR100 …` (p7). The appendix is absent.
2. `peters2018-elmo/venue`, test `1faf421cffff` (heading "A.8 Sentiment
   classification"): no line starts with the title; the venue PDF has no appendix
   (`coverage_appendix` 0.0).

**Fix.** `bench/locate.py`: `PdfIndex.starts_line(loc, number_prefix=)` — the match
begins a text line, optionally after a printed section-number token (`SECTION_NUMBER`:
"3", "3.1.", "A.", "B.2", "IV.", "Appendix B"; a bare letter or roman numeral needs its
punctuation, so the article "a" is not one); `locate(…, line_start=True)` uses only such
candidates. `bench/testgen.py`: `align` locates headings with `line_start=True` (every
pair, every section); `in_section` only names a section whose heading got a `heading`
test (owner = last heading with the paragraph's section path), others are noted. The
number-token allowance is needed because the printed numbering may differ from the gold
numbering (gold "Appendix A" is printed "A. Object Detection Baselines" in resnet / maml
/ simclr arXiv): without it, 9 valid appendix headings were dropped. Regression tests:
`test_starts_line_and_number_prefix`, `test_starts_line_second_line_of_block`
(locate), `test_heading_needs_line_anchored_location`,
`test_in_section_dropped_with_its_heading` (testgen); data invariant
`test_heading_titles_line_anchored` over all dev pairs.

**After.** dev `heading` 476 → 469 (−7), heading `order` pairs −8, `in_section` count
unchanged (21 re-sampled). Every dev heading title is line-anchored.

**Residual (not a bug by the package's rule, reported).** 10 of the 17 failing
body_only appendix headings stay: their title begins some line of the venue PDF, but
that line is either a run-in paragraph head in the body that happens to share the title
("Linear evaluation. Table 6 compares …", "Transfer learning. We evaluate …",
"Question answering The Stanford Question …") or a prose / figure line that starts with
the words ("Color distortion strength", "datasets in a class-balanced way"). The scorer
matches titles only, so the run-in cases are satisfiable by a parser that detects run-in
heads; the prose cases are not. A stricter rule (the title must also end its line or be
followed by run-in punctuation) would separate them, but it would also drop genuine
run-in heads printed without punctuation (the elmo venue style). Left to the architect.

## Other suspected gold issues (listed, not fixed)

1. **Unparsed math in running text.** The H2 node type also occurs in paragraphs of 7
   dev papers (30 fragments contain TeX: simclr 11, xgboost 10, vae 6, …). Such
   fragments are simply not located (no invalid test: a `text_present` string is cut at
   12 words and only emitted when located), but they lower coverage and hide marker-free
   runs. A global fix re-samples `text_present` / `order` and needs its own package
   (`test_unparsed_math_outside_tables_unchanged` pins the current scope).
2. **`ref_count` with versions of different length** (H1b above).
3. **`in_section` composition on blind splits.** The H3 `in_section` rule removes from
   the candidate pool every paragraph whose section heading has no `heading` test; the
   seeded sample is then re-drawn (counts unchanged), so ids churn beyond the
   exclusions: dev 21, test 116, gen 77 tests changed. On dev the exclusions are 10
   candidates in 3 pairs, all sections whose gold title is not printed as such (titles
   holding a math placeholder or leaked TeX: elmo arxiv "Importance of ￼ in Eqn. (1)",
   vae arxiv "Solution of −DKL(…)\\boldsymbol…"; one appendix section absent from simclr
   venue). The restated blind `in_section` rate moves strongly (test 69.4 → 81.1, gen
   74.8 → 77.3): a share of the milestone-0 blind `in_section` failures named sections
   whose title the PDF does not print as a heading. This was read from aggregates only;
   the roadmap v2 reading of blind `in_section` failures ("cascade of missing sections")
   should be re-checked on `dev2` (PKG-57).
4. **Wrapped heading locations** (found only before the previous heading) are still
   emitted with a review note, as before.

## Regeneration and restatement (cache replay, `--cache-mode ro`)

| split | tests before → after | removed / added | restated run | rate before → after |
|---|---|---|---|---|
| dev | 11 009 → 10 994 | 82 / 67 | `q44-markers-regold` (best) | 95.39 → 95.88 |
| dev | | | `v1-dev-regold` (M0) | 93.67 → 94.16 |
| test | 4 992 → 4 989 | 124 / 121 | `v1-test-regold` | 87.7 → 88.7 |
| gen | 6 157 → 6 153 | 111 / 107 | `v1-gen-regold` | 91.4 → 92.0 |

Restated M0 gap: dev−test +5.5 (was +6.0), dev−gen +2.2 (unchanged). Every dev replay
has 0 flips on the 10 927 tests common to both versions; all LLM calls were served from
the cache (0 misses, 0 attempts). Baselines: pymupdf_raw 51.13, pymupdf4llm 67.46,
paperparse_rules 77.74 (+0.07 from the tests; the rest is code drift since PKG-39),
vlm_markdown 6.96 (18 pre-existing CacheMiss pairs, PKG-54). Sanity gate 2 916 / 2 916.
No dev type lost more than 15 % (largest: `heading` −1.5 %).

## PKG-20261117-63 — section labels in title comparison, caption locator (2026-11-17)

Two measurement defects found by the PKG-57 probe on fold B (`dev2`); each fix is one generic
rule, the same for every paper, PDF and system. Gold files unchanged (byte-identical before /
after); the build stays deterministic (two builds identical).

**1. Title comparison (scorer, `bench/score.py` `_NUM_PREFIX`, used by `_title_eq` →
`heading`, `in_section`, the `parent` sub-check).** The gold keeps a section's label and title
apart (`number = "Appendix A"`, `title = "Proofs"`); a PDF prints them together and a parser may
keep the printed label in `Section.title` ("Appendix A: Proofs", "APPENDIX B HYPERPARAMETERS").
Such a section has been found. The leading-label strip that already existed for numeric labels
now also accepts an enumerator closed by a parenthesis (`1)`, `a)`) and an appendix label (the
word "appendix", any case, then an identifier — capital letter, roman numeral or digits, with
optional `.digits` groups — and an optional `.`, `:` or dash, or no identifier and a mandatory
`.`, `:` or dash). "Appendix Proofs" (title words directly after the word) is not a label; an
empty remainder never matches. Stripped-vs-stripped comparison, the non-empty guard, `_num_eq` and
the sub-checks are unchanged. One typographic latitude beyond the package text: whitespace is
allowed before the punctuation after an identifier ("Appendix A — Proofs").
Effect (cache replay, common tests): fold B `heading` 13 and `in_section` 51 fail → pass — exactly
the probe's 13 H-b / 51 S-a(H-b); 0 pass → fail; fold A 0 flips (no fold-A title carries such a
label). Blind (aggregates only): gen `heading` 65.1 → 67.1, `in_section` 77.3 → 77.9; test
unchanged.

**2. Caption locator (generator, `bench/testgen.py` `_label_variant_groups`,
`_caption_strings`, the caption loop of `align`).** 41 dev2 gold tables (zarate2026 23,
viqueira2026 8, belov2026 5, srinivasan2026 5; the probe named the first 36) produced no table
test: the PDF prints `TABLE I` alone on its line with the caption on the next line (IEEEtran), or
`TABLE I.` where the LaTeXML label is `Table 1` (revtex). After all candidate strings of before, in
unchanged order, `align` now tries the label variant with a roman number for an arabic one
(`Table 2` → `Table II`, tables and figures) and the form `"<label> <caption start>"` (label
separated from the caption only by a space or a line break), variant-major / form-minor. Every
added candidate is line-anchored (`locate(line_start=True)`): a caption starts a text line, the
same words in mid-line are prose. The bare form needs a caption start (with an empty start a label
alone would be the whole candidate; it is not added). The test label is the matched variant.
Check (script over dev + dev2 alignments): every caption located before keeps location and label
(246 dev + 49 dev2, 0 moved); dev2 41 / 41 previously unlocated tables located, each on its
printed caption line (checked by eye on the text layer: `TABLE N` own line or `TABLE N.` + caption).
On a prose line that starts with the label words ("Table 1 shows …") before the caption, the
caption wins because the candidates carry the caption's first words; when several candidates
match, the first in candidate order wins (a caption located by a string of before never moves).

Still unlocated on the open folds: dev2 0. dev 39, none of them a label form: 38 are floats not
printed in that PDF version or printed under another number (venue PDFs without the appendix, or
renumbered: e.g. a venue prints the gold's appendix figure as `Figure 3.` and the gold's
`Table B.5` as `Table 8.`); 1 (peters2018-elmo arxiv, Table 8) prints a footnote mark inside the
caption (`… accuracy.3Single model …`). Not addressed (out of scope).

| split | tests before → after | removed / added | restated run | rate before → after |
|---|---|---|---|---|
| dev | 10 994 → 10 994 | 0 / 0 | `base-a-r63` (pair A) | 95.88 → 95.88 (0 flips) |
| dev2 | 4 007 → 4 471 | 69 / 533 | `base-b-r63` (pair B) | 91.22 → 91.19 |
| dev | | | `v1-dev-r63` (M0) | 94.16 → 94.16 (0 flips) |
| test | 4 989 → 4 989 | 0 / 0 | `v1-test-r63` | 88.68 → 88.68 |
| gen | 6 153 → 6 218 | 15 / 80 | `v1-gen-r63` | 92.00 → 91.19 |

dev2 by type: `table_cell` 69 → 493 (80.3 %), `table_shape` 6 → 46 (76.1 %), `heading` 76.7 →
82.6, `in_section` 71.4 → 85.6, `order` 97.7 → 97.5 (69 tests re-sampled: new caption boxes change
the float exclusions; count unchanged). gen (aggregate): `table_cell` 380 → 440 (15 removed, 75
added; 89.7 → 77.5 %, passed count unchanged), `table_shape` 35 → 40 (80.0 → 70.0). Restated M0
gap: dev−test +5.5 (unchanged), dev−gen +3.0 (was +2.2; the added gen table tests).

## PKG-20261118-85 — locator chains, unparsed math in running text, reference titles without a `.bbl` (2026-11-18)

Diagnosis: PKG-76 (`~/dev/paperparse-recovery/pkg76-work/`). Four generator defects, each a
string the PDF prints that the gold did not find (or found with leaked TeX). Measurement change
(P13): no part was tuned on a score; every fix is a fallback that leaves every item located
before at its place.

**1. Locator: block chains (`bench/locate.py`, `_chain_candidates`, `_extend_chain`,
`_skippable`; used by `candidates` and `count`).** With enlarged leading (`amsart`
`\baselinestretch`, revtex `preprint`, `acmart` manuscript) PyMuPDF writes one source block per
printed line, and the two-block search found no fragment longer than two lines. When neither
the single-block nor the two-block search finds anything, `candidates` now tries chains of
**consecutive** source blocks (PDF block order): (a) the first part ends a block and has ≥
`CROSS_MIN` squash characters, every middle part is a whole block, (b) the last part starts a
block and may be shorter than `CROSS_MIN` (the minimum stays on the first part only), each part
lies after the previous one (same page with a larger (column, top y), or on the next page);
(c) at a page or column break the chain passes over page furniture (`testgen.furniture_lines`:
running head, page number, arXiv stamp) and float material (a block with no body line: no line
in the body font size with ≥ 25 characters — figure text, table cells, small-print captions,
footnotes); elsewhere the parts must be adjacent blocks. `count` adds chains only when the single
+ two-block count is 0, so the uniqueness check of a test string located before is unchanged.

**2. Unparsed math in running text (`bench/gold_html.py`, `_running_text`, `_context_before`).**
In paragraphs, list items and citation contexts every `<math>` element is the MATH marker, also
LaTeXML's `ltx_math_unparsed` math, whose text was its MathML rendering followed by the TeX
source (`W∝ε−2/3W\propto\varepsilon^{-2/3}`). Table cells already did this (PKG-45 H2).
Captions, headings, footnotes and reference text are unchanged (scope; open fold leaks there:
4 captions, 1 heading — listed, not fixed).

**3. Reference titles without a `.bbl` (`bench/gold_html.py` `_bib_title`; `bench/testgen.py`
`_ref_string`, `_ref_strings`, `printed_title`).** When LaTeXML formats a `.bib` itself it marks
the title (`ltx_bib_title`); that text (outer quotes and punctuation removed; none when it holds
math or a citation) is now the reference title, `fields_source` `html`. A validated `.bbl` title
still replaces it (`gold_bbl`, unchanged). Search order: today's string first (`.bbl` title, else
the first six words of the raw item), then the HTML title — so a reference located before keeps
its location and one whose raw start (LaTeXML's own author formatting: initials, "(year)" after
the authors) is not printed is found by its title. A `reference` test and the `ref_titles` of a
`citation` test use an HTML title only when the PDF prints it (`count > 0`); otherwise the raw
start, as before (a test states only printed strings).

**Unit tests (invented fixtures):** `tests/test_bench_locate.py` +8 (four one-line blocks with
all four line ids; 3-character last part; first-part minimum; page break behind running head +
page number; behind a float; pass-over only at a page / column break; two-block location
unchanged; parts in the wrong order; a unique 12-word string keeps count 1 where a chain would add
a second), one PKG-38 pin updated (a short last part is now located); `test_bench_gold_html.py`
+4 (paragraph / list item, citation context, caption scope pin, `ltx_bib_title`; the PKG-45 scope
pin "running text unchanged" replaced); `test_bench_testgen.py` +4 (title when the raw start is
not printed; raw start when the title is not printed; `.bbl` title only, untitled item as before;
citation titles); `test_bench_gold_bbl.py` +1 (`.bbl` title replaces an HTML title). 14 mutations
(each part of each change reverted) each fail ≥ 1 new test.

**Before / after (script over alignments, keyed by element id + fragment text, reference /
caption / heading / footnote id, citation id + context; citations re-located with the old and
the new locator):** lost 0, moved 0 on every open pair and on both blind splits (aggregate).

| split | fragments gained (+ new strings located) | references gained | citations gained | mean coverage_body before → after | lost / moved |
|---|---:|---:|---:|---|---|
| dev (21 pairs) | 11 (+42) | 11 | 18 | 0.9691 → 0.9755 | 0 / 0 |
| dev2 (11 pairs) | 23 (+5) | 135 | 148 | 0.9759 → 0.9813 | 0 / 0 |
| test (blind, 9 pairs) | 1 (+16) | 4 | 6 | 0.9650 → 0.9722 | 0 / 0 |
| gen (blind, 13 pairs) | 6 (+29) | 10 | 14 | 0.9556 → 0.9620 | 0 / 0 |

"New strings located" = fragments that exist only in the new gold (a fragment that held leaked
TeX is now split at the MATH marker). Headings, captions, footnotes: unchanged everywhere. Blind
generation: 0 papers failed, 0 kept on old gold.

**Ablation (each change alone on the old gold / old locator; open folds and the two PKG-64
candidates; mean coverage_body, located items gained):**

| change alone | fold A (21) | fold B (11) | chaouch2026 | kessler2026 |
|---|---|---|---|---|
| none (before) | 0.9691 | 0.9759 | 0.7049 | 0.6275 |
| 1a chains of ≥ 3 blocks | 0.9695 (+4 frag) | 0.9787 (+15) | 0.9126 (+76) | 0.9176 (+75) |
| 1b last part < `CROSS_MIN` | 0.9703 (+6 frag, +10 refs, +17 cit) | 0.9763 (+4) | 0.7240 (+7, +2 cit) | 0.6275 (+1) |
| 1c pass-over at breaks (alone: 2-part chains only) | 0.9691 (0) | 0.9759 (0) | 0.7049 (0) | 0.6275 (0) |
| 1 locator, all three | 0.9709 (+11, +11 refs, +18 cit) | 0.9801 (+23) | 0.9481 (+89, +2 cit) | 0.9529 (+85) |
| 2 running-text math | 0.9737 (+42 new strings) | 0.9771 (+5) | 0.7104 (+2) | 0.6459 (+6) |
| 3 reference titles | 0.9691 (0) | 0.9759 (+131 refs, +136 cit) | 0.7049 (0) | 0.6275 (0) |
| all (this package) | 0.9755 | 0.9813 | **0.9536** | **0.9689** |

Remaining unlocated body / appendix fragments on the candidates (and garg2026, the fold-B paper
PKG-76 measured at 1.000 with a both-ends minimum): first part shorter than `CROSS_MIN` (a
sentence that starts with the last 1–5 characters of a line: chaouch 15, kessler 9, garg 21) and
text not in the block sequence (chaouch 2, garg 1). The first-part minimum is the architect's
decision 1(b), kept.

Regeneration: `gold_html` → `gold_bbl` → `testgen` for all four splits, per paper
(`~/dev/paperparse-recovery/pkg85-work/scripts/regen.py`; blind output = per-split counts);
deterministic (second build byte-identical, 189 files). Restatement by cache replay (no LLM):
see `docs/TUNING.md` §7 (`r85-a`, `r85-b`, `m1-*-r85`).

| split | tests before → after | removed / added (common) | restated run | rate before → after |
|---|---|---|---|---|
| dev | 10 994 → 11 026 | 851 / 883 (10 143) | `r85-a` (pair A) | 96.92 → **96.87** (0 flips) |
| dev2 (11 papers) | 5 754 → 6 145 | 612 / 1 003 (5 142) | `r85-b` | 95.95 → **93.95** (0 flips) |
| dev2 (13 papers) | — → 7 145 | +2 papers (1 000 tests) | `r85-b` | **93.83** |
| dev | | | `m1-dev-r85` (M1) | 96.91 → **96.86** (0 flips) |
| test | 4 989 → 4 999 | 257 / 267 (4 732) | `m1-test-r85` | 92.66 → **92.62** (0 flips) |
| gen | 6 218 → 6 247 | 679 / 708 (5 539) | `m1-gen-r85` | 95.10 → **95.10** (0 flips) |

Type changes: dev `citation` 869 → 880, `reference` 728 → 739, `text_present` 3 054 → 3 063,
`order` 2 774 → 2 775 (in_section 278 and order 445 re-sampled); dev2 (11 papers) `reference`
53 → 334, `citation` 312 → 414, `ref_count` 6 → 11, `metadata_authors` 8 → 9 (an author name
printed over two blocks), `text_present` 1 777 → 1 779; test `citation` 370 → 376, `reference`
409 → 413 (in_section 71, order 118, text_present 68 re-sampled); gen `citation` 469 → 482,
`reference` 379 → 388, `text_present` 1 847 → 1 854 (in_section 185, order 333, text_present 149
re-sampled). Restated M1 gap: dev−test **+4.2** (was +4.2), dev−gen **+1.8** (was +1.8).
Fold B (11 papers) 95.95 → 93.95 with 0 flips on the 5 142 common tests: the drop is the newly
measured bibliography of six papers without a `.bbl` (`reference` 53 → 334 at 83.2 %, `citation`
312 → 414 at 73.2 %; failing tests: two-column reference lists interleaved inside entries,
entries missing or cut — `docs/GENERALISATION-PROBE.md`, "After PKG-85"). The generator was not
changed after the restated scores were seen.

## PKG-20261118-75 — heading sub-check `depth` beside `level` (2026-11-18)

Measurement change (roadmap v2 §4 item 11), checkpoint 4 decision C. The gold `level` of a
heading is its LaTeX rank (`\paragraph` = 4 wherever it stands); the page shows only the
nesting. A second heading parameter carries the nesting.

- **Generator (`bench/testgen.py`, `headings()`).** Every `heading` test gets `depth` =
  number of headings on the gold `section_path` of the heading element, itself included (a
  top-level section or appendix = 1). `section_path` holds one entry per titled ancestor
  section (`gold_html._visit`); appendix headings: on the open folds `level == len(section_path)`
  for all 146 (an appendix's level is already the walk depth), so no separate derivation is
  needed. No gold file changed.
- **Test id (`bench/schema.py`).** `depth` is an optional heading parameter (int ≥ 1) and is
  listed in `ID_EXCLUDED_PARAMS`: `BenchTest.make_id` leaves it out of the id material, so every
  id, and flip accounting across runs, stays as before.
- **Scorer (`bench/score.py`).** `subchecks["depth"] = (Section.level == depth)` when the test
  has `depth`, else `None` (test files from before PKG-75). The best same-title candidate is
  still chosen over `level`, `number`, `parent` only; `level` is unchanged; the `heading` pass
  state depends on no sub-check.
- **Regeneration.** Tests of all four splits re-generated by `testgen` (gold untouched; blind
  splits unattended, integers only). Checked by script per split: same ids, same count, same
  order, every other parameter and field identical, alignment / review files byte-identical;
  only added key = heading `depth`. Counts: dev 11 026, dev2 7 145, test 4 999, gen 6 247.
  Gold depth below rank (rank skips) among heading tests: dev 23 / 469, dev2 14 / 326, test 71
  / 232, gen 98 / 301; depth above rank: 0 on every split.
- **Replay (`--cache-mode ro`, default config, `--llm-concurrency 2`).** `q75-depth-a` (dev)
  96.87 % (10 681 / 11 026), `q75-depth-b` (dev2) 93.83 % (6 704 / 7 145): 0 attempts, 0 pass
  flips, 0 flips of any existing sub-check, same chosen section for every heading test, vs
  `r85-a` / `r85-b`. Fold A `level` 92.5 % (418 / 452), **`depth` 96.2 % (435 / 452)**; fold B
  `level` 85.7 % (251 / 293), **`depth` 87.4 % (256 / 293)** — on the 11 papers of PKG-68 246 /
  282, PKG-68's estimate exactly (the two added papers: 10 / 11). Every level-false/depth-true
  test is a rank skip (A 17, B 5); level-true/depth-false: 0. Blind `depth` rates are first
  reported at milestone 2.
- Evidence: `~/dev/paperparse-recovery/pkg75-work/` (`scripts/regen_tests.py`,
  `cmp_tests.py`, `flips.py`, `classify75.py`; `out/`). Classes of the remaining depth and
  number mismatches: `docs/GENERALISATION-PROBE.md`, "After PKG-75".

## PKG-20261118-89 — heading `number` against the printed label (part N; part G not applied) (2026-11-18)

Measurement change (checkpoint 6 decisions 1.3 and 2). The gold `number` of a heading is
LaTeXML's tag (`II-A`, `III-C1`, `Appendix B`); the page prints `A.`, `1)`, `B`. Part G
(canonical group-title table rows) was **not** implemented: PKG-88 verdict
`part G: no — (a) 23/64 = 35.9 % from 6 papers (needs >= 60 % from >= 3 papers); (c)
baseline-pair p→f = 2 (needs 0)`. Nothing table-related changed.

- **Generator (`bench/testgen.py` `headings()`, `bench/locate.py` `PdfIndex.line_prefix`).**
  Every heading test gets `number_printed` = the raw text of the located heading line before the
  first character of the title (whitespace collapsed, stripped; `""` when the line starts with
  the title). The match is the first of `_heading_strings` found at the location's offset; for
  a cross-block location it runs on through the blocks of the location (`APPENDIX` | `A` |
  `TITLE` gives `APPENDIX A`). Absent only when no line-start match can be read (0 tests on all
  four splits). No gold file changed.
- **Schema (`bench/schema.py`).** Optional heading parameter, new value kind `str0` (any string,
  `""` allowed; `blank_params` does not skip it); in `ID_EXCLUDED_PARAMS`, so ids are unchanged.
- **Scorer (`bench/score.py` `_number_ok`).** `number` = None when the gold number is absent;
  else true iff the prediction equals the gold number or `number_printed` (`_num_eq`), or the
  same after removing a leading word "Appendix" (case-insensitive) from both sides, or
  `number_printed == ""` and no number is predicted. Tests without `number_printed` keep the
  old tag-only comparison (no Appendix stripping). Candidate choice uses the new `number`;
  pass state untouched.
- **Regeneration** (testgen only, gold untouched; blind unattended, integers only): 0 failures;
  per split same count / ids / order / other params / other fields, alignment and review files
  byte-identical; only added key heading `number_printed` (dev 469 / 469, dev2 326 / 326, test
  232 / 232, gen 301 / 301). Printed label equal to the gold tag (lenient) among tests with a
  gold number: dev 357 / 389, dev2 121 / 267, test 121 / 147, gen 171 / 194; printed `""`:
  dev 102, dev2 87, test 111, gen 129.
- **Replays** (`ro`, 0 attempts, 0 misses; transport pointed at a closed port, see TUNING §7):
  `r89-a` 96.98 %, `r89-b` 95.41 % (= `q82-cite-locator` / `-b`); `m1-dev-r89` 96.86, `m1-test-r89`
  92.62, `m1-gen-r89` 95.10 (= `m1-*-r85`). 0 pass flips on all four splits; `number` changes
  only false → true (A 32, B 53, test 12, gen 7; blind counted by re-scoring each document with
  the old tests + pre-PKG-89 scorer, integers only); every other sub-check and the chosen section
  unchanged. Gaps dev−test +4.2, dev−gen +1.8 (unchanged).
- Evidence: `~/dev/paperparse-recovery/pkg89-work/` (`scripts/regen_tests.py`, `cmp_tests.py`,
  `run_flips.py`, `run_trans.py`, `cmp_runs.py`, `rescore.py`, `classify89.py`; `out/`).
  Residual classes: `docs/GENERALISATION-PROBE.md`, "After PKG-89".

## PKG-20261118-97 — heading label from the printed row and the labelled occurrence (2026-11-18)

Measurement change (architect ruling on the PKG-93 stop, amendment 7b). PKG-93 step 0 found
gold `number_printed` = `""` on headings whose page prints a label. Two generic defects of the
bench locator, no gold file changed, no scorer change:

- **Defect R (row).** The text layer cuts the printed row `A. Title` into two Lines of the same
  source block (`A.` | `Title`); the location of the bare title starts at the second Line, so
  `line_prefix` read `""`. **Rule R** (`bench/locate.py` `PdfIndex.line_prefix`): when the match
  begins its own Line, the preceding Lines of the same block that sit on the same printed row
  (vertical overlap ≥ 50 % of the smaller height, right edge ≤ left edge of the Line to the
  right + 1 pt) are read; when their squash text is a `SECTION_NUMBER` token, their raw text
  leads the result. Other blocks are never read; no `Location` changes.
- **Defect O (occurrence).** The bare title matched an earlier line-start occurrence that is
  not the heading (zhang `III-A` at a figure label; zhao `IV-A..C` at an `i) … ii) … iii)`
  overview in body text). **Rule O** (`bench/testgen.py` `align`, `_labelled_heading`,
  `_heading_label_forms`): only when the heading was found by its bare title (no full-number
  form printed) and its gold number has ≥ 2 components, the location is the first line-start
  candidate of the title after the previous heading whose printed label (rule R included)
  equals the last component with `.` or `)` (`A.` / `A)` for `III-A`, `1.` / `1)` for
  `III.2.1`); without such a candidate, the location is today's. It is a choice among the
  bare-title candidates, so an unmoved heading keeps its `Location` byte-identical and no
  search string changes (`_heading_strings` and the heading-pair `order` strings unchanged).
- Rationale: the label of a heading is the text printed on the same row in front of its
  title, however the text layer cuts that row into lines; a heading that the source numbers is
  located where its label is printed, before a label-less occurrence of the same words is
  considered.
- **Step 0** (open folds, rules emulated read-only): rule R extends 20 headings on fold B
  (belov 12 = 7 level-2 + 5 level-3, viqueira 7, khan 1), all same-block same-row label Lines;
  rule O moves 4 (zhang `S3.SS1`, zhao `S4.SS1..3`), each to a line that carries the label;
  0 other moves; fold A 0 / 0.
- **Regeneration** (testgen only, dry run into a scratch root first; blind integers only):
  same counts and ids on all four splits; every non-heading, non-order test byte-identical;
  alignment files differ only in the 4 moved fold-B headings (located fraction unchanged);
  `number_printed` changes: dev 0; dev2 20 rule R + 4 moved; test 13 rule R; gen 11 rule R;
  blind moves 0. Heading-pair `order` tests: 0 removed, 0 added, 1 changed page (zhao, one
  heading moved).
- **Replays** (`ro`, offline transport, 0 attempts, 0 misses, 0 verify errors): `r97-a`
  96.98, `r97-b` 95.36, `m1-dev-r97` 96.86, `m1-test-r97` 92.62, `m1-gen-r97` 95.10,
  `m2-test-r97` 95.44, `m2-gen-r97` 96.53 — all equal to their baselines; 0 pass flips; gaps
  +1.5 / +0.5 unchanged. `number`: A 0 changes; B 16 true→false (the 16 tests of the PKG-93
  census: belov 7, viqueira 7, khan 1, zhang 1) and 5 false→true (belov level-3); test 13 and
  gen 11 false→true; every other sub-check and the chosen section unchanged.
- Evidence: `~/dev/paperparse-recovery/pkg97-work/` (`scripts/rows.py`, `regen_tests.py`,
  `cmp97.py`, `runs.sh`, `run_flips.py`, `run_trans.py`, `cmp_runs.py`, `classify89.py`;
  `out/`). Residual classes and the PKG-93 census: `docs/GENERALISATION-PROBE.md`, "After
  PKG-97".

## PKG-20261118-99 — reference `index` against the printed number (2026-11-19)

Measurement change (architect checkpoint 7a decision 2.2, as amended by 7b-99). The `reference`
sub-check `index` compared the parsed position with the position of the item in the arXiv
HTML. Where the PDF numbers its entries in another order, or prints fewer entries, the
sub-check was false although the parse follows the print. Rationale: the position of a
bibliography entry is the number printed in front of it; the HTML lists items in its own order
and may hold items the PDF does not print. No gold file, gold builder, reference location or
pipeline code changed; the default hash is unchanged.

- **Entry label** (`bench/locate.py` `PdfIndex.entry_label`, `EntryLabel`): from the text line
  on which the reference's location begins, walk back over the lines of its source block, then
  over the lines of the preceding source blocks of the same page (last line first); the first
  line whose stripped text starts with `[n]` (bracket) or `n.` + white space / end of line
  (dot), n = 1–4 digits, gives the label. The walk never leaves the page.
- **Numbered PDF** (`bench/testgen.py` `printed_numbers`, per PDF over the located gold
  references): the form found for more references wins (ties: bracket); a number outside
  1 … 2 × the number of gold references is dropped; the remaining holders, in print order,
  keep their number only on the earliest longest strictly increasing run; a reference on the
  run is dropped too when another holder of its number stands between its two neighbours on the
  run. The PDF is numbered when ≥ 90 % of the located references and at least 5 keep a number.
- **Print order** (`PdfIndex.entry_label_key`): (page, side, top y, x0) of the label line,
  side = 0 when the label line starts left of the page middle. A label line starts at the left
  edge of its column, so no column test is needed: `two_column` needs body-size lines and
  bibliography pages in small type have none (this is what interleaved the two columns in the
  first step 0). The bench does not use the pipeline's gutter search: the measurement code must
  not share a definition with the code it measures. `order_key`, `two_column`, `column_of` and
  `Location` are unchanged, so every alignment file is byte-identical.
- **Param and scorer.** In a numbered PDF every `reference` test carries `index_printed` (the
  kept number − 1, or `null`); elsewhere the key is absent. It is not part of the test id
  (`schema.ID_EXCLUDED_PARAMS`). `score._reference_subchecks`: int → `index` compares with it;
  `null` → not evaluated; absent → the HTML `index` as before.
- **Step 0** (open folds, rules emulated read-only, `pkg99-work/out/labels-7b.txt`): 16 of 38
  PDFs numbered (belov, chen2016, dospolova, garg, he2016 arxiv + venue, kessler, khan,
  sarvghadi, srinivasan, tian, vartziotis, vaswani arxiv + venue, viqueira, zarate, zhao); no
  author–year bibliography numbered. Not numbered although `[n]` labels are printed: chou
  (4 dropped as duplicates, 28 / 32), tesfay (form 3, duplicates 2), ye (form 4, duplicates 2),
  zhang (duplicates 6). PKG-96 item 2 restated: its class C (207) splits into **C′ 114**
  (predicted index = printed number − 1 or the printed position) and **L 93** (predicted index =
  the parse's own label: the parsed list holds one record too many ahead of the entry, a parse
  offset; belov 92, viqueira 1). Under the rule: C′ false → true 109 (zhao 48, viqueira 35,
  he2016/venue 24, belov 2), L + O + X false → true 0, true → false 1, true → not evaluated 3.
  Unnumbered PDFs whose HTML order differs from the print: dosovitskiy 1, finn 3 + 3, kingma 2,
  peters 1 + 1, reimers 1 + 1 (not handled).
- **Regeneration** (testgen only, dry run into a scratch root first, identical to the final
  write): same test counts, ids and order on all four splits; every non-`reference` test and
  every alignment file byte-identical; `reference` tests differ only by `index_printed`.
  Keys added: dev 120 int + 3 null (3 PDFs with reference tests), dev2 356 + 7 (8 PDFs), test
  182 + 8 (4 PDFs), gen 65 + 2 (3 PDFs).
- **Replays** (`ro`, offline transport, 0 attempts, 0 misses, 0 verify errors): `r99-a` 96.98,
  `r99-b` 95.36, `m1-dev-r99` 96.86, `m1-test-r99` 92.62, `m1-gen-r99` 95.10, `m2-test-r99`
  95.44, `m2-gen-r99` 96.53 — all equal to their predecessors, 0 pass flips; open documents
  identical to the predecessors' except `config_hash`. Only `index` moved: fold A 96.6 → 100.0 %
  (24 false → true, 1 false → not evaluated, 2 true → not evaluated), fold B 39.3 → 60.1 % (85
  false → true, 5 false → not evaluated, 1 true → false, 1 true → not evaluated); blind test 2
  true → false, 8 true → not evaluated; blind gen 2 true → not evaluated.
- **Residual** (`pkg96-work/scripts/item2_index.py`, unchanged, on `r99-a` / `r99-b`): fold A 0;
  fold B 163 false from 5 papers — L 93 (belov), O 45 (srinivasan 22, vartziotis 19, haberle 4),
  X 24 (viqueira 16, belov 8), C′ 1 (haberle, bibliography not numbered).
- Evidence: `~/dev/paperparse-recovery/pkg99-work/` (`scripts/p99lib.py`, `labels.py`,
  `check_impl.py`, `regen_tests.py`, `cmp99.py`, `runs.sh`, `compare_all.sh`, `idx_moves.py`,
  `docs_eq.py`; `out/`).

## PKG-20261119-103 — row and column spans given as classes (2026-11-19)

Measurement change (architect checkpoint 7c decision 2; protocol v2 item 11: ledger decisions
stand, the accepted counter is unchanged). `gold_html._table` read a cell's span only from the
`rowspan` / `colspan` attributes. LaTeXML also writes tables as span elements, where the span is
a class (`ltx_td ltx_rowspan ltx_rowspan_6`) and no attribute exists. Those spans were dropped:
every row below a multirow cell started one column too far left, and the `table_cell` tests on
those rows compared against a wrong grid (PKG-100 item 2, cause (a)). Rationale: a span is a
property of the source cell; the HTML carries it as an attribute on table elements and as a
class on span elements; the builder read only the first. Checkpoint 7c rules that the
one-paper sentence of item 11 does not apply to a defect decidable from the source alone.

- **Rule** (`gold_html._cell_span`, used by the budget check at the top of `_table` and by the
  grid loop): the attribute when present and an integer; otherwise a class `ltx_rowspan_<N>` /
  `ltx_colspan_<N>` (anchored match, N ≥ 1); otherwise 1. A bare `ltx_rowspan` / `ltx_colspan`
  gives 1; the clamp of `_span` applies to both sources. Unconditional: no test of the table's
  element type. Nothing else in the builder, the scorer, `tablegrid`, the generator or the
  pipeline changed; the default hash is unchanged.
- **Step 0** (`pkg103-work/scripts/step0.py`, patched copy of the builder, no repo change):
  cells with a numbered span class and no attribute — open: ye2026 only, 48 row-span classes
  (T3 20, T5 14, T6 14), no column-span classes; blind: gen 11 numbered classes (9 row, 2 column) in 1 paper, test 0.
  Cells with both attribute and class: 0 on every split (so no disagreement). Gold tables whose
  grid changes: ye2026 T3 13×8 → 13×8 (short rows 10 → 0), T5 9×8 → 9×8 (6 → 0), T6 9×8 → 9×8
  (6 → 0), cell texts and counts unchanged; blind: 1 table of 1 paper (gen), short rows → 0;
  test 0. No table becomes oversize or loses cells; every non-table gold object is identical.
  `table_cell` tests removed or changed: dev 0, dev2 36 / 1 117 (3.2 %), test 0, gen 12 / 440
  (2.7 %). No STOP condition held.
- **Regeneration** (gold_html → gold_bbl → testgen on all four splits; dry run into a scratch
  root first, byte-identical to the patched-copy run of step 0 and to the final write): in
  `gold.json` only the four tables differ; every other object, every test file and every
  alignment file of the other papers is byte-identical; in the two papers concerned every test
  of another type is byte-identical. Counts per split unchanged (dev 11 026, dev2 10 032, test
  4 999, gen 6 247; `table_cell` 1 415 / 1 117 / 594 / 440; `table_shape` 125 / 100 / 53 / 40).
  In ye2026: 28 `table_cell` tests replaced (new neighbours), 8 kept the id and gain the tag
  `has_multispan`, 3 `table_shape` tests gain the tag; gen: 7 replaced, 5 + 1 tagged.
- **Replays** (`ro`, offline transport, 0 attempts, 0 misses, 0 verify errors; open documents
  identical to `-r99`'s): `r103-a` 96.98 (=), `r103-b` 95.36 → **95.56**, `m1-dev-r103` 96.86
  (=), `m1-test-r103` 92.62 (=), `m1-gen-r103` 95.10 → 95.15, `m2-test-r103` 95.44 (=),
  `m2-gen-r103` 96.53 → 96.57. 0 pass flips among tests with an unchanged id, inside and
  outside the changed tables.
- **ye2026 T3 / T5 / T6** (36 `table_cell` tests, pass / fail): before 8 / 28 → after 28 / 8
  (T3 1 / 11 → 12 / 0, T5 5 / 7 → 8 / 4, T6 2 / 10 → 8 / 4); the 28 removed tests all failed,
  20 of the 28 added pass; `table_shape` 3 / 0 → 3 / 0. Gen split (integers): 12 tests in the changed table, 5 / 7 → 8 / 4.
- **Two-line row labels** (`pkg100-work/scripts/item2.py`, unchanged, on `r103-a` / `r103-b`):
  `two-line row labels: 15 failing tests from 4 papers` (haberle 9, finn 2 + 2, devlin 1, he 1;
  before 30 from 5 — ye's 15 are gone). Probe class T-d on `r103-b`: 69 → 49 (ye 28 → 8).
- Evidence: `~/dev/paperparse-recovery/pkg103-work/` (`scripts/step0.py`, `apply_patch.py`,
  `regen103.py`, `cmp103.py`, `run_acc103.py`, `runs103.sh`, `summ103.py`; `out/`).
