# Generalisation probe — fold A (`dev`) vs fold B (`dev2`)

PKG-20261117-57, 2026-11-17. Input to the architect checkpoint before PKG-58 / PKG-60 and the
table chain. Only open-fold artifacts were read (`results.json`, `document.json`, `failures.md`,
the open gold and the PDF text layer); nothing of `test` or `gen` was opened or run.

## Runs and fold sizes

| fold | split | run | papers | pairs | tests | overall |
|---|---|---|---:|---:|---:|---:|
| A | `dev` | `base-a` (cache replay `ro` of the current default; = `q59-heading-chain`, 0 flips) | 12 | 20 (arXiv + venue) | 10 994 | 95.9 % |
| B | `dev2` | `base-b` (cold, `rw`, default config, `llm.max_concurrency` 1, server 1 slot) | 9 | 9 (arXiv only) | 4 007 | 91.2 % |

Fold B has 9 papers, not 12 (unmet selection quotas and reasons: `bench/dev2-selection.md`).
Tests are clustered by paper: on fold B a type's failures often come from one or two papers (named
below); read per-type rates with that in mind.

`base-b` cost (cold): 6 355 s of pair wall time for 9 PDFs / 141 pages = **706 s per PDF, 45 s per
page**; 721 LLM calls = **5.1 calls per page**; 0 crashed pairs, 0 input/scoring errors, 0 context
overflows. Per pair: 168 s (6 pp) to 1 405 s (20 pp, 6 tables).

## Pass rates by type

| type | fold A n | fold A % | fold B n | fold B % | B − A |
|---|---:|---:|---:|---:|---:|
| **overall** | 10994 | 95.9 | 4007 | 91.2 | -4.7 |
| text_present | 3054 | 99.0 | 1413 | 97.9 | -1.1 |
| order | 2774 | 98.7 | 1224 | 97.7 | -1.0 |
| table_cell | 1415 | 90.6 | 69 | 95.7 | +5.1 |
| in_section | 800 | 91.8 | 360 | 71.4 | -20.4 |
| citation | 869 | 94.4 | 252 | 88.1 | -6.3 |
| reference ⚑ | 728 | 100.0 | 0 | — | — |
| heading | 469 | 84.0 | 219 | 76.7 | -7.3 |
| region_not_flow | 210 | 100.0 | 149 | 100.0 | +0.0 |
| url | 137 | 97.1 | 97 | 78.4 | -18.7 |
| equation | 89 | 66.3 | 137 | 42.3 | -24.0 |
| figure ⚑ | 114 | 92.1 | 41 | 100.0 | +7.9 |
| table_shape ⚑ | 125 | 89.6 | 6 | 83.3 | -6.3 |
| footnote ⚑ | 114 | 100.0 | 5 | 100.0 | +0.0 |
| metadata_email ⚑ | 24 | 100.0 | 6 | 100.0 | +0.0 |
| metadata_authors ⚑ | 20 | 100.0 | 6 | 66.7 | -33.3 |
| metadata_title ⚑ | 20 | 100.0 | 6 | 83.3 | -16.7 |
| text_absent ⚑ | 13 | 100.0 | 12 | 91.7 | -8.3 |
| ref_count ⚑ | 19 | 63.2 | 5 | 40.0 | -23.2 |

⚑ = fewer than 50 tests on fold B.

## Failure classes

Every failing `heading`, `in_section`, `equation`, `table_cell`, `table_shape`, `metadata_title`
and `footnote` test of both runs has exactly one class (fold A 317, fold B 238 failures; 0
unclassified). Shares are of the type's failures on that fold. Script:
`~/dev/paperparse-recovery/pkg57-work/scripts/classify.py` (per-test evidence in
`.../pkg57-work/classes/<run>.classes.json`); table generator `scripts/probe_report.py`.

Class rules (scripted, first match wins):

- `heading` — the gold heading's aligned text-layer lines (`alignment.<pdf>.json`) are the
  "located title". **H-g** if the location starts inside a source block (alignment `offset` beyond
  the number prefix: a prose or reference line that happens to start with the title words).
  **H-a** if the located title is followed by body text on its last line — either in the same
  text-layer line, or (bold run-in heads are cut into their own text-layer line) in a line on the
  same baseline starting right after it. **H-d** if no predicted block holds the title. **H-b** if
  all predicted blocks carrying the title lines have role `heading`. **H-c** otherwise (a block
  whose role is not `heading`). No font heuristics.
- `in_section` — **S-a** if the gold section's heading test fails in the same pair (its H class
  is recorded), else **S-b** (section exists; the text sits in another section, or is outside the
  flow). **S-g** only by hand.
- `equation` — the printed `(n)` is searched in the text layer (trailing token, or a leading
  number; prose references like "Eq. (n)" skipped; lines overlapping a predicted `Equation`
  first). **E-g** none printed; **E-a** no `Equation` overlaps that line; **E-c** the overlapping
  `Equation` holds ≥ 2 number tokens in its glyphs or covers the centre of another numbered row;
  **E-d** `number = None` and `(n)` is in the `Equation`'s glyphs (form recorded); **E-b**
  `number = None` and `(n)` is outside its glyphs on the same line; **E-e** another number.
- tables — **T-e** label on several tables, or an unlabelled same-width table on the same/next
  page completes the rows; **T-a** no table with the label; **T-c** column count off; **T-b** row
  count off; **T-d** shape right (cell text not found, or cell found with a wrong neighbour).
- `metadata_title` — M-a none / M-b gold ⊂ predicted / M-c predicted ⊂ gold; `footnote` — F-a / F-b.

Hand sampling: all 7 H-g candidates (fold A 5, fold B 2) were checked on the text layer: 6 are
prose / reference lines (kept H-g), 1 is a real IEEE run-in head (`4) Compute:`, zarate2026,
`ec64b541f1aa`) whose source block starts earlier → overridden to H-a (the only override). Also
checked by eye: 3 fold-A and 8 fold-B E-d/E-c glyph strings (number token present, followed by
sub/superscript glyphs of the next text line, hence not trailing), 3 fold-A S-b "text not found"
(body text predicted as `figure_caption` / `table_caption`, out of the flow — not gold defects),
the 6 fold-B S-b of dospolova2026 (a second "Main results" subsection inside the introduction is
not recognised; the heading test passes on the top-level section of that name), all 13 fold-B H-b
and all 12 H-c. 0 S-g found.

| type | class | fold A | share A | fold B | share B | examples |
|---|---|---:|---:|---:|---:|---|
| heading | H-a | 59 | 78.7 | 35 | 68.6 | `vaswani2017-attention/arxiv:e0db923e09ff`, `devlin2019-bert/arxiv:4f8063b25229`, `peters2018-elmo/venue:1b18ee38054f` |
| heading | H-b | 1 | 1.3 | 13 | 25.5 | `ioffe2015-batchnorm/arxiv:5f7182a80de4`, `chou2026-double-dots/arxiv:9a179e656294`, `dospolova2026-gaussian-regularity/arxiv:fcb6e340d4fb` |
| heading | H-c | 10 | 13.3 | 2 | 3.9 | `devlin2019-bert/arxiv:e87bec0d7d2e`, `strubell2019-energy/arxiv:ac67c5944dd0`, `zarate2026-specialist-memory/arxiv:f3772b595e30` |
| heading | H-d | 0 | 0.0 | 0 | 0.0 |  |
| heading | H-g | 5 | 6.7 | 1 | 2.0 | `peters2018-elmo/venue:5f22254bc5cf`, `chen2020-simclr/venue:e4468d98a9dc`, `zarate2026-specialist-memory/arxiv:e7c28b49329b` |
| heading | **all failures** | 75 | 100 | 51 | 100 | |
| in_section | S-a | 57 | 86.4 | 95 | 92.2 | `vaswani2017-attention/arxiv:0c468b9a89e6`, `devlin2019-bert/arxiv:f1b0cb1bff05`, `strubell2019-energy/arxiv:069c57916dc7` |
| in_section | S-b | 9 | 13.6 | 8 | 7.8 | `devlin2019-bert/arxiv:79d2d872d92a`, `he2016-resnet/venue:01d9e0f9c4fc`, `ioffe2015-batchnorm/arxiv:3a2e2bde67c2` |
| in_section | S-g | 0 | 0.0 | 0 | 0.0 |  |
| in_section | **all failures** | 66 | 100 | 103 | 100 | |
| equation | E-a | 0 | 0.0 | 1 | 1.3 | `zhao2026-intrusion-fewshot/arxiv:b18bf2c4e89c` |
| equation | E-b | 1 | 3.3 | 1 | 1.3 | `kingma2014-vae/arxiv:47ad9a566c9a`, `dospolova2026-gaussian-regularity/arxiv:80b46f8752b0` |
| equation | E-c | 6 | 20.0 | 22 | 27.8 | `chen2016-xgboost/arxiv:cbe32d60bce3`, `dosovitskiy2021-vit/arxiv:d26be4587659`, `khan2026-isac-privacy/arxiv:1ecb723b5a79` |
| equation | E-d | 23 | 76.7 | 55 | 69.6 | `strubell2019-energy/arxiv:a2c9bb310492`, `finn2017-maml/arxiv:0d925e74b2b5`, `chen2016-xgboost/arxiv:0acda291ad70` |
| equation | E-e | 0 | 0.0 | 0 | 0.0 |  |
| equation | E-g | 0 | 0.0 | 0 | 0.0 |  |
| equation | **all failures** | 30 | 100 | 79 | 100 | |
| table | T-a | 39 | 26.7 | 0 | 0.0 | `chen2020-simclr/arxiv:05e78bc105b9` |
| table | T-b | 30 | 20.5 | 0 | 0.0 | `vaswani2017-attention/arxiv:516e5f953c66`, `devlin2019-bert/arxiv:1ae2933bcd19`, `peters2018-elmo/arxiv:451b26d77345` |
| table | T-c | 6 | 4.1 | 1 | 25.0 | `vaswani2017-attention/venue:17b9c753ac55`, `finn2017-maml/arxiv:0f2f06e19c3b`, `chen2020-simclr/arxiv:26fe6a7bf464` |
| table | T-d | 71 | 48.6 | 3 | 75.0 | `devlin2019-bert/arxiv:4bccdf83edd2`, `peters2018-elmo/arxiv:0f78bfbaffaa`, `strubell2019-energy/venue:89844fc4b681` |
| table | T-e | 0 | 0.0 | 0 | 0.0 |  |
| table | **all failures** | 146 | 100 | 4 | 100 | |
| metadata_title | M-a | 0 | — | 1 | 100.0 | `chou2026-double-dots/arxiv:d953781008be` |
| metadata_title | M-b | 0 | — | 0 | 0.0 |  |
| metadata_title | M-c | 0 | — | 0 | 0.0 |  |
| metadata_title | M-g | 0 | — | 0 | 0.0 |  |
| metadata_title | **all failures** | 0 | 100 | 1 | 100 | |
| footnote | F-a | 0 | — | 0 | — |  |
| footnote | F-b | 0 | — | 0 | — |  |
| footnote | **all failures** | 0 | 100 | 0 | 100 | |

Unclassified: 0.

Details (A = fold A, B = fold B):

- H-a by gold heading level (2 = subsection, 3 = subsubsection, 4 = paragraph): `3` A 24 / B 22; `4` A 27 / B 0; `2` A 8 / B 13
- H-a by text-layer evidence: `same baseline` A 55 / B 1; `same line` A 4 / B 34
- H-c role: `paragraph` A 10 / B 1; `reference_entry` A 0 / B 1
- H-c role_source: `vlm` A 10 / B 2
- H-c role_alt: `None` A 10 / B 1; `list_item` A 0 / B 1
- H-c block: `own block` A 10 / B 1; `title merged with other text` A 0 / B 1
- H-b reason: `appendix label kept in the section title` A 0 / B 13; `title text differs` A 1 / B 0
- S-a by H class of the section heading: `H-a` A 31 / B 40; `H-b` A 1 / B 51; `H-c` A 25 / B 2; `H-g` A 0 / B 2
- S-b: `text not found in the flow` A 7 / B 2; `text in another section` A 2 / B 6
- E-d forms (digits → #; position of the token in the glyphs): `(#) inner` A 18 / B 26; `(##) inner` A 5 / B 28; `(#c) inner` A 0 / B 1
- E-c Equation.number: `None` A 2 / B 14; `another row's number` A 4 / B 8
- T-b rows off (pred − gold): `-1` A 29 / B 0; `1` A 1 / B 0
- T-c cols off (pred − gold): `1` A 2 / B 0; `2` A 2 / B 0; `-1` A 2 / B 0; `6` A 0 / B 1
- T-d: `cell found, neighbour wrong` A 49 / B 3; `cell text not found` A 22 / B 0
- T-a has_multispan: `True` A 39 / B 0
- T-b has_multispan: `True` A 20 / B 0; `False` A 10 / B 0
- T-c has_multispan: `True` A 6 / B 1
- T-d has_multispan: `True` A 54 / B 3; `False` A 17 / B 0
- H-a by the role of the block carrying the title: A paragraph 59; B paragraph 26, heading 5
  (the run-in head was taken as heading together with its body text: section title too long),
  list_item 3, no block 1. H-a on fold B comes from two papers: zarate2026 (IEEEtran run-in
  `\subsubsection`, 22) and dospolova2026 (amsart run-in `\subsection`, 13).
- H-b on fold B: all 13 are appendix headings whose predicted section title keeps the printed
  label (`Appendix A: …`, `Appendix A. …`, `APPENDIX B HYPERPARAMETERS`); the gold title is the
  bare title with `number = "Appendix A"`. The scorer strips only numeric / single-letter prefixes
  (`_NUM_PREFIX`), so these fail although the heading was found; their sections also fail 51
  `in_section` tests (S-a with H-b). Wrapped chains (PKG-59) are joined correctly in these cases.
- E-c with `Equation.number = None` (B 14): one `Equation` spans two displays/rows and neither
  number was parsed; with another row's number (A 4, B 8): the multi-row display kept the last
  number (the known "only the last number" behaviour).
- E-d: in every case the `(n)` token is in the glyphs but **not trailing** — sub/superscript
  glyphs of the display's lower text line (limits, indices, fraction parts) follow it in glyph
  order, so `NUMBER_RE` (anchored at the end) misses it. No unparsed number form occurred
  (`(#)`, `(##)`, `(#c)` all parse); no left-side or `(A#)` numbers among the failures.

## Suspected generator / scorer defects (reported, not fixed — P13 needs its own package)

- H-g `peters2018-elmo/venue:5f22254bc5cf` (heading): located occurrence starts mid-block (not a heading line)
- H-g `chen2020-simclr/venue:e4468d98a9dc` (heading): located occurrence starts mid-block (not a heading line)
- H-g `chen2020-simclr/venue:3ab4c888de81` (heading): located occurrence starts mid-block (not a heading line)
- H-g `chen2020-simclr/venue:2f558b828ee2` (heading): located occurrence starts mid-block (not a heading line)
- H-g `chen2020-simclr/venue:5b86a6c5c1b9` (heading): located occurrence starts mid-block (not a heading line)
- H-g `zarate2026-specialist-memory/arxiv:e7c28b49329b` (heading): located occurrence starts mid-block (not a heading line)
- Scorer: appendix label not stripped before the title comparison (13 fold-B `heading` + 51
  fold-B `in_section` failures; 0 on fold A, whose appendix headings are printed without the word
  "Appendix"). Candidate fix: strip a leading `Appendix <letter>[.:]` label on both sides, as for
  numbers. Gold side is consistent (title and `number` separate).
- Generator (testgen caption locator): no table caption located in zarate2026 (IEEEtran
  conference: `TABLE I` alone on its line, caption on the next), viqueira2026 and belov2026
  (revtex: PDF prints `TABLE I.` while the LaTeXML gold label is `Table 1`). 36 gold tables give no
  table tests; fold B has only 75 table tests (69 cells, 6 shapes), all from two papers, so the
  table chain cannot be checked for transfer on fold B until this is fixed.
- H-g (above): heading tests located on prose or reference lines that start with the title
  words (the PKG-45 H3 residual), 6 tests.
- No E-g, S-g or M-g found.

## What this says for the checkpoint (facts only)

- **Headings:** run-in heads (H-a) are the main heading-miss class on both folds (A 79 %, B 69 %
  of heading failures, and the H class behind 31 / 40 S-a). Own-line headings with a non-heading
  role (H-c) are 13 % / 4 %; wrapped / split own-line headings (H-b proper) ≈ 0 once the appendix
  scorer artefact is set aside. No H-d.
- **in_section:** ≥ 86 % of failures cascade from a failed heading of the same section (S-a).
- **Equations:** fold B fails 58 % of 137 tests (fold A 34 % of 89). 70–77 % of failures are E-d
  (number glyph present, not at the end of the glyph string), 20–28 % E-c (multi-row display, one
  `Equation`); E-a / E-b ≤ 3 %.
- **Tables:** fold A failures are T-d (49 %, mostly a wrong neighbour), T-a (27 %), T-b (21 %,
  29 of 30 one row short); fold B has too few table tests to say anything (generator defect above).
- **metadata_title:** 1 fold-B failure (M-a, chou2026: no title predicted); footnote: none.


## After PKG-63 (2026-11-17)

PKG-20261117-63 changed the measurement, not the parser: the scorer strips a printed section
label (appendix label, `n)` enumerator) before comparing titles, and the caption locator finds
`TABLE I` on its own line and roman labels for arabic gold labels
(`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-63). The pair was restated by cache replay
(`--cache-mode ro`; 897 / 897 and 721 / 721 calls cached, 0 attempts): **`base-a-r63`** (fold A,
10 994 tests, 0 flips vs `base-a`) and **`base-b-r63`** (fold B, 4 471 tests; 64 fail → pass =
`heading` 13 + `in_section` 51, 0 pass → fail on the 3 938 common tests; 533 tests added, 69
`order` re-sampled). Classes re-computed with the unchanged scripts
(`classify.py`, `probe_report.py`; per-test evidence in
`~/dev/paperparse-recovery/pkg63-work/classes/`); the one hand override (H-g → H-a) still applies.

### Pass rates by type

| type | fold A n | fold A % | fold B n | fold B % | B − A |
|---|---:|---:|---:|---:|---:|
| **overall** | 10994 | 95.9 | 4471 | 91.2 | -4.7 |
| text_present | 3054 | 99.0 | 1413 | 97.9 | -1.1 |
| order | 2774 | 98.7 | 1224 | 97.5 | -1.1 |
| table_cell | 1415 | 90.6 | 493 | 80.3 | -10.3 |
| in_section | 800 | 91.8 | 360 | 85.6 | -6.2 |
| citation | 869 | 94.4 | 252 | 88.1 | -6.3 |
| reference ⚑ | 728 | 100.0 | 0 | — | — |
| heading | 469 | 84.0 | 219 | 82.6 | -1.4 |
| region_not_flow | 210 | 100.0 | 149 | 100.0 | +0.0 |
| url | 137 | 97.1 | 97 | 78.4 | -18.7 |
| equation | 89 | 66.3 | 137 | 42.3 | -24.0 |
| table_shape ⚑ | 125 | 89.6 | 46 | 76.1 | -13.5 |
| figure ⚑ | 114 | 92.1 | 41 | 100.0 | +7.9 |
| footnote ⚑ | 114 | 100.0 | 5 | 100.0 | +0.0 |
| metadata_email ⚑ | 24 | 100.0 | 6 | 100.0 | +0.0 |
| metadata_authors ⚑ | 20 | 100.0 | 6 | 66.7 | -33.3 |
| metadata_title ⚑ | 20 | 100.0 | 6 | 83.3 | -16.7 |
| text_absent ⚑ | 13 | 100.0 | 12 | 91.7 | -8.3 |
| ref_count ⚑ | 19 | 63.2 | 5 | 40.0 | -23.2 |

⚑ = fewer than 50 tests on fold B.

### Failure classes

| type | class | fold A | share A | fold B | share B | examples |
|---|---|---:|---:|---:|---:|---|
| heading | H-a | 59 | 78.7 | 35 | 92.1 | `vaswani2017-attention/arxiv:e0db923e09ff`, `devlin2019-bert/arxiv:4f8063b25229`, `peters2018-elmo/venue:1b18ee38054f` |
| heading | H-b | 1 | 1.3 | 0 | 0.0 | `ioffe2015-batchnorm/arxiv:5f7182a80de4` |
| heading | H-c | 10 | 13.3 | 2 | 5.3 | `devlin2019-bert/arxiv:e87bec0d7d2e`, `strubell2019-energy/arxiv:ac67c5944dd0`, `zarate2026-specialist-memory/arxiv:f3772b595e30` |
| heading | H-d | 0 | 0.0 | 0 | 0.0 |  |
| heading | H-g | 5 | 6.7 | 1 | 2.6 | `peters2018-elmo/venue:5f22254bc5cf`, `chen2020-simclr/venue:e4468d98a9dc`, `zarate2026-specialist-memory/arxiv:e7c28b49329b` |
| heading | **all failures** | 75 | 100 | 38 | 100 | |
| in_section | S-a | 57 | 86.4 | 44 | 84.6 | `vaswani2017-attention/arxiv:0c468b9a89e6`, `devlin2019-bert/arxiv:f1b0cb1bff05`, `strubell2019-energy/arxiv:069c57916dc7` |
| in_section | S-b | 9 | 13.6 | 8 | 15.4 | `devlin2019-bert/arxiv:79d2d872d92a`, `he2016-resnet/venue:01d9e0f9c4fc`, `ioffe2015-batchnorm/arxiv:3a2e2bde67c2` |
| in_section | S-g | 0 | 0.0 | 0 | 0.0 |  |
| in_section | **all failures** | 66 | 100 | 52 | 100 | |
| equation | E-a | 0 | 0.0 | 1 | 1.3 | `zhao2026-intrusion-fewshot/arxiv:b18bf2c4e89c` |
| equation | E-b | 1 | 3.3 | 1 | 1.3 | `kingma2014-vae/arxiv:47ad9a566c9a`, `dospolova2026-gaussian-regularity/arxiv:80b46f8752b0` |
| equation | E-c | 6 | 20.0 | 22 | 27.8 | `chen2016-xgboost/arxiv:cbe32d60bce3`, `dosovitskiy2021-vit/arxiv:d26be4587659`, `khan2026-isac-privacy/arxiv:1ecb723b5a79` |
| equation | E-d | 23 | 76.7 | 55 | 69.6 | `strubell2019-energy/arxiv:a2c9bb310492`, `finn2017-maml/arxiv:0d925e74b2b5`, `chen2016-xgboost/arxiv:0acda291ad70` |
| equation | E-e | 0 | 0.0 | 0 | 0.0 |  |
| equation | E-g | 0 | 0.0 | 0 | 0.0 |  |
| equation | **all failures** | 30 | 100 | 79 | 100 | |
| table | T-a | 39 | 26.7 | 78 | 72.2 | `chen2020-simclr/arxiv:05e78bc105b9`, `zarate2026-specialist-memory/arxiv:03c1f09f616f` |
| table | T-b | 30 | 20.5 | 2 | 1.9 | `vaswani2017-attention/arxiv:516e5f953c66`, `devlin2019-bert/arxiv:1ae2933bcd19`, `peters2018-elmo/arxiv:451b26d77345` |
| table | T-c | 6 | 4.1 | 3 | 2.8 | `vaswani2017-attention/venue:17b9c753ac55`, `finn2017-maml/arxiv:0f2f06e19c3b`, `chen2020-simclr/arxiv:26fe6a7bf464` |
| table | T-d | 71 | 48.6 | 25 | 23.1 | `devlin2019-bert/arxiv:4bccdf83edd2`, `peters2018-elmo/arxiv:0f78bfbaffaa`, `strubell2019-energy/venue:89844fc4b681` |
| table | T-e | 0 | 0.0 | 0 | 0.0 |  |
| table | **all failures** | 146 | 100 | 108 | 100 | |
| metadata_title | M-a | 0 | — | 1 | 100.0 | `chou2026-double-dots/arxiv:d953781008be` |
| metadata_title | M-b | 0 | — | 0 | 0.0 |  |
| metadata_title | M-c | 0 | — | 0 | 0.0 |  |
| metadata_title | M-g | 0 | — | 0 | 0.0 |  |
| metadata_title | **all failures** | 0 | 100 | 1 | 100 | |
| footnote | F-a | 0 | — | 0 | — |  |
| footnote | F-b | 0 | — | 0 | — |  |
| footnote | **all failures** | 0 | 100 | 0 | 100 | |

Unclassified: 0 (fold A 317, fold B 278 failures of the classified types).

Details:
- H-a by gold heading level (2 = subsection, 3 = subsubsection, 4 = paragraph): `3` A 24 / B 22; `4` A 27 / B 0; `2` A 8 / B 13
- H-a by text-layer evidence: `same baseline` A 55 / B 1; `same line` A 4 / B 34
- H-c role: `paragraph` A 10 / B 1; `reference_entry` A 0 / B 1
- H-c role_source: `vlm` A 10 / B 2
- H-c role_alt: `None` A 10 / B 1; `list_item` A 0 / B 1
- H-c block: `own block` A 10 / B 1; `title merged with other text` A 0 / B 1
- H-b reason: `title text differs` A 1 / B 0
- S-a by H class of the section heading: `H-a` A 31 / B 40; `H-c` A 25 / B 2; `H-g` A 0 / B 2; `H-b` A 1 / B 0
- S-b: `text not found in the flow` A 7 / B 2; `text in another section` A 2 / B 6
- E-d forms (digits → #; position of the token in the glyphs): `(#) inner` A 18 / B 26; `(##) inner` A 5 / B 28; `(#c) inner` A 0 / B 1
- E-c Equation.number: `None` A 2 / B 14; `another row's number` A 4 / B 8
- T-b rows off (pred − gold): `-1` A 29 / B 1; `1` A 1 / B 0; `-2` A 0 / B 1
- T-c cols off (pred − gold): `-1` A 2 / B 2; `1` A 2 / B 0; `2` A 2 / B 0; `6` A 0 / B 1
- T-d: `cell found, neighbour wrong` A 49 / B 25; `cell text not found` A 22 / B 0
- T-a has_multispan: `False` A 0 / B 78; `True` A 39 / B 0
- T-b has_multispan: `True` A 20 / B 1; `False` A 10 / B 1
- T-c has_multispan: `True` A 6 / B 3
- T-d has_multispan: `True` A 54 / B 18; `False` A 17 / B 7
- T-e has_multispan: 
- M-b:

What changed against the PKG-57 tables: fold B H-b 13 → 0 and the 51 S-a behind them are gone
(the appendix-label scorer artefact); fold B heading failures are now H-a 35 (92 %), H-c 2, H-g 1;
`in_section` S-a 44 (40 behind H-a). Fold A is unchanged in every class. Fold B now has 539 table
tests (493 `table_cell`, 46 `table_shape`) from 6 papers (zarate2026 273, viqueira2026 80,
srinivasan2026 65, zhao2026 62, belov2026 46, sarvghadi2026 13), 108 of them failing.

### Table classes on fold B

- **T-a (no predicted table with the label): 78** — 72 `table_cell` + 6 `table_shape`, all from
  one paper (zarate2026, IEEEtran): 6 appendix tables (`TABLE XVIII`–`TABLE XXIII`, hyperparameter
  tables, 18 × 4 and similar) for which the parse holds no table at all (the parse has
  `Table I`–`Table XVII`). `has_multispan`: False 78 / True 0. Fold A's T-a (39) is all multispan,
  fold B's none: on fold B the missing tables are plain grids, so T-a is not a spanning-header
  effect there.
- **T-b (row count off): 2** — 2 `table_shape`, one each from viqueira2026 and belov2026 (both
  revtex; rows −1 and −2). `has_multispan`: True 1 / False 1. Fold A's dominant pattern (29 of
  30 one row short) appears once.
- **T-c (column count off): 3** — 3 `table_shape`, zhao2026 1 and belov2026 2 (cols +6 once, −1
  twice). `has_multispan`: True 3 / False 0.
- **T-d (shape right, cell text or neighbour wrong): 25** — all `table_cell` with "cell found,
  neighbour wrong" (0 "cell text not found"): srinivasan2026 14, zarate2026 6, zhao2026 3,
  viqueira2026 1, belov2026 1. `has_multispan`: True 18 / False 7.
- **T-e (label on several tables / continuation): 0.**

Fold B table failures are therefore dominated by one paper's six missing appendix tables (T-a,
72 % of fold-B table failures, one paper); excluding them, fold B table tests pass at 431 / 461
(93.5 %). T-b — the class PKG-49 targets — has 2 fold-B failures; T-c / T-d (PKG-50) have 28.

## After PKG-58 (2026-11-18)

Run-in heads (`page_layout.runin`, accepted) and the heading policy (`heading_policy: vlm`,
accepted as a simplification); runs `q58-runin` / `q58-runin-b` (classes re-computed with the
unchanged `classify.py`; evidence in `~/dev/paperparse-recovery/pkg58-work/classes/`).
`q58-hpolicy(-b)` differs from them by one fold-B `metadata_title` test only.

| class | fold A before → after | fold B before → after |
|---|---:|---:|
| heading H-a | 59 → 6 | 35 → 13 |
| heading H-b | 1 → 1 | 0 → 0 |
| heading H-c | 10 → 6 | 2 → 1 |
| heading H-g | 5 → 4 | 1 → 0 |
| in_section S-a | 57 → 27 | 44 → 30 |
| in_section S-b | 9 → 11 | 8 → 13 |

- Still-failing H-a: fold A 6 / 6 "span differs from the gold title"; fold B 11 "span differs",
  2 "not flagged". The fold-B "span differs" cases are one single-column math paper whose
  subsection heads print a bold number and an italic title (`1.1.` + *Title.*): the leading
  style run is the number alone, so the section title is the number. Not addressed (a rule
  joining a number run to the next run would be a new heading rule; architect decision).
- The VLM never returned a `level` with a `runin` flag (0 / 304): every run-in level is
  "enclosing own-line heading + 1"; heading `level` sub-check A 390/394 → 418/452,
  B 148/181 → 171/205 (the heading test does not gate on it).
- 0 `heading` + `runin` conversions on either fold (the fold-B "head swallowed its paragraph"
  blocks of the probe came back as `paragraph` in the re-run); 10 flags ignored for no style
  boundary (fold A), 0 for wrong role; 4 title spans contain a math / script span.

## After PKG-60 behaviour 0 (2026-11-18)

Line-anchored equation number lookup (`equations.number_anchor: line_end`, accepted); runs
`q60-eq-anchor` / `q60-eq-anchor-b` against `q58-hpolicy` / `q58-hpolicy-b` (classes re-computed
with the unchanged `classify.py`; evidence in `~/dev/paperparse-recovery/pkg60-work/classes/`).

| class | fold A before → after | fold B before → after |
|---|---:|---:|
| equation E-a | 1 → 0 | 1 → 0 |
| equation E-b | 0 → 0 | 1 → 0 |
| equation E-c | 5 → 2 | 24 → 11 |
| equation E-d | 24 → 0 | 50 → 0 |
| equation pass rate | 66.3 → 97.8 % (89) | 44.5 → 92.0 % (137) |

- E-d is gone on both folds: every number that ended a text-layer line but not the joined glyph
  string is now found. The E-a / E-b / part of the E-c cases that also flipped had their gold row
  number on the last numbered line of an `Equation` whose glyph string did not end with it.
- Remaining E-c (A 2, B 11): one `Equation` covers several numbered rows (2–6 number lines in its
  glyphs; in every case all gold numbers are among the `Equation`'s own text-layer lines, none in a
  separate block). Fold B: 8 of 11 in one paper's two subequation displays (`(17a)–(17e)`, one
  `Equation` of 4 blocks numbered `17e`; `(27a)–(27f)`, one `Equation` of 21 blocks numbered
  `27f`). 2 of the 8 (`27b`, `27d`) are attributed by `classify.py` to an `Equation` of the other
  column at the same height (vertical-overlap match); their tokens are in the 21-block display.
- Displays with 0 / 1 / ≥ 2 number lines: fold A 92 / 87 / 2, fold B 168 / 129 / 5.

## Fold B extended (PKG-64, 2026-11-18)

Fold B grew from 9 to **11 papers** (`tian2026-gpu-nvmeof`: cs.DC, `article` two-column, 9 pages;
`garg2026-ai-caregivers`: cs.HC, `acmart` manuscript, single column, 21 pages), chosen from source
properties only (`bench/dev2-selection.md`, section PKG-64; quota shortfall named there). Runs:
fold A `q60-eq-anchor` (unchanged), fold B **`base-b2`** (default config `016536ce7c73`, cache rw,
`--llm-concurrency 2`; the 9 old papers replayed from cache with **0 flips** vs `q60-eq-anchor-b`
on all 4 471 common tests; 0 crashed pairs, 0 verify errors). Classes re-computed with the
unchanged `classify.py` / `probe_report.py`; evidence in
`~/dev/paperparse-recovery/pkg64-work/classes/`. **Unclassified: 0.**

### Pass rates by type

| type | fold A n | fold A % | fold B n (before → now) | fold B % (before → now) | B − A now |
|---|---:|---:|---:|---:|---:|
| **overall** | 10994 | 96.9 | 4471 → 5754 | 93.3 → 94.5 | −2.4 |
| text_present | 3054 | 99.0 | 1413 → 1777 | 97.8 → 98.3 | −0.8 |
| order | 2774 | 98.6 | 1224 → 1542 | 97.3 → 97.9 | −0.8 |
| table_cell | 1415 | 90.6 | 493 → 670 | 80.3 → 84.9 | −5.7 |
| in_section | 800 | 95.2 | 360 → 440 | 88.1 → 89.3 | −5.9 |
| citation | 869 | 94.4 | 252 → 312 | 88.1 → 89.4 | −4.9 |
| reference | 728 | 100.0 | 0 → 53 | — → 100.0 | +0.0 |
| heading | 469 | 96.4 | 219 → 305 | 93.6 → 92.5 | −3.9 |
| region_not_flow | 210 | 100.0 | 149 → 211 | 100.0 → 100.0 | +0.0 |
| url | 137 | 97.1 | 97 → 149 | 78.4 → 85.9 | −11.2 |
| equation | 89 | 97.8 | 137 → 137 | 92.0 → 92.0 | −5.8 |
| table_shape | 125 | 89.6 | 46 → 61 | 76.1 → 82.0 | −7.6 |
| figure ⚑ | 114 | 92.1 | 41 → 48 | 97.6 → 97.9 | +5.8 |
| footnote ⚑ | 114 | 100.0 | 5 → 5 | 100.0 → 100.0 | +0.0 |
| metadata_title ⚑ | 20 | 100.0 | 6 → 8 | 100.0 → 100.0 | +0.0 |
| metadata_authors ⚑ | 20 | 100.0 | 6 → 8 | 66.7 → 75.0 | −25.0 |
| metadata_email ⚑ | 24 | 100.0 | 6 → 7 | 100.0 → 100.0 | +0.0 |
| text_absent ⚑ | 13 | 100.0 | 12 → 15 | 91.7 → 93.3 | −6.7 |
| ref_count ⚑ | 19 | 63.2 | 5 → 6 | 40.0 → 50.0 | −13.2 |

⚑ = fewer than 50 tests on fold B. The 2 added papers pass 97.2 % (tian) and 99.1 % (garg); they
contain no numbered displays, so equation evidence is unchanged.

### Failure classes, with the number of papers each class comes from

| type | class | fold A (papers) | fold B now (papers) | fold B per paper |
|---|---|---:|---:|---|
| heading | H-a | 6 (2) | 21 (2) | dospolova2026 13, tian2026 8 |
| heading | H-b | 1 (1) | 0 | |
| heading | H-c | 6 (1) | 2 (2) | zarate2026 1, tian2026 1 |
| heading | H-d | 0 | 0 | |
| heading | H-g | 4 (2) | 0 | |
| in_section | S-a | 27 (4) | 34 (3) | dospolova2026 29, tian2026 4, zarate2026 1 |
| in_section | S-b | 11 (4) | 13 (4) | dospolova2026 6, zhao2026 4, zarate2026 2, khan2026 1 |
| in_section | S-g | 0 | 0 | |
| equation | E-c | 2 (2) | 11 (4) | khan2026 8, dospolova2026 1, zhao2026 1, zarate2026 1 |
| equation | E-d | 0 | 0 | |
| equation | E-a / E-b / E-e / E-g | 0 | 0 | |
| table | T-a | 39 (1) | 78 (1) | zarate2026 78 (all `has_multispan` false) |
| table | T-b | 30 (4) | 2 (2) | viqueira2026 1, belov2026 1 |
| table | T-c | 6 (3) | 3 (2) | belov2026 2, zhao2026 1 |
| table | T-d | 71 (7) | 29 (6) | srinivasan2026 14, zarate2026 6, garg2026 4, zhao2026 3, viqueira2026 1, belov2026 1 |
| table | T-e | 0 | 0 | |
| metadata_title / footnote | all | 0 | 0 | |

- Fold B H-a now comes from **2 papers** (was 1 after PKG-58: dospolova2026 13): tian2026 adds 8
  run-in heads (`\paragraph`, gold level 4, same-baseline evidence). Fold B heading evidence thus
  spans 3 papers with failures (dospolova2026, tian2026, zarate2026) out of 4 with ≥ 5
  `\paragraph` / `\subsubsection` (the 4th, garg2026, passes all its 50 heading tests; belov2026 is
  the 5th quota paper of PKG-57 and also passes).
- E-c and E-d unchanged (no displays in the added papers): E-c still from 4 papers, 8 of 11 in
  khan2026.
- T classes: the added papers contribute only T-d 4 (garg2026); T-a stays a single-paper class
  (zarate2026, 78). Table evidence on fold B now spans 7 papers with table tests that fail.

## After milestone 1 (PKG-68, 2026-11-18)

Open folds only (best pair `q60-eq-anchor` / `base-b2`). Key-off ablations of the two PKG-44 keys,
cache replay at `--llm-concurrency 2` (0 new LLM calls in all four runs; only the 3 / 7 known
uncached failed attempts were re-tried, as in the baselines; 0 crashed pairs, 0 verify errors).
Scripts and evidence: `~/dev/paperparse-recovery/pkg68-work/` (`transfer.py`, `classify_cite.py`,
`classify_level.py`, `classes/`, `cmp-*.md`).

### Transfer of the PKG-44 keys (on = best pair, off = ablation; flips off → on)

| key (ablation run) | fold | citation on / off (Δ) | refs given mention on / off | overall on / off | f→p / p→f (per paper) | papers with 80 % of f→p | verdict |
|---|---|---|---|---|---|---|---|
| `group_mentions` (`q68-cite-nogroups`) | A | 94.36 / 78.83 (**+15.54**) | 95.6 / 79.8 | 96.91 / 95.68 | 135 / 0 (simclr 26, maml 24, bert 22, vit 14, elmo 14, resnet 10, attention 7, sbert 6, strubell 6, xgboost 6) | 6 of 10 | **kept** |
| `group_mentions` (`q68-cite-nogroups-b`) | B | 89.42 / 78.53 (**+10.90**) | 92.7 / 81.4 | 94.47 / 93.88 | 34 / 0 (zhao 13, belov 7, garg 4, zarate 4, chou 3, viqueira 2, khan 1) | 4 of 7 | |
| `numeric_gate: marker` (`q68-cite-docgate`) | A | 94.36 / 88.15 (**+6.21**) | 95.6 / 95.3 | 96.91 / 96.42 | 54 / 0 (he2016-resnet 54) | 1 of 1 | **kept** (fold B inactive) |
| `numeric_gate: marker` (`q68-cite-docgate-b`) | B | 89.42 / 89.42 (**±0.00**) | 92.7 / 92.7 | 94.47 / 94.47 | 0 / 0 | — | |

No other type moved in any of the four runs (every flip is a `citation` test). Verdict rule
(checkpoint 3, decision A): fold-B citation on − off ≥ 0 and no type with ≥ 50 tests > 1.0 pp lower
with the key on, on either fold. `numeric_gate` meets it with Δ = 0: on fold B no document cites a
number above its reference count, so the key does not act there (its transfer is untestable on
fold B, not shown positive).

### Citation failure classes (every failing `citation` test in one class; 0 unclassified)

| class | fold A tests / papers (1 / ≥ 2 titles) | fold B tests / papers (1 / ≥ 2 titles) |
|---|---|---|
| C-1 context not found | 6 / 1 (6 / 0) — devlin2019-bert 6 | 1 / 1 (1 / 0) — zarate2026 |
| C-2a no mention near, a title not in the bibliography | 0 | 0 |
| C-2b no mention near, titles in the bibliography | 5 / 4 (3 / 2) | 10 / 1 (10 / 0) — dospolova2026 10 |
| C-3a mention near, a title not in the bibliography | 0 | 0 |
| C-3b nearest mention covers some, not all titles | 18 / 6 (0 / 18) — simclr 7, maml 4, strubell 2, batchnorm 2, vit 2, xgboost 1 | 20 / 7 (0 / 20) — zhao 7, belov 5, chou 3, viqueira 2, khan 1, zarate 1, garg 1 |
| C-3c nearest mention covers no title (ref_ids non-empty) | 20 / 5 (20 / 0) — batchnorm 12, resnet 3, bert 2, sbert 2, elmo 1 | 2 / 1 (2 / 0) — garg2026 |
| C-3d nearest mention unresolved / no ref_ids | 0 | 0 |
| total | 49 / 10 | 33 / 8 |

C-3b (a multi-reference group whose mention carries only part of the group's references) is the
largest class on fold B (20 of 33) and second on fold A (18 of 49); every C-3b test has ≥ 2 gold
titles. C-3c on fold A is mostly one paper (batchnorm 12). Every gold title of every failing test
is in some `Reference.raw` (C-2a / C-3a = 0).

### Heading level mismatches (passing `heading` tests with `level` false)

Gold depth = 1 + gold depth of the parent heading test (resolved through the PDF's heading tests;
4 ambiguous parent titles on A, 1 on B resolved to the nearest preceding page; 0 unknown).

| class | fold A tests / papers | fold B tests / papers |
|---|---|---|
| L-skip (gold level > gold depth, predicted = depth) | 17 / 3 — (4, 2 → 2) 9, (4, 3 → 3) 8; bert 8, attention 6, vae 3 | 5 / 1 — (4, 3 → 3) 5; garg2026 |
| L-depth, run-in | 10 / 1 — simclr 10 | 4 / 1 — zarate2026 4 |
| L-depth, own line | 7 / 2 — simclr 6, resnet 1 | 32 / 8 — viqueira 17, belov 7, 6 others 8 |
| L-unknown | 0 | 0 |
| total = level false | 34 (of 452) | 41 (of 282) |
| level rate as scored | 92.5 % (418 / 452) | 85.5 % (241 / 282) |
| level rate if "predicted = gold depth" | 96.2 % (435 / 452; 17 false → true, 0 true → false) | 87.2 % (246 / 282; 5 → true, 0 → false) |

(gold level, gold depth → predicted). Rank skips are half of the fold-A mismatches (17 / 34, all
`paragraph` = 4 under a section or subsection) and an eighth of fold B's (5 / 41); the bulk on
fold B is own-line headings at the wrong depth (32, of which 17 in one paper). A depth-based
comparison would change no `heading` pass state.

## After PKG-66 step 0 (2026-11-18)

- `classify.py` now attributes a gold number's text line to the `Equation` whose own blocks (its `cont` chain) contain that line, and only otherwise to a vertically and horizontally overlapping `Equation` (old script kept as `classify.pre-pkg66.py`); re-run on `q60-eq-anchor` / `base-b2`.
- Class totals unchanged on both folds (fold A E-c 2, fold B E-c 11; every other class identical); measurement only, no score, test or ledger change.
- Attribution changed for 2 tests, both fold B (`27b`, `27d`): from an `Equation` of the other column at the same height to the 21-block display that holds their tokens; all 13 E-c tests now sit in one of the 7 multi-number displays (fold A 2, fold B 5), 2 of which (one per fold) join two separately numbered equations across a page break.

## After PKG-69 (truncation retry, 2026-11-18)

`tables.truncation_retry: double` (accepted; `q69-trunc-retry` / `q69-trunc-retry-b` vs `q60-eq-anchor` / `base-b2`).
Table failure classes (`table_cell` + `table_shape`, `classify.py`), tests / papers:

| class | fold A before → after | fold B before → after |
|---|---|---|
| T-a (no predicted table with the label) | 39 / 1 → 39 / 1 (chen2020-simclr, invalid grids) | 78 / 1 → **0** (zarate2026 p21, truncated first view) |
| T-b | 30 → 30 | 2 → 2 |
| T-c | 6 → 6 | 3 → 3 |
| T-d | 71 → 71 | 29 → 29 |
| total | 146 → 146 | 112 → 34 |

- Fold A: the behaviour never triggers (0 table requests issued, 0 flips, identical classes): `T inactive` (protocol item 12).
- Fold B: all 78 gained tests come from one document and one page (zarate2026 p21, six tables, 237 gold cells; answer 8 414 completion tokens at the 16 000 budget, ≈ 35.5 tokens / gold cell). Second views: zhao2026 Table II (320 gold cells) answered at 12 000 (7 591 tokens), the table loses `unverified`; belov2026 Table II (245 gold cells) cut again at 12 000 (> 49 tokens / gold cell, a likely repetition loop) and stays `unverified`. No kept version changed (all recovered tables agree with their second view).
- Remaining fold-B table failures: T-d 29 (6 papers) is the largest class; the fold-A T-a 39 are span-collision drops (PKG-70 target).

## After PKG-66 (equation rows, 2026-11-18)

`equations.number_rows: true` (accepted; `q66-eq-rows` / `q66-eq-rows-b` vs `q69-trunc-retry` / `q69-trunc-retry-b`).
Equation failure classes (`classify.py`), tests:

| class | fold A before → after | fold B before → after |
|---|---|---|
| E-c (display holds the number, record carries another) | 2 → 1 | 11 → 4 |
| other E classes | 0 → 0 | 0 → 0 |

- Eligible displays (one page, ≥ 2 line-end tokens): A 1, B 4; all gave k ≥ 2 records; numbers returned 12 / confirmed 12 / dropped 0 (B), 2 / 2 / 0 (A); 0 fallbacks, 0 truncations; key-off number always among the confirmed ones. No eligible display with non-number bracket tokens on this baseline.
- Remainder: A 1 and B 1 test in the one cross-page display per fold (not eligible, R1); B 3 tests in one display whose blocks sit in both columns of one page: the crop is the union box, and the VLM read only the 2 rows of the right-column part (2 of 5 tokens), both attempts.
- Cross-page census (key-on documents, no LLM call): fold A 2 displays span a page break (2 papers): tokens first / later page 1 / 1 (1 failing test), 1 / 0 (0). Fold B 5 displays (3 papers): 1 / 1 (1 failing test), 1 / 0 (0), 0 / 0 three times (0).
- Gains: A 1 test (1 paper); B 7 tests from 3 papers (5 + 1 + 1).

## After PKG-70 (table grid output, 2026-11-18) — rejected, default stays `cells`

`tables.output: grid` (`q70-tables-grid` / `q70-tables-grid-b` vs `q66-eq-rows` / `q66-eq-rows-b`).
Table failure classes (`classify.py`; T-a split by the run's diagnostics on the test's page), tests:

| class | fold A before → after | fold B before → after |
|---|---|---|
| T-a truncated page / invalid grid / other | 0 / 39 / 0 → 0 / 0 / 0 | 0 / 0 / 0 → 0 / 0 / 0 |
| T-b (row structure) | 30 → 43 | 2 → 3 |
| T-c | 6 → 14 | 3 → 6 |
| T-d (neighbour wrong) | 71 → 145 | 29 → 29 |
| total | 146 → 202 | 34 → 38 |

- The invalid-grid class is gone by construction (chen2020-simclr Tables 7 / B.2: 38 f→p), and
  the `cell` sub-check rises (A 95.3 → 97.6 %), but the neighbour sub-checks fall (A `up`
  97.8 → 92.9, `down` 98.0 → 93.6; B −0.2 / −0.4).
- Main mechanism (63 of fold A's 94 p→f lie on a page with a `table_grid_ragged` diagnostic;
  30 ragged grids on A, 6 on B; 0 orphan markers): the model leaves out the empty stub entry
  at the start of a row (`["392k", "363k", …]` under a header that starts with the stub
  column), the row is one short, and right-padding moves every value one column left. The
  cells format avoided this through explicit column indices.
- Second mechanism (clean pages, e.g. a full-width group-title row): rows written
  `["title", "", ""]` where the cells answers gave the title `cs = 3`; the model rarely uses
  `"<<"` for full-width rows, so the rows above / below change neighbours.
- Fold A per paper (table tests, p→f / f→p): devlin2019-bert 38 / 1, chen2020-simclr 25 / 30,
  reimers2019-sbert 17 / 0, vaswani2017-attention 6 / 2, he2016-resnet 5 / 1,
  dosovitskiy2021-vit 2 / 1, peters2018-elmo 1 / 1, finn2017-maml 0 / 2. Fold B: belov 1 / 0,
  tian 2 / 0, zhao 1 / 0.

## After PKG-73 (table grid output re-specified, 2026-11-18) — rejected, default stays `cells`

`tables.output: grid`, prompt `tables/v3+grid` (`q73-grid-width` / `q73-grid-width-b` vs
`q66-eq-rows` / `q66-eq-rows-b`; `q70-*` beside). Table failure classes (`classify.py`), tests:

| class | fold A before → q70 → q73 | fold B before → q70 → q73 |
|---|---|---|
| T-a truncated / invalid / other | 0 / 39 / 0 → 0 → 0 | 0 → 0 → 0 |
| T-b (row structure) | 30 → 43 → 50 | 2 → 3 → 3 |
| T-c | 6 → 14 → 10 | 3 → 6 → 3 |
| T-d (neighbour wrong) | 71 → 145 → 94 | 29 → 29 → 11 |
| total | 146 → 202 → 154 | 34 → 38 → 17 |

- Both PKG-70 mechanisms are largely removed. Ragged tables (attempt 0, first + second view):
  A 30 → 8, B 6 → 4; the re-ask cleared 6 of 8 on A (2 first-view re-asks changed nothing)
  and 3 of 4 on B; tables still ragged in kept answers A 2, B 1. Rows whose only text is in
  the first position (kept first views, unique requests): written `"<<"` / `""` A 0 / 33 →
  28 / 7, B 1 / 19 → 26 / 0. p→f on ragged pages A 63 → 11.
- Fold B gains (table_cell +2.7, has_multispan +11.1, up / down +2.4 / +1.7) come from three
  papers (srinivasan 14, garg 4, zhao 3); fold A keeps the chen invalid-grid recovery (37
  f→p) but loses 51, mostly on clean pages (40), mostly `up` / `down` (vaswani Tables 3 / 4,
  devlin Tables 6 / 8, the latter in header rows 1–3) — the vertical-structure class the
  PKG-78 census names, not an encoding fault the width check can see.
- table_shape −1.6 on both folds (A 2 tests, B 1) fails N; T fails on fold A.

## After PKG-48 behaviour T (invalid-grid re-ask, 2026-11-18) — rejected (G short), default stays off

`tables.invalid_requery: true` (`q48-table-requery` / `q48-table-requery-b` vs `q66-eq-rows` /
`q66-eq-rows-b`). Table failure classes (`classify.py`), tests (table_cell + table_shape):

| class | fold A before → after | fold B before → after |
|---|---|---|
| T-a (no table) | 39 (36 + 3) → 0 | 0 → 0 |
| T-b (row count) | 30 (23 + 7) → 30 | 2 → 2 |
| T-c (column count) | 6 (3 + 3) → 20 (14 + 6) | 3 → 3 |
| T-d (neighbour wrong) | 71 → 71 | 29 → 29 |
| total | 146 → 121 | 34 → 34 |

- Fold A: 3 invalid first-view objects (one paper, two PDFs), all named a caption no valid
  table named → 3 re-asks, 3 tables recovered; 25 of the 39 T-a tests pass, the other 14
  moved to T-c: the grid reading of the two stacked-header tables has the wrong width
  (16x5 vs gold 18x4; 5x8 vs 6x7) — the header / vertical-structure class PKG-73 and PKG-78
  name, not a collision. Their cells second views: one disagreeing (shape 17x4, grounded tie,
  first kept), one invalid again (the cells encoding fails on that table twice).
- 0 p→f on both folds; fold B has no invalid first-view object (`T inactive`).
- Generalisation: the trigger is a property of the answer (colliding spans), not of a
  paper; the blind `cell` gap (lost tables) is where it would show at milestone 2 if the
  key were on.

## After PKG-85 (gold regenerated, 2026-11-18)

Measurement change (`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-85): locator block chains,
unparsed math in running text, reference titles from `ltx_bib_title` when there is no `.bbl`;
gold and tests of all four splits regenerated; fold B grows to **13 papers**
(`chaouch2026-functional-arch`, `kessler2026-competition-cutoff`, the two PKG-64 candidates whose
gold was unusable because of the locator defect). Restated pair **`r85-a` / `r85-b`** (default
config `02c56557180b`; `r85-a` cache replay `ro`, 901 / 901 cached, 0 attempts; `r85-b` `rw`,
`--llm-concurrency 2`: the 11 old papers replay with 0 attempts except the 7 known re-issued
failure records — tables zarate2026 1, tables_verify zhao2026 1 + belov2026 2, equations
chou2026 1 + viqueira2026 2 — the two added papers cold, 158 calls, 377 s + 342 s). Flips on
the tests common to before / after (same test id): fold A 0 / 0 on 10 143, fold B 0 / 0 on
5 142. Classes re-computed with the unchanged `classify.py` / `classify_cite.py` /
`probe_report.py` and a parametrised copy of `classify79.py` (run ids as arguments; tests PKG-79
did not adjudicate are listed instead of failing the assert); evidence in
`~/dev/paperparse-recovery/pkg85-work/classes/`. **Unclassified: 0** (probe and PKG-68 classes).

### Pass rates by type

| type | A n before → after | A % before → after | B (11) n before → after | B (11) % before → after | B (13) n | B (13) % | added 2 papers (n, %) |
|---|---|---|---|---|---:|---:|---|
| **overall** | 10994 → 11026 | 96.92 → 96.87 | 5754 → 6145 | 95.95 → 93.95 | 7145 | 93.83 | 1000, 93.1 |
| text_present | 3054 → 3063 | 99.0 → 99.0 | 1777 → 1779 | 98.3 → 98.3 | 2190 | 98.6 | 411, 100.0 |
| order | 2774 → 2775 | 98.6 → 98.7 | 1542 → 1542 | 97.9 → 97.9 | 1801 | 98.1 | 259, 99.6 |
| table_cell | 1415 | 90.6 → 90.6 | 670 | 95.7 → 95.7 | 706 | 95.9 | 36, 100.0 |
| in_section | 800 | 95.2 → 94.9 | 440 | 89.3 → 88.9 | 520 | 80.8 | 80, 36.2 |
| citation | 869 → 880 | 94.4 → 94.0 | 312 → 414 | 89.4 → 73.2 | 466 | 75.5 | 52, 94.2 |
| reference | 728 → 739 | 100.0 → 100.0 | 53 → 334 | 100.0 → 83.2 | 334 | 83.2 | 0 (no `ltx_bib_title`, no usable `.bbl` title) |
| heading | 469 | 96.4 → 96.4 | 305 | 92.5 → 92.5 | 326 | 89.9 | 21, 52.4 |
| region_not_flow | 210 | 100.0 | 211 | 100.0 | 282 | 100.0 | 71, 100.0 |
| equation | 89 | 98.9 → 98.9 | 137 | 97.1 → 97.1 | 186 | 96.8 | 49, 95.9 |
| url | 137 | 97.1 | 149 | 85.9 | 149 | 85.9 | 0 |
| table_shape | 125 | 89.6 | 61 | 91.8 | 64 | 92.2 | 3, 100.0 |
| figure | 114 | 92.1 | 48 | 97.9 | 58 | 98.3 | 10, 100.0 |
| footnote ⚑ | 114 | 100.0 | 5 | 100.0 | 5 | 100.0 | 0 |
| ref_count ⚑ | 19 | 63.2 | 6 → 11 | 50.0 → 54.5 | 13 | 61.5 | 2, 100.0 |
| metadata_authors ⚑ | 20 | 100.0 | 8 → 9 | 75.0 → 66.7 | 11 | 63.6 | 2, 50.0 |
| metadata_title / email ⚑ | 20 / 24 | 100.0 | 8 / 7 | 100.0 | 9 / 7 | 100.0 | 1, 100.0 |
| text_absent ⚑ | 13 | 100.0 | 15 | 93.3 | 18 | 88.9 | 3, 66.7 |

⚑ = fewer than 50 tests on fold B. Every rate change on the old papers comes from tests that were
added or re-sampled; no common test changed outcome. Fold B (11) drops 2.0 pp because 281 new
`reference` tests (papers without a `.bbl`, references now titled from `ltx_bib_title`: belov2026
105, viqueira2026 54, zhao2026 50, srinivasan2026 45, tian2026 14, khan2026 13) and the `citation`
tests whose targets are now located (312 → 414: 276 added, 122 removed — a removed test is mostly
the same citation re-identified because its `ref_titles` now name the title instead of the raw
start) measure the parser's bibliography on papers where it was not measured before. Added papers: chaouch2026 92.1 %
(502 / 545), kessler2026 94.3 % (429 / 455).

### Failure classes, with the number of papers each class comes from

| type | class | A before | A after | B (11) before | B (11) after | B (13) | added 2 papers |
|---|---|---:|---:|---:|---:|---:|---|
| heading | H-a | 6 (2) | 6 (2) | 21 (2) | 21 (2) | 27 (3) | chaouch 6 |
| heading | H-b | 1 (1) | 1 (1) | 0 | 0 | 3 (2) | kessler 2, chaouch 1 |
| heading | H-c | 6 (1) | 6 (1) | 2 (2) | 2 (2) | 3 (3) | chaouch 1 |
| heading | H-g | 4 (2) | 4 (2) | 0 | 0 | 0 | |
| in_section | S-a | 27 (4) | 28 (4) | 34 (3) | 34 (3) | 85 (5) | chaouch 29, kessler 22 |
| in_section | S-b | 11 (4) | 13 (6) | 13 (4) | 15 (4) | 15 (4) | |
| equation | E-a | 0 | 0 | 0 | 0 | 1 (1) | chaouch 1 |
| equation | E-c | 1 (1) | 1 (1) | 4 (2) | 4 (2) | 5 (3) | chaouch 1 |
| table | T-a / T-b / T-c / T-d | 39 / 30 / 6 / 71 | unchanged | 0 / 2 / 3 / 29 | unchanged | unchanged | 0 |
| citation | C-1 | 6 (1) | 6 (1) | 1 (1) | 2 (2) | 2 (2) | |
| citation | C-2a | 0 | 0 | 0 | 1 (1) | 1 (1) | |
| citation | C-2b | 5 (4) | 8 (5) | 10 (1) | 10 (1) | 13 (2) | chaouch 3 |
| citation | C-3a | 0 | 0 | 0 | 60 (3) | 60 (3) | |
| citation | C-3b | 18 (6) | 18 (6) | 20 (7) | 31 (8) | 31 (8) | |
| citation | C-3c | 20 (5) | 21 (5) | 2 (1) | 7 (3) | 7 (3) | |
| citation | C-3d | 0 | 0 | 0 | 0 | 0 | |

("before" = `q66-eq-rows` / `q66-eq-rows-b` classes of PKG-70 / PKG-79; S-b and C-2b / C-3c on
fold A move by re-sampling only.)

- **C-3a 60 (zhao2026 37, srinivasan2026 21, belov2026 2)** and the 56 failing `reference` tests
  (zhao2026 31, srinivasan2026 23, belov2026 2: "no reference raw contains the title") are one
  parser mechanism seen for the first time: the bibliography of the parsed document does not
  hold the printed title as one string — on zhao2026 the two columns of the reference list are
  interleaved inside entries (`“Adaptable, X. Guan, “When Unknown …”`), on srinivasan2026 40 of
  47 entries are parsed and several hold text of their neighbours, on belov2026 an entry is cut
  before its title. Entry-boundary / reading-order evidence for checkpoint 5 decision C.4
  (PKG-52 re-issue threshold: ≥ 6 failing `reference` / `ref_count` / C-3c tests explained by
  entry boundaries) — counts given here, not decided.
- **PKG-79 mechanisms** (C-3b / C-2b / C-3c): fold A unchanged except 4 tests PKG-79 did not
  adjudicate (re-sampled: C-2b chen2020 1, he2016 1, ioffe2015 1; C-3c he2016 1). Fold B C-3b
  20 → 31: a-link 17 → 27 (belov2026 12, viqueira2026 9, chou2026 3, srinivasan2026 2,
  zhao2026 1 — the PKG-79 fallback rule "source `pdf_link`"), a-brackets 2 → 3 (khan2026 2,
  zarate2026 1), d-destvert 1; C-2b 2-nd-locator 10 (dospolova2026) + 3 not adjudicated
  (chaouch2026); C-3c 3c-destvert 2 (garg2026) + 5 not adjudicated (srinivasan2026 3,
  zhao2026 2 — same bibliographies as C-3a). PKG-82 R's headroom (a-link) on fold B is now 27
  tests from 5 papers (was 17 / 4).
- **Added papers.** chaouch2026: H-a 6 and S-a 29 (amsart section titles; the sections the
  in_section tests need are not found), H-b 1, H-c 1, E-a 1, E-c 1, C-2b 3; kessler2026:
  S-a 22, H-b 2. Their table, order and text tests pass (100 / 99.6 / 100 %); equation 47 / 49.

## After PKG-75 (heading `depth` sub-check, 2026-11-18)

Measurement change (`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-75): heading tests carry
`depth` (gold nesting depth = headings on the gold section path, itself included) beside `level`
(LaTeX rank); sub-check `depth` = predicted level equals it. Replays `q75-depth-a` /
`q75-depth-b` (`ro`, 0 attempts) = `r85-a` / `r85-b` in every pass state and every existing
sub-check (0 flips). Passing heading tests:

| sub-check | fold A | fold B (13 papers) |
|---|---|---|
| `level` (rank) | 92.5 % (418 / 452) | 85.7 % (251 / 293) |
| `depth` (nesting) | **96.2 %** (435 / 452) | **87.4 %** (256 / 293); 11 old papers 246 / 282 = PKG-68 estimate |
| `number` | 90.7 % (350 / 386) | 37.8 % (93 / 246) |
| `parent` | 95.2 % (275 / 289) | 93.5 % (173 / 185) |

Classes below: script `~/dev/paperparse-recovery/pkg75-work/scripts/classify75.py` (no LLM; open
folds only). Printed label = the leading label of the PDF text line where the gold located the
heading (plus a short label run left of it on the same baseline); shapes: arabic-k (k dotted
parts), roman, letter (`A.` in the body; implies depth 2, `A.` under `II.`), appendix (`A`, `A.1`,
`Appendix A` in an appendix; implies 1 + dotted parts), paren (`1)`, `i)`; implies none), none.
Layout: run-in = the predicted section has a `title_span`. Every test is in exactly one class
(0 unclassified; gold element matched for every test).

### D — passing `heading` tests with `depth` false

| D: layout / predicted − gold depth / printed label (implied depth) / parent | fold A tests / papers | fold B tests / papers |
|---|---:|---:|
| run-in / −1 / none (implies none) / parent True | 10 / 1 | 0 |
| own-line / +1 / none (implies none) / parent None | 0 | 8 / 3 |
| own-line / +1 / letter (implies = gold depth) / parent True | 0 | 7 / 1 |
| own-line / +1 / roman (implies = gold depth) / parent None | 0 | 5 / 1 |
| own-line / −1 / appendix (implies = gold depth) / parent False | 4 / 1 | 0 |
| run-in / −1 / paren (implies none) / parent True | 0 | 4 / 1 |
| own-line / −1 / arabic-1 (implies ≠ gold depth) / parent True | 0 | 3 / 1 |
| own-line / −1 / letter (implies = gold depth) / parent False | 0 | 3 / 2 |
| own-line / +1 / appendix (implies = gold depth) / parent None | 1 / 1 | 1 / 1 |
| own-line / +1 / letter (implies = gold depth) / parent False | 0 | 2 / 2 |
| own-line / −1 / appendix (implies = gold depth) / parent True | 2 / 1 | 0 |
| own-line / −1 / arabic-1 (implies ≠ gold depth) / parent False | 0 | 2 / 1 |
| own-line / −1 / arabic-2 (implies = gold depth) / parent False | 0 | 1 / 1 |
| own-line / −1 / roman (implies ≠ gold depth) / parent False | 0 | 1 / 1 |
| **total** | 17 / 2 | 37 / 9 |

Per paper: fold A chen2020-simclr 16 (run-in `\paragraph`-rank heads under appendix
subsections, predicted one level too shallow, 10; numbered appendix `B.k` / `B.8.k` heads 6), he2016 1;
fold B viqueira2026 17 (roman sections and letter subsections all one level too deep, and five
unnumbered back-matter heads at 2), belov2026 7, zarate2026 6, garg2026 2, khan, chou,
dospolova, zhao, kessler 1 each. Fold B: 23 too deep (+1), 14 too shallow (−1); in 19 of 37 the
printed label implies the gold depth (the label alone would have given the right depth).

### N — passing `heading` tests with `number` false

| N: printed label / gold number vs printed / `Section.number` holds | fold A tests / papers | fold B tests / papers |
|---|---:|---:|
| letter / gold composite, printed = last part (`II-A` / `A.`) / Section.number: null | 0 | 71 / 4 |
| appendix / gold = 'Appendix ' + printed / Section.number: the printed label | 22 / 7 | 5 / 1 |
| paren / gold composite, printed = last part (`II-A` / `A.`) / Section.number: the printed label | 0 | 21 / 1 |
| appendix / gold = printed / Section.number: null | 3 / 2 | 17 / 5 |
| letter / gold other form (`II.1` / `A.`, `IV-A` / `i)`) / Section.number: null | 0 | 14 / 2 |
| appendix / gold composite, printed = last part (`II-A` / `A.`) / Section.number: the printed label | 0 | 10 / 2 |
| none / nothing printed / Section.number: null | 6 / 2 | 1 / 1 |
| arabic-1 / gold composite, printed = last part (`II-A` / `A.`) / Section.number: the printed label | 0 | 5 / 1 |
| appendix / gold = printed / Section.number: the printed label | 3 / 1 | 0 |
| none / nothing printed / Section.number: other string | 1 / 1 | 2 / 1 |
| paren / gold other form (`II.1` / `A.`, `IV-A` / `i)`) / Section.number: null | 0 | 3 / 1 |
| appendix / gold = 'Appendix ' + printed / Section.number: null | 0 | 2 / 1 |
| arabic-2 / gold = printed / Section.number: other string | 0 | 1 / 1 |
| arabic-2 / gold other form (`II.1` / `A.`, `IV-A` / `i)`) / Section.number: the printed label | 1 / 1 | 0 |
| roman / gold composite, printed = last part (`II-A` / `A.`) / Section.number: the printed label | 0 | 1 / 1 |
| **total** | 36 / 8 | 153 / 11 |

| N summary: gold number vs printed label | fold A tests / papers | fold B tests / papers |
|---|---:|---:|
| gold composite, printed = last part (`II-A` / `A.`) | 0 | 108 / 5 |
| gold = 'Appendix ' + printed | 22 / 7 | 7 / 2 |
| gold = printed | 6 / 3 | 18 / 5 |
| gold other form (`II.1` / `A.`, `IV-A` / `i)`) | 1 / 1 | 17 / 3 |
| nothing printed | 7 / 3 | 3 / 2 |
| **total** | 36 / 8 | 153 / 11 |

| N summary: `Section.number` holds | fold A tests / papers | fold B tests / papers |
|---|---:|---:|
| null | 9 / 3 | 108 / 10 |
| the printed label | 26 / 7 | 42 / 4 |
| other string | 1 / 1 | 3 / 2 |
| **total** | 36 / 8 | 153 / 11 |

Reading: the `number` sub-check compares `Section.number` with LaTeXML's tag, which is often not
what the page prints — IEEE composite numbers (`II-A` for a printed `A.`, `III-C1` for `1)`),
`Appendix A` for a printed `A`, `II.1` for a printed `A.`. On fold A 23 of 36 and on fold B 132
of 153 mismatches have a gold number that differs from the printed label; 26 (A) / 42 (B) of
the predicted numbers equal the printed label. The parser's own gap is fold B's 108 `null`s
(letter subsections of IEEE papers: zarate 30, srinivasan 23, zhao 10, khan 8, viqueira 7,
belov 7; appendix heads 19). Whether `number` should compare with the printed label (as `depth`
does for nesting) is a measurement question for the architect; nothing is changed here.

## After PKG-52 (bibliography split from the page image, 2026-11-18)

Behaviour `references.split_view: image` (default stays `text`): one request per page holding
bibliography lines — page image + that page's lines (`id[*] | x | y | text`); the model returns
every entry as the ordered list of its line ids, non-bibliography lines in `other`, and
`first_continues`; deterministic checks (every id once; letters; numeric labels consecutive
over the assembled bibliography), one re-ask per page, per-page fallback to the text-layer
order. Runs `q52-refs-image` / `q52-refs-image-b` against `r85-a` / `r85-b`. Scripts and
outputs: `~/dev/paperparse-recovery/pkg52-work/` (`scripts/step0a.py`, `step0b.py`,
`step0c.py`, `post.py`; `out/`).

### Step 0 (baseline, no LLM)

Printed order = PDF content-stream order of the atom lines (checked on the collapsed pages).
Classes of the failing `reference` / `ref_count` tests and the C-3a / C-3c `citation` tests:
**O** printed entry not one consecutive run of `reference_lines`; **B** consecutive, wrong
boundary; **M** a printed line outside every `reference_entry` block; **X** other.

| fold | tests | O | B | M | X |
|---|---:|---:|---:|---:|---:|
| A | 28 | 1 | 11 (ref_count 7, C-3c 4; upper bound) | 0 | 16 (ioffe 11, he 4, peters 1) |
| B | 128 | **106** (reference 46, C-3a 54, C-3c 4, ref_count 2; zhao 70, srinivasan 33, belov 3) | 2 | 16 (srinivasan 15, zarate 1) | 4 |

Printed-entry lines outside reference blocks: srinivasan 11, zarate 1. Lines inside reference
blocks that belong to no located gold entry, fold B: zarate 38 (body text of the other
column), belov 66 (partly unlocated gold entries), srinivasan 19 (body paragraph), zhao 9,
chou 6 (fold A: reimers 22, devlin 4 — locator cuts at column ends, not body text).

Column-collapsed pages (a block holding two lines that overlap vertically by more than half
a line height and not horizontally): the literal definition fires on same-row fragments
almost everywhere (A 232 / 253 pages, B 191 / 219). Restricted to a horizontal gap of at
least two line heights and two lines of at least 15 characters: A 17 pages / 6 papers (none
with bibliography blocks; tables, equations, author grids), B 23 pages / 10 papers, 7 of them
with `reference_entry` blocks (zhao p18 21 blocks, zarate p18 13, p19 6, srinivasan p9 4,
garg p15, dospolova p23, viqueira p14 1 each). All 16 M tests of fold B lie on such pages.

Upstream hypothesis (gutter voting only by body-size lines): body-size voters on those seven
bibliography pages — zhao p18 0, garg p15 0, srinivasan p9 35 (all in the left column),
zarate p18 45 (all left), zarate p19 29 (all right), dospolova p23 33 (spanning, single-column
page), viqueira p14 113 (both columns; the zone has two columns). "Fewer than two voters"
explains 2 pages; "no body-size voter in one of the two columns" explains 5; dospolova and
viqueira are other mechanisms. Not fixed here (out of scope).

### Results

| type | fold A before → after | fold B before → after |
|---|---|---|
| reference | 100.0 → 100.0 (739) | **83.2 → 92.8** (334; +32) |
| citation | 94.0 → 94.7 (880; +6) | **75.5 → 83.3** (466; +36) |
| ref_count | 63.2 → 94.7 (19; +6) | 61.5 → 84.6 (13; +3) |
| overall | 96.87 → 96.98 | 93.83 → 94.82 |

0 p→f on both folds; no other type moved. f→p per paper: A devlin 4, finn 4, reimers 4
(ref_count + citation: author-year entries merged / cut at column ends); B zhao 67, belov 2,
chou 1, zarate 1. C-3a B 60 → 22 (zhao 37 → 0, belov 2 → 1, srinivasan 21 → 21), C-3c A
21 → 17, B 7 → 5. O + B tests after the run (text-containment method, which does not
separate O from B; it agrees with the sequence method on the baseline): A 12 → 1, B 108 → 36
(srinivasan 33: its page fell back; belov 3); M 16 → 15.

Image split: pages asked A 45 / B 31 (first answers), re-asks B 4 (I-a 3, I-p 1), warnings 2
(I-a on belov p16 and viqueira p13), page fallback 1 (srinivasan p9: both answers omit the same
20 of 120 ids — the bottom of the right column, one printed line split into ten word lines —
and put nothing in `other`), 38 lines to `other` (zarate: body text of the other column).

**Verify:** A 1, B 73 `derived_text_mismatch` errors (I9: `Reference.raw` contained in its
blocks' joined text). On a collapsed page a block holds lines of both printed columns, so a
correctly ordered entry's text is not a substring of its blocks' joined text; every such raw
is still built from text-layer lines. The image view cannot meet I9 on those pages without a
change to I9 (line-level check) or to block membership — both outside this package.

Decision: G (fold B reference +9.6, citation +7.7, overall +0.99), N, T (`T ceiling` on fold A
`reference`) hold; breadth: 2 papers on fold B (zhao 66, belov 2 of the target f→p) — met as
written, carried by one paper in substance. **Held**: the package criterion "0 verify errors"
fails; default stays `text`, code behind the key; the architect decides.

## After PKG-49 (table row prompt, cells encoding, 2026-11-18)

Behaviour `tables.prompt_variant: rows` (default stays `v1`; rejected): the cells prompts of
both views plus rules that map printed rows to grid rows (header lines are rows, a group
title is a full-width one-cell row, count the printed rows). Runs `q49-tables-rows` /
`q49-tables-rows-b` against `r85-a` / `r85-b`. Scripts and outputs:
`~/dev/paperparse-recovery/pkg49-work/` (`scripts/analyse.py`, `classes/`, `out/cmp-*.md`).

### Step 0 (baseline, no LLM)

T-b A 30 (vaswani 15, devlin 12, he 2, peters 1) + B 2 (viqueira 1, belov 1) = 32 ≥ 15.
On fold A the class is stacked header lines merged into one row (a heading column printed
on two lines; a units line under the headings).

### Results

| fold | table_cell | table_shape | has_multispan | overall | f→p / p→f (table) |
|---|---|---|---|---|---|
| A | 90.6 → 88.1 (−2.5) | 89.6 → 88.8 | 82.2 → 81.6 | 96.87 → 96.50 | 15 / 51 |
| B | 95.9 → 96.7 (+0.8) | 92.2 → 93.8 (1 test) | 85.6 → 89.4 | 93.83 → 93.91 | 19 / 12 |

| class | A before | A after | B before | B after |
|---|---:|---:|---:|---:|
| T-a (table lost) | 39 | 52 | 0 | 13 |
| T-b (rows off) | 30 | 33 | 2 | 1 |
| T-c (cols off) | 6 | 5 | 3 | 2 |
| T-d (shape right, cell wrong) | 71 | 92 | 29 | 11 |

Single-cell body rows starting at column 0 (group-title candidates; predicted per PDF, gold
per paper): A full width 32 → 41, one column 12 → 5 (gold 20 / 4, 4 of intermediate
width); B full width 5 → 15, one column 14 → 3 (gold 20 / 0).

Reading: the group-title rule does what PKG-81 predicted, both ways — fold B's 17 group-title
tests (srinivasan, zhao) pass, and fold A's chen Table 8 / B.5 lose 12 tests where the gold
leaves the title narrow. The two-line-header rule moves the model to declare header cells
with `rs` 2 and still place a printed row inside the span: one invalid grid per fold (peters
Table 3, belov Table V; 13 tests each), which the PKG-48 grid re-ask would catch but is off.
The fold-A T-b target barely moves (vaswani 15 → 9, devlin 12 → 12) and new T-b appears
(dosovitskiy 9). Net: the wording changes the answers on many tables (T-d A 71 → 92) for a
small gain on the target class.

## After PKG-86 (I9 for `Reference.raw` by line provenance; PKG-52 flipped, 2026-11-18)

`Reference.line_ids` records the text-layer lines of each entry in joined order; I9 checks
`raw == join_lines(lines)` exactly, the lines against `block_ids` (both directions) and that no
line is used twice (DESIGN §23.4). Runs: `q86-keyoff-replay` / `-b` (text view, `ro`, vs
`r85-a` / `r85-b`), `q86-refs-image` / `-b` (`bench/configs/q52-refs-image.yaml`, `ro`, vs the
same baseline and vs `q52-refs-image` / `-b`). Scripts and outputs:
`~/dev/paperparse-recovery/pkg86-work/` (`scripts/diags.py`, `out/cmp-*.md`, `out/diags-*.txt`).

### Verify errors (all `derived_text_mismatch`, I9 `Reference.raw`)

| fold | image view, old clause (`q52-refs-image*`) | image view, new clause (`q86-refs-image*`) | text view, new clause (`q86-keyoff-replay*`) |
|---|---:|---:|---:|
| A | 1 (ioffe 1) | **0** | 0 |
| B | 73 (zhao 41, zarate 32) | **0** | 0 |

No part 2a–2d of the new clause fires on any paper of either fold, in either view.

### New diagnostics

| fold | view | `reference_line_order` (info) | `reference_block_lines_unused` (warn) |
|---|---|---:|---:|
| A (12 papers, 20 PDFs) | image | 0 on every paper | 0 on every paper |
| B (13 papers) | image | 0 on every paper | **38: zarate 38**, every other paper 0 |
| A / B | text | 0 on every paper | 0 on every paper |

Reading: on the collapsed bibliography pages the image view takes each entry's lines in
increasing block-line order — the lines of one printed column are a sub-sequence of the
collapsed block, interleaved with the other column's — so `reference_line_order` stays 0; what
the old clause rejected was non-contiguity, not order. The 38 unused lines are the zarate
body text of the neighbouring column that the model answers as `other` (the residual named
in checkpoint 5c, decision 1); PKG-87 targets it at the root.

### Scores and decision

0 LLM attempts and 0 cache misses on all four replays (failure records replayed from cache:
A page_layout 3; B equations 3, tables 1, tables_verify 3). Image replays: 0 flips and 0
sub-check flips against `q52-refs-image` / `-b`. Against `r85-a` / `r85-b`: A 96.87 → 96.98
(citation +0.7 = +6, ref_count +6, reference 100.0 → 100.0; 12 f→p / 0 p→f); B 93.83 → 94.82
(reference +9.6 = +32, citation +7.7 = +36, ref_count +3; 71 f→p / 0 p→f). G yes (B), N yes,
T yes (`T ceiling`), 0 verify errors on both folds, breadth met by ruling (checkpoint 5c,
decision 3) → **accepted**; default `references.split_view: image` (hash `2a584ff2b189`);
new best pair `q86-refs-image` / `q86-refs-image-b`.

## After PKG-82 (numeric citation ranges and pinpoints, 2026-11-18)

Two behaviours, decided one after the other on the best pair `q86-refs-image` / `-b`:
R `citations.numeric_ranges` (runs `q82-cite-ranges` / `-b`), then L
`citations.numeric_locator` on the pair R leaves (`q82-cite-locator` / `-b`). All runs are
cache replays (`ro`): 0 attempts, 0 misses, the same 909 / 927 request keys as the baseline
(no `citations` resolve request changed). Scripts and outputs:
`~/dev/paperparse-recovery/pkg82-work/` (`scripts/step0.py`, `classify79.py` (PKG-79's,
parametrised by run), `classify_cite.py`, `runcheck.py`; `out/`).

### Step 0 (baseline, no LLM)

| count | fold A | fold B |
|---|---:|---:|
| (a) range brackets overlapping link mentions | 0 | 42 (belov 19, viqueira 9, zhao 9, chou 5): all map by label, 0 unmapped, 0 conflict |
| (b) dash-joined single-reference mention pairs outside one bracket | 0 | 3 (khan 2, zarate 1), all map |
| (c) pinpoint brackets | 0 | 21, all in dospolova, every number maps |
| failing citation tests whose nearest mention is in (a) / (b) and whose expanded references would cover every gold title | 0 | 29 / 3 |

PKG-79 classes on the new baseline (its rule set re-run): `a-link` B 31 / 5 papers (PKG-79:
17 / 4) — of these 29 / 4 sit on (a) brackets (belov 12, viqueira 9, zhao 5, chou 3); the
other 2 (srinivasan, a paper added by PKG-85) are `pdf_link` partial groups that are not
ranges; `a-brackets` B 3 / 2 (PKG-79: 2 / 2); `2-nd-locator` B 10 / 1 (unchanged). The rise
from 17 to 29 comes from PKG-86 (the image-view bibliography now gives these papers
correct references, so the missing inner numbers are the remaining defect).

### Citation classes before / after (PKG-68 classifier, failing `citation` tests)

| class | A before | A after R | A after L | B before | B after R | B after L |
|---|---:|---:|---:|---:|---:|---:|
| C-1 | 6 | 6 | 6 | 2 | 2 | 2 |
| C-2a | 0 | 0 | 0 | 1 | 1 | 1 |
| C-2b | 8 | 8 | 8 | 13 | 13 | **3** |
| C-3a | 0 | 0 | 0 | 22 | 22 | 22 |
| C-3b | 16 | 16 | 16 | 35 | **3** | 3 |
| C-3c | 17 | 17 | 17 | 5 | 5 | 5 |
| total | 47 | 47 | 47 | 78 | 46 | 36 |

### Results

- R: fold A 0 flips (no range bracket with links, no dash pair); fold B citation 83.3 →
  90.1 (+6.9, 32 f→p / 0 p→f: belov 12, viqueira 9, zhao 5, chou 3, khan 2, zarate 1);
  `numeric_ranges` B: 42 brackets expanded, 82 numbers added, 0 unmapped, 0 conflict, 3
  cross-bracket joins. Accepted (G B, N both, `T inactive` A).
- L: fold A 0 flips (no pinpoint bracket); fold B citation 90.1 → 92.3 (+2.1, 10 f→p / 0
  p→f, all dospolova). Audit: 21 new mentions, every one of the pinpoint form, 0 lost.
  Accepted (G B, N both, `T inactive` A); one paper of evidence, so the item-12 milestone
  condition applies to `citation`.
- Remaining fold B `citation` failures (36): srinivasan 27 (C-3a 21: a gold title in no
  `Reference.raw`), garg 3 (link destination, PKG-83's class), chaouch 3 (C-2b), zhao,
  zarate, belov 1 each; dospolova 0.

## After PKG-89 (heading `number` against the printed label, 2026-11-18)

Measurement change (`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-89; part G not applied).
Replays `r89-a` / `r89-b` (`ro`, 0 attempts) = `q82-cite-locator` / `-b` in every pass state;
only `number` moved, false → true only.

| `number` (passing heading tests with a gold number) | before | after |
|---|---|---|
| fold A (`dev`) | 90.7 % (350 / 386) | **99.0 %** (382 / 386); +32, 7 papers |
| fold B (`dev2`, 13 papers) | 37.8 % (93 / 246) | **59.3 %** (146 / 246); +53, 6 papers (zarate 29) |
| blind test (`m1-test-r89`) | 82.3 % (121 / 147) | 90.5 % (133 / 147) |
| blind gen (`m1-gen-r89`) | 85.5 % (165 / 193) | 89.1 % (172 / 193) |

What stays false on the open folds (`pkg89-work/scripts/classify89.py`, no LLM; 0 unclassified).
Label form: letter = one letter with punctuation (`A.`, `i)`), roman = ≥ 2 roman numerals
(`ii)`), arabic = dotted digits, composite = anything else (`B.6.`, `Appendix A:`, `APPENDIX A`).

| class | fold A tests / papers | fold B tests / papers |
|---|---:|---:|
| predicted None, printed label letter | 0 | 73 / 5 (khan, srinivasan, tian, zarate, zhao) |
| predicted None, printed label composite | 3 / 2 (chen2016, chen2020) | 17 / 5 (chou, dospolova, kessler, viqueira, zarate) |
| predicted None, printed label roman | 0 | 2 / 1 (zhao) |
| predicted None, printed label arabic | 0 | 0 |
| predicted different label | 0 | 1 / 1 (dospolova) |
| predicted a number, nothing printed on the heading line | 1 / 1 (finn) | 7 / 2 (belov, zarate) |
| other (no printed label read) | 0 | 0 |

The residual is now a parser gap, not a measurement artefact: `Section.number` is null for a
printed label in 95 of 104 false tests (11 papers), 73 of them letter subsections (`A.`) of
IEEE-style papers. No residual test is caused by label punctuation (e.g. `Appendix A:`):
every composite-label test above has no predicted number at all.

## Fold B extended (PKG-90, 2026-11-18)

Fold B grew from 13 to **18 papers**: `haberle2026-omegacat-jwst` (astro-ph.GA, `aa` two-column,
16 pages), `zhang2026-quarkdb` (cs.DB, `IEEEtran` conference, 14), `ye2026-intentgr` (cs.IR,
`acmart` sigconf, 11), `tesfay2026-medicaid-quality` (stat.AP, `elsarticle` preprint, single
column, 21), `vartziotis2026-token-energy` (cs.SE, `IEEEtran` conference, 21). Chosen from source
properties only, table-heavy (T4 on all 5, multispan in ≥ 2 tables on 4), three classes new to
the fold (`bench/dev2-selection.md`, section PKG-90; all quotas met). Runs: fold A `r89-a`
(unchanged), fold B **`r90-b`** (default config `ae20d8b651b2`, cache rw, `--llm-concurrency 2`,
live; old 13 papers from cache with **0 flips and 0 sub-check changes** vs `r89-b` on all 7 145
common tests; added papers cold; 0 crashed pairs, 0 verify errors). Classes with the unchanged
`classify.py` / `probe_report.py`; evidence in `~/dev/paperparse-recovery/pkg90-work/classes/`.
**Unclassified: 0.**

### Pass rates by type (`r90-b`)

| type | old 13 n | old 13 % | added 5 n | added 5 % | all 18 n | all 18 % | fold A % (`r89-a`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **overall** | 7145 | 95.4 | 2887 | 95.3 | 10032 | 95.4 | 97.0 |
| text_present | 2190 | 98.6 | 803 | 97.5 | 2993 | 98.3 | 99.0 |
| order | 1801 | 98.1 | 755 | 98.0 | 2556 | 98.1 | 98.7 |
| table_cell | 706 | 95.9 | 411 | 89.3 | 1117 | 93.5 | 90.6 |
| in_section | 520 | 80.8 | 200 | 99.0 | 720 | 85.8 | 94.9 |
| citation | 466 | 92.3 | 145 | 80.7 | 611 | 89.5 | 94.7 |
| heading | 326 | 89.9 | 185 | 97.8 | 511 | 92.8 | 96.4 |
| reference | 334 | 92.8 | 118 | 89.0 | 452 | 91.8 | 100.0 |
| region_not_flow | 282 | 100.0 | 72 | 100.0 | 354 | 100.0 | 100.0 |
| equation | 186 | 96.8 | 46 | 100.0 | 232 | 97.4 | 98.9 |
| url | 149 | 85.9 | 28 | 100.0 | 177 | 88.1 | 97.1 |
| figure | 58 | 98.3 | 45 | 100.0 | 103 | 99.0 | 92.1 |
| table_shape | 64 | 92.2 | 36 | 91.7 | 100 | 92.0 | 89.6 |
| text_absent ⚑ | 18 | 88.9 | 9 | 100.0 | 27 | 92.6 | 100.0 |
| metadata_email ⚑ | 7 | 100.0 | 17 | 76.5 | 24 | 83.3 | 100.0 |
| ref_count ⚑ | 13 | 84.6 | 4 | 75.0 | 17 | 82.4 | 94.7 |
| metadata_authors ⚑ | 11 | 63.6 | 4 | 50.0 | 15 | 60.0 | 100.0 |
| metadata_title ⚑ | 9 | 100.0 | 4 | 100.0 | 13 | 100.0 | 100.0 |
| footnote ⚑ | 5 | 100.0 | 5 | 80.0 | 10 | 90.0 | 100.0 |

⚑ = fewer than 50 tests on fold B. Per added paper: haberle 90.6, zhang 98.2, ye 92.2, tesfay
99.2, vartziotis 95.7 %. table_shape and figure now have ≥ 50 tests on fold B.

### Failure classes, with the papers each class comes from

| type | class | fold A `r89-a` (papers) | fold B old 13 | fold B added 5 | fold B all 18 (papers) | fold B per paper |
|---|---|---:|---:|---:|---:|---|
| heading | H-a | 6 (2) | 27 | 0 | 27 (3) | dospolova2026 13, tian2026 8, chaouch2026 6 |
| heading | H-b | 1 (1) | 3 | 2 | 5 (3) | kessler2026 2, ye2026 2, chaouch2026 1 |
| heading | H-c | 6 (1) | 3 | 0 | 3 (3) | zarate2026 1, tian2026 1, chaouch2026 1 |
| heading | H-g | 4 (2) | 0 | 2 | 2 (1) | ye2026 2 |
| in_section | S-a | 28 (4) | 85 | 1 | 86 (6) | dospolova2026 29, chaouch2026 29, kessler2026 22, tian2026 4, zarate2026 1, ye2026 1 |
| in_section | S-b | 13 (6) | 15 | 1 | 16 (5) | dospolova2026 7, zhao2026 5, zarate2026 2, khan2026 1, ye2026 1 |
| equation | E-a | 0 | 1 | 0 | 1 (1) | chaouch2026 1 |
| equation | E-c | 1 (1) | 5 | 0 | 5 (3) | khan2026 3, zhao2026 1, chaouch2026 1 |
| equation | E-b / E-d / E-e / E-g | 0 | 0 | 0 | 0 | |
| table | T-a | 39 (1) | 0 | 0 | 0 | |
| table | T-b | 30 (4) | 2 | 7 | 9 (4) | vartziotis2026 4, tesfay2026 3, viqueira2026 1, belov2026 1 |
| table | T-c | 6 (3) | 3 | 0 | 3 (2) | belov2026 2, zhao2026 1 |
| table | T-d | 71 (7) | 29 | 40 | 69 (9) | ye2026 28, srinivasan2026 14, haberle2026 9, zarate2026 6, garg2026 4, zhao2026 3, vartziotis2026 3, viqueira2026 1, belov2026 1 |
| table | T-e | 0 | 0 | 0 | 0 | |
| footnote | F-a | 0 | 0 | 1 | 1 (1) | haberle2026 1 |
| metadata_title | all | 0 | 0 | 0 | 0 | |

- Tables: the added papers bring 411 table_cell and 36 table_shape tests (fold B 706 → 1 117 /
  64 → 100). Their failures are T-d 40 (3 papers; ye2026 28) and T-b 7 (2 papers; fold B had 2 T-b
  tests before). T-a is 0 on fold B. Table failures on fold B now come from 10 papers (was 6).
- E-c: the added papers' 46 equation tests all pass; E-c stays at 5 from 3 old papers.
- PKG-86 verify counters on the added papers: `reference_line_order` 0; `reference_block_lines_unused`
  2 papers × 2 lines (haberle2026, ye2026; old fold B: zarate2026 38). `table_missing` warnings
  on the added papers: vartziotis2026 39, zhang2026 6, tesfay2026 1.
- Cold cost of the 5 added papers: 280 attempts (1 failed: `metadata`, haberle2026 — a new
  failure record, re-issued by every later rw run), 1.03 M prompt / 218 k completion tokens,
  4 674 LLM-s, 2 615 s wall at 2 slots (haberle 525, zhang 505, ye 481, tesfay 308, vartziotis
  796 s); page_layout 86 attempts / 2 063 s, tables + tables_verify 66 / 1 506 s.

### 48-T measurement on the added papers (`q48-requery-b90`, not a decision)

`bench/configs/q48-table-requery.yaml` (`tables.invalid_requery: true`) on the 18-paper split,
cache rw, `--llm-concurrency 2`. On the 5 added papers: **0 invalid first-view objects**
(`table_invalid` 0), **0 re-asks**, 0 tables recovered; `tables` of every added document
identical to `r90-b`; **0 f→p / 0 p→f** (2 887 tests, 0 sub-check changes). Old 13: 0 / 0 as
well. The only attempts were the known failure records (old 7, haberle2026 `metadata` 1). The
behaviour has no trigger on the added papers either.

## After PKG-97 (heading label read from the printed row and the labelled occurrence, 2026-11-18)

Measurement change (`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-97). Replays `r97-a` /
`r97-b` (`ro`, 0 attempts) = `r89-a` / `r90-b` in every pass state; only `number` moved, only
on the tests whose `number_printed` changed.

| `number` (passing heading tests with a gold number) | before | after |
|---|---|---|
| fold A (`dev`) | 99.0 % (382 / 386) | 99.0 % (382 / 386); 0 changes |
| fold B (`dev2`, 18 papers) | 65.7 % (262 / 399) | **62.9 %** (251 / 399); 16 true→false (belov 7, viqueira 7, khan 1, zhang 1), 5 false→true (belov level-3 `1.` / `2.` / `3.`, predicted as printed) |
| blind test (`m1-test-r97`, `m2-test-r97`) | 90.5 % (133 / 147) | **99.3 %** (146 / 147); 13 false→true |
| blind gen (`m1-gen-r97`, `m2-gen-r97`) | 89.1 % (172 / 193) | **94.8 %** (183 / 193); 11 false→true |

Per paper on fold B: belov 11 → 9 / 16, viqueira 12 → 5 / 17, khan 10 → 9 / 17, zhang 9 → 8 / 28
(zhao unchanged: its 3 moved headings were false before (printed `i)` … `iii)`) and stay false
(printed `A.` … `C.`, predicted none)).

What stays false (`classify89.py`, 0 unclassified): fold A 4 / 3 papers (composite 3: chen2016
`APPENDIX A.`, chen2020 `B.6.` / `B.8.`; finn 1 predicted a number, nothing printed). Fold B
148 tests:

| class | fold B tests / papers |
|---|---:|
| predicted None, printed label letter (`A.` …) | 120 / 9 (belov, khan, srinivasan, tian, vartziotis, viqueira, zarate, zhang, zhao) |
| predicted None, printed label composite (`Appendix A:`, `APPENDIX A`) | 24 / 7 |
| predicted different label | 2 / 2 (dospolova, vartziotis) |
| predicted a number, nothing printed | 2 / 1 (zarate) |

PKG-93 gate (`pkg93-work/scripts/census.py r97-a r97-b`, unchanged script): fold A would-be
true 1, would-be false 0; fold B would-be true **141**, would-be false **0** (0.0 %; was 19 =
15.6 % on the PKG-89 tests); not covered 2 / 3 (a label alone on its line or `B.6.`).

## After PKG-93 (heading label stored as printed, 2026-11-18)

`sections.number_label: printed` accepted (declared sub-check target, checkpoint 7 decision 3).
When the structural number is None and the heading text starts with `A.` or `Appendix X[.:]`
followed by a title, `Section.number` is that label as printed; level, kind, parent and block
membership keep the pre-PKG-93 value. Replays `q93-label-printed` / `-b` (`ro`, offline
transport, 0 attempts, 0 misses, 0 verify errors) against `r97-a` / `r97-b`: 0 pass flips on
both folds, every structural field identical on all 38 documents.

| `number` (heading tests with a gold number) | before | after |
|---|---|---|
| fold A (`dev`) | 99.0 % (382 / 386) | **99.2 %** (383 / 386); 1 false→true (chen2016 `Appendix A`) |
| fold B (`dev2`, 18 papers) | 62.9 % (251 / 399) | **98.2 %** (392 / 399); 141 false→true, 0 true→false |
| fold B, the 13 papers before PKG-90 | 55.3 % (136 / 246) | 98.0 % (241 / 246) |

Fold B false→true per paper: zarate 32, srinivasan 23, zhang 20, vartziotis 14, zhao 13,
viqueira 12, khan 8, belov 7, chou 3, dospolova 3, haberle 2, kessler 2, tian 2.

What stays false (`classify89.py`): fold A 3 (chen2020 `B.6.` / `B.8.` composite, finn 1
predicted a number with nothing printed). Fold B 7: `APPENDIX X` alone on the heading line 3
(vartziotis 1, zarate 2), predicted a different label 2 (dospolova, vartziotis), predicted a
number with nothing printed 2 (zarate).

## After PKG-99 (reference `index` against the printed number, 2026-11-19)

Measurement change (`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-99). Replays `r99-a` /
`r99-b` (`ro`, 0 attempts) equal `q93-label-printed` / `-b` in every pass state and every
document (except `config_hash`); only `reference.index` moved.

| `reference.index` (true / evaluated) | before | after |
|---|---|---|
| fold A (`dev`) | 96.6 % (714 / 739) | **100.0 %** (736 / 736); 24 false→true (he2016 venue), 1 false→not evaluated, 2 true→not evaluated (chen2016, he2016 arxiv) |
| fold B (`dev2`, 18 papers) | 39.3 % (163 / 415) | **60.1 %** (246 / 409); 85 false→true (zhao 48, viqueira 35, belov 2), 5 false→not evaluated, 1 true→false (belov), 1 true→not evaluated (khan) |
| blind test (`m2-test-r99`) | 88.1 % (364 / 413) | 87.4 % (354 / 405); 2 true→false, 8 true→not evaluated |
| blind gen (`m2-gen-r99`) | 95.9 % (372 / 388) | 95.9 % (370 / 386); 2 true→not evaluated |

The three fold-A / fold-B entries that became not evaluated were true by the HTML order and
kept no printed number: chen2016 (the walk met a `1.` line of the other form), he2016 arxiv (a
reference located on page 1, whose walk met a citation `[18]` at a line start: out of sequence,
so the bibliography entry `[18]` keeps 18), khan (no label on the page above the entry). The
belov true→false entry prints `[72]` and the parse gives index 72 (one record too many ahead).

What stays false (`item2_index.py` on `r99-a` / `r99-b`, classes of PKG-96 with C split per
7b-99 A2): fold A 0; fold B 163 from 5 papers.

`reference.index residual: 163 false from 5 papers (L 93, O 45, X 24)` — plus 1 C′ (haberle:
bibliography not numbered, HTML order).

| class | fold B tests / papers |
|---|---:|
| L — predicted index = the parse's own label (one record too many ahead) | 93 / 1 (belov) |
| O — parse offset (missed / merged / split / added records) | 45 / 3 (srinivasan 22, vartziotis 19, haberle 4) |
| X — gold order differs from print, pred differs from print | 24 / 2 (viqueira 16, belov 8) |
| C′ — not numbered, HTML order differs from print | 1 / 1 (haberle) |

## After PKG-103 (gold tables read row / column spans given as classes, 2026-11-19)

Measurement change (`docs/BENCH-GOLD-AUDIT-20261117.md`, section PKG-103). Replays `r103-a` /
`r103-b` (`ro`, 0 attempts) produce documents identical to `r99-a` / `r99-b`; only the gold of
ye2026 T3 / T5 / T6 changed (short rows 10 / 6 / 6 → 0, shapes unchanged).

| ye2026 table | `table_cell` tests pass / fail before | after |
|---|---:|---:|
| T3 (13×8) | 1 / 11 | 12 / 0 |
| T5 (9×8) | 5 / 7 | 8 / 4 |
| T6 (9×8) | 2 / 10 | 8 / 4 |
| total | 8 / 28 | **28 / 8** |

28 tests were replaced (all failing before; 20 of the new ones pass), 8 kept their id and pass
state; the 3 `table_shape` tests pass before and after. Fold B `table_cell` 93.46 → **95.26 %**;
overall 95.36 → **95.56 %**. Fold A unchanged.

- Two-line row labels (`pkg100-work/scripts/item2.py`, unchanged, on `r103-a` / `r103-b`):
  `two-line row labels: 15 failing tests from 4 papers` (haberle 9, finn 2 + 2, devlin 1,
  he 1). Before: 30 from 5 (ye 15). ye's 15 were artefacts of the shifted gold grid.
- Probe class T-d on `r103-b` (`pkg57-work/scripts/classify.py`, unchanged): **69 → 49** (ye
  28 → 8; srinivasan 14, haberle 9, zarate 6, garg 4, zhao 3, vartziotis 3, viqueira 1,
  belov 1 unchanged). T-b 9, T-c 3 unchanged; fold A (`r103-a`) T-a 39 / T-b 30 / T-c 6 /
  T-d 71 unchanged. Unclassified 0.

## After PKG-67 (run-in head extent from the VLM, rejected, 2026-11-19)

- Classes (`pkg57-work/scripts/classify.py`, unchanged), `r103-*` → `q67-runin-head*`:
  fold A H-a 6 → 1, H-c 6 → 0, S-a 28 → 2, S-b 13 → 13; fold B H-a 27 → 100, H-c 3 → 2,
  S-a 86 → 137, S-b 16 → 17.
- The grounded extent fixes the number-plus-other-face heads and the blocks the style run
  could not cut (fold A 10 `runin_no_style_boundary` → 0). Including the printed closing
  `.` / `:` in the span decides every heading flip: the gold keeps that punctuation in 6
  of 30 open papers and drops it in the rest.
- Not addressed: R2 (5), R3 (2), O1 (6), X (2), as in the census of PKG-96.

## After PKG-67 amendment 8d (grounded extent, title convention as the style path, accepted, 2026-11-19)

- `ro` replay of the cached `runin_head` answers; the grounded span gets the style span's
  edge treatment (one trailing `.` / `:` excluded). Baseline `q105-requery` / `-b`.
- Classes `q105-*` → `q67b-runin-head*`: fold A unchanged (H-a 6, H-c 6, S-a 28, S-b 13);
  fold B H-a 27 → 13, H-c 3 → 2, S-a 86 → 40, S-b 16 → 27.
- Fold A is back at its baseline: the 38 tests the rejected run gained there (vaswani, vit,
  strubell) depended on the gold keeping the closing punctuation. Fold B gains 50 tests on
  2 papers (dospolova, chaouch), 0 p→f.
- R1 still failing: fold A 6, fold B 11 (tian 8, chaouch 3), all on the closing `.` / `:`
  the gold keeps for those papers (measurement question for checkpoint 9).

## After PKG-123 (contiguous continuation, `cont_interposed: outside`, with the column check, 2026-11-22)

- Mechanism: an `other` block that `order` placed between the two halves of a VLM
  continuation link. With the key it moves behind the paragraph's end when the paragraph
  closes on the page (dospolova: three end-of-proof marks), else in front of the paragraph
  (ye p0: the licence block before the cross-page paragraph).
- Key alone (`q123-contig` / `-b` vs `r111-*-p112`): fold A unchanged; fold B 4 f→p on 1 paper
  (dospolova: order 2, text_present 1, in_section 1), 0 p→f → `companion`.
- With the column check (`q123-contig-87-b` vs `q87-column-check-b`): +6 (dospolova 4,
  ye 2), 0 p→f. The two ye p0 p→f that made PKG-87 `fold-only` are gone; against
  `r111-b-p112` +110 (+1.10 pp), 0 p→f, breadth met on 7 papers → the pair is `accepted` on
  folds A and B; fold C `ok` (reference +6, overall +17, no target type falls).
- Markdown: the key reorders lines only (classes I 2 / II 1 / III 0 on the open folds;
  fold C I 0 / II 1 / III 0).
- Not addressed: the H3 Z classes of PKG-121 (Z-b 3, Z-c 18 on fold B), unchanged.
- Default since PKG-126 (2026-11-22): `layout.column_check: vlm` and `cont_interposed: outside`
  (default config `29bbcc6ec4bf`; the old values, `bench/configs/m3-defaults.yaml`, give
  `897c2b9e5eae`). The `ro` replays of the new default `r126-a` / `-b` / `-c` reproduce
  `q123-contig-87` / `-b` / `-c`.
