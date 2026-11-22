# Shadow fold selection (PKG-20261119-107, fold C, split `shadow`)

Blind fold that is **never opened** (Protocol item 21): it is read only through
`~/dev/paperparse-recovery/pkg107-work/scripts/c_delta.py` (per-type totals, crashed pairs,
verify errors as integers) and the run's `summary.md`. From the baseline run `r107-c` on, no file
under `bench/gold_shadow/` or `bench/reports/<run>-c/` is read in any other way.

Chosen from **LaTeX source properties and the PDF page count only**, before paperparse parsed any
of the papers; never replaced because of a parse result. Gold and tests built unattended
(no overrides, no spot fixes, generators in force after PKG-111), `split: shadow` behaves as `gen` in
every code path, gold root `bench/gold_shadow/`. arXiv PDF only.

## Procedure

Pre-checks per candidate, cheapest first, dropped at the first failure: (a) listing entry (primary
category = listed category, not in `bench/papers.yaml`, not chosen in an earlier wave, never screened
before, arXiv comment states a page count within 6–25); (b) one GET of the arXiv HTML rendering;
(c) PDF 6–25 pages and the arXiv title in the first-page text layer; (d) e-print: fits a group with
remaining need (or an open spare slot) and T4 stays feasible. The screened-not-chosen pool of the
earlier waves was re-evaluated first from stored sources. Listings (one request each, newest first, 40
entries): G1 cs.CL, cs.CV, cs.LG, cs.RO; G2/G3 astro-ph.SR, math.ST, physics.flu-dyn, eess.SP,
cond-mat.mtrl-sci, q-fin.ST; then the stored PKG-64 / PKG-90 listings. Client `research-client/1.0`,
the repository's `Fetcher` throttle, arXiv hosts only. Script and state:
`~/dev/paperparse-recovery/pkg107-work/scripts/{select_c.py, select_c2.py}`, key `pkg107` /
`pkg107a2` in `pkg57-work/selection.json`.

Rulings applied (binding): amendment 8a — G1 distinct key = manifest `style`; category gating; G1
budget 8 + 8; stored `journal_ref` treated as absent; pool PDF reuse and no-fit pool rejects without
requests; tie-break larger need, then G2, G3, G1. Amendment 8c — G1 top-up (user consent): 6 PDF + 6
e-print from G1 categories only.

Groups: **G1** dev-kind conference class (`devconf`) and two columns, ≥ 3 distinct styles; **G2** class
family in {elsarticle, svjour, sn-jnl, aastex, mnras, aa, siamart} or two-column acmart; **G3**
single-column journal (not devconf; family other than `article` or a journal reference). **T4**:
≥ 6 of 12 with ≥ 4 `table` + `table*` environments.

## Papers

| group | paper | arXiv | primary | class (options) → style | cols | pages | tables (+*) | T4 | phase |
|---|---|---|---|---|---:|---:|---|---|---|
| G1 | `kim2026-reflectrec` | 2611.23969v1 | cs.CL | `article` [11pt] + acl package → acl | 2 | 15 | 17+1 | yes | A2 |
| G1 | `xu2026-mirage-multihop` | 2611.24058v1 | cs.CL | `article` [11pt] + acl package → acl | 2 | 15 | 6+3 | yes | A |
| G1 | `wu2026-galaxy-novel-view` | 2611.24723v1 | cs.CV | `article` [10pt, twocolumn, letterpaper] + cvpr package → ieee | 2 | 10 | 1+1 |  | A2 (G1 spare, promoted) |
| G1 | `singh2026-action-forecasting` | 2611.24840v1 | cs.CV | `article` [10pt, twocolumn, letterpaper] + wacv package → ieee | 2 | 8 | 5+1 | yes | A |
| G2 | `zhang2026-query-decomposition` | 2611.20511v1 | cs.DB | `acmart` [sigconf, nonacm] → acm | 2 | 20 | 6+0 | yes | A |
| G2 | `madau2026-lrds-geometry` | 2611.22316v1 | astro-ph.GA | `aa` [] → journal | 2 (class default) | 15 | 2+0 |  | A |
| G2 | `morakile2026-bent-tailed` | 2611.22378v1 | astro-ph.GA | `aa` [] → journal | 2 (class default) | 11 | 4+1 | yes | A |
| G2 | `banerjee2026-pa30-infrared` | 2611.24734v1 | astro-ph.SR | `mnras` [fleqn, usenatbib] → journal | 2 (class default) | 8 | 3+0 |  | A |
| G3 | `uranishi2026-bouldering-cues` | 2611.22093v1 | cs.HC | `ite` [paper] → journal | 1 | 12 | 6+1 | yes | A |
| G3 | `zhang2026-stochastic-burgers` | 2611.22112v1 | math.NA | `amsart` [11pt] → journal | 1 | 23 | 0+0 |  | A (pool) |
| G3 | `yan2026-fpca-minimax` | 2611.24228v1 | math.ST | `imsart` [aos, preprint] → journal | 1 | 25 | 0+0 |  | A |
| G3 | `roenby2026-interfacial-momentum` | 2611.24866v1 | physics.flu-dyn | `ofj` [e-only, 10pt, reqno] → journal | 1 | 22 | 5+0 | yes | A |

Spares (activation list, not in the fold; staged, not acquired):

| group | rank | slot | arXiv | primary | class → style | cols | pages | tables (+*) | T4 |
|---|---:|---|---|---|---|---:|---:|---|---|
| G3 | 1 | G3 | 2611.18301v1 | physics.med-ph | `WileyNJDv5` → journal | 1 | 16 | 1+0 |  |
| G3 | 2 | free | 2611.24841v1 | physics.flu-dyn | `ofj` → journal | 1 | 22 | 6+0 | yes |

## Composition

| group | needed | in fold | distinct | status |
|---|---:|---:|---|---|
| G1 | 4 from ≥ 3 styles | 4 | 2 (acl, ieee) | **shortfall: `G1 distinct styles: 2 of 3`** (no icml-style paper) |
| G2 | 4 from ≥ 3 families | 4 | 3 (aa, acmart, mnras) | met |
| G3 | 4 from ≥ 2 families | 4 | 4 (amsart, imsart, ite, ofj) | met |
| T4 | ≥ 6 of 12 | 7 | — | met |
| 6–25 pages | all | 12 / 12 | — | met |

Gold (unattended, 2026-11-20): 12 / 12 pairs usable, coverage_body ≥ 0.92 for all 12; 0 generator
errors; no pair dropped, no spare activated. Fold C = 12 papers. Amendment 8c's reading rule for
the 10-paper case does not apply (checkpoint 9, 6); the shortfall `G1 distinct styles: 2 of 3` stays
named.

## Candidates dropped

| arXiv | category | phase | stage | reason |
|---|---|---|---|---|
| 2611.21593 | cond-mat.mes-hall | A (pool) | (d) | fits no group (stored properties) |
| 2611.21260 | eess.SP | A (pool) | (d) | fits no group (stored properties) |
| 2611.21501 | cs.SE | A (pool) | (d) | fits no group (stored properties) |
| 2611.20545 | physics.med-ph | A (pool) | (d) | fits no group (stored properties) |
| 2611.24864 | cs.CV | A | (c) | arXiv title not in first-page text layer |
| 2611.24891 | cs.LG | A | (d) | fits no group |
| 2611.24796 | astro-ph.SR | A | (c) | arXiv title not in first-page text layer |
| 2611.24702 | eess.SP | A | (b) | html unavailable (HTTP 404, ltx_document=0, ltx_section=0) |
| 2611.24909 | cond-mat.mtrl-sci | A | (b) | html unavailable (HTTP 404, ltx_document=0, ltx_section=0) |
| 2611.20363 | q-fin.ST | A | (d) | fits no group |
| 2611.23100 | math.OC | A | (d) | fits no group |
| 2611.22509 | cs.IR | A | (b) | html unavailable (HTTP 404, ltx_document=0, ltx_section=0) |
| 2611.19168 | stat.AP | A | (d) | fits no group |
| 2611.22099 | math.NA | A | (d) | fits no group |
| 2611.24000 | cs.CL | A | (d) | fits no group |
| 2611.24877 | cs.LG | A | (d) | fits no group |
| 2611.24553 | eess.SP | A | (d) | fits no group |
| 2611.24759 | cond-mat.mtrl-sci | A | (b) | html unavailable (HTTP 404, ltx_document=0, ltx_section=0) |
| 2611.15619 | q-fin.ST | A | (d) | fits no group |
| 2611.21977 | cs.HC | A | (d) | no remaining need in G3 and no spare slot open |
| 2611.22279 | math.OC | A | (d) | no remaining need in G3 and no spare slot open |
| 2611.24792 | cs.CV | A2 | (d) | fits no G1 (fits none; A2 admits G1 only) |
| 2611.24781 | cs.LG | A2 | (d) | fits no G1 (fits none; A2 admits G1 only) |
| 2611.23750 | cs.CL | A2 | (d) | fits no G1 (fits ['G3']; A2 admits G1 only) |
| 2611.24739 | cs.LG | A2 | (d) | fits no G1 (fits none; A2 admits G1 only) |

Skipped at (a) without any download: 82 no page count stated in the arXiv comment; 79 cross-list (primary category differs); 24 page count outside 6–25.
The cs.RO listing failed with HTTP 429 after the fetcher's retries (not retried; the top-up did not
need its one allowed retry). Downloads of dropped candidates are in
`~/dev/paperparse-recovery/pkg107-work/excluded/`.

## Requests against the caps

| kind | cap | phase A | top-up (8c) | phase B | total |
|---|---:|---:|---:|---:|---:|
| listing requests | 12 | 10 | 0 | 0 | 10 |
| PDF downloads | 24 + 6 | 24 | 6 | 0 | 30 |
| e-print downloads | 24 + 6 | 22 | 6 | 0 | 28 |
| single requests (HTML probes + acquirer metadata) | 72 | 29 | 6 | 12 | 47 |

2611.22112's PDF and e-print were the stored PKG-90 bytes (not counted). Acquisition used the
cached-bytes wrapper (`pkg107-work/scripts/acquire_cached.py`): only the arXiv API metadata request
per paper went out.
