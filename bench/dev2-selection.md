# dev2 selection (PKG-20261117-57 + PKG-20261117-64, protocol v2 fold B)

Open probe fold B. Chosen **from LaTeX source properties only**, before paperparse parsed any of
them; never replaced because of a parse result. Gold and tests were generated unattended (no spot
fixes, no overrides). arXiv PDF only (one pair per paper).

## Procedure

1. arXiv API listing per category, `sortBy=submittedDate`, descending, 40 entries (one request per
   category, 2026-11-17): eess.SP, cond-mat.mes-hall, cs.LO, math.PR, cs.NI, quant-ph, cs.SE, stat.ME,
   eess.SY, cs.CR, econ.EM, q-bio.PE, cs.DC, cs.LG — visited round robin, one screened candidate per
   category per round, in listing order.
2. Skipped without download: cross-lists (primary category differs from the listed one), a page count
   in the arXiv comment outside 6–25, any id or title already in `bench/papers.yaml` (none collided).
3. Screened: e-print fetched with the repository's `Fetcher` / `extract_eprint` (generic client name,
   3 s arXiv throttle); properties read from the main `.tex` with its `\input`s (comments stripped).
   A candidate qualifies when it fills an open quota and the remaining slots can still meet the other
   quotas.
4. Qualifying candidates acquired with `python -m paperparse.bench.acquire --paper ID`; page count
   checked on the acquired PDF (6–25).

Script and state: `~/dev/paperparse-recovery/pkg57-work/{scripts/select_dev2.py, scripts/texprops.py, selection.json}`.

## The 11 papers in use (9 from PKG-57, 2 added by PKG-64)

Counts are from the source: `\paragraph`+`\subsubsection`, headings after `\appendix`, non-starred
numbered display environments, `table`+`table*`.

| paper | arXiv | primary | class → style | pages | par/subsub | app. heads | num. displays | tables | multispan | quotas filled |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| `khan2026-isac-privacy` | 2611.21494v1 | eess.SP | `IEEEtran` [conference] → ieee, 2 col | 6 | 0 | 0 | 32 | 0+0* | no | ieee2, EQ10, EQM, NONML |
| `chou2026-double-dots` | 2611.21609v1 | cond-mat.mes-hall | `revtex4-2` [aps, prx, amsmath, superscriptaddress, twocolumn, bibnotes, longbibliography, floatfix] → revtex, 2 col | 8 | 0 | 3 | 24 | 0+0* | no | phys2, APP, EQ10, EQM, NONML |
| `dospolova2026-gaussian-regularity` | 2611.21460v1 | math.PR | `amsart` [12pt, reqno] → journal, 1 col | 25 | 0 | 4 | 21 | 0+0* | no | journal1, APP, EQ10, NONML |
| `zhao2026-intrusion-fewshot` | 2611.21473v1 | cs.NI | `IEEEtran` [journal] → ieee, 2 col | 20 | 0 | 4 | 18 | 3+3* | yes | ieee2, APP, EQ10, EQM, T3, TM, TS, NONML |
| `srinivasan2026-se-agents` | 2611.21515v1 | cs.SE | `IEEEtran` [10pt, conference] → ieee, 2 col | 11 | 0 | 0 | 3 | 4+1* | yes | ieee2, T3, TM, TS, NONML |
| `sarvghadi2026-wake-on-radio` | 2611.21248v1 | cs.NI | `llncs` [runningheads] → lncs, 1 col | 6 | 0 | 0 | 0 | 1+0* | yes | lncs_acm, NONML |
| `zarate2026-specialist-memory` | 2611.21598v1 | cs.LG | `IEEEtran` [conference] → ieee, 2 col | 25 | 23 | 0 | 8 | 20+3* | no | ieee2, H5, T3, TS |
| `viqueira2026-quantum-rnn` | 2611.21552v1 | quant-ph | `revtex4-2` [letterpaper, superscriptaddress, amsmath, amssymb, aps, nobalancelastpage, twocolumn, pra] → revtex, 2 col | 20 | 0 | 5 | 48 | 5+3* | no | phys2, APP, EQ10, T3, TS, NONML |
| `belov2026-trion-spectrum` | 2611.21475v1 | cond-mat.mes-hall | `revtex4-2` [aps, prb, twocolumn, superscriptaddress, floatfix, longbibliography] → revtex, 2 col | 20 | 7 | 0 | 16 | 5+0* | yes | phys2, H5, EQ10, EQM, T3, TM, NONML |
| `tian2026-gpu-nvmeof` (PKG-64) | 2611.21288v1 | cs.DC | `article` [10pt, twocolumn, letterpaper] → journal, 2 col (layout "other") | 9 | 9 | 2 | 0 | 5+0* | yes | H5, T3 (also APP, TM, NONML) |
| `garg2026-ai-caregivers` (PKG-64) | 2611.23147v1 | cs.HC | `acmart` [manuscript, screen] → acm, 1 col | 21 | 21 | 10 | 0 | 9+1* | yes | lncs_acm, H5 (also APP, T3, TM, TS) |

## Quotas

Column "PKG-57" = the 9 papers of PKG-57; "now" = after PKG-64 (11 papers).

| quota | needed | PKG-57 | now | status |
|---|---:|---:|---:|---|
| two-column IEEE-style class | ≥ 3 | 4 | 4 | met |
| LNCS- or ACM-style class | ≥ 2 | 1 | 2 | met (PKG-64) |
| physics two-column class | ≥ 2 | 3 | 3 | met |
| single-column article/journal class | ≥ 2 | 1 | 1 | **unmet** (PKG-64: both chosen candidates unusable, then PDF cap) |
| >= 5 \paragraph/\subsubsection | ≥ 5 | 2 | 4 | **unmet** (PKG-64: PDF cap) |
| appendix with own headings | ≥ 3 | 4 | 6 | met |
| >= 10 numbered displays | ≥ 5 | 6 | 6 | met |
| ... with multi-line numbered env | ≥ 3 | 4 | 4 | met |
| >= 3 table environments | ≥ 6 | 5 | 7 | met (PKG-64) |
| ... with \multirow/\multicolumn | ≥ 3 | 3 | 5 | met |
| ... with table* | ≥ 2 | 4 | 5 | met |
| field outside ML/NLP/vision | ≥ 5 | 8 | 9 | met (cs.HC counts as ML/HCI in `texprops.ML_CATS`) |
| conference classes already in dev | ≤ 3 | 0 | 0 | met |
| 6–25 pages | all | 9 / 9 | 11 / 11 | met |

**PKG-57: fold size 9, not 12.** Unmet then: LNCS/ACM (1 of 2), single-column journal (1 of 2), ≥ 5
`\paragraph`/`\subsubsection` (2 of 5), ≥ 3 tables (5 of 6). Reason: 14 chosen candidates failed
acquisition or the page range (table below), mostly the 6–25 page bound on math/statistics/economics
papers whose arXiv comment gives no page count; downloads were stopped at 23 full acquisitions and 34
e-print screenings, beyond the 12–20 papers announced to the user. Completing the fold needs more
downloads (architect/user decision). Candidates still to screen should get their page count before
the e-print (the PDF is the only reliable source).

## Replaced candidates (chosen, then dropped)

| candidate | arXiv | stage | reason | quotas it would have filled |
|---|---|---|---|---|
| `husain2026-provenance-privacy` | 2611.21590 | acquisition | `arxiv_pdf` mismatch (expected title = arXiv API title not in the first-page text layer) | EQ10, EQM, NONML, T3, TS, journal1 |
| `blin2026-degeneracy` | 2611.21511 | acquisition | `arxiv_pdf` mismatch (as above) | H5, NONML, lncs_acm |
| `ramirez2026-p2p-monitoring` | 2611.21330 | acquisition | `html` unavailable (no arxiv.org/html or ar5iv rendering) | APP, H5, NONML, lncs_acm |
| `wafi2026-iss-identification` | 2611.21483 | acquisition | `html` unavailable | APP, EQ10, EQM, H5, NONML, T3, TS, journal1 |
| `panwar2026-gravitational-entanglement` | 2611.21546 | acquisition | `html` unavailable | EQ10, EQM, H5, NONML, phys2 |
| `hu2026-ctmc-aggregation` | 2611.21402 | page range | 26 pages | APP, H5, NONML, lncs_acm |
| `liu2026-quantum-sensing` | 2611.21560 | page range | 74 pages | APP, EQ10, EQM, H5, NONML, T3, TM, phys2 |
| `hu2026-spectral-embedding` | 2611.21525 | page range | 59 pages | APP, EQ10, EQM, NONML, journal1 |
| `dhaultfoeuille2026-late` | 2611.21496 | page range | 45 pages | APP, EQ10, EQM, H5, NONML, T3, TM, journal1 |
| `duggal2026-lattice-lm` | 2611.21608 | page range | 26 pages | APP, H5, T3, TM, TS, devconf |
| `barigozzi2026-factor-models` | 2611.20030 | page range | 129 pages | APP, EQ10, EQM, H5, NONML, T3, TM, journal1 |
| `benthem2026-modal-dependence` | 2611.21287 | page range | 26 pages | EQ10, EQM, H5, NONML, journal1 |
| `oberdorster2026-uniform-mixing` | 2611.21305 | page range | 53 pages | APP, EQ10, EQM, H5, NONML, journal1 |
| `zhang2026-epidemic-burden` | 2611.19854 | page range | 36 pages | APP, EQ10, NONML, T3, TM, journal1 |

No gold generation failed and no pair was unusable under §27.5 (body coverage 0.952–1.000).
Replacements after the first round were taken from the already-screened pool (no new e-print
screening), choosing the combination that met the most open quotas, with listing order as tie-break.

## Screened, not chosen

| arXiv | category | reason |
|---|---|---|
| 2611.21513 | eess.SY | fills no open quota |
| 2611.21443 | eess.SP | fills no open quota |
| 2611.21593 | cond-mat.mes-hall | fills no open quota |
| 2611.21375 | cs.LO | no LaTeX source (no main .tex) |
| 2611.21444 | math.PR | fills no open quota |
| 2611.21260 | eess.SP | infeasible: 1 layout slots still needed, 0 left |
| 2611.21501 | cs.SE | infeasible: 1 layout slots still needed, 0 left |
| 2611.20982 | stat.ME | infeasible: 1 layout slots still needed, 0 left |
| 2611.21579 | cs.CR | infeasible: 1 layout slots still needed, 0 left |
| 2611.18781 | q-bio.PE | infeasible: 1 layout slots still needed, 0 left |
| 2611.21442 | cs.DC | infeasible: 1 layout slots still needed, 0 left |

Skipped without download (cross-list or comment page count): 28 listing entries.

Acquired artifacts of dropped candidates were moved out of `papers/` (to the worker's recovery
directory); `bench/papers.yaml` lists only the 9 papers in use, all `core: true`, so the
replacement rule never re-activates a dropped candidate. `bench/active.yaml` got the 9 entries
appended with `manifest.write_active` (existing entries unchanged; `acquire --all` was not run).

## PKG-20261117-64 — completion attempt (2026-11-18)

User confirmation of further downloads on 2026-11-18 ("fetch more papers"). Same selection
rules: source properties and the PDF page count only, before paperparse parsed anything; gold
and tests unattended; existing 9 papers untouched.

**Procedure.** Pre-checks per candidate, cheapest first, dropped at the first failure:
(a) listing entry — primary category = listed category, not already in `selection.json`, not in
`bench/papers.yaml`, arXiv comment page count (when given) within 6–25; (b) one GET of
`arxiv.org/html/<id>v<N>` (ok iff `ltx_document` and `ltx_section`, the acquirer's criterion; the
ar5iv fallback of the acquirer is not tried — one request per probe); (c) PDF: 6–25 pages and the
arXiv title in the first-page text layer; (d) e-print: fills an open quota and the remaining
slots (fold capped at 9 + 5) can still meet the others (PKG-57 feasibility rule). Categories round
robin: cs.LO, cs.SE, cs.DC, cs.HC, cs.DB, stat.ME, math.ST, econ.EM, q-bio.PE, math.OC; the six
already listed by PKG-57 (cs.LO, cs.SE, cs.DC, stat.ME, econ.EM, q-bio.PE) continue from their
stored 2026-11-17 listings (entries in `selection.json` are never re-screened), the four new ones
are listed once each (`sortBy=submittedDate`, newest first, 40 entries). A category is left after
two (c) failures. Each chosen candidate was acquired, gold-built and checked before the next
choice. Acquisition (`python -m paperparse.bench.acquire --paper ID`, run through a wrapper that
hands the repository's `Acquirer` the PDF, e-print and HTML bytes downloaded by the pre-checks
instead of fetching them again) makes only the arXiv API metadata request. Generic client name
`research-client/1.0`, the repository's `Fetcher` (3 s arXiv throttle, retries with backoff).
Script and state: `~/dev/paperparse-recovery/pkg64-work/scripts/select_dev2.py` (PKG-64 extension
of PKG-57's script), `acquire_cached.py`; state appended to
`~/dev/paperparse-recovery/pkg57-work/selection.json` (log entries `"pkg": 64`, key `pkg64`).

**Result: 2 papers added (`tian2026-gpu-nvmeof`, `garg2026-ai-caregivers`), fold B = 11 papers.**
Stopped by the PDF cap (8 / 8). **Named shortfall:** fewer than 3 papers added; single-column
article/journal class 1 of 2 and ≥ 5 `\paragraph`/`\subsubsection` 4 of 5 remain unmet. Both
single-column journal candidates that passed (a)–(d) gave unusable pairs under the unattended gold
rule and were dropped (decision 5), the remaining PDF downloads went to candidates outside 6–25
pages.

| paper | pages | tests | coverage_body | quotas filled |
|---|---:|---:|---:|---|
| `tian2026-gpu-nvmeof` (cs.DC, `article` twocolumn) | 9 | 469 | 0.983 | H5, T3 |
| `garg2026-ai-caregivers` (cs.HC, `acmart` manuscript, 1 col) | 21 | 814 | 0.916 | lncs_acm, H5 |

### Candidates dropped (PKG-64)

| arXiv | category | stage | reason | flags (if screened) |
|---|---|---|---|---|
| 2611.21157 | cs.LO | (c) PDF | 28 pages | — |
| 2611.21452 | cs.SE | (c) PDF | 27 pages | — |
| 2611.20972 | stat.ME | gold (after acquisition) | pair unusable: coverage_body 0.705 < 0.85 (chosen for journal1) | EQ10, EQM, NONML, T3, journal1 (`amsart`) |
| 2611.19476 | econ.EM | (c) PDF | 87 pages | — |
| 2611.16887 | q-bio.PE | gold (after acquisition) | pair unusable: coverage_body 0.627 < 0.85 (chosen for journal1) | APP, EQ10, NONML, journal1 (`revtex4-2` preprint) |
| 2611.23221 | math.OC | (c) PDF | 27 pages | — |

Skipped at (a) without any download: 2611.23190 (cs.HC, comment 41 pages), 2611.19690 (econ.EM,
comment 41 pages), 2611.16935 (q-bio.PE, cross-list), 2611.21084 / 2611.20943 / 2611.20845 (cs.LO,
cross-lists). No candidate failed (b) or the title check. Listings that failed with HTTP 429 / 503
after the fetcher's three retries (arXiv API overloaded): cs.DB, math.ST (never retried). The
gold of the two dropped pairs and all their downloads are in
`~/dev/paperparse-recovery/pkg64-work/excluded/`; they are not in `bench/papers.yaml`.

### Requests against the caps

| kind | cap | used | note |
|---|---:|---:|---|
| PDF downloads | 8 | **8** | cap reached → stop |
| e-print downloads | 8 | 4 | each followed one redirect |
| listing requests | 6 | 4 | cs.HC, cs.DB (failed), math.ST (failed), math.OC; 16 HTTP requests incl. the fetcher's retries on 429 / 503 |
| one-request checks | 30 | 14 | 9 HTML probes (the 9th, for 2611.20781, was made before the PDF cap stopped the run; that candidate was not processed further and is not logged) + 5 acquirer API metadata requests (one failed with 503 / 429 after retries and was repeated) |

The PDF, e-print and HTML of the 2 acquired papers were not downloaded a second time.

## PKG-20261118-85 — the two dropped candidates rejoin (2026-11-18)

`chaouch2026-functional-arch` (2611.20972v1, stat.ME, `amsart`, 1 col, 23 pages; journal1, EQ10,
EQM, T3, NONML) and `kessler2026-competition-cutoff` (2611.16887v1, q-bio.PE, `revtex4-2`
preprint, 1 col, 25 pages; journal1, APP, EQ10, NONML) were chosen by PKG-64 from source
properties (before any parser output existed) and dropped only because their unattended gold was
unusable (coverage_body 0.705 / 0.627 < 0.85). PKG-76 found the reason: a generator defect — with
the enlarged leading of both classes every printed line is its own PDF text block and the locator
joined at most two blocks. PKG-85 fixed the locator (block chains, short last part, furniture /
float pass-over at breaks; `docs/BENCH-GOLD-AUDIT-20261117.md`); with the fixed generator their
coverage_body is **0.954** and **0.969**, above PKG-64's selection bar (0.92), so both join `dev2`
as chosen (architect checkpoint 5, decision D.4). Nothing about the choice changed: same papers,
same downloads (`papers/` copied from `~/dev/paperparse-recovery/pkg64-work/excluded/`, no new
request, the PDF cap untouched), same quotas; their gold was rebuilt with the PKG-85 generators
like every other paper. Fold B: **13 papers**. Quota effect: journal1 3 / 2, met (was 1 / 2); H5 (≥ 5 `\paragraph` / `\subsubsection`) unchanged at 4 / 5.

| paper | pages | tests | coverage_body | quotas filled |
|---|---:|---:|---:|---|
| `chaouch2026-functional-arch` (stat.ME, `amsart`, 1 col) | 23 | 545 | 0.954 | journal1 |
| `kessler2026-competition-cutoff` (q-bio.PE, `revtex4-2` preprint, 1 col) | 25 | 455 | 0.969 | journal1 |

## PKG-20261118-90 — third wave: table-heavy papers in new classes (2026-11-18)

Released by the user's request for more papers ("…fetch more papers…", later than the
checkpoint-4 ask). Same blind rule: source properties and the PDF page count only, before
paperparse parsed anything; gold and tests unattended; the 13 papers already in dev2 untouched.
Pre-checks (a) listing (primary = listed category, not screened before, not in the manifest,
**comment states a page count within 6–25**, no stated count → skip) → (b) one HTML GET → (c) PDF
6–25 pages + arXiv title in the first-page text layer → (d) e-print qualifies (ruling 1 below) and
every quota stays feasible. The screened-not-chosen pool of the earlier waves was re-evaluated
first (no new e-print download). New listings (one each, newest first, 40 entries): astro-ph.GA,
cs.DB, cs.IR, stat.AP, physics.med-ph, math.NA; stored listings continued: cs.SE, econ.EM,
q-bio.PE, cs.HC, math.OC, stat.ME. Script and state:
`~/dev/paperparse-recovery/pkg90-work/scripts/{select_wave3.py, texprops90.py}`, log entries
`"pkg": 90` and key `pkg90` in `pkg57-work/selection.json`. Acquisition through
`pkg90-work/scripts/acquire_cached.py` (PKG-64 wrapper, staged bytes; only the API metadata request
went out).

Checkpoint 6a rulings (binding):
1. NONML never qualifies a candidate alone: it must fill a primary quota (T4, TM2, NEWCLS, EQ2C,
   H5), or fill only NONML while carrying T4 or NEWCLS; feasibility over all six quotas.
2. NEWCLS: `IEEEtran`, `IEEEconf`, every `revtex*`, `amsart`, `llncs`, `article` and manuscript
   `acmart` are old; `acmart` is new only with a non-manuscript format option; classes counted
   by family (lower case, trailing digits removed).
3. EQ2C: `texprops` numbered displays ≥ 10 and two columns as declared (`aa` / `mnras` /
   `emulateapj` two-column unless `onecolumn`; `acmart` `acmtog` two-column).

**Result: 5 papers added, fold B = 18 papers.** Stop "all quotas met with ≥ 4 passed" (target 6).

| paper | arXiv | primary | class (options) → style | cols | pages | tables (+*) / multispan | num. displays | par+subsub | flags | tests | coverage_body |
|---|---|---|---|---:|---:|---|---:|---:|---|---:|---:|
| `haberle2026-omegacat-jwst` | 2611.23150v1 | astro-ph.GA | `aa` → journal | 2 (class default) | 16 | 1+3 / 0 | 0 | 0 | T4, NEWCLS, NONML | 457 | 0.979 |
| `zhang2026-quarkdb` | 2611.20807v1 | cs.DB | `IEEEtran` [conference, letterpaper] → ieee | 2 | 14 | 4+1 / 3 | 4 | 0 | T4, TM2, NONML | 552 | 1.000 |
| `ye2026-intentgr` | 2611.22788v1 | cs.IR | `acmart` [sigconf] → acm | 2 | 11 | 5+1 / 4 | 19 | 8 | T4, TM2, NEWCLS, EQ2C, H5 | 592 | 0.997 |
| `tesfay2026-medicaid-quality` | 2611.20276v1 | stat.AP | `elsarticle` [preprint, 12pt] → journal | 1 | 21 | 8+0 / 4 ¹ | 0 | 0 | T4, TM2, NEWCLS, NONML | 492 | 1.000 |
| `vartziotis2026-token-energy` | 2611.20873v1 | cs.SE | `IEEEtran` [conference] → ieee | 2 | 21 | 16+2 / 5 | 17 | 34 | T4, TM2, EQ2C, H5, NONML | 794 | 0.996 |

¹ Found in phase B: the main `.tex` contains the whole document twice (a second copy after the
first `\end{document}`), and `texprops` counted both. The first copy (= the PDF) has 4 `table`
environments, 2 with `\multirow` / `\multicolumn`: T4 and TM2 still hold, no quota changes.

### Quotas (added papers only)

| quota | needed | added | status |
|---|---:|---:|---|
| T4: ≥ 4 `table` + `table*` | ≥ 4 papers | 5 | met |
| TM2: of these, multispan in ≥ 2 tables | ≥ 3 papers | 4 | met |
| NEWCLS (ruling 2) | ≥ 3 papers, ≥ 2 classes | 3 (aa, acmart, elsarticle) | met |
| EQ2C (ruling 3) | ≥ 2 papers | 2 | met |
| H5: ≥ 5 `\paragraph` + `\subsubsection` | ≥ 1 paper | 2 | met |
| NONML (composition only) | ≥ 4 papers | 4 | met |
| 6–25 pages | all | 5 / 5 | met |
| conference class already in `dev` | none | 0 | met |

### Candidates dropped (PKG-90)

| arXiv | category | stage | reason |
|---|---|---|---|
| 2611.21593 | cond-mat.mes-hall | pool re-evaluation | NONML only (ruling 1); `revtex4-2`, 0 tables |
| 2611.21260 | eess.SP | pool re-evaluation | NONML only (ruling 1); `IEEEtran`, 1 table |
| 2611.21444, 2611.21501, 2611.20982, 2611.18781, 2611.21442 | pool | pool re-evaluation | NONML only (ruling 1) |
| 2611.21375 | cs.LO | pool re-evaluation | no LaTeX source |
| 2611.21513, 2611.21443, 2611.21579 | pool | (a) | qualified, but no page count stated in the arXiv comment |
| 2611.20545 | physics.med-ph | (d) | NONML only (`IEEEtran`, 6 pp; H5 already filled) |
| 2611.22112 | math.NA | (d) | NONML only (`amsart`, 23 pp) |

Skipped at (a) without any download: 30 entries with no stated page count, 19 cross-lists, 10 with
a stated count outside 6–25 (26–64). No (b) or (c) failure. Phase B: all 5 pairs usable with
coverage_body ≥ 0.92 (0.979–1.000); none dropped, no replacement.

### Requests against the caps (whole package)

| kind | cap | used | note |
|---|---:|---:|---|
| PDF downloads | 8 | 7 | 5 kept, 2 rejected at (d) |
| e-print downloads | 8 | 7 | each followed one redirect |
| listing requests | 6 | 6 | astro-ph.GA had one fetcher retry (503) |
| single requests | 30 | 12 | 7 HTML probes + 5 API metadata requests at acquisition (phase B, no retry) |

Generic client name `research-client/1.0`, the repository's `Fetcher` throttle. The staged PDF,
e-print and HTML bytes were not downloaded a second time.
