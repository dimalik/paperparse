# paperparse — System Design (v1)

Status: architect-approved design for run 2026-11-16. This file is the canonical
design reference for every `PKG-20261116-*` package. `PKG-20261116-scaffold`
copies it verbatim to `~/dev/paperparse/docs/DESIGN.md`; if the two ever
differ, the copy in `docs/` (maintained by workers going forward) wins after the
scaffold package lands.

Section numbers (§) are stable; packages cite them.

---

## §0 Goal and principles

Build a reliable academic-paper PDF parser on top of a local llama.cpp VLM
(Qwen3.8-27B, vision). For a paper PDF, produce one typed JSON `Document`:
exact full text in correct reading order, tables as exact cell grids, figure
locations (page + bbox) with captions, footnotes, equations, parsed references,
in-text citation mentions linked to references, URLs/repositories, and key
ideas/results with evidence.

Non-negotiable principles (every package must honour these):

- **P1 — The text layer is the only source of characters.** When a PDF has a
  text layer, every non-math string in the output is derived from text-layer
  characters. The VLM/LLM never retypes body text. It outputs IDs, labels,
  order, structure, bounding boxes — and LaTeX for math only.
- **P2 — Generated strings are quarantined and labelled.** The only
  model-generated strings allowed in a `Document` are (a) math LaTeX
  (`latex_source="vlm"`), and (b) `insights` statements
  (`provenance="llm_generated"`). Every other LLM-proposed string (reference
  fields, author names, table cell hints, evidence quotes) must be *snapped to
  source* (§5.3) and replaced by the exact source substring, or rejected.
- **P3 — No silent loss, no duplication.** Every text-layer line ends up in
  exactly one block; blocks excluded from the reading flow carry an explicit
  role (page_header, figure_text, …). Verification (§12) enforces this.
- **P4 — Deterministic first, VLM as arbiter.** Each stage has a rule-based
  implementation that works with no LLM (`--no-llm`). The VLM refines/corrects.
  Disagreements are recorded as diagnostics; the benchmark decides policies.
- **P5 — Everything measurable.** No prompt or heuristic is tuned by eyeball;
  the benchmark (§16) is the arbiter, with a dev/test split.
- **P6 — LLM calls are expensive and serialized** (one slot, ~10 s/page).
  Every call is content-hash cached (§13); stages are cached independently so
  tuning one prompt reruns only that stage.

Out of scope for v1 (design must not preclude): scanned/no-text-layer PDFs
(§18.1), tables spanning pages (§18.3), finetuning (§17.3). Inline-math LaTeX
(§18.2) was out of scope in v1; *superseded*: it is implemented by the stage
`inline_math` (§35, default on since PKG-127).

## §1 Environment (verified facts)

- Project: `~/dev/paperparse`, fresh git repo with no commits.
  `.gitignore` excludes `.venv/ __pycache__/ *.pyc papers/ runs/ cache/`.
- Python 3.13 venv at `.venv`; install with
  `uv pip install --python .venv/bin/python <pkg>`.
- Installed (verified from dist-info): **PyMuPDF 2.1** (`import pymupdf`),
  `pymupdf4llm 2.1`, `pymupdf_layout 2.1` (+ onnxruntime, CPU), `pydantic 2.14`,
  `openai`, `pillow`, `rapidfuzz`, `numpy`, `pyyaml`, `networkx`, `tabulate`.
  NOTE: the PyMuPDF API names in this document (`get_text("rawdict")`,
  `get_links`, `get_toc`, `get_images(full=True)`, `get_image_bbox`,
  `get_drawings`, `cluster_drawings`, `find_tables`, `get_pixmap`) are the 1.2x
  names. Workers verify each against the installed 2.1 before use; if one was
  renamed, use the equivalent and note it in the report (not a STOP condition).
- Poppler CLIs exist (`pdftotext`, `pdftoppm`, `pdfinfo`). No `mutool`.
  Network works (arXiv, ACL Anthology).
- LLM server: llama.cpp at `http://localhost:9931`, OpenAI-compatible
  `/v1/chat/completions`; image input; `n_ctx` 65536; ONE slot; supports
  `response_format: json_schema`; thinking via
  `chat_template_kwargs.enable_thinking`, split by `reasoning_format=deepseek`.
  ~900 tok/s prompt, ~85 tok/s generation. A 144-dpi letter page ≈ 1950 prompt
  tokens. The GPU is full: no second model.
- Existing code: `src/llm.py` (minimal client), `src/smoke.py`,
  `src/bbox_test.py` (throwaway probes), `papers/attention.pdf` (arXiv
  1706.03762v7, 15 pages), `runs/smoke_p*.txt`.
- Baseline findings: image-only VLM transcription hallucinates exact strings
  (emails, footnote loss); text layer is exact; VLM grounding (`bbox_2d`,
  normalized 0–1000) is accurate to ~3–30 pt; VLM LaTeX for math is good while
  text-layer math is glyph soup.

## §2 Architecture

```
PDF ──► [1 extract]  atoms: lines/spans/chars, links, toc, images, drawings   (PyMuPDF)
        [2 segment]  blocks (immutable ids), columns, rule reading order       (rules)
        [3 rule_roles] rule role guesses + figure/table region candidates      (rules)
        [4 page_layout] per-page VLM: roles, order, continuation, regions      (VLM, image+ids)
        [5 figures]  final figure bboxes + captions + figure_text              (rules + VLM regions)
        [6 tables]   table grid: structure from VLM, cell text from words      (VLM crop + alignment)
        [7 equations] display-equation LaTeX, validated against glyphs         (VLM crop)
        [8 footnotes] footnote bodies, markers, ref-site linking               (rules)
        [9 flow]     global order, paragraph stitching, section tree           (rules + TOC)
        [10 references] entry splitting + field parsing (snap-to-source)       (rules + LLM text)
        [11 citations] citation mentions, xrefs, links, resources              (PDF links + regex)
        [12 metadata] title/authors/affiliations/emails                        (rules + LLM text)
        [13 insights] key ideas/results with grounded evidence                 (LLM text)
        [14 verify]  invariants → diagnostics + quality summary                (rules)
        ──► Document JSON  ──► Markdown renderer / benchmark scorer
```

Stage contract: `def run(ctx: ParseContext) -> None` mutating `ctx` (§15.2).
Stages 4, 6, 7, 10, 12, 13 use the LLM and each has a rule fallback used when
`ctx.llm is None`, when the call fails, or when the output fails validation.

## §3 Document model (`src/paperparse/model.py`, pydantic v2)

Conventions: pages are **0-based** (`page`). Coordinates are PDF points in
PyMuPDF page space (origin top-left, rotation applied): `BBox = tuple[float,
float,float,float]` = `(x0,y0,x1,y1)`, rounded to 2 decimals on serialization.
All models `extra="forbid"`. IDs are strings, unique within a document.

```python
Role = Literal[
  "title","author_info","abstract","heading","paragraph","list_item",
  "equation","algorithm","code","reference_entry",          # flow roles
  "figure_caption","table_caption","table_body","figure_text","footnote",  # float roles
  "page_header","page_footer","page_number","watermark",    # furniture (never in flow)
  "other","unknown"]
FLOW_ROLES, FLOAT_ROLES, FURNITURE_ROLES  # exported frozensets; "other" is flow, "unknown" only pre-stage-3

class InlineAnn:   start:int; end:int   # offsets into the owning text, end exclusive
                   kind: Literal["sup","sub","bold","italic","mono","math","link","cite","footnote_ref","xref"]
                   target: str|None = None   # url, ref id, footnote id, block/figure/table/equation/section id
class FontSummary: name:str; size:float; bold:bool; italic:bool
class Provenance:  source: Literal["text_layer","ocr"]; verified: bool = False

class Block:
  id: str                 # "p{page:03d}-b{idx:03d}", assigned by stage 2, never changed afterwards
  page: int; bbox: BBox
  role: Role = "unknown"
  role_source: Literal["none","rules","vlm","merged"] = "none"
  role_alt: Role|None = None         # the losing candidate when rules and VLM disagreed
  role_conf: float|None = None       # rule confidence 0..1
  level: int|None = None             # headings: 1 = section, 2 = subsection, ...
  text: str                          # canonical text (§5.1), text-layer characters only
  raw_lines: list[str]               # exact text-layer strings, one per line, in line order
  line_ids: list[str]                # "p003-l0042"
  line_starts: list[int]             # offset in `text` where each line's content begins
  dehyph: list[int] = []             # offsets in `text` where a line-end hyphen was removed
  anns: list[InlineAnn] = []
  font: FontSummary
  column: int|None = None            # column index within its zone; None = spanning / not in a column
  order: int|None = None             # global reading-order index; set only for flow blocks (stage 9)
  continues_to: str|None = None      # id of the block continuing the same paragraph (column/page break)
  section_id: str|None = None
  float_anchor: str|None = None      # floats: id of the last flow block preceding it on its page
  provenance: Provenance
  runin_span: tuple[int,int]|None = None  # PKG-58 (§34): run-in head title offsets in `text`;
                                     # omitted from the JSON when None

class Page:  index:int; width:float; height:float; rotation:int
             text_layer: Literal["native","suspect","none","ocr"]
             zones: list[Zone]       # Zone: bbox, columns: list[BBox]   (from stage 2)
             layout_source: Literal["rules","vlm","hybrid"] = "rules"

class Section: id:str ("sec-0007"); level:int; number:str|None; title:str
               kind: Literal["front","abstract","body","acknowledgments","references","appendix"]
               heading_block_id:str|None; heading_block_ids:list[str]=[]  # PKG-59: the heading
                 # chain (heading_block_id, then its `continues_to` heading blocks); [] without heading
               block_ids:list[str]; children:list[str]; parent:str|None
               page_start:int; toc_match:bool|None
               title_span: tuple[int,int]|None = None  # PKG-58 (§34): run-in section; number +
                 # title = heading block text[s:e]; omitted from the JSON when None

class Cell:  r:int; c:int; rs:int=1; cs:int=1; text:str; bbox:BBox|None
             is_header:bool=False; anns:list[InlineAnn]=[]; word_ids:list[str]=[]
             grounded:bool=True      # False ⇒ empty or flagged; text is never VLM text
class Table: id:str ("tbl-01"); label:str|None ("Table 2"); number:str|None; page:int; bbox:BBox
             caption_block_ids:list[str]; caption_text:str; body_block_ids:list[str]
             n_rows:int; n_cols:int; header_rows:int; cells:list[Cell]
             structure_source: Literal["vlm","rules"]; flags:list[str]=[]
class Figure: id:str ("fig-01"); label:str|None; number:str|None; page:int; bbox:BBox
              bbox_source: Literal["image","drawings","vlm","fused"]
              caption_block_ids:list[str]; caption_text:str; text_block_ids:list[str]
              panels:list[Panel]=[]   # Panel: label:str|None; bbox:BBox
class Equation: id:str ("eq-001"); page:int; bbox:BBox; block_id:str; number:str|None
                glyphs:str            # text-layer text of the block
                latex:str|None; latex_source: Literal["vlm"]|None
                validation_score:float|None; validated:bool=False
class Footnote: id:str ("fn-01"); page:int; marker:str; block_ids:list[str]; text:str
                kind: Literal["body","author","table"]; ref_sites:list[Site]   # Site: block_id,start,end
class RefFields: authors:list[str]=[]; title:str|None; venue:str|None; year:str|None
                 volume:str|None; pages:str|None; doi:str|None; arxiv_id:str|None; url:str|None
class Reference: id:str ("ref-012"); index:int (0-based order in bibliography); label:str|None
                 block_ids:list[str]; raw:str; fields:RefFields
                 field_spans: dict[str, list[tuple[int,int]]]   # offsets into raw; authors → one per author
                 parse_source: Literal["llm","regex","none"]; flags:list[str]=[]
                 line_ids:list[str]=[]   # PKG-86: text-layer lines joined into raw, in order
class CitationMention: id:str; block_id:str; start:int; end:int; text:str
                 style: Literal["numeric","author_year","other"]; ref_ids:list[str]
                 source: Literal["pdf_link","marker_match"]; resolved:bool
class XRef: block_id:str; start:int; end:int; text:str
            target_kind: Literal["figure","table","equation","section","footnote","other"]; target_id:str|None
class Link: url:str; page:int; bbox:BBox|None; block_id:str|None; start:int|None; end:int|None
            source: Literal["annotation","text"]
class Resource: kind: Literal["code_repo","dataset","model","demo","project_page","paper","other"]
                url:str; host:str; block_ids:list[str]; in_footnote:bool; own:bool|None
class Author: name:str; marks:list[str]=[]; affiliations:list[str]=[]; email:str|None
              spans: dict[str, tuple[str,int,int]]   # field → (block_id,start,end)
class Metadata: title:str|None; title_block_ids:list[str]; authors:list[Author]
                abstract_block_ids:list[str]; keywords:list[str]=[]
class Evidence: block_id:str|None; table_id:str|None; quote:str; start:int|None; end:int|None; grounded:bool
class Claim: statement:str; evidence:list[Evidence]; supported:bool; provenance: Literal["llm_generated"]
class ResultClaim(Claim): metric:str|None; value:str|None; dataset:str|None; baseline:str|None
                          numbers_supported:bool
class Insights: tldr:Claim|None; problem:Claim|None; contributions:list[Claim]; methods:list[Claim]
                results:list[ResultClaim]; limitations:list[Claim]; datasets:list[str]; own_code:list[str]
class Diagnostic: severity: Literal["info","warn","error"]; code:str; stage:str; message:str
                  page:int|None; block_id:str|None
class SourceInfo: path:str; sha256:str; n_pages:int; pdf_metadata:dict[str,str]; has_text_layer:bool
class PipelineInfo: version:str; model_tag:str|None; config_hash:str; prompt_versions:dict[str,str]
                    stage_methods:dict[str,str]   # stage → "vlm"|"llm"|"rules"|"fallback"|"skipped"
                    llm_stats:dict[str,dict]      # stage → {calls, cached, prompt_tokens, completion_tokens, secs}
class Document: schema_version: Literal["1.0"]; source:SourceInfo; pipeline:PipelineInfo
                pages:list[Page]; blocks:list[Block]      # ALL blocks, sorted (page, idx)
                sections:list[Section]; tables:list[Table]; figures:list[Figure]
                equations:list[Equation]; footnotes:list[Footnote]; references:list[Reference]
                citations:list[CitationMention]; xrefs:list[XRef]; links:list[Link]
                resources:list[Resource]; metadata:Metadata; insights:Insights|None
                diagnostics:list[Diagnostic]
  # helpers: block(id), flow_blocks() -> ordered by `order`, flow_text(sep="\n\n"), to_json(), from_json()
```

Reading flow = blocks with `order is not None`, ascending. Paragraph text across
breaks = follow `continues_to`.

## §4 Deterministic extraction (stage 1, `pdf/`)

`TextLayerProvider` protocol (`pdf/textlayer.py`): `pages(pdf_path) ->
list[PageAtoms]`. v1 implements `NativeTextLayer` (PyMuPDF). A future
`OcrTextLayer` yields the same atoms with `source="ocr"` (§18.1) — nothing
downstream may import pymupdf text APIs directly except `pdf/`.

```python
class Char:  c:str; bbox:BBox
class Span:  text:str; bbox:BBox; font:str; size:float; flags:int; color:int; origin:(x,y)
             bold:bool; italic:bool; mono:bool; superscript:bool; subscript:bool; math_font:bool
             chars:list[Char]
class Line:  id:str ("p003-l0042"); page:int; bbox:BBox; spans:list[Span]; text:str
             dir:(float,float); baseline_y:float; src_block:int   # PyMuPDF block number (hint only)
class Word:  id:str ("p003-w0412"); text:str; bbox:BBox; line_id:str; char_start:int; char_end:int
class LinkAtom: page:int; bbox:BBox; kind: "uri"|"goto"|"named"|"other"; uri:str|None
                dest_page:int|None; dest_point:(x,y)|None; dest_name:str|None
class ImageAtom: page:int; bbox:BBox; xref:int; width:int; height:int
class DrawingCluster: page:int; bbox:BBox; n_paths:int; n_hv_lines:int; is_rule_only:bool
class RuleLine: page:int; x0,y0,x1,y1:float; width:float; horizontal:bool   # thin straight strokes
class PageAtoms: index:int; width:float; height:float; rotation:int
                 text_layer: "native"|"suspect"|"none"
                 lines:list[Line]; words:list[Word]; links:list[LinkAtom]; images:list[ImageAtom]
                 drawings:list[DrawingCluster]; rules:list[RuleLine]
class DocAtoms: path:str; sha256:str; pages:list[PageAtoms]; toc:list[(level:int,title:str,page:int)]
                pdf_metadata:dict
```

Rules:
- Use `rawdict` so every character has a bbox. Line `text` is the exact
  concatenation of span texts (no normalization at this layer).
- Line fragments on the same baseline (|Δbaseline| < 0.3·size) separated by a
  gap < 1.2·space-width are merged into one Line; larger gaps stay separate
  (table cells, columns).
- `superscript/subscript`: from PyMuPDF flag bit 0 OR (size < 0.8·line dominant
  size AND origin-y shifted ≥ 0.15·dominant size up/down).
- `math_font`: font name matches
  `(?i)(CMMI|CMSY|CMEX|MSAM|MSBM|EUFM|EUSM|RSFS|Math|Symbol|STIX.*Math|LMMath|MathJax|txmi|pxmi|MTMI|NewTXMI|cmbsy|cmmib)`.
- `text_layer`: `none` if page has < 20 chars and an image covering > 50% of
  the page; `suspect` if > 5% of chars are U+FFFD / private-use / `(cid:` ; else
  `native`.
- Words: split Line text on whitespace; bbox = union of char bboxes.
- Links: resolve named destinations to `(dest_page, dest_point)` when possible.
- Drawings: `cluster_drawings()` (or equivalent) → clusters; `is_rule_only` when
  all paths are thin (< 2 pt) axis-aligned lines. All thin axis-aligned strokes
  are also emitted individually as `RuleLine`.
- Rendering (`pdf/render.py`): `render_page(pdf, page, dpi) -> PNG bytes,(w,h)`
  and `render_crop(pdf, page, bbox, dpi, pad_pt=4, max_side_px=1600)`.
- Geometry helpers (`geometry.py`): `iou, area, union, intersect, contains,
  to_norm1000(bbox, page_w, page_h)`, `from_norm1000(...)`, `h_overlap`,
  `v_overlap`.

## §5 Text canonicalization and grounding (`textnorm.py`, `grounding.py`)

### §5.1 Canonical block text — `join_lines(lines: list[str]) -> JoinResult`
`JoinResult(text, line_starts, dehyph)`. Per line: map ligature code points
(ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ → ff fi fl ffi ffl st st), delete U+00AD, NFC-normalize, replace
any whitespace run by one space, strip. NOTHING else changes (no NFKC, no quote
folding, no case folding). Join rule between line A and next line B:
- A ends with a hyphen (`-` or U+2010) preceded by a letter, and B starts with
  a lowercase letter → candidate soft hyphen. Remove the hyphen and join with no
  space, UNLESS the hyphenated compound `left-right` (left = last token of A
  without hyphen, right = first token of B) occurs elsewhere in the document
  lexicon (passed in as `lexicon: set[str]`, built from all non-line-final
  tokens of the document, case-insensitive) while the fused form does not →
  keep hyphen, join with no space. Record removals in `dehyph`.
- otherwise join with a single space.
`rebuild(raw_lines, lexicon) == block.text` is verification invariant I1.

### §5.2 Match normalization — `norm_match(s, level)`
Used only for *comparison* (benchmark, grounding), never stored.
- `strict`: §5.1 per-line cleanup + whitespace collapse.
- `lenient`: strict + NFKC + fold quotes (‘’‚′ → ', “”„″ → "), dashes
  (‐‑‒–—− → -), remove spaces before punctuation, casefold.
- `squash`: lenient + delete all whitespace and hyphens (hyphenation- and
  linebreak-proof matching).
Each returns the normalized string plus an index map back to original offsets
(`norm_match_map`).

### §5.3 Snap-to-source — `ground(candidate, source, *, min_score=0.92, level="lenient") -> Grounded|None`
Finds the best-matching substring of `source` for `candidate` (exact normalized
substring first; else `rapidfuzz.fuzz.partial_ratio_alignment`), returns
`Grounded(start, end, text=source[start:end], score, exact: bool)` extended to
token boundaries, or `None` if score < min_score. Callers store
`source[start:end]`, never `candidate`. Numbers are special: if `candidate`
contains digits, the digit sequences of the grounded text must equal the digit
sequences of the candidate, else `None` (prevents 2017→2018 snaps).

## §6 Layout by rules (stages 2–3, `layout/`)

### §6.1 Zones and columns (`layout/columns.py`)
Recursive XY-cut over text Line bboxes (horizontal, non-watermark lines):
1. Body font size = document-wide mode of span sizes weighted by char count.
2. Vertical gutter candidates: x-intervals ≥ 8 pt wide crossed by no line, lying
   between 25% and 75% of the text-area width (also thirds for 3 columns).
3. A line/region "spans" if its bbox crosses a gutter candidate. Split the page
   into horizontal **zones** at spanning items (title/abstract, full-width
   float, full-width caption); a zone is multi-column when a gutter persists
   over ≥ 60% of its occupied height and each side holds ≥ 3 lines.
4. Output `Zone(bbox, columns=[bbox…])` top-to-bottom; columns left-to-right.
Figure/table region candidates (§6.5) wider than a column are treated as
spanning items so text above and below them is zoned correctly.

### §6.1a Column check (`layout.column_check`, PKG-87; default `vlm` since PKG-126)
Geometry proposes, the model decides (stage `segment`, `layout/columns.py`
`column_candidates`, prompt `llm/prompts/column_check.py`, version `column_check/v1`).
1. **Candidates.** For every piece that `detect_zones` leaves single-column and that has
   ≥ `layout.min_refine_lines` lines, the layout search runs once more on that piece's own
   lines and hints with the size test switched off (every other threshold as is). Every
   multi-column piece of that second search is a candidate region (bbox, gutters, line ids).
2. **Question.** One request per page with candidates (stage `column_check`, the page image
   at `layout_dpi`, one row per region: id `R1…`, box and gutter x in 0–1000, the first
   characters of the text on each side; no thinking, temperature 0, JSON schema). The model
   answers, per region, `columns` (each side is read top to bottom before the next) or
   `across` (table rows, equations, author grids, figure labels, one line with a wide gap).
3. **Effect.** Only regions answered `columns` are re-zoned (`detect_zones(...,
   accepted=...)`); `across` and unasked pieces keep the rule zones. Info diagnostic
   `column_check` per answered page.
4. **Failure.** An answer that does not name every region exactly once with a known layout,
   a truncated answer, an LLM error or cache miss, a request that cannot be built, an
   unavailable LLM, or no LLM: the page keeps its rule zones (`column_check_failed`, warn;
   after `LLMUnavailable` also every remaining page). `off` sends no request.
Result: BENCHMARK-v1 §18 (accepted with §9a as one change).

### §6.2 Segmentation into blocks (`layout/segments.py`)
Within each column (or single-column zone), sort lines by baseline and group
consecutive lines into a Block; start a new block when ANY holds: vertical gap
> median leading + 0.45·line height; dominant font size changes by > 0.4 pt;
bold/non-bold dominant change on a short line (heading boundary); first-line
indent ≥ 0.8 em relative to the column's left edge while the previous line was
full-width (paragraph break); the line starts with a list bullet/enumerator or
a footnote marker (superscript digit/symbol at line start); a RuleLine lies
between the two lines; the line is horizontally disjoint from the previous one
(table cells); previous line is a caption start and geometry changes. Be
conservative: **over-segment rather than under-segment** — merging is cheap
(`continues_to`), splitting after stage 2 is impossible because block IDs are
frozen. Rotated lines form their own blocks. Block ids are assigned in the rule
reading order of §6.3 (`p003-b000`, `p003-b001`, …).

### §6.3 Rule reading order
Zones top-to-bottom; inside a zone columns left-to-right; inside a column
blocks by top y. This yields `rule_order` (list of block ids per page).

### §6.4 Rule roles (`layout/rules.py`) → `(role, conf)` per block
Applied in priority order (first match wins unless stated):
1. `watermark`: rotated text, or matches `arXiv:\d{4}\.\d{4,5}(v\d+)?\s+\[`.
2. `page_number`: lone token `^\d{1,4}$|^[ivxlc]+$` (or "Page N", "N of M") in
   the top/bottom 8% margin.
3. `page_header` / `page_footer`: text (digits → `#`, lenient-normalized) in the
   top/bottom 10% that recurs on ≥ 3 pages or ≥ 40% of pages (parity-aware:
   check all pages, odd pages, even pages); also conference footers on page 0
   matching `(?i)(conference on|proceedings of|©|copyright|preprint\. under review)`
   in the bottom 12%.
4. `figure_caption` / `table_caption`: starts with
   `^(Figure|Fig\.|Table|Algorithm|Listing)\s+(\d+|[A-Z]\.?\d+|[IVX]+)\s*[:.]`.
   ("Algorithm" captions → role `algorithm` for the whole boxed float.)
5. `heading`: TOC title match on that page (lenient equality, with or without
   number) conf 0.95; else numbering regex
   `^(\d+(\.\d+)*\.?|[A-Z](\.\d+)*\.?|[IVX]+\.)\s+\S` + (bold or size > body) and
   ≤ 3 lines conf 0.8; else unnumbered known titles (Abstract, Introduction,
   Related Work, Conclusion(s), Acknowledg(e)ments, References, Bibliography,
   Appendix…) with heading font conf 0.8. Level = TOC level, else dotted depth.
6. `title`: page 0, largest font size in the top 45%, above the first heading.
7. `author_info`: page 0 blocks between title and Abstract/first heading.
8. `abstract`: blocks between an "Abstract" heading (or inline "Abstract" run-in)
   and the next heading on page 0.
9. `reference_entry`: flow blocks after the References/Bibliography heading up to
   the next heading or document end.
10. `footnote`: font ≥ 0.5 pt smaller than body, located below the last
    body-size line of its column (or page), starting with a marker
    (superscript digit / `∗†‡§¶‖*` / `\d+` then text); conf boosted when a short
    RuleLine (< 45% column width) lies just above the footnote group.
    Continuation lines of a footnote stay in the same block by §6.2.
11. `table_body`: block ≥ 60% inside a table region candidate. `figure_text`:
    block ≥ 60% inside a figure region candidate.
12. `equation`: ≥ 50% of chars in math fonts and (centered or ends with
    `\(\d+[a-z]?\)` at the right margin), ≤ 6 lines.
13. `list_item`: starts with bullet/enumerator. 14. default `paragraph` conf 0.5.

### §6.5 Region candidates (`layout/regions.py`)
`RegionCandidate(id, page, kind: "figure"|"table", bbox, source:
"image"|"drawings"|"rules"|"find_tables", conf)`.
- Figures: ImageAtoms (drop < 20×20 pt and ≥ 90%-page backgrounds) and
  non-rule-only DrawingClusters (drop < 30×30 pt); merge candidates whose
  bboxes overlap or lie within 6 pt (multi-panel figures become one candidate
  plus its parts).
- Tables: groups of ≥ 2 horizontal RuleLines with near-equal x-extent (±3 pt)
  stacked within a column/zone (booktabs top/mid/bottom) → bbox from first to
  last rule; plus `page.find_tables()` proposals when available; prefer
  candidates adjacent to a `table_caption` block.

## §7 VLM page-layout pass (stage 4, `stages/page_layout.py`)

One call per page with a native text layer. Purpose: fix roles, reading order,
paragraph continuation, and localize figure/table regions — by ID.

**Messages** (static part first so llama.cpp prompt caching reuses the prefix):
- system: fixed instructions — role glossary (one line per Role actually
  offered), the rules "use only the given ids; every id exactly once; list flow
  blocks in the order a human reads them; in multi-column pages finish a column
  before moving right; full-width blocks split the columns above/below them;
  captions, table text, text inside figures, footnotes, headers/footers are not
  part of the reading flow but must still be listed (anywhere) with their role;
  never transcribe text".
- user: page image (PNG, `layout_dpi` default 144) followed by text:
  ```
  Page 4 of 15. Coordinates are x0,y0,x1,y1 normalized to 0-1000.
  Candidate blocks in a rule-based order (may be wrong):
  b000 | 118,72,880,95 | size=L bold | guess=heading | "3 Model Architecture"
  b001 | 118,104,880,188 | size=M | guess=paragraph | "Most competitive neural sequence … (y1, ..., ym) of symbols one"
  …
  ```
  ids are page-local short forms (`b000`); text = first 70 + " … " + last 40
  chars of canonical text (whole text if ≤ 120 chars); size class S/M/L vs body.
  Prompt variants (config `page_layout.variant`): `prior=role+order` (default),
  `prior=none` (no guesses, blocks sorted by y,x), `overlay=boxes` (ids drawn on
  the image). Variants are separate prompt versions for the tuning loop.
- **Output JSON schema** (grammar-constrained; `id` is an `enum` of this page's ids):
  ```json
  {"blocks":[{"id":"b000","role":"heading","level":1,"cont":false}],
   "regions":[{"kind":"figure","label":"Figure 1","bbox_2d":[x0,y0,x1,y1],
               "caption_ids":["b007"],"content_ids":["b005","b006"]}]}
  ```
  `blocks` order = reading order. `cont=true` means "continues the paragraph of
  the previous flow block in this list / previous page". `level` 0 for
  non-headings. `kind` ∈ figure|table|algorithm. no-think, temperature 0,
  `max_tokens` = 400 + 22·n_blocks + 120·(n_region_candidates+2).
- Pages with > 120 blocks: split the block list into vertical halves at a zone
  boundary and make two calls with the same image.

**Validation and merge** (`merge_page_layout`):
- Unknown ids dropped; duplicate ids → first occurrence; missing ids → appended
  at their rule-order position with rule role; if > 20% of ids are missing or
  the JSON is truncated (`finish=="length"`) → retry once with doubled
  `max_tokens`, then fall back to rules for the page (diagnostic
  `page_layout_fallback`).
- **Role policy** (config `role_policy`, default `hybrid`): VLM role wins,
  except *protected* rule decisions with conf ≥ 0.9 (`watermark`,
  `page_number`, recurring `page_header`/`page_footer`, caption regex match,
  TOC-matched `heading`) which win; the loser is stored in `role_alt` and
  diagnostic `role_disagreement` (info) is emitted. `role_source` records who won.
- **Order policy** (config `order_policy`: `rules|vlm|hybrid`, default
  `hybrid`): take the VLM order of flow blocks if (a) it is a permutation of the
  page's flow blocks and (b) within every column of a zone, flow blocks appear
  in non-decreasing top-y order (tolerance 3 pt); otherwise use the rule order
  for this page and emit `order_fallback`. If accepted and different from the
  rule order emit `order_disagreement` (info). Page `layout_source` records it.
- **Regions**: convert `bbox_2d` to points; match to RegionCandidates of the
  same kind by IoU ≥ 0.3 or candidate ≥ 70% contained in the VLM box. Stored in
  `ctx.regions[page]` as `Region(kind,label,bbox_vlm,candidate_ids,caption_ids,
  content_ids)` for stages 5–6.
- `ctx.page_order[page]` = final ordered flow ids; `ctx.cont[block_id]=bool`.

Fallback without LLM: rule roles + rule order; regions = candidates paired with
the nearest caption block of the matching kind.

## §8 Floats

### §8.1 Figures (stage 5, `stages/figures.py`)
For each figure Region: bbox = union of matched candidate bboxes clipped to the
VLM box expanded by 15% (`bbox_source="fused"`, or `"image"`/`"drawings"` when
no LLM); with no matched candidate, the VLM box (`"vlm"`). Caption = caption
blocks listed by the VLM, else nearest `figure_caption` block below (then above)
with horizontal overlap ≥ 50%. `label`/`number` parsed from caption text by the
§6.4-4 regex. All non-caption blocks ≥ 60% inside the final bbox get role
`figure_text` (source `merged`) and are listed in `text_block_ids`. Caption
blocks without a region → Figure with `bbox` = caption-adjacent candidate or,
failing that, diagnostic `figure_without_bbox` and no Figure. Panels: the
candidate parts when > 1.

### §8.2 Tables (stage 6, `stages/tables.py`) — exact cells
1. **Region**: table Region bbox (fused like figures, but candidates are rule
   groups / find_tables; fall back to union of `table_body` blocks adjacent to a
   `table_caption`). Caption association as for figures (captions usually above).
2. **Words**: all Word atoms whose centre lies in the bbox, excluding caption
   blocks' words. These are the ONLY admissible cell characters.
3. **Rule grid** (`grid_from_words`): rows = clusters of words by baseline
   (tolerance 0.4·median size); columns = maximal x-gaps (≥ 1.0·median space
   width... tuned) in the vertical projection of word bboxes over body rows;
   cell (r,c) = words in row r between column separators; no spans, header_rows
   = rows above the first interior full-width RuleLine (booktabs midrule), else 1.
4. **VLM structure**: crop rendered at `table_dpi` (default 200, max side
   1600 px) + prompt asking for the grid; schema
   `{"n_rows":int,"n_cols":int,"header_rows":int,
     "cells":[{"r":int,"c":int,"rs":int,"cs":int,"text":str}]}` (row-major,
   spanned cells listed once at their top-left position, empty cells omitted).
   The VLM `text` is a **hint only**.
5. **Alignment** (`align_cells_to_words`): tokenize each VLM cell hint; assign
   words to cells by (a) a monotone token alignment between the row-major VLM
   token stream and the words sorted (row cluster, x) using `squash` equality,
   then (b) for still-unmatched VLM tokens, match unused words with equal
   squashed text choosing the one geometrically closest to the cell's already
   matched words or to its row/column neighbours' extents (handles multirow
   cells whose text sits mid-span), then (c) remaining unused words are attached
   to the cell whose (row band × column band) contains their centre, bands being
   derived from the matched words of each VLM row/column. Final `Cell.text` =
   matched words joined in reading order (line-aware, §5.1); `Cell.bbox` = union.
6. **Checks** → `Table.flags`: `unassigned_words:<n>` (words in no cell),
   `ungrounded_cells:<n>` (VLM cells whose hint matched no word; kept empty with
   `grounded=False`), `column_overlap` (cells of different columns overlap in x
   by > 30%), `row_overlap`. If unassigned words > 10% of words or ungrounded
   cells > 10% of cells → discard the VLM structure and use the rule grid
   (`structure_source="rules"`, diagnostic `table_fallback`).
7. Superscript/subscript/bold in cells are preserved as `anns` from span flags
   (so `10^18` is not flattened silently: text `1018` with a `sup` ann on `18`).
8. All blocks ≥ 60% inside the table bbox become role `table_body`.

### §8.3 Equations (stage 7, `stages/equations.py`)
For each block with role `equation`: `glyphs` = block text; `number` = trailing
`\((\d+[a-z]?|[A-Z]\.\d+)\)` from the text layer (PKG-60, `equations.number_anchor:
line_end`: the pattern is anchored at the end of each text-layer line of the display, the
last matching line wins, and the validation body is the glyphs with that one token removed —
a number is set flush at the margin of its row, while the PDF may store the lower row's sub-
and superscripts after it; `text_end` = the end of the joined glyph text); crop at `equation_dpi`
(default 200) → VLM prompt "transcribe this display equation to LaTeX, without
the equation number", schema `{"latex":str}`. Validation
(`math_similarity(latex, glyphs)`): strip LaTeX commands (map a fixed table of
Greek/operator commands to their Unicode glyphs), keep letters and digits on
both sides, score = multiset Jaccard; `validated = score ≥ 0.6`, else
diagnostic `equation_unvalidated` (LaTeX kept, flagged). No LLM → `latex=None`.
**Rows of a multi-number display** (PKG-66, `equations.number_rows`, default true since `q66-eq-rows`; false = one record per display): the line-end matches
of the display's text-layer lines are its *candidate tokens*. A display whose blocks all lie
on one page and that has ≥ 2 candidate tokens is *eligible*: instead of the prompt above it
gets the rows prompt (`equations-rows/v1`, schema `{"rows": [{"latex": str, "number": str |
null}]}`, one entry per printed row top to bottom, the number printed at that row's margin
or null; max_tokens twice the present prompt's). Each returned number, in row order, is
stripped of one enclosing `()` / `[]` and confirmed only when its squashed form equals the
captured number of exactly one not-yet-used candidate token; otherwise it is dropped with
`equation_number_unconfirmed` (info; `reason=no_token|ambiguous|used`) and its row stays
unnumbered. With k confirmed numbers the display yields k `Equation` records (k ≥ 2: shared
`block_id`, `bbox`, `page`, `glyphs` and `group_id` = id of the first record; each record
ends at its numbered row, trailing unnumbered rows join the last record; several rows →
`\begin{aligned} … \\ … \end{aligned}`). Validation scores all rows joined against the
glyphs with the confirmed tokens removed; score, `validated` and one
`equation_unvalidated` apply to the display. Retry (when `equations.retry`): attempt 1 of
the rows request only after a usable but low-scoring attempt 0; the better usable answer is
kept (ties: first). No usable answer (missing, unparsable, truncated, no rows, k = 0) →
the display is handled exactly as with the key off (`equation_rows_fallback`, info).
A display whose blocks span a page break is **not eligible** (the crop shows only its first
page); with ≥ 2 tokens it gets `equation_rows_cross_page` (info) and nothing else changes.
Consumers: Markdown prints every record of a display in order at its position, each as
its own display block; `verify` checks `equation_group_inconsistent` and counts
`equations_unvalidated` per display; a link or xref resolved by `block_id`
(`stages/citations.py`) points to the display's first record (= `group_id`).
Inline math in v1: spans in math fonts produce `InlineAnn(kind="math")` over
the text-layer glyphs (stage 9); no inline LaTeX (§18.2).

### §8.4 Footnotes (stage 8, `stages/footnotes.py`)
Group consecutive `footnote` blocks per column into footnotes: a new footnote
starts at each block beginning with a marker; marker = leading superscript span
or leading `^\s*(\d{1,3}|[∗*†‡§¶‖]+)`. `text` = canonical text with the marker
removed. A footnote whose last block ends without terminal punctuation and is
followed on the next page by a marker-less footnote block continues there.
`kind="author"` when on page 0 with symbol marker or before the first body
heading; `"table"` when inside/adjacent to a table bbox. Ref sites: superscript
spans in flow/caption/table blocks whose text equals the marker (digits: any
page ≤ footnote page, prefer same page; symbols: same page) → `Site` + an
`InlineAnn(kind="footnote_ref", target=fn.id)`. Unlinked footnotes get
diagnostic `footnote_unlinked` (info).

## §9 Flow assembly and sections (stage 9, `stages/flow.py`)

- Global order: concatenate `ctx.page_order` over pages → `Block.order`.
- `float_anchor` for float blocks.
- Stitching (`continues_to`) between consecutive flow blocks A→B of role
  paragraph/list_item/abstract when: VLM `cont` flag is set for B, OR (rules) A
  is the last flow block of its column/page, B the first of the next, A does
  not end with `[.!?:]["')\]]?$`, and B starts lowercase or A ends with a
  hyphen. Dehyphenation across the A/B boundary follows §5.1 at render time
  (renderer/`Document.paragraph_text(block_id)`), never by mutating block text.
- Inline annotations from spans: bold/italic/mono/sup/sub/math runs → `anns`
  (merge adjacent same-kind spans; skip bold/italic that cover the whole block).
- Sections: walk flow blocks; each `heading` opens a Section. `number`/`title`
  split by the §6.4-5 regex; level = TOC level if matched, else dotted depth,
  else font-size rank among headings. `kind`: `front` (before the first
  heading), `abstract`, `references`, `acknowledgments` by title; `appendix`
  for headings after a title matching `(?i)^appendi(x|ces)|supplementary` or
  lettered numbering (`A`, `A.1`) or any body heading after References.
  Printed label (PKG-93, `sections.number_label: printed`): the value above (after the
  lone-letter rule) is the structural number and alone decides outline matching, level
  fallbacks, `kind` and the parent. When it is None and the heading text starts with a
  printed label — one capital letter closed by a period (`A.`), or `Appendix` + a
  letter / arabic / roman numeral optionally closed by `.` or `:` — followed by a title,
  the stored `Section.number` is that label as printed and `title` the rest, so
  `number + " " + title` still reproduces the heading text (run-in titles alike). A
  label alone on its line stays the title. The label is a fact of the text layer; the
  structure is not derived from its shape (a body `A.` is not an appendix).
  Cross-check with `DocAtoms.toc`: set `toc_match`; TOC entries with no matching
  heading → diagnostic `toc_heading_missing` (warn).

### §9a Contiguous continuations (`cont_interposed`, PKG-123; default `outside` since PKG-126)
`keep` = the order as assigned. `outside` (`stages/flow.py` `contiguous_continuations`,
after `assign_order` and `link_continuations`; `assign_order` re-runs when the page order
changed). Rationale (adopted, amendment a): a paragraph the model links across a column or
page break is one unit; a block the model itself calls `other` cannot be read in the middle
of it. When the paragraph ends on the page, the block goes behind its end; when the
paragraph runs on to the next page, the block goes in front of it, because it cannot leave
its page. The key reorders Markdown lines; it never adds, drops or alters one.
- For every link A → B whose B lies on a VLM page, O = the `other` blocks ordered strictly
  between A and B on A's page. If A's same-page chain closes on the page, O moves to
  directly after its tail; otherwise before its head (left alone when that head continues
  a block of another page).
- Page-local; no other role moves, no text, role or link changes; links are taken once,
  in the order of A. Diagnostics (info): `cont_interposed` per move;
  `cont_interposed_kept` with reason `pred_other_page`, `other_page`, `rule_page` (a rule
  fallback page is never rewritten) or `crossing` (post-pass on the final order).
Result: BENCHMARK-v1 §18.

## §10 References, citations, links

### §10.1 References (stage 10, `stages/references.py`)
- Entry splitting: within `reference_entry` blocks in flow order. Preferred
  signal: internal link destinations that land in the reference section — each
  distinct `(dest_page, dest_point.y)` marks an entry start (hyperref anchors).
  Else: label regex at line start (`^\[\d+\]`, `^\d+\.\s`, `^\[[A-Za-z+]+\d{2,4}[a-z]?\]`),
  else hanging indent (line x0 at column left = start; indented = continuation),
  else vertical gaps. An entry may span blocks/columns/pages. `raw` = canonical
  join of its lines. `label` = bracketed/numbered label when present.
- Regex fields first: `year` (`(19|20)\d{2}[a-z]?`, prefer the last one before
  the end or the one in parentheses), `doi`, `arxiv_id`
  (`arXiv:\s?\d{4}\.\d{4,5}` | `abs/\d{4}\.\d{4,5}`), `url` (also from link
  annotations over the entry's bbox).
- LLM field parsing (text-only, no image, no-think, temperature 0): batches of
  ≤ 10 entries `[r1] <raw>`; schema: list of `{id, authors:[str], title, venue,
  year, volume, pages}` with `id` as enum. Every returned string is passed
  through `ground(value, raw)` (§5.3): store the grounded substring and its
  span in `field_spans`; ungrounded values are dropped and flagged
  `ungrounded:<field>`. One retry for batches with > 30% ungrounded fields
  (attempt=1). No LLM → regex fields only, `parse_source="regex"`.

### §10.2 Citations, xrefs, links, resources (stage 11, `stages/citations.py`)
- **PDF links first.** For each internal LinkAtom whose source rect overlaps a
  flow/caption/footnote block: the mention text = block characters under the
  rect (via line char bboxes → offsets in `Block.text`). Destination resolved
  to a target: reference entry containing the dest point (→ CitationMention,
  `source="pdf_link"`), else figure/table/equation/section/footnote whose
  block/bbox contains or is nearest below the dest point (→ XRef). Adjacent
  link rects to the same target on consecutive lines merge into one mention.
- **Marker fallback** (blocks where no cite link exists, or documents with no
  internal links): numeric `\[(\d+(\s*[-–,]\s*\d+)*)\]` with range expansion →
  references by label number (or 1-based index when labels are absent);
  author-year `\(?([A-Z][\w'’-]+(?: et al\.| and [A-Z][\w'’-]+| & [A-Z][\w'’-]+)?),?\s*\(?((?:19|20)\d{2}[a-z]?)\)?`
  inside or outside parentheses, multiple separated by `;` → reference whose
  first-author surname (from `fields.authors[0]` or the start of `raw`) and
  year match; ambiguity or no match → `resolved=False`. `source="marker_match"`.
  Never applied inside `reference_entry` blocks.
- **Numeric ranges** (PKG-82 R, `citations.numeric_ranges`, default true). A range of
  reference numbers cites every number in it; this is arithmetic on printed numbers,
  independent of which of them the PDF links. (1) Before the marker pass, every numeric
  bracket with a range part in a marker-role block that contains link-derived mentions
  (`[11–13]` linked on 11 and 13 only): if every number maps to a reference **by printed
  label** (never by list position; only in a numerically labelled bibliography) and every
  contained link's reference carries a label among the bracket's numbers, the contained
  link mentions are replaced by one mention spanning the bracket, `ref_ids` in ascending
  number order, `source="pdf_link"` only if every number was linked, else
  `"marker_match"`; the bracket then counts as taken. A number without a labelled
  reference, or a link pointing outside the numbers (or crossing the bracket edge),
  leaves the bracket unchanged — a link is never overruled. (2) Before grouping, two
  numeric-style mentions of one block with one reference each, labels a < b, joined only
  by `-` / `–` and not inside one bracket (`[6]–[8]`), become one mention of a … b (all
  must map by label). Info diagnostic `numeric_ranges` (expanded, numbers added,
  unmapped, conflict, cross-bracket joins).
- **Pinpoints** (PKG-82 L, `citations.numeric_locator`, default true). In a numeric
  citation a number may be followed by a pinpoint; the pinpoint does not make the
  bracket something other than a citation. Besides `NUMERIC_RE`, the marker pass
  accepts `[` numbers (as `NUMERIC_RE` accepts them) `,`/`;` pinpoint `]`, where the
  pinpoint (≤ 40 characters, no brackets) starts with a word of ≥ 2 letters, an
  abbreviation ending in a period, or `§`, followed by a token containing a digit or a
  roman numeral (`[7, Theorem 5]`, `[3, pp. 14–18]`, `[4, §2]`, `[2, 5; Chapter 3]`;
  not `[0, T]`, `[1, n]`, `[3, see the proof]`). The mention spans the whole bracket,
  its numbers go through the same label/index mapping and `numeric_gate`; the pinpoint
  text is not stored.
- **Bracketed link numbers** (PKG-137 G, `citations.link_bracket_span`, default true since
  PKG-137 G phase A; false = before). The brackets printed around a cited number belong to
  the citation, whichever part of it the PDF link covers. A link mention whose text (after
  trimming) is digits only and that is directly enclosed by `[` and `]` in the block text
  takes the two brackets into its span (`[18]`, not `18`). Grouping and the cross-bracket
  range join then see the separators they were written for: `[18], [19]` is one group,
  `[1]–[3]` one mention of 1, 2 and 3 (by printed label, as above). No separator is added to
  either rule; a link already covering its brackets, or digits not directly enclosed
  (`[2, 3]`, `[2a]`, `(3)`), is unchanged. In Markdown the brackets are inside the link text:
  `[\[10\]](#ref-010)` (before: `\[[10](#ref-010)\]`). A join or group built on a link whose
  destination entry carries another printed label is possible in principle; the PKG-137
  guard J counts them (0 on folds A, B and C at the flip).
- Each mention adds `InlineAnn(kind="cite", target=first ref id)`.
- **Links**: URI LinkAtoms → `Link(source="annotation")` with block/offsets;
  plus regex URLs in block text (`https?://…`, `www.…`, bare
  `github.com/…`), joined across a line break when the line ends inside a URL
  (no space inserted — handled by checking the raw lines); skip text URLs
  already covered by an annotation with the same normalized URL.
- **Resources**: classify by host — `github.com|gitlab.com|bitbucket.org|
  codeberg.org|sourceforge.net` → code_repo; `huggingface.co/datasets|
  zenodo.org|kaggle.com/datasets|figshare.com|datahub` → dataset;
  `huggingface.co/<org>/<model>` → model; `arxiv.org|doi.org|aclanthology.org|
  openreview.net` → paper; `*.github.io` → project_page; else other.
  `in_footnote` from the block role; `own` left `None` here (stage 13 sets it).

## §11 Metadata and insights

### §11.1 Metadata (stage 12, `stages/metadata.py`)
`title` = canonical text of `title` blocks. Emails by regex over `author_info`
blocks and page-0 footnotes, with brace-group expansion
(`{a,b}@x.org` → `a@x.org`, `b@x.org`, flagged `expanded`). Author parsing:
LLM text-only call over the `author_info` blocks' text (each line prefixed with
its block id) → `[{name, marks, affiliations:[str], email}]`; every string is
grounded (§5.3) against the cited blocks; ungrounded names are dropped with a
diagnostic. No LLM → authors = [] plus diagnostic `authors_unparsed`, emails
kept in a single placeholder-free list on `Metadata` via diagnostics only.
`abstract_block_ids` from roles/sections.
Name grounding past superscript marks (PKG-101 M, `metadata.name_marks: script`, default
since `q101-marks`; `text` = before): which characters of an author block come from a
superscript span is a fact of the text layer (`Span.superscript`). A returned name is
grounded (a) in the block text with every superscript character replaced by one space
(offsets unchanged); a hit covering no superscript character is the name span; else (b)
in the block text, a hit that begins or ends with superscript characters is shortened to
exclude them and the white space or commas then left at its edge (empty → no hit), and
the cut characters are offered to the mark grounding as if the model had returned them;
(a) runs over all author blocks before (b). The name is the model's; the request is
unchanged. Cut author answer (PKG-101 R, `metadata.truncation_retry`, default `double` since
`q101-trunc` under item 19 (c); `off` = before):
with `double`, an `LLMTruncated` author answer is asked once more — same messages and
schema, `attempt` 1, twice `max_tokens` — with diagnostic `metadata_truncation_retry`
(info, `ok` / `failed`); any second failure → `authors_unparsed` as before.

### §11.2 Insights (stage 13, `stages/insights.py`)
Text-only LLM call(s), thinking ON (config), temperature 0.2. Input: the flow
text with every block prefixed `[b:<block id>]`, tables rendered as pipe tables
prefixed `[t:<table id>]`, captions included; if the token estimate
(chars/3.2) exceeds the cap, keep front matter, abstract, introduction, all
headings, all captions, results/experiments/conclusion sections, and truncate
the rest (appendix first; then other body sections from the end; last resort single
paragraphs / tables from the end, front protected). Cap (PKG-72) =
min(`insights.max_input_tokens` (45k), slot cap) with slot cap = `n_ctx_slot` (the
client's `server_info()`, once per paper; unknown → no slot cap) − `max_tokens` (6000) −
estimate of the prompt's fixed text − `SLOT_MARGIN_TOKENS` (512), at least 1. Because
the estimate under-counts (table rows), an `LLMContextOverflow` at attempt 0 re-renders
at ⌊0.8 × the sent estimate⌋ and sends attempt 0 again, at most 2 times (stop when the
text no longer changes) → then `insights_failed`; other bad output → attempt 1 with
thinking off, same messages. Diagnostics: `insights_input_truncated` (last text sent),
`insights_slot_budget` (info, when the final cap is below the config cap and dropped
something). Output schema = `Insights` minus derived fields:
each claim `{statement, evidence:[{id, quote}]}`; results add
`{metric,value,dataset,baseline}`. Post-processing: each quote grounded in the
cited block/table text (`Evidence.grounded`); `Claim.supported` = ≥ 1 grounded
evidence; `numbers_supported` = every number token in `statement`/`value`
occurs in the grounded evidence text or the cited table's cells. Unsupported
claims are kept but flagged (`insight_unsupported` diagnostic) — consumers can
filter. `own_code`: resource URLs the model marks as the paper's own
release, intersected with `Document.resources` (sets `Resource.own`).

## §12 Verification (stage 14, `verify.py`)

`verify(doc, atoms) -> list[Diagnostic]`; `--strict` turns errors into a
non-zero exit. Invariants (code — severity):
- I1 `text_mismatch` — error: `join_lines(block.raw_lines, lexicon).text != block.text`,
  or `raw_lines` differ from the atoms' line texts for `line_ids`.
- I2 `line_unassigned` / `line_duplicated` — error: every atom Line id appears
  in exactly one block.
- I3 `table_cell_ungrounded` — error if a Cell with `grounded=True` has text not
  equal to the join of its `word_ids` words; `table_word_reuse` — error.
- I4 `order_invalid` — error: `order` values of flow blocks are 0..n-1 unique;
  no furniture/float block has an order.
- I5 `bbox_out_of_page` — warn. I6 `dangling_id` — error: any id reference
  (section block_ids, citation ref_ids, ann targets, footnote sites…) that does
  not resolve.
- I7 `span_mismatch` — error: for CitationMention/Link/XRef/field_spans/
  Evidence(grounded) the stored text ≠ source[start:end].
- I8 `generated_text_unlabelled` — error: Equation.latex set without
  `latex_source`; Claim without provenance.
- Quality summary (info diagnostics + `PipelineInfo`): counts per role, share of
  blocks where rules/VLM disagreed, tables on fallback, equations unvalidated,
  citations unresolved, references with ungrounded fields, pages on layout
  fallback, pages with `text_layer != "native"` (`no_text_layer` warn).
`Provenance.verified` is set True for blocks passing I1+I2.

## §13 LLM client, cache, prompts, failures (`llm/`)

- `LLMClient(base_url, model_tag, cache: LLMCache, timeout=1800)`;
  `chat(messages, *, stage, prompt_version, think=False, max_tokens=4096,
  temperature=0.0, json_schema=None, attempt=0) -> LLMResult(content, parsed,
  reasoning, finish, usage, timings, secs, cached, key)`. Body as in the
  existing `src/llm.py` plus `"cache_prompt": true` and `"seed": 0`.
  `parsed` = `json.loads(content)` when a schema was given (else None).
- **Cache key** = sha256 of canonical JSON (sorted keys, no whitespace) of
  `{model_tag, stage, prompt_version, think, max_tokens, temperature,
  json_schema, attempt, messages'}` where `messages'` has every image data-URL
  replaced by `"sha256:<hex of decoded bytes>"`. File
  `cache/llm/<key[:2]>/<key>.json` storing `{key, request (images as hashes),
  response, created}`. Atomic write (tmp + rename).
- Modes: `rw` (default), `ro` (miss → `CacheMiss`; used by unit tests and
  offline replays), `refresh` (ignore hits, overwrite), `off`.
- Not cached as answers: transport errors, HTTP ≥ 400, `finish=="length"` with a
  schema, JSON that fails to parse or fails the schema. A request that reached the server
  and raised `LLMBadOutput` (incl. `LLMTruncated`, `LLMContextOverflow`, malformed
  response) is stored as a **failure record** under its normal key (PKG-72): the entry
  plus `failure: {type, message}`, `response` = the response or null. It never replaces
  an answer; an answer replaces it. `rw` treats it as a miss (re-issues, as before);
  `ro` re-raises the recorded class (`LLMBadOutput` / `LLMTruncated` /
  `LLMContextOverflow`, unknown → `LLMBadOutput`) with the stored message and records no
  stats, so retries that depend on the kind of failure (tables escalation, insights
  back-off) replay exactly. Transport / HTTP 5xx / other `LLMError` are not recorded.
  `ctx_report` skips records.
- Errors: `LLMUnavailable` (connection refused/timeout; one retry after 5 s),
  `LLMBadOutput`. Stages catch both, emit a diagnostic, and run their fallback;
  `PipelineInfo.stage_methods[stage]="fallback"`.
- `FakeLLM(responder)` (same interface; `responder(messages, **kw) -> dict|str`
  or a list consumed in order; records calls) for unit tests.
- Fixture cache for unit tests: `tests/fixtures/llm_cache/` (committed), used
  with `mode="ro"`; refreshed only by the explicitly marked integration
  commands with `PAPERPARSE_RECORD=1`.
- Prompts live in `src/paperparse/llm/prompts/<stage>.py`, each exporting
  `VERSION` (e.g. `"page_layout/v1"`), `SYSTEM`, `build_messages(...)`,
  `schema(...)`. Any wording/schema change bumps `VERSION` (cache isolation and
  attribution in benchmark reports).
- Budget (15-page paper, cold): page_layout 15×~10 s; tables ~4×15 s;
  equations ~10×4 s; references ~4×20 s; metadata 1×5 s; insights 1×60 s
  ≈ 5–6 min. Benchmark (18 papers) ≈ 2 h cold, seconds warm.
- **Concurrency (PKG-43):** `llm.max_concurrency` (default 1 = serial, byte-identical) enables
  "prefetch + serial replay" in the six LLM stages and a shared per-server limit; the bench
  runner adds `--paper-concurrency`. Mechanism, stats semantics and server flags: `docs/CONCURRENCY.md`.

## §14 Config (`config.py`)

`Config` (pydantic, loadable from YAML, hashable → `config_hash`):
`llm.base_url="http://localhost:9931"`, `llm.model_tag="qwen3.8-27b-q4kxl"`,
`llm.cache_dir="cache/llm"`, `llm.cache_mode="rw"`, `use_llm=True`,
`layout_dpi=144`, `table_dpi=200`, `equation_dpi=200`,
`role_policy="hybrid"`, `order_policy="hybrid"`,
`page_layout.variant="prior=role+order"`, `stages.skip=[]`,
`insights.think=True`, `insights.max_input_tokens=45000`, `strict=False`.

## §15 Module layout and ownership

### §15.1 Tree
```
paperparse/
  pyproject.toml  README.md  docs/DESIGN.md  docs/TUNING.md
  scripts/probes/{smoke.py,bbox_test.py,llm_probe.py}     # the old src/*.py, moved
  src/paperparse/
    __init__.py  model.py  config.py  geometry.py  textnorm.py  grounding.py
    pdf/{__init__,textlayer,extract,render}.py
    layout/{__init__,columns,segments,rules,regions}.py
    llm/{__init__,client,cache,fake}.py   llm/prompts/{__init__,<stage>}.py
    stages/{__init__,extract,segment,rule_roles,page_layout,figures,tables,equations,
            footnotes,flow,references,citations,metadata,insights}.py
    context.py  pipeline.py  verify.py  render_md.py  cli.py
    bench/{__init__,schema,manifest,acquire,gold_html,gold_bbl,locate,testgen,
           predview,score,metrics,report,baselines,runner,cli}.py
  bench/papers.yaml   bench/gold/<paper_id>/…   bench/reports/…(gitignored)
  tests/{conftest.py, fixtures/…, test_*.py}
```

### §15.2 ParseContext (`context.py`)
```python
@dataclass
class ParseContext:
    pdf_path: Path; config: Config; llm: LLMClient|FakeLLM|None
    atoms: DocAtoms|None = None
    doc: Document|None = None                 # created by stage 2 (blocks), filled by later stages
    lexicon: set[str] = field(default_factory=set)
    rule_order: dict[int, list[str]] = …      # page → block ids (stage 2)
    candidates: dict[int, list[RegionCandidate]] = …   # stage 3
    regions: dict[int, list[Region]] = …      # stage 4
    page_order: dict[int, list[str]] = …      # stage 4 (flow ids only)
    cont: dict[str, bool] = …                 # stage 4
    def diag(self, severity, code, message, *, stage, page=None, block_id=None): …
    def line(self, line_id) -> Line; def words_in(self, page, bbox) -> list[Word]
```
`Region`/`RegionCandidate` dataclasses live in `layout/regions.py`.

### §15.3 Ownership rule (enables parallel packages)
The pipeline skeleton creates every `stages/<name>.py` as a stub
(`def run(ctx): ctx.diag("info","stage_not_implemented",…)`) and fixes the stage
order in `pipeline.py`. Each stage package replaces ONLY its own
`stages/<name>.py`, its prompt module, and its test file. `model.py`,
`context.py`, `pipeline.py`, `pyproject.toml` are frozen after their packages
land; a worker needing a change there STOPS and reports (a contract change is
an architect decision).

## §16 Benchmark

### §16.1 Layout
- `bench/papers.yaml` — manifest (committed).
- `papers/<paper_id>/{arxiv.pdf, venue.pdf, source/…, html/index.html, meta.json}` — downloads (gitignored).
- `bench/gold/<paper_id>/gold.json` — layout-independent gold (committed).
- `bench/gold/<paper_id>/alignment.<pdf_id>.json` — gold element ↔ PDF location (committed).
- `bench/gold/<paper_id>/tests.<pdf_id>.jsonl` — generated unit tests (committed).
- `bench/gold/<paper_id>/overrides.yaml` — human spot-fixes (committed, hand-edited).
- `bench/gold/<paper_id>/review/` — review artifacts (gitignored).
- `pdf_id` ∈ `arxiv`, `venue`.

### §16.2 Gold sources (decision)
Primary: the **LaTeXML HTML rendering of the arXiv source** — `https://arxiv.org/html/<id>v<n>`
when it exists, else `https://ar5iv.labs.arxiv.org/html/<id>` — because it gives
exact source text with structure for free (sections, paragraphs, tables with
row/colspans, figure captions, footnotes, equations with TeX in `alttext`,
bibliography items, citation anchors with targets). Secondary: the arXiv
e-print source tarball, for `.bbl` (`\bibitem` + `\newblock` → reference
fields), and as a cross-check. Every gold string is **cross-validated against
the target PDF's text layer** before it becomes a test (§16.5); strings not
found are not silently dropped — they go to the review queue. This makes the
same gold usable for venue-format PDFs of the same paper (ACL Anthology, PMLR,
NeurIPS proceedings): tests are layout-independent strings/relations, and
page/column/bbox facts are recomputed per PDF from where the strings are found.

LaTeXML class names relied on: `ltx_document`, `ltx_title_document`,
`ltx_authors`/`ltx_personname`/`ltx_contact`, `ltx_abstract`,
`ltx_section|subsection|subsubsection|paragraph|appendix` with
`ltx_title_*` and `ltx_tag`, `ltx_para`/`ltx_p`, `ltx_itemize|enumerate`/`ltx_item`,
`ltx_figure`, `ltx_table`, `ltx_caption`, `ltx_tabular` (`ltx_tr`, `ltx_td`,
`ltx_th`, `rowspan`/`colspan`), `ltx_note ltx_role_footnote`
(`ltx_note_mark`, `ltx_note_content`), `ltx_equation`/`ltx_equationgroup`/
`ltx_eqn_table` with `ltx_tag_equation`, `ltx_Math[alttext]`,
`ltx_bibliography`/`ltx_biblist`/`ltx_bibitem[id]`/`ltx_tag_bibitem`/`ltx_bibblock`,
`ltx_cite` containing `a.ltx_ref[href="#bib.bibN"]`, `ltx_ref` (cross refs),
`ltx_ERROR` (conversion failure marker).

### §16.3 `gold.json` (`bench/schema.py: GoldDoc`)
```python
GoldDoc: paper_id; arxiv_id; html_source_url; title; authors:[{name, emails:[str]}]
  elements: list[GoldElement]   # document order
  tables: list[GoldTable]; figures: list[GoldFigure]; footnotes: list[GoldFootnote]
  equations: list[GoldEquation]; references: list[GoldReference]; citations: list[GoldCitation]
  urls: list[str]; conversion_errors:int
GoldElement: id; kind: "heading"|"paragraph"|"list_item"|"abstract"|"caption";
  section_path: list[str] (titles from root); level:int|None; number:str|None
  text: str        # plain text; math replaced by U+FFFC, cites by U+FFFB + rendered cite text + U+FFFB,
                   # footnote marks removed
  fragments: list[str]   # maximal runs of ≥ 5 words containing no math/cite/ref/footnote mark
  in_appendix: bool
GoldTable: id; label ("Table 2"); caption; n_rows; n_cols; header_rows;
  cells:[{r,c,rs,cs,text,has_math:bool,is_header:bool}]; in_appendix; nested:bool
GoldFigure: id; label; caption; in_appendix
GoldFootnote: id; mark; text; context_before: str (≤ 8 words preceding the mark, math/cite-free) ; in: "body"|"author"|"table"
GoldEquation: id; number:str|None; latex:str
GoldReference: id ("bib.bib12"); index; label; raw; title:str|None; year:str|None;
  first_author_surname:str|None; fields_source: "bbl"|"html"|"none"
GoldCitation: id; context_before:str (≤ 8 words before the cite, same paragraph, math/cite-free);
  ref_ids:[gold reference ids]; element_id
```

### §16.4 Test records (`bench/schema.py: BenchTest`, one JSON per line)
Common: `id` (sha1 of `type` + canonical params, first 12 hex), `paper_id`,
`pdf_id`, `type`, `page` (0-based or null), `tags: list[str]`, `source:
"auto"|"manual"`, `verified: bool` (human-confirmed), `max_diffs:int=0`.
Types and params:

| type | params | passes when |
|---|---|---|
| `text_present` | `text` | `squash(text)` occurs in squash(flow text) (≤ max_diffs edits) |
| `text_absent` | `text` | not in flow text |
| `region_not_flow` | `bbox` | no flow block overlaps > 50% of bbox area (fallback for bbox-less predictions: n/a) |
| `order` | `before`, `after` | both present and first occurrence of `before` precedes `after` in flow text |
| `heading` | `title`, `level`, `number`, `parent_title` | a Section with lenient-equal title exists; sub-checks level/number/parent reported separately |
| `in_section` | `text`, `section_title` | block containing text has section (or ancestor) with that title |
| `table_shape` | `label`, `n_rows`, `n_cols` | table with label has that shape |
| `table_cell` | `label`, `cell`, optional `left`,`right`,`up`,`down`,`top_heading`,`left_heading` | cell with lenient-equal text exists and each given relation holds (olmOCR semantics; spans respected) |
| `footnote` | `marker`, `text_start`, `context_before` | a Footnote whose text starts with text_start (squash, first 40 chars) exists; not in flow; sub-check: a ref_site lies in the block containing context_before |
| `ref_count` | `n` | len(references) == n |
| `reference` | `index`, `title`, `year`, `first_author_surname` | some Reference raw contains title (squash); sub-checks: it is at `index`; parsed fields.title/year/first author equal (lenient) |
| `citation` | `context_before`, `ref_titles: list[str]` | a CitationMention starts within 60 chars after context_before in the same block and its resolved references' raw texts contain each title |
| `equation` | `number`, `latex` | Equation with that number exists; sub-score: normalized LaTeX token similarity (reported, not pass/fail) |
| `figure` | `label`, `caption_start`, `bbox` (nullable) | Figure with label on `page` whose caption starts with caption_start; sub-check IoU ≥ 0.7 when bbox given and `verified` |
| `url` | `url` | normalized URL in `links`/`resources` |
| `metadata_title` | `title` | lenient-equal |
| `metadata_authors` | `names: list[str]` | same names in order (lenient) |
| `metadata_email` | `email` | present exactly in some Author.email |

Tags: `two_column`, `single_column`, `cross_column`, `cross_page`,
`across_float`, `appendix`, `has_multispan`, `style:<acl|neurips|icml|ieee|acm|iclr|lncs>`,
`split:<dev|test>`.

### §16.5 Locating gold in a PDF and generating tests (`bench/locate.py`, `bench/testgen.py`)
Independent of the pipeline's layout code (uses only `pdf.extract` atoms +
`textnorm`). Per page build the squash-normalized text of each PyMuPDF source
block (lines grouped by `src_block`) with an index map to lines/bboxes.
`locate(fragment) -> Location(page, bbox, line_ids, column_guess) | None`:
exact squash match inside one source block; else split the fragment at a word
boundary into two parts (try each split point) matched at the END of one source
block and the START of another (a cross-block fragment). Ambiguous (multiple
matches) → take the first match after the previous located fragment in gold
order; still ambiguous → unlocated.
- Coverage = located fragments / all fragments. A (paper, pdf) pair is usable
  when coverage ≥ 0.85; else rejected in `bench/gold/STATUS.md`.
- Column guess: page two-column if ≥ 60% of body-width lines are narrower than
  55% of the text width; column = side of the page midline.
- Sampling (deterministic, seeded by paper_id): `text_present` ≤ 150/pdf
  stratified over pages; `order` ≤ 120/pdf from gold-consecutive located
  fragments, prioritising pairs tagged `cross_column`, `cross_page`,
  `across_float` (a figure/table/footnote/caption location lies geometrically
  between them), plus one pair per consecutive heading pair; `in_section` ≤ 40;
  all headings; all tables (`table_shape` + ≤ 12 `table_cell` per table, cells
  whose text is math-free, unique in the table and found among PDF words on the
  table's page; relations skipped when the neighbour has math); all footnotes;
  `ref_count` + `reference` for every reference whose title locates in the PDF;
  `citation` ≤ 60; all numbered equations; all figures; all urls; metadata.
- Furniture: lines in the top/bottom 8% recurring on ≥ 3 pages (digits → `#`)
  and the arXiv stamp → `region_not_flow` (+ `text_absent` when the string is
  ≥ 12 chars and does not occur in gold body text).
- Figure bbox proposals: union of image/drawing clusters nearest above the
  located caption; emitted with `verified=false` and an overlay PNG in
  `review/` until a human confirms/edits via overrides.
- `overrides.yaml`: `drop: [test ids]`, `edit: {id: {param: value}}`,
  `add: [full test records, source=manual]`, `verify: [ids]`,
  `figure_bboxes: {label: {page, bbox}}`. Applied last; ids are stable.

### §16.6 Scoring (`bench/predview.py`, `score.py`, `metrics.py`, `report.py`)
Input: a `Document` JSON (any system that can emit one — pipeline or baseline
adapter). `PredView` precomputes squash flow text with block offsets, section
ancestry, table grids, etc. Outputs `results.json`:
per-test `{id, type, passed, subchecks, detail}`; aggregates: pass rate by type,
by paper, by tag, by split; verified-only and all. Document-level metrics
(`metrics.py`) against `gold.json` + alignment:
- `text_sim`: word-level normalized Levenshtein similarity (rapidfuzz) between
  gold body text (elements in order, math/cite placeholders removed) and
  predicted flow text restricted to non-reference flow blocks, lenient-normalized.
- `order_tau`: 1 − normalized inversion count of located gold fragments' positions
  in the predicted flow text.
- `heading_f1` (title match), `heading_level_acc`.
- `table_cell_f1` (exact cell-text multiset per table), `table_adj_f1`
  (ICDAR-2013 adjacency relations: (cell text, neighbour text, direction)),
  averaged over tables.
- `footnote_recall`, `ref_count_err`, `ref_field_acc`, `cite_link_precision/recall`,
  `figure_iou_mean`, `figure_recall@0.5`, `equation_latex_sim`.
- Integrity (from Document.diagnostics): error count, share of unverified blocks,
  insight grounding rate. Cost: wall seconds, LLM calls, tokens (from PipelineInfo).
Report: `bench/reports/<run_id>/{results.json, summary.md}`; `report compare A B`
prints per-type/per-tag deltas and lists tests that flipped.

Target bars for v1 (aspirational, drive tuning; not CI gates):
`text_present` ≥ 99%, `order` ≥ 98% (≥ 95% on `cross_column`), `text_absent`/
`region_not_flow` ≥ 98%, headings ≥ 95%, `table_cell` ≥ 90%, footnotes ≥ 90%,
`ref_count` exact on ≥ 90% of papers, citation ≥ 90%, figure recall@0.5 ≥ 90%,
zero verification errors.

### §16.7 Baselines (`bench/baselines.py`)
Adapters producing a minimal `Document` (blocks in emitted order, tables parsed
from Markdown pipe tables, footnotes from `[^n]:`), so the same scorer applies:
`pymupdf_raw` (`page.get_text()` blocks in PyMuPDF order), `pymupdf4llm`
(`pymupdf4llm.to_markdown`), `vlm_markdown` (the image-only transcription
prompt from `scripts/probes/smoke.py`, per page, via the cached client — this is
the "model as-is" baseline of roadmap step (a)), and `paperparse_rules`
(`use_llm=False`).

### §16.8 Paper set and split
See `PKG-20261116-bench-acquire` for the manifest (18 core + reserves). Split:
`dev` (12 papers) is used for tuning; `test` (6 papers, one per style) is only
run for milestone reports. Tests carry `split:` tags.

## §17 Tuning loop and finetuning path

### §17.1 Loop (roadmap step c)
`paperparse-bench run --system paperparse --split dev --run-id X [--config cfg.yaml]`
→ parse (cached LLM) → score → report; `compare` against the previous run.
Knobs in order of expected value: order/role policies; page_layout variant
(prior on/off, overlay); DPI; think on/off per stage; table format; segmentation
thresholds. Each prompt change bumps its `VERSION`; reports record
`prompt_versions` + `config_hash` so every number is attributable.

### §17.2 Error analysis artifacts
The runner writes `bench/reports/<run_id>/<paper_id>/<pdf_id>/{document.json,
document.md, failures.md}`; `failures.md` lists failed tests with the nearest
predicted context.

### §17.3 Finetuning (roadmap step d — out of scope now)
The benchmark machinery doubles as a training-data factory:
`alignment.<pdf>.json` projects gold structure onto PDF blocks, giving
supervised targets in exactly the prompt formats of §7/§8 — (page image + block
list) → roles/order/cont; (table crop) → gold grid from `GoldTable`; (equation
crop) → gold LaTeX. A future `bench/export_sft.py` writes chat-format JSONL.
Scale by running acquire→gold→locate unattended over hundreds of arXiv papers
(“silver”, coverage-filtered, no human review); keep the 18 benchmark papers
(especially `test`) strictly held out. Finetune only if a stage plateaus below
its target bar after prompt/process tuning.

## §18 Future (must not be precluded)

1. **No-text-layer / scanned PDFs**: `OcrTextLayer` implementing
   `TextLayerProvider` (VLM or OCR-engine transcription producing words/lines
   with bboxes, `Provenance.source="ocr"`, `Page.text_layer="ocr"`); P1 then
   relaxes to "characters come from the OCR layer, double-read and
   cross-checked". Stage 1 already classifies pages (`none`/`suspect`); v1 emits
   `no_text_layer` and produces empty blocks for such pages.
2. **Inline math LaTeX** — *superseded by §35* (implemented differently:
   cached OCR-model proposals and a text-layer guard, stored in `InlineAnn.latex`).
   The v1 sketch, kept for the record: per page, send the image plus paragraphs with
   math runs replaced by placeholders `⟦M3:glyphs⟧`; the VLM returns only
   `{M3: latex}`; stored in `InlineAnn(kind="math").target`-like field
   (schema bump). Non-math text is still never retyped.
3. **Multi-page tables**, rotated (landscape) tables, nested tables.
4. **Text-layer sanity check by VLM** for `suspect` pages.

## §19 Worker conventions (apply to every package)

- Work in `~/dev/paperparse`. Python: `.venv/bin/python`. Tests:
  `.venv/bin/python -m pytest -q <paths>` (default `addopts` deselects markers
  `integration` and `network`).
- Markers: `integration` = needs the LLM server at localhost:9931; `network` =
  needs internet; `needs_paper` = needs `papers/attention.pdf` (auto-skip when
  absent; it is present on this machine). Unit tests must pass with the LLM
  server down and no network: use `FakeLLM` or the `ro` fixture cache.
- Type hints everywhere; pydantic v2 for serialized models, dataclasses for
  in-memory work objects; no new runtime dependencies beyond `pyproject.toml`
  without noting it in the report.
- Do not edit frozen contract files (§15.3) outside the package that owns them.
- Do not `git commit`; the orchestrator commits after review.
- Append a worker-log entry to `~/dev/handoffs/RUN-STATE.md` when done
  or blocked.
- Never paste raw logs into reports.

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
`~/dev/paperparse/docs/DESIGN.md`. **Precedence:** where §20–§31 conflict with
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
Rule captions (`page_layout.caption_policy`, PKG-128; default `adjudicate` since PKG-139
phase V, `protected` before and in the milestone configs): the caption
regex only says that a block's text begins with a float label. With `adjudicate` (role
policy `vlm` only), a rule `figure_caption` / `table_caption` at `protect_conf` whose
first-pass VLM role is a flow role and that no float lists as a caption is not settled by
the protection: the second pass asks once more (§22, caption adjudication), and a flow
answer wins in `apply` (the decision travels in the validated page result).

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
- **Caption adjudication** (`page_layout.caption_policy: adjudicate`, PKG-128; needs
  `second_pass.enabled` and `second_pass.role_check`) — targets: a rule `figure_caption` /
  `table_caption` at ≥ `protect_conf` whose first-pass VLM role is a flow role, not
  repaired, in no first-pass float's `caption_ids` (role policy `vlm` pages only).
  Grouped among themselves like the role-check targets (same grouping, margin, dpi) and
  asked after the page's role-check groups, under the same per-paper budget; the request
  is the role-check request plus one sentence (`CAPTION_QUESTION`: caption printed with
  the float, or running text that begins by mentioning one), version
  `second_pass/v1+caption` (`prompt_versions.second_pass_caption`); every other request
  keeps `second_pass/v1`. The answer is final: a flow role → that role (+ level, `cont`;
  the block leaves any float content); `figure_caption` / `table_caption` → the rule role
  stands; anything else (`other_role`), a failed / empty answer or a pass that is off
  (`no_answer`), or no call left (`budget`: per-paper cap or `max_regions_per_page`) →
  the rule role stands with `caption_unadjudicated` (info, per block). One
  `caption_adjudicated` (info) per page with targets: targets, to flow, kept,
  unadjudicated, answers equal to the first-pass role. A block adjudicated to a flow role
  is an ordinary VLM-decided flow block for `figures` / `tables` (no Figure, Table or
  caption-only float). The segmenter is unchanged: such a block may still span several
  paragraphs.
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
  - `Section.title` (prefixed by `number` when set) squash-equals the texts of its
    heading block chain `heading_block_ids` joined by a space (PKG-59: a heading wrapped
    onto several blocks); `heading_block_ids[0]` must equal `heading_block_id` (both
    absent for a section without heading) and every chain block must have role `heading`;
    for a run-in section (`title_span` set, §34) the chain is its one block (role
    `paragraph` / `list_item`) and number + title squash-equal `block.text[s:e]`;
  - `Footnote.text`: its squash form is a suffix of the squash form of the joined texts of
    its blocks, and the removed prefix is at most 8 characters (the marker);
  - `Reference.raw` (PKG-86, checkpoint 5c): when `line_ids` is non-empty (every
    reference built by the references stage), all of: (a) every id is a line of the text
    layer; (b) every line belongs to a block listed in `block_ids`, and every block in
    `block_ids` owns at least one of the lines; (c) no id occurs twice in the reference,
    and no line id occurs in two references of the document; (d) `raw ==
    join_lines([text of each line, in line_ids order], lexicon).text` — equality, no
    squash. Each failed part is one problem of the reference's `derived_text_mismatch`.
    When `line_ids` is empty (documents not built by the stage): its squash form is
    contained in the squash form of the joined texts of its blocks. Rationale: a block's
    line order is not the printed order on a column-collapsed page; the invariant is
    derivability from the text layer. The one loosening (lines of a block used in another
    order) is counted, not hidden: `reference_line_order` (info; number of references
    whose lines, restricted to one of their blocks, are not in that block's `line_ids`
    order) and `reference_block_lines_unused` (warn; number of text-layer lines of blocks
    listed by references with `line_ids` that are in no `Reference.line_ids`), each at
    most once per document and only when the count is > 0;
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
  - **Image view (PKG-52, default since PKG-86, `references.split_view: image`)**:
    (1) the model decides entry membership and order and never transcribes — input line
    ids, output line ids (schema enum); all text of `Reference.raw` still comes from the
    text layer (`Reference.line_ids` records which lines, in joined order; I9 checks it,
    §23.4); (2) one call per page holding bibliography lines: the page image plus that
    page's bibliography lines, no line windows; (3) the stage produces one ordered line
    sequence and the start indices in it, stored in `ctx.scratch["references.lines"]` and
    returned by `reference_lines(ctx)`, so `build_references`,
    `citations.reference_lines_by_ref` and `reference_at` keep working on consecutive
    runs; (4) deterministic checks decide only facts (every id used once; printed numeric
    labels consecutive; an entry has letters) with one re-ask per page; no rule assigns a
    line to a column or entry by position, indentation or punctuation; the rule path
    (today's order and rule starts) is the fallback per page. `split_view: text` is the
    pre-PKG-86 behaviour.
  - **Invariant I-e (PKG-106, `references.split_empty_retry`, default true since PKG-106,
    item 19 (c))**: a first answer that has a usable shape and holds I-p but lists no entry
    for a page with bibliography rows contradicts the page-layout reading of the same
    model (which called those lines bibliography). The page joins the re-ask set as `I-e`
    (same one re-ask, sentence `RETRY_SENTENCES["I-e"]`, `SPLIT_IMAGE_VERSION` unchanged:
    only a new request is added). The second answer is the page's answer if it holds I-p,
    whatever it says; otherwise the first stays. Info diagnostic `reference_split_empty`
    (`second answer: <n> entries` / `no entry` / `not usable`). `false` = pre-PKG-106.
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
equations:    min_validation 0.6, retry true, number_anchor line_end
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

# paperparse — Architect decisions of 2026-11-16 (§32)

Status: binding. The user delegated decision authority to the architect ("have the
architect figure it out; harness the vlm as much as possible"). `PKG-20261116-30-config-
vlm-first` appends this file verbatim to `~/dev/paperparse/docs/DESIGN.md` after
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
- **Truncated table answers (PKG-69, `tables.truncation_retry = double`):** an answer cut
  at `finish_reason=length` at its `max_tokens` is not an answer, and at temperature 0
  the same request is cut at the same place; the remedy is a larger budget, which only
  the affected page pays for. The client raises `LLMTruncated` (an `LLMBadOutput`; a cut
  before `max_tokens` stays `LLMContextOverflow`). First view: when attempt 0 was
  truncated, attempt 1 is the same messages and schema with `max_tokens` = 2 ×
  `MAX_TOKENS` (16 000); any other failure retries the identical request as before. Second
  view: a truncated call gets one further call (`attempt` 1, 2 × `ONE_MAX_TOKENS` =
  12 000); other failures are not retried. Factor 2, once; attempt-0 requests and the
  prefetch plan are unchanged. Each escalated call emits `tables_truncation_retry` (info:
  view, stage, budgets, `ok` / `failed`). `same` = the previous behaviour (identical first-
  view retry, no second-view retry).
- **Answer encoding (PKG-70, re-specified by PKG-73; `tables.output`, default `cells`):**
  `cells` is the per-cell object format of §23.2 step 1 (prompt `tables/v2`). `grid`
  (prompt `tables/v3+grid`, both views) asks for `{"label", "n_cols", "rows": [[str, …], …],
  "header_rows"}`: the width `n_cols` (stub column included, counted where the table is
  widest) is declared before the rows; every row has exactly `n_cols` entries; an empty
  position is `""` and is written also at the start and end of a row; a spanning cell is
  written once at its top-left with `"<<"` in the further positions of its row and `"^^"`
  in the positions below; a group title across the table is such a cell. The grammar does
  not force the row length. `structure_from_grid` derives n_rows and spans (row-major; a
  cell takes the run of `"<<"` to its right and the following rows whose positions under it
  are markers; an unconsumed marker is an empty position, info `table_grid_orphan_markers`).
  Width: when all rows have one length it is that length (a differing declared `n_cols`:
  info `table_grid_ncols_mismatch`); otherwise max(declared, longest row), and shorter rows
  are short rows (`short_rows`). An answer with short rows (first view: in any table;
  second view: its table, also after an escalated call) is asked once more (`attempt` 2,
  same stage / schema / budget / version): the original messages, the model's answer as
  compact JSON in an assistant turn, and a user turn naming each short row by number and
  entry count. The answer with fewer short rows is kept (tie, failure, cut or unparsable
  re-ask: the first); info `table_grid_width_retry`. A short row that survives is padded on
  the right (info `table_grid_ragged`), never realigned by geometry (P11). The prefetch plans
  second views from the attempt-0 answers. Measured and rejected (TUNING ledger
  `q70-tables-grid`, `q73-grid-width`): ≈ 4× fewer completion tokens, no invalid grids,
  ragged tables 30 → 2 and fold B table_cell +2.7, but table_shape −1.6 on both folds and
  fold A overall −0.07 (mostly vertical neighbours on clean pages).
- **Invalid-grid re-ask (PKG-48 behaviour T, `tables.invalid_requery`, default true since
  PKG-105;
  output `cells` only):** a first-view table object that `validate_table` rejects (spans
  collide, cell out of range) and whose `caption_id` names a `table_caption` block of the
  page that no valid table of the same answer names gets one single-table request: the
  second-view request (crop of the rough box of the region listing the caption, else the
  page at `tables.verify_page_dpi`; label from `caption_kind`, else the object's label;
  caption start) built in the grid encoding (`tables/v3+grid`, `attempt` 0, PKG-73's width
  re-ask included). The grid encoding cannot state a collision. A parsed answer becomes the
  table of that caption with the flag `requeried` and gets the normal cells second view
  (`_check`); a failed, cut or unparsable re-ask leaves the object dropped. No geometry
  (P11). Info `table_requery`; `prompt_versions.tables_requery`. One re-ask per caption;
  objects without a usable caption id are not re-asked. Measured (TUNING ledger
  `q48-table-requery`): 3 / 3 invalid tables of fold A recovered, table_cell +1.77, 0 p→f;
  rejected on G (needs +2.0); inactive on fold B. Accepted by PKG-105 under protocol item 19 (c)
  (guard on a validator-rejected answer, proofs Z1–Z7; TUNING ledger `q105-requery`): same
  3 / 3 recoveries, 25 f→p / 0 p→f, non-fired documents unchanged except configuration
  records; default true since.
- **Row-mapping prompt variant (PKG-49, `tables.prompt_variant`, default `v1`; output
  `cells` only):** `rows` adds to the cells rules of both views: every printed text row is
  one grid row, header lines included (rule 5's wrapped cell is a body-cell rule); a
  heading over several columns is one spanning cell with the headings under it in the
  next row; printed rows are not merged, split or dropped; a group title is its own row,
  one cell at `c` 0 with `cs = n_cols`; count the printed rows and check `n_rows`. Version
  `tables/v2+rows`. Schemas, parsers, grounding and the consistency check are unchanged; the
  grid prompts and the PKG-48 grid re-ask are not affected. Measured (TUNING ledger
  `q49-tables-rows`): fold B +0.8 table_cell (group titles), fold A −2.5 table_cell (header
  row-span collisions → invalid grids; group titles widened where the gold is narrow);
  rejected.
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

# paperparse — Architect decisions of 2026-11-17 (protocol v2)

Status: binding from PKG-20261117-57 on (source: `handoffs/packages/QUALITY-ROADMAP-v2-20261117.md`
§4). **Milestone cadence pending user confirmation** (item 3 below); the other amendments are
effective unless vetoed. Where this section conflicts with §27.1 or §28.2–§28.5, it wins.

## §33 Protocol v2

### §33.1 Fourth tier `dev2` (amends §27.1)

| Tier | Split | Papers | What the runner writes | Used for |
|---|---|---|---|---|
| dev2 (fold B) | `dev2` | ≈ 12 fresh arXiv papers from layouts and fields under-represented in dev (`bench/dev2-selection.md`) | everything, exactly as `dev` | iteration, transfer check |

`dev2` is **open**: documents, failures and per-test results may be read for failure analysis,
like `dev` (fold A). Gold lives in `bench/gold/` and is built with the same unattended pipeline
(no spot fixes, no overrides). Papers are chosen from source properties only and are never
replaced because of a parse result. `test` and `gen` stay blind (aggregates only, read only at
milestones). `dev2` content is benchmark content for §28.7–8 (`tests/test_no_paper_specific.py`).

### §33.2 Acceptance (amends §28.2; roadmap v2 §4 item 4)

One behaviour = one config key = one run per fold (run ids `<name>` on fold A and `<name>-b` on
fold B, same config file, `--cache-mode rw`, same `llm.max_concurrency` as the baseline pair);
`paperparse-bench compare` per fold against the current best pair.

- **G (gain):** on at least one fold the target type or tag gains ≥ 2.0 pp or overall gains
  ≥ 0.5 pp.
- **N (no harm):** on each fold overall does not drop and no type with ≥ 50 tests drops by more
  than 1.0 pp.
- **T (transfer):** on the other fold the target type's delta is ≥ ¼ of its delta on the gaining
  fold; waived (`T untested`) when the other fold has < 20 tests of the type.
- G + N + T → **accepted** (default flipped, `tests/test_config.py` pins updated, ledger row).
  G + N without T → **fold-only** (default not flipped, code stays behind its key, ledger row,
  architect review). Otherwise **rejected**.

### §33.3 Simplification rule (new; roadmap v2 §4 item 5)

A change declared in its package as a simplification (it removes a rule override or an LLM call)
is accepted when, on each fold, overall drops by ≤ 0.1 pp and no type with ≥ 50 tests drops by
more than 1.0 pp.

### §33.4 Milestone cadence (amends §28.3; roadmap v2 §4 item 7) — pending user confirmation

Milestones at a package boundary once ≥ 3 changes have been accepted since the last milestone
(5 if the user does not confirm this amendment). Never more often.

### §33.5 Gap rule at a milestone (amends §28.4–§28.5; roadmap v2 §4 item 8)

In addition to the §28.5 `overfit` flag: for each type with ≥ 50 tests on a blind split, if
(dev − blind) grew by more than 2.0 pp since the previous milestone on either blind split, or the
blind rate of a type targeted by the batch fell by more than 1.0 pp, the type is `gap-widened`.
The batch's accepted changes targeting that type are reviewed and reverted unless their generic
rationale holds and their fold-B transfer was positive. Reverts are ledger rows. Decisions use
aggregates and fold A/B evidence only.

## §34 Run-in heads and the heading policy (PKG-58)

Two keys, each behind its own code path; with both at their old values request bodies,
the effective prompt version and documents are byte-identical to before (FakeLLM
assertion, `tests/test_runin.py`; config hash aside).

**`page_layout.runin` (behaviour 1).** The prompt (effective version `…+runin`) lets the
VLM flag a block that begins with a run-in head (`"runin": true` per block; a `"runin"`
id list in `split` output; `level` allowed with it). The VLM decides *whether*; the text
layer decides *what*: the title is the block's **leading style run** (`layout/runin.py`) —
spans in reading order from the first text span up to the first text span whose
(font without subset prefix, bold, italic) differs; math / super- / subscript and
whitespace-only spans never end it; the run may cross a line break. A run that is the
whole block counts only when the block is one visual line (its lines on one baseline,
`layout.row_baseline_tol`), otherwise `runin_no_style_boundary` (info). The span drops
surrounding whitespace and one trailing `.` / `:` → `Block.runin_span`. The flag is
honoured on final roles `paragraph` / `list_item`; on a `heading` whose run ends inside
the block the block becomes `paragraph` (`role_source` vlm, `role_alt` heading,
`runin_heading_split`); on other roles it is dropped (`runin_wrong_role`). The second
pass keeps the flag only when a changed role is `paragraph` / `list_item`.
Flow: such a block opens a `Section` (`heading_block_ids = [block]`, `title_span`), stays
in the flow with its full text as the first block of the section, and continues no
earlier block. Number / title: `split_heading`, plus an enumerator closed by `)` (`1)`,
`a)`, `A)`). Level: outline match; VLM level; depth of a dotted number (≥ 2); level of the
nearest enclosing own-line-heading section + 1; clamped to 2…4 (`runin_section` info
names the source). Markdown prints no heading line for it (anchor only).

**`page_layout.runin_extent` (PKG-67; default `vlm` since amendment 8d, accepted).** `style` = the leading style run
above. `vlm` = where the title ends is asked in its own request (stage `runin_head`,
prompt `runin_head/v1`, `llm/prompts/runin_head.py`): one call per page that holds a
block reaching the title-span step (flag honoured, block not missing, role
`paragraph` / `list_item` / `heading`), with the page image `page_layout` used and one row
per such block (its short id, its first 240 characters cut back to white space). The
answer `{"heads":[{"id","head"}]}` gives the head as printed. `layout/runin.ground_head`
accepts it only as a prefix of the block's text-layer text (squash comparison, trailing
white space and `. : ; , - – —` ignored; the span then extends over those characters as
printed and gets the style run's edge treatment, so trailing white space and one closing
`.` / `:` are excluded — one title convention for both extents, amendment 8d) and uses the
span exactly where the style run would be used. Empty / missing / ungrounded head → the style run
(`runin_head_empty` / `_missing` / `_ungrounded`, info); a failed request → the style run
for the whole page (`runin_head_failed`, info; no retry). The VLM string is never stored;
the `page_layout` prompt, schema and version are not touched. With `style` no request is
built and request bodies, cache keys and documents are byte-identical (config hash
aside).

**`page_layout.heading_policy` (behaviour 2, simplification).** `protected` (default)
keeps `heading` in the P7 protected roles; `vlm` makes a rule heading a guess like any
other rule role (shown in the block line as before; the VLM role wins under
`role_policy: vlm`; no longer excluded from second-pass role targets). Prompt and
request bodies unchanged; fallback pages keep the rule roles; the float-content gates of
`figures` / `tables` are unchanged.

# paperparse — Defaults added on 2026-11-22 (§35–§36)

## §35 Inline math LaTeX from proposals (stage `inline_math`, PKG-116; default on since PKG-127)

**Stage and position.** `stages/inline_math.py`, after `insights` and directly before
`verify` (`pipeline.STAGES`), so no LLM stage reads its output. Config `inline_math`
(`config.py` `InlineMathConfig`): `source: off | proposal` (default `proposal`),
`proposal_model` (default `chandra-2`; `config.py` is the only place in `paperparse` that
names a proposal model), `proposal_dir` (default `cache/proposals`, relative to the working
directory), `context_tokens` (K, default 2). `source: off` = no-op, no diagnostic.

**Proposals on disk.** `<proposal_dir>/<pdf sha256>/<proposal_model>/pNNNN.json`
(`model`, `revision`, `page`, `elements[{cat, text}]`) and `manifest.json` (`model`,
`display_name`, `source`, `revision`, `license_name`, `license_url`, `license_sha256`).
They are written beforehand by a pre-pass outside the pipeline (the OCR model's page
transcripts, converted by `python -m paperparse_ext.proposer.convert`); the pipeline never
calls an OCR model. A record whose `model` or `revision` differs from the manifest's counts
as missing. Since `proposal_dir` is cwd-relative and not part of the document, the same
config hash gives documents with or without overlays depending on that directory.

**Guard** (`inline_overlay.py`, `inline_skeleton.py`). Each inline math item of a
proposal is anchored on our blocks by K word-bearing text-layer tokens on each side
(PKG-118 D1′–D3′; not anchored → `context`, two blocks → `cross_block`); the LaTeX is then
compared with the text-layer range: same letters, digits and table signs (skeleton, D4′ with
the 10a-1 variants), and the strict rules S0–S5 of amendment 10b (shape, charset, a closed
command allowlist, numbers, negation strokes, order where linear). Two accepted items that
overlap in one block both become `overlap` (D4). Reject classes, as counted:
`context`, `cross_block`, `empty`, `brackets`, `unverifiable`, `shape`, `skeleton`, `ops`,
`charset`, `command`, `number`, `negation`, `order`, `overlap`, `ann_conflict` (a range that
partly overlaps or contains a `cite` / `link` / `footnote_ref` / `xref` annotation; lying
inside one is allowed). Later residual cases were closed reject-only (C1–C5 PKG-125,
C6–C8 PKG-125b, C9–C11 PKG-125c, C12–C14 PKG-125d), each reporting an existing class; the
guard files are frozen by a lock file between such packages (`strict5.lock`). The renderer
reads the guard's S0 predicate `inline_skeleton.shape_fails` itself (plus a brace check), so
it never prints a string between `$` that S0 refuses. Limits and the current list:
BENCHMARK-v1 §17.

**Output.** An accepted item sets `InlineAnn.latex` on the `math` annotation with the same
range, or adds one; **`Block.text` and every other field never change**.
`pipeline.inline_math` (`InlineMathInfo`: the manifest fields + `n_latex`) is set iff ≥ 1
string was accepted. Diagnostics: `inline_math_no_proposal` (info; one document-level
diagnostic when there is no proposal directory or no page record at all, otherwise one per
page without a readable record), `inline_math_no_manifest` (warn; nothing accepted),
`inline_math_overlay` (info; items, accepted and every reject class),
`inline_math_already_applied` (info; the document already carries inline LaTeX or
`pipeline.inline_math`, nothing else changes — re-application, e.g. by
`paperparse_ext.proposer.apply`, is a no-op).

**Renderer** (`render_md.py`). Only when `pipeline.inline_math` names the model and
licence (`model.inline_math_attributed`), a `math` annotation with `latex` whose string is
renderable is printed as `$latex$` instead of its text-layer glyphs, in the text of flow
blocks printed as text (paragraph, list item, abstract, …; strings on other blocks are stored
and checked but not printed, BENCHMARK-v1 §17); the Markdown then ends with one credit line (`INLINE_MATH_CREDIT`: model, source @
revision, licence) iff at least one `$…$` span was written.

**Verify** (`verify.py`). Every annotation with `latex` must be a `math` annotation in
bounds whose range passes the guard (`inline_latex_mismatch`, error), and a document with
such strings must name model and licence (`inline_math_unattributed`, error).

Result: BENCHMARK-v1 §17 (inline-math track, unscored; 0 flips on the scored types).

## §36 Table text without structure (renderer fallback, PKG-119 / PKG-124)

Invariant: no text-layer word vanishes silently from the Markdown. `render_md.py`
`_unclaimed_table_groups`: a `table_body` block with text-layer lines that no
`Table.body_block_ids` claims is printed verbatim (`raw_lines`) in one fence under
`<!-- table text without structure (page N) -->` (`UNCLAIMED_TABLE_COMMENT`); the grid is not
guessed. Not printed: a block a figure claims (`Figure.text_block_ids`; figure text stays
unprinted, PKG-124) and a block with an `order` (it is in the flow). Blocks are sorted by
(page, top, left, id) on the serialized (2-decimal) bbox; neighbours on one page with the
same `float_anchor` form one group and one fence, placed after the anchor's floats, else
after the remaining floats and before `## References`. Renderer only: `document.json` is unchanged.
