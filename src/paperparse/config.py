"""Pipeline configuration (DESIGN §14, §26, §32)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "LLMConfig", "PageLayoutConfig", "SecondPassConfig", "TablesConfig", "EquationsConfig",
    "ReferencesConfig", "CitationsConfig", "MetadataConfig", "LayoutConfig", "StagesConfig",
    "InsightsConfig", "InlineMathConfig", "Config",
]


# Every rendering resolution is validated to this range (dots per inch).
Dpi = Annotated[int, Field(ge=36, le=600)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMConfig(_Model):
    base_url: str = "http://localhost:9931"
    model_tag: str = "qwen3.8-27b-q4kxl"
    cache_dir: str = "cache/llm"
    cache_mode: Literal["rw", "ro", "refresh", "off"] = "rw"
    # Requests in flight per server (prefetch + serial replay, docs/CONCURRENCY.md).
    # A transport setting: excluded from config_hash(); recorded in run metadata.
    max_concurrency: int = Field(1, ge=1, le=256)
    # llama.cpp `cache_prompt` of the request body (reuse of the slot's KV cache). A
    # transport setting: excluded from config_hash() and from the cache key; False with
    # max_concurrency 1 is the repeatable condition (docs/CONCURRENCY.md).
    cache_prompt: bool = True
    # Backend (side-test, not a tuning knob). "llamacpp" = the local server at base_url;
    # "openrouter" = the hosted API (base URL fixed in llm/client.py), model `model`,
    # key read from the environment variable named by api_key_env at request time (never
    # stored, logged or cached). The cache key's model tag is "openrouter:<model>", so
    # answers never mix with local ones. context_size stands in for /props
    # (n_ctx_slot); budget_usd caps the summed `usage.cost` of one process (None = no cap).
    # Transport settings like max_concurrency: excluded from config_hash() (_UNHASHED_LLM).
    provider: Literal["llamacpp", "openrouter"] = "llamacpp"
    model: str | None = None
    api_key_env: str = "OPENROUTER_API_KEY"
    context_size: int | None = Field(None, ge=1)
    budget_usd: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _model_for_openrouter(self) -> "LLMConfig":
        if self.provider == "openrouter" and not self.model:
            raise ValueError("llm.model is required when llm.provider is 'openrouter'")
        return self

    def effective_model_tag(self) -> str:
        """The model tag of the cache key and of `pipeline.model_tag`."""
        return f"openrouter:{self.model}" if self.provider == "openrouter" else self.model_tag


# llm.* keys that do not enter config_hash(): transport / backend settings.
_UNHASHED_LLM = ("max_concurrency", "cache_prompt", "provider", "model", "api_key_env", "context_size",
                 "budget_usd")


class PageLayoutConfig(_Model):
    # Prompt variant (§7): "prior=role+order" | "prior=none" | "overlay=boxes".
    # Kept as str so the tuning loop can add variants without a contract change.
    variant: str = "prior=role+order"
    output: Literal["per_block", "split"] = "per_block"
    protect_conf: float = 0.9
    hybrid_conf: float = 0.6
    max_missing_frac: float = 0.2
    max_blocks_per_call: int = 120
    text_head_chars: int = 70
    text_tail_chars: int = 40
    # Answer budget per call: base + per_block * n_blocks (split output uses half
    # per block). Dense pages need ~20 tokens/block plus float id lists.
    max_tokens_base: int = 800
    max_tokens_per_block: int = 24
    # PKG-58 behaviour 1: the VLM may flag a block that begins with a run-in head
    # (`runin`); the title is the block's leading style run and opens a section.
    # Accepted (q58-runin / q58-runin-b): default true.
    runin: bool = True
    # PKG-58 behaviour 2: "protected" keeps `heading` in PROTECTED_ROLES (an outline-
    # matched rule heading at >= protect_conf overrides the VLM); "vlm" makes the rule
    # heading a guess like any other rule role.
    # Accepted as a simplification (q58-hpolicy / q58-hpolicy-b): default "vlm".
    heading_policy: Literal["protected", "vlm"] = "vlm"
    # PKG-67: where an honoured run-in title ends. "style" = the leading style run
    # (PKG-58); "vlm" = one `runin_head` request per page with honoured flags asks for the
    # head as printed, grounded as a prefix of the block's text-layer text; the style run
    # stays the fallback. Effective only with `runin: true`.
    runin_extent: Literal["style", "vlm"] = "vlm"
    # PKG-128: a rule `figure_caption` / `table_caption` at >= protect_conf states that the
    # block's text begins with a float label, not that the block is a caption. "protected"
    # keeps it protected (P7) as before; "adjudicate" treats it as a proposal: where the
    # first-pass VLM role is a flow role and no VLM float lists the block as a caption, the
    # second pass asks once more on a crop (layout.second_pass.caption_check) and that answer
    # is final. Only under role_policy "vlm", and only with second_pass.enabled and
    # second_pass.role_check on (otherwise the targets stay unadjudicated, reason no_answer).
    # Default "adjudicate" since PKG-139 phase V (PKG-128's re-verdict on the restated runs:
    # accepted, item 19 (a)); the milestone configs keep "protected".
    caption_policy: Literal["protected", "adjudicate"] = "adjudicate"


class SecondPassConfig(_Model):
    """Targeted second VLM pass on crops (addendum §22)."""
    enabled: bool = True
    order_check: bool = True
    role_check: bool = True
    disagree_conf: float = 0.6
    dpi: Dpi = 200
    crop_margin_frac: float = 0.15
    max_regions_per_page: int = 2
    max_calls_per_paper: int = 30


class TablesConfig(_Model):
    """VLM table transcription (addendum §23, §32)."""
    page_dpi: Dpi = 200
    max_cell_lines: int = 4
    consistency_check: bool = True
    agree_frac: float = 0.95
    verify_page_dpi: Dpi = 250
    crop_margin_frac: float = 0.08
    crop_dpi: Dpi = 250
    body_word_frac: float = 0.6
    # PKG-69: an answer cut at its max_tokens (LLMTruncated). "same" = the first view
    # repeats the identical request, the second view gives up; "double" = one retry with
    # twice the answer budget (first and second view)
    truncation_retry: Literal["same", "double"] = "double"  # accepted: q69-trunc-retry
    # PKG-70: answer encoding of both views. "cells" = one object {r, c, rs, cs, text} per
    # cell plus declared n_rows / n_cols (prompt tables/v2); "grid" = rows of strings, a
    # span written once with "<<" / "^^" in the positions it covers; counts and spans are
    # derived from the rows (prompt tables/v2+grid)
    output: Literal["cells", "grid"] = "cells"
    # PKG-48 behaviour T: with output "cells", a first-view table object that is not a
    # valid grid but names a table caption of the page no valid table of the answer names
    # is asked once more on its own in the grid encoding (prompt tables/v3+grid), which
    # cannot state a span collision; the recovered table gets the normal cells second view
    invalid_requery: bool = True  # accepted: q105-requery (PKG-105, item 19 (c))
    # PKG-49: wording of the cells-encoding prompts (both views). "v1" = tables/v2 byte for
    # byte; "rows" = plus rules on how printed rows map to grid rows (every printed text row
    # is one grid row, header lines included; a group title is one full-width cell; count
    # the printed rows before answering), version tables/v2+rows. No effect with output
    # "grid" (its rules are unchanged) nor on the grid re-ask of invalid_requery
    prompt_variant: Literal["v1", "rows"] = "v1"


class EquationsConfig(_Model):
    min_validation: float = 0.6
    retry: bool = True
    # PKG-60 behaviour 0 (accepted: "line_end"): where the deterministic number lookup is
    # anchored. "text_end" = end of the group's joined glyph text; "line_end" = end of a
    # text-layer line of the display (the last line that ends with a number).
    number_anchor: Literal["text_end", "line_end"] = "line_end"
    # PKG-66: a one-page display whose text layer ends >= 2 lines with a number token is
    # read row by row by the VLM; each number it reports that equals one of those tokens
    # becomes its own Equation (one per numbered row). false = one Equation per display
    # (pre-PKG-66). Accepted: q66-eq-rows (equation A +1.1, B +5.1).
    number_rows: bool = True


class ReferencesConfig(_Model):
    llm_split: bool = True
    split_lines_per_call: int = 120
    # PKG-52: "text" = the text-only start-id split over the given line order; "image" =
    # one call per bibliography page with the page image, entries returned as ordered
    # lists of line ids (DESIGN §24); default "image" since PKG-86 (I9 by line provenance)
    split_view: Literal["text", "image"] = "image"
    split_retry_dpi: Dpi = 200  # image view: dpi of the one re-ask of a page
    # PKG-106 invariant I-e: a page whose first image-split answer is usable, holds I-p and
    # lists no entry is re-asked once (the stage's one re-ask); a second answer that holds
    # I-p is taken whatever it says, otherwise the first answer stays
    split_empty_retry: bool = True  # accepted: q106-split-empty (item 19 (c), 1 paper)
    batch_size: int = 10
    retry_ungrounded_frac: float = 0.3


class CitationsConfig(_Model):
    llm_resolve: bool = True
    max_resolve_calls: int = 2
    max_candidates: int = 40
    # points a link destination may lie left of a target line/block's left edge and
    # still count as being in its column (anchors sit at or just left of the column)
    column_tol: float = 10.0
    # PKG-44: adjacent mentions of one block separated only by whitespace, ',' and ';'
    # form one mention (one citation group = the unit an author wrote, DESIGN §10.2)
    group_mentions: bool = True  # accepted: q44-groups (+1.2 dev, citation +15.5)
    # PKG-44: "document" = no numeric marker is used when any cited number exceeds the
    # reference count; "marker" = validity is decided per marker
    numeric_gate: Literal["document", "marker"] = "marker"  # accepted: q44-markers
    # PKG-82 R: a range of reference numbers cites every number in it. A bracket range
    # whose link mentions cover only some numbers ([11–13] linked on 11 and 13) becomes
    # one mention of every number, mapped by printed label; [6]–[8] joins likewise
    numeric_ranges: bool = True  # accepted: q82-cite-ranges (fold B citation +6.9)
    # PKG-82 L: [7, Theorem 5] / [3, p. 14] — a numeric bracket whose numbers are followed
    # by a pinpoint (a named part and its number) is a numeric marker of those numbers
    numeric_locator: bool = True  # accepted: q82-cite-locator (fold B citation +2.1)
    # PKG-137 G: a link mention whose text is digits only and that is directly enclosed by
    # `[` and `]` takes the two brackets into its span, so `[18], [19]` groups and
    # `[1]–[3]` joins by the existing separator rules. Default true since PKG-137 G phase A
    # (accepted, item 19 (a)); the milestone configs keep false
    link_bracket_span: bool = True


class SectionsConfig(_Model):
    # PKG-93: "printed" = a heading without a structural number whose text starts with a
    # printed label ("A." or "Appendix X", followed by a title) stores that label as
    # `Section.number` and the rest as `title`; level, kind and parent keep today's value
    # (the label is a fact of the text layer, the structure is not derived from it).
    # "legacy" = the pre-PKG-93 documents byte for byte.
    number_label: Literal["legacy", "printed"] = "printed"  # accepted: q93-label-printed
    # (fold B heading `number` 62.9 -> 98.2 %, fold A 99.0 -> 99.2 %, 0 pass flips)


class MetadataConfig(_Model):
    use_image: bool = True
    # PKG-101 M: grounding of a returned author name. "text" = in the author block text;
    # "script" = first in the block text with superscript characters blanked (marks are a
    # fact of the text layer), then in the block text with superscripts cut from the edges
    name_marks: Literal["text", "script"] = "script"  # accepted: q101-marks
    # PKG-101 R: an author answer cut at its max_tokens (LLMTruncated). "off" = no authors;
    # "double" = one re-ask of the same request with twice the answer budget (attempt 1)
    truncation_retry: Literal["off", "double"] = "double"  # accepted: q101-trunc (item 19 (c))


# Confidence of a non-deterministic rule role: capped at 0.6 (DESIGN §20 P7).
PriorConf = Annotated[float, Field(ge=0.0, le=0.6)]


class LayoutConfig(_Model):
    """Knobs of the rule layers (zones/columns, segmentation, rule roles; DESIGN §26, §30).

    Lengths in "em" / "x size" are multiples of the font size involved; "frac" values
    are shares of the stated reference length.  Defaults are generic, not per paper.
    """

    # --- zones and columns (layout/columns.py) ---
    horizontal_min_dx: float = 0.98    # a line is horizontal when its x direction is >= this ...
    horizontal_max_dy: float = 0.05    # ... and |y direction| < this
    default_body_size: float = 10.0    # body font size assumed when a document has no text
    min_gutter: float = 8.0            # pt; minimum width of a column gutter
    gutter_lo: float = 0.25            # gutter centre lies above this share of the text width ...
    gutter_hi: float = 0.75            # ... and below this share
    min_text_width_gutters: float = 4.0  # no gutter search when text is narrower than this x min_gutter
    span_cross: float = 6.0            # pt; an item spans a gutter when it crosses it by more than this
    min_side_lines: int = 3            # lines needed on each side of a gutter in a zone
    persist: float = 0.6               # gutter must stay free over >= this share of the zone height
    gutter_intrude: float = 1.0        # pt; overlap with a gutter edge that is not an intrusion
    vote_size_tol: float = 0.15        # gutter-voting lines: size within +-this share of the body size ...
    vote_min_chars: int = 25           # ... and at least this many non-blank chars
    hint_min_frac: float = 0.6         # images/drawings wider than this share of the text width span columns
    background_frac: float = 0.9       # an image covering >= this share of the page is a background
    valley_ratio: float = 0.5          # gutter coverage <= this share of the coverage beside it ...
    valley_min_drop: int = 2           # ... and at least this many lines fewer
    valley_tol_min: int = 2            # tolerant valley pass: coverage slack of at least this many lines ...
    valley_tol_frac: float = 0.1       # ... or this share of the voting lines
    margin_top: float = 0.08           # top furniture band: line bottom above this share of the page height
    margin_bottom: float = 0.92        # bottom furniture band: line top below this share of the page height
    margin_gap: float = 1.0            # x body size; white space separating margin furniture from the body
    edge_q: float = 0.9                # gutter edges: this quantile of the column edge positions
    edge_reach: float = 0.25           # share of the text width searched for column edges beside a valley
    bin: float = 0.5                   # pt; resolution of the gutter coverage histogram ...
    max_histogram_bins: int = 8192     # ... with at most this many bins (the bin width grows beyond)
    tail_gap: float = 0.6              # x size; max white space between a full-width band and its last line
    tail_align: float = 1.0            # em; that last line is left-aligned or centred with the band
    tail_row_tol: float = 0.3          # x size; lines this close in bottom y form the band's last row
    tail_above: float = 0.5            # x size; a continuation line may start this far above the band bottom
    tail_size_tol: float = 0.4         # pt; size difference allowed between a band and its continuation
    slab_gap: float = 1.0              # x body size; full-width white space that cuts a slab
    min_refine_lines: int = 8          # single-column pieces with fewer lines are not searched for gutters
    assign_min_overlap_frac: float = 0.5  # a box belongs to a column it overlaps by > min(span_cross, this x width)
    zone_absorb_tails: bool = True     # pull the short last line(s) of a full-width paragraph into its band
    zone_slab_refine: bool = True      # second gutter search in single-column slabs (one XY-cut level)
    # PKG-87: a size-agnostic gutter search proposes column regions inside single-column
    # pieces; "vlm" lets the model answer columns / across per region from the page image.
    # Default "vlm" since PKG-126 (with cont_interposed "outside"; was "off")
    column_check: Literal["off", "vlm"] = "vlm"

    # --- segmentation into blocks (layout/segments.py) ---
    gap_k: float = 0.3                 # break when baseline pitch > median pitch + gap_k x size
    size_jump: float = 0.4             # pt; dominant size change that breaks a block
    indent_em: float = 0.8             # first-line indent that marks a paragraph start
    max_indent_em: float = 4.0         # larger x jumps are geometry changes, not indents
    align_em: float = 0.5              # x positions closer than this count as aligned
    wide_gap_em: float = 1.5           # same-baseline fragments further apart than this are cells
    row_baseline_tol: float = 0.3      # x size; baselines this close form one row
    justified_max_clusters: int = 3    # edge-to-edge rows with <= this many clusters ...
    justified_max_gap_em: float = 4.0  # ... and gaps <= this are justified text, not cells
    justified_left_em: float = 2.5     # justified row starts within this of the column's left edge ...
    justified_right_em: float = 1.5    # ... and ends within this of its right edge
    bold_frac: float = 0.9             # a row is bold when >= this share of its chars are bold
    caption_em: float = 1.0            # a caption block's next row may not stick out further than this
    label_max_chars: int = 8           # a short first cell (<= this many chars) ...
    label_text_chars: int = 15         # ... followed by >= this many chars of text is a label + its text
    item_short_em: float = 2.0         # a line ending this far short of the next line's end can end a list item
    sup_marker_max_chars: int = 2      # a superscript of <= this many letters at a line start is a marker
    rule_between_tol: float = 1.0      # pt; vertical slack when looking for a rule line between two rows
    seg_hanging_indent: bool = True    # hanging-indent / label-aligned continuations stay in their block
    seg_label_merge: bool = True       # a short first cell + long second cell is one label + text row
    seg_eqnum_attach: bool = True      # a trailing equation-number cell stays with its equation
    seg_cell_lanes: bool = True        # wide-gap cells stack into lanes; justified rows stay text
    pitch_near: float = 1.0            # pt; font sizes this close share a line-pitch estimate
    default_pitch: float = 1.2         # x size; line pitch assumed when none was measured
    pitch_min: float = 0.8             # x size; measured pitches outside [pitch_min, pitch_max] ...
    pitch_max: float = 1.8             # ... are not normal leading
    pitch_min_samples: int = 2         # pitch estimates need at least this many samples

    # --- rule roles (layout/rules.py) ---
    number_band: float = 0.08          # page numbers: block centre in the top/bottom share of the page
    furn_band: float = 0.10            # running headers/footers: top/bottom share of the page
    furn_band_slack: float = 0.02      # share of the page a header/footer may extend past its band
    furn_max_lines: int = 2            # running headers/footers have at most this many lines
    footer_p0_band: float = 0.12       # first-page venue/copyright footers: bottom share of the page
    footer_p0_max_lines: int = 3       # ... with at most this many lines
    recur_min_pages: int = 3           # recurring text: on >= this many pages ...
    recur_min_frac: float = 0.4        # ... or on >= this share of the pages ...
    recur_abs_min_pages: int = 2       # ... and always on at least this many pages
    stamp_max_lines: int = 2           # an unrotated, column-less stamp has at most this many lines
    title_band: float = 0.45           # title: starts above this share of the first page
    title_size_delta: float = 0.5      # pt; title font at least this much larger than the body ...
    title_size_tol: float = 0.3        # pt; title lines within this of the largest size
    title_max_blocks: int = 3          # title spans at most this many blocks ...
    title_gap: float = 1.5             # x title size; ... separated by at most this much white space
    title_min_letters: int = 3         # title candidates have at least this many letters
    heading_size_delta: float = 0.5    # pt; heading font: bold, or size >= body + this
    heading_max_lines: int = 3         # headings have at most this many lines ...
    heading_max_chars: int = 120       # ... and at most this many chars
    toc_max_chars: int = 200           # a block longer than this is never a TOC heading
    upper_min_letters: int = 4         # all-caps text needs at least this many letters
    heading_min_letters: int = 2       # heading titles contain at least this many letters
    zone_tol: float = 2.0              # pt; slack when locating a block's zone and column
    edge_tol: float = 1.0              # pt; slack when testing whether text lies above/below a block
    author_max_frac: float = 0.5       # without abstract/heading/prose, authors end at this share of page 0
    p0_top_frac: float = 0.2           # first-page top share where initials ("J. Smith") are not headings
    bold_share: float = 0.9            # a block is bold when >= this share of its chars are bold
    body_size_tol: float = 0.3         # pt; a line is body-size when within this of the body size
    body_line_min_chars: int = 3       # body-size lines used as geometry context need this many chars
    footnote_size_delta: float = 0.5   # footnotes: font at least this much smaller than the body
    fn_marker_size_frac: float = 0.8   # a leading span smaller than this x line size is a marker
    fn_rule_max_frac: float = 0.45     # footnote separator: shorter than this share of the column width
    fn_rule_gap: float = 2.5           # x body size (+ fn_rule_slack); max gap from separator to block
    fn_rule_slack: float = 4.0         # pt; added to the separator gap
    fn_rule_min_overlap: float = 0.5   # share of the separator's length within the column of the block
    fn_score_marker_rule: float = 0.9  # footnote evidence: leading marker and separator above
    fn_score_marker: float = 0.8       # footnote evidence: leading marker only
    fn_score_rule: float = 0.65        # footnote evidence: separator only
    footnote_min_score: float = 0.65   # blocks with at least this evidence are footnotes
    fn_follow_gap: float = 2.0         # x body size; gap to a footnote above that continues it
    abstract_size_tol: float = 0.4     # pt; abstract blocks after an "Abstract" heading share a size
    prose_min_lines: int = 3           # prose paragraph: at least this many lines ...
    prose_min_avg_chars: int = 40      # ... averaging this many chars ...
    prose_size_tol: float = 0.6        # ... in body size within this
    equation_math_share: float = 0.5   # equation guess: math share of the block >= this ...
    equation_max_lines: int = 6        # ... and at most this many lines

    # confidences of rule roles; >= page_layout.protect_conf only for the deterministic
    # roles of DESIGN §20 P7, everything else is capped at 0.6
    c_protect: float = 0.95            # arXiv stamp, page number, caption, TOC-matched heading
    c_recur: float = 0.9               # header/footer found by cross-page recurrence
    c_footer_p0: PriorConf = 0.6       # first-page venue/copyright footer
    c_numbered: PriorConf = 0.6        # numbered heading
    c_known: PriorConf = 0.6           # heading with a common section title
    c_title: PriorConf = 0.6           # title
    c_author: PriorConf = 0.6          # author_info
    c_abstract: PriorConf = 0.6        # abstract
    c_ref: PriorConf = 0.6             # reference_entry
    c_footnote: PriorConf = 0.6        # footnote
    c_eq: PriorConf = 0.4              # equation (generic math-share guess)
    c_list: PriorConf = 0.6            # list_item
    c_para: PriorConf = 0.5            # paragraph (the default guess)


class StagesConfig(_Model):
    skip: list[str] = []


class InsightsConfig(_Model):
    # Off by default: with thinking on, max_tokens=6000 truncated on 3/3 runs
    # (attention.pdf, PKG-27), costing ~2 min/paper before the think-off retry.
    think: bool = False
    max_input_tokens: int = 45000


class InlineMathConfig(_Model):
    """PKG-116: LaTeX for inline math spans from cached OCR-model page transcripts
    (proposals), accepted only through the text-layer guard; `Block.text` never changes.

    "off" = the stage does nothing (documents and requests as before). "proposal" = read
    `<proposal_dir>/<pdf sha256>/<proposal_model>/pNNNN.json` and `manifest.json`; the
    pipeline never calls an OCR model. `context_tokens` = K, the word-bearing anchor
    tokens needed on each side of a span (PKG-118 D3'). `proposal_dir` is hashed like
    `llm.cache_dir`. Default "proposal" / "chandra-2" since PKG-127 (was "off" / None): a
    PDF without proposals under `proposal_dir` parses as before. This default is the only
    place in `paperparse` that names a proposal model; stage, renderer and verify take every
    name from the manifest."""
    source: Literal["off", "proposal"] = "proposal"
    proposal_dir: str = "cache/proposals"
    proposal_model: str | None = "chandra-2"
    context_tokens: int = Field(2, ge=1)

    @model_validator(mode="after")
    def _model_for_proposal(self) -> "InlineMathConfig":
        if self.source == "proposal" and not self.proposal_model:
            raise ValueError("inline_math.proposal_model is required when inline_math.source "
                             "is 'proposal'")
        return self


class Config(_Model):
    llm: LLMConfig = LLMConfig()
    use_llm: bool = True
    layout_dpi: Dpi = 144
    equation_dpi: Dpi = 200
    role_policy: Literal["rules", "vlm", "hybrid"] = "vlm"
    order_policy: Literal["rules", "vlm", "hybrid"] = "vlm"
    # PKG-123 (amendment a): a block of role `other` that `order` places between the two
    # halves of a VLM continuation link (A -> B). "keep" = as ordered; "outside" = moved,
    # page-locally, out of the paragraph: behind its end when the paragraph closes on the
    # page, in front of it when it runs on to the next page (stage flow; roles, text and
    # links unchanged). Default "outside" since PKG-126 (with layout.column_check "vlm";
    # was "keep")
    cont_interposed: Literal["keep", "outside"] = "outside"
    page_layout: PageLayoutConfig = PageLayoutConfig()
    second_pass: SecondPassConfig = SecondPassConfig()
    tables: TablesConfig = TablesConfig()
    equations: EquationsConfig = EquationsConfig()
    references: ReferencesConfig = ReferencesConfig()
    citations: CitationsConfig = CitationsConfig()
    sections: SectionsConfig = SectionsConfig()
    metadata: MetadataConfig = MetadataConfig()
    layout: LayoutConfig = LayoutConfig()
    stages: StagesConfig = StagesConfig()
    insights: InsightsConfig = InsightsConfig()
    inline_math: InlineMathConfig = InlineMathConfig()
    strict: bool = False

    @classmethod
    def load(cls, path: str | Path | None) -> Config:
        """Defaults when `path` is None; otherwise the YAML file (an empty file = defaults)."""
        if path is None:
            return cls()
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data or {})

    def config_hash(self) -> str:
        """First 12 hex of sha256 over the canonical JSON of the full model dump,
        without the transport / backend settings in `_UNHASHED_LLM`."""
        dump = self.model_dump(mode="json")
        for k in _UNHASHED_LLM:
            dump["llm"].pop(k, None)
        payload = json.dumps(dump, sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
