"""Prompt for the insights stage (DESIGN §11.2, §20 P8).

One text-only call per paper. The input is the paper's reading flow with every entry
prefixed by its id (``[b:<block id>]`` for blocks, ``[t:<table id>]`` for tables). The
model writes short statements (the one place model-written text is allowed; they are
stored as ``llm_generated``) and backs each one with verbatim quotes, which are grounded
against the cited block or table afterwards.

The prompt is generic; the example is invented and contains nothing from a benchmark
paper (§28.8).
"""

from __future__ import annotations

__all__ = ["VERSION", "SYSTEM", "MAX_CONTRIBUTIONS", "MAX_RESULTS", "MAX_LIMITATIONS",
           "max_tokens", "build_messages", "schema"]

VERSION = "insights/v1"

MAX_CONTRIBUTIONS = 6
MAX_RESULTS = 10
MAX_LIMITATIONS = 5

max_tokens = 6000

SYSTEM = f"""\
You extract the key content of a scientific paper. You are extracting what the paper
itself says, not reviewing it: do not judge novelty or quality and do not add outside
knowledge.

The paper is given as its reading flow. Every paragraph starts with an id such as
[b:p004-b012]; a caption is marked "(caption)"; a table starts with an id such as
[t:tbl-02] followed by its rows as a pipe table; "## " lines are section headings.

Fill these fields:
- tldr: one sentence saying what the paper does and what it finds.
- problem: the problem or question the paper addresses.
- contributions: what the authors say they contribute (at most {MAX_CONTRIBUTIONS}).
- methods: the main methods or techniques used.
- results: the main quantitative or qualitative findings (at most {MAX_RESULTS}). For a
  quantitative result give metric, value, dataset and baseline when the paper states
  them; use null for anything not stated.
- limitations: limitations the paper itself states (at most {MAX_LIMITATIONS}; an empty
  list when it states none).
- datasets: names of datasets the paper uses, written exactly as in the paper.
- own_code_urls: URLs where the authors release their own code (not code of others);
  an empty list when there is none.

Evidence rules (every claim):
1. Every claim has at least one evidence item {{"id": ..., "quote": ...}}.
2. "id" is the id of the paragraph, caption or table the quote comes from, copied
   exactly as it appears in the text ("b:<block id>" or "t:<table id>", without
   brackets). Use only ids that appear in the text; never make up an id, for example
   from a label such as "Table 3". When table content appears as separate paragraphs,
   cite the paragraph that holds the quoted words.
3. "quote" is copied verbatim from that one paragraph or table: an exact contiguous span
   of at most 25 words, not a paraphrase. Never shorten a quote with "..." and never
   join text from separate places; to cite two places, give two evidence items. For a
   table, quote the cells of one row in order.
4. Every number in a result's statement or value must appear in its evidence quotes.
5. Prefer the abstract, introduction and conclusion as evidence for contributions; prefer
   the results or experiments sections and tables as evidence for results.
6. Keep statements short (one sentence each) and do not repeat the same claim.

Answer with one JSON object. Invented example of one result item:
{{"statement": "The proposed sampler reaches 91.3 accuracy on the toy benchmark, above
the uniform baseline.", "evidence": [{{"id": "b:p006-b003", "quote": "our sampler reaches
91.3 accuracy, compared to 87.0 for uniform sampling"}}], "metric": "accuracy",
"value": "91.3", "dataset": "toy benchmark", "baseline": "uniform sampling"}}"""


def build_messages(paper_text: str) -> list[dict]:
    """System prompt (static) and the rendered paper text."""
    user = ("Paper:\n\n" + paper_text
            + "\n\nExtract the paper's key content as specified, with verbatim evidence.")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]


def _evidence_schema() -> dict:
    return {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "quote"],
            "properties": {"id": {"type": "string"}, "quote": {"type": "string"}},
        },
    }


def _claim_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["statement", "evidence"],
        "properties": {"statement": {"type": "string"}, "evidence": _evidence_schema()},
    }


def _result_schema() -> dict:
    nullable = {"type": ["string", "null"]}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["statement", "evidence", "metric", "value", "dataset", "baseline"],
        "properties": {
            "statement": {"type": "string"},
            "evidence": _evidence_schema(),
            "metric": dict(nullable),
            "value": dict(nullable),
            "dataset": dict(nullable),
            "baseline": dict(nullable),
        },
    }


def _claims(max_items: int | None = None) -> dict:
    out: dict = {"type": "array", "items": _claim_schema()}
    if max_items is not None:
        out["maxItems"] = max_items
    return out


def schema() -> dict:
    """JSON schema of the answer (maxItems/minItems guide the server's grammar only)."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["tldr", "problem", "contributions", "methods", "results",
                     "limitations", "datasets", "own_code_urls"],
        "properties": {
            "tldr": _claim_schema(),
            "problem": _claim_schema(),
            "contributions": _claims(MAX_CONTRIBUTIONS),
            "methods": _claims(),
            "results": {"type": "array", "maxItems": MAX_RESULTS, "items": _result_schema()},
            "limitations": _claims(MAX_LIMITATIONS),
            "datasets": {"type": "array", "items": {"type": "string"}},
            "own_code_urls": {"type": "array", "items": {"type": "string"}},
        },
    }
