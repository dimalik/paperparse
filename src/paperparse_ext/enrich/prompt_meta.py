"""Prompt ``meta/v1``: the per-paper meta pass (keywords, facets, one-line summary) of PKG-177.

``render_meta_input(doc, max_chars)`` is the deterministic, bounded model input: one line per
block, ``[b:<block id>] <text>`` (whitespace collapsed; ``# `` before the title and ``## `` before a
heading mark the role and are not part of the text), in this order:

1. the title;
2. the abstract blocks (role ``abstract``; else the paragraphs under a heading "Abstract");
3. per section (a heading up to the next heading), except the conclusion chosen in 5 and the
   references: the heading and the section's paragraphs / list items until ``LEAD_CHARS`` (1 200)
   characters are used — whole blocks; the first block is always included, cut at a sentence end
   when longer than the budget;
4. every table and figure caption;
5. the last section whose heading contains "conclusion(s)", "discussion" or "summary", in full up to
   ``CONCLUSION_CHARS`` (4 000) characters (same block rule).

Equations, tables, figures, reference entries, footnotes and page furniture are left out. When the
text is longer than ``max_chars`` the section leads are dropped from the end backwards; title,
abstract and captions are never dropped while anything else remains (only if they alone exceed
``max_chars`` are the conclusion, then captions, then abstract lines dropped from the end and the
title cut), so the result is always ≤ ``max_chars``.

The prompt asks for exactly the writable parts of a ``paperparse-enrich/1`` record (meta pass:
``facts`` stays empty); ``SCHEMA_JSON`` constrains the answer (shape, maximum list lengths: 15
keywords, 8 items per meta list). ``to_record`` turns an answer into a record without repairing it:
an unknown key is kept (so ``schema.validate`` rejects it) and nothing is invented. Grounding is
not done here: ``enrich.store.put`` computes it.

``PROMPT_SHA256`` covers the prompt texts, the retry note, the schema, the request shape (non-thinking
mode, strict JSON schema, the sampling of a retry after a cut) and ``META_INPUT_FORMAT`` (bump it by
hand when ``render_meta_input`` or ``to_record`` changes what the model sees or what is stored), so a
record made under other rules is never reused.

Sampling: ``SAMPLING["greedy"]`` (temperature 0, the default) or ``SAMPLING["card"]`` (the model card's
non-thinking set: temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5), named in
``profile.params.sampling``. Greedy decoding is bounded by ``maxLength`` on every schema string; an
answer cut at ``max_tokens`` is asked once more with ``CUT_RETRY`` (temperature 0.7, top-p 0.8, top-k
20, no presence penalty) and seed + 1, recorded in the record.

Record run facts: ``profile.params.run`` (``RUN_KEY``) holds what one run, not the profile, decided —
backend, weights revision, vLLM version, ``ground_format``, the sampling of the stored answer. They are
left out of profile equality (``base_profile``) and checked separately by the runner.
"""

from __future__ import annotations

import hashlib
import json
import re

from .render import flow_blocks
from .schema import META_LISTS, PAPER_TYPES, SCHEMA

__all__ = ["PROMPT_VERSION", "META_INPUT_FORMAT", "SYSTEM", "USER_TEMPLATE", "SCHEMA_JSON", "PROMPT_SHA256",
           "RETRY_NOTE", "REQUEST_SHAPE", "SAMPLING", "CUT_RETRY", "RUN_KEY", "base_profile", "string_errors",
           "MAX_LEN",
           "DEFAULT_MAX_CHARS", "DEFAULT_MAX_TOKENS", "SEED", "TEMPERATURE", "LEAD_CHARS", "CONCLUSION_CHARS",
           "render_meta_input", "input_ids", "messages", "retry_messages", "profile", "to_record"]

PROMPT_VERSION = "meta/v1"
META_INPUT_FORMAT = 2  # 2: maxLength bounds, compact-JSON instruction, run facts in params.run
DEFAULT_MAX_CHARS = 24_000
# 1 500 (the package's value) cut 7 of 10 answers of the laptop check: a full answer is ≈ 1 500–1 600 tokens
# when the model indents its JSON (the grammar allows whitespace); answers stop when done, so a higher cap
# costs nothing but bounds a runaway answer.
DEFAULT_MAX_TOKENS = 4_096
SEED = 20261127
TEMPERATURE = 0.0
LEAD_CHARS = 1_200
CONCLUSION_CHARS = 4_000
MAX_KEYWORDS = 15
MAX_META_ITEMS = 8
MAX_RETRY_ERRORS = 20

_TEXT_ROLES = frozenset({"paragraph", "list_item"})
_CAPTION_ROLES = frozenset({"table_caption", "figure_caption"})
_ABSTRACT_HEAD = re.compile(r"^\s*abstract\s*$", re.I)
_REFS_HEAD = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?\s*)?(references|bibliography|works cited)\s*$", re.I)
_CONCL_HEAD = re.compile(r"\b(conclusions?|discussion|summary)\b", re.I)
_SENT_END = re.compile(r"(?<=[.!?])\s+")
_RESERVED = frozenset({"schema", "paper_id", "profile", "usage", "created", "facts", "profile_id", "bundle_sha256",
                       "stats"})

SYSTEM = (
    "You extract search metadata from one research paper. The input lists lines of the paper; each line "
    "starts with its id in square brackets, such as [b:p001-b004]. A leading '# ' marks the title and '## ' a "
    "section heading; these marks are not part of the text. Answer with one JSON object that follows the "
    "given schema and nothing else, written compactly on a single line without indentation.")

USER_TEMPLATE = (
    "Fill in:\n"
    "- summary.tldr: one sentence of at most 30 words saying what the paper does and finds; summary.problem: "
    "one sentence on the problem it addresses. Each has exactly one evidence item.\n"
    "- keywords: 8 to 15 terms that a researcher would type to find this paper, including the standard name "
    "of the task and common acronyms even when the paper does not print them; no generic words (method, "
    "results, novel).\n"
    "- meta.tasks, meta.datasets, meta.methods, meta.metrics, meta.model_families, meta.contributions, "
    "meta.limitations: short names, each item {{name, evidence}}; meta.languages: the natural languages the "
    "paper's data or experiments are in, each {{name, code, evidence}} with the ISO 639 code when known, else "
    "null; meta.paper_type: one of " + ", ".join(PAPER_TYPES) + "; meta.code_urls: URLs of code or data the "
    "authors release, copied from the text.\n"
    "Evidence rules: an evidence item is {{id, quote}}; id is the id of one input line (for example "
    "\"b:p001-b004\"); quote is copied verbatim from that line, at most 25 words. An item for which you "
    "cannot give such a quote is omitted. Empty lists are fine. Use only what the input supports.\n\n"
    "Paper:\n{paper}")


RETRY_NOTE = "Your answer was rejected:\n{errors}\nAnswer again with the complete corrected JSON object only."
# maxLength of every string the model writes (grammar-level bounds for greedy decoding)
MAX_LEN = {"term": 80, "name": 120, "quote": 300, "text": 400, "id": 64, "code": 16, "url": 300}
SAMPLING = {"greedy": {"temperature": 0.0},
            "card": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}}
CUT_RETRY = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed_offset": 1}
REQUEST_SHAPE = {"chat_template_kwargs": {"enable_thinking": False}, "response_format": "json_schema",
                 "strict": True, "cut_retry": CUT_RETRY, "retry": "first exchange + error list, same sampling"}
RUN_KEY = "run"


def _str(n: str) -> dict:
    return {"type": "string", "maxLength": MAX_LEN[n]}


def _ev_schema() -> dict:
    return {"type": "object", "properties": {"id": _str("id"), "quote": _str("quote")},
            "required": ["id", "quote"], "additionalProperties": False}


def _item_schema(lang: bool) -> dict:
    props = {"name": _str("name")}
    if lang:
        props["code"] = {"anyOf": [_str("code"), {"type": "null"}]}
    props["evidence"] = {"type": "array", "items": _ev_schema(), "minItems": 1, "maxItems": 2}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _part_schema() -> dict:
    return {"type": "object",
            "properties": {"text": _str("text"),
                           "evidence": {"type": "array", "items": _ev_schema(), "minItems": 1, "maxItems": 1}},
            "required": ["text", "evidence"], "additionalProperties": False}


def _schema() -> dict:
    meta = {k: {"type": "array", "items": _item_schema(k == "languages"), "maxItems": MAX_META_ITEMS}
            for k in META_LISTS}
    meta["paper_type"] = {"type": "string", "enum": list(PAPER_TYPES)}
    meta["code_urls"] = {"type": "array", "items": _str("url"), "maxItems": MAX_META_ITEMS}
    return {"type": "object",
            "properties": {
                "summary": {"type": "object", "properties": {"tldr": _part_schema(), "problem": _part_schema()},
                            "required": ["tldr", "problem"], "additionalProperties": False},
                "keywords": {"type": "array", "maxItems": MAX_KEYWORDS,
                             "items": {"type": "object", "properties": {"term": _str("term")},
                                       "required": ["term"], "additionalProperties": False}},
                "meta": {"type": "object", "properties": meta, "required": list(meta), "additionalProperties": False}},
            "required": ["summary", "keywords", "meta"], "additionalProperties": False}


SCHEMA_JSON = _schema()


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


PROMPT_SHA256 = _sha({"version": PROMPT_VERSION, "format": META_INPUT_FORMAT, "system": SYSTEM,
                      "user": USER_TEMPLATE, "retry": RETRY_NOTE, "schema": SCHEMA_JSON, "request": REQUEST_SHAPE,
                      "sampling": SAMPLING, "lead_chars": LEAD_CHARS, "conclusion_chars": CONCLUSION_CHARS})


# --- input --------------------------------------------------------------------------------------

def _one_line(md: str) -> str:
    return " ".join((md or "").split())


def _cut(text: str, budget: int) -> str:
    """``text`` cut at the last sentence end within ``budget`` (else at the last space, else hard)."""
    if len(text) <= budget:
        return text
    out = ""
    for s in _SENT_END.split(text):
        cand = f"{out} {s}" if out else s
        if len(cand) > budget:
            break
        out = cand
    if out:
        return out
    sp = text.rfind(" ", 0, budget + 1)
    return text[:sp] if sp > 0 else text[:budget]


def _line(bid: str, text: str, mark: str = "") -> str:
    return f"[b:{bid}] {mark}{text}"


def _take(blocks: list[dict], budget: int) -> list[str]:
    """Lines of whole blocks until ``budget`` characters of text are used; the first always (cut)."""
    lines, used = [], 0
    for i, b in enumerate(blocks):
        t = _one_line(b.get("md"))
        if i == 0:
            t = _cut(t, budget)
        elif used + len(t) > budget:
            break
        lines.append(_line(b["id"], t))
        used += len(t)
    return lines


def _sections(flow: list[dict]) -> tuple[list[dict], list[tuple[dict | None, list[dict]]]]:
    """``(abstract blocks, [(heading block or None, text blocks)])`` in flow order."""
    sections: list[tuple[dict | None, list[dict]]] = []
    head, body = None, []
    for b in flow:
        role = b.get("role")
        if role == "heading":
            if head is not None or body:
                sections.append((head, body))
            head, body = b, []
        elif role in _TEXT_ROLES and _one_line(b.get("md")):
            body.append(b)
    if head is not None or body:
        sections.append((head, body))
    abstract = [b for b in flow if b.get("role") == "abstract" and _one_line(b.get("md"))]
    if not abstract:
        for i, (h, bl) in enumerate(sections):
            if h is not None and _ABSTRACT_HEAD.match(_one_line(h.get("md") or h.get("text"))):
                abstract = bl
                sections = sections[:i] + sections[i + 1:]
                break
    return abstract, sections


def _groups(doc: dict) -> dict:
    flow = flow_blocks(doc)
    title = next((b for b in flow if b.get("role") == "title" and _one_line(b.get("md"))), None)
    abstract, sections = _sections(flow)
    sections = [(h, bl) for h, bl in sections
                if bl and not (h is not None and _REFS_HEAD.match(_one_line(h.get("md"))))]
    concl_i = None
    for i, (h, _) in enumerate(sections):
        if h is not None and _CONCL_HEAD.search(_one_line(h.get("md"))):
            concl_i = i
    leads = []
    for i, (h, bl) in enumerate(sections):
        if i == concl_i:
            continue
        g = ([_line(h["id"], _one_line(h.get("md")), "## ")] if h is not None else []) + _take(bl, LEAD_CHARS)
        leads.append(g)
    caption_ids = {x.get("caption_id") for x in (doc.get("tables") or []) + (doc.get("figures") or [])}
    captions = [_line(b["id"], _one_line(b.get("md"))) for b in flow
                if (b.get("role") in _CAPTION_ROLES or b["id"] in caption_ids) and _one_line(b.get("md"))]
    concl = []
    if concl_i is not None:
        h, bl = sections[concl_i]
        concl = [_line(h["id"], _one_line(h.get("md")), "## ")] + _take(bl, CONCLUSION_CHARS)
    return {"title": [_line(title["id"], _one_line(title.get("md")), "# ")] if title else [],
            "abstract": [_line(b["id"], _one_line(b.get("md"))) for b in abstract],
            "leads": leads, "captions": captions, "conclusion": concl}


def render_meta_input(doc: dict, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """The model input of ``doc`` (see the module notes); deterministic, ≤ ``max_chars``."""
    g = _groups(doc)
    max_chars = max(1, int(max_chars))

    def lines():
        return g["title"] + g["abstract"] + [x for grp in g["leads"] for x in grp] + g["captions"] + g["conclusion"]

    def size():
        ls = lines()
        return sum(len(x) for x in ls) + max(0, len(ls) - 1)

    while size() > max_chars and g["leads"]:
        g["leads"].pop()
    for key in ("conclusion", "captions", "abstract"):
        while size() > max_chars and g[key]:
            g[key].pop()
    text = "\n".join(lines())
    return text[:max_chars] if len(text) > max_chars else text


def input_ids(text: str) -> list[str]:
    """The ``b:`` ids of a rendered input, in order."""
    return [ln[1:ln.index("]")] for ln in text.split("\n") if ln.startswith("[") and "]" in ln]


# --- messages, profile, record ------------------------------------------------------------------

def messages(paper_text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TEMPLATE.format(paper=paper_text)}]


def retry_messages(msgs: list[dict], raw: str, errors: list[str]) -> list[dict]:
    """The first exchange plus the error list: one more try."""
    errs = list(errors)[:MAX_RETRY_ERRORS]
    more = len(errors) - len(errs)
    note = RETRY_NOTE.format(errors="\n".join(f"- {e}" for e in errs) + (f"\n- … and {more} more" if more > 0 else ""))
    return list(msgs) + [{"role": "assistant", "content": raw or ""}, {"role": "user", "content": note}]


def profile(model: str, *, max_chars: int = DEFAULT_MAX_CHARS, max_tokens: int = DEFAULT_MAX_TOKENS,
            seed: int = SEED, sampling: str = "greedy") -> dict:
    """The record's ``profile`` without run facts (the effective parameters; its ``profile_id`` is prompt
    + model). ``sampling``: a name of ``SAMPLING``."""
    if sampling not in SAMPLING:
        raise ValueError(f"unknown sampling {sampling!r}; known: {sorted(SAMPLING)}")
    return {"prompt": PROMPT_VERSION, "prompt_sha256": PROMPT_SHA256, "model": str(model),
            "params": {"temperature": SAMPLING[sampling]["temperature"], "sampling": sampling, "seed": int(seed),
                       "max_chars": int(max_chars), "max_tokens": int(max_tokens)}}


def base_profile(prof) -> dict | None:
    """``prof`` without the run facts (``params.run``): what profile equality compares."""
    if not isinstance(prof, dict):
        return None
    out = dict(prof)
    if isinstance(prof.get("params"), dict):
        out["params"] = {k: v for k, v in prof["params"].items() if k != RUN_KEY}
    return out


def string_errors(obj, path: str = "$") -> list[str]:
    """Strings that cannot be stored as UTF-8 (lone surrogates)."""
    out = []
    if isinstance(obj, str):
        try:
            obj.encode("utf-8")
        except UnicodeEncodeError:
            out.append(f"{path}: not encodable text (lone surrogate)")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += string_errors(k, f"{path}.<key>") + string_errors(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += string_errors(v, f"{path}[{i}]")
    return out


def to_record(paper_id: str, model_out, profile: dict, usage: dict | None, run: dict | None = None) -> dict:
    """A ``paperparse-enrich/1`` record from a model answer, unrepaired (``schema.validate`` and
    ``string_errors`` decide). ``usage``: ``{tokens_in, tokens_out}``; ``cost_usd`` is 0 (local model).
    ``run``: the run facts, stored under ``profile.params.run``."""
    u = usage or {}
    prof = json.loads(json.dumps(profile))
    if run is not None:
        prof.setdefault("params", {})[RUN_KEY] = dict(run)
    rec = {"schema": SCHEMA, "paper_id": paper_id, "profile": prof,
           "usage": {"tokens_in": u.get("tokens_in"), "tokens_out": u.get("tokens_out"), "cost_usd": 0}}
    if isinstance(model_out, dict):
        for k, v in model_out.items():
            rec[k if k not in _RESERVED else f"_model_{k}"] = v  # reserved names from the model: kept, invalid
    else:
        rec["_model_answer"] = model_out
    rec.setdefault("facts", [])  # meta pass: no result facts
    return rec
